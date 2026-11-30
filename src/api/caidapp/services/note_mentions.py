"""Resolve, store and render identity codes in media file notes."""

import re
from collections import defaultdict

from django.db import router, transaction
from django.urls import reverse
from django.utils import timezone

from ..models import IndividualIdentity, MediaFile, MediaFileNoteMention

BARE_CODE = r"[^\W_]+(?:[./-][^\W_]+)*"
MENTION = re.compile(r"(?<![^\W_])@(?:\{(?P<braced>[^{}\r\n]+)\}|(?P<bare>" + BARE_CODE + r"))")
START = r"(?<![^\W_])(?<!@)(?<![^\W_][.-])"
END = r"(?![^\W_]|[./-][^\W_])"


def code_token(code):
    """Write simple codes without braces and delimit other supported codes."""
    return f"@{code}" if re.fullmatch(BARE_CODE, code) else "@{" + code + "}"


def _pattern(values):
    if not values:
        return re.compile(r"(?!)")
    ordered = sorted(values, key=lambda value: (-len(value), value))
    return re.compile(START + "(?:" + "|".join(map(re.escape, ordered)) + ")" + END, re.IGNORECASE)


class Catalog:
    def __init__(self, workgroup_id, using="default"):
        self.codes = defaultdict(set)
        self.identities = {}
        identities = IndividualIdentity.objects.using(using).filter(owner_workgroup_id=workgroup_id)
        if workgroup_id is None:
            identities = identities.none()
        for identity in identities.only("name", "code", "juv_code"):
            self.identities[identity.pk] = identity
            for code in (identity.code, identity.juv_code):
                if code and not any(char in code for char in "{}@\r\n"):
                    self.codes[code.casefold()].add(identity.pk)
        self.code_pattern = _pattern(self.codes)

    def review_index(self):
        """Compile review-only patterns once per scan."""
        values = defaultdict(set, {key: ids.copy() for key, ids in self.codes.items() if len(ids) > 1})
        for identity in self.identities.values():
            if identity.name.strip():
                values[identity.name.strip().casefold()].add(identity.pk)
        return values, _pattern(values)

    def preferred_code(self, identity):
        """Return the first code that can resolve on its own."""
        for code in (identity.code, identity.juv_code):
            if code and self.codes.get(code.casefold()) == {identity.pk}:
                return code
        return None

    def normalize(self, note):
        """Add explicit markers to complete, unambiguous codes outside existing mentions."""

        def replace(match):
            code = match.group()
            if len(self.codes.get(code.casefold(), ())) == 1:
                return code_token(code)
            return code

        pieces = []
        cursor = 0
        for mention in MENTION.finditer(note):
            pieces.extend((self.code_pattern.sub(replace, note[cursor : mention.start()]), mention.group()))
            cursor = mention.end()
        pieces.append(self.code_pattern.sub(replace, note[cursor:]))
        return "".join(pieces)

    def review_candidates(self, note, review_index):
        """Offer explicit choices for names and ambiguous codes at their original positions."""
        values, pattern = review_index
        mentions = list(MENTION.finditer(note))
        candidates = []
        for match in pattern.finditer(note):
            if any(match.start() < mention.end() and match.end() > mention.start() for mention in mentions):
                continue
            preceding_ids = set()
            for mention in mentions:
                if mention.end() <= match.start() and note[mention.end() : match.start()].isspace():
                    matches = self.codes.get(mention_code(mention), ())
                    if len(matches) == 1:
                        preceding_ids.update(matches)
            options = []
            for identity_id in sorted(values.get(match.group().casefold(), set()) - preceding_ids):
                identity = self.identities[identity_id]
                code = self.preferred_code(identity)
                if code:
                    options.append({"id": identity_id, "token": code_token(code), "name": identity.name})
            if options:
                candidates.append({"start": match.start(), "text": match.group(), "options": options})
        return candidates


def mention_code(match):
    """Return the case-insensitive lookup key for an explicit marker."""
    return (match.group("braced") or match.group("bare")).casefold()


def save_mediafile(mediafile, save, args, kwargs):
    """Synchronize indexed mentions in the same transaction as the media file."""
    fields = kwargs.get("update_fields", args[3] if len(args) > 3 else None)
    if (fields is not None and "note" not in fields) or "note" in mediafile.get_deferred_fields():
        return save(*args, **kwargs)
    if mediafile._state.adding and not mediafile.note:
        return save(*args, **kwargs)

    using = (
        kwargs.get("using")
        or (args[2] if len(args) > 2 else None)
        or router.db_for_write(MediaFile, instance=mediafile)
    )
    with transaction.atomic(using=using):
        previous = (
            MediaFile.objects.using(using)
            .select_for_update()
            .filter(pk=mediafile.pk)
            .values_list("note", flat=True)
            .first()
        )
        if previous == mediafile.note and (fields is None or not mediafile.note):
            return save(*args, **kwargs)
        catalog = Catalog(mediafile.parent.owner.workgroup_id, using)
        mediafile.note = catalog.normalize(mediafile.note)
        result = save(*args, **kwargs)
        sync(mediafile, catalog, using)
        return result


def sync(mediafile, catalog, using="default"):
    """Index the current note while retaining established links to renamed identities."""
    mentions = MediaFileNoteMention.objects.using(using).filter(mediafile=mediafile)
    saved = dict(mentions.values_list("code", "identity_id"))
    active = {mention_code(match) for match in MENTION.finditer(mediafile.note)}
    mentions.exclude(code__in=active).delete()
    rows = []
    for code in active - saved.keys():
        matches = catalog.codes.get(code, ())
        if len(matches) == 1:
            rows.append(MediaFileNoteMention(mediafile=mediafile, code=code, identity_id=next(iter(matches))))
    MediaFileNoteMention.objects.using(using).bulk_create(rows)


def preserve_combined_mentions(mediafile, sources):
    """Carry forward saved links for explicit codes copied into a combined note."""
    active = {mention_code(match) for match in MENTION.finditer(mediafile.note)}
    source_links = MediaFileNoteMention.objects.filter(mediafile__in=sources, code__in=active)
    matches = defaultdict(set)
    for code, identity_id in source_links.values_list("code", "identity_id"):
        matches[code].add(identity_id)
    MediaFileNoteMention.objects.bulk_create(
        [
            MediaFileNoteMention(mediafile=mediafile, code=code, identity_id=next(iter(ids)) if len(ids) == 1 else None)
            for code, ids in matches.items()
        ],
        ignore_conflicts=True,
    )


def append_to_selection(user, mediafile_ids, text):
    """Append once to each editable file while preserving concurrent note edits."""
    text = text.strip()
    if not text:
        return 0
    with transaction.atomic():
        files = list(
            MediaFile.objects.for_user(user)
            .filter(pk__in=set(mediafile_ids))
            .order_by("pk")
            .select_related("parent__owner")
            .select_for_update(of=("self",))
        )
        catalogs = {}
        for mediafile in files:
            workgroup_id = mediafile.parent.owner.workgroup_id
            if workgroup_id not in catalogs:
                catalogs[workgroup_id] = Catalog(workgroup_id)
        count = 0
        for mediafile in files:
            catalog = catalogs[mediafile.parent.owner.workgroup_id]
            addition = catalog.normalize(text)
            note = catalog.normalize(mediafile.note)
            if f"\n{addition}\n" not in f"\n{note}\n":
                note += ("\n" if note and not note.endswith("\n") else "") + addition
            if note == mediafile.note:
                continue
            mediafile.note = note
            MediaFile.objects.filter(pk=mediafile.pk).update(
                note=mediafile.note, updated_by=user, updated_at=timezone.now()
            )
            sync(mediafile, catalog)
            count += 1
        return count


def note_parts(mediafile, *, workgroup_id):
    """Build safe template data for the saved note and its links."""
    if not mediafile.note:
        return []
    links = {
        mention.code: mention.identity
        for mention in mediafile.note_mentions.select_related("identity")
        if mention.identity_id and mention.identity.owner_workgroup_id == workgroup_id
    }
    parts = []
    cursor = 0
    for match in MENTION.finditer(mediafile.note):
        parts.append({"text": mediafile.note[cursor : match.start()]})
        identity = links.get(mention_code(match))
        tooltip = "Identity code could not be resolved uniquely."
        url = ""
        if identity:
            tooltip = " · ".join(filter(None, (identity.name, identity.code, identity.juv_code)))
            url = reverse("caidapp:individual_identity_mediafiles", args=[identity.pk])
        parts.append({"text": match.group(), "url": url, "tooltip": tooltip})
        cursor = match.end()
    parts.append({"text": mediafile.note[cursor:]})
    return parts
