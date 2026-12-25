"""Prepare a staff review without editing the underlying notes."""

from django.db import transaction
from django.utils import timezone

from ..models import MediaFile, NoteMentionReviewItem, TaskRun
from .note_mentions import MENTION, Catalog, mention_code, sync

KIND = "note_mention_review"


def _editable_files(run, user):
    return MediaFile.objects.for_user(user).filter(parent__owner__workgroup_id=run.workgroup_id)


def _matches(note, catalog, existing):
    matches = {}
    for match in MENTION.finditer(note):
        code = mention_code(match)
        identities = catalog.codes.get(code, ())
        matches[code] = (
            existing[code] if code in existing else (next(iter(identities)) if len(identities) == 1 else None)
        )
    return matches


def prepare(run_id):
    """Record code and name suggestions for all editable notes in the run's workgroup."""
    updated = TaskRun.objects.filter(pk=run_id, kind=KIND, status="preparing").update(
        status="running", started_at=timezone.now(), message="Scanning media file notes."
    )
    if not updated:
        return
    run = TaskRun.objects.select_related("requested_by").get(pk=run_id)
    user = run.requested_by
    if not user or user.workgroup_id != run.workgroup_id:
        fail(run_id, "The requesting user no longer has access to this workgroup.")
        return
    catalog = Catalog(run.workgroup_id)
    review_index = catalog.review_index()
    files = _editable_files(run, user).exclude(note="").order_by("pk").prefetch_related("note_mentions")
    batch = []
    count = 0
    for mediafile in files.iterator(chunk_size=250):
        existing = {item.code: item.identity_id for item in mediafile.note_mentions.all()}
        proposed = catalog.normalize(mediafile.note)
        matches = _matches(proposed, catalog, existing)
        pending_codes = proposed != mediafile.note or any(
            identity and code not in existing for code, identity in matches.items()
        )
        candidates = catalog.review_candidates(proposed, review_index)
        if pending_codes or candidates:
            batch.append(
                NoteMentionReviewItem(
                    run=run,
                    mediafile=mediafile,
                    original=mediafile.note,
                    proposed=proposed,
                    candidates=candidates,
                    code_matches=matches,
                    pending_codes=pending_codes,
                )
            )
            count += 1
        if len(batch) == 250:
            NoteMentionReviewItem.objects.bulk_create(batch)
            batch.clear()
    NoteMentionReviewItem.objects.bulk_create(batch)
    TaskRun.objects.filter(pk=run_id).update(
        status="succeeded", finished_at=timezone.now(), message=f"{count} media file notes to review."
    )


def fail(run_id, message):
    """Record a failure while the scan is still active."""
    TaskRun.objects.filter(pk=run_id, kind=KIND, status__in=["preparing", "running"]).update(
        status="failed", message=message, finished_at=timezone.now()
    )


@transaction.atomic
def apply_item(run, item_id, catalog, user, choices=None):
    """Apply a preview to an unchanged, currently editable note."""
    item = run.note_review_items.select_for_update().filter(pk=item_id, reviewed=False).first()
    if item is None:
        return False
    mediafile = _editable_files(run, user).select_for_update(of=("self",)).filter(pk=item.mediafile_id).first()
    if mediafile is None or mediafile.note != item.original:
        return False
    existing = dict(mediafile.note_mentions.values_list("code", "identity_id"))
    if (
        catalog.normalize(item.original) != item.proposed
        or _matches(item.proposed, catalog, existing) != item.code_matches
    ):
        return False

    note = item.proposed
    if choices is not None:
        for index in range(len(item.candidates) - 1, -1, -1):
            candidate = item.candidates[index]
            selected = choices.get(f"candidate_{index}")
            if not selected:
                continue
            option = next((option for option in candidate["options"] if str(option["id"]) == selected), None)
            if option is None:
                return False
            token = MENTION.fullmatch(option["token"])
            if token is None or catalog.codes.get(mention_code(token)) != {option["id"]}:
                return False
            position = candidate["start"]
            note = note[:position] + option["token"] + " " + note[position:]

    if note != item.original or item.pending_codes:
        mediafile.note = note
        MediaFile.objects.filter(pk=mediafile.pk).update(note=note, updated_by=user, updated_at=timezone.now())
        sync(mediafile, catalog)
    if choices is None and item.candidates:
        item.original = item.proposed = note
    else:
        item.reviewed = True
    item.pending_codes = False
    item.save(update_fields=["original", "proposed", "reviewed", "pending_codes"])
    return True
