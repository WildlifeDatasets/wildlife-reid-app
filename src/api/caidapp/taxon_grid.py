"""Observation-level taxon review and separate, file-level absence decisions."""

import hashlib
from collections import Counter, defaultdict
from copy import copy
from datetime import datetime

from django.contrib import messages
from django.core import signing
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Case, Count, F, IntegerField, OuterRef, Prefetch, Q, Subquery, Value, When
from django.http import HttpResponseBadRequest
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.crypto import get_random_string
from django.views.decorators.http import require_http_methods

from . import bbox_services, models, observation_review, views
from .models import AnimalObservation, MediaFile, Taxon

SALT = "caidapp.taxon-grid.v2"
UNDO = "last_taxon_grid_edit_v2"
BATCH = "taxon_grid_batch"
RECENT = "taxon_grid_recent"
ACTIONS = {"annotate": {"assign", "defer"}, "verify": {"verify", "correct", "correct_pending", "return"}, "absence": {"empty"}}


def _scope(request, archive):
    """Reuse media filters, keeping the assigned-taxon group local to verification."""
    member = request.user.caiduser
    query = request.GET.copy()
    for key in ("taxon", "page", "taxon_verified", "show_overview_button", "check", "next_batch", "order"):
        query.pop(key, None)
    for key in list(query):
        if not any(query.getlist(key)):
            query.pop(key)
    if archive:
        query["uploadedarchive_id"] = archive
    elif query.get("uploadedarchive"):
        query["uploadedarchive_id"] = query.pop("uploadedarchive")[0]
    files = MediaFile.objects.for_user(member)
    scoped = copy(request)
    scoped.GET = query
    if query:
        matching, _, _, _ = views._get_filtered_mediafiles_queryset(scoped, show_overview_button=True)
        files = files.filter(pk__in=matching.order_by().values("pk"))
        if query.get("locality_hash"):
            files = files.filter(locality=views._get_locality_for_user_or_404(scoped, query["locality_hash"]))
    return files, scoped


def _url(name, query):
    url = reverse("caidapp:" + name)
    return url + ("?" + query.urlencode() if query else "")


def _revision(media, siblings):
    """Bind the displayed animal, label and geometry, including changes to nearby boxes."""
    state = (
        media.pk, media.parent_id, media.sequence_id, media.updated_at, media.media_type,
        str(media.image_file), str(media.mediafile), str(media.card_image), media.original_filename,
        [(tuple(getattr(row, field.attname) for field in row._meta.concrete_fields),
          str(row.taxon), str(row.predicted_taxon)) for row in siblings],
    )
    return hashlib.sha256(repr(state).encode()).hexdigest()


def _box(row, media):
    if media.media_type != "image":
        return None
    box = bbox_services.xyxy(row)
    if not box or min(box[2:]) <= 0 or max(box[:2]) >= 1:
        return None
    return [format(max(0, min(1, v)), ".8f") for v in box]


def _cards(page, mode, editable):
    """Read siblings in one query. A media file is a selection key only for absence."""
    cards, snapshot = [], {}
    for item in page:
        media = item if mode == "absence" else item.mediafile
        siblings = media.grid_rows
        row = None if mode == "absence" else next((r for r in siblings if r.pk == item.pk), None)
        if mode != "absence" and (not row or row.taxon_id != item.taxon_id or row.taxon_verified != item.taxon_verified):
            continue  # The observation changed between pagination and prefetch.
        box = _box(row, media) if row else None
        ambiguous = len(siblings) > 1 and (not box or any(
            sibling.pk != item.pk and _box(sibling, media) == box for sibling in siblings
        ))
        if mode == "absence" and siblings:
            ambiguous = len(siblings) != 1 or not siblings[0].is_no_detection_placeholder or siblings[0].has_object_data
        individual = ambiguous or media.media_type == "video" or not media.card_image
        single = bool(media.media_type == "video" or media.image_file or media.card_image) and (
            mode != "absence" or not ambiguous
        )
        number = siblings.index(row) + 1 if row else None
        conflict = mode == "absence" and any(
            not r.is_no_detection_placeholder and (not r.taxon_id or r.taxon.name != "Nothing") for r in siblings
        )
        cards.append({
            "conflict": conflict,
            "key": item.pk, "media": media, "row": row, "box": box, "number": number,
            "multiple": len(siblings) > 1, "individual": individual, "single": single,
            "boxes": [{"number": i, "active": r == row, "coords": _box(r, media)}
                      for i, r in enumerate(siblings, 1)],
        })
        if editable:
            snapshot[str(item.pk)] = [media.pk, _revision(media, siblings), individual, single]
    return cards, snapshot


def _taxa():
    return Taxon.objects.exclude(name__in=["Nothing", models.TAXON_NOT_CLASSIFIED]).order_by("name", "pk")


def _sequence_context(cards, member):
    """Find adjacent accessible media files in capture order, sharing work across siblings."""
    visible = {card["media"].pk for card in cards if card["media"].sequence_id}
    if not visible:
        return
    accessible = MediaFile.objects.for_user(member)
    # Match the sequence/time/id index. Undated frames follow timed frames.
    candidates = accessible.filter(sequence_id=OuterRef("sequence_id"))
    same_time = Q(captured_at=OuterRef("captured_at"))
    earlier = candidates.filter(
        Q(captured_at__lt=OuterRef("captured_at")) | (same_time & Q(pk__lt=OuterRef("pk")))
    ).order_by(F("captured_at").desc(nulls_first=True), "-pk")
    later = candidates.filter(
        Q(captured_at__gt=OuterRef("captured_at")) | (same_time & Q(pk__gt=OuterRef("pk"))) | Q(captured_at=None)
    ).order_by(F("captured_at").asc(nulls_last=True), "pk")
    before_undated = candidates.filter(
        Q(captured_at__isnull=False) | Q(pk__lt=OuterRef("pk"))
    ).order_by(F("captured_at").desc(nulls_first=True), "-pk")
    after_undated = candidates.filter(captured_at=None, pk__gt=OuterRef("pk")).order_by("pk")

    def neighbor(timed, undated):
        return Case(
            When(captured_at=None, then=Subquery(undated.values("pk")[:1])),
            default=Subquery(timed.values("pk")[:1]),
        )

    adjacent = {
        pk: (before, after) for pk, before, after in accessible.filter(pk__in=visible).values_list(
            "pk", neighbor(earlier, before_undated), neighbor(later, after_undated)
        )
    }
    ids = {pk for pair in adjacent.values() for pk in pair if pk is not None}
    neighbors = accessible.only(*MediaFile.objects.card_fields).in_bulk(ids)
    for card in cards:
        pair = adjacent.get(card["media"].pk, ())
        card["neighbors"] = [neighbors[pk] for pk in pair if pk in neighbors]


@require_http_methods(["GET", "POST"])
def review_grid(request, archive, *, verifying):
    """Share filters, counts and previews across both task entry points."""
    member = request.user.caiduser
    mode = "verify" if verifying else "absence" if request.GET.get("check") == "absence" else "annotate"
    files, scoped = _scope(request, archive)
    missing, assigned, absence = models.taxon_review_queues(files, member)
    queues = {"annotate": missing, "verify": assigned, "absence": absence}
    owner = [member.pk, member.workgroup_id]
    if request.method == "POST":
        if not member.can_edit("taxon"):
            raise PermissionDenied
        return _submit(request, owner, mode, files, queues[mode])

    if request.GET.get("next_batch"):
        request.session.pop(BATCH, None)
        query = request.GET.copy()
        query.pop("next_batch", None)
        return redirect(request.path + ("?" + query.urlencode() if query else ""))

    batch = request.session.get(BATCH, {})
    if batch.get("owner") != owner or batch.get("path") != request.get_full_path():
        batch = {}
        request.session.pop(BATCH, None)

    groups = list(assigned.values("taxon_id", "taxon__name", "taxon__common_name").annotate(total=Count("pk"))
                  .order_by("-total", "taxon__name", "taxon_id"))
    group = None
    queue = queues[mode]
    if verifying:
        group = views._parse_int_query_param_or_404(request.GET.get("taxon"), "taxon id")
        if not group and batch:
            group = batch.get("group")
        if not group and groups:
            group = groups[0]["taxon_id"]
        queue = assigned.filter(taxon_id=group)
    siblings = AnimalObservation.objects.select_related("taxon", "predicted_taxon").order_by("pk")
    prefix = "" if mode == "absence" else "mediafile__"
    queue = queue.select_related(prefix + "parent", prefix + "sequence").prefetch_related(
        Prefetch(prefix + "observations", queryset=siblings, to_attr="grid_rows")
    )
    order = [F(prefix + "captured_at").desc(nulls_last=True), "pk"]
    if mode == "annotate":
        if request.GET.get("order") == "unpredicted":
            queue = queue.filter(predicted_taxon__isnull=True)
        else:
            order.insert(0, F("predicted_taxon_id").asc(nulls_last=True))
    elif mode == "verify" and request.GET.get("order") == "disagreement":
        order.insert(0, Case(When(predicted_taxon__isnull=False, then=Case(
            When(predicted_taxon_id=F("taxon_id"), then=Value(1)), default=Value(0),
        )), default=Value(2), output_field=IntegerField()))
    page = Paginator(queue.order_by(*order), 12).get_page(request.GET.get("page"))
    if batch:
        current = {item.pk: item for item in queue.filter(pk__in=batch["ids"])}
        page.object_list = [current[pk] for pk in batch["ids"] if pk in current]
    editable = member.can_edit("taxon")
    cards, snapshot = _cards(page, mode, editable)
    _sequence_context(cards, member)
    suggestions = Counter(card["row"].predicted_taxon for card in cards if mode == "annotate" and
                          card["row"].predicted_taxon_id and card["row"].predicted_taxon.name not in
                          ("Animalia", "Nothing", models.TAXON_NOT_CLASSIFIED))
    scope = scoped.GET.copy()
    chips = []
    for key, label in (("uploadedarchive_id", "Upload"), ("locality_hash", "Locality"),
                       ("sequence", "Sequence"), ("tag_hash", "Tag"), ("individual_identity_id", "Identity")):
        if scope.get(key):
            remaining = scope.copy()
            remaining.pop(key, None)
            if mode == "absence":
                remaining["check"] = "absence"
            if group:
                remaining["taxon"] = group
            # Archive-specific URLs need the unscoped entry point to remove the upload.
            chips.append((label, _url("verify_taxa" if verifying else "missing_taxon_annotation", remaining)))
    check = scope.copy()
    check["check"] = "absence"
    if verifying and group:
        scoped.GET["taxon"] = group
    undo = request.session.get(UNDO, {})
    recent_ids = request.session.get(RECENT, [])
    recent = _taxa().in_bulk(recent_ids) if recent_ids and editable and mode == "annotate" else {}
    archive_id = scope.get("uploadedarchive_id")
    available = models.taxon_review_ready_mediafiles(MediaFile.objects.for_user(member))
    private = request.session.get("private_mode")
    archives = available.order_by("parent__name", "parent_id").values_list("parent_id", "parent__name").distinct()
    localities = available.exclude(locality_id=None).order_by("locality__hash").values_list(
        "locality__hash", "locality__visible_name" if private else "locality__name"
    ).distinct()
    return render(request, "caidapp/taxon_verification.html", {
        "mode": mode, "cards": cards, "suggestions": [t for t, _ in suggestions.most_common(3)], "page_obj": page, "can_review": editable,
        "card_sections": [(False, [card for card in cards if not card["individual"]]),
                          (True, [card for card in cards if card["individual"]])],
        "recent_taxa": [recent[pk] for pk in recent_ids if pk in recent and recent[pk] not in suggestions],
        "independent": models.independent_taxon_review(member),
        "can_detect": editable and member.can_edit("other"),
        "missing_count": missing.count(), "verify_count": sum(g["total"] for g in groups),
        "absence_count": absence.count(), "groups": groups, "group": group,
        "individual_count": sum(card["individual"] for card in cards),
        "scope": scope, "scope_values": [(key, value) for key, values in scope.lists() for value in values],
        "chips": chips, "archive_id": archive_id,
        "archives": [(str(pk), f"Upload #{pk}" if private else name) for pk, name in archives],
        "localities": [(str(value), name) for value, name in localities],
        "filter_url": reverse("caidapp:verify_taxa" if verifying else "caidapp:missing_taxon_annotation"),
        "annotate_url": _url("missing_taxon_annotation", scope), "verify_url": _url("verify_taxa", scope),
        "absence_url": _url("missing_taxon_annotation", check),
        "library_url": views._observations_url_for_sequences_query(scoped),
        "taxa": _taxa() if editable and mode != "absence" else (),
        "snapshot": signing.dumps([owner, request.get_full_path(), mode, snapshot, group], salt=SALT, compress=True),
        "retained_batch": bool(batch), "order": request.GET.get("order", ""),
        "undo_token": undo.get("token") if undo.get("owner") == owner and undo.get("path") == request.get_full_path() else None,
    })


def _locked(files, ids):
    """Follow the editor lock order and reload every sibling before accepting decisions."""
    media = {m.pk: m for m in models.taxon_review_ready_mediafiles(files).filter(pk__in=ids)
             .select_related("parent__owner__workgroup").order_by("pk").select_for_update(of=("self",))}
    siblings = defaultdict(list)
    for row in AnimalObservation.objects.filter(mediafile_id__in=media).select_related(
        "taxon", "predicted_taxon"
    ).order_by("pk").select_for_update(of=("self",)):
        siblings[row.mediafile_id].append(row)
    return media, siblings


def _refresh(media, member, now):
    MediaFile.objects.filter(pk__in=media).update(updated_at=now, updated_by=member)
    for file in media.values():
        file.updated_at = now
    for archive in models.UploadedArchive.objects.filter(pk__in={m.parent_id for m in media.values()}).order_by("pk"):
        archive.update_status()


def _undo(request, owner):
    state = request.session.get(UNDO)
    if not state or state["owner"] != owner or state["path"] != request.get_full_path() or (
        request.POST.get("undo_token") != state["token"]
    ):
        return observation_review.conflict(request)
    # The decision itself can remove the file from a text search. Recheck access
    # and readiness against the signed-in member and the exact post-edit revisions.
    media, siblings = _locked(MediaFile.objects.for_user(request.user.caiduser), state["revisions"])
    if len(media) != len(state["revisions"]) or any(
        _revision(file, siblings[pk]) != state["revisions"][str(pk)] for pk, file in media.items()
    ):
        return observation_review.conflict(request)
    previous = state["before"]
    ids = {values[0] for values in previous.values() if values[0]}
    if Taxon.objects.filter(pk__in=ids).count() != len(ids):
        return observation_review.conflict(request)
    now = timezone.now()
    for pk, (taxon, confidence, verified, timestamp, author) in previous.items():
        AnimalObservation.objects.filter(pk=pk).update(
            taxon_id=taxon, taxon_confidence=confidence, taxon_verified=verified, taxon_assigned_by_id=author,
            taxon_verified_at=datetime.fromisoformat(timestamp) if timestamp else None,
            updated_at=now, updated_by=request.user.caiduser,
        )
    _refresh(media, request.user.caiduser, now)
    request.session.pop(UNDO)
    messages.success(request, "Last taxon review undone.")
    return redirect(request.get_full_path())


@transaction.atomic
def _submit(request, owner, mode, files, queue):
    action = request.POST.get("grid_action")
    if action == "undo":
        return _undo(request, owner)
    if action not in ACTIONS[mode] | {"boxes"}:
        return HttpResponseBadRequest("Unknown review action.")
    try:
        user, path, task, snapshot, group = signing.loads(request.POST.get("snapshot", ""), salt=SALT, max_age=86400)
    except (signing.BadSignature, ValueError):
        return observation_review.conflict(request)
    keys = set(request.POST.getlist("selected"))
    if user != owner or path != request.get_full_path() or task != mode or not keys or not keys <= snapshot.keys():
        return observation_review.conflict(request)
    if action != "boxes" and any(snapshot[k][2] for k in keys):
        if request.POST.get("single_review") != "1" or len(keys) != 1 or not all(snapshot[k][3] for k in keys):
            return HttpResponseBadRequest("Inspect this media file individually.")
    ids = {snapshot[k][0] for k in keys}
    media, siblings = _locked(files, ids)
    if set(media) != ids or queue.filter(pk__in=keys).count() != len(keys) or any(
        _revision(media[snapshot[k][0]], siblings[snapshot[k][0]]) != snapshot[k][1] for k in keys
    ):
        return observation_review.conflict(request)

    member = request.user.caiduser
    now = timezone.now()
    if action == "boxes":
        if not member.can_edit("other") or len(keys) != 1:
            raise PermissionDenied
        key = next(iter(keys))
        file = media[snapshot[key][0]]
        response = _apply_boxes(request, file, siblings[file.pk], None if mode == "absence" else int(key))
        if response.status_code == 302:
            _retain_batch(request, owner, path, group, snapshot)
        return response

    independent = models.independent_taxon_review(member)
    if independent and action in ("assign", "correct"):
        raise PermissionDenied("A different reviewer must verify this taxon.")
    taxon = None
    if action in ("assign", "defer", "correct", "correct_pending"):
        target = request.POST.get("target", "")
        if target.isascii() and target.isdecimal() and len(target) < 19:
            taxon = _taxa().filter(pk=target).first()
        if not taxon or (action in ("defer", "correct_pending") and taxon.name == "Animalia"):
            messages.error(request, "Choose a classified taxon to continue.")
            return redirect(request.get_full_path())

    if mode == "absence":
        if any(len(siblings[pk]) > 1 or any(not row.is_no_detection_placeholder or row.has_object_data
                                           for row in siblings[pk]) for pk in media):
            return observation_review.conflict(request)
        rows = [siblings[pk][0] if siblings[pk] else media[pk].first_observation_get_or_create for pk in media]
        for row in rows:
            if not siblings[row.mediafile_id]:
                siblings[row.mediafile_id].append(row)
    else:
        rows = [r for group in siblings.values() for r in group if str(r.pk) in keys]
    before = {}
    for row in rows:
        before[str(row.pk)] = [row.taxon_id, row.taxon_confidence, row.taxon_verified,
                               row.taxon_verified_at.isoformat() if row.taxon_verified_at else None, row.taxon_assigned_by_id]
        if taxon or action == "return":
            row.taxon = taxon
            row.taxon_assigned_by = member if taxon else None
        row.taxon_verified = action not in ("defer", "correct_pending", "return")
        row.taxon_verified_at = now if row.taxon_verified else None
        row.updated_at, row.updated_by = now, member
        row.save(update_fields=["taxon", "taxon_assigned_by", "taxon_verified", "taxon_verified_at", "updated_at", "updated_by"])
    _refresh(media, member, now)
    if taxon:
        request.session[RECENT] = [taxon.pk] + [pk for pk in request.session.get(RECENT, []) if pk != taxon.pk][:4]
    request.session[UNDO] = {
        "owner": owner, "path": path, "before": before, "token": get_random_string(24),
        "revisions": {str(pk): _revision(file, siblings[pk]) for pk, file in media.items()},
    }
    _retain_batch(request, owner, path, group, snapshot)
    verb = {"empty": "Confirmed no detection", "defer": "Assigned for review", "return": "Returned to annotation",
            "correct_pending": "Corrected for review", "correct": "Corrected and verified"}.get(action, "Verified")
    unit = "media file" if mode == "absence" else "observation"
    messages.success(request, f"{verb} · {len(rows)} {unit}{'s' if len(rows) != 1 else ''}.")
    return redirect(path)


def _retain_batch(request, owner, path, group, snapshot):
    batch = request.session.get(BATCH, {})
    if batch.get("path") != path or batch.get("owner") != owner:
        request.session[BATCH] = {"owner": owner, "path": path, "group": group,
                                  "ids": [int(key) for key in snapshot]}


def _apply_boxes(request, file, siblings, active_id):
    """Use only the reviewer's current image proposals. Never trust coordinates from the browser."""
    member = request.user.caiduser
    job_id = request.POST.get("job", "")
    if file.media_type != "image" or not job_id.isascii() or not job_id.isdecimal() or len(job_id) > 18:
        return HttpResponseBadRequest("Invalid image proposal.")
    job = models.BboxDetectionJob.objects.filter(
        pk=job_id, mediafile=file, requested_by=member, purpose__in=["suggest", "fill"],
        status__in=["succeeded", "review"],
    ).first()
    try:
        if not job or job.snapshot != bbox_services.observation_snapshot(file):
            return observation_review.conflict(request)
        proposals = bbox_services.validate_detections({"status": "ok", "detections": job.result["detections"]})
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return observation_review.conflict(request)
    choices = request.POST.getlist("add")
    update = request.POST.get("replace", "")
    if update:
        choices.append(update)
    if not choices or len(set(choices)) != len(choices) or not set(choices) <= {str(i) for i in range(len(proposals))}:
        return HttpResponseBadRequest("Choose each box only once.")
    active = next((r for r in siblings if r.pk == active_id), None)
    if update and not active:
        return HttpResponseBadRequest("Choose an existing observation to update.")
    if active_id is None and (len(siblings) > 1 or any(not r.is_no_detection_placeholder for r in siblings)):
        return HttpResponseBadRequest("Resolve existing observations in the media editor first.")
    bbox_services.apply_reviewed_boxes(
        file, siblings, member, [(active if index == update else None, proposals[int(index)]["bbox"]) for index in choices]
    )
    request.session.pop(UNDO, None)
    messages.success(request, "Saved selected boxes. New detections need a taxon.")
    return redirect(request.get_full_path())
