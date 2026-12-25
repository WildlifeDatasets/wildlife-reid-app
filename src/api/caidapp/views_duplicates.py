"""Duplicate suggestion list, merge previews, and authenticated API endpoints."""

import json
import math
from urllib.parse import urlencode
from uuid import UUID

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core import signing
from django.core.cache import cache
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import Http404, HttpResponseBadRequest, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from . import duplicate_hashes as hashes
from . import duplicate_jobs as jobs
from . import duplicate_services as service
from . import models

KIND_LABELS = {
    "byte_exact": "Identical files",
    "pixel_exact": "Identical image pixels",
    "crop": "Likely crop / resized copy",
    "visual": "Likely image copies",
    "reference_exact": "Identical reference frames (videos may differ)",
}


def _image_details(proposal, media, selected_ids=None):
    if not media or media.media_type != "image":
        return {}
    labels = []
    for pair in proposal.evidence.get("pairs", []):
        if media.pk not in (pair["mediafile_id_a"], pair["mediafile_id_b"]):
            continue
        if (
            selected_ids
            and media.pk in selected_ids
            and {pair["mediafile_id_a"], pair["mediafile_id_b"]} != selected_ids
        ):
            continue
        if pair["kind"] == "near_identical":
            labels.append("Near-identical (different capture times)")
        for change in pair["changes"]:
            if change == "cropped":
                if not pair["source_mediafile_id"]:
                    labels.append("Partial overlap")
                else:
                    labels.append("Full image" if pair["source_mediafile_id"] == media.pk else "Crop")
            else:
                labels.append(KIND_LABELS.get(change, change.capitalize()))
    return {
        "size": media.hash_details.get("size"),
        "reasons": list(dict.fromkeys(labels)),
        "recommended": proposal.evidence.get("keep") == media.pk,
    }


def _scan(request, scan_uuid):
    user = request.user.caiduser
    scope = Q(workgroup__isnull=True, requested_by=user)
    if user.workgroup_id:
        scope |= Q(workgroup_id=user.workgroup_id)
    return get_object_or_404(models.DuplicateScan.objects.filter(scope), uuid=scan_uuid)


def _proposal(request, proposal_uuid):
    proposal = get_object_or_404(
        models.DuplicateProposal.objects.select_related("scan"),
        uuid=proposal_uuid,
    )
    _scan(request, proposal.scan.uuid)
    try:
        service.proposal_media(proposal, request.user.caiduser)
    except ValueError as exc:
        raise Http404 from exc
    return proposal


def _status(request):
    status = request.GET.get("status")
    return status if status in {"pending", "resolved", "dismissed", "stale", "all"} else "pending"


def _visible_proposals(request, scan, status):
    accessible = models.MediaFile.objects.for_user(request.user.caiduser).values("pk")
    if scan and not scan.workgroup_id:
        rows = scan.proposals.all()
    else:
        rows = models.DuplicateProposal.objects.filter(scan__workgroup_id=request.user.caiduser.workgroup_id)
        accessible = accessible.filter(
            parent__owner__workgroup_id=request.user.caiduser.workgroup_id, parent__import_finished=True
        )
    hidden = models.DuplicateProposalMember.objects.filter(proposal__in=rows, mediafile__isnull=False)
    hidden = hidden.exclude(mediafile_id__in=accessible).values("proposal_id")
    rows = rows.exclude(pk__in=hidden)
    if status in {"pending", "resolved", "dismissed", "stale"}:
        rows = rows.filter(status=status)
    return (
        rows.order_by("pk")
        .select_related("scan")
        .prefetch_related(
            "members__mediafile__parent",
            "members__mediafile__locality",
            "members__mediafile__sequence",
            "members__mediafile__observations__taxon",
            "members__mediafile__observations__identity",
            "members__mediafile__observations__identity",
            "members__mediafile__tag_set",
        )
    )


def _observation_boxes(observations):
    return [
        box
        for observation in observations
        if (box := [getattr(observation, field) for field in service.BBOX_FIELDS])
        and all(value is not None and math.isfinite(value) for value in box)
        and box[2] > 0
        and box[3] > 0
    ]


def _comparison_value(field, value, predicted_taxa):
    """Format the catalogue without changing the strict comparisons used for deletion."""
    if value is None or value == []:
        return "—"
    if isinstance(value, list):
        return ", ".join(_comparison_value(field, item, predicted_taxa) for item in value)
    if field in {"taxon_confidence", "predicted_taxon_confidence"}:
        return f"{value:.2%}"
    if field == "orientation":
        return dict(models.ORIENTATION_CHOICES).get(value, value)
    if field == "predicted_taxon_id":
        return predicted_taxa.get(value, f"#{value}")
    return str(value)


def _media_facts(media, real, private):
    """Use the same labels and privacy rules on the list and in the review."""
    identities = ", ".join(sorted({str(obs.identity) for obs in real if obs.identity_id}))
    taxa = ", ".join(sorted({str(obs.taxon) for obs in real if obs.taxon_id}))
    return [
        ("identities", "Identities", identities or "No assigned identity"),
        ("taxa", "Taxa", taxa or "No taxon"),
        ("captured_at", "Captured", media.captured_at),
        ("locality", "Locality", media.locality.visible_name if private and media.locality else media.locality),
        ("location", "GPS coordinates", "Hidden" if private else media.location),
        ("note", "Note", media.note),
    ]


def _predicted_names(mediafiles):
    ids = {
        obs.predicted_taxon_id
        for media in mediafiles
        for obs in media.observations.all()
        if obs.predicted_taxon_id
    }
    return dict(models.Taxon.objects.filter(pk__in=ids).values_list("pk", "name"))


def _source_details(files, private):
    """Show imported values separately from editable fields. Arbitrary keys may contain GPS data."""
    if private:
        return [{"field": "source_metadata", "label": "Source metadata", "cells": ["Hidden in private mode"] * len(files)}]
    return [detail for detail in service.source_details(files) if "mirror" not in detail]


def _review_details(plan, display_members, predicted_taxa, private):
    """Align technical differences with the displayed files, even when the keeper changes."""
    details = []
    for difference in plan["extra_differences"]:
        field = difference["field"]
        if field == "source_metadata":
            details.extend(_source_details(display_members, private))
            continue
        label = {
            "observation_count": "Detections",
            "taxon_confidence": "Assigned taxon confidence",
            "predicted_taxon_confidence": "Prediction confidence",
            "predicted_taxon_id": "Predicted taxon",
            "bounding_boxes": "Detection boxes differ. Compare the outlines on the previews.",
        }.get(field, difference["label"].removesuffix(" differs"))
        cells = {
            item["id"]: _comparison_value(field, item["value"], predicted_taxa)
            for item in difference["values"]
            if field != "bounding_boxes"
        }
        values = [cells.get(m.pk, "—") if m else "—" for m in display_members] if cells else []
        details.append({"field": field, "label": label, "cells": values})
    return details


def _describe_proposals(page):
    for proposal in page:
        proposal.kind_label = KIND_LABELS.get(proposal.kind, proposal.kind)
        summary = proposal.summary = service.proposal_summary(proposal)
        live = [member for member in summary["members"] if member["media"]]
        summary["remove_count"] = len(live) - 1
        for member in live:
            member.update(_image_details(proposal, member["media"]))
            real = [obs for obs in member["media"].observations.all() if not obs.is_no_detection_placeholder]
            member["boxes"] = json.dumps(_observation_boxes(real))
        proposal.identity_merges = service.identity_merge_candidates(proposal)


def _readonly_reason(field, private):
    if private and field in {"location", "locality", "source_metadata"}:
        return "Private mode"
    if field in {"identities", "taxa"}:
        return "Requires one eligible observation per file"
    if field == "observation_count":
        return "Counted from detections"
    if field in service.TRANSFER_LABELS or field.startswith("source_"):
        return "No eligible alternative"
    return "Belongs to this file"


def _catalogue_differences(page, private, status, scan=None):
    """Show differing review fields and the available choices on visible cards."""
    origin = {"status": status, "page": page.number}
    if scan:
        origin["scan"] = scan.uuid
    predicted_taxa = _predicted_names(
        member["media"] for proposal in page for member in proposal.summary["members"] if member["media"]
    )
    page.has_choices = False
    for proposal in page:
        summary = proposal.summary
        proposal.review_url = reverse("caidapp:duplicate_review", args=[proposal.uuid], query=origin)
        if summary["eligible"] and proposal.scan.workgroup_id:
            page.has_choices = True
        changed = {item["field"] for item in summary["warnings"] + summary["extra_differences"]}
        editable = changed & service.TRANSFER_LABELS.keys() if summary["eligible"] else set()
        if private:
            editable -= {"location", "locality"}
        # Equivalent values share a local index. Avoid exposing database IDs for labels.
        indexes = {field: {} for field in editable}
        for member in summary["members"]:
            media = member["media"]
            if not media:
                continue
            real = [obs for obs in media.observations.all() if not obs.is_no_detection_placeholder]
            facts = _media_facts(media, real, private)
            options = service.transfer_values(media, real, editable, proposal.scan.workgroup_id)
            member["differences"] = []
            for field, label, value in facts:
                if field not in changed:
                    continue
                fact = {"field": field, "label": label, "value": value}
                if field in options:
                    raw, allowed = options[field]
                    index = indexes[field]
                    fact["key"] = index.setdefault(raw, len(index) + 1)
                    fact["copyable"] = allowed
                else:
                    fact["reason"] = _readonly_reason(field, private)
                member["differences"].append(fact)
        live = [member for member in summary["members"] if member["media"]]
        proposal.group_warnings = []
        for detail in _review_details(summary, [member["media"] for member in live], predicted_taxa, private):
            if not detail["cells"]:
                proposal.group_warnings.append(detail["label"])
                continue
            for index, member in enumerate(live):
                fact = {"field": detail["field"], "label": detail["label"], "value": detail["cells"][index]}
                if summary["eligible"] and not private and "keys" in detail:
                    fact.update(key=detail["keys"][index], copyable=True)
                else:
                    fact["reason"] = _readonly_reason(detail["field"], private)
                member["differences"].append(fact)


def _ranked_ids(rows):
    """Rank the whole visible catalogue before pagination, retaining only IDs between batches."""
    ranked = []
    for proposal in rows.iterator(chunk_size=100):
        summary = service.proposal_summary(proposal)
        count = summary["total_difference_count"]
        ranked.append((not summary["perfect"], count if count is not None else float("inf"), proposal.pk))
    ranked.sort()
    return [pk for _, _, pk in ranked]


def _queue_key(request, scan):
    scope = f"group-{scan.workgroup_id}" if scan.workgroup_id else f"scan-{scan.pk}"
    return f"duplicate-order:{request.user.pk}:{scope}"


def _proposal_page(rows, number, queue_key=None):
    ids = _ranked_ids(rows)
    if queue_key:
        cache.set(queue_key, ids, timeout=1800)
    page = Paginator(ids, 20).get_page(number)
    ids = list(page.object_list)
    by_id = {proposal.pk: proposal for proposal in rows.filter(pk__in=ids)}
    page.object_list = [by_id[pk] for pk in ids if pk in by_id]
    _describe_proposals(page)
    return page


def _processing_summary(total, ready, errors):
    """Build disjoint compact-ring segments, also for empty or concurrently changing imports."""
    ready = min(max(ready, 0), total)
    errors = min(max(errors, 0), total - ready)
    ready_percent = 100 * ready / total if total else 0
    error_percent = 100 * errors / total if total else 0
    return {
        "total": total,
        "ready": ready,
        "errors": errors,
        "pending": total - ready - errors,
        "ready_dash": f"{ready_percent:.3f} {100 - ready_percent:.3f}",
        "error_dash": f"{error_percent:.3f} {100 - error_percent:.3f}",
        "error_offset": f"{-ready_percent:.3f}",
        "label": f"{100 * ready // total}%" if total else "—",
    }


@login_required
@require_GET
def duplicate_list(request):
    """Show the whole group's persistent catalogue, without per-file launch controls."""
    user = request.user.caiduser
    if not user.workgroup_id:
        raise PermissionDenied("Select a working group first")
    hashes.recover_group(user.workgroup_id)
    media = hashes.group_media(user.workgroup_id)
    scan = models.DuplicateScan.objects.filter(workgroup_id=user.workgroup_id, purpose="exact").order_by("-pk").first()
    status = _status(request)
    page = _proposal_page(
        _visible_proposals(request, scan, status),
        request.GET.get("page"),
        _queue_key(request, scan) if scan and status == "pending" else None,
    )
    _catalogue_differences(page, request.session.get("private_mode", False), status)
    schedule = models.DuplicateHashSchedule.objects.filter(workgroup_id=user.workgroup_id).first()
    batch = (
        schedule.active_scan.hash_batches.filter(status="queued").first()
        if schedule and schedule.active_scan_id
        else None
    )
    progress = hashes.batch_progress(batch) if batch else None
    if progress and not progress["active"]:
        progress = None
    ready = Q(hash_status="ready", hash_version=hashes.HASH_VERSION)
    failed = Q(hash_status="error")
    limited = ready & ~Q(hash_message="")
    counts = media.aggregate(
        total=Count("pk"),
        ready=Count("pk", filter=ready),
        errors=Count("pk", filter=failed),
        limited=Count("pk", filter=limited),
    )
    total, hashed, errors = counts["total"], counts["ready"], counts["errors"]
    copies = (
        models.DuplicateScan.objects.filter(workgroup_id=user.workgroup_id, purpose="copies").order_by("-pk").first()
    )
    stats = _processing_summary(total, hashed, errors)
    stats["limited"] = counts["limited"]
    stats["issue_count"] = errors + counts["limited"]
    issues = media.filter(failed | limited).only("original_filename", "hash_message", "hash_status").order_by(
        "hash_status", "pk"
    )[:50]
    return render(
        request,
        "caidapp/duplicates.html",
        {
            "workgroup": user.workgroup,
            "can_force": user.workgroup_admin,
            "can_check": user.can_edit("other"),
            "scan": scan,
            "schedule": schedule,
            "worker_progress": progress,
            "delivery_message": batch.message if batch else "",
            "total": total,
            "hashed": hashed,
            "errors": errors,
            "summary_stats": stats,
            "issues": issues,
            "page_obj": page,
            "status_filter": status,
            "copies": copies,
            "pending": bool(schedule and (schedule.task_id or schedule.active_scan_id)) or bool(
                copies and copies.status == "queued"
            ),
            "can_review": user.can_edit("other"),
        },
    )


@login_required
@require_GET
def duplicate_job(request, run_uuid):
    """Preserve read-only task history for the retired multi-group workflow."""
    user = request.user.caiduser
    run = get_object_or_404(
        models.TaskRun, uuid=run_uuid, kind__in=jobs.KINDS, requested_by=user, workgroup_id=user.workgroup_id
    )
    return render(request, "caidapp/duplicate_job.html", {"run": run})


@login_required
@require_POST
def scan_start(request):
    """Request group-wide exact hashing; only group administrators can force a recalculation."""
    if not request.user.caiduser.can_edit("other"):
        raise PermissionDenied
    is_json = request.content_type == "application/json"
    try:
        data = json.loads(request.body) if is_json else request.POST
        if "mediafile_ids" in data or "include_crops" in data:
            raise ValueError("Exact duplicate detection always checks the whole workgroup")
        force = data.get("force", False)
        if not isinstance(force, bool):
            force = force == "on"
        schedule = hashes.request_hashes(request.user.caiduser, force=force)
    except (ValueError, TypeError, AttributeError, OSError) as exc:
        return JsonResponse({"error": str(exc)}, status=400) if is_json else HttpResponseBadRequest(str(exc))
    url = reverse("caidapp:duplicates")
    if is_json:
        return JsonResponse(
            {
                "url": url,
                "status": "scheduled" if schedule else "current",
                "workgroup_id": request.user.caiduser.workgroup_id,
            },
            status=202,
        )
    return redirect(url)


@login_required
@require_GET
def scan_detail(request, scan_uuid):
    """List groups and pairs, with pagination and durable status filters."""
    scan = _scan(request, scan_uuid)
    if scan.purpose in {"exact", "copies"}:
        hashes.recover_group(scan.workgroup_id)
        scan.refresh_from_db()
    else:
        service.refresh_scan(scan)
    status = _status(request)
    proposals = _visible_proposals(request, scan, status)
    page = _proposal_page(proposals, request.GET.get("page"))
    _catalogue_differences(page, request.session.get("private_mode", False), status, scan)
    accessible = set(models.MediaFile.objects.for_user(request.user.caiduser).values_list("pk", flat=True))
    return render(
        request,
        "caidapp/duplicate_scan.html",
        {
            "scan": scan,
            "page_obj": page,
            "status_filter": status,
            "can_review": bool(scan.workgroup_id and request.user.caiduser.can_edit("other")),
            "issues": [
                item
                for item in scan.items
                if item["id"] in accessible and (item.get("error") or item.get("pixel_error"))
            ],
        },
    )


@login_required
@require_GET
def scan_status(request, scan_uuid):
    """Return a small API status without exposing filesystem paths or inaccessible items."""
    scan = _scan(request, scan_uuid)
    if scan.purpose in {"exact", "copies"}:
        hashes.recover_group(scan.workgroup_id)
        scan.refresh_from_db()
    else:
        service.refresh_scan(scan)
    return JsonResponse(
        {
            "uuid": str(scan.uuid),
            "status": scan.status,
            "message": scan.message,
            "algorithm": scan.algorithm,
            "total": scan.total,
            "processed": scan.processed,
            "failed": scan.failed_count,
            "skipped": scan.skipped,
            "proposals": _visible_proposals(request, scan, "all").count(),
        }
    )


@login_required
@require_GET
def scan_matches(request, scan_uuid):
    """Return paginated authorized proposals with immutable IDs for deleted members."""
    scan = _scan(request, scan_uuid)
    if scan.purpose in {"exact", "copies"}:
        hashes.recover_group(scan.workgroup_id)
        scan.refresh_from_db()
    else:
        service.refresh_scan(scan)
    rows = _visible_proposals(request, scan, request.GET.get("status", "pending"))
    if request.GET.get("type") in KIND_LABELS:
        rows = rows.filter(kind=request.GET["type"])
    page = _proposal_page(rows, request.GET.get("page"))
    return JsonResponse(
        {
            "count": page.paginator.count,
            "page": page.number,
            "results": [
                {
                    "uuid": str(row.uuid),
                    "kind": row.kind,
                    "status": row.status,
                    "metadata_difference_count": row.summary["total_difference_count"],
                    "difference_details": row.summary["warnings"] + row.summary["extra_differences"],
                    "perfect_metadata_match": row.summary["perfect"],
                    "suggested_keep_id": row.summary["keep_id"],
                    "evidence": row.evidence,
                    "members": [
                        {
                            "id": member.original_id,
                            "exists": member.mediafile_id is not None,
                            "name": member.snapshot.get("name", ""),
                            "size": member.snapshot.get("size"),
                        }
                        for member in row.members.all()
                    ],
                    "review_url": reverse("caidapp:duplicate_review", args=[row.uuid]),
                }
                for row in page
            ],
        }
    )


def _review_navigation(request, proposal):
    """Reuse the list order, checking live access and membership on every visit."""
    if proposal.status != "pending":
        return {}
    rows = _visible_proposals(request, proposal.scan, "pending")
    visible = dict(rows.values_list("pk", "uuid"))
    if proposal.pk not in visible:
        return {}
    key = _queue_key(request, proposal.scan)
    order = cache.get(key)
    if order is None or visible.keys() - set(order):
        order = _ranked_ids(rows)
        cache.set(key, order, timeout=1800)
    ids = [pk for pk in order if pk in visible]
    if proposal.pk not in ids:
        return {}
    index = ids.index(proposal.pk)
    return {
        "position": index + 1,
        "total": len(ids),
        "previous": visible[ids[index - 1]] if index else None,
        "following": visible[ids[index + 1]] if index + 1 < len(ids) else None,
        "page": index // 20 + 1,
    }


def _next_proposal(request, scan, kept_id=None):
    rows = _visible_proposals(request, scan, "pending")
    next_row = rows.filter(members__mediafile_id=kept_id).first() if kept_id else None
    if next_row is None and request.POST.get("following"):
        try:
            candidate = UUID(request.POST["following"])
        except ValueError:
            pass
        else:
            next_row = rows.filter(uuid=candidate).first()
    if next_row is None:
        next_page = _proposal_page(rows, 1)
        next_row = next_page[0] if next_page else None
    if next_row:
        url = reverse("caidapp:duplicate_review", args=[next_row.uuid])
        if kept_id and next_row.members.filter(mediafile_id=kept_id).exists():
            url += f"?keep={kept_id}"
        return redirect(url)
    if scan.workgroup_id:
        return redirect("caidapp:duplicates")
    return redirect("caidapp:duplicate_scan", scan_uuid=scan.uuid)


def _check_private_choices(take):
    if not isinstance(take, dict) or any(
        field in {"location", "locality"} or field.startswith("source_") for field in take
    ):
        raise ValueError("Location and source metadata choices are hidden in private mode.")


@login_required
@require_http_methods(["GET", "POST"])
def review(request, proposal_uuid):
    """Review directional deletion with explicit retained-file edits and no observation transfers."""
    proposal = _proposal(request, proposal_uuid)
    is_json = request.content_type == "application/json"
    if request.method == "POST":
        if not request.user.caiduser.can_edit("other"):
            raise PermissionDenied
        try:
            data = json.loads(request.body) if is_json else request.POST
            if is_json and not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            if data.get("action") == "dismiss":
                service.dismiss_proposal(proposal.pk, request.user.caiduser)
                kept_id = None
            else:
                if "choices" in data or any(key.startswith("choice_") for key in data):
                    raise ValueError("Metadata merging is no longer used. Reload the deletion preview.")
                edits = (
                    data.get("edits", {})
                    if is_json
                    else {
                        "take": {
                            field.removeprefix("take_"): int(value)
                            for field, value in data.items()
                            if field.startswith("take_") and value
                        }
                    }
                )
                if not is_json and data.get("note_source"):
                    edits["take"]["note"] = int(data["note_source"])
                elif not is_json and "note" in data:
                    edits["note"] = data["note"]
                if request.session.get("private_mode") and isinstance(edits, dict):
                    _check_private_choices(edits.get("take", {}))
                kept_id = service.apply_merge(proposal.pk, request.user.caiduser, data.get("token", ""), edits)
            if is_json:
                return JsonResponse({"status": "ok", "kept_id": kept_id})
            messages.success(
                request,
                (
                    "Group dismissed. All files were kept. You can undo this in Review history."
                    if kept_id is None
                    else "Duplicates removed. The selected media file was kept."
                ),
            )
            if kept_id is None and data.get("return_list"):
                scan_url = reverse("caidapp:duplicate_scan", args=[proposal.scan.uuid])
                name = "caidapp:duplicate_scan" if data["return_list"] == scan_url else "caidapp:duplicates"
                return redirect(
                    reverse(
                        name,
                        args=[proposal.scan.uuid] if name == "caidapp:duplicate_scan" else None,
                        query={"page": data.get("page", 1), "status": data.get("status", "pending")},
                    )
                )
            return _next_proposal(request, proposal.scan, kept_id)
        except (ValueError, TypeError, KeyError, signing.BadSignature, OSError) as exc:
            if is_json:
                return JsonResponse({"error": str(exc)}, status=409)
            messages.error(request, str(exc))
            return redirect(request.get_full_path())
    members = service.proposal_media(proposal, request.user.caiduser)
    plan, token, error = None, "", ""
    keep_id, remove_ids = None, []
    transfers = []
    try:
        if proposal.status == "pending" and len(members) >= 2:
            preferred = service.preferred_media(members, proposal)
            keep_id = int(request.GET.get("keep", preferred.pk))
            # Explicit subset links and legacy API clients retain their original scope.
            if "subset" in request.GET:
                remove_ids = [int(key) for key in request.GET.getlist("remove")]
            elif proposal.scan.purpose == "copies":
                remove_ids = [
                    next(
                        a if b == keep_id else b
                        for pair in proposal.evidence["pairs"]
                        for a, b in [(pair["mediafile_id_a"], pair["mediafile_id_b"])]
                        if keep_id in (a, b)
                    )
                ]
            elif proposal.kind in {"byte_exact", "pixel_exact"} and (
                request.GET.get("format") != "json" or request.GET.get("group") == "1"
            ):
                remove_ids = [media.pk for media in members if media.pk != keep_id]
            else:
                remove_ids = [next(media.pk for media in members if media.pk != keep_id)]
            plan = service.build_plan(proposal, request.user.caiduser, keep_id, remove_ids)
            take = {
                name.removeprefix("take_"): int(value)
                for name, value in request.GET.items() if name.startswith("take_") and value
            }
            if request.session.get("private_mode"):
                _check_private_choices(take)
                plan["transfer_options"] = [
                    option for option in plan["transfer_options"]
                    if not option["field"].startswith("source_") and option["field"] not in {"location", "locality"}
                ]
            transfers = service.selected_transfers(plan, take)
            token = service.preview_token(proposal, request.user.caiduser, plan)
    except (ValueError, KeyError, OSError, StopIteration) as exc:
        plan = None
        error = str(exc)
    if request.GET.get("format") == "json":
        fields = ("keep_id", "remove_ids", "total_difference_count")
        if request.GET.get("group") != "1":
            fields += ("warnings", "transfer_options")
        return JsonResponse(
            {
                "uuid": str(proposal.uuid),
                "status": proposal.status,
                "kind": proposal.kind,
                "error": error,
                "token": token,
                "transfers": transfers,
                "plan": {key: plan[key] for key in fields} if plan else None,
            }
        )
    by_id = {media.pk: media for media in members}
    # Match the catalogue order even when the user changes which file to keep.
    chosen = [by_id[key] for key in [*plan["remove_ids"], keep_id]] if plan else []
    selected_ids = {media.pk for media in chosen}
    cards = []
    positions = {key: index for index, key in enumerate(proposal.members.values_list("mediafile_id", flat=True))}
    display_members = sorted(members, key=lambda media: positions.get(media.pk, len(positions)))
    private = request.session.get("private_mode", False)
    file_numbers = {media.pk: index for index, media in enumerate(display_members, 1)}
    chosen_fields = {choice["field"]: choice["source_id"] for choice in transfers}
    sources = {}
    if plan:
        for option in plan["transfer_options"]:
            field = option["field"]
            if private and field in {"location", "locality"}:
                continue
            sources.setdefault(field, {keep_id}).add(option["source_id"])
    has_coordinates = any(media.location for media in display_members)
    for media in display_members:
        role = "candidate"
        if media.pk in selected_ids:
            role = "keep" if media.pk == keep_id else "delete"
        real = [obs for obs in media.observations.all() if not obs.is_no_detection_placeholder]
        differences = (
            {warning["field"]: warning["label"] for warning in plan["warnings"]}
            if media.pk in selected_ids else {}
        )
        facts = []
        for field, label, value in _media_facts(media, real, private):
            if field == "location" and not has_coordinates:
                continue
            facts.append(
                {
                    "field": field,
                    "label": label,
                    "value": value,
                    "different": field in differences,
                    "warning": differences.get(field),
                    "selectable": media.pk in sources.get(field, ()),
                    "selected": media.pk == chosen_fields.get(field, keep_id),
                    "manual": field in {"identities", "taxa"} and field in differences and field not in sources,
                }
            )
        cards.append(
            {
                "media": media,
                "role": role,
                **_image_details(proposal, media, selected_ids),
                "facts": facts,
                "boxes": _observation_boxes(real),
            }
        )
    # Distinct identities can have identical display names.
    if len(cards) > 1:
        for column in zip(*(card["facts"] for card in cards)):
            if any(fact["different"] for fact in column) or len({fact["value"] for fact in column}) > 1:
                for fact in column:
                    fact["different"] = True

    group_warnings = []
    if plan:
        for detail in _review_details(plan, display_members, _predicted_names(display_members), private):
            if not detail["cells"]:
                group_warnings.append(detail["label"])
                continue
            for card, value in zip(cards, detail["cells"]):
                card["facts"].append({
                    "field": detail["field"],
                    "label": detail["label"],
                    "value": value,
                    "different": True,
                    "selectable": card["media"].pk in sources.get(detail["field"], ()),
                    "selected": card["media"].pk == chosen_fields.get(detail["field"], keep_id),
                })
    if plan:
        kept_facts = next(card["facts"] for card in cards if card["role"] == "keep")
        for card in cards:
            for fact, original in zip(card["facts"], kept_facts):
                if fact["selectable"] or not fact["different"]:
                    continue
                field = fact["field"]
                if card["role"] == "candidate":
                    fact["reason"] = "Outside selection"
                elif field in sources and fact["value"] == original["value"]:
                    fact["reason"] = "Same as kept file"
                elif field in service.TRANSFER_LABELS and not fact["value"] and not (
                    private and field in {"location", "locality"}
                ):
                    fact["reason"] = "No value to copy"
                else:
                    fact["reason"] = _readonly_reason(field, private)
    for card in cards:
        card["facts"].sort(key=lambda fact: not fact["different"])

    queue = _review_navigation(request, proposal)
    origin = {"status": _status(request) if "status" in request.GET else proposal.status}
    page = request.GET.get("page", "")
    origin["page"] = page if page.isdecimal() and len(page) <= 9 else queue.get("page", 1)
    scan_id = None if proposal.scan.workgroup_id else proposal.scan.uuid
    if proposal.scan.workgroup_id and request.GET.get("scan"):
        try:
            candidate = UUID(request.GET["scan"])
        except ValueError:
            pass
        else:
            if models.DuplicateScan.objects.filter(uuid=candidate, workgroup_id=proposal.scan.workgroup_id).exists():
                scan_id = candidate
    back_url = reverse(
        "caidapp:duplicate_scan" if scan_id else "caidapp:duplicates",
        args=[scan_id] if scan_id else None,
        query=origin,
        fragment=f"group-{proposal.uuid}",
    )
    if scan_id:
        origin["scan"] = scan_id
    pair_links = []
    if proposal.scan.purpose == "copies" and len(members) > 2 and plan:
        for pair in proposal.evidence["pairs"]:
            a, b = pair["mediafile_id_a"], pair["mediafile_id_b"]
            if b == preferred.pk or (a != preferred.pk and b == pair["source_mediafile_id"]):
                a, b = b, a
            pair_links.append(
                {
                    "first": file_numbers[a],
                    "second": file_numbers[b],
                    "active": {a, b} == selected_ids,
                    "url": reverse(
                        "caidapp:duplicate_review",
                        args=[proposal.uuid],
                        query={**origin, "keep": a, "subset": 1, "remove": b},
                    ),
                }
            )
    swap_url = ""
    if plan:
        for card in cards:
            if card["role"] != "delete":
                continue
            target = card["media"].pk
            query = {**origin, "keep": target}
            if "subset" in request.GET or len(remove_ids) == 1:
                query.update(subset=1, remove=sorted(selected_ids - {target}))
            card["keep_url"] = reverse("caidapp:duplicate_review", args=[proposal.uuid], query=query)
            if len(remove_ids) == 1:
                swap_url = card["keep_url"]
    return render(
        request,
        "caidapp/duplicate_review.html",
        {
            "proposal": proposal,
            "queue": queue,
            "back_url": back_url,
            "queue_query": urlencode({"scan": scan_id}) if scan_id else "",
            "group_warnings": group_warnings,
            "manual_edit": any(fact.get("manual") for card in cards for fact in card["facts"]),
            "can_review": request.user.caiduser.can_edit("other"),
            "members": cards,
            "all_members": members,
            "pair_links": pair_links,
            "keep_number": file_numbers.get(keep_id),
            "metadata_choices": bool(sources),
            "note_source": by_id.get(chosen_fields.get("note", keep_id)),
            "identity_merges": service.identity_merge_candidates(proposal, chosen),
            "plan": plan,
            "token": token,
            "error": error,
            "swap_url": swap_url,
            "selected_keep": keep_id,
            "evidence_json": proposal.evidence,
            "bbox_data": {card["media"].pk: card["boxes"] for card in cards},
            "kind_label": KIND_LABELS.get(proposal.kind, proposal.kind),
        },
    )
