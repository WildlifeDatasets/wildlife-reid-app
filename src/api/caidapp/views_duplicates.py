"""Duplicate suggestion list, merge previews, and authenticated API endpoints."""

import json
import math
from uuid import UUID

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core import signing
from django.core.cache import cache
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db.models import Q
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
    "reference_exact": "Identical reference frames (videos may differ)",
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
            "members__mediafile__album_set",
            "members__mediafile__cover",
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


def _review_details(plan, display_members):
    """Align technical differences with the displayed files, even when the keeper changes."""
    predicted_ids = {
        obs.predicted_taxon_id
        for media in plan["members"]
        for obs in media.observations.all()
        if obs.predicted_taxon_id
    }
    predicted_taxa = dict(models.Taxon.objects.filter(pk__in=predicted_ids).values_list("pk", "name"))
    details = []
    for difference in plan["extra_differences"]:
        field = difference["field"]
        label = {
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
        details.append({"label": label, "cells": [cells.get(m.pk, "—") for m in display_members] if cells else []})
    return details


def _describe_proposals(page):
    for proposal in page:
        proposal.kind_label = KIND_LABELS.get(proposal.kind, proposal.kind)
        summary = proposal.summary = service.proposal_summary(proposal)
        live = [member for member in summary["members"] if member["media"]]
        summary["remove_count"] = len(live) - 1
        for member in live:
            real = [obs for obs in member["media"].observations.all() if not obs.is_no_detection_placeholder]
            member["boxes"] = json.dumps(_observation_boxes(real))
        proposal.identity_merges = service.identity_merge_candidates(proposal)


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
        "label": f"{round(ready_percent)}%" if total else "—",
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
    scan = models.DuplicateScan.objects.filter(workgroup_id=user.workgroup_id).order_by("-pk").first()
    status = request.GET.get("status", "pending")
    page = _proposal_page(
        _visible_proposals(request, scan, status),
        request.GET.get("page"),
        _queue_key(request, scan) if scan and status == "pending" else None,
    )
    schedule = models.DuplicateHashSchedule.objects.filter(workgroup_id=user.workgroup_id).first()
    batch = (
        schedule.active_scan.hash_batches.filter(status="queued").first()
        if schedule and schedule.active_scan_id
        else None
    )
    progress = hashes.batch_progress(batch) if batch else None
    if progress and not progress["active"]:
        progress = None
    total = media.count()
    hashed = media.filter(hash_status="ready", hash_version=hashes.HASH_VERSION).count()
    errors = media.filter(hash_status="error").count()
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
            "summary_stats": _processing_summary(total, hashed, errors),
            "issues": media.exclude(hash_message="").order_by("pk")[:50],
            "page_obj": page,
            "status_filter": status,
            "pending": bool(schedule and (schedule.task_id or schedule.active_scan_id)),
            "bulk_allowed": user.can_edit("other"),
            "duplicate_jobs": models.TaskRun.objects.filter(
                requested_by=user, workgroup_id=user.workgroup_id, kind__in=jobs.KINDS
            )
            .defer("model_snapshot", "result")
            .order_by("-pk")[:5],
        },
    )


@login_required
@require_POST
def bulk_review(request):
    """Preview explicit group selections or perfect matches; only a signed confirmation deletes."""
    user = request.user.caiduser
    if not user.workgroup_id:
        raise PermissionDenied("Select a working group first")
    if not user.can_edit("other"):
        raise PermissionDenied
    try:
        if request.POST.get("action") == "apply":
            run = jobs.start_removal(user, request.POST.get("token", ""))
        else:
            selected = None if request.POST.get("action") == "perfect" else request.POST.getlist("proposals")
            run = jobs.start_preview(user, selected)
        return redirect("caidapp:duplicate_job", run_uuid=run.uuid)
    except (ValueError, TypeError, KeyError, signing.BadSignature, OSError) as exc:
        messages.error(request, str(exc))
        return redirect("caidapp:duplicates")


def _duplicate_job(request, run_uuid):
    user = request.user.caiduser
    return get_object_or_404(
        models.TaskRun, uuid=run_uuid, kind__in=jobs.KINDS, requested_by=user, workgroup_id=user.workgroup_id
    )


@login_required
@require_GET
def duplicate_job(request, run_uuid):
    """A short, reconnectable status request never performs hashing or deletion."""
    run = _duplicate_job(request, run_uuid)
    if run.status == "queued":
        jobs.retry_delivery(run)
        run.refresh_from_db()
    if request.GET.get("format") == "json":
        return JsonResponse(
            {
                "uuid": str(run.uuid),
                "kind": run.kind,
                "status": run.status,
                "message": run.message,
                "removed": run.result.get("removed"),
                "ready_to_review": run.kind == "duplicate_preview" and run.status == "succeeded",
            }
        )
    if run.kind == "duplicate_preview" and run.status == "succeeded":
        return render(request, "caidapp/duplicate_bulk_review.html", jobs.preview_context(run, request.user.caiduser))
    return render(
        request,
        "caidapp/duplicate_job.html",
        {
            "run": run,
            "pending": run.status not in jobs.TERMINAL,
            "can_retry": run.status == "queued" or (run.status == "failed" and run.started_at is None),
        },
    )


@login_required
@require_POST
def retry_duplicate_job(request, run_uuid):
    """Retry delivery of a queued task without creating another deletion job."""
    run = _duplicate_job(request, run_uuid)
    jobs.retry_delivery(run)
    return redirect("caidapp:duplicate_job", run_uuid=run.uuid)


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
    if scan.purpose == "exact":
        hashes.recover_group(scan.workgroup_id)
        scan.refresh_from_db()
    else:
        service.refresh_scan(scan)
    status = request.GET.get("status", "pending")
    proposals = _visible_proposals(request, scan, status)
    page = _proposal_page(proposals, request.GET.get("page"))
    accessible = set(models.MediaFile.objects.for_user(request.user.caiduser).values_list("pk", flat=True))
    return render(
        request,
        "caidapp/duplicate_scan.html",
        {
            "scan": scan,
            "page_obj": page,
            "status_filter": status,
            "bulk_allowed": bool(scan.workgroup_id and request.user.caiduser.can_edit("other")),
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
    if scan.purpose == "exact":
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
    if scan.purpose == "exact":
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
        "following": visible[ids[(index + 1) % len(ids)]] if len(ids) > 1 else None,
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
                if not is_json and "note" in data:
                    edits["note"] = data["note"]
                kept_id = service.apply_merge(proposal.pk, request.user.caiduser, data.get("token", ""), edits)
            if is_json:
                return JsonResponse({"status": "ok", "kept_id": kept_id})
            messages.success(
                request,
                (
                    "Proposal dismissed."
                    if kept_id is None
                    else "Duplicates removed. The selected media file was kept."
                ),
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
    try:
        if proposal.status == "pending" and len(members) >= 2:
            preferred = service.preferred_media(members)
            keep_id = int(request.GET.get("keep", preferred.pk))
            # Explicit subset links and legacy API clients retain their original scope.
            if "subset" in request.GET:
                remove_ids = [int(key) for key in request.GET.getlist("remove")]
            elif proposal.kind in {"byte_exact", "pixel_exact"} and (
                request.GET.get("format") != "json" or request.GET.get("group") == "1"
            ):
                remove_ids = [media.pk for media in members if media.pk != keep_id]
            else:
                remove_ids = [next(media.pk for media in members if media.pk != keep_id)]
            plan = service.build_plan(proposal, request.user.caiduser, keep_id, remove_ids)
            token = service.preview_token(proposal, request.user.caiduser, plan)
    except (ValueError, KeyError, OSError, StopIteration) as exc:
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
    if plan:
        for option in plan["transfer_options"]:
            option["file_number"] = file_numbers[option["source_id"]]
    for media in display_members:
        role = "candidate"
        if media.pk in selected_ids:
            role = "keep" if media.pk == keep_id else "delete"
        real = [obs for obs in media.observations.all() if not obs.is_no_detection_placeholder]
        identities = ", ".join(sorted({str(obs.identity) for obs in real if obs.identity_id}))
        taxa = ", ".join(sorted({str(obs.taxon) for obs in real if obs.taxon_id}))
        differences = {warning["field"] for warning in plan["warnings"]} if media.pk in selected_ids else set()
        facts = []
        for field, label, value in [
            ("identities", "Identities", identities or "No assigned identity"),
            ("taxa", "Taxa", taxa or "No taxon"),
            ("captured_at", "Captured", media.captured_at),
            ("locality", "Locality", media.locality.visible_name if private and media.locality else media.locality),
            ("location", "Location", "Hidden" if private else media.location),
            ("sequence", "Sequence", media.sequence),
            ("note", "Note", media.note),
        ]:
            facts.append(
                {
                    "field": field,
                    "label": label,
                    "value": value,
                    "different": field in differences,
                    "options": (
                        [
                            option
                            for option in plan["transfer_options"]
                            if media.pk == keep_id
                            and option["field"] == field
                            and not (private and field in {"location", "locality"})
                        ]
                        if plan
                        else []
                    ),
                    "manual": field in {"identities", "taxa"} and field in differences,
                }
            )
        cards.append(
            {
                "media": media,
                "role": role,
                "facts": facts,
                "boxes": _observation_boxes(real),
            }
        )
    if len(cards) > 2:
        for column in zip(*(card["facts"] for card in cards)):
            if len({fact["value"] for fact in column}) > 1:
                for fact in column:
                    fact["different"] = True

    swap_url = ""
    if plan and len(remove_ids) == 1:
        swap_url = (
            reverse("caidapp:duplicate_review", args=[proposal.uuid])
            + f"?keep={remove_ids[0]}&subset=1&remove={keep_id}"
        )
    return render(
        request,
        "caidapp/duplicate_review.html",
        {
            "proposal": proposal,
            "queue": _review_navigation(request, proposal),
            "can_review": request.user.caiduser.can_edit("other"),
            "members": cards,
            "all_members": members,
            "review_details": _review_details(plan, display_members) if plan else [],
            "keep_number": file_numbers.get(keep_id),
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
