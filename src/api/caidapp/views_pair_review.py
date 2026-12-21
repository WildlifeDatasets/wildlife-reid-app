"""Private, observation-level pair annotation without assigning identities."""

import csv

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db import transaction
from django.http import HttpResponse, HttpResponseBadRequest, HttpResponseForbidden, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_http_methods

from . import pair_review, workflow_selection
from .models import EmbeddingProfile, MediaFile, ObservationEmbedding, ObservationPairAnnotation, WorkflowSelection


@transaction.atomic
def start_review(request, selected):
    """Start pair annotation for the selected real observations in images."""
    if not request.user.caiduser.can_edit("identity"):
        return HttpResponseForbidden()
    rows = dict(pair_review.eligible(selected).values_list("pk", "mediafile_id"))
    if len(rows) < 2:
        messages.warning(request, "Select at least two real observations in images to annotate pairs.")
        return redirect(request.get_full_path())
    selection = workflow_selection.create(
        request,
        "pair_review",
        rows.values(),
        request.get_full_path(),
        observations=sorted(rows),
        skipped=selected.count() - len(rows),
        lifetime=pair_review.LIFETIME,
        scalable=request.POST.get("btnAnnotatePairs") == "large",
    )
    if len(rows) > 2:
        pair_review.enqueue(selection)
    return redirect(f"{reverse('caidapp:pair_review')}?selection={selection.pk}")


def _history(request, member):
    sessions = WorkflowSelection.objects.filter(
        owner=member,
        workgroup_id=member.workgroup_id,
        kind="pair_review",
        expires_at__gt=timezone.now(),
        payload__has_key="job",
    ).order_by("-expires_at")
    page = Paginator(sessions, 20).get_page(request.GET.get("page"))
    return render(request, "caidapp/pair_review_history.html", {"page": page})


def _csv(answers, observations):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="pair_annotations.csv"'
    writer = csv.writer(response)
    writer.writerow(["uuid1", "uuid2", "decision", "updated_at"])
    for answer in answers:
        a, b = answer.left_id, answer.right_id
        writer.writerow(
            [
                observations[a].uuid,
                observations[b].uuid,
                answer.decision,
                answer.updated_at.isoformat(),
            ]
        )
    return response


@login_required
@require_http_methods(["GET", "POST"])
@transaction.atomic
def review(request):
    """Show the next pair to annotate and store the member's decision."""
    member = request.user.caiduser
    if not member.can_edit("identity"):
        return HttpResponseForbidden()
    if request.method == "GET" and "history" in request.GET:
        return _history(request, member)
    selection = workflow_selection.resolve(request, "pair_review", lock=request.method == "POST")
    if not selection:
        messages.warning(
            request,
            "Select the observations again to resume. Saved annotations are retained.",
        )
        return redirect("caidapp:observations")
    payload = selection.payload
    ids = payload["observations"]
    url = f"{reverse('caidapp:pair_review')}?selection={selection.pk}"
    job = payload.get("job", {})
    status = job.get("status")
    busy = status in {"queued", "running"}
    retryable = not busy or timezone.now().timestamp() - job["started"] > 900
    if request.method == "GET" and "status" in request.GET:
        response = JsonResponse({"busy": busy, "retryable": retryable})
        response["Cache-Control"] = "private, no-store"
        return response
    if len(ids) > 2 and request.method == "POST" and "retry" in request.POST:
        if retryable and job.get("token", "") == request.POST["retry"]:
            pair_review.enqueue(selection)
        return redirect(url)
    if busy and request.GET.get("download") != "1":
        if request.method == "POST":
            return redirect(url)
        return render(
            request,
            "caidapp/pair_review_wait.html",
            {
                "review_url": url,
                "return_url": payload["return_url"],
                "count": len(ids),
                "job": job,
                "retryable": retryable,
                "busy": True,
            },
        )

    try:
        lock_pair = job.get("pair") if len(ids) > 2 else ids
        if request.method == "POST" and request.GET.get("revise") == "1":
            lock_pair = ids
        observations, answers, signature = pair_review.inputs(
            member, payload, lock_pair=lock_pair if request.method == "POST" else ()
        )
    except pair_review.ChangedSelection:
        messages.warning(request, "The observations changed or are unavailable. Select them again.")
        return redirect("caidapp:observations")
    if request.method == "GET" and request.GET.get("download") == "1":
        return _csv(answers, observations)

    profile = None
    groups = {}
    group_page = None
    if len(ids) > 2:
        if status == "ready" and (
            signature != job["signature"]
            or ObservationEmbedding.objects.filter(pk__in=job["records"]).count() != len(ids)
        ):
            status = "stale"
        if status != "ready":
            return render(
                request,
                "caidapp/pair_review_wait.html",
                {
                    "review_url": url,
                    "return_url": payload["return_url"],
                    "count": len(ids),
                    "job": job,
                    "ids": ids,
                    "missing": status == "missing",
                    "reviewed": len(answers),
                },
            )
        profile = EmbeddingProfile.objects.get(pk=job["profile"])
        pair = tuple(job["pair"]) if job["pair"] else None
        for pk, label in zip(ids, job["labels"], strict=True):
            groups.setdefault(label, []).append(observations[pk])
        if request.method == "GET" and request.GET.get("download") == "groups":
            response = HttpResponse(content_type="text/csv")
            response["Content-Disposition"] = 'attachment; filename="proposed_groups.csv"'
            writer = csv.writer(response)
            writer.writerow(["observation_uuid", "proposed_group", "profile_uuid"])
            for index, group in enumerate(groups.values(), 1):
                for observation in group:
                    writer.writerow([observation.uuid, index, profile.uuid])
            return response
        # Page observations, including when a single group spans multiple pages.
        ordered = []
        for number, group in enumerate(groups.values(), 1):
            for obs in group:
                obs.group_number = number
                ordered.append(obs)
        group_page = Paginator(ordered, 48).get_page(request.GET.get("page"))
        media = MediaFile.objects.in_bulk({obs.mediafile_id for obs in group_page})
        for obs in group_page:
            obs.mediafile = media[obs.mediafile_id]
    else:
        pair = None if answers else tuple(ids)
    last = answers[-1] if answers else None
    revise = request.GET.get("revise") == "1"
    if revise:
        pair = (last.left_id, last.right_id) if last else None
    items = [observations[pk] for pk in pair] if pair else []
    version = pair_review.version(member, *items) if pair else ""
    prior = [row for row in answers if (row.left_id, row.right_id) == pair]
    # The engine may request a contested pair again. Bind the form to this
    # specific request so a resubmitted answer never counts as a second vote.
    state = last.updated_at.isoformat() if last else ""
    pair_key = f"{pair[0]}:{pair[1]}:{version}:{state}:{revise}:{job.get('token', '')}" if pair else ""
    if request.method == "POST":
        decision = request.POST.get("decision")
        if decision not in ObservationPairAnnotation.Decision.values:
            return HttpResponseBadRequest("Choose a valid decision.")
        if not pair or request.POST.get("pair") != pair_key:
            messages.warning(
                request,
                "This pair changed. Check the displayed observations before answering.",
            )
            return redirect(url)
        if revise:
            last.decision = decision
            last.save(update_fields=["decision", "updated_at"])
        else:
            ObservationPairAnnotation.objects.create(
                reviewer=member,
                workgroup_id=member.workgroup_id,
                left=items[0],
                right=items[1],
                input_version=version,
                decision=decision,
                attempt=prior[-1].attempt + 1 if prior else 1,
            )
        if profile:
            pair_review.enqueue(selection)
        return redirect(url)

    for item in items:
        item.source = item.mediafile.image_file or item.mediafile.mediafile
        if item.bbox_x_center is not None:
            item.box = [
                item.bbox_x_center,
                item.bbox_y_center,
                item.bbox_width,
                item.bbox_height,
            ]
    return render(
        request,
        "caidapp/pair_review.html",
        {
            "items": items,
            "pair_key": pair_key,
            "reviewed": len(answers),
            "ids": ids,
            "groups": groups.values(),
            "profile": profile,
            "group_page": group_page,
            "scalable": payload.get("scalable"),
            "unresolved": job.get("unresolved"),
            "decisions": ObservationPairAnnotation.Decision.choices,
            "previous": last if revise else None,
            "repeat": bool(prior) and not revise,
            "review_url": url,
            "return_url": payload["return_url"],
            "skipped": payload["skipped"],
        },
    )
