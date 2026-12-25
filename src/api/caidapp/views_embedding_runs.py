"""Start and inspect durable embedding jobs within the current workgroup."""

import uuid

from django.contrib import admin, messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.core.paginator import Paginator
from django.db.models import Q, Value
from django.http import FileResponse, Http404, HttpResponse, HttpResponseForbidden, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from . import (
    admin_runs,
    duplicate_jobs,
    embedding_runs,
    export_runs,
    identification_refresh,
    model_weight_runs,
    models,
    observation_comparisons,
)
from .observation_embeddings import reset_workgroup_embeddings
from .phase_estimates import task_estimate
from .services import note_mention_review
from .services.identity_review import input_version
from .text_format import count_label

STATUS_LABELS = {
    "preparing": "Preparing inputs",
    "queued": "Queued",
    "running": "Processing",
    "finalizing": "Saving results",
    "succeeded": "Completed",
    "partial": "Completed with warnings",
    "failed": "Failed",
    "cancelled": "Stopped",
    "attention": "Status could not be confirmed",
}
TERMINAL_STATUSES = embedding_runs.TERMINAL
ITEM_LABELS = {
    "pending": "Pending",
    "computed": "Embedding saved",
    "cached": "Embedding already existed",
    "stale": "Input changed or was deleted",
    "skipped": "Skipped",
    "failed": "Failed",
    "cancelled": "Stopped",
}


def _runs_for(request):
    """Scope task visibility to the workgroup, requester or installation administrators."""
    member = request.user.caiduser
    workgroup_id = member.workgroup_id
    group_tasks = Q(
        kind__in=("embedding", identification_refresh.KIND, *observation_comparisons.COMPARISON_LABELS),
        workgroup_id=workgroup_id,
    )
    if not workgroup_id:
        group_tasks &= Q(requested_by=member)
    scope = group_tasks | Q(kind="export", requested_by=member)
    if workgroup_id:
        scope |= Q(kind__in=duplicate_jobs.KINDS, requested_by=member, workgroup_id=workgroup_id)
    if model_weight_runs.can_manage(request.user):
        scope |= Q(kind__in=[model_weight_runs.KIND, *admin_runs.OPERATIONS])
    if request.user.is_staff and workgroup_id:
        scope |= Q(kind=note_mention_review.KIND, requested_by=request.user.caiduser, workgroup_id=workgroup_id)
    return models.TaskRun.objects.filter(scope).select_related("artifact", "workgroup")


def _refresh(run):
    """Dispatch status checks without applying embedding lifecycle rules to exports."""
    if run.kind in admin_runs.OPERATIONS:
        return run
    if run.kind == model_weight_runs.KIND:
        return model_weight_runs.refresh(run)
    if run.kind in observation_comparisons.COMPARISON_LABELS:
        return observation_comparisons.refresh(run)
    if run.kind in (identification_refresh.KIND, note_mention_review.KIND, *duplicate_jobs.KINDS):
        return run
    return export_runs.refresh_export(run) if run.kind == "export" else embedding_runs.refresh_run(run)


def _payload(run, include_items=False, *, staff_links=False, item_page=None, manifest_access=False):
    """Add presentation labels and local URLs to the service's public payload."""
    if run.kind in duplicate_jobs.KINDS:
        return {
            "uuid": str(run.uuid),
            "kind": run.kind,
            "status": run.status,
            "status_label": STATUS_LABELS.get(run.status, run.status),
            "is_terminal": run.status in duplicate_jobs.TERMINAL,
            "created_at": run.created_at,
            "operation_label": "Duplicate removal preview" if run.kind == "duplicate_preview" else "Duplicate removal",
            "scope_label": "Workgroup",
            "detail_url": reverse("caidapp:duplicate_job", args=[run.uuid]),
            "message": run.message,
            "result_summary": run.message,
        }
    payload = embedding_runs.serialize_run(run, item_page if item_page is not None else ())
    payload.update(
        status_label=STATUS_LABELS.get(run.status, run.status),
        created_at_display=run.created_at,
        is_terminal=run.status in TERMINAL_STATUSES,
        operation_label="Calculate missing image features" if run.trigger == "backfill" else "Embeddings",
        detail_url=reverse("caidapp:task_detail", kwargs={"run_uuid": run.uuid}),
        status_url=reverse("caidapp:task_status", kwargs={"run_uuid": run.uuid}),
        result_url=reverse("caidapp:task_result", kwargs={"run_uuid": run.uuid}),
    )
    result = payload.get("result") or {}
    if run.kind == note_mention_review.KIND:
        payload.update(
            operation_label="Review identity mentions in notes", scope_label="Workgroup", result_summary=run.message
        )
        return payload
    if run.kind in admin_runs.OPERATIONS:
        payload.update(
            operation_label=admin_runs.OPERATIONS[run.kind].title,
            scope_label=run.workgroup.name if run.workgroup_id else "All workgroups",
            result_summary=run.message,
        )
        return payload
    if run.kind == model_weight_runs.KIND:
        payload.update(
            operation_label="Download model weights",
            scope_label="Installation",
            steps=[
                {
                    "key": key,
                    "label": label,
                    "status_label": STATUS_LABELS[result[key]["status"]],
                    "message": result[key]["message"],
                }
                for key, label in model_weight_runs.WORKERS.items()
            ],
            result_summary=run.message if not include_items else "",
            result={},
        )
        return payload
    if run.kind == identification_refresh.KIND:
        steps = []
        for key, label in identification_refresh.recorded_steps(run.result.get("steps", {})).items():
            entry = result["steps"].get(key)
            if entry is None:
                continue
            detail_url = ""
            progress = None
            analysis_progress = None
            status = entry["status"]
            message = entry.get("message", "")
            if (include_items or status == "running") and entry.get("record_id"):
                if key == "features":
                    child = models.TaskRun.objects.filter(
                        pk=entry["record_id"],
                        workgroup_id=run.workgroup_id,
                        kind="embedding",
                    ).first()
                    if child:
                        detail_url = reverse("caidapp:task_detail", args=[child.uuid])
                        if status == "running":
                            child = embedding_runs.refresh_run(child)
                        progress = embedding_runs.observation_progress(child, embedding_runs.item_counts(child))
                        if status == "failed":
                            failure = embedding_runs.run_diagnostics(child)["failure"]
                            message = (
                                f"{failure['stage_label']} failed. {failure['reason']}" if failure else child.message
                            )
                        elif status == "running" and child.status == "attention":
                            status = "attention"
                            message = child.message
                            payload.update(status=status, status_label=STATUS_LABELS[status], message=message)
                else:
                    if status == "running":
                        analysis_progress = identification_refresh.analysis_progress(
                            key,
                            entry["record_id"],
                            run.workgroup_id,
                        )
                    if include_items and (staff_links or key not in {"outliers", "merges"}):
                        detail_url = _refresh_step_url(key, entry["record_id"], run.workgroup_id)
            if status == "running":
                phase = (progress or {}).get("phase") or analysis_progress or {}
                payload["estimate"] = phase.get("estimate")
                payload["task_estimate"] = task_estimate(run, phase)
            steps.append(
                {
                    "key": key,
                    "label": label,
                    "status_label": STATUS_LABELS.get(status, status.capitalize()),
                    "message": message,
                    "detail_url": detail_url,
                    "observation_progress": progress,
                    "analysis_progress": analysis_progress,
                }
            )
        payload.update(
            operation_label="Refresh identification suggestions",
            scope_label="Workgroup",
            steps=steps,
            result_summary="",
            result={},
        )
        return payload
    if run.kind in observation_comparisons.COMPARISON_LABELS:
        payload.update(
            operation_label=observation_comparisons.COMPARISON_LABELS[run.kind],
            scope_label="Workgroup",
            result_summary=run.message,
            result={},
        )
        return payload
    if run.kind == "export":
        artifact = run.artifact
        try:
            available = (
                run.status == "succeeded"
                and artifact.expires_at is not None
                and artifact.expires_at > timezone.now()
                and export_runs.artifact_path(artifact).is_file()
            )
        except (ValidationError, OSError):
            available = False
        payload.update(
            operation_label=result.get("label", "Export"),
            scope_label=artifact.filename,
            filename=artifact.filename,
            size=artifact.size,
            expires_at=artifact.expires_at.isoformat() if artifact.expires_at else None,
            expires_at_display=artifact.expires_at,
            download_url=reverse("caidapp:task_download", kwargs={"run_uuid": run.uuid}) if available else None,
            result_summary=(
                ("Ready to download" if available else "File is no longer available")
                if run.status == "succeeded"
                else run.message
            ),
            retry_ids=[],
        )
        return payload
    payload["result_summary"] = " · ".join(
        f"{result[key]} {label}"
        for key, label in (
            ("computed", "saved"),
            ("cached", "already existed"),
            ("stale", "changed"),
            ("skipped", "skipped"),
        )
        if result.get(key)
    )
    if run.status == "failed" and not include_items:
        payload["result_summary"] = run.message
    if run.kind == "embedding" and (include_items or run.status in {"running", "finalizing"}):
        payload["observation_progress"] = embedding_runs.observation_progress(run, payload["counts"])
        phase = (payload["observation_progress"] or {}).get("phase") or {}
        payload["estimate"] = phase.get("estimate")
    if run.kind == "embedding":
        payload["task_estimate"] = task_estimate(
            run, (payload.get("observation_progress") or {}).get("phase"), payload["counts"]
        )
    if include_items and run.kind == "embedding":
        payload["diagnostics"] = embedding_runs.run_diagnostics(run)
        if run.manifest_path and (manifest_access or run.status == "attention"):
            try:
                path = embedding_runs.embedding_manifest_path(run)
                payload["diagnostics"]["output_available"] = (
                    path.with_name("output.jsonl").is_file() or path.with_name("output.json").is_file()
                )
                if manifest_access and path.is_file():
                    payload["diagnostics"]["manifest_url"] = reverse("caidapp:task_manifest", args=[run.uuid])
            except (ValueError, OSError):
                pass
    payload["scope_label"] = f"{count_label(sum(payload['counts'].values()), "observation")}"
    if item_page is not None:
        payload["pagination"] = {
            "page": item_page.number,
            "pages": item_page.paginator.num_pages,
            "first": item_page.start_index(),
            "last": item_page.end_index(),
            "count": item_page.paginator.count,
        }
    for item in payload.get("items", []):
        item["status_label"] = ITEM_LABELS.get(item.get("status"), item.get("status", ""))
        item.setdefault("mediafile_label", f"Media file #{item.get('mediafile_id', '')}")
        item["mediafile_url"] = reverse("caidapp:media_file_update", kwargs={"pk": item["mediafile_id"]})
    retry_ids = [
        item["observation_id"]
        for item in payload.get("items", [])
        if item.get("status") not in {"computed", "cached"} and item.get("observation_id")
    ]
    payload["retry_ids"] = (
        list(
            models.AnimalObservation.objects.filter(
                pk__in=retry_ids,
                mediafile__parent__owner__workgroup_id=run.workgroup_id,
                mediafile__media_type="image",
                is_no_detection_placeholder=False,
            ).values_list("pk", flat=True)
        )
        if retry_ids and run.status in TERMINAL_STATUSES
        else []
    )
    if run.kind == "embedding" and run.status in TERMINAL_STATUSES:
        payload["retry_available"] = _retry_observations(run).exists()
    return payload


def _retry_observations(run):
    return models.AnimalObservation.objects.filter(
        pk__in=run.items.exclude(status__in={"computed", "cached"}).values("observation_id_snapshot"),
        mediafile__parent__owner__workgroup_id=run.workgroup_id,
        mediafile__media_type="image",
        is_no_detection_placeholder=False,
    )


def _embedding_page(run, request):
    return Paginator(run.items.order_by("pk"), 1000).get_page(request.GET.get("page"))


def _refresh_step_url(step, record_id, workgroup_id):
    if step in {"unknown", "known"}:
        uuid = (
            models.TaskRun.objects.filter(pk=record_id, workgroup_id=workgroup_id)
            .values_list("uuid", flat=True)
            .first()
        )
        return reverse("caidapp:task_detail", args=[uuid]) if uuid else ""
    if step == "identify":
        return reverse("caidapp:not_identified_mediafiles")
    # The standalone analysis pages still enforce staff access.
    route = {
        "outliers": "caidapp:identification_outlier_suggestions_result",
        "merges": "caidapp:similar_identity_pairs_result",
    }[step]
    return reverse(route, args=[record_id])


@login_required
@require_POST
def embedding_run_start(request):
    """Queue a saved selection or all observations matching the current filter."""
    caiduser = request.user.caiduser
    if not caiduser.workgroup_id:
        return JsonResponse({"message": "Join a workgroup before generating embeddings."}, status=400)
    scope = request.POST.get("scope")
    if scope == "pair_review":
        from .workflow_selection import resolve

        selection = resolve(request, "pair_review")
        if not selection or not caiduser.can_edit("identity"):
            return JsonResponse({"message": "This review selection is no longer available."}, status=403)
    if scope not in {"observations", "mediafiles", "filtered_observations", "pair_review"}:
        return JsonResponse({"message": "Choose a valid embedding scope."}, status=400)
    try:
        ids = []
        if scope == "pair_review":
            ids = selection.payload["observations"]
            scope = "observations"
        elif scope in {"observations", "mediafiles"}:
            ids = sorted({int(value) for value in request.POST.getlist(f"{scope[:-1]}_ids")})
            if not ids or any(value <= 0 for value in ids):
                raise ValueError
        elif request.POST.getlist("observation_ids") or request.POST.getlist("mediafile_ids"):
            # A malformed explicit selection must never expand to the entire workgroup.
            raise ValueError
        request_key = request.POST.get("request_key") or None
        if request_key:
            request_key = str(uuid.UUID(request_key))
    except (ValueError, TypeError):
        return JsonResponse({"message": "Select at least one valid target."}, status=400)
    mediafiles = models.MediaFile.objects.for_user(caiduser).filter(parent__owner__workgroup_id=caiduser.workgroup_id)
    if scope == "filtered_observations":
        from .views import _get_observations_queryset, _parse_int_query_param_or_404

        accessible, observation_filter = _get_observations_queryset(request)
        if not observation_filter.is_valid():
            return JsonResponse(
                {"message": "Correct the observation filters before generating embeddings."}, status=400
            )
        accessible = accessible.filter(mediafile__in=mediafiles)
        sequence_id = _parse_int_query_param_or_404(request.GET.get("sequence"), "sequence id")
        if sequence_id is not None:
            accessible = accessible.filter(mediafile__sequence_id=sequence_id)
        ids = list(accessible.values_list("pk", flat=True))
    elif scope == "observations":
        accessible = models.AnimalObservation.objects.filter(mediafile__in=mediafiles, pk__in=ids)
    else:
        accessible = mediafiles.filter(pk__in=ids)
    if set(accessible.values_list("pk", flat=True)) != set(ids):
        return JsonResponse({"message": "Some selected targets are unavailable or inaccessible."}, status=403)
    try:
        run = embedding_runs.create_embedding_run(
            caiduser.workgroup_id,
            observation_ids=ids if scope != "mediafiles" else None,
            mediafile_ids=ids if scope == "mediafiles" else None,
            requested_by=caiduser,
            trigger="manual",
            request_key=request_key,
        )
    except ValidationError as exc:
        return JsonResponse({"message": "; ".join(exc.messages)}, status=400)
    return JsonResponse(_payload(run), status=202)


@login_required
@require_POST
def manage_workgroup_embeddings(request):
    """Start a workgroup backfill or clear its feature data after confirmation."""
    caiduser = request.user.caiduser
    if not caiduser.workgroup_id or not caiduser.workgroup_admin:
        return HttpResponseForbidden()
    action = request.POST.get("action")
    if action == "stop_refresh":
        try:
            run_uuid = uuid.UUID(request.POST.get("run_uuid", ""))
        except ValueError:
            return HttpResponse(status=400)
        identification_refresh.stop_refresh(caiduser.workgroup_id, run_uuid)
        return redirect("caidapp:dash_identities")
    if action == "refresh":
        try:
            run = identification_refresh.request_refresh(caiduser.workgroup_id, caiduser)
        except ValidationError as exc:
            messages.error(request, exc.message)
        else:
            if request.POST.get("dashboard") != "yes":
                return redirect("caidapp:task_detail", run_uuid=run.uuid)
        if request.POST.get("dashboard") == "yes":
            return redirect("caidapp:dash_identities")
    elif action == "backfill":
        try:
            run = embedding_runs.create_embedding_run(caiduser.workgroup_id, requested_by=caiduser, trigger="backfill")
        except ValidationError as exc:
            messages.error(request, "; ".join(exc.messages))
        else:
            return redirect("caidapp:task_detail", run_uuid=run.uuid)
    elif action == "reset" and request.POST.get("confirm_reset") == "yes":
        count = reset_workgroup_embeddings(caiduser.workgroup_id)
        messages.success(
            request, (
                f"Reset embeddings and ALIKED features in this workgroup. "
                f"Removed {count_label(count, 'feature set')}."
            )
        )
    else:
        messages.error(request, "Confirm the reset before removing feature data.")
    return redirect("caidapp:task_list")


def _task_page(request, state, page_number=None, *, per_page=25, finished_exports_only=False):
    """Page the same visible task sources for the Dashboard and full history."""
    runs = _runs_for(request)
    if state == "active":
        runs = runs.exclude(status__in=TERMINAL_STATUSES)
    elif state == "history":
        runs = runs.filter(status__in=TERMINAL_STATUSES)
    elif state == "downloads":
        runs = runs.filter(kind="export")
        if finished_exports_only:
            runs = runs.filter(status__in=TERMINAL_STATUSES)
    sources = {"task": runs}
    group_id = request.user.caiduser.workgroup_id
    if group_id and state != "downloads":
        sources["identification"] = models.IdentificationRunStatistic.objects.filter(workgroup_id=group_id)
        if request.user.is_staff:
            sources["outliers"] = models.IdentificationOutlierSuggestionResult.objects.filter(workgroup_id=group_id)
            sources["similar"] = models.IdentificationSimilarPairResult.objects.filter(workgroup_id=group_id)
    projections = []
    for kind, queryset in sources.items():
        active = {
            "identification": Q(finished_at__isnull=True),
            "outliers": Q(status__in=["pending", "processing"]),
            "similar": Q(status="processing") | Q(pixel_status="processing"),
        }.get(kind)
        if active is not None and state in {"active", "history"}:
            queryset = queryset.filter(active if state == "active" else ~active)
        projections.append(
            queryset.order_by().annotate(task_type=Value(kind)).values_list("pk", "created_at", "task_type")
        )

    index = projections[0].union(*projections[1:], all=True) if len(projections) > 1 else projections[0]
    page = Paginator(index.order_by("-created_at", "task_type", "-pk"), per_page).get_page(page_number)
    page_rows = list(page)
    records = {
        kind: queryset.in_bulk([pk for pk, _, source in page_rows if source == kind])
        for kind, queryset in sources.items()
    }
    payloads = []
    for pk, _, kind in page_rows:
        run = records[kind].get(pk)
        if run is None:
            continue
        if kind == "task":
            payloads.append(_payload(_refresh(run)))
        else:
            payloads.append(_identification_task_payload(kind, run))
    return page, payloads


def _task_schedule(request):
    return models.ObservationEmbeddingSchedule.objects.filter(
        workgroup_id=request.user.caiduser.workgroup_id, task_id__isnull=False
    ).first()


def dashboard_tasks(request):
    """Return a bounded preview without loading the complete task history."""
    active_page, active = _task_page(request, "active", per_page=4)
    # Refreshing an active run can finish it before the export query below.
    active = [run for run in active if not run.get("is_terminal")]
    _, exports = _task_page(request, "downloads", per_page=3, finished_exports_only=True)
    active_urls = {run["detail_url"] for run in active}
    exports = [run for run in exports if run["detail_url"] not in active_urls]
    return {
        "dashboard_active_tasks": active,
        "dashboard_active_task_count": active_page.paginator.count - len(active_page) + len(active),
        "dashboard_recent_exports": exports,
        "schedule": _task_schedule(request),
    }


@login_required
@require_GET
def task_list(request):
    """List recent authorized tasks alongside the automatic embedding schedule."""
    state = request.GET.get("state", "all")
    if state not in {"all", "active", "history", "downloads"}:
        state = "all"
    page, payloads = _task_page(request, state, request.GET.get("page"))
    schedule = _task_schedule(request)
    return render(
        request, "caidapp/tasks.html", {"runs": payloads, "page_obj": page, "schedule": schedule, "state": state}
    )


def _identification_task_payload(kind, run):
    """Link each identification job to its existing workgroup review page."""
    if kind == "identification":
        status = "running" if run.finished_at is None else ("succeeded" if run.status == "finished" else "failed")
        return {
            "operation_label": run.get_operation_display(),
            "scope_label": f"{count_label(run.image_number, 'image')}, {count_label(run.video_number, 'video')}",
            "created_at": run.created_at,
            "status_label": STATUS_LABELS[status],
            "status": status,
            "detail_url": reverse("caidapp:dash_identities"),
        }
    label, route = {
        "outliers": ("Identification outliers", "caidapp:identification_outlier_suggestions_result"),
        "similar": ("Identity merge suggestions", "caidapp:similar_identity_pairs_result"),
    }[kind]
    active = run.status in {"pending", "processing"} or getattr(run, "pixel_status", "") == "processing"
    status = "running" if active else ("succeeded" if run.status == "done" else "failed")
    return {
        "operation_label": label,
        "scope_label": "Workgroup",
        "created_at": run.created_at,
        "status_label": STATUS_LABELS[status],
        "status": status,
        "detail_url": reverse(route, args=[run.pk]),
        "result_summary": run.message if status == "succeeded" else "",
    }


@login_required
@require_GET
def task_detail(request, run_uuid):
    """Render the durable result, independently of the browser that started it."""
    run = _refresh(get_object_or_404(_runs_for(request), uuid=run_uuid))
    if run.kind in duplicate_jobs.KINDS:
        return redirect("caidapp:duplicate_job", run_uuid=run.uuid)
    item_page = _embedding_page(run, request) if run.kind == "embedding" else None
    payload = _payload(
        run,
        include_items=True,
        staff_links=request.user.is_staff,
        item_page=item_page,
        manifest_access=admin.site.has_permission(request),
    )
    if run.kind == note_mention_review.KIND:
        context = {"run": payload}
        if run.status == "succeeded":
            items = (
                run.note_review_items.filter(
                    reviewed=False,
                    mediafile__in=models.MediaFile.objects.for_user(request.user.caiduser),
                    mediafile__parent__owner__workgroup_id=run.workgroup_id,
                )
                .select_related("mediafile")
                .order_by("pk")
            )
            context.update(
                page_obj=Paginator(items, 25).get_page(request.GET.get("page")),
                pending_code_count=items.filter(pending_codes=True).count(),
            )
        return render(request, "caidapp/note_mention_review.html", context)
    if run.kind in observation_comparisons.COMPARISON_LABELS:
        from .views import _identification_bbox, user_can_manage_identification

        rows = run.result.get("rows", [])
        if run.kind == "review_known":
            rows = sorted(rows, key=_comparison_margin, reverse=True)
        page = Paginator(rows, 25).get_page(request.GET.get("page"))
        saved = [item for row in page for item in [row["query"], *row["candidates"]]]
        live = (
            models.AnimalObservation.objects.filter(
                mediafile__parent__owner__workgroup_id=run.workgroup_id,
                is_no_detection_placeholder=False,
            )
            .select_related("mediafile", "identity")
            .in_bulk({item["id"] for item in saved})
        )
        assigned = run.result.get("assigned", {})
        for item in saved:
            observation = live.get(item["id"])
            if observation is not None:
                item["media"] = observation.mediafile
                item["bbox"] = _identification_bbox(observation, observation.mediafile)
                item["current_identity"] = str(observation.identity) if observation.identity_id else ""
                expected = assigned.get(str(item["id"]), item)["version"]
                item["is_current"] = input_version(observation, observation.mediafile) == expected
        for row in page:
            if run.kind == "review_known":
                margin = _comparison_margin(row)
                row["comparison_margin"] = margin if margin != float("-inf") else None
            query_id = assigned.get(str(row["query"]["id"]), {}).get("assigned_identity_id")
            for candidate in row["candidates"]:
                candidate_id = assigned.get(str(candidate["id"]), {}).get("assigned_identity_id")
                candidate["grouped"] = query_id is not None and query_id == candidate_id
        return render(
            request,
            "caidapp/observation_comparison.html",
            {
                "run": payload,
                "page_obj": page,
                "can_group": (
                    run.kind == "compare_unknown"
                    and run.status == "succeeded"
                    and user_can_manage_identification(request.user)
                ),
                "can_start_comparison": user_can_manage_identification(request.user),
                "all_references": run.model_snapshot.get("include_non_representative", False),
            },
        )
    return render(
        request,
        "caidapp/task_detail.html",
        {
            "run": payload,
            "status_url": payload["status_url"],
            "result_url": payload["result_url"],
            "item_page": item_page,
            "retry_key": uuid.uuid4(),
        },
    )


@login_required
@require_GET
def task_status(request, run_uuid):
    """Expose state and item outcomes only through authorized public run UUIDs."""
    run = _refresh(get_object_or_404(_runs_for(request), uuid=run_uuid))
    item_page = _embedding_page(run, request) if run.kind == "embedding" and request.GET.get("summary") != "1" else None
    return JsonResponse(
        _payload(
            run,
            include_items=True,
            staff_links=request.user.is_staff,
            item_page=item_page,
            manifest_access=admin.site.has_permission(request),
        )
    )


@login_required
@require_GET
def task_manifest(request, run_uuid):
    """Allow Django admins to download worker inputs for visible runs."""
    run = get_object_or_404(_runs_for(request), uuid=run_uuid, kind="embedding")
    if not admin.site.has_permission(request):
        return HttpResponseForbidden()
    try:
        response = FileResponse(
            embedding_runs.embedding_manifest_path(run).open("rb"),
            as_attachment=True,
            filename="input.json",
            content_type="application/json",
        )
    except (ValueError, OSError) as exc:
        raise Http404("The input manifest is unavailable.") from exc
    response["Cache-Control"] = "private, no-store"
    return response


@login_required
@require_POST
def retry_embedding_run(request, run_uuid):
    """Retry unfinished observations across the original run using a compact POST."""
    run = get_object_or_404(_runs_for(request), uuid=run_uuid, kind="embedding", status__in=TERMINAL_STATUSES)
    user = request.user.caiduser
    try:
        key = str(uuid.UUID(request.POST.get("request_key", "")))
        observations = _retry_observations(run).filter(mediafile__in=models.MediaFile.objects.for_user(user))
        retry = embedding_runs.create_embedding_run(
            run.workgroup_id,
            observation_ids=observations.values_list("pk", flat=True),
            requested_by=user,
            request_key=key,
        )
    except (ValueError, ValidationError):
        messages.warning(
            request, "Could not retry this task. Check that its unfinished observations are still available."
        )
        return redirect("caidapp:task_detail", run_uuid=run.uuid)
    return redirect("caidapp:task_detail", run_uuid=retry.uuid)


def _comparison_margin(row):
    scores = {candidate["role"]: candidate["score"] for candidate in row["candidates"]}
    return scores["other"] - scores["own"] if {"own", "other"}.issubset(scores) else float("-inf")


@login_required
@require_POST
def start_observation_comparison(request):
    """Start a comparison run for an authorized workgroup administrator."""
    from .views import user_can_manage_identification

    if not user_can_manage_identification(request.user):
        return HttpResponseForbidden()
    user = request.user.caiduser
    try:
        run = observation_comparisons.start(
            user.workgroup,
            user,
            request.POST.get("mode"),
            include_non_representative=request.POST.get("gallery") == "all_identified",
        )
    except ValidationError as exc:
        messages.error(request, exc.message)
        return redirect(
            "caidapp:data_cleaning" if request.POST.get("mode") == "review_known" else "caidapp:pre_identify"
        )
    return redirect("caidapp:task_detail", run_uuid=run.uuid)


@login_required
@require_POST
def group_observation_pair(request, run_uuid):
    """Assign the selected observation pair to a temporary identity."""
    from .views import user_can_manage_identification

    if not user_can_manage_identification(request.user):
        return HttpResponseForbidden()
    run = get_object_or_404(_runs_for(request), uuid=run_uuid, kind="compare_unknown", status="succeeded")
    try:
        identity = observation_comparisons.group_pair(
            run,
            int(request.POST.get("query_id", "")),
            int(request.POST.get("candidate_id", "")),
            request.user.caiduser,
        )
    except (ValidationError, ValueError) as exc:
        messages.warning(request, exc.message if isinstance(exc, ValidationError) else "Select a valid pair.")
    else:
        messages.success(request, f"Pair assigned to {identity.name}.")
    detail_url = reverse("caidapp:task_detail", kwargs={"run_uuid": run.uuid})
    page = request.POST.get("page", "")
    query_id = request.POST.get("query_id", "")
    if page.isascii() and page.isdecimal() and len(page) <= 8 and query_id.isascii() and query_id.isdecimal():
        return redirect(f"{detail_url}?page={page}#query-{query_id}")
    return redirect(detail_url)


@login_required
@require_GET
def task_download(request, run_uuid):
    """Serve an unexpired private export exclusively to the user who requested it."""
    run = get_object_or_404(models.TaskRun, uuid=run_uuid, kind="export", requested_by=request.user.caiduser)
    if run.status != "succeeded":
        raise Http404
    artifact = run.artifact
    if not artifact.expires_at or artifact.expires_at <= timezone.now():
        return HttpResponse("This export has expired. Please request a new export.", status=410)
    try:
        path = export_runs.artifact_path(artifact)
        stream = path.open("rb")
    except (ValidationError, OSError):
        return HttpResponse("The export file is no longer available. Please request a new export.", status=410)
    response = FileResponse(stream, as_attachment=True, filename=artifact.filename)
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response
