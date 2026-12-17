"""Run and track the workgroup-wide refresh of identification results."""

import logging
from pathlib import Path

from celery.result import AsyncResult
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Count
from django.utils import timezone

from . import embedding_runs, models, observation_comparisons
from .observation_embeddings import backfill_observations, embedding_generation
from .services.identity_review import model_version
from .services.shared_identification import reference_observations

KIND = "identification_refresh"
STEPS = {
    "features": "Calculate missing image features",
    "identify": "Suggest identities for unidentified observations",
    "unknown": "Find similar unidentified observations",
    "known": "Review assigned identities",
    "outliers": "Outlier detection in assigned identities",
    "merges": "Find possible identity merges",
}
logger = logging.getLogger(__name__)


def active_refresh(workgroup_id):
    """Find the active identification refresh for a workgroup."""
    return (
        models.TaskRun.objects.filter(workgroup_id=workgroup_id, kind=KIND)
        .exclude(status__in=embedding_runs.TERMINAL)
        .first()
    )


def create_refresh(workgroup, *, requested_by=None):
    """Create a refresh while the caller holds the workgroup lock."""
    model = model_version(workgroup.identification_model)
    if not model:
        raise ValidationError("Select an identification model first.")
    return models.TaskRun.objects.create(
        workgroup=workgroup,
        requested_by=requested_by,
        kind=KIND,
        status="queued",
        trigger="manual" if requested_by else "automatic",
        message="Waiting to calculate missing image features.",
        model_snapshot={**model, "generation": embedding_generation(workgroup.pk)},
        result={"steps": {step: {"status": "queued"} for step in STEPS}},
    )


@transaction.atomic
def request_refresh(workgroup_id, user):
    """Start now, or schedule one follow-up when a refresh already exists."""
    from .observation_embeddings import schedule_embeddings
    from .tasks import advance_identification_refresh

    group = models.WorkGroup.objects.select_for_update().get(pk=workgroup_id)
    run = active_refresh(group.pk)
    if run:
        schedule_embeddings(group.pk, delay_minutes=0)
        return run
    run = create_refresh(group, requested_by=user)
    models.ObservationEmbeddingSchedule.objects.filter(workgroup=group).update(task_id=None, eta=None)
    transaction.on_commit(lambda: advance_identification_refresh.delay(run.pk), robust=True)
    return run


@transaction.atomic
def stop_refresh(workgroup_id, run_uuid):
    """Stop the selected refresh and discard unfinished feature work."""
    models.WorkGroup.objects.select_for_update().get(pk=workgroup_id)
    run = (
        models.TaskRun.objects.filter(
            workgroup_id=workgroup_id,
            kind=KIND,
            uuid=run_uuid,
        )
        .exclude(status__in=embedding_runs.TERMINAL)
        .first()
    )
    if run is None:
        return

    message = "Identification refresh stopped."
    for key, step in run.result["steps"].items():
        if step["status"] == "running":
            if key == "features":
                child = (
                    models.TaskRun.objects.select_for_update()
                    .filter(
                        pk=step["record_id"],
                        workgroup_id=workgroup_id,
                        kind="embedding",
                    )
                    .first()
                )
                if child is not None:
                    if child.status in embedding_runs.TERMINAL:
                        step.update(status=child.status, message=child.message)
                        continue
                    embedding_runs.fail_run(child.pk, message, status="cancelled")
                    if child.manifest_path:
                        marker = Path(child.manifest_path).with_name("cancelled")
                        transaction.on_commit(lambda: marker.touch(exist_ok=True), robust=True)
            else:
                message = "Identification refresh stopped. The current analysis may still finish."
            step.update(status="cancelled", message=message)
        elif step["status"] == "queued":
            step.update(status="skipped", message="Identification refresh stopped.")
    run.status = "cancelled"
    run.message = message
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "message", "result", "finished_at", "updated_at"])
    models.ObservationEmbeddingSchedule.objects.filter(workgroup_id=workgroup_id).update(task_id=None, eta=None)


def analysis_progress(step, record_id, workgroup_id):
    """Find the running step's own worker and expose its latest phase and completed work."""
    if step in {"unknown", "known"}:
        comparison = (
            models.TaskRun.objects.filter(
                pk=record_id,
                workgroup_id=workgroup_id,
                kind="compare_unknown" if step == "unknown" else "review_known",
            )
            .values("compute_task_id", "status")
            .first()
        )
        task_id = comparison["compute_task_id"] if comparison else None
        if comparison and comparison["status"] == "succeeded":
            return {"label": "Saving comparison results"}
    elif step == "identify":
        task_id = (
            models.IdentificationRunStatistic.objects.filter(
                pk=record_id,
                workgroup_id=workgroup_id,
                operation="identify",
            )
            .values_list("task_id", flat=True)
            .first()
        )
    elif step == "outliers":
        task_id = (
            models.IdentificationOutlierSuggestionResult.objects.filter(
                pk=record_id,
                workgroup_id=workgroup_id,
            )
            .values_list("task_id", flat=True)
            .first()
        )
    elif step == "merges":
        child = (
            models.IdentificationSimilarPairResult.objects.filter(
                pk=record_id,
                workgroup_id=workgroup_id,
            )
            .values("task_id", "status", "pixel_status")
            .first()
        )
        if child and child["status"] in {"done", "error"} and child["pixel_status"] == "processing":
            return {"label": "Checking for exact pixel matches"}
        task_id = child["task_id"] if child else None
    else:
        return None

    if task_id:
        try:
            task = AsyncResult(task_id)
            state = task.state
            if state == "SUCCESS":
                return {"label": "Saving results"}
            metadata = task.info if state == "PROGRESS" else None
        except Exception:
            logger.debug("Could not read identification progress for %s.", step, exc_info=True)
        else:
            if isinstance(metadata, dict):
                label = metadata.get("message") or metadata.get("label")
                if isinstance(label, str) and label:
                    progress = {"label": label}
                    work = metadata.get("work")
                    if isinstance(work, dict):
                        completed, total, unit = work.get("completed"), work.get("total"), work.get("unit")
                        if type(completed) is int and type(total) is int and 0 <= completed <= total and total > 0:
                            if unit in ("batches", "pairs"):
                                progress.update(completed=completed, total=total, unit=unit)
                    return progress
    return {"label": "Waiting for worker progress"}


def dashboard_progress(workgroup_id):
    """Read the current refresh without serializing its observation list."""
    run = (
        active_refresh(workgroup_id)
        or models.TaskRun.objects.filter(
            workgroup_id=workgroup_id,
            kind=KIND,
        )
        .order_by("-created_at", "-pk")
        .first()
    )
    if run is None:
        return None
    steps = run.result["steps"]
    data = {
        "uuid": str(run.uuid),
        "status": run.status,
        "active": run.status not in embedding_runs.TERMINAL,
        "message": run.message,
        "total_steps": len(STEPS),
    }
    if not data["active"]:
        return data
    for index, (key, label) in enumerate(STEPS.items(), start=1):
        step = steps.get(key, {})
        if step.get("status") == "running":
            data.update(step=index, step_label=label)
            if key == "features":
                child = models.TaskRun.objects.filter(pk=step["record_id"], workgroup_id=workgroup_id).first()
                if child:
                    data["feature_status"] = child.status
                    if child.status == "preparing":
                        data["feature_progress"] = {
                            "label": "Preparing inputs",
                            "completed": child.items.exclude(input_fingerprint="", status="pending").count(),
                            "total": child.items.count(),
                        }
                    if child.compute_task_id and child.status in {"queued", "running"}:
                        try:
                            task = AsyncResult(child.compute_task_id)
                            if task.state == "PROGRESS" and isinstance(task.info, dict):
                                progress = task.info
                                if progress.get("label"):
                                    data["feature_progress"] = {
                                        field: progress.get(field) for field in ("label", "completed", "total")
                                    }
                        except Exception:
                            logger.debug("Could not read feature progress for refresh %s.", run.pk, exc_info=True)
            elif step.get("record_id"):
                data["analysis_progress"] = analysis_progress(key, step["record_id"], workgroup_id)
            break
    return data


def _launch(step, group):
    """Start the existing job and return its database record or a skip reason."""
    from . import tasks, views

    observations = backfill_observations(group.pk)
    if step == "features":
        if not observations.exists():
            return "No eligible observations with a saved bounding box."
        return embedding_runs.create_embedding_run(group.pk, trigger="backfill")
    if step == "unknown":
        if len(list(observations.filter(identity__isnull=True).values_list("pk", flat=True)[:2])) < 2:
            return "At least two unidentified observations with bounding boxes are required."
        return observation_comparisons.start(group, None, "compare_unknown", defer_submission=True)
    if step == "known":
        known = observations.filter(identity__owner_workgroup=group)
        if not known.exists():
            return "No identified observations with bounding boxes are available."
        references = reference_observations(group, include_non_representative=True, restrict_taxon=False)
        reference_ids = list(references.values_list("pk", flat=True)[:2])
        if not reference_ids or (len(reference_ids) == 1 and not known.exclude(pk=reference_ids[0]).exists()):
            return "No other identified reference observation is available."
        return observation_comparisons.start(
            group,
            None,
            "review_known",
            include_non_representative=True,
            defer_submission=True,
        )
    if step == "identify":
        if not reference_observations(group, include_non_representative=True).exists():
            return "No identified reference observations are available."
        unknown = observations.filter(identity__isnull=True)
        archive_ids = unknown.values("mediafile__parent_id")
        archives = models.UploadedArchive.objects.filter(pk__in=archive_ids)
        if not archives.exists():
            return "No unidentified observations with bounding boxes are available."
        return (
            views.run_identification_bulk(
                group,
                uploaded_archives=archives,
                selection={
                    "include_non_representative": True,
                    "observation_ids": unknown.values_list("pk", flat=True),
                },
                defer_submission=True,
            )
            or "No eligible unidentified observations for the selected taxon."
        )

    known = models.AnimalObservation.objects.filter(
        mediafile__parent__owner__workgroup=group,
        mediafile__parent__import_finished=True,
        mediafile__media_type="image",
        identity__owner_workgroup=group,
        is_no_detection_placeholder=False,
    )
    if step == "outliers":
        enough_members = known.values("identity_id").annotate(members=Count("pk")).filter(members__gte=3)
        if len(list(enough_members.values_list("identity_id", flat=True)[:2])) < 2:
            return "At least two identities with three observations each are required."
        return tasks.run_identification_outlier_detection_for_workgroup(group, defer_submission=True)[0]
    if len(list(known.values_list("identity_id", flat=True).distinct()[:2])) < 2:
        return "At least two identified animals are required."
    return tasks.run_similar_identity_pairs_for_workgroup(group, defer_submission=True)


def _child_status(step, child_id):
    """Read completion from the same records used by standalone jobs."""
    if step in {"features", "unknown", "known"}:
        child = models.TaskRun.objects.filter(pk=child_id).first()
        if child is None:
            return "failed"
        child = embedding_runs.refresh_run(child) if step == "features" else observation_comparisons.refresh(child)
        return child.status if child.status in embedding_runs.TERMINAL else None
    if step == "identify":
        child = models.IdentificationRunStatistic.objects.filter(pk=child_id).first()
        if child is None:
            return "failed"
        if child.finished_at is None:
            return None
        return "succeeded" if child.status == "finished" else "failed"
    model = (
        models.IdentificationOutlierSuggestionResult if step == "outliers" else models.IdentificationSimilarPairResult
    )
    child = model.objects.filter(pk=child_id).first()
    if child is None:
        return "failed"
    pixel_status = getattr(child, "pixel_status", "")
    if child.status in {"pending", "processing"} or pixel_status == "processing":
        return None
    if child.status == "done" and pixel_status != "error":
        return "succeeded"
    return "partial" if "done" in {child.status, pixel_status} else "failed"


@transaction.atomic
def advance(run_id):
    """Advance one step exactly once across concurrent or duplicate deliveries."""
    group_id = models.TaskRun.objects.filter(pk=run_id, kind=KIND).values_list("workgroup_id", flat=True).first()
    group = models.WorkGroup.objects.select_for_update(skip_locked=True).filter(pk=group_id).first()
    if group is None:
        return
    run = (
        models.TaskRun.objects.select_for_update().filter(pk=run_id).exclude(status__in=embedding_runs.TERMINAL).first()
    )
    if run is None:
        return
    steps = run.result["steps"]
    now = timezone.now()
    changed = run.model_snapshot != {
        **model_version(group.identification_model),
        "generation": embedding_generation(group.pk),
    }
    for step, progress in steps.items():
        if progress["status"] != "running":
            continue
        status = _child_status(step, progress["record_id"])
        if status is None:
            return
        progress["status"] = status
        if step == "features" and status in {"failed", "partial"}:
            progress["message"] = (
                models.TaskRun.objects.filter(pk=progress["record_id"], workgroup=group, kind="embedding")
                .values_list("message", flat=True)
                .first()
                or "Image features could not be prepared."
            )

    for step in STEPS:
        progress = steps.setdefault(step, {"status": "queued"})
        if progress["status"] != "queued":
            continue
        if changed or steps["features"]["status"] == "failed":
            progress.update(
                status="skipped",
                message=("The model or feature generation changed." if changed else "Preparing image features failed."),
            )
            continue
        try:
            with transaction.atomic():
                child = _launch(step, group)
        except Exception:
            logger.exception("Could not start refresh step %s for run %s.", step, run.pk)
            progress.update(status="failed", message="Could not start this step. See the worker logs.")
            continue
        if isinstance(child, str):
            progress.update(status="skipped", message=child)
            continue
        progress.update(status="running", record_id=child.pk)
        run.status = "running"
        run.started_at = run.started_at or now
        run.message = STEPS[step]
        break
    else:
        statuses = {progress["status"] for progress in steps.values()}
        if changed or steps["features"]["status"] == "failed":
            run.status = "failed"
        elif statuses.intersection({"failed", "partial"}):
            run.status = "partial"
        else:
            run.status = "succeeded"
        run.finished_at = now
        if run.status == "failed":
            run.message = "Identification refresh could not finish."
        elif run.status == "partial":
            run.message = "Some identification steps need attention."
        else:
            run.message = "Identification refresh finished."
    run.save(update_fields=["result", "status", "started_at", "finished_at", "message", "updated_at"])
