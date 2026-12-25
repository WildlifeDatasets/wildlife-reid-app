"""Refresh raw predictions without rerunning detection or changing annotations."""

import math
from datetime import timedelta
from functools import partial

from caidapp import celery_app
from caidapp.models import AnimalObservation, TaskRun, UploadedArchive, get_taxon
from caidapp.services.taxon_hierarchy import import_taxon_paths
from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone

KIND = "taxon_reclassification"
ACTIVE = {"queued", "running"}


def _latest(upload_id):
    return TaskRun.objects.filter(kind=KIND, request_key=f"{KIND}:{upload_id}").defer("model_snapshot")


def expired(run):
    """Allow a new run after a worker or its callback was lost."""
    return run.status in ACTIVE and run.updated_at < timezone.now() - timedelta(hours=2)


def reclassification_status(upload_id):
    """Expose counters without including the selected media or internal task IDs."""
    run = _latest(upload_id).first()
    if not run:
        return {}
    if expired(run):
        return {**run.result, "state": "failed", "error": "Reclassification timed out. Please try again."}
    state = "done" if run.status == "succeeded" else run.status
    return {**run.result, "state": state, "error": run.message}


@transaction.atomic
def start_reclassification(upload_id, media_ids=None, *, requested_by):
    """Queue an authorized selection and serialize starts with archive processing."""
    from caidapp.reclassification_tasks import publish_preparation

    upload = UploadedArchive.objects.select_for_update().filter(pk=upload_id).first()
    if not upload or not upload.import_finished or upload.taxon_status == "TAIP":
        raise ValidationError("Wait until the upload has finished processing.")
    if media_ids is not None:
        media_ids = sorted(set(media_ids))
        if not media_ids or upload.mediafile_set.filter(pk__in=media_ids).count() != len(media_ids):
            raise ValidationError("Select media files from one upload.")
    previous = _latest(upload_id).select_for_update().first()
    if previous:
        if previous.status in ACTIVE:
            if not expired(previous):
                raise ValidationError("Reclassification is already running for this upload.")
            previous.status = "failed"
            previous.message = "Reclassification timed out."
            previous.finished_at = timezone.now()
        previous.request_key = None
        previous.save(update_fields=["status", "message", "finished_at", "request_key"])
    run = TaskRun.objects.create(
        kind=KIND,
        request_key=f"{KIND}:{upload_id}",
        requested_by=requested_by,
        workgroup_id=requested_by.workgroup_id,
        status="queued",
        model_snapshot={"upload_id": upload_id, "media_ids": media_ids},
        result={"total": 0, "processed": 0, "updated": 0},
    )
    transaction.on_commit(partial(publish_preparation, run.pk))
    return run


def _crop(observation):
    x, y = observation.bbox_x_center, observation.bbox_y_center
    w, h = observation.bbox_width, observation.bbox_height
    if not all(v is not None and math.isfinite(v) for v in (x, y, w, h)):
        return None
    left, top = max(0, x - w / 2), max(0, y - h / 2)
    right, bottom = min(1, x + w / 2), min(1, y + h / 2)
    if left >= right or top >= bottom:
        return None
    return [left, top, right, bottom]


def _snapshot(observation):
    return (
        observation.mediafile_id,
        observation.mediafile.image_file.name,
        _crop(observation),
        observation.predicted_taxon_id,
        observation.predicted_taxon_confidence,
    )


def prediction_batches(upload_id, media_ids=None, batch_size=64, *, observation_ids=None):
    """Read bounded batches without holding a database cursor during GPU inference."""
    observations = (
        AnimalObservation.objects.filter(
            mediafile__parent_id=upload_id, mediafile__media_type="image", is_no_detection_placeholder=False
        )
        .select_related("mediafile")
        .only(
            "pk",
            "mediafile__image_file",
            "bbox_x_center",
            "bbox_y_center",
            "bbox_width",
            "bbox_height",
            "predicted_taxon_id",
            "predicted_taxon_confidence",
        )
        .order_by("pk")
    )
    if media_ids is not None:
        observations = observations.filter(mediafile_id__in=media_ids)
    if observation_ids is not None:
        observations = observations.filter(pk__in=observation_ids)
    last_id = 0
    while rows := list(observations.filter(pk__gt=last_id)[:batch_size]):
        last_id = rows[-1].pk
        files = {}
        snapshots = {}
        for obs in rows:
            snapshot = _snapshot(obs)
            media_id, image_path, bbox = snapshot[:3]
            if not image_path or not bbox:
                continue
            snapshots[obs.pk] = snapshot
            entry = files.setdefault(media_id, {"image_path": image_path, "observations": []})
            entry["observations"].append({"observation_id": obs.pk, "bbox": bbox})
        if files:
            yield list(files.values()), snapshots


def refresh_predictions(upload_id, files, snapshots):
    """Wait outside the transaction. Only the operator's process can apply results."""
    job = celery_app.send_task("reclassify_observations", kwargs={"files": files})
    results = job.get(timeout=1800)
    return apply_results(upload_id, snapshots, results)


def apply_results(upload_id, snapshots, results):
    """Reject missing, duplicate and unexpected IDs before applying a batch."""
    predictions = {item["observation_id"]: item["classification"] for item in results}
    if len(results) != len(snapshots) or predictions.keys() != snapshots.keys():
        raise ValueError("Worker returned unexpected observation IDs.")
    return _apply_predictions(upload_id, snapshots, predictions)


@transaction.atomic
def _apply_predictions(upload_id, snapshots, predictions):
    upload = UploadedArchive.objects.select_for_update().get(pk=upload_id)
    if not upload.import_finished or upload.taxon_status == "TAIP":
        raise ValueError("Upload processing is in progress.")
    rows = (
        AnimalObservation.objects.select_related("mediafile")
        .select_for_update()
        .filter(
            pk__in=snapshots, mediafile__parent=upload, mediafile__media_type="image", is_no_detection_placeholder=False
        )
    )
    current = [obs for obs in rows if _snapshot(obs) == snapshots[obs.pk]]
    paths = [path for obs in current for path in predictions[obs.pk].get("taxon_paths", [])]
    taxa = import_taxon_paths(paths) if paths else {}
    for obs in current:
        result = predictions[obs.pk]
        name, score = result["predicted_category_raw"], result["predicted_prob_raw"]
        if not isinstance(name, str) or not name.strip() or not 0 <= score <= 1:
            raise ValueError("Invalid prediction.")
        if name not in taxa:
            taxa[name] = get_taxon(name)
        obs.predicted_taxon = taxa[name]
        obs.predicted_taxon_confidence = score
    AnimalObservation.objects.bulk_update(current, ["predicted_taxon", "predicted_taxon_confidence"])
    return len(current)
