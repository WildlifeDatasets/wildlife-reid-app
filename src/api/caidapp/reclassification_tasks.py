"""Send one crop batch at a time and apply results on the API worker."""

import logging
import uuid
from functools import partial

from celery import shared_task, signature
from django.db import transaction
from django.utils import timezone

from .models import Notification, TaskRun, UploadedArchive
from .services.reclassification import ACTIVE, KIND, apply_results, expired, prediction_batches
from .text_format import count_label

logger = logging.getLogger("app")
BATCH_SIZE = 64


def _finish(run, error=""):
    run.status = "failed" if error else "succeeded"
    run.finished_at = timezone.now()
    run.message = error
    upload_id = run.model_snapshot["upload_id"]
    run.model_snapshot = {"upload_id": upload_id}
    run.save()
    if run.requested_by_id:
        counts = run.result
        message = error or (
            f"Updated {counts['updated']} of {count_label(counts['total'], "taxon prediction")}."
            if counts["total"]
            else "No images with eligible bounding boxes were found."
        )
        Notification.create_for(
            users=[run.requested_by],
            level=Notification.ERROR if error else Notification.INFO,
            message=f"Upload {upload_id}: {message}",
            link_url_name="caidapp:uploadedarchive_detail",
            link_url_kwargs={"uploadedarchive_id": upload_id},
            link_label="View upload",
        )


@shared_task
@transaction.atomic
def fail_reclassification(run_id, batch_id):
    """Ignore errors from retried or superseded batches."""
    run = (
        TaskRun.objects.select_for_update()
        .filter(pk=run_id, kind=KIND, status__in=ACTIVE, compute_task_id=batch_id)
        .first()
    )
    if run:
        _finish(run, "Taxon reclassification failed. Check the prepared images and try again.")


def _publish(task, run_id, batch_id, **options):
    try:
        task.apply_async(link_error=fail_reclassification.si(run_id, batch_id), **options)
    except Exception:
        logger.exception("Could not dispatch taxon reclassification run %s", run_id)
        fail_reclassification(run_id, batch_id)


def publish_preparation(run_id):
    """Publish only after the web request has committed its run."""
    _publish(prepare_reclassification.si(run_id), run_id, "")


@shared_task
def prepare_reclassification(run_id):
    """Freeze eligible observation IDs without holding a lock during the scan."""
    run = TaskRun.objects.filter(pk=run_id, kind=KIND, status="queued").first()
    if not run:
        return
    scope = run.model_snapshot
    ids = [pk for _, snapshots in prediction_batches(scope["upload_id"], scope["media_ids"]) for pk in snapshots]
    with transaction.atomic():
        run = TaskRun.objects.select_for_update().get(pk=run_id)
        if run.status != "queued":
            return
        run.status = "running"
        run.started_at = timezone.now()
        run.model_snapshot = {"upload_id": scope["upload_id"], "ids": ids}
        run.result["total"] = len(ids)
        _send_next(run)


def _send_next(run):
    upload_id = run.model_snapshot["upload_id"]
    ids = run.model_snapshot["ids"]
    while run.result["processed"] < len(ids):
        offset = run.result["processed"]
        selected = ids[offset : offset + BATCH_SIZE]
        batch = next(prediction_batches(upload_id, observation_ids=selected, batch_size=BATCH_SIZE), None)
        if batch is None:
            run.result["processed"] += len(selected)
            continue
        files, snapshots = batch
        first_batch = not run.compute_task_id
        run.compute_task_id = batch_id = str(uuid.uuid4())
        run.save(update_fields=None if first_batch else ["compute_task_id", "result", "updated_at"])
        task = signature("reclassify_observations", kwargs={"files": files})
        callback = store_reclassification.s(upload_id, run.pk, batch_id, snapshots, len(selected))
        transaction.on_commit(partial(_publish, task, run.pk, batch_id, task_id=batch_id, link=callback))
        return
    _finish(run)


@shared_task
def store_reclassification(results, upload_id, run_id, batch_id, snapshots, size):
    """Apply one callback exactly once, then dispatch the next batch without blocking Celery."""
    try:
        with transaction.atomic():
            upload = UploadedArchive.objects.select_for_update().filter(pk=upload_id).first()
            run = (
                TaskRun.objects.select_for_update()
                .filter(pk=run_id, kind=KIND, status="running", compute_task_id=batch_id)
                .first()
            )
            if not run:
                return
            if not upload or expired(run) or run.model_snapshot["upload_id"] != upload_id:
                _finish(run, "Upload unavailable or reclassification timed out.")
                return
            # JSON transport converts integer keys and tuples to strings and lists.
            snapshots = {int(pk): tuple(snapshot) for pk, snapshot in snapshots.items()}
            run.result["updated"] += apply_results(upload_id, snapshots, results)
            run.result["processed"] += size
            _send_next(run)
    except Exception:
        fail_reclassification(run_id, batch_id)
        raise
