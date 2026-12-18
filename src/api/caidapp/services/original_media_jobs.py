"""Durable staff audit and migration jobs."""

import logging
from datetime import timedelta
from functools import partial

from celery import shared_task
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.utils import timezone

from caidapp.models import TaskRun, UploadedArchive
from .archive_retirement import delete_verified_archive
from .original_media_audit import COUNTERS, audit_upload, free_original_bytes
from .original_media_layout import migrate_upload_layout

logger = logging.getLogger("app")
KIND = "original_media_maintenance"


def latest_original_media_jobs():
    """Return audit and restore history, newest first."""
    return TaskRun.objects.filter(kind=KIND).order_by("-pk")


def _publish(run_id):
    try:
        process_original_media_job.delay(run_id)
    except Exception:
        logger.exception("Could not dispatch original media job %s", run_id)
        TaskRun.objects.filter(pk=run_id, status="queued").update(
            status="failed",
            message="Could not reach the worker.",
            finished_at=timezone.now(),
            request_key=None,
        )


@transaction.atomic
def start_original_media_job(requested_by, action, upload_id=None):
    """Enqueue one maintenance job at a time; the database enforces exclusivity."""
    if not requested_by.user.is_staff:
        raise ValidationError("Only staff can manage original media.")
    if action not in {"audit", "restore", "delete", "layout"}:
        raise ValidationError("Unknown original media operation.")
    if upload_id is not None:
        uploads = UploadedArchive.objects.filter(pk=upload_id)
        if action != "audit":
            uploads = uploads.filter(import_finished=True)
        if not uploads.exists():
            raise ValidationError("Select an existing upload (completed for restoration or deletion).")
    # A worker may have disappeared after claiming a job. A row lock prevents
    # replacing a job during an upload transaction, even if it runs for hours.
    stale = (
        TaskRun.objects.select_for_update(skip_locked=True)
        .filter(
            kind=KIND,
            request_key=KIND,
            status__in=["queued", "running"],
            updated_at__lt=timezone.now() - timedelta(hours=24),
        )
        .first()
    )
    if stale:
        stale.status = "failed"
        stale.message = "Maintenance timed out. Start a new audit or migration to resume."
        stale.finished_at = timezone.now()
        stale.request_key = None
        stale.save(update_fields=["status", "message", "finished_at", "request_key"])
    if TaskRun.objects.filter(request_key=KIND).exists():
        raise ValidationError("An original media audit or migration is already running.")
    try:
        with transaction.atomic():
            run = TaskRun.objects.create(
                kind=KIND,
                status="queued",
                request_key=KIND,
                requested_by=requested_by,
                model_snapshot={"action": action, "upload_id": upload_id},
                result={**dict.fromkeys(COUNTERS, 0), "total": 0, "processed": 0, "reports": []},
            )
    except IntegrityError as exc:
        raise ValidationError("An original media audit or migration is already running.") from exc
    transaction.on_commit(partial(_publish, run.pk), robust=True)
    return run


@shared_task(acks_late=True, reject_on_worker_lost=True)
def process_original_media_job(run_id):
    """Audit or restore one completed upload at a time, retaining detailed results."""
    try:
        with transaction.atomic():
            run = (
                TaskRun.objects.select_for_update()
                .filter(pk=run_id, kind=KIND, status__in=["queued", "running"])
                .first()
            )
            if not run:
                return
            if run.status == "queued":
                scope = run.model_snapshot
                uploads = UploadedArchive.objects.all()
                if scope["action"] != "audit":
                    uploads = uploads.filter(import_finished=True)
                if scope["upload_id"] is not None:
                    uploads = uploads.filter(pk=scope["upload_id"])
                ids = list(uploads.order_by("pk").values_list("pk", flat=True))
                run.model_snapshot["ids"] = ids
                run.result["total"] = len(ids)
                run.result["free_bytes"] = free_original_bytes()
                run.status = "running"
                run.started_at = timezone.now()
                run.save()
        while True:
            with transaction.atomic():
                run = TaskRun.objects.select_for_update().get(pk=run_id)
                if run.status != "running":
                    return
                scope = run.model_snapshot
                offset = run.result["processed"]
                if offset == run.result["total"]:
                    run.status = "succeeded"
                    if run.result["problems"]:
                        run.message = "Completed with problems. Review the upload reports."
                    run.finished_at = timezone.now()
                    run.request_key = None
                    run.save()
                    return
                if scope["action"] != "delete":
                    if scope["action"] == "layout":
                        report = migrate_upload_layout(scope["ids"][offset])
                    else:
                        report = audit_upload(scope["ids"][offset], restore=scope["action"] == "restore")
                    _record(run, report)
                    continue
            # Retirement commits its verification marker before performing unlink.
            report = delete_verified_archive(scope["ids"][offset], run_id)
            with transaction.atomic():
                run = TaskRun.objects.select_for_update().get(pk=run_id)
                if run.status == "running" and run.result["processed"] == offset:
                    _record(run, report)
    except Exception:
        logger.exception("Original media maintenance failed for run %s", run_id)
        TaskRun.objects.filter(pk=run_id, status__in=["queued", "running"]).update(
            status="failed",
            message="Maintenance stopped unexpectedly. Review the completed upload reports and retry.",
            finished_at=timezone.now(),
            request_key=None,
        )


def _record(run, report):
    for key in COUNTERS:
        run.result[key] = run.result.get(key, 0) + report[key]
    run.result["processed"] += 1
    run.result["reports"].append(report)
    run.result["free_bytes"] = free_original_bytes()
    run.save(update_fields=["result", "updated_at"])
