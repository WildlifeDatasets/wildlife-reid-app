"""Independent capture-time extraction and sequence grouping for registered media."""

import logging
import uuid
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from zipfile import BadZipFile, ZipFile

from celery import shared_task, signature
from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone

from .models import MediaFile, TaskRun, UploadedArchive
from .services.original_media import (
    _storage_path,
    archive_entries,
    capture_time_from_zip,
    has_source_zip_times,
    original_relative_path,
    validate_private_name,
)
from .zip_media_times import read_zip_file_times

logger = logging.getLogger(__name__)
KIND = "capture_times"
ACTIVE = ("queued", "running")
BATCH_SIZE = 32


def _runs(upload_id):
    return TaskRun.objects.filter(kind=KIND, request_key=f"{KIND}:{upload_id}")


def _expired(run):
    return run.status in ACTIVE and run.updated_at < timezone.now() - timedelta(hours=2)


def capture_time_status(upload_id):
    """Return the durable outcome of the latest time extraction."""
    return _run_status(_runs(upload_id).defer("model_snapshot").first())


def _run_status(run):
    if not run:
        return {}
    result = {**run.result, "initial": run.trigger == "automatic"}
    if _expired(run):
        return {**result, "state": "failed", "error": "Timestamp extraction timed out. Please try again."}
    return {**result, "state": "done" if run.status == "succeeded" else run.status, "error": run.message}


def capture_time_statuses(upload_ids):
    """Fetch the latest capture-time outcomes for a collection of uploads."""
    runs = TaskRun.objects.filter(kind=KIND, request_key__in=[f"{KIND}:{pk}" for pk in upload_ids]).defer(
        "model_snapshot"
    )
    return {int(run.request_key.split(":")[1]): _run_status(run) for run in runs}


def active_capture_upload_ids():
    """List uploads whose capture-time job is still active."""
    keys = TaskRun.objects.filter(
        kind=KIND,
        status__in=ACTIVE,
        updated_at__gte=timezone.now() - timedelta(hours=2),
        request_key__startswith=f"{KIND}:",
    ).values_list("request_key", flat=True)
    return [int(key.split(":")[1]) for key in keys]


def _capture(media):
    return media.captured_at.isoformat() if media.captured_at else None


@transaction.atomic
def start_capture_times(upload_id, *, requested_by=None, read_ocr=False, initial=False, media_ids=None):
    """Freeze the upload's current media and queue independent timestamp extraction."""
    upload = UploadedArchive.objects.select_for_update().get(pk=upload_id)
    if not initial and not upload.import_finished:
        raise ValidationError("Wait until the upload has finished processing.")
    previous = _runs(upload_id).select_for_update().first()
    if previous:
        if previous.status in ACTIVE:
            if not _expired(previous):
                raise ValidationError("Timestamp extraction is already running for this upload.")
            previous.status = "failed"
            previous.message = "Timestamp extraction timed out."
            previous.finished_at = timezone.now()
        previous.request_key = None
        previous.save(update_fields=["status", "message", "finished_at", "request_key"])
    media = upload.mediafile_set.order_by("pk")
    if media_ids is not None:
        media = media.filter(pk__in=media_ids)
    snapshots = {str(item.pk): _capture(item) for item in media.only("pk", "captured_at")}
    if not snapshots:
        raise ValidationError("No media files are available for timestamp extraction.")
    run = TaskRun.objects.create(
        kind=KIND,
        request_key=f"{KIND}:{upload_id}",
        requested_by=requested_by,
        workgroup_id=upload.owner.workgroup_id if upload.owner_id else None,
        trigger="automatic" if initial else "manual",
        status="queued",
        model_snapshot={"upload_id": upload_id, "ids": list(snapshots), "captures": snapshots, "ocr": read_ocr},
        result={"total": len(snapshots), "processed": 0, "updated": 0, "failed": 0, "read_ocr": read_ocr},
    )
    transaction.on_commit(partial(_publish, prepare_capture_times.si(run.pk), run.pk, ""))
    return run


def _finish(run, error=""):
    run.status = "failed" if error else "succeeded"
    run.message = error
    run.finished_at = timezone.now()
    run.model_snapshot = {"upload_id": run.model_snapshot["upload_id"]}
    run.save()
    if not error and run.trigger == "automatic":
        upload_id = run.model_snapshot["upload_id"]
        if UploadedArchive.objects.filter(pk=upload_id, import_mapping__has_key="test_import_source_id").exists():
            from .tasks import retire_test_upload_zip

            transaction.on_commit(partial(retire_test_upload_zip.delay, upload_id), robust=True)


def _publish(task, run_id, batch_id, **options):
    try:
        task.apply_async(link_error=fail_capture_times.si(run_id, batch_id), **options)
    except Exception:
        logger.exception("Could not dispatch capture time run %s", run_id)
        fail_capture_times(run_id, batch_id)


@shared_task
@transaction.atomic
def fail_capture_times(run_id, batch_id):
    """Record failures only for the current batch."""
    current = TaskRun.objects.filter(pk=run_id, kind=KIND).first()
    if not current:
        return
    upload = UploadedArchive.objects.select_for_update().filter(pk=current.model_snapshot["upload_id"]).first()
    run = (
        TaskRun.objects.select_for_update()
        .filter(pk=run_id, kind=KIND, status__in=ACTIVE, compute_task_id=batch_id)
        .first()
    )
    if run:
        if upload:
            try:
                _finish_grouping(run, upload)
            except ValidationError:
                logger.warning("Could not recalculate sequences for upload %s", upload.pk)
        _finish(run, "Timestamp extraction failed. Please try again.")


def _entry(media, upload):
    metadata = media.metadata_json or {}
    if media.original_file and validate_private_name(upload.pk, media.original_file).is_file():
        return {"id": media.pk, "original_file": media.original_file}
    if media.added_directory is None and upload.source_archive_available:
        return {"id": media.pk, "archive_file": upload.archivefile.name, "member": original_relative_path(media)}
    if media.mediafile and (media.added_directory or metadata.get("original_file_is_mediafile")):
        if _storage_path(media.mediafile.name).is_file():
            return {"id": media.pk, "media_file": media.mediafile.name}
    raise ValidationError("Original media is unavailable.")


@shared_task
@transaction.atomic
def prepare_capture_times(run_id):
    """Start the first bounded batch after the media registration commits."""
    run = TaskRun.objects.filter(pk=run_id, kind=KIND, status="queued").first()
    if not run:
        return
    upload = UploadedArchive.objects.select_for_update().filter(pk=run.model_snapshot["upload_id"]).first()
    run = TaskRun.objects.select_for_update().get(pk=run_id)
    if run.status != "queued":
        return
    if not upload:
        _finish(run, "Upload is unavailable.")
        return
    run.status = "running"
    run.started_at = timezone.now()
    _send_next(run, upload)


def _send_next(run, upload):
    scope = run.model_snapshot
    while run.result["processed"] < len(scope["ids"]):
        offset = run.result["processed"]
        ids = scope["ids"][offset : offset + BATCH_SIZE]
        entries = []
        with ExitStack() as stack:
            zip_entries = None
            for media in upload.mediafile_set.filter(pk__in=ids):
                try:
                    entry = _entry(media, upload)
                    if entry.get("archive_file") and has_source_zip_times(upload):
                        if zip_entries is None:
                            stream = stack.enter_context(_storage_path(entry["archive_file"]).open("rb"))
                            archive = stack.enter_context(ZipFile(stream))
                            zip_entries = archive_entries(archive)
                        matches = zip_entries.get(entry["member"], [])
                        if len(matches) != 1:
                            raise ValidationError("Original media is missing or ambiguous.")
                        value, source = capture_time_from_zip(read_zip_file_times(stream, matches[0]))
                        entry["zip_datetime"], entry["zip_source"] = value, source
                    entries.append(entry)
                except (OSError, BadZipFile, ValidationError):
                    run.result["failed"] += 1
        if not entries:
            run.result["processed"] += len(ids)
            continue
        run.compute_task_id = batch_id = str(uuid.uuid4())
        run.save()
        task = signature("read_capture_times", kwargs={"entries": entries, "read_ocr": scope["ocr"]})
        callback = store_capture_times.s(upload.pk, run.pk, batch_id, [entry["id"] for entry in entries], len(ids))
        transaction.on_commit(partial(_publish, task, run.pk, batch_id, task_id=batch_id, link=callback))
        return
    _finish_grouping(run, upload)
    _finish(
        run,
        (
            "Timestamp extraction encountered errors for all media files."
            if run.result["failed"] == run.result["total"]
            else ""
        ),
    )


def _finish_grouping(run, upload):
    upload.update_earliest_and_latest_captured_at()
    if run.trigger == "automatic" or upload.auto_recalculate_sequences or run.result["updated"]:
        upload.make_sequences()
    if upload.import_finished:
        sync_capture_metadata_csv(upload)


def sync_capture_metadata_csv(upload):
    """Refresh capture columns from the database, regardless of which branch finished first."""
    import pandas as pd

    if not upload.csv_file:
        return
    try:
        path = _storage_path(upload.csv_file.name)
        if not path.is_file():
            return
        metadata = pd.read_csv(path, index_col=0)
        if "original_path" not in metadata:
            return
        by_id = {
            item.pk: item
            for item in upload.mediafile_set.select_related("sequence").only(
                "original_filename", "captured_at", "metadata_json", "sequence__local_id"
            )
        }
        by_path = {}
        for item in by_id.values():
            if item.original_filename in by_path:
                by_path[item.original_filename] = None
            else:
                by_path[item.original_filename] = item
        for field in ("datetime", "datetime_source", "exif", "sequence_number"):
            if field not in metadata:
                metadata[field] = None
            metadata[field] = metadata[field].astype(object)
        for index, row in metadata.iterrows():
            item = by_id.get(row["media_id"]) if "media_id" in row else by_path.get(row["original_path"])
            if item is None:
                continue
            metadata.at[index, "datetime"] = _capture(item)
            metadata.at[index, "sequence_number"] = item.sequence.local_id if item.sequence_id else None
            for field in ("datetime_source", "exif"):
                metadata.at[index, field] = str((item.metadata_json or {}).get(field, ""))
        temporary = path.with_name(f".{path.name}.{uuid.uuid4()}.tmp")
        try:
            metadata.to_csv(temporary, encoding="utf-8-sig")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ValueError, ValidationError):
        logger.exception("Could not synchronize capture metadata for upload %s", upload.pk)


@shared_task
def store_capture_times(results, upload_id, run_id, batch_id, media_ids, size):
    """Apply an exactly-once batch, preserving edits made while the worker was running."""
    from .tasks import _parse_metadata_capture_time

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
            if not upload or _expired(run) or run.model_snapshot["upload_id"] != upload_id:
                _finish(run, "Upload is unavailable or timestamp extraction timed out.")
                return
            rows = {item["id"]: item for item in results}
            if len(results) != len(media_ids) or rows.keys() != set(media_ids):
                raise ValueError("Worker returned unexpected media IDs.")
            for media in MediaFile.objects.select_for_update().filter(parent=upload, pk__in=media_ids):
                result = rows[media.pk]
                if result.get("error"):
                    run.result["failed"] += 1
                    continue
                if result.get("warning"):
                    run.result["failed"] += 1
                if _capture(media) != run.model_snapshot["captures"][str(media.pk)]:
                    continue
                metadata = media.metadata_json or {}
                value, source = result.get("datetime"), result.get("source")
                if source == "File system":
                    zip_value, zip_source = capture_time_from_zip(metadata.get("original_file_times", {}))
                    if zip_value:
                        value, source = zip_value, zip_source
                    elif media.captured_at:
                        # The original filesystem time may have been lost during upload.
                        value, source = None, None
                captured_at = _parse_metadata_capture_time(value)
                metadata["capture_time_managed"] = True
                if result.get("exif"):
                    metadata["exif"] = result["exif"]
                if captured_at is not None and metadata.get("datetime_source") != "Spreadsheet":
                    metadata.update(datetime=value, datetime_source=source)
                    media.captured_at = captured_at
                    run.result["updated"] += 1
                media.metadata_json = metadata
                media.save(update_fields=["captured_at", "metadata_json"])
            run.result["processed"] += size
            _send_next(run, upload)
    except Exception:
        fail_capture_times(run_id, batch_id)
        raise
