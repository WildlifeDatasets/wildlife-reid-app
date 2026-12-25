import ast
import copy
import csv
import datetime
import json
import logging
import os
import os.path
import shutil
import tempfile
import threading
import traceback
import uuid
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import Generator
from zoneinfo import ZoneInfo

import django
import pandas as pd
import tqdm
from celery import chain, current_app, group, shared_task, signature
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Exists, OuterRef, Q
from django.utils.timezone import now
from PIL import Image

from . import capture_time_tasks  # noqa: F401  (register timestamp callbacks on the API worker)
from . import observation_comparisons  # noqa: F401  (register comparison tasks on the API worker)
from . import pair_review  # noqa: F401  (register the dedicated review worker task)
from . import reclassification_tasks  # noqa: F401  (register prediction callbacks on the API worker)
from . import sequence_tasks  # noqa: F401  (register sequence recalculation on the API worker)
from . import model_tools, models
from .fs_data import make_thumbnail_from_file
from .log_tools import StatusCounts
from .model_extra import compute_identity_suggestions
from .models import (
    CaIDUser,
    IndividualIdentity,
    MediaFile,
    MediafilesForIdentification,
    UploadedArchive,
    WorkGroup,
    get_locality,
    get_taxon,
    get_unique_code,
    get_unique_name,
)
from .services import original_media_jobs  # noqa: F401 (register original media maintenance on the API worker)
from .services.identity_review import input_version, model_version
from .text_format import count_label

# from joblib import Parallel, delayed
# from tqdm import tqdm

logger = logging.getLogger("app")


@shared_task(name="caidapp.tasks.check_email_imports", queue="celery")
def check_email_imports():
    """Queue one check per enabled receiving mailbox."""
    for config_id in models.EmailImport.objects.filter(enabled=True).values_list("pk", flat=True):
        check_email_import.apply_async(args=[config_id], expires=60)


@shared_task(name="caidapp.tasks.check_email_import", queue="celery", soft_time_limit=45, time_limit=60)
def check_email_import(config_id):
    """Import the next batch from a workgroup mailbox."""
    from .services.email_import import poll_mailbox

    poll_mailbox(config_id)


@shared_task(bind=True, queue="celery", max_retries=8, soft_time_limit=45, time_limit=60)
def import_older_emails(self, config_id, target_uid=None, since=None, before=None):
    """Run a bounded mailbox import without advancing the scheduled poll."""
    from .services.email_import import poll_mailbox

    outcome = poll_mailbox(
        config_id,
        older=True,
        target_uid=target_uid,
        since=datetime.date.fromisoformat(since) if since else None,
        before=datetime.date.fromisoformat(before) if before else None,
    )
    if outcome["status"] == "busy" and self.request.retries < self.max_retries:
        raise self.retry(countdown=10)
    if outcome["status"] == "timeout":
        if self.request.retries < 2:
            raise self.retry(countdown=10)
        return {**outcome, "status": "failed"}
    return outcome


@shared_task(name="caidapp.tasks.scan_note_mentions", queue="celery")
def scan_note_mentions(run_id):
    """Build a review preview for existing media file notes."""
    from .services import note_mention_review

    try:
        note_mention_review.prepare(run_id)
    except Exception:
        note_mention_review.fail(run_id, "Could not scan media file notes.")
        raise


@shared_task(name="caidapp.tasks.prepare_duplicate_hashes", queue="celery")
def prepare_duplicate_hashes(workgroup_id, task_id):
    """Claim one workgroup timer; hashing does not require an initialized identification model."""
    from .duplicate_hashes import prepare_hashes

    return prepare_hashes(workgroup_id, task_id)


@shared_task(name="caidapp.tasks.dispatch_duplicate_hash_batch", queue="celery")
def dispatch_duplicate_hash_batch(scan_id):
    """Continue a durable scan with just one batch in flight per workgroup."""
    from .duplicate_hashes import dispatch_next_batch

    dispatch_next_batch(scan_id)


@shared_task(name="caidapp.tasks.finish_duplicate_hashes", queue="celery")
def finish_duplicate_hashes(result, batch_id):
    """Persist exact fingerprints and refresh proposals after the group's last batch."""
    from .duplicate_hashes import fail_batch, finish_batch

    try:
        finish_batch(batch_id)
    except Exception:
        logger.exception("Could not import exact hashes for batch %s", batch_id)
        fail_batch(batch_id, "Could not read the worker's hash results")


@shared_task(name="caidapp.tasks.fail_duplicate_hashes", queue="celery")
def fail_duplicate_hashes(batch_id):
    """Record a failed worker batch and allow the remaining files to continue."""
    from .duplicate_hashes import fail_batch

    fail_batch(batch_id)


@shared_task(name="caidapp.tasks.maintain_duplicate_hashes", queue="celery")
def maintain_duplicate_hashes():
    """Backfill existing groups and recover interrupted exact-hash work periodically."""
    from .duplicate_hashes import maintain_hashes

    maintain_hashes()


@shared_task(name="caidapp.tasks.finish_image_copies", queue="celery")
def finish_image_copies(result, scan_id):
    """Import the visual matches independently of exact hash processing."""
    from .duplicate_copies import finish_copies

    finish_copies(scan_id, result)


@shared_task(name="caidapp.tasks.finish_duplicate_scan", queue="celery")
def finish_duplicate_scan(result, scan_id):
    """Persist duplicate proposals without changing media files or observations."""
    from .duplicate_services import fail_scan, finish_scan

    try:
        finish_scan(scan_id)
    except Exception:
        logger.exception("Could not import duplicate scan %s", scan_id)
        fail_scan(scan_id, "Could not import duplicate scan results.")


@shared_task(name="caidapp.tasks.fail_duplicate_scan", queue="celery")
def fail_duplicate_scan(scan_id):
    """Record a worker failure durably."""
    from .duplicate_services import fail_scan

    fail_scan(scan_id)
    scan = models.DuplicateScan.objects.filter(pk=scan_id, purpose="copies").first()
    if scan:
        from .duplicate_copies import cleanup_manifest

        cleanup_manifest(scan)


@shared_task(name="caidapp.tasks.cleanup_duplicate_files", queue="celery")
def cleanup_duplicate_files(ids):
    """Execute durable file-deletion intents only after the metadata merge committed."""
    from .duplicate_services import cleanup_files

    cleanup_files(ids)


@shared_task(
    name="caidapp.tasks.refresh_identification_dashboard_stats",
    queue="celery",
    autoretry_for=(Exception,),
    retry_backoff=60,
    retry_kwargs={"max_retries": 3},
    ignore_result=True,
)
def refresh_identification_dashboard_stats(due_only=False):
    """Dispatch one independent refresh per workgroup from Beat or worker startup."""
    from .services.identification_dashboard import REFRESH_INTERVAL

    workgroups = WorkGroup.objects.all()
    if due_only:
        workgroups = workgroups.exclude(identificationdashboardsnapshot__updated_at__gte=now() - REFRESH_INTERVAL)
    for workgroup_id in workgroups.values_list("pk", flat=True).iterator():
        refresh_workgroup_identification_dashboard.apply_async(args=[workgroup_id], queue="celery")


@shared_task(
    name="caidapp.tasks.refresh_workgroup_identification_dashboard",
    queue="celery",
    autoretry_for=(Exception,),
    retry_backoff=60,
    retry_kwargs={"max_retries": 3},
    ignore_result=True,
)
def refresh_workgroup_identification_dashboard(workgroup_id):
    """Refresh a group; failed groups retry independently and retain their old snapshot."""
    from .services.identification_dashboard import refresh_identification_dashboard_snapshot

    workgroup = WorkGroup.objects.filter(pk=workgroup_id).first()
    if workgroup is not None:
        refresh_identification_dashboard_snapshot(workgroup)


@shared_task(name="caidapp.tasks.finish_bbox_detection")
def finish_bbox_detection(result, job_id):
    """Apply a bbox worker result and mark reconciliation failures without propagating exceptions."""
    from .bbox_services import fail_job, finish_job

    logger.info(
        "Received bbox worker callback job_id=%s status=%s detections=%s",
        job_id,
        result.get("status") if isinstance(result, dict) else "invalid",
        (
            len(result.get("detections", []))
            if isinstance(result, dict) and isinstance(result.get("detections"), list)
            else "invalid"
        ),
    )
    try:
        status = finish_job(job_id, result)
        logger.info("Finished bbox worker callback job_id=%s status=%s", job_id, status)
        return status
    except models.BboxDetectionJob.DoesNotExist:
        return "missing"
    except Exception:
        logger.exception("BBox reconciliation failed for job %s", job_id)
        fail_job(job_id, "Could not apply detection results. No observations were changed.")
        return "failed"


@shared_task(name="caidapp.tasks.fail_bbox_detection")
def fail_bbox_detection(job_id):
    """Record detection worker failure on the queued bbox job."""
    from .bbox_services import fail_job

    logger.error("Received bbox worker failure callback job_id=%s", job_id)
    fail_job(job_id, "The detection worker failed. No observations were changed.")


@shared_task(name="caidapp.tasks.record_identification_worker_gpu_heartbeat")
def record_identification_worker_gpu_heartbeat(
    available: bool,
    device: str = "cuda:0",
    device_name: str = "",
    free_memory_gb: float | None = None,
    total_memory_gb: float | None = None,
    error_message: str = "",
) -> int:
    """Persist a CUDA health sample received from the identification worker."""
    heartbeat = models.IdentificationWorkerGpuHeartbeat.objects.create(
        available=available,
        device=device[:64],
        device_name=device_name[:255],
        free_memory_gb=free_memory_gb,
        total_memory_gb=total_memory_gb,
        error_message=error_message,
    )
    return heartbeat.id


@shared_task(bind=True, name="caidapp.tasks.import_observations_task")
def import_observations_task(self, observation_import_id: int) -> dict:
    """Run a submitted observation spreadsheet outside the HTTP request lifecycle."""
    dataframe = None
    try:
        observation_import = models.ObservationImport.objects.select_related("caiduser").get(pk=observation_import_id)
    except models.ObservationImport.DoesNotExist:
        logger.warning("Observation import %s no longer exists", observation_import_id)
        return {"status": "missing"}

    claimed = models.ObservationImport.objects.filter(
        pk=observation_import_id, status=models.ObservationImport.STATUS_QUEUED
    ).update(status=models.ObservationImport.STATUS_PROCESSING, started_at=now(), error_message="")
    if not claimed:
        return {"status": "ignored"}

    def report_progress(completed: int, total: int) -> None:
        self.update_state(
            state="PROGRESS",
            meta={"completed": completed, "total": total, "message": f"Processing row {completed} of {total}"},
        )

    try:
        self.update_state(state="PROGRESS", meta={"completed": 0, "total": 0, "message": "Reading spreadsheet"})
        # Imported lazily to avoid the views/tasks import cycle during Django startup.
        from .views import _import_observation_dataframe, _read_uploaded_spreadsheet

        with open(observation_import.stored_file, "rb") as spreadsheet_file:
            dataframe = _read_uploaded_spreadsheet(spreadsheet_file)
        self.update_state(
            state="PROGRESS",
            meta={"completed": 0, "total": len(dataframe.index), "message": "Validating and importing rows"},
        )
        created, updated = _import_observation_dataframe(
            dataframe,
            observation_import.caiduser,
            create_missing_localities=observation_import.create_missing_localities,
            create_missing_identities=observation_import.create_missing_identities,
            progress_callback=report_progress,
        )
    except ValueError as exc:
        from .views import _collect_observation_import_errors

        errors = (
            _collect_observation_import_errors(
                dataframe,
                observation_import.caiduser,
                create_missing_localities=observation_import.create_missing_localities,
                create_missing_identities=observation_import.create_missing_identities,
            )
            if dataframe is not None
            else []
        )
        error_message = "\n".join(dict.fromkeys([str(exc), *errors]))
        observation_import.status = models.ObservationImport.STATUS_FAILED
        observation_import.error_message = error_message
        observation_import.finished_at = now()
        observation_import.save(update_fields=["status", "error_message", "finished_at"])
        return {"status": "failed", "error": error_message}
    except Exception as exc:
        logger.exception("Observation import %s failed", observation_import_id)
        observation_import.status = models.ObservationImport.STATUS_FAILED
        observation_import.error_message = str(exc)
        observation_import.finished_at = now()
        observation_import.save(update_fields=["status", "error_message", "finished_at"])
        return {"status": "failed", "error": str(exc)}
    finally:
        try:
            Path(observation_import.stored_file).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove uploaded observation import %s", observation_import_id, exc_info=True)

    observation_import.status = models.ObservationImport.STATUS_SUCCEEDED
    observation_import.created_count = created
    observation_import.updated_count = updated
    observation_import.finished_at = now()
    observation_import.save(update_fields=["status", "created_count", "updated_count", "finished_at"])
    return {"status": "succeeded", "created": created, "updated": updated}


def resolve_identification_selection(
    workgroup: WorkGroup,
    uploaded_archive: UploadedArchive | None = None,
    selection: dict | None = None,
):
    """Return eligible media files and the explicit taxon override, if one was requested."""
    selection = selection or {}

    selection_uploaded_archive_ids = selection.get("uploaded_archive_ids")
    if selection_uploaded_archive_ids is None and uploaded_archive is not None:
        selection_uploaded_archive_ids = [uploaded_archive.id]

    observation_taxon = selection.get("observation_taxon")
    require_observations = selection.get("require_observations", True)

    mediafiles = workgroup.mediafiles_for_identification(
        uploaded_archive_ids=selection_uploaded_archive_ids,
        sequence_ids=selection.get("sequence_ids"),
        mediafile_ids=selection.get("mediafile_ids"),
        require_import_finished=selection.get("require_import_finished", True),
        observation_taxon=observation_taxon,
        require_identity=selection.get("require_identity", False),
        require_observations=require_observations,
        use_configured_taxon=True,
    )
    return mediafiles, observation_taxon, require_observations


def get_uploaded_archives_pending_identification(workgroup: WorkGroup):
    """Return identification uploads that still have at least one eligible unidentified media file."""
    eligible_mediafiles = models.filter_mediafiles_with_missing_identity(
        MediaFile.objects.filter(parent_id=OuterRef("pk")), workgroup
    )
    return UploadedArchive.objects.filter(
        Exists(eligible_mediafiles),
        owner__workgroup=workgroup,
        is_for_identification=True,
        import_finished=True,
    ).order_by("uploaded_at", "id")


def _task_log_context(task_name: str, task_id: str | None = None, extra: dict | None = None) -> str:
    """Build a compact task context string for debugging task handoffs."""
    parts = [
        f"task={task_name}",
        f"pid={os.getpid()}",
        f"thread={threading.get_ident()}",
    ]
    if task_id:
        parts.append(f"task_id={task_id}")
    if extra:
        parts.extend(f"{key}={value!r}" for key, value in extra.items())
    return " ".join(parts)


"""
Celery tasks used by "API worker" inside of the API docker container.
The API worker is different from e.g. Inference worker with its own docker container
because it has access to the database and other django resources,
and functions as a queue for processing worker responses.
"""


class DuplicateFilter(logging.Filter):
    def __init__(self):
        super().__init__()
        self.last_log = None

    def filter(self, record):
        """Filter out duplicate log messages."""
        record.lineno
        current_log = (record.module, record.levelno, record.msg)
        if current_log != self.last_log:
            self.last_log = current_log
            return True
        return False


@shared_task(bind=True)
def on_success_predict_taxon(
    self,
    output: dict,
    *args,
    uploaded_archive_id: int,
    zip_file: str,
    csv_file: str,
    extract_identites: bool = False,
    expected_taxon_task_id=None,
    manifest_path=None,
    expected_retry_revision=None,
    **kwargs,
):
    """Apply taxon results and finish an upload in one database transaction."""
    try:
        with transaction.atomic():
            archive = UploadedArchive.objects.select_for_update().filter(pk=uploaded_archive_id).first()
            if archive is None:
                return
            if expected_taxon_task_id is not None and (
                archive.taxon_task_id != expected_taxon_task_id or archive.taxon_status != "TAIP"
            ):
                return
            if expected_retry_revision is not None:
                from .services import taxon_retry

                _, revision, _ = taxon_retry.targets(archive, lock=True)
                if revision != expected_retry_revision:
                    raise ValidationError("Registered media or observations changed during recovery.")
            if output.get("status") != "DONE":
                archive.taxon_status = "F"
                archive.identification_status = "F"
                archive.finished_at = now()
                archive.status_message = output.get("error", "Taxon classification failed.")
                archive.save()
                if archive.owner_id:
                    recipients = (
                        {"workgroups": [archive.owner.workgroup]}
                        if archive.owner.workgroup_id
                        else {"users": [archive.owner]}
                    )
                    models.Notification.create_for(
                        message=f"Taxon classification failed: {archive.status_message}",
                        level=models.Notification.ERROR,
                        **recipients,
                    )
                return

            archive.zip_file = zip_file
            archive.csv_file = csv_file
            archive.import_error_spreadsheet = str(Path(csv_file).with_suffix(".failed.csv"))
            make_thumbnail_for_uploaded_archive(archive)
            legacy_initial_import = (
                expected_taxon_task_id is None
                and not archive.import_finished
                and not archive.mediafile_set.filter(sequence__isnull=False).exists()
                and (archive.auto_recalculate_sequences or not archive.mediafile_set.exists())
            )
            update_uploaded_archive_by_metadata_csv(
                archive,
                create_missing=expected_taxon_task_id is None,
                extract_identites=extract_identites,
                require_registered_media=expected_taxon_task_id is not None,
            )
            if archive.taxon_for_identification and archive.owner_id:
                assign_unidentified_to_identification(caiduser=archive.owner)
            # Legacy callbacks without a separate registration stage still need
            # their first grouping after the CSV has created media files.
            if legacy_initial_import:
                archive.make_sequences()
            archive.import_finished = True
            archive.is_for_identification = (
                archive.taxon_for_identification_id is not None
                or archive.contains_single_taxon
                or archive.contains_identities
                or archive.is_for_identification
            )
            archive.taxon_status = "TAID"
            archive.identification_status = "IR"
            archive.status_message = "Taxon classification finished."
            archive.finished_at = now()
            archive.save()
            archive.update_earliest_and_latest_captured_at()
            if capture_time_tasks.capture_time_status(archive.pk):
                capture_time_tasks.sync_capture_metadata_csv(archive)
            transaction.on_commit(
                lambda: schedule_init_identification_after_representative_upload(archive), robust=True
            )
            if manifest_path is not None:
                transaction.on_commit(lambda: Path(manifest_path).unlink(missing_ok=True), robust=True)
    except Exception:
        logger.exception("Could not apply taxon results for upload %s", uploaded_archive_id)
        archives = UploadedArchive.objects.filter(pk=uploaded_archive_id)
        if expected_taxon_task_id is not None:
            archives = archives.filter(taxon_task_id=expected_taxon_task_id, taxon_status="TAIP")
        archives.update(
            taxon_status="F", identification_status="F", finished_at=now(), status_message=traceback.format_exc()
        )


@shared_task
def prepare_observation_embeddings(workgroup_id, task_id):
    """Start embedding preparation after a workgroup's input changes settle."""
    from .observation_embeddings import prepare_scheduled_embeddings

    return prepare_scheduled_embeddings(workgroup_id, task_id)


@shared_task(queue="celery")
def run_admin_operation(run_id):
    """Run a confirmed administration request."""
    from .admin_runs import execute

    execute(run_id)


@shared_task
def maintain_model_weight_download():
    """Save the download outcome even when nobody has the task page open."""
    from .model_weight_runs import ACTIVE_KEY, refresh

    run = models.TaskRun.objects.filter(request_key=ACTIVE_KEY).first()
    if run is not None:
        refresh(run)


@shared_task
def advance_identification_refresh(run_id):
    """Advance one durable identification refresh."""
    from .identification_refresh import advance

    advance(run_id)


@shared_task
def maintain_identification_refreshes():
    """Advance saved refreshes and pick up due follow-ups after worker restarts."""
    from .embedding_runs import TERMINAL
    from .identification_refresh import KIND

    active = models.TaskRun.objects.filter(kind=KIND).exclude(status__in=TERMINAL)
    pending = models.ObservationEmbeddingSchedule.objects.filter(task_id__isnull=False, eta__lte=now()).exclude(
        workgroup_id__in=active.values("workgroup_id")
    )
    for workgroup_id, task_id in pending.values_list("workgroup_id", "task_id"):
        prepare_observation_embeddings.delay(workgroup_id, task_id)
    for run_id in active.values_list("pk", flat=True):
        advance_identification_refresh.delay(run_id)


@shared_task(bind=True, max_retries=20)
def store_observation_embeddings(self, output, manifest_path, run_id=None, retry_deadline=None):
    """Persist validated versioned vectors returned by the identification worker."""
    from datetime import timedelta

    from django.db import OperationalError
    from django.utils import timezone

    from .embedding_runs import record_failure
    from .observation_embeddings import store_embeddings

    try:
        return store_embeddings(output, manifest_path, run_id=run_id)
    except OperationalError as exc:
        deadline = retry_deadline or (timezone.now() + timedelta(minutes=10)).isoformat()
        if timezone.now() < datetime.datetime.fromisoformat(deadline):
            raise self.retry(
                exc=exc,
                countdown=30,
                kwargs={"output": output, "manifest_path": manifest_path, "run_id": run_id, "retry_deadline": deadline},
                args=(),
            )
        if run_id:
            record_failure(run_id, "store", self.request.id, error=exc)
        raise
    except Exception as exc:
        if run_id:
            record_failure(run_id, "store", self.request.id, error=exc)
        raise


@shared_task
def prepare_embedding_run(run_id):
    """Prepare tracked observation snapshots outside the HTTP request."""
    from .embedding_runs import prepare_run

    return prepare_run(run_id)


def identification_feature_job(
    workgroup, model, metadata_path, operation, output_path=None, *, generation=None, include_non_representative=False
):
    """Create an API task that prepares features before calling the matcher."""
    from .observation_embeddings import embedding_generation

    if model is None:
        raise ValidationError("Select an identification model first.")
    return signature(
        prepare_shared_identification.name,
        kwargs={
            "organization_id": workgroup.pk,
            "metadata_path": str(metadata_path),
            "identification_model": {
                "model_source": model.get_runtime_model_source(),
                "weights_path": model.get_runtime_checkpoint_path(),
            },
            "operation": operation,
            "output_path": str(output_path) if output_path else None,
            "generation": embedding_generation(workgroup.pk) if generation is None else generation,
            **({"include_non_representative": True} if include_non_representative else {}),
        },
    )


@shared_task(bind=True)
def prepare_shared_identification(
    self,
    organization_id,
    metadata_path,
    identification_model,
    operation,
    output_path=None,
    generation=0,
    include_non_representative=False,
):
    """Prepare and encode the missing features before publishing an identification result."""
    from .services.outlier_methods import METHODS
    from .services.shared_identification import prepare_identification

    if operation not in {f"outliers_{method}" for method in METHODS} and operation not in {
        "init",
        "identify",
        "detect_identification_outliers",
        "detect_most_similar",
        "compare_unknown",
        "review_known",
    }:
        raise ValueError("Unsupported identification operation.")
    manifest_path = prepare_identification(
        organization_id,
        metadata_path,
        identification_model,
        operation,
        generation,
        include_non_representative=include_non_representative,
    )
    compute = signature(
        "compute_observation_embeddings", kwargs={"manifest_path": manifest_path}, queue="identification_worker"
    )
    finish = finish_shared_identification.s(
        manifest_path=manifest_path,
        organization_id=organization_id,
        identification_model=identification_model,
        operation=operation,
        output_path=output_path,
    )
    return self.replace(chain(compute, finish))


@shared_task(bind=True)
def finish_shared_identification(
    self, output, manifest_path, organization_id, identification_model, operation, output_path
):
    """Commit computed features and run the matcher entirely on persisted inputs."""
    from .observation_embeddings import store_embeddings
    from .services.shared_identification import export_match_inputs

    result = store_embeddings(output, manifest_path)
    if result["stale"]:
        raise ValidationError("An observation changed during feature extraction. Start a new task.")
    if operation == "init":
        return {"status": "DONE", "message": "Reference observation features are ready."}
    export_match_inputs(manifest_path, result["profile_uuid"])
    path = Path(manifest_path)
    if operation.startswith("outliers_"):
        return self.replace(_outlier_jobs(path, organization_id, operation.removeprefix("outliers_"), output_path))
    if operation in {"compare_unknown", "review_known"}:
        return self.replace(
            signature(
                "compare_observations",
                kwargs={"references_path": str(path.with_name("references.jsonl")), "mode": operation},
                queue="identification_worker",
            )
        )
    if operation != "identify":
        worker_inputs = {
            "organization_id": organization_id,
            "input_metadata_file": str(path.with_name("references.jsonl")),
        }
        if output_path:
            worker_inputs["output_csv_file"] = output_path
        return self.replace(
            signature(
                operation,
                kwargs=worker_inputs,
                queue="identification_worker",
            )
        )
    return self.replace(
        signature(
            "identify",
            kwargs={
                "input_metadata_file_path": str(path.with_name("query_metadata.json")),
                "organization_id": organization_id,
                "output_json_file_path": output_path,
                "identification_model": identification_model,
                "top_k": 3,
                "feature_config": json.loads(Path(manifest_path).read_text(encoding="utf-8"))["feature_config"],
            },
            queue="identification_worker",
        )
    )


@shared_task
def cleanup_embedding_run_files():
    """Clean old terminal embedding manifests on the API worker."""
    from .embedding_runs import cleanup_embedding_runs

    return cleanup_embedding_runs()


def _prepare_dataframe_for_identification(
    mediafiles,
    *,
    representative_only: bool = False,
    require_identity: bool = False,
    observation_taxon=None,
    unidentified_only=False,
    workgroup=None,
) -> dict:
    media_root = Path(settings.MEDIA_ROOT)
    csv_data = {
        "image_path": [],
        "mediafile_id": [],
        "observation_id": [],
        "input_version": [],
        "taxon_id": [],
        "taxon": [],
        "class_id": [],
        "label": [],
        "bbox_cx": [],
        "bbox_cy": [],
        "bbox_w": [],
        "bbox_h": [],
        "orientation": [],
        "locality_id": [],
        "locality_name": [],
        "locality_coordinates": [],
        "detection_results": [],
        "sequence_number": [],
    }
    if require_identity and unidentified_only:
        return csv_data
    identity_requirement = require_identity if require_identity or unidentified_only else None

    logger.debug(f"number of records={len(mediafiles)}")
    skipped_mediafile_ids = []
    for mediafile in mediafiles:
        try:
            image_path = _get_identification_source_image_path(mediafile, media_root)
        except FileNotFoundError as exc:
            skipped_mediafile_ids.append(mediafile.id)
            logger.warning("Skipping mediafile %s for identification metadata: %s", mediafile.id, exc)
            continue

        observations = models.filter_observations_for_identification(
            mediafile.observations.all(),
            workgroup=workgroup,
            require_identity=identity_requirement,
            representative_only=representative_only,
            observation_taxon=observation_taxon,
        ).order_by("pk")
        if observations:
            for observation in observations:
                _append_identification_csv_row(csv_data, mediafile, image_path, observation=observation)
        elif not unidentified_only and not representative_only and not require_identity and observation_taxon is None:
            _append_identification_csv_row(csv_data, mediafile, image_path, observation=None)

    if skipped_mediafile_ids:
        logger.warning(
            "Skipped %s mediafiles with missing identification source images: %s",
            len(skipped_mediafile_ids),
            skipped_mediafile_ids,
        )

    return csv_data


def _append_identification_csv_row(csv_data: dict, mediafile: MediaFile, image_path: str, observation=None) -> None:
    identity = observation.identity if observation is not None else None
    taxon = observation.taxon if observation is not None else None
    bbox_values = (
        (
            observation.bbox_x_center,
            observation.bbox_y_center,
            observation.bbox_width,
            observation.bbox_height,
        )
        if observation is not None
        else ("", "", "", "")
    )

    csv_data["image_path"].append(image_path)
    csv_data["mediafile_id"].append(mediafile.id)
    csv_data["observation_id"].append(observation.id if observation is not None else None)
    if "input_version" in csv_data:
        csv_data["input_version"].append(input_version(observation, mediafile) if observation else "")
    csv_data["taxon_id"].append(taxon.id if taxon else None)
    csv_data["taxon"].append(str(taxon.name) if taxon else None)
    csv_data["class_id"].append(int(identity.id) if identity else None)
    csv_data["label"].append(str(identity.name) if identity else None)
    csv_data["bbox_cx"].append(bbox_values[0])
    csv_data["bbox_cy"].append(bbox_values[1])
    csv_data["bbox_w"].append(bbox_values[2])
    csv_data["bbox_h"].append(bbox_values[3])
    csv_data["orientation"].append(observation.orientation if observation is not None else "")
    csv_data["locality_id"].append(int(mediafile.locality.id) if mediafile.locality else None)
    csv_data["locality_name"].append(str(mediafile.locality.name) if mediafile.locality else "")
    csv_data["locality_coordinates"].append(str(mediafile.effective_location) if mediafile.effective_location else None)
    csv_data["sequence_number"].append(mediafile.sequence.local_id if mediafile.sequence else None)
    csv_data["detection_results"].append(_identification_detection_results_from_observation(observation, image_path))


def _identification_detection_results_from_observation(observation, image_path: str) -> str:
    if observation is None:
        return "[]"
    bbox_fields = (
        observation.bbox_x_center,
        observation.bbox_y_center,
        observation.bbox_width,
        observation.bbox_height,
    )
    if any(value is None for value in bbox_fields):
        return "[]"

    image_size = _read_image_size(image_path)
    if image_size is None:
        logger.warning(
            "Cannot construct identification detection_results for observation %s: unreadable image size.",
            observation.id,
        )
        return "[]"

    width, height = image_size
    x_min, y_min, x_max, y_max = observation.get_bbox_xyxy(width, height)
    bbox = [
        max(0, min(width, x_min)),
        max(0, min(height, y_min)),
        max(0, min(width, x_max)),
        max(0, min(height, y_max)),
    ]
    return json.dumps(
        [
            {
                "size": [width, height],
                "bbox": bbox,
                "orientation": observation.orientation,
            }
        ]
    )


def _read_image_size(image_path: str) -> tuple[int, int] | None:
    try:
        with Image.open(image_path) as image:
            return image.size
    except Exception as exc:
        logger.warning("Could not read image size for identification metadata %s: %s", image_path, exc)
        return None


def _get_identification_identity(mediafile: MediaFile) -> IndividualIdentity | None:
    """Return the identity that should label a mediafile in identification metadata."""
    representative_observation = (
        mediafile.observations.filter(identity_is_representative=True, identity__isnull=False).order_by("id").first()
    )
    if representative_observation:
        return representative_observation.identity

    return mediafile.identity_from_observations


def _get_identification_source_image_path(mediafile: MediaFile, media_root: Path) -> str:
    """Return an image path suitable for identification embedding extraction."""
    if mediafile.media_type != "video":
        source_path = _first_existing_mediafile_path(
            mediafile,
            media_root,
            ["image_file", "mediafile", "static_thumbnail", "preview", "thumbnail"],
        )
        if source_path:
            return str(source_path)
        raise FileNotFoundError(f"Media file {mediafile.id} has no readable source image or preview.")

    image_file_name = getattr(mediafile.image_file, "name", "")
    image_file_path = media_root / image_file_name if image_file_name else None
    if image_file_path and _is_readable_image(image_file_path):
        return str(image_file_path)

    static_thumbnail_name = getattr(mediafile.static_thumbnail, "name", "")
    static_thumbnail_path = media_root / static_thumbnail_name if static_thumbnail_name else None
    if static_thumbnail_path and _is_readable_image(static_thumbnail_path):
        return str(static_thumbnail_path)

    logger.info("Generating missing static thumbnail for video mediafile %s before identification init.", mediafile.id)
    mediafile.make_thumbnail_for_mediafile_if_necessary()
    mediafile.refresh_from_db(fields=["static_thumbnail"])

    static_thumbnail_name = getattr(mediafile.static_thumbnail, "name", "")
    static_thumbnail_path = media_root / static_thumbnail_name if static_thumbnail_name else None
    if static_thumbnail_path and _is_readable_image(static_thumbnail_path):
        return str(static_thumbnail_path)

    raise FileNotFoundError(
        f"Video mediafile {mediafile.id} has no readable selected frame or static thumbnail for identification."
    )


def _first_existing_mediafile_path(mediafile: MediaFile, media_root: Path, field_names: list[str]) -> Path | None:
    """Return the first existing file path from MediaFile file fields."""
    for field_name in field_names:
        file_field = getattr(mediafile, field_name, None)
        file_name = getattr(file_field, "name", "")
        if not file_name:
            continue
        path = media_root / file_name
        if _is_readable_image(path):
            return path
    return None


def _is_readable_image(path: Path) -> bool:
    # changed by MJ
    if not path.exists():
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception as exc:
        logger.warning("Skipping unreadable identification image source %s: %s", path, exc)
        return False


def count_identification_media_types(mediafiles) -> tuple[int, int]:
    """Return image and video counts for an identification queryset."""
    return mediafiles.filter(media_type="image").count(), mediafiles.filter(media_type="video").count()


def create_identification_run_statistic(
    workgroup: WorkGroup,
    operation: str,
    image_number: int,
    video_number: int,
) -> models.IdentificationRunStatistic:
    """Create a lightweight duration/progress audit row for one identification worker run."""
    return models.IdentificationRunStatistic.objects.create(
        workgroup=workgroup,
        operation=operation,
        image_number=image_number,
        video_number=video_number,
        status="started",
    )


def finish_identification_run_statistic(statistic_id: int | None, status: str, task_id: str = ""):
    """Finish an identification run statistic without letting audit failures affect callbacks."""
    if not statistic_id:
        return
    try:
        statistic = models.IdentificationRunStatistic.objects.get(id=statistic_id)
        finished_at = now()
        statistic.finished_at = finished_at
        statistic.duration_seconds = max((finished_at - statistic.created_at).total_seconds(), 0)
        statistic.status = status
        if task_id:
            statistic.task_id = task_id
        statistic.save(update_fields=["finished_at", "duration_seconds", "status", "task_id"])
    except Exception:
        logger.warning("Could not finish identification run statistic %s", statistic_id, exc_info=True)


# TODO(remove-legacy-predict): Remove this disabled dispatch block with the cleanup in TODO.md.
# def run_taxon_classification_async(uploaded_archive: UploadedArchive, link=None, link_error=None):
#     """Run taxon classification asynchronously."""
#
#     if link_error is None:
#         link_error = on_error_with_uploaded_archive.s()
#
#
#
#     sig = signature(
#         "predict",
#         kwargs={
#             "input_archive_file": str(
#                 Path(settings.MEDIA_ROOT) / uploaded_archive.archivefile.name
#             ),
#             "output_dir": str(output_dir),
#             "output_archive_file": str(output_archive_file),
#             "output_metadata_file": str(output_metadata_file),
#             "contains_identities": uploaded_archive.contains_identities,
#         },
#     )


def _create_mediafiles_zip_file(mediafiles, abs_zip_path, metadata_records=None):
    """Create a zip file for media files in the background."""
    logger.debug(f"Creating zip file for {len(mediafiles)} media files.")
    abs_zip_path = Path(abs_zip_path)
    abs_zip_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdirname:
        mediafiles_dir = Path(tmpdirname) / "images"
        mediafiles_dir.mkdir()
        if metadata_records:
            metadata_df = pd.DataFrame.from_records(metadata_records)
            metadata_df = model_tools.convert_datetime_to_naive(metadata_df)
            metadata_df.to_csv(mediafiles_dir / "metadata.csv", index=False)
            with pd.ExcelWriter(mediafiles_dir / "metadata.xlsx", engine="openpyxl") as writer:
                metadata_df.to_excel(writer, index=False, sheet_name="Media files")
        for mediafile in tqdm.tqdm(mediafiles):
            src = Path(settings.MEDIA_ROOT) / mediafile["path"]
            dst = mediafiles_dir / mediafile["output_name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
        # Assume `make_zipfile` is your custom function to create a zip
        logger.debug(f"Creating zip file {abs_zip_path}")
        make_zipfile(abs_zip_path, mediafiles_dir)
    logger.debug(f"Zip file created: {abs_zip_path}")
    return str(abs_zip_path)


@shared_task
def create_mediafiles_zip(user_hash, mediafiles, abs_zip_path):
    """Create a zip file for media files in the background."""
    return _create_mediafiles_zip_file(mediafiles, abs_zip_path)


@shared_task
def execute_export_run(run_id, task_name, args, kwargs):
    """Create a tracked downloadable artifact using the existing export implementation."""
    from .export_runs import execute_export

    return execute_export(run_id, task_name, args, kwargs)


@shared_task
def cleanup_export_files():
    """Remove expired private export files without deleting their history."""
    from .export_runs import cleanup_exports

    return cleanup_exports()


@shared_task
def create_beta_stability_export(caiduser_id, observation_ids, profile_uuids, output_path, **options):
    """Recheck the user's scope and produce a beta-stability ZIP in the background."""
    from django.core.exceptions import ValidationError

    from .beta_stability_export import export_beta_stability
    from .views_beta_stability import authorized_observations, selected_profiles

    caiduser = models.CaIDUser.objects.get(pk=caiduser_id)
    observations = authorized_observations(caiduser, observation_ids)
    if set(observations.values_list("pk", flat=True)) != set(observation_ids):
        raise ValidationError("The observation selection is no longer accessible.")
    expected_parent = Path(settings.MEDIA_ROOT) / "users" / caiduser.hash
    tracked = (
        models.ExportArtifact.objects.filter(path=str(output_path), run__requested_by=caiduser, run__kind="export")
        .select_related("run")
        .first()
    )
    if tracked:
        from .export_runs import artifact_path

        artifact_path(tracked)
    elif Path(output_path).resolve().parent != expected_parent.resolve():
        raise ValidationError("Unexpected beta-stability export destination.")
    profiles = selected_profiles(observations, profile_uuids)
    export_beta_stability(observations, profiles, output_path, **options)
    return str(output_path)


@shared_task
def create_mediafiles_zip_with_metadata(user_hash, mediafiles, abs_zip_path, metadata_records):
    """Create a zip file with media files and metadata in the background."""
    return _create_mediafiles_zip_file(mediafiles, abs_zip_path, metadata_records)


@shared_task
def clean_old_mediafile_zips(dirpath: str, glob_pattern: str = "mediafiles_*.zip", max_age_days: int = 7):
    """Clean up zpped mediafiles older than a week files in the specified directory."""
    logger.debug(f"Cleaning up old mediafile zips in {dirpath}")
    dirpath = Path(dirpath)
    if not dirpath.exists():
        logger.warning(f"Directory {dirpath} does not exist. Skipping cleanup.")
        return

    now = datetime.datetime.now()
    for file in dirpath.glob(glob_pattern):
        file_age = now - datetime.datetime.fromtimestamp(file.stat().st_mtime)
        if file_age > datetime.timedelta(days=max_age_days):
            logger.debug(f"Removing old zip file: {file}")
            file.unlink()
        else:
            logger.debug(f"Keeping recent zip file: {file}")


def make_zipfile(output_filename: Path, source_dir: Path):
    """Make archive (zip, tar.gz) from a folder.

    Parameters
    ----------
    output_filename: Path of output file
    source_dir: Path to input directory
    """
    import shutil

    output_filename = Path(output_filename)
    source_dir = Path(source_dir)
    archive_type = "zip"

    shutil.make_archive(output_filename.parent / output_filename.stem, archive_type, root_dir=source_dir)


# remove this function. The 'detect' function does not exist anymore.
# def run_detection_async(uploaded_archive: UploadedArchive, link=None, link_error=None):
#     """Run detection and mask preparation on UploadedArchive."""
#     mediafiles = uploaded_archive.mediafile_set.all()
#     logger.debug(f"Running detection with {len(mediafiles)} records...")
#
#     csv_data = _prepare_dataframe_for_identification(mediafiles)
#     media_root = Path(settings.MEDIA_ROOT)
#     identity_metadata_file = media_root / uploaded_archive.outputdir / "detection_metadata.csv"
#     cropped_identity_metadata_file = (
#         media_root / uploaded_archive.outputdir / "detection_metadata.csv"
#     )
#     pd.DataFrame(csv_data).to_csv(identity_metadata_file, index=False)
#
#     # logger.debug("Calling run_detection and run_identification ...")
#     detect_sig = signature(
#         "detect",
#         kwargs={
#             "input_metadata_path": str(identity_metadata_file),
#             "output_metadata_path": str(cropped_identity_metadata_file),
#         },
#     )
#     tasks = chain(
#         detect_sig,
#         # simple_log_sig,
#         # identify_sig,
#     )
#     tasks.apply_async(
#         # link=identify_on_success.s(
#         link=detection_on_success_after_species_prediction.s(
#             # csv file should contain image_path, class_id, label
#             # input_metadata_file_path=str(identity_metadata_file),
#             # organization_id=uploaded_archive.owner.workgroup.id,
#             # output_json_file_path=str(output_json_file),
#             # top_k=3,
#             uploaded_archive_id=uploaded_archive.id,
#             # mediafiles=mediafiles,
#             # metadata_file=str(identity_metadata_file),
#             # mediafile_ids=mediafile_ids
#             # zip_file=os.path.relpath(str(output_archive_file), settings.MEDIA_ROOT),
#             # csv_file=os.path.relpath(str(output_metadata_file), settings.MEDIA_ROOT),
#         ),
#         link_error=on_error_with_uploaded_archive.s(
#             # uploaded_archive_id=uploaded_archive.id
#         ),
#     )
#


@shared_task(bind=True)
def on_error_with_uploaded_archive(
    self, task_id: str, *args, uploaded_archive_id: int, expected_taxon_task_id=None, **kwargs
):
    """Error callback invoked after running predict function in inference worker."""
    logger.critical(f"Worker task with id '{task_id}' failed due to unexpected internal error.")
    logger.debug(f"self={self}")
    logger.debug(f"args={args}")
    logger.debug(f"kwargs={kwargs}")
    result = self.AsyncResult(task_id)
    error_message = str(result.result) if result.failed() else "Taxon processing failed."
    archives = UploadedArchive.objects.filter(pk=uploaded_archive_id)
    if expected_taxon_task_id is not None:
        archives = archives.filter(taxon_task_id=expected_taxon_task_id, taxon_status="TAIP")
    archives.update(taxon_status="F", identification_status="F", finished_at=now(), status_message=error_message)
    logger.error(f"Detection error message: {error_message}")


@shared_task
def register_prepared_taxon_archive(
    uploaded_archive_id,
    prepare_task_id,
    manifest_path,
    output_archive_file,
    output_metadata_file,
    extract_identities,
    record_initial_provenance=None,
    defer_timestamps=False,
):
    """Register archive media before scheduling classification of the registered IDs."""
    archive = UploadedArchive.objects.get(pk=uploaded_archive_id)
    try:
        with transaction.atomic():
            archive = UploadedArchive.objects.select_for_update().get(pk=uploaded_archive_id)
            if archive.taxon_task_id != prepare_task_id or archive.taxon_status != "TAIP":
                return
            metadata = pd.read_csv(manifest_path, index_col=0)
            had_media = archive.mediafile_set.exists()
            deleted_paths = _source_archive_deleted_paths(archive)
            if record_initial_provenance is None:
                record_initial_provenance = (
                    not archive.import_finished
                    and not had_media
                    and not deleted_paths
                    and "source_archive_force_rebuild_paths" not in archive.import_mapping
                )
            metadata, source_paths = _filter_prepared_archive_manifest(archive, metadata, deleted_paths)
            metadata["media_id"] = pd.Series(index=metadata.index, dtype="Int64")
            locality = get_locality(archive.owner, str(archive.locality_at_upload))
            had_grouped_media = archive.mediafile_set.filter(sequence__isnull=False).exists()
            new_media_ids = set()
            for index, row in metadata.iterrows():
                status = _update_database_by_one_row_of_metadata(
                    metadata,
                    index,
                    row,
                    True,
                    False,
                    locality,
                    Path(settings.MEDIA_ROOT) / archive.outputdir,
                    400,
                    archive,
                    register_only=True,
                )
                if status == "created":
                    new_media_ids.add(int(metadata.at[index, "media_id"]))
            if not archive.import_finished:
                _restore_prepared_media_originals(archive, metadata, new_media_ids)
            mapping = dict(archive.import_mapping or {})
            if record_initial_provenance and "source_archive_nonregistered_paths" not in mapping:
                mapping["source_archive_nonregistered_paths"] = sorted(source_paths - set(metadata["original_path"]))
            mapping.pop("source_archive_force_rebuild_paths", None)
            if archive.import_mapping != mapping:
                archive.import_mapping = mapping
                archive.save(update_fields=["import_mapping"])
            needs_initial_grouping = not archive.import_finished and not had_media
            needs_automatic_grouping = archive.auto_recalculate_sequences and (
                new_media_ids or (not archive.import_finished and not had_grouped_media)
            )
            if defer_timestamps and new_media_ids:
                capture_time_tasks.start_capture_times(
                    archive.pk,
                    requested_by=archive.owner,
                    read_ocr=archive.import_mapping.get("read_timestamp_ocr") is True,
                    initial=True,
                    media_ids=new_media_ids,
                )
            elif needs_initial_grouping or needs_automatic_grouping:
                archive.make_sequences()
            if not archive.import_finished or new_media_ids:
                archive.locality_at_upload_object = archive.locality
                archive.save(update_fields=["locality_at_upload_object"])
                archive.update_earliest_and_latest_captured_at()
            metadata.to_csv(manifest_path, encoding="utf-8-sig")

            inference_id = str(uuid.uuid4())
            archive.taxon_task_id = inference_id
            archive.save(update_fields=["taxon_task_id"])
        _submit_registered_archive_inference(
            archive, inference_id, manifest_path, output_archive_file, output_metadata_file, extract_identities
        )
    except Exception:
        UploadedArchive.objects.filter(pk=uploaded_archive_id, taxon_task_id=archive.taxon_task_id).update(
            taxon_status="F",
            identification_status="F",
            finished_at=now(),
            status_message=traceback.format_exc(),
        )
        raise


def _submit_registered_archive_inference(
    archive,
    inference_id,
    manifest_path,
    output_archive_file,
    output_metadata_file,
    extract_identities,
    expected_retry_revision=None,
):
    callback = on_success_predict_taxon.s(
        uploaded_archive_id=archive.pk,
        zip_file=os.path.relpath(output_archive_file, settings.MEDIA_ROOT),
        csv_file=os.path.relpath(output_metadata_file, settings.MEDIA_ROOT),
        extract_identites=extract_identities,
        expected_taxon_task_id=inference_id,
        manifest_path=str(manifest_path),
        **({"expected_retry_revision": expected_retry_revision} if expected_retry_revision is not None else {}),
    )
    signature(
        "predict_prepared_media",
        kwargs={
            "archive": {
                "manifest_path": str(manifest_path),
                "output_dir": str(Path(settings.MEDIA_ROOT) / archive.outputdir),
                "output_archive_file": str(output_archive_file),
                "output_metadata_file": str(output_metadata_file),
            }
        },
    ).apply_async(
        task_id=inference_id,
        link=callback,
        link_error=on_error_with_uploaded_archive.s(
            uploaded_archive_id=archive.pk,
            expected_taxon_task_id=inference_id,
        ),
    )


@transaction.atomic
def queue_import_recovery(archive, revision, action, requested_by):
    """Resume a failed initial import using its verified registration manifest."""
    from .services import taxon_retry

    if action not in {"all", "classification", "times", "times_ocr"}:
        raise ValidationError("Unknown import recovery action.")
    archive = UploadedArchive.objects.select_for_update().get(pk=archive.pk)
    files, current_revision, protected = taxon_retry.targets(archive, lock=True)
    if current_revision != revision:
        raise ValidationError("The registered media changed. Review the upload again.")
    manifest = taxon_retry.recovery_manifest(archive, files, protected)
    if not manifest or archive.reclassification_status.get("state") in {"queued", "running"}:
        raise ValidationError("The registered media are unavailable for automatic recovery.")
    if action in {"all", "times", "times_ocr"}:
        capture_time_tasks.start_capture_times(
            archive.pk,
            requested_by=requested_by,
            initial=True,
            read_ocr=action == "times_ocr"
            or (action == "all" and archive.import_mapping.get("read_timestamp_ocr") is True),
            media_ids=[file["media_id"] for file in files],
        )
    if action in {"times", "times_ocr"}:
        return
    inference_id = str(uuid.uuid4())
    _run_taxon_classification_init_message(archive, commit=False)
    archive.taxon_task_id = inference_id
    archive.finished_at = None
    output_archive_file, _, output_metadata_file = _run_taxon_classification_init(archive, commit=True)

    def submit():
        try:
            _submit_registered_archive_inference(
                archive,
                inference_id,
                manifest,
                output_archive_file,
                output_metadata_file,
                archive.contains_identities,
                expected_retry_revision=revision,
            )
        except Exception:
            UploadedArchive.objects.filter(pk=archive.pk, taxon_task_id=inference_id, taxon_status="TAIP").update(
                taxon_status="F",
                identification_status="F",
                finished_at=now(),
                status_message="Could not queue import recovery.",
            )
            logger.exception("Could not resume import %s", archive.pk)

    transaction.on_commit(submit)


def _registered_source_paths(archive):
    """Return exact member paths from the upload's currently registered source media."""
    from .services.original_media import original_relative_path

    return sorted(
        {original_relative_path(media) for media in archive.mediafile_set.filter(added_directory__isnull=True)}
    )


def _source_archive_deleted_paths(archive):
    """Use explicit deletion tombstones and historical duplicate-review evidence."""
    from .services.media_deletion import DELETED_PATHS_KEY, historical_deleted_paths

    return set(archive.import_mapping.get(DELETED_PATHS_KEY, [])) | historical_deleted_paths(archive.pk)


def _archive_reprocessing_scope(archive, deleted_paths):
    """Recover a force-rebuild scope or limit reprocessing to the remaining registered media."""
    mapping = archive.import_mapping or {}
    if "source_archive_force_rebuild_paths" in mapping:
        return sorted(set(mapping["source_archive_force_rebuild_paths"]) - deleted_paths)
    if archive.import_finished or "source_archive_nonregistered_paths" in mapping:
        return sorted(set(_registered_source_paths(archive)) - deleted_paths)
    return None


def _source_archive_entries(archive):
    """Index all safe source member paths, including auxiliary and rejected files."""
    from zipfile import ZipFile

    from .services.original_media import archive_entries

    with archive.archivefile.open("rb") as stream, ZipFile(stream) as source:
        return archive_entries(source)


def _filter_prepared_archive_manifest(archive, metadata, deleted_paths):
    """Exclude ambiguous ZIP members and paths that are no longer in the registered scope."""
    from .services.original_media import safe_member_path

    entries = _source_archive_entries(archive)
    allowed = _archive_reprocessing_scope(archive, deleted_paths)
    allowed = set(entries) - deleted_paths if allowed is None else set(allowed)

    def valid_member(value):
        try:
            path = safe_member_path(value)
        except ValidationError:
            return None
        return path if path in allowed and len(entries.get(path, [])) == 1 else None

    metadata = metadata.copy()
    metadata["original_path"] = metadata["original_path"].map(valid_member)
    metadata = (
        metadata.dropna(subset=["original_path"]).drop_duplicates(subset=["original_path"]).reset_index(drop=True)
    )
    if metadata.empty:
        raise ValidationError("No unambiguous source media remain in the selected upload scope.")
    return metadata, set(entries)


def _restore_prepared_media_originals(archive, metadata, new_media_ids):
    """Keep originals and replace extraction-time dates with usable ZIP timestamps."""
    from zipfile import ZipFile

    from .services.original_media import (
        archive_entries,
        capture_time_from_zip,
        has_source_zip_times,
        restore_media_original,
    )

    registered = archive.mediafile_set.select_for_update().in_bulk(metadata["media_id"].tolist())
    for field in ("datetime", "datetime_source"):
        if field in metadata:
            metadata[field] = metadata[field].astype(object)
    preserve_zip_times = has_source_zip_times(archive)
    with archive.archivefile.open("rb") as stream, ZipFile(stream) as source:
        entries = archive_entries(source)
        for index, row in metadata.iterrows():
            media = registered[int(row["media_id"])]
            times = restore_media_original(media, stream, source, entries, preserve_zip_times=preserve_zip_times)
            if _is_missing_metadata_value(row.get("datetime")) or row.get("datetime_source") == "File system":
                timestamp, date_source = capture_time_from_zip(times)
                if timestamp is not None:
                    metadata.at[index, "datetime"] = timestamp
                    metadata.at[index, "datetime_source"] = date_source
                    if media.pk in new_media_ids:
                        media.captured_at = _parse_metadata_capture_time(timestamp)
                        media.metadata_json = {
                            **(media.metadata_json or {}),
                            "datetime": timestamp,
                            "datetime_source": date_source,
                        }
                        media.save(update_fields=["captured_at", "metadata_json"])


def queue_added_image_inference(media_id):
    """Submit only the registered image, using its persisted path."""
    media = MediaFile.objects.get(pk=media_id, added_directory__isnull=False)
    return signature(
        "predict_prepared_media",
        kwargs={"files": [{"media_id": media.pk, "media_type": media.media_type, "image_path": media.image_file.name}]},
    ).apply_async(link=apply_added_image_inference.s(media_id))


@shared_task
def create_original_media_zip(upload_id, output_path):
    """Build a private ZIP from the upload's currently registered original media."""
    from .services.original_media import write_original_export

    mediafiles = MediaFile.objects.filter(parent_id=upload_id).order_by("pk")
    write_original_export(mediafiles.iterator(), output_path, upload=UploadedArchive.objects.get(pk=upload_id))
    return output_path


@shared_task
@transaction.atomic
def apply_added_image_inference(results, media_id):
    """Apply one result once, preserving any edits made while inference ran."""
    from .services.automation_rules import notify_for_email_image

    if len(results) != 1 or results[0]["media_id"] != media_id or results[0]["detection_results"] is None:
        raise ValueError(f"Missing inference result for added media ID {media_id}.")
    media = MediaFile.objects.select_for_update().filter(pk=media_id, added_directory__isnull=False).first()
    if media is None or media.updated_by_id is not None:
        return
    metadata = media.metadata_json or {}
    if metadata.get("taxon_inference_complete"):
        return
    observations = list(media.observations.select_for_update())
    if any(
        not obs.is_no_detection_placeholder or obs.updated_by_id is not None or obs.taxon_verified
        for obs in observations
    ):
        return
    result = results[0]
    _apply_registered_detections(media, result)
    media.metadata_json = {**metadata, **result, "taxon_inference_complete": True}
    media.save(update_fields=["metadata_json"])
    notify_for_email_image(media)


def _apply_registered_detections(media, result):
    archive = media.parent
    fixed_taxon = archive.taxon_for_identification if archive.contains_single_taxon else None
    taxon = fixed_taxon or get_taxon(result["predicted_category"])
    _sync_observations_from_detection_results_atomic(
        media,
        result["detection_results"],
        taxon=taxon,
        predicted_taxon=get_taxon(result["predicted_category_raw"]),
        predicted_taxon_confidence=result["predicted_prob_raw"],
        taxon_confidence=None if fixed_taxon else _classification_confidence(result.get("predicted_prob")),
        use_detection_taxa=fixed_taxon is None,
        identity=None,
        identity_is_representative=False,
    )


@shared_task
def apply_taxon_retry(results, upload_id, task_id, expected):
    """Stage results in the callback and commit only a complete, still-current batch."""
    from .services import taxon_retry

    active = UploadedArchive.objects.filter(pk=upload_id, taxon_task_id=task_id, taxon_status="TAIP")
    try:
        with transaction.atomic():
            archive = active.select_for_update().first()
            if archive is None:
                return
            files, revision, _ = taxon_retry.targets(archive, lock=True)
            if revision != expected:
                raise ValidationError("The reviewed observations changed during classification.")
            taxon_retry.validate(results, files)
            media = archive.mediafile_set.in_bulk([file["media_id"] for file in files])
            for result in results:
                _apply_registered_detections(media[result["media_id"]], result)
            active.update(taxon_status="TAID", finished_at=now(), status_message="Classification complete.")
    except Exception:
        active.update(
            taxon_status="F",
            finished_at=now(),
            status_message="Classification failed or records changed. No detections were applied.",
        )
        raise


def queue_taxon_retry(archive, files, revision):
    """Reserve this reviewed scope under the archive lock and publish after commit."""
    if not files or archive.taxon_status == "TAIP" or not archive.import_finished:
        raise ValidationError("No eligible media files or processing is already in progress.")
    if archive.reclassification_status.get("state") in {"queued", "running"}:
        raise ValidationError("Wait until taxon reclassification finishes.")
    task_id = str(uuid.uuid4())
    archive.taxon_task_id = task_id
    archive.taxon_status = "TAIP"
    archive.status_message = "Classifying unreviewed media files"
    archive.started_at = now()
    archive.finished_at = None
    archive.save(update_fields=["taxon_task_id", "taxon_status", "status_message", "started_at", "finished_at"])

    def submit():
        try:
            signature("predict_prepared_media", kwargs={"files": files}).apply_async(
                task_id=task_id,
                link=apply_taxon_retry.s(archive.pk, task_id, revision),
                link_error=taxon_retry_failed.si(archive.pk, task_id),
            )
        except Exception:
            taxon_retry_failed(archive.pk, task_id)
            logger.exception("Could not queue classification for upload %s", archive.pk)

    transaction.on_commit(submit)


@shared_task
def taxon_retry_failed(upload_id, task_id):
    """Mark a classification retry as failed while it still owns the upload."""
    UploadedArchive.objects.filter(pk=upload_id, taxon_task_id=task_id, taxon_status="TAIP").update(
        taxon_status="F", finished_at=now(), status_message="Classification failed. No observations were changed."
    )


def make_thumbnail_for_uploaded_archive(uploaded_archive: UploadedArchive):
    """Make small image representing the upload."""
    logger.debug("making thumbnail for uploaded archive")
    output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir
    abs_thumbnail_path = output_dir / "thumbnail.jpg"
    csv_file = Path(settings.MEDIA_ROOT) / str(uploaded_archive.csv_file)
    df = pd.read_csv(csv_file)
    if len(df["image_path"]) > 0:
        image_path = list(df["image_path"].sample(1))[0]
        abs_pth = output_dir / "images" / image_path
        # make_thumbnail_from_directory(output_dir, thumbnail_path)
        make_thumbnail_from_file(abs_pth, abs_thumbnail_path, width=600)

        uploaded_archive.thumbnail = os.path.relpath(abs_thumbnail_path, settings.MEDIA_ROOT)


def run_species_prediction_async(
    uploaded_archive: UploadedArchive,
    *,
    extract_identites=False,
    force_init=False,
    require_empty=False,
    requested_by=None,
):
    """Prepare a ZIP import, then register and classify its media in separate tasks."""
    prepare_id = str(uuid.uuid4())
    with transaction.atomic():
        archive = UploadedArchive.objects.select_for_update().get(pk=uploaded_archive.pk)
        force_init = force_init or "source_archive_force_rebuild_paths" in archive.import_mapping
        if archive.reclassification_status.get("state") in {"queued", "running"}:
            raise ValidationError("Wait until taxon reclassification finishes.")
        if force_init and capture_time_tasks.capture_time_status(archive.pk).get("state") in {"queued", "running"}:
            raise ValidationError("Wait until timestamp extraction finishes.")
        if archive.email_import_month is not None:
            raise ValidationError("Email uploads use per-image classification.")
        if archive.taxon_status == "TAIP":
            raise ValidationError("Taxon processing is already running for this upload.")
        if require_empty and archive.mediafile_set.exists():
            raise ValidationError("Review registered media files before retrying classification.")
        if not archive.source_archive_available:
            if force_init:
                raise ValidationError("Force initialization requires the source ZIP, which is unavailable.")
            if require_empty or not archive.import_finished:
                raise ValidationError("The source ZIP is required to finish importing this upload.")
            from .services.reclassification import start_reclassification

            actor = requested_by or archive.owner
            if actor is None:
                raise ValidationError("An operator is required to start reclassification.")
            return start_reclassification(archive.pk, requested_by=actor)
        if force_init and archive.mediafile_set.exists():
            raise ValidationError("Review registered media files before retrying classification.")
        if archive.mediafile_set.filter(added_directory__isnull=False).exists():
            raise ValidationError("Archive-based classification is unavailable after images have been added.")
        deleted_paths = _source_archive_deleted_paths(archive)
        allowed_original_paths = _archive_reprocessing_scope(archive, deleted_paths)
        if force_init and allowed_original_paths is None and archive.mediafile_set.exists():
            allowed_original_paths = sorted(set(_registered_source_paths(archive)) - deleted_paths)
        if allowed_original_paths is None and deleted_paths:
            allowed_original_paths = sorted(set(_source_archive_entries(archive)) - deleted_paths)
        if allowed_original_paths == []:
            raise ValidationError("No registered source media remain to reprocess.")
        record_initial_provenance = (
            not archive.import_finished
            and not archive.mediafile_set.exists()
            and not deleted_paths
            and "source_archive_nonregistered_paths" not in archive.import_mapping
            and "source_archive_force_rebuild_paths" not in archive.import_mapping
        )
        _run_taxon_classification_init_message(archive, commit=False)
        if force_init:
            archive.import_finished = False
        archive.taxon_task_id = prepare_id
        output_archive_file, output_dir, output_metadata_file = _run_taxon_classification_init(archive, commit=True)
        defer_timestamps = not archive.import_finished

    try:
        if not force_init:
            update_metadata_csv_by_uploaded_archive(archive)

        manifest_path = str(output_dir / f"prepared-{prepare_id}.csv")
        signature(
            "prepare_taxon_archive",
            kwargs={
                "input_archive_file": str(Path(settings.MEDIA_ROOT) / archive.archivefile.name),
                "output_dir": str(output_dir),
                "output_metadata_file": str(output_metadata_file),
                "manifest_path": manifest_path,
                "contains_identities": archive.contains_identities,
                "force_init": force_init,
                "path_structure_regex": archive.path_structure_regex or None,
                "path_structure_mapping": archive.import_mapping.get("directory_mapping") or None,
                "allowed_original_paths": allowed_original_paths,
                "read_timestamp_ocr": False,
                "defer_timestamps": defer_timestamps,
            },
        ).apply_async(
            task_id=prepare_id,
            link=register_prepared_taxon_archive.si(
                archive.pk,
                prepare_id,
                manifest_path,
                str(output_archive_file),
                str(output_metadata_file),
                extract_identites,
                record_initial_provenance,
                defer_timestamps,
            ),
            link_error=on_error_with_uploaded_archive.s(
                uploaded_archive_id=archive.pk,
                expected_taxon_task_id=prepare_id,
            ),
        )
    except Exception:
        UploadedArchive.objects.filter(pk=archive.pk, taxon_task_id=prepare_id).update(
            taxon_status="F",
            identification_status="F",
            finished_at=now(),
            status_message=traceback.format_exc(),
        )
        logger.exception("Could not start archive preparation for upload %s", archive.pk)


@transaction.atomic
def reset_taxon_processing(upload_id, expected_task_id):
    """Release a stuck upload and invalidate the old worker task and its callbacks."""
    archive = UploadedArchive.objects.select_for_update().get(pk=upload_id)
    if archive.taxon_status != "TAIP" or archive.taxon_task_id != expected_task_id:
        return False
    task_id = archive.taxon_task_id
    if task_id:
        root = Path(settings.MEDIA_ROOT).resolve()
        output_dir = (root / archive.outputdir).resolve()
        if output_dir == root or not output_dir.is_relative_to(root):
            raise ValidationError("The upload has an invalid media directory.")
        output_dir.mkdir(parents=True, exist_ok=True)
        marker = output_dir / f".taxon-cancelled-{sha256(task_id.encode()).hexdigest()}"
        marker.touch()
        transaction.on_commit(lambda: current_app.control.revoke(task_id), robust=True)

    archive.taxon_task_id = ""
    archive.taxon_status = "F"
    if archive.identification_status == "TAIP":
        archive.identification_status = "F"
    archive.finished_at = now()
    archive.status_message = "Taxon processing was reset by an administrator. It can be started again."
    archive.save(
        update_fields=["taxon_task_id", "taxon_status", "identification_status", "finished_at", "status_message"]
    )
    return True


def _run_taxon_classification_init_message(uploaded_archive: UploadedArchive, commit: bool = False):
    uploaded_archive.taxon_status = "TAIP"
    uploaded_archive.identification_status = "TAIP"
    uploaded_archive.status_message = "Processing upload"

    if commit:
        uploaded_archive.save()


def _run_taxon_classification_init(uploaded_archive, commit: bool = False):
    # update record in the database
    output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir
    uploaded_archive.started_at = django.utils.timezone.now()
    output_archive_file = output_dir / "images.zip"
    output_metadata_file = output_dir / "metadata.csv"
    uploaded_archive.csv_file = output_metadata_file.relative_to(settings.MEDIA_ROOT).as_posix()
    if commit:
        uploaded_archive.save()
    return output_archive_file, output_dir, output_metadata_file


def _get_rel_and_abs_paths_based_on_csv_row(row: dict, output_dir: Path):
    abs_pth = output_dir / "images" / row["image_path"]
    rel_pth = os.path.relpath(abs_pth, settings.MEDIA_ROOT)
    if "vanilla_Path" in row:
        logger.debug(f"original_path={row['original_path']}")
    logger.debug(f"relative_pth={rel_pth}")

    return rel_pth, abs_pth


MEDIAFILE_VARIANT_CSV_COLUMNS = {
    "preview_path": "preview",
    "thumbnail_path": "thumbnail",
    "static_thumbnail_path": "static_thumbnail",
}


def _is_missing_metadata_value(value) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    return isinstance(value, str) and value.strip() == ""


def _parse_metadata_capture_time(value):
    """Interpret a prepared capture timestamp in the configured time zone."""
    if _is_missing_metadata_value(value):
        return None
    try:
        captured_at = pd.to_datetime(value)
        if pd.isnull(captured_at):
            return None
        if captured_at.tzinfo is None or captured_at.utcoffset() is None:
            captured_at = captured_at.replace(tzinfo=ZoneInfo(settings.TIME_ZONE))
        return captured_at
    except (ValueError, TypeError, OverflowError):
        logger.warning("Invalid capture timestamp %r", value, exc_info=True)
        return None


def _resolve_variant_rel_path(value, output_dir: Path) -> str | None:
    if _is_missing_metadata_value(value):
        return None

    variant_path = Path(str(value))
    if variant_path.is_absolute():
        abs_path = variant_path
    else:
        upload_relative_path = output_dir / variant_path
        media_root_relative_path = Path(settings.MEDIA_ROOT) / variant_path
        if upload_relative_path.exists() or not media_root_relative_path.exists():
            abs_path = upload_relative_path
        else:
            abs_path = media_root_relative_path

    if not abs_path.exists():
        return None
    return os.path.relpath(abs_path, settings.MEDIA_ROOT).replace("\\", "/")


def _apply_prepared_mediafile_variants(mf: MediaFile, row, output_dir: Path) -> bool:
    changed_fields = []
    for column_name, field_name in MEDIAFILE_VARIANT_CSV_COLUMNS.items():
        if column_name not in row:
            continue
        rel_path = _resolve_variant_rel_path(row[column_name], output_dir)
        if rel_path is None:
            continue
        field_file = getattr(mf, field_name)
        if field_file.name != rel_path:
            setattr(mf, field_name, rel_path)
            changed_fields.append(field_name)

    if changed_fields:
        mf.save(update_fields=changed_fields)
        return True
    return False


def _mediafile_variants_exist(mf: MediaFile) -> bool:
    for field_name in MEDIAFILE_VARIANT_CSV_COLUMNS.values():
        field_file = getattr(mf, field_name)
        if not field_file or not field_file.name:
            return False
        if not (Path(settings.MEDIA_ROOT) / field_file.name).exists():
            return False
    return True


def update_uploaded_archive_by_metadata_csv(
    uploaded_archive: UploadedArchive,
    thumbnail_width: int = 400,
    create_missing: bool = True,
    extract_identites: bool = False,
    require_registered_media: bool = False,
) -> None:
    """Extract filenames from uploaded archive CSV and create MediaFile objects.

    If the processing is repeated, the former Mediafiles are used and updated.
    If the MediaFile was updated by user, the update is skipped.
    """
    logger.debug("getting images from uploaded archive")
    csv_file = Path(settings.MEDIA_ROOT) / str(uploaded_archive.csv_file)
    logger.debug(f"{csv_file} {Path(csv_file).exists()}")

    output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir

    df = pd.read_csv(csv_file, index_col=0)
    if require_registered_media and (df["media_id"].isna().any() or not df["media_id"].is_unique):
        raise ValueError("Each result row must identify one unique registered media file.")

    locality = get_locality(uploaded_archive.owner, str(uploaded_archive.locality_at_upload))

    status_counts = StatusCounts()
    for index, row in tqdm.tqdm(df.iterrows(), total=len(df), desc="Updating database"):
        try:
            status = _update_database_by_one_row_of_metadata(
                df,
                index,
                row,
                create_missing,
                extract_identites,
                locality,
                output_dir,
                thumbnail_width,
                uploaded_archive,
                require_registered_media=require_registered_media,
            )
            status_counts.increment(status)
        except Exception:
            if require_registered_media:
                raise
            logger.error(f"Error during processing row {index}: {row}")
            logger.error(traceback.format_exc())
            status_counts.increment("error")

    logger.debug(f"{status_counts=}")
    # parallel calculation have problem:
    # joblib.externals.loky.process_executor.BrokenProcessPool:
    # A task has failed to un-serialize. Please ensure that the arguments of the function
    # are all picklable.

    # num_cores = multiprocessing.cpu_count()
    # Parallel(n_jobs=num_cores)(
    #    delayed(_update_database_by_one_row_of_metadata)
    #    (df, index, row, create_missing, extract_identites, locality,
    #    output_dir, thumbnail_width, uploaded_archive)
    #    for index, row in tqdm(df.iterrows())
    # )

    # get minimum and maximum datetime from df["datetime"]
    # convert datetime as string to datetime object
    # starts_at = pd.to_datetime(df["datetime"]).min()
    # ends_at = pd.to_datetime(df["datetime"]).max()
    # logger.debug(f"{starts_at=}, {ends_at=}")
    # uploaded_archive.starts_at = str(starts_at)
    # uploaded_archive.ends_at = str(ends_at)
    uploaded_archive.locality_at_upload_object = uploaded_archive.locality
    uploaded_archive.save(update_fields=["locality_at_upload_object"])


def _sync_observations_from_detection_results(mediafile, detection_results, **kwargs):
    """Atomically synchronize all observations produced by one detector result."""
    database = mediafile._state.db or "default"
    with transaction.atomic(using=database):
        models.MediaFile.objects.using(database).select_for_update().get(pk=mediafile.pk)
        return _sync_observations_from_detection_results_atomic(
            mediafile,
            detection_results,
            **kwargs,
        )


def _classification_confidence(value):
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if 0 <= score <= 1 else None


def _sync_observations_from_detection_results_atomic(
    mediafile,
    detection_results,
    *,
    taxon,
    predicted_taxon,
    predicted_taxon_confidence,
    identity,
    identity_is_representative,
    taxon_confidence=None,
    use_detection_taxa=True,
    orientation_score_threshold=0.5,
):
    """Replace automated observations, reusing the first row for the first detection."""
    observations = mediafile.observations.order_by("id")
    first_observation = observations.first() or mediafile.first_observation_get_or_create
    observations.exclude(pk=first_observation.pk).delete()

    if not detection_results:
        first_observation.taxon = None
        first_observation.taxon_assigned_by = None
        first_observation.taxon_verified = False
        first_observation.taxon_verified_at = None
        first_observation.predicted_taxon = None
        first_observation.predicted_taxon_confidence = None
        first_observation.identity = None
        first_observation.identity_is_representative = False
        first_observation.bbox_x_center = None
        first_observation.bbox_y_center = None
        first_observation.bbox_width = None
        first_observation.bbox_height = None
        first_observation.orientation = "N"
        first_observation.metadata_json = None
        first_observation.is_no_detection_placeholder = True
        first_observation.save(taxon_confidence=None)
        return False

    # The media summary usually already resolved both taxa for the first box.
    taxa = {item.name: item for item in (taxon, predicted_taxon) if item is not None}

    def resolve_taxon(name):
        if name not in taxa:
            taxa[name] = get_taxon(name)
        return taxa[name]

    from .services.taxon_hierarchy import import_taxon_paths

    paths = [
        path
        for detection in detection_results
        for path in (detection.get("classification") or {}).get("taxon_paths", [])
    ]
    if paths:
        taxa.update(import_taxon_paths(paths))

    orientation_codes = {"back": "B", "front": "F", "left": "L", "right": "R", "unknown": "U"}
    for index, detection_result in enumerate(detection_results):
        observation = first_observation if index == 0 else models.AnimalObservation(mediafile=mediafile)
        if index == 0:
            observation.identity = identity
            observation.identity_is_representative = identity_is_representative

        observation.taxon = taxon
        observation.taxon_assigned_by = None
        observation.predicted_taxon = predicted_taxon
        observation.predicted_taxon_confidence = predicted_taxon_confidence
        confidence = taxon_confidence
        # Older manifests only carry a media-level prediction. Preserve that fallback
        # and any explicit taxon, but always retain the raw prediction for each box.
        classification = detection_result.get("classification")
        if classification is None and "predicted_category_raw" in detection_result:
            classification = detection_result
        if classification:
            observation.predicted_taxon = resolve_taxon(classification["predicted_category_raw"])
            observation.predicted_taxon_confidence = _classification_confidence(classification["predicted_prob_raw"])
            if use_detection_taxa:
                observation.taxon = resolve_taxon(classification["predicted_category"])
                confidence = _classification_confidence(classification["predicted_prob"])
        x_min, y_min, x_max, y_max = detection_result["bbox"]
        height, width = detection_result["size"]
        observation.bbox_x_center = ((x_min + x_max) / 2) / width
        observation.bbox_y_center = ((y_min + y_max) / 2) / height
        observation.bbox_width = (x_max - x_min) / width
        observation.bbox_height = (y_max - y_min) / height

        orientation = detection_result["orientation"]
        orientation_score = detection_result["orientation_score"]
        if orientation in orientation_codes:
            if orientation_score < orientation_score_threshold:
                orientation = "unknown"
            observation.orientation = orientation_codes[orientation]
        else:
            logger.warning("Unknown orientation: %s in %s", orientation, mediafile.mediafile)
        observation.save(taxon_confidence=confidence)
    return True


def _update_database_by_one_row_of_metadata(
    df,
    index,
    row,
    create_missing,
    extract_identites,
    locality,
    output_dir,
    thumbnail_width,
    uploaded_archive,
    orientation_score_threshold=0.5,
    *,
    register_only=False,
    require_registered_media=False,
) -> str:
    # rel_pth, _ = _get_rel_and_abs_paths_based_on_csv_row(row, output_dir)
    logger.debug(f"Processing row {index}")
    print(f"Processing row {index}")
    image_abs_pth = output_dir / "images" / row["image_path"]
    image_rel_pth = image_abs_pth.relative_to(settings.MEDIA_ROOT)
    media_abs_pth = Path(row["absolute_media_path"])
    media_rel_pth = media_abs_pth.relative_to(settings.MEDIA_ROOT)

    def _get_row_value(column_name):
        if column_name not in row:
            return None
        value = row[column_name]
        if value is None or pd.isna(value):
            return None
        if isinstance(value, str):
            value = value.strip()
            if value == "":
                return None
        return value

    def _parse_mediafile_location():
        latitude = _get_row_value("latitude")
        longitude = _get_row_value("longitude")
        if latitude is None or longitude is None:
            return None
        try:
            lat = round(float(latitude), 3)
            lon = round(float(longitude), 3)
        except (TypeError, ValueError):
            logger.warning("Invalid latitude/longitude in row %s: lat=%s lon=%s", index, latitude, longitude)
            return None
        return f"{lat},{lon}"

    def _resolve_identity():
        unique_name = _get_row_value("unique_name")
        code = _get_row_value("code")
        juv_code = _get_row_value("juv_code")
        if unique_name is None and code is None and juv_code is None:
            return None

        workgroup = uploaded_archive.owner.workgroup
        identity = None
        if code is not None:
            identity = get_unique_code(code, workgroup=workgroup)
        elif unique_name is not None:
            identity = get_unique_name(str(unique_name), workgroup=workgroup)

        if identity is None:
            return None

        identity_updated = False
        if unique_name is not None and identity.name != str(unique_name):
            identity.name = str(unique_name)[:100]
            identity_updated = True
        if code is not None and identity.code != str(code):
            identity.code = str(code)[:50]
            identity_updated = True
        if juv_code is not None and identity.juv_code != str(juv_code):
            identity.juv_code = str(juv_code)[:50]
            identity_updated = True
        if identity_updated:
            identity.save()
        return identity

    identity_is_representative = False

    if require_registered_media:
        mf = uploaded_archive.mediafile_set.select_for_update().get(pk=int(row["media_id"]))
        if (
            mf.mediafile.name.replace("\\", "/") != media_rel_pth.as_posix()
            or mf.image_file.name.replace("\\", "/") != image_rel_pth.as_posix()
        ):
            raise ValueError(f"Registered media paths changed for media ID {mf.pk}.")
    else:
        mf = uploaded_archive.mediafile_set.filter(mediafile__in={str(media_rel_pth), media_rel_pth.as_posix()}).first()
        if mf is None and media_rel_pth != image_rel_pth:
            mf = uploaded_archive.mediafile_set.filter(
                mediafile__in={str(image_rel_pth), image_rel_pth.as_posix()}
            ).first()

    if mf is not None:
        # logger.debug("Using Mediafile generated before")
        status = "found"
    else:
        # convert pandas row to json
        if create_missing:
            # logger.debug(f"{row['detection_results']=}")

            mf = MediaFile(
                parent=uploaded_archive,
                # mediafile=str(image_rel_pth),
                mediafile=media_rel_pth.as_posix(),
                image_file=image_rel_pth.as_posix(),
                captured_at=_parse_metadata_capture_time(row.get("datetime")),
                locality=get_locality_from_metadata_row(uploaded_archive, row, locality),
                location=_parse_mediafile_location(),
                media_type=row["media_type"],
                # metadata_json=row["detection_results"],
                # metadata_json=metadata_json,
            )
            mf.save()

            # logger.debug(f"{uploaded_archive.contains_identities=}")
            # logger.debug(f"{uploaded_archive.contains_single_taxon=}")
            if uploaded_archive.contains_identities and uploaded_archive.contains_single_taxon:
                identity_is_representative = True
            if "original_path" in row:
                mf.original_filename = row["original_path"]
            # if "media_type" in row:
            #     mf.media_type = str(row["media_type"])
            # logger.debug(f"{mf.identity_is_representative}")

            mf.save()
            # observation.save()
            # logger.debug(f"Created new Mediafile {mf}")
            status = "created"
        else:
            df.loc[index, "deleted"] = True
            logger.debug(f"Mediafile {image_rel_pth} not found. Skipping.")
            # continue
            status = "deleted"
            return status

    if register_only:
        df.at[index, "media_id"] = mf.pk
        if status == "created":
            mf.metadata_json = {
                key: str(row[key])
                for key in ("datetime", "datetime_source")
                if not _is_missing_metadata_value(row.get(key))
            }
            mf.save(update_fields=["metadata_json"])
        return status

    identity = _resolve_identity()
    if require_registered_media and not uploaded_archive.import_finished:
        identity_is_representative = uploaded_archive.contains_identities and uploaded_archive.contains_single_taxon
    _apply_prepared_mediafile_variants(mf, row, output_dir)
    if not _mediafile_variants_exist(mf):
        # Fallback for legacy CSVs or manually repaired media directories.
        mf.make_thumbnail_for_mediafile_if_necessary(thumbnail_width=thumbnail_width)

    metadata_json = row.to_dict()
    for field in ("original_file_times", "original_file_sha256", "original_file_is_mediafile"):
        metadata_json.pop(field, None)
    # remove None and NaN values
    metadata_json = {k: v for k, v in metadata_json.items() if v is not None and not pd.isna(v)}
    if require_registered_media and (mf.metadata_json or {}).get("capture_time_managed"):
        for field in ("datetime", "datetime_source", "exif", "read_error"):
            metadata_json.pop(field, None)
    # logger.debug(f"{metadata_json=}")
    mf.metadata_json = {**(mf.metadata_json or {}), **metadata_json}

    # if the mediafile was updated by user, we believe into users input
    has_reviewed_observations = (
        require_registered_media
        and mf.observations.filter(Q(updated_by__isnull=False) | Q(taxon_verified=True)).exists()
    )
    if mf.updated_by is None and not has_reviewed_observations:
        status = status + " and not updated by user"
        # logger.debug(f"{row.keys()=}")
        # logger.debug(f"{uploaded_archive.contains_identities=}")
        # logger.debug(f"{row['predicted_category']=}")
        predicted_taxon = None
        predicted_taxon_confidence = None
        taxon_confidence = None

        # if archive is uploaded with known taxon, then do not use the predicted taxon.
        fixed_taxon = uploaded_archive.taxon_for_identification if uploaded_archive.contains_single_taxon else None
        if fixed_taxon:
            taxon = fixed_taxon
        else:
            taxon = get_taxon(row["predicted_category"])  # remove this
            taxon_confidence = _classification_confidence(row.get("predicted_prob"))
            # mf.first_observation.taxon = get_taxon(row["predicted_category"])  # remove this
        if "predicted_category_raw" in row:
            predicted_taxon = get_taxon(row["predicted_category_raw"])
            predicted_taxon_confidence = _classification_confidence(row["predicted_prob_raw"])
        # if len(mf.observations.all()) == 0:
        #     ao = mf.observations.create(
        #         mediafile=mf,
        #         taxon=taxon,
        #         # metadata_json=row.to_dict(),
        #     )
        # else:
        #     ao = mf.observations.first()
        #     # ao.metadata_json = row.to_dict()
        #     ao.taxon = taxon
        #     ao.save()
        logger.debug("  update mediafile in db with row of metadata")

        has_detection_results = False
        detection_results_provided = False
        try:
            if "detection_results" in row and not _is_missing_metadata_value(row["detection_results"]):
                detection_results_provided = True
                detection_results = ast.literal_eval(row["detection_results"])
                logger.debug(f"detection_results={detection_results}")
                has_detection_results = _sync_observations_from_detection_results(
                    mf,
                    detection_results,
                    taxon=taxon,
                    predicted_taxon=predicted_taxon,
                    predicted_taxon_confidence=predicted_taxon_confidence,
                    taxon_confidence=taxon_confidence,
                    use_detection_taxa=fixed_taxon is None and not row.get("taxon_from_spreadsheet", False),
                    identity=identity,
                    identity_is_representative=identity_is_representative,
                    orientation_score_threshold=orientation_score_threshold,
                )
        except Exception as e:
            if require_registered_media:
                raise
            logger.warning(f"Error during setting orientation in media file {mf.mediafile}: {e}")
            logger.debug(traceback.format_exc())

        if not detection_results_provided and not has_detection_results:
            observations = list(mf.observations.order_by("id")[:2])
            if not observations:
                observation = mf.observations.create()
            elif len(observations) == 1:
                observation = observations[0]
            else:
                observation = None
                logger.warning(
                    "Skipping row-level animal metadata for mediafile %s because it has multiple observations.",
                    mf.id,
                )
            if observation is not None:
                observation.identity = identity
                observation.identity_is_representative = identity_is_representative
                observation.taxon = taxon
                observation.taxon_assigned_by = None
                observation.predicted_taxon = predicted_taxon
                observation.predicted_taxon_confidence = predicted_taxon_confidence
                observation.save(taxon_confidence=taxon_confidence)

        mf.save(update_fields=["metadata_json"])
    return status

    # logger.debug(f"{mf}")


def get_locality_from_metadata_row(uploaded_archive: UploadedArchive, row, fallback_locality):
    """Prefer per-media locality parsed from path/spreadsheet over upload-wide locality."""
    for column in ("locality_name", "vanilla_location"):
        if column not in row:
            continue
        value = row[column]
        if value is None or pd.isna(value) or str(value).strip() == "":
            continue
        return get_locality(uploaded_archive.owner, str(value).strip())
    return fallback_locality


def update_metadata_csv_by_uploaded_archive(
    uploaded_archive: UploadedArchive,
    # thumbnail_width: int = 400, create_missing: bool = True
):
    """Update metadata CSV file by MediaFiles in UploadedArchive."""
    logger.debug("Updating metadata by uploaded archive...")
    output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir
    logger.debug(f"{uploaded_archive.csv_file=}")
    csv_file = Path(settings.MEDIA_ROOT) / str(uploaded_archive.csv_file)
    logger.debug(f"{csv_file=} {Path(csv_file).exists()}")

    if not Path(csv_file).exists():
        logger.warning(f"CSV file {csv_file} does not exist. Skipping.")
        return

    # _sync_metadata_by_checking_enlisted_mediafiles(csv_file, output_dir, uploaded_archive)
    _sync_metadata_by_creating_from_mediafiles(csv_file, output_dir, uploaded_archive)

    uploaded_archive.output_updated_at = django.utils.timezone.now()
    uploaded_archive.save()


def _sync_metadata_by_creating_from_mediafiles(csv_file, output_dir, uploaded_archive):
    mediafile_set = uploaded_archive.mediafile_set.all()
    if metadata_json_are_consistent(mediafile_set):
        df = create_dataframe_from_mediafiles(mediafile_set)
        df.to_csv(csv_file, encoding="utf-8-sig")
    else:
        csv_file.unlink()


def metadata_json_are_consistent(mediafiles: Generator[MediaFile, None, None]) -> bool:
    """Check if metadata JSONs are consistent."""
    for mf in mediafiles:
        metadata_row = copy.copy(mf.metadata_json)
        logger.debug(f"{metadata_row=}, {type(metadata_row)=}")
        if (metadata_row is None) or ("predicted_category" not in metadata_row):
            logger.debug("No enough information stored in webapp. " "The CSV file will be removed to be recreated.")
            return False
    return True


def create_dataframe_from_mediafiles(mediafiles: Generator[MediaFile, None, None]) -> pd.DataFrame:
    """Create DataFrame from MediaFiles."""
    records = []
    model_backed_export_fields = [
        "unique_name",
        "code",
        "juv_code",
        "locality name",
        "locality coordinates",
        "latitude",
        "longitude",
        "original_path",
        "datetime",
    ]
    # go over mediafiles in set
    for mf in mediafiles:
        # logger.debug(f"{mf.metadata_json=}, {type(mf.metadata_json)=}")
        metadata_row = copy.copy(mf.metadata_json)
        # logger.debug(f"{metadata_row=}, {type(metadata_row)=}")
        if (metadata_row is None) or ("predicted_category" not in metadata_row):
            metadata_row = {}
        for field_name in model_backed_export_fields:
            metadata_row.pop(field_name, None)

        taxon = mf.taxon_from_observations
        identity = mf.identity_from_observations
        if taxon:
            metadata_row["predicted_category"] = taxon.name
        if identity:
            metadata_row["unique_name"] = identity.name
        if mf.locality:
            metadata_row["locality name"] = mf.locality.name
            if mf.locality.location:
                metadata_row["locality coordinates"] = str(mf.locality.location)
        effective_location = mf.effective_location
        if effective_location and "," in str(effective_location):
            latitude, longitude = [part.strip() for part in str(effective_location).split(",", 1)]
            metadata_row["latitude"] = latitude
            metadata_row["longitude"] = longitude
        if mf.original_filename:
            metadata_row["original_path"] = mf.original_filename
        if identity:
            if identity.code:
                metadata_row["code"] = identity.code
            if identity.juv_code:
                metadata_row["juv_code"] = identity.juv_code
        if mf.captured_at:
            metadata_row["datetime"] = mf.captured_at.isoformat()
        metadata_row["uploaded_archive"] = mf.parent.name
        if mf.parent.locality_check_at:
            metadata_row["locality_check_at"] = mf.parent.locality_check_at

        records.append(metadata_row)
    df = pd.DataFrame.from_records(records)
    return df


def create_dataframe_from_mediafiles_NDOP(
    mediafiles: Generator[MediaFile, None, None],
) -> pd.DataFrame:
    """Create DataFrame from MediaFiles for NDOP and AOPK.

    NDOP = Nálezová databáze ochrany přírody
    AOPK = Agentura ochrany přírody a krajiny
    """
    records = []
    # go over mediafiles in set
    for i, mf in enumerate(mediafiles):
        # logger.debug(f"{mf.metadata_json=}, {type(mf.metadata_json)=}")
        # metadata_row = copy.copy(mf.metadata_json)
        # logger.debug(f"{metadata_row=}, {type(metadata_row)=}")
        metadata_row = {}
        # if (metadata_row is None) or ("predicted_category" not in metadata_row):
        #     metadata_row = {}

        metadata_row["PORADI"] = i + 1
        metadata_row["ID_NALEZ"] = mf.id

        taxon = mf.taxon_from_observations
        if taxon:
            metadata_row["DRUH"] = taxon.name
            metadata_row["CESKE_JMENO"] = ""
        if mf.parent and mf.parent.owner and mf.parent.owner.user:
            if mf.parent.owner.user.first_name and mf.parent.owner.user.last_name:
                metadata_row["AUTOR"] = mf.parent.owner.user.first_name + " " + mf.parent.owner.user.last_name
            else:
                metadata_row["AUTOR"] = mf.parent.owner.user.username
        # capture date
        if mf.captured_at:
            metadata_row["DATUM_OD"] = mf.captured_at.strftime("%Y%m%d")
            metadata_row["DATUM_DO"] = mf.captured_at.strftime("%Y%m%d")
        else:
            metadata_row["DATUM_OD"] = ""
            metadata_row["DATUM_DO"] = ""
            # if mf.parent.locality_check_at:
            #     metadata_row["locality_check_at"] = mf.parent.locality_check_at
        if mf.locality:
            metadata_row["NAZ_LOKAL"] = mf.locality.name
            metadata_row["ID_LOKAL"] = mf.locality.id
            if mf.locality.location:
                try:
                    lat, lon = str(mf.locality.location).split(",")

                    metadata_row["latitude"] = lat
                    metadata_row["longitude"] = lon

                    from pyproj import Transformer

                    # from WGS84 to S-JTSK
                    transformer = Transformer.from_crs("EPSG:4326", "EPSG:5514", always_xy=True)
                    x, y = transformer.transform(lon, lat)
                    metadata_row["X"] = x
                    metadata_row["Y"] = y

                except Exception as e:
                    logger.debug(traceback.format_exc())
                    logger.error(f"Error ({str(e)} during parsing location: {mf.locality.name}")
        metadata_row["ZDROJ"] = "caid.kky.zcu.cz"
        metadata_row["NEGATIV"] = 0
        metadata_row["POCET"] = ""
        metadata_row["POCITANO"] = ""

        records.append(metadata_row)
    df = pd.DataFrame.from_records(records)
    return df


def _sync_metadata_by_checking_enlisted_mediafiles(csv_file, output_dir, uploaded_archive):
    update_csv = False
    df = pd.read_csv(csv_file, index_col=0)
    df.rename(
        columns={
            "locality_name": "locality name",
            "locality_coordinates": "locality coordinates",
        },
        inplace=True,
    )
    logger.debug(f"{len(df)=}")
    df["deleted"] = True
    df["locality name"] = ""
    df["locality coordinates"] = ""
    # for fn in df["image_path"]:
    for index, row in df.iterrows():
        rel_pth, _ = _get_rel_and_abs_paths_based_on_csv_row(row, output_dir)

        try:
            mf = uploaded_archive.mediafile_set.get(mediafile=str(rel_pth))
            df.loc[index, "deleted"] = False
            logger.debug("Using Mediafile generated before")
        except MediaFile.DoesNotExist:
            df.loc[index, "deleted"] = True
            update_csv = True
            logger.debug(f"Mediafile {rel_pth} not found. The row will be removed from CSV.")
            continue
        # generate thumbnail if necessary
        mf.make_thumbnail_for_mediafile_if_necessary()

        ao = mf.observations.first()
        if ao:
            if ao.taxon:
                df.loc[index, "predicted_category"] = ao.taxon.name
                update_csv = True
            if ao.identity:
                df.loc[index, "unique_name"] = ao.identity.name
                update_csv = True
        if mf.locality:
            df.loc[index, "locality name"] = mf.locality.name
            if mf.locality.location:
                df.loc[index, "locality coordinates"] = str(mf.locality.location)
    # delete rows with missing mediafiles
    df = df[df["deleted"] == False]  # noqa: E712
    if update_csv:
        logger.debug(f"{len(df)=}")
        df.to_csv(csv_file, encoding="utf-8-sig")
        logger.debug(f"CSV updated. path={csv_file}")
    # return df, update_csv


@shared_task
def init_identification_on_success(*args, **kwargs):
    """Callback invoked after running init_identification function in inference worker."""
    logger.debug(f"{args=}")
    logger.debug(f"{kwargs=}")
    # models.Notification(message=f"Identification initialization finished. {args=} {kwargs=}").save()
    workgroup_id = kwargs.pop("workgroup_id")
    identification_model_id = kwargs.pop("identification_model_id", None)
    statistic_id = kwargs.pop("statistic_id", None)
    workgroup = WorkGroup.objects.get(id=workgroup_id)
    models.Notification.create_for(
        message=f"Identification initialization finished. {args=} {kwargs=}",
        workgroups=[workgroup],
        level=models.Notification.INFO,
    )
    output: dict = args[0]
    status = output["status"]
    finish_identification_run_statistic(
        statistic_id,
        "finished" if status == "DONE" else status.lower(),
        workgroup.identification_scheduled_init_task_id or "",
    )
    status = "Finished" if status == "DONE" else status
    workgroup.identification_init_status = status
    if "message" in output:
        message = output["message"]
    elif "error" in output:
        message = output["error"]
    else:
        message = ""
    workgroup.identification_init_message = message
    now = django.utils.timezone.now()
    workgroup.identification_init_at = now
    workgroup.identification_scheduled_init_task_id = None
    workgroup.identification_scheduled_init_eta = None
    if status == "Finished" and identification_model_id is not None:
        workgroup.identification_initialized_model_id = identification_model_id
    workgroup.save(
        update_fields=[
            "identification_init_status",
            "identification_init_message",
            "identification_init_at",
            "identification_scheduled_init_task_id",
            "identification_scheduled_init_eta",
            "identification_initialized_model",
        ]
    )
    logger.debug(f"{message=}")
    logger.debug(f"{workgroup=}")
    logger.debug(f"{workgroup.identification_init_at=}")
    logger.debug(f"{workgroup.hash=}")

    logger.debug("init_identification done.")
    if status == "Finished" and workgroup.identification_model_id == identification_model_id:
        schedule_reid_identification_for_workgroup(workgroup, delay_minutes=2)
    elif status == "Finished":
        schedule_init_identification_for_workgroup(workgroup)


@shared_task
def train_identification_on_success(*args, **kwargs):
    """Callback invoked after running init_identification function in inference worker."""
    logger.debug(f"{args=}")
    logger.debug(f"{kwargs=}")
    caiduser = None
    if "user_id" in kwargs:
        caiduser_id = kwargs.pop("caiduser_id")
        caiduser = models.CaIDUser.objects.get(id=caiduser_id)
    models.Notification.create_for(
        message=f"Task finished with error. {args=} {kwargs=}", users=[caiduser], level=models.Notification.INFO
    )
    workgroup_id = kwargs.pop("workgroup_id")
    workgroup = WorkGroup.objects.get(id=workgroup_id)
    output: dict = args[0]
    status = output["status"]
    status = "Finished" if status == "DONE" else status
    workgroup.identification_init_status = status
    if "message" in output:
        message = output["message"]
    elif "error" in output:
        message = output["error"]
    else:
        message = ""
    workgroup.identification_init_message = message
    now = django.utils.timezone.now()
    workgroup.identification_init_at = now
    workgroup.save()
    logger.debug(f"{message=}")
    logger.debug(f"{workgroup=}")
    logger.debug(f"{workgroup.identification_init_at=}")
    logger.debug(f"{workgroup.hash=}")

    logger.debug("init_identification done.")


@shared_task
def init_identification_on_error(*args, **kwargs):
    """Callback invoked after failing init_identification function in inference worker."""
    workgroup_id = kwargs.pop("workgroup_id", None)
    statistic_id = kwargs.pop("statistic_id", None)
    finish_identification_run_statistic(statistic_id, "failed")
    if workgroup_id is not None:
        workgroup = WorkGroup.objects.get(id=workgroup_id)
        workgroup.identification_init_status = "Failed"
        workgroup.identification_init_at = django.utils.timezone.now()
        workgroup.identification_init_message = f"Initialization failed. {args=} {kwargs=}"
        workgroup.identification_scheduled_init_task_id = None
        workgroup.identification_scheduled_init_eta = None
        workgroup.save(
            update_fields=[
                "identification_init_status",
                "identification_init_at",
                "identification_init_message",
                "identification_scheduled_init_task_id",
                "identification_scheduled_init_eta",
            ]
        )
    caiduser = None
    kwargs = dict(
        message=f"Task finished with error. {args=} {kwargs=}",
        level=models.Notification.ERROR,
    )
    if "user_id" in kwargs:
        caiduser_id = kwargs.pop("caiduser_id")
        caiduser = models.CaIDUser.objects.get(id=caiduser_id)
        kwargs["users"] = [caiduser]

    models.Notification.create_for(**kwargs).save()
    logger.error("init_identification done with error.")


@shared_task(bind=True)
def on_error(self, uuid, *args, **kwargs):
    """Callback invoked after failing init_identification function in inference worker."""
    logger.error("Process finished with error.")
    result = self.AsyncResult(uuid)
    error_message = result.result if result.failed() else "No error message available"
    logger.error(f"Error message: {error_message}")

    logger.debug(f"self={self}")
    logger.debug(f"args={args}")
    logger.debug(f"kwargs={kwargs}")


# @shared_task
@shared_task(bind=True)
def on_error_in_upload_processing(self, uuid, *args, **kwargs):
    """Callback invoked after failing init_identification function in inference worker."""
    logger.error("Process finished with error.")
    result = self.AsyncResult(uuid)
    error_message = result.result if result.failed() else "No error message available"
    logger.error(f"Upload processing with error: {error_message}")

    logger.debug(f"self={self}")
    logger.debug(f"args={args}")
    logger.debug(f"kwargs={kwargs}")
    statistic_id = kwargs.pop("statistic_id", None)
    finish_identification_run_statistic(statistic_id, "failed", uuid)
    kwargs = dict(
        message=f"Upload processing finished with error. {self} {args=} {kwargs=}",
        level=models.Notification.ERROR,
        json_message=dict(self=self, args=args, kwargs=kwargs),
    )
    models.Notification(**kwargs)
    # logger.debug(f"dir(self)={dir(self)}")


@shared_task(bind=True)
def log_output(self, output: dict, *args, **kwargs):
    """Callback invoked after running init_identification function in inference worker."""
    logger.debug("log_output")
    logger.debug(f"{output=}")
    logger.debug(f"{args=}")
    logger.debug(f"{kwargs=}")


#  remove this function  - it is not used
# @shared_task(bind=True)
# def detection_on_success_after_species_prediction(self, output: dict, *args, **kwargs):
#     """Finish detection and set status after species is predicted."""
#     logger.debug("detection on success")
#     logger.debug(f"{output=}")
#     logger.debug(f"{args=}")
#     logger.debug(f"{kwargs=}")
#     uploaded_archive_id: int = kwargs.pop("uploaded_archive_id")
#     uploaded_archive = UploadedArchive.objects.get(id=uploaded_archive_id)
#     if "status" not in output:
#         logger.critical(f"Unexpected error {output=} is missing 'status' field.")
#         uploaded_archive.taxon_status = "U"
#     elif output["status"] == "DONE":
#         uploaded_archive.taxon_status = "TAID"
#         uploaded_archive.status_message = str(uploaded_archive.status_message) + " Detection done."
#     else:
#         uploaded_archive.taxon_status = "F"
#         if "error" in output:
#             logger.error(f"{output['error']=}")
#             uploaded_archive.status_message = output["error"]
#         uploaded_archive.finished_at = django.utils.timezone.now()
#     uploaded_archive.save()


# @shared_task(bind=True)
# def detection_on_success(self, output: dict, *args, **kwargs):
#     """Callback invoked after running init_identification function in inference worker."""
#     logger.debug("detection on success")
#     logger.debug(f"{output=}")
#     logger.debug(f"{args=}")
#     logger.debug(f"{kwargs=}")
#
#     uploaded_archive_id: int = kwargs.pop("uploaded_archive_id")
#     uploaded_archive = UploadedArchive.objects.get(id=uploaded_archive_id)
#     uploaded_archive.taxon_status = "...detection done"
#     uploaded_archive.save()
#     identify_signature = signature(
#         "identify",
#         kwargs=kwargs,
#     )
#     identify_task = identify_signature.apply_async(
#         link=identify_on_success.s(
#             uploaded_archive_id=uploaded_archive_id,
#         ),
#         link_error=on_error_in_upload_processing.s(),
#     )
#     logger.debug(f"{identify_task=}")


@shared_task(bind=True)
def identify_on_success(self, output: dict, *args, **kwargs):
    """Callback invoked after running init_identification function in inference worker."""
    status = output.get("status", "unknown")
    logger.info(f"Identification task finished with status '{status}'. Updating database record.")

    logger.debug(f"self={self}")
    logger.debug(f"output={output}")
    logger.debug(f"args={args}")
    logger.debug(f"kwargs={kwargs}")

    uploaded_archive_id: int = kwargs.pop("uploaded_archive_id")
    statistic_id = kwargs.pop("statistic_id", None)
    uploaded_archive = UploadedArchive.objects.get(id=uploaded_archive_id)
    owner = uploaded_archive.owner
    workgroup = owner.workgroup

    try:
        if "status" not in output:
            finish_identification_run_statistic(statistic_id, "unknown")
            msg = f"Unexpected error {output=} is missing 'status' field."
            logger.critical(msg)
            uploaded_archive.identification_status = "U"
            uploaded_archive.status_message = msg
            uploaded_archive.save()
            workgroup.identification_reid_status = "Finished"
            workgroup.identification_reid_at = now()
            workgroup.identification_reid_message = msg
            workgroup.identification_scheduled_run_task_id = None
            workgroup.identification_scheduled_run_eta = None
            workgroup.save(
                update_fields=[
                    "identification_reid_status",
                    "identification_reid_at",
                    "identification_reid_message",
                    "identification_scheduled_run_task_id",
                    "identification_scheduled_run_eta",
                ]
            )

            # TODO - should the app return some error response to the user?
        elif output["status"] == "DONE":
            # load output file
            output_json_file = output["output_json_file"]
            with open(output_json_file, "r") as f:
                data = json.load(f)
            # logger.trace(f"Loaded output data: {data=}")
            assert "mediafile_ids" in data
            assert "pred_image_paths" in data
            assert "pred_class_ids" in data
            assert "pred_labels" in data
            assert "scores" in data
            assert "keypoints" in data

            processed = _store_identification_results(data, workgroup, [uploaded_archive.id], kwargs, statistic_id)
            if processed is None:
                return
            len_mediafile_ids = processed.get(uploaded_archive.id, 0)

            uploaded_archive.identification_status = "IAID"
            uploaded_archive.status_message = (
                f"Identification suggestions ready for "
                f"{count_label(len_mediafile_ids, 'observation')}."
            )
            uploaded_archive.save()
            logger.debug("Identication suggestions done.")
            # go over all uploaded archives of the workgroup
            if UploadedArchive.objects.filter(owner__workgroup=workgroup, identification_status="IAIP").count() == 0:
                # if there is no archive in the workgroup with status "IAIP", we can start identification
                workgroup.identification_reid_status = "Finished"
                workgroup.identification_reid_at = now()
                workgroup.identification_reid_message = (
                    f"Identification suggestions ready for {count_label(len_mediafile_ids, 'observation')}."
                )
                workgroup.identification_scheduled_run_task_id = None
                workgroup.identification_scheduled_run_eta = None
                workgroup.save(
                    update_fields=[
                        "identification_reid_status",
                        "identification_reid_at",
                        "identification_reid_message",
                        "identification_scheduled_run_task_id",
                        "identification_scheduled_run_eta",
                    ]
                )
                logger.debug(f"Workgroup {workgroup} identification status set to 'IAID'.")

        else:
            finish_identification_run_statistic(statistic_id, "failed")
            # identification failed
            uploaded_archive.identification_status = "F"
            uploaded_archive.save()
            message = "Identification failed. "
            if "error" in output:
                logger.error(f"{output['error']=}")
                message += output["error"]
                if output["error"] == "Input data is empty.":
                    message += " Try to check the taxa in the input data."

            uploaded_archive.status_message = message
            workgroup.identification_reid_status = "Finished"
            workgroup.identification_reid_at = now()
            workgroup.identification_reid_message = message
            workgroup.identification_scheduled_run_task_id = None
            workgroup.identification_scheduled_run_eta = None
            workgroup.save(
                update_fields=[
                    "identification_reid_status",
                    "identification_reid_at",
                    "identification_reid_message",
                    "identification_scheduled_run_task_id",
                    "identification_scheduled_run_eta",
                ]
            )
            logger.debug(f"{output=}")
            logger.error("Identification failed.")

    except Exception as e:
        finish_identification_run_statistic(statistic_id, "failed")
        uploaded_archive.identification_status = "F"
        uploaded_archive.status_message = f"Error during identification. {str(e)}"
        uploaded_archive.save()
        workgroup.identification_reid_status = "Finished"
        workgroup.identification_reid_at = now()
        workgroup.identification_reid_message = f"Error during identification. {str(e)}"
        workgroup.identification_scheduled_run_task_id = None
        workgroup.identification_scheduled_run_eta = None
        workgroup.save(
            update_fields=[
                "identification_reid_status",
                "identification_reid_at",
                "identification_reid_message",
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
            ]
        )
        logger.error(f"Error during identification: {e}")
        logger.error(traceback.format_exc())

        # TODO - should the app return some error response to the user?


@shared_task(bind=True)
def identify_bulk_on_success(self, output: dict, *args, **kwargs):
    """Callback invoked after running one bulk identification job for multiple uploads."""
    status = output.get("status", "unknown")
    logger.info("Bulk identification task finished with status '%s'.", status)

    workgroup_id: int = kwargs.pop("workgroup_id")
    uploaded_archive_ids: list[int] = kwargs.pop("uploaded_archive_ids")
    statistic_id = kwargs.pop("statistic_id", None)
    workgroup = WorkGroup.objects.get(id=workgroup_id)
    uploaded_archives = list(
        UploadedArchive.objects.filter(id__in=uploaded_archive_ids, owner__workgroup=workgroup).order_by("id")
    )

    try:
        if "status" not in output:
            finish_identification_run_statistic(statistic_id, "unknown")
            msg = f"Unexpected error {output=} is missing 'status' field."
            logger.critical(msg)
            for uploaded_archive in uploaded_archives:
                uploaded_archive.identification_status = "U"
                uploaded_archive.status_message = msg
                uploaded_archive.save(update_fields=["identification_status", "status_message"])
        elif output["status"] == "DONE":
            output_json_file = output["output_json_file"]
            with open(output_json_file, "r") as f:
                data = json.load(f)
            assert "mediafile_ids" in data
            assert "pred_image_paths" in data
            assert "pred_class_ids" in data
            assert "pred_labels" in data
            assert "scores" in data
            assert "keypoints" in data

            count_by_archive_id = _store_identification_results(
                data, workgroup, [archive.pk for archive in uploaded_archives], kwargs, statistic_id
            )
            if count_by_archive_id is None:
                return
            for uploaded_archive in uploaded_archives:
                processed_count = count_by_archive_id.get(uploaded_archive.id, 0)
                uploaded_archive.identification_status = "IAID"
                uploaded_archive.status_message = (
                    f"Identification suggestions ready for {count_label(processed_count, 'observation')}."
                )
                uploaded_archive.save(update_fields=["identification_status", "status_message"])

            workgroup.identification_reid_status = "Finished"
            workgroup.identification_reid_at = now()
            workgroup.identification_reid_message = (
                f"Identification suggestions ready for {count_label(sum(count_by_archive_id.values()), 'observation')} "
                f"across {count_label(len(uploaded_archives), 'upload')}."
            )
            workgroup.identification_scheduled_run_task_id = None
            workgroup.identification_scheduled_run_eta = None
            workgroup.save(
                update_fields=[
                    "identification_reid_status",
                    "identification_reid_at",
                    "identification_reid_message",
                    "identification_scheduled_run_task_id",
                    "identification_scheduled_run_eta",
                ]
            )
        else:
            finish_identification_run_statistic(statistic_id, "failed")
            message = "Identification failed. "
            if "error" in output:
                logger.error(f"{output['error']=}")
                message += output["error"]
                if output["error"] == "Input data is empty.":
                    message += " Try to check the taxa in the input data."
            for uploaded_archive in uploaded_archives:
                uploaded_archive.identification_status = "F"
                uploaded_archive.status_message = message
                uploaded_archive.save(update_fields=["identification_status", "status_message"])
            workgroup.identification_reid_status = "Finished"
            workgroup.identification_reid_at = now()
            workgroup.identification_reid_message = message
            workgroup.identification_scheduled_run_task_id = None
            workgroup.identification_scheduled_run_eta = None
            workgroup.save(
                update_fields=[
                    "identification_reid_status",
                    "identification_reid_at",
                    "identification_reid_message",
                    "identification_scheduled_run_task_id",
                    "identification_scheduled_run_eta",
                ]
            )
    except Exception as e:
        finish_identification_run_statistic(statistic_id, "failed")
        for uploaded_archive in uploaded_archives:
            uploaded_archive.identification_status = "F"
            uploaded_archive.status_message = f"Error during identification. {str(e)}"
            uploaded_archive.save(update_fields=["identification_status", "status_message"])
        workgroup.identification_reid_status = "Finished"
        workgroup.identification_reid_at = now()
        workgroup.identification_reid_message = f"Error during identification. {str(e)}"
        workgroup.identification_scheduled_run_task_id = None
        workgroup.identification_scheduled_run_eta = None
        workgroup.save(
            update_fields=[
                "identification_reid_status",
                "identification_reid_at",
                "identification_reid_message",
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
            ]
        )
        logger.error(f"Error during bulk identification: {e}")
        logger.error(traceback.format_exc())


@shared_task(bind=True)
def identify_bulk_on_error(self, uuid, *args, **kwargs):
    """Error callback for one bulk identification job serving multiple uploads."""
    logger.error("Bulk identification finished with error.")
    result = self.AsyncResult(uuid)
    error_message = result.result if result.failed() else "No error message available"
    logger.error(f"Bulk identification error: {error_message}")

    workgroup_id: int = kwargs.pop("workgroup_id")
    uploaded_archive_ids: list[int] = kwargs.pop("uploaded_archive_ids")
    statistic_id = kwargs.pop("statistic_id", None)
    finish_identification_run_statistic(statistic_id, "failed", uuid)
    workgroup = WorkGroup.objects.get(id=workgroup_id)
    uploaded_archives = UploadedArchive.objects.filter(id__in=uploaded_archive_ids, owner__workgroup=workgroup)
    for uploaded_archive in uploaded_archives:
        uploaded_archive.identification_status = "F"
        uploaded_archive.status_message = f"Identification failed. {error_message}"
        uploaded_archive.save(update_fields=["identification_status", "status_message"])

    workgroup.identification_reid_status = "Finished"
    workgroup.identification_reid_at = now()
    workgroup.identification_reid_message = f"Identification failed. {error_message}"
    workgroup.identification_scheduled_run_task_id = None
    workgroup.identification_scheduled_run_eta = None
    workgroup.save(
        update_fields=[
            "identification_reid_status",
            "identification_reid_at",
            "identification_reid_message",
            "identification_scheduled_run_task_id",
            "identification_scheduled_run_eta",
        ]
    )


@transaction.atomic
def _store_identification_results(data, workgroup, archive_ids, options, statistic_id):
    """Persist only outputs from the submitted input versions and selected uploads."""
    from .observation_embeddings import embedding_generation

    models.WorkGroup.objects.select_for_update().get(pk=workgroup.pk)
    statistic = None
    if statistic_id:
        statistic = (
            models.IdentificationRunStatistic.objects.select_for_update()
            .filter(pk=statistic_id, workgroup=workgroup)
            .first()
        )
        if statistic is None or statistic.finished_at:
            return None
    submitted = {}
    manifest = options.get("input_metadata_file")
    version = options.get("model_version")
    if not manifest or not version:
        logger.warning("Skipping identification output submitted before versioned reviews were enabled.")
        finish_identification_run_statistic(statistic_id, "finished")
        return {}
    if options.get("embedding_generation", 0) != embedding_generation(workgroup.pk):
        logger.info("Skipping identification output submitted before the feature reset for workgroup %s.", workgroup.pk)
        finish_identification_run_statistic(statistic_id, "finished")
        return None
    if version != model_version(workgroup.identification_model):
        logger.info("Skipping output from a previous identification model for workgroup %s.", workgroup.pk)
        finish_identification_run_statistic(statistic_id, "finished")
        return {}
    with open(manifest, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("observation_id") and row.get("input_version"):
                submitted[int(row["observation_id"])] = row["input_version"]
    counts = {}
    for index, mediafile_id in sorted(enumerate(data["mediafile_ids"]), key=lambda row: row[1]):
        archive_id = _prepare_mediafile_for_identification(
            data,
            index,
            mediafile_id,
            submitted,
            version,
            archive_ids,
            workgroup.pk,
            run_id=statistic_id,
            include_non_representative=options.get("include_non_representative", False),
        )
        if archive_id is not None:
            counts[archive_id] = counts.get(archive_id, 0) + 1
    finish_identification_run_statistic(statistic_id, "finished")
    return counts


@transaction.atomic
def _prepare_mediafile_for_identification(
    data,
    index,
    mediafile_id,
    submitted,
    version,
    archive_ids,
    workgroup_id,
    *,
    run_id=None,
    include_non_representative=False,
):
    """Replace the pending result for exactly one unchanged observation."""
    observation_ids = data.get("observation_ids") or []
    observation_id = observation_ids[index] if index < len(observation_ids) else None
    expected = submitted.get(observation_id)
    if not expected:
        return None

    mediafile = (
        MediaFile.objects.select_for_update(of=("self",))
        .filter(pk=mediafile_id, parent_id__in=archive_ids, parent__owner__workgroup_id=workgroup_id)
        .first()
    )
    if mediafile is None:
        return None
    observation = (
        mediafile.observations.select_for_update()
        .filter(pk=observation_id, is_no_detection_placeholder=False, identity__isnull=True)
        .first()
    )
    if observation is None or input_version(observation, mediafile) != expected:
        logger.info("Skipping stale identification output for observation %s.", observation_id)
        return None

    if run_id and MediafilesForIdentification.objects.filter(observation=observation, run_id__gte=run_id).exists():
        return None

    scores = data["scores"][index]
    candidates = []
    keypoints = data["keypoints"][index]
    root = Path(settings.MEDIA_ROOT).resolve()
    for rank, score in enumerate(scores):
        reference = (
            models.AnimalObservation.objects.filter(
                pk=data["pred_observation_ids"][index][rank],
                identity_id=data["pred_class_ids"][index][rank],
                identity__owner_workgroup_id=workgroup_id,
                is_no_detection_placeholder=False,
                mediafile__parent__owner__workgroup_id=workgroup_id,
            )
            .select_related("mediafile", "identity")
            .first()
        )
        if (
            reference is None
            or reference.pk == observation.pk
            or (not include_non_representative and not reference.identity_is_representative)
            or input_version(reference, reference.mediafile) != data["pred_reference_versions"][index][rank]
        ):
            continue
        try:
            feature_images = [
                Path(image).resolve().relative_to(root).as_posix()
                for image in (data["query_masked_path"][index], data["pred_masked_paths"][index][rank])
            ]
        except ValueError:
            continue
        candidates.append(
            models.MediafileIdentificationSuggestion(
                mediafile=reference.mediafile,
                reference_observation=reference,
                feature_images=feature_images,
                identity=reference.identity,
                score=score,
                paired_points=keypoints[rank] if rank < len(keypoints) else None,
                name=reference.identity.name,
            )
        )

    if not candidates:
        MediafilesForIdentification.objects.filter(observation=observation).delete()
        return mediafile.parent_id
    item, _ = MediafilesForIdentification.objects.update_or_create(
        observation=observation,
        defaults={"input_version": expected, "model_version": version, "provenance": "reid", "run_id": run_id},
    )
    item.top_mediafiles.all().delete()
    for candidate in candidates:
        candidate.for_identification = item
    models.MediafileIdentificationSuggestion.objects.bulk_create(candidates)
    return mediafile.parent_id


# def _identity_mismatch_waning(
#     top1_mediafile: MediaFile,
#     top2_mediafile: MediaFile,
#     top3_mediafile: MediaFile,
#     top_k_labels: list,
# ) -> None:
#     """Warn if the identity mismatch is detected."""


@shared_task(bind=True)
def simple_log(self, *args, **kwargs):
    """Simple log task."""
    logger.info(f"Applying simple log task with args: {args=}, {kwargs=}.")
    return {"status": "DONE"}


def schedule_reid_identification_for_workgroup(workgroup: models.WorkGroup, delay_minutes: int = 15):
    """Schedule reiidentification suggestions for a workgroup."""
    # Zruš předchozí naplánovaný task
    if workgroup.identification_scheduled_run_task_id:
        current_app.control.revoke(workgroup.identification_scheduled_run_task_id, terminate=True)

    eta = now() + timedelta(minutes=delay_minutes)
    if (workgroup.identification_scheduled_run_eta is None) or (eta > workgroup.identification_scheduled_run_eta):
        # if there is already scheduled re-identification, use that time
        task = run_identification_on_unidentified_for_workgroup_task.apply_async(args=[workgroup.id], eta=eta)

        workgroup.identification_scheduled_run_task_id = task.id
        workgroup.identification_scheduled_run_eta = eta
        workgroup.identification_reid_status = "Scheduled"
        workgroup.save(
            update_fields=[
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
                "identification_reid_status",
            ]
        )


@shared_task
def run_identification_on_unidentified_for_workgroup_task(workgroup_id: int):
    """Run identification on unidentified media files for a workgroup (task wrapper)."""
    return run_identification_on_unidentified_for_workgroup(workgroup_id)


def run_identification_on_unidentified_for_workgroup(
    workgroup_id: int, request=None, *, include_non_representative=False
):
    """Run identification suggestions in one batch for all eligible uploads in a workgroup."""
    logger.debug(f"Running identification suggestions for workgroup {workgroup_id}...")
    from .views import run_identification_bulk

    workgroup = WorkGroup.objects.get(pk=workgroup_id)
    if not workgroup.identification_model_is_initialized():
        workgroup.identification_reid_status = "Not initiated"
        workgroup.identification_reid_at = now()
        workgroup.identification_reid_message = "Waiting for initialization of the selected identification model."
        workgroup.identification_scheduled_run_task_id = None
        workgroup.identification_scheduled_run_eta = None
        workgroup.save(
            update_fields=[
                "identification_reid_status",
                "identification_reid_at",
                "identification_reid_message",
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
            ]
        )
        if request:
            from django.contrib import messages

            messages.error(request, "Identification is waiting for initialization of the selected model.")
        return False
    uploaded_archives = list(get_uploaded_archives_pending_identification(workgroup))
    upload_count = len(uploaded_archives)

    workgroup.identification_reid_status = "Processing"
    workgroup.identification_reid_at = now()
    workgroup.identification_reid_message = f"Preparing identification batch for {count_label(upload_count, 'upload')}."
    workgroup.save(
        update_fields=["identification_reid_status", "identification_reid_at", "identification_reid_message"]
    )
    models.Notification.create_for(
        message=f"Starting identification for workgroup {workgroup_id}...",
        workgroups=[workgroup],
        level=models.Notification.DEBUG,
    )

    selection = {"include_non_representative": True} if include_non_representative else None
    status_ok = run_identification_bulk(
        workgroup, uploaded_archives=uploaded_archives, **({"selection": selection} if selection else {})
    )
    if request:
        from django.contrib import messages

        if status_ok:
            messages.info(request, f"Identification started for {count_label(upload_count, 'upload')}.")
        else:
            messages.error(request, "No records for identification with the expected taxon.")

    if not status_ok:
        workgroup.identification_reid_status = "Finished"
        workgroup.identification_reid_at = now()
        workgroup.identification_reid_message = "No records available for identification."
        workgroup.identification_scheduled_run_task_id = None
        workgroup.identification_scheduled_run_eta = None
        workgroup.save(
            update_fields=[
                "identification_reid_status",
                "identification_reid_at",
                "identification_reid_message",
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
            ]
        )
        models.Notification.create_for(
            message=f"No records for identification in workgroup {workgroup}.",
            workgroups=[workgroup],
            level=models.Notification.ERROR,
        )

    logger.info(
        "Identification batch dispatched for workgroup %s: started=%s total=%s",
        workgroup.id,
        int(bool(status_ok)),
        upload_count,
    )


def schedule_init_identification_for_workgroup(workgroup: models.WorkGroup, delay_minutes: int = 10):
    """Fold former representative-only initialization triggers into the shared refresh."""
    from .observation_embeddings import schedule_embeddings

    return schedule_embeddings(workgroup.pk, delay_minutes=delay_minutes)


def schedule_init_identification_after_representative_upload(uploaded_archive: UploadedArchive) -> bool:
    """Schedule one final initialization after an identified base dataset finishes importing."""
    has_representatives = uploaded_archive.mediafile_set.filter(
        observations__identity__isnull=False,
        observations__identity_is_representative=True,
    ).exists()
    if not uploaded_archive.import_finished or not has_representatives:
        return False

    logger.debug(
        "Scheduling identification initialization after completed representative upload: upload=%s",
        uploaded_archive.id,
    )
    schedule_init_identification_for_workgroup(uploaded_archive.owner.workgroup, delay_minutes=0)
    return True


@shared_task
def init_identification(workgroup_id: int, selection: dict | None = None):
    """Initialize identification for a workgroup."""
    workgroup = WorkGroup.objects.get(pk=workgroup_id)

    process_for_message = "initialization"
    selection = selection or {}
    mediafiles_qs = workgroup.mediafiles_for_identification(
        uploaded_archive_ids=selection.get("uploaded_archive_ids"),
        sequence_ids=selection.get("sequence_ids"),
        mediafile_ids=selection.get("mediafile_ids"),
        # TODO select only files with finished import
        # require_import_finished=selection.get("require_import_finished", True),
        representative_only=selection.get("representative_only", True),
        require_identity=selection.get("require_identity", True),
        observation_taxon=selection.get(
            "observation_taxon",
            workgroup.default_taxon_for_identification if workgroup.check_taxon_before_identification else None,
        ),
        require_observations=selection.get("require_observations", False),
    )

    # set attribute media_file_used_for_init_identification
    logger.debug("Generating CSV for init_identification...")
    output_dir = Path(settings.MEDIA_ROOT) / workgroup.name
    output_dir.mkdir(exist_ok=True, parents=True)
    mediafiles_qs = mediafiles_qs.filter(media_type="image")
    csv_data = _prepare_dataframe_for_identification(
        mediafiles_qs,
        representative_only=selection.get("representative_only", True),
        require_identity=selection.get("require_identity", True),
        observation_taxon=selection.get(
            "observation_taxon",
            workgroup.default_taxon_for_identification if workgroup.check_taxon_before_identification else None,
        ),
    )
    valid_mediafile_ids = csv_data.get("mediafile_id")
    if valid_mediafile_ids is None:
        valid_mediafile_ids = list(mediafiles_qs.values_list("id", flat=True))
    valid_mediafiles_qs = MediaFile.objects.filter(id__in=valid_mediafile_ids)
    image_number, video_number = count_identification_media_types(valid_mediafiles_qs)
    statistic = create_identification_run_statistic(
        workgroup=workgroup,
        operation="init",
        image_number=image_number,
        video_number=video_number,
    )
    if not csv_data["image_path"]:
        finish_identification_run_statistic(statistic.id, "failed")
        workgroup.identification_init_at = django.utils.timezone.now()
        workgroup.identification_init_status = "ERROR"
        workgroup.identification_init_message = (
            "No readable representative images found for identification initialization."
        )
        workgroup.identification_scheduled_init_task_id = None
        workgroup.identification_scheduled_init_eta = None
        workgroup.save(
            update_fields=[
                "identification_init_at",
                "identification_init_status",
                "identification_init_message",
                "identification_scheduled_init_task_id",
                "identification_scheduled_init_eta",
            ]
        )
        logger.error(
            "No readable representative images found for identification initialization in workgroup %s.", workgroup.id
        )
        return

    valid_mediafiles_qs.update(used_for_init_identification=True)
    identity_metadata_file = output_dir / "init_identification.csv"
    pd.DataFrame(csv_data).to_csv(identity_metadata_file, index=False)
    logger.debug(f"{identity_metadata_file=}")
    workgroup.identification_init_at = django.utils.timezone.now()
    workgroup.identification_init_status = "Processing"
    workgroup.identification_init_model_path = str(workgroup.identification_model.model_path)
    workgroup.identification_init_message = (
        f"Using {len(csv_data['image_path'])}" + f"reference images for identification {process_for_message}."
    )
    workgroup.save()
    logger.debug(f"Calling {process_for_message} identification...")
    run_directory = output_dir / "reid_init_runs" / uuid.uuid4().hex
    run_directory.mkdir(parents=True)
    manifest_csv = run_directory / identity_metadata_file.name
    pd.DataFrame(csv_data).to_csv(manifest_csv, index=False)
    sig = identification_feature_job(workgroup, workgroup.identification_model, manifest_csv, "init")
    task = sig.apply_async(
        link=init_identification_on_success.s(
            workgroup_id=workgroup.id,
            identification_model_id=workgroup.identification_model_id,
            statistic_id=statistic.id,
            # uploaded_archive_id=uploaded_archive.id,
            # zip_file=os.path.relpath(str(output_archive_file), settings.MEDIA_ROOT),
            # csv_file=os.path.relpath(str(output_metadata_file), settings.MEDIA_ROOT),
        ),
        link_error=init_identification_on_error.s(
            workgroup_id=workgroup.id,
            statistic_id=statistic.id,
            # uploaded_archive_id=uploaded_archive.id
        ),
    )
    statistic.task_id = task.id
    statistic.save(update_fields=["task_id"])
    workgroup.identification_scheduled_init_task_id = task.id
    workgroup.identification_scheduled_init_eta = None
    workgroup.save(
        update_fields=[
            "identification_scheduled_init_task_id",
            "identification_scheduled_init_eta",
        ]
    )


def _find_mediafiles_for_identification(
    mediafile_paths: list,
) -> MediafilesForIdentification:
    """Find mediafiles for identification.

    :param mediafile_paths: List of paths of mediafiles to identify.
    :return: MediafilesForIdentification object.
    """
    pass


def assign_unidentified_to_identification(caiduser: CaIDUser, *, progress=None):
    """Assign unidentified media files to identification for the workgroup of the given user."""
    workgroup = caiduser.workgroup
    if workgroup is None:
        return
    observations = models.filter_observations_for_identification(
        models.AnimalObservation.objects.filter(
            mediafile__parent__owner__workgroup=workgroup, identity_review__isnull=True
        ),
        workgroup=workgroup,
        require_identity=False,
    ).select_related("mediafile")
    identities = list(IndividualIdentity.objects.filter(owner_workgroup=workgroup).exclude(name=""))

    records = progress(observations) if progress else observations.iterator()
    for observation in records:
        with transaction.atomic():
            mediafile = MediaFile.objects.select_for_update().get(pk=observation.mediafile_id)
            target = observations.filter(pk=observation.pk).first()
            if target is None:
                continue
            item, created = MediafilesForIdentification.objects.get_or_create(
                observation=target,
                defaults={"input_version": input_version(target, mediafile), "provenance": "filename"},
            )
            if not created:
                continue
            filename = mediafile.original_filename.lower()
            for identity in identities:
                score = 0.1 * (identity.name.lower() in filename) + 0.1 * bool(
                    identity.code and identity.code.lower() in filename
                )
                if not score:
                    continue
                reference = models.AnimalObservation.objects.filter(
                    identity=identity,
                    identity_is_representative=True,
                    is_no_detection_placeholder=False,
                    mediafile__parent__owner__workgroup=workgroup,
                ).first()
                if reference:
                    item.top_mediafiles.create(
                        identity=identity,
                        mediafile_id=reference.mediafile_id,
                        reference_observation=reference,
                        score=score,
                        name=identity.name,
                    )


@shared_task(bind=True)
def refresh_identities_suggestions_task(self, workgroup_id, limit=100):
    """Refresh identities suggestions task."""

    def report_progress(**progress):
        self.update_state(state="PROGRESS", meta=progress)

    result_id = compute_identity_suggestions(workgroup_id, limit, progress_callback=report_progress)
    return {"result_id": result_id}


@shared_task(bind=True)
def compute_identity_code_suggestions_task(self, workgroup_id: int):
    """Compute identity code suggestions with progress updates."""
    queryset = (
        IndividualIdentity.objects.filter(owner_workgroup_id=workgroup_id)
        .select_related("owner_workgroup")
        .order_by("id")
    )
    total = queryset.count()
    suggestion_ids: list[int] = []

    if total == 0:
        self.update_state(
            state="PROGRESS",
            meta={"current": 0, "total": 0, "matches": 0, "message": "No identities to scan."},
        )
        return {"suggestion_ids": [], "total": 0, "matches": 0}

    for index, identity in enumerate(queryset.iterator(chunk_size=200), start=1):
        if identity.identity_code_suggestion():
            suggestion_ids.append(identity.id)

        if index == 1 or index == total or index % 50 == 0:
            self.update_state(
                state="PROGRESS",
                meta={
                    "current": index,
                    "total": total,
                    "matches": len(suggestion_ids),
                    "message": f"Checked {index} of {count_label(total, 'identity')}.",
                },
            )

    return {"suggestion_ids": suggestion_ids, "total": total, "matches": len(suggestion_ids)}


def _outlier_jobs(path, organization_id, method, output_path):
    """Fan out after feature extraction. Both methods see exactly the same observation versions."""
    jobs = {}
    if method in {"average", "both"}:
        jobs["average"] = signature(
            "detect_identification_outliers",
            kwargs={
                "organization_id": organization_id,
                "input_metadata_file": str(path.with_name("queries.jsonl")),
                "output_csv_file": output_path,
            },
            queue="identification_worker",
        )
    references = path.with_name("references.jsonl")
    if method in {"closest", "both"} and references.stat().st_size:
        jobs["closest"] = signature(
            "compare_observations",
            kwargs={"references_path": str(references), "mode": "review_known"},
            queue="identification_worker",
        )
    args = (list(jobs), str(path), method)
    if not jobs:
        return combine_outlier_results.si([], *args)
    checks = group(list(jobs.values())) if len(jobs) > 1 else next(iter(jobs.values()))
    return checks | combine_outlier_results.s(*args)


@shared_task
def combine_outlier_results(outputs, names, manifest_path, method):
    """Join concurrent worker results before the existing review callback saves the run."""
    from .services.outlier_methods import combine

    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = json.loads(path.with_name("query_metadata.json").read_text(encoding="utf-8"))
    if isinstance(outputs, dict):
        outputs = [outputs]
    return combine(
        dict(zip(names, outputs, strict=True)),
        rows,
        method=method,
        gallery="all_identified" if manifest["include_non_representative"] else "representatives",
    )


def run_identification_outlier_detection_for_workgroup(
    workgroup: WorkGroup,
    *,
    method="average",
    gallery="all_identified",
    defer_submission=False,
):
    """Launch a single review run with one or both outlier methods."""
    from .services.outlier_methods import METHODS

    if method not in METHODS or gallery not in {"representatives", "all_identified"}:
        raise ValidationError("Select a valid detection method and reference set.")
    mediafiles_qs = (
        MediaFile.objects.filter(
            parent__owner__workgroup=workgroup,
            parent__import_finished=True,
            observations__identity__owner_workgroup=workgroup,
            media_type="image",
        )
        .select_related("locality", "sequence", "parent")
        .distinct()
        .order_by("id")
    )
    csv_data = _prepare_dataframe_for_identification(mediafiles_qs, require_identity=True)
    result = models.IdentificationOutlierSuggestionResult.objects.create(
        workgroup=workgroup,
        status="processing",
        task_id=str(uuid.uuid4()),
        message=f"{METHODS[method]} · {count_label(len(csv_data['observation_id']), "assigned observation")}",
        suggestions=[],
    )
    metadata_file = workgroup.file_path(f"identification_outliers_{result.pk}.csv")

    if not csv_data["observation_id"]:
        result.status = "done"
        result.message = "No eligible assigned observations in completed imports."
        result.save(update_fields=["status", "message"])
        return result, metadata_file

    _notify_identification_staff(
        workgroup,
        f"Identification outlier detection started for workgroup {workgroup}.",
        models.Notification.INFO,
        "caidapp:identification_outlier_suggestions_result",
        result.id,
    )

    def publish():
        try:
            metadata_file.parent.mkdir(exist_ok=True, parents=True)
            pd.DataFrame(csv_data).to_csv(metadata_file, index=False)
            identification_feature_job(
                workgroup,
                workgroup.identification_model,
                metadata_file,
                f"outliers_{method}",
                metadata_file.with_name(f"{metadata_file.stem}_extended.csv"),
                include_non_representative=gallery == "all_identified",
            ).apply_async(
                task_id=result.task_id,
                link=identification_outlier_detection_on_success.s(result_id=result.id),
                link_error=identification_outlier_detection_on_error.s(result_id=result.id),
            )
        except Exception as exc:
            logger.exception("Could not start identification outlier detection for workgroup %s", workgroup.id)
            result.status = "error"
            result.message = str(exc)
            result.save(update_fields=["status", "message"])
            _notify_identification_staff(
                workgroup,
                f"Identification outlier detection failed to start for workgroup {workgroup}: {exc}",
                models.Notification.ERROR,
                "caidapp:identification_outlier_suggestions_result",
                result.id,
            )

    if defer_submission:
        transaction.on_commit(publish)
    else:
        publish()
    return result, metadata_file


@shared_task
def identification_outlier_detection_on_success(output: dict, *args, **kwargs):
    """Persist worker output of identification outlier detection."""
    result_id = kwargs.pop("result_id")
    result = models.IdentificationOutlierSuggestionResult.objects.get(id=result_id)
    workgroup = result.workgroup

    status = output.get("status", "unknown")
    result.status = "done" if status == "DONE" else str(status).lower()
    result.message = output.get("error") or output.get("message", "")
    result.suggestions = _normalize_identification_outlier_suggestions(output.get("suggestions", []))
    result.save(update_fields=["status", "message", "suggestions"])

    if workgroup is not None:
        if result.status == "done":
            notification_message = f"Identification outlier detection finished for workgroup {workgroup}."
            level = models.Notification.INFO
        else:
            notification_message = (
                f"Identification outlier detection failed for workgroup {workgroup}: {result.message}"
            )
            level = models.Notification.ERROR
        _notify_identification_staff(
            workgroup,
            notification_message,
            level,
            "caidapp:identification_outlier_suggestions_result",
            result.id,
        )

    return result.id


def _resolve_mediafile_from_worker_path(path_str: str) -> MediaFile | None:
    """Resolve worker image path back to MediaFile when possible."""
    if not path_str:
        return None

    media_root = Path(settings.MEDIA_ROOT)
    normalized_path_str = str(path_str).replace("\\", "/").replace("/masked_images/", "/images/")
    try:
        relpath = Path(normalized_path_str).relative_to(media_root)
    except Exception:
        return None

    return MediaFile.objects.filter(image_file=relpath.as_posix()).first()


def _normalize_identification_outlier_suggestions(raw_suggestions: list[dict]) -> list[dict]:
    """Enrich worker suggestions with API-side mediafile ids for the current UI."""
    normalized = []
    for raw_item in raw_suggestions or []:
        item = dict(raw_item)

        if not item.get("suspicious_mediafile_id") and item.get("suspicious_path"):
            suspicious_mediafile = _resolve_mediafile_from_worker_path(item["suspicious_path"])
            if suspicious_mediafile is not None:
                item["suspicious_mediafile_id"] = suspicious_mediafile.id

        candidate_items = []
        for raw_candidate in item.get("suggestions", []):
            candidate = dict(raw_candidate)
            if not candidate.get("mediafile_id"):
                candidate_path = candidate.get("mediafile_path") or candidate.get("candidate_path")
                if candidate_path:
                    candidate_mediafile = _resolve_mediafile_from_worker_path(candidate_path)
                    if candidate_mediafile is not None:
                        candidate["mediafile_id"] = candidate_mediafile.id
            candidate_items.append(candidate)

        item["suggestions"] = candidate_items
        normalized.append(item)

    return normalized


@shared_task(bind=True)
def identification_outlier_detection_on_error(self, task_id: str, *args, **kwargs):
    """Persist worker error of identification outlier detection."""
    result_id = kwargs.pop("result_id")
    result = models.IdentificationOutlierSuggestionResult.objects.get(id=result_id)
    async_result = self.AsyncResult(task_id)
    error_message = str(async_result.result) if async_result.failed() else "Unknown worker error."

    result.status = "error"
    result.message = error_message
    result.save(update_fields=["status", "message"])

    if result.workgroup is not None:
        _notify_identification_staff(
            result.workgroup,
            f"Identification outlier detection failed for workgroup {result.workgroup}: {error_message}",
            models.Notification.ERROR,
            "caidapp:identification_outlier_suggestions_result",
            result.id,
        )

    return result.id


def _notify_identification_staff(workgroup, message: str, level: int, route: str, result_id: int) -> None:
    """Send diagnostic job updates only to staff in the current workgroup."""
    staff_users = list(workgroup.caiduser_set.filter(user__is_staff=True))
    if staff_users:
        try:
            models.Notification.create_for(
                message=message,
                level=level,
                users=staff_users,
                link_url_name=route,
                link_url_kwargs={"result_id": result_id},
                link_label="View result",
            )
        except Exception:
            logger.exception("Could not notify staff about identification job %s", result_id)


def _notify_similar_pair_staff(result, message: str, level: int) -> None:
    _notify_identification_staff(
        result.workgroup,
        message,
        level,
        "caidapp:similar_identity_pairs_result",
        result.id,
    )


@shared_task(name="caidapp.tasks.prepare_pixel_identity_pairs")
def prepare_pixel_identity_pairs(result_id: int, pixel_only=False, attempt=0) -> int:
    """Wait for incremental hashes, then snapshot object-level matches independently of ReID."""
    from . import duplicate_hashes as hashes

    result = models.IdentificationSimilarPairResult.objects.select_related("workgroup").get(pk=result_id)
    if result.pixel_status != "processing":
        return result.id
    try:
        hashes.recover_group(result.workgroup_id)
        media = hashes.group_media(result.workgroup_id)
        pending = media.filter(hashes._needs_hash()).count()
        if pending:
            if attempt >= 240:
                raise ValueError("Image fingerprint preparation did not finish. Check the duplicate worker and retry.")
            schedule = models.DuplicateHashSchedule.objects.filter(workgroup_id=result.workgroup_id).first()
            if attempt == 0 or not schedule or (not schedule.task_id and not schedule.active_scan_id):
                hashes.schedule_hashes(result.workgroup_id, immediate=True)
            models.IdentificationSimilarPairResult.objects.filter(pk=result.pk).update(
                pixel_message= (
                    f"Waiting for fingerprints for {count_label(pending, 'media file')}. "
                    f"Existing fingerprints are reused."
                )
            )
            prepare_pixel_identity_pairs.apply_async(
                args=[result.pk, pixel_only, attempt + 1], countdown=15, queue="celery"
            )
            return result.id

        with transaction.atomic():
            models.WorkGroup.objects.select_for_update().get(pk=result.workgroup_id)
            hashes.refresh_identity_suggestions(result.workgroup_id)
            suggestions = list(
                models.DuplicateIdentitySuggestion.objects.filter(workgroup_id=result.workgroup_id, active=True)
                .select_related("identity_a", "identity_b")
                .order_by("pk")
            )
        pairs = []
        for suggestion in suggestions:
            if not suggestion.evidence:
                continue
            sample = suggestion.evidence[0]
            pair = {"similarity": len(suggestion.evidence), "evidence": suggestion.evidence}
            for side in ("a", "b"):
                identity = getattr(suggestion, f"identity_{side}")
                pair[f"class_id_{side}"] = identity.pk
                pair[f"label_{side}"] = identity.name
                pair[f"mediafile_{side}_id"] = sample[f"mediafile_{side}"]
            pairs.append(pair)
        failed = media.filter(Q(hash_status="error") | Q(media_type="image", pixel_sha256="")).count()
        message = (
            f"Found {count_label(len(pairs), 'identity pair')} sharing "
            f"identical image pixels and matching object locations."
        )
        if failed:
            message += (
                f" {count_label(failed, 'media file')} could not be "
                f"fingerprinted; results cover available fingerprints."
            )
        values = {"pixel_pairs": pairs, "pixel_status": "done", "pixel_message": message}
        if pixel_only:
            values.update(status="done", message=message, finished_at=now())
        models.IdentificationSimilarPairResult.objects.filter(pk=result.pk).update(**values)
    except Exception as exc:
        logger.exception("Could not prepare pixel-based identity suggestions for result %s", result.pk)
        values = {"pixel_status": "error", "pixel_message": str(exc)}
        if pixel_only:
            values.update(status="error", message=str(exc), finished_at=now())
        models.IdentificationSimilarPairResult.objects.filter(pk=result.pk).update(**values)
    return result.id


def run_similar_identity_pairs_for_workgroup(
    workgroup: WorkGroup, *, pixel_only=False, defer_submission=False
) -> models.IdentificationSimilarPairResult:
    """Create a run and queue metadata preparation outside the HTTP request."""
    result = models.IdentificationSimilarPairResult.objects.create(
        workgroup=workgroup,
        message="Preparing name matches and identified observations for the similarity search.",
        task_id=str(uuid.uuid4()),
        pixel_status="processing",
    )
    if not pixel_only:
        result.input_csv_filename = f"identification_similar_pairs_{result.id}.csv"
        result.output_csv_filename = f"identification_similar_pairs_{result.id}_most_similar.csv"
        result.save(update_fields=["input_csv_filename", "output_csv_filename"])

    if defer_submission:
        transaction.on_commit(lambda: _publish_similar_identity_pairs(result, workgroup, pixel_only))
    else:
        _publish_similar_identity_pairs(result, workgroup, pixel_only)
    return result


def _publish_similar_identity_pairs(result, workgroup, pixel_only):
    try:
        prepare_pixel_identity_pairs.apply_async(args=[result.pk, pixel_only], queue="celery", retry=False)
    except Exception as exc:
        result.pixel_status = "error"
        result.pixel_message = str(exc)
        if pixel_only:
            result.status = "error"
            result.message = str(exc)
            result.finished_at = now()
        result.save(update_fields=["pixel_status", "pixel_message", "status", "message", "finished_at"])
    if pixel_only:
        return

    try:
        prepare_similar_identity_pairs.apply_async(
            args=[result.id],
            task_id=result.task_id,
            queue="celery",
            retry=False,
        )
        logger.info("Queued similar pair metadata preparation result_id=%s task_id=%s", result.id, result.task_id)
    except Exception as exc:
        logger.exception("Could not queue similar identity pair search for workgroup %s", workgroup.id)
        result.status = "error"
        result.message = str(exc)
        result.finished_at = now()
        result.save(update_fields=["status", "message", "finished_at"])
        _notify_similar_pair_staff(
            result,
            f"Similar identity pair search failed for workgroup {workgroup}: {exc}",
            models.Notification.ERROR,
        )


@shared_task(name="caidapp.tasks.prepare_similar_identity_pairs")
def prepare_similar_identity_pairs(result_id: int) -> int:
    """Build the CSV in the API worker, then submit the comparison to the GPU worker."""
    result = models.IdentificationSimilarPairResult.objects.select_related("workgroup").get(id=result_id)
    if result.status != "processing":
        return result.id
    workgroup = result.workgroup
    logger.info("Preparing similar pair input result_id=%s workgroup_id=%s", result.id, workgroup.id)
    try:
        result.name_pairs = _prepare_name_identity_pairs(workgroup)
        result.save(update_fields=["name_pairs"])
        mediafiles = (
            MediaFile.objects.filter(
                parent__owner__workgroup=workgroup,
                observations__identity__isnull=False,
                media_type="image",
            )
            .select_related("locality", "sequence", "parent")
            .distinct()
            .order_by("id")
        )
        csv_data = _prepare_dataframe_for_identification(mediafiles, require_identity=True)
        metadata_file = workgroup.file_path(result.input_csv_filename)
        metadata_file.parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(csv_data).to_csv(metadata_file, index=False)

        if len(set(csv_data["class_id"])) < 2:
            raise ValueError("At least two different identities with available media files are required.")

        result.message = f"Comparing {count_label(len(csv_data['image_path']), "identified observation")}."
        result.save(update_fields=["message"])
        job = identification_feature_job(
            workgroup,
            workgroup.identification_model,
            metadata_file,
            "detect_most_similar",
            workgroup.file_path(result.output_csv_filename),
        ).apply_async(
            link=similar_identity_pairs_on_success.s(result_id=result.id),
            link_error=similar_identity_pairs_on_error.s(result_id=result.id),
        )
        result.task_id = job.id
        result.save(update_fields=["task_id"])
        logger.info(
            "Queued similar pair comparison result_id=%s task_id=%s observations=%s",
            result.id,
            job.id,
            len(csv_data["image_path"]),
        )
        _notify_similar_pair_staff(
            result,
            f"Similar identity pair search started for workgroup {workgroup}.",
            models.Notification.INFO,
        )
    except Exception as exc:
        logger.exception("Could not prepare similar identity pair search for workgroup %s", workgroup.id)
        result.status = "error"
        result.message = str(exc)
        result.finished_at = now()
        result.save(update_fields=["status", "message", "finished_at"])
        _notify_similar_pair_staff(
            result,
            f"Similar identity pair search failed for workgroup {workgroup}: {exc}",
            models.Notification.ERROR,
        )
    return result.id


def _prepare_name_identity_pairs(workgroup, limit=20):
    """Keep every exact name/code match and up to limit other ranked matches from the shared matcher."""
    suggestions_id = compute_identity_suggestions(workgroup.id)
    ranked = models.MergeIdentitySuggestionResult.objects.get(pk=suggestions_id).suggestions
    suggestions = [pair for pair in ranked if pair[2] == 0] + [pair for pair in ranked if pair[2] > 0][:limit]
    identity_ids = {identity_id for source_id, target_id, _ in suggestions for identity_id in (source_id, target_id)}
    identities = IndividualIdentity.objects.filter(pk__in=identity_ids, owner_workgroup=workgroup).in_bulk()
    previews = {}
    for identity_id in identities:
        observation = (
            models.AnimalObservation.objects.filter(
                identity_id=identity_id,
                is_no_detection_placeholder=False,
                mediafile__parent__owner__workgroup=workgroup,
            )
            .select_related("mediafile")
            .order_by("-identity_is_representative", "-mediafile__captured_at", "-id")
            .first()
        )
        previews[identity_id] = observation.mediafile if observation else None
    pairs = []
    for source_id, target_id, distance in suggestions:
        if source_id not in identities or target_id not in identities:
            continue
        pair = {"similarity": distance}
        for side, identity_id in (("a", source_id), ("b", target_id)):
            mediafile = previews[identity_id]
            pair[f"class_id_{side}"] = identity_id
            pair[f"label_{side}"] = identities[identity_id].name
            pair[f"mediafile_{side}_id"] = mediafile.pk if mediafile else None
            pair[f"path_{side}"] = mediafile.original_filename if mediafile else ""
        pairs.append(pair)
    return pairs


def _normalize_similar_identity_pairs(raw_pairs: list[dict], workgroup: WorkGroup) -> list[dict]:
    """Resolve worker paths and identity IDs while keeping the source scores intact."""
    normalized = []
    excluded_pairs = models.MergeIdentitySuggestionExclusion.excluded_pair_ids(workgroup)
    for raw_pair in raw_pairs or []:
        if not isinstance(raw_pair, dict):
            continue
        pair = dict(raw_pair)
        if not pair.get("path_a") or not pair.get("path_b") or pair["path_a"] == pair["path_b"]:
            continue
        try:
            identity_a_id = int(pair["class_id_a"])
            identity_b_id = int(pair["class_id_b"])
        except (KeyError, TypeError, ValueError):
            continue
        if identity_a_id == identity_b_id:
            continue
        if tuple(sorted((identity_a_id, identity_b_id))) in excluded_pairs:
            continue
        identity_ids = set(
            IndividualIdentity.objects.filter(
                owner_workgroup=workgroup,
                id__in=[identity_a_id, identity_b_id],
            ).values_list("id", flat=True)
        )
        if identity_ids != {identity_a_id, identity_b_id}:
            continue
        for side in ("a", "b"):
            mediafile = _resolve_similar_pair_mediafile(pair[f"path_{side}"], workgroup)
            if mediafile is not None:
                pair[f"mediafile_{side}_id"] = mediafile.id
        normalized.append(pair)
    return normalized


def _resolve_similar_pair_mediafile(path_str: str, workgroup: WorkGroup) -> MediaFile | None:
    """Resolve either an image or the selected still frame of a video in this workgroup."""
    normalized_path = str(path_str).replace("/masked_images/", "/images/").replace("\\masked_images\\", "\\images\\")
    try:
        relative_path = Path(normalized_path).relative_to(Path(settings.MEDIA_ROOT))
    except ValueError:
        return None
    filename = relative_path.as_posix()
    return (
        MediaFile.objects.filter(parent__owner__workgroup=workgroup)
        .filter(Q(image_file=filename) | Q(static_thumbnail=filename) | Q(preview=filename) | Q(thumbnail=filename))
        .first()
    )


@shared_task
def similar_identity_pairs_on_success(output: dict, *args, **kwargs):
    """Store normalized similar-identity pairs or an error and notify staff once processing ends."""
    result = models.IdentificationSimilarPairResult.objects.get(id=kwargs["result_id"])
    if result.status != "processing":
        return result.id
    if not isinstance(output, dict):
        output = {}

    if output.get("status") == "DONE":
        result.status = "done"
        result.message = output.get("message", "Similar identity pair search finished.")
        result.mega_pairs = _normalize_similar_identity_pairs(output.get("mega_pairs", []), result.workgroup)
        result.local_pairs = _normalize_similar_identity_pairs(output.get("local_pairs", []), result.workgroup)
        level = models.Notification.INFO
        message = f"Similar identity pair search finished for workgroup {result.workgroup}."
    else:
        result.status = "error"
        result.message = output.get("error") or output.get("message") or "Worker returned no result."
        level = models.Notification.ERROR
        message = f"Similar identity pair search failed for workgroup {result.workgroup}: {result.message}"
    result.finished_at = now()
    result.save(update_fields=["status", "message", "mega_pairs", "local_pairs", "finished_at"])
    _notify_similar_pair_staff(result, message, level)
    return result.id


@shared_task(bind=True)
def similar_identity_pairs_on_error(self, task_id: str, *args, **kwargs):
    """Record a similar-pair worker failure and notify staff if the result is still processing."""
    result = models.IdentificationSimilarPairResult.objects.get(id=kwargs["result_id"])
    if result.status != "processing":
        return result.id
    async_result = self.AsyncResult(task_id)
    result.status = "error"
    result.message = str(async_result.result) if async_result.failed() else "Unknown worker error."
    result.finished_at = now()
    result.save(update_fields=["status", "message", "finished_at"])
    _notify_similar_pair_staff(
        result,
        f"Similar identity pair search failed for workgroup {result.workgroup}: {result.message}",
        models.Notification.ERROR,
    )
    return result.id
