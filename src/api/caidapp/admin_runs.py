"""Installation maintenance jobs recorded in Task history."""

import hashlib
import logging
from dataclasses import dataclass
from time import monotonic

from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from . import model_weight_runs, models
from .models import MediaFile, TaskRun
from .text_format import count_label

logger = logging.getLogger(__name__)
CLEANUP = "clean_mediafiles_with_no_file_attached"
FORCE = "force_refresh_thumbnails"
ASSIGN = "assign_unidentified"


@dataclass(frozen=True)
class Operation:
    title: str
    description: str
    button: str


OPERATIONS = {
    ASSIGN: Operation(
        "Unidentified observations",
        "Add eligible observations to the manual identification queue.",
        "Add to queue",
    ),
    "refresh_data": Operation(
        "Refresh data",
        "Recalculate capture dates and fill in missing taxon defaults for older uploads.",
        "Refresh data",
    ),
    "refresh_area": Operation("Reassign areas", "Find the closest area for each locality.", "Reassign areas"),
    "refresh_thumbnails": Operation(
        "Missing thumbnails",
        "Generate missing thumbnails and previews for media files.",
        "Generate missing",
    ),
    FORCE: Operation(
        "Regenerate all thumbnails",
        "Replace existing thumbnails and previews. This may take a long time.",
        "Regenerate all",
    ),
    CLEANUP: Operation(
        "Remove empty media file records",
        "Permanently delete records with no attached file and their related observations.",
        "Review deletion",
    ),
}


def empty_files():
    """Return media files without a stored source file, in a stable order."""
    return MediaFile.objects.filter(Q(mediafile__isnull=True) | Q(mediafile=""), original_file="").order_by("pk")


def snapshot(ids):
    """Match the exact set reviewed without storing a large list in the browser."""
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def start(member, kind, review):
    """Reuse an active job, including across both thumbnail modes."""
    group = member.workgroup if kind == ASSIGN else None
    key = "refresh_thumbnails" if kind == FORCE else kind
    with transaction.atomic():
        run, created = TaskRun.objects.get_or_create(
            request_key=f"admin:{key}:{group.pk if group else 'all'}",
            defaults={
                "kind": kind,
                "workgroup": group,
                "requested_by": member,
                "status": "queued",
                "message": "Waiting for the task to start.",
                "result": review,
            },
        )
        if created:
            transaction.on_commit(lambda: _publish(run))
    return run


def _finish(run, status, message):
    now = timezone.now()
    TaskRun.objects.filter(pk=run.pk, status=run.status).update(
        status=status,
        finished_at=now,
        updated_at=now,
        request_key=None,
        message=message,
    )


def _publish(run):
    from .tasks import run_admin_operation

    try:
        run_admin_operation.delay(run.pk)
    except Exception:
        logger.exception("Could not submit administration task %s", run.uuid)
        _finish(run, "failed", "Could not queue the task. Please try again.")


def _cleanup(run):
    from .services.media_deletion import delete_user_mediafiles, lock_media_uploads

    with transaction.atomic():
        lock_media_uploads(empty_files())
        ids = list(empty_files().select_for_update().values_list("pk", flat=True))
        if snapshot(ids) != run.result["snapshot"]:
            _finish(
                run,
                "failed",
                "The records changed. Nothing was deleted. Review the current selection again.",
            )
            return
        delete_user_mediafiles(MediaFile.objects.filter(pk__in=ids))
        _finish(run, "succeeded", f"Deleted {count_label(len(ids), 'empty media file record')}.")


def execute(run_id):
    """Claim the job once and report progress without writing for every record."""
    from .tasks import assign_unidentified_to_identification

    now = timezone.now()
    if not TaskRun.objects.filter(pk=run_id, kind__in=OPERATIONS, status="queued").update(
        status="running",
        started_at=now,
        updated_at=now,
        message="Starting maintenance.",
    ):
        return
    run = TaskRun.objects.get(pk=run_id)
    done = 0

    def progress(records):
        nonlocal done
        total = records.count()
        last = 0
        for record in records.iterator(chunk_size=500):
            yield record
            done += 1
            if monotonic() - last >= 2:
                TaskRun.objects.filter(pk=run.pk).update(
                    message=f"Processed {done} of {count_label(total, 'record')}.",
                    updated_at=timezone.now(),
                )
                last = monotonic()

    try:
        member = run.requested_by
        if not member or not model_weight_runs.can_manage(member.user):
            return _finish(run, "failed", "Administrator access changed. No changes were made.")
        if run.kind == CLEANUP:
            return _cleanup(run)
        if run.kind == ASSIGN:
            if not run.workgroup_id or member.workgroup_id != run.workgroup_id:
                return _finish(run, "failed", "The active workgroup changed. No changes were made.")
            assign_unidentified_to_identification(member, progress=progress)
        elif run.kind == "refresh_data":
            for archive in progress(models.UploadedArchive.objects.order_by("pk")):
                archive.update_earliest_and_latest_captured_at()
                if archive.contains_single_taxon and archive.taxon_for_identification_id is None:
                    archive.taxon_for_identification = models.get_taxon("Animalia")
                    archive.save(update_fields=["taxon_for_identification"])
            models.get_taxon("Unclassifiable")
        elif run.kind == "refresh_area":
            for locality in progress(models.Locality.objects.order_by("pk")):
                locality.set_closest_area()
        elif run.kind in ("refresh_thumbnails", FORCE):
            files = MediaFile.objects.exclude(mediafile="").exclude(mediafile__isnull=True).order_by("pk")
            if run.kind == FORCE:
                files = files.filter(pk__lte=run.result["max_id"])
            for media in progress(files):
                media.make_thumbnail_for_mediafile_if_necessary(force=run.kind == FORCE)
    except Exception:
        logger.exception("Administration task %s failed", run.uuid)
        return _finish(
            run,
            "failed",
            f"Stopped after {count_label(done, 'record')}. Check the system log for details.",
        )
    _finish(run, "succeeded", f"Processed {count_label(done, 'record')}.")
