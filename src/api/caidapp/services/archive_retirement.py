"""Delete source ZIPs only after verifying every currently registered original."""

from pathlib import Path

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from caidapp.models import ArchiveCollection, MediaFile, UploadedArchive
from .original_media import _storage_path
from .original_media_audit import COUNTERS, audit_upload

KEY = "source_archive_retirement"


def _report(upload_id, name=""):
    return {**dict.fromkeys(COUNTERS, 0), "upload_id": upload_id, "name": name, "errors": []}


def _problem(report, message):
    report["problems"] += 1
    report["errors"].append(str(message))
    return report


def _eligible(upload):
    if not upload.import_finished or upload.taxon_status == "TAIP":
        raise ValidationError("Upload is unavailable or still processing.")
    if ArchiveCollection.objects.filter(name="sample_data", archives=upload).exists():
        return "Public sample data retains the input archive."
    if upload.owner_id and upload.owner.user.username == "system_healthcheck":
        return "The inference healthcheck requires its input archive."
    return ""


def _source_path(upload, name):
    path = _storage_path(name)
    if path.suffix.lower() != ".zip" or path != Path(settings.MEDIA_ROOT).resolve() / name:
        raise ValidationError("Unsafe or unexpected ZIP path.")
    # Source ZIPs should belong to only one upload and never be a derivative.
    if (
        UploadedArchive.objects.exclude(pk=upload.pk).filter(archivefile=name).exists()
        or (
            UploadedArchive.objects.filter(
                Q(zip_file=name) | Q(csv_file=name) | Q(import_error_spreadsheet=name)
            ).exists()
        )
        or MediaFile.objects.filter(
            Q(mediafile=name) | Q(image_file=name) | Q(preview=name) | Q(thumbnail=name) | Q(static_thumbnail=name)
        ).exists()
    ):
        raise ValidationError("The ZIP is referenced by other application files.")
    return path


@transaction.atomic
def _prepare(upload_id, run_id):
    upload = UploadedArchive.objects.select_for_update().get(pk=upload_id)
    report = _report(upload_id, upload.name)
    reason = _eligible(upload)
    if reason:
        report["skipped_archives"] = 1
        report["errors"].append(reason)
        return report, False
    name = upload.archivefile.name
    previous = (upload.import_mapping or {}).get(KEY, {})
    if not name:
        if run_id is not None and previous.get("state") == "deleted" and previous.get("run_id") == run_id:
            report["deleted_archives"] = 1
            report["deleted_bytes"] = previous.get("size", 0)
            return report, False
        report["skipped_archives"] = 1
        return report, False
    path = _source_path(upload, name)
    if previous.get("state") == "pending" and previous.get("path") == name and not path.exists():
        # A previous worker may have died after unlink and before the DB commit.
        return report, True
    report = audit_upload(upload.pk)
    if not report["retirement_ready"]:
        return _problem(report, "Migration has not been fully verified; archive retained."), False
    upload.import_mapping = {
        **(upload.import_mapping or {}),
        KEY: {
            "state": "pending",
            "path": name,
            "original_name": path.name,
            "size": report["archive_bytes"],
            "verified_entries": report["media_count"] + report["auxiliary_verified"] + report["deleted_entries"],
        },
    }
    upload.save(update_fields=["import_mapping"])
    return report, True


@transaction.atomic
def _delete_pending(upload_id, run_id):
    upload = UploadedArchive.objects.select_for_update().get(pk=upload_id)
    report = _report(upload_id, upload.name)
    marker = (upload.import_mapping or {}).get(KEY, {})
    if marker.get("state") == "deleted" and not upload.archivefile:
        if run_id is not None and marker.get("run_id") == run_id:
            report["deleted_archives"] = 1
            report["deleted_bytes"] = marker.get("size", 0)
        else:
            report["skipped_archives"] = 1
        return report
    if marker.get("state") != "pending" or marker.get("path") != upload.archivefile.name:
        return _problem(report, "ZIP retirement was not prepared.")
    reason = _eligible(upload)
    if reason:
        report["skipped_archives"] = 1
        report["errors"].append(reason)
        return report
    path = _source_path(upload, marker["path"])
    exists = path.is_file()
    if path.exists() and not exists:
        return _problem(report, "ZIP path is not a file.")
    report = audit_upload(upload_id, source_name=marker["path"] if exists else "")
    if (
        report["problems"]
        or (exists and not report["retirement_ready"])
        or (not exists and not (marker.get("verified_entries") or report["media_count"]))
        or report["verified"] != report["media_count"]
        or report["auxiliary_restorable"]
    ):
        return _problem(report, "Verification failed; no ZIP was deleted.")
    # The pending marker is committed separately. On interruption after unlink,
    # a retry can verify the stored originals and finish clearing the reference.
    if exists:
        path.unlink()
    report["deleted_archives"] = 1
    report["deleted_bytes"] = report["archive_bytes"] if exists else marker["size"]
    upload.archivefile = ""
    upload.import_mapping = {
        **upload.import_mapping,
        KEY: {
            "state": "deleted",
            "original_name": marker["original_name"],
            "size": report["deleted_bytes"],
            "deleted_at": timezone.now().isoformat(),
            "run_id": run_id,
        },
    }
    upload.save(update_fields=["archivefile", "import_mapping"])
    return report


def delete_verified_archive(upload_id, run_id=None):
    """Commit a recoverable retirement marker before unlinking the verified ZIP."""
    try:
        report, ready = _prepare(upload_id, run_id)
        if ready:
            return _delete_pending(upload_id, run_id)
        return report
    except (OSError, ValidationError, UploadedArchive.DoesNotExist) as exc:
        return _problem(_report(upload_id), exc)
