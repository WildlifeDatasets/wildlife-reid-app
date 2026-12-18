"""Migrate previously stored originals to their original directory structure."""

from django.core.exceptions import ValidationError
from django.db import transaction

from caidapp.models import UploadedArchive
from .original_media import (
    _sha256_file,
    canonical_original_name,
    migrate_media_original,
    original_relative_path,
    validate_destination,
)
from .original_media_audit import COUNTERS, _stored_path
from .original_media_auxiliary import KEY, auxiliary_path, migrate_auxiliary_record, stored_auxiliary_path


@transaction.atomic
def migrate_upload_layout(upload_id):
    """Relocate already stored originals without extracting new entries from ZIPs."""
    report = {**dict.fromkeys(COUNTERS, 0), "upload_id": upload_id, "name": "", "errors": []}

    def problem(message):
        report["problems"] += 1
        if len(report["errors"]) < 50:
            report["errors"].append(str(message))

    upload = UploadedArchive.objects.select_for_update().filter(pk=upload_id).first()
    if not upload or not upload.import_finished or upload.taxon_status == "TAIP":
        problem("Wait until upload processing is finished.")
        return report
    report["name"] = upload.name
    for media in upload.mediafile_set.select_for_update().order_by("pk").iterator():
        try:
            source = _stored_path(media)
            if source is None:
                # The origin has not been restored yet; keep the source ZIP untouched.
                continue
            member = original_relative_path(media)
            name = canonical_original_name(upload.pk, member)
            validate_destination(upload.pk, member, name, media_id=media.pk)
            if not source.is_file():
                raise ValidationError("Previously registered original is missing.")
            checksum = _sha256_file(source)
            known = (media.metadata_json or {}).get("original_file_sha256")
            if known and checksum != known:
                raise ValidationError("Stored original checksum differs from recorded checksum.")
            if media.original_file == name and known:
                report["verified"] += 1
                continue
            report["layout_pending"] += 1
            if not known and media.added_directory is None:
                raise ValidationError("Cannot verify a legacy original without its recorded checksum. Use Restore.")
            migrate_media_original(media, source, checksum)
            report["layout_migrated"] += 1
        except (OSError, ValidationError, ValueError) as exc:
            problem(f"Media {media.pk}: {exc}")
    for member, record in list((upload.import_mapping or {}).get(KEY, {}).items()):
        try:
            if record["file"] == auxiliary_path(upload.pk, member):
                source = stored_auxiliary_path(upload.pk, member, record)
                if _sha256_file(source) != record["sha256"]:
                    raise ValidationError("Stored auxiliary checksum differs from recorded checksum.")
                report["auxiliary_verified"] += 1
                continue
            report["layout_pending"] += 1
            if migrate_auxiliary_record(upload, member, record):
                report["layout_migrated"] += 1
        except (OSError, ValidationError, KeyError, ValueError) as exc:
            problem(f"Auxiliary {member}: {exc}")
    return report
