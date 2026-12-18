"""Preserve nonregistered source entries independently of editable observations."""

import csv
from functools import partial
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from caidapp.zip_media_times import read_zip_file_times
from django.core.exceptions import ValidationError
from django.db import transaction

from .original_media import (
    _private_original_path,
    _sha256_file,
    _storage_path,
    canonical_original_name,
    delete_unreferenced_original,
    install_verified_copy,
    safe_member_path,
    validate_destination,
    validate_private_name,
)

KEY = "source_archive_auxiliary_files"
RETAINED_KEY = "source_archive_reviewed_retained_paths"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}


def _csv_paths(name, *, registered=False):
    if not name:
        return set()
    try:
        with _storage_path(name).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            result = set()
            for row in rows:
                if registered and not str(row.get("media_id", "")).isdigit():
                    continue
                try:
                    result.add(safe_member_path(row.get("original_path")))
                except ValidationError:
                    continue
            return result
    except (OSError, UnicodeError, csv.Error, ValidationError):
        return set()


def classify_unregistered(upload, entries, registered_paths):
    """Use positive deletion/import evidence, keeping ambiguous legacy media separate."""
    from .media_deletion import historical_deleted_paths

    mapping = upload.import_mapping or {}
    deleted = set(mapping.get("source_archive_deleted_paths", [])) | historical_deleted_paths(upload.pk)
    rejected = set(mapping.get("source_archive_nonregistered_paths", []))
    reviewed = set(mapping.get(RETAINED_KEY, []))
    preserved = mapping.get(KEY, {})
    failed_name = upload.import_error_spreadsheet.name
    if not failed_name and upload.csv_file:
        failed_name = str(PurePosixPath(upload.csv_file.name).with_suffix(".failed.csv"))
    failed = _csv_paths(failed_name)
    # A successful modern import CSV contains the DB observation source media ID.
    # Its missing registered path is evidence that the file existed as a MediaFile.
    previously_registered = _csv_paths(upload.csv_file.name, registered=True)
    for member in sorted(entries.keys() - registered_paths):
        suffix = PurePosixPath(member).suffix.lower()
        if member in deleted:
            reason = "deleted"
        elif member in previously_registered:
            reason = "deleted"
        elif member in reviewed:
            reason = "reviewed_retain"
        elif member in rejected or member in failed:
            reason = "unregistered_import"
        elif member in preserved:
            reason = preserved[member]["reason"]
        elif suffix not in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
            reason = "auxiliary"
        else:
            reason = "unknown"
        yield member, reason


@transaction.atomic
def review_legacy_member(upload_id, member, disposition):
    """Record a staff decision for an otherwise ambiguous source entry."""
    from caidapp.models import UploadedArchive

    from .media_deletion import DELETED_PATHS_KEY
    from .original_media import archive_entries, original_relative_path

    member = safe_member_path(member)
    if disposition not in {"retain", "deleted"}:
        raise ValidationError("Choose whether the original should be retained.")
    upload = UploadedArchive.objects.select_for_update().filter(pk=upload_id, import_finished=True).first()
    if not upload or upload.taxon_status == "TAIP" or not upload.archivefile:
        raise ValidationError("Select a completed upload with a source ZIP.")
    with ZipFile(_storage_path(upload.archivefile.name)) as source:
        entries = archive_entries(source)
        registered = {
            original_relative_path(media) for media in upload.mediafile_set.all() if not media.added_directory
        }
        if dict(classify_unregistered(upload, entries, registered)).get(member) != "unknown":
            raise ValidationError("Only unresolved, unregistered ZIP entries can be reviewed.")
        if len(entries[member]) != 1:
            raise ValidationError("The ZIP member path is ambiguous.")
    key = RETAINED_KEY if disposition == "retain" else DELETED_PATHS_KEY
    mapping = upload.import_mapping or {}
    upload.import_mapping = {**mapping, key: sorted(set(mapping.get(key, [])) | {member})}
    upload.save(update_fields=["import_mapping"])


def auxiliary_path(upload_id, member):
    """Keep auxiliary entries in the same original directory structure."""
    return canonical_original_name(upload_id, member)


def legacy_auxiliary_path(upload_id, member):
    """Recognize the previous hashed auxiliary layout for migration."""
    return f"{upload_id}/auxiliary/{sha256(member.encode()).hexdigest()}"


def stored_auxiliary_path(upload_id, member, record):
    """Resolve either a legacy or canonical auxiliary record."""
    if record.get("file") not in {auxiliary_path(upload_id, member), legacy_auxiliary_path(upload_id, member)}:
        raise ValidationError(f"Invalid auxiliary original path: {member}")
    return validate_private_name(upload_id, record["file"])


def _save_auxiliary_record(upload, member, record):
    manifest = (upload.import_mapping or {}).get(KEY, {})
    previous = manifest.get(member, {}).get("file")
    upload.import_mapping = {**upload.import_mapping, KEY: {**manifest, member: record}}
    upload.save(update_fields=["import_mapping"])
    if previous and previous != record["file"]:
        transaction.on_commit(partial(delete_unreferenced_original, previous, upload.pk, upload._state.db), robust=True)


def migrate_auxiliary_record(upload, member, record):
    """Move a verified legacy auxiliary entry without a source ZIP."""
    source = stored_auxiliary_path(upload.pk, member, record)
    if not source.is_file() or _sha256_file(source) != record["sha256"]:
        raise ValidationError(f"Auxiliary original unavailable or changed: {member}")
    relative = auxiliary_path(upload.pk, member)
    validate_destination(upload.pk, member, relative, auxiliary=True)
    destination = _private_original_path(relative)
    install_verified_copy(source, destination, record["sha256"], link=True)
    if record["file"] != relative:
        _save_auxiliary_record(upload, member, {**record, "file": relative})
        return True
    return False


def inspect_auxiliary(upload, stream, archive, member, info, reason, *, restore=False):
    """Check bytes and timestamp metadata; optionally persist the original entry."""
    from .original_media import has_source_zip_times
    from .original_media_audit import _digest_member, free_original_bytes

    checksum = _digest_member(archive, info)
    times = read_zip_file_times(stream, info) if has_source_zip_times(upload) else {}
    relative = auxiliary_path(upload.pk, member)
    validate_destination(upload.pk, member, relative, auxiliary=True)
    destination = _private_original_path(relative)
    manifest = (upload.import_mapping or {}).get(KEY, {})
    record = manifest.get(member)
    expected = {"file": relative, "sha256": checksum, "size": info.file_size, "times": times, "reason": reason}
    old = stored_auxiliary_path(upload.pk, member, record) if record else None
    if record and (record["sha256"] != checksum or (old.is_file() and _sha256_file(old) != checksum)):
        raise ValidationError("Stored auxiliary file differs from the ZIP entry.")
    if destination.exists() and (not destination.is_file() or _sha256_file(destination) != checksum):
        raise ValidationError("Stored auxiliary file differs from the ZIP entry.")
    existing = destination.is_file()
    old_exists = old is not None and old.is_file()
    verified = existing and record == expected
    if restore and not verified:
        if not existing:
            if old_exists:
                install_verified_copy(old, destination, checksum, link=True)
            elif info.file_size > free_original_bytes():
                raise ValidationError("Insufficient free disk space for auxiliary file.")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = None
                try:
                    with archive.open(info) as source, NamedTemporaryFile(
                        dir=destination.parent, delete=False
                    ) as target:
                        temporary = Path(target.name)
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            target.write(chunk)
                    if _sha256_file(temporary) != checksum:
                        raise ValidationError("Auxiliary file checksum does not match.")
                    install_verified_copy(temporary, destination, checksum, link=True)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        _save_auxiliary_record(upload, member, expected)
    return verified, 0 if existing or old_exists else info.file_size, info.file_size if existing or old_exists else 0


def verify_auxiliary_manifest(upload, *, restore=False):
    """Verify preserved auxiliary entries even after the source ZIP has gone."""
    manifest = (upload.import_mapping or {}).get(KEY, {})
    pending = 0
    for member, record in manifest.items():
        member = safe_member_path(member)
        path = stored_auxiliary_path(upload.pk, member, record)
        if _sha256_file(path) != record["sha256"]:
            raise ValidationError(f"Auxiliary original unavailable or changed: {member}")
        if record["file"] != auxiliary_path(upload.pk, member):
            pending += 1
            if restore:
                migrate_auxiliary_record(upload, member, record)
    return len(manifest) - pending, sum(record["size"] for record in manifest.values()), pending


def delete_auxiliary_files(upload_id, auxiliary_mapping):
    """Remove only registered private auxiliary files when their upload is deleted."""
    for member, record in auxiliary_mapping.items():
        stored_auxiliary_path(upload_id, safe_member_path(member), record)
        delete_unreferenced_original(record["file"], upload_id, "default")
