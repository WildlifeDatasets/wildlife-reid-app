"""Inspect registered originals and restore missing ones without deleting source archives."""

import shutil
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from caidapp.models import UploadedArchive
from caidapp.zip_media_times import read_zip_file_times
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction

from .original_media import (
    _private_original_path,
    _sha256_file,
    _storage_path,
    archive_entries,
    canonical_original_name,
    has_source_zip_times,
    migrate_media_original,
    original_relative_path,
    restore_media_original,
    validate_destination,
    validate_private_name,
)
from .original_media_auxiliary import (
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    classify_unregistered,
    inspect_auxiliary,
    verify_auxiliary_manifest,
)

COUNTERS = (
    "verified",
    "restorable",
    "restored",
    "problems",
    "missing_checksum",
    "missing_times",
    "additional_bytes",
    "archive_bytes",
    "original_bytes",
    "unregistered_zip_entries",
    "media_count",
    "retirement_ready",
    "deleted_archives",
    "deleted_bytes",
    "skipped_archives",
    "auxiliary_verified",
    "auxiliary_restorable",
    "auxiliary_restored",
    "auxiliary_bytes",
    "auxiliary_needed_bytes",
    "auxiliary_nonmedia_entries",
    "auxiliary_rejected_media_entries",
    "deleted_entries",
    "unknown_entries",
    "unknown_bytes",
    "potential_reclaim_bytes",
    "potential_migration_bytes",
    "migration_possible",
    "layout_pending",
    "layout_migrated",
)


def free_original_bytes():
    """Report available space on the filesystem containing the private originals."""
    root = Path(settings.MEDIA_ROOT).resolve().parent / "media_originals"
    while not root.exists():
        root = root.parent
    return shutil.disk_usage(root).free


def _digest_member(archive, info):
    digest = sha256()
    with archive.open(info) as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stored_path(media):
    metadata = media.metadata_json or {}
    if media.original_file:
        return validate_private_name(media.parent_id, media.original_file)
    if media.added_directory is not None or metadata.get("original_file_is_mediafile") is True:
        if media.mediafile:
            return _storage_path(media.mediafile.name)
    return None


def _inspect_media(media, stream, archive, entries, report, restore):
    metadata = media.metadata_json or {}
    known_hash = metadata.get("original_file_sha256")
    member = original_relative_path(media)
    name = canonical_original_name(media.parent_id, member)
    destination = _private_original_path(name)
    validate_destination(media.parent_id, member, name, media_id=media.pk)
    if not known_hash:
        report["missing_checksum"] += 1
    stored = _stored_path(media)
    if (stored is None or not stored.is_file()) and destination.is_file():
        stored = destination
    existing = stored is not None and stored.is_file()
    canonical = media.original_file == name and existing
    stored_hash = None
    if existing:
        size = stored.stat().st_size
        report["original_bytes"] += size
        stored_hash = _sha256_file(stored)
        if known_hash and stored_hash != known_hash:
            raise ValidationError("Stored original checksum differs from recorded checksum.")
    if media.added_directory is not None or not archive:
        if not existing:
            raise ValidationError("Stored original is missing.")
        if not known_hash and media.added_directory is None:
            raise ValidationError("Original checksum is unavailable without a source ZIP.")
        if not known_hash or not canonical:
            report["restorable"] += 1
            if not canonical:
                report["layout_pending"] += 1
                if not destination.exists() and not media.original_file:
                    report["additional_bytes"] += size
            if restore:
                migrate_media_original(media, stored, stored_hash)
                report["restored"] += 1
                report["layout_migrated"] += int(not canonical)
        else:
            report["verified"] += 1
        return
    matches = entries.get(member, [])
    if len(matches) != 1:
        raise ValidationError(f"ZIP entry missing or ambiguous: {member}")
    info = matches[0]
    checksum = _digest_member(archive, info)
    if known_hash and checksum != known_hash:
        raise ValidationError("ZIP entry differs from recorded checksum.")
    if existing and stored_hash != checksum:
        raise ValidationError("Stored original differs from ZIP entry.")
    times = read_zip_file_times(stream, info) if has_source_zip_times(media.parent) else {}
    needs_times = bool(times and times != metadata.get("original_file_times"))
    if canonical and known_hash and not needs_times:
        report["verified"] += 1
        return
    if destination.exists() and (not destination.is_file() or _sha256_file(destination) != checksum):
        raise ValidationError("An existing destination differs from the ZIP entry.")
    if not destination.exists() and not (existing and media.original_file):
        report["additional_bytes"] += info.file_size
    if existing and not canonical:
        report["layout_pending"] += 1
    report["restorable"] += 1
    if restore:
        if existing:
            migrate_media_original(media, stored, checksum, times=times or metadata.get("original_file_times", {}))
            report["layout_migrated"] += int(not canonical)
        elif info.file_size > free_original_bytes():
            raise ValidationError("Insufficient free disk space to restore this original.")
        else:
            restore_media_original(
                media, stream, archive, entries, preserve_zip_times=has_source_zip_times(media.parent)
            )
        report["restored"] += 1


@transaction.atomic
def audit_upload(upload_id, *, restore=False, source_name=None):
    """Inspect one upload under its row lock; report each recoverable error independently."""
    report = dict.fromkeys(COUNTERS, 0)
    report.update(upload_id=upload_id, name="", errors=[])

    def problem(message):
        report["problems"] += 1
        if len(report["errors"]) < 50:
            report["errors"].append(str(message))

    upload = UploadedArchive.objects.select_for_update().filter(pk=upload_id).first()
    if not upload:
        problem("Upload unavailable.")
        return report
    report["name"] = upload.name
    if not upload.import_finished or upload.taxon_status == "TAIP":
        if upload.archivefile:
            try:
                report["archive_bytes"] = _storage_path(upload.archivefile.name).stat().st_size
            except (OSError, ValidationError):
                pass
        problem("Upload unavailable or processing; retry once it is finished.")
        return report
    with ExitStack() as stack:
        stream = archive = None
        entries = {}
        registered_paths = set()
        export_paths = set()
        retirement = (upload.import_mapping or {}).get("source_archive_retirement", {})
        if source_name is None:
            source_name = upload.archivefile.name
            if not source_name and retirement.get("state") == "pending":
                source_name = retirement.get("path")
        if source_name:
            try:
                path = _storage_path(source_name)
                report["archive_bytes"] = path.stat().st_size
                stream = stack.enter_context(path.open("rb"))
                archive = stack.enter_context(ZipFile(stream))
                entries = archive_entries(archive)
            except (BadZipFile, OSError, ValueError, ValidationError) as exc:
                problem(f"Source ZIP: {exc}")
        for media in upload.mediafile_set.select_for_update().order_by("pk").iterator():
            report["media_count"] += 1
            if not (media.metadata_json or {}).get("original_file_times"):
                report["missing_times"] += 1
            try:
                member = original_relative_path(media)
                if media.added_directory is None:
                    registered_paths.add(member)
                if member == "_original_media.json" or member in export_paths:
                    raise ValidationError(f"Original export path is ambiguous or reserved: {member}")
                export_paths.add(member)
                _inspect_media(media, stream, archive, entries, report, restore)
            except (BadZipFile, OSError, RuntimeError, ValueError, ValidationError) as exc:
                problem(f"Media {media.pk}: {exc}")
        report["unregistered_zip_entries"] = sum(
            len(matches) for path, matches in entries.items() if path not in registered_paths
        )
        if archive is not None:
            for member, reason in classify_unregistered(upload, entries, registered_paths):
                matches = entries[member]
                if reason == "deleted":
                    report["deleted_entries"] += len(matches)
                    continue
                try:
                    if len(matches) != 1:
                        raise ValidationError("Ambiguous auxiliary ZIP path.")
                    info = matches[0]
                    if reason == "unknown":
                        report["unknown_entries"] += 1
                        report["unknown_bytes"] += info.file_size
                        problem(f"Legacy media has no import/deletion evidence: {member}")
                        continue
                    if PurePosixPath(member).suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
                        report["auxiliary_rejected_media_entries"] += 1
                    else:
                        report["auxiliary_nonmedia_entries"] += 1
                    verified, needed, present = inspect_auxiliary(
                        upload, stream, archive, member, info, reason, restore=restore
                    )
                    report["auxiliary_bytes"] += present
                    report["auxiliary_needed_bytes"] += needed
                    report["additional_bytes"] += needed
                    if verified:
                        report["auxiliary_verified"] += 1
                    else:
                        report["auxiliary_restorable"] += 1
                        if restore:
                            report["auxiliary_restored"] += 1
                except (BadZipFile, OSError, RuntimeError, ValueError, ValidationError) as exc:
                    problem(f"Auxiliary {member}: {exc}")
            if sum(len(items) for items in entries.values()) != sum(not info.is_dir() for info in archive.infolist()):
                problem("Source ZIP contains unsafe member paths.")
        else:
            try:
                verified, size, pending = verify_auxiliary_manifest(upload, restore=restore)
                report["auxiliary_verified"], report["auxiliary_bytes"] = verified, size
                report["auxiliary_restorable"] += pending
                report["layout_pending"] += pending
                if restore:
                    report["layout_migrated"] += pending
                    report["auxiliary_restored"] += pending
            except (OSError, KeyError, ValidationError) as exc:
                problem(f"Auxiliary originals: {exc}")
        classified = report["media_count"] + report["auxiliary_verified"] + report["deleted_entries"]
        report["retirement_ready"] = int(
            bool(
                archive is not None
                and classified
                and not report["problems"]
                and report["verified"] == report["media_count"]
                and not report["auxiliary_restorable"]
            )
        )
        if archive is not None and (classified or report["auxiliary_restorable"]) and not report["problems"]:
            from .archive_retirement import _eligible, _source_path

            try:
                if not _eligible(upload):
                    _source_path(upload, source_name)
                    report["migration_possible"] = 1
                    report["potential_reclaim_bytes"] = report["archive_bytes"]
                    report["potential_migration_bytes"] = report["additional_bytes"]
            except (ValidationError, OSError):
                pass
    return report
