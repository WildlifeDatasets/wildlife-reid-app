"""Restore and export original media independently of inference variants."""

import json
import logging
import os
import shutil
from collections import defaultdict
from datetime import datetime
from functools import partial
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

from caidapp.zip_media_times import read_zip_file_times, zip_info_with_times
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction

logger = logging.getLogger(__name__)


def original_relative_path(media):
    """Resolve the stored member name without guessing from duplicate basenames."""
    value = (media.metadata_json or {}).get("original_path") or media.original_filename
    return safe_member_path(value)


def safe_member_path(value):
    """Accept only relative archive member paths."""
    if not isinstance(value, str):
        raise ValidationError("Invalid original media path.")
    value = value.replace("\\", "/")
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in value or "\x00" in value:
        raise ValidationError("Invalid original media path.")
    return path.as_posix()


def canonical_original_name(upload_id, member):
    """Keep the original relative path inside the upload's private directory."""
    if not isinstance(upload_id, int) or upload_id <= 0:
        raise ValidationError("Invalid original upload ID.")
    name = f"{upload_id}/{safe_member_path(member)}"
    if len(name) > 4096:
        raise ValidationError("Original path is too long.")
    root = Path(settings.MEDIA_ROOT).resolve().parent / "media_originals"
    if _private_original_path(name) != root.resolve() / name:
        raise ValidationError("Original path contains a symbolic link.")
    return name


def validate_private_name(upload_id, name):
    """Check that an existing registered original belongs to this upload."""
    name = safe_member_path(name)
    if not name.startswith(f"{upload_id}/"):
        raise ValidationError("Original belongs to another upload.")
    path = _private_original_path(name)
    root = (Path(settings.MEDIA_ROOT).resolve().parent / "media_originals").resolve()
    if path != root / name:
        raise ValidationError("Original path contains a symbolic link.")
    return path


def validate_destination(upload_id, member, name, *, media_id=None, auxiliary=False):
    """Reject collisions with originals belonging to another logical source entry."""
    from caidapp.models import MediaFile, UploadedArchive

    assigned = MediaFile.objects.filter(parent_id=upload_id, original_file=name)
    if media_id is not None:
        assigned = assigned.exclude(pk=media_id)
    if assigned.exists():
        raise ValidationError(f"Original destination is already registered: {member}")
    mapping = UploadedArchive.objects.filter(pk=upload_id).values_list("import_mapping", flat=True).first() or {}
    for path, record in mapping.get("source_archive_auxiliary_files", {}).items():
        if record.get("file") == name and (not auxiliary or path != member):
            raise ValidationError(f"Original destination is already registered: {member}")


def install_verified_copy(source, destination, checksum, *, link=False, times=None):
    """Install verified bytes without overwriting an existing different file."""
    if destination.exists():
        if not destination.is_file() or _sha256_file(destination) != checksum:
            raise ValidationError(f"Existing original differs at {destination.name}.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(source, destination)
            return
        except FileExistsError:
            if destination.is_file() and _sha256_file(destination) == checksum:
                return
            raise ValidationError(f"Original destination already exists: {destination.name}.")
        except OSError:
            pass
    temp_path = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        shutil.copy2(source, temp_path)
        if _sha256_file(temp_path) != checksum:
            raise ValidationError("Original changed while copying.")
        if times and times.get("modified"):
            dt = datetime.fromisoformat(times["modified"]["value"])
            if dt.tzinfo is not None:
                try:
                    os.utime(temp_path, (temp_path.stat().st_atime, dt.timestamp()))
                except (OSError, OverflowError):
                    logger.warning("Could not restore filesystem modification time for %s", destination.name)
        if destination.exists():
            if not destination.is_file() or _sha256_file(destination) != checksum:
                raise ValidationError(f"Existing original differs at {destination.name}.")
        else:
            os.replace(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def migrate_media_original(media, source, checksum, *, times=None):
    """Register a canonical private original, retaining the old path until commit."""
    member = original_relative_path(media)
    name = canonical_original_name(media.parent_id, member)
    validate_destination(media.parent_id, member, name, media_id=media.pk)
    previous = media.original_file
    if previous:
        validate_private_name(media.parent_id, previous)
    destination = _private_original_path(name)
    install_verified_copy(source, destination, checksum, link=bool(previous), times=times)
    metadata = media.metadata_json or {}
    media.original_file = name
    media.metadata_json = {
        **metadata,
        "original_path": member,
        "original_file_sha256": checksum,
        "original_file_is_mediafile": False,
    }
    if times is not None:
        media.metadata_json["original_file_times"] = times
    media.save(update_fields=["original_file", "metadata_json"])
    if previous and previous != name:
        transaction.on_commit(
            partial(delete_unreferenced_original, previous, media.parent_id, media._state.db), robust=True
        )


def archive_entries(archive):
    """Index all members so duplicate paths can be rejected as ambiguous."""
    entries = defaultdict(list)
    for info in archive.infolist():
        if not info.is_dir():
            try:
                name = safe_member_path(info.filename)
            except ValidationError:
                continue
            entries[name].append(info)
    return entries


def _sha256_file(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def _storage_path(name):
    root = Path(settings.MEDIA_ROOT).resolve()
    path = (root / name).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValidationError("Original media path is outside the media directory.")
    return path


def _private_original_path(name):
    media_root = Path(settings.MEDIA_ROOT).resolve()
    root = (media_root.parent / "media_originals").resolve()
    path = (root / name).resolve()
    if root.is_relative_to(media_root) or not path.is_relative_to(root) or path == root:
        raise ValidationError("Invalid private original path.")
    return path


def restore_media_original(media, stream, archive, entries, *, preserve_zip_times=True):
    """Verify and save the original bytes and timestamps for one registered media file."""
    member = original_relative_path(media)
    matches = entries.get(member, [])
    if len(matches) != 1:
        raise ValidationError(f"ZIP entry is missing or ambiguous: {member}")
    info = matches[0]
    times = read_zip_file_times(stream, info) if preserve_zip_times else {}
    relative_destination = canonical_original_name(media.parent_id, member)
    validate_destination(media.parent_id, member, relative_destination, media_id=media.pk)
    destination = _private_original_path(relative_destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with archive.open(info) as source, NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            digest = sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                temp.write(chunk)
        checksum = digest.hexdigest()
        if _sha256_file(temp_path) != checksum:
            raise ValidationError(f"Verification failed for {member}.")

        if media.original_file:
            previous = validate_private_name(media.parent_id, media.original_file)
            if previous.is_file() and _sha256_file(previous) != checksum:
                raise ValidationError(f"Existing original differs from ZIP entry: {member}")
        known_hash = (media.metadata_json or {}).get("original_file_sha256")
        if known_hash and known_hash != checksum:
            raise ValidationError(f"Recorded checksum differs from ZIP entry: {member}")
        # A ZIP extraction is already an independent verified temporary file.
        modified = times.get("modified")
        if modified:
            dt = datetime.fromisoformat(modified["value"])
            if dt.tzinfo is not None:
                try:
                    os.utime(temp_path, (temp_path.stat().st_atime, dt.timestamp()))
                except (OSError, OverflowError):
                    logger.warning("Could not restore filesystem modification time for %s", member)
        install_verified_copy(temp_path, destination, checksum, link=True, times=times)
        migrate_media_original(media, destination, checksum, times=times)
        return times
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def capture_time_from_zip(times):
    """Prefer creation to modification as a last-resort date, preserving its provenance."""
    for field in ("created", "modified"):
        if field in times:
            value = times[field]["value"]
            source = f"ZIP file {field} ({times[field]['source']})"
            if datetime.fromisoformat(value).tzinfo is None:
                source += f"; assumed {settings.TIME_ZONE}"
            return value, source
    return None, None


def has_source_zip_times(upload):
    """Distinguish supplied archive timestamps from times generated by upload packaging."""
    return upload.import_mapping.get("path_source") not in {"filename", "relative_path"}


def register_existing_added_original(media):
    """Link legacy additions whose original bytes were already stored directly."""
    source = _storage_path(media.mediafile.name)
    if not source.is_file():
        raise ValidationError("The original file of the added media is missing.")
    metadata = media.metadata_json or {}
    checksum = _sha256_file(source)
    if metadata.get("original_file_sha256", checksum) != checksum:
        raise ValidationError("Original checksum does not match for the added media.")
    migrate_media_original(media, source, checksum)


def delete_unreferenced_original(name, upload_id, using):
    """Release a private original after the owning media deletion commits."""
    from caidapp.models import MediaFile, UploadedArchive

    with transaction.atomic(using=using):
        UploadedArchive.objects.using(using).select_for_update().filter(pk=upload_id).first()
        if MediaFile.objects.using(using).filter(original_file=name).exists():
            return
        mapping = (
            UploadedArchive.objects.using(using).filter(pk=upload_id).values_list("import_mapping", flat=True).first()
            or {}
        )
        if any(record.get("file") == name for record in mapping.get("source_archive_auxiliary_files", {}).values()):
            return
        validate_private_name(upload_id, name).unlink(missing_ok=True)


def write_original_export(mediafiles, output, *, upload=None, include_manifest=True):
    """Export verified originals with preserved paths and an explicit timestamp manifest."""
    seen = set()
    manifest = []
    try:
        with ZipFile(output, "w", allowZip64=True) as archive:
            for media in mediafiles:
                member = original_relative_path(media)
                metadata = media.metadata_json or {}
                uses_mediafile = metadata.get("original_file_is_mediafile") is True
                if member in seen or member == "_original_media.json" or not (media.original_file or uses_mediafile):
                    raise ValidationError(f"Original unavailable or export path ambiguous: {member}")
                seen.add(member)
                times = metadata.get("original_file_times", {})
                info = zip_info_with_times(member, times)
                info.compress_type = ZIP_STORED
                path = (
                    _private_original_path(media.original_file)
                    if media.original_file
                    else _storage_path(media.mediafile.name)
                )
                digest = sha256()
                with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                        target.write(chunk)
                checksum = digest.hexdigest()
                if metadata.get("original_file_sha256", checksum) != checksum:
                    raise ValidationError(f"Original checksum does not match: {member}")
                manifest.append({"path": member, "file_times": times, "sha256": checksum})
            if upload is not None:
                from .original_media_auxiliary import KEY, stored_auxiliary_path

                for member, record in (upload.import_mapping or {}).get(KEY, {}).items():
                    member = safe_member_path(member)
                    path = stored_auxiliary_path(upload.pk, member, record)
                    if member in seen or member == "_original_media.json":
                        raise ValidationError(f"Auxiliary export path is ambiguous: {member}")
                    seen.add(member)
                    times = record.get("times", {})
                    info = zip_info_with_times(member, times)
                    info.compress_type = ZIP_STORED
                    digest = sha256()
                    with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            digest.update(chunk)
                            target.write(chunk)
                    if digest.hexdigest() != record["sha256"]:
                        raise ValidationError(f"Auxiliary original checksum does not match: {member}")
                    manifest.append(
                        {"path": member, "file_times": times, "sha256": record["sha256"], "reason": record["reason"]}
                    )
            if not manifest:
                raise ValidationError("The upload has no original media to export.")
            if include_manifest:
                archive.writestr("_original_media.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    except Exception:
        Path(output).unlink(missing_ok=True)
        raise
