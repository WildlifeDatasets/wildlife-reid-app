from datetime import timezone as datetime_timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath

from caidapp.model_tools import random_string
from caidapp.models import MediaFile, UploadedArchive
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone
from PIL import Image

IMAGE_FORMAT_EXTENSIONS = {
    "JPEG": (".jpg", ".jpeg"),
    "PNG": (".png",),
    "TIFF": (".tif", ".tiff"),
    "BMP": (".bmp",),
    "WEBP": (".webp",),
}
IMAGE_EXTENSIONS = frozenset(extension for extensions in IMAGE_FORMAT_EXTENSIONS.values() for extension in extensions)


def append_image(
    upload_id,
    image_file,
    *,
    addition_key=None,
    captured_at=None,
    locality=None,
    note="",
    metadata=None,
    schedule_inference=True,
):
    """Store an image and schedule inference after its registration commits."""
    from caidapp.tasks import queue_added_image_inference

    from .original_media import _private_original_path, _storage_path, canonical_original_name, validate_destination
    from .sequences import schedule_upload_sequences

    if addition_key is not None and (not addition_key.strip() or len(addition_key) > 255):
        raise ValidationError("The addition key must contain between 1 and 255 characters.")

    storage = MediaFile._meta.get_field("mediafile").storage
    created_paths = []
    try:
        with transaction.atomic(durable=True):
            upload = UploadedArchive.objects.select_for_update().get(pk=upload_id)
            mediafiles = upload.mediafile_set
            if addition_key is not None:
                existing = mediafiles.filter(addition_key=addition_key).first()
                if existing is not None:
                    return existing
            if not upload.import_finished or upload.taxon_status == "TAIP":
                raise ValidationError("Wait for the upload's current import and taxon processing to finish.")

            filename = PureWindowsPath(image_file.name).name
            extension = PurePosixPath(filename).suffix.lower()
            if extension not in IMAGE_EXTENSIONS:
                raise ValidationError("Unsupported image extension.")
            try:
                with Image.open(image_file) as image:
                    image.verify()
            except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValidationError("The file is not a readable image.") from exc
            image_file.seek(0)

            root = Path(settings.MEDIA_ROOT).resolve()
            output_dir = (root / upload.outputdir).resolve()
            if output_dir == root or not output_dir.is_relative_to(root):
                raise ValidationError("The upload has an invalid media directory.")

            timestamp = timezone.now().astimezone(datetime_timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
            for _ in range(20):
                directory = f"added_{timestamp}_{random_string(6)}"
                relative_path = f"{directory}/{filename}"
                if len(relative_path) > MediaFile._meta.get_field("original_filename").max_length:
                    raise ValidationError("The original file name is too long.")
                if (
                    mediafiles.filter(added_directory=directory).exists()
                    or mediafiles.filter(original_filename__startswith=f"{directory}/").exists()
                ):
                    continue
                # Match the ZIP worker's hash of the full original relative path.
                hashed_name = sha256(relative_path.encode()).hexdigest() + extension
                storage_path = (output_dir.relative_to(root) / "images" / hashed_name).as_posix()
                original_name = canonical_original_name(upload.pk, relative_path)
                validate_destination(upload.pk, relative_path, original_name)
                if len(storage_path) > MediaFile._meta.get_field("mediafile").max_length:
                    raise ValidationError("The prepared image path is too long.")
                original_path = _private_original_path(original_name)
                prepared_path = _storage_path(storage_path)
                if prepared_path != root / storage_path:
                    raise ValidationError("The prepared image path contains a symbolic link.")
                original_path.parent.mkdir(parents=True, exist_ok=True)
                prepared_path.parent.mkdir(parents=True, exist_ok=True)

                # The original and prepared image are independent files. Exclusive creation
                # prevents a collision or a failed retry from overwriting an existing file.
                checksum = sha256()
                try:
                    with original_path.open("xb") as original:
                        created_paths.append(original_path)
                        original_path.chmod(0o600)
                        with prepared_path.open("xb") as prepared:
                            created_paths.append(prepared_path)
                            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                                checksum.update(chunk)
                                original.write(chunk)
                                prepared.write(chunk)
                except FileExistsError:
                    for path in created_paths:
                        path.unlink(missing_ok=True)
                    created_paths.clear()
                    image_file.seek(0)
                    continue
                if storage.file_permissions_mode is not None:
                    prepared_path.chmod(storage.file_permissions_mode)
                media = mediafiles.create(
                    mediafile=storage_path,
                    image_file=storage_path,
                    preview=storage_path,
                    media_type="image",
                    original_filename=relative_path,
                    original_file=original_name,
                    metadata_json={
                        **(metadata or {}),
                        "original_path": relative_path,
                        "original_file_sha256": checksum.hexdigest(),
                        "original_file_is_mediafile": False,
                    },
                    added_directory=directory,
                    addition_key=addition_key,
                    captured_at=captured_at,
                    locality=locality or upload.locality_at_upload_object,
                    note=note,
                )
                if captured_at is not None and upload.email_import_month is not None:
                    upload.earliest_captured_at = min(upload.earliest_captured_at or captured_at, captured_at)
                    upload.latest_captured_at = max(upload.latest_captured_at or captured_at, captured_at)
                    upload.save(update_fields=["earliest_captured_at", "latest_captured_at"])
                if schedule_inference:
                    transaction.on_commit(lambda: queue_added_image_inference(media.pk), robust=True)
                schedule_upload_sequences(upload.pk)
                return media
            raise ValidationError("Could not allocate a unique path for the image.")
    except Exception:
        for path in created_paths:
            path.unlink(missing_ok=True)
        raise
