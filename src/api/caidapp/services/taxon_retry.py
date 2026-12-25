"""Reclassify registered media without rebuilding the upload or deleting observations."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
from caidapp.models import AnimalObservation
from caidapp.services.original_media import original_relative_path
from django.conf import settings
from django.core.exceptions import ValidationError


def recovery_manifest(archive, files, protected):
    """Find a prepared manifest matching all untouched registered media."""
    if archive.import_finished or archive.taxon_status != "F" or not files or protected:
        return None
    root = Path(settings.MEDIA_ROOT).resolve()
    directory = (root / archive.outputdir).resolve()
    if not directory.is_relative_to(root):
        return None
    registered = {file["media_id"]: file for file in files}
    try:
        original_paths = {media.pk: original_relative_path(media) for media in archive.mediafile_set.all()}
        candidates = sorted(directory.glob("prepared-*.csv"), key=lambda item: item.stat().st_mtime, reverse=True)
    except (OSError, ValidationError):
        return None
    for path in candidates:
        try:
            if not path.resolve().is_relative_to(directory):
                continue
            frame = pd.read_csv(path, index_col=0)
            if frame["media_id"].isna().any() or not frame["media_id"].is_unique:
                continue
            if set(frame["media_id"]) != set(registered):
                continue
            for row in frame.itertuples():
                file = registered[row.media_id]
                image = (directory / "images" / row.image_path).resolve()
                media = Path(row.absolute_media_path).resolve()
                if (
                    row.original_path != original_paths[row.media_id]
                    or not image.is_relative_to(directory)
                    or not media.is_relative_to(directory)
                    or image != (root / file["image_path"]).resolve()
                    or media != (root / file["media_path"]).resolve()
                    or not image.is_file()
                    or not media.is_file()
                ):
                    break
            else:
                return path
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            continue
    return None


def targets(archive, *, lock=False):
    """Only untouched, single pending placeholders can receive new detections."""
    files = archive.mediafile_set.only(
        "pk", "parent_id", "image_file", "mediafile", "media_type", "updated_by_id", "updated_at"
    ).order_by("pk")
    observations = AnimalObservation.objects.filter(mediafile__parent=archive).order_by("pk")
    if lock:
        files = files.select_for_update()
        observations = observations.select_for_update(of=("self",))
    media = {file.pk: file for file in files}
    pending = {}
    seen = set()
    for row in observations.iterator():
        pk = row.mediafile_id
        if pk in seen:
            pending.pop(pk, None)
            continue
        seen.add(pk)
        if (
            pk in media
            and row.is_no_detection_placeholder
            and not row.has_object_data
            and not row.taxon_verified
            and not row.taxon_verified_at
            and not row.updated_by_id
            and not media[pk].updated_by_id
        ):
            pending[pk] = (row.pk, row.uuid, row.updated_at, media[pk].updated_at)
    files = [
        dict(media_id=pk, image_path=file.image_file.name, media_path=file.mediafile.name, media_type=file.media_type)
        for pk, file in media.items()
        if pk in pending
    ]
    state = (
        archive.pk,
        archive.contains_single_taxon,
        archive.taxon_for_identification_id,
        files,
        sorted(pending.items()),
    )
    return files, sha256(repr(state).encode()).hexdigest(), len(media) - len(files)


def validate(results, files):
    """Require one complete result for every reviewed file before applying any detections."""
    if not isinstance(results, list) or len(results) != len(files):
        raise ValidationError("Incomplete classification results.")
    expected = {file["media_id"] for file in files}
    for result in results:
        pk = result["media_id"]
        if type(pk) is not int or pk not in expected or not isinstance(result["detection_results"], list):
            raise ValidationError("Unexpected or duplicate classification result.")
        expected.remove(pk)
        for detection in result["detection_results"]:
            height, width = detection["size"]
            left, top, right, bottom = detection["bbox"]
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValidationError("Invalid detection bounds.")
