"""Reclassify registered media without rebuilding the upload or deleting observations."""

from hashlib import sha256

from django.core.exceptions import ValidationError

from caidapp.models import AnimalObservation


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
