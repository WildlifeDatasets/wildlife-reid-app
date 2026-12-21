from collections import Counter
from datetime import timedelta

from caidapp.models import MediaFile, Sequence, UploadedArchive
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Max, Q


def _upload_ready(upload_id, using):
    return (
        UploadedArchive.objects.using(using)
        .filter(pk=upload_id, import_finished=True, auto_recalculate_sequences=True)
        .exclude(taxon_status="TAIP")
    )


class _SequenceRecalculation:
    def __init__(self, upload_id, using):
        self.__qualname__ = type(self).__qualname__
        self.upload_id = upload_id
        self.using = using
        self.deleted_sequence_ids = set()

    def __call__(self):
        from caidapp.sequence_tasks import recalculate_sequences_task

        recalculate_sequences_task.delay(self.upload_id, sorted(self.deleted_sequence_ids), self.using)


def schedule_upload_sequences(upload_id, *, deleted_sequence_id=None, using="default"):
    """Schedule at most one recalculation per upload in the current transaction."""
    if upload_id is None:
        return
    # Django removes pending callbacks when their savepoint or transaction rolls
    # back. Reuse an existing registration instead of keeping a separate cache
    # which could survive a rollback. Candidate empty sequence IDs are checked
    # against current membership again by the worker.
    connection = transaction.get_connection(using)
    for _, callback, _ in connection.run_on_commit:
        if isinstance(callback, _SequenceRecalculation) and callback.upload_id == upload_id:
            if deleted_sequence_id is not None:
                callback.deleted_sequence_ids.add(deleted_sequence_id)
            return
    if not _upload_ready(upload_id, using).exists():
        return
    callback = _SequenceRecalculation(upload_id, using)
    if deleted_sequence_id is not None:
        callback.deleted_sequence_ids.add(deleted_sequence_id)
    transaction.on_commit(callback, using=using, robust=True)


def _capture_groups(mediafiles, max_gap):
    group = []
    for media in mediafiles:
        if group:
            previous = group[-1]
            if (
                media.locality_id != previous.locality_id
                or media.captured_at is None
                or previous.captured_at is None
                or media.captured_at - previous.captured_at > max_gap
            ):
                yield group
                group = []
        group.append(media)
    if group:
        yield group


def recalculate_upload_sequences(upload_id, *, deleted_sequence_ids=(), only_ready=False, using="default"):
    """Rebuild one upload's sequences from the current locality and capture time."""
    with transaction.atomic(using=using):
        archives = UploadedArchive.objects.using(using).select_for_update()
        if only_ready:
            archive = (
                archives.filter(pk=upload_id, import_finished=True, auto_recalculate_sequences=True)
                .exclude(taxon_status="TAIP")
                .first()
            )
            if archive is None:
                return 0
        else:
            archive = archives.get(pk=upload_id)
        return _recalculate_sequences(archive, deleted_sequence_ids, using)


def _recalculate_sequences(archive, deleted_sequence_ids, using):
    workgroup = archive.owner.workgroup if archive.owner_id else None
    max_gap = timedelta(seconds=workgroup.sequence_time_limit if workgroup else 120)

    mediafiles = list(
        MediaFile.objects.using(using)
        .select_for_update()
        .filter(parent=archive)
        .only("id", "sequence_id", "captured_at", "locality_id")
        .order_by("locality_id", "captured_at", "id")
    )
    sequences = Sequence.objects.using(using).filter(uploaded_archive=archive)
    local_sequence_ids = set(sequences.values_list("id", flat=True))
    assigned_ids = {media.sequence_id for media in mediafiles if media.sequence_id is not None}
    if (
        assigned_ids - local_sequence_ids
        or MediaFile.objects.using(using)
        .filter(sequence_id__in=local_sequence_ids)
        .filter(Q(parent__isnull=True) | ~Q(parent=archive))
        .exists()
    ):
        raise ValidationError("This upload has sequences shared with another collection.")

    max_local_id = sequences.aggregate(value=Max("local_id"))["value"]
    next_local_id = 0 if max_local_id is None else max_local_id + 1
    used_ids = set()
    changed = []
    for group in _capture_groups(mediafiles, max_gap):
        overlap = Counter(
            media.sequence_id for media in group if media.sequence_id is not None and media.sequence_id not in used_ids
        )
        if overlap:
            sequence_id = min(overlap, key=lambda candidate: (-overlap[candidate], candidate))
        else:
            sequence_id = Sequence.objects.using(using).create(uploaded_archive=archive, local_id=next_local_id).pk
            next_local_id += 1
        used_ids.add(sequence_id)
        for media in group:
            if media.sequence_id != sequence_id:
                media.sequence_id = sequence_id
                changed.append(media)

    MediaFile.objects.using(using).bulk_update(changed, ["sequence"], batch_size=500)
    obsolete_ids = (assigned_ids | set(deleted_sequence_ids)) - used_ids
    sequences.filter(id__in=obsolete_ids, mediafile__isnull=True).delete()
    return len(used_ids)
