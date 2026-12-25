"""Record explicit removals of source archive members with their media deletion."""

from collections import defaultdict
from functools import partial

from caidapp.models import DuplicateProposal, MediaFile, UploadedArchive
from django.core.exceptions import ValidationError
from django.db import transaction

from .original_media import safe_member_path

DELETED_PATHS_KEY = "source_archive_deleted_paths"


def _deleted_path(media):
    if media.get("added_directory"):
        return None
    metadata = media.get("metadata_json") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    try:
        return safe_member_path(metadata.get("original_path") or media.get("original_filename"))
    except ValidationError:
        return None


def historical_deleted_paths(upload_id):
    """Recover only explicit past whole-media removals from signed duplicate-review audit records."""
    paths = set()
    decisions = DuplicateProposal.objects.filter(decision__has_key="merges").values_list("decision", flat=True)
    for decision in decisions.iterator():
        for merge in decision.get("merges") or []:
            if merge.get("operation") != "retain-whole-media-v2":
                continue
            removed_ids = set(merge.get("removed") or [])
            for media in (merge.get("before") or {}).get("media", []):
                if media.get("id") in removed_ids and media.get("parent_id") == upload_id:
                    path = _deleted_path(media)
                    if path:
                        paths.add(path)
    return paths


def lock_media_uploads(queryset):
    """Acquire containing upload locks before media locks, as sequence processing does."""
    using = queryset.db
    upload_ids = queryset.order_by().values_list("parent_id", flat=True).distinct()
    return list(UploadedArchive.objects.using(using).select_for_update().filter(pk__in=upload_ids).order_by("pk"))


@transaction.atomic
def delete_user_mediafiles(queryset):
    """Persist source member names and delete the authorized media rows atomically."""
    uploads = lock_media_uploads(queryset)
    mediafiles = list(
        queryset.select_for_update(of=("self",))
        .order_by("pk")
        .values("id", "parent_id", "original_filename", "metadata_json", "added_directory")
    )
    paths_by_upload = defaultdict(set)
    for media in mediafiles:
        path = _deleted_path(media)
        if path:
            paths_by_upload[media["parent_id"]].add(path)

    for upload in uploads:
        mapping = dict(upload.import_mapping or {})
        paths = paths_by_upload[upload.pk]
        if paths and upload.email_import_month is None:
            for stored in mapping.get(DELETED_PATHS_KEY) or []:
                try:
                    paths.add(safe_member_path(stored))
                except ValidationError:
                    continue
            mapping[DELETED_PATHS_KEY] = sorted(paths)
            from .original_media_auxiliary import KEY, delete_auxiliary_files

            auxiliary = mapping.get(KEY, {})
            removed_auxiliary = {member: record for member, record in auxiliary.items() if member in paths}
            if removed_auxiliary:
                mapping[KEY] = {member: record for member, record in auxiliary.items() if member not in paths}
                transaction.on_commit(partial(delete_auxiliary_files, upload.pk, removed_auxiliary), robust=True)
            upload.import_mapping = mapping
        upload.output_updated_at = None
        upload.save(update_fields=["import_mapping", "output_updated_at"])

    _, deleted_by_model = queryset.filter(pk__in=[media["id"] for media in mediafiles]).delete()
    return deleted_by_model.get(MediaFile._meta.label, 0)
