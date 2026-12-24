"""Run visual comparisons on a versioned workgroup snapshot, independently of exact matches."""

import json
import logging
from collections import defaultdict
from datetime import timedelta
from functools import partial
from itertools import groupby

from celery import signature
from django.db import transaction
from django.utils import timezone

from . import duplicate_hashes as hashes
from . import duplicate_services as review
from . import models

logger = logging.getLogger(__name__)


def _images(group_id):
    return (
        hashes.group_media(group_id)
        .filter(media_type="image", hash_status="ready", hash_version=hashes.HASH_VERSION)
        .exclude(pixel_sha256="")
        .order_by("pk")
    )


def _embeddings(images):
    return models.ObservationEmbedding.objects.filter(
        observation__mediafile__in=images, observation__is_no_detection_placeholder=False
    ).order_by("pk")


def _version(images):
    return review.digest(
        [
            "copies-v1",
            list(images.values_list("pk", "hash_revision", "file_sha256")),
            list(_embeddings(images).values_list("pk", "observation__mediafile_id")),
        ]
    )


@transaction.atomic
def schedule_copies(group_id):
    """Reuse unchanged comparisons and supersede obsolete work after imports or embedding changes."""
    models.WorkGroup.objects.select_for_update().get(pk=group_id)
    images = _images(group_id)
    scans = models.DuplicateScan.objects.filter(workgroup_id=group_id, purpose="copies")
    latest = scans.order_by("-pk").first()
    version = _version(images)
    if latest and latest.algorithm == version:
        if latest.status == "succeeded":
            return
        if latest.status == "queued" and latest.created_at > timezone.now() - timedelta(hours=2):
            return
    if latest and latest.status == "queued":
        latest.status = "stale"
        latest.finished_at = timezone.now()
        latest.save(update_fields=["status", "finished_at"])
        transaction.on_commit(partial(cleanup_manifest, latest), robust=True)
    if len(images.order_by().values_list("pixel_sha256", flat=True).distinct()[:2]) < 2:
        _pending(group_id).update(status="stale")
        return
    scan = scans.create(workgroup_id=group_id, purpose="copies", algorithm=version, total=images.count())
    transaction.on_commit(partial(publish_copies, scan.pk), robust=True)


def _write_manifest(images, path):
    vectors = (
        _embeddings(images)
        .order_by("observation__mediafile_id", "pk")
        .values("profile_id", "vector", "observation_id", "observation__identity_id", "observation__mediafile_id")
    )
    by_image = groupby(vectors.iterator(), key=lambda row: row["observation__mediafile_id"])
    key, rows = next(by_image, (None, ()))
    with path.open("w", encoding="utf-8") as output:
        for image in images.only("mediafile").iterator():
            while key is not None and key < image.pk:
                key, rows = next(by_image, (None, ()))
            for row in rows if key == image.pk else [{}]:
                item = {
                    "mediafile_id": image.pk,
                    "original_path": str(review.media_path(image.mediafile.name)),
                    "observation_id": row.get("observation_id"),
                    "class_id": row.get("observation__identity_id"),
                    "label": None,
                    "profile_id": row.get("profile_id"),
                    "embedding": [row.get("vector"), None],
                }
                output.write(json.dumps(item) + "\n")


def cleanup_manifest(scan):
    """Remove private vectors and the worker CSV once the comparison has finished."""
    directory = review.scan_directory(scan)
    for name in ("images.jsonl", "images_copies.csv"):
        (directory / name).unlink(missing_ok=True)


def publish_copies(scan_id):
    """Send only the shared manifest path to the identification worker."""
    scan = models.DuplicateScan.objects.get(pk=scan_id)
    try:
        directory = review.scan_directory(scan)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "images.jsonl"
        _write_manifest(_images(scan.workgroup_id), path)
        signature(
            "detect_image_copies",
            kwargs={"organization_id": scan.workgroup_id, "input_metadata_file": str(path)},
            queue="identification_worker",
        ).apply_async(
            task_id=str(scan.uuid),
            link=signature("caidapp.tasks.finish_image_copies", args=[scan.pk], queue="celery"),
            link_error=signature("caidapp.tasks.fail_duplicate_scan", args=[scan.pk], immutable=True, queue="celery"),
        )
    except Exception:
        logger.exception("Could not dispatch image comparisons for scan %s", scan_id)
        review.fail_scan(scan_id)
        cleanup_manifest(scan)


def _pending(group_id):
    return models.DuplicateProposal.objects.filter(
        scan__workgroup_id=group_id, scan__purpose="copies", status="pending"
    )


def _store_groups(scan, result):
    pairs = defaultdict(list)
    for pair in result["copy_pairs"]:
        pairs[pair["mediafile_id_a"]].append(
            {key: pair[key] for key in ("mediafile_id_a", "mediafile_id_b", "kind", "changes", "source_mediafile_id")}
        )
    signatures = set()
    for group in result["copy_groups"]:
        if set(group["kinds"]) <= {"pixel_exact", "byte_exact"}:
            continue
        ids = sorted(group["mediafile_ids"])
        members = list(_images(scan.workgroup_id).filter(pk__in=ids).select_for_update(of=("self",)))
        expected = {item["mediafile_id"]: item["file_sha256"] for item in group["members"]}
        if [m.pk for m in members] != ids or any(m.file_sha256 != expected[m.pk] for m in members):
            raise ValueError("Image changed during comparison")
        matches = [pair for key in ids for pair in pairs[key]]
        if (
            group["keep_mediafile_id"] not in ids
            or not matches
            or any(pair["mediafile_id_b"] not in ids for pair in matches)
        ):
            raise ValueError("Invalid copy group")
        evidence = {"keep": group["keep_mediafile_id"], "pairs": matches}
        kind = "crop" if any("cropped" in pair["changes"] for pair in matches) else "visual"
        signatures.add(hashes._store_proposal(scan, kind, expected, members, evidence))
    _pending(scan.workgroup_id).exclude(fingerprint__in=signatures).update(status="stale")


@transaction.atomic
def finish_copies(scan_id, result):
    """Reject late callbacks and changed inputs before updating any review suggestions."""
    scan = models.DuplicateScan.objects.get(pk=scan_id)
    models.WorkGroup.objects.select_for_update().get(pk=scan.workgroup_id)
    scan.refresh_from_db()
    transaction.on_commit(partial(cleanup_manifest, scan), robust=True)
    if scan.status != "queued":
        return
    if result.get("status") != "DONE" or result.get("organization_id") != scan.workgroup_id:
        review.fail_scan(scan_id)
        return
    if scan.algorithm != _version(_images(scan.workgroup_id)):
        scan.status = "stale"
        transaction.on_commit(partial(schedule_copies, scan.workgroup_id), robust=True)
    else:
        try:
            with transaction.atomic():
                _store_groups(scan, result)
        except (ValueError, KeyError, TypeError):
            logger.exception("Rejected visual matches for scan %s", scan_id)
            review.fail_scan(scan_id)
            return
        scan.status = "succeeded"
        scan.processed = scan.total
        scan.message = result["message"]
    scan.finished_at = timezone.now()
    scan.save()
