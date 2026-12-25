"""Duplicate scans and explicit, transactional whole-media deduplication."""

import hashlib
import json
import logging
import math
import uuid
from copy import deepcopy
from datetime import timedelta
from functools import partial
from itertools import combinations
from pathlib import Path

from celery import signature
from django.conf import settings
from django.core import signing
from django.core.serializers.json import DjangoJSONEncoder
from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from . import models
from .duplicate_metadata import comparable_metadata, parse_exif
from .services import cleaning
from .services.media_deletion import delete_user_mediafiles, lock_media_uploads
from .services.note_mentions import preserve_combined_mentions
from .text_format import count_label

logger = logging.getLogger(__name__)
MAX_FILES = 100
FILE_FIELDS = ("mediafile", "image_file", "preview", "thumbnail", "static_thumbnail")
BBOX_FIELDS = ("bbox_x_center", "bbox_y_center", "bbox_width", "bbox_height")


def serializable(value):
    """Normalize database values to stable JSON for signed previews and audit records."""
    return json.loads(json.dumps(value, cls=DjangoJSONEncoder))


def digest(value):
    """Compute an unambiguous digest of a merge snapshot."""
    return hashlib.sha256(json.dumps(serializable(value), sort_keys=True).encode()).hexdigest()


def media_path(name):
    """Resolve only files below the media root, including protection against symlinks."""
    root = Path(settings.MEDIA_ROOT).resolve()
    path = (root / name).resolve()
    if not name or path == root or not path.is_relative_to(root):
        raise ValueError("Invalid media file path")
    return path


def owned_file_names(media):
    """Collect this source's exact files and conventional derivatives, never an entire upload directory."""
    names = {getattr(media, field).name for field in FILE_FIELDS if getattr(media, field).name}
    if not media.parent_id or not media.mediafile.name:
        return names
    root = Path(settings.MEDIA_ROOT).resolve()
    basename = Path(media.mediafile.name).name
    try:
        output = media_path(media.parent.outputdir)
        variants = [
            output / "previews" / Path(basename).with_suffix(".mp4" if media.media_type == "video" else ".webp"),
            output / "thumbnails" / Path(basename).with_suffix(".webp"),
            output / "static_thumbnails" / Path(basename).with_suffix(".webp"),
        ]
        detection = output / "detection_images"
        variants.append(detection / basename)
        if detection.is_dir():
            stem, suffix = Path(basename).stem, Path(basename).suffix
            for candidate in detection.iterdir():
                middle = candidate.name[len(stem) + 1 : -len(suffix)] if suffix else ""
                if candidate.name.startswith(stem + ".") and candidate.suffix == suffix and middle.isdigit():
                    variants.append(candidate)
        for candidate in variants:
            resolved = candidate.resolve()
            if resolved.is_relative_to(root) and resolved.is_file():
                names.add(resolved.relative_to(root).as_posix())
    except (OSError, ValueError):
        logger.warning("Could not enumerate conventional derivatives for media file %s", media.pk)
    return names


def _file_is_shared(name):
    query = Q()
    for field in FILE_FIELDS:
        query |= Q(**{field: name})
    if (
        models.MediaFile.objects.filter(query).exists()
        or models.UploadedArchive.objects.filter(thumbnail=name).exists()
    ):
        return True
    path = Path(name)
    if path.parent.name != "detection_images":
        return False
    basenames = {path.name}
    stem, _, index = path.stem.rpartition(".")
    if stem and index.isdigit():
        basenames.add(stem + path.suffix)
    candidates = Q()
    for basename in basenames:
        candidates |= Q(mediafile=basename) | Q(mediafile__endswith="/" + basename)
    return any(
        name in owned_file_names(media)
        for media in models.MediaFile.objects.filter(candidates).select_related("parent")
    )


def source_hash(name):
    """Fingerprint a source again before any destructive action."""
    result = hashlib.sha256()
    with media_path(name).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def scan_directory(scan):
    """Return a server-generated path, never a user-supplied filename."""
    root = getattr(settings, "DUPLICATE_SCAN_ROOT", Path(settings.SHARED_DATA_PATH) / "duplicate_scans")
    return Path(root) / str(scan.uuid)


@transaction.atomic
def create_scan(user, ids, include_crops=True, request_key=None):
    """Freeze an authorized, bounded selection and dispatch after commit."""
    models.CaIDUser.objects.select_for_update().get(pk=user.pk)
    request_key = uuid.UUID(str(request_key)) if request_key else uuid.uuid4()
    existing = models.DuplicateScan.objects.filter(requested_by=user, request_key=request_key).first()
    if existing:
        return existing
    ids = sorted(set(int(value) for value in ids))
    if not 2 <= len(ids) <= MAX_FILES:
        raise ValueError(f"Select between 2 and {count_label(MAX_FILES, 'media file')}")
    mediafiles = list(models.MediaFile.objects.for_user(user).filter(pk__in=ids).order_by("pk"))
    if len(mediafiles) != len(ids):
        raise ValueError("Some selected media files are unavailable")
    items = [
        {
            "id": media.pk,
            "name": media.original_filename,
            "source": media.mediafile.name,
            "media_type": media.media_type,
        }
        for media in mediafiles
    ]
    for item in items:
        if not media_path(item["source"]).is_file():
            raise ValueError("A selected source media file is unavailable")
    scan = models.DuplicateScan.objects.create(
        requested_by=user,
        request_key=request_key,
        items=items,
        include_crops=include_crops,
        task_id=str(uuid.uuid4()),
    )
    transaction.on_commit(partial(dispatch_scan, scan.pk))
    return scan


def dispatch_scan(scan_id):
    """Write the manifest and publish to the dedicated queue; preserve dispatch failure."""
    scan = models.DuplicateScan.objects.get(pk=scan_id)
    try:
        directory = scan_directory(scan)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "manifest.tmp"
        temporary.write_text(json.dumps({"items": scan.items, "include_crops": scan.include_crops}), encoding="utf-8")
        temporary.replace(directory / "manifest.json")
        signature("duplicates.scan", args=[str(scan.uuid)], queue="duplicate_worker").apply_async(
            task_id=scan.task_id,
            link=signature("caidapp.tasks.finish_duplicate_scan", args=[scan.pk], queue="celery"),
            link_error=signature("caidapp.tasks.fail_duplicate_scan", args=[scan.pk], immutable=True, queue="celery"),
        )
    except Exception:
        logger.exception("Failed to dispatch duplicate scan %s", scan_id)
        fail_scan(scan_id, "Could not start the duplicate worker. Please try again.")


def fail_scan(scan_id, message="Duplicate scan failed or timed out. No media files were changed."):
    """Reject late results after a failed or expired scan."""
    models.DuplicateScan.objects.filter(pk=scan_id, status="queued").update(
        status="failed",
        message=message,
        finished_at=timezone.now(),
    )


@transaction.atomic
def finish_scan(scan_id):
    """Import a result once, preserving snapshots even if a source has disappeared."""
    scan = models.DuplicateScan.objects.select_for_update().get(pk=scan_id)
    if scan.status != "queued":
        return
    result = json.loads((scan_directory(scan) / "result.json").read_text(encoding="utf-8"))
    if result.get("version") != "duplicates-v1":
        raise ValueError("Unsupported duplicate algorithm version")
    originals = {item["id"]: item for item in scan.items}
    records = {item["id"]: item for item in result["items"]}
    if set(records) != set(originals):
        raise ValueError("Duplicate result does not match its manifest")
    for key, item in records.items():
        if "error" not in item and item.get("source") != originals[key]["source"]:
            raise ValueError("Duplicate source changed")
    available = set(
        models.MediaFile.objects.for_user(scan.requested_by).filter(pk__in=originals).values_list("pk", flat=True)
    )
    for proposal in result["proposals"]:
        ids = proposal["members"]
        if (
            proposal["kind"] not in {"byte_exact", "pixel_exact", "crop"}
            or len(set(ids)) != len(ids)
            or len(ids) < 2
            or not set(ids).issubset(records)
        ):
            raise ValueError("Invalid duplicate proposal")
        row = models.DuplicateProposal.objects.create(
            scan=scan,
            kind=proposal["kind"],
            evidence=proposal["evidence"],
            status="pending" if set(ids).issubset(available) else "stale",
        )
        models.DuplicateProposalMember.objects.bulk_create(
            [
                models.DuplicateProposalMember(
                    proposal=row,
                    mediafile_id=key if key in available else None,
                    original_id=key,
                    snapshot=records[key],
                    position=index,
                )
                for index, key in enumerate(ids)
            ]
        )
    scan.items = result["items"]
    scan.algorithm = result["version"]
    scan.status = "succeeded"
    scan.finished_at = timezone.now()
    scan.save()


def refresh_scan(scan):
    """Recover a missed callback from the durable result; bound a lost worker's lifetime."""
    if scan.status == "queued":
        if (scan_directory(scan) / "result.json").is_file():
            try:
                finish_scan(scan.pk)
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception("Invalid duplicate scan result %s", scan.pk)
                fail_scan(scan.pk, "Could not read duplicate scan results.")
        elif scan.created_at < timezone.now() - timedelta(hours=2):
            fail_scan(scan.pk)
        scan.refresh_from_db()


def invalidate_deleted_media(mediafile_id):
    """Close affected proposals without inventing a new crop relationship."""
    proposals = models.DuplicateProposal.objects.filter(
        status="pending",
        members__original_id=mediafile_id,
    ).distinct()
    for proposal in proposals:
        if proposal.kind in {"crop", "visual"} or proposal.members.filter(mediafile__isnull=False).count() < 2:
            proposal.status = "stale"
            proposal.save(update_fields=["status"])


def proposal_media(proposal, user, lock=False):
    """Authorize all live members, not just the user who initiated the scan."""
    ids = list(proposal.members.filter(mediafile__isnull=False).values_list("mediafile_id", flat=True))
    queryset = (
        models.MediaFile.objects.for_user(user)
        .filter(pk__in=ids)
        .order_by("pk")
        .select_related("parent", "locality", "sequence")
        .prefetch_related("observations__identity", "observations__taxon", "tag_set")
    )
    if proposal.scan.workgroup_id:
        if proposal.scan.workgroup_id != user.workgroup_id:
            raise ValueError("The duplicate proposal belongs to another workgroup")
        queryset = queryset.filter(parent__owner__workgroup_id=proposal.scan.workgroup_id, parent__import_finished=True)
    if lock:
        queryset = queryset.select_for_update(of=("self",))
    rows = list(queryset)
    if len(rows) != len(ids):
        raise ValueError("Some proposal members are no longer accessible")
    return rows


def retention_score(media):
    """Prefer richer records; a verified taxon or representative identity counts as three facts."""
    score = sum(
        bool(getattr(media, field)) for field in ("captured_at", "locality_id", "location", "note", "metadata_json")
    )
    for observation in media.observations.all():
        if observation.is_no_detection_placeholder:
            continue
        if observation.taxon_id:
            score += 3 if observation.taxon_verified else 1
        if observation.identity_id:
            score += 3 if observation.identity_is_representative else 1
        if all(getattr(observation, field) is not None for field in BBOX_FIELDS):
            score += 1
    return score


def preferred_media(rows, proposal=None):
    """Use the same deterministic survivor in the catalogue and review."""
    if proposal and proposal.scan.purpose == "copies":
        for media in rows:
            if media.pk == proposal.evidence["keep"]:
                return media
    return max(rows, key=lambda media: (retention_score(media), len(media.original_filename or ""), -media.pk))


METADATA_FIELDS = ("captured_at", "locality_id", "location", "note", "metadata_json", "media_type")


def metadata_state(media, observations, tags):
    """Compare domain data without record IDs, provenance timestamps, upload or sequence membership."""
    ignored = {"id", "uuid", "mediafile", "updated_by", "updated_at", "taxon_verified_at"}
    annotations = [
        {
            field.attname: (
                comparable_metadata(obs.get(field.attname)) if field.name == "metadata_json" else obs.get(field.attname)
            )
            for field in models.AnimalObservation._meta.concrete_fields
            if field.name not in ignored
        }
        for obs in observations
        if not obs.get("is_no_detection_placeholder")
    ]
    fields = {
        field: comparable_metadata(media.get(field)) if field == "metadata_json" else media.get(field)
        for field in METADATA_FIELDS
    }
    for field in ("location", "note", "metadata_json"):
        if fields[field] is None or fields[field] == "" or fields[field] == {}:
            fields[field] = None
    return {
        "media": fields,
        "observations": sorted(annotations, key=digest),
        "tags": sorted(tags),
    }


def _changed_metadata_paths(values):
    return [".".join(path) or "metadata" for path, _ in changed_metadata_values(values)]


MISSING = object()


def changed_metadata_values(values, prefix=()):
    """Keep differing values aligned with the supplied files, including missing keys."""
    if any(isinstance(value, dict) for value in values) and all(
        value is None or isinstance(value, dict) for value in values
    ):
        values = [{} if value is None else value for value in values]
    if all(isinstance(value, dict) for value in values):
        result = []
        for key in sorted(set().union(*(value.keys() for value in values))):
            items = [value.get(key, MISSING) for value in values]
            path = prefix + (str(key),)
            if any(item is MISSING for item in items) and all(
                item is MISSING or isinstance(item, dict) for item in items
            ) and any(item for item in items if item is not MISSING):
                result.extend(changed_metadata_values([{} if item is MISSING else item for item in items], path))
            elif any(item is MISSING for item in items):
                result.append((path, items))
            else:
                result.extend(changed_metadata_values(items, path))
        return result
    return [(prefix, values)] if len({digest(value) for value in values}) > 1 else []


def source_details(files):
    """Use opaque field IDs so dotted keys and nested paths cannot collide."""
    values = [comparable_metadata(media.metadata_json) for media in files]
    labels = {
        "media_id": "Media ID",
        "predicted_class_id": "Predicted class ID",
        "predicted_prob": "Prediction probability",
        "vanilla_location": "Original location",
        "location": "Imported location",
        "locality": "Imported locality",
        "note": "Imported note",
        "captured_at": "Imported capture time",
    }
    details = []
    for parts, items in changed_metadata_values(values):
        path = ".".join(parts) or "metadata"
        key = path.removesuffix("_raw")
        label = labels.get(key, key.replace("_", " "))
        if path.endswith("_raw"):
            label += " (raw)"
        cells = []
        keys = []
        for item in items:
            if item is MISSING:
                cells.append("Not present")
                keys.append("missing")
            else:
                cells.append(item if isinstance(item, str) and item else json.dumps(item, ensure_ascii=False, default=str))
                keys.append(digest(item))
        details.append({
            "field": "source_" + digest(parts)[:24],
            "label": label,
            "cells": cells,
            "keys": keys,
            "path": parts,
            "items": items,
        })
    # Only combine known aliases when the entire column agrees. Equal values
    # alone do not make unrelated fields (such as two different IDs) aliases.
    by_path = {detail["path"]: detail for detail in details}
    for detail in details:
        if len(detail["path"]) != 1:
            continue
        name = detail["path"][0]
        base = "location" if name == "vanilla_location" else name.removesuffix("_raw")
        if base != name:
            original = by_path.get((base,))
            if original and original["keys"] == detail["keys"]:
                detail["mirror"] = original.get("mirror", original["field"])
                continue
        if base not in {"location", "locality", "note", "captured_at"}:
            continue
        imported = [None if item is MISSING or item in (None, "") else str(item) for item in detail["items"]]
        current = [str(getattr(media, base) or "") or None for media in files]
        if len(set(current)) > 1 and imported == current:
            detail["mirror"] = base
    return details


def apply_source_choices(kept, removed, take):
    """Only copy values from server-derived paths and locked members of this plan."""
    files = [kept, *removed]
    positions = {media.pk: i for i, media in enumerate(files)}
    metadata = deepcopy(kept.metadata_json)
    changed = False
    for detail in source_details(files):
        field = detail.get("mirror", detail["field"])
        if field not in take:
            continue
        changed = True
        value = detail["items"][positions[take[field]]]
        path = detail["path"]
        if not path:
            metadata = value
            continue
        if metadata is None:
            metadata = {}
        parent = metadata
        for index, key in enumerate(path[:-1]):
            child = parent.get(key)
            if index == 0 and key == "exif":
                child = parse_exif(child)
            parent[key] = child if isinstance(child, dict) else {}
            parent = parent[key]
        if value is MISSING:
            parent.pop(path[-1], None)
        else:
            parent[path[-1]] = value
    if changed:
        kept.metadata_json = metadata
    return changed


def detailed_differences(rows, states, warnings):
    """Explain every stricter comparison category without exposing raw EXIF/GPS values in tooltips."""
    if len(rows) < 2:
        return []
    details = []
    ordinary = {warning["field"] for warning in warnings}

    def add(field, label, values):
        if len({digest(value) for value in values}) <= 1:
            return
        details.append(
            {
                "field": field,
                "label": label,
                "values": [
                    {
                        "id": media.pk,
                        "name": media.original_filename,
                        "upload": media.parent.name if media.parent else "—",
                        "value": (
                            ", ".join("Yes" if item else "No" for item in value)
                            if isinstance(value, list) and value and all(isinstance(item, bool) for item in value)
                            else serializable(value)
                        ),
                    }
                    for media, value in zip(rows, values)
                ],
            }
        )

    paths = _changed_metadata_paths([state["media"]["metadata_json"] for state in states])
    if paths:
        details.append(
            {"field": "source_metadata", "label": "Source metadata differs: " + ", ".join(paths), "values": []}
        )
    if "media_type" not in ordinary:
        add("media_type", "Media types differ", [state["media"]["media_type"] for state in states])
    objects = [state["observations"] for state in states]
    add("observation_count", "Number of detected observations differs", [len(items) for items in objects])
    boxes = [
        sorted(
            {
                digest(tuple(obs[field] for field in BBOX_FIELDS)): tuple(obs[field] for field in BBOX_FIELDS)
                for obs in items
                if any(obs[field] is not None for field in BBOX_FIELDS)
            }.values(),
            key=digest,
        )
        for items in objects
    ]
    add("bounding_boxes", "Observation bounding boxes differ", boxes)
    ignored = set(BBOX_FIELDS) | {"is_no_detection_placeholder"}
    for field in objects[0][0] if all(objects) else {}:
        if (
            field in ignored
            or (field == "identity_id" and "identities" in ordinary)
            or (field == "taxon_id" and "taxa" in ordinary)
        ):
            continue
        values = [sorted({digest(obs[field]): obs[field] for obs in items}.values(), key=digest) for items in objects]
        if field == "metadata_json":
            if len({digest(value) for value in values}) > 1:
                paths = (
                    _changed_metadata_paths([value[0] for value in values])
                    if all(len(value) == 1 for value in values)
                    else []
                )
                details.append(
                    {
                        "field": "observation_metadata",
                        "label": "Observation metadata differs"
                        + (": " + ", ".join(paths) if paths else " between objects"),
                        "values": [],
                    }
                )
            continue
        label = {
            "taxon_verified": "Taxon verification differs",
            "identity_is_representative": "Representative identity flags differ",
            "identity_id": "Identity assignment per observation differs",
            "taxon_id": "Taxon assignment per observation differs",
            "predicted_taxon_id": "Predicted taxon differs",
            "predicted_taxon_confidence": "Taxon prediction confidence differs",
            "orientation": "Observation orientation differs",
        }.get(field, "Observation field differs: " + field)
        add(field, label, values)
    add(
        "tags",
        "Tag membership differs",
        [sorted([f"{tag.name} (#{tag.pk})" for tag in media.tag_set.all()]) for media in rows],
    )
    if not details and not warnings and len({digest(state) for state in states}) > 1:
        details.append(
            {
                "field": "observation_assignments",
                "label": "Observation field combinations differ between objects",
                "values": [],
            }
        )
    return details


def proposal_summary(proposal):
    """Compare cached metadata without reading sources; destructive previews recheck the actual files."""
    members = list(proposal.members.all())
    rows = [member.mediafile for member in members if member.mediafile_id]
    kept = preferred_media(rows, proposal) if rows else None
    observations = [obs for media in rows for obs in media.observations.all()]
    warnings = _difference_warnings(rows, observations) if len(rows) > 1 else []
    eligible = proposal.status == "pending" and len(rows) > 1 and proposal.kind in {"byte_exact", "pixel_exact"}
    states = [
        metadata_state(
            {field: getattr(media, field) for field in METADATA_FIELDS},
            [obs.__dict__ for obs in media.observations.all()],
            [tag.pk for tag in media.tag_set.all()],
        )
        for media in rows
    ]
    perfect = eligible and len({digest(state) for state in states}) == 1 and not warnings
    extra = detailed_differences(rows, states, warnings)
    return {
        "keep_id": kept.pk if kept else None,
        "difference_count": len(warnings) if len(rows) > 1 else None,
        "warnings": warnings,
        "extra_differences": extra,
        "total_difference_count": len(warnings) + len(extra) if len(rows) > 1 else None,
        "perfect": perfect,
        "eligible": eligible,
        "members": [
            {
                "media": member.mediafile,
                "name": (
                    member.mediafile.original_filename
                    if member.mediafile_id
                    else member.snapshot.get("name", "Removed media file")
                ),
                "role": (
                    ("keep" if member.mediafile_id == kept.pk else "delete")
                    if kept and (eligible or proposal.status == "resolved")
                    else "reference"
                ),
            }
            for member in members
        ],
    }


def identity_merge_candidates(proposal, mediafiles=None):
    """Offer reviewed merges for the same object across exact image copies in this group."""
    group_id = proposal.scan.workgroup_id
    if not group_id or proposal.status != "pending" or proposal.kind not in {"byte_exact", "pixel_exact"}:
        return []
    rows = (
        list(mediafiles)
        if mediafiles is not None
        else [member.mediafile for member in proposal.members.all() if member.mediafile_id]
    )
    locations = {}
    identities = {}
    for media in rows:
        if media.media_type != "image":
            continue
        for observation in media.observations.all():
            if observation.is_no_detection_placeholder or not observation.identity_id:
                continue
            identity = observation.identity
            if identity.owner_workgroup_id != group_id:
                continue
            box = [getattr(observation, field) for field in BBOX_FIELDS]
            if any(value is None or not math.isfinite(value) for value in box) or min(box[2:]) <= 0:
                continue
            cx, cy, width, height = box
            if cx - width / 2 < 0 or cy - height / 2 < 0 or cx + width / 2 > 1 or cy + height / 2 > 1:
                continue
            identities[identity.pk] = identity
            key = tuple(round(value, 6) for value in box)
            locations.setdefault(key, {}).setdefault(identity.pk, set()).add(media.pk)
    excluded = {
        tuple(sorted(pair))
        for pair in models.MergeIdentitySuggestionExclusion.objects.filter(workgroup_id=group_id).values_list(
            "identity_a_id", "identity_b_id"
        )
    }
    pairs = {}
    kept = preferred_media(rows, proposal) if rows else None
    for members in locations.values():
        for first, second in combinations(sorted(members), 2):
            if (first, second) in excluded or (first, second) in pairs:
                continue
            sample = next(((a, b) for a in sorted(members[first]) for b in sorted(members[second]) if a != b), None)
            if sample is None:
                continue
            a, b = sample
            source, target = first, second
            if kept and a == kept.pk:
                source, target, a, b = second, first, b, a
            pairs[(first, second)] = {
                "source": identities[source],
                "target": identities[target],
                "source_media_id": a,
                "target_media_id": b,
            }
    return list(pairs.values())


def _difference_warnings(rows, observations):
    """Compare meaningful file facts and assigned identities, without reconciling anonymous observations."""
    warnings = []
    real = [obs for obs in observations if not obs.is_no_detection_placeholder]
    identities = {
        media.pk: sorted({str(obs.identity) for obs in real if obs.mediafile_id == media.pk and obs.identity_id})
        for media in rows
    }
    taxa = {
        media.pk: sorted({str(obs.taxon) for obs in real if obs.mediafile_id == media.pk and obs.taxon_id})
        for media in rows
    }

    def compare(key, label, values, comparison=None):
        if len({digest(value) for value in (comparison if comparison is not None else values).values()}) > 1:
            warnings.append(
                {
                    "field": key,
                    "label": label,
                    "values": [
                        {"id": media.pk, "name": media.original_filename, "value": values[media.pk] or "—"}
                        for media in rows
                    ],
                }
            )

    # Compare IDs, not just names: two different identities may share a display name.
    identity_ids = {
        media.pk: sorted({obs.identity_id for obs in real if obs.mediafile_id == media.pk and obs.identity_id})
        for media in rows
    }
    if len({digest(value) for value in identity_ids.values()}) > 1:
        warnings.append(
            {
                "field": "identities",
                "label": "Assigned identities differ",
                "values": [
                    {
                        "id": media.pk,
                        "name": media.original_filename,
                        "value": ", ".join(identities[media.pk]) or "No assigned identity",
                    }
                    for media in rows
                ],
            }
        )
    taxon_ids = {
        media.pk: sorted({obs.taxon_id for obs in real if obs.mediafile_id == media.pk and obs.taxon_id})
        for media in rows
    }
    if len({digest(value) for value in taxon_ids.values()}) > 1:
        warnings.append(
            {
                "field": "taxa",
                "label": "Taxa differ",
                "values": [
                    {"id": media.pk, "name": media.original_filename, "value": ", ".join(taxa[media.pk]) or "No taxon"}
                    for media in rows
                ],
            }
        )
    compare("captured_at", "Capture dates differ", {media.pk: serializable(media.captured_at) for media in rows})
    for field, label in [
        ("locality", "Localities differ"),
        ("location", "Locations differ"),
        ("note", "Notes differ"),
    ]:
        values = {media.pk: str(getattr(media, field)) if getattr(media, field) else None for media in rows}
        compare(field, label, values, {media.pk: media.locality_id for media in rows} if field == "locality" else None)
    return warnings


TRANSFER_LABELS = {
    "captured_at": "Captured",
    "locality": "Locality",
    "location": "GPS coordinates",
    "identities": "Identities",
    "taxa": "Taxa",
    "note": "Note",
}


def transfer_values(media, real, fields, workgroup_id):
    """Return each eligible target's value and whether it can also serve as a source."""
    values = {}
    for field in fields & TRANSFER_LABELS.keys():
        if field in {"identities", "taxa"}:
            if len(real) != 1:
                continue
            value = real[0].identity if field == "identities" else real[0].taxon
            allowed = value is not None and (field != "identities" or value.owner_workgroup_id == workgroup_id)
        else:
            value = getattr(media, field)
            allowed = field == "locality" or value not in (None, "")
        values[field] = (value, allowed)
    return values


def transfer_options(rows, observations, warnings):
    """Offer only reviewed sources and unambiguous observation-level replacements."""
    real = {media.pk: [] for media in rows}
    for obs in observations:
        if not obs.is_no_detection_placeholder:
            real[obs.mediafile_id].append(obs)
    fields = {warning["field"] for warning in warnings}
    group_id = rows[0].parent.owner.workgroup_id if "identities" in fields else None
    target = transfer_values(rows[0], real[rows[0].pk], fields, group_id)
    result = []
    for source in rows[1:]:
        options = transfer_values(source, real[source.pk], fields, group_id)
        for field in sorted(target.keys() & options.keys()):
            value, allowed = options[field]
            if allowed and value != target[field][0]:
                result.append(
                    {
                        "field": field,
                        "source_id": source.pk,
                        "value": str(value) if value not in (None, "") else "—",
                        "source_name": source.original_filename,
                    }
                )
    for detail in source_details(rows):
        if "mirror" in detail:
            continue
        for index, source in enumerate(rows[1:], 1):
            if detail["keys"][index] != detail["keys"][0]:
                result.append({
                    "field": detail["field"],
                    "label": detail["label"],
                    "source_id": source.pk,
                    "value": detail["cells"][index],
                    "source_name": source.original_filename,
                })
    return result


def selected_transfers(plan, take):
    """Validate the source for every chosen field against this specific deletion preview."""
    if not isinstance(take, dict):
        raise ValueError("Invalid metadata replacements")
    selected = [
        {**option, "label": option.get("label") or TRANSFER_LABELS[option["field"]]}
        for option in plan["transfer_options"]
        if take.get(option["field"]) == option["source_id"]
    ]
    if len(selected) != len(take):
        raise ValueError("A selected value is no longer available. Review the group again.")
    return selected


def build_plan(proposal, user, keep_id, remove_ids=None, lock=False):
    """Preview whole-file deletion and the explicit metadata replacements available to the reviewer."""
    if proposal.status != "pending":
        raise ValueError("This proposal is no longer pending")
    if proposal.kind == "reference_exact":
        raise ValueError(
            "Matching reference frames do not establish that the videos are duplicates. No removal is available."
        )
    all_media = proposal_media(proposal, user, lock=lock)
    by_id = {media.pk: media for media in all_media}
    if keep_id not in by_id:
        raise ValueError("Select a live proposal member to keep")
    remove_ids = sorted(set(remove_ids if remove_ids is not None else set(by_id) - {keep_id}))
    if not remove_ids or keep_id in remove_ids or not set(remove_ids).issubset(by_id):
        raise ValueError("Select other live members to remove")
    if proposal.scan.purpose == "copies":
        if len(remove_ids) != 1 or not any(
            {pair["mediafile_id_a"], pair["mediafile_id_b"]} == {keep_id, remove_ids[0]}
            for pair in proposal.evidence["pairs"]
        ):
            raise ValueError("Select one directly matched pair for visual review.")
    ids = [keep_id] + remove_ids
    rows = [by_id[key] for key in ids]
    snapshots = {member.original_id: member.snapshot for member in proposal.members.all()}
    observed = models.AnimalObservation.objects.filter(mediafile_id__in=ids).order_by("pk")
    if lock:
        observed = observed.select_for_update(of=("self",))
    observations = list(observed.select_related("identity", "taxon"))
    state = {
        "members": sorted(by_id),
        "media": [],
        "observations": serializable(
            list(
                models.AnimalObservation.objects.filter(pk__in=[item.pk for item in observations])
                .order_by("pk")
                .values()
            )
        ),
        "tags": list(models.Tag.mediafiles.through.objects.filter(mediafile_id__in=ids).order_by("pk").values()),
    }
    for media in rows:
        snapshot = snapshots[media.pk]
        if proposal.scan.purpose == "copies" and (
            media.hash_status != "ready" or media.file_sha256 != snapshot["sha256"]
        ):
            raise ValueError("Image changed. Wait for updated suggestions.")
        if proposal.scan.purpose == "exact":
            from .duplicate_hashes import HASH_VERSION

            field = "pixel_sha256" if proposal.kind == "pixel_exact" else "file_sha256"
            if (
                media.hash_status != "ready"
                or media.hash_version != HASH_VERSION
                or getattr(media, field) != proposal.evidence.get("hash")
            ):
                raise ValueError("Duplicate evidence changed. Wait for the group's updated suggestions.")
        if media.mediafile.name != snapshot["source"] or source_hash(media.mediafile.name) != snapshot["sha256"]:
            raise ValueError("A source media file changed. Run duplicate detection again.")
        state["media"].append(serializable(models.MediaFile.objects.filter(pk=media.pk).values().get()))
    warnings = _difference_warnings(rows, observations)
    comparison_states = [
        metadata_state(
            media,
            [obs for obs in state["observations"] if obs["mediafile_id"] == media["id"]],
            [tag["tag_id"] for tag in state["tags"] if tag["mediafile_id"] == media["id"]],
        )
        for media in state["media"]
    ]
    extra = detailed_differences(rows, comparison_states, warnings)
    if proposal.kind == "crop":
        warnings.append(
            {
                "field": "crop",
                "label": (
                    "These are overlapping images, not exact copies. "
                    "Deleting the marked file also removes content outside the crop."
                ),
                "values": [],
            }
        )
    return {
        "keep_id": keep_id,
        "remove_ids": remove_ids,
        "warnings": warnings,
        "extra_differences": extra,
        "total_difference_count": len(warnings) + len(extra),
        "transfer_options": transfer_options(rows, observations, warnings),
        "snapshot": digest(state),
        "audit": state,
        "members": all_media,
    }


def preview_token(proposal, user, plan):
    """Bind a short-lived preview to the user, exact action, and current database state."""
    return signing.dumps(
        {
            "operation": "retain-whole-media-v2",
            "proposal": str(proposal.uuid),
            "user": user.pk,
            "keep": plan["keep_id"],
            "remove": plan["remove_ids"],
            "snapshot": plan["snapshot"],
        },
        salt="duplicate-delete-v2",
    )


def dismissal_version(proposal, members):
    """Bind reopening to the same duplicate evidence and media source generations."""
    sources = [
        (row.pk, row.hash_revision, row.hash_version, row.file_sha256, row.pixel_sha256, row.reference_sha256)
        for row in members
    ]
    return digest([proposal.kind, proposal.fingerprint, proposal.evidence, sources])


@transaction.atomic
def dismiss_proposal(proposal_id, user):
    """Dismiss a remaining suggestion without overwriting previous partial-merge audit."""
    proposal = models.DuplicateProposal.objects.get(pk=proposal_id)
    members = proposal_media(proposal, user, lock=True)
    proposal = models.DuplicateProposal.objects.select_for_update().get(pk=proposal_id)
    if proposal.status != "pending":
        raise ValueError("This proposal is no longer pending")
    decision = dict(proposal.decision)
    decision["dismissed_by"] = user.pk
    proposal.decision = decision
    proposal.status = "dismissed"
    proposal.reviewed_at = timezone.now()
    proposal.save(update_fields=["decision", "status", "reviewed_at"])
    if proposal.scan.workgroup_id:
        ids = [row.pk for row in members]
        cleaning.record(
            user,
            cleaning.Action.DISMISS,
            "Media files " + ", ".join(f"#{pk}" for pk in ids),
            run_id=proposal.scan_id,
            version=dismissal_version(proposal, members),
            details={"proposal": str(proposal.uuid), "members": ids, "reviewed_at": proposal.reviewed_at.isoformat()},
        )


@transaction.atomic
def apply_merge(proposal_id, user, token, edits=None):
    """Apply opt-in edits and delete the reviewed counterparts atomically, preserving survivor geometry."""
    signed = signing.loads(token, salt="duplicate-delete-v2", max_age=1800)
    proposal = models.DuplicateProposal.objects.get(pk=proposal_id)
    lock_media_uploads(models.MediaFile.objects.filter(pk__in=proposal.members.values("mediafile_id")))
    # Acquire media locks before proposal locks: deleting media also invalidates
    # other proposals and must not deadlock with a concurrent overlapping merge.
    proposal_media(proposal, user, lock=True)
    proposal = models.DuplicateProposal.objects.select_for_update().get(pk=proposal_id)
    if (
        signed.get("operation") != "retain-whole-media-v2"
        or signed["user"] != user.pk
        or signed["proposal"] != str(proposal.uuid)
    ):
        raise ValueError("Invalid merge preview")
    # All merges acquire media locks in primary-key order, including overlapping scans.
    plan = build_plan(proposal, user, signed["keep"], signed["remove"], lock=True)
    if plan["snapshot"] != signed["snapshot"]:
        raise ValueError("Metadata or proposal members changed. Review the refreshed preview.")
    kept = next(media for media in plan["members"] if media.pk == plan["keep_id"])
    removed = [media for media in plan["members"] if media.pk in plan["remove_ids"]]
    edits = {} if edits is None else edits
    if not isinstance(edits, dict) or set(edits) - {"note", "take"}:
        raise ValueError("Invalid retained-file edits")
    take = edits.get("take", {})
    selected_transfers(plan, take)
    if "note" in edits and not isinstance(edits["note"], str):
        raise ValueError("The note must be text")
    sources = {media.pk: media for media in removed}
    changed_fields = []
    if take and apply_source_choices(kept, removed, take):
        changed_fields.append("metadata_json")
    if "note" in edits and edits["note"] != kept.note:
        kept.note = edits["note"]
        changed_fields.append("note")
    observation_changes = {}
    for field, source_id in take.items():
        if field.startswith("source_"):
            continue
        source = sources[source_id]
        if field in {"identities", "taxa"}:
            target_field = "identity" if field == "identities" else "taxon"
            source_observation = source.observations.get(is_no_detection_placeholder=False)
            observation_changes[target_field] = getattr(source_observation, target_field)
        else:
            setattr(kept, field, getattr(source, field))
            changed_fields.append(field)
    if observation_changes:
        observation = kept.observations.get(is_no_detection_placeholder=False)
        if kept.used_for_init_identification or observation.identity_is_representative:
            models.WorkGroup.objects.filter(pk=kept.parent.owner.workgroup_id).update(
                identification_initialized_model=None
            )
        for field, value in observation_changes.items():
            setattr(observation, field, value)
        fields = list(observation_changes) + ["updated_by", "updated_at"]
        if "identity" in observation_changes:
            observation.identity_is_representative = False
            fields.append("identity_is_representative")
        if "taxon" in observation_changes:
            observation.taxon_verified = True
            observation.taxon_verified_at = timezone.now()
            fields += ["taxon_verified", "taxon_verified_at"]
        observation.updated_by, observation.updated_at = user, timezone.now()
        observation.save(update_fields=fields, schedule_identification=False)
        models.MediafileIdentificationSuggestion.objects.filter(mediafile=kept).delete()
    if changed_fields:
        if "note" in changed_fields:
            preserve_combined_mentions(kept, removed)
        kept.save(update_fields=changed_fields)
    from .bbox_services import _invalidate_reid

    # Never move observations, replace survivor previews, or invalidate its geometry embeddings.
    for media in removed:
        _invalidate_reid(media, list(media.observations.all()), schedule_identification=False)
    decision = dict(proposal.decision)
    decision.setdefault("merges", []).append(
        serializable(
            {
                "kept": kept.pk,
                "removed": plan["remove_ids"],
                "by": user.pk,
                "at": timezone.now(),
                "operation": "retain-whole-media-v2",
                "warnings": plan["warnings"],
                "edits": edits,
                "before": plan["audit"],
                "retained": serializable(models.MediaFile.objects.filter(pk=kept.pk).values().get()),
            }
        )
    )
    proposal.decision = decision
    proposal.reviewed_at = timezone.now()
    remaining = len(plan["members"]) - len(removed)
    proposal.status = "resolved" if remaining < 2 else "pending"
    if remaining >= 2 and proposal.scan.purpose == "copies":
        proposal.status = "stale"  # Remaining members may no longer be connected.
    proposal.save()
    if proposal.scan.workgroup_id:
        cleaning.record(
            user,
            cleaning.Action.REMOVE,
            f"Kept #{kept.pk} · Removed " + ", ".join(f"#{pk}" for pk in plan["remove_ids"]),
            run_id=proposal.scan_id,
            details={"proposal": str(proposal.uuid), "kept": kept.pk, "removed": plan["remove_ids"]},
        )
    names = set().union(*(owned_file_names(media) for media in removed))
    cleanup_ids = [models.DuplicateFileCleanup.objects.create(storage_name=name).pk for name in sorted(names)]
    delete_user_mediafiles(models.MediaFile.objects.filter(pk__in=plan["remove_ids"]))
    from .tasks import cleanup_duplicate_files

    transaction.on_commit(partial(cleanup_duplicate_files.delay, cleanup_ids), robust=True)
    return kept.pk


def cleanup_files(ids):
    """Retryable deletion after commit; never delete a path still referenced by another media file."""
    for intent in models.DuplicateFileCleanup.objects.filter(pk__in=ids, status="pending"):
        try:
            if _file_is_shared(intent.storage_name):
                intent.status = "shared"
            else:
                path = media_path(intent.storage_name)
                path.unlink(missing_ok=True)
                intent.status = "deleted"
            intent.message = ""
        except (OSError, ValueError):
            intent.message = "File cleanup needs retry; media-file merge is complete."
            logger.exception("Duplicate cleanup failed %s", intent.pk)
        intent.save(update_fields=["status", "message"])
