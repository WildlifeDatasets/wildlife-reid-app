"""Private review sessions. Only the dedicated Celery worker loads embedding vectors."""

import hashlib
import json
import logging
import uuid
from datetime import timedelta

import numpy as np
from celery import shared_task
from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from . import beta_review, workflow_selection
from .models import AnimalObservation, MediaFile, ObservationEmbedding, ObservationPairAnnotation, WorkflowSelection
from .observation_embeddings import database_input, matching_database_input
from .observation_geometry import HAS_BBOX

logger = logging.getLogger(__name__)
LIFETIME = timedelta(days=30)


class ChangedSelection(Exception):
    """The worker or browser no longer has the selected inputs."""


def eligible(observations):
    """Limit observations to real objects in finished image uploads."""
    return observations.filter(
        HAS_BBOX | Q(bbox_x_center=None, bbox_y_center=None, bbox_width=None, bbox_height=None),
        is_no_detection_placeholder=False,
        mediafile__media_type="image",
        mediafile__parent__import_finished=True,
    ).filter(Q(mediafile__image_file__gt="") | Q(mediafile__mediafile__gt=""))


def _vector_records(observations):
    """Select a complete current profile without fetching vector or local-feature blobs."""
    records = (
        ObservationEmbedding.objects.filter(observation_id__in=observations)
        .only("profile_id", "observation_id", "input_specification")
        .order_by("-profile_id", "-pk")
    )
    profile_id = None
    ids = {}
    for row in records.iterator(chunk_size=500):
        if profile_id != row.profile_id:
            profile_id = row.profile_id
            ids = {}
        if row.observation_id not in ids and matching_database_input(
            row.input_specification, database_input(observations[row.observation_id])
        ):
            ids[row.observation_id] = row.pk
            if len(ids) == len(observations):
                return profile_id, ids
    return None, {}


def _load_vectors(records):
    """Fetch full vectors only on a cold start or a correction that needs replay."""
    vectors = {}
    rows = ObservationEmbedding.objects.filter(pk__in=records.values()).values_list(
        "observation_id", "vector", "profile__dimension"
    )
    for pk, values, dimension in rows.iterator(chunk_size=100):
        vector = np.asarray(values, dtype=float)
        if vector.shape != (dimension,) or not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError("Invalid embedding")
        vectors[pk] = vector
    if vectors.keys() != records.keys():
        raise ChangedSelection
    return vectors


def version(member, left, right):
    """Fingerprint the inputs of a pair so a later change can be detected."""
    inputs = [member.workgroup_id, database_input(left), database_input(right)]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def inputs(member, payload, *, lock_pair=()):
    """Check current membership, visibility, geometry and the ordered verdict history."""
    ids = payload["observations"]
    if not member.can_edit("identity"):
        raise ChangedSelection
    rows = eligible(AnimalObservation.objects.filter(pk__in=ids, mediafile__in=MediaFile.objects.for_user(member)))
    if lock_pair:
        list(rows.filter(pk__in=lock_pair).select_for_update(of=("self",)).values_list("pk", flat=True))
    observations = {
        row.pk: row
        for row in rows.select_related("mediafile")
        .only(
            "pk",
            "uuid",
            "bbox_x_center",
            "bbox_y_center",
            "bbox_width",
            "bbox_height",
            "orientation",
            "mediafile__id",
            "mediafile__image_file",
            "mediafile__mediafile",
            "mediafile__media_type",
        )
        .order_by("pk")
    }
    if list(observations) != ids or workflow_selection.membership(payload["files"], ids) != payload["membership"]:
        raise ChangedSelection

    reviews = ObservationPairAnnotation.objects.filter(
        reviewer=member,
        workgroup_id=member.workgroup_id,
        left_id__in=ids,
        right_id__in=ids,
    )
    answers = [
        row
        for row in reviews.order_by("updated_at", "pk")
        if row.input_version == version(member, observations[row.left_id], observations[row.right_id])
    ]
    signature = hashlib.sha256()
    for obs in observations.values():
        signature.update(json.dumps(database_input(obs), sort_keys=True).encode())
    for row in answers:
        signature.update(f"{row.pk}:{row.updated_at.isoformat()}:{row.decision}".encode())
    return observations, answers, signature.hexdigest()


def enqueue(selection):
    """Commit a fresh generation before publishing. Late deliveries cannot replace newer results."""
    token = uuid.uuid4().hex
    payload = selection.payload
    payload["job"] = {"token": token, "status": "queued", "started": timezone.now().timestamp()}
    selection.expires_at = timezone.now() + LIFETIME
    selection.save(update_fields=["payload", "expires_at"])

    def publish():
        try:
            compute.apply_async(args=[str(selection.pk), token], retry=False)
        except Exception:
            logger.exception("Could not publish beta review")
            _update(selection.pk, token, "queued", "failed", error="Could not queue the review. Please retry.")

    transaction.on_commit(publish)


@transaction.atomic
def _update(pk, token, expected, status, **changes):
    selection = (
        WorkflowSelection.objects.select_for_update()
        .filter(pk=pk, kind="pair_review", expires_at__gt=timezone.now())
        .first()
    )
    if not selection:
        return None
    job = selection.payload.get("job", {})
    if job.get("token") != token or job.get("status") != expected:
        return None
    job.update(status=status, **changes)
    selection.save(update_fields=["payload"])
    return selection


@shared_task(queue="beta_review", ignore_result=True)
def compute(pk, token):
    """Compute the next pair suggestion for a queued selection and store the outcome."""
    selection = _update(pk, token, "queued", "running", started=timezone.now().timestamp())
    if not selection:
        return
    try:
        member = selection.owner
        if member.workgroup_id != selection.workgroup_id:
            raise ChangedSelection
        payload = selection.payload
        observations, answers, signature = inputs(member, payload)
        profile_id, records = _vector_records(observations)
        if not profile_id:
            _update(pk, token, "running", "missing")
            return
        decisions = [(row.left_id, row.right_id, row.decision) for row in answers]
        labels, pair, unresolved = beta_review.suggest(
            records,
            decisions,
            cache_key=(str(pk), tuple(sorted(records.items()))),
            scalable=payload.get("scalable", False),
            load_vectors=_load_vectors,
        )
        _update(
            pk,
            token,
            "running",
            "ready",
            signature=signature,
            records=list(records.values()),
            profile=profile_id,
            labels=[labels[key] for key in observations],
            pair=pair,
            unresolved=unresolved,
        )
        return
    except ChangedSelection:
        error = "The observations changed or are unavailable. Select them again."
    except beta_review.InvalidThreshold:
        error = "β-Stability could not estimate a usable threshold. Choose more varied observations."
    except Exception:
        logger.exception("Beta review failed for selection %s", pk)
        error = "The background review failed. Retry or select a smaller set."
    _update(pk, token, "running", "failed", error=error)
