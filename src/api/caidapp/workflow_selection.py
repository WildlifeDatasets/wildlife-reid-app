"""Private, expiring workflow URLs independent of the browser's shared session."""

import hashlib
import uuid
from datetime import timedelta
from functools import wraps

from django.contrib import messages
from django.db.models import Q
from django.http import JsonResponse
from django.shortcuts import redirect
from django.urls import reverse
from django.utils import timezone

from . import models


def create(request, kind, file_ids, return_url, *, lifetime=timedelta(hours=2), **options):
    """Store a member's selection for a follow-up workflow and discard expired ones."""
    member = request.user.caiduser
    now = timezone.now()
    models.WorkflowSelection.objects.filter(expires_at__lte=now).delete()
    file_ids = sorted(set(file_ids))
    if kind != "metadata":
        options["membership"] = membership(file_ids, options.get("observations"))
    return models.WorkflowSelection.objects.create(
        owner=member,
        workgroup_id=member.workgroup_id,
        kind=kind,
        expires_at=now + lifetime,
        payload={"files": file_ids, "return_url": return_url, **options},
    )


def start(request, kind, file_ids, return_url, *, beta_stability=False, **options):
    """Store a selection and redirect to the workflow that uses it."""
    selection = create(request, kind, file_ids, return_url, **options)
    route = {
        "metadata": "apply_filename_metadata_to_mediafiles",
        "observations": "beta_stability_export" if beta_stability else "download_observations",
        "sequences": "download_sequences",
    }[kind]
    return redirect(f"{reverse('caidapp:' + route)}?selection={selection.pk}")


def resolve(request, kind, *, lock=False):
    """Return the member's unexpired selection named in the request, if any."""
    try:
        key = uuid.UUID(request.GET.get("selection", ""))
    except ValueError:
        return None
    member = request.user.caiduser
    selections = models.WorkflowSelection.objects.filter(
        pk=key,
        owner=member,
        workgroup_id=member.workgroup_id,
        kind=kind,
        expires_at__gt=timezone.now(),
    )
    if lock:
        selections = selections.select_for_update()
    return selections.first()


def export(kind, *, configuration=False):
    """Reject missing or changed targets instead of serving a partial or unrelated download."""

    def decorate(view):
        @wraps(view)
        def checked(request):
            selection = resolve(request, kind)
            if selection and accessible(request.user.caiduser, selection.payload, kind):
                request.workflow = selection
                return view(request)
            message = "This selection expired or changed. Select the records again to export them."
            if configuration or request.headers.get("Sec-Fetch-Mode") == "navigate":
                messages.warning(request, message)
                return redirect("caidapp:library" if kind == "observations" else "caidapp:" + kind)
            return JsonResponse({"message": message}, status=400)

        return checked

    return decorate


def visible_files(member, kind):
    """Return the media files the member may use in this kind of workflow."""
    if kind == "sequences":
        visible = models.MediaFile.objects.for_user(member)
    else:
        visible = models.MediaFile.objects.filter(
            Q(tag__tagsharerole__user=member) | Q(**models.user_has_access_filter_params(member, "parent__owner"))
        ).distinct()
    return visible


def accessible(member, payload, kind):
    """Return whether the selection is still visible to the member and unchanged."""
    files = payload["files"]
    if visible_files(member, kind).filter(pk__in=files).count() != len(files):
        return False
    return membership(files, payload.get("observations")) == payload["membership"]


def membership(files, ids):
    """Fingerprint which observations belong to the selected media files."""
    observations = models.AnimalObservation.objects.filter(mediafile_id__in=files)
    if ids is not None:
        observations = observations.filter(pk__in=ids)
    digest = hashlib.sha256()
    rows = observations.order_by("pk").values_list("pk", "mediafile_id", "is_no_detection_placeholder")
    for row in rows.iterator():
        digest.update(repr(row).encode())
    return digest.hexdigest()


def metadata_digest(files):
    """Include every selected file, even those beyond the sample shown on screen."""
    digest = hashlib.sha256()
    rows = files.order_by("pk", "observations__pk").values_list(
        "pk",
        "parent_id",
        "original_filename",
        "mediafile",
        "updated_by_id",
        "updated_at",
        "locality_id",
        "captured_at",
        "observations__pk",
        "observations__updated_at",
        "observations__is_no_detection_placeholder",
        "observations__taxon_id",
        "observations__identity_id",
        "observations__identity__name",
        "observations__identity__code",
        "observations__identity__juv_code",
    )
    for row in rows.iterator():
        digest.update(repr(row).encode())
    return digest.hexdigest()
