"""Review one destructive operation against a fresh snapshot on each request."""

from django.contrib import messages
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods

from . import bulk_review, models
from .views_tools import catalog_return_url


def reviewed_action(view):
    """Wrap a view that shows a review on GET and applies it atomically on POST."""
    return require_http_methods(["GET", "POST"])(transaction.atomic(view))


def writable(request, queryset, permission="other"):
    """Require the edit permission and lock the rows when the request applies changes."""
    if not request.user.caiduser.can_edit(permission):
        raise PermissionDenied
    if request.method == "POST":
        return queryset.select_for_update(of=("self",))
    return queryset


def rows(request, queryset, *fields, permission="other"):
    """Return the affected rows in a stable order for display and change detection."""
    return list(writable(request, queryset, permission).order_by("pk").values_list("pk", *fields))


def review(request, target, action, cancel, records, effects, **context):
    """Show the review page, or accept a confirmation that still matches the records."""
    scope = bulk_review.review_scope(request, action, records, effects)
    if request.method == "POST":
        if not bulk_review.confirmed(request, scope):
            return bulk_review.stale_review(request)
        return None
    return render(
        request,
        "caidapp/destructive_review.html",
        {
            "target": target,
            "action": action,
            "effects": effects,
            "cancel": catalog_return_url(request) or cancel,
            "delete_review": bulk_review.SIGNER.sign(scope),
            "private": request.session.get("private_mode"),
            **context,
        },
    )


def delete_media(request, target, *, upload):
    """Review and delete an upload or one media file together with its observations."""
    archive_id = target.pk if upload else target.parent_id
    archive = target if upload else target.parent
    if archive.taxon_status == "TAIP":
        messages.error(request, "Wait for processing to finish before deleting this upload or its media files.")
        return redirect("caidapp:uploads")
    files = models.MediaFile.objects.filter(parent=target) if upload else models.MediaFile.objects.filter(pk=target.pk)
    media = rows(request, files, "original_filename")
    observations = rows(
        request,
        models.AnimalObservation.objects.filter(mediafile__in=files),
        "mediafile_id",
        "identity_id",
        "taxon_id",
        "is_no_detection_placeholder",
    )
    placeholders = sum(row[-1] for row in observations)
    sequences = rows(request, models.Sequence.objects.filter(uploaded_archive=target)) if upload else []
    memberships = rows(
        request, models.Album.mediafiles.through.objects.filter(mediafile__in=files), "album_id", "mediafile_id"
    )
    covers = rows(request, models.Album.objects.filter(cover__in=files), "cover_id")
    effects = [("Media files", len(media)), ("Observations", len(observations) - placeholders)]
    if placeholders:
        effects.append(("No-detection placeholders", placeholders))
    if upload:
        effects.append(("Sequences", len(sequences)))
    if memberships or covers:
        effects.extend([("Album entries", len(memberships)), ("Album covers", len(covers))])
    kind = "upload" if upload else "media file"
    cancel = reverse("caidapp:uploads") if upload else reverse("caidapp:media_file_update", args=[target.pk])
    response = review(
        request,
        target,
        "Delete " + kind,
        cancel,
        (archive_id, archive.name, media, observations, sequences, memberships, covers),
        effects,
        name=target.name if upload else target.original_filename,
        files=media if upload else [],
        observation_ids=[] if upload else [row[0] for row in observations if not row[-1]],
        detail=(
            "All media files in this upload and their observations will be deleted. Albums and identities remain."
            if upload
            else (
                "All observations in this media file will be deleted. "
                "The upload, other media files, albums and identities remain."
            )
        ),
    )
    if response is not None:
        return response
    if upload:
        target.delete()
    else:
        from .services.media_deletion import delete_user_mediafiles

        delete_user_mediafiles(files)
    messages.success(request, f"Deleted {kind} and its associated records.")
