"""Review bulk changes against the current writable selection before committing."""

import hashlib
import re

from dateutil.relativedelta import relativedelta
from django.contrib import messages
from django.core import signing
from django.db import transaction
from django.db.models import Max, Min
from django.shortcuts import redirect, render
from django.utils import timezone

from .forms import ChangeMediaFilesTimeForm
from .models import AnimalObservation, MediaFile, UploadedArchive
from .services.media_deletion import delete_user_mediafiles, lock_media_uploads
from .services.sequences import schedule_upload_sequences

SIGNER = signing.TimestampSigner(salt="caidapp.bulk-review")
SELECTION_FIELDS = {
    "selected_observation_ids",
    "selected_mediafile_ids",
    "selected_sequence_ids",
    "deselected_mediafile_ids",
    "select_all_filtered",
    "select_all",
}


def review_scope(request, kind, records, observations):
    """Bind the review to the user, workspace, filter, exact targets and affected observations."""
    member = request.user.caiduser
    scope = (member.pk, member.workgroup_id, request.get_full_path(), kind, records, observations)
    return hashlib.sha256(repr(scope).encode()).hexdigest()


def confirmed(request, scope, field="delete_review"):
    """Return whether the posted review token is fresh and matches the reviewed scope."""
    try:
        return SIGNER.unsign(request.POST.get(field, ""), max_age=600) == scope
    except signing.BadSignature:
        return False


def stale_review(request):
    """Warn that the review no longer matches and show it again without changes."""
    messages.warning(request, "The review expired or the selection changed. Nothing was changed. Review it again.")
    return redirect(request.get_full_path())


def selection_fields(post):
    """Forward selection controls only, including the legacy media formset."""
    for name in post:
        if name in SELECTION_FIELDS or re.fullmatch(r"form-(TOTAL_FORMS|INITIAL_FORMS|\d+-(id|selected))", name):
            for value in post.getlist(name):
                yield name, value


@transaction.atomic
def review_or_delete(request, file_ids, observation_ids=None):
    """Resolve permissions on both requests and lock the reviewed rows for the final check."""
    delete_files = observation_ids is None
    final = "delete_review" in request.POST
    files = MediaFile.objects.for_user(request.user.caiduser).filter(pk__in=file_ids).order_by("pk")
    if final:
        if delete_files:
            lock_media_uploads(files)
        files = files.select_for_update(of=("self",))
    records = list(files.values_list("pk", "parent_id", "original_filename"))
    ids = [row[0] for row in records]
    observations = AnimalObservation.objects.filter(mediafile_id__in=ids).order_by("pk")
    if not delete_files:
        observations = observations.filter(pk__in=observation_ids)
    if final:
        observations = observations.select_for_update()
    rows = list(observations.values_list("pk", "mediafile_id", "is_no_detection_placeholder"))
    targets = [pk for pk, _, placeholder in rows if not placeholder]
    filtered = any(request.POST.get(key) == "on" for key in ("select_all_filtered", "select_all"))
    action = "btnDeleteMediafiles" if delete_files else "btnDeleteObservations"
    scope = review_scope(request, (action, filtered), records, rows)
    if final and not confirmed(request, scope):
        return stale_review(request)
    if not ids or (not delete_files and not targets):
        messages.warning(
            request,
            (
                "Select editable media files."
                if delete_files
                else "No observations to delete. No-detection placeholders are kept."
            ),
        )
        return redirect(request.get_full_path())

    if not final:
        affected = set(ids) if delete_files else {file_id for _, file_id, empty in rows if not empty}
        return render(
            request,
            "caidapp/bulk_delete_review.html",
            {
                "delete_review": SIGNER.sign(scope),
                "action": action,
                "selection_fields": list(selection_fields(request.POST)),
                "filtered": filtered,
                "delete_files": delete_files,
                "file_count": len(affected),
                "observation_count": len(targets),
                "placeholder_count": len(rows) - len(targets),
                "examples": [(pk, name) for pk, _, name in records if pk in affected][:5],
            },
        )

    if delete_files:
        count = delete_user_mediafiles(MediaFile.objects.filter(pk__in=ids))
        messages.success(request, f"Deleted {count} media file{'s' if count != 1 else ''}.")
    else:
        AnimalObservation.objects.filter(pk__in=targets).delete()
        affected = {fid for _, fid, empty in rows if not empty}
        remaining = set(
            AnimalObservation.objects.filter(mediafile_id__in=affected).values_list("mediafile_id", flat=True)
        )
        now = timezone.now()
        for file_id in affected - remaining:
            AnimalObservation.objects.create(
                mediafile_id=file_id, is_no_detection_placeholder=True, updated_by=request.user.caiduser, updated_at=now
            )
        MediaFile.objects.filter(pk__in=affected).update(updated_by=request.user.caiduser, updated_at=now)
        messages.success(
            request, f"Deleted {len(targets)} observation{'s' if len(targets) != 1 else ''}. Media files were kept."
        )
    return redirect(request.get_full_path())


@transaction.atomic
def change_time(request, file_ids):
    """Apply an offset once, only to the reviewed files at their reviewed timestamps."""
    files = MediaFile.objects.for_user(request.user.caiduser).filter(pk__in=file_ids).order_by("pk")
    final = "time_review" in request.POST
    if final:
        lock_media_uploads(files)
        files = files.select_for_update(of=("self",))
    records = list(files.values_list("pk", "captured_at"))
    scope = review_scope(request, "capture-time", records, [])
    if final and not confirmed(request, scope, "time_review"):
        return stale_review(request)
    dated = [(pk, date) for pk, date in records if date is not None]
    if not dated:
        messages.warning(request, "Select editable media files with a capture time.")
        return redirect(request.get_full_path())
    form = ChangeMediaFilesTimeForm(request.POST if final else None)
    if final and form.is_valid():
        values = form.cleaned_data
        try:
            offset = relativedelta(
                years=values["change_by_years"] or 0,
                days=values["change_by_days"] or 0,
                hours=values["change_by_hours"] or 0,
            )
            updates = [MediaFile(pk=pk, captured_at=date + offset) for pk, date in dated]
        except (OverflowError, ValueError):
            form.add_error(None, "This adjustment puts a capture time outside the supported date range.")
        else:
            MediaFile.objects.bulk_update(updates, ["captured_at"])
            parents = MediaFile.objects.filter(pk__in=[pk for pk, _ in dated]).values("parent_id")
            archives = UploadedArchive.objects.filter(pk__in=parents).order_by("pk").select_for_update()
            for archive in archives:
                bounds = archive.mediafile_set.aggregate(
                    earliest_captured_at=Min("captured_at"), latest_captured_at=Max("captured_at")
                )
                UploadedArchive.objects.filter(pk=archive.pk).update(**bounds)
                schedule_upload_sequences(archive.pk)
            messages.success(
                request, f"Updated capture times for {len(updates)} media file{'s' if len(updates) != 1 else ''}."
            )
            return redirect(request.get_full_path())
    return render(
        request,
        "caidapp/bulk_time_review.html",
        {
            "form": form,
            "time_review": SIGNER.sign(scope),
            "selection_fields": list(selection_fields(request.POST)),
            "count": len(dated),
            "skipped": len(records) - len(dated),
            "filtered": any(request.POST.get(key) == "on" for key in ("select_all_filtered", "select_all")),
        },
    )
