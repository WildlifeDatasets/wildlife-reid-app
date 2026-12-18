import logging
import os
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZipFile

import django
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.contrib.auth.mixins import LoginRequiredMixin
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Case, F, FloatField, Q, When
from django.db.models.query import QuerySet
from django.forms import inlineformset_factory
from django.http import FileResponse, Http404, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, resolve_url
from django.urls import Resolver404, get_script_prefix, resolve, reverse, reverse_lazy
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.generic import DeleteView, DetailView
from django.views.decorators.http import require_safe
from extra_views import InlineFormSetFactory, UpdateWithInlinesView

from . import forms, model_extra, models
from .forms import MediaFileForm
from .models import Album, AnimalObservation, MediaFile
from .views import _identification_bbox, _review_items, sequences

logger = logging.getLogger(__name__)


class _ZipMemberDownload:
    """Provide a forward-only stream so FileResponse does not decompress twice."""

    def __init__(self, stream):
        self.stream = stream

    def read(self, size):
        return self.stream.read(size)

    def close(self):
        self.stream.close()


@login_required
@require_safe
def download_original_media(request, mediafile_id):
    """Download a registered original from disk or its exact source ZIP entry."""
    from .services.original_media import _private_original_path, _storage_path, archive_entries, original_relative_path

    media = get_object_or_404(
        MediaFile.objects.for_user(request.user.caiduser).select_related("parent"), pk=mediafile_id
    )
    try:
        member = original_relative_path(media)
        filename = PurePosixPath(member).name
        if media.original_file:
            path = _private_original_path(media.original_file)
        elif media.mediafile and (
            (media.metadata_json or {}).get("original_file_is_mediafile") is True or media.added_directory is not None
        ):
            path = _storage_path(media.mediafile.name)
        else:
            path = None
        if path is not None and path.is_file():
            return FileResponse(path.open("rb"), as_attachment=True, filename=filename)
        if media.added_directory is None and media.parent and media.parent.archivefile:
            with ZipFile(_storage_path(media.parent.archivefile.name)) as archive:
                matches = archive_entries(archive).get(member, [])
                if len(matches) == 1:
                    info = matches[0]
                    stream = _ZipMemberDownload(archive.open(info))
                    return FileResponse(
                        stream,
                        as_attachment=True,
                        filename=filename,
                        headers={
                            "Content-Length": str(info.file_size),
                        },
                    )
    except (OSError, BadZipFile, ValidationError, RuntimeError, ValueError):
        logger.warning("Original media unavailable for media ID %s", media.pk, exc_info=True)
    raise Http404("Original media file is unavailable.")


@login_required
def stream_video(request, mediafile_id):
    """Stream video file."""
    mediafile = get_object_or_404(MediaFile, id=mediafile_id)
    if mediafile.media_type != "video":
        raise Http404("Not a video file")

    if (mediafile.preview is not None) and os.path.exists(mediafile.preview.path):
        video_path = mediafile.preview.path
    else:
        video_path = mediafile.mediafile.path
        logger.warning(f"Preview does not exist for mediafile {mediafile.id=}")
    if not os.path.exists(video_path):
        raise Http404()

    def file_iterator(file_name, chunk_size=8192):
        with open(file_name, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    # response = StreamingHttpResponse(file_iterator(video_path), content_type='/video/mp4')
    response = StreamingHttpResponse(file_iterator(video_path), content_type="video/x-m4v")
    response["Content-Length"] = os.path.getsize(video_path)
    response["Accept-Ranges"] = "bytes"

    return response


def _set_taxon_for_sequence(mediafile: MediaFile, taxon, caiduser, commit=True):
    """Set given taxon for all AnimalObservation in the same sequence as mediafile.

    Uses bulk update for performance. Returns number of observations updated.
    """
    logger.debug(f"{taxon=}")
    now = timezone.now()
    # If mediafile has sequence, get all mediafiles in it; otherwise only this mediafile
    if mediafile.sequence is not None:
        obs_qs = AnimalObservation.objects.filter(mediafile__sequence=mediafile.sequence)
    else:
        obs_qs = AnimalObservation.objects.filter(mediafile=mediafile)

    logger.debug(f"{len(obs_qs)=}")

    # Restrict to observations user can access? We assume view permission checked earlier.
    if taxon is not None:
        taxon_id = taxon.id
    else:
        taxon_id = None

    with transaction.atomic():
        # These fields leave existing feature inputs intact. If a bulk edit changes a bbox,
        # orientation, or source, invalidate the affected embeddings and schedule a refresh.
        update_values = {"taxon_id": taxon_id, "updated_by": caiduser, "updated_at": now}
        update_values["taxon_confidence"] = (
            Case(When(taxon_id=taxon_id, then=F("taxon_confidence")), default=None, output_field=FloatField())
            if taxon_id is not None
            else None
        )
        if taxon_id is not None:
            update_values["is_no_detection_placeholder"] = False
        updated_count = obs_qs.update(**update_values)
        if taxon_id is not None:
            # This bulk update can turn placeholders into real observations and bypasses save signals.
            from .observation_embeddings import schedule_embeddings

            workgroup_id = mediafile.parent.owner.workgroup_id
            transaction.on_commit(lambda: schedule_embeddings(workgroup_id), robust=True)

    return updated_count


def _replace_observations_with_nothing(mediafile: MediaFile, caiduser):
    """Replace all observations for a mediafile with a single Nothing observation."""
    now = timezone.now()
    nothing_taxon = models.get_taxon("Nothing")

    with transaction.atomic():
        observations = AnimalObservation.objects.select_for_update().filter(mediafile=mediafile).order_by("id")
        observation = observations.first()
        original_count = observations.count()
        if observation is None:
            observation = AnimalObservation.objects.create(
                mediafile=mediafile,
                is_no_detection_placeholder=True,
            )
        observations.exclude(pk=observation.pk).delete()

        observation.taxon = nothing_taxon
        observation.taxon_verified = True
        observation.taxon_verified_at = now
        observation.predicted_taxon = None
        observation.predicted_taxon_confidence = None
        observation.identity = None
        observation.identity_is_representative = False
        observation.bbox_x_center = None
        observation.bbox_y_center = None
        observation.bbox_width = None
        observation.bbox_height = None
        observation.orientation = "N"
        observation.updated_by = caiduser
        observation.updated_at = now
        observation.metadata_json = None
        observation.is_no_detection_placeholder = False
        observation.save()

    return original_count


class ObservationInline(InlineFormSetFactory):
    model = AnimalObservation
    form_class = forms.AnimalObservationForm
    # fields = forms.AnimalObservationForm.Meta.fields
    fields = [
        "taxon",
        "identity",
        "identity_is_representative",
        "orientation",
        "taxon_verified",
        "bbox_x_center",
        "bbox_y_center",
        "bbox_width",
        "bbox_height",
        # "orientation"
    ]
    can_delete = True
    extra = 0
    fk_name = "mediafile"
    # widgets = {
    #     "bbox_x_center": HiddenInput(),
    #     "bbox_y_center": HiddenInput(),
    #     "bbox_width": HiddenInput(),
    #     "bbox_height": HiddenInput(),
    # }

    def get_factory_kwargs(self):
        """Pass extra kwargs to factory."""
        kwargs = super().get_factory_kwargs()
        kwargs["extra"] = self.extra
        kwargs["can_delete"] = self.can_delete

        return kwargs


class BboxDerivativeInvalidationMixin:
    @transaction.atomic
    def forms_valid(self, form, inlines):
        """Invalidate identification derivatives when saved inputs change."""
        from .bbox_services import BBOX_FIELDS, _invalidate_reid

        mediafile = MediaFile.objects.select_for_update().get(pk=self.object.pk)
        old = list(mediafile.observations.select_for_update().order_by("pk"))
        fields = (*BBOX_FIELDS, "orientation", "is_no_detection_placeholder")
        before = {o.pk: tuple(getattr(o, field) for field in fields) for o in old}
        source = (mediafile.image_file.name, mediafile.mediafile.name, mediafile.media_type)
        response = super().forms_valid(form, inlines)
        after = {pk: tuple(values) for pk, *values in mediafile.observations.values_list("pk", *fields)}
        mediafile.refresh_from_db()
        source_changed = source != (mediafile.image_file.name, mediafile.mediafile.name, mediafile.media_type)
        changed = {pk for pk in before.keys() | after.keys() if before.get(pk) != after.get(pk)}
        if changed or source_changed:
            targets = None if source_changed else changed
            affected = old if targets is None else [observation for observation in old if observation.pk in targets]
            _invalidate_reid(mediafile, affected, observation_ids=targets)
            mediafile.save(update_fields=["used_for_init_identification", "metadata_json"])
        return response


class MediaFileUpdateView(LoginRequiredMixin, BboxDerivativeInvalidationMixin, UpdateWithInlinesView):
    model = MediaFile
    form_class = MediaFileForm
    inlines = [ObservationInline]
    template_name = "caidapp/media_file_update.html"
    context_object_name = "mediafile"

    def get_queryset(self):
        """Restrict to mediafiles that user can access."""
        # user or his workgroup can access to mediafiles
        return MediaFile.objects.for_user(self.request.user.caiduser)

    def _get_next_url(self):
        """Get next URL from GET or POST parameters, or fallback to referer or media files list."""
        next_url = (
            self.request.POST.get("next") or self.request.GET.get("next") or self.request.META.get("HTTP_REFERER")
        )

        if next_url and url_has_allowed_host_and_scheme(
            next_url,
            allowed_hosts={self.request.get_host()},
            require_https=self.request.is_secure(),
        ):
            return next_url

        return resolve_url("caidapp:media_files")

    def _get_next_url_for_form(self):
        """Return a safe URL to store in the form, preserving the original source page."""
        next_url = (
            self.request.POST.get("next") or self.request.GET.get("next") or self.request.META.get("HTTP_REFERER")
        )
        if next_url and url_has_allowed_host_and_scheme(
            next_url,
            allowed_hosts={self.request.get_host()},
            require_https=self.request.is_secure(),
        ):
            return next_url
        return ""

    def get_success_url(self):
        """After successful update, return to previous page."""
        if self.request.POST.get("mark_empty_image"):
            return reverse("caidapp:media_file_update", args=[self.object.id])
        return self._get_next_url()

    def forms_valid(self, form, inlines):
        """Fall back to the review queue if saving made the return item unavailable."""
        response = super().forms_valid(form, inlines)
        # The bbox mixin invalidates saved suggestions after the redirect is constructed.
        path = unquote(urlsplit(response.url).path)
        script_prefix = get_script_prefix().rstrip("/")
        if not path.startswith(f"{script_prefix}/"):
            return response
        try:
            match = resolve(path[len(script_prefix) :], urlconf=getattr(self.request, "urlconf", None))
        except Resolver404:
            return response
        if match.view_name == "caidapp:get_individual_identity" and "foridentification_id" in match.kwargs:
            if not _review_items(self.request).filter(pk=match.kwargs["foridentification_id"]).exists():
                return redirect("caidapp:get_individual_identity")
        return response

    def _get_taxon_from_inline_observations(self):
        """Get taxon from inline observations, prefer first non-null."""
        total_forms = int(self.request.POST.get("observations-TOTAL_FORMS", 0) or 0)
        for index in range(total_forms):
            taxon_id_str = self.request.POST.get(f"observations-{index}-taxon")
            logger.debug("observations-%s-taxon=%s", index, taxon_id_str)
            if not taxon_id_str:
                continue
            try:
                taxon_id = int(taxon_id_str)
                return models.Taxon.objects.get(id=taxon_id)
            except (ValueError, models.Taxon.DoesNotExist):
                continue
        return None

    def form_valid(self, form):
        """Set updated_by and updated_at on save."""
        form.instance.updated_by = self.request.user.caiduser
        form.instance.updated_at = django.utils.timezone.now()
        response = super().form_valid(form)
        # Albums are personal collections. A user may only change membership in
        # albums they own, never in an album merely shared with them.
        selected_album_values = self.request.POST.getlist("album_hashes")
        editable_albums = Album.objects.filter(owner=self.request.user.caiduser)
        editable_albums_by_hash = {str(album.hash): album for album in editable_albums}
        editable_albums_by_name = {album.name.casefold(): album for album in editable_albums}
        selected_albums = []
        for selected_value in selected_album_values:
            selected_value = selected_value.strip()
            if not selected_value:
                continue
            album = editable_albums_by_hash.get(selected_value)
            if album is None:
                album = editable_albums_by_name.get(selected_value.casefold())
            if album is None and len(selected_value) <= Album._meta.get_field("name").max_length:
                album = Album.objects.create(name=selected_value, owner=self.request.user.caiduser)
                editable_albums_by_name[selected_value.casefold()] = album
            if album is not None and album not in selected_albums:
                selected_albums.append(album)
        current_editable_albums = self.object.album_set.filter(owner=self.request.user.caiduser)
        self.object.album_set.remove(*current_editable_albums.exclude(pk__in=[album.pk for album in selected_albums]))
        self.object.album_set.add(*selected_albums)
        # Save all valid inline formsets
        # inlines = self.get_inlines()

        # If the user clicked "save and set taxon for sequence", set the taxon on all observations
        if self.request.POST.get("save_set_taxon_sequence"):
            logger.debug("User clicked save and set taxon for sequence")
            try:

                # first observation that has taxon set
                # obs = obs_qs.filter(taxon__isnull=False).first()
                # vezmi první observation s vyplněným taxonem

                taxon = self._get_taxon_from_inline_observations()
                # observations jsou v inlines
                # získej taxon z první observace

                logger.debug(f"{taxon=}")
                updated = _set_taxon_for_sequence(form.instance, taxon, self.request.user.caiduser)
                if taxon is not None:
                    messages.success(
                        self.request, f"Updated taxon on {updated} observations in sequence (using observation taxon)."
                    )
                else:
                    messages.success(self.request, f"Cleared taxon on {updated} observations in sequence.")
            except Exception as e:
                logger.exception(f"Failed to set taxon for sequence, {e}")
                messages.error(self.request, "Failed to set taxon for sequence.")

        if self.request.POST.get("mark_empty_image"):
            try:
                deleted_count = _replace_observations_with_nothing(self.object, self.request.user.caiduser)
                if deleted_count:
                    messages.warning(
                        self.request,
                        f"Replaced {deleted_count} existing observations with a single empty-image observation.",
                    )
                else:
                    messages.success(self.request, "Marked this media file as an empty image.")
            except Exception:
                logger.exception("Failed to mark mediafile as empty image")
                messages.error(self.request, "Failed to mark this media file as an empty image.")

        return response

    def get_context_data(self, **kwargs):
        """Add next URL to context."""
        context = super().get_context_data(**kwargs)
        context["next"] = self._get_next_url_for_form()
        context["effective_location"] = self.object.effective_location
        context["effective_location_source"] = self.object.effective_location_source
        context["editable_albums"] = Album.objects.filter(owner=self.request.user.caiduser).order_by("name")
        context["mediafile_album_hashes"] = set(
            self.object.album_set.filter(owner=self.request.user.caiduser).values_list("hash", flat=True)
        )
        return context


class ObservationDeleteView(LoginRequiredMixin, DeleteView):
    model = AnimalObservation
    template_name = "caidapp/generic_form.html"
    context_object_name = "observation"

    def get_success_url(self):
        """After deletion, return to media file edit."""
        # po smazání se vrátíš na editaci mediafile
        mediafile = self.object.mediafile
        return reverse("caidapp:media_file_update", args=[mediafile.id])


def _manual_identification_next_url(mediafiles, current_mediafile=None):
    """Walk forward through the queue in upload and media-file order."""
    if current_mediafile is not None:
        uploaded_at = current_mediafile.parent.uploaded_at
        mediafiles = mediafiles.filter(
            Q(parent__uploaded_at__gt=uploaded_at) | Q(parent__uploaded_at=uploaded_at, pk__gt=current_mediafile.pk)
        )
    next_id = mediafiles.values_list("pk", flat=True).first()
    if next_id is None:
        return None
    return reverse("caidapp:manual_identification_mediafile", args=[next_id])


ManualIdentityAssignmentFormSet = inlineformset_factory(
    MediaFile,
    AnimalObservation,
    form=forms.ManualIdentityAssignmentForm,
    extra=0,
    can_delete=False,
    edit_only=True,
)


class MediaFileManualIdentificationView(LoginRequiredMixin, DetailView):
    """Assign identities while walking through identification media files."""

    template_name = "caidapp/manual_identification.html"
    context_object_name = "mediafile"

    def get_queryset(self):
        """Return accessible media files that still need an identity assigned."""
        return models.get_mediafiles_with_missing_identity(self.request.user.caiduser)

    def get_assignment_formset(self, data=None, *, lock=False):
        """Bind one identity form to each existing observation on this media file."""
        member = self.request.user.caiduser
        observations = self.object.observations.order_by("pk")
        eligible_ids = set(
            models.filter_observations_for_identification(
                observations, workgroup=member.workgroup, require_identity=False
            ).values_list("pk", flat=True)
        )
        identities = models.IndividualIdentity.objects.filter(owner_workgroup=member.workgroup).order_by("name", "pk")

        # Keep accepting submissions from media editors opened before this page changed.
        prefix = "observations" if data is not None and "observations-TOTAL_FORMS" in data else "assignments"
        formset = ManualIdentityAssignmentFormSet(
            data,
            instance=self.object,
            prefix=prefix,
            queryset=observations.select_for_update() if lock else observations.select_related("taxon", "identity"),
            form_kwargs={
                "identities": identities,
                "eligible_ids": eligible_ids,
                "can_edit": member.can_edit("identity"),
            },
        )
        return formset, eligible_ids

    @transaction.atomic
    def post(self, request, *args, **kwargs):
        """Save identity edits and keep the current file when an eligible sibling is still unassigned."""
        self.object = self.get_object(self.get_queryset().select_for_update(of=("self",)))
        formset, eligible_ids = self.get_assignment_formset(request.POST, lock=True)
        if not formset.is_valid():
            return self.render_to_response(self.get_context_data(assignment_formset=formset))

        member = request.user.caiduser
        now = timezone.now()
        assigned = 0
        for observation in formset.save(commit=False):
            observation.updated_by = member
            observation.updated_at = now
            observation.save(update_fields=["identity", "identity_is_representative", "updated_by", "updated_at"])
            if observation.identity_id:
                assigned += 1

        if 0 < assigned < len(eligible_ids):
            return redirect("caidapp:manual_identification_mediafile", pk=self.object.pk)
        mediafiles = self.get_queryset()
        next_url = _manual_identification_next_url(mediafiles, self.object)
        if next_url is not None:
            return redirect(next_url)
        if mediafiles.exists():
            messages.info(request, "Some observations still need an identity. Start manual identification to resume.")
        else:
            messages.success(request, "Manual identification is complete.")
        return redirect("caidapp:dash_identities")

    def get_context_data(self, **kwargs):
        """Show the media file, numbered observations and remaining navigation."""
        context = super().get_context_data(**kwargs)
        formset = kwargs.get("assignment_formset")
        if formset is None:
            formset, _ = self.get_assignment_formset()
        rows = [
            {"form": form, "bbox": _identification_bbox(form.instance, self.object)} for form in formset.initial_forms
        ]
        context.update(
            assignment_formset=formset,
            observation_rows=rows,
            pending_observation_count=sum(row["form"].needs_assignment for row in rows),
            can_assign=self.request.user.caiduser.can_edit("identity"),
            skip_url=_manual_identification_next_url(self.get_queryset(), self.object),
        )
        return context


@login_required
def start_manual_identification(request):
    """Open the first accessible media file with an eligible unidentified observation."""
    next_url = _manual_identification_next_url(models.get_mediafiles_with_missing_identity(request.user.caiduser))
    if next_url is None:
        messages.info(request, "No observations are awaiting manual identification.")
        return redirect("caidapp:dash_identities")
    return redirect(next_url)


# @login_required
# def missing_taxon_annotation(
#     request,
#     uploaded_archive_id: Optional[int] = None,
#     # prev_mediafile_id: Optional[int] = None
# ):
#     """List of uploads."""
#     # get uploadeda archive or None
#     if uploaded_archive_id is not None:
#         uploadedarchive = get_object_or_404(
#             models.UploadedArchive,
#             id=uploaded_archive_id,
#             # **get_content_owner_filter_params(request.user.caiduser, "owner"),
#         )
#     else:
#         uploadedarchive = None
#
#     # pick random non-classified media file
#     mediafiles = models.get_mediafiles_with_missing_taxon(request.user.caiduser, uploadedarchive=uploadedarchive)
#     mediafile = mediafiles.order_by("-parent__uploaded_at", "-captured_at").first()
#     # missing_count = mediafiles.count()
#     # last_ten_mediafiles = mediafiles.order_by("-parent__uploaded_at", "-captured_at")
#     # #
#     # # Select a random media file from the last 10
#     # if len(list(last_ten_mediafiles)) > 0:
#     #     mediafile = last_ten_mediafiles.first()
#     # else:
#     #     mediafile = None  # Handle the case when there are no media files
#     #
#     if uploadedarchive is not None:
#         # kwargs = {"uploaded_archive_id": uploadedarchive.id}
#         # # if mediafile:
#         # #     kwargs["prev_mediafile_id"] = mediafile.id
#         # next_url = reverse_lazy( "caidapp:missing_taxon_annotation", kwargs=kwargs )
#         # if missing_count > 1:
#         #     skip_url = reverse_lazy( "caidapp:missing_taxon_annotation", kwargs=kwargs )
#         # else:
#         #     skip_url = None
#         cancel_url = reverse_lazy(
#             "caidapp:uploadedarchive_mediafiles", kwargs={"uploadedarchive_id": uploadedarchive.id}
#         )
#     else:
#         # kwargs = {"prev_mediafile_id": prev_mediafile_id}
#         # next_url = reverse_lazy( "caidapp:missing_taxon_annotation", kwargs={})
#         # skip_url = next_url
#         cancel_url = reverse_lazy("caidapp:taxon_processing")
#     #
#     #     # Everything done
#     if mediafile is None:
#         if uploadedarchive is not None:
#             message = f"All taxa known for {uploadedarchive.name}"
#         else:
#             message = "All taxa known"
#         return message_view(request, message, link=cancel_url, headline="No missing taxa")
#
#     logger.debug(f'Redirecting to mediafile {mediafile.id} for taxon annotation')
#     logger.debug(f'{uploaded_archive_id=}')
#     if uploaded_archive_id:
#         return redirect(
#             "caidapp:missing_taxon_annotation_for_mediafile",
#             mediafile_id=mediafile.id,
#             uploaded_archive_id=uploaded_archive_id,
#         )
#     else:
#         return redirect("caidapp:missing_taxon_annotation_for_mediafile", mediafile_id=mediafile.id)


def get_next_in_queryset(queryset, instance):
    """Get next instance in queryset after given instance."""
    ids = list(queryset.values_list("id", flat=True))
    logger.debug(f"Getting next in queryset for instance {instance.id}")
    logger.debug(f"IDs in queryset: {ids}")
    try:
        idx = ids.index(instance.id)
    except ValueError:
        return None
    if idx + 1 < len(ids):
        return queryset.model.objects.get(id=ids[idx + 1])
    return None


def _mta_get_next_url(
    request,
    current_mediafile: Optional[models.MediaFile],
    uploadedarchive: Optional[models.UploadedArchive],
) -> Optional[str]:
    """Get next URL for missing taxon annotation."""
    caiduser = request.user.caiduser
    next_mediafile = get_next_missing_taxon_mediafile(
        caiduser,
        uploadedarchive=uploadedarchive,
        current=current_mediafile,
    )

    if current_mediafile and (next_mediafile is None):
        return None
    if next_mediafile:
        url_name = "caidapp:missing_taxon_annotation_for_mediafile"
        kwargs = {"pk": next_mediafile.id}
    else:
        url_name = "caidapp:missing_taxon_annotation"
        kwargs = {}

    if uploadedarchive:
        url = reverse_lazy(url_name, kwargs=kwargs) + f"?uploadedarchive_id={uploadedarchive.id}"
    else:
        url = reverse_lazy(url_name, kwargs=kwargs)

    return url


# class FinishMissingTaxonAnnotationView(LoginRequiredMixin, django.views.TemplateView):
#     """View to finish missing taxon annotation process."""
#     template_name = "caidapp/message.html"
#
#     def get_context_data(self, **kwargs):
#         context = super().get_context_data(**kwargs)
#
#         uploadedarchive_id = self.request.GET.get("uploadedarchive_id")
#         uploadedarchive = None
#
#         if uploadedarchive_id:
#             uploadedarchive = get_object_or_404(
#                 models.UploadedArchive, id=uploadedarchive_id
#             )
#
#         if uploadedarchive:
#             context.update({
#                 "headline": "All taxa known",
#                 "message": f"No missing taxa for {uploadedarchive.name}",
#                 "link": reverse("caidapp:uploads"),
#                 "button_label": "Ok",
#             })
#         else:
#             context.update({
#                 "headline": "All taxa known",
#                 "message": "No missing taxa",
#                 "link": reverse("caidapp:taxon_processing"),
#                 "button_label": "Ok",
#             })
#
#         return context
#
#
# class FinishMissingTaxonAnnotationView(LoginRequiredMixin, django.views.View):
#     template_name = "caidapp/finish_taxon_annotation.html"
#
#
#     def get(self, request, *args, **kwargs):
#         # uploadedarchive_id from GET
#         uploadedarchive_id = request.GET.get("uploadedarchive_id")
#
#         if uploadedarchive_id:
#             uploadedarchive = get_object_or_404(models.UploadedArchive, id=uploadedarchive_id)
#         else:
#             uploadedarchive = None
#
#         if uploadedarchive:
#             return message_view(
#                 request,
#                 f"No missing taxa for {uploadedarchive.name}",
#                 link=reverse_lazy("caidapp:uploads"),
#                 headline="All taxa known",
#             )
#         else:
#             return message_view(
#                 request,
#                 "No missing taxa",
#                 link=reverse_lazy("caidapp:taxon_processing"),
#                 headline="All taxa known",
#             )
#


class MediaFileGetMissingTaxonView(LoginRequiredMixin, BboxDerivativeInvalidationMixin, UpdateWithInlinesView):
    model = MediaFile
    form_class = MediaFileForm
    inlines = [ObservationInline]
    template_name = "caidapp/media_file_update.html"
    context_object_name = "mediafile"

    def get_uploadedarchive(self) -> Optional[models.UploadedArchive]:
        """Get uploaded archive from GET parameters, or None."""
        ua_id = self.request.GET.get("uploadedarchive_id")
        logger.debug(f"{ua_id=}")
        if not ua_id:
            return None
        return get_object_or_404(models.UploadedArchive, id=ua_id)

    def dispatch(self, request, *args, **kwargs):
        """Check that mediafile has missing taxon and user has access before dispatching."""
        return super().dispatch(request, *args, **kwargs)

    def get_context_data(self, **kwargs):
        """Add next and cancel URLs to context."""
        context = super().get_context_data(**kwargs)
        uploadedarchive = self.get_uploadedarchive()
        context["uploadedarchive"] = uploadedarchive
        context["missing_taxon_annotation_mode"] = True

        messages.debug(self.request, f"In get_context_data of MediaFileGetMissingTaxonView {uploadedarchive=}")

        skip_url = _mta_get_next_url(
            self.request,
            current_mediafile=self.object,
            uploadedarchive=uploadedarchive,
        )

        if uploadedarchive:
            cancel_url = reverse_lazy("caidapp:uploads")
        else:
            cancel_url = reverse_lazy("caidapp:taxon_processing")
        logger.debug(f"{cancel_url=}")
        logger.debug(f"{skip_url=}")

        context["button"] = "Save and continue"
        context["skip_url"] = skip_url
        context["cancel_url"] = (cancel_url,)
        # uploadedarchive["next_url"] = next_url,
        return context

    def get_success_url(self):
        """After successful update, return to previous page."""
        uploadedarchive = self.get_uploadedarchive()
        if self.request.POST.get("mark_empty_image"):
            url = reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[self.object.id])
            if uploadedarchive:
                url += f"?uploadedarchive_id={uploadedarchive.id}"
            return url
        next_url = _mta_get_next_url(
            self.request,
            current_mediafile=self.object,
            uploadedarchive=uploadedarchive,
        )

        if next_url is None:
            if uploadedarchive:
                messages.info(self.request, f"All taxa known for {uploadedarchive.name}")
                next_url = reverse_lazy("caidapp:uploads")

                # return message_view(
                #     request,
                #     f"No missing taxa for {uploadedarchive.name}",
                #     link=reverse_lazy("caidapp:uploads"),
                #     headline="All taxa known",
                # )
            else:
                messages.info(self.request, "All taxa known")
                next_url = reverse_lazy("caidapp:taxon_processing")
                # return message_view(
                #     request,
                #     "No missing taxa",
                #     link=reverse_lazy("caidapp:taxon_processing"),
                #     headline="All taxa known",
                # )

        return next_url
        # return self.request.GET.get("next") or self.request.META.get("HTTP_REFERER", "/")

    def form_valid(self, form):
        """Set updated_by and updated_at on save."""
        logger.debug("In form_valid of MediaFileUpdateView")
        form.instance.updated_by = self.request.user.caiduser
        form.instance.updated_at = django.utils.timezone.now()
        response = super().form_valid(form)
        # Save all valid inline formsets
        inlines = self.get_inlines()
        logger.debug(f"{len(inlines)=}")

        # Handle "save and set taxon for sequence" here as well when using missing-taxons flow
        if self.request.POST.get("save_set_taxon_sequence"):
            try:
                taxon = None
                obs_with_taxon = form.instance.observations.filter(taxon__isnull=False).first()
                if obs_with_taxon:
                    taxon = obs_with_taxon.taxon

                updated = _set_taxon_for_sequence(form.instance, taxon, self.request.user.caiduser)
                if taxon is not None:
                    messages.success(
                        self.request, f"Updated taxon on {updated} observations in sequence (using observation taxon)."
                    )
                else:
                    messages.success(self.request, f"Cleared taxon on {updated} observations in sequence.")
            except Exception as e:
                logger.exception(f"Failed to set taxon for sequence {e}")
                messages.error(self.request, "Failed to set taxon for sequence.")

        if self.request.POST.get("mark_empty_image"):
            try:
                deleted_count = _replace_observations_with_nothing(self.object, self.request.user.caiduser)
                if deleted_count:
                    messages.warning(
                        self.request,
                        f"Replaced {deleted_count} existing observations with a single empty-image observation.",
                    )
                else:
                    messages.success(self.request, "Marked this media file as an empty image.")
            except Exception:
                logger.exception("Failed to mark mediafile as empty image")
                messages.error(self.request, "Failed to mark this media file as an empty image.")

        return response


def resolve_missing_taxon_context(request):
    """Resolve missing taxon annotation context from request parameters."""
    uploaded_archive_id = request.POST.get("uploaded_archive_id") or request.GET.get("uploaded_archive_id")

    uploadedarchive = None
    if uploaded_archive_id:
        uploadedarchive = get_object_or_404(
            models.UploadedArchive,
            id=uploaded_archive_id,
        )

    return uploadedarchive


def get_next_missing_taxon_mediafile(
    caiduser: models.CaIDUser,
    uploadedarchive: Optional[models.UploadedArchive] = None,
    current: Optional[models.MediaFile] = None,
) -> Optional[models.MediaFile]:
    """Get next media file with missing taxon for user after current mediafile."""
    qs: "QuerySet[models.MediaFile]" = models.get_mediafiles_with_missing_taxon(
        caiduser,
        uploadedarchive=uploadedarchive,
    ).order_by("-parent__uploaded_at", "-captured_at")

    if current:
        return get_next_in_queryset(qs, current)

    return qs.first()


@login_required
def start_missing_taxon_annotation(
    request,
    uploaded_archive_id: Optional[int] = None,
    # prev_mediafile_id: Optional[int] = None
):
    """Entry point for missing taxon annotation - redirect to first mediafile."""
    # get uploadeda archive or None
    if uploaded_archive_id is not None:
        uploadedarchive = get_object_or_404(
            models.UploadedArchive,
            id=uploaded_archive_id,
            # **get_content_owner_filter_params(request.user.caiduser, "owner"),
        )
    else:
        uploadedarchive = None

    #
    # mediafile = get_next_missing_taxon_mediafile(
    #     request.user.caiduser,
    #     uploadedarchive=uploadedarchive,
    # )
    #
    # if mediafile is None:
    #     return message_view(
    #         request,
    #         "All taxa known",
    #         link=reverse("caidapp:taxon_processing"),
    #     )

    # if no mediafile found, show message and go back
    url = _mta_get_next_url(
        request,
        None,
        # mediafile,
        uploadedarchive=uploadedarchive,
    )

    return redirect(url)


@login_required
def verify_taxa_view(request, uploaded_archive_id: Optional[int] = None):
    """See media files for verification."""
    return sequences(
        request,
        show_overview_button=True,
        taxon_verified=False,
        uploadedarchive_id=uploaded_archive_id,
        parent__contains_single_taxon=False,
    )
    # views.


@login_required
def taxons_on_page_are_verified(request):
    """Mark taxons on page as verified."""
    # get 'mediafiles_ids_page' from session
    mediafile_ids = request.session.get("mediafile_ids_page", [])
    mediafiles = MediaFile.objects.filter(id__in=mediafile_ids)
    for mediafile in mediafiles:
        __verify_taxon_in_observations(mediafile, request.user.caiduser, commit=True)

    # get previous url
    next_url = request.META.get("HTTP_REFERER", "/")

    return redirect(next_url)


@login_required
def set_mediafiles_order_by(request, order_by: str):
    """Set order by for media files."""
    request.session["mediafiles_order_by"] = order_by
    # go back to the same page
    return redirect(request.META.get("HTTP_REFERER", "/"))


@login_required
def set_mediafiles_records_per_page(request, records_per_page: int):
    """Set records per page for media files."""
    request.session["mediafiles_records_per_page"] = records_per_page

    return redirect(request.META.get("HTTP_REFERER", "/"))


def __verify_taxon_in_observations(mediafile: models.MediaFile, caiduser: models.CaIDUser, commit=True):
    now = timezone.now()
    mediafile.updated_at = now
    for ao in mediafile.observations.all():
        ao.taxon_verified = True
        ao.taxon_verified_at = now
        ao.updated_by = caiduser
        ao.updated_at = now
        ao.save(update_fields=["taxon_verified", "taxon_verified_at", "updated_by", "updated_at"])
    mediafile.updated_by = caiduser
    if commit:
        mediafile.save(update_fields=["updated_by", "updated_at"])


@login_required
def confirm_prediction(request, mediafile_id: int) -> JsonResponse:
    """Confirm prediction for media file with low confidence."""
    try:
        mediafile = get_object_or_404(MediaFile, id=mediafile_id)
        # zkontrolovat přístup před změnami
        if not model_extra.user_has_rw_access_to_mediafile(request.user.caiduser, mediafile, accept_none=True):
            return JsonResponse({"success": False, "message": "No read/write access to the file"})

        # nastavíme taxon mediafile i všech jeho observations na predicted_taxon
        for ao in mediafile.observations.all():
            if ao.predicted_taxon is None:
                continue
            ao.taxon = ao.predicted_taxon
            logger.debug(f"Confirming prediction for observation {ao.id} to taxon {ao.taxon}")
            ao.save(update_fields=["taxon"])
        __verify_taxon_in_observations(mediafile, request.user.caiduser)
        return JsonResponse({"success": True, "message": "Prediction confirmed."})
    except Exception:
        return JsonResponse({"success": False, "message": "Invalid request."})
