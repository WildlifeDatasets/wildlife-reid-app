import logging
import os
from copy import copy
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZipFile

import django
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.contrib.auth.mixins import LoginRequiredMixin
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.db.models import Q
from django.db.models.query import QuerySet
from django.forms import inlineformset_factory
from django.http import FileResponse, Http404, QueryDict, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, resolve_url
from django.urls import Resolver404, get_script_prefix, resolve, reverse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_safe
from django.views.generic import DetailView
from extra_views import InlineFormSetFactory, UpdateWithInlinesView

from . import forms, models, observation_review, record_review
from .forms import MediaFileForm
from .models import Tag, AnimalObservation, MediaFile
from .views import (
    _get_filtered_mediafiles_queryset,
    _get_sequence_sort,
    _identification_bbox,
    _next_verification_mediafile_id,
    _parse_int_query_param_or_404,
    _review_items,
    _scope_taxon_verification_files,
    sequences,
)
from .text_format import count_label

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
    mediafile = get_object_or_404(MediaFile.objects.for_user(request.user.caiduser), id=mediafile_id)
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


def _set_taxon_for_sequence(mediafile: MediaFile, taxon, caiduser, commit=True, *, replace_existing=False):
    """Propagate a selected taxon to real observations, preserving no-detection records."""
    if not caiduser.can_edit("taxon") or taxon is None or taxon.name == "Nothing":
        return 0
    mediafiles = MediaFile.objects.for_user(caiduser)
    if mediafile.sequence_id:
        mediafiles = mediafiles.filter(sequence_id=mediafile.sequence_id)
    else:
        mediafiles = mediafiles.filter(pk=mediafile.pk)
    observations = AnimalObservation.objects.filter(mediafile__in=mediafiles, is_no_detection_placeholder=False)
    observations = observations.exclude(taxon__name="Nothing").exclude(taxon_id=taxon.pk)
    if not replace_existing:
        observations = observations.filter(models.missing_taxon_observation_q(), taxon_verified=False)
    with transaction.atomic():
        return observations.update(
            taxon=taxon,
            taxon_assigned_by=caiduser,
            taxon_confidence=None,
            taxon_verified=False,
            taxon_verified_at=None,
            updated_by=caiduser,
            updated_at=timezone.now(),
        )


def _confirm_no_detection_in_full_editor(mediafile: MediaFile, caiduser):
    """Replace the media file’s observations with one reviewed no-detection placeholder."""
    from .bbox_services import _invalidate_reid

    now = timezone.now()

    with transaction.atomic():
        observations = AnimalObservation.objects.select_for_update().filter(mediafile=mediafile).order_by("id")
        existing = list(observations)
        if any(row.identity_id for row in existing) and not caiduser.can_edit("identity"):
            raise PermissionDenied
        _invalidate_reid(mediafile, existing)
        observation = existing[0] if existing else None
        if observation is None:
            observation = AnimalObservation.objects.create(
                mediafile=mediafile,
                is_no_detection_placeholder=True,
            )
        observations.exclude(pk=observation.pk).delete()

        observation.taxon = None
        observation.taxon_assigned_by = None
        observation.taxon_confidence = None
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
        observation.is_no_detection_placeholder = True
        observation.save()
        mediafile.updated_by = caiduser
        mediafile.updated_at = now
        mediafile.save(update_fields=["used_for_init_identification", "metadata_json", "updated_by", "updated_at"])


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


class MediaFileUpdateView(
    LoginRequiredMixin, observation_review.EditorRevisionMixin, BboxDerivativeInvalidationMixin, UpdateWithInlinesView
):
    model = MediaFile
    sequence_action = True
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

        return resolve_url("caidapp:library")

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
        return self._get_next_url()

    @transaction.atomic
    def post(self, request, *args, **kwargs):
        """Confirm no detection explicitly or process the standard media editor form."""
        if not request.POST.get("mark_empty_image"):
            return super().post(request, *args, **kwargs)
        member = request.user.caiduser
        if not member.can_edit("taxon"):
            raise PermissionDenied
        self.object = self.get_object(self.get_queryset().select_for_update(of=("self",)))
        rows = list(
            self.object.observations.filter(is_no_detection_placeholder=False)
            .select_related("taxon", "identity")
            .order_by("pk")
        )
        if any(row.identity_id for row in rows) and not member.can_edit("identity"):
            raise PermissionDenied
        review = observation_review.review_absence(request, self.object, rows)
        if review is not None:
            return review
        _confirm_no_detection_in_full_editor(self.object, member)
        self.object.parent.update_status()
        messages.success(request, "Confirmed no detection for this media file.")
        return redirect("caidapp:media_file_update", self.object.pk)

    @transaction.atomic
    def forms_valid(self, form, inlines):
        """Apply taxon changes and refresh the archive after saving observation inlines."""
        member = self.request.user.caiduser
        independent = models.independent_taxon_review(member)
        for inline in inlines:
            for row in inline.forms:
                if not row.has_changed() or row.cleaned_data.get("DELETE"):
                    continue
                observation = row.instance
                if "taxon" in row.changed_data:
                    observation.taxon_assigned_by = member if observation.taxon_id else None
                if (independent and observation.taxon_verified and observation.taxon_assigned_by_id == member.pk
                        and {"taxon", "taxon_verified"}.intersection(row.changed_data)):
                    raise PermissionDenied("A different reviewer must verify this taxon.")
        response = super().forms_valid(form, inlines)
        if self.request.POST.get("save_set_taxon_sequence"):
            taxon = self._get_taxon_from_inline_observations()
            if taxon is None:
                messages.info(self.request, "Choose one taxon on this media file before applying it to the sequence.")
            else:
                updated = _set_taxon_for_sequence(
                    form.instance,
                    taxon,
                    self.request.user.caiduser,
                    replace_existing=self.request.POST.get("replace_sequence_taxa") == "on",
                )
                messages.success(
                    self.request, (
                        f"Applied {taxon} to {count_label(updated, 'observation')}. "
                        f"Changed taxa need verification."
                    )
                )

        self.object.parent.update_status()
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
        """Use an unambiguous taxon from the saved editor form."""
        post = self.request.POST
        count = int(post.get("observations-TOTAL_FORMS", 0) or 0)
        taxa = {
            post[f"observations-{index}-taxon"]
            for index in range(count)
            if post.get(f"observations-{index}-taxon") and not post.get(f"observations-{index}-DELETE")
        }
        if len(taxa) == 1:
            return models.Taxon.objects.filter(pk=taxa.pop()).exclude(name="Nothing").first()
        return None

    def form_valid(self, form):
        """Set updated_by and updated_at on save."""
        form.instance.updated_by = self.request.user.caiduser
        form.instance.updated_at = django.utils.timezone.now()
        response = super().form_valid(form)
        # Tags are personal collections. A user may only change membership in
        # tags they own, never in an tag merely shared with them.
        selected_tag_values = self.request.POST.getlist("tag_hashes")
        editable_tags = Tag.objects.filter(owner=self.request.user.caiduser)
        editable_tags_by_hash = {str(tag.hash): tag for tag in editable_tags}
        editable_tags_by_name = {tag.name.casefold(): tag for tag in editable_tags}
        selected_tags = []
        for selected_value in selected_tag_values:
            selected_value = selected_value.strip()
            if not selected_value:
                continue
            tag = editable_tags_by_hash.get(selected_value)
            if tag is None:
                tag = editable_tags_by_name.get(selected_value.casefold())
            if tag is None and len(selected_value) <= Tag._meta.get_field("name").max_length:
                tag = Tag.objects.create(name=selected_value, owner=self.request.user.caiduser)
                editable_tags_by_name[selected_value.casefold()] = tag
            if tag is not None and tag not in selected_tags:
                selected_tags.append(tag)
        current_editable_tags = self.object.tag_set.filter(owner=self.request.user.caiduser)
        self.object.tag_set.remove(*current_editable_tags.exclude(pk__in=[tag.pk for tag in selected_tags]))
        self.object.tag_set.add(*selected_tags)
        # Save all valid inline formsets
        # inlines = self.get_inlines()

        return response

    def get_context_data(self, **kwargs):
        """Add next URL to context."""
        context = super().get_context_data(**kwargs)
        context["next"] = self._get_next_url_for_form()
        context["can_edit_taxon"] = self.request.user.caiduser.can_edit("taxon")
        context["can_apply_sequence_taxon"] = context["can_edit_taxon"] and self.object.sequence_id
        if context["can_apply_sequence_taxon"]:
            sequence_observations = AnimalObservation.objects.filter(
                mediafile__sequence_id=self.object.sequence_id, is_no_detection_placeholder=False
            ).exclude(taxon__name="Nothing")
            context["sequence_object_count"] = sequence_observations.count()
            context["sequence_verified_count"] = sequence_observations.filter(taxon_verified=True).count()
            context["sequence_missing_count"] = sequence_observations.filter(
                models.missing_taxon_observation_q(), taxon_verified=False
            ).count()
        context["effective_location"] = self.object.effective_location
        context["effective_location_source"] = self.object.effective_location_source
        context["editable_tags"] = Tag.objects.filter(owner=self.request.user.caiduser).order_by("name")
        context["mediafile_tag_hashes"] = set(
            self.object.tag_set.filter(owner=self.request.user.caiduser).values_list("hash", flat=True)
        )
        return context


@login_required
@record_review.reviewed_action
def delete_observation(request, pk):
    """Review and delete one observation while keeping its media file."""
    files = MediaFile.objects.for_user(request.user.caiduser)
    observations = AnimalObservation.objects.filter(mediafile__in=files, is_no_detection_placeholder=False)
    observation = get_object_or_404(record_review.writable(request, observations), pk=pk)
    media = observation.mediafile
    editor = reverse("caidapp:media_file_update", args=[media.pk])
    response = record_review.review(
        request,
        observation,
        "Delete observation",
        editor,
        (observation.pk, media.pk, media.original_filename, observation.identity_id, observation.taxon_id),
        [("Observations", 1)],
        name="",
        files=[(media.pk, media.original_filename)],
        detail=(
            "Only this observation and its bounding box will be removed. "
            "The media file and all other observations remain."
        ),
    )
    if response is not None:
        return response
    observation.delete()
    models.UploadedArchive.objects.filter(pk=media.parent_id).update(output_updated_at=None)
    messages.success(request, "Observation deleted. The media file was kept.")
    return redirect(editor)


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


class MediaFileManualIdentificationView(LoginRequiredMixin, observation_review.EditorRevisionMixin, DetailView):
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


def _next_taxon_review_file(queue, current):
    """Continue within an upload, then move to an older upload."""
    uploaded_at = current.parent.uploaded_at
    return queue.filter(
        Q(parent__uploaded_at__lt=uploaded_at) | Q(parent__uploaded_at=uploaded_at, pk__gt=current.pk)
    ).first()


TaxonReviewFormSet = inlineformset_factory(
    MediaFile, AnimalObservation, form=forms.TaxonReviewForm, extra=0, can_delete=False, edit_only=True
)


class MediaFileGetMissingTaxonView(LoginRequiredMixin, observation_review.EditorRevisionMixin, DetailView):
    """Review classifications individually while stepping through a media queue."""

    template_name = "caidapp/taxon_review.html"
    context_object_name = "mediafile"

    @property
    def verifying(self):
        """Return whether the review was opened from the verification queue."""
        return self.request.resolver_match.url_name == "verify_taxon_mediafile"

    def get_uploadedarchive(self):
        """Resolve the optional archive within the reviewer's workgroup."""
        archive_id = _parse_int_query_param_or_404(self.request.GET.get("uploadedarchive_id"), "upload id")
        if archive_id:
            return get_object_or_404(
                models.UploadedArchive,
                pk=archive_id,
                **models.user_has_access_filter_params(self.request.user.caiduser, "owner"),
            )
        return None

    def get_queryset(self):
        """Scope editable media to completed, accessible uploads."""
        queryset = models.taxon_review_ready_mediafiles(MediaFile.objects.for_user(self.request.user.caiduser))
        archive = self.get_uploadedarchive()
        return queryset.filter(parent=archive) if archive else queryset

    def pending_files(self):
        """Return the relevant queue in stable review order."""
        member = self.request.user.caiduser
        archive = self.get_uploadedarchive()
        if self.verifying:
            queue_request = copy(self.request)
            queue_request.GET = QueryDict(urlsplit(self.queue_url()).query)
            mediafiles, filters, _, _ = _get_filtered_mediafiles_queryset(
                queue_request, uploadedarchive_id=archive.pk if archive else None, show_overview_button=True
            )
            return _scope_taxon_verification_files(queue_request, mediafiles, filters.form.cleaned_data.get("taxon"))
        return models.get_mediafiles_with_missing_taxon(member, uploadedarchive=archive).order_by(
            "-parent__uploaded_at", "pk"
        )

    def next_file_id(self, queue):
        """Find the next file in the same order as the active queue."""
        if self.verifying:
            queue_request = copy(self.request)
            queue_request.GET = QueryDict(urlsplit(self.queue_url()).query)
            return _next_verification_mediafile_id(queue, self.object, _get_sequence_sort(queue_request))
        next_file = _next_taxon_review_file(queue, self.object)
        return next_file.pk if next_file else None

    def review_url(self, mediafile_id):
        """Build a review link that preserves the current scope."""
        route = "verify_taxon_mediafile" if self.verifying else "missing_taxon_annotation_for_mediafile"
        url = reverse(f"caidapp:{route}", args=[mediafile_id])
        archive = self.get_uploadedarchive()
        query = self.request.GET.copy()
        if archive:
            query["uploadedarchive_id"] = archive.pk
        return f"{url}?{query.urlencode()}" if query else url

    def queue_url(self):
        """Return to the filtered queue or the Taxon classification dashboard."""
        next_url = self.request.GET.get("next")
        if url_has_allowed_host_and_scheme(
            next_url, {self.request.get_host()}, require_https=self.request.is_secure()
        ):
            return next_url
        if self.verifying:
            archive = self.get_uploadedarchive()
            return reverse("caidapp:verify_taxa", args=[archive.pk] if archive else [])
        return reverse("caidapp:taxon_processing")

    def get_formset(self, data=None, lock=False):
        """Build one review form per observation."""
        rows = self.object.observations.order_by("pk")
        return TaxonReviewFormSet(
            data,
            instance=self.object,
            prefix="taxa",
            queryset=rows.select_for_update() if lock else rows.select_related("taxon", "predicted_taxon"),
            form_kwargs={
                "can_edit": self.request.user.caiduser.can_edit("taxon"),
                "reviewer": self.request.user.caiduser,
                "has_objects": rows.filter(is_no_detection_placeholder=False).exclude(taxon__name="Nothing").exists(),
            },
        )

    def get_context_data(self, **kwargs):
        """Provide review rows, preview overlays and queue navigation."""
        context = super().get_context_data(**kwargs)
        formset = kwargs.get("review_formset")
        if formset is None:
            formset = self.get_formset()
        queue = self.pending_files()
        next_file_id = self.next_file_id(queue)
        rows = [
            {"form": form, "bbox": _identification_bbox(form.instance, self.object)} for form in formset.initial_forms
        ]
        context.update(
            review_formset=formset,
            observation_rows=rows,
            verifying=self.verifying,
            can_review=self.request.user.caiduser.can_edit("taxon"),
            queue_url=self.queue_url(),
            skip_url=self.review_url(next_file_id) if next_file_id else None,
            pending_file_count=queue.count(),
            sequence_size=self.object.sequence.mediafile_set.count() if self.object.sequence_id else 0,
        )
        return context

    @transaction.atomic
    def post(self, request, *args, **kwargs):
        """Save reviewed observations and advance the queue."""
        if not request.user.caiduser.can_edit("taxon"):
            raise PermissionDenied
        self.object = self.get_object(self.get_queryset().select_for_update(of=("self",)))
        legacy_empty_action = request.POST.get("mark_empty_image")
        if legacy_empty_action or request.POST.get("confirm_empty_file"):
            if self.object.observations.exclude(is_no_detection_placeholder=True).exists() or (
                not legacy_empty_action and self.object.observations.exists()
            ):
                raise PermissionDenied("Use the full media editor to remove existing observations.")
            next_file_id = self.next_file_id(self.pending_files())
            observation = self.object.first_observation_get_or_create
            now = timezone.now()
            observation.taxon_verified = True
            observation.taxon_verified_at = now
            observation.updated_by = request.user.caiduser
            observation.updated_at = now
            observation.save(update_fields=["taxon_verified", "taxon_verified_at", "updated_by", "updated_at"])
            self.object.parent.update_status()
            if legacy_empty_action:
                return redirect(self.review_url(self.object.pk))
            if request.GET.get("grid") == "1":
                return redirect(self.queue_url())
            return redirect(self.review_url(next_file_id) if next_file_id else self.queue_url())
        data = request.POST.copy()
        verify_row = data.get("verify_row")
        if verify_row:
            for index in range(self.object.observations.count()):
                if data.get(f"taxa-{index}-id") == verify_row:
                    data[f"taxa-{index}-taxon_verified"] = "on"
                    break
            else:
                raise PermissionDenied
        formset = self.get_formset(data, lock=True)
        if not formset.is_valid():
            return self.render_to_response(self.get_context_data(review_formset=formset))
        member = request.user.caiduser
        now = timezone.now()
        queue = self.pending_files()
        next_file_id = self.next_file_id(queue)
        changed = formset.save(commit=False)
        for review_form in formset.initial_forms:
            if "taxon" in review_form.changed_data:
                review_form.instance.taxon_assigned_by = member if review_form.instance.taxon_id else None
        for observation in changed:
            if observation.is_no_detection_placeholder and observation.taxon_id and observation.taxon.name != "Nothing":
                # A deliberate new label is a fresh decision, independent of any previous absence.
                observation.is_no_detection_placeholder = False
            observation.updated_by = member
            observation.updated_at = now
            observation.taxon_verified_at = now if observation.taxon_verified else None
            observation.save(update_fields=["taxon", "taxon_assigned_by", "is_no_detection_placeholder", "taxon_verified", "taxon_verified_at", "updated_by", "updated_at"])
        if changed:
            self.object.updated_by = member
            self.object.updated_at = now
            self.object.save(update_fields=["updated_by", "updated_at"])
            self.object.parent.update_status()
        if request.GET.get("grid") == "1":
            return redirect(self.queue_url())
        if queue.filter(pk=self.object.pk).exists():
            messages.info(request, "This media file still has observations awaiting review.")
            return redirect(self.review_url(self.object.pk))
        if next_file_id:
            return redirect(self.review_url(next_file_id))
        if queue.exists():
            messages.info(request, "Some media files still need review. Resume the queue to continue.")
        else:
            messages.success(request, "Taxon review is complete.")
        return redirect(self.queue_url())


def get_next_missing_taxon_mediafile(
    caiduser: models.CaIDUser,
    uploadedarchive: Optional[models.UploadedArchive] = None,
    current: Optional[models.MediaFile] = None,
) -> Optional[models.MediaFile]:
    """Get next media file with missing taxon for user after current mediafile."""
    qs: "QuerySet[models.MediaFile]" = models.get_mediafiles_with_missing_taxon(
        caiduser,
        uploadedarchive=uploadedarchive,
    ).order_by("-parent__uploaded_at", "pk")

    if current:
        return _next_taxon_review_file(qs, current)

    return qs.first()


@login_required
def start_missing_taxon_annotation(
    request,
    uploaded_archive_id: Optional[int] = None,
    # prev_mediafile_id: Optional[int] = None
):
    """Review missing classifications or no-detection records."""
    from .taxon_grid import review_grid

    return review_grid(request, uploaded_archive_id, verifying=False)


@login_required
def verify_taxa_view(request, uploaded_archive_id: Optional[int] = None):
    """Keep signed submissions from already-open legacy pages working."""
    if request.method == "POST" and "grid_action" not in request.POST:
        return sequences(
            request, show_overview_button=True, taxon_verified=False,
            uploadedarchive_id=uploaded_archive_id, parent__contains_single_taxon=False,
        )
    from .taxon_grid import review_grid

    return review_grid(request, uploaded_archive_id, verifying=True)


@login_required
def taxons_on_page_are_verified(request):
    """Old page links must never act on the browser's most recent selection."""
    messages.info(request, "Select the observations to verify in the review queue.")
    return redirect("caidapp:verify_taxa")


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


@login_required
def confirm_prediction(request, mediafile_id: int):
    """Route old confirmation links to the individual observation review."""
    return redirect("caidapp:verify_taxon_mediafile", pk=mediafile_id)
