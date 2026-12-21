import datetime
import json
import logging
import math
import os
import random
import re
import traceback
import urllib.parse
import uuid
from collections import Counter
from copy import copy
from functools import cached_property, wraps
from io import BytesIO
from pathlib import Path
from string import Formatter
from typing import Dict, List, Optional, Tuple, Union
from zoneinfo import ZoneInfo

import django
import django.db
import django.utils.timezone
import numpy as np
import pandas as pd
import plotly.express as px
import pygwalker as pyg
from celery import current_app, signature
from celery.result import AsyncResult
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import get_user_model, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.mixins import LoginRequiredMixin, UserPassesTestMixin

# from django.contrib.auth.models import User
from django.contrib.auth.views import LoginView
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.core import signing
from django.core.exceptions import PermissionDenied, ValidationError
from django.core.paginator import Page, Paginator
from django.db import transaction
from django.db.models import (
    Case,
    CharField,
    Count,
    Exists,
    F,
    Func,
    IntegerField,
    Max,
    Min,
    OuterRef,
    Prefetch,
    Q,
    QuerySet,
    Subquery,
    Sum,
    Value,
    When,
    Window,
)
from django.db.models.functions import Cast, Coalesce, Greatest
from django.forms import modelformset_factory
from django.http import (
    FileResponse,
    HttpRequest,
    HttpResponseBadRequest,
    HttpResponseNotAllowed,
    JsonResponse,
    QueryDict,
)
from django.shortcuts import Http404, HttpResponse, get_object_or_404, redirect, render
from django.template.loader import render_to_string
from django.urls import reverse, reverse_lazy
from django.utils import timezone
from django.utils.decorators import method_decorator
from django.utils.http import url_has_allowed_host_and_scheme
from django.utils.translation import gettext_lazy as _
from django.views import View
from django.views.decorators.http import require_GET, require_POST
from django.views.generic import CreateView, DetailView, ListView, UpdateView
from djangoaddicts.pygwalker.views import PygWalkerView
from tqdm import tqdm

from . import (
    bulk_review,
    filters,
    forms,
    identity_changes,
    model_tools,
    models,
    observation_review,
    record_review,
    spreadsheet_review,
    tasks,
    upload_services,
    views_general,
    views_locality,
    views_uploads,
    workflow_selection,
)
from .capture_time_tasks import active_capture_upload_ids, capture_time_statuses
from .forms import (  # WorkgroupUsersForm,
    AlbumForm,
    IndividualIdentityForm,
    MediaFileBulkForm,
    MediaFileSelectionForm,
    UploadedArchiveForm,
    UploadedArchiveFormWithTaxon,
    UploadedArchiveSelectTaxonForIdentificationForm,
    UploadedArchiveUpdateForm,
    UserSelectForm,
)
from .model_extra import (
    best_identity_merge_candidate,
    compute_identity_suggestions,
)
from .models import (
    Album,
    AnimalObservation,
    ArchiveCollection,
    IndividualIdentity,
    Locality,
    MediaFile,
    MediafilesForIdentification,
    Notification,
    Taxon,
    UploadedArchive,
    WorkGroup,
    get_all_relevant_localities,
    user_has_access_filter_params,
)
from .observation_embeddings import embedding_generation
from .permissions import can_send_taxon_archive, user_can_use_new_upload
from .services import cleaning
from .services.home_dashboard import getting_started, render_home_dashboard_context
from .services.identification_coverage import workgroup_coverage
from .services.identification_dashboard import identification_dashboard_context
from .services.identity_review import input_version, model_version, outlier_is_current
from .services.individual_summary import summarize_individuals
from .services.media_bboxes import mediafile_bbox_unions
from .services.note_mentions import append_to_selection
from .services.taxon_catalog import TAXON_SORTS, prepare_taxon_previews, taxon_catalog
from .services.workgroup_migration import migrate_user_to_workgroup
from .tasks import (
    _prepare_dataframe_for_identification,
    get_locality,
    identify_on_success,
    init_identification_on_error,
    on_error_in_upload_processing,
    run_species_prediction_async,
    update_metadata_csv_by_uploaded_archive,
)
from .upload_progress import combined_upload_progress, upload_capture_status, upload_processing_status
from .views_locality import _set_localities_to_mediafiles_of_uploadedarchive
from .views_tools import add_querystring_to_context, catalog_return_url

logger = logging.getLogger("app")
User = get_user_model()


def _annotate_identity_mediafile_stats(queryset: QuerySet) -> QuerySet:
    """Annotate identity stats using observation-linked mediafiles."""
    return queryset.annotate(
        mediafile_count=Count("animalobservation__mediafile", distinct=True),
        representative_mediafile_count=Count(
            "animalobservation__mediafile",
            filter=Q(animalobservation__identity_is_representative=True),
            distinct=True,
        ),
        locality_count=Count("animalobservation__mediafile__locality", distinct=True),
        last_seen=Max("animalobservation__mediafile__captured_at"),
    )


IDENTITY_PER_PAGE_OPTIONS = (6, 12, 24, 48, 96)
IDENTITY_SORT_FIELDS = {
    "name": "Name",
    "sex": "Sex",
    "birth_date": "Birth date",
    "death_date": "Death date",
    "coat_type": "Coat type",
    "mediafile_count": "Media files",
    "representative_mediafile_count": "References",
    "locality_count": "Localities",
    "last_seen": "Last seen",
}


def _get_identity_records_per_page(request, class_prefix: str, default: int = 24) -> int:
    """Return validated per-page value for identity views."""
    raw_value = request.GET.get("per_page")
    if raw_value is not None:
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = default
        if value in IDENTITY_PER_PAGE_OPTIONS:
            request.session[f"item_number_{class_prefix}"] = value
            return value
    return views_general.get_item_number_anything(request, class_prefix, default=default)


def _get_identity_sort_and_direction(request, class_prefix: str) -> Tuple[str, str]:
    """Return validated sort and direction for identity views."""
    default_sort = "name"
    default_direction = "asc"
    sort = request.GET.get("sort") or request.session.get(f"sort_{class_prefix}") or default_sort
    direction = request.GET.get("dir") or request.session.get(f"dir_{class_prefix}") or default_direction
    if sort not in IDENTITY_SORT_FIELDS:
        sort = default_sort
    if direction not in {"asc", "desc"}:
        direction = default_direction
    request.session[f"sort_{class_prefix}"] = sort
    request.session[f"dir_{class_prefix}"] = direction
    return sort, direction


MEDIAFILE_EXPORT_SCHEMAS = {
    "species_identity": "{species}/{identity}/{hash}_{species}_{identity}{dotext}",
    "identity_dirs": "{identity}/{hash}_{species}_{identity}{dotext}",
    "flat": "{hash}_{species}_{identity}{dotext}",
}

OBSERVATION_PER_PAGE_OPTIONS = (24, 48, 96, 192)
OBSERVATION_GROUP_RENDER_LIMIT = 48

SEQUENCE_EXPORT_COLUMNS = [
    ("unique_name", "Identity"),
    ("code", "Identity code"),
    ("juv_code", "Juvenile code"),
    ("locality name", "Locality name"),
    ("locality_id", "Locality ID"),
    ("mediafile_location", "Media file location (explicit)"),
    ("locality_location", "Locality location"),
    ("location_source", "Effective location source"),
    ("locality coordinates", "Locality coordinates"),
    ("latitude", "Latitude"),
    ("longitude", "Longitude"),
    ("original_path", "Original path"),
    ("export_path", "Export path"),
    ("datetime", "Datetime"),
    ("uploaded_archive", "Uploaded archive"),
    ("locality_check_at", "Locality check at"),
    ("mediafile_id", "Media file ID"),
    ("sequence_id", "Sequence ID"),
    ("observation_id", "Observation ID"),
    ("record_revision", "Record revision for reimport"),
    ("detection_status", "Detection status"),
    ("taxon_id", "Taxon ID"),
    ("predicted_category", "Taxon"),
    ("media_type", "Media type"),
    ("taxon_verified", "Taxon verified"),
    ("predicted_taxon", "Predicted taxon"),
    ("predicted_taxon_id", "Predicted taxon ID"),
    ("predicted_taxon_confidence", "Predicted taxon confidence"),
    ("identity_is_representative", "Identity is representative"),
    ("identity_id", "Identity ID"),
    ("orientation", "Orientation"),
    ("bbox_cx", "BBox center X (relative)"),
    ("bbox_cy", "BBox center Y (relative)"),
    ("bbox_w", "BBox width (relative)"),
    ("bbox_h", "BBox height (relative)"),
    ("mediafile_note", "Media file note"),
    ("note", "Media file note (legacy column name)"),
]
SEQUENCE_EXPORT_DEFAULT_COLUMNS = [
    "unique_name",
    "code",
    "juv_code",
    "locality name",
    "locality_id",
    "mediafile_location",
    "locality_location",
    "location_source",
    "locality coordinates",
    "latitude",
    "longitude",
    "original_path",
    "export_path",
    "datetime",
    "uploaded_archive",
    "locality_check_at",
    "mediafile_id",
    "sequence_id",
    "observation_id",
    "record_revision",
    "detection_status",
    "taxon_id",
    "predicted_category",
    "media_type",
    "taxon_verified",
    "predicted_taxon_id",
    "predicted_taxon",
    "predicted_taxon_confidence",
    "identity_id",
    "identity_is_representative",
    "orientation",
    "bbox_cx",
    "bbox_cy",
    "bbox_w",
    "bbox_h",
    "mediafile_note",
]

PATH_REGEX_CHATGPT_PROMPT_PREFIX_LINES = [
    "Help me write a Python regular expression for parsing wildlife dataset file paths.",
    "Use named groups only from: taxon, locality, unique_name, code, juv_code, check_date, date.",
    "Use unique_name for the individual identity name. The legacy group name identity is accepted, "
    "but do not use it unless the user asks for it.",
    "If check_date or date is present, prefer YYYY-MM-DD with (?P<check_date>\\d{4}-\\d{2}-\\d{2}).",
    'Return the regex pattern only, without Python prefixes or quotes such as r"...".',
    "The regex should match these sample paths:",
]
PATH_REGEX_CHATGPT_PROMPT_SUFFIX = (
    "The following is a description of the individual path parts and what I want to extract from the path:"
)


@login_required
def impersonate_user(request):
    """Start or switch impersonation using the authenticated administrator."""
    if not request.can_impersonate:
        raise PermissionDenied
    workgroup = request.GET.get("workgroup", "")
    role = request.GET.get("role", "")
    groups = list(
        WorkGroup.objects.annotate(
            admin_count=Count("caiduser", filter=Q(caiduser__workgroup_admin=True, caiduser__user__is_active=True)),
        ).order_by("name", "pk")
    )
    if workgroup not in {"", "none", *(str(group.pk) for group in groups)}:
        workgroup = ""
    roles = [
        ("admin", "Group admin"),
        ("member", "Member"),
        ("observer", "Observer"),
        ("superuser", "Superuser"),
        ("staff", "Staff"),
    ]
    if role not in {"", *(value for value, _ in roles)}:
        role = ""
    form = UserSelectForm(request.POST if request.method == "POST" else None, workgroup=workgroup, role=role)
    if request.method == "POST" and form.is_valid():
        user = form.cleaned_data["user"]
        if user.pk == request.authenticated_user.pk:
            return stop_impersonation(request)
        request.session["original_user_id"] = request.authenticated_user.pk
        request.session["impersonate_user_id"] = user.pk
        return redirect("caidapp:home")
    return render(
        request,
        "caidapp/impersonate_user.html",
        {
            "form": form,
            "groups": groups,
            "selected_workgroup": workgroup,
            "roles": roles,
            "selected_role": role,
        },
    )


@login_required
@require_POST
def stop_impersonation(request):
    """Stop impersonation."""
    if "impersonate_user_id" in request.session:
        del request.session["impersonate_user_id"]
    # Authentication still belongs to the original account; middleware only
    # replaces request.user for the duration of an impersonated request.
    request.session.pop("original_user_id", None)
    return redirect("caidapp:home")


def is_impersonating(request):
    """Check if user is impersonating."""
    return "impersonate_user_id" in request.session


def staff_or_impersonated_staff_required(view_func):
    """Decorator to check if the user is staff or impersonating a staff member."""

    @wraps(view_func)
    def _wrapped_view(request, *args, **kwargs):
        if can_use_staff_actions(request):
            return view_func(request, *args, **kwargs)

        # If neither condition is met, deny access
        raise PermissionDenied("You do not have permission to access this page.")

    return _wrapped_view


def can_use_staff_actions(request):
    """Use the staff authorization of existing taxon-processing operations."""
    return request.user.is_authenticated and (
        request.user.is_staff
        or (request.can_impersonate and is_impersonating(request) and request.authenticated_user.is_staff)
    )


@login_required
@require_GET
def upload_reclassification_status(request, uploadedarchive_id):
    """Return counters for a visible upload without rebuilding the full detail page."""
    archive = _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
    return JsonResponse(archive.reclassification_status)


@login_required
@staff_or_impersonated_staff_required
@require_POST
def start_upload_capture_times(request, uploadedarchive_id):
    """Queue capture-time extraction independently of inference."""
    from .capture_time_tasks import start_capture_times

    archive = _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
    try:
        start_capture_times(
            archive.pk, requested_by=request.user.caiduser, read_ocr=request.POST.get("read_ocr") == "1"
        )
    except ValidationError as exc:
        messages.error(request, exc.messages[0])
    else:
        messages.success(request, "Timestamp extraction queued.")
    return redirect("caidapp:uploadedarchive_detail", uploadedarchive_id=archive.pk)


@login_required
@staff_or_impersonated_staff_required
@require_POST
def start_upload_reclassification(request, uploadedarchive_id):
    """Queue species predictions for existing observations in the whole upload."""
    from .services.reclassification import start_reclassification

    archive = _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
    try:
        start_reclassification(archive.pk, requested_by=request.user.caiduser)
    except ValidationError as exc:
        messages.error(request, exc.messages[0])
    else:
        messages.success(request, "Taxon reclassification queued.")
    return redirect("caidapp:uploadedarchive_detail", uploadedarchive_id=archive.pk)


@staff_or_impersonated_staff_required
def _start_selected_reclassification(request, mediafile_ids):
    """Queue species predictions for explicitly selected writable media files in one upload."""
    from .services.reclassification import start_reclassification

    selected = list(
        MediaFile.objects.for_user(request.user.caiduser)
        .filter(pk__in=mediafile_ids)
        .order_by("pk")
        .values_list("pk", "parent_id")
    )
    if not selected:
        messages.warning(request, "Select at least one editable media file to reclassify.")
        return redirect(request.get_full_path())
    selected_ids, archive_ids = zip(*selected)
    if len(set(archive_ids)) != 1:
        messages.error(request, "Selected media files must belong to the same upload to reclassify.")
        return redirect(request.get_full_path())
    archive_id = archive_ids[0]
    try:
        start_reclassification(archive_id, media_ids=list(selected_ids), requested_by=request.user.caiduser)
    except ValidationError as exc:
        messages.error(request, exc.messages[0])
        return redirect(request.get_full_path())
    messages.success(request, "Taxon reclassification queued for the selected media files.")
    return redirect("caidapp:uploadedarchive_detail", uploadedarchive_id=archive_id)


@login_required
@require_POST
def checklist_visibility(request):
    """Save only the signed-in member's checklist preference."""
    profile = request.user.caiduser
    profile.hide_getting_started = request.POST.get("action") == "hide"
    profile.save(update_fields=["hide_getting_started"])
    url = reverse("caidapp:home")
    params = {}
    if request.POST.get("scope") == "personal":
        params["scope"] = "personal"
    if request.POST.get("guide") in {"single", "mixed"}:
        params["guide"] = request.POST["guide"]
    if params:
        url += "?" + urllib.parse.urlencode(params)
    return redirect(url + "#getting-started")


@login_required
def home_view(request):
    """Show the active workflows and the selected collection's statistics."""
    from .views_embedding_runs import dashboard_tasks

    task_context = dashboard_tasks(request)
    if request.GET.get("fragment") == "tasks":
        return render(request, "caidapp/includes/dashboard_task_activity.html", task_context)

    profile = request.user.caiduser
    context = render_home_dashboard_context(profile, personal=request.GET.get("scope") == "personal")
    if not profile.hide_getting_started:
        context["checklist"] = getting_started(
            profile, personal=context["personal_scope"], path=request.GET.get("guide")
        )
    context["home_next_step"] = _home_next_step(profile, refresh_scheduled=bool(task_context["schedule"]))
    context["first_upload"] = not (context["personal_scope"] or context["archive_count"] or context["home_next_step"])
    context["processing_uploads"] = (
        get_filtered_mediafiles(request.user)
        .filter(Q(taxon_status="TAIP") | Q(pk__in=active_capture_upload_ids()))
        .order_by("-uploaded_at", "-pk")
    )
    return render(request, "caidapp/home.html", {**context, **task_context})


def landing(request):
    """Introduce Wildlife ReID to visitors and keep the dashboard as the signed-in entry point."""
    if request.user.is_authenticated:
        return redirect("caidapp:home")
    return render(request, "caidapp/landing.html")


def login(request):
    """Login page."""
    if request.user.is_authenticated:
        return redirect("caidapp:home")
    else:
        # redirect to allauth login page
        return redirect("/accounts/login")


def message_view(
    request,
    message,
    headline=None,
    link=None,
    button_label="Ok",
    link_secondary=None,
    button_label_secondary=None,
):
    """Show message."""
    return render(
        request,
        "caidapp/message.html",
        {
            "message": message,
            "headline": headline,
            "link": link,
            "button_label": button_label,
            "link_secondary": link_secondary,
            "button_label_secondary": button_label_secondary,
        },
    )


@login_required
def uploadedarchive_mediafiles(request, uploadedarchive_id):
    """List of uploads."""
    uploadedarchive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id)
    mediafile_set = uploadedarchive.mediafile_set.all()

    records_per_page = 80
    paginator = Paginator(mediafile_set, per_page=records_per_page)
    _, _, page_context = _prepare_page(paginator, request=request)

    return render(
        request,
        "caidapp/uploadedarchive_mediafiles.html",
        {
            **page_context,
            "page_title": uploadedarchive,
        },
    )


class _BrowsePaginator(Paginator):
    """Count distinct records without sorting or selecting full annotated rows."""

    @cached_property
    def count(self):
        return self.object_list.order_by().values("pk").distinct().count()


def _prepare_page(
    paginator: Paginator, request: Optional = None, page_number: Optional[int] = None
) -> Tuple[Page, List, dict]:
    if page_number is None:
        page_number = request.GET.get("page", 1) if request is not None else 1
    try:
        page_number = int(page_number)
    except (TypeError, ValueError):
        page_number = 1
    if not 1 <= page_number <= paginator.num_pages:
        if request is not None:
            messages.warning(request, "Page not found")
        page_number = 1

    # logger.debug(f"{page_number=}")
    elided_page_range = paginator.get_elided_page_range(page_number, on_each_side=3, on_ends=2)
    page_obj = paginator.get_page(page_number)

    context = {
        "page_obj": page_obj,
        "elided_page_range": elided_page_range,
    }

    return page_obj, elided_page_range, context


@staff_or_impersonated_staff_required
def show_log(request):
    """Show the application log when it is available on this installation."""
    try:
        with open("/data/logging.log", encoding="utf-8", errors="replace") as stream:
            log = stream.readlines()
    except OSError:
        log = []
    return render(request, "caidapp/show_log.html", {"log": log})


@login_required
def show_taxons(request):
    """Browse the taxa recorded in the active collection."""
    profile = request.user.caiduser
    sort = request.GET.get("sort", "name_asc")
    if sort not in TAXON_SORTS:
        sort = "name_asc"
    view_mode = "list" if request.GET.get("view") == "list" else "cards"
    search = request.GET.get("search", "").strip()
    catalog = taxon_catalog(profile, sort)
    if search:
        catalog = catalog.filter(name__icontains=search)
    page_obj = Paginator(catalog, 24).get_page(request.GET.get("page"))
    if view_mode == "cards":
        prepare_taxon_previews(page_obj, profile)

    return render(
        request,
        "caidapp/show_taxons.html",
        {
            "search": search,
            "page_obj": page_obj,
            "view_mode": view_mode,
            "sort": sort,
            "sort_label": TAXON_SORTS[sort][0],
            "sort_options": [(key, label) for key, (label, _) in TAXON_SORTS.items()],
            "can_edit_taxa": profile.can_edit("taxon"),
        },
    )


def _append_created_selection_to_next_url(request, next_url: str, created_param: str, created_id: int) -> str:
    """Append created-object selection params to a validated next URL."""
    parsed_url = urllib.parse.urlsplit(next_url)
    query_params = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(parsed_url.query, keep_blank_values=True)
        if key
        not in {
            "created_taxon_id",
            "created_identity_id",
            "select_observation_prefix",
        }
    ]
    query_params.append((created_param, str(created_id)))
    observation_prefix = request.GET.get("select_observation_prefix") or request.POST.get("select_observation_prefix")
    if observation_prefix:
        query_params.append(("select_observation_prefix", observation_prefix))
    return urllib.parse.urlunsplit(parsed_url._replace(query=urllib.parse.urlencode(query_params)))


@login_required
def update_taxon(request, taxon_id: Optional[int] = None):
    """Update species form. Create taxon if taxon_id is None."""
    if taxon_id is not None:
        taxon = get_object_or_404(Taxon, pk=taxon_id)
        headline = "Update taxon"
        button_text = "Update"
    else:
        taxon = Taxon()
        headline = "New taxon"
        button_text = "Create"

    if request.method == "POST":
        form = forms.TaxonForm(request.POST, instance=taxon)
        if form.is_valid():
            taxon = form.save(commit=False)
            taxon.updated_by = request.user.caiduser
            taxon.save()
            next_url = catalog_return_url(request)
            if next_url:
                if taxon_id is None and urllib.parse.urlsplit(next_url).path != reverse("caidapp:show_taxons"):
                    next_url = _append_created_selection_to_next_url(request, next_url, "created_taxon_id", taxon.id)
                return redirect(next_url)
            return redirect("caidapp:show_taxons")
    else:
        form = forms.TaxonForm(instance=taxon)
    nav_dict = {}
    if taxon_id is not None:
        nav_dict = {
            "Observations": f"{reverse('caidapp:observations')}?taxon={taxon.id}",
            "Media Files": f"{reverse('caidapp:media_files')}?taxon={taxon.id}",
        }
    return render(
        request,
        "caidapp/update_form.html",
        {
            "form": form,
            "headline": headline,
            "button": button_text,
            "cancel_button_url": catalog_return_url(request) or reverse("caidapp:show_taxons"),
            "nav_dict": nav_dict,
        },
    )


@method_decorator(login_required, name="dispatch")
class WellcomeView(View):
    """Wellcome view for the CAID application."""

    template_name = "caidapp/wellcome.html"

    def get(self, request):
        """Show the optional sign-in preferences once unless the user opts in again."""
        form = forms.WellcomeForm(
            instance=request.user.caiduser, initial={"show_wellcome_message_on_next_login": False}
        )
        return render(request, self.template_name, {"form": form})

    def post(self, request):
        """Handle the form submission for user settings."""
        form = forms.WellcomeForm(request.POST, instance=request.user.caiduser)
        if form.is_valid():
            form.save(commit=False).save(update_fields=form.changed_data)
            messages.success(request, "Settings updated successfully.")

            return redirect("caidapp:home")
        else:
            messages.error(request, "Please correct the errors below.")
        return render(request, self.template_name, {"form": form})


@method_decorator(login_required, name="dispatch")
class CaIDUserSettingsView(View):
    template_name = "caidapp/personal_settings.html"

    def _render_settings(self, request, form):
        profile = request.user.caiduser
        nav_dict = {"Invitations": reverse("caidapp:workgroup_invitations_for_user")}
        if profile.workgroup_admin and profile.workgroup_id:
            nav_dict["Workgroup settings"] = reverse("caidapp:workgroup-update", args=[profile.workgroup_id])
        return render(
            request,
            self.template_name,
            {"form": form, "nav_dict": nav_dict, "can_save": profile.can_edit("other")},
        )

    def get(self, request):
        """Render the user settings page."""
        return self._render_settings(request, forms.CaIDUserSettingsForm(instance=request.user.caiduser))

    def post(self, request):
        """Handle the form submission for user settings."""
        form = forms.CaIDUserSettingsForm(request.POST, instance=request.user.caiduser)
        if form.is_valid():
            form.save(commit=False).save(update_fields=form.changed_data)
            messages.success(request, "Settings updated successfully.")
            return redirect("caidapp:update_caiduser")
        return self._render_settings(request, form)


def get_filtered_mediafiles(
    user,
    contains_single_taxon: Optional[bool] = None,
    taxon_for_identification__isnull: Optional[bool] = None,
    contains_identities: Optional[bool] = None,
    is_for_identification: Optional[bool] = None,
    **extra_filters,
):
    """Retrieve media files filtered by specific parameters."""
    filter_params = {}
    if contains_single_taxon is not None:
        filter_params["contains_single_taxon"] = contains_single_taxon
    if taxon_for_identification__isnull is not None:
        filter_params["taxon_for_identification__isnull"] = taxon_for_identification__isnull
    if contains_identities is not None:
        filter_params["contains_identities"] = contains_identities
    if is_for_identification is not None:
        filter_params["is_for_identification"] = is_for_identification

    filter_params.update(extra_filters)

    return UploadedArchive.objects.filter(**user_has_access_filter_params(user.caiduser, "owner"), **filter_params)


UPLOAD_LIST_TYPES = {
    "all": "All uploads",
    "checks": "Camera trap checks",
    "identification": "Identification",
    "references": "References",
}


def _annotate_identification_reviews(workgroup, archives):
    """Attach each identification upload's pending review count and first review."""
    identification_archives = [archive for archive in archives if archive.is_for_identification]
    if not workgroup or not identification_archives:
        return
    reviews = (
        models.get_pending_identification_reviews(workgroup)
        .filter(observation__mediafile__parent_id__in=[archive.pk for archive in identification_archives])
        .order_by()
        .values("observation__mediafile__parent_id")
        .annotate(count=Count("pk"), first_review=Min("pk"))
    )
    reviews_by_archive = {row["observation__mediafile__parent_id"]: row for row in reviews}
    for archive in identification_archives:
        archive.pending_reviews = reviews_by_archive.get(archive.pk)


@login_required
def uploads_species(request) -> HttpResponse:
    """List every upload the member can access, optionally narrowed to one workflow."""
    member = request.user.caiduser
    workgroup = member.workgroup
    upload_type = request.GET.get("type", "all")
    if upload_type not in UPLOAD_LIST_TYPES:
        upload_type = "all"
    show_references = upload_type == "references" or bool(
        member.workgroup_id and member.workgroup_admin and member.show_base_dataset
    )
    filters = {}
    if upload_type == "checks":
        filters["is_for_identification"] = False
    elif upload_type == "identification":
        filters["is_for_identification"] = True
        if not member.show_base_between_regular_uploads:
            filters["contains_identities"] = False
    elif upload_type == "references":
        filters.update(is_for_identification=True, contains_identities=True)
    queryset = get_filtered_mediafiles(request.user, **filters)
    page_context = views_uploads.paginate_upload_archive_previews(queryset, request)
    if page_context["page_obj"]:
        _annotate_identification_reviews(workgroup, page_context["page_obj"])
    dates = views_uploads._get_check_dates(request)
    years = list(views_uploads._get_grouped_dates(dates).keys())
    controls = views_uploads.camera_check_controls(request)
    can_edit_identities = bool(workgroup and member.show_reid and member.can_edit("identity"))
    upload_types = [(key, label) for key, label in UPLOAD_LIST_TYPES.items() if key != "references" or show_references]
    upload_target = "identification" if upload_type in {"identification", "references"} else "taxon_processing"
    return render(
        request,
        "caidapp/uploads_species.html",
        {
            **page_context,
            **controls,
            "years": years,
            "upload_type": upload_type,
            "upload_types": upload_types,
            "upload_target": upload_target,
            "can_manage_archives": member.can_edit("other"),
            "can_edit_identities": can_edit_identities,
            "identification_model_ready": can_edit_identities and workgroup.identification_model_is_initialized(),
        },
    )


@login_required
def uploads_known_identities(request) -> HttpResponse:
    """Old link: reference uploads are a filter on the Uploads page."""
    return redirect(f"{reverse('caidapp:uploads')}?type=references")


@login_required
def uploads_identities(request) -> HttpResponse:
    """Old link: identification uploads are a filter on the Uploads page."""
    return redirect(f"{reverse('caidapp:uploads')}?type=identification")


@login_required
def dash_identities(request) -> HttpResponse:
    """Show the review queues, reference collection and identification processing state."""
    from .identification_refresh import dashboard_progress

    member = request.user.caiduser
    workgroup = member.workgroup
    if workgroup is None:
        return render(request, "caidapp/dash_identities.html")
    _reconcile_identification_task_status(workgroup, "init")
    _reconcile_identification_task_status(workgroup, "run")
    if workgroup.identification_model is None:
        messages.error(request, "No identification model for workgroup. Please set it before running identification.")

    dashboard_context = identification_dashboard_context(workgroup)
    can_upload = member.show_reid and member.can_edit("other") and user_can_use_new_upload(request.user)
    can_edit_identities = member.show_reid and member.can_edit("identity")
    upload_steps = {"no_uploads": can_upload, "no_identities": can_upload and can_edit_identities}
    next_steps = [
        step for step in dashboard_context["next_step_candidates"] if upload_steps.get(step.code, can_edit_identities)
    ]
    if next_steps and next_steps[0].code == "no_uploads":
        next_steps = [step for step in next_steps if step.code != "no_identities"]
    dashboard_context.update(
        workgroup=workgroup,
        can_upload=can_upload,
        can_upload_references=can_upload and forms.NewUploadForm.user_can_choose_identified_dataset(request.user),
        can_edit_identities=can_edit_identities,
        next_step_candidates=next_steps,
        primary_next_step=next_steps[0] if next_steps else None,
    )

    return render(
        request,
        "caidapp/dash_identities.html",
        dict(
            btn_styles=_single_species_button_style(request, dashboard_context["identification_stats"]),
            refresh_progress=dashboard_progress(workgroup.pk),
            **dashboard_context,
        ),
    )


def _identification_status_style(status: str) -> str:
    """Return a Bootstrap status color for identification state labels."""
    normalized = str(status or "").strip().lower()
    if normalized in {"done", "finished", "success", "succeeded"}:
        return "success"
    if normalized in {"error", "failed", "failure"}:
        return "danger"
    if normalized in {"processing", "scheduled", "started", "progress"}:
        return "primary"
    return "secondary"


@login_required
def identification_information(request) -> HttpResponse:
    """Show workgroup identification diagnostics to admins and staff."""
    if not (user_can_manage_identification(request.user) or request.user.is_staff):
        return HttpResponseNotAllowed("Identification information is for workgroup admins and staff only.")

    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        return message_view(request, "No workgroup assigned.")
    run_statistics = workgroup.identification_run_statistics.all()
    recent_runs = list(run_statistics[:50])
    for run in recent_runs:
        run.status_style = _identification_status_style(run.status)

    latest_init_run = run_statistics.filter(operation="init").first()
    latest_identify_run = run_statistics.filter(operation="identify").first()
    current_model = workgroup.identification_model
    initialized_model = workgroup.identification_initialized_model
    mediafiles = MediaFile.objects.filter(parent__owner__workgroup=workgroup)
    counts = {
        "identities": IndividualIdentity.objects.filter(owner_workgroup=workgroup).count(),
        "mediafiles": mediafiles.count(),
        "identified_mediafiles": mediafiles.filter(observations__identity__isnull=False).distinct().count(),
        "representative_mediafiles": mediafiles.filter(
            observations__identity__isnull=False,
            observations__identity_is_representative=True,
        )
        .distinct()
        .count(),
        "initialized_reference_mediafiles": mediafiles.filter(used_for_init_identification=True).count(),
        "identification_uploads": UploadedArchive.objects.filter(
            owner__workgroup=workgroup,
            is_for_identification=True,
        ).count(),
        "queued_mediafiles": models.get_pending_identification_reviews(workgroup).count(),
    }

    return render(
        request,
        "caidapp/identification_information.html",
        {
            "workgroup": workgroup,
            "current_model": current_model,
            "initialized_model": initialized_model,
            "model_ready": workgroup.identification_model_is_initialized(),
            "init_status_style": _identification_status_style(workgroup.identification_init_status),
            "identify_status_style": _identification_status_style(workgroup.identification_reid_status),
            "latest_init_run": latest_init_run,
            "latest_identify_run": latest_identify_run,
            "recent_runs": recent_runs,
            "counts": counts,
            "coverage": workgroup_coverage(workgroup),
        },
    )


@login_required
def download_init_identification_csv(request):
    """Download the latest workgroup init identification CSV."""
    caiduser = request.user.caiduser
    if not caiduser.workgroup_admin:
        return HttpResponseNotAllowed("Only workgroup admins can download init identification CSV.")

    csv_path = Path(settings.MEDIA_ROOT) / caiduser.workgroup.name / "init_identification.csv"
    return _download_identification_csv(
        csv_path,
        f"init_identification_workgroup_{caiduser.workgroup.id}.csv",
        "Init identification CSV does not exist yet.",
    )


@login_required
def download_run_identification_csv(request):
    """Download the latest workgroup run identification CSV."""
    caiduser = request.user.caiduser
    if not caiduser.workgroup_admin:
        return HttpResponseNotAllowed("Only workgroup admins can download run identification CSV.")

    reid_runs_dir = Path(settings.MEDIA_ROOT) / caiduser.workgroup.name / "reid_runs"
    candidates = list(reid_runs_dir.glob("*/identification_metadata.csv")) if reid_runs_dir.exists() else []
    csv_path = max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.parent.name)) if candidates else None
    return _download_identification_csv(
        csv_path,
        f"run_identification_workgroup_{caiduser.workgroup.id}.csv",
        "Run identification CSV does not exist yet.",
    )


def _download_identification_csv(csv_path: Path | None, filename: str, missing_message: str) -> HttpResponse:
    if csv_path is None or not csv_path.exists():
        return HttpResponse(missing_message, content_type="text/plain", status=404)
    return FileResponse(open(csv_path, "rb"), as_attachment=True, filename=filename, content_type="text/csv")


def _celery_progress_payload(task_id: str, default_message: str) -> dict | None:
    if not task_id:
        return None
    try:
        task = AsyncResult(task_id)
        state = task.state
        info = task.info
        if state == "PROGRESS" and isinstance(info, dict):
            raw_percent = info.get("percent")
            percent = max(0, min(int(raw_percent), 99)) if raw_percent is not None else None
            return {
                "state": state,
                "percent": percent,
                "stage": str(info.get("stage", "")),
                "message": str(info.get("message", default_message)),
            }
        if state == "SUCCESS" and isinstance(info, dict) and info.get("status") == "ERROR":
            return {
                "state": state,
                "percent": None,
                "stage": "failed",
                "message": "Identification failed",
            }
        if state == "SUCCESS":
            return {
                "state": state,
                "percent": 99,
                "stage": "finalize",
                "message": "Finalizing identification results",
            }
        return {
            "state": state,
            "percent": None,
            "stage": "queued" if state == "PENDING" else "starting",
            "message": "Queued for identification" if state == "PENDING" else default_message,
        }
    except Exception:
        logger.warning("Could not read identification progress for task %s", task_id, exc_info=True)
        return None


def _identification_task_fields(operation: str) -> dict:
    if operation == "init":
        return {
            "status": "identification_init_status",
            "at": "identification_init_at",
            "message": "identification_init_message",
            "task_id": "identification_scheduled_init_task_id",
            "eta": "identification_scheduled_init_eta",
            "label": "Init identification",
        }
    return {
        "status": "identification_reid_status",
        "at": "identification_reid_at",
        "message": "identification_reid_message",
        "task_id": "identification_scheduled_run_task_id",
        "eta": "identification_scheduled_run_eta",
        "label": "Compare with identity database",
    }


def _identification_task_state(task_id: str | None) -> str | None:
    if not task_id:
        return None
    try:
        return AsyncResult(task_id).state
    except Exception:
        logger.warning("Could not read identification task state for task %s", task_id, exc_info=True)
        return None


def _identification_task_info(task_id: str | None):
    if not task_id:
        return None
    try:
        return AsyncResult(task_id).info
    except Exception:
        logger.warning("Could not read identification task info for task %s", task_id, exc_info=True)
        return None


def _reconcile_identification_task_status(workgroup: WorkGroup, operation: str) -> None:
    fields = _identification_task_fields(operation)
    status = getattr(workgroup, fields["status"])
    task_id = getattr(workgroup, fields["task_id"])
    if status not in {"Processing", "Scheduled"} or not task_id:
        return

    task_state = _identification_task_state(task_id)
    if task_state not in {"SUCCESS", "FAILURE", "REVOKED"}:
        return

    now_value = django.utils.timezone.now()
    task_info = _identification_task_info(task_id) if task_state == "SUCCESS" else None
    task_returned_error = isinstance(task_info, dict) and task_info.get("status") == "ERROR"

    if task_state == "SUCCESS" and not task_returned_error:
        next_status = "Finished"
        message = (
            f"{fields['label']} worker task ended with Celery state SUCCESS at "
            f"{now_value:%Y-%m-%d %H:%M}. Dashboard status was reconciled automatically."
        )
    elif task_state == "REVOKED":
        next_status = "Not initiated"
        message = (
            f"{fields['label']} worker task was revoked at {now_value:%Y-%m-%d %H:%M}. "
            "Dashboard status was reconciled automatically."
        )
    else:
        next_status = "Failed"
        error_message = ""
        if task_returned_error and isinstance(task_info, dict):
            error_message = f" Worker returned: {task_info.get('error', 'ERROR')}."
        message = (
            f"{fields['label']} worker task ended with Celery state {task_state} at "
            f"{now_value:%Y-%m-%d %H:%M}.{error_message} Check API callback and worker logs."
        )

    setattr(workgroup, fields["status"], next_status)
    setattr(workgroup, fields["at"], now_value)
    setattr(workgroup, fields["message"], message)
    setattr(workgroup, fields["task_id"], None)
    setattr(workgroup, fields["eta"], None)
    workgroup.save(
        update_fields=[
            fields["status"],
            fields["at"],
            fields["message"],
            fields["task_id"],
            fields["eta"],
        ]
    )


def _workgroup_identification_progress(workgroup: WorkGroup, operation: str) -> dict:
    _reconcile_identification_task_status(workgroup, operation)
    if operation == "init":
        status = workgroup.identification_init_status
        message = workgroup.identification_init_message
        task_id = workgroup.identification_scheduled_init_task_id
        eta = workgroup.identification_scheduled_init_eta
        started_at = workgroup.identification_init_at if status == "Processing" else None
        default_message = "Initializing identification database"
    else:
        status = workgroup.identification_reid_status
        message = workgroup.identification_reid_message
        task_id = workgroup.identification_scheduled_run_task_id
        eta = workgroup.identification_scheduled_run_eta
        started_at = workgroup.identification_reid_at if status == "Processing" else None
        default_message = "Generating identification suggestions"

    progress = None
    task_state = _identification_task_state(task_id) if task_id else None
    if status in {"Processing", "Scheduled"}:
        progress = _celery_progress_payload(task_id, message or default_message)
        if progress is None:
            progress = {
                "state": "PENDING",
                "percent": None,
                "stage": "scheduled" if status == "Scheduled" else "starting",
                "message": message or default_message,
            }

    return {
        "status": status,
        "message": message,
        "task_id": task_id or "",
        "eta": eta.isoformat() if eta else None,
        "started_at": started_at.isoformat() if started_at else None,
        "task_state": task_state,
        "progress": progress,
    }


@login_required
def identification_progress_api(request):
    """Return initialization and identification progress for the current user's workgroup."""
    from .identification_refresh import dashboard_progress

    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        return JsonResponse({"error": "No workgroup assigned."}, status=400)
    if request.GET.get("scope") == "refresh":
        _reconcile_identification_task_status(workgroup, "init")
        _reconcile_identification_task_status(workgroup, "run")
        return JsonResponse(
            {
                "refresh": dashboard_progress(workgroup.pk),
                "identification_tasks": {
                    "init": workgroup.identification_init_status,
                    "run": workgroup.identification_reid_status,
                },
            }
        )
    return JsonResponse(
        {
            "init": _workgroup_identification_progress(workgroup, "init"),
            "run": _workgroup_identification_progress(workgroup, "run"),
        }
    )


@login_required
@require_POST
def clear_identity_suggestions_view(request):
    """Delete the entire identity suggestion queue for the current workgroup."""
    caiduser = request.user.caiduser
    workgroup = caiduser.workgroup
    if workgroup is None:
        return HttpResponseNotAllowed("No workgroup assigned.")
    if not caiduser.workgroup_admin:
        return HttpResponseNotAllowed("Only workgroup admins can clear identity suggestions.")

    queue_qs = MediafilesForIdentification.objects.filter(observation__mediafile__parent__owner__workgroup=workgroup)
    deleted_queue_count = queue_qs.count()
    deleted_suggestion_count = models.MediafileIdentificationSuggestion.objects.filter(
        for_identification__in=queue_qs
    ).count()
    queue_qs.delete()

    messages.success(
        request,
        f"Deleted identification queue for {deleted_queue_count} observations and "
        + f"{deleted_suggestion_count} suggestions in workgroup {workgroup.name}.",
    )
    logger.info(
        "Deleted identification queue for workgroup %s by user %s: mediafiles=%s suggestions=%s",
        workgroup.id,
        request.user.username,
        deleted_queue_count,
        deleted_suggestion_count,
    )
    return redirect("caidapp:dash_identities")


def paginate_queryset(queryset, request):
    """Paginate a queryset and return page context."""
    order_by = uploaded_archive_get_order_by(request)
    annotations = _uploads_general_order_annotation()
    order_field = order_by.lstrip("-")
    if order_field in annotations:
        queryset = queryset.annotate(**{order_field: annotations[order_field]})
    queryset = queryset.select_related("owner__workgroup", "taxon_for_identification", "locality_at_upload_object")
    queryset = queryset.order_by(order_by, "pk")

    records_per_page = get_item_number_uploaded_archives(request)
    paginator = Paginator(queryset, per_page=records_per_page)
    _, _, page_context = _prepare_page(paginator, request=request)

    archives = list(page_context["page_obj"])
    member = request.user.caiduser
    views_uploads.prepare_upload_card_summaries(archives, member)
    for uploadedarchive in archives:
        uploadedarchive.update_status()
    if archives and can_send_taxon_archive(member):
        ready = set(
            models.get_taxon_archives_ready_for_identification(member)
            .filter(pk__in=[archive.pk for archive in archives])
            .values_list("pk", flat=True)
        )
        for archive in archives:
            archive._card_ready_for_identification = archive.pk in ready

    return page_context


def _uploads_general_order_annotation():
    # for UploadedArchive.objects.annotate()
    return dict(
        mediafile_count=Count("mediafile", distinct=True),  # Count of all related MediaFiles
        mediafile_count_with_taxon=Count(
            "mediafile",
            filter=Q(mediafile__observations__taxon=F("taxon_for_identification")),
            distinct=True,
        ),  # Count of MediaFiles with a specific taxon
        earliest_mediafile_captured_at=Min("mediafile__captured_at"),  # Earliest capture date
    )


def _taxon_workflow_queues(caiduser, *, include_send_to_identification=True):
    """Return the taxon workflow queues in recommendation order."""
    yield "annotate_missing_taxa", models.get_mediafiles_with_missing_taxon(caiduser)
    yield "verify_taxa", models.get_mediafiles_with_missing_verification(caiduser)
    if include_send_to_identification:
        yield "send_to_identification", models.get_taxon_archives_ready_for_identification(caiduser)


def _taxon_workflow_state(caiduser) -> dict:
    counts = {action: queue.count() for action, queue in _taxon_workflow_queues(caiduser)}
    return {
        "missing_taxa_count": counts["annotate_missing_taxa"],
        "missing_verification_count": counts["verify_taxa"],
        "ready_for_identification_count": counts["send_to_identification"],
        "next_action": next((action for action, count in counts.items() if count), "upload_species"),
    }


def _home_next_step(caiduser, *, refresh_scheduled=False) -> dict | None:
    """Suggest a task only when the corresponding workflow and edit rights are enabled."""
    can_identify = caiduser.workgroup_id and caiduser.show_reid and caiduser.can_edit("identity")
    if caiduser.show_taxon_classification and caiduser.can_edit("taxon"):
        actions = {
            "annotate_missing_taxa": ("Annotate missing taxa", "missing_taxon_annotation", "", "media file"),
            "verify_taxa": (
                "Verify taxa",
                "verify_taxa",
                "",
                "media file",
            ),
            "send_to_identification": ("Send to identification", "uploads_ready_for_identification", "", "upload"),
        }
        for action, queue in _taxon_workflow_queues(
            caiduser, include_send_to_identification=can_identify and caiduser.can_edit("other")
        ):
            count = queue.count()
            if count:
                label, route, query, unit = actions[action]
                return {"label": label, "url": reverse(f"caidapp:{route}") + query, "count": count, "unit": unit}

    if not can_identify:
        return None

    workgroup = caiduser.workgroup
    pending_mediafiles = models.get_mediafiles_with_missing_identity(caiduser)
    pending = pending_mediafiles.aggregate(total=Count("pk"), images=Count("pk", filter=Q(media_type="image")))
    pending_count = pending["total"]
    manual_identification = {
        "label": "Manual identification",
        "url": reverse("caidapp:manual_identification"),
        "count": pending_count,
        "unit": "media file",
    }
    if pending_count:
        identified = models.filter_observations_for_identification(
            AnimalObservation.objects.filter(
                mediafile__parent__owner__workgroup=workgroup,
                mediafile__parent__is_for_identification=True,
                mediafile__parent__import_finished=True,
            ),
            workgroup=workgroup,
            require_identity=True,
        )
        if not identified.exists():
            return manual_identification

    confirmation_count = models.get_pending_identification_reviews(workgroup).count()
    if confirmation_count:
        return {
            "label": "Confirm identification",
            "count": confirmation_count,
            "unit": "observation",
            "url": reverse("caidapp:get_individual_identity"),
        }

    if not pending_count:
        return None
    if not user_can_manage_identification(caiduser.user) or not pending["images"]:
        return manual_identification

    from . import embedding_runs, identification_refresh

    runs = models.IdentificationRunStatistic.objects.filter(workgroup=workgroup, finished_at__isnull=True)
    refreshes = models.TaskRun.objects.filter(workgroup=workgroup, kind=identification_refresh.KIND).exclude(
        status__in=embedding_runs.TERMINAL
    )
    if refresh_scheduled or runs.order_by().values("pk").union(refreshes.order_by().values("pk"), all=True).exists():
        return None

    if workgroup.identification_model_is_initialized():
        return {"label": "Run identification", "url": reverse("caidapp:pre_identify")}
    can_initialize = (
        workgroup.identification_model_id
        and workgroup.mediafiles_for_train_or_init_identification().filter(media_type="image").exists()
    )
    return {
        "label": "Init identification" if can_initialize else "Set up identification",
        "url": reverse("caidapp:dash_identities"),
    }


def sample_data(request):
    """Sample data."""
    # TODO do we need page with sample data from our database? Maybe a link to public dataset would be enough?
    sample_data_collection = ArchiveCollection.objects.filter(name="sample_data").first()
    return render(
        request,
        "caidapp/sample_data.html",
        {"sample_data_collection": sample_data_collection},
    )


@require_POST
def logout_view(request):
    """Logout from the application."""
    logout(request)
    # Redirect to a success page.
    return redirect("caidapp:index")


# TODO remove?
# @login_required
# def individual_identities(request):
#     """List of individual identities."""
#     individual_identities = (
#         IndividualIdentity.objects.filter(
#             Q(owner_workgroup=request.user.caiduser.workgroup) & ~Q(name="nan")
#         )
#         .all()
#         .order_by("-name")
#     )
#
#     records_per_page = 24
#     paginator = Paginator(individual_identities, per_page=records_per_page)
#     _, _, page_context = _prepare_page(paginator, request=request)
#
#     return render(
#         request,
#         "caidapp/individual_identities.html",
#         {**page_context, "workgroup": request.user.caiduser.workgroup},
#     )


def _identity_workspace_queryset(member):
    """Scope private identity records to the active workgroup or personal collection."""
    identities = IndividualIdentity.objects.filter(owner_workgroup=member.workgroup)
    if member.workgroup_id is None:
        personal_observations = AnimalObservation.objects.filter(
            identity_id=OuterRef("pk"), mediafile__parent__owner=member
        )
        identities = identities.filter(Q(updated_by=member) | Q(Exists(personal_observations)))
    return identities


class IdentityListView(LoginRequiredMixin, ListView):
    model = IndividualIdentity
    template_name = "caidapp/individual_identities.html"
    context_object_name = "individual_identities"
    paginate_by = 24
    title = "Identities"
    # order by
    ordering = ["-name"]

    def _get_selected_identities(self):
        """Return selected identities limited to the current user's workgroup."""
        selected_ids = []
        for raw_id in self.request.POST.getlist("selected_identity_ids"):
            try:
                selected_ids.append(int(raw_id))
            except (TypeError, ValueError):
                continue
        return _annotate_identity_mediafile_stats(
            _identity_workspace_queryset(self.request.user.caiduser).filter(pk__in=selected_ids)
        ).order_by("name", "id")

    @transaction.atomic
    def post(self, request, *args, **kwargs):
        """Handle bulk identity actions from list and card views."""
        action = request.POST.get("bulk_action")
        if action in {"confirm_delete", "delete_selected"} and not request.user.caiduser.can_edit("identity"):
            raise PermissionDenied
        selected_identities = self._get_selected_identities()
        selected_ids = list(selected_identities.values_list("id", flat=True))
        if not selected_ids:
            messages.warning(request, "Select at least one identity.")
            return redirect(request.get_full_path())

        if action == "open_sequences":
            query_string = urllib.parse.urlencode({"identities": selected_ids}, doseq=True)
            return redirect(f"{reverse('caidapp:observations')}?{query_string}")

        if action in {"confirm_delete", "delete_selected"}:
            identities = _identity_workspace_queryset(request.user.caiduser).filter(pk__in=selected_ids).order_by("pk")
            assignments = AnimalObservation.objects.filter(identity_id__in=selected_ids).order_by("pk")
            if action == "delete_selected":
                identities = identities.select_for_update(of=("self",))
                assignments = assignments.select_for_update()
            records = list(identities.values_list("pk", "name"))
            assignments = list(assignments.values_list("pk", "identity_id"))
            scope = bulk_review.review_scope(request, "identities", records, assignments)
        if action == "confirm_delete":
            cancel_url = request.POST.get("cancel_url")
            if not cancel_url or not url_has_allowed_host_and_scheme(
                cancel_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
            ):
                cancel_url = request.get_full_path()
            return render(
                request,
                "caidapp/individual_identities_bulk_delete_confirm.html",
                {
                    "delete_review": bulk_review.SIGNER.sign(scope),
                    "assignment_count": len(assignments),
                    "identities": selected_identities,
                    "selected_identity_ids": selected_ids,
                    "return_url": request.get_full_path(),
                    "cancel_url": cancel_url,
                },
            )

        if action == "delete_selected" and request.POST.get("confirm_delete") == "yes":
            if not bulk_review.confirmed(request, scope):
                return bulk_review.stale_review(request)
            deleted_count = len(selected_ids)
            selected_identities.delete()
            messages.success(request, f"Deleted {deleted_count} identities.")
            return_url = request.POST.get("return_url")
            if not return_url or not url_has_allowed_host_and_scheme(
                return_url,
                allowed_hosts={request.get_host()},
                require_https=request.is_secure(),
            ):
                return redirect(reverse("caidapp:individual_identities"))

            parsed_url = urllib.parse.urlsplit(return_url)
            query_params = [
                (key, value)
                for key, value in urllib.parse.parse_qsl(parsed_url.query, keep_blank_values=True)
                if key != "page"
            ]
            query_params.append(("page", "1"))
            return_url = urllib.parse.urlunsplit(parsed_url._replace(query=urllib.parse.urlencode(query_params)))
            return redirect(return_url)

        messages.warning(request, "Choose a bulk action.")
        return redirect(request.get_full_path())

    def get_queryset(self):
        """Get queryset for the view."""
        class_prefix = "identities_" + self.request.GET.get("view", "cards")

        self.paginate_by = _get_identity_records_per_page(self.request, class_prefix, default=24)
        qs = _identity_workspace_queryset(self.request.user.caiduser).exclude(name="nan")
        qs = _annotate_identity_mediafile_stats(qs)

        self.filterset = filters.IndividualIdentityFilter(self.request.GET, queryset=qs)
        qs = self.filterset.qs

        sort, direction = _get_identity_sort_and_direction(self.request, class_prefix)
        order_by = sort if direction == "asc" else f"-{sort}"
        logger.debug(f"Sorting identities by {order_by}")
        qs = qs.order_by(order_by, "id")
        return qs

    def get_template_names(self):
        """Get template names based on view type."""
        view_type = self.request.GET.get("view", "cards")
        if view_type == "cards":
            return ["caidapp/individual_identities.html"]
        else:
            return ["caidapp/individual_identities_list.html"]

    def get_context_data(self, **kwargs):
        """Get context data for the template."""
        context = super().get_context_data(**kwargs)
        context["filter"] = self.filterset
        context["list_display"] = []
        class_prefix = "identities_" + self.request.GET.get("view", "cards")
        context["sort_key"] = self.request.session.get(f"sort_{class_prefix}", "name")
        context["sort_direction"] = self.request.session.get(f"dir_{class_prefix}", "asc")
        context["sort_options"] = IDENTITY_SORT_FIELDS
        context["sort_label"] = IDENTITY_SORT_FIELDS[context["sort_key"]]
        context["view_mode"] = "cards" if class_prefix == "identities_cards" else "list"
        chips = []
        for field in self.filterset.form:
            if field.name == "search":
                continue
            if getattr(field.field, "empty_label", None) == "---------":
                field.field.empty_label = "Any"
            keys = {
                "mediafile_count": ("mediafile_count_min", "mediafile_count_max"),
                "last_seen": ("last_seen_min", "last_seen_max"),
            }.get(field.name, (field.name,))
            if not any(self.request.GET.get(key) not in (None, "", "unknown") for key in keys):
                continue
            remaining = self.request.GET.copy()
            for key in (*keys, "page"):
                remaining.pop(key, None)
            chips.append((field.label, remaining))
        context["identity_filter_chips"] = chips
        context["has_active_identity_filters"] = bool(chips)
        member = self.request.user.caiduser
        context["can_open_identity_sequences"] = member.can_edit("other")
        context["can_edit_identities"] = member.can_edit("identity")
        context["can_select_identities"] = context["can_open_identity_sequences"] or context["can_edit_identities"]
        if context["view_mode"] == "cards":
            from .services.media_previews import static_card_preview_filter

            identities = list(context["page_obj"])
            covers = (
                AnimalObservation.objects.filter(
                    static_card_preview_filter("mediafile__"),
                    identity_id=OuterRef("pk"),
                    is_no_detection_placeholder=False,
                )
                .order_by("-identity_is_representative", "-mediafile__captured_at", "-mediafile_id")
                .values("mediafile_id")[:1]
            )
            cover_ids = dict(
                IndividualIdentity.objects.filter(pk__in=[identity.pk for identity in identities])
                .annotate(catalog_cover_id=Subquery(covers))
                .values_list("pk", "catalog_cover_id")
            )
            previews = MediaFile.objects.in_bulk([pk for pk in cover_ids.values() if pk is not None])
            for identity in identities:
                cover = previews.get(cover_ids.get(identity.pk))
                identity.catalog_image = cover.card_image if cover else None
        context["per_page_options"] = IDENTITY_PER_PAGE_OPTIONS
        context["records_per_page"] = self.paginate_by
        context = add_querystring_to_context(self.request, context)
        return context


def _lock_identity_pedigree(workgroup_id):
    """Serialize pedigree writes in a workgroup until the transaction commits."""
    if workgroup_id is not None:
        WorkGroup.objects.select_for_update(no_key=True).only("id").get(pk=workgroup_id)


def _identity_return_url(request):
    """Return a permitted navigation destination for the identity workspace."""
    next_url = request.POST.get("next") or request.GET.get("next")
    if next_url and url_has_allowed_host_and_scheme(
        next_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
    ):
        return next_url
    return reverse("caidapp:individual_identities")


def _identity_detail_context(request, identity):
    """Collect observation-based summary data and a small gallery for an identity."""
    mediafiles = MediaFile.objects.for_user(request.user.caiduser).filter(observations__identity=identity).distinct()
    references = (
        MediaFile.objects.for_user(request.user.caiduser)
        .filter(observations__identity=identity, observations__identity_is_representative=True)
        .distinct()
    )
    observations = AnimalObservation.objects.filter(identity=identity, mediafile__in=mediafiles)
    localities = (
        Locality.objects.filter(mediafiles__in=mediafiles)
        .annotate(identity_media_count=Count("mediafiles", filter=Q(mediafiles__in=mediafiles), distinct=True))
        .order_by("-identity_media_count", "name", "pk")
    )
    mediafiles_count = mediafiles.count()
    reference_count = references.count()
    detail_url = reverse("caidapp:individual_identity_detail", args=[identity.pk])
    parent_ids = {identity.mother_id, identity.father_id} - {None}
    parents = _identity_workspace_queryset(request.user.caiduser).in_bulk(parent_ids)
    return {
        "individual_identity": identity,
        "mother": parents.get(identity.mother_id),
        "father": parents.get(identity.father_id),
        "mediafiles_count": mediafiles_count,
        "observations_count": observations.count(),
        "sequences_count": mediafiles.exclude(sequence_id=None).values("sequence_id").distinct().count(),
        "reference_count": reference_count,
        "last_seen": mediafiles.aggregate(last=Max("captured_at"))["last"],
        "localities": localities,
        "mediafiles": (references if reference_count else mediafiles).order_by("-captured_at", "-pk")[:6],
        "mediafiles_url": reverse("caidapp:individual_identity_mediafiles", args=[identity.pk]),
        "detail_url": detail_url,
        "return_url": _identity_return_url(request),
        "can_edit_identity": request.user.caiduser.can_edit("identity"),
    }


@login_required
def individual_identity_detail(request, pk):
    """Show an identity and its observation-linked records within the active workgroup."""
    identity = get_object_or_404(_identity_workspace_queryset(request.user.caiduser), pk=pk)
    return render(request, "caidapp/individual_identity_detail.html", _identity_detail_context(request, identity))


@login_required
@transaction.atomic
def individual_identity_create(request):
    """Create new individual_identity."""
    workgroup = request.user.caiduser.workgroup
    if request.method == "POST":
        _lock_identity_pedigree(request.user.caiduser.workgroup_id)
        form = IndividualIdentityForm(request.POST, workgroup=workgroup)
        if form.is_valid():
            individual_identity = form.save(commit=False)
            individual_identity.updated_by = request.user.caiduser
            individual_identity.save()
            next_url = _identity_return_url(request)
            next_url = _append_created_selection_to_next_url(
                request, next_url, "created_identity_id", individual_identity.id
            )
            return redirect(next_url)
    else:
        form = IndividualIdentityForm(workgroup=workgroup)
    return render(
        request,
        "caidapp/individual_identity_edit.html",
        {
            "form": form,
            "return_url": _identity_return_url(request),
            "can_edit_identity": request.user.caiduser.can_edit("identity"),
        },
    )


class IndividualIdentityUpdateView(LoginRequiredMixin, UpdateView):
    """Update individual identity."""

    model = IndividualIdentity
    form_class = IndividualIdentityForm
    template_name = "caidapp/individual_identity_edit.html"
    context_object_name = "individual_identity"

    @transaction.atomic
    def post(self, request, *args, **kwargs):
        """Lock the workgroup pedigree before applying changes to an identity."""
        _lock_identity_pedigree(request.user.caiduser.workgroup_id)
        return super().post(request, *args, **kwargs)

    def get_queryset(self):
        """Get queryset for the view."""
        return _identity_workspace_queryset(self.request.user.caiduser)

    def get_context_data(self, **kwargs):
        """Show the same collection summary as the identity overview."""
        context = super().get_context_data(**kwargs)
        context.update(_identity_detail_context(self.request, self.object))
        return context

    def get_success_url(self):
        """Return to the originating page when possible."""
        next_url = self.request.GET.get("next") or self.request.POST.get("next")
        if next_url and url_has_allowed_host_and_scheme(
            next_url,
            allowed_hosts={self.request.get_host()},
            require_https=self.request.is_secure(),
        ):
            return next_url
        return reverse_lazy("caidapp:individual_identities")

    # validation
    def form_valid(self, form):
        """Set updated_by before saving."""
        form.instance.updated_by = self.request.user.caiduser
        return super().form_valid(form)


@login_required
@record_review.reviewed_action
def delete_individual_identity(request, individual_identity_id):
    """Review and delete an identity."""
    identities = _identity_workspace_queryset(request.user.caiduser)
    identity = get_object_or_404(record_review.writable(request, identities, "identity"), pk=individual_identity_id)
    assignments = record_review.rows(
        request, models.AnimalObservation.objects.filter(identity=identity), "mediafile_id", permission="identity"
    )
    children = record_review.rows(
        request, IndividualIdentity.objects.filter(Q(mother=identity) | Q(father=identity)), permission="identity"
    )
    response = record_review.review(
        request,
        identity,
        "Delete identity",
        reverse("caidapp:individual_identities"),
        (identity.pk, identity.name, assignments, children),
        [("Observation assignments", len(assignments)), ("Parent links", len(children))],
        name=identity.name,
        observation_ids=[row[0] for row in assignments],
        detail="Observations will become unassigned. Media files and other identities stay intact.",
    )
    if response is not None:
        return response
    identity.delete()
    messages.success(request, "Identity deleted. Observations were kept.")
    return redirect("caidapp:individual_identities")


# from cruds_adminlte.crud import CRUDView
#
# class IndividualIdentityCRUDView(CRUDView):
#     model = IndividualIdentity
# form = IndividualIdentityForm
# template_name = "caidapp/update_form.html"
# list_template_name = "caidapp/individual_identities.html"
# list_context = {"workgroup": request.user.caiduser.workgroup}
# list_paginate_by = 24
# list_order_by = "-name"
# list_queryset = lambda self, request: IndividualIdentity.objects.filter(
#     Q(owner_workgroup=request.user.caiduser.workgroup) & ~Q(name="nan")
# ).annotate(
#     mediafile_count=Count("mediafile"),
#     representative_mediafile_count=Count("mediafile", filter=Q(mediafile__identity_is_representative=True)),
#     locality_count=Count("mediafile__locality", distinct=True),
# )
# list_order_by = "-name"


@login_required
def get_individual_identity_zoomed_by_identity(request, foridentification_id: int, identity_id: int):
    """Show detail by identity."""
    foridentifications = _review_items(request)
    foridentification = get_object_or_404(
        foridentifications.select_related("observation__mediafile"), pk=foridentification_id
    )
    review_context = _review_context(request, foridentification)
    identity = get_object_or_404(IndividualIdentity, pk=identity_id, owner_workgroup=request.user.caiduser.workgroup)
    top_mediafile = (
        identity.observation_mediafiles()
        .filter(
            parent__owner__workgroup=request.user.caiduser.workgroup,
            observations__identity=identity,
            observations__identity_is_representative=True,
        )
        .first()
    )
    reference = (
        top_mediafile.observations.filter(identity=identity, identity_is_representative=True).order_by("pk").first()
        if top_mediafile
        else None
    )
    return render(
        request,
        "caidapp/get_individual_identity_zoomed.html",
        {
            "foridentification": foridentification,
            **review_context,
            "top_mediafile": top_mediafile,
            "top_identity": identity,
            "top_name": identity.name,
            "top_score": None,
            "reference_bbox": _identification_bbox(reference, top_mediafile),
        },
    )


@login_required
def get_individual_identity_zoomed_paired_points(request, foridentification_id: int, reid_suggestion_id: int):
    """Show detail with paired points."""
    return get_individual_identity_zoomed(request, foridentification_id, reid_suggestion_id, points=True)


@login_required
def get_individual_identity_zoomed(request, foridentification_id: int, reid_suggestion_id: int, points=False):
    """Show and update media file."""
    foridentifications = _review_items(request)
    foridentification = get_object_or_404(
        foridentifications.select_related("observation__mediafile"), pk=foridentification_id
    )
    review_context = _review_context(request, foridentification)
    if not review_context["review_is_current"]:
        raise Http404("The saved identification result is stale.")
    reid_suggestion = get_object_or_404(
        _review_suggestions(request, foridentification).select_related(
            "mediafile", "identity", "reference_observation"
        ),
        pk=reid_suggestion_id,
    )
    top_mediafile = reid_suggestion.mediafile
    top_name = reid_suggestion.identity.name
    top_score = reid_suggestion.score
    paired_points = reid_suggestion.paired_points
    html_img_src = None
    if points and paired_points:
        from PIL import Image

        from . import gui_tools

        pth0 = Path(settings.MEDIA_ROOT) / str(foridentification.mediafile.mediafile.name).replace(
            "/images/", "/masked_images/"
        )
        if foridentification.mediafile.media_type == "video":
            pth0 = pth0.with_suffix(".jpg")
        pth1 = Path(settings.MEDIA_ROOT) / str(top_mediafile.mediafile.name).replace("/images/", "/masked_images/")
        if top_mediafile.media_type == "video":
            pth1 = pth1.with_suffix(".jpg")
        if len(reid_suggestion.feature_images) == 2:
            pth0, pth1 = (Path(settings.MEDIA_ROOT) / image for image in reid_suggestion.feature_images)
        try:
            with Image.open(pth0) as query_image, Image.open(pth1) as reference_image:
                # Match the coordinate system used by the saved paired points.
                query_resized = query_image.resize((512, int(query_image.width * 512.0 / query_image.height)))
                reference_resized = reference_image.resize(
                    (512, int(reference_image.width * 512.0 / reference_image.height))
                )
                html_img_src = gui_tools.create_match_img_src(
                    paired_points[0],
                    paired_points[1],
                    np.array(query_resized),
                    np.array(reference_resized),
                    top_name,
                    top_name,
                ).strip("'")
        except OSError:
            logger.info("Paired point imagery unavailable for suggestion %s", reid_suggestion_id)

    template = "caidapp/get_individual_identity_zoomed.html"
    comparison_link = None
    if html_img_src:
        template = "caidapp/get_individual_identity_zoomed_paired_points.html"
        comparison_link = reverse(
            "caidapp:get_individual_identity_zoomed", args=[foridentification_id, reid_suggestion_id]
        )
    elif paired_points and not points:
        comparison_link = reverse(
            "caidapp:get_individual_identity_zoomed_paired_points", args=[foridentification_id, reid_suggestion_id]
        )
    return render(
        request,
        template,
        {
            "foridentification": foridentification,
            **review_context,
            "top_mediafile": top_mediafile,
            "top_identity": reid_suggestion.identity,
            "reference_bbox": _identification_bbox(reid_suggestion.reference_observation, top_mediafile),
            "top_score": top_score,
            "top_name": top_name,
            "html_img_src": html_img_src,
            "matched_points_unavailable": points and html_img_src is None,
            "comparison_link": comparison_link,
        },
    )


def _identification_queue(workgroup):
    """Order pending reviews by their strongest suggestion, with unscored items last."""
    return (
        models.get_pending_identification_reviews(workgroup)
        .annotate(max_score=Max("top_mediafiles__score"))
        .order_by(F("max_score").desc(nulls_last=True), "pk")
    )


@login_required
def not_identified_mediafiles(request):
    """List pending observation reviews in match-score order."""
    member = request.user.caiduser
    reviews = _identification_queue(member.workgroup).select_related(
        "observation__mediafile__parent", "observation__mediafile__locality", "observation__taxon"
    )
    page = Paginator(reviews, 24).get_page(request.GET.get("page"))
    for item in page:
        item.preview_bbox = _identification_bbox(item.observation, item.mediafile)
    return render(
        request,
        "caidapp/not_identified_mediafiles.html",
        {
            "page_obj": page,
            "workgroup": member.workgroup,
            "can_confirm": member.can_edit("identity"),
            "can_edit_media": member.can_edit("other"),
        },
    )


def get_best_representative_mediafiles(identity, orientation=None, max_count=5) -> list[MediaFile]:
    """Prefer references of the same orientation within the identity's workgroup."""
    mediafiles = identity.observation_mediafiles().filter(parent__owner__workgroup=identity.owner_workgroup)
    representative = {"observations__identity": identity, "observations__identity_is_representative": True}
    for candidates in (
        mediafiles.filter(**representative, observations__orientation=orientation),
        mediafiles.filter(**representative),
        mediafiles,
    ):
        selected = list(candidates.distinct().order_by("-captured_at", "pk")[:max_count])
        if selected:
            return selected
    return []


def _review_items(request):
    """Return pending reviews for the request's workgroup."""
    return models.get_pending_identification_reviews(request.user.caiduser.workgroup)


def _review_suggestions(request, item):
    """Use only live suggestions and references in the review workgroup."""
    group_id = request.user.caiduser.workgroup_id
    return item.top_mediafiles.filter(
        Q(reference_observation__isnull=True)
        | Q(
            reference_observation__identity_id=F("identity_id"),
            reference_observation__is_no_detection_placeholder=False,
        ),
        identity__owner_workgroup_id=group_id,
        mediafile__parent__owner__workgroup_id=group_id,
    )


def _review_state(item, observation, workgroup):
    """Capture saved annotation and result state without opening any media files."""
    return [
        item.pk,
        input_version(observation, item.mediafile),
        model_version(workgroup.identification_model),
        str(item.generated_at),
        list(item.top_mediafiles.order_by("pk").values_list("pk", flat=True)),
    ]


def _review_is_current(item, observation, workgroup):
    """Check the result against the current observation and selected model."""
    return (not item.input_version or item.input_version == input_version(observation, item.mediafile)) and (
        not item.model_version or item.model_version == model_version(workgroup.identification_model)
    )


def _review_return_url(request, value):
    """Allow local return navigation only."""
    if (
        value
        and value.startswith("/")
        and not value.startswith("//")
        and url_has_allowed_host_and_scheme(value, allowed_hosts=set(), require_https=request.is_secure())
    ):
        return value
    return ""


def _review_context(request, item, observation=None, return_url=""):
    """Keep the same confirmation state across cards and zoom links."""
    if observation is None:
        observation = item.observation
    workgroup = request.user.caiduser.workgroup
    current = _review_is_current(item, observation, workgroup)
    token = request.GET.get("review")
    if not current:
        token = None
    if token:
        review = _load_review(token, workgroup.pk)
        if review is None or review["state"] != _review_state(item, observation, workgroup):
            raise Http404("This review changed. Reopen the saved suggestions.")
        return_url = _review_return_url(request, review["next"])
    elif current:
        token = signing.dumps(
            {"state": _review_state(item, observation, workgroup), "workgroup_id": workgroup.pk, "next": return_url},
            salt="identification-review",
        )
    queue_url = reverse("caidapp:not_identified_mediafiles")
    queue_page = request.GET.get("queue_page", "")
    query_params = {"review": token} if token else {}
    if queue_page.isascii() and queue_page.isdecimal():
        query_params["queue_page"] = queue_page
        queue_url += "?" + urllib.parse.urlencode({"page": queue_page})
    return {
        "target_observation": observation,
        "review_bbox": _identification_bbox(observation, item.mediafile),
        "review_is_current": current,
        "review_token": token,
        "review_return_url": return_url,
        "review_query": "?" + urllib.parse.urlencode(query_params) if query_params else "",
        "queue_url": queue_url,
        "can_confirm": request.user.caiduser.can_edit("identity"),
    }


def _identification_bbox(observation, mediafile):
    """Return normalized overlay coordinates for an image observation."""
    if observation is None or mediafile.media_type != "image":
        return None
    x, y, width, height = (
        observation.bbox_x_center,
        observation.bbox_y_center,
        observation.bbox_width,
        observation.bbox_height,
    )
    if any(value is None or not math.isfinite(value) for value in (x, y, width, height)) or min(width, height) <= 0:
        return None
    return [format(value, ".8f") for value in (x - width / 2, y - height / 2, width, height)]


def _load_review(token, workgroup_id):
    """Read a confirmation token issued by a review page."""
    try:
        review = signing.loads(token, salt="identification-review", max_age=86400)
    except signing.BadSignature:
        return None
    if review.get("workgroup_id", workgroup_id) != workgroup_id:
        return None
    return review


@login_required
def get_individual_identity_from_foridentification(
    request,
    foridentification_id: Optional[int] = None,
    media_file_id: Optional[int] = None,
    max_representative_mediafiles: int = 5,
    observation_uuid=None,
):
    """Review saved identification suggestions for a queue item or a selected observation."""
    member = request.user.caiduser
    items = _review_items(request).select_related("observation__mediafile__parent")
    direct = observation_uuid is not None
    observation = None
    return_url = ""
    if direct:
        if not member.workgroup_id:
            raise Http404
        observation = get_object_or_404(
            AnimalObservation.objects.select_related("mediafile"),
            uuid=observation_uuid,
            is_no_detection_placeholder=False,
            mediafile__media_type="image",
            mediafile__in=MediaFile.objects.for_user(member).filter(parent__owner__workgroup_id=member.workgroup_id),
        )
        detail_url = reverse("caidapp:media_file_update", args=[observation.mediafile_id])
        return_url = (
            _review_return_url(request, request.GET.get("next")) or f"{detail_url}#observation-{observation.pk}"
        )
        item = items.filter(observation=observation).first()
        if (
            item is None
            or not _review_is_current(item, observation, member.workgroup)
            or not _review_suggestions(request, item).exists()
        ):
            return message_view(
                request,
                "No saved identity suggestions are available for this observation.",
                link=reverse("caidapp:identification_information"),
                button_label="Open identification workflow",
                link_secondary=return_url,
                button_label_secondary="Back",
            )
    elif foridentification_id is not None:
        item = get_object_or_404(items, pk=foridentification_id)
    elif media_file_id is not None:
        item = _identification_queue(member.workgroup).filter(observation__mediafile_id=media_file_id).first()
    else:
        item = _identification_queue(member.workgroup).first()

    if item is None:
        return render(
            request, "caidapp/get_individual_identity.html", {"queue_url": reverse("caidapp:not_identified_mediafiles")}
        )

    context = _review_context(request, item, observation, return_url)
    observation = context["target_observation"]
    # Confirm once per identity while preserving each observation-specific comparison.
    by_identity = {}
    if context["review_is_current"]:
        matches = (
            _review_suggestions(request, item)
            .select_related("identity", "mediafile", "reference_observation")
            .order_by(F("score").desc(nulls_last=True), "pk")
        )
        for match in matches:
            if match.identity_id in by_identity:
                by_identity[match.identity_id].other_matches.append(match)
            else:
                match.other_matches = []
                by_identity[match.identity_id] = match
    suggestions = list(by_identity.values())
    for suggestion in suggestions:
        representatives = get_best_representative_mediafiles(
            suggestion.identity, orientation=observation.orientation if observation else None
        )
        suggestion.representative_mediafiles = (
            [suggestion.mediafile] + [media for media in representatives if media != suggestion.mediafile]
        )[:max_representative_mediafiles]
        suggestion.is_representative_dict = is_candidate_for_representative_mediafile(
            item.mediafile, suggestion.identity
        )

    remaining = IndividualIdentity.objects.none()
    next_item = None
    queue_count = None
    if not context["review_return_url"]:
        remaining = (
            IndividualIdentity.objects.filter(owner_workgroup=member.workgroup)
            .exclude(Q(name="nan") | Q(pk__in=[suggestion.identity_id for suggestion in suggestions]))
            .order_by("name")
        )
        queue = _identification_queue(member.workgroup)
        queue_count = queue.count()
        current_score = item.top_mediafiles.aggregate(max_score=Max("score"))["max_score"]
        if current_score is None:
            following = Q(max_score__isnull=True, pk__gt=item.pk)
        else:
            following = Q(max_score__lt=current_score) | Q(max_score=current_score, pk__gt=item.pk)
            following |= Q(max_score__isnull=True)
        next_item = queue.filter(following).first()

    return render(
        request,
        "caidapp/get_individual_identity.html",
        {
            **context,
            "foridentification": item,
            "remaining_identities": remaining,
            "reid_suggestions": suggestions,
            "next_foridentification": next_item,
            "foridentification_count": queue_count,
        },
    )


@login_required
def get_individual_identity_remaining_card_content(request, foridentification_id: int, identity_id: int):
    """Load a reference card for manual identity selection."""
    item = get_object_or_404(_review_items(request).select_related("observation__mediafile"), pk=foridentification_id)
    identity = get_object_or_404(IndividualIdentity, pk=identity_id, owner_workgroup=request.user.caiduser.workgroup)
    identity.representative_mediafiles = get_best_representative_mediafiles(identity, max_count=3)
    return render(
        request,
        "caidapp/get_individual_identity_remaining_card_content.html",
        {
            **_review_context(request, item),
            "individual_identity": identity,
            "foridentification": item,
            "is_representative_dict": is_candidate_for_representative_mediafile(item.mediafile, identity),
        },
    )


def is_candidate_for_representative_mediafile(
    mediafile: models.MediaFile,
    identity: models.IndividualIdentity,
    representative_count_coefficient: float = 5.0,
) -> dict:
    """Check if mediafile is candidate for representative mediafile.

    Args:
        # request: HttpRequest object.
        # mediafile_identification_suggestion_id: ID of the MediafileIdentificationSuggestion.
        representative_count_coefficient: The threshold is about 0.60 if this is thenumber of representative mediafiles.
    """
    # suggestion = get_object_or_404(
    #     models.MediafileIdentificationSuggestion,
    #     id=mediafile_identification_suggestion_id,
    #     mediafile__parent__owner__workgroup=request.user.caiduser.workgroup,
    # )

    orientation_score = 0.0
    animal_score = 0.0
    count_of_representative_mediafiles = identity.count_of_representative_mediafiles()

    # dr = "nic"
    debug_info = ""

    threshold = 1.0 - np.exp(-count_of_representative_mediafiles / representative_count_coefficient)  # i
    meta = mediafile.metadata_json or {}
    logger.debug(f"{mediafile.metadata_json=}")
    if "detection_results" in meta and len(meta["detection_results"]) > 0:

        debug_info += " detection_results found"
        # dr = meta["detection_results"]
        detection_results = meta["detection_results"]
        debug_info += f" detection_results (json) ={detection_results}"
        if isinstance(detection_results, str):
            # it is probably not a json, but the python string representation of a list of dicts
            import ast

            detection_results = ast.literal_eval(detection_results)
            # import json
            # detection_results = json.loads(detecion_results_in_json)

        if len(detection_results) > 0:

            first_bbox = detection_results[0]
            logger.debug(f"{first_bbox=}")
            debug_info += f" bbox={first_bbox=}, "
            if "class" in first_bbox and "confidence" in first_bbox:
                orientation_score = float(first_bbox["confidence"])
                debug_info += f" {first_bbox['confidence']=}"
            if "orientation_score" in first_bbox:
                orientation_score = float(first_bbox["orientation_score"])
                debug_info += f" {first_bbox['orientation_score']=}"

    is_candidate = ((animal_score + orientation_score) / 2.0) > threshold
    message = (
        "This is "
        + ("not " if not is_candidate else "")
        + "a candidate for representative mediafile. "
        + "Actual count of representative media files for this individuality is: "
        + str(count_of_representative_mediafiles)
        + ". Orientation score: "
        + str(orientation_score)
        + ". Animal score: "
        + str(animal_score)
        + ". Threshold: "
        + str(threshold)
        + "."
    )

    return dict(
        is_candidate=is_candidate,
        orientation_score=orientation_score,
        animal_score=animal_score,
        threshold=threshold,
        count_of_representative_mediafiles=count_of_representative_mediafiles,
        message=message,
        debug_info=debug_info,
        # detection_results=dr,
        # meta=meta
    )

    return False


@login_required
@require_POST
def remove_foridentification(request, foridentification_id: int):
    """Remove only the pending review for the selected observation."""
    item = get_object_or_404(_review_items(request), pk=foridentification_id)
    item.delete()
    return redirect("caidapp:get_individual_identity")


@login_required
@require_POST
@transaction.atomic
def set_individual_identity(request, mediafiles_for_identification_id: int, individual_identity_id: int):
    """Apply the selection to the same observation and result the reviewer saw."""
    member = request.user.caiduser
    review = _load_review(request.POST.get("review", ""), member.workgroup_id)
    review_changed = "The review changed. Reopen identification."
    items = _review_items(request)
    item = items.select_related("observation").filter(pk=mediafiles_for_identification_id).first()
    if item is None:
        # A crop edit can delete the review before the confirmation request arrives.
        if review and "workgroup_id" in review and review["state"][0] == mediafiles_for_identification_id:
            return HttpResponse(review_changed, status=409)
        raise Http404
    # Bbox edits lock the media file before changing observations or clearing results.
    mediafile = get_object_or_404(MediaFile.objects.select_for_update(), pk=item.observation.mediafile_id)
    item = items.select_for_update(of=("self",)).filter(pk=item.pk, observation__mediafile=mediafile).first()
    if item is None:
        return HttpResponse(review_changed, status=409)
    observation = mediafile.observations.select_for_update().get(pk=item.observation_id)
    observation.mediafile = mediafile
    item.observation = observation
    if (
        not review
        or not _review_is_current(item, observation, member.workgroup)
        or review["state"] != _review_state(item, observation, member.workgroup)
    ):
        return HttpResponse(review_changed, status=409)

    identity = get_object_or_404(IndividualIdentity, pk=individual_identity_id, owner_workgroup=member.workgroup)
    observation.identity = identity
    observation.identity_is_representative = request.POST.get("representative") == "1"
    observation.updated_by = member
    observation.updated_at = django.utils.timezone.now()
    observation.save(update_fields=["identity", "identity_is_representative", "updated_by", "updated_at"])
    item.delete()

    return redirect(_review_return_url(request, review["next"]) or reverse("caidapp:get_individual_identity"))


@staff_or_impersonated_staff_required
@transaction.atomic
def run_taxon_classification(request, uploadedarchive_id):
    """Review eligible registered media before running a non-destructive retry."""
    from .services import taxon_retry

    if request.method not in ("GET", "POST"):
        return HttpResponseNotAllowed(["GET", "POST"])
    applying = request.method == "POST"
    archives = UploadedArchive.objects.select_for_update() if applying else UploadedArchive.objects
    archive = get_object_or_404(archives, pk=uploadedarchive_id)
    if archive.email_import_month is not None:
        messages.error(request, "Email uploads use per-file classification.")
        return redirect("caidapp:uploadedarchive_detail", archive.pk)
    files, revision, protected = taxon_retry.targets(archive, lock=applying)
    initial = not files and not protected
    scope = bulk_review.review_scope(
        request,
        "taxon-retry",
        revision,
        (
            archive.taxon_task_id,
            archive.taxon_status,
            protected,
            archive.import_finished,
            archive.archivefile.name,
        ),
    )
    detail = reverse("caidapp:uploadedarchive_detail", args=[archive.pk])
    if applying:
        if not bulk_review.confirmed(request, scope, "review"):
            return bulk_review.stale_review(request)
        try:
            if initial:

                def start_import():
                    try:
                        run_species_prediction_async(
                            archive, extract_identites=archive.contains_identities, require_empty=True
                        )
                    except ValidationError as exc:
                        messages.error(request, exc.messages[0])

                transaction.on_commit(start_import)
            else:
                tasks.queue_taxon_retry(archive, files, revision)
        except ValidationError as exc:
            messages.error(request, exc.messages[0])
        return redirect(detail)
    return render(
        request,
        "caidapp/taxon_retry.html",
        {
            "archive": archive,
            "initial": initial,
            "count": len(files),
            "protected": protected,
            "detail": detail,
            "review": bulk_review.SIGNER.sign(scope),
        },
    )


@staff_or_impersonated_staff_required
@require_POST
def reset_taxon_processing(request, uploadedarchive_id):
    """Allow staff to release a stuck upload for a new run."""
    from .tasks import reset_taxon_processing as reset_processing

    archive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id)
    try:
        reset = reset_processing(archive.pk, request.POST.get("task_id", ""))
    except (OSError, ValidationError):
        logger.exception("Could not reset taxon processing for upload %s", archive.pk)
        messages.error(request, "Could not reset taxon processing. Check access to the upload's media directory.")
    else:
        if reset:
            messages.success(request, "Taxon processing was reset. You can run classification again.")
        else:
            messages.info(request, "The processing run has changed. Reload the upload and try again if needed.")
    return redirect("caidapp:uploadedarchive_detail", uploadedarchive_id=archive.pk)


@staff_or_impersonated_staff_required
@require_POST
def export_original_media(request, uploadedarchive_id):
    """Queue an admin-only export of currently registered original media."""
    from .export_runs import start_export

    archive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id, import_finished=True)
    mediafiles = archive.mediafile_set
    missing = mediafiles.filter(original_file="").filter(
        Q(metadata_json__original_file_is_mediafile__isnull=True) | Q(metadata_json__original_file_is_mediafile=False)
    )
    if not mediafiles.exists() or missing.exists():
        messages.error(request, "Original files are missing. Restore the upload's originals before exporting.")
        return redirect("caidapp:uploadedarchive_detail", uploadedarchive_id=archive.pk)
    try:
        run = start_export(
            request.user.caiduser,
            "create_original_media_zip",
            [archive.pk, None],
            1,
            filename=f"upload-{archive.pk}-originals.zip",
            label="Original media export",
        )
    except ValidationError as exc:
        messages.error(request, exc.messages[0])
        return redirect("caidapp:uploadedarchive_detail", uploadedarchive_id=archive.pk)
    return redirect("caidapp:task_detail", run_uuid=run.uuid)


# def init_identification(request, taxon_str:str="Lynx Lynx"):
#     return redirect("/caidapp/uploads")


# def _get_mediafiles_for_train_or_init_identification(
#     workgroup: models.WorkGroup,
#     # request,
#     # workgroup, taxon=None, identity_is_representative=True
# ):
#     """Get mediafiles for training or initialization of identification."""
#     # Nejprve resetuj všechny mediafiles v daném workgroupu
#     mediafiles_qs = MediaFile.objects.filter(
#         parent__owner__workgroup=workgroup,
#     )
#     mediafiles_qs.update(used_for_init_identification=False)
#
#     # Pokud má workgroup nastavený výchozí taxon pro identifikaci
#     if workgroup.check_taxon_before_identification and workgroup.default_taxon_for_identification:
#         # Najdi ID všech mediafiles, které mají aspoň jednu observaci s daným taxonem
#         mf_ids = (
#             AnimalObservation.objects.filter(
#                 taxon=workgroup.default_taxon_for_identification,
#                 mediafile__parent__owner__workgroup=workgroup,
#             )
#             .values_list("mediafile_id", flat=True)
#             .distinct()
#         )
#
#         # A těmto mediafiles nastav příznak
#         mediafiles_qs = MediaFile.objects.filter(
#             parent__owner__workgroup=workgroup,
#             id__in=mf_ids,
#             identity_is_representative=True,
#             identity__isnull=False,
#         )
#
#     else:
#         logger.warning(f"No default taxon for identification set in {workgroup=}. Nothing updated.")
#         mediafiles_qs = MediaFile.objects.filter(
#             parent__owner__workgroup=workgroup,
#             # id__in=mf_ids,
#             identity_is_representative=True,
#             identity__isnull=False,
#         )
#
#     logger.debug(f"Found {mediafiles_qs.count()} mediafiles for identification init.")
#     if mediafiles_qs.count() == 0:
#         logger.error("No mediafiles found for identification init.")
#
#     return mediafiles_qs


def str_bumpversion(version_str: str) -> str:
    """Add or increase version in the string.

    Keep the first part of the string. If the string ends with a number, increase it by 1.
    Otherwise, append ".1" to the string.

    """
    parts = version_str.rsplit(".", 1)
    if len(parts) == 2 and parts[1].isdigit():
        # If the last part is a number, increase it
        return f"{parts[0]}.{int(parts[1]) + 1}"
    else:
        # Otherwise, append ".1"
        return f"{version_str}.1"


@login_required
@require_POST
def train_identification(
    request,
    # taxon_str: str = "Lynx lynx"
):
    """Run processing of uploaded archive."""
    # check if user is workgroup admin

    if not request.user.caiduser.workgroup_admin:
        return HttpResponseNotAllowed("Identification init is for workgroup admins only.")
    if not request.user.caiduser.workgroup.identification_model:
        # go back to the page
        link = request.META.get("HTTP_REFERER", "/")
        return message_view(request, "No identification model set.", link=link)
    caiduser = request.user.caiduser
    mediafiles_qs = caiduser.workgroup.mediafiles_for_train_or_init_identification()

    logger.debug("Generating CSV for init_identification...")

    caiduser = request.user.caiduser
    source_model = request.user.caiduser.workgroup.identification_model
    now = django.utils.timezone.now()
    new_name = models.build_trained_identification_model_name(
        source_model.name,
        request.user.caiduser.workgroup.name,
        now,
    )
    clean_new_name = re.sub(r"[^a-zA-Z0-9 _-]", "", new_name)

    group_dir = Path(settings.MEDIA_ROOT) / request.user.caiduser.workgroup.name
    output_dir = group_dir / "models" / clean_new_name
    output_dir.mkdir(exist_ok=True, parents=True)
    output_model_path = output_dir / f"{clean_new_name}.pth"
    identity_metadata_file = group_dir / "train_identification.csv"

    csv_data = _prepare_dataframe_for_identification(
        mediafiles_qs,
        representative_only=True,
        require_identity=True,
    )

    messages.info(
        request,
        f"Using {len(csv_data['image_path'])} representative images for identification initialization. ",
    )
    if len(csv_data) > 0:
        df = pd.DataFrame(csv_data)
        df.to_csv(identity_metadata_file, index=False)
        # counts = df["class_id"].value_counts()
        counts = df["label"].value_counts()
        logger.debug(f"Class counts:{str(counts)}")
        if len(counts) == 0:
            messages.error(
                request,
                f"No classes found in the data for taxon {caiduser.workgroup.default_taxon_for_identification}",
            )
            go_back = request.META.get("HTTP_REFERER", "/")
            return redirect(go_back)
        # nejpočetnější třída a kolik jich tam je
        most_common_class = counts.idxmax()
        most_common_count = counts.max()
        logger.debug(f"Most common class: {most_common_class} with {most_common_count} images.")
        # min class
        min_class = counts.idxmin()
        min_count = counts.min()
        logger.debug(f"Min class: {min_class} with {min_count} images.")

    messages.info(
        request,
        f"Most common class: {most_common_class} with {most_common_count} images. "
        + f"Min class: {min_class} with {min_count} images.",
    )

    # logger.debug(f"{identity_metadata_file=}")
    # workgroup = request.user.caiduser.workgroup
    # workgroup.identification_init_at = django.utils.timezone.now()
    # workgroup.identification_init_status = "Processing"
    # workgroup.identification_init_model_path = str(request.user.caiduser.identification_model.model_path)
    # workgroup.identification_init_message = (
    #         f"Using {len(csv_data['image_path'])}"
    #         + "representative images for identification initialization."
    # )
    # workgroup.save()

    logger.debug("Calling train_identification...")
    new_identification_model = models.IdentificationModel(
        name=new_name,
        model_path=str(output_model_path),
        base_model_path=source_model.get_runtime_model_source(),
        workgroup=request.user.caiduser.workgroup,
        source_identification_model=source_model,
    )
    new_identification_model.save()
    sig = signature(
        "train_identification",
        kwargs={
            # csv file should contain image_path, class_id, label
            "input_metadata_file": str(identity_metadata_file),
            "organization_id": request.user.caiduser.workgroup.id,
            "identification_model": {
                "name": new_identification_model.name,
                "base_model_source": source_model.get_runtime_model_source(),
                "initial_weights_path": source_model.get_runtime_checkpoint_path(),
                "output_weights_path": str(new_identification_model.model_path),
            },
        },
    )
    # task =
    sig.apply_async(
        link=tasks.train_identification_on_success.s(
            workgroup_id=request.user.caiduser.workgroup.id,
            caiduser_id=request.user.caiduser.id,
            user_name=request.user.username,
            # uploaded_archive_id=uploaded_archive.id,
            # zip_file=os.path.relpath(str(output_archive_file), settings.MEDIA_ROOT),
            # csv_file=os.path.relpath(str(output_metadata_file), settings.MEDIA_ROOT),
        ),
        link_error=init_identification_on_error.s(
            caiduser_id=request.user.caiduser.id,
            user_name=request.user.username,
            # uploaded_archive_id=uploaded_archive.id
        ),
    )
    # return redirect("caidapp:individual_identities")
    go_back = request.META.get("HTTP_REFERER", "/")
    return redirect(go_back)
    # return redirect("caidapp:uploads_known_identities")


@login_required
@require_POST
def init_identification_view(
    request,
    # taxon_str: str = "Lynx lynx"
):
    """Run processing of uploaded archive."""
    # check if user is workgroup admin
    caiduser = request.user.caiduser
    if not request.user.caiduser.workgroup_admin:
        return HttpResponseNotAllowed("Identification init is for workgroup admins only.")

    # reset mediafiles in workgroup
    mediafiles_qs = MediaFile.objects.filter(
        parent__owner__workgroup=caiduser.workgroup,
    )
    mediafiles_qs.update(used_for_init_identification=False)
    mediafiles_qs = caiduser.workgroup.mediafiles_for_train_or_init_identification()
    mf_count = mediafiles_qs.count()
    messages.info(
        request,
        f"Scheduling identification initialization for workgroup {caiduser.workgroup.name} "
        f"with {mf_count} media files.",
    )

    if not request.user.caiduser.workgroup.identification_model:

        caiduser.workgroup.identification_model = models.IdentificationModel.objects.filter(public=True).first()
        messages.warning(
            request, f"Setting default identification model: {caiduser.workgroup.identification_model.name}"
        )

    from .tasks import schedule_init_identification_for_workgroup

    schedule_init_identification_for_workgroup(caiduser.workgroup, delay_minutes=0)
    # return redirect("caidapp:individual_identities")
    return redirect("caidapp:dash_identities")


@login_required
@require_POST
def stop_init_identification(request):
    """Stop identification initialization."""
    if not user_can_manage_identification(request.user):
        return HttpResponseNotAllowed("Stopping identification is for workgroup admins only.")
    workgroup = request.user.caiduser.workgroup
    redirect_url = request.META.get("HTTP_REFERER", reverse("caidapp:dash_identities"))
    if workgroup.identification_init_status in {"Processing", "Scheduled"}:
        if workgroup.identification_scheduled_init_task_id:
            current_app.control.revoke(workgroup.identification_scheduled_init_task_id, terminate=True)
        workgroup.identification_init_status = "Not initiated"
        workgroup.identification_init_at = django.utils.timezone.now()
        workgroup.identification_init_message = "Initialization was stopped manually."
        workgroup.identification_scheduled_init_task_id = None
        workgroup.identification_scheduled_init_eta = None
        workgroup.save(
            update_fields=[
                "identification_init_status",
                "identification_init_at",
                "identification_init_message",
                "identification_scheduled_init_task_id",
                "identification_scheduled_init_eta",
            ]
        )
    elif workgroup.identification_reid_status in {"Processing", "Scheduled"}:
        if workgroup.identification_scheduled_run_task_id:
            current_app.control.revoke(workgroup.identification_scheduled_run_task_id, terminate=True)
        workgroup.identification_reid_status = "Not initiated"
        workgroup.identification_reid_at = django.utils.timezone.now()
        workgroup.identification_reid_message = "Identification run was stopped manually."
        workgroup.identification_scheduled_run_task_id = None
        workgroup.identification_scheduled_run_eta = None
        workgroup.save(
            update_fields=[
                "identification_reid_status",
                "identification_reid_at",
                "identification_reid_message",
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
            ]
        )
    return redirect(redirect_url)


# TODO rename to identification button style
def _single_species_button_style(request, dashboard_stats=None) -> dict:
    workgroup = request.user.caiduser.workgroup

    is_initiated = workgroup.identification_model_is_initialized()

    n_representative = (
        dashboard_stats["representative"]
        if dashboard_stats is not None
        else workgroup.mediafiles_for_train_or_init_identification().count()
    )
    if dashboard_stats is None:
        exists_representative = n_representative > 0
    else:
        # Button availability must reflect current data, even with an older snapshot.
        exists_representative = not is_initiated and workgroup.mediafiles_for_train_or_init_identification().exists()

    n_for_confirmation = models.get_pending_identification_reviews(workgroup).count()
    exists_for_confirmation = n_for_confirmation > 0
    suggest_upload = (
        is_initiated
        and not exists_for_confirmation
        and not models.get_mediafiles_with_missing_identity(request.user.caiduser).filter(media_type="image").exists()
    )

    # btn_tooltips = {}
    btn_styles = {}

    btn_styles["upload_identified"] = {
        "class": "primary" if (not is_initiated) and (not exists_representative) else "secondary"
    }
    btn_styles["init_identification"] = {
        "class": "primary" if (not is_initiated) and exists_representative else "secondary"
    }
    btn_styles["upload_unidentified"] = {
        "class": "primary" if suggest_upload else "secondary",
    }
    btn_styles["confirm_identification"] = {"class": "primary" if exists_for_confirmation else "secondary"}

    init_disabled = workgroup.identification_init_status in {
        "Processing",
        "Scheduled",
    } or workgroup.identification_reid_status in {"Processing", "Scheduled"}
    logger.debug(
        f"{init_disabled=}, {workgroup.identification_init_status=}, "
        f"{workgroup.identification_reid_status=}, {exists_representative=}"
    )
    btn_styles["init_identification"]["class"] += " disabled" if init_disabled else ""
    btn_styles["init_identification"][
        "tooltip"
    ] = f"Identification initialization with {n_representative} representative media files."
    btn_styles["init_identification"][
        "confirm"
    ] = f"Identification initialization with {n_representative} media files will take some time. Continue?"

    btn_styles["n_representative"] = n_representative
    btn_styles["n_for_confirmation"] = n_for_confirmation

    return btn_styles


@login_required
@require_POST
def run_identification_on_unidentified(request):
    """Run identification suggestions for all finished uploaded archives."""
    if not user_can_manage_identification(request.user):
        return HttpResponseNotAllowed("Identification suggestions are for workgroup admins only.")
    workgroup = request.user.caiduser.workgroup
    if not workgroup.identification_model_is_initialized():
        messages.error(request, "Identification is waiting for initialization of the selected model.")
        return redirect(request.META.get("HTTP_REFERER", "/"))
    task_state = None
    if workgroup.identification_scheduled_run_task_id:
        task_state = AsyncResult(workgroup.identification_scheduled_run_task_id).state
    if workgroup.identification_reid_status == "Processing" and task_state in {"STARTED", "PROGRESS"}:
        messages.info(request, "Identification suggestion generation is already running.")
        return redirect(request.META.get("HTTP_REFERER", "/"))

    if workgroup.identification_scheduled_run_task_id:
        current_app.control.revoke(workgroup.identification_scheduled_run_task_id, terminate=True)

    options = {"include_non_representative": True} if request.POST.get("gallery") == "all_identified" else {}
    tasks.run_identification_on_unidentified_for_workgroup(workgroup.id, request=request, **options)
    return redirect(request.META.get("HTTP_REFERER", "/"))


@login_required
@require_POST
def run_identification_view(request, uploadedarchive_id):
    """Start an identification run for an archive in the caller's workgroup."""
    member = request.user.caiduser
    workgroup = member.workgroup
    if not workgroup or not member.can_edit("identity"):
        raise PermissionDenied
    uploaded_archive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id, owner__workgroup=workgroup)
    if uploaded_archive.taxon_status == "TAIP" or uploaded_archive.identification_status == "IAIP":
        messages.info(request, "Wait for the current upload processing to finish.")
        return redirect(request.META.get("HTTP_REFERER", "/"))
    if workgroup.identification_model is None:
        messages.error(request, "No identification model for workgroup. Please set it before running identification.")
        return redirect(request.META.get("HTTP_REFERER", "/"))
    if not workgroup.identification_model_is_initialized():
        messages.error(request, "Identification is waiting for initialization of the selected model.")
        return redirect(request.META.get("HTTP_REFERER", "/"))

    status_ok = run_identification(uploaded_archive, workgroup=workgroup)
    if status_ok:
        messages.info(request, f"Identification started for {uploaded_archive.name}.")
    else:
        messages.error(request, "No records for identification with the expected taxon.")
    return redirect(request.META.get("HTTP_REFERER", "/"))


def run_identification_bulk(
    workgroup: models.WorkGroup,
    uploaded_archives=None,
    selection: dict | None = None,
    *,
    defer_submission=False,
) -> bool | models.IdentificationRunStatistic:
    """Run one identification job for all eligible uploads in the workgroup."""
    if not workgroup.identification_model_is_initialized():
        logger.warning(
            "Cannot run identification for workgroup %s: selected model %s is not initialized (initialized model %s).",
            workgroup.id,
            workgroup.identification_model_id,
            workgroup.identification_initialized_model_id,
        )
        return False
    initialized_model = workgroup.identification_initialized_model
    selection = selection or {}
    if uploaded_archives is None:
        uploaded_archives = tasks.get_uploaded_archives_pending_identification(workgroup)

    uploaded_archives = list(uploaded_archives)
    if not uploaded_archives:
        return False

    uploaded_archive_ids = [uploaded_archive.id for uploaded_archive in uploaded_archives]
    bulk_selection = {**selection, "uploaded_archive_ids": uploaded_archive_ids}
    mediafiles, observation_taxon, _require_observations = tasks.resolve_identification_selection(
        workgroup,
        selection=bulk_selection,
    )
    mediafiles = mediafiles.filter(media_type="image")
    csv_data = _prepare_dataframe_for_identification(
        mediafiles, observation_taxon=observation_taxon, unidentified_only=True, workgroup=workgroup
    )
    df = pd.DataFrame(csv_data)
    if "observation_ids" in selection:
        df = df[df["observation_id"].isin(list(selection["observation_ids"]))]
    if df.shape[0] == 0:
        logger.warning("No records found for bulk identification in workgroup %s.", workgroup.id)
        return False
    image_number, video_number = tasks.count_identification_media_types(mediafiles)
    statistic = tasks.create_identification_run_statistic(
        workgroup=workgroup,
        operation="identify",
        image_number=image_number,
        video_number=video_number,
    )

    run_name = f"{django.utils.timezone.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex}"
    output_dir = Path(settings.MEDIA_ROOT) / workgroup.name / "reid_runs" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    identity_metadata_file = output_dir / "identification_metadata.csv"
    output_json_file = output_dir / "identification_result.json"
    df.to_csv(identity_metadata_file, index=False)

    for uploaded_archive in uploaded_archives:
        uploaded_archive.identification_status = "IAIP"
        uploaded_archive.save(update_fields=["identification_status"])

    if workgroup.identification_model is None:
        logger.error("No identification model for workgroup. Selecting default model.")
        model = models.IdentificationModel.objects.filter(public=True).first()
        if model is None:
            logger.error("No default identification model found. Using first available model.")
            model = models.IdentificationModel.objects.first()
            if model is None:
                logger.error("No identification model found. Cannot run identification.")
                return False
        workgroup.identification_model = model
        workgroup.save()

    generation = embedding_generation(workgroup.pk)
    reference_options = {"include_non_representative": True} if selection.get("include_non_representative") else {}
    identify_signature = tasks.identification_feature_job(
        workgroup,
        initialized_model,
        identity_metadata_file,
        "identify",
        output_json_file,
        generation=generation,
        **reference_options,
    )
    callbacks = dict(
        link=tasks.identify_bulk_on_success.s(
            workgroup_id=workgroup.id,
            uploaded_archive_ids=uploaded_archive_ids,
            statistic_id=statistic.id,
            input_metadata_file=str(identity_metadata_file),
            model_version=model_version(initialized_model),
            embedding_generation=generation,
            **reference_options,
        ),
        link_error=tasks.identify_bulk_on_error.s(
            workgroup_id=workgroup.id,
            uploaded_archive_ids=uploaded_archive_ids,
            statistic_id=statistic.id,
        ),
    )
    if defer_submission:
        statistic.task_id = str(uuid.uuid4())

        def publish():
            try:
                identify_signature.apply_async(task_id=statistic.task_id, **callbacks)
            except Exception:
                logger.exception("Could not submit identification run %s.", statistic.pk)
                tasks.finish_identification_run_statistic(statistic.pk, "failed", statistic.task_id)
                tasks.identify_bulk_on_error(
                    statistic.task_id,
                    workgroup_id=workgroup.pk,
                    uploaded_archive_ids=uploaded_archive_ids,
                    statistic_id=statistic.pk,
                )

        transaction.on_commit(publish)
    else:
        statistic.task_id = identify_signature.apply_async(**callbacks).id
    statistic.save(update_fields=["task_id"])
    workgroup.identification_reid_status = "Processing"
    workgroup.identification_reid_at = django.utils.timezone.now()
    workgroup.identification_reid_message = (
        f"Running identification for {len(uploaded_archive_ids)} uploads and {df.shape[0]} media files."
    )
    workgroup.identification_scheduled_run_task_id = statistic.task_id
    workgroup.identification_scheduled_run_eta = None
    workgroup.save(
        update_fields=[
            "identification_reid_status",
            "identification_reid_at",
            "identification_reid_message",
            "identification_scheduled_run_task_id",
            "identification_scheduled_run_eta",
        ]
    )
    return statistic if defer_submission else True


def run_identification(
    uploaded_archive: UploadedArchive,
    workgroup: models.WorkGroup,
    selection: dict | None = None,
) -> bool:
    """Run identification of uploaded archive."""
    if not workgroup.identification_model_is_initialized():
        logger.warning(
            "Cannot run identification for workgroup %s: selected model %s is not initialized (initialized model %s).",
            workgroup.id,
            workgroup.identification_model_id,
            workgroup.identification_initialized_model_id,
        )
        return False
    initialized_model = workgroup.identification_initialized_model
    logger.debug("Generating CSV for run_identification...")
    mediafiles, observation_taxon, _require_observations = tasks.resolve_identification_selection(
        workgroup,
        uploaded_archive=uploaded_archive,
        selection=selection,
    )
    uploaded_archive.identification_status = "IAIP"

    mediafiles = mediafiles.filter(media_type="image")
    csv_data = _prepare_dataframe_for_identification(
        mediafiles, observation_taxon=observation_taxon, unidentified_only=True, workgroup=workgroup
    )
    media_root = Path(settings.MEDIA_ROOT)

    run_dir = media_root / uploaded_archive.outputdir / "reid_runs" / uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)
    identity_metadata_file = run_dir / "identification_metadata.csv"
    df = pd.DataFrame(csv_data)
    df.to_csv(identity_metadata_file, index=False)
    output_json_file = run_dir / "identification_result.json"

    # if no records in df
    if df.shape[0] == 0:
        logger.warning("No records for identification with the expected taxon. ")

        expected_taxon_string = ""
        if workgroup.default_taxon_for_identification:
            expected_taxon_string = f"(with the expected taxon {workgroup.default_taxon_for_identification.name}) "

        models.Notification.create_for(
            message=f"No records for identification {expected_taxon_string} in {uploaded_archive=}. ",
            level=Notification.WARNING,
            workgroups=[workgroup],
        )

        return False
        # return redirect(request.META.get("HTTP_REFERER", "/"))
    image_number, video_number = tasks.count_identification_media_types(mediafiles)
    statistic = tasks.create_identification_run_statistic(
        workgroup=workgroup,
        operation="identify",
        image_number=image_number,
        video_number=video_number,
    )

    from celery import current_app

    available_tasks = current_app.tasks.keys()
    logger.debug(f"tasks={available_tasks}")

    logger.debug("Calling run_detection and run_identification ...")

    uploaded_archive.identification_status = "IAIP"
    uploaded_archive.save()
    if workgroup.identification_model is None:
        logger.error("No identification model for workgroup. Selecting default model.")
        model = models.IdentificationModel.objects.filter(public=True).first()
        if model is None:
            logger.error("No default identification model found. Using first available model.")
            model = models.IdentificationModel.objects.first()
            if model is None:
                logger.error("No identification model found. Cannot run identification.")
                return False
        workgroup.identification_model = model
        workgroup.save()

    generation = embedding_generation(workgroup.pk)
    identify_signature = tasks.identification_feature_job(
        workgroup, initialized_model, identity_metadata_file, "identify", output_json_file, generation=generation
    )
    identify_task = identify_signature.apply_async(
        link=identify_on_success.s(
            uploaded_archive_id=uploaded_archive.id,
            statistic_id=statistic.id,
            input_metadata_file=str(identity_metadata_file),
            model_version=model_version(initialized_model),
            embedding_generation=generation,
        ),
        link_error=on_error_in_upload_processing.s(statistic_id=statistic.id),
    )
    statistic.task_id = identify_task.id
    statistic.save(update_fields=["task_id"])
    workgroup.identification_reid_status = "Processing"
    workgroup.identification_reid_at = django.utils.timezone.now()
    workgroup.identification_reid_message = (
        f"Running identification for {uploaded_archive.name} and {df.shape[0]} media files."
    )
    workgroup.identification_scheduled_run_task_id = identify_task.id
    workgroup.identification_scheduled_run_eta = None
    workgroup.save(
        update_fields=[
            "identification_reid_status",
            "identification_reid_at",
            "identification_reid_message",
            "identification_scheduled_run_task_id",
            "identification_scheduled_run_eta",
        ]
    )
    logger.debug(f"{identify_task=}")
    return True
    # return redirect("caidapp:uploads_identities")


@login_required
def new_album(request):
    """Create new album."""
    if request.method == "POST":
        form = AlbumForm(request.POST)
        if form.is_valid():
            album = form.save(commit=False)
            album.owner = request.user.caiduser
            album.save()
            return redirect("caidapp:album", album.hash)
    else:
        form = AlbumForm()
    return render(
        request,
        "caidapp/album_update.html",
        {"form": form, "headline": "New album", "button": "Create album"},
    )


@login_required
def album_update(request, album_hash):
    """Show and update media file."""
    album = get_object_or_404(Album, hash=album_hash, owner=request.user.caiduser)
    if request.method == "POST":
        form = AlbumForm(request.POST, instance=album)
        if form.is_valid():

            # get uploaded archive
            album = form.save()
            return redirect("caidapp:albums")
    else:
        form = AlbumForm(instance=album)
    return render(
        request,
        "caidapp/album_update.html",
        {"form": form, "headline": "Album", "button": "Save", "mediafile": album},
    )


@login_required
@record_review.reviewed_action
def delete_album(request, album_hash):
    """Review and delete an album owned by the member."""
    albums = Album.objects.filter(owner=request.user.caiduser)
    album = get_object_or_404(record_review.writable(request, albums), hash=album_hash)
    entries = record_review.rows(request, Album.mediafiles.through.objects.filter(album=album), "mediafile_id")
    shares = record_review.rows(request, models.AlbumShareRole.objects.filter(album=album), "user_id", "role_id")
    response = record_review.review(
        request,
        album,
        "Delete album",
        reverse("caidapp:albums"),
        (album.pk, album.name, album.description, entries, shares),
        [("Album entries", len(entries)), ("Sharing permissions", len(shares))],
        name=album.name,
        detail="The album and its shared links will be removed. Media files and observations stay intact.",
    )
    if response is not None:
        return response
    album.delete()
    messages.success(request, "Album deleted. Media files and observations were kept.")
    return redirect("caidapp:albums")


def user_can_manage_identification(user) -> bool:
    """Return whether the user may start or stop workgroup identification jobs."""
    if not user.is_authenticated:
        return False
    caiduser = getattr(user, "caiduser", None)
    return bool(caiduser and caiduser.workgroup and caiduser.workgroup_admin)


class NewUploadView(LoginRequiredMixin, UserPassesTestMixin, View):
    template_name = "caidapp/new_upload.html"

    def test_func(self):
        """Apply upload workflow access checks before dispatching the view."""
        return user_can_use_new_upload(self.request.user)

    def _get_form_initial(self, request):
        initial = {}
        upload_target = request.GET.get("upload_target")
        if upload_target in {"taxon_processing", "identification"}:
            initial["upload_target"] = upload_target
        contains_identities = request.GET.get("contains_identities")
        if contains_identities in {"1", "true", "True", "on", "yes"}:
            initial["contains_identities"] = True
        return initial

    def get(self, request):
        """Render the upload form with workflow defaults, localities, and upload limits."""
        form = forms.NewUploadForm(user=request.user, initial=self._get_form_initial(request))
        return render(
            request,
            self.template_name,
            {
                "form": form,
                "headline": "Upload",
                "localities": get_all_relevant_localities(request),
                "max_upload_files": settings.DATA_UPLOAD_MAX_NUMBER_FILES,
                "upload_media_suffixes": upload_services.MEDIA_SUFFIXES,
                "path_regex_chatgpt_prompt_prefix_lines": PATH_REGEX_CHATGPT_PROMPT_PREFIX_LINES,
                "path_regex_chatgpt_prompt_suffix": PATH_REGEX_CHATGPT_PROMPT_SUFFIX,
            },
        )

    def post(self, request):
        """Validate and package uploaded files, record consent, and start archive processing."""
        form = forms.NewUploadForm(request.POST, request.FILES, user=request.user)
        if not form.is_valid():
            html = render_to_string(
                "caidapp/partial_message.html",
                {
                    "headline": "Upload failed",
                    "text": "Upload form is not valid.",
                    "next": reverse_lazy("caidapp:new_upload"),
                    "next_text": "Back to upload",
                },
                request=request,
            )
            return JsonResponse({"ok": False, "html": html, "errors": form.errors.get_json_data()}, status=400)

        upload_files = form.cleaned_data["upload_files"]
        spreadsheet_file = form.cleaned_data.get("spreadsheet_file")
        relative_path_manifest = upload_services.load_relative_path_manifest(
            form.cleaned_data.get("upload_relative_paths", "")
        )
        directory_mapping = upload_services.parse_json_mapping(form.cleaned_data.get("directory_mapping", ""))
        spreadsheet_column_mapping = upload_services.parse_json_mapping(
            form.cleaned_data.get("spreadsheet_column_mapping", "")
        )
        spreadsheet_path_adjustment = upload_services.parse_json_mapping(
            form.cleaned_data.get("spreadsheet_path_adjustment", "")
        )

        try:
            zip_result = upload_services.build_upload_zip(
                upload_files,
                spreadsheet_file=spreadsheet_file,
                relative_path_manifest=relative_path_manifest,
                directory_structure=form.cleaned_data.get("directory_structure", ""),
                directory_mapping=directory_mapping,
                path_regex=form.cleaned_data.get("path_regex", ""),
                spreadsheet_column_mapping=spreadsheet_column_mapping,
                spreadsheet_path_adjustment=spreadsheet_path_adjustment,
            )
        except Exception as exc:
            logger.warning("New upload preparation failed: %s", exc)
            html = render_to_string(
                "caidapp/partial_message.html",
                {
                    "headline": "Upload preparation failed",
                    "text": str(exc),
                    "next": reverse_lazy("caidapp:new_upload"),
                    "next_text": "Back to upload",
                },
                request=request,
            )
            return JsonResponse({"ok": False, "html": html}, status=400)

        with zip_result.file:
            blocking_import_log = [
                line
                for line in zip_result.import_log.splitlines()
                if "too shallow" in line or "no relative paths" in line
            ]
            if blocking_import_log:
                html = render_to_string(
                    "caidapp/partial_message.html",
                    {
                        "headline": "Directory mapping needs attention",
                        "text": "\n".join(blocking_import_log),
                        "next": reverse_lazy("caidapp:new_upload"),
                        "next_text": "Back to upload",
                    },
                    request=request,
                )
                return JsonResponse({"ok": False, "html": html, "import_log": blocking_import_log}, status=400)

            caiduser = request.user.caiduser
            if not caiduser.ml_consent_given and form.cleaned_data.get("ml_consent"):
                caiduser.ml_consent_given = True
                caiduser.ml_consent_given_date = timezone.now().astimezone(ZoneInfo(caiduser.timezone))
                caiduser.save(update_fields=["ml_consent_given", "ml_consent_given_date"])

            uploaded_archive = UploadedArchive(
                owner=caiduser,
                locality_at_upload=form.cleaned_data.get("locality_at_upload", ""),
                locality_check_at=form.cleaned_data.get("locality_check_at"),
                contains_single_taxon=form.cleaned_data["taxon_mode"] == "single_taxon",
                contains_identities=form.cleaned_data.get("contains_identities", False),
                is_for_identification=form.cleaned_data.get("is_for_identification", False),
                taxon_for_identification=form.cleaned_data.get("taxon_for_identification"),
                import_log=zip_result.import_log,
                import_mapping={
                    **zip_result.import_mapping,
                    "read_timestamp_ocr": form.cleaned_data["read_timestamp_ocr"],
                },
                path_structure_regex=zip_result.import_mapping.get("path_regex", ""),
            )
            uploaded_archive.archivefile.save(zip_result.filename, zip_result.file, save=False)
        uploaded_archive.name = zip_result.archive_name
        if uploaded_archive.locality_at_upload:
            uploaded_archive.locality_at_upload_object = models.get_locality(
                caiduser, uploaded_archive.locality_at_upload
            )
        uploaded_archive.save()
        counts = uploaded_archive.number_of_media_files_in_archive()

        run_species_prediction_async(uploaded_archive, extract_identites=uploaded_archive.contains_identities)

        summary_lines = [
            f"Uploaded {counts['file_count']} files "
            f"({counts['image_count']} images and {counts['video_count']} videos).",
        ]
        if zip_result.spreadsheet_summary.filename:
            summary_lines.append("Spreadsheet columns: " + ", ".join(zip_result.spreadsheet_summary.normalized_columns))
        if zip_result.import_log:
            summary_lines.append("Warnings: " + zip_result.import_log.replace("\n", " "))

        html = render_to_string(
            "caidapp/partial_message.html",
            {
                "headline": "Upload received",
                "text": "\n".join(summary_lines),
                "next": reverse("caidapp:uploadedarchive_detail", args=[uploaded_archive.pk]),
                "next_text": "Track processing",
            },
            request=request,
        )
        return JsonResponse(
            {
                "ok": True,
                "html": html,
                "uploaded_archive_id": uploaded_archive.id,
                "counts": counts,
                "spreadsheet": zip_result.spreadsheet_summary.__dict__,
                "import_log": zip_result.import_log,
            }
        )


@login_required
def upload_archive(
    request,
    contains_single_taxon=False,
    contains_identities=False,
):
    """Process the uploaded zip file."""
    if not user_can_use_new_upload(request.user):
        raise PermissionDenied("You do not have permission to upload media files.")

    # TODO remove this legacy upload flow after the new upload has been stable in production for one month.
    text_note = ""
    next = "caidapp:uploads"
    next_url = reverse_lazy("caidapp:uploads")
    if contains_single_taxon:
        text_note = "The archive contains images of a single taxon."
        next = "caidapp:upload_archive_contains_single_taxon"
        next_url = f"{reverse('caidapp:uploads')}?type=identification"
    if contains_identities:
        text_note = "The archive contains identities (of single taxon). " + "Each identity is in individual folder"
        next = "caidapp:upload_archive_contains_identities"
        next_url = f"{reverse('caidapp:uploads')}?type=references"

    if request.method == "POST":
        if contains_single_taxon:
            form = UploadedArchiveFormWithTaxon(
                request.POST,
                request.FILES,
                user=request.user,
            )
        else:
            form = UploadedArchiveForm(
                request.POST,
                request.FILES,
                user=request.user,
            )
        if form.is_valid():
            try:
                zip_result = upload_services.build_upload_zip(form.cleaned_data["archivefile"])
            except Exception as exc:
                logger.warning("Legacy upload preparation failed: %s", exc)
                html = render_to_string(
                    "caidapp/partial_message.html",
                    {"headline": "Upload preparation failed", "text": str(exc)},
                    request=request,
                )
                return JsonResponse({"ok": False, "html": html}, status=400)

            with zip_result.file:
                caiduser = request.user.caiduser
                if not caiduser.ml_consent_given:
                    if form.cleaned_data.get("ml_consent"):
                        caiduser.ml_consent_given = True
                        caiduser.ml_consent_given_date = timezone.now().astimezone(
                            ZoneInfo(request.user.caiduser.timezone)
                        )
                        caiduser.save(update_fields=["ml_consent_given", "ml_consent_given_date"])
                    else:
                        messages.error(
                            request,
                            "To upload data, you must agree to their use for training AI models.",
                        )
                        return JsonResponse(
                            {
                                "html": render_to_string(
                                    "caidapp/partial_message.html",
                                    context={
                                        "headline": "Consent required",
                                        "text": "Upload cancelled. Consent of AI training required.",
                                        "next": reverse_lazy("caidapp:uploads"),
                                        "next_text": "Back to uploads",
                                    },
                                    request=request,
                                )
                            }
                        )
                uploaded_archive = form.save(commit=False)
                uploaded_archive.archivefile.save(zip_result.filename, zip_result.file, save=False)
            uploaded_archive.import_log = zip_result.import_log
            uploaded_archive.import_mapping = zip_result.import_mapping
            uploaded_archive.owner = caiduser
            uploaded_archive.contains_identities = contains_identities
            uploaded_archive.contains_single_taxon = contains_single_taxon
            uploaded_archive.is_for_identification = contains_identities or contains_single_taxon
            uploaded_archive.name = zip_result.archive_name
            uploaded_archive.save()
            counts = uploaded_archive.number_of_media_files_in_archive()
            uploaded_archive.extract_locality_check_at_from_filename(commit=True)

            run_species_prediction_async(uploaded_archive, extract_identites=contains_identities)

            context = dict(
                headline="Upload finished",
                text=f"Uploaded {counts['file_count']} files ("
                + f"{counts['image_count']} images and {counts['video_count']} videos).",
                next=next_url,
                next_text="Back to uploads",
            )

            html = render_to_string("caidapp/partial_message.html", context=context, request=request)
            return JsonResponse({"html": html})
        else:
            # Error
            context = dict(
                headline="Upload failed",
                text="Upload failed. Try it again.",
                next=next_url,
                next_text="Back to uploads",
            )
            html = render_to_string("caidapp/partial_message.html", context=context, request=request)
            return JsonResponse({"html": html})

    else:

        initial_data = {
            "contains_identities": contains_identities,
            "contains_single_taxon": contains_single_taxon,
        }

        if contains_single_taxon:
            if request.user.caiduser.default_taxon_for_identification:
                default_taxon = request.user.caiduser.default_taxon_for_identification
            else:
                default_taxon = models.get_taxon("Animalia")
            initial_data["taxon_for_identification"] = default_taxon
            logger.debug(f"{initial_data=}")
            form = UploadedArchiveFormWithTaxon(initial=initial_data, user=request.user)
        else:
            form = UploadedArchiveForm(initial=initial_data, user=request.user)

    return render(
        request,
        "caidapp/model_form_upload.html",
        {
            "form": form,
            "headline": "Upload",
            "button": "Upload",
            "text_note": text_note,
            "next": next,
            "localities": get_all_relevant_localities(request),
        },
    )


@login_required
def update_uploadedarchive(request, uploadedarchive_id):
    """Show and update uploaded archive."""
    profile = request.user.caiduser
    uploaded_archive = _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
    if not profile.can_edit("other"):
        raise PermissionDenied("You do not have permission to edit this upload.")

    archive_name = uploaded_archive.name or uploaded_archive.get_name() or "Upload"
    private_mode = request.session.get("private_mode")
    form = UploadedArchiveUpdateForm(
        request.POST if request.method == "POST" else None,
        instance=uploaded_archive,
    )
    if private_mode:
        del form.fields["locality_at_upload"]

    if request.method == "POST" and form.is_valid():
        with transaction.atomic():
            if "locality_at_upload" in form.changed_data:
                locality = get_locality(profile, form.cleaned_data["locality_at_upload"])
                _set_localities_to_mediafiles_of_uploadedarchive(request, uploaded_archive, locality)
                uploaded_archive.locality_at_upload_object = locality
                uploaded_archive.save(update_fields=[*form.changed_data, "locality_at_upload_object"])
            else:
                uploaded_archive.save(update_fields=form.changed_data)
        messages.success(request, "Upload details saved.")
        return redirect("caidapp:uploadedarchive_detail", uploaded_archive.pk)

    return render(
        request,
        "caidapp/uploadedarchive_edit.html",
        {
            "form": form,
            "archive_name": archive_name,
            "uploadedarchive": uploaded_archive,
            "localities": () if private_mode else get_all_relevant_localities(request),
        },
    )


@login_required
@record_review.reviewed_action
def delete_upload(request, uploadedarchive_id, next_page="caidapp:uploads"):
    """Review and delete an upload with its media files."""
    member = request.user.caiduser
    archives = UploadedArchive.objects.filter(**models.user_has_access_filter_params(member, "owner"))
    archive = get_object_or_404(record_review.writable(request, archives), pk=uploadedarchive_id)
    if next_page not in {"caidapp:uploads", "caidapp:uploads_identities", "caidapp:uploads_known_identities"}:
        next_page = "caidapp:uploads"
    return record_review.delete_media(request, archive, upload=True) or redirect(next_page)


@login_required
@record_review.reviewed_action
def delete_mediafile(request, mediafile_id):
    """Review and delete one media file."""
    files = MediaFile.objects.for_user(request.user.caiduser)
    if request.method == "POST":
        from .services.media_deletion import lock_media_uploads

        lock_media_uploads(files.filter(pk=mediafile_id))
    mediafile = get_object_or_404(record_review.writable(request, files), pk=mediafile_id)
    parent_id = mediafile.parent_id
    return record_review.delete_media(request, mediafile, upload=False) or redirect(
        "caidapp:uploadedarchive_mediafiles", uploadedarchive_id=parent_id
    )


@login_required
def albums(request):
    """Show all albums."""
    albums = (
        Album.objects.filter(Q(albumsharerole__user=request.user.caiduser) | Q(owner=request.user.caiduser))
        .distinct()
        .annotate(
            preview_id=Coalesce(
                Subquery(MediaFile.objects.card_candidates().filter(pk=OuterRef("cover_id")).values("pk")[:1]),
                Subquery(MediaFile.objects.card_candidates().filter(album=OuterRef("pk")).values("pk")[:1]),
            )
        )
        .order_by("created_at")
    )
    MediaFile.objects.load_collection_previews(albums)
    return render(request, "caidapp/albums.html", {"albums": albums})


class MyLoginView(LoginView):
    redirect_authenticated_user = True

    def get_success_url(self):
        """Return url of next page."""
        caid_user = self.request.user.caiduser
        if caid_user.show_wellcome_message_on_next_login:
            return reverse("caidapp:wellcome")
        else:
            return reverse_lazy("caidapp:home")

    def form_invalid(self, form):
        """Return error message if wrong username or password is given."""
        messages.error(self.request, "Invalid username or password")
        return self.render_to_response(self.get_context_data(form=form))


def _mediafiles_annotate() -> dict:
    """Prepare annotations for mediafiles."""
    return dict()


# TODO remove
def _mediafiles_query(
    request,
    query: str,
    album_hash=None,
    individual_identity_id=None,
    taxon_id=None,
    uploadedarchive_id=None,
    identity_is_representative=None,
    locality_hash=None,
    order_by: Optional[str] = None,
    taxon_verified: Optional[bool] = None,
    filter_kwargs: Optional[dict] = None,
    exclude_filter_kwargs: Optional[dict] = None,
):
    """Prepare list of mediafiles based on query search in category and locality."""
    if filter_kwargs is None:
        filter_kwargs = {}

    if exclude_filter_kwargs is None:
        exclude_filter_kwargs = {}
    if order_by is None:
        order_by = request.session.get("mediafiles_order_by", "-parent__uploaded_at")

    # logger.debug(f"{filter_kwargs=}, {exclude_filter_kwargs=}, {order_by=}")

    mediafiles = MediaFile.objects.annotate(**_mediafiles_annotate())
    if taxon_verified is not None:
        filter_kwargs.update({"observations__taxon_verified": taxon_verified})
    if album_hash is not None:
        album = get_object_or_404(Album, hash=album_hash)
        filter_kwargs.update(dict(album=album))
    if individual_identity_id is not None:
        individual_identity = get_object_or_404(IndividualIdentity, pk=individual_identity_id)
        filter_kwargs.update({"observations__identity": individual_identity})
    if taxon_id is not None:
        taxon = get_object_or_404(Taxon, pk=taxon_id)
        filter_kwargs.update({"observations__taxon": taxon})
    if uploadedarchive_id is not None:
        uploadedarchive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id)
        filter_kwargs.update(dict(parent=uploadedarchive))
    if identity_is_representative is not None:
        filter_kwargs.update({"observations__identity_is_representative": identity_is_representative})
    # logger.debug(f"{filter_kwargs=}, {exclude_filter_kwargs=}, {order_by=}")
    if locality_hash is not None:
        locality = get_object_or_404(Locality, hash=locality_hash)
        filter_kwargs.update(dict(locality=locality))
    # logger.debug(f"{filter_kwargs=}")
    # order by mediafile__sequence__mediafile_set order by
    order_by_safe = order_by if order_by[0] != "-" else order_by[1:]
    first_image_order_by = mediafiles.filter(sequence=OuterRef("sequence")).order_by(order_by).values(order_by_safe)[:1]

    # ownership filter params
    # Build the base query with the conditions that are always applied
    mediafiles = mediafiles.filter(
        Q(album__albumsharerole__user=request.user.caiduser)
        | Q(**models.user_has_access_filter_params(request.user.caiduser, "parent__owner")),
        **filter_kwargs,
    )
    # logger.debug(f"{len(mediafiles)=}")

    # Add workgroup filtering only if `request.user.caiduser.workgroup` is not None
    if request.user.caiduser.workgroup is not None:
        mediafiles = mediafiles.filter(Q(parent__owner__workgroup=request.user.caiduser.workgroup))

    # logger.debug(f"{len(mediafiles)=}")
    # Apply the exclusion, annotations, and ordering
    mediafiles = (
        mediafiles.exclude(**exclude_filter_kwargs)
        .distinct()
        .annotate(first_image_order_by=Subquery(first_image_order_by))
        .order_by("first_image_order_by", "sequence", "captured_at")
    )
    logger.debug(f"{len(mediafiles)=}")

    if len(query) == 0:
        pass
        # return mediafiles
    else:

        vector = SearchVector("observations__taxon__name", "locality__name")
        query = SearchQuery(query)
        logger.debug(str(query))
        mediafiles = mediafiles.annotate(rank=SearchRank(vector, query)).filter(rank__gt=0).order_by("-rank")
        # return mediafiles
    mediafiles = mediafiles.select_related("parent", "locality", "updated_by", "sequence").prefetch_related(
        "observations__taxon", "observations__identity"
    )

    return mediafiles


def _page_number(request, page_number: int) -> int:
    """Prepare page number into queryform."""
    if "nextPage" in request.POST:
        page_number += 1
    if "lastPage" in request.POST:
        page_number = -1
    if "prevPage" in request.POST:
        page_number -= 1
    if "firstPage" in request.POST:
        page_number = 1
    if "goToPage" in request.POST:
        logger.debug(f"{request.POST['goToPage']=}")
        logger.debug(f"{request.GET=}")
        logger.debug(f"{request.POST=}")
        page_number = int(request.POST["goToPage"])
    return page_number


@login_required
def update_mediafile_is_representative(request, mediafile_hash: str, is_representative: bool):
    """Update mediafile is_representative."""
    mediafile = get_object_or_404(MediaFile, hash=mediafile_hash)
    if (mediafile.parent.owner.id != request.user.id) | (
        mediafile.parent.owner.workgroup != request.user.caiduser.workgroup
    ):
        return HttpResponseNotAllowed("Not allowed to work with this media file.")
    mediafile.is_representative = is_representative
    mediafile.save()
    return JsonResponse({"data": "Data uploaded"})


def _taxon_stats_for_mediafiles(mediafiles: Union[QuerySet, List[MediaFile]]) -> str:
    """Create taxon stats for mediafiles."""
    if isinstance(mediafiles, QuerySet):
        mediafile_ids = mediafiles.values_list("id", flat=True)
    else:
        mediafile_ids = [mediafile.id for mediafile in mediafiles]

    if not mediafile_ids:
        return None

    taxon_stats = (
        AnimalObservation.objects.filter(mediafile_id__in=mediafile_ids, taxon__isnull=False)
        .values("taxon__name")
        .annotate(count=Count("mediafile_id", distinct=True))
        .order_by("-count", "taxon__name")
    )
    logger.debug(f"{taxon_stats=}")

    df = pd.DataFrame.from_records(taxon_stats)
    if df.empty:
        return None

    df.rename(columns={"taxon__name": "Taxon", "count": "Count"}, inplace=True)
    fig = px.bar(df, x="Taxon", y="Count", height=300)
    return fig.to_html()


def _merge_form_filter_kwargs_with_filter_kwargs(
    filter_kwargs: dict, exclude_filter_kwargs: dict, form_filter_kwargs: dict
) -> (dict, dict):

    # filter parameters for MediaFiles

    ffk = form_filter_kwargs
    if ffk.get("filter_show_videos", None) and ffk.get("filter_show_images", None):
        pass
    elif ffk.get("filter_show_videos", None):
        filter_kwargs["media_type"] = "video"
    elif ffk.get("filter_show_images", None):
        filter_kwargs["media_type"] = "image"
    if ffk.get("filter_orientation", None):
        orientation = ffk.get("filter_orientation")
        if orientation != "All":
            filter_kwargs["orientation"] = orientation

    if ffk.get("filter_hide_empty", None):
        # MediaFile.category.name is not "Empty"
        exclude_filter_kwargs.update(dict(taxon__name="Nothing"))

    return filter_kwargs, exclude_filter_kwargs


def _parse_bool_query_param(value: Optional[str]) -> Optional[bool]:
    """Parse boolean-like query parameter values."""
    if value is None:
        return None

    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return None


def _parse_int_query_param_or_404(value: Optional[str], label: str) -> Optional[int]:
    """Parse integer query parameter or raise 404 for malformed values."""
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise Http404(f"Invalid {label}.") from exc


def _get_uploadedarchive_for_user_or_404(request: HttpRequest, uploadedarchive_id: int) -> UploadedArchive:
    """Return an uploaded archive only when it is visible to the current user."""
    return get_object_or_404(
        UploadedArchive,
        pk=uploadedarchive_id,
        **models.user_has_access_filter_params(request.user.caiduser, "owner"),
    )


def _get_active_uploadedarchive_from_request(
    request: HttpRequest,
    uploadedarchive_id: Optional[int] = None,
) -> Optional[UploadedArchive]:
    """Resolve active uploaded archive scope from explicit arg or query string."""
    if uploadedarchive_id is None:
        uploadedarchive_id = _parse_int_query_param_or_404(
            request.GET.get("uploadedarchive_id") or request.GET.get("uploadedarchive"),
            "uploaded archive id",
        )
    if uploadedarchive_id is None:
        return None
    return _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)


def _get_active_taxon_from_request(request: HttpRequest) -> Optional[Taxon]:
    """Resolve active taxon scope from query string."""
    taxon_id = _parse_int_query_param_or_404(request.GET.get("taxon"), "taxon id")
    if taxon_id is None:
        return None
    return get_object_or_404(Taxon, pk=taxon_id)


def _get_album_for_user_or_404(request: HttpRequest, album_hash: str) -> Album:
    """Return an album only when it is visible to the current user."""
    return get_object_or_404(
        Album.objects.filter(Q(albumsharerole__user=request.user.caiduser) | Q(owner=request.user.caiduser)).distinct(),
        hash=album_hash,
    )


def _get_active_album_from_request(request: HttpRequest, album_hash: Optional[str] = None) -> Optional[Album]:
    """Resolve active album scope from explicit arg or query string."""
    if album_hash is None:
        album_hash = request.GET.get("album_hash")
    if not album_hash:
        return None
    return _get_album_for_user_or_404(request, album_hash)


def _get_identity_for_user_or_404(request: HttpRequest, individual_identity_id: int) -> IndividualIdentity:
    """Return an identity only when it belongs to the current user's workgroup."""
    return get_object_or_404(
        IndividualIdentity,
        pk=individual_identity_id,
        owner_workgroup=request.user.caiduser.workgroup,
    )


def _get_active_identity_from_request(
    request: HttpRequest,
    individual_identity_id: Optional[int] = None,
) -> Optional[IndividualIdentity]:
    """Resolve active identity scope from explicit arg or query string."""
    if individual_identity_id is None:
        individual_identity_id = _parse_int_query_param_or_404(
            request.GET.get("individual_identity_id"),
            "individual identity id",
        )
    if individual_identity_id is None:
        return None
    return _get_identity_for_user_or_404(request, individual_identity_id)


def _parse_identity_ids_from_request(request: HttpRequest) -> List[int]:
    """Return identity ids from repeated or comma-separated query parameters."""
    raw_values = request.GET.getlist("individual_identity_ids")
    parsed_ids = []
    for raw_value in raw_values:
        for raw_id in str(raw_value).split(","):
            raw_id = raw_id.strip()
            if not raw_id:
                continue
            parsed_ids.append(_parse_int_query_param_or_404(raw_id, "individual identity id"))
    return parsed_ids


def _get_active_identities_from_request(request: HttpRequest) -> List[IndividualIdentity]:
    """Resolve a multiple-identity sequence scope for the current user's workgroup."""
    identity_ids = _parse_identity_ids_from_request(request)
    if not identity_ids:
        return []
    identities = list(
        IndividualIdentity.objects.filter(
            pk__in=identity_ids,
            owner_workgroup=request.user.caiduser.workgroup,
        ).order_by("name", "id")
    )
    if len({identity.id for identity in identities}) != len(set(identity_ids)):
        raise Http404("Individual identity was not found.")
    return identities


def _get_locality_for_user_or_404(request: HttpRequest, locality_hash: str) -> Locality:
    """Return a locality only when it is visible to the current user's workgroup."""
    return get_object_or_404(
        Locality,
        hash=locality_hash,
        **models.user_has_access_filter_params(request.user.caiduser, "owner"),
    )


def _get_active_locality_from_request(
    request: HttpRequest,
    locality_hash: Optional[str] = None,
) -> Optional[Locality]:
    """Resolve active locality scope from explicit arg or query string."""
    if locality_hash is None:
        locality_hash = request.GET.get("locality_hash")
    if not locality_hash:
        return None
    return _get_locality_for_user_or_404(request, locality_hash)


def _build_mediafiles_scope_query_string(
    request,
    uploadedarchive_id: Optional[int] = None,
    album_hash: Optional[str] = None,
    individual_identity_id: Optional[int] = None,
    identity_is_representative: Optional[bool] = None,
    locality_hash: Optional[str] = None,
    show_overview_button: bool = False,
    taxon_verified: Optional[bool] = None,
) -> str:
    """Build a query string preserving the active mediafiles scope."""
    query_params = request.GET.copy()

    if uploadedarchive_id is not None:
        query_params["uploadedarchive_id"] = str(uploadedarchive_id)
    if album_hash is not None:
        query_params["album_hash"] = album_hash
    if individual_identity_id is not None:
        query_params["individual_identity_id"] = str(individual_identity_id)
    if identity_is_representative is not None:
        query_params["identity_is_representative"] = str(identity_is_representative).lower()
    if locality_hash is not None:
        query_params["locality_hash"] = locality_hash
    if show_overview_button:
        query_params["show_overview_button"] = "true"
    if taxon_verified is not None:
        query_params["taxon_verified"] = str(taxon_verified).lower()

    return query_params.urlencode()


def _get_filtered_mediafiles_queryset(
    request,
    uploadedarchive_id: Optional[int] = None,
    album_hash: Optional[str] = None,
    individual_identity_id: Optional[int] = None,
    individual_identity_ids: Optional[List[int]] = None,
    identity_is_representative: Optional[bool] = None,
    locality_hash: Optional[str] = None,
    show_overview_button: bool = False,
    taxon_verified: Optional[bool] = None,
    extra_filter_kwargs: Optional[dict] = None,
) -> Tuple[QuerySet, filters.MediaFileFilter, str, Optional[str]]:
    """Build the filtered mediafiles queryset shared by multiple views."""
    filter_kwargs = dict(extra_filter_kwargs or {})
    init_identification_candidates = bool(_parse_bool_query_param(request.GET.get("init_identification_candidates")))

    if uploadedarchive_id is None and request.GET.get("uploadedarchive_id"):
        uploadedarchive_id = _parse_int_query_param_or_404(request.GET.get("uploadedarchive_id"), "uploaded archive id")
    if album_hash is None:
        album_hash = request.GET.get("album_hash")
    if individual_identity_id is None and request.GET.get("individual_identity_id"):
        individual_identity_id = _parse_int_query_param_or_404(
            request.GET.get("individual_identity_id"),
            "individual identity id",
        )
    if individual_identity_ids is None:
        individual_identity_ids = _parse_identity_ids_from_request(request)
    if identity_is_representative is None:
        identity_is_representative = _parse_bool_query_param(request.GET.get("identity_is_representative"))
    if locality_hash is None:
        locality_hash = request.GET.get("locality_hash")
    if not show_overview_button:
        show_overview_button = bool(_parse_bool_query_param(request.GET.get("show_overview_button")))
    if taxon_verified is None:
        taxon_verified = _parse_bool_query_param(request.GET.get("taxon_verified"))

    if request.GET.get("taxon"):
        taxon = _get_active_taxon_from_request(request)
        page_title = f"Media files - {taxon.name}"
    elif init_identification_candidates:
        page_title = "Eligible reference files"
    else:
        page_title = "Media files"

    sequence_id = request.GET.get("sequence")
    sequence = get_object_or_404(models.Sequence, pk=sequence_id) if sequence_id else None

    mediafiles_name_suggestion = None
    if taxon_verified is not None:
        filter_kwargs["observations__taxon_verified"] = taxon_verified

    if show_overview_button:
        filter_kwargs.pop("observations__taxon_verified", None)
        mediafiles_name_suggestion = "taxon_not_verified"

    if uploadedarchive_id is not None:
        uploaded_archive = _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
        if uploaded_archive.locality_check_at is not None:
            locality_check_at = " - " + uploaded_archive.locality_check_at.strftime("%Y-%m-%d %H:%M:%S")
        else:
            locality_check_at = ""
        locality_label = uploaded_archive.localities_display or uploaded_archive.locality_at_upload
        page_title = f"Media files - {locality_label}{locality_check_at}"
        filter_kwargs["parent"] = uploaded_archive
        mediafiles_name_suggestion = f"uploaded_archive_{locality_label}{locality_check_at}"
    elif album_hash is not None:
        album = _get_album_for_user_or_404(request, album_hash)
        page_title = f"Media files - {album.name}"
        filter_kwargs["album"] = album
        mediafiles_name_suggestion = f"album_{album.name}"
    elif individual_identity_id is not None:
        individual_identity = _get_identity_for_user_or_404(request, individual_identity_id)
        page_title = f"Media files - {individual_identity.name}"
        filter_kwargs["observations__identity"] = individual_identity
        mediafiles_name_suggestion = f"individual_identity_{individual_identity.name}"
    elif individual_identity_ids:
        active_identities = _get_active_identities_from_request(request)
        identity_names = ", ".join(str(identity) for identity in active_identities[:3])
        if len(active_identities) > 3:
            identity_names += f", +{len(active_identities) - 3}"
        page_title = f"Media files - {identity_names}"
        filter_kwargs["observations__identity_id__in"] = [identity.id for identity in active_identities]
        mediafiles_name_suggestion = "individual_identities"
    elif locality_hash is not None:
        locality = _get_locality_for_user_or_404(request, locality_hash)
        page_title = f"Media files - {locality.name}"
        filter_kwargs["locality"] = locality
        mediafiles_name_suggestion = f"locality_{locality.name}"
    elif identity_is_representative is not None:
        page_title = "Media files - representative"
        filter_kwargs["observations__identity_is_representative"] = identity_is_representative
        mediafiles_name_suggestion = f"representative_identity_{str(identity_is_representative)}"

    if individual_identity_id is not None and identity_is_representative is not None:
        filter_kwargs["observations__identity_is_representative"] = identity_is_representative

    if init_identification_candidates:
        mediafiles = request.user.caiduser.workgroup.mediafiles_for_train_or_init_identification()
        mediafiles_name_suggestion = "init_identification_candidates"
    else:
        mediafiles = MediaFile.objects.filter(
            Q(album__albumsharerole__user=request.user.caiduser)
            | Q(**models.user_has_access_filter_params(request.user.caiduser, "parent__owner")),
            **filter_kwargs,
        )
    mediafile_filter_data = request.GET.copy()
    if identity_is_representative is not None:
        mediafile_filter_data.pop("identity_is_representative", None)
    if init_identification_candidates:
        mediafile_filter_data.pop("init_identification_candidates", None)
    mediafile_filter = filters.MediaFileFilter(mediafile_filter_data, queryset=mediafiles, request=request)
    full_mediafiles = mediafile_filter.qs.filter(sequence=sequence) if sequence else mediafile_filter.qs
    if identity_is_representative and not init_identification_candidates:
        observation_filters = {
            key.removeprefix("observations__"): value
            for key, value in filter_kwargs.items()
            if key.startswith("observations__")
        }
        representatives = models.filter_observations_for_identification(
            AnimalObservation.objects.filter(mediafile=OuterRef("pk"), **observation_filters),
            workgroup=request.user.caiduser.workgroup,
            representative_only=True,
        )
        full_mediafiles = full_mediafiles.filter(Exists(representatives))
    full_mediafiles = full_mediafiles.distinct()

    return full_mediafiles, mediafile_filter, page_title, mediafiles_name_suggestion


def _get_observation_records_per_page(request: HttpRequest) -> int:
    """Return a validated per-page setting for the observation review view."""
    raw_value = request.GET.get("per_page")
    if raw_value is not None:
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = OBSERVATION_PER_PAGE_OPTIONS[0]
        if value in OBSERVATION_PER_PAGE_OPTIONS:
            if request.session.get("observations_records_per_page") != value:
                request.session["observations_records_per_page"] = value
            return value
    return request.session.get("observations_records_per_page", OBSERVATION_PER_PAGE_OPTIONS[0])


def _get_observations_queryset(request: HttpRequest) -> Tuple[QuerySet, filters.AnimalObservationFilter]:
    """Return observations accessible to the current user, filtered per observation.

    This must not use the mediafile list helper: a mediafile-level identity
    filter would include every sibling observation from a matching image.
    """
    caiduser = request.user.caiduser
    observations = AnimalObservation.objects.filter(
        Q(mediafile__album__albumsharerole__user=caiduser)
        | Q(**models.user_has_access_filter_params(caiduser, "mediafile__parent__owner"))
    ).select_related(
        "mediafile",
        "mediafile__parent",
        "mediafile__locality",
        "mediafile__sequence",
        "taxon",
        "predicted_taxon",
        "identity",
        "updated_by",
        "updated_by__user",
    )
    observation_filter = filters.AnimalObservationFilter(request.GET, queryset=observations, request=request)
    return observation_filter.qs.distinct(), observation_filter


def _get_mediafiles_for_observation_export(request: HttpRequest) -> QuerySet:
    """Return complete mediafiles represented by the current observation filter.

    The filter selects observations, but the spreadsheet is intentionally
    mediafile-complete: every matching mediafile exports all its observations
    (or one blank row when it has none).  This preserves the established
    import/export round-trip format.
    """
    observation_queryset, observation_filter = _get_observations_queryset(request)
    sequence_id = _parse_int_query_param_or_404(request.GET.get("sequence"), "sequence id")
    if sequence_id is not None:
        observation_queryset = observation_queryset.filter(mediafile__sequence_id=sequence_id)

    observation_only_filter_names = (
        "taxon",
        "identity",
        "mentioned_identity",
        "orientation",
        "taxon_verified",
        "identity_is_representative",
        "has_bbox",
        "has_identity",
        "observation_type",
        "observations_per_mediafile",
        "observations_per_mediafile_min",
        "observations_per_mediafile_max",
        "multiple_in_mediafile",
        "objects_per_image",
        "objects_per_image_min",
        "objects_per_image_max",
    )
    has_observation_only_filter = any(
        observation_filter.form.cleaned_data.get(name) not in (None, "") for name in observation_only_filter_names
    )
    if has_observation_only_filter:
        mediafiles = MediaFile.objects.filter(id__in=observation_queryset.order_by().values("mediafile_id"))
    else:
        # File-context filters do not require an observation to exist.  This
        # branch is what preserves a blank spreadsheet row for empty mediafiles.
        mediafiles = MediaFile.objects.filter(
            Q(album__albumsharerole__user=request.user.caiduser)
            | Q(**models.user_has_access_filter_params(request.user.caiduser, "parent__owner"))
        )
        uploaded_archive = observation_filter.form.cleaned_data.get("uploadedarchive")
        locality = observation_filter.form.cleaned_data.get("locality")
        captured_at = observation_filter.form.cleaned_data.get("captured_at")
        if uploaded_archive is not None:
            mediafiles = mediafiles.filter(parent=uploaded_archive)
        if locality is not None:
            mediafiles = mediafiles.filter(locality=locality)
        if captured_at is not None:
            if captured_at.start is not None:
                mediafiles = mediafiles.filter(captured_at__date__gte=captured_at.start)
            if captured_at.stop is not None:
                mediafiles = mediafiles.filter(captured_at__date__lte=captured_at.stop)
        if sequence_id is not None:
            mediafiles = mediafiles.filter(sequence_id=sequence_id)
        search_value = observation_filter.form.cleaned_data.get("search")
        if search_value:
            mediafiles = mediafiles.filter(
                Q(original_filename__icontains=search_value)
                | Q(locality__name__icontains=search_value)
                | Q(observations__taxon__name__icontains=search_value)
                | Q(observations__identity__name__icontains=search_value)
                | Q(note__icontains=search_value)
            )

    return (
        mediafiles.distinct()
        .select_related("parent", "locality", "sequence")
        .prefetch_related(
            Prefetch(
                "observations",
                queryset=AnimalObservation.objects.select_related("taxon", "predicted_taxon", "identity").order_by(
                    "id"
                ),
            )
        )
        .order_by("sequence_id", "captured_at", "id")
    )


def _observation_attachment(request, response, extension):
    """Record the first nonempty observation spreadsheet generated for this account."""
    profile = request.user.caiduser
    if not profile.exported_observation_metadata:
        profile.exported_observation_metadata = True
        profile.save(update_fields=["exported_observation_metadata"])
    response["Content-Disposition"] = f"attachment; filename=observation_metadata.{extension}"
    return response


def _quick_observation_export(request):
    """Limit both the parent query and prefetched rows to the filtered observations."""
    if request.GET.get("export_scope") == "mediafiles":
        return _get_mediafiles_for_observation_export(request)
    rows, _ = _get_observations_queryset(request)
    sequence_id = _parse_int_query_param_or_404(request.GET.get("sequence"), "sequence id")
    if sequence_id is not None:
        rows = rows.filter(mediafile__sequence_id=sequence_id)
    return (
        MediaFile.objects.filter(pk__in=rows.order_by().values("mediafile_id"))
        .select_related("parent", "locality", "sequence")
        .prefetch_related(Prefetch("observations", queryset=rows.order_by("pk")))
        .order_by("sequence_id", "captured_at", "id")
    )


@login_required
def download_csv_for_observations_view(request: HttpRequest) -> HttpResponse:
    """Download import-compatible metadata for the requested observation scope."""
    mediafiles = _quick_observation_export(request)
    df = _sequence_export_dataframe(mediafiles, request, SEQUENCE_EXPORT_DEFAULT_COLUMNS)
    if df.empty:
        return HttpResponse("No data available to export.", content_type="text/plain")
    response = HttpResponse(df.to_csv(index=False), content_type="text/csv")
    return _observation_attachment(request, response, "csv")


@login_required
def download_xlsx_for_observations_view(request: HttpRequest) -> HttpResponse:
    """Download import-compatible XLSX for the requested observation scope."""
    mediafiles = _quick_observation_export(request)
    df = _sequence_export_dataframe(mediafiles, request, SEQUENCE_EXPORT_DEFAULT_COLUMNS)
    if df.empty:
        return HttpResponse("No data available to export.", content_type="text/plain")
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        model_tools.convert_datetime_to_naive(df).to_excel(writer, index=False, sheet_name="Observations")
    output.seek(0)
    response = HttpResponse(output, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    return _observation_attachment(request, response, "xlsx")


@login_required
def prepare_observation_download(request: HttpRequest) -> HttpResponse:
    """Prepare selected observations, falling back to the current filter without a selection."""
    mediafiles = _get_mediafiles_for_observation_export(request)

    export_observations, _ = _get_observations_queryset(request)
    export_observations = export_observations.filter(mediafile_id__in=mediafiles.values("id"))
    scope = request.POST.get("export_scope", "")
    beta_stability = scope in {"beta_selected", "beta_matching"}
    if beta_stability:
        scope = scope.removeprefix("beta_")
    requested_ids = request.POST.getlist("selected_observation_ids")
    all_filtered = request.POST.get("select_all_filtered") == "on"
    selected = scope != "matching" and (bool(requested_ids) or all_filtered)
    if scope == "selected" and not selected:
        return HttpResponseBadRequest("Select observations before exporting.")
    if selected and not all_filtered:
        requested_pks = [int(value) for value in requested_ids if value.isdigit()]
        export_observations = export_observations.filter(pk__in=requested_pks)
    if scope == "selected":
        editable_files = MediaFile.objects.for_user(request.user.caiduser)
        export_observations = export_observations.filter(mediafile_id__in=editable_files.values("pk"))
    observation_ids = list(export_observations.values_list("pk", flat=True))
    if selected:
        mediafiles = mediafiles.filter(observations__id__in=observation_ids).distinct()
    mediafile_ids = list(mediafiles.values_list("id", flat=True))
    return_url = reverse("caidapp:observations")
    if request.GET:
        return_url = f"{return_url}?{request.GET.urlencode()}"
    return workflow_selection.start(
        request,
        "observations",
        mediafile_ids,
        return_url,
        beta_stability=beta_stability,
        observations=observation_ids if selected or beta_stability else None,
        beta_ids=observation_ids,
    )


def _format_time_offset(seconds: float, signed: bool = True) -> str:
    """Format a time span within a sequence, such as ``+1 min 04 s``."""
    seconds = int(round(seconds))
    prefix = "+" if signed and seconds > 0 else ""
    if seconds < 60:
        return f"{prefix}{seconds} s"
    if seconds < 3600:
        return f"{prefix}{seconds // 60} min {seconds % 60:02d} s"
    return f"{prefix}{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def _sequence_frames(observations, captured_at_start) -> list[dict]:
    """Arrange a sequence's observations as media-file frames in capture order.

    Every media file appears once, with its detections numbered so the numbers on the
    preview match the selectable rows below it. No-detection placeholders get no number.
    """
    frames = {}
    for observation in observations:
        frames.setdefault(observation.mediafile_id, []).append(observation)
    ordered = sorted(
        frames.values(),
        key=lambda members: (
            members[0].mediafile.captured_at is None,
            members[0].mediafile.captured_at or datetime.datetime.min.replace(tzinfo=datetime.timezone.utc),
            members[0].mediafile_id,
        ),
    )
    result = []
    for members in ordered:
        members = sorted(members, key=lambda observation: (observation.is_no_detection_placeholder, observation.id))
        number = 0
        for observation in members:
            observation.sequence_box_number = None
            observation.sequence_box_style = None
            if observation.is_no_detection_placeholder:
                continue
            number += 1
            observation.sequence_box_number = number
            bbox = (
                observation.bbox_x_center,
                observation.bbox_y_center,
                observation.bbox_width,
                observation.bbox_height,
            )
            if all(value is not None for value in bbox) and bbox[2] > 0 and bbox[3] > 0:
                left = (observation.bbox_x_center - observation.bbox_width / 2) * 100
                top = (observation.bbox_y_center - observation.bbox_height / 2) * 100
                observation.sequence_box_style = (
                    f"left:{left:.2f}%;top:{top:.2f}%;"
                    f"width:{observation.bbox_width * 100:.2f}%;height:{observation.bbox_height * 100:.2f}%"
                )
        mediafile = members[0].mediafile
        if mediafile.captured_at and captured_at_start:
            offset_label = _format_time_offset((mediafile.captured_at - captured_at_start).total_seconds())
        else:
            offset_label = "Time unknown"
        result.append(
            {
                "mediafile": mediafile,
                "observations": members,
                "boxes": [observation for observation in members if observation.sequence_box_style],
                "offset_label": offset_label,
                "detection_count": number,
            }
        )
    return result


@login_required
def observations(request: HttpRequest) -> HttpResponse:
    """Review observations, shown by default as sequences that contain their detections."""
    group_by = request.GET.get("group")
    if group_by not in {"sequence", "mediafile", "identity", "none"}:
        group_by = "sequence"
    view_mode = request.GET.get("view", "cards")
    if view_mode not in {"cards", "large_cards", "list"}:
        view_mode = "cards"
    preview_mode = request.GET.get("preview", "full")
    if preview_mode not in {"full", "bbox"}:
        preview_mode = "full"
    sort_by = request.GET.get("sort", "captured_asc")
    if sort_by not in {
        "captured_desc",
        "captured_asc",
        "locality",
        "filename",
        "taxon",
        "identity",
        "observation_id",
    }:
        sort_by = "captured_asc"
    records_per_page = _get_observation_records_per_page(request)
    observation_queryset, observation_filter = _get_observations_queryset(request)

    sequence_id = _parse_int_query_param_or_404(request.GET.get("sequence"), "sequence id")
    if sequence_id is not None:
        observation_queryset = observation_queryset.filter(mediafile__sequence_id=sequence_id)

    matching_mediafiles = _get_mediafiles_for_observation_export(request)
    if sequence_id is not None:
        matching_mediafiles = matching_mediafiles.filter(sequence_id=sequence_id)
    editable_mediafiles = MediaFile.objects.for_user(request.user.caiduser).filter(
        id__in=matching_mediafiles.order_by().values("id")
    )
    editable_observations = observation_queryset.filter(mediafile_id__in=editable_mediafiles.order_by().values("id"))
    editable_sequence_ids = (
        editable_observations.exclude(mediafile__sequence_id__isnull=True)
        .order_by()
        .values_list("mediafile__sequence_id", flat=True)
        .distinct()
    )
    form_bulk_processing = MediaFileBulkForm(
        request.POST or None,
        workgroup=request.user.caiduser.workgroup,
    )
    if request.method == "POST":
        if request.POST.get("select_all_filtered") == "on":
            selected_observations = editable_observations
        else:
            requested_observation_ids = {
                int(value)
                for value in request.POST.getlist("selected_observation_ids")
                if str(value).isdigit() and int(value) > 0
            }
            selected_observations = editable_observations.filter(id__in=requested_observation_ids)
        selected_observation_ids = list(selected_observations.values_list("id", flat=True))
        selected_mediafile_ids = sorted(set(selected_observations.values_list("mediafile_id", flat=True)))
        selected_sequence_ids = sorted(
            set(
                selected_observations.exclude(mediafile__sequence_id__isnull=True).values_list(
                    "mediafile__sequence_id", flat=True
                )
            )
        )
        observation_field_actions = {
            "btnBulkProcessing_id_taxon": "taxon",
            "btnBulkProcessing_id_identity": "identity",
            "btnBulkProcessing_id_identity_is_representative": "identity_is_representative",
            "btnBulkProcessing_id_taxon_verified": "taxon_verified",
        }
        selection_actions = {
            "btnAppendNote",
            "btnRedetectBboxes",
            "btnFillMissingBboxes",
            "btnBulkProcessing_set_full_image_bbox",
            "btnBulkProcessing_remove_bbox",
            "btnDeleteObservations",
            "btnCreateSequence",
            "btnDissolveSequences",
            "btnExtractFilenameMetadata",
            "btnDownloadObservations",
            "btnAnnotatePairs",
            "btnChangeDatetime",
            "btnDeleteMediafiles",
            "btnReclassifyTaxa",
            *observation_field_actions,
        }
        requested_actions = selection_actions.intersection(request.POST)
        if len(requested_actions) > 1:
            return HttpResponseBadRequest("Choose one bulk action at a time.")
        requested_selection_action = next(iter(requested_actions), None)
        if requested_selection_action and not selected_observation_ids:
            messages.warning(request, "Select at least one editable observation.")
            return redirect(request.get_full_path())

        if "btnDownloadSequences" in request.POST:
            # The sequence export works on whole media files, with every observation they contain.
            if request.POST["btnDownloadSequences"] == "matching":
                export_mediafile_ids = list(editable_mediafiles.order_by().values_list("id", flat=True))
            else:
                export_mediafile_ids = selected_mediafile_ids
            if not export_mediafile_ids:
                messages.warning(request, "Select at least one editable observation.")
                return redirect(request.get_full_path())
            return workflow_selection.start(request, "sequences", export_mediafile_ids, request.get_full_path())

        if "btnAppendNote" in request.POST:
            return _append_mediafile_notes(request, selected_mediafile_ids)

        if requested_selection_action == "btnChangeDatetime":
            return bulk_review.change_time(request, selected_mediafile_ids)

        if requested_selection_action == "btnDeleteMediafiles":
            return bulk_review.review_or_delete(request, selected_mediafile_ids)

        if requested_selection_action == "btnReclassifyTaxa":
            if not can_use_staff_actions(request):
                raise PermissionDenied
            return _start_selected_reclassification(request, selected_mediafile_ids)

        if requested_selection_action == "btnRedetectBboxes":
            from .views_bbox import prepare_redetection

            return prepare_redetection(request, selected_mediafile_ids)

        if requested_selection_action == "btnFillMissingBboxes":
            from .views_bbox import prepare_fill_missing

            return prepare_fill_missing(request, selected_mediafile_ids, selected_observation_ids)

        if requested_selection_action in {
            "btnBulkProcessing_set_full_image_bbox",
            "btnBulkProcessing_remove_bbox",
        }:
            updated_at = django.utils.timezone.now()
            bbox_values = (
                (0.5, 0.5, 1.0, 1.0)
                if requested_selection_action.endswith("full_image_bbox")
                else (None, None, None, None)
            )
            # Keep per-observation save signals so a changed bbox invalidates all its embeddings.
            for observation in selected_observations:
                (
                    observation.bbox_x_center,
                    observation.bbox_y_center,
                    observation.bbox_width,
                    observation.bbox_height,
                ) = bbox_values
                observation.updated_by = request.user.caiduser
                observation.updated_at = updated_at
                observation.save(update_fields=[*OBSERVATION_BBOX_MODEL_FIELDS, "updated_by", "updated_at"])
            MediaFile.objects.filter(id__in=selected_mediafile_ids).update(
                updated_by=request.user.caiduser,
                updated_at=updated_at,
            )
            changed_observation_count = len(selected_observation_ids)
            action_label = (
                "Set full-image bbox on"
                if requested_selection_action.endswith("full_image_bbox")
                else "Removed bbox from"
            )
            messages.success(request, f"{action_label} {changed_observation_count} observations.")
            return redirect(request.get_full_path())

        if requested_selection_action == "btnDeleteObservations":
            return bulk_review.review_or_delete(request, selected_mediafile_ids, selected_observation_ids)

        if requested_selection_action in observation_field_actions:
            if not form_bulk_processing.is_valid():
                messages.error(request, "The bulk value is not valid.")
                return redirect(request.get_full_path())
            field_name = observation_field_actions[requested_selection_action]
            field_value = form_bulk_processing.cleaned_data[field_name]
            member = request.user.caiduser
            is_taxon_edit = field_name in {"taxon", "taxon_verified"}
            if not member.can_edit("taxon" if is_taxon_edit else "identity"):
                raise PermissionDenied
            if field_name == "taxon_verified":
                return _review_taxa(request, selected_observations, requested_selection_action, field_value)
            with transaction.atomic():
                updated_at = django.utils.timezone.now()
                changed_ids = []
                skipped_count = 0
                # Lock parents first, in the same order as the observation editor.
                files = MediaFile.objects.for_user(member).filter(pk__in=selected_mediafile_ids)
                locked_ids = list(files.order_by("pk").select_for_update().values_list("pk", flat=True))
                targets = (
                    AnimalObservation.objects.filter(pk__in=selected_observation_ids, mediafile_id__in=locked_ids)
                    .order_by("pk")
                    .select_for_update()
                )
                for observation in targets:
                    if (
                        field_name == "identity_is_representative"
                        and field_value
                        and (not observation.identity_id or observation.is_no_detection_placeholder)
                    ):
                        skipped_count += 1
                        continue
                    previous_value = (
                        getattr(observation, f"{field_name}_id", None)
                        if field_name in {"taxon", "identity"}
                        else getattr(observation, field_name)
                    )
                    new_value = (
                        field_value.id
                        if field_name in {"taxon", "identity"} and field_value is not None
                        else field_value
                    )
                    if previous_value == new_value:
                        continue
                    setattr(observation, field_name, field_value)
                    update_fields = [field_name, "updated_by", "updated_at"]
                    if field_name == "taxon":
                        observation.taxon_verified = False
                        observation.taxon_verified_at = None
                        update_fields.extend(["taxon_verified", "taxon_verified_at"])
                    if field_name == "identity":
                        observation.identity_is_representative = False
                        update_fields.append("identity_is_representative")
                    observation.updated_by = request.user.caiduser
                    observation.updated_at = updated_at
                    observation.save(update_fields=update_fields)
                    changed_ids.append(observation.pk)
                changed = AnimalObservation.objects.filter(pk__in=changed_ids)
                MediaFile.objects.filter(id__in=changed.values("mediafile_id")).update(
                    updated_by=request.user.caiduser, updated_at=updated_at
                )
                if is_taxon_edit:
                    _refresh_taxon_archive_statuses(changed)
            messages.success(request, f"Updated {field_name.replace('_', ' ')} on {len(changed_ids)} observations.")
            if skipped_count:
                messages.warning(request, f"Skipped {skipped_count} observations without an identity.")
            return redirect(request.get_full_path())

        if "btnCreateSequence" in request.POST:
            result = _create_sequence_from_mediafiles(request.user.caiduser, selected_mediafile_ids)
            if result["status"] == "empty":
                messages.warning(request, "No editable media files matched the selection.")
            elif result["status"] == "multiple_archives":
                messages.error(request, "Selected media files must belong to the same upload to create a sequence.")
            elif result["status"] == "already_one_sequence":
                messages.info(request, "Selected media files already form one complete sequence.")
            else:
                messages.success(request, f"Created a new sequence from {result['mediafile_count']} media files.")
            return redirect(request.get_full_path())

        if "btnDissolveSequences" in request.POST:
            if not selected_sequence_ids:
                messages.warning(request, "The selected observations do not belong to a sequence.")
                return redirect(request.get_full_path())
            complete_sequence_mediafile_ids = list(
                MediaFile.objects.for_user(request.user.caiduser)
                .filter(sequence_id__in=selected_sequence_ids)
                .values_list("id", flat=True)
            )
            dissolved_count = _dissolve_mediafiles_into_singleton_sequences(
                request.user.caiduser, complete_sequence_mediafile_ids
            )
            if dissolved_count:
                messages.success(
                    request,
                    f"Split {len(selected_sequence_ids)} complete containing sequences; "
                    f"moved {dissolved_count} media files into single-media sequences.",
                )
            else:
                messages.info(request, "The containing sequences are already single-media sequences.")
            return redirect(request.get_full_path())

        if "btnExtractFilenameMetadata" in request.POST:
            return _start_filename_metadata(
                request,
                selected_mediafile_ids,
                request.get_full_path(),
                "Observations",
            )

        if requested_selection_action == "btnAnnotatePairs":
            from .views_pair_review import start_review

            return start_review(request, selected_observations)

        if "btnDownloadObservations" in request.POST:
            return workflow_selection.start(
                request,
                "observations",
                selected_mediafile_ids,
                request.get_full_path(),
                observations=None,
                beta_ids=selected_observation_ids,
            )

    if sort_by == "captured_desc":
        group_sort_expression = Max("mediafile__captured_at")
    elif sort_by == "captured_asc":
        group_sort_expression = Min("mediafile__captured_at")
    elif sort_by == "locality":
        group_sort_expression = Min("mediafile__locality__name")
    elif sort_by == "filename":
        group_sort_expression = Min("mediafile__original_filename")
    elif sort_by == "identity":
        group_sort_expression = Min("identity__name")
    elif sort_by == "taxon":
        group_sort_expression = Min("taxon__name")
    else:
        group_sort_expression = Min("id")

    def group_sort_order(field):
        return field.desc(nulls_last=True) if sort_by == "captured_desc" else field.asc(nulls_last=True)

    if sort_by == "captured_desc":
        observation_ordering = [F("mediafile__captured_at").desc(nulls_last=True), "mediafile_id", "id"]
    elif sort_by == "captured_asc":
        observation_ordering = [F("mediafile__captured_at").asc(nulls_last=True), "mediafile_id", "id"]
    elif sort_by == "locality":
        observation_ordering = [
            F("mediafile__locality__name").asc(nulls_last=True),
            "mediafile__captured_at",
            "mediafile_id",
            "id",
        ]
    elif sort_by == "filename":
        observation_ordering = [F("mediafile__original_filename").asc(nulls_last=True), "mediafile_id", "id"]
    elif sort_by == "taxon":
        observation_ordering = [F("taxon__name").asc(nulls_last=True), "mediafile__captured_at", "mediafile_id", "id"]
    elif sort_by == "identity":
        observation_ordering = [
            F("identity__name").asc(nulls_last=True),
            "mediafile__captured_at",
            "mediafile_id",
            "id",
        ]
    else:
        observation_ordering = ["id"]

    # Sequence and media file groups are paginated whole, so a page never shows part of one.
    # Media files without a sequence form their own group instead of one shared "No sequence" group.
    paginate_whole_groups = group_by in {"sequence", "mediafile"}
    if paginate_whole_groups:
        if group_by == "sequence":
            group_key_fields = ["mediafile__sequence_id", "unsequenced_mediafile_id"]
            group_rows = observation_queryset.order_by().annotate(
                unsequenced_mediafile_id=Case(
                    When(mediafile__sequence_id__isnull=True, then=F("mediafile_id")),
                    default=Value(None),
                    output_field=IntegerField(),
                )
            )
        else:
            group_key_fields = ["mediafile_id"]
            group_rows = observation_queryset.order_by()
        group_rows = (
            group_rows.values(*group_key_fields)
            .annotate(observation_group_sort=group_sort_expression)
            .order_by(group_sort_order(F("observation_group_sort")), *group_key_fields)
        )
        paginator = Paginator(group_rows, per_page=records_per_page)
        page_obj, _, page_context = _prepare_page(paginator, request=request)
        page_group_keys = [tuple(row[field] for field in group_key_fields) for row in page_obj.object_list]
        group_position = {key: position for position, key in enumerate(page_group_keys)}
        if group_by == "sequence":
            page_filter = Q(mediafile__sequence_id__in=[key[0] for key in page_group_keys if key[0]]) | Q(
                mediafile__sequence_id__isnull=True,
                mediafile_id__in=[key[1] for key in page_group_keys if not key[0]],
            )

            def observation_group_key(observation):
                sequence_key = observation.mediafile.sequence_id
                return (sequence_key, None if sequence_key else observation.mediafile_id)

        else:
            page_filter = Q(mediafile_id__in=[key[0] for key in page_group_keys])

            def observation_group_key(observation):
                return (observation.mediafile_id,)

        observations_on_page = sorted(
            observation_queryset.filter(page_filter).order_by(*observation_ordering),
            key=lambda observation: group_position.get(observation_group_key(observation), len(group_position)),
        )
        number_of_observations = observation_queryset.order_by().values("pk").distinct().count()
    else:
        group_ordering = []
        if group_by == "identity":
            observation_queryset = observation_queryset.annotate(
                observation_group_sort=Window(expression=group_sort_expression, partition_by=[F("identity_id")])
            )
            group_ordering = [group_sort_order(F("observation_group_sort")), F("identity_id").asc(nulls_last=True)]
        observation_queryset = observation_queryset.order_by(*group_ordering, *observation_ordering)
        paginator = _BrowsePaginator(observation_queryset, per_page=records_per_page)
        page_obj, _, page_context = _prepare_page(paginator, request=request)
        observations_on_page = list(page_obj.object_list)
        number_of_observations = paginator.count
    page_observation_ids = [observation.id for observation in observations_on_page]
    editable_observation_ids = set(
        editable_observations.filter(id__in=page_observation_ids).values_list("id", flat=True)
    )
    page_sequence_ids = {
        observation.mediafile.sequence_id
        for observation in observations_on_page
        if observation.mediafile.sequence_id is not None
    }
    page_sequence_mediafile_counts = dict(
        MediaFile.objects.for_user(request.user.caiduser)
        .filter(sequence_id__in=page_sequence_ids)
        .values("sequence_id")
        .annotate(mediafile_count=Count("id"))
        .values_list("sequence_id", "mediafile_count")
    )
    for observation in observations_on_page:
        observation.bulk_editable = observation.id in editable_observation_ids
        observation.containing_sequence_mediafile_count = page_sequence_mediafile_counts.get(
            observation.mediafile.sequence_id, 0
        )

    groups = []
    group_lookup = {}
    for observation in observations_on_page:
        if group_by == "sequence" and observation.mediafile.sequence_id:
            key = ("sequence", observation.mediafile.sequence_id)
            label = f"Sequence {observation.mediafile.sequence.local_id or observation.mediafile.sequence_id}"
        elif group_by in {"sequence", "mediafile"}:
            key = ("mediafile", observation.mediafile_id)
            label = observation.mediafile.original_filename or f"Media file {observation.mediafile_id}"
        elif group_by == "identity":
            key = ("identity", observation.identity_id)
            label = observation.identity.name if observation.identity_id else "No identity"
        else:
            key = ("observation", observation.id)
            label = None
        group = group_lookup.get(key)
        if group is None:
            group_id = "-".join(str(part) if part is not None else "none" for part in key)
            group = {
                "id": group_id,
                "kind": key[0],
                "label": label,
                "observations": [],
                "is_collapsible": group_by != "none",
            }
            group_lookup[key] = group
            groups.append(group)
        group["observations"].append(observation)

    for group in groups:
        group_observations = group["observations"]
        observations_by_mediafile = {}
        for observation in group_observations:
            observations_by_mediafile.setdefault(observation.mediafile_id, []).append(observation)
        real_observations = [obs for obs in group_observations if not obs.is_no_detection_placeholder]
        group["object_count"] = len(real_observations)
        group["placeholder_count"] = len(group_observations) - len(real_observations)
        group["missing_taxon"] = any(not obs.taxon_id for obs in real_observations)
        group["individuals_summary"] = summarize_individuals(
            (members[0].mediafile.media_type, members) for members in observations_by_mediafile.values()
        )
        group["summary_title"] = {
            "sequence": "Sequence summary",
            "mediafile": "Media file summary",
            "identity": "Identity summary",
        }.get(group["kind"], "Observation summary")
        group["taxons"] = sorted(
            {obs.taxon_id: obs.taxon for obs in real_observations if obs.taxon_id}.values(),
            key=lambda taxon: (str(taxon), taxon.pk),
        )
        group["identities"] = sorted(
            {obs.identity_id: obs.identity for obs in real_observations if obs.identity_id}.values(),
            key=lambda identity: (str(identity), identity.pk),
        )
        group["localities"] = sorted(
            {
                obs.mediafile.locality_id: obs.mediafile.locality
                for obs in group_observations
                if obs.mediafile.locality_id
            }.values(),
            key=lambda locality: (locality.name, locality.pk),
        )
        group["primary_locality"] = group["localities"][0] if group["localities"] else None
        group["additional_localities"] = group["localities"][1:]
        group["sequence_count"] = len(
            {obs.mediafile.sequence_id for obs in group_observations if obs.mediafile.sequence_id}
        )
        group["mediafile_count"] = len({observation.mediafile_id for observation in group_observations})
        group["bbox_count"] = sum(observation.bbox_x_center is not None for observation in real_observations)
        captured_values = [
            observation.mediafile.captured_at
            for observation in group_observations
            if observation.mediafile.captured_at is not None
        ]
        group["captured_at_start"] = min(captured_values) if captured_values else None
        group["captured_at_end"] = max(captured_values) if captured_values else None
        # Long sequences are summarized in full but render only their first members.
        group["visible_observations"] = group_observations[:OBSERVATION_GROUP_RENDER_LIMIT]
        group["hidden_observation_count"] = len(group_observations) - len(group["visible_observations"])
        if group["kind"] == "sequence":
            group["frames"] = _sequence_frames(group["visible_observations"], group["captured_at_start"])
            group["sequence_mediafile_count"] = group_observations[0].containing_sequence_mediafile_count
            if group["captured_at_start"] and group["captured_at_end"] != group["captured_at_start"]:
                group["duration_label"] = _format_time_offset(
                    (group["captured_at_end"] - group["captured_at_start"]).total_seconds(), signed=False
                )

    filter_chips = []

    def add_filter_chip(label, *keys):
        query = request.GET.copy()
        for key in (*keys, "page"):
            query.pop(key, None)
        filter_chips.append((label, query))

    for field in observation_filter.form:
        if getattr(field.field, "empty_label", None) == "---------":
            field.field.empty_label = "Any"
        if field.name in {"search", "captured_at"} or field.value() in (None, "", "unknown", []):
            continue
        if field.name.startswith("objects_per_image"):
            add_filter_chip(field.label, field.name, "multiple_in_mediafile")
        else:
            add_filter_chip(field.label, field.name)
    if any(observation_filter.form["captured_at"].value() or ()):
        add_filter_chip("Captured", "captured_at_min", "captured_at_max")
    if sequence_id is not None:
        add_filter_chip("Sequence", "sequence")
    active_filter_count = len(filter_chips)
    display_query = request.GET.copy()
    for key in list(display_query):
        if key not in {"view", "preview", "group", "sort", "per_page"}:
            del display_query[key]

    # Project identifiers only. The permission and album joins can repeat rows.
    editable_counts = (
        editable_observations.order_by()
        .values("pk", "mediafile_id", "mediafile__sequence_id")
        .aggregate(
            observations=Count("pk", distinct=True),
            files=Count("mediafile_id", distinct=True),
            sequences=Count("mediafile__sequence_id", distinct=True),
            sequenced_files=Count("mediafile_id", distinct=True, filter=Q(mediafile__sequence_id__isnull=False)),
        )
    )
    editable_sequence_mediafile_count = (
        (MediaFile.objects.for_user(request.user.caiduser).filter(sequence_id__in=editable_sequence_ids).count())
        if editable_counts["sequences"]
        else 0
    )
    context = {
        **page_context,
        "page_title": "Observations",
        "filter": observation_filter,
        "observation_groups": groups,
        "group_by": group_by,
        "sort_by": sort_by,
        "view_mode": view_mode,
        "preview_mode": preview_mode,
        "records_per_page": records_per_page,
        "observation_per_page_options": OBSERVATION_PER_PAGE_OPTIONS,
        "number_of_observations": number_of_observations,
        "number_of_groups": paginator.count if paginate_whole_groups else None,
        "groups_may_be_partial": not paginate_whole_groups and page_obj.has_other_pages(),
        "number_of_mediafiles": matching_mediafiles.order_by().values("pk").count(),
        "can_annotate_pairs": request.user.caiduser.can_edit("identity"),
        "can_use_observation_bulk_actions": request.user.caiduser.can_edit("other"),
        "can_start_reclassification": can_use_staff_actions(request),
        "can_edit_observation_taxa": request.user.caiduser.can_edit("taxon"),
        "active_observation_filters": active_filter_count,
        "observation_filter_chips": filter_chips,
        "has_observation_groups": any(len(group["observations"]) > 1 for group in groups),
        "has_observation_query": active_filter_count > 0 or bool(observation_filter.form["search"].value()),
        "observation_display_query": display_query,
        "reference_counts": dict(
            editable_observations.filter(identity_is_representative=True, identity_id__isnull=False)
            .order_by()
            .values("identity_id")
            .annotate(total=Count("pk", distinct=True))
            .values_list("identity_id", "total")
        ),
        "number_of_editable_observations": editable_counts["observations"],
        "number_of_editable_observation_mediafiles": editable_counts["files"],
        "number_of_editable_observation_sequences": editable_counts["sequences"],
        "number_of_editable_observation_sequence_mediafiles": editable_counts["sequenced_files"],
        "number_of_mediafiles_in_editable_observation_sequences": editable_sequence_mediafile_count,
        "form_bulk_processing": form_bulk_processing,
    }
    return render(request, "caidapp/observations.html", add_querystring_to_context(request, context))


@login_required
def representative_mediafiles_redirect(request):
    """Backward-compatible redirect to the unified media files view."""
    query_params = request.GET.copy()
    query_params["identity_is_representative"] = "true"
    return redirect(f"{reverse('caidapp:media_files')}?{query_params.urlencode()}")


def _verification_taxon_group_label(mediafile: MediaFile) -> str:
    """Return a display label used for grouping verification cards."""
    taxons = mediafile.taxons
    if not taxons:
        return "No taxon"
    if len(taxons) == 1:
        return str(taxons[0])
    return "Mixed taxa: " + ", ".join(str(taxon) for taxon in taxons)


def _annotate_verification_taxon_groups(form_objects) -> None:
    """Mark form instances where a taxon group heading should be rendered."""
    previous_label = None
    for mediafile_form in form_objects:
        label = _verification_taxon_group_label(mediafile_form.instance)
        mediafile_form.instance.verification_taxon_group_label = label
        mediafile_form.instance.starts_verification_taxon_group = label != previous_label
        previous_label = label


def _build_sequence_scope_query_string(
    request,
    uploadedarchive_id: Optional[int] = None,
    album_hash: Optional[str] = None,
    individual_identity_id: Optional[int] = None,
    identity_is_representative: Optional[bool] = None,
    locality_hash: Optional[str] = None,
    show_overview_button: bool = False,
    taxon_verified: Optional[bool] = None,
) -> str:
    """Build a query string preserving the active sequence scope."""
    return _build_mediafiles_scope_query_string(
        request,
        uploadedarchive_id=uploadedarchive_id,
        album_hash=album_hash,
        individual_identity_id=individual_identity_id,
        identity_is_representative=identity_is_representative,
        locality_hash=locality_hash,
        show_overview_button=show_overview_button,
        taxon_verified=taxon_verified,
    )


def _get_sequences_queryset_from_mediafiles(full_mediafiles: QuerySet) -> QuerySet:
    """Return sequences derived from a filtered mediafile queryset."""
    scoped_mediafiles = full_mediafiles.exclude(sequence__isnull=True)
    first_captured_at = (
        scoped_mediafiles.filter(sequence=OuterRef("pk")).order_by("captured_at", "id").values("captured_at")[:1]
    )
    first_mediafile_id = (
        scoped_mediafiles.filter(sequence=OuterRef("pk")).order_by("captured_at", "id").values("id")[:1]
    )
    sequence_ids = scoped_mediafiles.values("sequence_id")

    sequences = (
        models.Sequence.objects.filter(id__in=Subquery(sequence_ids))
        .annotate(
            first_captured_at=Subquery(first_captured_at),
            first_mediafile_id=Subquery(first_mediafile_id),
            mediafile_count=Count("mediafile"),
        )
        .order_by("first_captured_at", "first_mediafile_id", "pk")
    )
    return sequences


SEQUENCE_PER_PAGE_OPTIONS = [12, 24, 48, 96, 192]
SEQUENCE_SORT_OPTIONS = {
    "captured_desc": {"label": "Newest first", "order_by": ("-first_captured_at", "-first_mediafile_id", "-pk")},
    "captured_asc": {"label": "Oldest first", "order_by": ("first_captured_at", "first_mediafile_id", "pk")},
    "count_desc": {
        "label": "Media file count: most first",
        "order_by": ("-mediafile_count", "-first_captured_at", "-pk"),
    },
    "count_asc": {
        "label": "Media file count: fewest first",
        "order_by": ("mediafile_count", "first_captured_at", "pk"),
    },
    "sequence_asc": {
        "label": "Sequence ID within upload: ascending",
        "order_by": ("local_id", "first_captured_at", "pk"),
    },
    "sequence_desc": {
        "label": "Sequence ID within upload: descending",
        "order_by": ("-local_id", "-first_captured_at", "-pk"),
    },
}


def _get_sequence_records_per_page(request, explicit_value: Optional[int] = None) -> int:
    """Return validated per-page value for sequence view."""
    raw_value = explicit_value if explicit_value is not None else request.GET.get("per_page")
    try:
        value = int(raw_value) if raw_value is not None else request.session.get("mediafiles_records_per_page", 24)
    except (TypeError, ValueError):
        value = 24
    if value not in SEQUENCE_PER_PAGE_OPTIONS:
        value = 24
    return value


def _get_sequence_sort(request) -> str:
    """Return validated sort key for sequence view."""
    sort = request.GET.get("sort", "captured_desc")
    if sort not in SEQUENCE_SORT_OPTIONS:
        return "captured_desc"
    return sort


def _scope_taxon_verification_files(request, mediafiles, taxon):
    """Apply observation-level verification eligibility to the media browser filters."""
    pending = models.get_mediafiles_with_missing_verification(
        request.user.caiduser, taxon_id=taxon.pk if taxon else None
    )
    return mediafiles.filter(pk__in=pending.order_by().values("pk"))


def _next_verification_mediafile_id(mediafiles, current, sort_key):
    """Follow the same sequence and media file order as the verification list."""
    if current.sequence_id:
        siblings = list(
            mediafiles.filter(sequence_id=current.sequence_id)
            .order_by("captured_at", "pk")
            .values_list("pk", flat=True)
        )
        if current.pk in siblings:
            index = siblings.index(current.pk)
            if index + 1 < len(siblings):
                return siblings[index + 1]

    current_entry = (False, current.sequence_id) if current.sequence_id else (True, current.pk)
    entries = iter(
        _ordered_sequence_entries(mediafiles, _get_sequences_queryset_from_mediafiles(mediafiles), sort_key).iterator()
    )
    for standalone, entry_id, *_entry_fields in entries:
        if (standalone, entry_id) == current_entry:
            next_entry = next(entries, None)
            if next_entry is None:
                return None
            return next_entry[1] if next_entry[0] else next_entry[3]
    return None


def _ordered_sequence_entries(full_mediafiles, sequence_queryset, sort_key):
    """Order lightweight media file and sequence entries for the browser and review queue."""
    page_fields = (
        "is_standalone",
        "item_id",
        "first_captured_at",
        "first_mediafile_id",
        "mediafile_count",
        "local_id",
    )
    sequence_entries = sequence_queryset.order_by().annotate(is_standalone=Value(False), item_id=F("pk"))
    standalone_entries = (
        full_mediafiles.filter(sequence__isnull=True)
        .order_by()
        .annotate(
            is_standalone=Value(True),
            item_id=F("pk"),
            first_captured_at=F("captured_at"),
            first_mediafile_id=F("pk"),
            mediafile_count=Value(1),
            # PostgreSQL needs the SQL NULL typed to match Sequence.local_id in the UNION.
            local_id=Cast(Value(None), output_field=IntegerField()),
        )
    )
    order_by = SEQUENCE_SORT_OPTIONS[sort_key]["order_by"]
    order_by = tuple({"pk": "item_id", "-pk": "-item_id"}.get(field, field) for field in order_by)
    if sort_key.startswith("sequence_"):
        order_by = ("is_standalone", *order_by)
    else:
        order_by = (*order_by, "is_standalone")
    return (
        sequence_entries.values_list(*page_fields)
        .union(standalone_entries.values_list(*page_fields), all=True)
        .order_by(*order_by)
    )


def _resolve_selected_mediafile_ids_from_post(request, filtered_mediafiles: Optional[QuerySet] = None) -> List[int]:
    """Resolve bulk-selected mediafiles from sequence and mediafile checkboxes."""
    if request.POST.get("select_all_filtered") == "on":
        if filtered_mediafiles is None:
            raise ValueError("Filtered mediafiles are required for an all-filtered selection")
        writable = MediaFile.objects.for_user(request.user.caiduser)
        return list(writable.filter(pk__in=filtered_mediafiles.order_by().values("pk")).values_list("pk", flat=True))
    selected_sequence_ids = [int(v) for v in request.POST.getlist("selected_sequence_ids") if str(v).isdigit()]
    selected_mediafile_ids = {int(v) for v in request.POST.getlist("selected_mediafile_ids") if str(v).isdigit()}
    deselected_mediafile_ids = {int(v) for v in request.POST.getlist("deselected_mediafile_ids") if str(v).isdigit()}

    if selected_sequence_ids:
        sequence_mediafile_ids = (
            MediaFile.objects.for_user(request.user.caiduser)
            .filter(sequence_id__in=selected_sequence_ids)
            .values_list("id", flat=True)
        )
        selected_mediafile_ids.update(sequence_mediafile_ids)

    selected_mediafile_ids.difference_update(deselected_mediafile_ids)
    writable = MediaFile.objects.for_user(request.user.caiduser).filter(pk__in=selected_mediafile_ids)
    if filtered_mediafiles is not None:
        # A visible sequence includes context files outside the filter. Unrelated files do not qualify.
        matching = filtered_mediafiles.order_by()
        writable = writable.filter(Q(pk__in=matching.values("pk")) | Q(sequence_id__in=matching.values("sequence_id")))
    return sorted(writable.values_list("pk", flat=True))


def _append_mediafile_notes(request, selected_mediafile_ids):
    if not selected_mediafile_ids:
        messages.warning(request, "Select at least one editable media file.")
    elif not request.POST.get("append_note", "").strip():
        messages.warning(request, "Enter text to append.")
    else:
        count = append_to_selection(request.user.caiduser, selected_mediafile_ids, request.POST["append_note"])
        messages.success(request, f"Updated notes on {count} media files.")
    return redirect(request.get_full_path())


def _resolve_selected_mediafile_ids_from_formset(form, full_mediafiles: QuerySet) -> List[int]:
    """Resolve selected mediafile ids from the media files formset selection."""
    if form.data.get("select_all") == "on":
        return list(full_mediafiles.values_list("id", flat=True))

    selected_mediafile_ids = []
    for mediafile_form in form:
        if mediafile_form.is_valid() and mediafile_form.cleaned_data.get("selected"):
            selected_mediafile_ids.append(mediafile_form.instance.id)
    return selected_mediafile_ids


@transaction.atomic
def _dissolve_mediafiles_into_singleton_sequences(caiduser, mediafile_ids: List[int]) -> int:
    """Move selected mediafiles into single-media sequences within their uploads."""
    selected_mediafiles = list(
        MediaFile.objects.for_user(caiduser)
        .filter(id__in=mediafile_ids)
        .select_related("parent", "sequence")
        .order_by("parent_id", "id")
    )
    if not selected_mediafiles:
        return 0

    affected_sequence_ids = {mediafile.sequence_id for mediafile in selected_mediafiles if mediafile.sequence_id}
    sequence_sizes = dict(
        MediaFile.objects.filter(sequence_id__in=affected_sequence_ids)
        .values("sequence_id")
        .annotate(sequence_mediafile_count=Count("id"))
        .values_list("sequence_id", "sequence_mediafile_count")
    )
    mediafiles_to_reassign = [
        mediafile
        for mediafile in selected_mediafiles
        if mediafile.sequence_id is None or sequence_sizes.get(mediafile.sequence_id, 0) > 1
    ]
    if not mediafiles_to_reassign:
        return 0

    models.UploadedArchive.objects.filter(pk__in={media.parent_id for media in mediafiles_to_reassign}).update(
        auto_recalculate_sequences=False
    )
    next_local_id_by_archive = {}
    for archive_id in {mediafile.parent_id for mediafile in mediafiles_to_reassign if mediafile.parent_id}:
        current_max_local_id = models.Sequence.objects.filter(uploaded_archive_id=archive_id).aggregate(
            max_local_id=Max("local_id")
        )["max_local_id"]
        next_local_id_by_archive[archive_id] = 0 if current_max_local_id is None else current_max_local_id + 1

    for mediafile in mediafiles_to_reassign:
        archive_id = mediafile.parent_id
        local_id = next_local_id_by_archive[archive_id]
        next_local_id_by_archive[archive_id] += 1
        mediafile.sequence = models.Sequence.objects.create(uploaded_archive_id=archive_id, local_id=local_id)
        mediafile.save(update_fields=["sequence"])

    models.Sequence.objects.filter(id__in=affected_sequence_ids).annotate(mediafile_count=Count("mediafile")).filter(
        mediafile_count=0
    ).delete()
    return len(mediafiles_to_reassign)


def _create_sequence_from_mediafiles(caiduser, mediafile_ids: List[int]) -> dict:
    """Move selected mediafiles into one new sequence within a single upload."""
    selected_mediafiles = list(
        MediaFile.objects.for_user(caiduser)
        .filter(id__in=mediafile_ids)
        .select_related("parent", "sequence")
        .order_by("captured_at", "id")
    )
    if not selected_mediafiles:
        return {"status": "empty"}

    archive_ids = {mediafile.parent_id for mediafile in selected_mediafiles if mediafile.parent_id}
    if len(archive_ids) != 1:
        return {"status": "multiple_archives"}

    selected_ids = {mediafile.id for mediafile in selected_mediafiles}
    affected_sequence_ids = {mediafile.sequence_id for mediafile in selected_mediafiles if mediafile.sequence_id}
    existing_sequence_ids = {mediafile.sequence_id for mediafile in selected_mediafiles}
    if len(existing_sequence_ids) == 1:
        existing_sequence_id = next(iter(existing_sequence_ids))
        if existing_sequence_id is not None:
            existing_sequence_size = MediaFile.objects.filter(sequence_id=existing_sequence_id).count()
            if existing_sequence_size == len(selected_mediafiles):
                return {"status": "already_one_sequence"}

    archive_id = next(iter(archive_ids))
    with transaction.atomic():
        models.UploadedArchive.objects.filter(pk=archive_id).update(auto_recalculate_sequences=False)
        current_max_local_id = models.Sequence.objects.filter(uploaded_archive_id=archive_id).aggregate(
            max_local_id=Max("local_id")
        )["max_local_id"]
        next_local_id = 0 if current_max_local_id is None else current_max_local_id + 1
        new_sequence = models.Sequence.objects.create(uploaded_archive_id=archive_id, local_id=next_local_id)
        MediaFile.objects.filter(id__in=selected_ids).update(sequence=new_sequence)
        deleted_sequence_count = (
            models.Sequence.objects.filter(id__in=affected_sequence_ids)
            .annotate(mediafile_count=Count("mediafile"))
            .filter(mediafile_count=0)
            .delete()[0]
        )

    return {
        "status": "created",
        "sequence_id": new_sequence.id,
        "mediafile_count": len(selected_mediafiles),
        "deleted_sequence_count": deleted_sequence_count,
    }


def _set_mediafile_bbox_to_full_image(mediafile: MediaFile, caiduser) -> int:
    """Set full-image bbox for all observations on one mediafile."""
    observations = list(mediafile.observations.all())
    if not observations:
        observations = [mediafile.first_observation_get_or_create]

    for observation in observations:
        observation.bbox_x_center = 0.5
        observation.bbox_y_center = 0.5
        observation.bbox_width = 1.0
        observation.bbox_height = 1.0
        observation.updated_by = caiduser
        observation.updated_at = django.utils.timezone.now()
        observation.save(
            update_fields=[
                "bbox_x_center",
                "bbox_y_center",
                "bbox_width",
                "bbox_height",
                "updated_by",
                "updated_at",
            ]
        )

    mediafile.updated_by = caiduser
    mediafile.updated_at = django.utils.timezone.now()
    mediafile.save(update_fields=["updated_by", "updated_at"])
    return len(observations)


def _remove_mediafile_bbox(mediafile: MediaFile, caiduser) -> int:
    """Remove bboxes from a media file without altering its observations' identities."""
    observations = list(mediafile.observations.all())
    updated_at = django.utils.timezone.now()

    for observation in observations:
        observation.bbox_x_center = None
        observation.bbox_y_center = None
        observation.bbox_width = None
        observation.bbox_height = None
        observation.updated_by = caiduser
        observation.updated_at = updated_at
        observation.save(
            update_fields=[
                "bbox_x_center",
                "bbox_y_center",
                "bbox_width",
                "bbox_height",
                "updated_by",
                "updated_at",
            ]
        )

    if observations:
        mediafile.updated_by = caiduser
        mediafile.updated_at = updated_at
        mediafile.save(update_fields=["updated_by", "updated_at"])
    return len(observations)


def _parse_filename_metadata_date(value: str):
    """Parse date captured from a filename/path regex."""
    if not value:
        return None
    for date_format in ("%Y-%m-%d", "%Y%m%d"):
        try:
            parsed_date = datetime.datetime.strptime(str(value), date_format)
            return parsed_date.replace(tzinfo=ZoneInfo(settings.TIME_ZONE))
        except ValueError:
            continue
    return None


def _metadata_value_is_empty(value) -> bool:
    """Return whether a model field value should be treated as empty for filename metadata fill."""
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _can_apply_filename_metadata_value(current_value, force_rewrite_filled_data: bool) -> bool:
    return force_rewrite_filled_data or _metadata_value_is_empty(current_value)


def _get_observation_for_filename_metadata(mediafile: MediaFile) -> Tuple[Optional[AnimalObservation], bool]:
    """Return a single unambiguous observation and whether multiple observations exist."""
    observations = list(mediafile.observations.all())
    if len(observations) > 1:
        return None, True
    if observations:
        return observations[0], False
    return AnimalObservation(mediafile=mediafile, is_no_detection_placeholder=True), False


def _apply_value_to_observation(
    observation: AnimalObservation,
    field_name: str,
    value,
    force_rewrite_filled_data: bool,
) -> bool:
    """Apply a filename-derived value to one observation where it is allowed."""
    value_id = getattr(value, "id", value)
    current_id = getattr(observation, f"{field_name}_id", None)
    if current_id != value_id and _can_apply_filename_metadata_value(current_id, force_rewrite_filled_data):
        setattr(observation, field_name, value)
        return True
    return False


def _filename_metadata_path(mediafile):
    return (mediafile.original_filename or mediafile.mediafile.name or "").replace("\\", "/")


def _filename_metadata_groups(regex, source_path):
    match = regex.search(source_path)
    if match is None:
        return None
    return {key: value.strip() for key, value in match.groupdict().items() if value and value.strip()}


def _filename_metadata_preview(sample, regex, apply_to_manually_updated):
    """Show sample captures without creating or changing any records."""
    labels = {
        "locality": "Locality",
        "taxon": "Taxon",
        "unique_name": "Identity name",
        "identity": "Identity name",
        "code": "Identity code",
        "juv_code": "Juvenile code",
        "check_date": "Capture date",
        "date": "Capture date",
    }
    preview = []
    for mediafile in sample:
        path = _filename_metadata_path(mediafile)
        groups = _filename_metadata_groups(regex, path)
        captures = [(labels[key], value) for key, value in (groups or {}).items() if key in labels]
        if mediafile.updated_by_id and not apply_to_manually_updated:
            status = "Skipped · Manually updated"
        elif groups is None:
            status = "No match"
        elif not captures:
            status = "No supported values captured"
        else:
            status = "Matched"
        preview.append({"path": path, "captures": captures, "status": status})
    return preview


def _filename_identity_plan(mediafiles, regex, member, include_manual, overwrite, applying):
    candidates = {}
    current = {}
    files = (
        mediafiles.select_related(None)
        .only("original_filename", "mediafile", "updated_by")
        .annotate(observation_count=Count("observations"), assigned=Max("observations__identity_id"))
        .order_by("pk")
    )
    for file in files.iterator():
        if (
            (file.updated_by_id and not include_manual)
            or file.observation_count > 1
            or (file.assigned and not overwrite)
        ):
            continue
        groups = _filename_metadata_groups(regex, _filename_metadata_path(file)) or {}
        name = groups.get("unique_name") or groups.get("identity", "")
        values = (name, groups.get("code", ""), groups.get("juv_code", ""))
        if any(values):
            candidates[file.pk] = values
            current[file.pk] = file.assigned
    return identity_changes.FilenameIdentityPlan(candidates, current, _identity_workspace_queryset(member), applying)


def _apply_filename_metadata_to_mediafile(
    mediafile: MediaFile,
    regex,
    caiduser,
    apply_to_manually_updated: bool,
    force_rewrite_filled_data: bool,
    identity_plan,
) -> str:
    """Apply metadata captured from original_filename to a single mediafile."""
    if mediafile.updated_by_id and not apply_to_manually_updated:
        return "skipped_manual"

    groups = _filename_metadata_groups(regex, _filename_metadata_path(mediafile))
    if groups is None:
        return "no_match"
    if not groups:
        return "no_groups"

    changed_fields = []
    observation, has_multiple_observations = _get_observation_for_filename_metadata(mediafile)
    skipped_observation_metadata = False
    taxon_name = groups.get("taxon")
    if taxon_name:
        if has_multiple_observations:
            skipped_observation_metadata = True
        else:
            taxon = models.get_taxon(taxon_name)
            observation_changed = _apply_value_to_observation(
                observation,
                "taxon",
                taxon,
                force_rewrite_filled_data,
            )
            if observation_changed:
                observation.taxon_verified = False
                observation.taxon_verified_at = None
                changed_fields.append("taxon")

    locality_name = groups.get("locality")
    if locality_name:
        locality = models.get_locality(caiduser, locality_name)
        if (
            locality
            and mediafile.locality_id != locality.id
            and _can_apply_filename_metadata_value(
                mediafile.locality_id,
                force_rewrite_filled_data,
            )
        ):
            mediafile.locality = locality
            changed_fields.append("locality")

    if has_multiple_observations and any(groups.get(key) for key in ("identity", "unique_name", "code", "juv_code")):
        skipped_observation_metadata = True
    elif identity_plan and observation is not None:
        target_id = identity_plan.target_id(mediafile.pk, caiduser)
        if target_id and observation.identity_id != target_id:
            observation.identity_id = target_id
            observation.identity_is_representative = False
            changed_fields.append("identity")

    captured_at = _parse_filename_metadata_date(groups.get("check_date") or groups.get("date"))
    if (
        captured_at
        and mediafile.captured_at != captured_at
        and _can_apply_filename_metadata_value(
            mediafile.captured_at,
            force_rewrite_filled_data,
        )
    ):
        mediafile.captured_at = captured_at
        changed_fields.append("captured_at")

    if not changed_fields:
        if skipped_observation_metadata:
            return "skipped_multiple_observations"
        return "unchanged"

    mediafile.save()
    if observation is not None and ("identity" in changed_fields or "taxon" in changed_fields):
        observation.updated_by = caiduser
        observation.updated_at = timezone.now()
        observation.save()
    if skipped_observation_metadata:
        return "updated_skipped_multiple_observations"
    return "updated"


def _build_filename_metadata_regex_prompt(sample_paths: List[str]) -> str:
    """Build a ChatGPT prompt for suggesting a filename metadata regex."""
    sample_lines = (
        "\n".join(f"- {path}" for path in sample_paths) if sample_paths else "- taxon/unique_name/example.jpg"
    )
    return "\n".join([*PATH_REGEX_CHATGPT_PROMPT_PREFIX_LINES, sample_lines, "", PATH_REGEX_CHATGPT_PROMPT_SUFFIX])


def _directory_parts_from_path(path: str) -> List[Tuple[int, str]]:
    """Return indexed directory parts from a normalized media path."""
    path_parts = [part for part in str(path or "").replace("\\", "/").split("/") if part]
    return list(enumerate(path_parts[:-1]))


def _start_filename_metadata(
    request: HttpRequest,
    mediafile_ids: List[int],
    return_url: str,
    source_label: str,
) -> HttpResponse:
    return workflow_selection.start(request, "metadata", mediafile_ids, return_url, source=source_label)


@login_required
def apply_filename_metadata_to_uploadedarchive(request, uploadedarchive_id: int) -> HttpResponse:
    """Start filename/path metadata extraction for all media files in one upload."""
    uploaded_archive = _get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
    return_url = request.GET.get("next") or reverse("caidapp:uploadedarchive_mediafiles", args=[uploaded_archive.pk])
    mediafile_ids = list(uploaded_archive.mediafile_set.values_list("id", flat=True))
    return _start_filename_metadata(
        request,
        mediafile_ids,
        return_url,
        f"Upload: {uploaded_archive}",
    )


@login_required
@transaction.atomic
def apply_filename_metadata_to_mediafiles(request) -> HttpResponse:
    """Configure and apply filename/path metadata extraction to a selected mediafile set."""
    caiduser = request.user.caiduser
    applying = request.method == "POST" and request.POST.get("action") == "apply"
    selection = workflow_selection.resolve(request, "metadata", lock=applying)
    payload = selection.payload if selection else {}
    mediafile_ids = payload.get("files", [])
    return_url = payload.get("return_url")
    if not return_url or not url_has_allowed_host_and_scheme(return_url, {request.get_host()}, request.is_secure()):
        return_url = reverse("caidapp:observations")
    source_label = payload.get("source") or "Observations"
    mediafiles = (
        MediaFile.objects.for_user(caiduser).filter(id__in=mediafile_ids).select_related("updated_by", "parent")
    )
    if applying:
        if caiduser.workgroup_id:
            _lock_identity_pedigree(caiduser.workgroup_id)
        else:
            models.CaIDUser.objects.select_for_update().only("id").get(pk=caiduser.pk)
        # Lock in the same order across overlapping previews, before validating any inputs.
        list(mediafiles.order_by("pk").select_for_update(of=("self",)).values_list("pk", flat=True))
        list(
            AnimalObservation.objects.filter(mediafile_id__in=mediafiles)
            .order_by("pk")
            .select_for_update()
            .values_list("pk", flat=True)
        )
    mediafile_count = mediafiles.count()
    if not mediafile_count or mediafile_count != len(mediafile_ids):
        return render(
            request,
            "caidapp/mediafiles_filename_metadata.html",
            {
                "mediafile_count": 0,
                "return_url": return_url,
                "source_label": source_label,
                "unavailable": bool(request.GET.get("selection")),
            },
        )
    multiple_observation_mediafile_count = (
        mediafiles.annotate(filename_metadata_observation_count=Count("observations"))
        .filter(filename_metadata_observation_count__gt=1)
        .count()
    )
    identity_plan = None
    preview_token = None
    snapshot = workflow_selection.metadata_digest(mediafiles) if request.method == "POST" else None
    sample_mediafiles = list(mediafiles.order_by("id")[:10])
    sample_paths = [_filename_metadata_path(mediafile) for mediafile in sample_mediafiles]
    example_path = sample_paths[0] if sample_paths else ""
    example_directory_parts = _directory_parts_from_path(example_path)

    preview_regex = None
    directory_mapping = {}
    if request.method == "POST":
        form = forms.MediaFileFilenameMetadataForm(request.POST)
        if form.is_valid():
            directory_mapping = upload_services.parse_json_mapping(form.cleaned_data["directory_mapping"])
            path_regex = form.cleaned_data["path_regex"] or upload_services.build_path_regex_from_directory_mapping(
                directory_mapping, directory_count=len(example_directory_parts), allow_identity_codes=True
            )
            regex = None
            if path_regex:
                try:
                    regex = re.compile(path_regex)
                except re.error as exc:
                    form.add_error("path_regex", f"Invalid regex: {exc}")
            else:
                form.add_error("path_regex", "Choose path parts to extract, or enter an advanced regex.")

            options = (
                path_regex,
                sorted(directory_mapping.items()),
                form.cleaned_data["apply_to_manually_updated"],
                form.cleaned_data["force_rewrite_filled_data"],
            )
            if regex and "taxon" in regex.groupindex and not caiduser.can_edit("taxon"):
                form.add_error(None, "You need taxon editing permission to extract taxa.")
                regex = None
            if regex and {"unique_name", "identity", "code", "juv_code"}.intersection(regex.groupindex):
                if not caiduser.can_edit("identity"):
                    form.add_error(None, "You need identity editing permission to extract identities.")
                    regex = None
                else:
                    identity_plan = _filename_identity_plan(
                        mediafiles, regex, caiduser, options[2], options[3], applying
                    )
                    snapshot = (snapshot, identity_plan.snapshot)
            scope = bulk_review.review_scope(request, "filename-metadata", options, snapshot)
            if request.POST.get("action") == "preview" and regex is not None:
                preview_regex = regex
                preview_token = bulk_review.SIGNER.sign(scope)
            elif regex is not None and not (applying and bulk_review.confirmed(request, scope, "preview_token")):
                form.add_error(
                    None,
                    "This preview expired or no longer matches the settings or records. "
                    "Nothing was saved. Preview again.",
                )
            elif regex is not None:
                status_counts = {
                    "updated": 0,
                    "updated_skipped_multiple_observations": 0,
                    "unchanged": 0,
                    "skipped_manual": 0,
                    "skipped_multiple_observations": 0,
                    "no_match": 0,
                    "no_groups": 0,
                }
                for mediafile in mediafiles:
                    status = _apply_filename_metadata_to_mediafile(
                        mediafile,
                        regex,
                        caiduser,
                        form.cleaned_data["apply_to_manually_updated"],
                        form.cleaned_data["force_rewrite_filled_data"],
                        identity_plan,
                    )
                    status_counts[status] = status_counts.get(status, 0) + 1

                if "taxon" in regex.groupindex or identity_plan:
                    _refresh_taxon_archive_statuses(AnimalObservation.objects.filter(mediafile_id__in=mediafile_ids))
                if identity_plan and identity_plan.skipped:
                    messages.warning(
                        request, f"Skipped unclear identity matches for {len(identity_plan.skipped)} media files."
                    )
                selection.delete()
                updated_count = status_counts["updated"] + status_counts["updated_skipped_multiple_observations"]
                skipped_multiple_observations = (
                    status_counts["skipped_multiple_observations"]
                    + status_counts["updated_skipped_multiple_observations"]
                )
                messages.success(
                    request,
                    (
                        f"Filename metadata applied to {updated_count} media files. "
                        f"Skipped observation metadata for multiple-observation media files: "
                        f"{skipped_multiple_observations}. "
                        f"Skipped manually updated: {status_counts['skipped_manual']}. "
                        f"No regex match: {status_counts['no_match']}."
                    ),
                )
                return redirect(return_url)
    else:
        form = forms.MediaFileFilenameMetadataForm()

    preview = (
        _filename_metadata_preview(sample_mediafiles, preview_regex, form.cleaned_data["apply_to_manually_updated"])
        if preview_regex is not None
        else None
    )
    if preview and identity_plan:
        for row, file in zip(preview, sample_mediafiles):
            row["identity_action"] = identity_plan.labels.get(file.pk, "Keep current identity assignment.")
    regex_chatgpt_prompt = _build_filename_metadata_regex_prompt(sample_paths[:5])
    example_filename = example_path.rsplit("/", 1)[-1]

    return render(
        request,
        "caidapp/mediafiles_filename_metadata.html",
        {
            "form": form,
            "mediafile_count": mediafile_count,
            "multiple_observation_mediafile_count": multiple_observation_mediafile_count,
            "manual_count": mediafiles.exclude(updated_by__isnull=True).count(),
            "return_url": return_url,
            "source_label": source_label,
            "sample_paths": sample_paths,
            "first_file_id": sample_mediafiles[0].pk,
            "expires_at": selection.expires_at,
            "preview": preview,
            "identity_plan": identity_plan,
            "preview_token": preview_token,
            "directory_mapping": directory_mapping,
            "example_filename": example_filename,
            "example_directory_parts": example_directory_parts,
            "regex_chatgpt_prompt": regex_chatgpt_prompt,
            "regex_chatgpt_url": f"https://chatgpt.com/?q={urllib.parse.quote(regex_chatgpt_prompt)}",
        },
    )


# Query parameters of the retired Sequences page and their Observations equivalents.
SEQUENCES_TO_OBSERVATIONS_PARAMS = {
    "uploadedarchive_id": "uploadedarchive",
    "individual_identity_id": "identity",
    "album_hash": "album",
    "taxon": "taxon",
    "sequence": "sequence",
    "identity_is_representative": "identity_is_representative",
    "taxon_verified": "taxon_verified",
    "search": "search",
    "captured_at_min": "captured_at_min",
    "captured_at_max": "captured_at_max",
    "sequence_files_min": "sequence_files_min",
    "sequence_files_max": "sequence_files_max",
    "mentioned_identity": "mentioned_identity",
    "page": "page",
}


def _observations_url_for_sequences_query(request: HttpRequest) -> str:
    """Translate a Sequences page query into the Observations page that shows the same selection."""
    query = QueryDict(mutable=True)
    for old_name, new_name in SEQUENCES_TO_OBSERVATIONS_PARAMS.items():
        value = request.GET.get(old_name)
        if value not in (None, ""):
            query[new_name] = value
    identity_ids = [value for value in request.GET.getlist("individual_identity_ids") if value]
    if identity_ids:
        query.setlist("identities", identity_ids)
    locality_hash = request.GET.get("locality_hash")
    if locality_hash:
        query["locality"] = _get_locality_for_user_or_404(request, locality_hash).pk
    if request.GET.get("view") == "list":
        query["view"] = "list"
    url = reverse("caidapp:observations")
    return f"{url}?{query.urlencode()}" if query else url


@login_required
def sequences(
    request,
    records_per_page: Optional[int] = None,
    album_hash=None,
    individual_identity_id=None,
    uploadedarchive_id=None,
    identity_is_representative=None,
    locality_hash=None,
    show_overview_button=False,
    taxon_verified: Optional[bool] = None,
    **filter_kwargs,
) -> HttpResponse:
    """Serve the taxon verification queue; browsing media files moved to the Observations page."""
    logger.debug("Starting Sequence view")
    if not show_overview_button:
        show_overview_button = bool(_parse_bool_query_param(request.GET.get("show_overview_button")))
    if request.method == "GET" and not show_overview_button:
        return redirect(_observations_url_for_sequences_query(request))
    if taxon_verified is None:
        taxon_verified = _parse_bool_query_param(request.GET.get("taxon_verified"))
    view_mode = request.GET.get("view", "cards")
    if view_mode not in {"cards", "list"}:
        view_mode = "cards"
    if show_overview_button:
        view_mode = "cards"
    records_per_page = _get_sequence_records_per_page(request, records_per_page)
    sort_key = _get_sequence_sort(request)

    albums_available = (
        Album.objects.filter(Q(albumsharerole__user=request.user.caiduser) | Q(owner=request.user.caiduser))
        .distinct()
        .order_by("created_at")
    )

    full_mediafiles, mediafile_filter, page_title, mediafiles_name_suggestion = _get_filtered_mediafiles_queryset(
        request,
        uploadedarchive_id=uploadedarchive_id,
        album_hash=album_hash,
        individual_identity_id=individual_identity_id,
        identity_is_representative=identity_is_representative,
        locality_hash=locality_hash,
        show_overview_button=show_overview_button,
        taxon_verified=taxon_verified,
        extra_filter_kwargs=filter_kwargs,
    )
    if show_overview_button:
        filter_taxon = mediafile_filter.form.cleaned_data.get("taxon")
        full_mediafiles = _scope_taxon_verification_files(request, full_mediafiles, filter_taxon)
    if request.method == "POST" and (
        "btnBulkProcessing_set_taxon_verified" in request.POST or "btnVerifyTaxonObservations" in request.POST
    ):
        return verify_selected_file_taxa(request, full_mediafiles)
    if request.method == "POST" and "btnChangeDatetime" in request.POST:
        return bulk_review.change_time(request, _resolve_selected_mediafile_ids_from_post(request, full_mediafiles))
    if request.method == "POST" and "btnDeleteMediafiles" in request.POST:
        return bulk_review.review_or_delete(
            request, _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
        )

    if request.method == "POST" and "btnReclassifyTaxa" in request.POST:
        return _start_selected_reclassification(
            request, _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
        )

    active_uploadedarchive = _get_active_uploadedarchive_from_request(request, uploadedarchive_id)
    active_taxon = _get_active_taxon_from_request(request)
    active_album = _get_active_album_from_request(request, album_hash)
    active_identity = _get_active_identity_from_request(request, individual_identity_id)
    active_identities = _get_active_identities_from_request(request)
    active_locality = _get_active_locality_from_request(request, locality_hash)

    sequence_queryset = _get_sequences_queryset_from_mediafiles(full_mediafiles)
    page_queryset = _ordered_sequence_entries(full_mediafiles, sequence_queryset, sort_key)
    page, _, page_context = _prepare_page(Paginator(page_queryset, per_page=records_per_page), request=request)
    page_entries = list(page.object_list)
    page_sequence_ids = [item_id for is_standalone, item_id, *_ in page_entries if not is_standalone]
    standalone_ids = [item_id for is_standalone, item_id, *_ in page_entries if is_standalone]
    card_mediafiles = (
        MediaFile.objects.annotate(
            _is_preidentified=Exists(_review_items(request).filter(observation__mediafile_id=OuterRef("pk")))
        )
        .select_related("parent", "locality", "updated_by", "sequence")
        .prefetch_related("observations__taxon", "observations__identity")
        .order_by("captured_at", "id")
    )
    sequence_mediafiles = card_mediafiles.filter(sequence_id__in=page_sequence_ids)
    standalone_by_id = {
        mediafile.id: mediafile for mediafile in card_mediafiles.filter(id__in=standalone_ids, sequence__isnull=True)
    }
    for mediafile in standalone_by_id.values():
        mediafile.matches_current_filter = True
    page_sequences = (
        models.Sequence.objects.filter(id__in=page_sequence_ids)
        .annotate(
            first_captured_at=Subquery(
                full_mediafiles.exclude(sequence__isnull=True)
                .filter(sequence=OuterRef("pk"))
                .order_by("captured_at", "id")
                .values("captured_at")[:1]
            ),
            first_mediafile_id=Subquery(
                full_mediafiles.exclude(sequence__isnull=True)
                .filter(sequence=OuterRef("pk"))
                .order_by("captured_at", "id")
                .values("id")[:1]
            ),
            mediafile_count=Count("mediafile"),
        )
        .prefetch_related(Prefetch("mediafile_set", queryset=sequence_mediafiles))
        .order_by("first_captured_at", "first_mediafile_id", "pk")
    )
    sequence_by_id = {sequence.id: sequence for sequence in page_sequences}
    ordered_sequences = [
        sequence_by_id[sequence_id] for sequence_id in page_sequence_ids if sequence_id in sequence_by_id
    ]
    matching_mediafile_ids_on_page = set(standalone_by_id).union(
        full_mediafiles.filter(sequence_id__in=page_sequence_ids).values_list("id", flat=True)
    )

    def set_card_counts(mediafile):
        objects = [obs for obs in mediafile.observations.all() if not obs.is_no_detection_placeholder]
        mediafile.has_objects = bool(objects)
        mediafile.unassigned_count = sum(obs.identity_id is None for obs in objects)

    for mediafile in standalone_by_id.values():
        set_card_counts(mediafile)

    sequence_lookup = {sequence.id: sequence for sequence in ordered_sequences}
    for sequence in ordered_sequences:
        mediafiles_in_sequence = list(sequence.mediafile_set.all())
        sequence.cover_mediafile = mediafiles_in_sequence[0] if mediafiles_in_sequence else None
        sequence_taxon_ids = {
            observation.taxon_id
            for mediafile in mediafiles_in_sequence
            for observation in mediafile.observations.all()
            if observation.taxon_id
        }
        sequence_identity_ids = {
            observation.identity_id
            for mediafile in mediafiles_in_sequence
            for observation in mediafile.observations.all()
            if observation.identity_id
        }
        sequence.has_multiple_taxa = len(sequence_taxon_ids) > 1
        sequence.has_multiple_identities = len(sequence_identity_ids) > 1
        locality_counts = {}
        for mediafile in mediafiles_in_sequence:
            mediafile.matches_current_filter = mediafile.id in matching_mediafile_ids_on_page
            set_card_counts(mediafile)
            if mediafile.locality is None:
                continue
            locality_counts[mediafile.locality] = locality_counts.get(mediafile.locality, 0) + 1
        sequence.localities = [
            locality
            for locality, _count in sorted(
                locality_counts.items(), key=lambda item: (-item[1], item[0].name, item[0].id)
            )
        ]
        sequence.primary_locality = sequence.localities[0] if sequence.localities else None
        sequence.additional_localities = sequence.localities[1:]
        sequence.has_multiple_localities = len(sequence.localities) > 1
        sequence.outside_count = sum(not file.matches_current_filter for file in mediafiles_in_sequence)
        sequence.has_objects = any(file.has_objects for file in mediafiles_in_sequence)
        sequence.unassigned_count = sum(file.unassigned_count for file in mediafiles_in_sequence)
    if request.method == "POST" and "btnAppendNote" in request.POST:
        return _append_mediafile_notes(request, _resolve_selected_mediafile_ids_from_post(request, full_mediafiles))

    if request.method == "POST" and "btnRedetectBboxes" in request.POST:
        from .views_bbox import prepare_redetection

        return prepare_redetection(request, _resolve_selected_mediafile_ids_from_post(request, full_mediafiles))

    if request.method == "POST" and "btnFillMissingBboxes" in request.POST:
        from .views_bbox import prepare_fill_missing

        return prepare_fill_missing(request, _resolve_selected_mediafile_ids_from_post(request, full_mediafiles))

    displayed_entries = []
    page_mediafile_ids = []
    for is_standalone, item_id, *_ in page_entries:
        if is_standalone and item_id in standalone_by_id:
            displayed_entries.append({"mediafile": standalone_by_id[item_id]})
            page_mediafile_ids.append(item_id)
        elif not is_standalone and item_id in sequence_by_id:
            sequence = sequence_by_id[item_id]
            displayed_entries.append({"sequence": sequence})
            page_mediafile_ids.extend(mediafile.id for mediafile in sequence.mediafile_set.all())
    request.session["mediafile_ids_page"] = page_mediafile_ids

    form_bulk_processing = MediaFileBulkForm(request.POST or None, workgroup=request.user.caiduser.workgroup)

    if request.method == "POST" and any(
        (isinstance(key, str)) and key.startswith("btnBulkProcessing") for key in request.POST
    ):
        if form_bulk_processing.is_valid():
            selected_mediafile_ids = _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
            if not selected_mediafile_ids:
                messages.warning(request, "Select at least one editable media file.")
                return redirect(request.get_full_path())
            if "btnBulkProcessing_id_taxon_verified" in request.POST:
                files = MediaFile.objects.for_user(request.user.caiduser).filter(pk__in=selected_mediafile_ids)
                return _review_taxa(
                    request,
                    AnimalObservation.objects.filter(mediafile__in=files),
                    "btnBulkProcessing_id_taxon_verified",
                    form_bulk_processing.cleaned_data["taxon_verified"],
                )
            request.session["mediafile_ids"] = selected_mediafile_ids
            request.session["mediafiles_name_suggestion"] = mediafiles_name_suggestion
            selected_mediafiles = MediaFile.objects.filter(id__in=selected_mediafile_ids)
            selected_album_hash = request.POST.get("selectAlbum", "")
            bulk_result_counts = {}
            for mediafile in selected_mediafiles:
                result = _single_mediafile_update(
                    request,
                    mediafile,
                    form_bulk_processing,
                    form_bulk_processing,
                    selected_album_hash,
                )
                bulk_result_counts[result] = bulk_result_counts.get(result, 0) + 1
            _add_bulk_processing_result_messages(request, bulk_result_counts)
            return redirect(request.get_full_path())

    if request.method == "POST" and "btnDissolveSequences" in request.POST:
        selected_mediafile_ids = _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
        if not selected_mediafile_ids:
            messages.warning(request, "Select at least one sequence or media file to dissolve.")
            return redirect(request.get_full_path())

        dissolved_mediafile_count = _dissolve_mediafiles_into_singleton_sequences(
            request.user.caiduser,
            selected_mediafile_ids,
        )
        if dissolved_mediafile_count:
            messages.success(
                request,
                f"Dissolved {dissolved_mediafile_count} media files into single-media sequences.",
            )
        else:
            messages.info(request, "Selected media files are already in single-media sequences.")
        return redirect(request.get_full_path())

    if request.method == "POST" and "btnCreateSequence" in request.POST:
        selected_mediafile_ids = _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
        if not selected_mediafile_ids:
            messages.warning(request, "Select at least one sequence or media file to combine.")
            return redirect(request.get_full_path())

        result = _create_sequence_from_mediafiles(request.user.caiduser, selected_mediafile_ids)
        if result["status"] == "empty":
            messages.warning(request, "No accessible media files were found in the selection.")
        elif result["status"] == "multiple_archives":
            messages.error(request, "Selected media files must belong to the same upload to create a sequence.")
        elif result["status"] == "already_one_sequence":
            messages.info(request, "Selected media files already form one complete sequence.")
        else:
            deleted_text = ""
            if result["deleted_sequence_count"]:
                deleted_text = f" Removed {result['deleted_sequence_count']} empty original sequences."
            messages.success(
                request,
                f"Created a new sequence from {result['mediafile_count']} media files.{deleted_text}",
            )
        return redirect(request.get_full_path())

    if request.method == "POST" and "btnExtractFilenameMetadata" in request.POST:
        selected_mediafile_ids = _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
        if not selected_mediafile_ids:
            messages.warning(request, "Select media files before extracting metadata from filenames.")
            return redirect(request.get_full_path())
        return _start_filename_metadata(
            request,
            selected_mediafile_ids,
            request.get_full_path(),
            "Sequences",
        )

    if request.method == "POST" and "btnDownloadSequences" in request.POST:
        if request.POST["btnDownloadSequences"] == "matching":
            selected_mediafile_ids = list(full_mediafiles.values_list("id", flat=True))
        else:
            selected_mediafile_ids = _resolve_selected_mediafile_ids_from_post(request, full_mediafiles)
        return workflow_selection.start(request, "sequences", selected_mediafile_ids, request.get_full_path())

    totals = (
        full_mediafiles.order_by()
        .values("pk", "sequence_id")
        .aggregate(files=Count("pk", distinct=True), sequences=Count("sequence_id", distinct=True))
    )
    context = {
        **page_context,
        "page_title": "Media files and sequences"
        + (page_title[len("Media files") :] if page_title.startswith("Media files") else ""),
        "user_is_staff": request.user.is_staff,
        "can_start_reclassification": can_use_staff_actions(request),
        "form_bulk_processing": form_bulk_processing,
        "albums_available": albums_available,
        "number_of_sequences": totals["sequences"],
        "number_of_mediafiles": totals["files"],
        "show_overview_button": show_overview_button,
        "verification_mediafiles_url": reverse("caidapp:observations")
        + (f"?uploadedarchive={active_uploadedarchive.pk}" if active_uploadedarchive else ""),
        "can_verify_taxa": request.user.caiduser.can_edit("taxon"),
        "filter": mediafile_filter,
        "view_mode": view_mode,
        "records_per_page": records_per_page,
        "sort_key": sort_key,
        "sequence_sort_options": SEQUENCE_SORT_OPTIONS,
        "sequence_per_page_options": SEQUENCE_PER_PAGE_OPTIONS,
        "sequence_objects": ordered_sequences,
        "displayed_entries": displayed_entries,
        "sequence_lookup": sequence_lookup,
        "active_uploadedarchive": active_uploadedarchive,
        "active_taxon": active_taxon,
        "active_album": active_album,
        "active_identity": active_identity,
        "active_identities": active_identities,
        "active_locality": active_locality,
        "matching_mediafile_ids_on_page": sorted(matching_mediafile_ids_on_page),
        "has_active_sequence_search": bool(request.GET.get("search")),
        "sequences_stats_query_string": _build_sequence_scope_query_string(
            request,
            uploadedarchive_id=uploadedarchive_id,
            album_hash=album_hash,
            individual_identity_id=individual_identity_id,
            identity_is_representative=identity_is_representative,
            locality_hash=locality_hash,
            show_overview_button=show_overview_button,
            taxon_verified=taxon_verified,
        ),
    }
    context = add_querystring_to_context(request, context)
    if show_overview_button:
        mediafile_filter.form.fields["taxon"].empty_label = "All taxa"
        review_files = []
        for entry in displayed_entries:
            if "sequence" in entry:
                sequence = entry["sequence"]
                review_files.append(
                    (sequence, [file for file in sequence.mediafile_set.all() if file.matches_current_filter])
                )
            elif review_files and review_files[-1][0] is None:
                review_files[-1][1].append(entry["mediafile"])
            else:
                review_files.append((None, [entry["mediafile"]]))
        for _, files in review_files:
            for file in files:
                file.verification_observations = sorted(file.observations.all(), key=lambda observation: observation.pk)
                has_multiple_observations = len(file.verification_observations) > 1
                for obs in file.verification_observations:
                    obs.review_bbox = _identification_bbox(obs, file)
                    obs.can_bulk_verify = (
                        obs.taxon_id
                        and not obs.is_no_detection_placeholder
                        and not obs.taxon_verified
                        and obs.taxon.name not in {models.TAXON_NOT_CLASSIFIED, "Nothing", "Animalia"}
                        and (filter_taxon is None or obs.taxon_id == filter_taxon.pk)
                    )
                    obs.needs_focused_review = (
                        obs.can_bulk_verify and has_multiple_observations and not (obs.review_bbox and file.card_image)
                    )
        context["verification_groups"] = review_files
        return render(request, "caidapp/taxon_verification.html", context)
    # Keep path-based scopes intact when removing a single query filter.
    display_query = request.GET.copy()
    filter_chips = []
    for key in list(display_query):
        if key not in {"view", "sort", "per_page"}:
            del display_query[key]
    for field in mediafile_filter.form:
        if getattr(field.field, "empty_label", None) == "---------":
            field.field.empty_label = "Any"
        if field.name in {"search", "uploadedarchive", "taxon"}:
            continue
        keys = ("captured_at_min", "captured_at_max") if field.name == "captured_at" else (field.name,)
        if not any(request.GET.get(key) not in (None, "", "unknown") for key in keys):
            continue
        remaining = request.GET.copy()
        for key in (*keys, "page"):
            remaining.pop(key, None)
        filter_chips.append((field.label, remaining))
    context["media_filter_chips"] = filter_chips
    context["media_display_query"] = display_query
    context["has_media_filters"] = bool(
        filter_chips
        or request.GET.get("search")
        or active_uploadedarchive
        or active_taxon
        or active_album
        or active_identity
        or active_identities
        or active_locality
        or request.GET.get("sequence")
        or request.GET.get("taxon_verified")
        or request.GET.get("init_identification_candidates")
    )
    context["has_expandable_sequences"] = any(sequence.mediafile_count > 1 for sequence in ordered_sequences)
    return render(request, "caidapp/sequences.html", context)


@login_required
@transaction.atomic
def media_files_update(
    request,
    records_per_page: Optional[int] = None,
    album_hash=None,
    individual_identity_id=None,
    uploadedarchive_id=None,
    identity_is_representative=None,
    locality_hash=None,
    show_overview_button=False,
    order_by=None,
    taxon_verified: Optional[bool] = None,
    **filter_kwargs,
) -> HttpResponse:
    """List of mediafiles based on query with bulk update of category."""
    # create list of mediafiles
    logger.debug("Starting Media files view")
    logger.debug(f"{request.GET=}")
    if records_per_page is None:
        records_per_page = request.session.get("mediafiles_records_per_page", 20)

    albums_available = (
        Album.objects.filter(Q(albumsharerole__user=request.user.caiduser) | Q(owner=request.user.caiduser))
        .distinct()
        .order_by("created_at")
    )

    # Order the queryset according to the view default, session, or fallback preference.
    if order_by is None:
        order_by = request.session.get("mediafiles_order_by", "-parent__uploaded_at")
    logger.debug("Selecting related")
    # Nová filtrace
    # Build the base queryset (including annotations)

    # mediafiles = MediaFile.objects.annotate(**_mediafiles_annotate())
    # Apply always-on filters (for example, access control)
    full_mediafiles, mediafile_filter, page_title, mediafiles_name_suggestion = _get_filtered_mediafiles_queryset(
        request,
        uploadedarchive_id=uploadedarchive_id,
        album_hash=album_hash,
        individual_identity_id=individual_identity_id,
        identity_is_representative=identity_is_representative,
        locality_hash=locality_hash,
        show_overview_button=show_overview_button,
        taxon_verified=taxon_verified,
        extra_filter_kwargs=filter_kwargs,
    )
    active_uploadedarchive = _get_active_uploadedarchive_from_request(request, uploadedarchive_id)
    active_taxon = _get_active_taxon_from_request(request)
    active_album = _get_active_album_from_request(request, album_hash)
    active_identity = _get_active_identity_from_request(request, individual_identity_id)
    active_locality = _get_active_locality_from_request(request, locality_hash)

    if show_overview_button and not full_mediafiles.exists():
        return message_view(
            request,
            "No mediafiles for verification.",
            headline="Verification",
            link=reverse_lazy("caidapp:home"),
            button_label="Go home",
        )

    # konec nové filtrace
    if show_overview_button:
        first_observed_taxon_name = (
            AnimalObservation.objects.filter(mediafile=OuterRef("pk"), taxon__isnull=False)
            .order_by("taxon__name", "taxon_id", "id")
            .values("taxon__name")[:1]
        )
        full_mediafiles = full_mediafiles.annotate(
            verification_taxon_sort=Coalesce(
                Subquery(first_observed_taxon_name),
                Value("zzzzzz_no_taxon", output_field=CharField()),
            )
        ).order_by("verification_taxon_sort", order_by, "id")
    else:
        full_mediafiles = full_mediafiles.order_by(order_by)

    first_observation = AnimalObservation.objects.filter(mediafile=OuterRef("pk")).order_by("id")
    observation_count = (
        AnimalObservation.objects.filter(mediafile=OuterRef("pk"))
        .order_by()
        .values("mediafile")
        .annotate(count=Count("pk"))
        .values("count")[:1]
    )
    sequence_mediafile_count = (
        MediaFile.objects.filter(sequence_id=OuterRef("sequence_id"))
        .order_by()
        .values("sequence_id")
        .annotate(count=Count("pk"))
        .values("count")[:1]
    )
    full_mediafiles = full_mediafiles.annotate(
        _is_preidentified=Exists(_review_items(request).filter(observation__mediafile_id=OuterRef("pk"))),
        containing_sequence_mediafile_count=Coalesce(
            Subquery(sequence_mediafile_count, output_field=IntegerField()), Value(0)
        ),
        observation_count=Coalesce(Subquery(observation_count, output_field=IntegerField()), Value(0)),
        first_observation_identity_id=Subquery(first_observation.values("identity_id")[:1]),
        first_observation_identity_name=Subquery(first_observation.values("identity__name")[:1]),
        first_observation_identity_is_representative=Subquery(
            first_observation.values("identity_is_representative")[:1]
        ),
    )

    full_mediafiles = full_mediafiles.select_related("parent", "locality", "updated_by", "sequence").prefetch_related(
        "observations__taxon", "observations__predicted_taxon", "observations__identity"
    )

    paginator = _BrowsePaginator(full_mediafiles, per_page=records_per_page)
    number_of_mediafiles = paginator.count
    logger.debug(f"{number_of_mediafiles=}")

    mediafiles_ids = list(full_mediafiles.values_list("id", flat=True))
    # logger.debug(f"{mediafiles_ids=}")
    request.session["mediafile_ids"] = mediafiles_ids
    request.session["mediafiles_name_suggestion"] = mediafiles_name_suggestion
    page_with_mediafiles, _, page_context = _prepare_page(
        paginator,
        request=request,
        # page_number=page_number
    )

    page_ids = [obj.id for obj in page_with_mediafiles.object_list]
    request.session["mediafile_ids_page"] = page_ids

    MediaFileFormSet = modelformset_factory(MediaFile, form=MediaFileSelectionForm, extra=0)
    logger.debug("Processing POST or GET request")
    if request.method == "POST" and {"btnDeleteMediafiles", "btnChangeDatetime"}.intersection(request.POST):
        page_query = full_mediafiles.filter(pk__in=page_ids)
        form = MediaFileFormSet(request.POST, queryset=page_query)
        ids = _resolve_selected_mediafile_ids_from_formset(form, full_mediafiles)
        if "btnChangeDatetime" in request.POST:
            return bulk_review.change_time(request, ids)
        return bulk_review.review_or_delete(request, ids)

    if request.method == "POST" and "btnAppendNote" in request.POST:
        page_query = full_mediafiles.filter(pk__in=page_ids)
        form = MediaFileFormSet(request.POST, queryset=page_query)
        return _append_mediafile_notes(request, _resolve_selected_mediafile_ids_from_formset(form, full_mediafiles))

    if request.method == "POST" and "btnReclassifyTaxa" in request.POST:
        page_query = full_mediafiles.filter(pk__in=page_ids)
        form = MediaFileFormSet(request.POST, queryset=page_query)
        return _start_selected_reclassification(
            request, _resolve_selected_mediafile_ids_from_formset(form, full_mediafiles)
        )

    if request.method == "POST" and "btnCreateSequence" in request.POST:
        form_bulk_processing = MediaFileBulkForm(workgroup=request.user.caiduser.workgroup)
        page_query = full_mediafiles.filter(id__in=[object.id for object in page_with_mediafiles])
        form = MediaFileFormSet(request.POST, queryset=page_query)
        selected_mediafile_ids = _resolve_selected_mediafile_ids_from_formset(form, full_mediafiles)

        if not selected_mediafile_ids:
            messages.warning(request, "Select at least one media file to combine.")
            return redirect(request.get_full_path())

        result = _create_sequence_from_mediafiles(request.user.caiduser, selected_mediafile_ids)
        if result["status"] == "empty":
            messages.warning(request, "No accessible media files were found in the selection.")
        elif result["status"] == "multiple_archives":
            messages.error(request, "Selected media files must belong to the same upload to create a sequence.")
        elif result["status"] == "already_one_sequence":
            messages.info(request, "Selected media files already form one complete sequence.")
        else:
            deleted_text = ""
            if result["deleted_sequence_count"]:
                deleted_text = f" Removed {result['deleted_sequence_count']} empty original sequences."
            messages.success(
                request,
                f"Created a new sequence from {result['mediafile_count']} media files.{deleted_text}",
            )
        return redirect(request.get_full_path())

    if (request.method == "POST") and (
        any([(isinstance(key, str)) and (key.startswith("btnBulkProcessing")) for key in request.POST])
        # ("btnBulkProcessing" in request.POST) or ("btnBulkProcessingAlbum" in request.POST)
    ):
        logger.debug("btnBulkProcessing")
        form_bulk_processing = MediaFileBulkForm(request.POST, workgroup=request.user.caiduser.workgroup)

        page_query = full_mediafiles.filter(pk__in=page_ids)
        form = MediaFileFormSet(request.POST, queryset=page_query)
        if not form_bulk_processing.is_valid():
            messages.error(request, "The bulk value is not valid.")
            return redirect(request.get_full_path())
        selected_ids = _resolve_selected_mediafile_ids_from_formset(form, full_mediafiles)
        selected = MediaFile.objects.for_user(request.user.caiduser).filter(pk__in=selected_ids)
        if not selected.exists():
            messages.warning(request, "Select at least one editable media file.")
            return redirect(request.get_full_path())
        for action in ("btnBulkProcessing_set_taxon_verified", "btnBulkProcessing_id_taxon_verified"):
            if action in request.POST:
                verify = (
                    action == "btnBulkProcessing_set_taxon_verified"
                    or form_bulk_processing.cleaned_data["taxon_verified"]
                )
                return _review_taxa(request, AnimalObservation.objects.filter(mediafile__in=selected), action, verify)
        selected_album_hash = request.POST.get("selectAlbum", "")
        if "btnBulkProcessingAlbum" in form.data and selected_album_hash == "new":
            selected_album_hash = create_new_album(request).hash
        bulk_result_counts = {}
        for instance in selected:
            result = _single_mediafile_update(request, instance, form, form_bulk_processing, selected_album_hash)
            bulk_result_counts[result] = bulk_result_counts.get(result, 0) + 1
        _add_bulk_processing_result_messages(request, bulk_result_counts)
        return redirect(request.get_full_path())
    else:

        logger.debug("initial form processing")
        form_bulk_processing = MediaFileBulkForm(workgroup=request.user.caiduser.workgroup)
        page_query = full_mediafiles.filter(id__in=[object.id for object in page_with_mediafiles])
        form = MediaFileFormSet(queryset=page_query)

    if show_overview_button:
        _annotate_verification_taxon_groups(form)

    logger.debug("Setting the context for rendering the page")
    context = {
        # "page_obj": page_with_mediafiles,
        # "elided_page_range": elided_page_range,
        **page_context,
        "form_objects": form,
        "page_title": (
            "Manage media files"
            if request.resolver_match.url_name == "media_files" and page_title == "Media files"
            else page_title
        ),
        "user_is_staff": request.user.is_staff,
        "can_start_reclassification": can_use_staff_actions(request),
        "form_bulk_processing": form_bulk_processing,
        # "form_query": queryform,
        "albums_available": albums_available,
        "number_of_mediafiles": number_of_mediafiles,
        "show_overview_button": show_overview_button,
        "filter": mediafile_filter,
        "active_uploadedarchive": active_uploadedarchive,
        "active_taxon": active_taxon,
        "active_album": active_album,
        "active_identity": active_identity,
        "active_locality": active_locality,
        "mediafiles_stats_query_string": _build_mediafiles_scope_query_string(
            request,
            uploadedarchive_id=uploadedarchive_id,
            album_hash=album_hash,
            individual_identity_id=individual_identity_id,
            identity_is_representative=identity_is_representative,
            locality_hash=locality_hash,
            show_overview_button=show_overview_button,
            taxon_verified=taxon_verified,
        ),
        "mediafiles_download_query_string": _build_mediafiles_scope_query_string(
            request,
            uploadedarchive_id=uploadedarchive_id,
            album_hash=album_hash,
            individual_identity_id=individual_identity_id,
            identity_is_representative=identity_is_representative,
            locality_hash=locality_hash,
            show_overview_button=show_overview_button,
            taxon_verified=taxon_verified,
        ),
        # "map_html": map_html,
        # "taxon_stats_html": taxon_stats_html,
    }
    context = add_querystring_to_context(request, context)
    logger.debug("ready to render page")

    return render(request, "caidapp/media_files_update.html", context)


def _refresh_taxon_archive_statuses(observations):
    """Refresh archive workflow state after changing the selected observations."""
    archives = observations.order_by().values("mediafile__parent_id")
    for archive in UploadedArchive.objects.filter(pk__in=archives).order_by("pk"):
        archive.update_status()


@transaction.atomic
def _review_taxa(request, observations, action, verify=True):
    """Apply exactly the taxon assignments displayed in the signed review."""
    member = request.user.caiduser
    if not member.can_edit("taxon"):
        raise PermissionDenied
    # Older pages send the checkbox value separately.
    if action == "btnBulkProcessing_id_taxon_verified" and request.POST[action] in {"verify", "reopen"}:
        verify = request.POST[action] == "verify"
    review, approved = observation_review.review_verification(request, observations, action, verify)
    if review is not None:
        return review
    if not approved:
        messages.info(request, "No selected observations are eligible for this verification change.")
        return redirect(request.get_full_path())
    now = timezone.now()
    rows = AnimalObservation.objects.filter(pk__in=approved)
    count = rows.update(
        taxon_verified=verify, taxon_verified_at=now if verify else None, updated_by=member, updated_at=now
    )
    MediaFile.objects.filter(pk__in=rows.order_by().values("mediafile_id")).update(updated_by=member, updated_at=now)
    _refresh_taxon_archive_statuses(rows)
    verb = "Verified" if verify else "Reopened"
    messages.success(request, f"{verb} {count} observation{'s' if count != 1 else ''}.")
    return redirect(request.get_full_path())


@transaction.atomic
def verify_selected_file_taxa(request, mediafiles):
    """Verify eligible observations explicitly selected in the queue."""
    member = request.user.caiduser
    if not member.can_edit("taxon"):
        raise PermissionDenied
    selected_files = models.get_mediafiles_with_missing_verification(member).filter(
        pk__in=mediafiles.order_by().values("pk")
    )
    observations = AnimalObservation.objects.filter(mediafile__in=selected_files.order_by().values("pk"))
    if "btnVerifyTaxonObservations" in request.POST:
        ids = [
            value
            for value in request.POST.getlist("selected_taxon_observation_ids")
            if value.isascii() and value.isdecimal()
        ]
        observations = observations.filter(pk__in=ids)
    else:
        ids = _resolve_selected_mediafile_ids_from_post(request, mediafiles)
        observations = observations.filter(mediafile_id__in=ids)
    taxon = request.GET.get("taxon")
    if taxon:
        observations = observations.filter(taxon_id=_parse_int_query_param_or_404(taxon, "taxon id"))
    action = (
        "btnVerifyTaxonObservations"
        if "btnVerifyTaxonObservations" in request.POST
        else "btnBulkProcessing_set_taxon_verified"
    )
    return _review_taxa(request, observations, action)


def _single_mediafile_update(request, instance, form, form_bulk_processing, selected_album_hash):
    # logger.debug(f"{instance=}")
    # logger.debug(f"{instance.id=}")
    # logger.debug(f"{form.data=}")
    # logger.debug(f"{len(form.data)=}")
    if len(form.data) > 0:
        items = list(form.data.items())
        if items and len(items) > 0:
            logger.debug(f"{items[0]=} ... {items[-1]=}")
        else:
            logger.debug("No data found in form.")

    if {"btnBulkProcessing_id_identity", "btnBulkProcessing_id_identity_is_representative"}.intersection(form.data):
        if not request.user.caiduser.can_edit("identity"):
            raise PermissionDenied
    if "btnBulkProcessingAlbum" in form.data:
        if selected_album_hash == "new":
            logger.debug("Creating new album")
            logger.debug("Select Album :" + form.data["selectAlbum"])
            album = create_new_album(request)
            album.cover = instance
            album.save()
            instance.album_set.add(album)
            instance.save()
            selected_album_hash = album.hash
        else:
            # logger.debug("selectAlbum")
            # logger.debug(f"{selected_album_hash=}")
            album = _get_album_for_user_or_404(request, selected_album_hash)

            # check if file is not already in album
            if instance.album_set.filter(pk=album.pk).count() == 0:
                # add file to album
                instance.album_set.add(album)
                instance.save()
    elif "btnBulkProcessing_id_taxon" in form.data:
        if not request.user.caiduser.can_edit("taxon"):
            raise PermissionDenied
        observations = list(instance.observations.order_by("pk")[:2])
        if len(observations) > 1:
            return "skipped_taxon_multiple_observations"
        observation = observations[0] if observations else instance.first_observation_get_or_create
        taxon = form_bulk_processing.cleaned_data["taxon"]
        if observation.taxon != taxon:
            observation.taxon = taxon
            observation.taxon_verified = False
            observation.taxon_verified_at = None
        instance.updated_by = request.user.caiduser
        instance.updated_at = django.utils.timezone.now()
        instance.save(update_fields=["updated_by", "updated_at"])
        observation.save()
        instance.parent.update_status()
    elif "btnBulkProcessing_id_identity" in form.data:
        observations = list(instance.observations.all()[:2])
        if len(observations) > 1:
            return "skipped_identity_multiple_observations"
        observation = observations[0] if observations else instance.first_observation_get_or_create
        identity = form_bulk_processing.cleaned_data["identity"]
        if observation.identity != identity:
            observation.identity_is_representative = False
        observation.identity = identity
        instance.updated_by = request.user.caiduser
        instance.updated_at = django.utils.timezone.now()
        instance.save(update_fields=["updated_by", "updated_at"])
        observation.save()
    elif "btnBulkProcessing_id_identity_is_representative" in form.data:
        observations = list(instance.observations.all())
        if len(observations) > 1:
            return "skipped_representative_multiple_observations"
        observation = observations[0] if observations else instance.first_observation_get_or_create
        representative = form_bulk_processing.cleaned_data["identity_is_representative"]
        if representative and (not observation.identity_id or observation.is_no_detection_placeholder):
            return "skipped_missing_identity"
        observation.identity_is_representative = representative
        observation.updated_by = request.user.caiduser
        observation.updated_at = django.utils.timezone.now()
        observation.save(update_fields=["identity_is_representative", "updated_by", "updated_at"])
        instance.updated_by = request.user.caiduser
        instance.updated_at = django.utils.timezone.now()
        instance.save(update_fields=["updated_by", "updated_at"])
    elif "btnBulkProcessing_set_full_image_bbox" in form.data:
        _set_mediafile_bbox_to_full_image(instance, request.user.caiduser)
    elif "btnBulkProcessing_remove_bbox" in form.data:
        _remove_mediafile_bbox(instance, request.user.caiduser)

    return "updated"


def _add_bulk_processing_result_messages(request, result_counts: dict) -> None:
    skipped_representative = result_counts.get("skipped_representative_multiple_observations", 0)
    skipped_identity = result_counts.get("skipped_identity_multiple_observations", 0)
    skipped_taxon = result_counts.get("skipped_taxon_multiple_observations", 0)
    missing = result_counts.get("skipped_missing_identity", 0)
    if missing:
        messages.warning(request, f"Skipped {missing} media files without an assigned identity.")
    if skipped_representative:
        messages.warning(
            request,
            "Representative identity was not changed for "
            f"{skipped_representative} media files with multiple observations. "
            "Edit representative flags in the media file detail for those files.",
        )
    if skipped_identity:
        messages.warning(
            request,
            "Identity was not changed for "
            f"{skipped_identity} media files with multiple observations. "
            "Choose the animal in the media file detail instead.",
        )
    if skipped_taxon:
        messages.warning(
            request,
            f"Skipped {skipped_taxon} media file{'s' if skipped_taxon != 1 else ''} with multiple observations. "
            "Open Observations to choose which animals to classify.",
        )


@login_required
@transaction.atomic
def change_mediafiles_datetime(request):
    """Old bookmarks cannot safely identify which files the user selected."""
    messages.info(request, "Select observations, then choose Change date and time of containing media files.")
    return redirect("caidapp:observations")


@login_required
def mediafiles_stats_view(request):
    """Show mediafiles stats."""
    mediafiles, _, _, _ = _get_filtered_mediafiles_queryset(request)

    map_html = views_locality.create_map_from_mediafiles(mediafiles)
    # logger.debug(f"{map_html=}")
    taxon_stats_html = _taxon_stats_for_mediafiles(mediafiles)
    return render(
        request,
        "caidapp/media_files_stats.html",
        # "caidapp/media_files_update.html",
        {
            "map_html": map_html,
            "taxon_stats_html": taxon_stats_html,
        },
    )


@login_required
@transaction.atomic
def select_taxon_for_identification(request, uploadedarchive_id: int):
    """Select taxon for identification."""
    profile = request.user.caiduser
    if not can_send_taxon_archive(profile):
        raise PermissionDenied
    next_url = request.GET.get("next") or request.POST.get("next")
    if not url_has_allowed_host_and_scheme(next_url, {request.get_host()}, require_https=request.is_secure()):
        next_url = reverse("caidapp:uploads_ready_for_identification")
    scope = models.UploadedArchive.objects.filter(**models.user_has_access_filter_params(profile, "owner"))
    if request.method == "POST":
        scope = scope.select_for_update()
    archive = get_object_or_404(scope, pk=uploadedarchive_id)
    if (
        archive.is_for_identification
        or archive.contains_single_taxon
        or not archive.import_finished
        or archive.taxon_status not in {"TV", "TKN"}
    ):
        messages.info(request, "This upload is no longer waiting to be sent to identification.")
        return redirect(next_url)
    if models.get_mediafiles_with_missing_taxon(profile, uploadedarchive=archive).exists():
        messages.info(request, "Finish annotating missing taxa before sending this upload to identification.")
        return redirect(next_url)
    taxa = (
        models.verifiable_taxon_observations(AnimalObservation.objects.filter(mediafile__parent=archive))
        .values("taxon_id", "taxon__name")
        .annotate(observation_count=Count("pk"), mediafile_count=Count("mediafile_id", distinct=True))
        .order_by("taxon__name", "taxon_id")
    )
    choices = {row["taxon_id"]: row for row in taxa}
    initial = next(
        (
            taxon
            for taxon in (archive.taxon_for_identification, profile.workgroup.default_taxon_for_identification)
            if taxon and taxon.pk in choices
        ),
        None,
    )
    if initial is None and len(choices) == 1:
        initial = next(iter(choices))
    form = UploadedArchiveSelectTaxonForIdentificationForm(
        request.POST if request.method == "POST" else None,
        initial={"taxon_for_identification": initial},
    )
    field = form.fields["taxon_for_identification"]
    field.queryset = field.queryset.filter(pk__in=choices)

    def label_for_taxon(taxon):
        count = choices[taxon.pk]["observation_count"]
        return f"{taxon.name} ({count} observation{'s' if count != 1 else ''})"

    field.label_from_instance = label_for_taxon
    if request.method == "POST" and form.is_valid():
        taxon = form.cleaned_data["taxon_for_identification"]
        archive.taxon_for_identification = taxon
        archive.identification_status = "IR"
        archive.is_for_identification = True
        archive.save(update_fields=["taxon_for_identification", "identification_status", "is_for_identification"])
        messages.success(request, f"Sent {archive} to identification for {taxon}.")
        return redirect(next_url)
    return render(
        request,
        "caidapp/taxon_handoff.html",
        {
            "form": form,
            "archive": archive,
            "next_url": next_url,
            "taxon_choices": choices.values(),
        },
    )


@login_required
def create_new_album(request, name="New Album"):
    """Create new album."""
    album = Album()
    album.name = name
    album.owner = request.user.caiduser
    album.save()
    return album


class WorkgroupAdminRequiredMixin(LoginRequiredMixin, UserPassesTestMixin):
    def test_func(self):
        """Require an administrator assigned to a workgroup."""
        member = self.request.user.caiduser
        return member.workgroup_admin and member.workgroup_id is not None


def _build_identity_merge_regex_chatgpt_prompt(current_regex: str) -> str:
    return (
        "Help me configure a Python regular expression for wildlife identity merge suggestions.\n\n"
        "The application applies the regex separately to two identity names BEFORE calculating Le"
        "venshtein distance. The regex extracts an identity-distinguishing token:\n- If both names"
        " match and their captured values differ, the pair must never be suggested for merging.\n-"
        " If both names match and captured values are identical, normal Levenshtein comparison co"
        "ntinues.\n- If only one or neither name matches, normal Levenshtein comparison continues."
        "\n- When the regex has capture groups, the application compares the groups. Without captu"
        "re groups, it compares the full match.\n\nExample: Sara_juv.22-1 must not merge with Sara_"
        "juv.22-2 or Sara_juv.23-1. A suitable regex captures year 22 and juvenile index 1 separa"
        "tely.\n\nCurrent regex:\n"
        f"{current_regex}"
        "\n\nFirst consult me: ask for representative identity names that must not be paired, names"
        " that should still be allowed to pair, and naming variants or separators that occur. The"
        "n explain the proposed capture groups and test the regex against my examples. Do not fin"
        "alize until ambiguities have been discussed.\n\nConduct the consultation and all explanati"
        "ons in the language used by the user. If the user's language is not yet clear, ask which"
        " language they prefer.\n\nWhen we agree, put the final regex by itself on the LAST line of"
        " your response. The last line must contain only the regex: no Markdown code fence, no qu"
        "otation marks, and no Python r prefix."
    )


class WorkgroupUpdateView(WorkgroupAdminRequiredMixin, UpdateView):
    model = WorkGroup
    form_class = forms.WorkgroupForm
    template_name = "caidapp/workgroup_settings.html"
    success_url = reverse_lazy("caidapp:home")

    def get_queryset(self):
        """Restrict settings to the current workgroup."""
        return WorkGroup.objects.filter(pk=self.request.user.caiduser.workgroup_id)

    def form_valid(self, form):
        """If the form is valid, save the associated model."""
        identification_model_changed = "identification_model" in form.changed_data
        response = super().form_valid(form)
        if identification_model_changed:
            messages.info(
                self.request,
                "The identification model changed. An identification refresh has been scheduled.",
            )
        return response

    def get_context_data(self, **kwargs):
        """Get context data for the template."""
        context = super().get_context_data(**kwargs)
        regex_prompt = _build_identity_merge_regex_chatgpt_prompt(self.object.get_identity_merge_distinguishing_regex())
        context["identity_merge_regex_chatgpt_prompt"] = regex_prompt
        context["identity_merge_regex_chatgpt_url"] = f"https://chatgpt.com/?q={urllib.parse.quote(regex_prompt)}"
        return context


class WorkgroupMemberListView(WorkgroupAdminRequiredMixin, ListView):
    model = models.CaIDUser
    template_name = "caidapp/workgroup_members.html"
    context_object_name = "workgroup_members"

    def get_queryset(self):
        """Return members of the current user's workgroup ordered by username."""
        return (
            models.CaIDUser.objects.filter(workgroup=self.request.user.caiduser.workgroup)
            .select_related("user")
            .order_by("user__username")
        )


class WorkgroupMemberUpdateView(WorkgroupAdminRequiredMixin, UpdateView):
    model = models.CaIDUser
    form_class = forms.WorkgroupMemberWorkflowForm
    template_name = "caidapp/workgroup_member_settings.html"
    success_url = reverse_lazy("caidapp:workgroup_members")

    def get_queryset(self):
        """Restrict workflow-access edits to members of the current user's workgroup."""
        return models.CaIDUser.objects.filter(workgroup=self.request.user.caiduser.workgroup).select_related("user")


# remove, depreceated
# @login_required
# def workgroup_update(request, workgroup_hash: str):
#     """Update workgroup."""
#     workgroup = get_object_or_404(WorkGroup, hash=workgroup_hash)
#     if request.method == "POST":
#         form = WorkgroupUsersForm(request.POST)
#         logger.debug(request.POST)
#         logger.debug(form)
#         if form.is_valid():
#             logger.debug(form.cleaned_data)
#             workgroup_users_all = workgroup.caiduser_set.all()
#             logger.debug(f"Former all users {workgroup_users_all}")
#             workgroup.caiduser_set.set(form.cleaned_data["workgroup_users"])
#
#             pass
#             # logger
#             # form.save()
#             # return redirect("workgroup_list")
#     else:
#
#         workgroup_users = workgroup.caiduser_set.all()
#         data = {
#             # 'id': dog_request_id,
#             # 'color': dog_color,
#             "workgroup_users": workgroup_users,
#         }
#         form = WorkgroupUsersForm(data)
#         # form = WorkgroupUsersForm(instance=workgroup.)
#     return render(
#         request,
#         "caidapp/update_form.html",
#         {
#             "form": form,
#             "headline": "Update workgroup",
#             "button": "Save",
#             # "user_is_staff": request.user.is_staff,
#         },
#     )
#     return render(request, "caidapp/update_form.html", {"form": workgroup_hash})


def _update_csv_by_uploadedarchive(request, uploadedarchive_id: int):
    uploaded_archive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id)

    if uploaded_archive.owner.workgroup == request.user.caiduser.workgroup:
        updated_at = uploaded_archive.output_updated_at
        logger.debug(f"{updated_at=}")
        if updated_at is None:
            # set updated_at to old date
            updated_at = datetime.datetime(2000, 1, 1, 0, 0, 0, 0).replace(tzinfo=ZoneInfo(settings.TIME_ZONE))
        # check if mediafiles are updated later than updated_at

        mediafiles = MediaFile.objects.filter(parent=uploaded_archive)
        logger.debug(f"  1  {mediafiles=}")
        logger.debug(f"  1  {mediafiles.first().updated_at=}")
        mediafiles = mediafiles.filter(updated_at__gt=updated_at).all()
        logger.debug(f"  2  {mediafiles=}")
        # mediafiles = MediaFile.objects.filter(
        #     Q(parent=uploaded_archive) & Q(updated_at__gt=updated_at)
        # ).all()
        # logger.debug(f"{mediafiles=}")
        if len(mediafiles) > 0:
            logger.debug("  sync mediafiles with csv")
            logger.debug(f"  {uploaded_archive.csv_file=}")
            update_metadata_csv_by_uploaded_archive(uploaded_archive, create_missing=False)
            return True

    return False


@login_required
def download_uploadedarchive_images(request, uploadedarchive_id: int):
    """Download uploaded file."""
    uploaded_archive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id)

    if uploaded_archive.owner.workgroup == request.user.caiduser.workgroup:
        _update_csv_by_uploadedarchive(request, uploadedarchive_id)
        # file_path = Path(settings.MEDIA_ROOT) / uploaded_file.archivefile.name
        file_path = Path(settings.MEDIA_ROOT) / uploaded_archive.zip_file.name
        logger.debug(f"{file_path=}")

        if file_path.exists():
            with open(file_path, "rb") as fh:
                response = HttpResponse(fh.read(), content_type="application/zip")
                response["Content-Disposition"] = "inline; filename=" + os.path.basename(file_path)
                return response
        raise Http404
    else:
        messages.error(request, "Only the owner can download the file")
        return redirect("/caidapp/uploads")


@login_required
def download_uploadedarchive_csv(request, uploadedarchive_id: int):
    """Download uploaded file."""
    # get mediaifles_ids based on uplodedarchive id
    uploaded_archive = get_object_or_404(UploadedArchive, pk=uploadedarchive_id)

    # full_mediafiles = MediaFile.objects.filter(parent=uploaded_archive)
    # mediafile_ids = list(full_mediafiles.values_list("id", flat=True))
    if (
        uploaded_archive.ownder == request.user.caiduser
        or uploaded_archive.owner.workgroup == request.user.caiduser.workgroup
    ):
        _update_csv_by_uploadedarchive(request, uploadedarchive_id)
        file_path = Path(settings.MEDIA_ROOT) / uploaded_archive.csv_file.name
        logger.debug(f"{file_path=}")
        if file_path.exists():
            with open(file_path, "rb") as fh:
                response = HttpResponse(fh.read(), content_type="application/zip")
                response["Content-Disposition"] = "inline; filename=" + os.path.basename(file_path)
                return response
        raise Http404
    else:
        messages.error(request, "Only the owner can download the file")
        return redirect("/caidapp/uploads")


def _get_mediafiles_for_export(request, uploadedarchive_id: Optional[int]) -> Tuple[QuerySet, Optional[str]]:
    """Get mediafiles for export based on explicit URL scope and filters."""
    mediafiles, _, _, name_suggestion = _get_filtered_mediafiles_queryset(
        request,
        uploadedarchive_id=uploadedarchive_id,
    )
    mediafiles = mediafiles.select_related("parent", "locality", "sequence").prefetch_related(
        Prefetch(
            "observations",
            queryset=AnimalObservation.objects.select_related("taxon", "predicted_taxon", "identity").order_by("id"),
        )
    )
    return mediafiles, name_suggestion


def _sanitize_export_component(value: Optional[object], default: str = "unknown") -> str:
    """Sanitize a single path component used in exported filenames."""
    text = str(value).strip() if value is not None else ""
    if not text:
        text = default
    text = model_tools.remove_diacritics(text)
    text = re.sub(r'[<>:"/\\\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip(" ._")
    if text in {"", ".", ".."}:
        return default
    return text


def _build_export_value(unique_values: List[str], unknown_label: str, mixed_label: str) -> Tuple[str, str]:
    """Return aggregate export value and joined list representation."""
    sanitized_values = sorted(
        {_sanitize_export_component(value, default=unknown_label) for value in unique_values if value}
    )
    if not sanitized_values:
        return unknown_label, unknown_label
    if len(sanitized_values) == 1:
        return sanitized_values[0], sanitized_values[0]
    return mixed_label, "+".join(sanitized_values)


def _get_mediafile_export_context(mediafile: models.MediaFile) -> Dict[str, str]:
    """Return filename template context based on mediafile and its observations."""
    observation_taxa = []
    observation_identities = []
    for observation in mediafile.observations.all():
        if observation.taxon_id and observation.taxon:
            observation_taxa.append(observation.taxon.name)
        if observation.identity_id and observation.identity:
            observation_identities.append(observation.identity.name)

    species, species_list = _build_export_value(observation_taxa, "unknown_species", "mixed_species")
    identity, identity_list = _build_export_value(observation_identities, "unknown_identity", "mixed_identity")

    mediafile_name = Path(mediafile.mediafile.name) if mediafile.mediafile else Path(str(mediafile.pk))
    original_stem = Path(mediafile.original_filename).stem if mediafile.original_filename else mediafile_name.stem
    extension = mediafile_name.suffix or Path(mediafile.original_filename).suffix
    locality = _sanitize_export_component(
        mediafile.locality.name if mediafile.locality else None, default="unknown_locality"
    )
    captured_date = mediafile.captured_at.strftime("%Y-%m-%d") if mediafile.captured_at else "unknown_date"

    return {
        "hash": _sanitize_export_component(mediafile_name.stem or mediafile.pk, default=str(mediafile.pk)),
        "species": species,
        "identity": identity,
        "species_list": species_list,
        "identity_list": identity_list,
        "ext": extension.lstrip("."),
        "dotext": extension,
        "original_name": _sanitize_export_component(original_stem, default="original"),
        "locality": locality,
        "date": captured_date,
        "mediafile_id": str(mediafile.pk),
    }


def _render_mediafile_export_path(template: str, mediafile: models.MediaFile) -> str:
    """Render and sanitize export path for a single mediafile."""
    formatter = Formatter()
    context = _get_mediafile_export_context(mediafile)
    try:
        rendered = formatter.vformat(template, args=(), kwargs=context)
    except KeyError as exc:
        raise ValueError(f"Unknown export placeholder: {exc.args[0]}") from exc

    normalized_parts = []
    for part in rendered.replace("\\", "/").split("/"):
        if not part or part == ".":
            continue
        normalized_parts.append(_sanitize_export_component(part, default="item"))

    if not normalized_parts:
        raise ValueError("Export template produced an empty path.")
    return "/".join(normalized_parts)


def _get_mediafile_export_template(request: HttpRequest) -> str:
    """Resolve export template from predefined schema or explicit custom template."""
    export_scheme = request.GET.get("export_scheme", "species_identity")
    export_path_template = request.GET.get("export_path_template", "").strip().replace("{.ext}", "{dotext}")

    if export_path_template:
        return export_path_template
    if export_scheme == "custom":
        raise ValueError("Custom export template is empty.")
    if export_scheme in MEDIAFILE_EXPORT_SCHEMAS:
        return MEDIAFILE_EXPORT_SCHEMAS[export_scheme]
    raise ValueError(f"Unknown export scheme: {export_scheme}")


def _build_export_mediafiles_data(request: HttpRequest, mediafiles: QuerySet) -> List[Dict[str, str]]:
    """Prepare mediafiles list for ZIP export with unique output paths."""
    template = _get_mediafile_export_template(request)
    seen_paths: Dict[str, int] = {}
    mediafiles_data = []
    for mediafile in mediafiles:
        output_name = _render_mediafile_export_path(template, mediafile)
        count = seen_paths.get(output_name, 0)
        seen_paths[output_name] = count + 1
        if count:
            output_path = Path(output_name)
            output_name = str(output_path.with_name(f"{output_path.stem}__{count + 1}{output_path.suffix}")).replace(
                "\\", "/"
            )
        mediafiles_data.append({"path": mediafile.mediafile.name, "output_name": output_name})
    return mediafiles_data


def _download_mediafiles(request: HttpRequest) -> QuerySet:
    """Use the same file scope and observation subset for counts, spreadsheets and ZIPs."""
    selection = request.workflow
    files = workflow_selection.visible_files(request.user.caiduser, selection.kind)
    observations = AnimalObservation.objects.select_related("taxon", "predicted_taxon", "identity").order_by("id")
    ids = selection.payload.get("observations")
    if ids is not None:
        observations = observations.filter(pk__in=ids)
    return (
        files.filter(pk__in=selection.payload["files"])
        .select_related("parent", "locality", "sequence")
        .prefetch_related(Prefetch("observations", queryset=observations))
        .order_by("sequence_id", "captured_at", "id")
    )


def _identity_export_values(identity: Optional[models.IndividualIdentity]) -> Dict[str, str]:
    if identity is None:
        return {"unique_name": "", "code": "", "juv_code": ""}
    return {
        "unique_name": identity.name or "",
        "code": identity.code or "",
        "juv_code": identity.juv_code or "",
    }


def _annotate_identities_with_mediafile_count(queryset):
    """Annotate identities with the number of linked distinct media files."""
    return queryset.annotate(mediafile_count=Count("animalobservation__mediafile", distinct=True))


def _location_export_values(mediafile: models.MediaFile) -> Dict[str, str]:
    effective_location = mediafile.effective_location
    if effective_location and "," in str(effective_location):
        latitude, longitude = [part.strip() for part in str(effective_location).split(",", 1)]
    else:
        latitude, longitude = "", ""
    return {
        "locality coordinates": str(effective_location) if effective_location else "",
        "latitude": latitude,
        "longitude": longitude,
        "locality_id": mediafile.locality_id or "",
        "mediafile_location": str(mediafile.location) if mediafile.location else "",
        "locality_location": (
            str(mediafile.locality.location) if mediafile.locality and mediafile.locality.location else ""
        ),
        "location_source": mediafile.effective_location_source or "",
    }


def _build_sequence_observation_export_records(
    mediafiles: QuerySet,
    request: Optional[HttpRequest] = None,
    columns: Optional[List[str]] = None,
    include_export_path: bool = True,
) -> List[Dict[str, object]]:
    """Build observation-level export records from mediafiles."""
    selected_columns = columns or SEQUENCE_EXPORT_DEFAULT_COLUMNS
    mediafile_export_paths = {}
    if include_export_path and request is not None:
        for mediafile in mediafiles:
            mediafile_export_paths[mediafile.id] = _render_mediafile_export_path(
                _get_mediafile_export_template(request), mediafile
            )

    records = []
    for mediafile in mediafiles:
        all_rows = list(mediafile.observations.all())
        observations = [row for row in all_rows if not row.is_no_detection_placeholder] or all_rows or [None]
        mediafile_location_values = _location_export_values(mediafile)
        for exported_row in observations:
            observation = exported_row if exported_row and not exported_row.is_no_detection_placeholder else None
            taxon = observation.taxon if observation else None
            predicted_taxon = observation.predicted_taxon if observation else None
            identity = observation.identity if observation else None
            row = {
                "mediafile_id": mediafile.id,
                "observation_id": observation.id if observation else "",
                "record_revision": spreadsheet_review.revision(mediafile, exported_row),
                "detection_status": spreadsheet_review.detection_status(exported_row),
                "taxon_id": taxon.id if taxon else "",
                "original_path": mediafile.original_filename or mediafile.mediafile.name,
                "export_path": mediafile_export_paths.get(mediafile.id, ""),
                "uploaded_archive": mediafile.parent.name if mediafile.parent else "",
                "sequence_id": mediafile.sequence_id or "",
                "datetime": mediafile.captured_at.isoformat() if mediafile.captured_at else "",
                "media_type": mediafile.media_type,
                "locality name": mediafile.locality.name if mediafile.locality else "",
                "predicted_category": taxon.name if taxon else "",
                "taxon_verified": observation.taxon_verified if observation else "",
                "predicted_taxon": predicted_taxon.name if predicted_taxon else "",
                "predicted_taxon_id": predicted_taxon.id if predicted_taxon else "",
                "predicted_taxon_confidence": (observation.predicted_taxon_confidence if observation else ""),
                "identity_is_representative": (observation.identity_is_representative if observation else ""),
                "identity_id": identity.id if identity else "",
                "orientation": observation.orientation if observation else "",
                "bbox_cx": observation.bbox_x_center if observation else "",
                "bbox_cy": observation.bbox_y_center if observation else "",
                "bbox_w": observation.bbox_width if observation else "",
                "bbox_h": observation.bbox_height if observation else "",
                "mediafile_note": mediafile.note,
                "note": mediafile.note,
                "locality_check_at": (
                    mediafile.parent.locality_check_at.isoformat()
                    if mediafile.parent and mediafile.parent.locality_check_at
                    else ""
                ),
            }
            row.update(mediafile_location_values)
            row.update(_identity_export_values(identity))
            records.append({column: row.get(column, "") for column in selected_columns})
    return records


def _sequence_export_dataframe(
    mediafiles: QuerySet, request: HttpRequest, columns: Optional[List[str]] = None
) -> pd.DataFrame:
    records = _build_sequence_observation_export_records(mediafiles, request=request, columns=columns)
    return pd.DataFrame.from_records(records, columns=columns or SEQUENCE_EXPORT_DEFAULT_COLUMNS)


def _get_sequence_export_columns(request: HttpRequest) -> List[str]:
    requested_columns = request.GET.getlist("columns")
    valid_columns = [column for column, _label in SEQUENCE_EXPORT_COLUMNS]
    selected_columns = [column for column in valid_columns if column in requested_columns]
    return selected_columns or SEQUENCE_EXPORT_DEFAULT_COLUMNS


def _export_column_groups():
    """Present all existing metadata columns in domain-specific groups."""
    groups = [
        ("Identity", {"unique_name", "code", "juv_code", "identity_id", "identity_is_representative"}),
        (
            "Taxon and detection",
            {
                "taxon_id",
                "predicted_category",
                "taxon_verified",
                "detection_status",
                "predicted_taxon",
                "predicted_taxon_id",
                "predicted_taxon_confidence",
                "orientation",
                "bbox_cx",
                "bbox_cy",
                "bbox_w",
                "bbox_h",
            },
        ),
        (
            "Location",
            {
                "locality name",
                "locality_id",
                "mediafile_location",
                "locality_location",
                "location_source",
                "locality coordinates",
                "latitude",
                "longitude",
            },
        ),
        (
            "Media file and observation",
            {
                "original_path",
                "export_path",
                "datetime",
                "uploaded_archive",
                "locality_check_at",
                "mediafile_id",
                "sequence_id",
                "observation_id",
                "record_revision",
                "media_type",
                "mediafile_note",
                "note",
            },
        ),
    ]
    return [
        (title, [(column, label) for column, label in SEQUENCE_EXPORT_COLUMNS if column in names])
        for title, names in groups
    ]


def _render_export_configuration(request, mediafiles, *, observations=False):
    """Render the shared export workspace without changing the saved selection."""
    if observations:
        collection = "Observations"
        route = "caidapp:observations"
        csv_route = "caidapp:download_csv_for_observations_selection"
        xlsx_route = "caidapp:download_xlsx_for_observations_selection"
        zip_route = "caidapp:download_zip_for_observations"
    else:
        collection = "Sequence export"
        route = "caidapp:observations"
        csv_route = "caidapp:download_csv_for_sequences"
        xlsx_route = "caidapp:download_xlsx_for_sequences"
        zip_route = "caidapp:download_zip_for_sequences"
    return_url = request.workflow.payload["return_url"] or reverse(route)
    selected_ids = request.workflow.payload["observations"] if observations else None
    # Match the spreadsheet writer, including a blank row for a file without detections.
    rows = Q(observations__is_no_detection_placeholder=False)
    if selected_ids is not None:
        rows &= Q(observations__pk__in=selected_ids)
    totals = (
        mediafiles.order_by()
        .values("pk")
        .annotate(row_count=Greatest(Count("observations", filter=rows, distinct=True), Value(1)))
        .aggregate(files=Count("pk"), rows=Sum("row_count", default=0))
    )
    return render(
        request,
        "caidapp/sequences_download.html",
        {
            "mediafile_count": totals["files"],
            "metadata_row_count": totals["rows"],
            "return_url": return_url,
            "export_column_groups": _export_column_groups(),
            "default_export_columns": SEQUENCE_EXPORT_DEFAULT_COLUMNS,
            "export_schemas": MEDIAFILE_EXPORT_SCHEMAS,
            "download_title": f"Download {collection.lower()}",
            "breadcrumb_label": collection,
            "download_csv_url_name": csv_route,
            "download_xlsx_url_name": xlsx_route,
            "download_zip_url_name": zip_route,
            "show_import_link": not observations,
            "show_beta_stability_export": observations,
            "observation_selection": selected_ids is not None,
            "selection": request.workflow.pk,
            "expires_at": request.workflow.expires_at,
            "sample_files": list(mediafiles.values_list("pk", "original_filename")[:5]),
            "sample_observations": selected_ids[:5] if selected_ids else [],
        },
    )


@login_required
@workflow_selection.export("sequences", configuration=True)
def download_sequences_view(request) -> HttpResponse:
    """Configure downloads created from the current Sequences selection."""
    return _render_export_configuration(request, _download_mediafiles(request))


@login_required
@workflow_selection.export("sequences")
def download_csv_for_sequences_view(request) -> HttpResponse:
    """Download observation-level CSV from the current sequence download selection."""
    mediafiles = _download_mediafiles(request)
    columns = _get_sequence_export_columns(request)
    df = _sequence_export_dataframe(mediafiles, request, columns)
    if df.empty:
        return HttpResponse("No data available to export.", content_type="text/plain")

    response = HttpResponse(df.to_csv(index=False), content_type="text/csv")
    response["Content-Disposition"] = "attachment; filename=sequence_metadata.csv"
    return response


@login_required
@workflow_selection.export("sequences")
def download_xlsx_for_sequences_view(request) -> HttpResponse:
    """Download observation-level XLSX from the current sequence download selection."""
    mediafiles = _download_mediafiles(request)
    columns = _get_sequence_export_columns(request)
    df = _sequence_export_dataframe(mediafiles, request, columns)
    if df.empty:
        return HttpResponse("No data available to export.", content_type="text/plain")

    df = model_tools.convert_datetime_to_naive(df)
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Media files")
    output.seek(0)

    response = HttpResponse(output, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    response["Content-Disposition"] = "attachment; filename=sequence_metadata.xlsx"
    return response


@login_required
@workflow_selection.export("sequences")
def download_zip_for_sequences_view(request) -> JsonResponse:
    """Prepare ZIP with selected sequence media files and observation-level metadata."""
    mediafiles = _download_mediafiles(request)
    if not mediafiles.exists():
        return JsonResponse({"message": "No media files were selected for download."}, status=400)

    try:
        mediafiles_data = _build_export_mediafiles_data(request, mediafiles)
    except ValueError as exc:
        return JsonResponse({"message": str(exc)}, status=400)

    export_path_by_mediafile_id = {}
    for mediafile_data, mediafile in zip(mediafiles_data, mediafiles):
        export_path_by_mediafile_id[mediafile.id] = mediafile_data["output_name"]
    metadata_records = _build_sequence_observation_export_records(
        mediafiles,
        request=request,
        columns=SEQUENCE_EXPORT_DEFAULT_COLUMNS,
    )
    for record in metadata_records:
        record["export_path"] = export_path_by_mediafile_id.get(record["mediafile_id"], record.get("export_path", ""))

    datetime_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    user_hash = request.user.caiduser.hash
    abs_zip_path = Path(settings.MEDIA_ROOT) / "users" / user_hash / f"sequence_mediafiles.{datetime_str}.zip"
    from .export_runs import start_export

    run = start_export(
        request.user.caiduser,
        "create_mediafiles_zip_with_metadata",
        [user_hash, mediafiles_data, str(abs_zip_path), metadata_records],
        2,
        filename=abs_zip_path.name,
        label="Sequence media files export",
    )
    return _export_run_response(run)


@login_required
@workflow_selection.export("observations", configuration=True)
def download_observations_view(request: HttpRequest) -> HttpResponse:
    """Configure the media-file and metadata export prepared from Observations."""
    return _render_export_configuration(request, _download_mediafiles(request), observations=True)


@login_required
@workflow_selection.export("observations")
def download_csv_for_observations_selection_view(request) -> HttpResponse:
    """Export metadata for the observation selection as a downloadable CSV response."""
    mediafiles = _download_mediafiles(request)
    df = _sequence_export_dataframe(mediafiles, request, _get_sequence_export_columns(request))
    if df.empty:
        return HttpResponse("No data available to export.", content_type="text/plain")
    response = HttpResponse(df.to_csv(index=False), content_type="text/csv")
    return _observation_attachment(request, response, "csv")


@login_required
@workflow_selection.export("observations")
def download_xlsx_for_observations_selection_view(request) -> HttpResponse:
    """Export metadata for the observation selection as an XLSX with timezone-naive dates."""
    mediafiles = _download_mediafiles(request)
    df = _sequence_export_dataframe(mediafiles, request, _get_sequence_export_columns(request))
    if df.empty:
        return HttpResponse("No data available to export.", content_type="text/plain")
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        model_tools.convert_datetime_to_naive(df).to_excel(writer, index=False, sheet_name="Observations")
    output.seek(0)
    response = HttpResponse(output, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    return _observation_attachment(request, response, "xlsx")


@login_required
@workflow_selection.export("observations")
def download_zip_for_observations_view(request) -> JsonResponse:
    """Prepare a ZIP with images and observation-level metadata."""
    mediafiles = _download_mediafiles(request)
    if not mediafiles.exists():
        return JsonResponse({"message": "No media files were selected for download."}, status=400)
    try:
        mediafiles_data = _build_export_mediafiles_data(request, mediafiles)
    except ValueError as exc:
        return JsonResponse({"message": str(exc)}, status=400)

    export_path_by_mediafile_id = {
        mediafile.id: mediafile_data["output_name"] for mediafile_data, mediafile in zip(mediafiles_data, mediafiles)
    }
    metadata_records = _build_sequence_observation_export_records(
        mediafiles, request=request, columns=SEQUENCE_EXPORT_DEFAULT_COLUMNS
    )
    for record in metadata_records:
        record["export_path"] = export_path_by_mediafile_id.get(record["mediafile_id"], record.get("export_path", ""))

    datetime_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    user_hash = request.user.caiduser.hash
    abs_zip_path = Path(settings.MEDIA_ROOT) / "users" / user_hash / f"observation_mediafiles.{datetime_str}.zip"
    from .export_runs import start_export

    run = start_export(
        request.user.caiduser,
        "create_mediafiles_zip_with_metadata",
        [user_hash, mediafiles_data, str(abs_zip_path), metadata_records],
        2,
        filename=abs_zip_path.name,
        label="Observations export",
    )
    return _export_run_response(run)


@login_required
def download_csv_for_mediafiles_view(request, uploadedarchive_id: Optional[int] = None):
    """Download observation-level CSV for the filtered media files."""
    mediafiles, name_suggestion = _get_mediafiles_for_export(request, uploadedarchive_id)
    fn = ("metadata_" + name_suggestion) if name_suggestion is not None else "metadata"

    try:
        df = _sequence_export_dataframe(mediafiles, request, SEQUENCE_EXPORT_DEFAULT_COLUMNS)
        if df.empty:
            return HttpResponse("No data available to export.", content_type="text/plain")
    except Exception:
        logger.error(traceback.format_exc())
        return HttpResponse("Error during export.", content_type="text/plain")
    # df = tasks.create_dataframe_from_mediafiles(mediafiles)
    response = HttpResponse(df.to_csv(index=False), content_type="text/csv")
    response["Content-Disposition"] = f"attachment; filename={fn}.csv"
    return response


@login_required
def download_xlsx_for_mediafiles_view(request, uploadedarchive_id: Optional[int] = None):
    """Download observation-level XLSX for the filtered media files."""
    mediafiles, name_suggestion = _get_mediafiles_for_export(request, uploadedarchive_id)
    fn = ("metadata_" + name_suggestion) if name_suggestion is not None else "metadata"

    try:
        df = _sequence_export_dataframe(mediafiles, request, SEQUENCE_EXPORT_DEFAULT_COLUMNS)
        if df.empty:
            return HttpResponse("No data available to export.", content_type="text/plain")
    except Exception:
        logger.error(traceback.format_exc())
        return HttpResponse("Error during export.", content_type="text/plain")

    # convert timezone-aware datetime to naive datetime
    df = model_tools.convert_datetime_to_naive(df)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Observations")

    # Rewind the buffer
    output.seek(0)

    response = HttpResponse(output, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    response["Content-Disposition"] = f"attachment; filename={fn}.xlsx"
    return response


@login_required
def download_xlsx_for_mediafiles_view_NDOP(request, uploadedarchive_id: Optional[int] = None):
    """Download xlsx for media files."""
    logger.debug("download_xlsx_for_mediafiles_view_NDOP")
    mediafiles, name_suggestion = _get_mediafiles_for_export(request, uploadedarchive_id)
    fn = ("metadata_CaID_NDOP_" + name_suggestion) if name_suggestion is not None else "metadata_CaID_NDOP"

    try:
        df = tasks.create_dataframe_from_mediafiles_NDOP(mediafiles)
        if df.empty:
            return HttpResponse("No data available to export.", content_type="text/plain")
    except Exception:
        logger.error(traceback.format_exc())
        return HttpResponse("Error during export.", content_type="text/plain")

    # convert timezone-aware datetime to naive datetime
    df = model_tools.convert_datetime_to_naive(df)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Localities")

    # Rewind the buffer
    output.seek(0)

    response = HttpResponse(output, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    response["Content-Disposition"] = f"attachment; filename={fn}.xlsx"
    return response


@login_required
def download_zip_for_mediafiles_view(request, uploadedarchive_id: Optional[int] = None) -> JsonResponse:
    """Download zip for media files."""
    mediafiles, name_suggestion = _get_mediafiles_for_export(request, uploadedarchive_id)
    # remove diacritics from name_suggestion
    if name_suggestion is not None:
        name_suggestion = model_tools.remove_diacritics(name_suggestion)
    fn = ("mediafiles_" + name_suggestion) if name_suggestion is not None else "mediafiles"
    # number_of_mediafiles = len(mediafiles)
    logger.debug(f"{len(mediafiles)=}")
    datetime_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    user_hash = request.user.caiduser.hash
    abs_zip_path = (
        # Path(settings.MEDIA_ROOT) / "users" / request.user.caiduser.hash / f"mediafiles.zip"
        Path(settings.MEDIA_ROOT)
        / "users"
        / request.user.caiduser.hash
        / f"{fn}.{datetime_str}.zip"
    )

    try:
        mediafiles_data = _build_export_mediafiles_data(request, mediafiles)
    except ValueError as exc:
        return JsonResponse({"message": str(exc)}, status=400)

    if not mediafiles_data:
        return JsonResponse({"message": "No media files matched the selected filters."}, status=400)

    # Start the Celery task

    from .export_runs import start_export

    run = start_export(
        request.user.caiduser,
        "create_mediafiles_zip",
        [user_hash, mediafiles_data, str(abs_zip_path)],
        2,
        filename=abs_zip_path.name,
        label="Media files export",
    )
    return _export_run_response(run)


def _export_run_response(run):
    """Preserve automatic download polling and expose a durable task link."""
    return JsonResponse(
        {
            "task_id": run.prepare_task_id,
            "detail_url": reverse("caidapp:task_detail", kwargs={"run_uuid": run.uuid}),
        }
    )


@login_required
def check_zip_status_view(request, task_id):
    """Check the status of the zip creation task."""
    from .export_runs import refresh_export
    from .views_embedding_runs import _payload

    run = get_object_or_404(
        models.TaskRun,
        kind="export",
        requested_by=request.user.caiduser,
        prepare_task_id=task_id,
    )
    run = refresh_export(run)
    payload = _payload(run)
    return JsonResponse(
        {
            "status": (
                "ready"
                if payload["download_url"]
                else ("error" if run.status in {"succeeded", "failed", "attention"} else "pending")
            ),
            "download_url": payload["download_url"],
            "message": payload["result_summary"] or run.message,
        }
    )


def _generate_new_hash_for_localities():
    for locality in Locality.objects.all():
        locality.hash = models.get_hash8()
        locality.save()


def shared_individual_identity_view(request, identity_hash: str):
    """Show shared individual identity to any user."""
    identity = get_object_or_404(IndividualIdentity, hash=identity_hash)
    mediafiles = MediaFile.objects.filter(
        observations__identity=identity,
        observations__identity_is_representative=True,
    ).distinct()

    return render(
        request,
        "caidapp/identity_detail_public.html",
        {
            "identity": identity,
            "mediafiles": mediafiles,
        },
    )


def set_sort_uploaded_archives_by(request, sort_by: str):
    """Sort uploaded archives by."""
    request.session["sort_uploaded_archives_by"] = sort_by

    # go back to previous page
    return redirect(request.META.get("HTTP_REFERER", "/"))


# def set_sort_identities_by(request, sort_by: str):
#     """Sort uploaded archives by."""
#     request.session["sort_identities_by"] = sort_by
#
#     # go back to previous page
#     return redirect(request.META.get("HTTP_REFERER", "/"))


# def set_sort_localities_by(request, sort_by: str):
#     """Sort uploaded archives by."""
#     request.session["sort_localities_by"] = sort_by
#
#     # go back to previous page
#     return redirect(request.META.get("HTTP_REFERER", "/"))


def uploaded_archive_get_order_by(request):
    """Get order by for uploaded archives."""
    sort_by = request.session.get("sort_uploaded_archives_by", "-uploaded_at")
    return sort_by


UPLOAD_ARCHIVE_PAGE_SIZES = (6, 12, 24, 48, 96)


def set_item_number_uploaded_archives(request, item_number: int):
    """Sort uploaded archives by."""
    request.session["item_number_uploaded_archives"] = item_number

    # go back to previous page
    return redirect(request.META.get("HTTP_REFERER", "/"))


def get_item_number_uploaded_archives(request):
    """Prefer the URL page size and remember valid choices for later visits."""
    raw_value = request.GET.get("per_page")
    if raw_value is not None:
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = None
        if value is not None and 0 < value <= max(UPLOAD_ARCHIVE_PAGE_SIZES):
            if request.session.get("item_number_uploaded_archives") != value:
                request.session["item_number_uploaded_archives"] = value
            return value
    previous = request.session.get("item_number_uploaded_archives", 12)
    return previous if type(previous) is int and 0 < previous <= max(UPLOAD_ARCHIVE_PAGE_SIZES) else 12


@login_required
@require_POST
def switch_private_mode(request):
    """Switch private mode."""
    actual_mode = request.session.get("private_mode", False)
    request.session["private_mode"] = not actual_mode

    return redirect(request.META.get("HTTP_REFERER", "/"))


def _build_image_upload_graph_figure(mediafiles_df: pd.DataFrame):
    """Build the upload statistics figure with a date axis."""
    grouped = (
        mediafiles_df.groupby(["date", "parent__owner__user__username"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["date", "parent__owner__user__username"])
    )
    fig = px.bar(
        grouped,
        x="date",
        y="count",
        color="parent__owner__user__username",
        title="Media Files Uploaded Over Time by User",
        labels={
            "date": "Upload Date",
            "count": "Number of Uploaded Files",
            "parent__owner__user__username": "User",
        },
    )

    fig.update_xaxes(type="date", title_text="Upload Date", rangeslider=dict(visible=True))
    fig.update_yaxes(title_text="Number of Uploads")
    fig.update_layout(hovermode="x unified")
    return fig


class ImageUploadGraphView(View):
    def get(self, request):
        """Render media file uploads across workgroups."""
        mediafiles = MediaFile.objects.all().values("parent__uploaded_at", "parent__owner__user__username")
        df = pd.DataFrame(mediafiles)
        if df.empty:
            return render(request, "caidapp/image_upload_graph.html")
        df["parent__uploaded_at"] = pd.to_datetime(df["parent__uploaded_at"])
        df["date"] = df["parent__uploaded_at"].dt.date

        fig = _build_image_upload_graph_figure(df)
        graph = fig.to_html(full_html=False, config={"scrollZoom": True, "displaylogo": False, "responsive": True})

        return render(request, "caidapp/image_upload_graph.html", {"graph": graph})


def _prepare_merged_individual_identity_object(
    # request,
    individual_from: models.IndividualIdentity,
    individual_to: models.IndividualIdentity,
    # individual_identity_from_id:int, individual_identity_to_id:int
) -> Tuple[models.IndividualIdentity, Dict[str, str]]:

    # individual_from, individual_to = get_individuals(request, individual_identity_from_id,
    #                                                  individual_identity_to_id)
    today = datetime.date.today()
    today_str = today.strftime("%Y-%m-%d")

    differences = generate_differences(individual_to, individual_from)
    differences_str = f"merged: {individual_to.name} + {individual_from.name}, {today_str}\n" + "\n  ".join(
        f"{key}: {value}" for key, value in differences.items()
    )

    # Suggestion based on merging logic
    suggestion = IndividualIdentity(
        name=f"{individual_to.name}",
        owner_workgroup_id=individual_to.owner_workgroup_id,
        sex=individual_to.sex if individual_to.sex != "U" else individual_from.sex,
        coat_type=(individual_to.coat_type if individual_to.coat_type != "U" else individual_from.coat_type),
        birth_date=individual_to.birth_date or individual_from.birth_date,
        death_date=individual_to.death_date or individual_from.death_date,
        note=f"{individual_to.note}\n{individual_from.note}\n" + differences_str,
        code=individual_to.code or individual_from.code,
        juv_code=individual_to.juv_code or individual_from.juv_code,
    )
    for field in IndividualIdentity.PARENT_FIELDS:
        id_field = f"{field}_id"
        setattr(suggestion, id_field, getattr(individual_to, id_field) or getattr(individual_from, id_field))

    return suggestion, differences


def generate_differences(individual1, individual2):
    """Generate differences between two identities."""
    differences = {}
    fields_to_compare = ["sex", "coat_type", "birth_date", "death_date", "code", "juv_code", "mother", "father"]
    for field in fields_to_compare:
        value1 = getattr(individual1, field)
        value2 = getattr(individual2, field)
        if value1 != value2:
            differences[field] = f"{value1} , {value2}"
    return differences


def get_individuals(request, id1, id2, *, lock=False) -> Tuple[models.IndividualIdentity, models.IndividualIdentity]:
    """Fetch the individual identities."""
    identities = _identity_workspace_queryset(request.user.caiduser)
    if lock:
        identities = identities.select_for_update(of=("self",))
    individual_identity1 = get_object_or_404(
        identities,
        pk=id1,
    )
    individual_identity2 = get_object_or_404(
        identities,
        pk=id2,
    )
    return individual_identity1, individual_identity2


def _parse_reversed_pair_indices(value):
    """Read optional saved-pair direction choices from the list URL."""
    return {int(part) for part in value.split(",") if part.isascii() and part.isdecimal()}


class MergeIdentitiesWithPreview(LoginRequiredMixin, View):
    @staticmethod
    def _review_queue(request, individual_from, individual_to):
        """Accept a saved search cursor only for its original pair and authorized workgroup."""
        workgroup = request.user.caiduser.workgroup
        if not request.user.is_staff or workgroup is None:
            return None
        try:
            result_id = int(request.POST.get("review_result") or request.GET.get("review_result", ""))
            index = int(request.POST.get("review_index") or request.GET.get("review_index", ""))
        except (TypeError, ValueError):
            return None
        result = models.IdentificationSimilarPairResult.objects.filter(
            pk=result_id, workgroup=workgroup, status__in=("done", "error")
        ).first()
        if result is None:
            return None
        pairs = result.ordered_pairs()
        if not 0 <= index < len(pairs):
            return None
        pair = pairs[index]
        if {pair.get("class_id_a"), pair.get("class_id_b")} != {individual_from.pk, individual_to.pk}:
            return None
        if tuple(
            sorted((individual_from.pk, individual_to.pk))
        ) in models.MergeIdentitySuggestionExclusion.excluded_pair_ids(workgroup):
            return None
        return {"result": result, "index": index, "pairs": pairs}

    @staticmethod
    def _next_review_url(request, queue, return_url):
        """Find the next still-valid saved pair after the merge, without merging it."""
        remaining = queue["pairs"][queue["index"] + 1 :]
        identity_ids = {pair.get(key) for pair in remaining for key in ("class_id_a", "class_id_b")}
        available_ids = set(
            IndividualIdentity.objects.filter(
                pk__in=identity_ids, owner_workgroup=request.user.caiduser.workgroup
            ).values_list("pk", flat=True)
        )
        return_params = urllib.parse.parse_qs(urllib.parse.urlsplit(return_url).query)
        reversed_indices = _parse_reversed_pair_indices(return_params.get("reversed", [""])[0])
        excluded_pairs = models.MergeIdentitySuggestionExclusion.excluded_pair_ids(request.user.caiduser.workgroup)
        for index, pair in enumerate(remaining, start=queue["index"] + 1):
            source_id, target_id = pair.get("class_id_a"), pair.get("class_id_b")
            if source_id == target_id or source_id not in available_ids or target_id not in available_ids:
                continue
            if tuple(sorted((source_id, target_id))) in excluded_pairs:
                continue
            source_mediafile_id, target_mediafile_id = pair.get("mediafile_a_id"), pair.get("mediafile_b_id")
            if index in reversed_indices:
                source_id, target_id = target_id, source_id
                source_mediafile_id, target_mediafile_id = target_mediafile_id, source_mediafile_id
            params = {
                "next": return_url,
                "review_result": queue["result"].pk,
                "review_index": index,
                "from_mediafile_id": source_mediafile_id or "",
                "to_mediafile_id": target_mediafile_id or "",
            }
            return (
                reverse("caidapp:merge_identities", args=[source_id, target_id]) + "?" + urllib.parse.urlencode(params)
            )
        return None

    @staticmethod
    def _mediafiles_for_preview(identity, requested_id):
        mediafiles = list(identity.observation_mediafiles().order_by("-captured_at", "-id")[:40])
        selected = None
        if requested_id and str(requested_id).isdigit():
            selected = identity.observation_mediafiles().filter(pk=requested_id).first()
        if selected:
            mediafiles = [selected] + [mediafile for mediafile in mediafiles if mediafile.pk != selected.pk]
        elif mediafiles:
            representative = identity.cover_mediafile()
            if representative:
                mediafiles = [representative] + [
                    mediafile for mediafile in mediafiles if mediafile.pk != representative.pk
                ]
        return mediafiles[:40]

    @staticmethod
    def _return_url(request):
        """Preserve the originating page through preview, direction swaps, and submission."""
        return_url = request.GET.get("next") or request.POST.get("next")
        if not return_url and request.method == "GET":
            return_url = request.META.get("HTTP_REFERER")
        if not return_url or not url_has_allowed_host_and_scheme(
            return_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
        ):
            return_url = reverse("caidapp:individual_identities")
        return return_url

    @classmethod
    def _merge_success_url(cls, request, source_id, target_id):
        """Return to the review list or the surviving identity when the source was open."""
        return_url = cls._return_url(request)
        path = urllib.parse.urlsplit(return_url).path
        source_paths = {
            reverse("caidapp:individual_identity_detail", args=[source_id]),
            reverse("caidapp:individual_identity_update", args=[source_id]),
            reverse("caidapp:individual_identity_mediafiles", args=[source_id]),
        }
        if path not in source_paths:
            return return_url
        target_url = reverse("caidapp:individual_identity_detail", args=[target_id])
        parent_url = urllib.parse.parse_qs(urllib.parse.urlsplit(return_url).query).get("next", [""])[0]
        if parent_url and url_has_allowed_host_and_scheme(
            parent_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
        ):
            target_url += "?" + urllib.parse.urlencode({"next": parent_url})
        return target_url

    def _render_preview(self, request, individual_from, individual_to, form):
        differences = generate_differences(individual_to, individual_from)
        difference_rows = []
        for field in differences:
            display = f"get_{field}_display"
            difference_rows.append(
                {
                    "label": form.fields[field].label,
                    "source": (
                        getattr(individual_from, display)()
                        if hasattr(individual_from, display)
                        else getattr(individual_from, field)
                    ),
                    "target": (
                        getattr(individual_to, display)()
                        if hasattr(individual_to, display)
                        else getattr(individual_to, field)
                    ),
                }
            )
        return_url = self._return_url(request)
        review_queue = self._review_queue(request, individual_from, individual_to)
        from_mediafiles = self._mediafiles_for_preview(individual_from, request.GET.get("from_mediafile_id"))
        to_mediafiles = self._mediafiles_for_preview(individual_to, request.GET.get("to_mediafile_id"))
        bboxes = mediafile_bbox_unions([media.pk for media in from_mediafiles + to_mediafiles], by_identity=True)
        for identity, mediafiles in ((individual_from, from_mediafiles), (individual_to, to_mediafiles)):
            for mediafile in mediafiles:
                mediafile.merge_bbox = bboxes.get((mediafile.pk, identity.pk))
        from_mediafile_id = from_mediafiles[0].pk if from_mediafiles else ""
        to_mediafile_id = to_mediafiles[0].pk if to_mediafiles else ""
        swap_url = reverse("caidapp:merge_identities", args=[individual_to.pk, individual_from.pk])
        swap_url += "?" + urllib.parse.urlencode(
            {
                "from_mediafile_id": to_mediafile_id,
                "to_mediafile_id": from_mediafile_id,
                "next": return_url,
            }
        )
        if review_queue:
            swap_url += "&" + urllib.parse.urlencode(
                {"review_result": review_queue["result"].pk, "review_index": review_queue["index"]}
            )
        observation_counts = dict(
            AnimalObservation.objects.filter(identity_id__in=[individual_from.pk, individual_to.pk])
            .values("identity_id")
            .annotate(total=Count("pk"))
            .values_list("identity_id", "total")
        )
        return render(
            request,
            "caidapp/merge_identities_preview.html",
            {
                "form": form,
                "merge_review": bulk_review.SIGNER.sign(
                    identity_changes.merge_scope(request, individual_from, individual_to)
                ),
                "individual_from": individual_from,
                "individual_to": individual_to,
                "from_mediafiles": from_mediafiles,
                "to_mediafiles": to_mediafiles,
                "from_mediafile_id": from_mediafile_id,
                "to_mediafile_id": to_mediafile_id,
                "from_mediafiles_count": individual_from.count_of_mediafiles(),
                "to_mediafiles_count": individual_to.count_of_mediafiles(),
                "differences": differences,
                "difference_rows": difference_rows,
                "from_observations_count": observation_counts.get(individual_from.pk, 0),
                "to_observations_count": observation_counts.get(individual_to.pk, 0),
                "can_merge": request.user.caiduser.can_edit("identity"),
                "swap_url": swap_url,
                "cancel_button_url": return_url,
                "return_url": return_url,
                "review_queue": review_queue,
            },
        )

    def get(self, request, individual_identity_from_id, individual_identity_to_id):
        """Render the merge form."""
        individual_from, individual_to = get_individuals(
            request, individual_identity_from_id, individual_identity_to_id
        )
        if individual_from.pk == individual_to.pk:
            raise Http404("Choose two different identities to merge.")
        suggestion, _ = _prepare_merged_individual_identity_object(individual_from, individual_to)
        form = forms.ReviewedIdentityMergeForm(
            source=individual_from,
            target=individual_to,
            instance=suggestion,
            excluded_parent_ids=(individual_from.pk, individual_to.pk),
        )
        return self._render_preview(request, individual_from, individual_to, form)

    @transaction.atomic
    def post(self, request, individual_identity_from_id, individual_identity_to_id):
        """Handle form submission."""
        _lock_identity_pedigree(request.user.caiduser.workgroup_id)
        individual_from, individual_to = get_individuals(
            request, individual_identity_from_id, individual_identity_to_id, lock=True
        )
        if individual_from.pk == individual_to.pk:
            raise Http404("Choose two different identities to merge.")

        suggestion, _ = _prepare_merged_individual_identity_object(individual_from, individual_to)
        scope = identity_changes.merge_scope(request, individual_from, individual_to)
        if not bulk_review.confirmed(request, scope, "merge_review"):
            return bulk_review.stale_review(request)
        posted = request.POST.copy()
        posted.setdefault("note", suggestion.note)
        form = forms.ReviewedIdentityMergeForm(
            posted,
            source=individual_from,
            target=individual_to,
            instance=copy(individual_to),
            initial={field: getattr(suggestion, f"{field}_id") for field in IndividualIdentity.PARENT_FIELDS},
            excluded_parent_ids=(individual_from.pk,),
        )
        if form.is_valid():
            review_queue = self._review_queue(request, individual_from, individual_to)
            individual_identity = form.save(commit=False)
            individual_identity.updated_by = request.user.caiduser
            try:
                with transaction.atomic():
                    cleaning.record_merge(
                        request.user.caiduser,
                        individual_from,
                        individual_identity,
                        review_queue["result"].pk if review_queue else None,
                    )
                    _finish_identity_merge(individual_from, individual_identity)
            except ValidationError as exc:
                form.add_error(None, " ".join(exc.messages))
                return self._render_preview(request, individual_from, individual_to, form)

            messages.success(request, f"Merged {individual_from.name} into {individual_identity.name}.")
            if request.POST.get("action") == "merge_next" and review_queue:
                next_url = self._next_review_url(request, review_queue, self._return_url(request))
                if next_url:
                    return redirect(next_url)
                messages.success(request, "Identity merged. No further unresolved suggestions in this search.")
            return redirect(self._merge_success_url(request, individual_identity_from_id, individual_identity_to_id))

        # On failure, re-render the form with errors
        return self._render_preview(request, individual_from, individual_to, form)


class MergeIdentitiesNoPreview(LoginRequiredMixin, View):
    def get(self, request, individual_identity_from_id, individual_identity_to_id):
        """Open the merge preview when following a legacy direct-merge link."""
        if not request.user.caiduser.workgroup_admin or request.user.caiduser.workgroup_id is None:
            raise PermissionDenied
        url = reverse("caidapp:merge_identities", args=[individual_identity_from_id, individual_identity_to_id])
        return redirect(url + "?" + urllib.parse.urlencode({"next": MergeIdentitiesWithPreview._return_url(request)}))

    def post(self, request, individual_identity_from_id, individual_identity_to_id):
        """Merge two individual identities after an explicit administrator action."""
        if not request.user.caiduser.workgroup_admin or request.user.caiduser.workgroup_id is None:
            raise PermissionDenied
        try:
            with transaction.atomic():
                _lock_identity_pedigree(request.user.caiduser.workgroup_id)
                individual_from, individual_to = get_individuals(
                    request, individual_identity_from_id, individual_identity_to_id, lock=True
                )
                cleaning.record_merge(request.user.caiduser, individual_from, individual_to)
                merge_identities_helper(request, individual_from, individual_to)
            messages.success(request, f"Merged {individual_from.name} into {individual_to.name}.")
        except ValidationError as exc:
            messages.warning(request, " ".join(exc.messages))
            return self.get(request, individual_identity_from_id, individual_identity_to_id)
        return redirect(
            MergeIdentitiesWithPreview._merge_success_url(
                request, individual_identity_from_id, individual_identity_to_id
            )
        )


@transaction.atomic
def merge_identities_helper(request, individual_from, individual_to):
    """Merge two individual identities."""
    if individual_to is None or individual_from is None:
        messages.warning(request, "Individual identity not found.")
        return

    if individual_from.pk == individual_to.pk:
        raise ValidationError("Choose two different identities to merge.")
    _lock_identity_pedigree(individual_to.owner_workgroup_id)
    if individual_from.owner_workgroup_id != individual_to.owner_workgroup_id:
        raise ValidationError("Both identities must belong to the same workgroup.")
    for identity in (individual_from, individual_to):
        identity.refresh_from_db(from_queryset=IndividualIdentity.objects.select_for_update())
    codes = identity_changes.automatic_codes(individual_from, individual_to)
    suggestion, _ = _prepare_merged_individual_identity_object(individual_from, individual_to)
    for field in IndividualIdentityForm.Meta.fields:
        if field in codes:
            setattr(individual_to, field, codes[field])
        elif field in IndividualIdentity.PARENT_FIELDS:
            setattr(individual_to, f"{field}_id", getattr(suggestion, f"{field}_id"))
        else:
            setattr(individual_to, field, getattr(suggestion, field))
    if request is not None:
        individual_to.updated_by = request.user.caiduser
    _finish_identity_merge(individual_from, individual_to)


@transaction.atomic
def _finish_identity_merge(individual_from, individual_to):
    """Validate the merged pedigree and redirect references before deleting the source."""
    source_id, target_id = individual_from.pk, individual_to.pk
    if IndividualIdentity.ancestry_includes((source_id,), {target_id}) or IndividualIdentity.ancestry_includes(
        (target_id,), {source_id}
    ):
        raise ValidationError("An identity cannot be merged with one of its ancestors.")
    if IndividualIdentity.ancestry_includes((individual_to.mother_id, individual_to.father_id), {source_id}):
        raise ValidationError("The merge would create a cycle in the pedigree.")
    individual_to.clean()
    offspring = IndividualIdentity.objects.exclude(pk__in=(source_id, target_id))
    if offspring.filter(
        Q(mother_id=source_id, father_id=target_id) | Q(mother_id=target_id, father_id=source_id)
    ).exists():
        raise ValidationError("The merge would assign the same identity as both parents of an offspring.")
    individual_to.save()
    offspring.filter(mother_id=source_id).update(mother_id=target_id)
    offspring.filter(father_id=source_id).update(father_id=target_id)
    # Reassign observations and identification suggestions from individual_from to individual_to.
    AnimalObservation.objects.filter(identity=individual_from).update(identity=individual_to)
    models.MediaFileNoteMention.objects.filter(identity=individual_from).update(identity=individual_to)
    models.MediafileIdentificationSuggestion.objects.filter(identity=individual_from).update(identity=individual_to)
    # Remove the redundant identity.
    individual_from.delete()


class UpdateUploadedArchiveBySpreadsheetFile(LoginRequiredMixin, View):
    def __init__(self):
        self.prev_url = None

    def dispatch(self, request, *args, **kwargs):
        """Allow only members who may edit every record type this spreadsheet can change."""
        if request.user.is_authenticated:
            caiduser = request.user.caiduser
            if not all(caiduser.can_edit(area) for area in ("taxon", "identity", "other")):
                raise PermissionDenied("Updating an upload from a spreadsheet requires full edit permissions.")
        return super().dispatch(request, *args, **kwargs)

    @transaction.atomic
    def post(self, request, uploaded_archive_id):
        """Handle the form submission."""
        uploaded_archive = _get_uploadedarchive_for_user_or_404(request, uploaded_archive_id)
        output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir

        form = forms.UploadedArchiveUpdateBySpreadsheetForm(request.POST, request.FILES)
        if form.is_valid():
            # Save the form data to the output directory
            spreadsheet_file = request.FILES["spreadsheet_file"]
            file_path = output_dir / spreadsheet_file.name
            logger.debug(f"{file_path=}")
            # remove file if it already exists
            if file_path.exists():
                file_path.unlink()
            with open(file_path, "wb+") as destination:
                for chunk in spreadsheet_file.chunks():
                    destination.write(chunk)

            logger.debug(f"{file_path.exists()=}")

            if file_path.suffix == ".csv":
                # read csv file with utf-8 encoding
                df = pd.read_csv(file_path, encoding="utf-8-sig")
            elif file_path.suffix == ".xlsx":
                df = pd.read_excel(file_path)
            else:
                file_path.unlink()
                return message_view(
                    request,
                    "Only CSV and XLSX files are supported.",
                    headline="Update metadata",
                    link=request.META.get("HTTP_REFERER", "/"),
                    button_label="Ok",
                )

            # load metadata

            logger.debug(f"{uploaded_archive.csv_file.name=}")
            # metadata = pd.read_csv(Path(settings.MEDIA_ROOT) / uploaded_archive.csv_file.name, index_col=0)

            # metadata = merge_update_spreadsheet_with_metadata_spreadsheet(df, metadata)
            logger.debug("deleting uploaded file")
            Path(file_path).unlink()
            logger.debug(f"{df.columns=}")

            # metadata.to_csv(uploaded_archive.csv_file.name, encoding="utf-8-sig")
            df.rename(
                columns={
                    "original path": "original_path",
                    "taxon": "taxon",
                    "category": "taxon",
                    "unique name": "unique_name",
                    "identity code": "code",
                    "juvenile code": "juv_code",
                    "juv code": "juv_code",
                    "location_name": "locality_name",
                    "locality name": "locality_name",
                    "lat": "latitude",
                    "lon": "longitude",
                    "datetime": "datetime",
                },
                inplace=True,
            )
            # check if the column names are unique

            counter0 = 0
            counter_fields_updated = 0
            counter_file_in_spreadsheet_does_not_exist = 0
            counter_locality = 0
            counter_individuality = 0
            self.prev_url = request.META.get("HTTP_REFERER", "/")
            if "original_path" not in df.columns:
                logger.debug(f"{df.columns=}")
                logger.warning("The 'original_path' column is required in the uploaded spreadsheet.")

                return message_view(
                    request,
                    "The 'original_path' column is required in the uploaded spreadsheet.",
                    headline="Update metadata",
                    link=self.prev_url,
                    button_label="Ok",
                )

            for i, row in tqdm(df.iterrows(), total=len(df), desc="Updating metadata"):
                # turn \ into / in path
                original_path = row["original_path"].replace("\\", "/").strip()

                # get or None
                mf = MediaFile.objects.filter(parent=uploaded_archive, original_filename=original_path).first()
                if mf:
                    try:
                        ao = mf.observations.first()
                        if ao is None:
                            ao = models.Observation()
                            ao.mediafile = mf
                            ao.owner = uploaded_archive.owner
                            ao.owner_workgroup = uploaded_archive.owner.workgroup
                            ao.save()
                            mf.observations.add(ao)
                            mf.save()
                        # logger.debug(f"{mf=}")
                        counter0 += 1
                        # mf.category = row['category']
                        if "predicted_category" in row:
                            if _spreadsheet_cell_requests_clear(row.get("predicted_category")):
                                ao.taxon = None
                            elif _spreadsheet_cell_has_value(row.get("predicted_category")):
                                ao.taxon = models.get_taxon(row["predicted_category"])  # remove this
                            counter_fields_updated += 1

                        code_supplied, code_value = _spreadsheet_optional_text_update(row.get("code"))
                        unique_name_supplied, unique_name_value = _spreadsheet_optional_text_update(
                            row.get("unique_name")
                        )
                        juv_code_supplied, juv_code_value = _spreadsheet_optional_text_update(row.get("juv_code"))
                        identity = None
                        if code_value:
                            identity = models.get_unique_code(code_value, workgroup=uploaded_archive.owner.workgroup)
                        elif unique_name_value:
                            identity = models.get_unique_name(
                                unique_name_value, workgroup=uploaded_archive.owner.workgroup
                            )
                        elif (code_supplied or juv_code_supplied) and ao.identity is not None:
                            identity = ao.identity
                        if identity is not None:
                            identity_updated = False
                            if unique_name_value and identity.name != unique_name_value:
                                identity.name = unique_name_value
                                identity_updated = True
                            if code_supplied and identity.code != code_value:
                                identity.code = code_value
                                identity_updated = True
                            if juv_code_supplied and identity.juv_code != juv_code_value:
                                identity.juv_code = juv_code_value
                                identity_updated = True
                            if identity_updated:
                                identity.save()
                                counter_fields_updated += 1
                            ao.identity = identity
                            counter_fields_updated += 1
                            counter_individuality += 1

                        if "locality_name" in row:
                            if _spreadsheet_cell_requests_clear(row.get("locality_name")):
                                mf.locality = None
                                counter_fields_updated += 1
                                counter_locality += 1
                            elif _spreadsheet_cell_has_value(row.get("locality_name")):
                                locality_obj = models.get_locality(
                                    caiduser=request.user.caiduser, name=row["locality_name"]
                                )
                                if locality_obj:
                                    mf.locality = locality_obj
                                    counter_fields_updated += 1
                                    counter_locality += 1
                        if ("latitude" in row) and ("longitude" in row):
                            latitude = row["latitude"]
                            longitude = row["longitude"]
                            if _spreadsheet_cell_requests_clear(latitude) and _spreadsheet_cell_requests_clear(
                                longitude
                            ):
                                mf.location = None
                                counter_fields_updated += 1
                            elif not pd.isna(latitude) and not pd.isna(longitude):
                                mf.location = f"{round(float(latitude), 3)},{round(float(longitude), 3)}"
                                counter_fields_updated += 1
                        if "datetime" in row:
                            # check if it is in django compatible datetime format
                            row_datetime = row["datetime"]
                            if _spreadsheet_cell_requests_clear(row_datetime):
                                mf.captured_at = None
                                counter_fields_updated += 1
                            elif isinstance(row_datetime, str):
                                # datetime_str = row["datetime"]
                                # mf.captured_at = datetime_str
                                mf.captured_at = row_datetime
                                counter_fields_updated += 1
                            elif isinstance(row_datetime, float) and np.isnan(row_datetime):
                                pass  # do nothing
                            # else if it is pandas datetime
                            elif isinstance(row_datetime, pd.Timestamp):
                                mf.captured_at = row_datetime.to_pydatetime()
                                counter_fields_updated += 1
                            else:
                                logger.debug(f"{row['datetime']=}")
                                logger.debug(f"{type(row['datetime'])=}")
                                logger.warning(f"Could not update datetime for {mf=}")

                        if "identity__coat_type" in row:
                            coat_type = row["coat_type"]
                            if coat_type:
                                counter_fields_updated += 1
                                ao.identity.coat_type = coat_type

                        if "orientation" in row:
                            orientation = row["orientation"]
                            if orientation:
                                # ORIENTATION_CHOICES = (
                                #     ("L", "Left"),
                                #     ("R", "Right"),
                                #     ("F", "Front"),
                                #     ("B", "Back"),
                                #     ("N", "None"),
                                #     ("U", "Unknown"),
                                # )
                                orientation = orientation.upper().strip()
                                orientation = orientation[0]
                                counter_fields_updated += 1
                                ao.orientation = orientation
                        ao.save()
                        mf.save()

                    except Exception as e:
                        logger.debug(f"{mf=}")
                        logger.debug(traceback.format_exc())
                        logger.debug(f"{row=}")
                        if "datetime" in row:
                            logger.debug(f"{row['datetime']=}")
                            logger.debug(f"{type(row['datetime'])=}")
                        logger.error(e)
                else:
                    counter_file_in_spreadsheet_does_not_exist += 1
            msg = (
                "Updated metadata for "
                + str(counter0)
                + " mediafiles. "
                + str(counter_fields_updated)
                + " fields updated "
                + f"(individualities={counter_individuality}, localities={counter_locality}). "
                + str(counter_file_in_spreadsheet_does_not_exist)
                + " files in spreadsheet do not exist. "
                + f"The spreadsheet has {len(df)} rows. "
            )
            if counter0 == 0:
                # show a few examples of original_path from table
                sample_size = min(3, len(df))
                if sample_size > 0:
                    msg += (
                        "Sample of `original_path` in spreadsheet: "
                        + ", ".join(df.sample(sample_size)["original_path"].dropna().astype(str).values)
                        + " ; "
                    )
                # add example of up to 3 original filenames from uploaded archives
                mfs = list(
                    MediaFile.objects.filter(parent=uploaded_archive).values_list("original_filename", flat=True)
                )
                if mfs:
                    msg += "Sample of `original_filename` in uploaded archive: " + ", ".join(
                        random.sample(mfs, min(3, len(mfs)))
                    )

            logger.info(msg)

            return message_view(
                request,
                msg,
                headline="Update metadata",
                link=self.prev_url,
            )
            # return redirect(self.prev_url)
        else:
            return render(
                request,
                "caidapp/update_form.html",
                {
                    "form": form,
                    "headline": "Upload XLSX or CSV with column 'original_path'...",
                    "button": "Save",
                    "errors": form.errors,
                    "text_note": "The 'original_path' is required in the uploaded spreadsheet. "
                    + "The 'predicted_category', 'unique_name', 'code', 'juv_code', 'locality name', "
                    + "'latitude', 'longitude', 'datetime' are optional. "
                    + "Blank cells keep existing values. "
                    + f"Use {forms.SPREADSHEET_CLEAR_TOKEN} to clear supported nullable fields such as "
                    "predicted_category, code, juv_code, locality name, latitude+longitude and datetime.",
                },
            )

    def get(self, request, uploaded_archive_id):
        """Render the form for updating the uploaded archive."""
        uploaded_archive = _get_uploadedarchive_for_user_or_404(request, uploaded_archive_id)
        output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir
        assert output_dir.exists()
        form = forms.UploadedArchiveUpdateBySpreadsheetForm()

        prev_url = request.META.get("HTTP_REFERER", "/")
        return render(
            request,
            "caidapp/update_form.html",
            {
                "form": form,
                "headline": "Upload XLSX or CSV",
                "button": "Save",
                "next": prev_url,
                "text_note": "The 'original_path' is required in the uploaded spreadsheet. "
                + "The 'predicted_category', 'unique_name', 'code', 'juv_code', 'locality name', "
                + "'latitude', 'longitude', 'datetime' are optional. "
                + "Blank cells keep existing values. "
                + f"Use {forms.SPREADSHEET_CLEAR_TOKEN} to clear supported nullable fields such as "
                "predicted_category, code, juv_code, locality name, latitude+longitude and datetime.",
            },
        )


class SplitPart(Func):
    """Custom database function to split a string by a delimiter and return the N-th part."""

    function = "SPLIT_PART"
    arity = 3  # Number of arguments the function takes


class _ScopedPygWalkerView(LoginRequiredMixin, PygWalkerView):
    """Render only the queryset prepared by the subclass for the signed-in member.

    The packaged view also filters by arbitrary lookups taken from the Referer
    query string, so it is not used here.
    """

    def render_queryset(self, request, queryset):
        """Render the explorer for an already access-scoped queryset."""
        data = pd.DataFrame(list(queryset.values(*self.field_list)))
        if data.empty:
            context = {"no_data": f"no {queryset.model.__name__} data found", "title": self.title}
        else:
            context = {"pyg": pyg.to_html(data, appearance=self.theme), "title": self.title}
        return render(request, self.template_name, context)


class MyPygWalkerView(_ScopedPygWalkerView):
    template_name = "caidapp/custom_pygwalker.html"

    # mediafile_ids = request.session.get("mediafile_ids", [])
    # mediafiles = MediaFile.objects.filter(id__in=mediafile_ids)

    title = "Media File Analysis"
    theme = "light"  # 'light', 'dark', 'media'

    field_list = [
        "id",
        "captured_at",
        "locality",
        "observations__identity",
        "observations__taxon",
        "observations__taxon__name",
        "observations__identity__name",
        "locality__name",
        "latitude",
        "longitude",
    ]

    def get(self, request):
        """Process GET request."""
        # Access mediafile_ids from the session
        mediafile_ids = request.session.get("mediafile_ids", [])
        # Filter MediaFile objects based on the retrieved IDs
        queryset = (
            MediaFile.objects.for_user(request.user.caiduser)
            .filter(id__in=mediafile_ids)
            .annotate(
                latitude=Cast(
                    SplitPart(F("locality__location"), Value(","), 1),
                    output_field=django.db.models.FloatField(),
                ),
                longitude=Cast(
                    SplitPart(F("locality__location"), Value(","), 2),
                    output_field=django.db.models.FloatField(),
                ),
            )
        )
        return self.render_queryset(request, queryset)


class PygWalkerLocalitiesView(_ScopedPygWalkerView):
    template_name = "caidapp/custom_pygwalker.html"

    # mediafile_ids = request.session.get("mediafile_ids", [])
    # mediafiles = MediaFile.objects.filter(id__in=mediafile_ids)

    title = "Localities"
    theme = "light"  # 'light', 'dark', 'media'

    # field_list = ["name", "some_field", "some_other__related_field", "id", "created_at", "updated_at"]
    field_list = ["name", "latitude", "longitude", "mediafile_count"]

    def get(self, request):
        """Process GET request."""
        # Access mediafile_ids from the session
        # mediafile_ids = request.session.get("mediafile_ids", [])
        # Filter MediaFile objects based on the retrieved IDs
        params = user_has_access_filter_params(request.user.caiduser, "owner")
        # logger.debug(f"{params=}")
        # localities = (
        #     Locality.objects.filter(**params)
        queryset = Locality.objects.filter(
            **params
            # owner__workgroup=request.user.caiduser.workgroup
        ).annotate(
            latitude=Cast(SplitPart(F("location"), Value(","), 1), output_field=django.db.models.FloatField()),
            longitude=Cast(SplitPart(F("location"), Value(","), 2), output_field=django.db.models.FloatField()),
            # there is locality
            mediafile_count=Count("mediafiles"),
        )
        return self.render_queryset(request, queryset)


@login_required
def select_second_id_for_identification_merge(request, individual_identity1_id: int):
    """Choose the identity that will survive the merge."""
    identities = _identity_workspace_queryset(request.user.caiduser)
    individual_identity1 = get_object_or_404(
        identities,
        pk=individual_identity1_id,
    )

    identities = identities.exclude(pk=individual_identity1_id).order_by("name", "code", "pk")
    return_url = MergeIdentitiesWithPreview._return_url(request)
    if request.method == "POST":
        form = forms.IndividualIdentitySelectSecondForMergeForm(request.POST, identities=identities)
        logger.debug("we are in POST")
        if form.is_valid():
            logger.debug("form is valid")
            identity = form.cleaned_data["identity"]
            url = reverse("caidapp:merge_identities", args=[individual_identity1_id, identity.pk])
            return redirect(url + "?" + urllib.parse.urlencode({"next": return_url}))
    else:
        candidate = best_identity_merge_candidate(individual_identity1, identities)
        form = forms.IndividualIdentitySelectSecondForMergeForm(
            identities=identities,
            initial={"identity": candidate},
        )
    return render(
        request,
        "caidapp/merge_identity_select.html",
        {
            "form": form,
            "individual_from": individual_identity1,
            "source_mediafiles_count": individual_identity1.count_of_mediafiles(),
            "mediafile": individual_identity1.cover_mediafile(),
            "return_url": return_url,
            "can_merge": request.user.caiduser.can_edit("identity"),
        },
    )


@login_required
@require_POST
def refresh_identities_suggestions_view(request):
    """Refresh identity suggestions view."""
    if not request.user.caiduser.can_edit("identity") or not request.user.caiduser.workgroup_id:
        raise PermissionDenied
    state = get_merge_identity_suggestions_state(request)
    if state["status"] in {"pending", "progress"}:
        messages.info(request, "Merge suggestion generation is already running.")
    else:
        request.session.pop("merge_suggestions_paused", None)
        refresh_identities_suggestions(request)
        messages.info(request, "Merge suggestion generation has started.")
    return redirect("caidapp:suggest_merge_identities")


def refresh_identities_suggestions(request, limit: int = 100, redirect: bool = True):
    """Refresh identity suggestions."""
    if not _celery_worker_available():
        result_id = compute_identity_suggestions(request.user.caiduser.workgroup.id, limit)
        request.session.pop("refresh_job_id", None)
        request.session["refresh_job_started_at"] = timezone.now().isoformat()
        request.session["refresh_result_id"] = result_id
        logger.debug(
            "No Celery worker available for merge suggestions. Computed synchronously for workgroup %s.",
            request.user.caiduser.workgroup_id,
        )
        return result_id

    job = tasks.refresh_identities_suggestions_task.delay(request.user.caiduser.workgroup.id, limit)
    logger.debug(
        f"{job.id=}, {request.user.id=}, {request.user=}, {request.user.caiduser=}, {request.user.caiduser.workgroup=}"
    )
    request.session["refresh_job_id"] = job.id
    request.session["refresh_job_started_at"] = timezone.now().isoformat()
    request.session.pop("refresh_result_id", None)
    return None


def get_identity_suggestions(request):
    """Get identity suggestions status and data."""
    job_id = request.session.get("refresh_job_id")
    sync_result_id = request.session.get("refresh_result_id")

    sugg_obj = (
        models.MergeIdentitySuggestionResult.objects.filter(workgroup=request.user.caiduser.workgroup)
        .order_by("id")
        .last()
    )
    suggestions = sugg_obj.suggestions if sugg_obj else None
    created_at = sugg_obj.created_at if sugg_obj else None

    if sync_result_id and not job_id:
        status = "SUCCESS"
        job_started_at = request.session.get("refresh_job_started_at")
        try:
            sugg_obj2 = models.MergeIdentitySuggestionResult.objects.get(id=sync_result_id)
            if sugg_obj2.workgroup == request.user.caiduser.workgroup:
                suggestions = sugg_obj2.suggestions
                created_at = sugg_obj2.created_at
        except Exception as e:
            logger.warning("Could not fetch sync job result: " + str(e))
            messages.warning(request, "Could not fetch sync job result: " + str(e))
    elif not job_id:
        status = "no-job"
        job_started_at = None

        # return {"status": "no-job", "suggestions": suggestions, "created_at"}
    else:

        job_started_at = request.session.get("refresh_job_started_at")

        result = AsyncResult(job_id)
        status = result.status
        if result.successful():
            result_id = result.result  # ID uloženého výsledku
            try:
                sugg_obj2 = models.MergeIdentitySuggestionResult.objects.get(id=result_id)
                if sugg_obj2.workgroup == request.user.caiduser.workgroup:
                    suggestions = sugg_obj2.suggestions
                    created_at = sugg_obj2.created_at
                    status = result.status
                else:
                    logger.warning("Job result workgroup does not match user workgroup.")
                    messages.warning(request, "Job result workgroup does not match user workgroup.")
            except Exception as e:
                logger.warning("Could not fetch job result: " + str(e))
                messages.warning(request, "Could not fetch job result: " + str(e))

        # return {"status": "done", "suggestions": suggestions, 'started_at': job_started_at}
    # return {"status": result.status, 'started_at': job_started_at}
    return dict(
        status=status,
        suggestions=suggestions,
        started_at=job_started_at,
        created_at=created_at,
    )


def _clear_merge_identity_suggestions_job(request):
    request.session.pop("refresh_job_id", None)
    request.session.pop("refresh_job_started_at", None)
    request.session.modified = True


def get_merge_identity_suggestions_state(request):
    """Return current merge suggestion generation state and latest data."""
    job_id = request.session.get("refresh_job_id")
    result_id = request.session.get("refresh_result_id")
    latest = (
        models.MergeIdentitySuggestionResult.objects.filter(
            workgroup=request.user.caiduser.workgroup,
            **({"id": result_id} if result_id else {}),
        )
        .order_by("id")
        .last()
    )
    suggestions = latest.suggestions if latest else None
    created_at = latest.created_at if latest else None
    started_at = request.session.get("refresh_job_started_at")
    progress = {"current": 0, "total": 0, "suggestions_count": 0, "message": ""}

    if not job_id:
        return {
            "status": "success" if suggestions is not None else "idle",
            "suggestions": suggestions,
            "created_at": created_at,
            "started_at": started_at,
            "progress": progress,
        }

    result = AsyncResult(job_id)
    job_age = None
    if started_at:
        try:
            job_age = timezone.now() - datetime.datetime.fromisoformat(started_at)
        except ValueError:
            logger.warning("Invalid merge suggestion job timestamp: %s", started_at)
    missing_worker_is_stale = not _celery_worker_available() and (
        job_age is None or job_age > datetime.timedelta(seconds=30)
    )
    pending_job_is_stale = (
        result.state == "PENDING" and job_age is not None and job_age > datetime.timedelta(minutes=15)
    )
    if result.state in {"PENDING", "STARTED", "PROGRESS"} and (missing_worker_is_stale or pending_job_is_stale):
        _clear_merge_identity_suggestions_job(request)
        messages.warning(request, "The previous merge suggestion job is no longer running. You can start it again.")
        return {
            "status": "success" if suggestions is not None else "idle",
            "suggestions": suggestions,
            "created_at": created_at,
            "started_at": None,
            "progress": progress,
        }

    if result.state == "SUCCESS":
        payload = result.result or {}
        result_id = payload.get("result_id") if isinstance(payload, dict) else payload
        completed = models.MergeIdentitySuggestionResult.objects.filter(
            id=result_id,
            workgroup=request.user.caiduser.workgroup,
        ).first()
        _clear_merge_identity_suggestions_job(request)
        if completed is None:
            messages.error(request, "The merge suggestion result could not be found.")
            return {
                "status": "error",
                "suggestions": suggestions,
                "created_at": created_at,
                "started_at": started_at,
                "progress": progress,
            }
        request.session["refresh_result_id"] = completed.id
        return {
            "status": "success",
            "suggestions": completed.suggestions,
            "created_at": completed.created_at,
            "started_at": started_at,
            "progress": progress,
        }

    if result.state in {"FAILURE", "REVOKED"}:
        status = "error" if result.state == "FAILURE" else "cancelled"
        _clear_merge_identity_suggestions_job(request)
        request.session["merge_suggestions_paused"] = True
        return {
            "status": status,
            "suggestions": suggestions,
            "created_at": created_at,
            "started_at": started_at,
            "progress": progress,
        }

    meta = result.info if isinstance(result.info, dict) else {}
    progress.update(
        current=meta.get("current", 0),
        total=meta.get("total", 0),
        suggestions_count=meta.get("suggestions_count", 0),
        message=meta.get("message", "Preparing merge suggestions..."),
    )
    return {
        "status": "progress" if result.state == "PROGRESS" else "pending",
        "suggestions": suggestions,
        "created_at": created_at,
        "started_at": started_at,
        "progress": progress,
    }


@login_required
def merge_identity_suggestions_status(request):
    """Return merge-suggestion job status, progress, and a success redirect URL."""
    state = get_merge_identity_suggestions_state(request)
    return JsonResponse(
        {
            "status": state["status"],
            "progress": state["progress"],
            "redirect_url": reverse("caidapp:suggest_merge_identities") if state["status"] == "success" else "",
        }
    )


@login_required
def start_merge_identity_suggestions(request):
    """Start merge-suggestion generation on POST unless a job is already running."""
    if not request.user.caiduser.can_edit("identity") or not request.user.caiduser.workgroup_id:
        raise PermissionDenied
    if request.method != "POST":
        messages.error(request, "Invalid request method.")
        return redirect("caidapp:suggest_merge_identities")

    state = get_merge_identity_suggestions_state(request)
    if state["status"] in {"pending", "progress"}:
        messages.info(request, "Merge suggestion generation is already running.")
    else:
        request.session.pop("merge_suggestions_paused", None)
        refresh_identities_suggestions(request)
        messages.info(request, "Merge suggestion generation has started.")
    return redirect("caidapp:suggest_merge_identities")


@login_required
def cancel_merge_identity_suggestions(request):
    """Revoke the session's merge-suggestion job on POST and clear its session state."""
    if not request.user.caiduser.can_edit("identity") or not request.user.caiduser.workgroup_id:
        raise PermissionDenied
    if request.method != "POST":
        messages.error(request, "Invalid request method.")
        return redirect("caidapp:suggest_merge_identities")

    job_id = request.session.get("refresh_job_id")
    if job_id:
        current_app.control.revoke(job_id, terminate=True)
        _clear_merge_identity_suggestions_job(request)
        request.session["merge_suggestions_paused"] = True
        messages.info(request, "Merge suggestion generation cancel requested.")
    else:
        messages.info(request, "No merge suggestion generation is running.")
    return redirect("caidapp:suggest_merge_identities")


@login_required
@require_POST
@transaction.atomic
def exclude_merge_identity_suggestion(request):
    """Persistently suppress one identity pair from merge suggestions."""
    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        raise PermissionDenied
    return_url = request.POST.get("next") or reverse("caidapp:suggest_merge_identities")
    if not url_has_allowed_host_and_scheme(
        return_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
    ):
        return_url = reverse("caidapp:suggest_merge_identities")
    value = request.POST.get("excluded_suggestion", "")
    try:
        identity_id1, identity_id2 = (int(item) for item in value.split("|", 1))
    except (TypeError, ValueError):
        messages.error(request, "Invalid merge suggestion.")
        return redirect(return_url)

    identities = {
        identity.id: identity
        for identity in IndividualIdentity.objects.select_for_update()
        .order_by("pk")
        .filter(
            id__in=[identity_id1, identity_id2],
            owner_workgroup=workgroup,
        )
    }
    if len(identities) != 2 or identity_id1 == identity_id2:
        messages.error(request, "The identities could not be excluded.")
        return redirect(return_url)

    left, right = identities[identity_id1], identities[identity_id2]
    queue = MergeIdentitiesWithPreview._review_queue(request, left, right)
    cleaning.exclude_pair(request.user.caiduser, left, right, queue["result"].pk if queue else None)
    messages.success(
        request,
        f"'{identities[identity_id1].name}' and '{identities[identity_id2].name}' "
        "will no longer be suggested together.",
    )
    return redirect(return_url)


@login_required
def suggest_merge_identities_view(request, limit: int = 100):
    """Suggest merge identities."""
    member = request.user.caiduser
    can_manage = member.can_edit("identity") and member.workgroup_id is not None
    context = {
        "can_manage": can_manage,
        "can_direct_merge": can_manage and member.workgroup_admin,
        "start_url": reverse("caidapp:start_merge_identity_suggestions"),
    }
    if not member.workgroup_id:
        return render(request, "caidapp/suggest_merge_identities.html", context)
    response = get_merge_identity_suggestions_state(request)
    if (
        can_manage
        and response["status"] == "idle"
        and response["suggestions"] is None
        and not request.session.get("merge_suggestions_paused")
    ):
        refresh_identities_suggestions(request)
        response = get_merge_identity_suggestions_state(request)

    if response["status"] in {"pending", "progress"}:
        return render(
            request,
            "caidapp/suggest_merge_identities.html",
            {
                **context,
                "suggestions": [],
                "job_running": True,
                "job_progress": response["progress"],
                "status_url": reverse("caidapp:merge_identity_suggestions_status"),
                "cancel_url": reverse("caidapp:cancel_merge_identity_suggestions"),
            },
        )

    context["generated_at"] = response.get("created_at")
    if response["suggestions"] is None:
        return render(request, "caidapp/suggest_merge_identities.html", context)
    suggestions_ids = response["suggestions"]
    try:
        # assert "merge_identity_suggestions_ids" in request.session

        # suggestions_ids = request.session["merge_identity_suggestions_ids"]
        if suggestions_ids:

            logger.debug(f"{len(suggestions_ids)=}")

            all_identity_ids = {
                identity_id
                for identity_a_id, identity_b_id, _distance in suggestions_ids
                for identity_id in (identity_a_id, identity_b_id)
            }
            valid_identity_ids = set(
                IndividualIdentity.objects.filter(
                    id__in=all_identity_ids,
                    owner_workgroup=request.user.caiduser.workgroup,
                ).values_list("id", flat=True)
            )
            excluded_pairs = {
                tuple(sorted((identity_a_id, identity_b_id)))
                for identity_a_id, identity_b_id in models.MergeIdentitySuggestionExclusion.objects.filter(
                    workgroup=request.user.caiduser.workgroup
                ).values_list("identity_a_id", "identity_b_id")
            }
            valid_suggestions_ids = [
                suggestion
                for suggestion in suggestions_ids
                if suggestion[0] in valid_identity_ids
                and suggestion[1] in valid_identity_ids
                and tuple(sorted((suggestion[0], suggestion[1]))) not in excluded_pairs
            ]
            paginator = Paginator(valid_suggestions_ids, limit)
            page_obj = paginator.get_page(request.GET.get("page"))
            identity_ids = {
                identity_id
                for identity_a_id, identity_b_id, _distance in page_obj.object_list
                for identity_id in (identity_a_id, identity_b_id)
            }
            identities_by_id = {
                identity.id: identity
                for identity in _annotate_identities_with_mediafile_count(
                    IndividualIdentity.objects.filter(
                        id__in=identity_ids,
                        owner_workgroup=request.user.caiduser.workgroup,
                    )
                )
            }
            cover_mediafile_ids = {}
            for identity_id, mediafile_id in (
                AnimalObservation.objects.filter(identity_id__in=identity_ids)
                .order_by("identity_id", "-identity_is_representative", "-mediafile__captured_at", "-mediafile_id")
                .values_list("identity_id", "mediafile_id")
            ):
                cover_mediafile_ids.setdefault(identity_id, mediafile_id)
            for identity in identities_by_id.values():
                identity.merge_preview_mediafile_id = cover_mediafile_ids.get(identity.id)
            previews = MediaFile.objects.in_bulk(list(cover_mediafile_ids.values()))
            for identity in identities_by_id.values():
                mediafile = previews.get(identity.merge_preview_mediafile_id)
                identity.merge_preview_image = mediafile.card_image if mediafile else None
            suggestions = []
            for identity_a_id, identity_b_id, distance in page_obj.object_list:
                try:
                    identity_a = identities_by_id[identity_a_id]
                    identity_b = identities_by_id[identity_b_id]
                except KeyError:
                    continue  # přeskočí, pokud některý objekt neexistuje
                suggestions.append((identity_a, identity_b, distance))
            # suggestions = [
            #     (
            #         IndividualIdentity.objects.get(id=identity_a_id),
            #         IndividualIdentity.objects.get(id=identity_b_id),
            #         distance
            #       )
            #     for identity_a_id, identity_b_id, distance in suggestions_ids
            # ]

            # if limit and limit > 0:
            #     suggestions = suggestions[:limit]
        else:
            suggestions = None
            page_obj = None

        return render(
            request,
            "caidapp/suggest_merge_identities.html",
            {
                **context,
                "suggestions": suggestions,
                "page_obj": page_obj,
                "job_running": False,
            },
        )
    except Exception as e:

        logger.warning(e)
        logger.debug(traceback.format_exc())
        return message_view(
            request,
            "An error occurred while fetching suggestions. They might be being refreshed. Please try again later.",
        )
        # # TODO show time of last update and maybe init
        # refresh_identities_suggestions(request)
        #
        # suggestions_ids = request.session["merge_identity_suggestions_ids"]
        # suggestions = [
        #     (
        #         IndividualIdentity.objects.get(id=identity_a_id),
        #         IndividualIdentity.objects.get(id=identity_b_id),
        #         distance
        #     )
        #     for identity_a_id, identity_b_id, distance in suggestions_ids
        # ]
        #
        # if limit and limit > 0:
        #     suggestions = suggestions[:limit]
        #
        #
        # return render(request, "caidapp/suggest_merge_identities.html",
        #               {"suggestions": suggestions})


@login_required
def run_identification_outlier_detection_view(request):
    """Start background detection of suspicious identity assignments for the current workgroup."""
    if not request.user.is_staff:
        raise PermissionDenied

    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        return message_view(request, "No workgroup assigned.")

    result, metadata_file = tasks.run_identification_outlier_detection_for_workgroup(workgroup)
    if result.status == "error":
        messages.error(request, result.message)
    else:
        messages.info(request, "Identification outlier detection has started.")
    return redirect("caidapp:identification_outlier_suggestions_result", result_id=result.id)


@login_required
def identification_outlier_suggestions_view(request, result_id: int = None):
    """Display latest suspicious identity assignments for the current workgroup."""
    if not request.user.is_staff:
        raise PermissionDenied

    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        return message_view(request, "No workgroup assigned.")

    queryset = models.IdentificationOutlierSuggestionResult.objects.filter(workgroup=workgroup).order_by("-id")
    if result_id is not None:
        result = get_object_or_404(queryset, id=result_id)
    else:
        result = queryset.first()

    if result is None:
        return render(
            request,
            "caidapp/identification_outlier_suggestions.html",
            {"can_start": request.user.caiduser.can_edit("other")},
        )

    def _mediafile_card_data(mediafile: MediaFile | None, observation=None) -> dict | None:
        if mediafile is None:
            return None
        raw_name = str(mediafile.original_filename or mediafile.mediafile or mediafile.id)
        short_name = Path(raw_name).name if raw_name else str(mediafile.id)
        tooltip_parts = []
        if mediafile.taxons_display:
            tooltip_parts.append(f"Taxon: {mediafile.taxons_display}")
        if mediafile.note:
            tooltip_parts.append(f"Comments: {mediafile.note}")
        return {
            "object": mediafile,
            "display_name": short_name,
            "full_name": raw_name,
            "tooltip_text": "\n".join(tooltip_parts),
            "bbox": _identification_bbox(observation, mediafile) if observation else None,
        }

    items = result.suggestions or []
    candidates = [candidate for item in items for candidate in item.get("suggestions", [])]
    media_ids = {item.get("suspicious_mediafile_id") for item in items}
    media_ids.update(candidate.get("mediafile_id") for candidate in candidates)
    mediafiles = (
        MediaFile.objects.filter(parent__owner__workgroup=workgroup)
        .select_related("locality", "sequence")
        .prefetch_related("observations__taxon")
        .in_bulk(media_ids - {None})
    )
    group_identities = IndividualIdentity.objects.filter(owner_workgroup=workgroup)
    identity_ids = {item.get("current_identity_id") for item in items}
    identity_ids.update(candidate.get("identity_id") for candidate in candidates)
    identities = group_identities.in_bulk(identity_ids - {None})
    observations = {
        row.pk: row
        for media in mediafiles.values()
        for row in media.observations.all()
        if not row.is_no_detection_placeholder
    }
    reviewed = cleaning.reviewed_versions(workgroup.pk, observations.values())
    suggestion_cards = []
    for raw_item in items:
        suspicious_mediafile = mediafiles.get(raw_item.get("suspicious_mediafile_id"))
        current_identity = identities.get(raw_item.get("current_identity_id"))
        observation = observations.get(raw_item.get("observation_id"))
        if observation and observation.mediafile_id != raw_item.get("suspicious_mediafile_id"):
            observation = None
        if suspicious_mediafile and not raw_item.get("observation_id"):
            siblings = list(suspicious_mediafile.observations.all())
            if len(siblings) == 1 and not siblings[0].is_no_detection_placeholder:
                observation = siblings[0]
        is_current = current_identity is not None and outlier_is_current(raw_item, observation)
        if is_current and (observation.uuid, input_version(observation, suspicious_mediafile)) in reviewed:
            continue
        candidate_cards = []
        for raw_candidate in raw_item.get("suggestions", []):
            candidate_mediafile = mediafiles.get(raw_candidate.get("mediafile_id"))
            reference = observations.get(raw_candidate.get("observation_id"))
            if reference and (
                reference.mediafile_id != raw_candidate.get("mediafile_id")
                or reference.identity_id != raw_candidate.get("identity_id")
            ):
                reference = None
            candidate_cards.append(
                {
                    "identity": identities.get(raw_candidate.get("identity_id")),
                    "mediafile": _mediafile_card_data(candidate_mediafile, reference),
                    "observation": reference,
                    "score": raw_candidate.get("score"),
                    "reason": raw_candidate.get("reason", ""),
                }
            )

        suggestion_cards.append(
            {
                "suspicious_mediafile": _mediafile_card_data(suspicious_mediafile, observation),
                "observation": observation,
                "is_current": is_current,
                "posted_observation_id": raw_item.get("observation_id"),
                "can_accept": is_current and result.status == "done" and request.user.caiduser.can_edit("identity"),
                "current_identity": current_identity,
                "reason": raw_item.get("reason", ""),
                "candidates": candidate_cards,
            }
        )

    csv_name = f"identification_outliers_{result.pk}"
    csv_url = workgroup.file_url(f"{csv_name}.csv") if workgroup.file_path(f"{csv_name}.csv").is_file() else ""
    extended_csv_path = workgroup.file_path(f"{csv_name}_extended.csv")
    extended_csv_url = workgroup.file_url(f"{csv_name}_extended.csv") if extended_csv_path.is_file() else ""
    logger.debug(f"{csv_url=}")

    similarity_plot_html = None
    tsne_plot_html = None
    umap_plot_html = None

    if extended_csv_path.exists():
        metadata = pd.read_csv(extended_csv_path)
        metadata["class_label"] = metadata.get("label", metadata.get("class_id", "")).fillna("").astype(str)
        hover_fields = [
            col
            for col in [
                "mediafile_id",
                "class_id",
                "class_label",
                "best_other_label",
                "own_similarity",
                "best_other_similarity",
                "delta",
            ]
            if col in metadata.columns
        ]

        if {"own_similarity", "best_other_similarity", "is_suspect"}.issubset(metadata.columns):
            suspect_labels = (
                metadata["is_suspect"]
                .fillna(False)
                .astype(bool)
                .map(lambda value: "Suspect" if bool(value) else "Not suspect")
            )
            similarity_fig = px.scatter(
                metadata,
                x="own_similarity",
                y="best_other_similarity",
                color=suspect_labels,
                color_discrete_map={"Suspect": "#d62728", "Not suspect": "#1f77b4"},
                hover_name="class_label" if "class_label" in metadata.columns else None,
                hover_data=hover_fields,
                opacity=0.75,
                title="Likely Mislabeled Candidates",
                labels={
                    "own_similarity": "Similarity to Own Center",
                    "best_other_similarity": "Similarity to Best Other Center",
                    "color": "",
                },
                render_mode="webgl",
            )
            similarity_fig.add_shape(
                type="line",
                x0=-1,
                y0=-1,
                x1=1,
                y1=1,
                line={"dash": "dash", "color": "gray", "width": 1},
            )
            similarity_fig.update_layout(template="plotly_white", legend_title_text="")
            similarity_plot_html = similarity_fig.to_html(full_html=False, include_plotlyjs="cdn")

        if {"tsne_x", "tsne_y"}.issubset(metadata.columns):
            tsne_fig = px.scatter(
                metadata,
                x="tsne_x",
                y="tsne_y",
                color="class_label",
                hover_name="class_label",
                hover_data=hover_fields,
                opacity=0.7,
                title="t-SNE Embedding",
                render_mode="webgl",
            )
            tsne_fig.update_traces(marker={"size": 7})
            tsne_fig.update_layout(template="plotly_white", showlegend=False)
            tsne_plot_html = tsne_fig.to_html(
                full_html=False, include_plotlyjs=False if similarity_plot_html else "cdn"
            )

        if {"umap_x", "umap_y"}.issubset(metadata.columns):
            umap_fig = px.scatter(
                metadata,
                x="umap_x",
                y="umap_y",
                color="class_label",
                hover_name="class_label",
                hover_data=hover_fields,
                opacity=0.7,
                title="UMAP Embedding",
                render_mode="webgl",
            )
            umap_fig.update_traces(marker={"size": 7})
            umap_fig.update_layout(template="plotly_white", showlegend=False)
            umap_plot_html = umap_fig.to_html(
                full_html=False, include_plotlyjs=False if similarity_plot_html or tsne_plot_html else "cdn"
            )

    return render(
        request,
        "caidapp/identification_outlier_suggestions.html",
        {
            "result": result,
            "can_start": request.user.caiduser.can_edit("other"),
            "suggestion_cards": suggestion_cards,
            "current_count": sum(card["is_current"] for card in suggestion_cards),
            "correction_choices": (
                group_identities.order_by("name", "pk").only("name", "code")
                if request.user.caiduser.can_edit("identity") and result.status == "done"
                else []
            ),
            "csv_url": csv_url,
            "extended_csv_url": extended_csv_url,
            "similarity_plot_html": similarity_plot_html,
            "tsne_plot_html": tsne_plot_html,
            "umap_plot_html": umap_plot_html,
        },
    )


@login_required
@require_POST
@transaction.atomic
def accept_identification_outlier_suggestion_view(request):
    """Accept a saved suggestion for one unchanged observation."""
    if not request.user.is_staff:
        raise PermissionDenied

    workgroup_id = request.user.caiduser.workgroup_id
    if not workgroup_id or not request.user.caiduser.can_edit("identity"):
        raise PermissionDenied
    _lock_identity_pedigree(workgroup_id)
    result = get_object_or_404(
        models.IdentificationOutlierSuggestionResult.objects.select_for_update(),
        workgroup_id=workgroup_id,
        status="done",
        pk=_parse_int_query_param_or_404(request.POST.get("result_id"), "result"),
    )
    next_url = _review_return_url(request, request.POST.get("next")) or reverse(
        "caidapp:identification_outlier_suggestions_result", args=[result.pk]
    )
    observation_id = _parse_int_query_param_or_404(request.POST.get("observation_id"), "observation")
    mediafile_id = _parse_int_query_param_or_404(request.POST.get("suspicious_mediafile_id"), "media file")
    suggested_identity_id = _parse_int_query_param_or_404(request.POST.get("suggested_identity_id"), "identity")
    action = request.POST.get("action", "accept")
    if action not in {"accept", "keep", "correct"}:
        raise Http404
    matching = [
        (index, item)
        for index, item in enumerate(result.suggestions or [])
        if (
            (observation_id and item.get("observation_id") == observation_id)
            or (
                not observation_id
                and not item.get("observation_id")
                and item.get("suspicious_mediafile_id") == mediafile_id
            )
        )
        and (
            action != "accept"
            or any(candidate.get("identity_id") == suggested_identity_id for candidate in item.get("suggestions", []))
        )
    ]
    if len(matching) != 1:
        messages.warning(request, "This outlier suggestion is no longer available.")
        return redirect(next_url)
    index, suggestion = matching[0]
    suspicious_mediafile = get_object_or_404(
        MediaFile.objects.select_for_update(of=("self",)),
        pk=suggestion.get("suspicious_mediafile_id"),
        parent__owner__workgroup_id=workgroup_id,
    )
    observations = suspicious_mediafile.observations.select_for_update().order_by("pk")
    if observation_id:
        observations = observations.filter(pk=observation_id)
    matches = list(observations[:2])
    if len(matches) != 1:
        messages.warning(request, "This suggestion no longer identifies a single observation.")
        return redirect(next_url)
    observation = matches[0]
    if (
        not outlier_is_current(suggestion, observation)
        or not IndividualIdentity.objects.filter(owner_workgroup_id=workgroup_id, pk=observation.identity_id).exists()
    ):
        messages.warning(request, "This observation changed. Run outlier detection again to get an updated suggestion.")
        return redirect(next_url)
    replacement = None
    if action != "keep":
        if not suggested_identity_id or suggested_identity_id == observation.identity_id:
            messages.warning(request, "Select a different existing identity.")
            return redirect(next_url)
        replacement = get_object_or_404(IndividualIdentity, pk=suggested_identity_id, owner_workgroup_id=workgroup_id)
    if not cleaning.decide_outlier(
        request.user.caiduser, result, index, observation, suspicious_mediafile, replacement
    ):
        messages.warning(request, "This assignment has already been reviewed.")
    elif replacement:
        messages.success(request, f"Observation #{observation.pk} was reassigned to {replacement}.")
    else:
        messages.success(request, "Kept this identity. Unchanged assignments will stay out of future reviews.")
    return redirect(next_url)


@login_required
@require_POST
def run_similar_identity_pairs_view(request):
    """Start a manual search for similar media across different identities."""
    if not request.user.is_staff:
        raise PermissionDenied
    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        return message_view(request, "No workgroup assigned.")

    result = tasks.run_similar_identity_pairs_for_workgroup(workgroup, pixel_only=request.POST.get("method") == "pixel")
    if result.status == "error":
        messages.error(request, result.message)
    else:
        messages.info(request, "Similar identity pair search has started.")
    return redirect("caidapp:similar_identity_pairs_result", result_id=result.id)


@login_required
def similar_identity_pairs_view(request, result_id: int = None):
    """Show one workgroup's latest or selected similarity search result."""
    if not request.user.is_staff:
        raise PermissionDenied
    workgroup = request.user.caiduser.workgroup
    if workgroup is None:
        return message_view(request, "No workgroup assigned.")
    queryset = models.IdentificationSimilarPairResult.objects.filter(workgroup=workgroup)
    result = get_object_or_404(queryset, pk=result_id) if result_id is not None else queryset.first()
    if result is None:
        return render(
            request,
            "caidapp/similar_identity_pairs.html",
            {"result": None, "can_start": request.user.caiduser.can_edit("other")},
        )

    show_resolved = request.GET.get("show_resolved") == "1"
    raw_pairs = result.ordered_pairs()
    excluded_pairs = models.MergeIdentitySuggestionExclusion.excluded_pair_ids(workgroup)
    layout = "rows" if request.GET.get("layout") == "rows" else "cards"
    reversed_indices = _parse_reversed_pair_indices(request.GET.get("reversed", ""))
    reversed_indices = {index for index in reversed_indices if index < len(raw_pairs)}

    def layout_url(value):
        params = request.GET.copy()
        params["layout"] = value
        return "?" + params.urlencode()

    mediafile_ids = {
        pair.get(f"mediafile_{side}_id")
        for pair in raw_pairs
        for side in ("a", "b")
        if pair.get(f"mediafile_{side}_id")
    }
    identity_ids = {
        pair.get(f"class_id_{side}") for pair in raw_pairs for side in ("a", "b") if pair.get(f"class_id_{side}")
    }
    mediafiles = (
        MediaFile.objects.filter(
            id__in=mediafile_ids,
            parent__owner__workgroup=workgroup,
        )
        .select_related("locality", "sequence")
        .in_bulk()
    )
    identities = (
        IndividualIdentity.objects.filter(
            id__in=identity_ids,
            owner_workgroup=workgroup,
        )
        .annotate(
            mediafile_count=Count(
                "animalobservation__mediafile",
                filter=Q(animalobservation__is_no_detection_placeholder=False),
                distinct=True,
            )
        )
        .in_bulk()
    )

    bboxes = mediafile_bbox_unions(mediafiles.keys(), by_identity=True)

    def make_cards(pairs, offset=0):
        cards = []
        resolved_count = 0
        for index, pair in enumerate(pairs, start=offset):
            identity_a = identities.get(pair.get("class_id_a"))
            identity_b = identities.get(pair.get("class_id_b"))
            if identity_a and identity_b and tuple(sorted((identity_a.pk, identity_b.pk))) in excluded_pairs:
                continue
            is_resolved = not identity_a or not identity_b or identity_a.pk == identity_b.pk
            if is_resolved:
                resolved_count += 1
                if not show_resolved:
                    continue
            sides = []
            for side in ("a", "b"):
                path = pair.get(f"path_{side}") or ""
                identity_id = pair.get(f"class_id_{side}")
                sides.append(
                    {
                        "mediafile": mediafiles.get(pair.get(f"mediafile_{side}_id")),
                        "identity": identities.get(identity_id),
                        "label": pair.get(f"label_{side}") or "Unknown identity",
                        "filename": Path(path).name,
                        "bbox": bboxes.get((pair.get(f"mediafile_{side}_id"), identity_id)),
                    }
                )
            cards.append(
                {
                    "a": sides[0],
                    "b": sides[1],
                    "similarity": pair.get("similarity"),
                    "is_resolved": is_resolved,
                    "review_index": index,
                    "is_reversed": index in reversed_indices,
                }
            )
            card = cards[-1]
            if not is_resolved:
                for direction, source, target in (("forward", sides[0], sides[1]), ("reverse", sides[1], sides[0])):
                    params = {
                        "from_mediafile_id": source["mediafile"].pk if source["mediafile"] else "",
                        "to_mediafile_id": target["mediafile"].pk if target["mediafile"] else "",
                        "next": request.get_full_path(),
                        "review_result": result.pk,
                        "review_index": index,
                    }
                    card[f"{direction}_preview_url"] = (
                        reverse("caidapp:merge_identities", args=[source["identity"].pk, target["identity"].pk])
                        + "?"
                        + urllib.parse.urlencode(params)
                    )
                card["preview_url"] = (
                    card["reverse_preview_url"] if card["is_reversed"] else card["forward_preview_url"]
                )
                card["merge_source"] = sides[1] if card["is_reversed"] else sides[0]
                card["merge_target"] = sides[0] if card["is_reversed"] else sides[1]
        return cards, resolved_count

    mega_cards, mega_resolved_count = make_cards(result.mega_pairs or [])
    local_cards, local_resolved_count = make_cards(result.local_pairs or [], offset=len(result.mega_pairs or []))
    name_cards, name_resolved_count = make_cards(
        result.name_pairs or [], offset=len(result.mega_pairs or []) + len(result.local_pairs or [])
    )
    pixel_cards, pixel_resolved_count = make_cards(
        result.pixel_pairs or [],
        offset=len(result.mega_pairs or []) + len(result.local_pairs or []) + len(result.name_pairs or []),
    )

    return render(
        request,
        "caidapp/similar_identity_pairs.html",
        {
            "result": result,
            "can_start": request.user.caiduser.can_edit("other"),
            "mega_cards": mega_cards,
            "local_cards": local_cards,
            "name_cards": name_cards,
            "pixel_cards": pixel_cards,
            "show_resolved": show_resolved,
            "resolved_count": mega_resolved_count + local_resolved_count + name_resolved_count + pixel_resolved_count,
            "layout": layout,
            "cards_layout_url": layout_url("cards"),
            "rows_layout_url": layout_url("rows"),
            "reversed_pairs_value": ",".join(map(str, sorted(reversed_indices))),
            "output_csv_available": workgroup.file_path(result.output_csv_filename).is_file(),
            "input_csv_available": workgroup.file_path(result.input_csv_filename).is_file(),
        },
    )


@login_required
def download_similar_identity_pairs_csv(request, result_id: int, kind: str):
    """Download one run's CSV without exposing the workgroup's media directory."""
    if not request.user.is_staff:
        raise PermissionDenied
    result = get_object_or_404(
        models.IdentificationSimilarPairResult,
        pk=result_id,
        workgroup=request.user.caiduser.workgroup,
    )
    if kind not in {"input", "output"}:
        raise Http404
    filename = result.input_csv_filename if kind == "input" else result.output_csv_filename
    if not filename:
        raise Http404
    csv_path = result.workgroup.file_path(filename)
    if not csv_path.is_file():
        raise Http404
    return FileResponse(open(csv_path, "rb"), as_attachment=True, filename=filename, content_type="text/csv")


@login_required
@require_POST
def exclude_similar_identity_pairs_view(request, result_id):
    """Exclude the selected similar identity pairs from merge suggestions."""
    return _review_identity_batch(request, result_id, exclude=True)


@login_required
@require_POST
def merge_similar_identity_pairs_view(request, result_id):
    """Merge the selected similar identity pairs."""
    return _review_identity_batch(request, result_id)


@login_required
@require_POST
def merge_selected_identities_view(request):
    """Merge the identity pairs selected in the suggestion list."""
    return _review_identity_batch(request)


def _selected_pairs(post, result, exclude):
    if result is None:
        selected = [tuple(map(int, value.split("|"))) for value in post.getlist("suggestions")]
    else:
        pairs = result.ordered_pairs()
        indices = [int(value) for value in post.getlist("pairs")]
        reversed_indices = {int(value) for value in post.getlist("reverse_pairs")}
        if any(index < 0 or index >= len(pairs) for index in set(indices) | reversed_indices):
            raise ValueError
        selected = []
        for index in indices:
            pair = (pairs[index].get("class_id_a"), pairs[index].get("class_id_b"))
            selected.append(pair[::-1] if index in reversed_indices else pair)
    if not selected or any(len(pair) != 2 or not all(pair) or pair[0] == pair[1] for pair in selected):
        raise ValueError
    if exclude:
        selected = [tuple(sorted(pair)) for pair in selected]
    return list(dict.fromkeys(selected))


@transaction.atomic
def _review_identity_batch(request, result_id=None, *, exclude=False):
    """Sign the exact directed batch and recheck all inputs under lock on confirmation."""
    member = request.user.caiduser
    if not member.workgroup_admin or not member.workgroup_id or (result_id and not request.user.is_staff):
        raise PermissionDenied
    result = None
    fallback = reverse("caidapp:suggest_merge_identities")
    if result_id:
        result = get_object_or_404(
            models.IdentificationSimilarPairResult.objects.select_for_update(),
            pk=result_id,
            workgroup_id=member.workgroup_id,
            status__in=("done", "error"),
        )
        fallback = reverse("caidapp:similar_identity_pairs_result", args=[result.pk])
    return_url = _review_return_url(request, request.POST.get("next")) or fallback
    try:
        selected = _selected_pairs(request.POST, result, exclude)
    except (TypeError, ValueError):
        messages.error(request, "Select valid unresolved suggestions. Nothing was changed.")
        return redirect(return_url)
    ids = {pk for pair in selected for pk in pair}
    if not exclude and len(ids) != 2 * len(selected):
        messages.error(request, "Select non-overlapping pairs. No identities were merged.")
        return redirect(return_url)
    _lock_identity_pedigree(member.workgroup_id)
    identities = {
        row.pk: row
        for row in IndividualIdentity.objects.select_for_update()
        .filter(pk__in=ids, owner_workgroup_id=member.workgroup_id)
        .order_by("pk")
    }
    if ids != identities.keys():
        messages.error(request, "Some identities are no longer available. Nothing was changed.")
        return redirect(return_url)
    excluded = models.MergeIdentitySuggestionExclusion.excluded_pair_ids(member.workgroup)
    if any(tuple(sorted(pair)) in excluded for pair in selected):
        messages.warning(request, "A selected pair was marked Never suggest. Nothing was changed.")
        return redirect(return_url)
    assignments = list(
        AnimalObservation.objects.select_for_update()
        .filter(identity_id__in=ids)
        .order_by("pk")
        .values_list("pk", "identity_id", "mediafile_id", "updated_at")
    )
    counts = Counter(row[1] for row in assignments)
    rows = []
    for source_id, target_id in selected:
        source, target = identities[source_id], identities[target_id]
        if not exclude:
            try:
                identity_changes.automatic_codes(source, target)
            except ValidationError as exc:
                messages.error(request, " ".join(exc.messages))
                return redirect(return_url)
        rows.append((source, target, counts[source_id], counts[target_id]))
    records = [tuple(getattr(row, field.attname) for field in row._meta.concrete_fields) for row in identities.values()]
    scope = bulk_review.review_scope(request, "identity-batch", (exclude, result_id, selected, records), assignments)
    if "batch_review" not in request.POST:
        fields = [
            (key, value) for key in ("pairs", "reverse_pairs", "suggestions") for value in request.POST.getlist(key)
        ]
        return render(
            request,
            "caidapp/cleaning_batch.html",
            {
                "rows": rows,
                "exclude": exclude,
                "fields": fields,
                "return_url": return_url,
                "batch_review": bulk_review.SIGNER.sign(scope),
                "moving": sum(row[2] for row in rows),
            },
        )
    if not bulk_review.confirmed(request, scope, "batch_review"):
        messages.warning(request, "The preview expired or the selection changed. Nothing was changed. Review it again.")
        return redirect(return_url)
    batch = uuid.uuid4()
    try:
        for source, target, *_details in rows:
            if exclude:
                cleaning.exclude_pair(member, source, target, result_id, batch)
            else:
                cleaning.record_merge(member, source, target, result_id, batch)
                merge_identities_helper(request, source, target)
    except ValidationError as exc:
        transaction.set_rollback(True)
        messages.error(request, " ".join([*exc.messages, "No identities were merged."]))
        return redirect(return_url)
    if exclude:
        messages.success(request, f"Marked {len(rows)} pairs as different individuals.")
    else:
        messages.success(request, f"Merged {len(rows)} selected identity pairs.")
    return redirect(return_url)


def _identity_code_suggestion_context(request, suggestions, context):
    """Render a stable page of suggestions and their generation timestamp."""
    page = Paginator(suggestions, 200).get_page(request.GET.get("page"))
    generated_at = request.session.get("identity_code_suggestions_generated_at")
    context.update(
        identities=page.object_list,
        page_obj=page,
        replacement_count=sum(
            bool(identity.code and identity.code != getattr(identity, "suggested_code", identity.code))
            for identity in suggestions
        ),
        generated_at=datetime.datetime.fromisoformat(generated_at) if generated_at else None,
    )
    return render(request, "caidapp/suggest_identity_codes.html", context)


@login_required
def show_identity_code_suggestions(request):
    """Show identity code suggestions and the before-and-after values."""
    member = request.user.caiduser
    workgroup = member.workgroup
    can_manage = member.can_edit("identity")
    job_state = _get_identity_code_suggestions_state(request)
    context = {
        "active_regex": workgroup.get_identity_code_regex() if workgroup else models.DEFAULT_IDENTITY_CODE_REGEX,
        "can_manage": can_manage,
        "start_url": reverse("caidapp:start_identity_code_suggestions"),
        "cancel_url": reverse("caidapp:cancel_identity_code_suggestions"),
        "status_url": reverse("caidapp:identity_code_suggestions_status"),
        "generation_paused": request.session.get("identity_code_suggestions_paused", False),
    }

    if (
        can_manage
        and job_state["status"] == "idle"
        and job_state["suggestion_ids"] is None
        and not context["generation_paused"]
    ):
        start_response = _start_identity_code_suggestions(request, clear_existing=False)
        if start_response["mode"] == "async":
            job_state = _get_identity_code_suggestions_state(request)
        else:
            context.update(job_status="success", job_running=False)
            return _identity_code_suggestion_context(request, start_response["suggestions"], context)

    context.update(
        job_status=job_state["status"],
        job_running=job_state["status"] in {"pending", "progress"},
        job_progress=job_state["progress"],
    )
    if context["job_running"]:
        return render(request, "caidapp/suggest_identity_codes.html", context)

    suggestions = _load_identity_code_suggestions_from_ids(workgroup, job_state["suggestion_ids"], member=member)
    return _identity_code_suggestion_context(request, suggestions, context)


def _celery_worker_available() -> bool:
    """Return True when a Celery worker is available."""
    inspect = current_app.control.inspect(timeout=1.0)
    worker_stats = inspect.stats() if inspect else None
    return bool(worker_stats)


def _prepare_identity_code_suggestion(identity):
    """Attach the proposed values and reviewed snapshot to an applicable identity."""
    suggestion = identity.identity_code_suggestion()
    if suggestion is None:
        return False
    identity.suggested_code, identity.suggested_name = suggestion
    identity.suggestion_snapshot = json.dumps([identity.name, identity.code, *suggestion])
    return True


def _compute_identity_code_suggestions_sync(workgroup, *, member=None):
    """Compute identity code suggestions synchronously."""
    identities = IndividualIdentity.objects.filter(owner_workgroup=workgroup)
    if member is not None and workgroup is None:
        identities = _identity_workspace_queryset(member)
    identities = _annotate_identities_with_mediafile_count(identities).select_related("owner_workgroup").order_by("pk")
    return [identity for identity in identities if _prepare_identity_code_suggestion(identity)]


def _clear_identity_code_suggestions_session_state(request, clear_suggestions: bool = False):
    """Clear job state for identity code suggestions from the session."""
    request.session.pop("identity_code_suggestions_job_id", None)
    request.session.pop("identity_code_suggestions_started_at", None)
    if clear_suggestions:
        request.session.pop("identity_code_suggestions_ids", None)
        request.session.pop("identity_code_suggestions_generated_at", None)
    request.session.modified = True


def _scope_identity_code_suggestions_session(request):
    """Keep cached suggestions and job state within the active user's collection."""
    member = request.user.caiduser
    scope = [member.pk, member.workgroup_id]
    previous_scope = request.session.get("identity_code_suggestions_scope")
    if previous_scope is not None and previous_scope != scope:
        _clear_identity_code_suggestions_session_state(request, clear_suggestions=True)
        request.session.pop("identity_code_suggestions_paused", None)
    if previous_scope != scope:
        request.session["identity_code_suggestions_scope"] = scope


def _start_identity_code_suggestions(request, clear_existing: bool):
    """Start identity code suggestion generation asynchronously or synchronously."""
    member = request.user.caiduser
    if clear_existing:
        _clear_identity_code_suggestions_session_state(request, clear_suggestions=True)
        request.session.pop("identity_code_suggestions_paused", None)

    if member.workgroup_id and _celery_worker_available():
        job = tasks.compute_identity_code_suggestions_task.delay(member.workgroup_id)
        request.session["identity_code_suggestions_job_id"] = job.id
        request.session["identity_code_suggestions_started_at"] = timezone.now().isoformat()
        request.session.pop("identity_code_suggestions_ids", None)
        request.session.pop("identity_code_suggestions_generated_at", None)
        request.session.modified = True
        return {"mode": "async", "job_id": job.id}

    if member.workgroup_id:
        suggestions = _compute_identity_code_suggestions_sync(member.workgroup)
    else:
        suggestions = _compute_identity_code_suggestions_sync(None, member=member)
    request.session["identity_code_suggestions_ids"] = [identity.id for identity in suggestions]
    request.session["identity_code_suggestions_generated_at"] = timezone.now().isoformat()
    return {"mode": "sync", "suggestions": suggestions}


def _load_identity_code_suggestions_from_ids(workgroup, suggestion_ids, *, member=None):
    """Load cached identity code suggestions from IDs."""
    if not suggestion_ids:
        return []
    identities = IndividualIdentity.objects.filter(owner_workgroup=workgroup)
    if member is not None and workgroup is None:
        identities = _identity_workspace_queryset(member)
    identities = _annotate_identities_with_mediafile_count(identities.filter(id__in=suggestion_ids)).select_related(
        "owner_workgroup"
    )
    identities_by_id = {identity.pk: identity for identity in identities}
    return [
        identities_by_id[identity_id]
        for identity_id in suggestion_ids
        if identity_id in identities_by_id and _prepare_identity_code_suggestion(identities_by_id[identity_id])
    ]


def _get_identity_code_suggestions_state(request):
    """Return current state of identity code suggestion generation."""
    _scope_identity_code_suggestions_session(request)
    job_id = request.session.get("identity_code_suggestions_job_id")
    suggestion_ids = request.session.get("identity_code_suggestions_ids")
    started_at = request.session.get("identity_code_suggestions_started_at")
    progress = {"current": 0, "total": 0, "matches": 0, "message": ""}

    if not job_id:
        return {
            "status": "success" if suggestion_ids is not None else "idle",
            "suggestion_ids": suggestion_ids,
            "started_at": started_at,
            "progress": progress,
        }

    result = AsyncResult(job_id)
    if result.state in {"PENDING", "STARTED", "PROGRESS"} and not _celery_worker_available():
        _clear_identity_code_suggestions_session_state(request, clear_suggestions=False)
        messages.warning(
            request,
            "The previous suggestion generation job is no longer running. You can start it again.",
        )
        return {
            "status": "success" if suggestion_ids is not None else "idle",
            "suggestion_ids": suggestion_ids,
            "started_at": None,
            "progress": progress,
        }

    if result.state == "SUCCESS":
        payload = result.result or {}
        suggestion_ids = payload.get("suggestion_ids", [])
        request.session["identity_code_suggestions_ids"] = suggestion_ids
        request.session["identity_code_suggestions_generated_at"] = timezone.now().isoformat()
        _clear_identity_code_suggestions_session_state(request, clear_suggestions=False)
        return {
            "status": "success",
            "suggestion_ids": suggestion_ids,
            "started_at": started_at,
            "progress": {
                "current": payload.get("total", 0),
                "total": payload.get("total", 0),
                "matches": payload.get("matches", 0),
                "message": "Suggestion generation finished.",
            },
        }

    if result.state == "FAILURE":
        _clear_identity_code_suggestions_session_state(request, clear_suggestions=False)
        request.session["identity_code_suggestions_paused"] = True
        messages.error(request, f"Identity code suggestion generation failed: {result.result}")
        return {
            "status": "error",
            "suggestion_ids": suggestion_ids,
            "started_at": started_at,
            "progress": progress,
        }

    if result.state == "REVOKED":
        _clear_identity_code_suggestions_session_state(request, clear_suggestions=False)
        request.session["identity_code_suggestions_paused"] = True
        messages.info(request, "Identity code suggestion generation was cancelled.")
        return {
            "status": "cancelled",
            "suggestion_ids": suggestion_ids,
            "started_at": started_at,
            "progress": progress,
        }

    meta = result.info if isinstance(result.info, dict) else {}
    progress.update(
        {
            "current": meta.get("current", 0),
            "total": meta.get("total", 0),
            "matches": meta.get("matches", 0),
            "message": meta.get("message", "Preparing identity code suggestions..."),
        }
    )
    return {
        "status": "progress" if result.state == "PROGRESS" else "pending",
        "suggestion_ids": suggestion_ids,
        "started_at": started_at,
        "progress": progress,
    }


@login_required
def identity_code_suggestions_status(request):
    """Return JSON status of identity code suggestion generation."""
    state = _get_identity_code_suggestions_state(request)
    return JsonResponse(
        {
            "status": state["status"],
            "progress": state["progress"],
            "redirect_url": reverse("caidapp:show_identity_code_suggestions") if state["status"] == "success" else "",
        }
    )


@login_required
def start_identity_code_suggestions(request):
    """Explicitly start or regenerate identity code suggestions."""
    if request.method != "POST":
        messages.error(request, "Invalid request method.")
        return redirect("caidapp:show_identity_code_suggestions")

    if not request.user.caiduser.can_edit("identity"):
        raise PermissionDenied
    if _get_identity_code_suggestions_state(request)["status"] in {"pending", "progress"}:
        messages.info(request, "Identity code suggestion generation is already running.")
        return redirect("caidapp:show_identity_code_suggestions")
    start_response = _start_identity_code_suggestions(request, clear_existing=True)
    if start_response["mode"] == "async":
        messages.info(request, "Identity code suggestion generation has started.")
    else:
        messages.info(request, "Identity code suggestions were generated synchronously because no worker is available.")
    return redirect("caidapp:show_identity_code_suggestions")


@login_required
def cancel_identity_code_suggestions(request):
    """Cancel the running identity code suggestion generation."""
    if request.method != "POST":
        messages.error(request, "Invalid request method.")
        return redirect("caidapp:show_identity_code_suggestions")

    if not request.user.caiduser.can_edit("identity"):
        raise PermissionDenied
    _scope_identity_code_suggestions_session(request)
    job_id = request.session.get("identity_code_suggestions_job_id")
    if not job_id:
        messages.info(request, "No identity code suggestion generation is running.")
        return redirect("caidapp:show_identity_code_suggestions")

    current_app.control.revoke(job_id, terminate=True)
    _clear_identity_code_suggestions_session_state(request, clear_suggestions=False)
    request.session["identity_code_suggestions_paused"] = True
    messages.info(request, "Identity code suggestion generation cancel requested.")
    return redirect("caidapp:show_identity_code_suggestions")


def _identity_code_return_url(request):
    """Keep the current suggestion page after applying changes."""
    next_url = request.POST.get("next")
    if next_url and url_has_allowed_host_and_scheme(
        next_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
    ):
        return next_url
    return reverse("caidapp:show_identity_code_suggestions")


def _apply_identity_code_to_identity(identity: IndividualIdentity, rename: bool = True, *, member=None, expected=None):
    """Apply the proposed values, rejecting a reviewed suggestion if it has changed."""
    suggestion = identity.identity_code_suggestion()
    if not suggestion:
        return "unavailable"
    if expected is not None:
        try:
            if json.loads(expected) != [identity.name, identity.code, *suggestion]:
                return "stale"
        except (ValueError, TypeError):
            return "stale"
    code, name = suggestion
    if not rename:
        name = identity.name
    if (identity.code, identity.name) == (code, name):
        return "unavailable"
    identity.note += f"\nformer code: {identity.code} \nformer name: {identity.name}"
    identity.code = code
    identity.name = name
    if member is not None:
        identity.updated_by = member
    identity.save()
    return "applied"


def _report_identity_code_results(request, applied, stale):
    """Report applied and stale suggestions without implying that skipped records changed."""
    if applied:
        messages.success(request, f"Applied code suggestions to {applied} identit{'y' if applied == 1 else 'ies'}.")
    else:
        messages.info(request, "No selected identities had an applicable code suggestion.")
    if stale:
        messages.warning(request, f"Skipped {stale} changed suggestions. Review the current values before applying.")


@login_required
@transaction.atomic
def apply_identity_code_suggestion(request, identity_id: int, rename: bool = True):
    """Apply one identity code suggestion through an explicit POST."""
    member = request.user.caiduser
    if not member.can_edit("identity"):
        raise PermissionDenied
    if request.method != "POST":
        return redirect("caidapp:show_identity_code_suggestions")
    identity = get_object_or_404(
        _identity_workspace_queryset(member).select_related("owner_workgroup").select_for_update(of=("self",)),
        pk=identity_id,
    )
    result = _apply_identity_code_to_identity(
        identity, rename=rename, member=member, expected=request.POST.get(f"expected_{identity_id}")
    )
    _report_identity_code_results(request, int(result == "applied"), int(result == "stale"))
    return redirect(_identity_code_return_url(request))


@login_required
@transaction.atomic
def apply_selected_identity_code_suggestions(request, rename: bool = True):
    """Apply suggested codes to selected identities."""
    member = request.user.caiduser
    if not member.can_edit("identity"):
        raise PermissionDenied
    if request.method != "POST":
        messages.error(request, "Invalid request method.")
        return redirect(_identity_code_return_url(request))

    try:
        selected_identity_ids = (
            json.loads(request.POST["identity_ids_json"])
            if "identity_ids_json" in request.POST
            else request.POST.getlist("identity_ids")
        )
        if not isinstance(selected_identity_ids, list) or any(
            type(value) not in (str, int) for value in selected_identity_ids
        ):
            raise ValueError("Expected a list of identity IDs")
        selected_identity_ids = list(dict.fromkeys(int(value) for value in selected_identity_ids))
        if any(value <= 0 or value > 2**63 - 1 for value in selected_identity_ids):
            raise ValueError("Invalid identity ID")
    except (ValueError, TypeError):
        messages.error(request, "Invalid identity selection. No codes were changed.")
        return redirect(_identity_code_return_url(request))
    if not selected_identity_ids:
        messages.info(request, "No identities were selected.")
        return redirect(_identity_code_return_url(request))

    identities = (
        _identity_workspace_queryset(member)
        .filter(pk__in=selected_identity_ids)
        .select_related("owner_workgroup")
        .select_for_update(of=("self",))
        .order_by("pk")
    )
    applied_count = 0
    stale_count = 0
    for identity in identities:
        result = _apply_identity_code_to_identity(
            identity, rename=rename, member=member, expected=request.POST.get(f"expected_{identity.pk}")
        )
        applied_count += int(result == "applied")
        stale_count += int(result == "stale")
    _report_identity_code_results(request, applied_count, stale_count)
    return redirect(_identity_code_return_url(request))


@login_required
def uploads_status_api(request, group: str):
    """Return upload status and live progress for archives visible to the caller."""
    user = request.user
    if not user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    uploaded_archives = UploadedArchive.objects.filter(**user_has_access_filter_params(user.caiduser, "owner"))
    requested_ids = request.GET.get("ids", "")
    if requested_ids:
        try:
            uploaded_archives = uploaded_archives.filter(
                id__in=[int(value) for value in requested_ids.split(",") if value]
            )
        except ValueError:
            return JsonResponse({"error": "Invalid archive ids"}, status=400)

    uploaded_archives = list(uploaded_archives)
    capture_statuses = capture_time_statuses(ua.pk for ua in uploaded_archives)
    data = []
    for ua in uploaded_archives:
        if group == "species" or (group == "mixed" and not ua.is_for_identification):
            st = ua.get_status()
        else:
            st = ua.get_identification_status()
        progress = None
        if ua.taxon_status == "TAIP" and ua.taxon_task_id:
            try:
                task = AsyncResult(ua.taxon_task_id)
                state = task.state
                info = task.info
                if state == "PROGRESS" and isinstance(info, dict):
                    raw_percent = info.get("percent")
                    percent = max(0, min(int(raw_percent), 99)) if raw_percent is not None else None
                    progress = {
                        "state": state,
                        "percent": percent,
                        "stage": str(info.get("stage", "")),
                        "message": str(info.get("message", "Processing upload")),
                    }
                    completed, total = info.get("completed"), info.get("total")
                    if type(completed) is int and type(total) is int and 0 <= completed <= total and total > 0:
                        progress.update(completed=completed, total=total)
                    if isinstance(info.get("current_file"), str):
                        progress["current_file"] = info["current_file"]
                elif state in {"FAILURE", "REVOKED"} or (
                    state == "SUCCESS" and isinstance(info, dict) and info.get("status") == "ERROR"
                ):
                    progress = {
                        "state": state,
                        "percent": None,
                        "stage": "failed",
                        "message": "Processing failed",
                    }
                elif state == "SUCCESS" and isinstance(info, dict) and info.get("status") == "PREPARED":
                    progress = {
                        "state": state,
                        "percent": max(0, min(99, int(info.get("percent", 44)))),
                        "stage": "register_media",
                        "message": "Registering prepared media",
                    }
                elif state == "SUCCESS":
                    progress = {
                        "state": state,
                        "percent": 99,
                        "stage": "import_results",
                        "message": "Importing processed results",
                    }
                else:
                    progress = {
                        "state": state,
                        "percent": None,
                        "stage": "queued" if state == "PENDING" else "starting",
                        "message": "Queued for processing" if state == "PENDING" else "Starting processing",
                    }
                if progress and isinstance(info, dict) and state in {"PROGRESS", "SUCCESS"}:
                    stages = info.get("stages")
                    if isinstance(stages, list) and all(isinstance(stage, str) for stage in stages):
                        progress["stages"] = stages
                    for key in ("detected", "classified", "stage_remaining"):
                        if type(info.get(key)) is int and info[key] >= 0:
                            progress[key] = info[key]
            except Exception:
                logger.warning("Could not read taxon progress for archive %s", ua.id, exc_info=True)
        if progress and ua.started_at:
            progress["elapsed"] = max(0, int((timezone.now() - ua.started_at).total_seconds()))
        capture = upload_capture_status(ua, capture_statuses.get(ua.pk, {}))
        processing, st = upload_processing_status(ua, st, capture)
        progress = combined_upload_progress(ua, progress, capture)
        data.append({"id": ua.id, **st, "processing": processing, "progress": progress})

    return JsonResponse({"archives": data})


def _identity_export_dataframe(request):
    """Build the common export and include optional parent columns on request."""
    columns = [
        "id",
        "name",
        "code",
        "juv_code",
        "sex",
        "coat_type",
        "birth_date",
        "death_date",
        "note",
        "mediafile_count",
        "mother_id",
    ]
    related_columns = {}
    if request.GET.get("include_parent_details") == "1":
        columns.append("father_id")
        related_columns = {
            f"{parent}_{field}": F(f"{parent}__{field}")
            for parent in IndividualIdentity.PARENT_FIELDS
            for field in ("code", "name")
        }
        columns.extend(related_columns)
    identities = (
        IndividualIdentity.objects.filter(owner_workgroup=request.user.caiduser.workgroup)
        .annotate(mediafile_count=Count("animalobservation__mediafile", distinct=True))
        .annotate(**related_columns)
        .order_by("id")
    )
    records = list(identities.values(*columns))
    dataframe = pd.DataFrame.from_records(records, columns=columns)
    for column in ("mother_id", "father_id"):
        if column in columns:
            dataframe[column] = pd.array([row[column] for row in records], dtype="Int64")
    return dataframe


@login_required
def export_identities_csv(request):
    """Export identities to CSV."""
    return views_general.csv_response(_identity_export_dataframe(request), "identities")


@login_required
def export_identities_xlsx(request):
    """Export identities to Excel."""
    return views_general.excel_response(_identity_export_dataframe(request), "identities")


def _spreadsheet_cell_has_value(value) -> bool:
    """Return True when spreadsheet cell contains a meaningful value."""
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def _spreadsheet_row_id(value) -> Optional[int]:
    """Parse integer primary key from spreadsheet cell."""
    if not _spreadsheet_cell_has_value(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _spreadsheet_cell_requests_clear(value) -> bool:
    """Return True when spreadsheet cell explicitly asks to clear a nullable value."""
    if pd.isna(value):
        return False
    return str(value).strip().upper() == forms.SPREADSHEET_CLEAR_TOKEN.upper()


def _spreadsheet_optional_text_update(value) -> tuple[bool, Optional[str]]:
    """Return whether a text cell requests an update and the normalized value."""
    if _spreadsheet_cell_requests_clear(value):
        return True, None
    if not _spreadsheet_cell_has_value(value):
        return False, None
    return True, str(value).strip()


def _spreadsheet_optional_value_update(value) -> tuple[bool, object]:
    """Return whether a cell requests an update and the raw replacement value."""
    if _spreadsheet_cell_requests_clear(value):
        return True, None
    if not _spreadsheet_cell_has_value(value):
        return False, None
    return True, value


def _spreadsheet_parent_updates(row, identities):
    """Resolve supplied parents within the workgroup in ID, code, then name order."""
    updates = {}
    for parent in IndividualIdentity.PARENT_FIELDS:
        for field in ("id", "code", "name"):
            column = f"{parent}_{field}"
            supplied, value = _spreadsheet_optional_text_update(row.get(column))
            if not supplied:
                continue
            if value is None:
                updates[f"{parent}_id"] = None
                break
            if field == "id":
                if not re.fullmatch(r"[0-9]{1,19}(?:\.0+)?", value):
                    raise ValueError(f"{column} must be a positive integer.")
                identity_id = int(value.partition(".")[0])
                if not 0 < identity_id < 2**63:
                    raise ValueError(f"{column} must be a valid identity ID.")
                lookup = {"pk": identity_id}
            else:
                lookup = {f"{field}__iexact": value}
            matches = list(identities.filter(**lookup).values_list("pk", flat=True)[:2])
            if not matches:
                raise ValueError(f"{column} did not match an identity in this workgroup.")
            if len(matches) > 1:
                raise ValueError(f"{column} matched multiple identities. Use an identity ID.")
            updates[f"{parent}_id"] = matches[0]
            break
    return updates


@login_required
@transaction.atomic
def import_identities_view(request):
    """Import identities."""
    logger.debug(f"Importing identities, method {request.method}")
    if request.method == "POST":
        form = forms.SpreadsheetFileImportForm(request.POST, request.FILES)
        if form.is_valid():
            logger.debug("form is valid")
            file = form.cleaned_data["spreadsheet_file"]

            file_ext = Path(file.name).suffix.lower()
            file_content = file.read()
            rename_columns = {
                "Location": "location",
                "Latitude": "latitude",
                "Longitude": "longitude",
                "lat": "latitude",
                "lon": "longitude",
                "Lat": "latitude",
                "Lon": "longitude",
                "id_mother": "mother_id",
                "id_father": "father_id",
            }
            parent_columns = {
                f"{parent}_{field}": str
                for parent in IndividualIdentity.PARENT_FIELDS
                for field in ("id", "code", "name")
            }
            column_types = {**parent_columns, "code": str, "id_mother": str, "id_father": str}

            if file_ext == ".xlsx":
                df = pd.read_excel(BytesIO(file_content), dtype=column_types)
            elif file_ext == ".csv":
                df = pd.read_csv(BytesIO(file_content), dtype=column_types)
            else:
                return HttpResponse("Only .xlsx and .csv files are supported.")

            df.rename(
                columns={source: target for source, target in rename_columns.items() if target not in df.columns},
                inplace=True,
            )
            _lock_identity_pedigree(request.user.caiduser.workgroup_id)
            identities = IndividualIdentity.objects.filter(owner_workgroup=request.user.caiduser.workgroup)
            pending_parents = []
            for index, row in df.iterrows():
                # row as dict
                row = row.to_dict()
                identity = None
                try:
                    identity_id = _spreadsheet_row_id(row.get("id"))
                    if identity_id is not None:
                        identity = IndividualIdentity.objects.filter(
                            id=identity_id,
                            owner_workgroup=request.user.caiduser.workgroup,
                        ).first()

                    if (
                        identity is None
                        and _spreadsheet_cell_has_value(row.get("code"))
                        and not _spreadsheet_cell_requests_clear(row.get("code"))
                    ):
                        identity, _ = IndividualIdentity.objects.get_or_create(
                            code=row["code"], owner_workgroup=request.user.caiduser.workgroup
                        )
                    elif identity is None and _spreadsheet_cell_has_value(row.get("name")):
                        identity, _ = IndividualIdentity.objects.get_or_create(
                            name=row["name"], owner_workgroup=request.user.caiduser.workgroup
                        )
                    elif identity is None:
                        logger.warning(f"No identification (name or code) found for {row} ")
                        continue
                except models.IndividualIdentity.MultipleObjectsReturned:
                    logger.debug(f"{row=}")
                    logger.warning(traceback.format_exc())
                    messages.warning(request, f"Skipping row. Multiple identities found for {row}")
                    continue

                logger.debug(f"{identity=}")

                if _spreadsheet_cell_has_value(row.get("name")):
                    print(f"{row}")
                    print(f"{row['name']}")
                    identity.name = row["name"]
                if "code" in row:
                    code_supplied, code_value = _spreadsheet_optional_text_update(row.get("code"))
                    if code_supplied:
                        identity.code = code_value
                if _spreadsheet_cell_has_value(row.get("sex")):
                    sex = row["sex"][0].upper()
                    if sex in ["M", "F", "U"]:
                        identity.sex = sex
                    else:
                        logger.warning(f"Invalid sex: {row['sex']}")
                if _spreadsheet_cell_has_value(row.get("coat_type")):
                    rename_coat = {
                        "Spotted": "S",
                        "Marbled": "M",
                        "Unspotted": "N",
                        "Unkown": "U",
                    }
                    if row["coat_type"] in rename_coat:
                        coat_type = rename_coat[row["coat_type"]]
                    else:
                        coat_type = row["coat_type"][0]

                    if coat_type in ["S", "M", "N", "U"]:
                        identity.coat_type = coat_type
                    else:
                        logger.warning(f"Invalid coat_type: {row['coat_type']}")

                if "note" in row:
                    note_supplied, note_value = _spreadsheet_optional_text_update(row.get("note"))
                    if note_supplied:
                        identity.note = note_value or ""

                if "juv_code" in row:
                    juv_code_supplied, juv_code_value = _spreadsheet_optional_text_update(row.get("juv_code"))
                    if juv_code_supplied:
                        identity.juv_code = juv_code_value

                if "birth_date" in row:
                    birth_date_supplied, birth_date_value = _spreadsheet_optional_value_update(row.get("birth_date"))
                    if birth_date_supplied:
                        identity.birth_date = birth_date_value
                if "death_date" in row:
                    death_date_supplied, death_date_value = _spreadsheet_optional_value_update(row.get("death_date"))
                    if death_date_supplied:
                        identity.death_date = death_date_value

                if identity.owner_workgroup is None:
                    identity.owner_workgroup = request.user.caiduser.workgroup

                identity.save()
                if any(_spreadsheet_cell_has_value(row.get(column)) for column in parent_columns):
                    pending_parents.append((index + 2, identity.pk, row))

            # Resolve against the finished identity import, including rows later in the file.
            for row_number, identity_id, row in pending_parents:
                try:
                    parent_updates = _spreadsheet_parent_updates(row, identities)
                    identity = identities.get(pk=identity_id)
                    for field, value in parent_updates.items():
                        setattr(identity, field, value)
                    identity.clean()
                    identity.save(update_fields=list(parent_updates))
                except (ValueError, ValidationError) as exc:
                    details = " ".join(exc.messages) if isinstance(exc, ValidationError) else str(exc)
                    messages.warning(request, f"Row {row_number}: Parent links were not updated. {details}")
            return redirect("caidapp:individual_identities")
    else:
        form = forms.SpreadsheetFileImportForm()
    return render(
        request,
        "caidapp/spreadsheet_import.html",
        {
            "form": form,
            "headline": "Import identities",
            "import_kind": "identities",
            "return_url": reverse("caidapp:individual_identities"),
            "return_label": "Identities",
            "clear_token": forms.SPREADSHEET_CLEAR_TOKEN,
        },
    )


OBSERVATION_IMPORT_CLEAR = forms.SPREADSHEET_CLEAR_TOKEN
OBSERVATION_BBOX_COLUMNS = ("bbox_cx", "bbox_cy", "bbox_w", "bbox_h")
OBSERVATION_BBOX_MODEL_FIELDS = ("bbox_x_center", "bbox_y_center", "bbox_width", "bbox_height")


def _spreadsheet_optional_float(value, column: str) -> Optional[float]:
    if not _spreadsheet_cell_has_value(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} must be a number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{column} must be finite")
    return parsed


def _spreadsheet_optional_bool(value, column: str) -> Optional[bool]:
    if not _spreadsheet_cell_has_value(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "y", "1", "ano"}:
        return True
    if normalized in {"false", "no", "n", "0", "ne"}:
        return False
    raise ValueError(f"{column} must be true or false")


def _spreadsheet_strict_id(value, column: str, required: bool = False) -> Optional[int]:
    """Parse a positive integer ID without truncating or treating invalid input as blank."""
    if not _spreadsheet_cell_has_value(value):
        if required:
            raise ValueError(f"{column} is required")
        return None
    if isinstance(value, bool):
        raise ValueError(f"{column} must be a positive integer")
    text = str(value).strip()
    if re.fullmatch(r"[1-9]\d*", text):
        return int(text)
    if re.fullmatch(r"[1-9]\d*\.0+", text):
        return int(float(text))
    raise ValueError(f"{column} must be a positive integer")


def _resolve_imported_related_object(row, id_column, name_columns, queryset, label):
    """Resolve an optional related object, using a stable ID whenever supplied."""
    raw_id = row.get(id_column)
    if _spreadsheet_cell_requests_clear(raw_id):
        return None, True
    object_id = _spreadsheet_strict_id(raw_id, id_column)
    if object_id is not None:
        obj = queryset.filter(id=object_id).first()
        if obj is None:
            raise ValueError(f"unknown or inaccessible {label} ID {object_id}")
        for column in name_columns:
            value = row.get(column)
            if not _spreadsheet_cell_has_value(value):
                continue
            model_field = (
                "name"
                if column in {"predicted_category", "predicted_taxon", "unique_name", "locality name"}
                else column
            )
            if str(getattr(obj, model_field) or "").strip() != str(value).strip():
                raise ValueError(f"{label} ID {object_id} does not match {column} '{value}'")
        return obj, True
    for column in name_columns:
        value = row.get(column)
        if not _spreadsheet_cell_has_value(value):
            continue
        model_field = (
            "name" if column in {"predicted_category", "predicted_taxon", "unique_name", "locality name"} else column
        )
        matches = queryset.filter(**{model_field: str(value).strip()})
        match_count = matches.count()
        if match_count != 1:
            message = (
                f"{label} {column} '{value}' matched {match_count} records; " "it must identify exactly one record"
            )
            if label == "identity" and column == "unique_name":
                if _looks_like_original_file_path(value):
                    message += (
                        ". This value looks like an original file path, not an identity name; "
                        "check that the spreadsheet columns have not shifted"
                    )
                message += ". Prefer identity_id for a known individual, or leave identity_id and unique_name blank"
            raise ValueError(message)
        return matches.first(), True
    return None, False


def _looks_like_original_file_path(value) -> bool:
    value = str(value)
    return "/" in value or "\\" in value or Path(value).suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _resolve_imported_identity(row, queryset, caiduser, create_missing=False):
    """Resolve an identity, optionally creating one from an explicit unique_name."""
    raw_id = row.get("identity_id")
    if _spreadsheet_cell_requests_clear(raw_id):
        return None, True
    identity_id = _spreadsheet_strict_id(raw_id, "identity_id")
    if identity_id is not None:
        return _resolve_imported_related_object(row, "identity_id", ("unique_name", "code"), queryset, "identity")

    unique_name = row.get("unique_name")
    if not _spreadsheet_cell_has_value(unique_name):
        return _resolve_imported_related_object(row, "identity_id", ("unique_name", "code"), queryset, "identity")

    unique_name = str(unique_name).strip()
    matches = queryset.filter(name=unique_name)
    match_count = matches.count()
    if match_count == 1:
        return matches.first(), True
    if match_count > 1:
        raise ValueError(
            f"identity unique_name '{unique_name}' matched {match_count} records; it must identify exactly one record"
        )
    if not create_missing:
        message = f"identity unique_name '{unique_name}' matched 0 records; it must identify exactly one record"
        if _looks_like_original_file_path(unique_name):
            message += (
                ". This value looks like an original file path, not an identity name; "
                "check that the spreadsheet columns have not shifted"
            )
        raise ValueError(message)
    if _looks_like_original_file_path(unique_name):
        raise ValueError(
            "identity unique_name "
            f"'{unique_name}' looks like an original file path, so it cannot be used to create an identity"
        )
    if len(unique_name) > IndividualIdentity._meta.get_field("name").max_length:
        raise ValueError("identity unique_name is too long")

    code = row.get("code")
    code = str(code).strip() if _spreadsheet_cell_has_value(code) else None
    if code:
        if len(code) > IndividualIdentity._meta.get_field("code").max_length:
            raise ValueError("identity code is too long")
        code_match_count = queryset.filter(code=code).count()
        if code_match_count:
            raise ValueError(f"identity code '{code}' is already used by {code_match_count} records")
    return (
        IndividualIdentity.objects.create(
            name=unique_name,
            code=code,
            owner_workgroup=caiduser.workgroup,
            updated_by=caiduser,
        ),
        True,
    )


def _resolve_imported_locality(row, queryset, caiduser, create_missing=False):
    """Resolve a locality, optionally creating a missing one from an explicit name."""
    raw_id = row.get("locality_id")
    if _spreadsheet_cell_requests_clear(raw_id):
        return None, True
    locality_id = _spreadsheet_strict_id(raw_id, "locality_id")
    locality_name = row.get("locality name")
    if locality_id is not None:
        locality = queryset.filter(id=locality_id).first()
        if locality is None:
            raise ValueError(f"unknown or inaccessible locality ID {locality_id}")
        if _spreadsheet_cell_has_value(locality_name) and locality.name.strip() != str(locality_name).strip():
            raise ValueError(f"locality ID {locality_id} does not match locality name '{locality_name}'")
        return locality, True
    if not _spreadsheet_cell_has_value(locality_name):
        return None, False

    locality_name = str(locality_name).strip()
    matches = queryset.filter(name=locality_name)
    match_count = matches.count()
    if match_count == 1:
        return matches.first(), True
    if match_count == 0 and create_missing:
        if len(locality_name) > Locality._meta.get_field("name").max_length:
            raise ValueError("locality name is too long")
        locality = Locality.new_for_owner(caiduser, name=locality_name)
        locality.save()
        return locality, True
    if match_count == 0:
        raise ValueError(f"locality name '{locality_name}' matched 0 records; it must identify exactly one record")
    raise ValueError(
        f"locality name '{locality_name}' matched {match_count} records; it must identify exactly one record"
    )


def _observation_bbox_from_row(row) -> Tuple[Optional[List[Optional[float]]], bool]:
    raw_values = [row.get(column) for column in OBSERVATION_BBOX_COLUMNS]
    present = [_spreadsheet_cell_has_value(value) for value in raw_values]
    if not any(present):
        return None, False
    if all(_spreadsheet_cell_requests_clear(value) for value in raw_values):
        return [None, None, None, None], True
    if not all(present):
        raise ValueError("bbox requires bbox_cx, bbox_cy, bbox_w and bbox_h together")
    values = [_spreadsheet_optional_float(value, column) for value, column in zip(raw_values, OBSERVATION_BBOX_COLUMNS)]
    cx, cy, width, height = values
    if any(value is None or value < 0 or value > 1 for value in values):
        raise ValueError("bbox values must be between 0 and 1")
    if width <= 0 or height <= 0:
        raise ValueError("bbox width and height must be positive")
    if cx - width / 2 < 0 or cx + width / 2 > 1 or cy - height / 2 < 0 or cy + height / 2 > 1:
        raise ValueError("bbox must fit within the normalized image bounds")
    return values, True


def _read_uploaded_spreadsheet(file) -> pd.DataFrame:
    content = file.read()
    suffix = Path(file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False)
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(content), dtype=str, keep_default_na=False)
    raise ValueError("Only .csv and .xlsx files are supported.")


def _observation_mediafile_note_from_row(row) -> Tuple[bool, str]:
    """Return a mediafile note update, accepting the legacy note column."""
    updates = []
    for column in ("mediafile_note", "note"):
        supplied, value = _spreadsheet_optional_text_update(row.get(column))
        if supplied:
            updates.append((column, value or ""))
    if not updates:
        return False, ""
    if len({value for _column, value in updates}) > 1:
        raise ValueError("mediafile_note and legacy note contain conflicting values")
    return True, updates[0][1]


def _import_observation_dataframe(
    df: pd.DataFrame,
    caiduser,
    create_missing_localities=False,
    create_missing_identities=False,
    progress_callback=None,
) -> Tuple[int, int]:
    """Atomically create or update observations from an exported spreadsheet."""
    if "mediafile_id" not in df.columns:
        raise ValueError("Missing required column mediafile_id")
    accessible_mediafiles = MediaFile.objects.filter(
        Q(album__albumsharerole__user=caiduser) | Q(**models.user_has_access_filter_params(caiduser, "parent__owner"))
    ).distinct()
    accessible_observations = AnimalObservation.objects.filter(mediafile__in=accessible_mediafiles)
    identity_queryset = IndividualIdentity.objects.filter(owner_workgroup=caiduser.workgroup)
    locality_queryset = Locality.objects.filter(**models.user_has_access_filter_params(caiduser, "owner"))
    seen_observation_ids = set()
    changed_archives = set()
    mediafile_note_updates = {}
    created = updated = 0

    with transaction.atomic():
        spreadsheet_review.validate_rows(df, accessible_mediafiles, _spreadsheet_strict_id, _spreadsheet_cell_has_value)
        total_rows = len(df.index)
        for row_number, series in enumerate(df.to_dict(orient="records"), start=2):
            try:
                mediafile_id = _spreadsheet_strict_id(series.get("mediafile_id"), "mediafile_id", required=True)
                mediafile = accessible_mediafiles.select_related("locality").filter(id=mediafile_id).first()
                if mediafile is None:
                    raise ValueError(f"unknown or inaccessible mediafile ID {mediafile_id}")

                mediafile_note_supplied, mediafile_note = _observation_mediafile_note_from_row(series)
                if mediafile_note_supplied:
                    previous_note = mediafile_note_updates.get(mediafile_id)
                    if previous_note is not None and previous_note != mediafile_note:
                        raise ValueError(f"conflicting mediafile_note values for mediafile_id {mediafile_id}")
                    mediafile_note_updates[mediafile_id] = mediafile_note

                observation_id = _spreadsheet_strict_id(series.get("observation_id"), "observation_id")
                if observation_id is not None:
                    if observation_id in seen_observation_ids:
                        raise ValueError(f"duplicate observation_id {observation_id}")
                    seen_observation_ids.add(observation_id)
                    observation = accessible_observations.filter(id=observation_id).first()
                    if observation is None:
                        raise ValueError(f"unknown or inaccessible observation ID {observation_id}")
                    if observation.mediafile_id != mediafile.id:
                        raise ValueError("observation_id does not belong to mediafile_id")
                    updated += 1
                else:
                    observation = AnimalObservation(mediafile=mediafile)

                previous_review = (observation.taxon_id, observation.taxon_verified)
                taxon, supplied = _resolve_imported_related_object(
                    series, "taxon_id", ("name", "predicted_category"), Taxon.objects.all(), "taxon"
                )
                if supplied:
                    if observation.taxon_id != (taxon.pk if taxon else None):
                        observation.taxon_verified = False
                        observation.taxon_verified_at = None
                    observation.taxon = taxon
                predicted_taxon, supplied = _resolve_imported_related_object(
                    series, "predicted_taxon_id", ("predicted_taxon",), Taxon.objects.all(), "predicted taxon"
                )
                if supplied:
                    observation.predicted_taxon = predicted_taxon
                identity, supplied = _resolve_imported_identity(
                    series,
                    identity_queryset,
                    caiduser,
                    create_missing=create_missing_identities,
                )
                if supplied:
                    if observation.identity_id != (identity.pk if identity else None):
                        observation.identity_is_representative = False
                    observation.identity = identity

                verified = _spreadsheet_optional_bool(series.get("taxon_verified"), "taxon_verified")
                if verified is not None:
                    if verified and (
                        not observation.taxon_id or observation.taxon.name in {models.TAXON_NOT_CLASSIFIED, "Nothing"}
                    ):
                        raise ValueError("taxon_verified requires a classified taxon")
                    if not verified:
                        observation.taxon_verified_at = None
                    elif not observation.taxon_verified:
                        observation.taxon_verified_at = timezone.now()
                    observation.taxon_verified = verified

                representative = _spreadsheet_optional_bool(
                    series.get("identity_is_representative"), "identity_is_representative"
                )
                if representative is not None:
                    if representative and not observation.identity_id:
                        raise ValueError("identity_is_representative requires an identity")
                    observation.identity_is_representative = representative
                if _spreadsheet_cell_has_value(series.get("orientation")):
                    orientation = str(series["orientation"]).strip().upper()
                    if orientation not in dict(models.ORIENTATION_CHOICES):
                        raise ValueError(f"invalid orientation '{orientation}'")
                    observation.orientation = orientation
                confidence = _spreadsheet_optional_float(
                    series.get("predicted_taxon_confidence"), "predicted_taxon_confidence"
                )
                if confidence is not None:
                    if not 0 <= confidence <= 1:
                        raise ValueError("predicted_taxon_confidence must be between 0 and 1")
                    observation.predicted_taxon_confidence = confidence
                bbox, supplied = _observation_bbox_from_row(series)
                if supplied:
                    for model_field, value in zip(OBSERVATION_BBOX_MODEL_FIELDS, bbox):
                        setattr(observation, model_field, value)
                # Metadata-only rows and empty review defaults must not create objects.
                if observation_id is not None or observation.has_object_data:
                    if observation_id is None:
                        created += 1
                    observation.updated_by = caiduser
                    observation.updated_at = timezone.now()
                    observation.save()
                    if observation_id is None or previous_review != (observation.taxon_id, observation.taxon_verified):
                        changed_archives.add(mediafile.parent_id)

                locality, supplied = _resolve_imported_locality(
                    series,
                    locality_queryset,
                    caiduser,
                    create_missing=create_missing_localities,
                )
                mediafile_fields = []
                if supplied:
                    mediafile.locality = locality
                    mediafile_fields.append("locality")
                raw_location = series.get("mediafile_location")
                if _spreadsheet_cell_requests_clear(raw_location):
                    mediafile.location = None
                    mediafile_fields.append("location")
                elif _spreadsheet_cell_has_value(raw_location):
                    location = str(raw_location).strip()
                    parts = location.split(",")
                    if len(parts) != 2:
                        raise ValueError("mediafile_location must be 'latitude,longitude'")
                    latitude, longitude = [_spreadsheet_optional_float(part, "mediafile_location") for part in parts]
                    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                        raise ValueError("mediafile_location is outside valid latitude/longitude bounds")
                    mediafile.location = f"{latitude},{longitude}"
                    mediafile_fields.append("location")
                if mediafile_note_supplied:
                    mediafile.note = mediafile_note
                    mediafile_fields.append("note")
                if mediafile_fields:
                    mediafile.updated_by = caiduser
                    mediafile.updated_at = timezone.now()
                    mediafile.save(update_fields=[*mediafile_fields, "updated_by", "updated_at"])
            except ValueError as exc:
                raise ValueError(f"Row {row_number}: {exc}") from exc
            if progress_callback and (row_number == total_rows + 1 or row_number % 25 == 0):
                progress_callback(row_number - 1, total_rows)
        for archive in UploadedArchive.objects.filter(pk__in=changed_archives).order_by("pk"):
            archive.update_status()
    return created, updated


def _collect_observation_import_errors(
    df: pd.DataFrame,
    caiduser,
    create_missing_localities=False,
    create_missing_identities=False,
) -> list[str]:
    """Return row errors for a failed import without persisting diagnostic writes."""
    errors = []
    with transaction.atomic():
        for row_number, record in enumerate(df.to_dict(orient="records"), start=2):
            try:
                _import_observation_dataframe(
                    pd.DataFrame([record], columns=df.columns),
                    caiduser,
                    create_missing_localities=create_missing_localities,
                    create_missing_identities=create_missing_identities,
                )
            except Exception as exc:
                message = str(exc)
                if message.startswith("Row 2: "):
                    message = f"Row {row_number}: {message[7:]}"
                errors.append(message)
        transaction.set_rollback(True)
    return errors


@login_required
def import_observations_view(request):
    """Import observation and related mediafile metadata from CSV or XLSX."""
    if request.method == "POST":
        form = forms.ObservationSpreadsheetImportForm(request.POST, request.FILES)
        if form.is_valid():
            observation_import = None
            stored_file = None
            try:
                uploaded_file = form.cleaned_data["spreadsheet_file"]
                suffix = Path(uploaded_file.name).suffix.lower()
                if suffix not in {".csv", ".xlsx"}:
                    raise ValueError("Only .csv and .xlsx files are supported.")
                import_dir = Path(settings.PRIVATE_DATA_PATH) / "observation_imports"
                import_dir.mkdir(parents=True, exist_ok=True)
                stored_file = import_dir / f"{uuid.uuid4().hex}{suffix}"
                with stored_file.open("wb") as destination:
                    for chunk in uploaded_file.chunks():
                        destination.write(chunk)
                observation_import = models.ObservationImport.objects.create(
                    caiduser=request.user.caiduser,
                    source_filename=Path(uploaded_file.name).name[:255],
                    stored_file=str(stored_file),
                    task_id=str(uuid.uuid4()),
                    create_missing_localities=form.cleaned_data["create_missing_localities"],
                    create_missing_identities=form.cleaned_data["create_missing_identities"],
                )
            except Exception as exc:
                if stored_file is not None:
                    stored_file.unlink(missing_ok=True)
                form.add_error("spreadsheet_file", f"Import cancelled — no rows were changed. {exc}")
            else:
                try:
                    tasks.import_observations_task.apply_async(
                        args=[observation_import.pk], task_id=observation_import.task_id
                    )
                except Exception:
                    logger.exception("Could not confirm submission of import %s", observation_import.pk)
                    # A worker may already have claimed the job despite the broker error.
                    cancelled = models.ObservationImport.objects.filter(
                        pk=observation_import.pk, status=models.ObservationImport.STATUS_QUEUED
                    ).update(
                        status=models.ObservationImport.STATUS_FAILED,
                        error_message="Could not queue the import. Please upload the spreadsheet again.",
                        finished_at=timezone.now(),
                    )
                    if cancelled:
                        stored_file.unlink(missing_ok=True)
                return redirect("caidapp:observation_import_status", pk=observation_import.id)
    else:
        form = forms.ObservationSpreadsheetImportForm()
    return_url = request.GET.get("next")
    if not return_url or not url_has_allowed_host_and_scheme(return_url, {request.get_host()}, request.is_secure()):
        return_url = reverse("caidapp:observations")
    return render(
        request,
        "caidapp/spreadsheet_import.html",
        {
            "form": form,
            "headline": "Import observations",
            "import_kind": "observations",
            "return_url": return_url,
            "return_label": "Observations",
            "clear_token": OBSERVATION_IMPORT_CLEAR,
        },
    )


@login_required
def observation_import_status_view(request, pk):
    """Show a persisted observation-import status to its submitting user only."""
    observation_import = get_object_or_404(models.ObservationImport, pk=pk, caiduser=request.user.caiduser)
    return render(request, "caidapp/observation_import_status.html", {"observation_import": observation_import})


# create view which will be shown just before the identify to make sure that the user wants to identify
@login_required
def pre_identify_view(request):
    """Show pre-identification confirmation page."""
    if not user_can_manage_identification(request.user):
        return HttpResponseNotAllowed("Identification is for workgroup admins only.")
    from .observation_embeddings import backfill_observations
    from .services.shared_identification import reference_observations

    workgroup = request.user.caiduser.workgroup
    comparison_inputs = backfill_observations(workgroup.pk)
    counts = comparison_inputs.aggregate(
        unidentified=Count("pk", filter=Q(identity__isnull=True)),
        identified=Count("pk", filter=Q(identity__owner_workgroup=workgroup)),
    )
    return render(
        request,
        "caidapp/pre_identify.html",
        {
            "workgroup": workgroup,
            "comparison_counts": counts,
            "reference_count": reference_observations(workgroup, restrict_taxon=False).count(),
            "all_reference_count": reference_observations(
                workgroup, include_non_representative=True, restrict_taxon=False
            ).count(),
        },
    )


@login_required
@require_POST
def toggle_identity_representative(request, mediafile_id: int):
    """Toggle identity representative flag for a media file."""
    mf = get_object_or_404(models.MediaFile, id=mediafile_id)

    if request.user.caiduser.workgroup != mf.parent.owner.workgroup:
        return HttpResponseNotAllowed("Not allowed")

    observations = list(mf.observations.order_by("id")[:2])
    if len(observations) != 1:
        return JsonResponse(
            {
                "ok": False,
                "error": (
                    "Representative status can be changed here only for a media file with exactly one observation."
                ),
            },
            status=400,
        )
    observation = observations[0]
    if observation.identity_id is None:
        return JsonResponse({"ok": False, "error": "The observation has no identity."}, status=400)

    representative = not observation.identity_is_representative
    observation.identity_is_representative = representative
    observation.updated_by = request.user.caiduser
    observation.updated_at = django.utils.timezone.now()
    observation.save(update_fields=["identity_is_representative", "updated_by", "updated_at"])

    logger.debug("almost done")
    return JsonResponse({"ok": True, "representative": representative})


class StaffRequiredMixin(LoginRequiredMixin, UserPassesTestMixin):
    def test_func(self):
        """Require a staff account."""
        return self.request.user.is_staff


class NotificationCreateView(StaffRequiredMixin, CreateView):
    model = models.Notification
    fields = ["message", "level"]
    # could use a form class instead
    title = "Create Notification"
    # form_class = forms.NotificationForm
    template_name = "caidapp/generic_form.html"
    success_url = reverse_lazy("caidapp:notifications")

    def form_valid(self, form):
        """Assign the current user to the notification before saving."""
        form.instance.user = self.request.user.caiduser
        return super().form_valid(form)


class NotificationListView(LoginRequiredMixin, ListView):
    model = models.Notification
    template_name = "caidapp/notification_list.html"
    context_object_name = "notifications"
    paginate_by = 25

    def get_queryset(self):
        """Limit the inbox and optional unread filter to the current recipient."""
        user = self.request.user.caiduser
        recipient_qs = models.NotificationRecipient.objects.filter(notification=OuterRef("pk"), user=user)
        notifications = (
            models.Notification.objects.filter(recipients__user=user)
            .annotate(read=Subquery(recipient_qs.values("read")[:1]))
            .order_by("-created_at", "-pk")
        )
        if self.request.GET.get("state") == "unread":
            notifications = notifications.filter(read=False)
        return notifications

    def get_context_data(self, **kwargs):
        """Provide the inbox's unread count and current filter."""
        context = super().get_context_data(**kwargs)
        context["title"] = _("Notifications")
        context["unread_only"] = self.request.GET.get("state") == "unread"
        context["unread_count"] = models.NotificationRecipient.objects.filter(
            user=self.request.user.caiduser, read=False
        ).count()
        return context


@login_required
@require_POST
def mark_all_notifications_as_read(request):
    """Mark every unread notification belonging to the current user as read."""
    models.NotificationRecipient.objects.filter(
        user=request.user.caiduser,
        read=False,
    ).update(read=True, read_at=timezone.now())
    return redirect("caidapp:notifications")


class NotificationDetailView(LoginRequiredMixin, DetailView):
    model = models.Notification
    template_name = "caidapp/notification_detail.html"
    context_object_name = "notification"

    def get_queryset(self):
        """Restrict notification detail access to notifications addressed to the current user."""
        return super().get_queryset().filter(recipients__user=self.request.user.caiduser).distinct()

    def get(self, request, *args, **kwargs):
        """Mark the notification as read for the current recipient before rendering."""
        self.object = self.get_object()
        self.object.recipients.filter(user=request.user.caiduser, read=False).update(read=True, read_at=timezone.now())
        context = self.get_context_data(object=self.object)
        if request.GET.get("open") == "related" and context["link_url"]:
            return redirect(context["link_url"])
        return self.render_to_response(context)

    def get_context_data(self, **kwargs):
        """Expose the resolved internal link to the related record."""
        context = super().get_context_data(**kwargs)
        context["link_url"] = self.object.get_link_url()
        return context


class NotificationUpdateView(StaffRequiredMixin, UpdateView):
    model = models.Notification
    fields = ["message", "level"]
    template_name = "caidapp/generic_form.html"
    success_url = reverse_lazy("caidapp:notifications")
    title = "Update Notification"


@login_required
@record_review.reviewed_action
def remove_notification(request, pk):
    """Review and remove a notification from the member's inbox."""
    recipients = models.NotificationRecipient.objects.filter(user=request.user.caiduser)
    if request.method == "POST":
        recipients = recipients.select_for_update()
    recipient = get_object_or_404(recipients, notification_id=pk)
    notification = recipient.notification
    response = record_review.review(
        request,
        notification,
        "Remove notification",
        reverse("caidapp:notifications"),
        (recipient.pk, notification.pk, notification.message),
        [("Inbox entries", 1)],
        name=notification.message,
        detail="Only your inbox entry will be removed. Other recipients keep their copies.",
    )
    if response is not None:
        return response
    recipient.delete()
    messages.success(request, "Notification removed from your inbox.")
    return redirect("caidapp:notifications")


class WorkGroupInvitationCreateView(WorkgroupAdminRequiredMixin, CreateView):
    model = models.WorkGroupInvitation
    template_name = "caidapp/workgroup_invitation_create.html"
    form_class = forms.WorkGroupInvitationForm
    success_url = reverse_lazy("caidapp:workgroup_invitations")

    def get_form_kwargs(self):
        """Pass the current user's workgroup to the invitation form for validation."""
        kwargs = super().get_form_kwargs()
        kwargs["target_workgroup"] = self.request.user.caiduser.workgroup
        return kwargs

    @django.db.transaction.atomic
    def form_valid(self, form):
        """Set the inviter and target workgroup before saving the form."""
        form.instance.invited_by = self.request.user.caiduser
        form.instance.target_workgroup = self.request.user.caiduser.workgroup
        response = super().form_valid(form)
        models.Notification.create_for(
            message=_("You have been invited to join %(workgroup)s.")
            % {"workgroup": form.instance.target_workgroup.name},
            users=[form.instance.invited_user],
            link_url_name="caidapp:workgroup_invitation_detail",
            link_url_kwargs={"pk": form.instance.pk},
            link_label=_("View invitation"),
        )
        return response


class WorkGroupInvitationListView(WorkgroupAdminRequiredMixin, ListView):
    model = models.WorkGroupInvitation
    template_name = "caidapp/workgroup_invitations.html"
    context_object_name = "workgroup_invitations"
    paginate_by = 25
    title = "Workgroup invitations"

    def get_queryset(self):
        """List invitations sent by the current workgroup."""
        return (
            self.model.objects.filter(target_workgroup_id=self.request.user.caiduser.workgroup_id)
            .select_related("invited_user__user", "invited_by__user")
            .order_by("-created_at", "-pk")
        )


class WorkGroupInvitationForUserListView(LoginRequiredMixin, ListView):
    model = models.WorkGroupInvitation
    template_name = "caidapp/workgroup_invitations.html"
    context_object_name = "workgroup_invitations"
    paginate_by = 25
    title = "Your workgroup invitations"
    received = True

    def get_queryset(self):
        """List invitations addressed to the signed-in user."""
        return (
            self.model.objects.filter(invited_user=self.request.user.caiduser)
            .select_related("target_workgroup", "invited_by__user")
            .order_by("-created_at", "-pk")
        )


class WorkGroupInvitationDetailView(LoginRequiredMixin, DetailView):
    model = models.WorkGroupInvitation
    template_name = "caidapp/workgroup_invitation_detail.html"
    context_object_name = "workgroup_invitation"

    def get_object(self, queryset=None):
        """Allow the recipient or an administrator of the inviting workgroup to open it."""
        invitation = super().get_object(
            self.model.objects.select_related("invited_user__user", "invited_by__user", "target_workgroup")
        )
        member = self.request.user.caiduser
        is_recipient = invitation.invited_user_id == member.pk
        is_group_admin = member.workgroup_admin and member.workgroup_id == invitation.target_workgroup_id
        if not (is_recipient or is_group_admin):
            raise PermissionDenied
        return invitation

    def get_context_data(self, **kwargs):
        """Expose responses only for the recipient of a pending invitation."""
        context = super().get_context_data(**kwargs)
        is_recipient = self.object.invited_user_id == self.request.user.caiduser.pk
        context["can_respond"] = is_recipient and self.object.status == "pending"
        context["received"] = is_recipient
        return context


class WorkGroupInvitationDeclineView(LoginRequiredMixin, UpdateView):
    model = models.WorkGroupInvitation
    fields = []
    template_name = "caidapp/workgroup_invitation_confirm.html"

    title = "Decline Workgroup Invitation"
    description = "Declining closes the invitation. Your current workgroup stays the same."
    action_label = "Decline invitation"

    success_url = reverse_lazy("caidapp:workgroup_invitations_for_user")

    def get_queryset(self):
        """Limit queryset to pending invitations for the current user."""
        return models.WorkGroupInvitation.objects.filter(
            invited_user=self.request.user.caiduser,
            status="pending",
        )

    def form_valid(self, form):
        """Decline the invitation by updating its status to 'rejected'."""
        invitation = self.object

        if invitation.invited_user != self.request.user.caiduser:
            raise PermissionDenied

        invitation.status = "rejected"
        invitation.responded_at = timezone.now()
        invitation.save(update_fields=["status", "responded_at"])

        return redirect(self.get_success_url())


class WorkGroupInvitationAcceptView(LoginRequiredMixin, UpdateView):
    model = models.WorkGroupInvitation
    fields = []
    template_name = "caidapp/workgroup_invitation_confirm.html"

    title = "Accept Workgroup Invitation"
    description = "Your data will move with you. You can only join from a one-member personal workgroup."
    action_label = "Accept invitation"
    success_url = reverse_lazy("caidapp:workgroup_invitations_for_user")

    def get_queryset(self):
        """Limit queryset to pending invitations for the current user."""
        return models.WorkGroupInvitation.objects.filter(
            invited_user=self.request.user.caiduser,
            status="pending",
        )

    @django.db.transaction.atomic
    def form_valid(self, form):
        """Accept the invitation and migrate the user to the new workgroup."""
        invitation = self.object

        # 🔐 bezpečnost – ještě jednou pro jistotu
        if invitation.invited_user != self.request.user.caiduser:
            raise PermissionDenied

        # 🔥 migrace uživatele
        try:
            migrate_user_to_workgroup(
                user=invitation.invited_user,
                target_workgroup=invitation.target_workgroup,
                approved_by=invitation.invited_by,
            )
        except ValidationError as exc:
            form.add_error(None, exc)
            return self.form_invalid(form)

        invitation.status = "accepted"
        invitation.responded_at = timezone.now()
        invitation.save(update_fields=["status", "responded_at"])

        return redirect(self.get_success_url())
