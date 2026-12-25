import logging
from collections import defaultdict
from typing import Optional

from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Case, Count, F, Q, Value, When, Window
from django.db.models.functions import RowNumber
from django.http import HttpResponse
from django.shortcuts import render
from django.urls import reverse
from django.utils import timezone

from . import models, views
from .capture_time_tasks import capture_time_status
from .models import UploadedArchive
from .permissions import can_send_taxon_archive
from .services.media_previews import static_card_preview_filter
from .upload_progress import combined_upload_progress, upload_capture_status, upload_processing_status

logger = logging.getLogger(__name__)


def prepare_upload_card_summaries(archives, caiduser):
    """Load summaries for the visible page without fetching every media file or observation."""
    archives = list(archives)
    archive_ids = [archive.pk for archive in archives]
    if not archive_ids:
        return
    counts = {
        row["parent_id"]: row
        for row in models.MediaFile.objects.filter(parent_id__in=archive_ids)
        .order_by()
        .values("parent_id")
        .annotate(
            mediafiles=Count("pk", distinct=True),
            identities=Count("observations__identity", distinct=True),
            identification_taxon=Count(
                "pk", filter=Q(observations__taxon=F("parent__taxon_for_identification")), distinct=True
            ),
            unverified=Count("pk", filter=Q(observations__taxon_verified=False), distinct=True),
        )
    }
    missing = dict(
        models.get_mediafiles_with_missing_taxon(caiduser, parent_id__in=archive_ids)
        .order_by()
        .values("parent_id")
        .annotate(total=Count("pk"))
        .values_list("parent_id", "total")
    )
    localities = defaultdict(list)
    for locality in (
        models.Locality.objects.filter(mediafiles__parent_id__in=archive_ids)
        .annotate(card_archive_id=F("mediafiles__parent_id"))
        .order_by("name")
        .distinct()
    ):
        localities[locality.card_archive_id].append(locality)
    for archive in archives:
        archive._card_counts = counts.get(archive.pk, {})
        archive._card_counts["missing"] = missing.get(archive.pk, 0)
        archive._card_localities = localities[archive.pk]
        if not archive._card_localities and archive.locality_at_upload_object_id:
            archive._card_localities = [archive.locality_at_upload_object]


def paginate_upload_archive_previews(queryset, request, *, locality=None):
    """Load one static media preview for each archive on the current page."""
    page_context = views.paginate_queryset(queryset, request)
    archives = page_context["page_obj"]
    if not archives:
        return page_context

    candidates = models.MediaFile.objects.filter(
        static_card_preview_filter(), parent_id__in=[archive.pk for archive in archives]
    )
    if locality is not None:
        candidates = candidates.filter(locality=locality)
    mediafiles = (
        candidates.annotate(
            preview_rank=Window(
                expression=RowNumber(),
                partition_by=F("parent_id"),
                order_by=[F("captured_at").asc(nulls_last=True), F("pk").asc()],
            )
        )
        .filter(preview_rank=1)
        .only("parent_id", "media_type", "static_thumbnail", "thumbnail", "preview", "image_file")
        .order_by()
    )
    previews = {mediafile.parent_id: mediafile.card_image for mediafile in mediafiles}
    for archive in archives:
        archive.check_preview = previews.get(archive.pk)
    return page_context


@login_required
def taxon_processing(request):
    """Show the same collection and task priorities as the signed-in dashboard."""
    profile = request.user.caiduser
    state = views._taxon_workflow_state(profile)
    can_annotate = profile.show_taxon_classification and profile.can_edit("taxon")
    start_annotation = can_annotate and state["missing_taxa_count"] > 0
    queues = [
        {
            "action": "annotate_missing_taxa",
            "label": "Annotate missing taxa" if start_annotation else "Missing taxa",
            "description": "Select matching observations and assign a taxon." if start_annotation else "Observations without a taxon.",
            "icon": "bi-tags",
            "count": state["missing_taxa_count"],
            "unit": "observation",
            "url": reverse("caidapp:missing_taxon_annotation") if start_annotation else None,
        },
        {
            "action": "verify_taxa",
            "label": "Verify taxa" if can_annotate else "Unverified taxa",
            "description": "Check assigned labels one taxon at a time.",
            "icon": "bi-check2-circle",
            "count": state["missing_verification_count"],
            "unit": "observation",
            "url": reverse("caidapp:verify_taxa"),
        },
        {
            "action": "check_absence",
            "label": "Confirm no detection" if can_annotate else "No detection",
            "description": "Confirm media files with no detection or find missed animals.",
            "icon": "bi-image",
            "count": state["absence_count"],
            "unit": "media file",
            "url": reverse("caidapp:missing_taxon_annotation") + "?check=absence" if can_annotate else None,
        },
    ]
    if profile.workgroup_id and profile.show_reid:
        can_send = can_send_taxon_archive(profile)
        queues.append(
            {
                "action": "send_to_identification",
                "label": "Send to identification" if can_send else "Ready for identification",
                "description": "Uploads with known or verified taxa.",
                "icon": "bi-fingerprint",
                "count": state["ready_for_identification_count"],
                "unit": "upload",
                "url": reverse("caidapp:uploads_ready_for_identification") if can_send else None,
            }
        )
    return render(
        request,
        "caidapp/taxon_processing.html",
        {
            "queues": queues,
            "next_action": state["next_action"] if can_annotate else None,
            "total_files": profile.number_of_media_files_general(),
            "archive_count": (profile.workgroup or profile).number_of_uploaded_archives(),
        },
    )


@login_required
def uploads_ready_for_identification(request):
    """List taxon uploads that can be sent to the identification workflow."""
    profile = request.user.caiduser
    workgroup = profile.workgroup
    archives = models.get_taxon_archives_ready_for_identification(profile).order_by(
        Case(When(taxon_status="TV", then=Value(0)), default=Value(1)), "-uploaded_at", "-pk"
    )
    page = Paginator(archives, 25).get_page(request.GET.get("page"))
    archives_on_page = list(page)
    archive_ids = [archive.pk for archive in archives_on_page]
    mediafiles = models.MediaFile.objects.filter(parent_id__in=archive_ids)
    counts = dict(
        mediafiles.order_by().values("parent_id").annotate(total=Count("pk")).values_list("parent_id", "total")
    )
    taxa = defaultdict(list)
    for archive_id, name in (
        models.AnimalObservation.objects.filter(
            mediafile__parent_id__in=archive_ids, is_no_detection_placeholder=False, taxon__isnull=False
        )
        .exclude(taxon__name__in=[models.TAXON_NOT_CLASSIFIED, "Nothing"])
        .values_list("mediafile__parent_id", "taxon__name")
        .order_by("mediafile__parent_id", "taxon__name")
        .distinct()
    ):
        taxa[archive_id].append(name)
    for archive in archives_on_page:
        archive.identification_media_count = counts.get(archive.pk, 0)
        archive.identification_taxa = taxa[archive.pk]

    return render(
        request,
        "caidapp/uploads_ready_for_identification.html",
        {
            "uploadedarchives": archives_on_page,
            "page_obj": page,
            "default_taxon": workgroup.default_taxon_for_identification if workgroup else None,
            "workgroup": workgroup,
            "can_send": can_send_taxon_archive(profile),
        },
    )


def _get_check_dates(
    request,
    contains_single_taxon: Optional[bool] = None,
    taxon_for_identification__isnull: Optional[bool] = None,
) -> list:
    """Get the list of unique dates for the uploaded archives."""
    filter_params = {}
    if contains_single_taxon is not None:
        filter_params = dict(contains_single_taxon=contains_single_taxon)
    elif taxon_for_identification__isnull is not None:
        filter_params = dict(taxon_for_identification__isnull=taxon_for_identification__isnull)

    uploaded_archives = UploadedArchive.objects.filter(
        **models.user_has_access_filter_params(request.user.caiduser, "owner"), **filter_params
    )

    # get the list of unique dates
    dates = uploaded_archives.values_list("locality_check_at", flat=True).distinct()
    # logger.debug(f"dates: {dates}")
    # messages.info(request, f"{dates=}")

    # get date from DateTimeField
    dates = [timezone.localtime(date).date() for date in dates if date is not None]
    # messages.info(request, f"{dates=}")
    # logger.debug(f"dates: {dates}")
    # get list of years
    # Organize into a structure by year, month, and sorted
    return dates


def _get_grouped_dates(dates) -> dict:
    """Group dates together by year and month."""
    grouped_dates = defaultdict(lambda: defaultdict(list))
    for date in sorted(set(dates), reverse=True):
        grouped_dates[date.year][date.strftime("%B")].append(date)
    # Django templates need ordinary dictionaries for the .items lookup.
    return {year: dict(months) for year, months in grouped_dates.items()}


def camera_check_controls(request):
    """Use the existing session preferences and upload access in the check browser."""
    profile = request.user.caiduser
    sort_options = {
        "-uploaded_at": "Newest uploads",
        "uploaded_at": "Oldest uploads",
        "name": "Name A–Z",
        "-name": "Name Z–A",
        "-mediafile_count": "Most media files",
        "mediafile_count": "Fewest media files",
        "-mediafile_count_with_taxon": "Most media files with target taxon",
        "mediafile_count_with_taxon": "Fewest media files with target taxon",
        "-earliest_mediafile_captured_at": "Latest first capture",
        "earliest_mediafile_captured_at": "Earliest first capture",
        "locality_at_upload": "Locality A–Z",
        "-locality_at_upload": "Locality Z–A",
    }
    if request.user.is_staff:
        sort_options.update({"-started_at": "Processing started newest", "started_at": "Processing started oldest"})
    order = views.uploaded_archive_get_order_by(request)
    return {
        "can_upload": views.user_can_use_new_upload(request.user) and profile.can_edit("other"),
        "prefer_taxon_upload": profile.show_taxon_classification,
        "sort_options": sort_options,
        "sort_order": order,
        "sort_label": sort_options.get(order, "Sort by"),
        "page_sizes": views.UPLOAD_ARCHIVE_PAGE_SIZES,
    }


@login_required
def camera_trap_check_dates_view(
    request,
    contains_single_taxon: Optional[bool] = None,
    taxon_for_identification__isnull: Optional[bool] = None,
    year: Optional[int] = None,
):
    """View for checking the dates of camera trap checks."""
    dates = _get_check_dates(request, contains_single_taxon, taxon_for_identification__isnull)
    sorted_grouped_dates = _get_grouped_dates(dates)

    # get list of years
    years = list(sorted_grouped_dates.keys())

    if (year is None) and (len(years) > 0):
        year = years[0]
    # select just one year
    if year is not None:
        sorted_grouped_dates = {year: sorted_grouped_dates[year]} if year in sorted_grouped_dates else {}

    # messages.info(request, f"Number of dates: {len(dates)}")
    # messages.info(request, f"{sorted_grouped_dates=}")

    return render(
        request,
        "caidapp/check_dates.html",
        context={
            **camera_check_controls(request),
            "grouped_dates": sorted_grouped_dates,
            "years": years,
            "selected_year": year,
        },
    )


@login_required
def camera_trap_check_date_view(
    request,
    date: Optional[str] = None,
    contains_single_taxon: Optional[bool] = None,
    taxon_for_identification__isnull: Optional[bool] = None,
) -> HttpResponse:
    """View for checking one particular date from camera checks."""
    # this is there only to get list o years. Maybe it is no necessary
    dates = _get_check_dates(request, contains_single_taxon, taxon_for_identification__isnull)
    sorted_grouped_dates = _get_grouped_dates(dates)
    # get list of years
    years = list(sorted_grouped_dates.keys())

    if date is None:
        filter = dict(locality_check_at__isnull=True)
        date = "None"
    else:
        filter = dict(locality_check_at__date=date)

    queryset = views.get_filtered_mediafiles(
        request.user,
        contains_single_taxon=contains_single_taxon,
        taxon_for_identification__isnull=taxon_for_identification__isnull,
        **filter,
    )
    page_context = paginate_upload_archive_previews(queryset, request)

    return render(
        request,
        "caidapp/uploads_species.html",
        context={
            **page_context,
            **camera_check_controls(request),
            "date": date,
            "years": years,
        },
    )


def uploadedarchive_detail(request, uploadedarchive_id: int) -> HttpResponse:
    """View for the detail of the uploaded archive."""
    if not request.user.is_authenticated:
        return HttpResponse(status=404)
    archive = views._get_uploadedarchive_for_user_or_404(request, uploadedarchive_id)
    media_count = archive.count_of_mediafiles()
    missing_taxon_count = archive.count_of_mediafiles_with_missing_taxon()
    identification_upload = archive.is_for_identification
    capture = upload_capture_status(archive, capture_time_status(archive.pk))
    status = archive.get_identification_status() if identification_upload else archive.get_status()
    processing_active, status = upload_processing_status(archive, status, capture)
    final_progress = None if processing_active else combined_upload_progress(archive, None, capture)
    collection_route, collection_title = "caidapp:uploads", "Uploads"

    preview = (
        archive.mediafile_set.filter(static_card_preview_filter())
        .only("media_type", "static_thumbnail", "thumbnail", "preview", "image_file")
        .order_by(F("captured_at").asc(nulls_last=True), "pk")
        .first()
    )
    return render(
        request,
        "caidapp/uploadedarchive_detail.html",
        {
            "uploadedarchive": archive,
            "archive_name": archive.name or archive.get_name() or "Upload",
            "collection_route": collection_route,
            "collection_title": collection_title,
            "cover": (preview.card_image if preview else None) or archive.thumbnail,
            "localities": list(archive.localities()),
            "media_count": media_count,
            "missing_taxon_count": missing_taxon_count,
            "classified_count": media_count - missing_taxon_count,
            "verified_count": archive.count_of_mediafiles_with_verified_taxon(),
            "taxon_count": archive.count_of_taxons(),
            "identity_count": archive.count_of_identities(),
            "reference_count": archive.count_of_representative_mediafiles(),
            "processing_status": status,
            "processing_active": processing_active,
            "processing_complete": bool(final_progress and final_progress["percent"] == 100),
            "status_group": "identities" if identification_upload else "species",
            "can_start_reclassification": views.can_use_staff_actions(request),
            "reclassification_status": archive.reclassification_status,
            "capture_time_status": capture,
        },
    )
