import logging
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Union

import Levenshtein
import pandas as pd

# from torch.serialization import locality_tag
import plotly.graph_objects as go
from caidapp.model_tools import remove_diacritics
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db import transaction
from django.db.models import Count, OuterRef, Q, QuerySet, Subquery
from django.db.models.functions import Coalesce
from django.http import Http404, HttpResponseNotAllowed
from django.shortcuts import HttpResponse, get_object_or_404, redirect, render
from django.urls import reverse_lazy
from django.views.generic import ListView

from . import forms, model_tools, models, record_review, views_general
from .filters import LocalityFilter
from .forms import LocalityForm
from .model_extra import prepare_dataframe_for_uploads_in_one_locality, user_has_rw_acces_to_uploadedarchive
from .models import Locality, MediaFile, UploadedArchive, user_has_access_filter_params
from .views_tools import add_querystring_to_context, catalog_return_url

logger = logging.getLogger("app")


def _spreadsheet_cell_requests_clear(value) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().upper() == forms.SPREADSHEET_CLEAR_TOKEN.upper()


@login_required
@record_review.reviewed_action
def delete_locality(request, locality_id):
    """Review and delete a locality while keeping its media files and uploads."""
    localities = Locality.objects.filter(**user_has_access_filter_params(request.user.caiduser, "owner"))
    locality = get_object_or_404(record_review.writable(request, localities), pk=locality_id)
    media = record_review.rows(request, locality.mediafiles.all(), "original_filename")
    uploads = UploadedArchive.objects.filter(locality_at_upload_object=locality)
    links = record_review.rows(request, uploads, "name", "locality_at_upload")
    response = record_review.review(
        request,
        locality,
        "Delete locality",
        reverse_lazy("caidapp:update_locality", args=[locality.pk]),
        (
            locality.pk,
            locality.name,
            locality.visible_name,
            locality.note,
            str(locality.location),
            locality.area_id,
            media,
            links,
        ),
        [("Media file links", len(media)), ("Upload links", len(links))],
        name=locality.name,
        files=media,
        uploads=links,
        detail=(
            "You are about to delete locality data, including notes and coordinates. "
            "Media files, observations and uploads stay intact. Their links to this locality will be cleared."
        ),
    )
    if response is not None:
        return response
    uploads.update(locality_at_upload_object=None, locality_at_upload="")
    locality.delete()
    request.session.pop("merge_localities_suggestions", None)
    messages.success(request, "Locality deleted. Media files and uploads were kept.")
    return redirect("caidapp:localities")


def update_locality(request, locality_id=None):
    """Show and create or update location."""
    # TODO turn into generic view class
    if locality_id is None:
        locality = Locality.new_for_owner(request.user.caiduser)
    else:
        locality = get_object_or_404(
            Locality,
            pk=locality_id,
            **user_has_access_filter_params(request.user.caiduser, "owner"),
        )
    if request.method == "POST":
        form = LocalityForm(request.POST, instance=locality)
        if form.is_valid():
            locality = form.save(commit=False)
            with transaction.atomic():
                if locality.location:
                    locality.set_location_from_str(locality.location)
                else:
                    locality.save()
            next_url = catalog_return_url(request)
            if next_url:
                return redirect(next_url)
            return redirect("caidapp:localities")
    else:
        form = LocalityForm(instance=locality)

    if locality_id is None:
        delete_button_url = None
    else:
        delete_button_url = reverse_lazy("caidapp:delete_locality", kwargs={"locality_id": locality_id})

    return render(
        request,
        "caidapp/update_locality_form.html",
        {
            "form": form,
            "headline": "Locality",
            "button": "Save",
            "locality": locality,
            "cancel_button_url": catalog_return_url(request) or reverse_lazy("caidapp:localities"),
            "delete_button_url": delete_button_url,
            "observations_url": (
                f"{reverse_lazy('caidapp:observations')}?locality={locality.id}" if locality_id is not None else None
            ),
            "sequences_url": (
                f"{reverse_lazy('caidapp:sequences')}?locality_hash={locality.hash}"
                if locality_id is not None
                else None
            ),
        },
    )


# def manage_localities(request):
#     """Add new locality or update names of localities."""
#     LocalityFormSet = modelformset_factory(Locality, fields=("name",), can_delete=False, can_order=False)
#     params = user_has_access_filter_params(request.user.caiduser, "owner")
#     formset = LocalityFormSet(queryset=Locality.objects.filter(**params))
#
#     if request.method == "POST":
#         form = LocalityFormSet(request.POST)
#         if form.is_valid():
#             form.save()
#     else:
#         form = formset
#
#     return render(
#         request,
#         "caidapp/manage_localities.html",
#         {
#             "page_obj": form,
#         },
#     )
#


@transaction.atomic
def _set_localities_to_mediafiles_of_uploadedarchive(request, uploaded_archive: UploadedArchive, locality: Locality):
    """Set locality to mediafiles of uploaded archive."""
    if not user_has_rw_acces_to_uploadedarchive(request.user.caiduser, uploaded_archive):
        return HttpResponseNotAllowed("Not allowed to edit this uploaded archive.")
    mediafiles = uploaded_archive.mediafile_set.all()
    for mediafile in mediafiles:
        mediafile.locality = locality
        mediafile.save()


def export_localities_view(request):
    """Export localities."""
    localities = Locality.objects.filter(**user_has_access_filter_params(request.user.caiduser, "owner"))
    df = pd.DataFrame.from_records(localities.values())[["id", "name", "location"]]
    return views_general.csv_response(df, "localities")


def export_localities_view_xls(request):
    """Export localities."""
    localities = Locality.objects.filter(**user_has_access_filter_params(request.user.caiduser, "owner"))
    df = pd.DataFrame.from_records(localities.values())[["id", "name", "location"]]

    return views_general.excel_response(df, "localities")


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


@login_required
def import_localities_view(request):
    """Import localities."""
    logger.debug(f"Importing localities, method {request.method}")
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
            }

            if file_ext == ".xlsx":
                df = pd.read_excel(BytesIO(file_content))
                df.rename(columns=rename_columns, inplace=True)
            elif file_ext == ".csv":
                df = pd.read_csv(BytesIO(file_content))
                df.rename(columns=rename_columns, inplace=True)
            else:
                return HttpResponse("Only .xlsx and .csv files are supported.")

            for index, row in df.iterrows():
                row = row.to_dict()
                locality = None
                locality_id = _spreadsheet_row_id(row.get("id"))
                if locality_id is not None:
                    locality = Locality.objects.filter(
                        id=locality_id,
                        **user_has_access_filter_params(request.user.caiduser, "owner"),
                    ).first()
                if locality is None:
                    locality = models.get_locality(request.user.caiduser, row["name"])
                locality.name = row["name"]
                if "location" in df.keys():
                    if _spreadsheet_cell_requests_clear(row.get("location")):
                        locality.location = None
                    elif _spreadsheet_cell_has_value(row.get("location")):
                        locality.set_location_from_str(row["location"])
                elif "latitude" in df.keys() and "longitude" in df.keys():
                    if _spreadsheet_cell_requests_clear(row.get("latitude")) and _spreadsheet_cell_requests_clear(
                        row.get("longitude")
                    ):
                        locality.location = None
                    elif _spreadsheet_cell_has_value(row.get("latitude")) and _spreadsheet_cell_has_value(
                        row.get("longitude")
                    ):
                        locality.set_location(row["latitude"], row["longitude"])
                if locality.owner is None:
                    locality.owner = request.user.caiduser
                locality.save()
            return redirect("caidapp:localities")
    else:
        form = forms.SpreadsheetFileImportForm()
    return render(
        request,
        "caidapp/spreadsheet_import.html",
        {
            "form": form,
            "headline": "Import localities",
            "import_kind": "localities",
            "return_url": reverse_lazy("caidapp:localities"),
            "return_label": "Localities",
            "clear_token": forms.SPREADSHEET_CLEAR_TOKEN,
        },
    )


def _locality_check_archives(request, locality_hash):
    """Resolve the locality and archive membership in the current collection."""
    scope = user_has_access_filter_params(request.user.caiduser, "owner")
    locality = get_object_or_404(Locality, hash=locality_hash, **scope)
    archive_ids = MediaFile.objects.filter(locality=locality).values("parent_id")
    return locality, UploadedArchive.objects.filter(pk__in=archive_ids, **scope)


@login_required
def uploads_of_locality(request, locality_hash):
    """Browse the camera trap checks that contain media files from the locality."""
    from .views_uploads import camera_check_controls, paginate_upload_archive_previews

    locality, archives = _locality_check_archives(request, locality_hash)
    return render(
        request,
        "caidapp/uploads_species.html",
        {
            **paginate_upload_archive_previews(archives, request, locality=locality),
            **camera_check_controls(request),
            "check_locality": locality,
        },
    )


@login_required
def download_records_from_locality_csv_view(request, locality_hash):
    """Download records from location."""
    _, archives = _locality_check_archives(request, locality_hash)
    df = prepare_dataframe_for_uploads_in_one_locality(archives)
    response = HttpResponse(df.to_csv(encoding="utf-8"), content_type="text/csv")
    response["Content-Disposition"] = "attachment; filename=location_checks.csv"
    return response


@login_required
def download_records_from_locality_xls_view(request, locality_hash):
    """Download records from location."""
    _, archives = _locality_check_archives(request, locality_hash)
    df = prepare_dataframe_for_uploads_in_one_locality(archives)
    df = model_tools.convert_datetime_to_naive(df)

    # Create a BytesIO buffer to save the Excel file
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Location Checks")

    # Rewind the buffer
    output.seek(0)

    response = HttpResponse(output, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    response["Content-Disposition"] = "attachment; filename=location_checks.xlsx"
    return response


def create_map_from_mediafiles(mediafiles: Union[QuerySet, List[MediaFile]]):
    """Create dataframe from mediafiles."""
    # create dataframe
    logger.debug(f"creating map for media files: {mediafiles=}")

    queryset_list = list(mediafiles.values("id", "locality__name", "locality__location"))
    df = pd.DataFrame.from_records(queryset_list)
    logger.debug(f"{list(df.keys())}")
    logger.debug(f"{df.shape=}")
    data = []
    for mediafile in mediafiles:
        if mediafile.locality and mediafile.locality.location and mediafile.locality.location.count(",") == 1:
            taxon = mediafile.taxon_from_observations
            row = {
                "id": mediafile.id,
                "taxon": taxon.name if taxon else None,
                "taxon_id": taxon.id if taxon else None,
                "captured_at": mediafile.captured_at if mediafile.captured_at else None,
                "locality": mediafile.locality.name if mediafile.locality else None,
                "locality__location": (mediafile.locality.location if mediafile.locality.location else None),
            }
            data.append(row)

    df2 = pd.DataFrame.from_records(data)
    if "locality__location" not in df2.keys():
        return None
    df2[["lat", "lon"]] = df2["locality__location"].str.split(",", expand=True)
    df2["lat"] = df2["lat"].astype(float)
    df2["lon"] = df2["lon"].astype(float)
    df2 = df2.sort_values("captured_at")

    # Assign colors based on sequence
    df2["color"] = pd.cut(df2.index, bins=len(df2), labels=range(len(df2)), include_lowest=True)
    # step_r = 255 / len(df2)
    # step_g = 155 / len(df2)
    # step_b = 105 / len(df2)

    logger.debug(f"{list(df2.keys())}")
    # if len(df2) > 10:
    #     logger.debug(f"{df2.sample(10).to_dict()=}")
    # else:
    #     logger.debug(f"{df2.to_dict()=}")

    # Calculate the range of your data to set the zoom level
    lat_range = df2["lat"].max() - df2["lat"].min()
    lon_range = df2["lon"].max() - df2["lon"].min()

    # Set an appropriate zoom level based on the maximum range
    max_range = max(lat_range, lon_range)
    # zoom = 0  # Set a default zoom level
    if max_range < 10:
        zoom = 6
    elif max_range < 30:
        zoom = 5
    elif max_range < 60:
        zoom = 4
    else:
        zoom = 3  # For larger ranges, set a smaller zoom level

    # fig = go.Figure(go.Densitymapbox(lat=df2.lat, lon=df2.lon, radius=10, showscale=False))
    # fig.update_layout(
    #     mapbox_style="open-street-map",
    #     mapbox_center_lon=df2.lon.unique().mean(),
    #     mapbox_center_lat=df2.lat.unique().mean(),
    #     mapbox_zoom=zoom,
    # )
    #
    # fig.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=300)

    # Create the base map
    fig = go.Figure()

    # Add a density map for points
    fig.add_trace(
        go.Densitymapbox(
            lat=df2.lat,
            lon=df2.lon,
            radius=10,
            showscale=False,
            name="Density Map",
        )
    )

    # Add a Scattermapbox trace to connect points with lines
    fig.add_trace(
        go.Scattermapbox(
            lat=df2.lat,
            lon=df2.lon,
            mode="lines+markers",  # Shows both lines and markers
            marker=dict(size=7),  # Adjust marker size
            # line=dict(width=2, color=[color_scale[i] for i in range(len(df2))]),  # Adjust line style
            line=dict(width=2, color="blue"),  # Adjust line style
            name="Path",  # Legend label
            visible=True,  # Default visibility
        )
    )

    # Add arrow for last segment
    if len(df2) > 1:
        fig.add_trace(
            go.Scattermapbox(
                lat=df2.lat.iloc[-2:],  # Last two points
                lon=df2.lon.iloc[-2:],
                mode="lines+markers",
                line=dict(width=3, color="red"),  # Arrow color
                marker=dict(size=10, symbol="arrow-bar"),  # Arrowhead
                name="Last Segment",
            )
        )

    # Update layout with map style and center
    fig.update_layout(
        mapbox_style="open-street-map",
        mapbox_center_lon=df2.lon.mean(),
        mapbox_center_lat=df2.lat.mean(),
        mapbox_zoom=zoom,
        margin={"r": 0, "t": 10, "l": 0, "b": 30},
        height=500,
        showlegend=True,
        legend=dict(
            orientation="h",  # Horizontal orientation
            yanchor="top",  # Align to the top of the legend
            y=-0.1,  # Place below the map (negative value for outside the map area)
            xanchor="center",  # Center align horizontally
            x=0.5,  # Position at the center
        ),
    )

    map_html = fig.to_html()
    return map_html


# @login_required
# def localities_view(request):
#     """List of localities."""
#     localities = get_all_relevant_localities(request)
#     order_by = views_general.get_order_by_anything(request, "identities")
#     localities = localities.order_by(order_by)
#     logger.debug(f"{len(localities)=}")
#
#
#
#     return render(request, "caidapp/localities.html", {"localities": localities})


class LocalityListView(LoginRequiredMixin, ListView):
    model = Locality
    # template_name = "caidapp/generic_list_cards.html"
    template_name = "caidapp/localities.html"
    context_object_name = "localities"
    paginate_by = 8
    title = "Localities"

    # order by

    # paginate_by = views_general.get_item_number_anything(request, "localities")
    def get_template_names(self):
        """Get template names based on view type."""
        view_type = self.request.GET.get("view", "cards")
        if view_type == "cards":
            return ["caidapp/localities.html"]
        else:
            return ["caidapp/localities_list.html"]

    def get_queryset(self):
        """Get queryset with applied filters and ordering."""
        # params = user_has_access_filter_params(self.request.user.caiduser, "owner")
        self.paginate_by = views_general.get_item_number_anything(self.request, "localities")
        # Separate counts avoid multiplying media files by checks in a join.
        files = MediaFile.objects.filter(locality_id=OuterRef("pk"))
        checks = UploadedArchive.objects.filter(locality_at_upload_object_id=OuterRef("pk"))
        objects = (
            Locality.objects.filter(**user_has_access_filter_params(self.request.user.caiduser, "owner"))
            .select_related("area")
            .annotate(
                mediafile_count=Coalesce(
                    Subquery(files.order_by().values("locality_id").annotate(n=Count("*")).values("n")), 0
                ),
                check_count=Coalesce(
                    Subquery(
                        checks.order_by().values("locality_at_upload_object_id").annotate(n=Count("*")).values("n")
                    ),
                    0,
                ),
                preview_id=Subquery(
                    MediaFile.objects.card_candidates().filter(locality_id=OuterRef("pk")).values("pk")[:1]
                ),
            )
            .order_by("name", "pk")
        )
        self.filterset = LocalityFilter(self.request.GET, queryset=objects)
        qs = self.filterset.qs
        # objects = Locality.objects.filter(**params)
        sort, direction = views_general.get_order_by_anything(self.request, "localities")

        if sort == "mediafile_count" or sort in [f.name for f in self.model._meta.fields]:
            qs = qs.order_by(f"-{sort}" if direction == "desc" else sort, "pk")
        return qs

    def get_detail_url_name(self):
        """Get detail url name."""
        return "caidapp:generic_locality_detail"

    # extend context
    def get_context_data(self, **kwargs):
        """Extend context data."""
        context = super().get_context_data(**kwargs)
        # context["headline"] = "Localities"
        # context["filter_form"] = self.filterset.form
        context["can_edit_localities"] = self.request.user.caiduser.can_edit("other")
        MediaFile.objects.load_collection_previews(context["localities"])
        context["locality_page_sizes"] = (6, 12, 24, 48, 96)
        context["filter"] = self.filterset
        context = add_querystring_to_context(self.request, context)
        # query_params = self.request.GET.copy()
        context["list_display"] = [
            "name",
            "area",
        ]
        # query_params.pop('page', None)
        # context['query_string'] = query_params.urlencode()
        # context['object_detail_url'] = 'shift-report-detail'
        # context['object_update_url'] = 'shift-report-update'
        context["object_update_url"] = "caidapp:update_locality"
        # context['object_delete_url'] = 'caidapp:delete_locality'
        # context['object_delete_url'] = 'shift-report-delete'
        # context['object_create_url'] = 'shift-report-create'
        return context


def suggest_merge_localities(request):
    """Suggest merging localities."""
    suggestions = []
    all_localities = Locality.objects.filter(**user_has_access_filter_params(request.user.caiduser, "owner"))
    len_all_localities = len(all_localities)
    for i, locality1 in enumerate(all_localities):
        # other_localities = all_localities.exclude(id=locality1.id)
        # for locality2 in other_localities:
        for j in range(i + 1, len_all_localities):
            locality2 = all_localities[j]
            if locality1 == locality2:
                continue
            locality1_name = remove_diacritics(locality1.name)
            locality2_name = remove_diacritics(locality2.name)
            distance = Levenshtein.distance(locality1_name, locality2_name)

            if distance < (len(locality1_name) / 4.0 + len(locality2_name) / 4.0):
                # count media files of locality
                count_media_files_locality1 = locality1.mediafiles.count()
                count_media_files_locality2 = locality2.mediafiles.count()

                if count_media_files_locality1 < count_media_files_locality2:
                    locality_a = locality1
                    locality_b = locality2
                else:
                    locality_a = locality2
                    locality_b = locality1

                suggestions.append((locality_a, locality_b, distance))
        # sort by distance and if the distance is the same, then the longest name first
    suggestions.sort(key=lambda x: (x[2], -len(x[1].name)))  # Sort by distance
    # suggestions.sort(key=lambda x: (x[2], len(x[1])))  # Sort by distance
    request.session["merge_localities_suggestions"] = [(loc_a.id, loc_b.id, dist) for loc_a, loc_b, dist in suggestions]


@login_required
def refresh_merge_localities_suggestions(request):
    """Refresh merge localities suggestions."""
    suggest_merge_localities(request)
    # go back to the previous page
    return redirect("caidapp:suggest_merge_localities")


@login_required
def suggest_merge_localities_view(request):
    """Suggest merging localities."""
    member = request.user.caiduser
    if "merge_localities_suggestions" not in request.session:
        suggest_merge_localities(request)
    pairs = request.session["merge_localities_suggestions"]
    ids = {pk for first, second, _ in pairs for pk in (first, second)}
    localities = Locality.objects.filter(**user_has_access_filter_params(member, "owner")).in_bulk(ids)
    suggestions = [
        (localities[first], localities[second], distance)
        for first, second, distance in pairs
        if first in localities and second in localities
    ]
    return render(
        request,
        "caidapp/suggest_merge_localities.html",
        {
            "suggestions": suggestions,
            "can_merge": member.can_edit("other"),
        },
    )


@login_required
@record_review.reviewed_action
def merge_localities_view(request, locality_from_id, locality_to_id):
    """Move links and preserve source metadata before deleting the source."""
    if locality_from_id == locality_to_id:
        messages.error(request, "Choose two different localities.")
        return redirect("caidapp:suggest_merge_localities")
    localities = Locality.objects.filter(**user_has_access_filter_params(request.user.caiduser, "owner"))
    pair = record_review.writable(request, localities).filter(pk__in=[locality_from_id, locality_to_id]).order_by("pk")
    by_id = {loc.pk: loc for loc in pair}
    if len(by_id) != 2:
        raise Http404
    source, target = by_id[locality_from_id], by_id[locality_to_id]
    files = MediaFile.objects.filter(locality=source)
    uploads = UploadedArchive.objects.filter(locality_at_upload_object=source)
    if request.method == "POST":
        list(
            UploadedArchive.objects.select_for_update()
            .filter(Q(pk__in=files.values("parent_id")) | Q(locality_at_upload_object=source))
            .order_by("pk")
        )
    media = record_review.rows(request, files, "original_filename")
    links = record_review.rows(request, uploads, "name", "locality_at_upload")
    metadata = [
        (loc.pk, loc.name, loc.visible_name, loc.note, str(loc.location), loc.area_id, loc.preserve_exact_coordinates)
        for loc in (source, target)
    ]
    parts = [target.note, f"Merged from {source.name} (#{source.pk})", source.note]
    detail = "Both notes are kept."
    if source.location and target.location:
        parts.append(f"Source coordinates: {source.location}")
        detail += " Destination coordinates stay in place. Source coordinates are saved in the notes."
    elif source.location:
        target.location = source.location
        target.preserve_exact_coordinates = source.preserve_exact_coordinates
        detail += " Source coordinates and precision settings will be used."
    if source.area_id and target.area_id and source.area_id != target.area_id:
        parts.append(f"Source area: {source.area} (#{source.area_id})")
        detail += " The destination area stays in place. The source area is saved in the notes."
    elif source.area_id and not target.area_id:
        target.area_id = source.area_id
        detail += " The source area will be used."
    target.note = "\n\n".join(part for part in parts if part)
    response = record_review.review(
        request,
        source,
        "Merge localities",
        reverse_lazy("caidapp:suggest_merge_localities"),
        (metadata, media, links, target.note),
        [("Media files", len(media)), ("Uploads", len(links))],
        name=source.name,
        destination=target,
        detail=detail,
        notes=target.note,
        files=media,
        uploads=links,
    )
    if response is not None:
        return response
    from .services.sequences import schedule_upload_sequences

    affected_uploads = list(files.order_by().values_list("parent_id", flat=True).distinct())
    target.save(update_fields=["note", "location", "preserve_exact_coordinates", "area"])
    files.update(locality=target)
    uploads.update(locality_at_upload_object=target, locality_at_upload=target.name)
    source.delete()
    for upload_id in affected_uploads:
        schedule_upload_sequences(upload_id)
    request.session.pop("merge_localities_suggestions", None)
    messages.success(
        request, f"Merged into locality #{target.pk}. Moved {len(media)} media files and {len(links)} upload links."
    )
    return redirect("caidapp:suggest_merge_localities")
