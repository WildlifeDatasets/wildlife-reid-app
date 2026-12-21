from __future__ import annotations

from collections import Counter
from typing import Any

from django.db.models import Count, Q, QuerySet
from django.db.models.functions import TruncMonth
from django.utils import timezone

from .. import models
from ..permissions import user_can_use_new_upload


def _scope_mediafiles_queryset(caiduser: models.CaIDUser, personal: bool) -> QuerySet[models.MediaFile]:
    """Return mediafiles visible on the home dashboard for one user."""
    if caiduser.workgroup and not personal:
        return models.MediaFile.objects.filter(parent__owner__workgroup=caiduser.workgroup)
    return models.MediaFile.objects.filter(parent__owner=caiduser)


def _serialize_monthly_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized = []
    for row in rows:
        month = row.get("month")
        serialized.append(
            {
                **row,
                "month": month.isoformat() if month else None,
            }
        )
    return serialized


def _media_totals(mediafiles: QuerySet[models.MediaFile]) -> dict[str, int]:
    return mediafiles.aggregate(
        total_mediafiles=Count("pk"),
        images_count=Count("pk", filter=Q(media_type="image")),
        videos_count=Count("pk", filter=Q(media_type="video")),
    )


def _chart_data(mediafiles: QuerySet[models.MediaFile]) -> dict[str, Any]:
    monthly_by_type = list(
        mediafiles.annotate(month=TruncMonth("parent__uploaded_at"))
        .values("month", "media_type")
        .annotate(count=Count("id"))
        .order_by("month", "media_type")
    )
    top_taxons = list(
        models.AnimalObservation.objects.filter(
            mediafile_id__in=mediafiles.values("pk"), is_no_detection_placeholder=False, taxon__isnull=False
        )
        .exclude(
            Q(taxon__name="Animalia", taxon_verified=False) | Q(taxon__name="Not classified") | Q(taxon__name="Nothing")
        )
        .values("taxon__name")
        .annotate(count=Count("mediafile_id", distinct=True))
        .order_by("-count", "taxon__name")[:12]
    )

    return {"monthly_by_type": _serialize_monthly_rows(monthly_by_type), "top_taxons": top_taxons}


def build_home_dashboard_payload(mediafiles: QuerySet[models.MediaFile]) -> dict[str, Any]:
    """Build a serializable snapshot payload for the home dashboard."""
    charts = _chart_data(mediafiles)
    counts = Counter()
    for row in charts["monthly_by_type"]:
        counts[row["media_type"]] += row["count"]
    return {
        "summary": {
            "total_mediafiles": sum(counts.values()),
            "images_count": counts["image"],
            "videos_count": counts["video"],
        },
        **charts,
    }


def refresh_workgroup_home_dashboard_snapshot(workgroup: models.WorkGroup) -> models.HomeDashboardSnapshot:
    """Recompute and persist a home dashboard snapshot for one workgroup."""
    mediafiles = models.MediaFile.objects.filter(parent__owner__workgroup=workgroup)
    payload = build_home_dashboard_payload(mediafiles)
    snapshot, _ = models.HomeDashboardSnapshot.objects.update_or_create(
        workgroup=workgroup,
        defaults={"payload": payload},
    )
    return snapshot


def render_home_dashboard_context(
    caiduser: models.CaIDUser,
    *,
    personal: bool = False,
    prefer_snapshot: bool = True,
) -> dict[str, Any]:
    """Keep live totals separate from the workgroup's daily chart snapshot."""
    personal = personal or not caiduser.workgroup_id
    owner = caiduser if personal else caiduser.workgroup
    mediafiles = _scope_mediafiles_queryset(caiduser, personal)
    media_totals = _media_totals(mediafiles)
    snapshot = None
    if prefer_snapshot and not personal:
        snapshot = models.HomeDashboardSnapshot.objects.filter(workgroup=caiduser.workgroup).first()

    if snapshot:
        payload = snapshot.payload
    elif media_totals["total_mediafiles"]:
        payload = _chart_data(mediafiles)
    else:
        payload = {"monthly_by_type": [], "top_taxons": []}

    # A missing type for a given month means zero files of that type.
    months = {}
    for row in payload["monthly_by_type"]:
        if row["month"] and row["media_type"] in ("image", "video"):
            month = row["month"][:7]
            counts = months.setdefault(month, {"month": month, "image": 0, "video": 0})
            counts[row["media_type"]] += row["count"]

    return {
        "personal_scope": personal,
        "archive_count": owner.number_of_uploaded_archives(),
        "media_totals": media_totals,
        "home_dashboard_updated_at": snapshot.updated_at if snapshot else timezone.now(),
        "home_dashboard_source": "daily snapshot" if snapshot else "live",
        "monthly_uploads": list(months.values()),
        "top_taxa": payload["top_taxons"],
    }


def getting_started(profile: models.CaIDUser, *, personal: bool, path: str | None = None) -> dict[str, Any]:
    """Use the dashboard scope for collection milestones and the account for exports."""
    collection = _scope_mediafiles_queryset(profile, personal)
    can_classify = profile.show_taxon_classification and profile.can_edit("taxon")
    can_identify = bool(profile.show_reid and profile.workgroup_id and profile.can_edit("identity"))
    choose_path = can_classify and can_identify
    if choose_path:
        if path not in {"single", "mixed"}:
            # Follow the member's latest upload even when colleagues use a different workflow.
            latest = (
                models.UploadedArchive.objects.filter(owner=profile)
                .order_by("-uploaded_at", "-pk")
                .values_list("contains_single_taxon", flat=True)
                .first()
            )
            if latest is None:
                latest = not collection.filter(parent__contains_single_taxon=False).exists()
            path = "single" if latest else "mixed"
        collection = collection.filter(parent__contains_single_taxon=path == "single")
    else:
        path = None
    files = collection.filter(parent__import_finished=True)
    observations = models.AnimalObservation.objects.filter(mediafile__in=files)
    steps = []

    def step(label, route, done):
        steps.append({"label": label, "route": f"caidapp:{route}", "done": done})

    if user_can_use_new_upload(profile.user):
        step("Upload media", "new_upload", collection.filter(parent__owner=profile).exists())
    if can_classify and path != "single":
        ready = models.taxon_review_ready_mediafiles(collection)
        processed = ready.exists()
        step("Finish taxon processing", "taxon_processing", processed)
        verified = models.AnimalObservation.objects.filter(mediafile__in=ready, taxon_verified=True).exists()
        step("Verify a taxon or confirm an empty capture", "taxon_processing", verified)
    if can_identify:
        identified = observations.filter(is_no_detection_placeholder=False, identity__owner_workgroup=profile.workgroup)
        step("Identify an individual", "dash_identities", identified.exists())
    step("Export observations as CSV or XLSX", "observations", profile.exported_observation_metadata)
    return {
        "steps": steps,
        "completed": sum(step["done"] for step in steps),
        "path": path,
        "upload_target": {"single": "identification", "mixed": "taxon_processing"}.get(path),
    }
