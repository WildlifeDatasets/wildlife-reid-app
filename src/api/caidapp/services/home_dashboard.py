from __future__ import annotations

from typing import Any

from django.db.models import Count, Q, QuerySet
from django.db.models.functions import TruncMonth
from django.utils import timezone

from .. import models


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
    totals = _media_totals(mediafiles)
    total_mediafiles = totals["total_mediafiles"]
    verified_taxon_count = (
        mediafiles.filter(
            observations__isnull=False,
        )
        .exclude(
            observations__taxon_verified=False,
        )
        .distinct()
        .count()
    )
    identified_count = mediafiles.filter(observations__identity__isnull=False).distinct().count()

    media_type_counts = list(mediafiles.values("media_type").annotate(count=Count("id")).order_by("media_type"))
    monthly_uploads = list(
        mediafiles.annotate(month=TruncMonth("parent__uploaded_at"))
        .values("month")
        .annotate(count=Count("id"))
        .order_by("month")
    )
    return {
        "summary": {
            **totals,
            "verified_taxon_count": verified_taxon_count,
            "unverified_taxon_count": max(total_mediafiles - verified_taxon_count, 0),
            "identified_count": identified_count,
            "unidentified_count": max(total_mediafiles - identified_count, 0),
        },
        "media_type_counts": media_type_counts,
        "monthly_uploads": _serialize_monthly_rows(monthly_uploads),
        **_chart_data(mediafiles),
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
    snapshot = None
    if prefer_snapshot and not personal:
        snapshot = models.HomeDashboardSnapshot.objects.filter(workgroup=caiduser.workgroup).first()

    payload = snapshot.payload if snapshot else _chart_data(mediafiles)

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
        "media_totals": _media_totals(mediafiles),
        "home_dashboard_updated_at": snapshot.updated_at if snapshot else timezone.now(),
        "home_dashboard_source": "daily snapshot" if snapshot else "live",
        "monthly_uploads": list(months.values()),
        "top_taxa": payload["top_taxons"],
    }
