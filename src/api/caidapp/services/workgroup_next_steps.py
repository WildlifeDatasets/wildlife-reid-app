from dataclasses import dataclass
from datetime import datetime

from django.db.models import Count, Q
from django.urls import reverse

from .. import models


@dataclass(frozen=True)
class NextStepCandidate:
    code: str
    priority: int
    text: str
    url: str
    updated_at: datetime | None = None
    source: str = "live"


def build_next_steps(
    workgroup: models.WorkGroup | None, *, has_pending_manual_identification: bool | None = None
) -> list[NextStepCandidate]:
    """Build a prioritized list of next-step suggestions for a workgroup."""
    if workgroup is None:
        return []

    candidates: list[NextStepCandidate] = []

    has_uploads = models.UploadedArchive.objects.filter(owner__workgroup=workgroup).exists()
    if not has_uploads:
        candidates.append(
            NextStepCandidate(
                code="no_uploads",
                priority=10,
                text="Upload media files to start building the identification database.",
                url=reverse("caidapp:new_upload"),
            )
        )

    if has_uploads and has_pending_manual_identification is None:
        has_pending_manual_identification = models.filter_mediafiles_with_missing_identity(
            models.MediaFile.objects.filter(parent__owner__workgroup=workgroup), workgroup
        ).exists()
    if has_pending_manual_identification:
        candidates.append(
            NextStepCandidate(
                code="manual_identification",
                priority=15,
                text="Assign identities manually to the uploaded identification media files.",
                url=reverse("caidapp:manual_identification"),
            )
        )

    identities = (
        models.IndividualIdentity.objects.filter(owner_workgroup=workgroup)
        .exclude(name="nan")
        .annotate(
            mediafile_count=Count("animalobservation__mediafile", distinct=True),
            representative_mediafile_count=Count(
                "animalobservation__mediafile",
                filter=Q(animalobservation__identity_is_representative=True),
                distinct=True,
            ),
        )
        .select_related("owner_workgroup")
        .only("id", "name", "code", "owner_workgroup", "owner_workgroup__identity_code_regex")
        .order_by("name", "pk")
    )
    has_identities = False
    without_mediafiles = 0
    without_representatives = 0
    first_without_representative = None
    code_suggestion_count = 0
    for identity in identities.iterator():
        has_identities = True
        if not identity.mediafile_count:
            without_mediafiles += 1
        elif not identity.representative_mediafile_count:
            without_representatives += 1
            if first_without_representative is None:
                first_without_representative = identity.pk
        suggested_code = identity.suggested_code_from_name()
        if suggested_code and identity.code != suggested_code:
            code_suggestion_count += 1

    if not has_identities:
        candidates.append(
            NextStepCandidate(
                code="no_identities",
                priority=20,
                text="Create the first identity or upload identified media files.",
                url=reverse("caidapp:new_upload"),
            )
        )
        return sorted(candidates, key=lambda item: item.priority)

    if without_mediafiles:
        candidates.append(
            NextStepCandidate(
                code="identities_without_mediafiles",
                priority=30,
                text=f"{without_mediafiles} identities do not have any media files assigned yet.",
                url=reverse("caidapp:individual_identities"),
            )
        )

    if without_representatives:
        candidates.append(
            NextStepCandidate(
                code="identities_without_representatives",
                priority=40,
                text=f"{without_representatives} identities do not have a representative media file.",
                url=reverse("caidapp:individual_identity_mediafiles", args=[first_without_representative]),
            )
        )

    if code_suggestion_count > 0:
        candidates.append(
            NextStepCandidate(
                code="identity_code_suggestions_available",
                priority=50,
                text=f"{code_suggestion_count} identities contain a code that can be extracted from the name.",
                url=reverse("caidapp:show_identity_code_suggestions"),
            )
        )

    latest_merge_suggestions = (
        models.MergeIdentitySuggestionResult.objects.filter(workgroup=workgroup).order_by("-created_at").first()
    )
    if latest_merge_suggestions and latest_merge_suggestions.suggestions:
        candidates.append(
            NextStepCandidate(
                code="merge_suggestions_available",
                priority=60,
                text=f"{len(latest_merge_suggestions.suggestions)} identity merge suggestions are available.",
                url=reverse("caidapp:suggest_merge_identities"),
                updated_at=latest_merge_suggestions.created_at,
                source="async",
            )
        )

    return sorted(candidates, key=lambda item: item.priority)
