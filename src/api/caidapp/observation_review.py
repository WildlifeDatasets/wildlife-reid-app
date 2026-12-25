"""Guard observation writes against changes since the displayed review."""

import hashlib

from django.core import signing
from django.db import transaction
from django.shortcuts import render

from . import bulk_review, models


def revision(member, media, *, sequence=False, lock=False):
    """Fingerprint persisted editor inputs, including additions, removals and reassignment."""
    files = models.MediaFile.objects.for_user(member)
    if sequence and media.sequence_id:
        files = files.filter(sequence_id=media.sequence_id)
    else:
        files = files.filter(pk=media.pk)
    files = files.order_by("pk")
    observations = models.AnimalObservation.objects.filter(mediafile__in=files).order_by("pk")
    if lock:
        files = files.select_for_update(of=("self",))
        observations = observations.select_for_update(of=("self",))
    digest = hashlib.sha256()
    digest.update(repr((member.pk, member.workgroup_id, media.pk, sequence)).encode())
    for row in files.values_list(
        "pk",
        "parent_id",
        "sequence_id",
        "locality_id",
        "location",
        "captured_at",
        "note",
        "mediafile",
        "image_file",
        "original_filename",
        "updated_at",
        "updated_by_id",
    ).iterator():
        digest.update(repr(row).encode())
    for row in observations.values_list().iterator():
        digest.update(repr(row).encode())
    tags = media.tag_set.filter(owner=member).order_by("pk").values_list("pk", flat=True)
    digest.update(repr(list(tags)).encode())
    return signing.Signer(salt="caidapp.observation-editor").signature(digest.hexdigest())


def conflict(request):
    """Tell the editor that the record changed since it was opened."""
    return render(request, "caidapp/observation_conflict.html", status=409)


class EditorRevisionMixin:
    """Capture before building forms and never refresh a stale token on validation errors."""

    sequence_action = False

    def get(self, request, *args, **kwargs):
        """Record the revision the editor was opened with."""
        media = self.get_object()
        member = request.user.caiduser
        self.editor_revision = revision(member, media)
        if self.sequence_action and media.sequence_id and member.can_edit("taxon"):
            self.sequence_revision = revision(member, media, sequence=True)
        return super().get(request, *args, **kwargs)

    def get_context_data(self, **kwargs):
        """Pass the opening revisions to the template without refreshing them."""
        context = super().get_context_data(**kwargs)
        for key in ("editor_revision", "sequence_revision"):
            context[key] = getattr(self, key, self.request.POST.get(key, ""))
        return context

    @transaction.atomic
    def _checked_post(self, request, *args, **kwargs):
        media = self.get_object()
        member = request.user.caiduser
        if self.sequence_action and request.POST.get("save_set_taxon_sequence"):
            if not media.sequence_id or request.POST.get("sequence_revision") != revision(
                member, media, sequence=True, lock=True
            ):
                return conflict(request)
        if request.POST.get("editor_revision") != revision(member, media, lock=True):
            return conflict(request)
        return super().dispatch(request, *args, **kwargs)

    def dispatch(self, request, *args, **kwargs):
        """Check posted edits against the revision the editor was opened with."""
        if request.method == "POST":
            return self._checked_post(request, *args, **kwargs)
        return super().dispatch(request, *args, **kwargs)


def review_absence(request, media, observations):
    """Ask for confirmation before replacing real observations with a no-detection record."""
    labels = [(row.pk, str(row.taxon), row.identity.name if row.identity_id else None) for row in observations]
    scope = bulk_review.review_scope(request, "no-detection", labels, request.POST["editor_revision"])
    if "absence_review" in request.POST:
        if not bulk_review.confirmed(request, scope, "absence_review"):
            return conflict(request)
        return None
    return render(
        request,
        "caidapp/observation_review.html",
        {
            "media": media,
            "rows": observations,
            "absence": True,
            "fields": [
                ("editor_revision", request.POST["editor_revision"]),
                ("mark_empty_image", "1"),
                ("absence_review", bulk_review.SIGNER.sign(scope)),
            ],
        },
    )


def review_verification(request, observations, action, verify):
    """Return a review response or the exact locked IDs approved for verification."""
    eligible = models.bulk_verifiable_taxon_observations(observations).filter(taxon_verified=not verify)
    if verify and models.independent_taxon_review(request.user.caiduser):
        eligible = eligible.exclude(taxon_assigned_by=request.user.caiduser)
    rows = models.AnimalObservation.objects.filter(pk__in=eligible.order_by().values("pk")).order_by("pk")
    if "verification_review" in request.POST:
        # Follow the editor's parent-before-observation lock order.
        parents = models.MediaFile.objects.filter(pk__in=rows.order_by().values("mediafile_id"))
        list(parents.order_by("pk").select_for_update().values_list("pk", flat=True))
        rows = rows.select_for_update(of=("self",))
    rows = list(
        rows.select_related("taxon", "mediafile").only(
            "pk",
            "taxon__name",
            "mediafile__original_filename",
            "taxon_verified",
            "updated_at",
            "bbox_x_center",
            "bbox_y_center",
            "bbox_width",
            "bbox_height",
        )
    )
    scope = bulk_review.review_scope(
        request,
        (action, verify),
        (),
        [
            (
                row.pk,
                row.mediafile_id,
                row.taxon_id,
                row.taxon.name,
                row.taxon_verified,
                row.updated_at,
                row.mediafile.original_filename,
                row.bbox_x_center,
                row.bbox_y_center,
                row.bbox_width,
                row.bbox_height,
            )
            for row in rows
        ],
    )
    if "verification_review" in request.POST:
        if not bulk_review.confirmed(request, scope, "verification_review"):
            return conflict(request), []
        return None, [row.pk for row in rows]
    if not rows:
        return None, []
    fields = list(bulk_review.selection_fields(request.POST))
    for key in ("selected_taxon_observation_ids", "taxon_verified"):
        fields.extend((key, value) for value in request.POST.getlist(key))
    fields.extend([(action, request.POST[action]), ("verification_review", bulk_review.SIGNER.sign(scope))])
    return (
        render(
            request,
            "caidapp/observation_review.html",
            {
                "rows": rows,
                "fields": fields,
                "verb": "Verify" if verify else "Reopen",
                "verify": verify,
                "file_count": len({row.mediafile_id for row in rows}),
            },
        ),
        [],
    )
