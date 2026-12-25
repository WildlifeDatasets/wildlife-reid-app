from django.db.models import Count, F, OuterRef, Subquery
from django.db.models.functions import Lower

from ..models import AnimalObservation, MediaFile, Taxon, user_has_access_filter_params
from .media_previews import static_card_preview_filter

TAXON_SORTS = {
    "name_asc": ("Name A–Z", (Lower("name").asc(), "pk")),
    "name_desc": ("Name Z–A", (Lower("name").desc(), "pk")),
    "media_desc": ("Most media files", ("-mediafile_count", Lower("name").asc(), "pk")),
    "media_asc": ("Fewest media files", ("mediafile_count", Lower("name").asc(), "pk")),
}


def taxon_catalog(profile, sort):
    """List assigned taxa and count distinct media files visible to this profile."""
    return (
        Taxon.objects.filter(
            animalobservation__is_no_detection_placeholder=False,
            **user_has_access_filter_params(profile, "animalobservation__mediafile__parent__owner"),
        )
        .select_related("rank", "parent")
        .annotate(mediafile_count=Count("animalobservation__mediafile", distinct=True))
        .order_by(*TAXON_SORTS[sort][1])
    )


def prepare_taxon_previews(taxa, profile):
    """Choose one scoped still per visible taxon, preferring verified observations."""
    taxon_ids = [taxon.pk for taxon in taxa]
    if not taxon_ids:
        return

    candidates = (
        AnimalObservation.objects.filter(
            static_card_preview_filter("mediafile__"),
            taxon_id=OuterRef("pk"),
            is_no_detection_placeholder=False,
            **user_has_access_filter_params(profile, "mediafile__parent__owner"),
        )
        .order_by("-taxon_verified", F("mediafile__captured_at").desc(nulls_last=True), "-mediafile_id")
        .values("mediafile_id")[:1]
    )
    media_ids = dict(
        Taxon.objects.filter(pk__in=taxon_ids)
        .annotate(preview_media_id=Subquery(candidates))
        .values_list("pk", "preview_media_id")
    )
    previews = {
        mediafile.pk: mediafile.card_image
        for mediafile in MediaFile.objects.filter(pk__in=set(media_ids.values()) - {None})
        .only("media_type", "static_thumbnail", "thumbnail", "preview", "image_file")
        .order_by()
    }
    for taxon in taxa:
        taxon.catalog_preview = previews.get(media_ids.get(taxon.pk))
