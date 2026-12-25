import logging
import re

import django_filters
from django.db.models import Count, Q, Value
from django.db.models.functions import Concat

from . import models
from .models import Taxon, UploadedArchive

logger = logging.getLogger(__name__)


def _normalize_postgres_regex(pattern: str) -> str:
    """Translate common regex digit shorthands to PostgreSQL-compatible syntax."""
    return pattern.replace(r"\d", "[0-9]").replace(r"\D", "[^0-9]")


class LocalityFilter(django_filters.FilterSet):
    search = django_filters.CharFilter(method="filter_search", label="Search")
    area = django_filters.ModelChoiceFilter(queryset=models.Area.objects.all().order_by("name"))

    class Meta:
        model = models.Locality
        fields = {
            "name": ["icontains"],
            # "area": ['exact'],
        }

    # def filter_search(self, queryset, name, value):
    #     """Search across 'name' and related 'area__name' fields."""
    #     # Annotate the queryset with a computed 'search' field.
    #     queryset = queryset.annotate(
    #         search=Concat(
    #             "name",
    #             Value(" "),
    #             "area__name",
    #         )
    #     )
    #     # Now filter on the annotated 'search' field.
    #     return queryset.filter(search__icontains=value)

    def filter_search(self, queryset, name, value):
        """Search in taxon name, locality name, and identity name."""
        # Annotate the queryset with a computed 'search' field.
        if not value:
            return queryset
        return queryset.filter(
            Q(name__icontains=value)
            | Q(area__name__icontains=value)
            # | Q(observations__identity__name__icontains=value)
            # | Q(observations__taxon__name__icontains=value)
            # | Q(observations__identity__name__icontains=value)
        )


class IndividualIdentityFilter(django_filters.FilterSet):
    mediafile_count = django_filters.RangeFilter(label="Count of Media Files")

    last_seen = django_filters.DateFromToRangeFilter(
        label="Last Seen",
        help_text="Enter dates in YYYY-MM-DD format",
        widget=django_filters.widgets.RangeWidget(attrs={"type": "date"}),
    )
    search = django_filters.CharFilter(method="filter_search", label="Search")
    search_regex = django_filters.BooleanFilter(method="filter_search_regex", label="Use regex")
    orientation = django_filters.ChoiceFilter(
        field_name="animalobservation__orientation",
        choices=models.ORIENTATION_CHOICES,
        label="Orientation",
    )
    identity_is_representative = django_filters.BooleanFilter(
        field_name="animalobservation__identity_is_representative",
        label="Used as reference",
    )
    taxon_verified = django_filters.BooleanFilter(
        field_name="animalobservation__taxon_verified",
        label="Taxon verified",
    )

    class Meta:
        model = models.IndividualIdentity
        fields = {
            # "name": ["icontains"],
            # "code": ["icontains"],
            # "juv_code": ["icontains"],
            "sex": ["exact"],
            "coat_type": ["exact"],
        }

    def filter_search(self, queryset, name, value):
        """Search in name, code, and juv_code fields."""
        # Annotate the queryset with a computed 'search' field.
        logger.debug(f"Filtering IndividualIdentity with search value: {value}")
        if not value:
            return queryset
        if self.data.get("search_regex"):
            return queryset
        return queryset.filter(
            Q(name__icontains=value)
            | Q(code__icontains=value)
            | Q(juv_code__icontains=value)
            # | Q(observations__identity__name__icontains=value)
            # | Q(observations__taxon__name__icontains=value)
            # | Q(observations__identity__name__icontains=value)
        )
        # queryset = queryset.annotate(
        #     search=Concat(
        #         "name",
        #         Value(" "),
        #         "code",
        #         Value(" "),
        #         "juv_code",
        #     )
        # )
        # # Now filter on the annotated 'search' field.
        # return queryset.filter(search__icontains=value)

    def filter_search_regex(self, queryset, name, value):
        """Apply regex search to name, code, and juv_code when explicitly enabled."""
        search_value = self.data.get("search")
        if not value or not search_value:
            return queryset
        try:
            re.compile(search_value)
        except re.error:
            return queryset.none()
        db_regex = _normalize_postgres_regex(search_value)
        return queryset.filter(Q(name__iregex=db_regex) | Q(code__iregex=db_regex) | Q(juv_code__iregex=db_regex))


class MediaFileFilter(django_filters.FilterSet):
    mentioned_identity = django_filters.ModelChoiceFilter(
        method="filter_mentioned_identity",
        queryset=models.IndividualIdentity.objects.none(),
        label="Mentioned identity",
    )

    def filter_mentioned_identity(self, queryset, name, value):
        """Select media files whose notes mention this identity."""
        mentions = models.MediaFileNoteMention.objects.filter(identity=value).values("mediafile_id")
        return queryset.filter(pk__in=mentions)

    sequence_files_min = django_filters.NumberFilter(
        method="filter_sequence_size",
        label="Media files in sequence: minimum",
        min_value=1,
    )
    sequence_files_max = django_filters.NumberFilter(
        method="filter_sequence_size",
        label="Media files in sequence: maximum",
        min_value=1,
    )

    def filter_sequence_size(self, queryset, name, value):
        """Group sequence sizes once instead of recounting for every candidate file."""
        minimum = self.form.cleaned_data.get("sequence_files_min")
        maximum = self.form.cleaned_data.get("sequence_files_max")
        # Both controls call this method. Apply their validated bounds together
        # on the first active control so SQL contains only one grouped subquery.
        if name == "sequence_files_max" and minimum is not None:
            return queryset
        sequence_sizes = (
            models.MediaFile.objects.exclude(sequence_id=None)
            .order_by()
            .values("sequence_id")
            .annotate(total=Count("pk"))
        )
        if minimum is not None:
            sequence_sizes = sequence_sizes.filter(total__gte=minimum)
        if maximum is not None:
            sequence_sizes = sequence_sizes.filter(total__lte=maximum)
        return queryset.filter(sequence_id__in=sequence_sizes.values("sequence_id"))

    # A free-text search filter. This uses a custom method to apply full text search.

    request = None
    # taxon = django_filters.ModelChoiceFilter(queryset=models.Taxon.objects.all().order_by("name"))
    # taxon from observations__taxon, but only those that are in the same workgroup as the user

    taxon = django_filters.ModelChoiceFilter(
        queryset=Taxon.objects.all().order_by("name"),
        label="Taxon",
        field_name="observations__taxon",
    )
    uploadedarchive = django_filters.ModelChoiceFilter(
        field_name="parent",
        queryset=models.UploadedArchive.objects.none()
        # .annotate(
        #     name_extended=Concat(
        #         'name',
        #         Value(' ('),
        #         Cast('uploaded_at', output_field=CharField()),
        #         Value(')')
        #     )
        # )
        .order_by("-uploaded_at"),
        # annotate(
        # name_extended=Concat('name', Value(' ( asd'),  Value(')'))
        # ).order_by('-uploaded_at'),
        # label_from_instance=lambda obj: f"{obj.name} ({obj.uploaded_at.strftime('%Y-%m-%d')})",
        label="Uploaded Archive",
        # label_from_instance=lambda obj: obj.name_extended
    )
    #
    captured_at = django_filters.DateFromToRangeFilter(
        label="Captured At",
        help_text="Enter dates in YYYY-MM-DD format",
        widget=django_filters.widgets.RangeWidget(attrs={"type": "date"}),
    )
    search = django_filters.CharFilter(method="filter_search", label="Search")
    search_regex = django_filters.BooleanFilter(method="filter_search_regex", label="Use regex")

    class Meta:
        model = models.MediaFile
        # Declare the fields you want to filter by.
        taxon = Taxon.objects.all().order_by("name")
        fields = {
            "media_type": ["exact"],
        }

    def filter_search(self, queryset, name, value):
        """Search in taxon name, locality name, and identity name."""
        # Annotate the queryset with a computed 'search' field.
        if not value:
            return queryset
        if self.data.get("search_regex"):
            return queryset
        return queryset.filter(
            Q(locality__name__icontains=value)
            | Q(observations__taxon__name__icontains=value)
            | Q(observations__taxon__common_name__icontains=value)
            | Q(observations__identity__name__icontains=value)
            | Q(original_filename__icontains=value)
            | Q(mediafile__icontains=value)
            | Q(note__icontains=value)
        )
        queryset = queryset.annotate(
            search=Concat(
                "taxon__name",
                Value(" "),
                "locality__name",
                Value(" "),
                "identity__name",
            )
        )
        # Now filter on the annotated 'search' field.
        return queryset.filter(search__icontains=value)

    def filter_search_regex(self, queryset, name, value):
        """Apply regex search to the same fields as plain text search when explicitly enabled."""
        search_value = self.data.get("search")
        if not value or not search_value:
            return queryset
        try:
            re.compile(search_value)
        except re.error:
            return queryset.none()
        db_regex = _normalize_postgres_regex(search_value)
        return queryset.filter(
            Q(locality__name__iregex=db_regex)
            | Q(observations__taxon__name__iregex=db_regex)
            | Q(observations__taxon__common_name__iregex=db_regex)
            | Q(observations__identity__name__iregex=db_regex)
            | Q(original_filename__iregex=db_regex)
            | Q(mediafile__iregex=db_regex)
            | Q(note__iregex=db_regex)
        )

    def __init__(self, *args, **kwargs):
        self.request = kwargs.pop("request", None)
        if self.request is None:
            raise ValueError("request must be provided to MediaFileFilter")
        caiduser = self.request.user.caiduser
        super().__init__(*args, **kwargs)
        if caiduser.workgroup_id:
            self.filters["mentioned_identity"].queryset = models.IndividualIdentity.objects.filter(
                owner_workgroup_id=caiduser.workgroup_id
            ).order_by("name", "id")

        from .model_extra import user_has_access_to_uploadedarchives_filter_params

        self.filters["uploadedarchive"].queryset = UploadedArchive.objects.filter(
            **user_has_access_to_uploadedarchives_filter_params(caiduser)
        ).order_by("-uploaded_at")


TAG_MATCH_CHOICES = [("any", "Any selected tag"), ("all", "All selected tags")]


def filter_mediafiles_by_tags(mediafiles, tags, match="any"):
    """Keep media files with any (default) or all of ``tags``, without repeating rows."""
    tags = list(tags or [])
    if not tags:
        return mediafiles
    through = models.Tag.mediafiles.through.objects.order_by()
    if match == "all":
        for tag in tags:
            mediafiles = mediafiles.filter(pk__in=through.filter(tag=tag).values("mediafile_id"))
        return mediafiles
    return mediafiles.filter(pk__in=through.filter(tag__in=tags).values("mediafile_id"))


class AnimalObservationFilter(django_filters.FilterSet):
    """Filters for the observation-centric review view.

    Fields describing a detected animal stay on ``AnimalObservation``.  File
    context (time, locality, upload) is deliberately reached through
    ``mediafile`` so filtering an identity never includes other observations
    from the same image.
    """

    request = None
    taxon = django_filters.ModelChoiceFilter(queryset=Taxon.objects.all().order_by("name"))
    identity = django_filters.ModelChoiceFilter(queryset=models.IndividualIdentity.objects.none())
    identities = django_filters.ModelMultipleChoiceFilter(
        field_name="identity",
        queryset=models.IndividualIdentity.objects.none(),
        label="Identities",
    )
    mentioned_identity = django_filters.ModelChoiceFilter(
        method="filter_mentioned_identity",
        queryset=models.IndividualIdentity.objects.none(),
        label="Mentioned identity in media file note",
    )
    uploadedarchive = django_filters.ModelChoiceFilter(
        field_name="mediafile__parent",
        queryset=UploadedArchive.objects.none(),
        label="Uploaded archive",
    )
    locality = django_filters.ModelChoiceFilter(
        field_name="mediafile__locality",
        queryset=models.Locality.objects.none(),
    )
    tag = django_filters.ModelMultipleChoiceFilter(
        method="filter_tags",
        queryset=models.Tag.objects.none(),
        to_field_name="hash",
        label="Tags",
    )
    tag_match = django_filters.ChoiceFilter(
        method="filter_tag_match",
        choices=TAG_MATCH_CHOICES,
        empty_label=None,
        label="Media files with",
    )
    sequence_files_min = django_filters.NumberFilter(
        method="filter_sequence_size",
        label="Media files in sequence: minimum",
        min_value=1,
    )
    sequence_files_max = django_filters.NumberFilter(
        method="filter_sequence_size",
        label="Media files in sequence: maximum",
        min_value=1,
    )
    captured_at = django_filters.DateFromToRangeFilter(
        field_name="mediafile__captured_at",
        label="Captured at",
        widget=django_filters.widgets.RangeWidget(attrs={"type": "date"}),
    )
    orientation = django_filters.ChoiceFilter(choices=models.ORIENTATION_CHOICES)
    taxon_verified = django_filters.BooleanFilter(label="Taxon verified")
    identity_is_representative = django_filters.BooleanFilter(label="Used as reference")
    init_identification_candidates = django_filters.BooleanFilter(
        method="filter_init_identification_candidates",
        label="Eligible identification reference",
        help_text="References that identification training and initialization would use.",
    )
    has_bbox = django_filters.BooleanFilter(
        method="filter_has_bbox",
        label="Bounding box of this observation",
        help_text="Filters individual observations, independently of other observations in the same media file.",
    )
    has_identity = django_filters.BooleanFilter(method="filter_has_identity", label="Has identity")
    observation_type = django_filters.ChoiceFilter(
        method="filter_observation_type",
        label="Record type",
        choices=(("object", "Observed object"), ("placeholder", "No-detection placeholder")),
    )
    observations_per_mediafile = django_filters.ChoiceFilter(
        method="filter_observation_count",
        label="Object observations per media file",
        choices=(("0", "0"), ("1", "1"), ("2", "2 or more")),
        help_text=(
            "Counts all object observations in the media file, including those without a bounding box. "
            "Excludes placeholders."
        ),
    )
    observations_per_mediafile_min = django_filters.NumberFilter(
        method="filter_observation_count_min",
        label="Object observations (minimum)",
        min_value=0,
    )
    observations_per_mediafile_max = django_filters.NumberFilter(
        method="filter_observation_count_max",
        label="Object observations (maximum)",
        min_value=0,
    )
    objects_per_image = django_filters.ChoiceFilter(
        method="filter_objects_per_image",
        choices=(
            ("0", "0 bounding boxes"),
            ("1", "1 bounding box"),
            ("2", "2 or more bounding boxes"),
        ),
        label="Bounding boxes per media file",
        help_text="Counts bounding boxes across all observations in the media file, independently of other filters.",
    )
    objects_per_image_min = django_filters.NumberFilter(
        method="filter_objects_per_image_min", label="Bounding boxes (minimum)", min_value=0
    )
    objects_per_image_max = django_filters.NumberFilter(
        method="filter_objects_per_image_max", label="Bounding boxes (maximum)", min_value=0
    )
    search = django_filters.CharFilter(method="filter_search", label="Search")
    search_regex = django_filters.BooleanFilter(method="filter_search_regex", label="Search as regular expression")

    class Meta:
        model = models.AnimalObservation
        fields = {}

    def __init__(self, *args, **kwargs):
        request = kwargs.pop("request", None)
        if request is None:
            raise ValueError("request must be provided to AnimalObservationFilter")
        caiduser = request.user.caiduser
        self.caiduser = caiduser
        # Preserve old bookmarked URLs without keeping the redundant control in the UI.
        if args and args[0] is not None:
            data = args[0].copy()
            if not any(key in data for key in ("objects_per_image", "objects_per_image_min", "objects_per_image_max")):
                if data.get("multiple_in_mediafile", "").lower() == "true":
                    data["objects_per_image"] = "2"
                elif data.get("multiple_in_mediafile", "").lower() == "false":
                    data["objects_per_image_max"] = "1"
            args = (data, *args[1:])
        super().__init__(*args, **kwargs)
        self.filters["identity"].queryset = models.IndividualIdentity.objects.filter(
            owner_workgroup=caiduser.workgroup
        ).order_by("name", "id")
        self.filters["identities"].queryset = self.filters["identity"].queryset
        if caiduser.workgroup_id:
            self.filters["mentioned_identity"].queryset = self.filters["identity"].queryset
        from .model_extra import user_has_access_to_uploadedarchives_filter_params

        self.filters["uploadedarchive"].queryset = UploadedArchive.objects.filter(
            **user_has_access_to_uploadedarchives_filter_params(caiduser)
        ).order_by("-uploaded_at")
        self.filters["locality"].queryset = models.Locality.objects.filter(
            **models.user_has_access_filter_params(caiduser, "owner")
        ).order_by("name", "id")
        self.filters["tag"].queryset = (
            models.Tag.objects.filter(Q(tagsharerole__user=caiduser) | Q(owner=caiduser))
            .distinct()
            .order_by("name", "id")
        )

    def filter_tags(self, queryset, name, value):
        """Keep observations whose media file carries the selected tags."""
        if not value:
            return queryset
        tagged = filter_mediafiles_by_tags(models.MediaFile.objects.all(), value, self.form.cleaned_data.get("tag_match"))
        return queryset.filter(mediafile_id__in=tagged.order_by().values("pk"))

    def filter_tag_match(self, queryset, name, value):
        """Only changes how ``tag`` combines several tags."""
        return queryset

    def filter_sequence_size(self, queryset, name, value):
        """Keep observations whose sequence has the requested number of media files."""
        minimum = self.form.cleaned_data.get("sequence_files_min")
        maximum = self.form.cleaned_data.get("sequence_files_max")
        if name == "sequence_files_max" and minimum is not None:
            return queryset
        sequence_sizes = (
            models.MediaFile.objects.exclude(sequence_id=None)
            .order_by()
            .values("sequence_id")
            .annotate(total=Count("pk"))
        )
        if minimum is not None:
            sequence_sizes = sequence_sizes.filter(total__gte=minimum)
        if maximum is not None:
            sequence_sizes = sequence_sizes.filter(total__lte=maximum)
        return queryset.filter(mediafile__sequence_id__in=sequence_sizes.values("sequence_id"))

    def filter_init_identification_candidates(self, queryset, name, value):
        """Keep the observations that identification initialization would train on."""
        if value is None:
            return queryset
        workgroup = self.caiduser.workgroup
        if workgroup is None:
            return queryset.none() if value else queryset
        # Same criteria as WorkGroup.mediafiles_for_train_or_init_identification, per observation.
        observation_taxon = (
            workgroup.default_taxon_for_identification_id if workgroup.check_taxon_before_identification else None
        )
        eligible = models.filter_observations_for_identification(
            queryset.filter(mediafile__parent__owner__workgroup=workgroup, mediafile__parent__import_finished=True),
            require_identity=True,
            representative_only=True,
            observation_taxon=observation_taxon,
        )
        eligible_ids = eligible.order_by().values("pk")
        return queryset.filter(pk__in=eligible_ids) if value else queryset.exclude(pk__in=eligible_ids)

    def filter_has_bbox(self, queryset, name, value):
        """Filter individual observations by complete, positive-size bbox geometry."""
        if value is None:
            return queryset
        from .observation_geometry import HAS_BBOX

        return queryset.filter(HAS_BBOX) if value else queryset.exclude(HAS_BBOX)

    def filter_observation_type(self, queryset, name, value):
        """Separate observed objects from explicit no-detection records."""
        return queryset.filter(is_no_detection_placeholder=value == "placeholder")

    def _filter_by_observation_count(self, queryset, minimum=None, maximum=None):
        """Count all object observations in each containing media file."""
        counts = (
            models.AnimalObservation.objects.order_by()
            .values("mediafile_id")
            .annotate(object_count=Count("id", filter=Q(is_no_detection_placeholder=False)))
        )
        if minimum is not None:
            counts = counts.filter(object_count__gte=minimum)
        if maximum is not None:
            counts = counts.filter(object_count__lte=maximum)
        return queryset.filter(mediafile_id__in=counts.values("mediafile_id"))

    def filter_observation_count(self, queryset, name, value):
        """Select zero, one, or multiple object observations per media file."""
        return self._filter_by_observation_count(queryset, int(value), None if value == "2" else int(value))

    def filter_observation_count_min(self, queryset, name, value):
        """Require a minimum number of object observations."""
        return self._filter_by_observation_count(queryset, minimum=value)

    def filter_observation_count_max(self, queryset, name, value):
        """Limit the number of object observations."""
        return self._filter_by_observation_count(queryset, maximum=value)

    def filter_has_identity(self, queryset, name, value):
        """Filter observations by whether an identity is assigned."""
        if value is None:
            return queryset
        return queryset.filter(identity__isnull=not value)

    def _filter_by_bbox_count(self, queryset, minimum=None, maximum=None):
        """Count usable bboxes across every observation in the containing media file."""
        from .observation_geometry import HAS_BBOX

        mediafile_counts = (
            models.AnimalObservation.objects.order_by()
            .values("mediafile_id")
            .annotate(bbox_count=Count("id", filter=HAS_BBOX))
        )
        if minimum is not None:
            mediafile_counts = mediafile_counts.filter(bbox_count__gte=minimum)
        if maximum is not None:
            mediafile_counts = mediafile_counts.filter(bbox_count__lte=maximum)
        return queryset.filter(mediafile_id__in=mediafile_counts.values("mediafile_id"))

    def filter_objects_per_image(self, queryset, name, value):
        """Filter by zero, one, or at least two bounding boxes in the containing media file."""
        if value == "2":
            return self._filter_by_bbox_count(queryset, minimum=2)
        return self._filter_by_bbox_count(queryset, minimum=int(value), maximum=int(value))

    def filter_objects_per_image_min(self, queryset, name, value):
        """Require at least the requested number of bounding boxes in the containing media file."""
        return self._filter_by_bbox_count(queryset, minimum=value)

    def filter_objects_per_image_max(self, queryset, name, value):
        """Limit the number of bounding boxes in the containing media file."""
        return self._filter_by_bbox_count(queryset, maximum=value)

    def filter_search(self, queryset, name, value):
        """Search observation labels and the containing media file's filename and locality."""
        if not value or self.data.get("search_regex") in ("true", "True", "on", "1"):
            return queryset
        return queryset.filter(
            Q(taxon__name__icontains=value)
            | Q(taxon__common_name__icontains=value)
            | Q(identity__name__icontains=value)
            | Q(mediafile__original_filename__icontains=value)
            | Q(mediafile__locality__name__icontains=value)
            | Q(mediafile__note__icontains=value)
        )

    def filter_search_regex(self, queryset, name, value):
        """Apply the search as a regular expression to the same fields when explicitly enabled."""
        search_value = self.data.get("search")
        if not value or not search_value:
            return queryset
        try:
            re.compile(search_value)
        except re.error:
            return queryset.none()
        db_regex = _normalize_postgres_regex(search_value)
        return queryset.filter(
            Q(taxon__name__iregex=db_regex)
            | Q(taxon__common_name__iregex=db_regex)
            | Q(identity__name__iregex=db_regex)
            | Q(mediafile__original_filename__iregex=db_regex)
            | Q(mediafile__locality__name__iregex=db_regex)
            | Q(mediafile__note__iregex=db_regex)
        )

    def filter_mentioned_identity(self, queryset, name, value):
        """Select observations in files whose notes mention this identity."""
        mentions = models.MediaFileNoteMention.objects.filter(identity=value).values("mediafile_id")
        return queryset.filter(mediafile_id__in=mentions)


class NotificationFilter(django_filters.FilterSet):
    level = django_filters.NumberFilter(field_name="level")
    read = django_filters.BooleanFilter(field_name="read")
    created_after = django_filters.DateTimeFilter(field_name="created", lookup_expr="gte")
    created_before = django_filters.DateTimeFilter(field_name="created", lookup_expr="lte")

    search = django_filters.CharFilter(method="filter_search", label="Search")

    class Meta:
        model = models.Notification
        fields = ["level", "read"]

    def filter_search(self, queryset, name, value):
        """Search in title and message fields."""
        # Annotate the queryset with a computed 'search' field.
        queryset = queryset.annotate(
            search=Concat(
                "name",
                Value(" "),
                "area__name",
            )
        )
        # Now filter on the annotated 'search' field.
        return queryset.filter(search__icontains=value)

        # fields = {
        #     "name": ['icontains'],
        #     "code": ['icontains'],
        #     "juv_code": ['icontains'],
        #     "sex": ["exact"],
        #     "coat_type": ["exact"],
        # }
