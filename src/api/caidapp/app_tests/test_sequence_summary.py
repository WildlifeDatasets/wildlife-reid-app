"""Regression coverage for sequence sizes, ordering, and individual estimates."""

from types import SimpleNamespace

from caidapp.filters import MediaFileFilter
from caidapp.models import MediaFile, Sequence
from django.test import RequestFactory, SimpleTestCase, TestCase
from django.urls import reverse

from .factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    LocalityFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)


class SequenceIndividualsTest(SimpleTestCase):
    """Check conservative estimates without requiring persisted media files."""

    def summary(self, *files):
        """Evaluate the model property with in-memory related collections."""
        sequence = SimpleNamespace(mediafile_set=SimpleNamespace(all=lambda: files))
        return Sequence.individuals_summary.fget(sequence)

    def mediafile(self, *identities, media_type="image", placeholder=False):
        """Build observations including explicit no-detection placeholders."""
        observations = [
            SimpleNamespace(identity_id=identity, is_no_detection_placeholder=placeholder) for identity in identities
        ]
        return SimpleNamespace(media_type=media_type, observations=SimpleNamespace(all=lambda: observations))

    def test_known_identities_are_distinct_across_files(self):
        """Repeated sightings of one identity must not increase the count."""
        summary = self.summary(self.mediafile(1, 2), self.mediafile(2, 3))
        self.assertEqual(summary["minimum"], 3)
        self.assertTrue(summary["is_exact"])

    def test_unknown_sightings_produce_a_lower_bound(self):
        """Unknown objects may be known individuals seen in other images."""
        summary = self.summary(self.mediafile(1), self.mediafile(2), self.mediafile(None, None, None))
        self.assertEqual(summary["minimum"], 3)
        self.assertEqual(summary["known"], 2)
        self.assertEqual(summary["unidentified_observations"], 3)
        self.assertFalse(summary["is_exact"])

    def test_video_observations_are_not_simultaneous(self):
        """Three unlocalized video detections can all show the same individual."""
        summary = self.summary(self.mediafile(None, None, None, media_type="video"))
        self.assertEqual(summary["minimum"], 1)
        self.assertFalse(summary["is_exact"])

    def test_placeholders_do_not_count_as_individuals(self):
        """No-detection placeholders contribute neither identities nor unknown objects."""
        summary = self.summary(self.mediafile(None, placeholder=True))
        self.assertEqual(summary["minimum"], 0)
        self.assertEqual(summary["unidentified_observations"], 0)


class SequenceSizeViewTest(TestCase):
    """Exercise complete-sequence counts through the actual listing and filter."""

    def setUp(self):
        """Create two sequences whose local IDs and file counts sort differently."""
        self.owner = CaidUserFactory()
        self.client.force_login(self.owner.user)
        archive = UploadedArchiveFactory(owner=self.owner)
        self.small = SequenceFactory(uploaded_archive=archive, local_id=20)
        self.large = SequenceFactory(uploaded_archive=archive, local_id=10)
        for sequence, filenames in ((self.small, ["match.jpg"]), (self.large, ["match.jpg", "other.jpg"])):
            for filename in filenames:
                mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename=filename)
                AnimalObservationFactory(mediafile=mediafile)
                AnimalObservationFactory(mediafile=mediafile)

    def test_filter_uses_full_size_despite_filename_and_observation_joins(self):
        """A filename match and multiple observations must not change sequence sizes."""
        response = self.client.get(
            reverse("caidapp:sequences"),
            {"sequence_files_min": 2, "sequence_files_max": 2, "search": "match"},
        )
        self.assertEqual([seq.pk for seq in response.context["sequence_objects"]], [self.large.pk])
        self.assertEqual(response.context["number_of_mediafiles"], 1)
        self.assertContains(response, "2 media files")
        self.assertContains(response, "at least 2 individuals")

    def test_file_count_sort_differs_from_local_sequence_id(self):
        """Both sort choices must remain explicit and behave independently."""
        for sort, expected in (
            ("count_asc", [self.small.pk, self.large.pk]),
            ("count_desc", [self.large.pk, self.small.pk]),
            ("sequence_asc", [self.large.pk, self.small.pk]),
            ("sequence_desc", [self.small.pk, self.large.pk]),
        ):
            with self.subTest(sort=sort):
                response = self.client.get(reverse("caidapp:sequences"), {"sort": sort})
                self.assertEqual([seq.pk for seq in response.context["sequence_objects"]], expected)

    def test_list_displays_complete_sequence_summary(self):
        """Show the same summary in tabular and card views."""
        response = self.client.get(reverse("caidapp:sequences"), {"view": "list"})
        self.assertContains(response, "<strong>Sequence 10</strong>", html=True)
        self.assertContains(response, "<strong>Sequence 20</strong>", html=True)
        self.assertContains(response, "2 media files")
        self.assertContains(response, "at least 2 individuals")
        self.assertNotContains(response, "ID within upload: 10")
        self.assertContains(response, "Media files in sequence: minimum")
        self.assertContains(response, "<h1>Media files and sequences</h1>")


class SequenceSizeRangeTest(TestCase):
    """Check inclusive bounds and avoid a sequence recount for every media file."""

    @classmethod
    def setUpTestData(cls):
        """Include both range boundaries and files without a sequence."""
        cls.owner = CaidUserFactory()
        archive = UploadedArchiveFactory(owner=cls.owner)
        cls.sequences = {}
        for size in (4, 5, 20, 21):
            sequence = SequenceFactory(uploaded_archive=archive)
            cls.sequences[size] = sequence.pk
            MediaFile.objects.bulk_create(
                [MediaFile(parent=archive, sequence=sequence, media_type="video") for _ in range(size)]
            )
        MediaFile.objects.bulk_create([MediaFile(parent=archive)])

    def filtered(self, params):
        """Run the shared filter used by media-file and sequence views."""
        request = RequestFactory().get("/", params)
        request.user = self.owner.user
        return MediaFileFilter(params, queryset=MediaFile.objects.all(), request=request).qs

    def test_range_and_single_bounds(self):
        """Count media files, including videos, with inclusive min/max limits."""
        for params, sizes in (
            ({"sequence_files_min": 5, "sequence_files_max": 20}, (5, 20)),
            ({"sequence_files_min": 5}, (5, 20, 21)),
            ({"sequence_files_max": 20}, (4, 5, 20)),
            ({"sequence_files_min": 20, "sequence_files_max": 5}, ()),
        ):
            with self.subTest(params=params):
                self.assertEqual(
                    set(self.filtered(params).values_list("sequence_id", flat=True)),
                    {self.sequences[size] for size in sizes},
                )

    def test_range_counts_sequences_without_correlated_subqueries(self):
        """Both bounds must share a grouped count independent of the outer row."""
        query = self.filtered({"sequence_files_min": 5, "sequence_files_max": 20}).order_by()
        sql = str(query.query).upper()
        self.assertEqual(sql.count("GROUP BY"), 1)
        self.assertEqual(sql.count("HAVING"), 1)
        self.assertNotIn("CORRELATED", query.explain().upper())


class ObservationGroupSummaryTest(TestCase):
    """Ensure summaries follow the displayed grouping, filter, and page."""

    def setUp(self):
        """Create sibling observations and a second media file with distinct metadata."""
        self.owner = CaidUserFactory()
        self.client.force_login(self.owner.user)
        archive = UploadedArchiveFactory(owner=self.owner)
        sequence = SequenceFactory(uploaded_archive=archive)
        self.taxon = TaxonFactory(name="Lynx lynx")
        self.locality = LocalityFactory(owner=self.owner, name="Forest camera")
        self.identity = IndividualIdentityFactory(owner_workgroup=self.owner.workgroup)
        self.first = MediaFileFactory(parent=archive, sequence=sequence, locality=self.locality)
        second = MediaFileFactory(parent=archive, sequence=sequence, locality=self.locality)
        AnimalObservationFactory(mediafile=self.first, identity=self.identity, taxon=self.taxon)
        AnimalObservationFactory(mediafile=self.first, identity=None, taxon=self.taxon)
        AnimalObservationFactory(mediafile=second, identity=self.identity, taxon=self.taxon)

    def test_summary_follows_grouping_in_all_layouts(self):
        """Count each displayed group while leaving observation-level selection intact."""
        for view in ("cards", "large_cards", "list"):
            for grouping, title, sizes in (
                ("sequence", "Sequence summary", [2]),
                ("mediafile", "Media file summary", [1, 1]),
                ("identity", "Identity summary", [1, 2]),
            ):
                with self.subTest(view=view, grouping=grouping):
                    response = self.client.get(reverse("caidapp:observations"), {"view": view, "group": grouping})
                    groups = response.context["observation_groups"]
                    self.assertEqual(sorted(group["mediafile_count"] for group in groups), sizes)
                    self.assertContains(response, title)
                    self.assertNotContains(response, 'class="metadata-disclosure js-observation-group-summary" open')
                    self.assertNotContains(response, "First observation details")
                    if view != "list" and grouping == "sequence":
                        self.assertContains(response, "1 unassigned")
                        self.assertContains(response, "Show 3 observations")
                    self.assertContains(response, "Displayed observations · current filter and page")
                    self.assertContains(response, f'href="{reverse("caidapp:observations")}?taxon={self.taxon.pk}"')
                    self.assertContains(
                        response, f'href="{reverse("caidapp:observations")}?locality={self.locality.pk}"'
                    )
                    self.assertEqual(sum(len(group["observations"]) for group in groups), 3)

    def test_summary_excludes_sibling_observations_filtered_by_identity(self):
        """A known-identity filter must not count unidentified siblings in the same file."""
        response = self.client.get(reverse("caidapp:observations"), {"group": "sequence", "identity": self.identity.pk})
        summary = response.context["observation_groups"][0]["individuals_summary"]
        self.assertEqual(summary["minimum"], 1)
        self.assertTrue(summary["is_exact"])
        self.assertEqual(summary["unidentified_observations"], 0)

    def test_sequence_pages_keep_whole_sequences(self):
        """A sequence with more observations than the page size stays together on one page."""
        for _ in range(23):
            AnimalObservationFactory(mediafile=self.first, identity=None, taxon=self.taxon)
        response = self.client.get(reverse("caidapp:observations"), {"group": "sequence", "per_page": 24})
        group = response.context["observation_groups"][0]
        self.assertNotContains(response, "Groups may continue on another page")
        self.assertEqual(len(group["observations"]), 26)
        self.assertEqual(response.context["number_of_groups"], 1)
        self.assertEqual(response.context["number_of_observations"], 26)
        self.assertEqual(group["individuals_summary"]["unidentified_observations"], 24)

    def test_sequence_pagination_counts_groups(self):
        """Each page holds the requested number of sequences, never a partial one."""
        archive = UploadedArchiveFactory(owner=self.owner)
        for _ in range(24):
            mediafile = MediaFileFactory(parent=archive, sequence=SequenceFactory(uploaded_archive=archive))
            AnimalObservationFactory(mediafile=mediafile)
            AnimalObservationFactory(mediafile=mediafile)
        url = reverse("caidapp:observations")
        first_page = self.client.get(url, {"group": "sequence", "per_page": 24})
        second_page = self.client.get(url, {"group": "sequence", "per_page": 24, "page": 2})
        self.assertEqual(first_page.context["number_of_groups"], 25)
        self.assertEqual(len(first_page.context["observation_groups"]), 24)
        self.assertEqual(len(second_page.context["observation_groups"]), 1)
        shown = [
            observation.id
            for page in (first_page, second_page)
            for group in page.context["observation_groups"]
            for observation in group["observations"]
        ]
        self.assertEqual(len(shown), len(set(shown)))
        self.assertEqual(len(shown), first_page.context["number_of_observations"])

    def test_media_files_without_sequence_are_separate_groups(self):
        """Media files without a sequence are not lumped into one shared group."""
        archive = UploadedArchiveFactory(owner=self.owner)
        for index in range(2):
            mediafile = MediaFileFactory(parent=archive, sequence=None, original_filename=f"loose-{index}.jpg")
            AnimalObservationFactory(mediafile=mediafile)
            AnimalObservationFactory(mediafile=mediafile)
        response = self.client.get(reverse("caidapp:observations"))
        self.assertEqual(response.context["group_by"], "sequence")
        loose_groups = [group for group in response.context["observation_groups"] if group["kind"] == "mediafile"]
        self.assertEqual(sorted(group["label"] for group in loose_groups), ["loose-0.jpg", "loose-1.jpg"])
        self.assertTrue(all(group["summary_title"] == "Media file summary" for group in loose_groups))
        self.assertTrue(all(group["mediafile_count"] == 1 for group in loose_groups))
