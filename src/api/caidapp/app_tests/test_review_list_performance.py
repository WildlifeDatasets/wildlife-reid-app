"""Guard list pages against database queries repeated for every visible card."""

from datetime import datetime
from unittest.mock import patch

from caidapp import models, views_uploads
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    LocalityFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)
from caidapp.models import MediaFile, MediafilesForIdentification
from django.db import connection
from django.test import SimpleTestCase, TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils.timezone import make_aware


class CardImageTest(SimpleTestCase):
    def test_image_uses_small_thumbnail_before_preview_or_full_image(self):
        """Older imports may have a thumbnail without a separate static derivative."""
        mediafile = MediaFile(
            media_type="image", thumbnail="small.webp", preview="large.webp", image_file="original.jpg"
        )
        self.assertEqual(mediafile.card_image.name, "small.webp")

    def test_video_prefers_static_frame_to_animated_thumbnail(self):
        """Do not automatically download motion when the static derivative is absent."""
        mediafile = MediaFile(media_type="video", thumbnail="motion.webp", image_file="frame.jpg")
        self.assertEqual(mediafile.card_image.name, "frame.jpg")


class ReviewListQueryTest(TestCase):
    def setUp(self):
        """Use shared context so adding cards introduces no new filter choices."""
        self.user = CaidUserFactory()
        self.client.force_login(self.user.user)
        self.archive = UploadedArchiveFactory(owner=self.user)
        self.sequence = SequenceFactory(uploaded_archive=self.archive)
        self.taxon = TaxonFactory()

    def add_mediafiles(self, count):
        """Include predictions and editor names that used to trigger per-card queries."""
        for _ in range(count):
            mediafile = MediaFileFactory(parent=self.archive, sequence=self.sequence)
            AnimalObservationFactory(mediafile=mediafile, taxon=None, predicted_taxon=self.taxon, updated_by=self.user)

    def assert_query_count_stays_bounded(self, view):
        """Rendering additional cards must reuse bulk-loaded related objects."""
        self.add_mediafiles(2)
        url = reverse(f"caidapp:{view}")
        with CaptureQueriesContext(connection) as small:
            response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.add_mediafiles(10)
        with CaptureQueriesContext(connection) as large:
            response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertLessEqual(len(large), len(small), [query["sql"] for query in large])
        return response

    def test_observation_cards_do_not_add_per_card_queries(self):
        """Showing the editor's name must not fetch a user for each observation."""
        self.assert_query_count_stays_bounded("library")

    def test_long_sequence_loads_only_drawn_observations_but_summarizes_all(self):
        """The group summary counts every member while full rows are built only for drawn cards."""
        other_taxon = TaxonFactory()
        self.add_mediafiles(4)
        last = MediaFileFactory(parent=self.archive, sequence=self.sequence)
        AnimalObservationFactory(mediafile=last, taxon=other_taxon, identity=None)
        built = []
        original_from_db = models.AnimalObservation.from_db.__func__

        def counting_from_db(cls, db, field_names, values):
            built.append(values[field_names.index("id")])
            return original_from_db(cls, db, field_names, values)

        with (
            patch("caidapp.views.OBSERVATION_GROUP_RENDER_LIMIT", 2),
            patch.object(models.AnimalObservation, "from_db", classmethod(counting_from_db)),
        ):
            response = self.client.get(reverse("caidapp:library"), {"group": "sequence"})
        self.assertEqual(response.status_code, 200)
        (group,) = response.context["observation_groups"]
        self.assertEqual(group["observation_count"], 5)
        self.assertEqual(group["mediafile_count"], 5)
        self.assertEqual(len(group["visible_observations"]), 2)
        self.assertEqual(group["hidden_observation_count"], 3)
        # The undrawn last member still contributes its taxon to the summary.
        self.assertIn(other_taxon, group["taxons"])
        self.assertEqual(len(set(built)), 2)


class CameraTrapCheckQueryTest(TestCase):
    def setUp(self):
        """Render completed uploads with shared locality and taxon data."""
        self.user = CaidUserFactory()
        self.client.force_login(self.user.user)
        self.locality = LocalityFactory(owner=self.user)
        self.taxon = TaxonFactory()

    def add_archives(self, count):
        """Use verified observations so status refreshes need no writes."""
        for _ in range(count):
            archive = UploadedArchiveFactory(owner=self.user)
            mediafile = MediaFileFactory(parent=archive, locality=self.locality)
            AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, taxon_verified=True)

    def test_upload_cards_do_not_add_per_card_queries(self):
        """An entire page must load card summaries with a bounded query count."""
        self.add_archives(2)
        url = reverse("caidapp:uploads")
        with CaptureQueriesContext(connection) as small:
            response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.add_archives(10)
        with CaptureQueriesContext(connection) as large:
            response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertLessEqual(len(large), len(small), f"2 cards: {len(small)}, 12 cards: {len(large)}")

    def test_check_preview_uses_first_usable_media_file(self):
        """Use a static preview, with a deterministic order and a legacy fallback."""
        archive = UploadedArchiveFactory(owner=self.user, thumbnail="archive-cover.jpg")
        captured_at = make_aware(datetime(2026, 11, 12))
        MediaFileFactory(parent=archive, captured_at=None, static_thumbnail="undated.webp")
        MediaFileFactory(
            parent=archive, captured_at=captured_at, media_type="video", thumbnail="animated.webp", image_file=""
        )
        MediaFileFactory(
            parent=archive, captured_at=captured_at, static_thumbnail="unusable.webp", media_file_corrupted=True
        )
        first = MediaFileFactory(
            parent=archive, captured_at=captured_at, media_type="video", image_file="video-frame.jpg"
        )
        later = MediaFileFactory(parent=archive, captured_at=captured_at, static_thumbnail="later.webp")

        response = self.client.get(reverse("caidapp:uploads"))

        self.assertContains(response, f'src="{first.image_file.url}"')
        self.assertContains(response, f'data-fallback-src="{archive.thumbnail.url}"')
        self.assertNotContains(response, later.static_thumbnail.url)
        self.assertNotContains(response, "undated.webp")
        self.assertNotContains(response, "animated.webp")
        self.assertNotContains(response, "unusable.webp")

    def test_undated_checks_use_saved_cover_or_archive_icon_when_media_have_no_preview(self):
        """Keep old upload covers and the icon when a static media preview is unavailable."""
        legacy = UploadedArchiveFactory(owner=self.user, thumbnail="legacy-cover.jpg")
        MediaFileFactory(parent=legacy, image_file="original.jpg", preview="")
        UploadedArchiveFactory(owner=self.user)

        response = self.client.get(reverse("caidapp:check_date_empty"))

        self.assertContains(response, f'src="{legacy.thumbnail.url}"')
        self.assertContains(
            response,
            '<div class="check-thumbnail" aria-hidden="true"><i class="bi bi-archive"></i></div>',
            count=1,
            html=True,
        )
        self.assertNotContains(response, "data-fallback-src=")
        self.assertNotContains(response, "original.jpg")

    def test_bulk_summaries_match_observation_based_counts(self):
        """Multiple observations and placeholders must preserve existing summary semantics."""
        archive = UploadedArchiveFactory(owner=self.user, taxon_for_identification=self.taxon)
        identity = IndividualIdentityFactory(owner_workgroup=self.user.workgroup)
        mediafile = MediaFileFactory(parent=archive, locality=self.locality)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, identity=identity)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, identity=identity, taxon_verified=False)
        MediaFileFactory(parent=archive)  # No-detection placeholder, no identity.
        unknown = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=unknown, taxon=TaxonFactory(name="Animalia"), taxon_verified=False)
        empty = UploadedArchiveFactory(owner=self.user, locality_at_upload_object=self.locality)
        single_taxon = UploadedArchiveFactory(owner=self.user, contains_single_taxon=True)
        MediaFileFactory(parent=single_taxon)
        importing = UploadedArchiveFactory(owner=self.user, taxon_status="TAIP", mediafiles_at_upload=42)
        methods = (
            "count_of_mediafiles",
            "count_of_identities",
            "count_of_mediafiles_with_taxon_for_identification",
            "count_of_mediafiles_with_missing_taxon",
            "count_of_mediafiles_with_unverified_taxon",
            "localities_display",
            "locality",
        )

        def summary(obj):
            values = [getattr(obj, name) for name in methods]
            return [value() if callable(value) else value for value in values]

        archives = [archive, empty, single_taxon, importing]
        expected = [summary(obj) for obj in archives]
        self.assertEqual(expected[0][:5], [3, 1, 1, 2, 3])
        views_uploads.prepare_upload_card_summaries(archives, self.user)
        with self.assertNumQueries(0):
            self.assertEqual([summary(obj) for obj in archives], expected)

    def test_aggregate_sorting_and_pagination(self):
        """Only displayed uploads need summaries, including when sorting by aggregate values."""
        self.add_archives(2)
        extra = models.UploadedArchive.objects.filter(owner=self.user).first()
        MediaFileFactory(parent=extra, taxon=self.taxon, taxon_verified=True)
        session = self.client.session
        session["item_number_uploaded_archives"] = 1
        for order in ("-mediafile_count", "-mediafile_count_with_taxon", "earliest_mediafile_captured_at"):
            with self.subTest(order=order):
                models.UploadedArchive.objects.filter(owner=self.user).update(taxon_for_identification=self.taxon)
                session["sort_uploaded_archives_by"] = order
                session.save()
                response = self.client.get(reverse("caidapp:uploads"))
                self.assertEqual(response.status_code, 200)
                page = response.context["page_obj"]
                self.assertEqual(page.paginator.count, 2)
                self.assertEqual(len(page), 1)
                if order.startswith("-mediafile_count"):
                    self.assertEqual(page[0].pk, extra.pk)

    def test_page_size_get_parameter_is_remembered_and_preserved_in_links(self):
        """Prefer the URL page size, reset the page when changing it, and retain the preference."""
        self.add_archives(7)
        url = reverse("caidapp:uploads")
        response = self.client.get(url, {"per_page": 6, "page": 2, "retained": "yes"})
        page = response.context["page_obj"]
        self.assertEqual(page.paginator.per_page, 6)
        self.assertEqual(page.number, 2)
        self.assertContains(response, "?per_page=24&amp;page=1&amp;retained=yes")
        self.assertContains(response, "?per_page=6&amp;page=1&amp;retained=yes")
        self.assertEqual(self.client.get(url).context["page_obj"].paginator.per_page, 6)
        self.assertEqual(self.client.get(url, {"per_page": "invalid"}).context["page_obj"].paginator.per_page, 6)

    def test_locality_checks_use_shared_pagination_with_private_scoped_exports(self):
        """Paginate distinct archive matches and scope both the list and its exports."""
        self.add_archives(2)
        archive = UploadedArchiveFactory(owner=self.user, name="First matching check")
        elsewhere = LocalityFactory(owner=self.user)
        MediaFileFactory(parent=archive, locality=elsewhere, static_thumbnail="different-locality.webp")
        MediaFileFactory(parent=archive, locality=self.locality, static_thumbnail="locality-preview.webp")
        foreign = UploadedArchiveFactory(name="Outside workgroup")
        MediaFileFactory(parent=foreign, locality=self.locality)
        session = self.client.session
        session["item_number_uploaded_archives"] = 1
        session["sort_uploaded_archives_by"] = "name"
        session["private_mode"] = True
        session.save()

        url = reverse("caidapp:uploads_of_locality", args=[self.locality.hash])
        response = self.client.get(url, {"page": 1})
        page = response.context["page_obj"]
        self.assertEqual(page.paginator.count, 3)
        self.assertEqual(list(page), [archive])
        self.assertContains(response, self.locality.visible_name)
        self.assertNotContains(response, self.locality.name)
        self.assertContains(response, "locality-preview.webp")
        self.assertNotContains(response, "different-locality.webp")
        self.assertNotContains(response, foreign.name)
        self.assertContains(response, f'{reverse("caidapp:library")}?uploadedarchive={archive.pk}')
        self.assertEqual(self.client.get(url, {"page": 2}).context["page_obj"].number, 2)

        csv_url = reverse("caidapp:download_records_from_locality_csv", args=[self.locality.hash])
        csv = self.client.get(csv_url)
        self.assertContains(csv, archive.name)
        self.assertNotContains(csv, foreign.name)
        xlsx_url = reverse("caidapp:download_records_from_locality_xls", args=[self.locality.hash])
        self.assertEqual(self.client.get(xlsx_url).status_code, 200)

    def test_check_date_navigation_is_scoped_and_lists_each_date_once(self):
        """Browse unique local check dates, newest first, within the active workgroup."""
        for day, hour in ((8, 11), (8, 15), (3, 10)):
            UploadedArchiveFactory(owner=self.user, locality_check_at=make_aware(datetime(2026, 11, day, hour)))
        UploadedArchiveFactory(locality_check_at=make_aware(datetime(2026, 11, 25, 12)))
        undated = UploadedArchiveFactory(owner=self.user, name="Undated camera check")
        year_url = reverse("caidapp:check_dates_with_year", args=[2026])
        date_url = reverse("caidapp:check_date", args=["2026-11-08"])

        response = self.client.get(year_url, {"retained": "yes", "page": 2})
        self.assertContains(response, f'href="{date_url}?retained=yes"', count=1)
        self.assertNotContains(response, "2026-11-25")
        dates = response.context["grouped_dates"][2026]["November"]
        self.assertEqual([date.day for date in dates], [8, 3])
        self.assertEqual(self.client.get(date_url).context["page_obj"].paginator.count, 2)
        self.assertEqual(list(self.client.get(reverse("caidapp:check_date_empty")).context["page_obj"]), [undated])

    def test_observer_sees_checks_without_an_upload_action(self):
        """Keep the read-only collection available when archive edits are unavailable."""
        self.user.workgroup_admin = False
        self.user.is_observer = True
        self.user.save(update_fields=["workgroup_admin", "is_observer"])
        archive = UploadedArchiveFactory(owner=self.user, name="Read-only camera check")
        response = self.client.get(reverse("caidapp:uploads"))

        self.assertContains(response, archive.name)
        self.assertNotContains(response, 'class="upload-link"')
