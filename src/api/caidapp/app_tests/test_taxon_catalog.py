from datetime import timedelta

from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)
from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone


class TaxonCatalogTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        """Create the collection used by the catalog requests."""
        cls.profile = CaidUserFactory()
        cls.archive = UploadedArchiveFactory(owner=cls.profile)
        cls.url = reverse("caidapp:show_taxons")

    def setUp(self):
        """Sign in to the test collection."""
        self.client.force_login(self.profile.user)

    def test_taxon_save_and_cancel_keep_catalog_context(self):
        """Return to the filtered taxon page after editing."""
        taxon = TaxonFactory()
        edit = reverse("caidapp:update_taxon", args=[taxon.pk])
        target = self.url + "?view=list&search=lynx&page=2"
        response = self.client.get(edit, {"next": target})
        self.assertEqual(response.context["cancel_button_url"], target)
        response = self.client.post(edit, {"name": "Lynx", "next": target})
        self.assertRedirects(response, target, fetch_redirect_response=False)
        response = self.client.post(reverse("caidapp:add_taxon"), {"name": "Lynx lynx", "next": target})
        self.assertRedirects(response, target, fetch_redirect_response=False)

    def test_orders_unique_media_counts_within_the_active_workgroup(self):
        """Count a file once per taxon even if it contains multiple matching observations."""
        badger = TaxonFactory(name="badger")
        lynx = TaxonFactory(name="Lynx")
        wolf = TaxonFactory(name="Wolf")
        first = MediaFileFactory(parent=self.archive)
        second = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory(mediafile=first, taxon=badger)
        AnimalObservationFactory(mediafile=first, taxon=lynx)
        AnimalObservationFactory(mediafile=first, taxon=lynx)
        AnimalObservationFactory(mediafile=second, taxon=lynx)
        AnimalObservationFactory(mediafile=MediaFileFactory(), taxon=wolf)
        AnimalObservationFactory(mediafile=MediaFileFactory(), taxon=badger)

        for sort, expected in (
            ("name_asc", [(badger.pk, 1), (lynx.pk, 2)]),
            ("name_desc", [(lynx.pk, 2), (badger.pk, 1)]),
            ("media_desc", [(lynx.pk, 2), (badger.pk, 1)]),
            ("media_asc", [(badger.pk, 1), (lynx.pk, 2)]),
        ):
            with self.subTest(sort=sort):
                response = self.client.get(self.url, {"view": "list", "sort": sort})
                self.assertEqual(
                    [(taxon.pk, taxon.mediafile_count) for taxon in response.context["page_obj"]], expected
                )
                self.assertContains(response, 'class="taxon-results taxon-results--list"')
                self.assertNotContains(response, 'class="taxon-preview"')
                self.assertNotContains(response, wolf.name)

    def test_cards_reselect_a_preview_after_deletion(self):
        """Prefer a verified static preview, then pick the next available media file after deletion."""
        lynx = TaxonFactory(name="Lynx")
        old = MediaFileFactory(
            parent=self.archive, captured_at=timezone.now() - timedelta(days=1), static_thumbnail="verified.webp"
        )
        replacement = MediaFileFactory(parent=self.archive, static_thumbnail="replacement.webp")
        video = MediaFileFactory(parent=self.archive, media_type="video", image_file="", thumbnail="animation.webp")
        foreign = MediaFileFactory(static_thumbnail="private.webp")
        for mediafile, verified in [(old, True), (replacement, False), (video, True), (foreign, True)]:
            AnimalObservationFactory(mediafile=mediafile, taxon=lynx, taxon_verified=verified)

        response = self.client.get(self.url)
        self.assertContains(response, 'class="taxon-results taxon-results--cards"')
        self.assertContains(response, f'src="{old.static_thumbnail.url}"')
        self.assertNotContains(response, "private.webp")
        self.assertNotContains(response, "animation.webp")

        old.delete()
        response = self.client.get(self.url)
        self.assertContains(response, f'src="{replacement.static_thumbnail.url}"')
        self.assertNotContains(response, "verified.webp")

        replacement.delete()
        response = self.client.get(self.url)
        self.assertContains(response, 'class="taxon-preview"')
        self.assertNotContains(response, "animation.webp")

    def test_pagination_preserves_view_and_sort_with_bounded_queries(self):
        """Only load previews for the displayed page, using a fixed number of queries."""
        mediafile = MediaFileFactory(parent=self.archive, static_thumbnail="catalog-preview.webp")
        taxon = TaxonFactory(name="Taxon 00")
        AnimalObservationFactory(mediafile=mediafile, taxon=taxon)
        with CaptureQueriesContext(connection) as small:
            self.client.get(self.url)

        for index in range(1, 25):
            taxon = TaxonFactory(name=f"Taxon {index:02d}")
            AnimalObservationFactory(mediafile=mediafile, taxon=taxon)
        with CaptureQueriesContext(connection) as large:
            response = self.client.get(self.url)

        self.assertEqual(len(response.context["page_obj"]), 24)
        self.assertLessEqual(len(large), len(small))
        response = self.client.get(self.url, {"view": "list", "sort": "name_desc"})
        self.assertContains(response, 'href="?view=list&amp;sort=name_desc&amp;page=2"')
        response = self.client.get(self.url, {"view": "list", "sort": "name_desc", "page": "2"})
        self.assertContains(response, 'href="?view=cards&amp;sort=name_desc&amp;page=2"')
        self.assertEqual([taxon.name for taxon in response.context["page_obj"]], ["Taxon 00"])

    def test_clear_search_retains_view_and_sort(self):
        """Clear a search from the empty state without resetting display preferences."""
        url = reverse("caidapp:show_taxons")
        response = self.client.get(url, {"search": "missing", "view": "list", "sort": "name_desc", "page": 2})
        self.assertContains(response, f'href="{url}?view=list&amp;sort=name_desc">Clear search')
        self.assertContains(response, "No taxa match your search")

    def test_observer_can_browse_without_edit_actions(self):
        """Keep the existing read-only behavior for taxon actions."""
        self.profile.workgroup_admin = False
        self.profile.is_observer = True
        self.profile.save(update_fields=["workgroup_admin", "is_observer"])
        mediafile = MediaFileFactory(parent=self.archive)
        observation = AnimalObservationFactory(mediafile=mediafile, taxon=TaxonFactory())
        response = self.client.get(self.url, {"view": "list"})

        self.assertContains(response, f"?taxon={observation.taxon_id}")
        self.assertContains(response, 'aria-controls="view-options"')
        cards = self.client.get(self.url, {"view": "cards"})
        self.assertContains(cards, 'aria-label="View media files for ')
        self.assertNotContains(cards, reverse("caidapp:update_taxon", args=[observation.taxon_id]))
        self.assertNotContains(response, reverse("caidapp:add_taxon"))
        self.assertNotContains(response, reverse("caidapp:update_taxon", args=[observation.taxon_id]))
