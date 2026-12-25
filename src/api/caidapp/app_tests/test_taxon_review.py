from datetime import timedelta
from urllib.parse import urlencode

from caidapp import models, views_mediafile
from caidapp.templatetags.custom_filters import taxon_archive_actions
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)


class TaxonReviewTest(TestCase):
    def setUp(self):
        """Use a taxon-only reviewer and one imported archive."""
        self.member = CaidUserFactory()
        self.member.can_edit_other_records = False
        self.member.can_edit_identity_data = False
        self.member.save()
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member, taxon_status="TAID")
        self.taxon = TaxonFactory(name="Lynx lynx")

    def verify(self, url, data):
        """Preview verifying one observation and confirm it with the returned review fields."""
        review = self.client.post(url, data)
        self.assertContains(review, "Verify 1 observation")
        fields = {}
        for name, value in review.context["fields"]:
            fields.setdefault(name, []).append(value)
        return self.client.post(url, fields)

    def test_observations_bulk_verification_enforces_queue_rules_and_refreshes_archive(self):
        """Share bulk eligibility across the Observations and verification pages."""
        self.member.can_edit_other_records = True
        self.member.save()
        ready_archive = UploadedArchiveFactory(owner=self.member, taxon_status="TKN")
        ready_media = MediaFileFactory(parent=ready_archive)
        assigned = AnimalObservationFactory(mediafile=ready_media, taxon=self.taxon, taxon_verified=False)
        blank = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=self.archive), taxon=None, taxon_verified=False
        )
        placeholder = MediaFileFactory(parent=self.archive).observations.get()
        response = self.verify(
            reverse("caidapp:library"),
            {
                "selected_observation_ids": [assigned.pk, blank.pk, placeholder.pk],
                "btnBulkProcessing_id_taxon_verified": "1",
                "taxon_verified": "on",
            },
        )
        self.assertEqual(response.status_code, 302)
        for observation in (assigned, blank, placeholder):
            observation.refresh_from_db()
        ready_archive.refresh_from_db()
        self.assertTrue(assigned.taxon_verified)
        self.assertIsNotNone(assigned.taxon_verified_at)
        self.assertFalse(blank.taxon_verified)
        self.assertFalse(placeholder.taxon_verified)
        self.assertEqual(ready_archive.taxon_status, "TV")

    def test_verification_next_file_follows_filtered_capture_order(self):
        """Follow display order for Skip and Save even when capture and database order differ."""
        old = MediaFileFactory(parent=self.archive, captured_at=timezone.now() - timedelta(days=1))
        new = MediaFileFactory(parent=self.archive, captured_at=timezone.now())
        for media in (old, new):
            AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=False)
        other = MediaFileFactory(parent=self.archive, captured_at=timezone.now() - timedelta(hours=12))
        AnimalObservationFactory(mediafile=other, taxon_verified=False)
        queue_url = reverse("caidapp:verify_taxa", args=[self.archive.pk]) + f"?taxon={self.taxon.pk}&page=bogus"
        queue = self.client.get(queue_url)
        self.assertEqual(queue.status_code, 200)
        self.assertEqual(
            [card["media"].pk for card in queue.context["cards"]], [new.pk, old.pk]
        )
        query = urlencode({"uploadedarchive_id": self.archive.pk, "next": queue_url})
        review_url = reverse("caidapp:verify_taxon_mediafile", args=[new.pk]) + "?" + query
        expected = reverse("caidapp:verify_taxon_mediafile", args=[old.pk]) + "?" + query
        self.assertEqual(self.client.get(review_url).context["skip_url"], expected)
        observation = new.observations.get()
        response = self.client.post(
            review_url,
            {
                "editor_revision": self.client.get(review_url).context["editor_revision"],
                "taxa-TOTAL_FORMS": 1,
                "taxa-INITIAL_FORMS": 1,
                "taxa-0-id": observation.pk,
                "taxa-0-taxon": self.taxon.pk,
                "taxa-0-taxon_verified": "on",
            },
        )
        self.assertRedirects(response, expected, fetch_redirect_response=False)

    def test_empty_archive_does_not_offer_handoff(self):
        """Keep archive actions consistent with the identification handoff queue."""
        self.member.workgroup_admin = True
        self.member.save()
        archive = UploadedArchiveFactory(owner=self.member, taxon_status="TV")
        mediafile = MediaFileFactory(parent=archive)
        mediafile.observations.update(taxon_verified=True)
        self.assertFalse(taxon_archive_actions(self.member, archive)["send"])
        AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, taxon_verified=True)
        self.assertTrue(taxon_archive_actions(self.member, archive)["send"])

    def test_queue_tracks_partial_classification_excludes_running_and_bounds_to_workgroup(self):
        """Include a standalone mixed file and exclude archives still importing."""
        media = MediaFileFactory(parent=self.archive, sequence=None)
        AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=True)
        AnimalObservationFactory(mediafile=media, taxon=None, taxon_verified=True)
        running = UploadedArchiveFactory(owner=self.member, taxon_status="TAIP")
        in_progress = MediaFileFactory(parent=running)
        self.assertEqual(list(models.get_mediafiles_with_missing_taxon(self.member)), [media])
        response = self.client.get(reverse("caidapp:verify_taxa"))
        self.assertTemplateUsed(response, "caidapp/taxon_verification.html")
        self.assertEqual(response.context["verify_count"], 0)
        self.assertEqual(response.context["missing_count"], 1)
        self.assertEqual(response.context["absence_count"], 0)
        self.assertNotContains(response, reverse("caidapp:verify_taxon_mediafile", args=[in_progress.pk]))
        foreign = MediaFileFactory()
        self.assertEqual(
            self.client.get(reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[foreign.pk])).status_code,
            404,
        )

    def test_bulk_selection_verifies_only_assigned_taxa_with_taxon_permission(self):
        """Limit verification to the requested media and leave all unresolved observations pending."""
        media = MediaFileFactory(parent=self.archive)
        assigned = AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=False)
        unassigned = AnimalObservationFactory(mediafile=media, taxon=None, taxon_verified=False)
        empty = MediaFileFactory(parent=self.archive)
        response = self.verify(
            reverse("caidapp:sequences") + "?show_overview_button=true&taxon_verified=false",
            {"selected_mediafile_ids": [media.pk, empty.pk], "btnBulkProcessing_set_taxon_verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        assigned.refresh_from_db()
        unassigned.refresh_from_db()
        self.assertTrue(assigned.taxon_verified)
        self.assertIsNotNone(assigned.taxon_verified_at)
        self.assertFalse(unassigned.taxon_verified)
        self.assertFalse(empty.observations.get().taxon_verified)
        self.assertTrue(models.get_mediafiles_with_missing_verification(self.member).filter(pk=media.pk).exists())

    def test_review_keeps_suggestion_local_and_omits_editor(self):
        """Keep two independent assignments and offer a suggestion only for its own row."""
        media = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=True)
        target = AnimalObservationFactory(mediafile=media, taxon=None, predicted_taxon=self.taxon, taxon_verified=False)
        url = reverse("caidapp:verify_taxon_mediafile", args=[media.pk])
        response = self.client.get(url)
        self.assertContains(response, f'id="taxon-observation-{target.pk}"')
        self.assertContains(response, f'data-prediction="{self.taxon.pk}"', count=1)
        self.assertNotContains(response, "Edit bounding boxes")
        self.assertNotContains(response, "Verify this taxon")
        self.assertContains(response, 'name="verify_row"')
        self.assertContains(response, "select2.full.js")

    def test_annotation_confirms_placeholder_without_creating_an_object(self):
        """Explicitly clear no detection from both queues while preserving the placeholder."""
        media = MediaFileFactory(parent=self.archive)
        placeholder = media.observations.get()
        url = reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[media.pk])
        response = self.client.get(url)
        self.assertTemplateUsed(response, "caidapp/taxon_review.html")
        self.assertContains(response, "Confirm no detection")
        response = self.client.post(
            url,
            {
                "editor_revision": self.client.get(url).context["editor_revision"],
                "taxa-TOTAL_FORMS": 1,
                "taxa-INITIAL_FORMS": 1,
                "taxa-0-id": placeholder.pk,
                "taxa-0-confirm_no_detection": "on",
            },
        )
        self.assertRedirects(response, reverse("caidapp:taxon_processing"), fetch_redirect_response=False)
        placeholder.refresh_from_db()
        self.assertTrue(placeholder.is_no_detection_placeholder)
        self.assertTrue(placeholder.taxon_verified)
        self.assertIsNone(placeholder.taxon_id)
        self.assertFalse(models.get_mediafiles_with_missing_verification(self.member).exists())

    def test_verification_queue_respects_observation_selection_and_taxon_filter(self):
        """Verify only the selected observation that matches the active taxon filter."""
        media = MediaFileFactory(parent=self.archive)
        selected = AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=False)
        sibling = AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=False)
        different_taxon = AnimalObservationFactory(mediafile=media, taxon=TaxonFactory(), taxon_verified=False)
        foreign = AnimalObservationFactory(taxon=self.taxon, taxon_verified=False)
        url = reverse("caidapp:verify_taxa") + f"?taxon={self.taxon.pk}"
        response = self.verify(
            url,
            {
                "selected_taxon_observation_ids": [selected.pk, different_taxon.pk, foreign.pk],
                "btnVerifyTaxonObservations": "1",
            },
        )
        self.assertRedirects(response, url, fetch_redirect_response=False)
        for observation in (selected, sibling, different_taxon, foreign):
            observation.refresh_from_db()
        self.assertTrue(selected.taxon_verified)
        self.assertEqual(selected.updated_by, self.member)
        self.assertFalse(sibling.taxon_verified)
        self.assertFalse(different_taxon.taxon_verified)
        self.assertFalse(foreign.taxon_verified)

    def test_replacing_verified_taxon_requires_fresh_verification(self):
        """A focused correction reopens verification unless the replacement is explicitly verified."""
        media = MediaFileFactory(parent=self.archive)
        reviewed = AnimalObservationFactory(mediafile=media, taxon=self.taxon, taxon_verified=True)
        replacement = TaxonFactory()
        url = reverse("caidapp:verify_taxon_mediafile", args=[media.pk])
        post_data = {
            "editor_revision": self.client.get(url).context["editor_revision"],
            "taxa-TOTAL_FORMS": 1,
            "taxa-INITIAL_FORMS": 1,
            "taxa-0-id": reviewed.pk,
            "taxa-0-taxon": replacement.pk,
        }
        response = self.client.post(url, post_data)
        self.assertRedirects(response, url, fetch_redirect_response=False)
        reviewed.refresh_from_db()
        self.assertEqual(reviewed.taxon, replacement)
        self.assertFalse(reviewed.taxon_verified)
        post_data["editor_revision"] = self.client.get(url).context["editor_revision"]
        response = self.client.post(url, {**post_data, "taxa-0-taxon_verified": "on"})
        self.assertRedirects(response, reverse("caidapp:verify_taxa"), fetch_redirect_response=False)
        reviewed.refresh_from_db()
        self.assertTrue(reviewed.taxon_verified)

    def test_sequence_propagation_preserves_absence_and_only_replaces_on_request(self):
        """Default propagation fills missing taxa and explicit replacement reopens verification."""
        sequence = SequenceFactory(uploaded_archive=self.archive)
        media = MediaFileFactory(parent=self.archive, sequence=sequence)
        other = TaxonFactory()
        reviewed = AnimalObservationFactory(mediafile=media, taxon=other, taxon_verified=True)
        missing = AnimalObservationFactory(mediafile=media, taxon=None, taxon_verified=False)
        empty = MediaFileFactory(parent=self.archive, sequence=sequence)
        self.assertEqual(views_mediafile._set_taxon_for_sequence(media, self.taxon, self.member), 1)
        reviewed.refresh_from_db()
        missing.refresh_from_db()
        self.assertEqual(reviewed.taxon, other)
        self.assertEqual(missing.taxon, self.taxon)
        self.assertEqual(
            views_mediafile._set_taxon_for_sequence(media, self.taxon, self.member, replace_existing=True), 1
        )
        reviewed.refresh_from_db()
        self.assertEqual(reviewed.taxon, self.taxon)
        self.assertFalse(reviewed.taxon_verified)
        self.assertTrue(empty.observations.get().is_no_detection_placeholder)

    def test_handoff_rejects_taxa_absent_from_archive(self):
        """Require a recorded taxon and return to the archive queue on success."""
        self.member.workgroup_admin = True
        self.member.save()
        self.archive.taxon_status = "TKN"
        self.archive.save()
        media = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory(mediafile=media, taxon=self.taxon)
        absent = TaxonFactory()
        url = reverse("caidapp:select_taxon_for_identification", args=[self.archive.pk])
        response = self.client.post(url, {"taxon_for_identification": absent.pk})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Select a valid choice")
        self.archive.refresh_from_db()
        self.assertFalse(self.archive.is_for_identification)
        response = self.client.post(url, {"taxon_for_identification": self.taxon.pk})
        self.assertRedirects(
            response, reverse("caidapp:uploads_ready_for_identification"), fetch_redirect_response=False
        )
        self.archive.refresh_from_db()
        self.assertEqual(self.archive.taxon_for_identification, self.taxon)
