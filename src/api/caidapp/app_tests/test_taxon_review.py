from caidapp import models, views_mediafile
from django.test import TestCase
from django.urls import reverse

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
        self.assertContains(response, reverse("caidapp:verify_taxon_mediafile", args=[media.pk]))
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
        response = self.client.post(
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
        response = self.client.post(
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
