"""Interleaved submissions from independent editors in one login session."""

from caidapp import models
from caidapp.app_tests.factories import (
    AlbumFactory,
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)
from django.test import TestCase
from django.urls import reverse


def fields(response):
    """Collect the hidden review fields from the response context into a POST dictionary."""
    data = {}
    for key, value in response.context["fields"]:
        data.setdefault(key, []).append(value)
    return data


class ObservationReviewTest(TestCase):
    def setUp(self):
        """Create an admin, a two-file sequence with one unverified observation per media file, and review URLs."""
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(
            owner=self.member, import_finished=True, contains_single_taxon=False, taxon_status="TKN"
        )
        self.sequence = SequenceFactory(uploaded_archive=self.archive)
        self.media = MediaFileFactory(parent=self.archive, sequence=self.sequence, original_filename="north.jpg")
        self.other = MediaFileFactory(parent=self.archive, sequence=self.sequence, original_filename="south.jpg")
        self.taxon = TaxonFactory(name="Lynx")
        self.first = AnimalObservationFactory(mediafile=self.media, taxon=self.taxon, taxon_verified=False)
        self.second = AnimalObservationFactory(mediafile=self.other, taxon=self.taxon, taxon_verified=False)
        self.editor = reverse("caidapp:media_file_update", args=[self.media.pk])
        self.queue = reverse("caidapp:verify_taxa")

    def test_explicit_absence_review_rejects_new_sibling_at_both_stages(self):
        """Reject marking a media file empty at preview and confirmation after another observation was added."""
        revision = self.client.get(self.editor).context["editor_revision"]
        request = {"editor_revision": revision, "mark_empty_image": "1"}
        review = self.client.post(self.editor, request)
        self.assertContains(review, f"Observation #{self.first.pk}")
        self.assertContains(review, "north.jpg")
        self.assertNotContains(review, "south.jpg")
        added = AnimalObservationFactory(mediafile=self.media, taxon=self.taxon, taxon_verified=True)
        for data in (request, fields(review), {"mark_empty_image": "1"}):
            self.assertContains(self.client.post(self.editor, data), "Nothing was saved", status_code=409)
        self.first.refresh_from_db()
        added.refresh_from_db()
        self.assertTrue(added.taxon_verified)
        self.assertFalse(self.first.is_no_detection_placeholder)

    def test_stale_save_cannot_erase_another_tab_note_or_album(self):
        """Reject a stale editor save so a note and album membership set in another tab survive."""
        page = self.client.get(self.editor)
        album = AlbumFactory(owner=self.member)
        album.mediafiles.add(self.media)
        models.MediaFile.objects.filter(pk=self.media.pk).update(note="New note")
        response = self.client.post(
            self.editor,
            {
                "editor_revision": page.context["editor_revision"],
                "note": "Old note",
                "observations-INITIAL_FORMS": 0,
                "observations-TOTAL_FORMS": 0,
            },
        )
        self.assertEqual(response.status_code, 409)
        self.media.refresh_from_db()
        self.assertEqual(self.media.note, "New note")
        self.assertTrue(album.mediafiles.filter(pk=self.media.pk).exists())

    def test_focused_review_cannot_verify_a_replaced_taxon(self):
        """Reject verifying an observation whose taxon was replaced after the focused review page loaded."""
        url = reverse("caidapp:verify_taxon_mediafile", args=[self.media.pk])
        page = self.client.get(url)
        replacement = TaxonFactory(name="Wolf")
        models.AnimalObservation.objects.filter(pk=self.first.pk).update(taxon=replacement)
        response = self.client.post(
            url,
            {
                "editor_revision": page.context["editor_revision"],
                "taxa-TOTAL_FORMS": 1,
                "taxa-INITIAL_FORMS": 1,
                "taxa-0-id": self.first.pk,
                "taxa-0-taxon": self.taxon.pk,
                "taxa-0-taxon_verified": "on",
            },
        )
        self.assertEqual(response.status_code, 409)
        self.first.refresh_from_db()
        self.assertEqual(self.first.taxon, replacement)
        self.assertFalse(self.first.taxon_verified)

    def test_sequence_propagation_checks_other_files_before_saving_editor(self):
        """Reject sequence taxon propagation, and the editor save with it, when another media file changed."""
        page = self.client.get(self.editor)
        models.AnimalObservation.objects.filter(pk=self.second.pk).update(taxon_verified=True)
        response = self.client.post(
            self.editor,
            {
                "editor_revision": page.context["editor_revision"],
                "sequence_revision": page.context["sequence_revision"],
                "save_set_taxon_sequence": "1",
                "replace_sequence_taxa": "on",
                "note": "Do not save",
            },
        )
        self.assertEqual(response.status_code, 409)
        self.media.refresh_from_db()
        self.assertNotEqual(self.media.note, "Do not save")

    def test_legacy_links_never_verify_a_session_page_or_prediction(self):
        """Ignore legacy GET links that used to verify a session page or confirm a predicted taxon."""
        session = self.client.session
        session["mediafile_ids_page"] = [self.other.pk]
        session.save()
        self.first.predicted_taxon = self.taxon
        self.first.taxon = None
        self.first.save()
        self.client.get(reverse("caidapp:taxons_on_page_are_overviewed"))
        self.client.get(reverse("caidapp:confirm_prediction", args=[self.media.pk]))
        self.first.refresh_from_db()
        self.second.refresh_from_db()
        self.assertIsNone(self.first.taxon)
        self.assertFalse(self.second.taxon_verified)

    def test_interleaved_queue_reviews_bind_selected_rows_and_recheck_boxes(self):
        """Bind each queue review to its selected observation and reject it once that observation's bbox changed."""

        def review(row):
            return self.client.post(
                self.queue,
                {
                    "btnVerifyTaxonObservations": "1",
                    "selected_taxon_observation_ids": [row.pk],
                },
            )

        a, b = review(self.first), review(self.second)
        self.assertContains(a, "north.jpg")
        self.assertNotContains(a, "south.jpg")
        self.assertContains(b, "south.jpg")
        self.assertEqual(self.client.post(self.queue, fields(a)).status_code, 302)
        models.AnimalObservation.objects.filter(pk=self.second.pk).update(bbox_width=0.25)
        self.assertEqual(self.client.post(self.queue, fields(b)).status_code, 409)
        self.first.refresh_from_db()
        self.second.refresh_from_db()
        self.assertTrue(self.first.taxon_verified)
        self.assertFalse(self.second.taxon_verified)

    def test_file_verification_reviews_all_objects_and_can_reopen_them(self):
        """Verify and reopen every observation of the selected media file without touching other media files."""
        sibling = AnimalObservationFactory(mediafile=self.media, taxon=self.taxon, taxon_verified=False)
        url = reverse("caidapp:sequences")
        for verify in (True, False):
            review = self.client.post(
                url,
                {
                    "btnBulkProcessing_id_taxon_verified": "verify" if verify else "reopen",
                    "selected_mediafile_ids": [self.media.pk],
                },
            )
            self.assertContains(review, "Verify 2 observations" if verify else "Reopen 2 observations")
            self.assertEqual(self.client.post(url, fields(review)).status_code, 302)
            for row in (self.first, sibling):
                row.refresh_from_db()
                self.assertEqual(row.taxon_verified, verify)
        self.second.refresh_from_db()
        self.assertFalse(self.second.taxon_verified)

    def test_file_taxon_assignment_skips_ambiguous_animals(self):
        """Skip media files with multiple observations when assigning a taxon by media file."""
        sibling = AnimalObservationFactory(mediafile=self.media, taxon=self.taxon)
        replacement = TaxonFactory(name="Wolf")
        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnBulkProcessing_id_taxon": "1",
                "selected_mediafile_ids": [self.media.pk, self.other.pk],
                "taxon": replacement.pk,
            },
            follow=True,
        )
        self.assertContains(response, "Skipped 1 media file with multiple observations")
        for row in (self.first, sibling):
            row.refresh_from_db()
            self.assertEqual(row.taxon, self.taxon)
        self.second.refresh_from_db()
        self.assertEqual(self.second.taxon, replacement)

    def test_review_cannot_discard_a_new_identity_assignment(self):
        """Reject the empty-file confirmation after an identity was assigned to the observation."""
        revision = self.client.get(self.editor).context["editor_revision"]
        review = self.client.post(self.editor, {"editor_revision": revision, "mark_empty_image": "1"})
        identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        self.first.identity = identity
        self.first.save()
        self.assertEqual(self.client.post(self.editor, fields(review)).status_code, 409)
        self.first.refresh_from_db()
        self.assertEqual(self.first.identity, identity)

    def test_manual_assignment_preserves_sibling_edit_from_another_tab(self):
        """Reject a stale manual assignment so a sibling observation's identity set in another tab survives."""
        self.member.workgroup.check_taxon_before_identification = False
        self.member.workgroup.save(update_fields=["check_taxon_before_identification"])
        self.archive.is_for_identification = True
        self.archive.save(update_fields=["is_for_identification"])
        sibling = AnimalObservationFactory(mediafile=self.media, taxon=self.taxon)
        identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        url = reverse("caidapp:manual_identification_mediafile", args=[self.media.pk])
        page = self.client.get(url)
        self.assertContains(page, 'name="editor_revision"')
        models.AnimalObservation.objects.filter(pk=sibling.pk).update(identity=identity)
        response = self.client.post(
            url,
            {
                "editor_revision": page.context["editor_revision"],
                "assignments-TOTAL_FORMS": 2,
                "assignments-INITIAL_FORMS": 2,
                "assignments-0-id": self.first.pk,
                "assignments-0-identity": identity.pk,
                "assignments-1-id": sibling.pk,
                "assignments-1-identity": "",
            },
        )
        self.assertEqual(response.status_code, 409)
        sibling.refresh_from_db()
        self.first.refresh_from_db()
        self.assertEqual(sibling.identity, identity)
        self.assertIsNone(self.first.identity_id)

    def test_review_cannot_expand_to_more_files_or_switch_direction(self):
        """Reject a confirmed review that adds media files or switches between verify and reopen."""
        url = reverse("caidapp:sequences")
        review = self.client.post(
            url,
            {
                "btnBulkProcessing_id_taxon_verified": "verify",
                "selected_mediafile_ids": [self.media.pk],
            },
        )
        post = fields(review)
        self.assertEqual(
            self.client.post(
                url,
                {
                    **post,
                    "selected_mediafile_ids": [self.media.pk, self.other.pk],
                },
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.post(
                url,
                {
                    **post,
                    "btnBulkProcessing_id_taxon_verified": "reopen",
                },
            ).status_code,
            409,
        )
        self.assertFalse(
            models.AnimalObservation.objects.filter(mediafile__parent=self.archive, taxon_verified=True).exists()
        )
