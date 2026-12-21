"""Reclassification UI submits only authorized, explicit media scopes."""

from unittest.mock import PropertyMock, patch

from caidapp.models import NotificationRecipient, UploadedArchive
from caidapp.reclassification_tasks import prepare_reclassification
from django.core.exceptions import ValidationError
from django.test import Client, TestCase
from django.urls import reverse

from .factories import CaidUserFactory, MediaFileFactory, SequenceFactory, UploadedArchiveFactory


class ReclassificationViewsTest(TestCase):
    def setUp(self):
        """Authenticate a staff member and prepare an accessible upload."""
        self.member = CaidUserFactory()
        self.user = self.member.user
        self.user.is_staff = True
        self.user.save(update_fields=["is_staff"])
        self.client.force_login(self.user)
        self.archive = UploadedArchiveFactory(owner=self.member)
        self.detail = reverse("caidapp:uploadedarchive_detail", args=[self.archive.pk])
        self.start = reverse("caidapp:start_reclassification", args=[self.archive.pk])

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_staff_upload_action_is_post_only_and_redirects_to_progress(self, start):
        """Render the action and submit an entire upload through the POST route."""
        self.assertContains(self.client.get(self.detail), self.start)
        self.assertEqual(self.client.get(self.start).status_code, 405)
        self.assertRedirects(self.client.post(self.start), self.detail, fetch_redirect_response=False)
        start.assert_called_once_with(self.archive.pk, requested_by=self.member)

    def test_retired_source_archive_retains_original_export_and_registered_media_actions(self):
        """Hide unavailable source ZIP actions while retaining processing of registered originals."""
        self.archive.archivefile = "missing-retired-source.zip"
        self.archive.save(update_fields=["archivefile"])

        response = self.client.get(self.detail)

        self.assertContains(response, reverse("caidapp:export_original_media", args=[self.archive.pk]))
        self.assertContains(response, self.start)
        self.assertContains(response, reverse("caidapp:start_capture_times", args=[self.archive.pk]))
        self.assertNotContains(response, reverse("caidapp:run_taxon_classification_force_init", args=[self.archive.pk]))
        self.assertNotContains(response, "Download uploaded archive")

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_upload_action_requires_csrf_and_staff(self, start):
        """Reject unchecked POST and ordinary workgroup members even when they own the upload."""
        checked_client = Client(enforce_csrf_checks=True)
        checked_client.force_login(self.user)
        self.assertEqual(checked_client.post(self.start).status_code, 403)
        self.user.is_staff = False
        self.user.save(update_fields=["is_staff"])
        self.assertNotContains(self.client.get(self.detail), self.start)
        self.assertEqual(self.client.post(self.start).status_code, 403)
        self.assertEqual(self.client.post(reverse("caidapp:sequences"), {"btnReclassifyTaxa": "1"}).status_code, 403)
        start.assert_not_called()

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_staff_upload_action_requires_upload_access(self, start):
        """Do not let staff processing through a different workgroup's direct upload URL."""
        inaccessible = UploadedArchiveFactory()
        response = self.client.post(reverse("caidapp:start_reclassification", args=[inaccessible.pk]))
        self.assertEqual(response.status_code, 404)
        start.assert_not_called()

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_bulk_selection_respects_sequence_deselection(self, start):
        """Send only the media files that contain the selected observations."""
        sequence = SequenceFactory(uploaded_archive=self.archive)
        selected, excluded = MediaFileFactory.create_batch(2, parent=self.archive, sequence=sequence)
        url = reverse("caidapp:library")
        self.assertContains(self.client.get(url), 'name="btnReclassifyTaxa"')
        response = self.client.post(
            url,
            {
                "btnReclassifyTaxa": "1",
                "selected_observation_ids": list(selected.observations.values_list("pk", flat=True)),
            },
        )
        self.assertRedirects(response, self.detail, fetch_redirect_response=False)
        start.assert_called_once_with(self.archive.pk, media_ids=[selected.pk], requested_by=self.member)

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_all_filtered_bulk_selection_across_pages(self, start):
        """The Sequences and Library browsers send every matching accessible file across pages."""
        images = MediaFileFactory.create_batch(25, parent=self.archive)
        video = MediaFileFactory(parent=self.archive, media_type="video")
        # The Library has no media-type filter, so it filters by upload. A video in another upload
        # stays out of both scopes.
        MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member), media_type="video")
        variants = (
            ("sequences", f"{reverse('caidapp:sequences')}?media_type=image&per_page=12", images),
            ("library", f"{reverse('caidapp:library')}?uploadedarchive={self.archive.pk}&per_page=12", [*images, video]),
        )
        for view_name, url, expected in variants:
            with self.subTest(view=view_name):
                response = self.client.post(url, {"btnReclassifyTaxa": "1", "select_all_filtered": "on"})
                self.assertRedirects(response, self.detail, fetch_redirect_response=False)
                start.assert_called_once_with(
                    self.archive.pk, media_ids=sorted(media.pk for media in expected), requested_by=self.member
                )
                start.reset_mock()

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_bulk_selection_rejects_multiple_uploads_and_empty_scope(self, start):
        """Require an explicit, single-upload scope for the classification task."""
        first = MediaFileFactory(parent=self.archive)
        second = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member))
        url = reverse("caidapp:sequences")
        response = self.client.post(url, {"btnReclassifyTaxa": "1", "selected_mediafile_ids": [first.pk, second.pk]})
        self.assertRedirects(response, url, fetch_redirect_response=False)
        self.assertRedirects(self.client.post(url, {"btnReclassifyTaxa": "1"}), url, fetch_redirect_response=False)
        start.assert_not_called()

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_busy_upload_shows_validation_message_and_progress(self, start):
        """Expose the current progress and service validation error on the upload detail."""
        start.side_effect = ValidationError("A reclassification is already running.")
        with patch.object(UploadedArchive, "reclassification_status", new_callable=PropertyMock) as status:
            status.return_value = {"state": "running", "processed": 3, "total": 8, "updated": 2}
            response = self.client.post(self.start, follow=True)
        self.assertContains(response, "A reclassification is already running.")
        self.assertContains(response, "3 of 8 observations processed")
        self.assertContains(response, "Refresh progress")

    @patch("caidapp.reclassification_tasks._publish")
    def test_progress_endpoint_tracks_real_run_and_rejects_foreign_upload(self, publish):
        """Check status transitions, including a selection containing only placeholders."""
        status_url = reverse("caidapp:reclassification_status", args=[self.archive.pk])
        with self.captureOnCommitCallbacks(execute=True):
            self.client.post(self.start)
        self.assertEqual(self.client.get(status_url).json()["state"], "queued")
        self.assertContains(self.client.get(self.detail), status_url)
        prepare_reclassification(publish.call_args.args[1])
        self.assertEqual(self.client.get(status_url).json()["state"], "done")
        self.assertContains(self.client.get(self.detail), "No images with eligible bounding boxes")
        notice = NotificationRecipient.objects.get(user=self.member, notification__link_label="View upload")
        self.assertEqual(notice.notification.get_link_url(), self.detail)
        foreign = UploadedArchiveFactory()
        url = reverse("caidapp:reclassification_status", args=[foreign.pk])
        self.assertEqual(self.client.get(url).status_code, 404)
