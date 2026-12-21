from unittest.mock import patch

from caidapp import models
from caidapp.app_tests.factories import (
    AlbumFactory,
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    LocalityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from django.test import TestCase
from django.urls import reverse


class DestructiveReviewTest(TestCase):
    def setUp(self):
        """Log in a workgroup admin owning an upload with two media files."""
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.upload = UploadedArchiveFactory(owner=self.member)
        self.file = MediaFileFactory(parent=self.upload, original_filename="herd.jpg")
        self.other = MediaFileFactory(parent=self.upload, original_filename="other.jpg")

    def review(self, url):
        """Open the confirmation page and return its delete review token as post data."""
        response = self.client.get(url)
        self.assertContains(response, "Cancel")
        return {"delete_review": response.context["delete_review"]}

    def test_file_requires_current_review_and_preserves_siblings(self):
        """Delete a media file only with a review that matches its current observations and keep its sibling."""
        url = reverse("caidapp:delete_mediafile", args=[self.file.pk])
        AnimalObservationFactory.create_batch(2, mediafile=self.file)
        review = self.review(url)
        self.assertContains(self.client.get(url), "herd.jpg")
        self.client.post(url)
        self.assertEqual(self.file.observations.count(), 2)
        AnimalObservationFactory(mediafile=self.file)
        self.client.post(url, review)
        self.assertEqual(self.file.observations.count(), 3)
        self.client.post(url, self.review(url))
        self.assertFalse(models.MediaFile.objects.filter(pk=self.file.pk).exists())
        self.other.refresh_from_db()
        self.upload.refresh_from_db()
        self.assertEqual(self.upload.import_mapping["source_archive_deleted_paths"], ["herd.jpg"])

    def test_upload_rechecks_processing_and_scope(self):
        """Reject an upload deletion when its media files or processing state changed after the review."""
        url = reverse("caidapp:delete_upload", args=[self.upload.pk, "caidapp:uploads"])
        review = self.review(url)
        MediaFileFactory(parent=self.upload)
        self.client.post(url, review)
        self.upload.refresh_from_db()
        current = self.review(url)
        models.UploadedArchive.objects.filter(pk=self.upload.pk).update(taxon_status="TAIP")
        self.client.post(url, current)
        self.file.refresh_from_db()
        models.UploadedArchive.objects.filter(pk=self.upload.pk).update(taxon_status=self.upload.taxon_status)
        self.client.post(url, self.review(url))
        self.assertFalse(models.MediaFile.objects.filter(parent=self.upload).exists())

    def test_album_and_identity_keep_observations(self):
        """Keep observations when deleting an album and clear only their identity when deleting an identity."""
        album = AlbumFactory(owner=self.member)
        album.mediafiles.add(self.file)
        identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        observation = AnimalObservationFactory(mediafile=self.file, identity=identity)
        url = reverse("caidapp:delete_album", args=[album.hash])
        self.client.post(url, self.review(url))
        self.assertFalse(models.Album.objects.filter(pk=album.pk).exists())
        observation.refresh_from_db()
        self.assertEqual(observation.identity, identity)
        url = reverse("caidapp:delete_individual_identity", args=[identity.pk])
        self.client.post(url, self.review(url))
        observation.refresh_from_db()
        self.assertIsNone(observation.identity)

    def test_merge_preserves_notes_coordinates_and_links(self):
        """Merge localities after a fresh review and keep both notes, the coordinates and media file links."""
        source = LocalityFactory(owner=self.member, location="50.1,14.4", note="First note")
        target = LocalityFactory(owner=self.member, location="51.2,15.3", note="Second note")
        self.file.locality = source
        self.file.save()
        self.upload.update_location_in_mediafiles(source)
        url = reverse("caidapp:merge_localities", args=[source.pk, target.pk])
        review = self.review(url)
        source.refresh_from_db()
        target.refresh_from_db()
        self.assertEqual(target.note, "Second note")
        models.Locality.objects.filter(pk=target.pk).update(note="Edited note")
        self.client.post(url, review)
        source.refresh_from_db()
        with patch("caidapp.services.sequences.schedule_upload_sequences") as schedule:
            self.client.post(url, self.review(url))
            schedule.assert_called_once_with(self.upload.pk)
        target.refresh_from_db()
        self.assertIn("Edited note", target.note)
        self.assertIn("First note", target.note)
        self.assertIn("50.1", target.note)
        self.assertIn("51.2", str(target.location))
        self.file.refresh_from_db()
        self.upload.refresh_from_db()
        self.assertEqual(self.file.locality, target)
        self.assertEqual(self.upload.locality_at_upload_object, target)
        self.assertFalse(models.Locality.objects.filter(pk=source.pk).exists())

    def test_observation_review_is_scoped_and_keeps_sibling(self):
        """Delete only the reviewed observation and hide deletion pages for records of other workgroups."""
        first, second = AnimalObservationFactory.create_batch(2, mediafile=self.file)
        url = reverse("caidapp:observation_delete", args=[first.pk])
        token = self.review(url)
        self.client.post(reverse("caidapp:observation_delete", args=[second.pk]), token)
        self.client.post(url, token)
        self.assertEqual(list(self.file.observations.all()), [second])
        self.assertEqual(
            self.client.get(reverse("caidapp:delete_mediafile", args=[MediaFileFactory().pk])).status_code, 404
        )
        self.assertEqual(
            self.client.get(reverse("caidapp:observation_delete", args=[AnimalObservationFactory().pk])).status_code,
            404,
        )

    def test_private_merge_adopts_missing_coordinates_and_rechecks_files(self):
        """Hide private locality details in the merge review and adopt the source coordinates after a recheck."""
        source = LocalityFactory(
            owner=self.member,
            location="50.1,14.4",
            name="Secret grove",
            note="Secret note",
            preserve_exact_coordinates=True,
        )
        target = LocalityFactory(owner=self.member, location=None)
        session = self.client.session
        session["private_mode"] = True
        session["merge_localities_suggestions"] = [[source.pk, target.pk, 1]]
        session.save()
        url = reverse("caidapp:merge_localities", args=[source.pk, target.pk])
        suggestions = self.client.get(reverse("caidapp:suggest_merge_localities"))
        self.assertContains(suggestions, url)
        self.assertNotContains(suggestions, source.name)
        response = self.client.get(url)
        for value in ("Secret grove", "Secret note", "50.1,14.4"):
            self.assertNotContains(response, value)
        models.MediaFile.objects.filter(pk=self.file.pk).update(locality=source)
        self.client.post(url, {"delete_review": response.context["delete_review"]})
        source.refresh_from_db()
        self.client.post(url, self.review(url))
        target.refresh_from_db()
        self.assertIn("50.1", str(target.location))
        self.assertTrue(target.preserve_exact_coordinates)

    def test_notification_only_removes_current_inbox_entry(self):
        """Remove the notification only from the current member's inbox."""
        notification = models.Notification.objects.create(message="Completed")
        other = CaidUserFactory()
        for member in [self.member, other]:
            notification.recipients.create(user=member)
        url = reverse("caidapp:notification-delete", args=[notification.pk])
        self.client.post(url, self.review(url))
        self.assertEqual(list(notification.recipients.values_list("user_id", flat=True)), [other.pk])

    def test_merge_suggestions_and_review_respect_workspace(self):
        """Hide and refuse merge suggestions that involve a locality outside the member's workspace."""
        source = LocalityFactory(owner=self.member)
        other = LocalityFactory(name="Outside workspace")
        session = self.client.session
        session["merge_localities_suggestions"] = [[source.pk, other.pk, 1]]
        session.save()
        self.assertNotContains(self.client.get(reverse("caidapp:suggest_merge_localities")), other.name)
        url = reverse("caidapp:merge_localities", args=[source.pk, other.pk])
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post(url).status_code, 404)
        source.refresh_from_db()

    def test_permission_revoked_before_confirmation(self):
        """Refuse a reviewed deletion once the member has lost edit permission."""
        url = reverse("caidapp:delete_mediafile", args=[self.file.pk])
        review = self.review(url)
        self.member.workgroup_admin = False
        self.member.admin = False
        self.member.is_observer = True
        self.member.save()
        self.assertEqual(self.client.post(url, review).status_code, 403)
        self.file.refresh_from_db()
