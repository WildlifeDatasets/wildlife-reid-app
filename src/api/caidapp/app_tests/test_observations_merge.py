"""The Observations page replaces the Sequences page for browsing media files."""

from caidapp import models
from django.test import TestCase
from django.urls import reverse

from .factories import (
    AlbumFactory,
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    LocalityFactory,
    MediaFileFactory,
    SequenceFactory,
    UploadedArchiveFactory,
)


class SequencesRedirectTest(TestCase):
    """Old Sequences links open the Observations page with the same selection."""

    def setUp(self):
        """Log in a member with an upload."""
        self.member = CaidUserFactory()
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member)

    def test_sequences_page_redirects_with_translated_filters(self):
        """Translate the Sequences query names into Observations filters."""
        locality = LocalityFactory(owner=self.member)
        identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        response = self.client.get(
            reverse("caidapp:sequences"),
            {
                "uploadedarchive_id": self.archive.pk,
                "individual_identity_id": identity.pk,
                "locality_hash": locality.hash,
                "album_hash": "abc",
                "view": "list",
                "unknown": "dropped",
            },
        )
        self.assertEqual(response.status_code, 302)
        location = response["Location"]
        self.assertTrue(location.startswith(reverse("caidapp:observations") + "?"))
        for expected in (
            f"uploadedarchive={self.archive.pk}",
            f"identity={identity.pk}",
            f"locality={locality.pk}",
            "album=abc",
            "view=list",
        ):
            self.assertIn(expected, location)
        self.assertNotIn("unknown", location)

    def test_multiple_identities_are_kept(self):
        """The identity list's bulk link selects every chosen identity."""
        first, second = IndividualIdentityFactory.create_batch(2, owner_workgroup=self.member.workgroup)
        other = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        mediafile = MediaFileFactory(parent=self.archive)
        kept = [
            AnimalObservationFactory(mediafile=mediafile, identity=first),
            AnimalObservationFactory(mediafile=mediafile, identity=second),
        ]
        AnimalObservationFactory(mediafile=mediafile, identity=other)
        response = self.client.get(
            reverse("caidapp:sequences"), {"individual_identity_ids": [first.pk, second.pk]}, follow=True
        )
        shown = {obs.id for group in response.context["observation_groups"] for obs in group["observations"]}
        self.assertEqual(shown, {observation.id for observation in kept})

    def test_old_links_to_foreign_records_show_nothing_foreign(self):
        """Filters naming another workgroup's records never reveal their observations."""
        outsider = CaidUserFactory()
        foreign_archive = UploadedArchiveFactory(owner=outsider)
        foreign_identity = IndividualIdentityFactory(owner_workgroup=outsider.workgroup)
        foreign_album = AlbumFactory(owner=outsider)
        foreign_file = MediaFileFactory(parent=foreign_archive)
        foreign_album.mediafiles.add(foreign_file)
        foreign = AnimalObservationFactory(mediafile=foreign_file, identity=foreign_identity)
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=self.archive))
        for params in (
            {"uploadedarchive_id": foreign_archive.pk},
            {"individual_identity_id": foreign_identity.pk},
            {"individual_identity_ids": [foreign_identity.pk]},
            {"album_hash": foreign_album.hash},
        ):
            with self.subTest(params=params):
                response = self.client.get(reverse("caidapp:sequences"), params, follow=True)
                self.assertEqual(response.status_code, 200)
                shown = {obs.id for group in response.context["observation_groups"] for obs in group["observations"]}
                self.assertNotIn(foreign.id, shown)

    def test_taxon_verification_queue_still_renders(self):
        """The verification queue keeps using the media file review page."""
        response = self.client.get(reverse("caidapp:verify_taxa"))
        self.assertNotEqual(response.status_code, 302)

    def test_navigation_no_longer_lists_sequences(self):
        """Only the Observations page is offered for browsing the collection."""
        response = self.client.get(reverse("caidapp:observations"))
        self.assertNotContains(response, "Media files and sequences")


class ObservationsMergedFeaturesTest(TestCase):
    """Features that used to live only on the Sequences page."""

    def setUp(self):
        """Log in a member with one sequence of two media files."""
        self.member = CaidUserFactory()
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member)
        self.sequence = SequenceFactory(uploaded_archive=self.archive)
        self.first = MediaFileFactory(parent=self.archive, sequence=self.sequence)
        self.second = MediaFileFactory(parent=self.archive, sequence=self.sequence)
        self.observation = AnimalObservationFactory(mediafile=self.first)
        AnimalObservationFactory(mediafile=self.second)

    def test_album_filter(self):
        """Filter observations to the media files of one album."""
        album = AlbumFactory(owner=self.member)
        album.mediafiles.add(self.first)
        response = self.client.get(reverse("caidapp:observations"), {"album": album.hash})
        shown = {obs.mediafile_id for group in response.context["observation_groups"] for obs in group["observations"]}
        self.assertEqual(shown, {self.first.id})

    def test_sequence_size_filter(self):
        """Keep only sequences with the requested number of media files."""
        MediaFileFactory(parent=self.archive, sequence=SequenceFactory(uploaded_archive=self.archive))
        response = self.client.get(reverse("caidapp:observations"), {"sequence_files_min": 2})
        sequence_ids = {
            obs.mediafile.sequence_id
            for group in response.context["observation_groups"]
            for obs in group["observations"]
        }
        self.assertEqual(sequence_ids, {self.sequence.id})

    def test_change_datetime_opens_review_for_containing_media_files(self):
        """Changing the capture time reviews the media files of the selected observations."""
        response = self.client.post(
            reverse("caidapp:observations"),
            {"btnChangeDatetime": "1", "selected_observation_ids": [self.observation.pk]},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "caidapp/bulk_time_review.html")
        self.assertEqual(response.context["count"], 1)

    def test_delete_media_files_removes_whole_files(self):
        """Deleting media files removes the file with all its observations."""
        sibling = AnimalObservationFactory(mediafile=self.first)
        url = reverse("caidapp:observations")
        data = {"btnDeleteMediafiles": "1", "selected_observation_ids": [self.observation.pk]}
        response = self.client.post(url, data)
        if response.status_code == 200:
            self.assertTrue(response.context["delete_files"])
            data["delete_review"] = response.context["delete_review"]
            response = self.client.post(url, data)
        self.assertEqual(response.status_code, 302)
        self.assertFalse(models.MediaFile.objects.filter(pk=self.first.pk).exists())
        self.assertFalse(models.AnimalObservation.objects.filter(pk=sibling.pk).exists())
        self.assertTrue(models.MediaFile.objects.filter(pk=self.second.pk).exists())

    def test_delete_all_filtered_media_files_keeps_shared_album_files(self):
        """Deleting every matching media file skips files only visible through a shared album."""
        outsider = CaidUserFactory()
        shared = MediaFileFactory(parent=UploadedArchiveFactory(owner=outsider))
        AnimalObservationFactory(mediafile=shared)
        album = AlbumFactory(owner=outsider)
        album.mediafiles.add(shared)
        models.AlbumShareRole.objects.create(album=album, user=self.member)
        url = reverse("caidapp:observations")
        data = {"btnDeleteMediafiles": "1", "select_all_filtered": "on"}
        response = self.client.post(url, data)
        if response.status_code == 200:
            data["delete_review"] = response.context["delete_review"]
            response = self.client.post(url, data)
        self.assertEqual(response.status_code, 302)
        self.assertFalse(models.MediaFile.objects.filter(pk__in=[self.first.pk, self.second.pk]).exists())
        self.assertTrue(models.MediaFile.objects.filter(pk=shared.pk).exists())

    def test_sequence_export_starts_from_selection(self):
        """The sequence export receives the media files of the selected observations."""
        response = self.client.post(
            reverse("caidapp:observations"),
            {"btnDownloadSequences": "selected", "selected_observation_ids": [self.observation.pk]},
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("caidapp:download_sequences"), response["Location"])
        selection = models.WorkflowSelection.objects.get(kind="sequences")
        self.assertEqual(selection.payload["files"], [self.first.pk])
