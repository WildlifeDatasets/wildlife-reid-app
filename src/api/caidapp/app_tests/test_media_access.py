from urllib.parse import urlsplit

from caidapp import media_access
from caidapp.app_tests.factories import (
    AlbumFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
    UserFactory,
    WorkGroupFactory,
)
from caidapp.models import AlbumShareRole, ArchiveCollection
from django.core.cache import cache
from django.core.files.base import ContentFile
from django.test import TestCase
from django.urls import reverse

ACCEL = {"HTTP_X_MEDIA_ACCEL_PREFIX": "/_protected_media/"}


class ProtectedMediaTest(TestCase):
    def setUp(self):
        """Store one upload's files the way imports lay them out, plus an unrelated member."""
        cache.clear()
        self.owner = self.make_member(WorkGroupFactory())
        self.colleague = self.make_member(self.owner.workgroup)
        self.outsider = self.make_member(WorkGroupFactory())
        self.archive = UploadedArchiveFactory(owner=self.owner, outputdir="output/20200101-000000_abcdefghijkl/run")
        self.mediafile = MediaFileFactory(parent=self.archive)
        self.image = self.store("image_file", "images/one.jpg")
        self.thumbnail = self.store("static_thumbnail", "static_thumbnails/one.jpg")
        self.metadata = f"{self.archive.outputdir}/metadata.csv"

    @staticmethod
    def make_member(workgroup):
        """Return a regular member; edit the profile cached on the user so sign-in keeps it."""
        member = UserFactory().caiduser
        member.workgroup = workgroup
        member.workgroup_admin = False
        member.save()
        return member

    def store(self, field, relative_name, mediafile=None):
        """Save a file below the upload's output directory and return its media path."""
        mediafile = mediafile or self.mediafile
        name = f"{mediafile.parent.outputdir}/{relative_name}"
        getattr(mediafile, field).save(name, ContentFile(b"image-bytes"), save=True)
        self.addCleanup(getattr(mediafile, field).storage.delete, name)
        return getattr(mediafile, field).name

    def fetch(self, path, member=None, **extra):
        """Request a media path as the given member, or anonymously."""
        self.client.logout()
        if member is not None:
            self.client.force_login(member.user)
        return self.client.get(reverse("protected_media", args=[path]), **extra)

    def test_anonymous_visitors_are_refused(self):
        """Do not serve media to visitors who only know the path."""
        self.assertEqual(self.fetch(self.image).status_code, 403)
        response = self.fetch(self.image, HTTP_ACCEPT="text/html")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login/", response["Location"])

    def test_workgroup_members_read_the_whole_upload(self):
        """Serve an upload's media and outputs to its workgroup only."""
        for member in (self.owner, self.colleague):
            for path in (self.image, self.thumbnail, self.metadata):
                self.assertNotEqual(self.fetch(path, member).status_code, 403, path)
        for path in (self.image, self.thumbnail, self.metadata):
            self.assertEqual(self.fetch(path, self.outsider).status_code, 403, path)

    def test_nginx_receives_an_internal_redirect(self):
        """Hand the transfer to nginx when it announces its internal location."""
        response = self.fetch(self.image, self.owner, **ACCEL)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["X-Accel-Redirect"], f"/_protected_media/{self.image}")
        self.assertEqual(response.content, b"")
        self.assertNotIn("Content-Type", response.headers)
        self.assertEqual(response["Cache-Control"], "private")
        self.assertNotIn("X-Accel-Redirect", self.fetch(self.image, self.outsider, **ACCEL).headers)

    def test_django_serves_the_file_without_nginx(self):
        """Send the bytes directly when no accelerating proxy is in front."""
        response = self.fetch(self.image, self.owner)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(b"".join(response.streaming_content), b"image-bytes")

    def test_album_share_covers_only_the_shared_media_file(self):
        """Give album recipients the shared file without the rest of the upload."""
        album = AlbumFactory(owner=self.owner)
        album.mediafiles.add(self.mediafile)
        AlbumShareRole.objects.create(album=album, user=self.outsider)
        other = MediaFileFactory(parent=self.archive)
        other_image = self.store("image_file", "images/two.jpg", other)

        self.assertEqual(self.fetch(self.image, self.outsider).status_code, 200)
        self.assertEqual(self.fetch(self.thumbnail, self.outsider).status_code, 200)
        self.assertEqual(self.fetch(other_image, self.outsider).status_code, 403)
        self.assertEqual(self.fetch(self.metadata, self.outsider).status_code, 403)

    def test_sample_uploads_are_open_to_signed_in_members(self):
        """Keep the shared sample collection visible to every member."""
        collection = ArchiveCollection.objects.create(name="sample_data")
        collection.archives.add(self.archive)
        self.assertEqual(self.fetch(self.image, self.outsider).status_code, 200)
        self.assertEqual(self.fetch(self.image).status_code, 403)

    def test_exports_belong_to_one_member(self):
        """Serve a member's export folder to that member only."""
        path = f"users/{self.owner.hash}/observation_mediafiles.zip"
        self.assertNotEqual(self.fetch(path, self.owner, **ACCEL).status_code, 403)
        self.assertEqual(self.fetch(path, self.colleague, **ACCEL).status_code, 403)

    def test_workgroup_files_need_the_workgroup_hash(self):
        """Serve workgroup downloads to members of that workgroup."""
        group = self.owner.workgroup
        path = f"workgroups/{group.name}/{group.hash}/pairs.csv"
        self.assertEqual(self.fetch(path, self.colleague, **ACCEL).status_code, 200)
        self.assertEqual(self.fetch(path, self.outsider, **ACCEL).status_code, 403)

    def test_working_files_and_traversal_are_never_served(self):
        """Refuse paths outside the served folders, even to the owner."""
        working_files = (
            "observation_embeddings/run/manifest.json",
            "example.jpg",
            "identification_feature_images/aa/1.png",
        )
        for path in working_files:
            self.assertEqual(self.fetch(path, self.owner, **ACCEL).status_code, 403, path)
        response = self.client.get("/media/output/20200101-000000_abcdefghijkl/../../secret.txt", **ACCEL)
        self.assertIn(response.status_code, (403, 404))
        self.assertNotIn("X-Accel-Redirect", response.headers)

    def test_shared_identity_page_links_work_outside_the_workgroup(self):
        """Let the shared identity page show its reference media to any signed-in visitor."""
        identity = IndividualIdentityFactory(owner_workgroup=self.owner.workgroup)
        observation = self.mediafile.observations.first()
        observation.identity = identity
        observation.identity_is_representative = True
        observation.save()
        self.client.force_login(self.outsider.user)
        page = self.client.get(reverse("caidapp:shared_individual_identity", args=[identity.hash]))
        url = media_access.public_media_url(self.mediafile.static_thumbnail)
        self.assertContains(page, urlsplit(url).path)
        self.assertContains(page, "access=")

        self.assertEqual(self.fetch(self.thumbnail, self.outsider).status_code, 403)
        self.assertEqual(self.client.get(url).status_code, 200)
        other_path = reverse("protected_media", args=[self.image])
        self.assertEqual(self.client.get(f"{other_path}?{urlsplit(url).query}").status_code, 403)
