from caidapp.app_tests.factories import (
    MediaFileFactory,
    NotificationFactory,
    UploadedArchiveFactory,
    UserFactory,
    WorkGroupFactory,
)
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import NoReverseMatch, reverse


class AccessControlTest(TestCase):
    def setUp(self):
        """Create a member and media belonging to an unrelated workgroup."""
        self.member = self.make_member(WorkGroupFactory(), workgroup_admin=True)
        self.foreign_owner = self.make_member(WorkGroupFactory())
        self.foreign_archive = UploadedArchiveFactory(owner=self.foreign_owner)
        self.foreign_video = MediaFileFactory(parent=self.foreign_archive, media_type="video")
        self.notification = NotificationFactory()

    @staticmethod
    def make_member(workgroup, **fields):
        """Return a member of the workgroup.

        Edit the profile cached on the user: saving the user at sign-in saves that instance again.
        """
        member = UserFactory().caiduser
        member.workgroup = workgroup
        member.workgroup_admin = False
        for name, value in fields.items():
            setattr(member, name, value)
        member.save()
        return member

    def assert_login_required(self, url, method="get"):
        """Expect an anonymous request to be sent to sign-in."""
        response = getattr(self.client, method)(url)
        self.assertEqual(response.status_code, 302, url)
        self.assertIn("/login/", response["Location"], url)

    def test_anonymous_requests_are_sent_to_sign_in(self):
        """Keep previously open routes behind authentication."""
        spreadsheet_url = reverse("caidapp:update_uploaded_archive_with_spreadsheet", args=[self.foreign_archive.pk])
        for url in (
            spreadsheet_url,
            reverse("caidapp:notification-create"),
            reverse("caidapp:notification-update", args=[self.notification.pk]),
            reverse("caidapp:pygwalker_mediafiles"),
            reverse("caidapp:pygwalker_localities"),
            reverse("caidapp:stop_init_identification"),
        ):
            self.assert_login_required(url)
        for url in (spreadsheet_url, reverse("caidapp:notification-create")):
            self.assert_login_required(url, "post")

    def test_generic_model_explorer_is_not_routed(self):
        """Do not expose the packaged explorer that can list any model."""
        with self.assertRaises(NoReverseMatch):
            reverse("caidapp:pygwalker:generic_pyg", args=["auth", "user"])
        response = self.client.get("/caidapp/pygwalker/generic_pyg/auth/user/")
        self.assertEqual(response.status_code, 404)

    def test_spreadsheet_update_rejects_another_workgroups_upload(self):
        """Hide uploads outside the member's workgroup from the spreadsheet update."""
        self.client.force_login(self.member.user)
        url = reverse("caidapp:update_uploaded_archive_with_spreadsheet", args=[self.foreign_archive.pk])
        self.assertEqual(self.client.get(url).status_code, 404)
        sheet = SimpleUploadedFile("update.csv", b"original_path,datetime\nimage.jpg,2020-01-01 00:00:00\n")
        self.assertEqual(self.client.post(url, {"spreadsheet_file": sheet}).status_code, 404)

    def test_spreadsheet_update_requires_edit_permissions(self):
        """Refuse members who cannot edit every record type the spreadsheet changes."""
        observer = self.make_member(self.member.workgroup, is_observer=True)
        archive = UploadedArchiveFactory(owner=self.member)
        self.client.force_login(observer.user)
        url = reverse("caidapp:update_uploaded_archive_with_spreadsheet", args=[archive.pk])
        self.assertEqual(self.client.get(url).status_code, 403)

    def test_notification_editing_is_staff_only(self):
        """Stop ordinary members from creating or rewriting notifications."""
        self.client.force_login(self.member.user)
        update_url = reverse("caidapp:notification-update", args=[self.notification.pk])
        self.assertEqual(self.client.get(reverse("caidapp:notification-create")).status_code, 403)
        response = self.client.post(update_url, {"message": "changed", "level": self.notification.level})
        self.assertEqual(response.status_code, 403)
        self.notification.refresh_from_db()
        self.assertNotEqual(self.notification.message, "changed")

    def test_video_stream_is_limited_to_accessible_media(self):
        """Serve a video only to members who can access its upload."""
        url = reverse("caidapp:stream_video", args=[self.foreign_video.pk])
        self.client.force_login(self.member.user)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.client.force_login(self.foreign_owner.user)
        self.assertEqual(self.client.get(url).status_code, 200)
