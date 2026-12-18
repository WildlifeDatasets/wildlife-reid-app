"""Staff-only submission and status interface for original-media maintenance."""

from unittest.mock import patch

from caidapp.models import TaskRun
from caidapp.services.original_media_jobs import KIND
from django.core.exceptions import ValidationError
from django.template.defaultfilters import filesizeformat
from django.test import Client, TestCase
from django.urls import reverse

from .factories import CaidUserFactory, UploadedArchiveFactory


class OriginalMediaAdminViewsTest(TestCase):
    def setUp(self):
        """Authenticate a staff member and prepare a completed upload."""
        self.member = CaidUserFactory(user__is_staff=True)
        self.client.force_login(self.member.user)
        self.upload = UploadedArchiveFactory(owner=self.member)
        self.url = reverse("original_media_admin")

    @patch("caidapp.services.original_media_jobs.start_original_media_job")
    def test_delete_requires_explicit_confirmation(self, start):
        """Require a dedicated confirmation for irreversible source archive deletion."""
        data = {"action": "delete", "scope": "upload", "upload_id": self.upload.pk}
        self.assertEqual(self.client.post(self.url, data).status_code, 200)
        start.assert_not_called()
        data["confirm_delete"] = "on"
        self.assertRedirects(self.client.post(self.url, data), self.url, fetch_redirect_response=False)
        start.assert_called_once_with(self.member, "delete", upload_id=self.upload.pk)

    @patch("caidapp.services.original_media_auxiliary.review_legacy_member")
    def test_review_legacy_entry_requires_confirmation(self, review):
        """Accept explicit decisions independently from the audit and migration forms."""
        data = {
            "review_legacy": "1",
            "review-upload_id": self.upload.pk,
            "review-member": "camera/unknown.jpg",
            "review-disposition": "retain",
        }
        self.assertEqual(self.client.post(self.url, data).status_code, 200)
        review.assert_not_called()
        data["review-confirm"] = "on"
        self.assertRedirects(self.client.post(self.url, data), self.url, fetch_redirect_response=False)
        review.assert_called_once_with(self.upload.pk, "camera/unknown.jpg", "retain")

    @patch("caidapp.services.original_media_jobs.start_original_media_job")
    def test_staff_can_audit_all_or_one_completed_upload(self, start):
        """Link the page from admin and forward explicit audit scopes unchanged."""
        self.assertContains(self.client.get(reverse("admin:index")), self.url)
        self.assertContains(self.client.get(self.url), "Audit selected scope")
        start.assert_not_called()
        self.assertRedirects(
            self.client.post(self.url, {"action": "audit", "scope": "all"}), self.url, fetch_redirect_response=False
        )
        start.assert_called_once_with(self.member, "audit", upload_id=None)
        start.reset_mock()
        self.assertRedirects(
            self.client.post(self.url, {"action": "audit", "scope": "upload", "upload_id": self.upload.pk}),
            self.url,
            fetch_redirect_response=False,
        )
        start.assert_called_once_with(self.member, "audit", upload_id=self.upload.pk)

    @patch("caidapp.services.original_media_jobs.start_original_media_job")
    def test_scope_and_restore_confirmation_are_required(self, start):
        """Reject ambiguous scope or unchecked restoration and accept explicit confirmation."""
        for data in (
            {"action": "restore", "scope": "all"},
            {"action": "restore", "scope": "upload", "upload_id": self.upload.pk},
            {"action": "restore", "confirm_restore": "on"},
            {"action": "restore", "scope": "upload", "confirm_restore": "on"},
            {"action": "restore", "scope": "all", "upload_id": self.upload.pk, "confirm_restore": "on"},
        ):
            with self.subTest(data=data):
                response = self.client.post(self.url, data)
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.context["form"].is_valid())
        start.assert_not_called()
        for scope, upload_id in (("all", None), ("upload", self.upload.pk)):
            data = {"action": "restore", "scope": scope, "confirm_restore": "on"}
            if upload_id:
                data["upload_id"] = upload_id
            self.assertRedirects(self.client.post(self.url, data), self.url, fetch_redirect_response=False)
            start.assert_called_once_with(self.member, "restore", upload_id=upload_id)
            start.reset_mock()

    @patch("caidapp.services.original_media_jobs.start_original_media_job")
    def test_nonstaff_and_impersonating_staff_cannot_submit_or_read(self, start):
        """Require the actual signed-in account and prohibit global jobs during impersonation."""
        ordinary_user = CaidUserFactory().user
        self.client.force_login(ordinary_user)
        self.assertEqual(self.client.get(self.url).status_code, 302)
        self.assertEqual(self.client.post(self.url, {"action": "audit", "scope": "all"}).status_code, 302)
        administrator = CaidUserFactory(user__is_staff=True, user__is_superuser=True).user
        self.client.force_login(administrator)
        session = self.client.session
        session["impersonate_user_id"] = self.member.user.pk
        session.save()
        self.assertEqual(self.client.get(self.url).status_code, 403)
        self.assertEqual(self.client.post(self.url, {"action": "audit", "scope": "all"}).status_code, 403)
        start.assert_not_called()

    @patch("caidapp.services.original_media_jobs.start_original_media_job")
    def test_submission_requires_csrf(self, start):
        """Reject state-changing requests without the admin CSRF token."""
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.member.user)
        self.assertEqual(client.post(self.url, {"action": "audit", "scope": "all"}).status_code, 403)
        start.assert_not_called()

    @patch("caidapp.services.original_media_jobs.start_original_media_job")
    def test_service_validation_error_is_visible(self, start):
        """Surface unavailable scope or exclusive job validation without losing entered inputs."""
        start.side_effect = ValidationError("An original media audit or migration is already running.")
        response = self.client.post(self.url, {"action": "audit", "scope": "upload", "upload_id": self.upload.pk})
        self.assertContains(response, "An original media audit or migration is already running.")
        self.assertEqual(response.context["form"]["upload_id"].value(), str(self.upload.pk))

    def test_page_shows_latest_audit_and_restore_progress_and_errors(self):
        """Show actual job states, byte estimates, counters, and escaped per-upload errors."""
        TaskRun.objects.create(kind=KIND, status="failed", model_snapshot={"action": "audit"}, message="Old audit")
        TaskRun.objects.create(
            kind=KIND,
            status="succeeded",
            model_snapshot={"action": "audit", "upload_id": self.upload.pk},
            result={
                "total": 1,
                "processed": 1,
                "verified": 4,
                "restorable": 2,
                "problems": 1,
                "additional_bytes": 1024,
                "reports": [{"upload_id": self.upload.pk, "name": self.upload.name, "errors": ["Invalid <zip>"]}],
            },
        )
        TaskRun.objects.create(
            kind=KIND,
            status="running",
            model_snapshot={"action": "restore", "upload_id": None},
            result={"total": 5, "processed": 2, "restored": 12},
        )
        response = self.client.get(self.url)
        self.assertContains(response, "Succeeded")
        self.assertContains(response, "Running")
        self.assertContains(response, "2 of 5 uploads processed")
        self.assertContains(response, filesizeformat(1024))
        self.assertContains(response, self.upload.name)
        self.assertContains(response, "Invalid &lt;zip&gt;")
        self.assertNotContains(response, "Old audit")
