"""Administration navigation, job isolation and confirmation checks."""

from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from .. import admin_runs, models, tasks
from .factories import CaidUserFactory, MediaFileFactory


class AdministrationTests(TestCase):
    def setUp(self):
        """Log in a superuser member and resolve the administration page URL."""
        self.member = CaidUserFactory(user__is_staff=True, user__is_superuser=True)
        self.client.force_login(self.member.user)
        self.page = reverse("caidapp:administration")

    def action(self, kind):
        """Return the URL of the administration action of the given kind."""
        return reverse("caidapp:do_admin_stuff", args=[kind])

    def test_staff_and_member_navigation(self):
        """Show data maintenance only to superusers and redirect non-staff members away from administration."""
        response = self.client.get(self.page)
        self.assertContains(response, "Data maintenance")
        self.assertNotContains(response, "Admin Tools")
        self.assertContains(response, "Impersonate User", count=1)
        self.client.force_login(CaidUserFactory(user__is_staff=True).user)
        response = self.client.get(self.page)
        self.assertContains(response, reverse("admin:index"))
        self.assertNotContains(response, "Data maintenance")
        self.assertEqual(self.client.post(self.action("refresh_area")).status_code, 403)
        self.assertEqual(self.client.post(reverse("caidapp:refresh_data")).status_code, 403)
        self.client.force_login(CaidUserFactory(admin=True).user)
        self.assertEqual(self.client.get(self.page).status_code, 302)
        self.assertNotContains(self.client.get(reverse("caidapp:task_list")), self.page)

    def test_maintenance_history_and_deduplication(self):
        """Queue one maintenance run for repeated requests and hide its history from other staff."""
        url = self.action("refresh_area")
        self.assertEqual(self.client.get(url).status_code, 405)
        with (
            patch.object(tasks.run_admin_operation, "delay") as delay,
            self.captureOnCommitCallbacks(execute=True),
        ):
            first = self.client.post(url)
            self.assertEqual(self.client.post(url).url, first.url)
        run = models.TaskRun.objects.get(kind="refresh_area")
        delay.assert_called_once_with(run.pk)
        tasks.run_admin_operation.run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "succeeded")
        self.assertIsNone(run.request_key)
        self.assertContains(self.client.get(first.url), "Reassign areas")
        self.assertContains(self.client.get(self.page), first.url)
        self.assertContains(self.client.get(reverse("caidapp:task_list")), "Reassign areas")
        self.client.force_login(CaidUserFactory(user__is_staff=True).user)
        self.assertEqual(self.client.get(first.url).status_code, 404)

    def test_cleanup_rechecks_reviewed_records(self):
        """Fail a confirmed cleanup when the reviewed records changed and delete only freshly reviewed ones."""
        media = MediaFileFactory(mediafile="")
        kind = admin_runs.CLEANUP
        url = self.action(kind)
        self.assertEqual(self.client.get(url).status_code, 405)
        self.client.post(url)
        self.assertFalse(models.TaskRun.objects.filter(kind=kind).exists())
        response = self.client.get(self.page, {"review": kind})
        self.assertContains(response, "Delete 1 record")
        self.client.post(url, {"confirmation": response.context["confirmation"]})
        run = models.TaskRun.objects.get(kind=kind)
        models.MediaFile.objects.filter(pk=media.pk).update(mediafile="restored.jpg")
        replacement = MediaFileFactory(mediafile="")
        admin_runs.execute(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "failed")
        self.assertTrue(models.MediaFile.objects.filter(pk=replacement.pk).exists())
        review = self.client.get(self.page, {"review": kind})
        self.client.post(url, {"confirmation": review.context["confirmation"]})
        admin_runs.execute(models.TaskRun.objects.latest("pk").pk)
        self.assertFalse(models.MediaFile.objects.filter(pk=replacement.pk).exists())
        self.assertTrue(models.MediaFile.objects.filter(pk=media.pk).exists())

    def test_assignment_stays_in_reviewed_group(self):
        """Reject assignment for another workgroup and fail the run once the member leaves the reviewed one."""
        url = self.action(admin_runs.ASSIGN)
        self.client.post(url, {"workgroup": "other"})
        self.assertFalse(models.TaskRun.objects.filter(kind=admin_runs.ASSIGN).exists())
        self.client.post(url, {"workgroup": self.member.workgroup_id})
        run = models.TaskRun.objects.get(kind=admin_runs.ASSIGN)
        self.member.workgroup = None
        self.member.save()
        with patch.object(tasks, "assign_unidentified_to_identification") as assign:
            admin_runs.execute(run.pk)
            assign.assert_not_called()
        run.refresh_from_db()
        self.assertEqual(run.status, "failed")

    def test_force_regeneration_requires_review_and_excludes_later_uploads(self):
        """Require a reviewed confirmation and regenerate thumbnails only for media files present at review."""
        media = MediaFileFactory()
        kind = admin_runs.FORCE
        self.client.post(self.action(kind))
        self.assertFalse(models.TaskRun.objects.filter(kind=kind).exists())
        review = self.client.get(self.page, {"review": kind})
        self.client.post(self.action(kind), {"confirmation": review.context["confirmation"]})
        run = models.TaskRun.objects.get(kind=kind)
        MediaFileFactory()
        with patch.object(models.MediaFile, "make_thumbnail_for_mediafile_if_necessary", autospec=True) as generate:
            admin_runs.execute(run.pk)
            admin_runs.execute(run.pk)
            generate.assert_called_once_with(media, force=True)

    def test_publication_failure_allows_retry(self):
        """Mark the run failed and release its request key when publishing the task fails."""
        with (
            patch.object(tasks.run_admin_operation, "delay", side_effect=OSError),
            self.assertLogs(admin_runs.logger, level="ERROR"),
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.client.post(self.action("refresh_data"))
        run = models.TaskRun.objects.get(kind="refresh_data")
        self.assertEqual(run.status, "failed")
        self.assertIsNone(run.request_key)

    def test_monitoring_without_uploads_or_log_file(self):
        """Render empty monitoring pages without uploads or a log file and deny them to plain staff."""
        stats = reverse("caidapp:users_stats")
        self.assertContains(self.client.get(stats), "No media files")
        with patch("caidapp.views.open", side_effect=FileNotFoundError):
            self.assertContains(self.client.get(reverse("caidapp:show_log")), "No log entries")
        self.client.force_login(CaidUserFactory(user__is_staff=True).user)
        self.assertEqual(self.client.get(stats).status_code, 403)
