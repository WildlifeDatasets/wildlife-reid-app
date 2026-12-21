"""Exercise embedding task scope, permissions and model-change integration."""

import time
import uuid
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from caidapp import models
from django.conf import settings
from django.contrib.messages import get_messages
from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from .factories import AlbumFactory, CaidUserFactory, MediaFileFactory, SequenceFactory, UploadedArchiveFactory


class EmbeddingRunViewsTests(TestCase):
    def setUp(self):
        """Create two independently selectable observations in an isolated media file."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        settings = self.settings(MEDIA_ROOT=directory.name)
        settings.enable()
        self.addCleanup(settings.disable)
        self.member = CaidUserFactory()
        self.workgroup = self.member.workgroup
        self.model = models.IdentificationModel.objects.create(
            name="Embedding model", public=True, model_path="hf-hub:example/embedding-model"
        )
        models.WorkGroup.objects.filter(pk=self.workgroup.pk).update(identification_model=self.model)
        self.workgroup.refresh_from_db()
        self.mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member))
        self.first = self.mediafile.observations.first()
        self.first.is_no_detection_placeholder = False
        self.first.save()
        self.second = models.AnimalObservation.objects.create(mediafile=self.mediafile)
        self.client.force_login(self.member.user)
        self.start_url = reverse("caidapp:embedding_run_start")

    def start(self, **overrides):
        """Submit an explicit observation selection with a fresh double-click key."""
        data = {
            "scope": "observations",
            "observation_ids": [self.first.pk],
            "request_key": str(uuid.uuid4()),
        }
        data.update(overrides)
        return self.client.post(self.start_url, data, HTTP_ACCEPT="application/json")

    def test_refresh_estimate_uses_remaining_steps_and_live_phase_floor(self):
        """Estimate a refresh from earlier step durations and stop estimating once the run has finished."""
        from caidapp.phase_estimates import task_estimate

        now = timezone.now()
        run = models.TaskRun.objects.create(
            workgroup=self.workgroup,
            kind="identification_refresh",
            status="running",
            started_at=now - timedelta(hours=2),
            result={"steps": {"identify": {"record_id": 1, "status": "running", "started_ts": now.timestamp()}}},
        )
        self.assertIsNone(task_estimate(run))
        for seconds in (180, 300, 3600):
            models.TaskRun.objects.create(
                workgroup=self.workgroup,
                kind=run.kind,
                status="succeeded",
                started_at=now - timedelta(hours=5),
                finished_at=now,
                result={"steps": {"identify": {"record_id": 2, "started_ts": now.timestamp() - seconds}}},
            )
        self.assertIn("about 5 min", task_estimate(run))
        self.assertIsNone(task_estimate(run, {"remaining_seconds": 400}))
        response = self.client.get(reverse("caidapp:task_status", args=[run.uuid]))
        self.assertIn("Whole task", response.json()["task_estimate"])
        run.result["steps"]["identify"]["started_ts"] -= 120
        self.assertIn("about 3 min", task_estimate(run))
        run.status = "succeeded"
        self.assertIsNone(task_estimate(run))

    def test_embedding_estimate_scales_by_uncached_work(self):
        """Scale the embedding estimate by uncached work and omit it when no earlier run is comparable in size."""
        from caidapp.phase_estimates import task_estimate

        now = timezone.now()
        models.TaskRun.objects.create(
            workgroup=self.workgroup,
            status="succeeded",
            started_at=now - timedelta(minutes=10),
            finished_at=now,
            result={"computed": 100, "cached": 400},
        )
        run = models.TaskRun(workgroup=self.workgroup, status="running", started_at=now - timedelta(minutes=1))
        run.execution_progress = {"features_total": 50}
        self.assertIn("about 4 min", task_estimate(run, counts={"pending": 500}))
        run.execution_progress = {"features_total": 500}
        self.assertIsNone(task_estimate(run, counts={"pending": 500}))

    def test_active_export_appears_once_on_home_and_stays_in_export_history(self):
        """Reserve recent exports for finished work without narrowing export history."""
        run = models.TaskRun.objects.create(
            kind="export", workgroup=self.workgroup, requested_by=self.member, status="queued"
        )
        models.ExportArtifact.objects.create(run=run, filename="pending.zip", path="pending.zip")
        page = self.client.get(reverse("caidapp:home"), {"fragment": "tasks"})
        self.assertContains(page, "pending.zip", count=1)
        self.assertNotContains(page, "Recent exports")
        self.assertContains(self.client.get(reverse("caidapp:task_list"), {"state": "downloads"}), "pending.zip")

    def test_dashboard_task_preview_respects_requester_scope_and_links_to_history(self):
        """Show active duplicate work and private exports only to their requester."""
        colleague = CaidUserFactory(workgroup=self.workgroup)
        own_job = models.TaskRun.objects.create(
            kind="duplicate_preview", workgroup=self.workgroup, requested_by=self.member, status="queued"
        )
        other_job = models.TaskRun.objects.create(
            kind="duplicate_removal", workgroup=self.workgroup, requested_by=colleague, status="queued"
        )
        for member, filename in ((self.member, "my-export.zip"), (colleague, "private-export.zip")):
            export = models.TaskRun.objects.create(
                kind="export", workgroup=self.workgroup, requested_by=member, status="failed"
            )
            models.ExportArtifact.objects.create(run=export, filename=filename, path=filename)

        for fragment in ("", "tasks"):
            with self.subTest(fragment=fragment):
                response = self.client.get(reverse("caidapp:home"), {"fragment": fragment})
                self.assertContains(response, reverse("caidapp:duplicate_job", args=[own_job.uuid]))
                self.assertNotContains(response, str(other_job.uuid))
                self.assertContains(response, "my-export.zip")
                self.assertNotContains(response, "private-export.zip")
                self.assertContains(response, "Full task history")

        history = self.client.get(reverse("caidapp:task_list"), {"state": "active"})
        self.assertContains(history, reverse("caidapp:duplicate_job", args=[own_job.uuid]))
        self.assertNotContains(history, str(other_job.uuid))
        self.assertEqual(self.client.get(reverse("caidapp:task_detail", args=[other_job.uuid])).status_code, 404)

    def test_workgroup_backfill_and_reset_require_admin_and_use_the_current_group(self):
        """Backfill runs for a valid bbox without a label and only admins may reset."""
        url = reverse("caidapp:manage_workgroup_embeddings")
        self.member.workgroup_admin = False
        self.member.save(update_fields=["workgroup_admin"])
        self.assertEqual(self.client.post(url, {"action": "reset", "confirm_reset": "yes"}).status_code, 403)
        self.member.workgroup_admin = True
        self.member.save(update_fields=["workgroup_admin"])
        self.first.bbox_x_center = self.first.bbox_y_center = 0.5
        self.first.bbox_width = self.first.bbox_height = 0.2
        self.first.save()
        response = self.client.post(url, {"action": "backfill"})
        run = models.TaskRun.objects.get(trigger="backfill")
        self.assertRedirects(
            response, reverse("caidapp:task_detail", kwargs={"run_uuid": run.uuid}), fetch_redirect_response=False
        )
        self.assertEqual(list(run.items.values_list("observation_id_snapshot", flat=True)), [self.first.pk])
        self.client.post(url, {"action": "reset"})
        run.refresh_from_db()
        self.assertEqual(run.status, "preparing")
        self.client.post(url, {"action": "reset", "confirm_reset": "yes"})
        run.refresh_from_db()
        self.assertEqual(run.status, "failed")

    def test_single_observation_selection_preserves_sibling(self):
        """Starting from a grouped media file must not silently select its other observation."""
        response = self.start()
        self.assertEqual(response.status_code, 202)
        run = models.TaskRun.objects.get(uuid=response.json()["uuid"])
        self.assertEqual(list(run.items.values_list("observation_id_snapshot", flat=True)), [self.first.pk])
        self.assertEqual(run.workgroup_id, self.workgroup.pk)
        self.assertEqual(run.requested_by_id, self.member.pk)
        self.assertIn("detail_url", response.json())
        self.assertIn("status_url", response.json())

    def test_failed_run_can_be_retried_from_its_detail_with_csrf(self):
        """The result page retries unfinished observations without posting row IDs."""
        response = self.start()
        run = models.TaskRun.objects.get(uuid=response.json()["uuid"])
        run.status = "failed"
        run.save(update_fields=["status"])
        run.items.update(status="failed")
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.member.user)
        detail = client.get(reverse("caidapp:task_detail", kwargs={"run_uuid": run.uuid}))
        self.assertContains(detail, 'name="csrfmiddlewaretoken"')
        html = detail.content.decode()
        self.assertLess(html.index('id="embedding-retry"'), html.index('id="task-items"'))
        payload = client.get(reverse("caidapp:task_status", kwargs={"run_uuid": run.uuid})).json()
        self.assertEqual(payload["retry_ids"], [self.first.pk])
        retry = client.post(
            reverse("caidapp:retry_embedding_run", args=[run.uuid]),
            {
                "request_key": str(uuid.uuid4()),
                "csrfmiddlewaretoken": client.cookies["csrftoken"].value,
            },
        )
        restarted = models.TaskRun.objects.exclude(pk=run.pk).get()
        self.assertRedirects(
            retry, reverse("caidapp:task_detail", args=[restarted.uuid]), fetch_redirect_response=False
        )
        self.assertEqual(list(restarted.items.values_list("observation_id_snapshot", flat=True)), [self.first.pk])

    def test_large_result_pages_and_summary(self):
        """Paginate large feature runs and retain whole-run totals."""
        run = models.TaskRun.objects.create(workgroup=self.workgroup, status="succeeded")
        models.EmbeddingRunItem.objects.bulk_create(
            [
                models.EmbeddingRunItem(run=run, observation_id_snapshot=i, mediafile_id_snapshot=self.mediafile.pk)
                for i in range(1, 1003)
            ]
        )
        url = reverse("caidapp:task_status", args=[run.uuid])
        self.assertEqual(len(self.client.get(url).json()["items"]), 1000)
        second = self.client.get(url, {"page": 2}).json()
        self.assertEqual([item["observation_id"] for item in second["items"]], [1001, 1002])
        self.assertEqual(second["counts"], {"pending": 1002})
        self.assertEqual(second["pagination"]["pages"], 2)
        self.assertEqual(self.client.get(url, {"summary": 1}).json()["items"], [])
        detail = self.client.get(reverse("caidapp:task_detail", args=[run.uuid]), {"page": 2})
        self.assertContains(detail, "Page 2 of 2")
        result_url = reverse("caidapp:task_result", args=[run.uuid])
        self.assertContains(detail, f'href="{result_url}?page=2"')
        html = detail.content.decode()
        table_start = html.index('id="task-items"')
        self.assertLess(html.index("Page 2 of 2"), table_start)
        self.assertLess(html.index("View result JSON"), table_start)

    @patch("caidapp.embedding_runs.AsyncResult")
    def test_live_observation_progress_matches_refresh_step_and_result_page(self, async_result):
        """Keep the submitted total stable as the live worker changes phases within one polling interval."""
        child = models.TaskRun.objects.create(workgroup=self.workgroup, status="queued", compute_task_id="gpu")
        parent = models.TaskRun.objects.create(
            workgroup=self.workgroup,
            kind="identification_refresh",
            status="running",
            result={"steps": {"features": {"status": "running", "record_id": child.pk}}},
        )
        models.EmbeddingRunItem.objects.bulk_create(
            [
                models.EmbeddingRunItem(
                    run=child,
                    observation_id_snapshot=i,
                    mediafile_id_snapshot=self.mediafile.pk,
                    status="skipped" if i == 4 else "pending",
                )
                for i in range(1, 5)
            ]
        )
        backend = async_result.return_value
        backend.state = "PROGRESS"
        backend.info = {"label": "Segmenting observations", "completed": 1, "total": 2}
        parent_status_url = reverse("caidapp:task_status", args=[parent.uuid])
        child_status_url = reverse("caidapp:task_status", args=[child.uuid])
        progress = self.client.get(parent_status_url).json()["steps"][0]["observation_progress"]
        self.assertEqual(progress, {"completed": 0, "total": 4, "skipped": 1, "phase": backend.info})

        # Two observations need computation, one already has features, and one was skipped.
        backend.info = {"label": "Computing ALIKED features", "completed": 1, "total": 2}
        progress = self.client.get(child_status_url, {"summary": 1}).json()["observation_progress"]
        self.assertEqual(progress, {"completed": 2, "total": 4, "skipped": 1, "phase": backend.info})
        self.assertEqual(self.client.get(parent_status_url).json()["steps"][0]["observation_progress"], progress)
        backend.info.update(estimated_seconds=110, estimated_at=time.time())
        active = self.client.get(reverse("caidapp:task_list"), {"state": "active"})
        self.assertContains(active, "about 2 min left in this phase")
        self.assertContains(active, "2 / 4 observations processed · 1 skipped")
        for task in (parent, child):
            detail = self.client.get(reverse("caidapp:task_detail", args=[task.uuid]))
            self.assertContains(detail, "2 / 4 observations processed · 1 skipped")
            self.assertContains(detail, 'value="2" max="4"')

            self.assertContains(detail, "about 2 min left in this phase")

        backend.info["estimated_at"] -= 95
        self.assertNotContains(self.client.get(child_status_url), "left in this phase")
        child.items.filter(observation_id_snapshot__lt=4).update(status="computed")
        models.TaskRun.objects.filter(pk=child.pk).update(status="partial")
        progress = self.client.get(child_status_url).json()["observation_progress"]
        self.assertEqual(progress, {"completed": 3, "total": 4, "skipped": 1, "phase": None})

    def test_manifest_download_requires_django_admin_access_and_a_visible_run(self):
        """Allow manifest downloads only for visible runs with Django admin access."""
        path = Path(settings.MEDIA_ROOT) / "observation_embeddings" / str(uuid.uuid4()) / "input.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(b'{"observations":[]}')
        run = models.TaskRun.objects.create(workgroup=self.workgroup, manifest_path=str(path), status="succeeded")
        url = reverse("caidapp:task_manifest", args=[run.uuid])
        detail_url = reverse("caidapp:task_detail", args=[run.uuid])
        status_url = reverse("caidapp:task_status", args=[run.uuid])
        self.member.workgroup_admin = True
        self.member.save(update_fields=["workgroup_admin"])
        self.assertEqual(self.client.get(url).status_code, 403)
        self.assertNotContains(self.client.get(detail_url), url)
        self.assertNotIn("manifest_url", self.client.get(status_url).json()["diagnostics"])
        self.member.workgroup_admin = False
        self.member.save(update_fields=["workgroup_admin"])
        self.member.user.is_staff = True
        self.member.user.save(update_fields=["is_staff"])
        self.assertContains(self.client.get(detail_url), url)
        self.assertEqual(self.client.get(status_url).json()["diagnostics"]["manifest_url"], url)
        download = self.client.get(url)
        self.assertEqual(b"".join(download.streaming_content), path.read_bytes())
        self.assertIn("attachment", download["Content-Disposition"])
        self.client.force_login(CaidUserFactory(user__is_staff=True).user)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.client.force_login(self.member.user)
        run.manifest_path = str(path.parent.parent / "input.json")
        run.save(update_fields=["manifest_path"])
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_old_failure_displays_celery_evidence_without_exposing_private_paths(self):
        """Display evidence for an old worker failure without leaking its private paths."""
        run = models.TaskRun.objects.create(workgroup=self.workgroup, status="failed", compute_task_id="compute-job")
        detail_url = reverse("caidapp:task_detail", kwargs={"run_uuid": run.uuid})
        status_url = reverse("caidapp:task_status", kwargs={"run_uuid": run.uuid})
        backend = Mock(state="FAILURE", result=FileNotFoundError("/private/model/config.json"))
        with patch("caidapp.embedding_runs.AsyncResult", return_value=backend):
            detail = self.client.get(detail_url)
            status = self.client.get(status_url)
        self.assertContains(detail, "compute-job")
        self.assertContains(detail, "FileNotFoundError")
        self.assertNotContains(detail, "/private/")
        self.assertNotContains(status, "/private/")
        self.assertEqual(status.json()["diagnostics"]["failure"]["stage"], "compute")

    def test_mediafile_scope_expands_all_observations(self):
        """An explicit media-file action includes both observations belonging to that file."""
        response = self.start(scope="mediafiles", observation_ids=[], mediafile_ids=[self.mediafile.pk])
        self.assertEqual(response.status_code, 202)
        run = models.TaskRun.objects.get(uuid=response.json()["uuid"])
        self.assertEqual(
            set(run.items.values_list("observation_id_snapshot", flat=True)), {self.first.pk, self.second.pk}
        )

    def test_unfiltered_scope_includes_colleagues_but_not_shared_foreign_data(self):
        """Without a filter, all accessible group observations belong to the snapshot."""
        colleague = CaidUserFactory()
        colleague.workgroup = self.workgroup
        colleague.save(update_fields=["workgroup"])
        other = MediaFileFactory(parent=UploadedArchiveFactory(owner=colleague)).observations.first()
        foreign = MediaFileFactory()
        album = AlbumFactory(owner=self.member)
        album.mediafiles.add(foreign)
        response = self.client.post(
            self.start_url + "?page=999",
            {"scope": "filtered_observations", "request_key": str(uuid.uuid4())},
        )
        self.assertEqual(response.status_code, 202)
        run = models.TaskRun.objects.get(uuid=response.json()["uuid"])
        self.assertEqual(
            set(run.items.values_list("observation_id_snapshot", flat=True)),
            {self.first.pk, self.second.pk, other.pk},
        )
        self.assertEqual(run.model_snapshot["model_id"], self.model.pk)
        self.assertEqual(run.requested_by_id, self.member.pk)

    def test_filtered_scope_keeps_observation_boundaries_and_ignores_pagination(self):
        """Select-all-filtered covers matching observations, not siblings in the same file."""
        self.first.orientation = "L"
        self.first.save(update_fields=["orientation"])
        response = self.client.post(self.start_url + "?orientation=L&page=999", {"scope": "filtered_observations"})
        self.assertEqual(response.status_code, 202)
        run = models.TaskRun.objects.get(uuid=response.json()["uuid"])
        self.assertEqual(list(run.items.values_list("observation_id_snapshot", flat=True)), [self.first.pk])

    def test_filtered_scope_honors_sequence_filter(self):
        """The separate sequence query parameter must not expand a filtered selection."""
        sequence = SequenceFactory(uploaded_archive=self.mediafile.parent)
        models.MediaFile.objects.filter(pk=self.mediafile.pk).update(sequence=sequence)
        MediaFileFactory(parent=self.mediafile.parent)
        response = self.client.post(self.start_url + f"?sequence={sequence.pk}", {"scope": "filtered_observations"})
        self.assertEqual(response.status_code, 202)
        run = models.TaskRun.objects.get(uuid=response.json()["uuid"])
        self.assertEqual(
            set(run.items.values_list("observation_id_snapshot", flat=True)), {self.first.pk, self.second.pk}
        )

    def test_filtered_scope_rejects_conflicting_explicit_ids(self):
        """A malformed selection cannot silently turn into a broader workgroup action."""
        response = self.start(scope="filtered_observations")
        self.assertEqual(response.status_code, 400)
        self.assertFalse(models.TaskRun.objects.exists())

    def test_empty_filtered_scope_never_falls_back_to_workgroup(self):
        """An explicitly selected filter with no matches must not enqueue every observation."""
        response = self.client.post(self.start_url + "?orientation=L", {"scope": "filtered_observations"})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(models.TaskRun.objects.exists())

    def test_filtered_scope_requires_membership(self):
        """The client cannot substitute another group when it has no current workgroup."""
        models.CaIDUser.objects.filter(pk=self.member.pk).update(workgroup=None)
        response = self.client.post(
            self.start_url, {"scope": "filtered_observations", "workgroup_id": self.workgroup.pk}
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(models.TaskRun.objects.exists())

    def test_observations_page_explains_empty_selection_scope(self):
        """An empty selection explicitly uses all filtered observations."""
        response = self.client.get(reverse("caidapp:observations"))
        self.assertContains(response, 'data-empty-scope="filtered_observations"')
        self.assertContains(response, 'data-filtered-scope="filtered_observations"')
        self.assertContains(response, "Generate embeddings for all filtered observations")

    def test_double_click_key_reuses_run_but_fresh_key_allows_another_run(self):
        """Suppress a repeated request without forbidding an intentional independent computation."""
        request_key = str(uuid.uuid4())
        first = self.start(request_key=request_key)
        duplicate = self.start(request_key=request_key)
        another = self.start()
        self.assertEqual([first.status_code, duplicate.status_code, another.status_code], [202, 202, 202])
        self.assertEqual(first.json()["uuid"], duplicate.json()["uuid"])
        self.assertNotEqual(first.json()["uuid"], another.json()["uuid"])
        self.assertEqual(models.TaskRun.objects.count(), 2)

    def test_foreign_observation_rejects_entire_selection(self):
        """A mixed selection must not create a partial run containing unauthorized observations."""
        foreign = MediaFileFactory().observations.first()
        response = self.start(observation_ids=[self.first.pk, foreign.pk])
        self.assertEqual(response.status_code, 403)
        self.assertFalse(models.TaskRun.objects.exists())

    def test_album_membership_does_not_authorize_foreign_mediafile_compute(self):
        """Seeing a foreign file through an album does not grant workgroup computation rights."""
        foreign = MediaFileFactory()
        album = AlbumFactory(owner=self.member)
        album.mediafiles.add(foreign)
        response = self.start(scope="mediafiles", observation_ids=[], mediafile_ids=[foreign.pk])
        self.assertEqual(response.status_code, 403)
        self.assertFalse(models.TaskRun.objects.exists())

    def test_manual_start_requires_post_authentication_and_csrf(self):
        """GET, unauthenticated and cross-site requests cannot enqueue work."""
        self.assertEqual(self.client.get(self.start_url).status_code, 405)
        self.client.logout()
        self.assertEqual(self.start().status_code, 302)
        protected = Client(enforce_csrf_checks=True)
        protected.force_login(self.member.user)
        response = protected.post(self.start_url, {"scope": "observations", "observation_ids": [self.first.pk]})
        self.assertEqual(response.status_code, 403)
        self.assertFalse(models.TaskRun.objects.exists())

    def test_invalid_scope_and_missing_selection_return_readable_error(self):
        """Malformed input is rejected before a durable run or task is created."""
        for data in (
            {"scope": "all"},
            {"scope": "workgroup"},
            {"scope": "observations"},
            {"scope": "observations", "observation_ids": ["x"]},
        ):
            with self.subTest(data=data):
                response = self.client.post(self.start_url, data)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.json()["message"])
        self.assertFalse(models.TaskRun.objects.exists())

    def test_workgroup_member_sees_automatic_run_but_foreign_member_cannot(self):
        """Persisted system runs remain visible to the group after reload, without cross-group leakage."""
        run = models.TaskRun.objects.create(workgroup=self.workgroup, trigger="automatic", status="succeeded")
        colleague = CaidUserFactory(workgroup=self.workgroup)
        # New CaIDUsers receive a personal group from the post-save signal.
        colleague.workgroup = self.workgroup
        colleague.save(update_fields=["workgroup"])
        self.client.force_login(colleague.user)
        for name in ("task_detail", "task_status", "task_result"):
            with self.subTest(name=name):
                response = self.client.get(reverse(f"caidapp:{name}", kwargs={"run_uuid": run.uuid}))
                self.assertEqual(response.status_code, 200)
        other = CaidUserFactory()
        self.client.force_login(other.user)
        for name in ("task_detail", "task_status", "task_result"):
            with self.subTest(name=name):
                response = self.client.get(reverse(f"caidapp:{name}", kwargs={"run_uuid": run.uuid}))
                self.assertEqual(response.status_code, 404)

    def test_list_does_not_include_another_workgroups_runs(self):
        """The task list must not expose another group's run even when its UUID is known."""
        local = models.TaskRun.objects.create(workgroup=self.workgroup, status="succeeded")
        foreign = models.TaskRun.objects.create(workgroup=CaidUserFactory().workgroup, status="succeeded")
        response = self.client.get(reverse("caidapp:task_list"), {"state": "history"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(local.uuid))
        self.assertNotContains(response, str(foreign.uuid))

    def test_model_switch_schedules_one_identification_refresh_after_commit(self):
        """The model change schedules one shared workflow after the database commit."""
        self.first.bbox_x_center = self.first.bbox_y_center = 0.5
        self.first.bbox_width = self.first.bbox_height = 0.2
        self.first.save()
        self.member.workgroup_admin = True
        self.member.save(update_fields=["workgroup_admin"])
        replacement = models.IdentificationModel.objects.create(
            name="Replacement encoder", public=True, model_path="hf-hub:example/replacement"
        )
        data = {
            "name": self.workgroup.name,
            "sequence_time_limit": self.workgroup.sequence_time_limit,
            "identity_code_regex": self.workgroup.identity_code_regex,
            "identity_merge_distinguishing_regex": self.workgroup.identity_merge_distinguishing_regex,
            "identification_model": replacement.pk,
            "detection_model_path": self.workgroup.detection_model_path,
            "detection_model_architecture": self.workgroup.detection_model_architecture,
        }
        with patch("caidapp.observation_embeddings._publish_preparation") as publish:
            with self.captureOnCommitCallbacks(execute=True):
                response = self.client.post(reverse("caidapp:workgroup-update", args=[self.workgroup.pk]), data)
                publish.assert_not_called()
        self.assertEqual(response.status_code, 302)
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_model_id, replacement.pk)
        publish.assert_called_once()
        schedule = models.ObservationEmbeddingSchedule.objects.get(workgroup=self.workgroup)
        self.assertIsNotNone(schedule.task_id)
        self.assertIsNotNone(schedule.eta)
        notices = " ".join(str(message) for message in get_messages(response.wsgi_request)).lower()
        self.assertIn("identification refresh", notices)
