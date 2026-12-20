from unittest.mock import Mock, call, patch

from caidapp import models, tasks, views
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from django.test import TestCase
from django.urls import reverse


class IdentificationProgressApiTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member and configure the identification progress endpoint."""
        self.caiduser = CaidUserFactory()
        self.client.force_login(self.caiduser.user)
        self.workgroup = self.caiduser.workgroup
        self.url = reverse("caidapp:identification_progress_api")

    @patch("caidapp.views.AsyncResult")
    def test_returns_reid_worker_progress(self, async_result):
        """Expose the worker's percent and stage for the scheduled identification task."""
        self.workgroup.identification_reid_status = "Processing"
        self.workgroup.identification_reid_message = "Running identification"
        self.workgroup.identification_scheduled_run_task_id = "identify-task-1"
        self.workgroup.save()
        async_result.return_value = Mock(
            state="PROGRESS",
            info={"percent": 41, "stage": "identify", "message": "Comparing images"},
        )

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        payload = response.json()["run"]
        self.assertEqual(payload["progress"]["percent"], 41)
        self.assertEqual(payload["progress"]["stage"], "identify")
        async_result.assert_any_call("identify-task-1")
        self.assertGreaterEqual(async_result.call_count, 1)

    @patch("caidapp.views.AsyncResult")
    def test_reconciles_stale_processing_when_worker_task_succeeded(self, async_result):
        """Reconcile a completed worker task with stale processing state and clear its scheduled task ID."""
        self.workgroup.identification_reid_status = "Processing"
        self.workgroup.identification_reid_message = "Running identification"
        self.workgroup.identification_scheduled_run_task_id = "identify-task-1"
        self.workgroup.save()
        async_result.return_value = Mock(state="SUCCESS", info={"status": "DONE"})

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        payload = response.json()["run"]
        self.assertEqual(payload["status"], "Finished")
        self.assertEqual(payload["task_id"], "")
        self.assertIn("reconciled automatically", payload["message"])
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_reid_status, "Finished")
        self.assertIsNone(self.workgroup.identification_scheduled_run_task_id)
        async_result.assert_has_calls([call("identify-task-1")])

    @patch("caidapp.views.AsyncResult", side_effect=RuntimeError("Redis unavailable"))
    def test_backend_error_keeps_progress_endpoint_available(self, async_result):
        """Return starting progress when the task result backend is unavailable."""
        self.workgroup.identification_init_status = "Processing"
        self.workgroup.identification_init_message = "Initializing"
        self.workgroup.identification_scheduled_init_task_id = "init-task-1"
        self.workgroup.save()

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["init"]["progress"]["stage"], "starting")

    def test_dashboard_reports_refresh_progress(self):
        """Render the current refresh step and link to its task details."""
        run = models.TaskRun.objects.create(
            workgroup=self.workgroup,
            kind="identification_refresh",
            status="running",
            message="Calculate missing image features",
            result={"steps": {"features": {"status": "running", "record_id": 0}}},
        )

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertContains(response, '<a id="identification-refresh-progress"')
        self.assertContains(response, "--refresh-angle: 120deg")
        self.assertContains(response, ">1/3</span>")
        self.assertContains(response, "Step 1 of 3")
        self.assertContains(response, reverse("caidapp:task_detail", args=[run.uuid]))

    @patch("caidapp.views.AsyncResult")
    def test_dashboard_poll_tracks_individual_identification_tasks(self, async_result):
        """Report running tasks and clear the spinner state when the worker finishes."""
        self.workgroup.identification_init_status = "Scheduled"
        self.workgroup.identification_reid_status = "Processing"
        self.workgroup.identification_scheduled_run_task_id = "identify-task-1"
        self.workgroup.save()
        async_result.return_value = Mock(state="PROGRESS")

        dashboard_url = reverse("caidapp:dash_identities")
        dashboard = self.client.get(dashboard_url)
        self.assertContains(
            dashboard,
            '<span id="identification-run-status" class="small text-body-secondary" role="status">'
            '<span class="spinner-border spinner-border-sm" aria-hidden="true"></span> '
            "Generating identification suggestions</span>",
            html=True,
        )
        self.assertContains(
            dashboard, 'id="identification-init-status" class="small text-body-secondary" role="status" hidden'
        )
        status = self.client.get(self.url, {"scope": "refresh"}).json()["identification_tasks"]
        self.assertEqual(status, {"init": "Scheduled", "run": "Processing"})

        async_result.return_value = Mock(state="SUCCESS", info={"status": "DONE"})
        status = self.client.get(self.url, {"scope": "refresh"}).json()["identification_tasks"]
        self.assertEqual(status, {"init": "Scheduled", "run": "Finished"})
        self.assertContains(
            self.client.get(dashboard_url),
            'id="identification-run-status" class="small text-body-secondary" role="status" hidden',
        )

    @patch("caidapp.identification_refresh.AsyncResult")
    def test_refresh_reads_the_worker_for_each_analysis_step(self, async_result):
        """Use the child task ID and expose real counts in the step table and dashboard feed."""
        children = {
            "identify": models.IdentificationRunStatistic.objects.create(
                workgroup=self.workgroup,
                operation="identify",
                task_id="identify-job",
            ),
            "unknown": models.TaskRun.objects.create(
                workgroup=self.workgroup,
                kind="compare_unknown",
                status="running",
                prepare_task_id="prepare-unknown",
                compute_task_id="unknown-job",
            ),
            "known": models.TaskRun.objects.create(
                workgroup=self.workgroup,
                kind="review_known",
                status="running",
                compute_task_id="known-job",
            ),
            "outliers": models.IdentificationOutlierSuggestionResult.objects.create(
                workgroup=self.workgroup,
                status="processing",
                task_id="outliers-job",
            ),
            "merges": models.IdentificationSimilarPairResult.objects.create(
                workgroup=self.workgroup,
                task_id="merges-job",
            ),
        }
        run = models.TaskRun.objects.create(workgroup=self.workgroup, kind="identification_refresh", status="running")
        status_url = reverse("caidapp:task_status", args=[run.uuid])
        detail_url = reverse("caidapp:task_detail", args=[run.uuid])
        for key, child in children.items():
            with self.subTest(step=key):
                run.result = {"steps": {key: {"status": "running", "record_id": child.pk}}}
                run.save(update_fields=["result"])
                unit = "pairs" if key == "merges" else "batches"
                work = {"completed": 2, "total": 5, "unit": unit}
                async_result.return_value = Mock(state="PROGRESS", info={"message": "Comparing features", "work": work})
                expected = {"label": "Comparing features", **work}
                status = self.client.get(status_url).json()["steps"][0]
                self.assertEqual(status["analysis_progress"], expected)
                async_result.assert_called_with(f"{key}-job")
                dashboard = self.client.get(self.url, {"scope": "refresh"}).json()["refresh"]
                self.assertEqual(dashboard["analysis_progress"], expected)
                self.assertContains(self.client.get(detail_url), f"2 / 5 {unit} completed")

        children["merges"].status = "done"
        children["merges"].pixel_status = "processing"
        children["merges"].save(update_fields=["status", "pixel_status"])
        detail = self.client.get(detail_url)
        self.assertContains(detail, "Checking for exact pixel matches")
        self.assertNotContains(detail, "5 pairs completed")


class IdentificationRunStatisticTest(TestCase):
    def test_finish_identification_run_statistic_sets_duration(self):
        """Store task completion time and a nonnegative identification duration."""
        workgroup = CaidUserFactory().workgroup
        statistic = tasks.create_identification_run_statistic(
            workgroup=workgroup,
            operation="identify",
            image_number=2,
            video_number=1,
        )

        tasks.finish_identification_run_statistic(statistic.id, "finished", "task-1")

        statistic.refresh_from_db()
        self.assertEqual(statistic.status, "finished")
        self.assertEqual(statistic.task_id, "task-1")
        self.assertIsNotNone(statistic.finished_at)
        self.assertGreaterEqual(statistic.duration_seconds, 0)

    @patch("caidapp.tasks.signature")
    def test_bulk_identification_dispatch_creates_statistic(self, signature_mock):
        """Count eligible images and skip videos during bulk dispatch."""
        caiduser = CaidUserFactory()
        workgroup = caiduser.workgroup
        workgroup.check_taxon_before_identification = False
        workgroup.identification_model = models.IdentificationModel.objects.create(
            name="Test model",
            model_path="model-path",
            workgroup=workgroup,
        )
        workgroup.identification_initialized_model = workgroup.identification_model
        workgroup.save()
        archive = UploadedArchiveFactory(owner=caiduser, is_for_identification=True, import_finished=True)
        for media_type in ("image", "video"):
            AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive, media_type=media_type))
        signature_mock.return_value.apply_async.return_value = Mock(id="identify-task-1")

        started = views.run_identification_bulk(workgroup, uploaded_archives=[archive])

        self.assertTrue(started)
        statistic = models.IdentificationRunStatistic.objects.get(task_id="identify-task-1")
        self.assertEqual(statistic.operation, "identify")
        self.assertEqual(statistic.image_number, 1)
        self.assertEqual(statistic.video_number, 0)
