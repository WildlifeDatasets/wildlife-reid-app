from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZipInfo

import pandas as pd
from caidapp import tasks
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    LocalityFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)
from caidapp.models import Sequence, TaskRun
from caidapp.services.media_deletion import delete_user_mediafiles
from django.core.exceptions import ValidationError
from django.template.loader import render_to_string
from django.test import TestCase
from django.urls import reverse


class TaxonProgressApiTest(TestCase):
    def setUp(self):
        """Prepare an authenticated archive owner and a scheduled taxon task for progress queries."""
        self.caiduser = CaidUserFactory()
        self.client.force_login(self.caiduser.user)
        self.archive = UploadedArchiveFactory(
            owner=self.caiduser,
            taxon_status="TAIP",
            taxon_task_id="taxon-task-1",
        )
        self.url = reverse("caidapp:uploads_status_api", args=["species"])

    @patch("caidapp.views.AsyncResult")
    def test_combines_classification_and_capture_time_progress(self, async_result):
        """Continue to report processing until timestamps and grouping finish."""
        self.archive.import_finished = False
        self.archive.import_mapping = {"read_timestamp_ocr": True}
        self.archive.save(update_fields=["import_finished", "import_mapping"])
        async_result.return_value = Mock(state="PROGRESS", info={"percent": 50, "stage": "classification"})

        def item():
            return self.client.get(self.url, {"ids": self.archive.pk}).json()["archives"][0]

        self.assertEqual(item()["progress"]["percent"], 32)
        run = TaskRun.objects.create(
            kind="capture_times",
            request_key=f"capture_times:{self.archive.pk}",
            trigger="automatic",
            status="running",
            result={"total": 10, "processed": 5, "read_ocr": True},
        )
        self.assertEqual(item()["progress"]["percent"], 50)
        self.archive.taxon_status = "TAID"
        self.archive.import_finished = True
        self.archive.save(update_fields=["taxon_status", "import_finished"])
        self.assertTrue(item()["processing"])
        self.assertEqual(item()["progress"]["percent"], 82)
        self.assertContains(self.client.get(reverse("caidapp:home")), f'data-archive-id="{self.archive.pk}"')
        detail = self.client.get(reverse("caidapp:uploadedarchive_detail", args=[self.archive.pk]))
        self.assertContains(detail, "data-active-only")
        self.assertNotContains(detail, "Media import complete")
        run.result["processed"] = 10
        run.save()
        self.assertEqual(item()["progress"]["percent"], 99)
        run.status = "succeeded"
        run.save()
        self.assertFalse(item()["processing"])
        self.assertEqual(item()["progress"]["percent"], 100)
        detail = self.client.get(reverse("caidapp:uploadedarchive_detail", args=[self.archive.pk]))
        self.assertContains(detail, "Overall 100%")

    def test_failed_capture_time_extraction_does_not_report_completion(self):
        """Keep failed timestamp extraction below full completion."""
        self.archive.taxon_status = "TAID"
        self.archive.import_finished = True
        self.archive.save(update_fields=["taxon_status", "import_finished"])
        TaskRun.objects.create(
            kind="capture_times",
            request_key=f"capture_times:{self.archive.pk}",
            trigger="automatic",
            status="failed",
            result={"total": 10, "processed": 5},
        )
        item = self.client.get(self.url, {"ids": self.archive.pk}).json()["archives"][0]
        self.assertFalse(item["processing"])
        self.assertEqual(item["status"], "Needs attention")
        self.assertLess(item["progress"]["percent"], 100)

    @patch("caidapp.views.AsyncResult")
    def test_completed_capture_times_wait_for_detection_and_classification(self, async_result):
        """Wait for classification when timestamp extraction finishes first."""
        async_result.return_value = Mock(state="PROGRESS", info={"percent": 50, "stage": "detection"})
        TaskRun.objects.create(
            kind="capture_times",
            request_key=f"capture_times:{self.archive.pk}",
            trigger="automatic",
            status="succeeded",
            result={"total": 10, "processed": 10, "read_ocr": False},
        )
        item = self.client.get(self.url, {"ids": self.archive.pk}).json()["archives"][0]
        self.assertTrue(item["processing"])
        self.assertEqual(item["progress"]["percent"], 55)
        self.assertEqual(item["progress"]["capture_times"]["state"], "done")

    def test_manual_capture_times_use_the_whole_progress_bar(self):
        """Use standalone progress for a manual timestamp extraction."""
        self.archive.taxon_status = "TAID"
        self.archive.import_finished = True
        self.archive.save(update_fields=["taxon_status", "import_finished"])
        TaskRun.objects.create(
            kind="capture_times",
            request_key=f"capture_times:{self.archive.pk}",
            trigger="manual",
            status="running",
            result={"total": 10, "processed": 4},
        )
        item = self.client.get(self.url, {"ids": self.archive.pk}).json()["archives"][0]
        self.assertTrue(item["processing"])
        self.assertEqual(item["progress"]["percent"], 40)

    @patch("caidapp.views.AsyncResult")
    def test_returns_worker_progress(self, async_result):
        """Return the taxon worker's detection stage and 54 percent progress."""
        async_result.return_value = Mock(
            state="PROGRESS",
            info={
                "percent": 54,
                "stage": "detection",
                "message": "Detecting objects",
                "completed": 2,
                "total": 5,
                "detected": 7,
                "classified": -1,
                "stages": ["detection", "classification"],
                "stage_remaining": 45,
            },
        )

        response = self.client.get(self.url, {"ids": str(self.archive.id)})

        self.assertEqual(response.status_code, 200)
        progress = response.json()["archives"][0]["progress"]
        self.assertEqual(progress["percent"], 54)
        self.assertEqual(progress["stage"], "detection")
        self.assertEqual(progress["detected"], 7)
        self.assertNotIn("classified", progress)
        self.assertEqual(progress["stage_remaining"], 45)
        self.assertEqual(progress["stages"], ["detection", "classification"])
        async_result.assert_called_once_with("taxon-task-1")

    @patch("caidapp.views.AsyncResult")
    def test_returns_ocr_counts_and_current_file(self, async_result):
        """Return OCR stage counts and the current file from the running task's progress."""
        async_result.return_value = Mock(
            state="PROGRESS",
            info={
                "percent": 11,
                "stage": "read_ocr",
                "message": "Reading timestamps with OCR",
                "completed": 17,
                "total": 107,
                "current_file": "camera-018.jpg",
            },
        )
        self.archive.status_message = "Processing will be done in a minute"
        self.archive.save(update_fields=["status_message"])

        item = self.client.get(self.url, {"ids": self.archive.id}).json()["archives"][0]

        self.assertTrue(item["processing"])
        self.assertEqual(item["status_message"], "Processing upload")
        self.assertEqual(item["progress"]["stage"], "read_ocr")
        self.assertEqual(item["progress"]["completed"], 17)
        self.assertEqual(item["progress"]["total"], 107)
        self.assertEqual(item["progress"]["current_file"], "camera-018.jpg")

    def test_upload_and_dashboard_render_live_progress_for_visible_jobs(self):
        """Render live progress for the member's active upload on the uploads and home pages only."""
        self.archive.name = "Active camera upload"
        self.archive.status_message = "Processing will be done in a minute"
        self.archive.save(update_fields=["name", "status_message"])
        UploadedArchiveFactory(owner=self.caiduser, name="Completed camera upload", taxon_status="TAID")
        UploadedArchiveFactory(owner=CaidUserFactory(), name="Private camera upload", taxon_status="TAIP")

        for page in ("uploads", "home"):
            with self.subTest(page=page):
                response = self.client.get(reverse(f"caidapp:{page}"))
                self.assertContains(response, f'data-archive-id="{self.archive.pk}"')
                self.assertContains(response, "Active camera upload")
                self.assertContains(response, "data-upload-meter")
                self.assertNotContains(response, "Processing will be done in a minute")
                self.assertNotContains(response, "Private camera upload")
                if page == "home":
                    self.assertNotContains(response, "Completed camera upload")

    @patch("caidapp.views.AsyncResult")
    def test_successful_worker_waiting_for_import_reports_99_percent(self, async_result):
        """Report 99 percent while a successful worker result is still awaiting import."""
        async_result.return_value = Mock(state="SUCCESS", info={"status": "DONE"})

        response = self.client.get(self.url, {"ids": str(self.archive.id)})

        progress = response.json()["archives"][0]["progress"]
        self.assertEqual(progress["percent"], 99)
        self.assertEqual(progress["stage"], "import_results")

    @patch("caidapp.views.AsyncResult", side_effect=RuntimeError("Redis unavailable"))
    def test_backend_error_keeps_status_endpoint_available(self, async_result):
        """Keep the status response available with null progress when the result backend fails."""
        response = self.client.get(self.url, {"ids": str(self.archive.id)})

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["archives"][0]["progress"])

    @patch("caidapp.views.AsyncResult")
    def test_requested_ids_limit_backend_lookups(self, async_result):
        """Look up task results only for archive IDs requested by the client."""
        other = UploadedArchiveFactory(
            owner=self.caiduser,
            taxon_status="TAIP",
            taxon_task_id="taxon-task-2",
        )
        async_result.return_value = Mock(state="PENDING", info=None)

        response = self.client.get(self.url, {"ids": str(self.archive.id)})

        self.assertEqual([item["id"] for item in response.json()["archives"]], [self.archive.id])
        async_result.assert_called_once_with("taxon-task-1")
        self.assertNotEqual(other.id, self.archive.id)


class TaxonTaskDispatchTest(TestCase):
    @patch("caidapp.tasks.signature")
    def test_registration_records_originally_unregistered_paths_and_does_not_resurrect(self, signature):
        """Keep first-registration provenance distinct from intentionally removed media across retry."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=Path(root) / "media"):
            media_root = Path(root) / "media"
            output_dir = media_root / "output"
            output_dir.mkdir(parents=True)
            with ZipFile(media_root / "source.zip", "w") as source:
                for name in (
                    "camera/a.jpg",
                    "camera/b.jpg",
                    "note.csv",
                    "unsupported.bin",
                    "corrupt.jpg",
                    "duplicate.jpg",
                    "ambiguous.jpg",
                    "./ambiguous.jpg",
                ):
                    source.writestr(name, name.encode())
            archive = UploadedArchiveFactory(
                outputdir=str(output_dir),
                archivefile="source.zip",
                taxon_status="TAIP",
                taxon_task_id="prepare",
                import_finished=False,
            )
            manifest = output_dir / "prepared.csv"
            metadata_file = output_dir / "metadata.csv"

            def register(names, task_id):
                pd.DataFrame(
                    [
                        {
                            "image_path": Path(name).stem + ".webp",
                            "absolute_media_path": str(output_dir / "images" / (Path(name).stem + ".webp")),
                            "datetime": "2020-03-04T09:00:00Z",
                            "datetime_source": "EXIF",
                            "media_type": "image",
                            "original_path": name,
                        }
                        for name in names
                    ]
                ).to_csv(manifest)
                tasks.register_prepared_taxon_archive(
                    archive.pk, task_id, str(manifest), str(output_dir / "images.zip"), str(metadata_file), False
                )

            register(["camera/a.jpg", "camera/b.jpg", "ambiguous.jpg"], "prepare")
            archive.refresh_from_db()
            excluded = ["ambiguous.jpg", "corrupt.jpg", "duplicate.jpg", "note.csv", "unsupported.bin"]
            self.assertEqual(archive.import_mapping["source_archive_nonregistered_paths"], excluded)
            self.assertEqual(
                set(archive.mediafile_set.values_list("original_filename", flat=True)), {"camera/a.jpg", "camera/b.jpg"}
            )
            delete_user_mediafiles(archive.mediafile_set.filter(original_filename="camera/b.jpg"))

            archive.taxon_task_id = "retry"
            archive.save(update_fields=["taxon_task_id"])
            register(["camera/a.jpg", "camera/b.jpg", "duplicate.jpg"], "retry")
            archive.refresh_from_db()
            self.assertEqual(archive.import_mapping["source_archive_nonregistered_paths"], excluded)
            self.assertEqual(archive.mediafile_set.get().original_filename, "camera/a.jpg")
            self.assertEqual(pd.read_csv(manifest)["original_path"].tolist(), ["camera/a.jpg"])

            archive.import_finished = True
            archive.taxon_status = "TV"
            archive.save(update_fields=["import_finished", "taxon_status"])
            retained_id = archive.mediafile_set.get().pk
            with self.assertRaises(ValidationError):
                tasks.run_species_prediction_async(archive, force_init=True)
            archive.refresh_from_db()
            self.assertEqual(archive.import_mapping["source_archive_nonregistered_paths"], excluded)
            self.assertNotIn("source_archive_force_rebuild_paths", archive.import_mapping)
            self.assertEqual(archive.import_mapping["source_archive_deleted_paths"], ["camera/b.jpg"])
            self.assertEqual(archive.mediafile_set.get().original_filename, "camera/a.jpg")
            self.assertEqual(archive.mediafile_set.get().pk, retained_id)

    @patch("caidapp.tasks.update_metadata_csv_by_uploaded_archive")
    @patch("caidapp.tasks._run_taxon_classification_init_message")
    @patch("caidapp.tasks.signature")
    def test_dispatch_stores_worker_task_id(
        self,
        signature_mock,
        init_message,
        update_metadata,
    ):
        """Persist the preparation ID and dispatch the ZIP to preparation only."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=root):
            with ZipFile(Path(root) / "source.zip", "w") as source:
                source.writestr("a.jpg", b"original JPG")
            for mapping in ({}, {"read_timestamp_ocr": False}, {"read_timestamp_ocr": True}):
                with self.subTest(mapping=mapping):
                    archive = UploadedArchiveFactory(
                        archivefile="source.zip", import_finished=False, import_mapping=mapping
                    )
                    tasks.run_species_prediction_async(archive)
                    archive.refresh_from_db()
                    dispatch = signature_mock.return_value.apply_async.call_args.kwargs
                    self.assertEqual(archive.taxon_task_id, dispatch["task_id"])
                    worker_kwargs = signature_mock.call_args.kwargs["kwargs"]
                    self.assertIs(worker_kwargs["read_timestamp_ocr"], False)
                    self.assertIs(worker_kwargs["defer_timestamps"], True)
                    self.assertEqual(signature_mock.call_args.args, ("prepare_taxon_archive",))

    @patch("caidapp.tasks.signature")
    @patch("caidapp.services.reclassification.start_reclassification")
    def test_completed_upload_without_source_uses_registered_predictions_only(self, reclassify, signature):
        """Refresh a retired upload without rerunning import, deleting media or changing annotations."""
        archive = UploadedArchiveFactory(archivefile="", import_finished=True, taxon_status="TV")
        media = MediaFileFactory(parent=archive)
        taxon = TaxonFactory()
        observation = AnimalObservationFactory(mediafile=media, taxon=taxon, taxon_verified=True)
        operator = CaidUserFactory(user__is_staff=True)

        run = tasks.run_species_prediction_async(archive, requested_by=operator)

        self.assertIs(run, reclassify.return_value)
        reclassify.assert_called_once_with(archive.pk, requested_by=operator)
        signature.assert_not_called()
        archive.refresh_from_db()
        observation.refresh_from_db()
        self.assertTrue(archive.import_finished)
        self.assertEqual(archive.taxon_status, "TV")
        self.assertEqual(observation.taxon_id, taxon.pk)
        self.assertTrue(observation.taxon_verified)
        self.assertEqual(archive.mediafile_set.get().pk, media.pk)

    @patch("caidapp.tasks.signature")
    @patch("caidapp.services.reclassification.start_reclassification")
    def test_missing_source_disallows_force_and_unfinished_import(self, reclassify, signature):
        """Preserve media and archive state when ZIP-dependent operations cannot run."""
        archive = UploadedArchiveFactory(archivefile="missing.zip", import_finished=True)
        media = MediaFileFactory(parent=archive)
        with self.assertRaisesMessage(ValidationError, "Force initialization requires the source ZIP"):
            tasks.run_species_prediction_async(archive, force_init=True)
        archive.refresh_from_db()
        self.assertTrue(archive.import_finished)
        self.assertEqual(archive.mediafile_set.get().pk, media.pk)
        archive.import_finished = False
        archive.save(update_fields=["import_finished"])
        with self.assertRaisesMessage(ValidationError, "The source ZIP is required to finish importing"):
            tasks.run_species_prediction_async(archive)
        reclassify.assert_not_called()
        signature.assert_not_called()

    def test_retired_upload_counts_and_display_name_remain_available(self):
        """Preserve historical ZIP counts and expose the retired source filename."""
        archive = UploadedArchiveFactory(
            archivefile="",
            name="",
            import_mapping={"source_archive_retirement": {"original_name": "camera/source.zip"}},
            files_at_upload=4,
            images_at_upload=2,
            videos_at_upload=1,
            mediafiles_at_upload=3,
        )
        self.assertFalse(archive.source_archive_available)
        self.assertEqual(archive.get_name(), "source.zip")
        self.assertEqual(str(archive), "source")
        self.assertEqual(
            archive.number_of_media_files_in_archive(), {"file_count": 4, "image_count": 2, "video_count": 1}
        )

    def test_retired_upload_without_historical_counts_uses_current_media(self):
        """Derive a count estimate from registered media without changing historical fields."""
        archive = UploadedArchiveFactory(archivefile="")
        MediaFileFactory(parent=archive, media_type="image")
        MediaFileFactory(parent=archive, media_type="video")
        self.assertEqual(
            archive.number_of_media_files_in_archive(), {"file_count": 2, "image_count": 1, "video_count": 1}
        )
        archive.refresh_from_db()
        self.assertEqual(archive.mediafiles_at_upload, 0)
        self.assertEqual(archive.files_at_upload, 0)

    @patch("caidapp.services.reclassification.start_reclassification")
    def test_staff_run_route_remains_available_after_source_retirement(self, reclassify):
        """Keep registered-media reclassification and exports while hiding unavailable source actions."""
        operator = CaidUserFactory(user__is_staff=True)
        archive = UploadedArchiveFactory(owner=operator, archivefile="")
        self.client.force_login(operator.user)
        detail = reverse("caidapp:uploadedarchive_detail", args=[archive.pk])
        force = reverse("caidapp:run_taxon_classification_force_init", args=[archive.pk])
        response = self.client.get(detail)
        self.assertContains(response, reverse("caidapp:export_original_media", args=[archive.pk]))
        self.assertContains(response, reverse("caidapp:start_reclassification", args=[archive.pk]))
        self.assertNotContains(response, force)
        self.assertContains(response, "Force initialization requires the source ZIP")
        self.assertRedirects(
            self.client.post(reverse("caidapp:start_reclassification", args=[archive.pk])),
            detail,
            fetch_redirect_response=False,
        )
        reclassify.assert_called_once_with(archive.pk, requested_by=operator)
        reclassify.reset_mock()
        self.assertContains(self.client.get(force), "Review taxon classification")
        reclassify.assert_not_called()

    @patch("caidapp.tasks.signature")
    @patch("caidapp.tasks.make_thumbnail_for_uploaded_archive")
    def test_prepared_archive_registers_media_before_inference_and_applies_result_by_id(self, thumbnail, signature):
        """Exercise the API stages of the archive handoff with a prepared image manifest."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=Path(root) / "media"):
            media_root = Path(root) / "media"
            output_dir = media_root / "output"
            output_dir.mkdir(parents=True)
            with ZipFile(media_root / "source.zip", "w") as source:
                source.writestr(ZipInfo("camera/a.jpg", date_time=(2020, 3, 4, 9, 0, 0)), b"original JPG")
            archive = UploadedArchiveFactory(
                outputdir=str(output_dir),
                taxon_status="TAIP",
                taxon_task_id="prepare",
                import_finished=False,
                archivefile="source.zip",
            )
            manifest_path = output_dir / "prepared.csv"
            metadata_file = output_dir / "metadata.csv"
            prepared_image = output_dir / "images" / "a.webp"
            pd.DataFrame(
                [
                    {
                        "image_path": "a.webp",
                        "absolute_media_path": str(prepared_image),
                        "datetime": "2026-11-19T14:32:08Z",
                        "datetime_source": "File system",
                        "media_type": "image",
                        "original_path": "camera/a.jpg",
                        "locality_name": "Prepared camera",
                    }
                ]
            ).to_csv(manifest_path)
            tasks.register_prepared_taxon_archive(
                archive.pk,
                "prepare",
                str(manifest_path),
                str(output_dir / "images.zip"),
                str(metadata_file),
                False,
            )

            media = archive.mediafile_set.get()
            self.assertEqual(media.captured_at.year, 2020)
            self.assertEqual(media.locality.name, "Prepared camera")
            self.assertIsNotNone(media.sequence_id)
            placeholder_id = media.observations.get().pk
            self.assertTrue(media.observations.get().is_no_detection_placeholder)
            prepared = pd.read_csv(manifest_path, index_col=0)
            self.assertEqual(prepared["media_id"].tolist(), [media.pk])
            self.assertEqual(prepared["datetime"].tolist(), ["2020-03-04T09:00:00"])
            self.assertIn("assumed", prepared.loc[0, "datetime_source"])
            original = Path(root) / "media_originals" / media.original_file
            self.assertEqual(original.read_bytes(), b"original JPG")
            self.assertEqual(signature.call_args.args, ("predict_prepared_media",))
            self.assertNotIn("input_archive_file", signature.call_args.kwargs["kwargs"]["archive"])

            archive.refresh_from_db()
            self.assertEqual(archive.earliest_captured_at, media.captured_at)
            self.assertEqual(archive.latest_captured_at, media.captured_at)
            # Editing registered metadata and manually changing a sequence while
            # inference is running must survive the subsequent result callback.
            changed_time = media.captured_at + timedelta(days=1)
            changed_locality = LocalityFactory(owner=archive.owner)
            changed_sequence = Sequence.objects.create(uploaded_archive=archive, local_id=500)
            media.captured_at = changed_time
            media.locality = changed_locality
            media.sequence = changed_sequence
            media.save(update_fields=["captured_at", "locality", "sequence"])
            prepared["predicted_category"] = "Canis lupus"
            prepared["detection_results"] = repr(
                [
                    {
                        "bbox": [1, 1, 4, 4],
                        "size": [8, 8],
                        "orientation": "unknown",
                        "orientation_score": 0,
                        "predicted_category": "Canis lupus",
                        "predicted_prob": 0.9,
                        "predicted_category_raw": "Canis lupus",
                        "predicted_prob_raw": 0.9,
                    },
                    {
                        "bbox": [4, 4, 7, 7],
                        "size": [8, 8],
                        "orientation": "unknown",
                        "orientation_score": 0,
                        "predicted_category": "Vulpes vulpes",
                        "predicted_prob": 0.8,
                        "predicted_category_raw": "Vulpes vulpes",
                        "predicted_prob_raw": 0.8,
                    },
                ]
            )
            prepared.to_csv(metadata_file)
            with patch("caidapp.models.MediaFile.make_thumbnail_for_mediafile_if_necessary"):
                tasks.on_success_predict_taxon(
                    {"status": "DONE"},
                    uploaded_archive_id=archive.pk,
                    zip_file="output/images.zip",
                    csv_file="output/metadata.csv",
                    expected_taxon_task_id=archive.taxon_task_id,
                )
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_status, "TAID", archive.status_message)
            self.assertEqual(archive.mediafile_set.count(), 1)
            media.refresh_from_db()
            self.assertEqual(media.captured_at, changed_time)
            self.assertEqual(media.locality_id, changed_locality.pk)
            self.assertEqual(media.sequence_id, changed_sequence.pk)
            self.assertEqual(media.metadata_json["original_file_times"]["modified"]["source"], "zip_dos")
            observations = list(media.observations.order_by("pk"))
            self.assertEqual(observations[0].pk, placeholder_id)
            self.assertEqual([obs.taxon.name for obs in observations], ["Canis lupus", "Vulpes vulpes"])
            self.assertEqual([obs.predicted_taxon.name for obs in observations], ["Canis lupus", "Vulpes vulpes"])

    @patch("caidapp.tasks.signature")
    def test_zip_capture_times_group_before_inference_even_if_classification_fails(self, signature):
        """Use corrected dates for initial grouping and keep it across a failed classification and retry."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=Path(root) / "media"):
            media_root = Path(root) / "media"
            output_dir = media_root / "output"
            output_dir.mkdir(parents=True)
            with ZipFile(media_root / "source.zip", "w") as source:
                source.writestr(ZipInfo("a.jpg", date_time=(2020, 3, 4, 9, 0, 0)), b"first original")
                source.writestr(ZipInfo("b.jpg", date_time=(2020, 3, 4, 9, 1, 0)), b"second original")
            archive = UploadedArchiveFactory(
                outputdir=str(output_dir),
                archivefile="source.zip",
                import_finished=False,
                taxon_status="TAIP",
                taxon_task_id="prepare",
                auto_recalculate_sequences=True,
            )
            manifest_path = output_dir / "prepared.csv"
            pd.DataFrame(
                [
                    {
                        "image_path": f"{letter}.webp",
                        "absolute_media_path": str(output_dir / "images" / f"{letter}.webp"),
                        "datetime": f"2026-11-{day}T14:32:08Z",
                        "datetime_source": "File system",
                        "media_type": "image",
                        "original_path": f"{letter}.jpg",
                        "locality_name": "Camera",
                    }
                    for letter, day in (("a", 19), ("b", 20))
                ]
            ).to_csv(manifest_path)
            registration_args = (
                str(manifest_path),
                str(output_dir / "images.zip"),
                str(output_dir / "metadata.csv"),
                False,
            )
            tasks.register_prepared_taxon_archive(archive.pk, "prepare", *registration_args)

            first, second = archive.mediafile_set.order_by("original_filename")
            self.assertEqual(second.captured_at - first.captured_at, timedelta(minutes=1))
            self.assertIsNotNone(first.sequence_id)
            self.assertEqual(first.sequence_id, second.sequence_id)
            self.assertEqual(first.locality_id, second.locality_id)

            archive.refresh_from_db()
            tasks.on_success_predict_taxon(
                {"status": "FAILED"},
                uploaded_archive_id=archive.pk,
                zip_file="",
                csv_file="",
                expected_taxon_task_id=archive.taxon_task_id,
            )
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_status, "F")
            second.refresh_from_db()
            self.assertEqual(second.sequence_id, first.sequence_id)

            archive.taxon_status = "TAIP"
            archive.taxon_task_id = "retry"
            archive.save(update_fields=["taxon_status", "taxon_task_id"])
            with patch("caidapp.models.UploadedArchive.make_sequences") as make_sequences:
                tasks.register_prepared_taxon_archive(archive.pk, "retry", *registration_args)
                make_sequences.assert_not_called()
            self.assertEqual(archive.mediafile_set.count(), 2)
            self.assertEqual(signature.call_args.args, ("predict_prepared_media",))


class TaxonProgressTemplateTest(TestCase):
    def test_live_status_uses_one_overall_meter_and_expands_only_on_detail(self):
        """Render one overall meter always and the stage meter and timeline only when expanded."""
        archive = UploadedArchiveFactory(taxon_status="TAIP")
        for expanded in (True, False):
            html = render_to_string(
                "caidapp/upload_live_status.html", {"uploadedarchive": archive, "expanded": expanded}
            )
            self.assertEqual(html.count("data-upload-meter"), 1)
            self.assertIn("data-upload-objects", html)
            self.assertEqual("data-stage-meter" in html, expanded)
            self.assertEqual("data-upload-timeline" in html, expanded)

    def test_processing_archive_renders_progress_indicator(self):
        """Render a visible progress ring associated with the processing archive ID."""
        archive = UploadedArchiveFactory(taxon_status="TAIP", status_message="Processing upload")

        html = render_to_string("caidapp/upload_progress.html", {"uploadedarchive": archive})

        self.assertIn(f'id="progress-{archive.id}"', html)
        self.assertIn(f'data-archive-id="{archive.id}"', html)
        self.assertIn('class="upload-progress-ring"', html)
        self.assertIn('class="upload-progress-value"', html)
        self.assertNotIn(" d-none", html)


class ResetTaxonProcessingTest(TestCase):
    def test_staff_can_reset_only_the_requested_run(self):
        """Protect the action, mark the worker task and ignore its subsequent callbacks."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=root):
            owner = CaidUserFactory()
            archive = UploadedArchiveFactory(
                owner=owner,
                outputdir=str(Path(root) / "output"),
                taxon_status="TAIP",
                taxon_task_id="active",
            )
            url = reverse("caidapp:reset_taxon_processing", args=[archive.pk])
            self.client.force_login(owner.user)
            self.assertEqual(self.client.post(url, {"task_id": "active"}).status_code, 403)
            owner.user.is_staff = True
            owner.user.save(update_fields=["is_staff"])
            self.assertEqual(self.client.get(url).status_code, 405)
            self.assertEqual(self.client.post(url, {"task_id": "stale"}).status_code, 302)
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_task_id, "active")

            with patch("caidapp.tasks.current_app.control.revoke") as revoke:
                with self.captureOnCommitCallbacks(execute=True):
                    self.assertEqual(self.client.post(url, {"task_id": "active"}).status_code, 302)
                revoke.assert_called_once_with("active")
            archive.refresh_from_db()
            marker = Path(archive.outputdir) / f".taxon-cancelled-{sha256(b'active').hexdigest()}"
            self.assertTrue(marker.is_file())
            self.assertEqual(archive.taxon_status, "F")
            self.assertEqual(archive.taxon_task_id, "")
            self.assertTrue(archive.import_finished)

            archive.taxon_status = "TAIP"
            archive.taxon_task_id = "replacement"
            archive.save(update_fields=["taxon_status", "taxon_task_id"])
            tasks.on_success_predict_taxon(
                {"status": "DONE"},
                uploaded_archive_id=archive.pk,
                zip_file="",
                csv_file="",
                expected_taxon_task_id="active",
            )
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_status, "TAIP")
            self.assertEqual(archive.taxon_task_id, "replacement")
