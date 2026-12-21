"""Exercise independent timestamp extraction on registered media files."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
from caidapp import capture_time_tasks, tasks
from caidapp.models import TaskRun
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .factories import CaidUserFactory, MediaFileFactory, UploadedArchiveFactory


class CaptureTimeTest(TestCase):
    @patch("caidapp.tasks.signature")
    @patch("caidapp.capture_time_tasks._publish")
    def test_registration_dispatches_independent_time_and_inference_branches(self, publish, inference):
        """Register original media immediately and group only after timestamp extraction returns."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=Path(root) / "media"):
            output = Path(root) / "media" / "output"
            output.mkdir(parents=True)
            with ZipFile(output.parent / "source.zip", "w") as source:
                source.writestr("camera/a.jpg", b"original JPG")
            archive = UploadedArchiveFactory(
                outputdir=str(output),
                taxon_status="TAIP",
                taxon_task_id="prepare",
                import_finished=False,
                archivefile="source.zip",
                import_mapping={"read_timestamp_ocr": True},
            )
            manifest = output / "prepared.csv"
            pd.DataFrame(
                [
                    {
                        "image_path": "a.webp",
                        "absolute_media_path": str(output / "images" / "a.webp"),
                        "datetime": None,
                        "media_type": "image",
                        "original_path": "camera/a.jpg",
                    }
                ]
            ).to_csv(manifest)
            with self.captureOnCommitCallbacks(execute=True):
                tasks.register_prepared_taxon_archive(
                    archive.pk,
                    "prepare",
                    str(manifest),
                    str(output / "images.zip"),
                    str(output / "metadata.csv"),
                    False,
                    defer_timestamps=True,
                )
            media = archive.mediafile_set.get()
            self.assertIsNone(media.sequence_id)
            self.assertTrue(media.observations.get().is_no_detection_placeholder)
            run = TaskRun.objects.get(kind=capture_time_tasks.KIND)
            self.assertEqual(run.status, "queued")
            self.assertTrue(run.model_snapshot["ocr"])
            inference.assert_called_once()
            self.assertEqual(inference.call_args.args, ("predict_prepared_media",))
            publish.assert_called_once()
            with self.captureOnCommitCallbacks(execute=True):
                capture_time_tasks.prepare_capture_times(run.pk)
            run.refresh_from_db()
            self.assertEqual(run.status, "running")
            capture_time_tasks.store_capture_times(
                [{"id": media.pk, "datetime": "2020-03-04 09:00:00", "source": "OCR", "exif": {}}],
                archive.pk,
                run.pk,
                run.compute_task_id,
                [media.pk],
                1,
            )
            media.refresh_from_db()
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_status, "TAIP")
            self.assertEqual(media.captured_at.year, 2020)
            self.assertIsNotNone(media.sequence_id)
            self.assertEqual(archive.earliest_captured_at, media.captured_at)
            self.assertEqual(capture_time_tasks.capture_time_status(archive.pk)["state"], "done")
            recorded_time = media.captured_at
            prepared = pd.read_csv(manifest, index_col=0)
            prepared["predicted_category"] = "Canis lupus"
            prepared["detection_results"] = repr([])
            prepared.to_csv(output / "metadata.csv")
            with (
                patch("caidapp.tasks.make_thumbnail_for_uploaded_archive"),
                patch("caidapp.models.MediaFile.make_thumbnail_for_mediafile_if_necessary"),
            ):
                tasks.on_success_predict_taxon(
                    {"status": "DONE"},
                    uploaded_archive_id=archive.pk,
                    zip_file="output/images.zip",
                    csv_file="output/metadata.csv",
                    expected_taxon_task_id=archive.taxon_task_id,
                )
            archive.refresh_from_db()
            media.refresh_from_db()
            self.assertTrue(archive.import_finished, archive.status_message)
            self.assertEqual(media.captured_at, recorded_time)
            self.assertEqual(media.metadata_json["datetime_source"], "OCR")
            exported = pd.read_csv(output / "metadata.csv", index_col=0)
            self.assertEqual(exported.loc[0, "datetime_source"], "OCR")
            self.assertEqual(pd.Timestamp(exported.loc[0, "datetime"]), recorded_time)
            observation_ids = list(media.observations.values_list("pk", flat=True))
            with self.captureOnCommitCallbacks(execute=True):
                rerun = capture_time_tasks.start_capture_times(archive.pk, read_ocr=False)
            with self.captureOnCommitCallbacks(execute=True):
                capture_time_tasks.prepare_capture_times(rerun.pk)
            rerun.refresh_from_db()
            capture_time_tasks.store_capture_times(
                [{"id": media.pk, "datetime": "2021-03-04 09:00:00", "source": "EXIF:CreateDate"}],
                archive.pk,
                rerun.pk,
                rerun.compute_task_id,
                [media.pk],
                1,
            )
            media.refresh_from_db()
            self.assertEqual(media.captured_at.year, 2021)
            self.assertEqual(list(media.observations.values_list("pk", flat=True)), observation_ids)
            exported = pd.read_csv(output / "metadata.csv", index_col=0)
            self.assertEqual(exported.loc[0, "datetime_source"], "EXIF:CreateDate")

    @patch("caidapp.capture_time_tasks._publish")
    def test_callback_keeps_concurrent_edits_and_replay_is_safe(self, publish):
        """Ignore an edited capture time and ensure a late callback cannot change the run twice."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=Path(root) / "media"):
            archive = UploadedArchiveFactory()
            original = Path(root) / "media_originals" / str(archive.pk)
            original.mkdir(parents=True)
            (original / "a.jpg").write_bytes(b"original")
            media = MediaFileFactory(parent=archive, original_file=f"{archive.pk}/a.jpg")
            with self.captureOnCommitCallbacks(execute=True):
                run = capture_time_tasks.start_capture_times(archive.pk)
            with self.captureOnCommitCallbacks(execute=True):
                capture_time_tasks.prepare_capture_times(run.pk)
            run.refresh_from_db()
            edited = timezone.now() - timedelta(days=1)
            media.captured_at = edited
            media.save(update_fields=["captured_at"])
            result = [{"id": media.pk, "datetime": "2020-03-04 09:00:00", "source": "OCR"}]
            for _ in range(2):
                capture_time_tasks.store_capture_times(result, archive.pk, run.pk, run.compute_task_id, [media.pk], 1)
            media.refresh_from_db()
            run.refresh_from_db()
            self.assertEqual(media.captured_at, edited)
            self.assertEqual(run.result["processed"], 1)
            self.assertEqual(run.result["updated"], 0)

    @patch("caidapp.capture_time_tasks.start_capture_times")
    def test_staff_can_request_ocr_from_upload_detail(self, start):
        """Expose OCR and metadata-only actions with the existing upload authorization."""
        member = CaidUserFactory(user__is_staff=True)
        archive = UploadedArchiveFactory(owner=member)
        self.client.force_login(member.user)
        url = reverse("caidapp:start_capture_times", args=[archive.pk])
        detail = reverse("caidapp:uploadedarchive_detail", args=[archive.pk])
        self.assertContains(self.client.get(detail), "Re-read capture times with OCR")
        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertRedirects(self.client.post(url, {"read_ocr": "1"}), detail, fetch_redirect_response=False)
        start.assert_called_once_with(archive.pk, requested_by=member, read_ocr=True)
        self.assertEqual(
            self.client.post(reverse("caidapp:start_capture_times", args=[UploadedArchiveFactory().pk])).status_code,
            404,
        )
