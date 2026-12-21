from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from caidapp import tasks
from django.core.exceptions import ValidationError
from django.test import TestCase
from django.urls import reverse

from .factories import AnimalObservationFactory, MediaFileFactory, UploadedArchiveFactory


class TaxonRetryTest(TestCase):
    def setUp(self):
        """Create an upload with a reviewed media file, a pending one and a confirmed absence."""
        self.archive = UploadedArchiveFactory(outputdir="retry")
        staff = self.archive.owner.user
        staff.is_staff = True
        staff.save()
        self.client.force_login(staff)
        self.url = reverse("caidapp:run_taxon_classification_force_init", args=[self.archive.pk])
        self.reviewed = MediaFileFactory(parent=self.archive)
        for _ in range(2):
            AnimalObservationFactory(mediafile=self.reviewed)
        self.original = self.snapshot()
        self.pending = MediaFileFactory(parent=self.archive)
        self.placeholder = self.pending.observations.get()
        self.absence = MediaFileFactory(parent=self.archive).observations.get()
        self.absence.taxon_verified = True
        self.absence.save()

    def snapshot(self):
        """Return the stored values of the reviewed media file's observations."""
        return list(self.reviewed.observations.order_by("pk").values())

    def assert_preserved(self):
        """Assert the upload stays imported and the reviewed observations and confirmed absence are unchanged."""
        self.archive.refresh_from_db()
        self.assertTrue(self.archive.import_finished)
        self.assertEqual(self.original, self.snapshot())
        self.absence.refresh_from_db()
        self.assertTrue(self.absence.is_no_detection_placeholder and self.absence.taxon_verified)

    def start(self, error=None):
        """Confirm the retry review and return the publish arguments for the single pending media file."""
        with patch("caidapp.tasks.signature") as signature:
            submit = signature.return_value.apply_async
            submit.side_effect = error
            page = self.client.get(self.url)
            self.assertContains(page, "1 eligible")
            signature.assert_not_called()
            with self.captureOnCommitCallbacks(execute=True):
                response = self.client.post(self.url, {"review": page.context["review"]})
            self.assertEqual(response.status_code, 302)
            self.assertEqual([f["media_id"] for f in signature.call_args.kwargs["kwargs"]["files"]], [self.pending.pk])
            self.assert_preserved()
            return submit.call_args.kwargs

    def result(self):
        """Return a worker result with two detections for the pending media file."""
        return dict(
            media_id=self.pending.pk,
            predicted_category="Lynx",
            predicted_category_raw="Lynx",
            predicted_prob_raw=0.85,
            predicted_prob=0.85,
            detection_results=[
                dict(bbox=[x, 1, x + 2, 5], size=[8, 8], orientation="unknown", orientation_score=0) for x in (1, 4)
            ],
        )

    def test_broker_failure(self):
        """Mark the upload failed and keep the no-detection placeholder when the broker rejects the job."""
        self.start(RuntimeError("queue unavailable"))
        self.assertEqual(self.archive.taxon_status, "F")
        self.assertEqual(self.pending.observations.get().uuid, self.placeholder.uuid)

    def test_worker_failure(self):
        """Mark the upload failed and keep reviewed observations when the worker reports an error."""
        self.start()["link_error"].apply(throw=True)
        self.assert_preserved()
        self.assertEqual(self.archive.taxon_status, "F")

    def test_cancel_invalidates_callback(self):
        """Ignore a late worker result after the retry was cancelled."""
        job = self.start()
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=root):
            self.assertTrue(tasks.reset_taxon_processing(self.archive.pk, job["task_id"]))
        tasks.apply_taxon_retry([self.result()], *job["link"].args)
        self.assert_preserved()
        self.assertTrue(self.pending.observations.get().is_no_detection_placeholder)

    def test_complete_result_reuses_placeholder(self):
        """Reuse the no-detection placeholder for the first detection and add an observation for the second."""
        job = self.start()
        tasks.apply_taxon_retry([self.result()], *job["link"].args)
        self.assert_preserved()
        self.assertEqual(self.pending.observations.count(), 2)
        self.assertTrue(
            self.pending.observations.filter(uuid=self.placeholder.uuid, is_no_detection_placeholder=False).exists()
        )

    def test_missing_result_rejected(self):
        """Reject a worker response that lacks the result for the pending media file."""
        job = self.start()
        with self.assertRaises(ValidationError):
            tasks.apply_taxon_retry([], *job["link"].args)
        self.assert_preserved()
        self.assertTrue(self.pending.observations.get().is_no_detection_placeholder)

    def test_review_while_running_blocks_application(self):
        """Refuse to apply results to an observation that was verified while the retry was running."""
        job = self.start()
        self.pending.observations.update(taxon_verified=True)
        with self.assertRaises(ValidationError):
            tasks.apply_taxon_retry([self.result()], *job["link"].args)
        self.assert_preserved()
        self.assertTrue(self.pending.observations.get().taxon_verified)

    def test_changed_selection_requires_new_review(self):
        """Refuse to queue a retry when the eligible media files changed after the review."""
        review = self.client.get(self.url).context["review"]
        MediaFileFactory(parent=self.archive)
        with patch("caidapp.tasks.queue_taxon_retry") as queue:
            self.client.post(self.url, {"review": review})
            queue.assert_not_called()
        self.assert_preserved()

    def test_direct_force_reinitialization_cannot_delete_records(self):
        """Reject a direct forced reinitialization and keep the reviewed records."""
        with self.assertRaises(ValidationError):
            tasks.run_species_prediction_async(self.archive, force_init=True)
        self.assert_preserved()

    def test_normal_processing_also_requires_review(self):
        """Refuse to start normal processing for an imported upload without a review token."""
        url = reverse("caidapp:run_processing", args=[self.archive.pk])
        with patch("caidapp.views.run_species_prediction_async") as start:
            with self.captureOnCommitCallbacks(execute=True):
                self.assertContains(self.client.get(url), "1 eligible")
                self.client.post(url)
            start.assert_not_called()
        self.assert_preserved()

    def test_empty_archive_requires_confirmation_before_initial_import(self):
        """Start the initial import of an empty upload only after the confirmation is posted."""
        archive = UploadedArchiveFactory(owner=self.archive.owner, import_finished=False)
        url = reverse("caidapp:run_processing", args=[archive.pk])
        with patch("caidapp.views.run_species_prediction_async") as start:
            page = self.client.get(url)
            self.assertContains(page, "Restart import from ZIP")
            start.assert_not_called()
            with self.captureOnCommitCallbacks(execute=True):
                self.client.post(url, {"review": page.context["review"]})
            start.assert_called_once_with(archive, extract_identites=archive.contains_identities, require_empty=True)

    def test_registered_failed_import_can_restart_both_branches(self):
        """Recover from the registration checkpoint with unchanged media IDs."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=root):
            archive = UploadedArchiveFactory(
                owner=self.archive.owner,
                import_finished=False,
                taxon_status="F",
                outputdir="registered",
                import_mapping={"read_timestamp_ocr": True},
            )
            path = Path(root) / "registered" / "images" / "one.webp"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"prepared")
            media = MediaFileFactory(
                parent=archive,
                mediafile="registered/images/one.webp",
                image_file="registered/images/one.webp",
                original_filename="one.jpg",
            )
            manifest = path.parent.parent / "prepared-original.csv"
            pd.DataFrame(
                [
                    {
                        "media_id": media.pk,
                        "original_path": "one.jpg",
                        "image_path": "one.webp",
                        "absolute_media_path": str(path),
                    }
                ]
            ).to_csv(manifest)
            url = reverse("caidapp:run_processing", args=[archive.pk])
            page = self.client.get(url)
            self.assertContains(page, "Restart processing")
            with patch("caidapp.tasks.signature") as signature, patch(
                "caidapp.capture_time_tasks.start_capture_times"
            ) as capture, self.captureOnCommitCallbacks(execute=True):
                self.client.post(url, {"review": page.context["review"], "action": "times"})
            capture.assert_called_once_with(
                archive.pk,
                requested_by=self.archive.owner,
                initial=True,
                read_ocr=False,
                media_ids=[media.pk],
            )
            signature.assert_not_called()
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_status, "F")
            with patch("caidapp.tasks.signature") as signature, patch(
                "caidapp.capture_time_tasks.start_capture_times"
            ) as capture, self.captureOnCommitCallbacks(execute=True):
                self.client.post(url, {"review": page.context["review"], "action": "all"})
            capture.assert_called_once_with(
                archive.pk,
                requested_by=self.archive.owner,
                initial=True,
                read_ocr=True,
                media_ids=[media.pk],
            )
            self.assertEqual(signature.call_args.kwargs["kwargs"]["archive"]["manifest_path"], str(manifest))
            archive.refresh_from_db()
            self.assertEqual(archive.taxon_status, "TAIP")
            self.assertFalse(archive.import_finished)
            self.assertEqual(list(archive.mediafile_set.values_list("pk", flat=True)), [media.pk])

    def test_bad_second_result_rolls_back_first_file(self):
        """Leave both media files on their no-detection placeholders when the second result is malformed."""
        other = MediaFileFactory(parent=self.archive)
        with patch("caidapp.tasks.signature") as signature, self.captureOnCommitCallbacks(execute=True):
            token = self.client.get(self.url).context["review"]
            self.client.post(self.url, {"review": token})
        job = signature.return_value.apply_async.call_args.kwargs
        invalid = dict(self.result(), media_id=other.pk)
        del invalid["predicted_category_raw"]
        with self.assertRaises(KeyError):
            tasks.apply_taxon_retry([self.result(), invalid], *job["link"].args)
        self.assert_preserved()
        self.assertTrue(self.pending.observations.get().is_no_detection_placeholder)
        self.assertTrue(other.observations.get().is_no_detection_placeholder)

    def test_force_rejection_preserves_pending_uuid_and_archive_state(self):
        """Reject a direct reset before changing task state or publishing work."""
        before = type(self.archive).objects.values().get(pk=self.archive.pk)
        with patch("caidapp.tasks.signature") as submit, self.assertRaises(ValidationError):
            tasks.run_species_prediction_async(self.archive, force_init=True)
        submit.assert_not_called()
        self.assertEqual(self.pending.observations.get().uuid, self.placeholder.uuid)
        self.assertEqual(type(self.archive).objects.values().get(pk=self.archive.pk), before)
        self.assert_preserved()
