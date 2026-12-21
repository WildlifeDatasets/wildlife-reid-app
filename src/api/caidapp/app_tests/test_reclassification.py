import json
from io import StringIO
from unittest.mock import patch

from caidapp.app_tests.factories import AnimalObservationFactory, UploadedArchiveFactory
from caidapp.models import AnimalObservation, MediaFile
from caidapp.reclassification_tasks import fail_reclassification, prepare_reclassification, store_reclassification
from caidapp.services.reclassification import start_reclassification
from caidapp.views import _create_sequence_from_mediafiles, _dissolve_mediafiles_into_singleton_sequences
from django.core.exceptions import ValidationError
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase


class ReclassificationTest(TestCase):
    def setUp(self):
        """Create two observations sharing a source image."""
        self.upload = UploadedArchiveFactory()
        self.media = MediaFile.objects.create(parent=self.upload, image_file="one.jpg", media_type="image")
        self.first = self.add_box(self.media)
        self.second = self.add_box(self.media)

    @staticmethod
    def add_box(media):
        """Create a verified observation with a normalized crop."""
        return AnimalObservationFactory(
            mediafile=media, bbox_x_center=0.5, bbox_y_center=0.5, bbox_width=0.5, bbox_height=0.25
        )

    def run_command(self, **kwargs):
        """Capture operator-facing progress output."""
        output = StringIO()
        call_command("reclassify_observations", self.upload.pk, stdout=output, **kwargs)
        return output.getvalue()

    @patch("caidapp.services.reclassification.celery_app.send_task")
    def test_preview_and_scope(self, send):
        """Only valid, real image observations are eligible, and preview sends no job."""
        self.add_box(MediaFile.objects.create(parent=self.upload, image_file="frame.jpg", media_type="video"))
        MediaFile.objects.create(parent=self.upload, image_file="empty.jpg", media_type="image")
        AnimalObservationFactory(mediafile=self.media)
        self.assertIn("observations: 2", self.run_command())
        foreign = MediaFile.objects.create(parent=UploadedArchiveFactory())
        with self.assertRaises(CommandError):
            self.run_command(media_id=[foreign.pk], apply=True)
        send.assert_not_called()

    @patch("caidapp.services.reclassification.celery_app.send_task")
    def test_apply_preserves_review_and_skips_changed_box(self, send):
        """Use observation IDs even for reordered results, with no writes to reviewed annotations."""

        def result(timeout):
            AnimalObservation.objects.filter(pk=self.second.pk).update(bbox_width=0.1)
            return [
                {
                    "observation_id": obs.pk,
                    "classification": {
                        "predicted_category_raw": name,
                        "predicted_prob_raw": 0.9,
                    },
                }
                for obs, name in [(self.second, "Fox"), (self.first, "Wolf")]
            ]

        send.return_value.get.side_effect = result
        assigned = self.first.taxon_id
        self.assertIn("saved 1, skipped 1", self.run_command(media_id=[self.media.pk], apply=True))
        files = send.call_args.kwargs["kwargs"]["files"]
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]["observations"][0]["bbox"], [0.25, 0.375, 0.75, 0.625])
        self.first.refresh_from_db()
        self.second.refresh_from_db()
        self.assertTrue(self.first.taxon_verified)
        self.assertEqual(self.first.taxon_id, assigned)
        self.assertEqual(self.first.predicted_taxon.name, "Wolf")
        self.assertEqual(self.first.predicted_taxon_confidence, 0.9)
        self.assertIsNone(self.second.predicted_taxon_id)

    @patch("caidapp.services.reclassification.celery_app.send_task")
    def test_incomplete_response_does_not_apply(self, send):
        """Reject a partial batch before saving any prediction."""
        send.return_value.get.return_value = []
        with self.assertRaisesMessage(CommandError, "unexpected observation IDs"):
            self.run_command(apply=True)
        self.assertFalse(self.media.observations.filter(predicted_taxon__isnull=False).exists())

    @patch("caidapp.reclassification_tasks.BATCH_SIZE", 1)
    @patch("caidapp.reclassification_tasks._publish")
    def test_async_batches_and_duplicate_callbacks(self, publish):
        """A serialized callback advances once and does not change manual labels."""
        self.add_box(MediaFile.objects.create(parent=self.upload, image_file="other.jpg", media_type="image"))
        with self.captureOnCommitCallbacks(execute=True):
            run = start_reclassification(self.upload.pk, [self.media.pk], requested_by=self.upload.owner)
            publish.assert_not_called()
        self.assertEqual(self.upload.reclassification_status["state"], "queued")
        with self.assertRaises(ValidationError):
            start_reclassification(self.upload.pk, requested_by=self.upload.owner)
        with self.captureOnCommitCallbacks(execute=True):
            prepare_reclassification(run.pk)
        for offset, observation in enumerate((self.first, self.second)):
            self.assertEqual(self.upload.reclassification_status["processed"], offset)
            self.assertEqual(publish.call_args.args[0].task, "reclassify_observations")
            args = json.loads(json.dumps(publish.call_args.kwargs["link"].args))
            results = [
                {
                    "observation_id": observation.pk,
                    "classification": {"predicted_category_raw": "Wolf", "predicted_prob_raw": 0.81},
                }
            ]
            with self.captureOnCommitCallbacks(execute=True):
                store_reclassification(results, *args)
                store_reclassification(results, *args)
                fail_reclassification(run.pk, args[2])
            self.assertEqual(publish.call_count, 3)
            assigned = observation.taxon_id
            observation.refresh_from_db()
            self.assertEqual(observation.taxon_id, assigned)
            self.assertEqual(observation.predicted_taxon.name, "Wolf")
        self.assertEqual(
            self.upload.reclassification_status,
            {"state": "done", "total": 2, "processed": 2, "updated": 2, "error": ""},
        )

    @patch("caidapp.reclassification_tasks._publish")
    def test_failure_can_be_retried_and_empty_selection_never_expands(self, publish):
        """Reject an empty scope and let the next request replace a failed job."""
        with self.assertRaises(ValidationError):
            start_reclassification(self.upload.pk, [], requested_by=self.upload.owner)
        run = start_reclassification(self.upload.pk, requested_by=self.upload.owner)
        fail_reclassification(run.pk, "")
        self.assertEqual(self.upload.reclassification_status["state"], "failed")
        new_run = start_reclassification(self.upload.pk, requested_by=self.upload.owner)
        self.assertNotEqual(run.pk, new_run.pk)
        self.assertEqual(self.upload.reclassification_status["state"], "queued")


class ManualSequenceTest(TestCase):
    def test_manual_grouping_disables_automatic_updates(self):
        """Explicit sequencing decisions survive subsequent automatic updates."""
        upload = UploadedArchiveFactory()
        ids = [MediaFile.objects.create(parent=upload).pk for _ in range(2)]
        call_command("recalculate_sequences", upload.pk, enable_auto=True, stdout=StringIO())
        upload.refresh_from_db()
        self.assertTrue(upload.auto_recalculate_sequences)
        self.assertEqual(_create_sequence_from_mediafiles(upload.owner, ids)["status"], "created")
        upload.refresh_from_db()
        self.assertFalse(upload.auto_recalculate_sequences)
        type(upload).objects.filter(pk=upload.pk).update(auto_recalculate_sequences=True)
        self.assertEqual(_dissolve_mediafiles_into_singleton_sequences(upload.owner, ids), 2)
        upload.refresh_from_db()
        self.assertFalse(upload.auto_recalculate_sequences)
