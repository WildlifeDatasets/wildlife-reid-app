from datetime import timedelta
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from caidapp.app_tests.factories import LocalityFactory, UploadedArchiveFactory
from caidapp.models import MediaFile, Sequence
from caidapp.sequence_tasks import recalculate_sequences_task
from caidapp.services.media_append import append_image
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.db import transaction
from django.test import TestCase
from django.utils import timezone
from PIL import Image


class RecalculateSequencesTest(TestCase):
    def test_retimed_media_bridge_sequences_without_crossing_localities(self):
        """Merge groups after a time correction and keep separate locality groups."""
        upload = UploadedArchiveFactory()
        locality = LocalityFactory(owner=upload.owner)
        other_locality = LocalityFactory(owner=upload.owner)
        start = timezone.now()

        def add_media(offset, locality):
            return MediaFile.objects.create(
                parent=upload,
                locality=locality,
                captured_at=None if offset is None else start + timedelta(seconds=offset),
                metadata_json={"sequence_number": 999},
            )

        first = add_media(0, locality)
        last = add_media(180, locality)
        moved = add_media(360, locality)
        other = add_media(90, other_locality)
        undated = add_media(None, locality)
        upload.make_sequences()
        first.refresh_from_db()
        first_sequence_id = first.sequence_id
        self.assertEqual(Sequence.objects.filter(uploaded_archive=upload).count(), 5)

        MediaFile.objects.filter(pk=moved.pk).update(captured_at=start + timedelta(seconds=90))
        call_command("recalculate_sequences", upload.pk, stdout=StringIO())

        for media in (first, last, moved, other, undated):
            media.refresh_from_db()
        self.assertEqual(first.sequence_id, first_sequence_id)
        self.assertEqual(last.sequence_id, first_sequence_id)
        self.assertEqual(moved.sequence_id, first_sequence_id)
        self.assertEqual(len({first.sequence_id, other.sequence_id, undated.sequence_id}), 3)
        self.assertEqual(Sequence.objects.filter(uploaded_archive=upload).count(), 3)

    def test_batch_metadata_changes_dispatch_once_after_commit(self):
        """Dispatch a single job for both time and locality edits."""
        upload = UploadedArchiveFactory()
        locality = LocalityFactory(owner=upload.owner)
        start = timezone.now()
        first = MediaFile.objects.create(parent=upload, locality=locality, captured_at=start)
        second = MediaFile.objects.create(parent=upload, captured_at=start + timedelta(seconds=180))
        upload.make_sequences()

        with patch("caidapp.sequence_tasks.recalculate_sequences_task.delay") as dispatch:
            with self.captureOnCommitCallbacks(execute=True):
                with transaction.atomic():
                    second.locality = locality
                    second.save(update_fields=["locality"])
                    second.captured_at = start + timedelta(seconds=60)
                    second.save(update_fields=["captured_at"])
                    dispatch.assert_not_called()
            dispatch.assert_called_once_with(upload.pk, [], "default")
            recalculate_sequences_task(*dispatch.call_args.args)

        first.refresh_from_db()
        second.refresh_from_db()
        self.assertEqual(first.sequence_id, second.sequence_id)

    def test_delete_bridge_splits_sequence_and_delete_last_member_removes_only_its_sequence(self):
        """Rebuild groups around a deleted bridge and remove only newly empty groups."""
        upload = UploadedArchiveFactory(auto_recalculate_sequences=True)
        start = timezone.now()
        first, bridge, last, singleton = [
            MediaFile.objects.create(parent=upload, captured_at=start + timedelta(seconds=offset))
            for offset in (0, 90, 180, 600)
        ]
        upload.make_sequences()
        bridge.refresh_from_db()
        singleton.refresh_from_db()
        singleton_sequence_id = singleton.sequence_id
        obsolete = Sequence.objects.create(uploaded_archive=upload, local_id=500)

        with patch("caidapp.sequence_tasks.recalculate_sequences_task.delay") as dispatch:
            with self.captureOnCommitCallbacks(execute=True):
                MediaFile.objects.filter(pk__in=[bridge.pk, singleton.pk]).delete()
            dispatch.assert_called_once_with(upload.pk, sorted([bridge.sequence_id, singleton_sequence_id]), "default")
            recalculate_sequences_task(*dispatch.call_args.args)

        first.refresh_from_db()
        last.refresh_from_db()
        self.assertNotEqual(first.sequence_id, last.sequence_id)
        self.assertFalse(Sequence.objects.filter(pk=singleton_sequence_id).exists())
        self.assertTrue(Sequence.objects.filter(pk=obsolete.pk).exists())

    def test_appended_image_dispatches_sequence_recalculation(self):
        """Recompute membership even when inference is deferred."""
        with TemporaryDirectory() as root, self.settings(MEDIA_ROOT=Path(root) / "media"):
            upload = UploadedArchiveFactory(
                outputdir=str(Path(root) / "media" / "output"), auto_recalculate_sequences=True
            )
            start = timezone.now()
            first = MediaFile.objects.create(parent=upload, captured_at=start)
            upload.make_sequences()
            content = BytesIO()
            Image.new("RGB", (8, 8), "red").save(content, format="JPEG")
            with patch("caidapp.sequence_tasks.recalculate_sequences_task.delay") as dispatch:
                with self.captureOnCommitCallbacks(execute=True):
                    added = append_image(
                        upload.pk,
                        ContentFile(content.getvalue(), name="camera.jpg"),
                        captured_at=start + timedelta(seconds=60),
                        schedule_inference=False,
                    )
                dispatch.assert_called_once_with(upload.pk, [], "default")
                recalculate_sequences_task(*dispatch.call_args.args)
            first.refresh_from_db()
            added.refresh_from_db()
            self.assertEqual(first.sequence_id, added.sequence_id)

    def test_automatic_recalculation_skips_disabled_importing_and_rolled_back_edits(self):
        """Avoid jobs for uncommitted edits and unavailable uploads."""
        upload = UploadedArchiveFactory(auto_recalculate_sequences=True)
        media = MediaFile.objects.create(parent=upload, captured_at=timezone.now())
        upload.make_sequences()
        with patch("caidapp.sequence_tasks.recalculate_sequences_task.delay") as dispatch:
            with self.captureOnCommitCallbacks(execute=True):
                with transaction.atomic():
                    media.captured_at += timedelta(seconds=60)
                    media.save(update_fields=["captured_at"])
                    transaction.set_rollback(True)
                upload.auto_recalculate_sequences = False
                upload.save(update_fields=["auto_recalculate_sequences"])
                media.save(update_fields=["captured_at"])
                upload.auto_recalculate_sequences = True
                upload.taxon_status = "TAIP"
                upload.save(update_fields=["auto_recalculate_sequences", "taxon_status"])
                media.captured_at += timedelta(seconds=60)
                media.save(update_fields=["captured_at"])
            dispatch.assert_not_called()

        # A queued job may outlive the opt-in or the upload itself.
        self.assertEqual(recalculate_sequences_task(upload.pk), 0)
        upload.delete()
        self.assertEqual(recalculate_sequences_task(upload.pk), 0)
