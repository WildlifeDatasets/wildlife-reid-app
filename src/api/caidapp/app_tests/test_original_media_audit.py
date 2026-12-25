from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from caidapp.app_tests.factories import UploadedArchiveFactory
from caidapp.models import MediaFile
from caidapp.services.original_media_audit import audit_upload
from caidapp.services.original_media_jobs import process_original_media_job, start_original_media_job
from django.core.exceptions import ValidationError
from django.test import TestCase


class OriginalMediaAuditTest(TestCase):
    def test_audit_and_restore_only_current_media_and_preserve_corrupt_original(self):
        """Check storage, report ambiguity, restore only known files and leave the ZIP intact."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            media_root = root / "media"
            media_root.mkdir()
            source = media_root / "archive.zip"
            original = b"original content"
            with ZipFile(source, "w") as archive:
                archive.writestr(ZipInfo("a.jpg", date_time=(2020, 3, 4, 9, 0, 0)), original)
                archive.writestr("deleted.jpg", b"deleted")
            with self.settings(MEDIA_ROOT=media_root):
                upload = UploadedArchiveFactory(
                    archivefile="archive.zip", import_mapping={"source_archive_deleted_paths": ["deleted.jpg"]}
                )
                media = MediaFile.objects.create(parent=upload, original_filename="a.jpg")
                MediaFile.objects.create(parent=upload, original_filename="missing.jpg")
                audit = audit_upload(upload.pk)
                self.assertEqual(audit["restorable"], 1)
                self.assertEqual(audit["additional_bytes"], len(original))
                self.assertEqual(audit["problems"], 1)
                self.assertEqual(audit["unregistered_zip_entries"], 1)
                self.assertFalse((root / "media_originals").exists())
                media.refresh_from_db()
                self.assertFalse(media.original_file)
                self.assertEqual(audit_upload(upload.pk, restore=True)["restored"], 1)
                media.refresh_from_db()
                stored = root / "media_originals" / media.original_file
                self.assertEqual(stored.read_bytes(), original)
                self.assertEqual(media.metadata_json["original_file_sha256"], sha256(original).hexdigest())
                self.assertEqual(audit_upload(upload.pk)["verified"], 1)
                self.assertEqual(audit_upload(upload.pk, restore=True)["restored"], 0)
                stored.write_bytes(b"corrupted")
                report = audit_upload(upload.pk, restore=True)
                self.assertEqual(report["problems"], 2)
                self.assertEqual(stored.read_bytes(), b"corrupted")
                self.assertEqual(len(list(stored.parent.iterdir())), 1)
                self.assertTrue(source.is_file())

    @patch("caidapp.services.original_media_jobs.process_original_media_job.delay")
    def test_job_progress_authorization_and_exclusivity(self, dispatch):
        """Persist the run and scope and permit a new job after completion."""
        upload = UploadedArchiveFactory()
        with self.assertRaises(ValidationError):
            start_original_media_job(upload.owner, "audit")
        upload.owner.user.is_staff = True
        upload.owner.user.save(update_fields=["is_staff"])
        with self.captureOnCommitCallbacks(execute=True):
            run = start_original_media_job(upload.owner, "audit", upload.pk)
            dispatch.assert_not_called()
        dispatch.assert_called_once_with(run.pk)
        with self.assertRaises(ValidationError):
            start_original_media_job(upload.owner, "restore", upload.pk)
        process_original_media_job(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "succeeded")
        self.assertEqual(run.result["processed"], 1)
        self.assertEqual(run.result["reports"][0]["upload_id"], upload.pk)
        self.assertIsNone(run.request_key)
        process_original_media_job(run.pk)
        next_run = start_original_media_job(upload.owner, "restore", upload.pk)
        self.assertNotEqual(run.pk, next_run.pk)
