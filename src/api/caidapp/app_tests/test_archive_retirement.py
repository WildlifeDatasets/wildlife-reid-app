from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from caidapp.app_tests.factories import UploadedArchiveFactory
from caidapp.models import ArchiveCollection, MediaFile
from caidapp.services.archive_retirement import KEY, _prepare, delete_verified_archive
from caidapp.services.original_media_audit import audit_upload
from caidapp.services.original_media_auxiliary import review_legacy_member
from caidapp.services.original_media_jobs import process_original_media_job, start_original_media_job
from django.test import TestCase


class ArchiveRetirementTest(TestCase):
    def setUp(self):
        """Create a source ZIP including a previously deleted entry."""
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "media"
        self.root.mkdir()
        self.enterContext(self.settings(MEDIA_ROOT=self.root))
        self.source = self.root / "source.zip"
        with ZipFile(self.source, "w") as archive:
            archive.writestr("a.jpg", b"registered original")
            archive.writestr("deleted.jpg", b"deleted")
        self.upload = UploadedArchiveFactory(
            archivefile="source.zip", import_mapping={"source_archive_deleted_paths": ["deleted.jpg"]}
        )
        self.media = MediaFile.objects.create(parent=self.upload, original_filename="a.jpg")

    def test_removal_requires_migrated_verified_originals(self):
        """Keep the ZIP before migration or if bytes changed after verification."""
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 0)
        self.assertTrue(self.source.exists())
        audit_upload(self.upload.pk, restore=True)
        self.media.refresh_from_db()
        stored = self.root.parent / "media_originals" / self.media.original_file
        stored.write_bytes(b"corrupt")
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 0)
        self.assertTrue(self.source.exists())
        stored.write_bytes(b"registered original")
        report = delete_verified_archive(self.upload.pk, run_id=1)
        self.assertEqual(report["deleted_archives"], 1)
        self.assertEqual(report["unregistered_zip_entries"], 1)
        self.assertFalse(self.source.exists())
        self.assertEqual(stored.read_bytes(), b"registered original")
        self.upload.refresh_from_db()
        self.assertFalse(self.upload.archivefile)
        self.assertEqual(self.upload.import_mapping[KEY]["state"], "deleted")
        self.assertEqual(audit_upload(self.upload.pk)["verified"], 1)
        self.assertEqual(delete_verified_archive(self.upload.pk, run_id=1)["deleted_archives"], 1)
        self.assertEqual(delete_verified_archive(self.upload.pk, run_id=2)["skipped_archives"], 1)

    def test_shared_source_and_sample_data_are_protected(self):
        """Keep fixtures and ZIPs referenced by another upload."""
        audit_upload(self.upload.pk, restore=True)
        other = UploadedArchiveFactory(archivefile="source.zip")
        self.assertEqual(delete_verified_archive(self.upload.pk)["problems"], 1)
        other.archivefile = ""
        other.save(update_fields=["archivefile"])
        collection = ArchiveCollection.objects.create(name="sample_data")
        collection.archives.add(self.upload)
        self.assertEqual(delete_verified_archive(self.upload.pk)["skipped_archives"], 1)
        self.assertTrue(self.source.exists())

    def test_recover_after_unlink_before_reference_clear(self):
        """Simulate interruption, then verify the independent originals and finish cleanup."""
        audit_upload(self.upload.pk, restore=True)
        _, prepared = _prepare(self.upload.pk, 1)
        self.assertTrue(prepared)
        self.source.unlink()
        self.assertEqual(delete_verified_archive(self.upload.pk, 1)["deleted_archives"], 1)
        self.upload.refresh_from_db()
        self.assertFalse(self.upload.archivefile)

    @patch("caidapp.services.original_media_jobs.process_original_media_job.delay")
    def test_staff_job_records_deletion_and_released_space(self, dispatch):
        """Exercise the job that is queued by the administration form."""
        audit_upload(self.upload.pk, restore=True)
        size = self.source.stat().st_size
        staff = self.upload.owner
        staff.user.is_staff = True
        staff.user.save(update_fields=["is_staff"])
        with self.captureOnCommitCallbacks(execute=True):
            run = start_original_media_job(staff, "delete", self.upload.pk)
        dispatch.assert_called_once_with(run.pk)
        process_original_media_job(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "succeeded")
        self.assertEqual(run.result["deleted_archives"], 1)
        self.assertEqual(run.result["deleted_bytes"], size)
        self.assertFalse(self.source.exists())

    def test_added_original_requires_checksum_but_does_not_need_zip_entry(self):
        """A newly appended file is independently verified before ZIP retirement."""
        (self.root / "added.jpg").write_bytes(b"added original")
        added = MediaFile.objects.create(
            parent=self.upload,
            mediafile="added.jpg",
            original_filename="added/added.jpg",
            added_directory="added",
            metadata_json={"original_file_is_mediafile": True},
        )
        audit_upload(self.upload.pk, restore=True)
        added.refresh_from_db()
        self.assertIn("original_file_sha256", added.metadata_json)
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 1)
        self.assertEqual((self.root / "added.jpg").read_bytes(), b"added original")

    def test_auxiliary_and_failed_media_are_preserved_before_removal(self):
        """Retain auxiliary entries and corrupt image bytes while excluding recorded deletions."""
        with ZipFile(self.source, "a") as source:
            source.writestr("camera/notes.txt", b"camera notes")
            source.writestr("broken.jpg", b"damaged image")
        self.upload.import_mapping["source_archive_nonregistered_paths"] = ["camera/notes.txt", "broken.jpg"]
        self.upload.save(update_fields=["import_mapping"])
        report = audit_upload(self.upload.pk)
        self.assertEqual(report["auxiliary_restorable"], 2)
        self.assertEqual(report["deleted_entries"], 1)
        self.assertEqual(report["auxiliary_needed_bytes"], len(b"camera notes") + len(b"damaged image"))
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 0)
        audit_upload(self.upload.pk, restore=True)
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 1)
        self.upload.refresh_from_db()
        from zipfile import ZipFile as OriginalZip

        from caidapp.services.original_media import write_original_export

        output = self.root / "export.zip"
        write_original_export(self.upload.mediafile_set.all(), output, upload=self.upload)
        with OriginalZip(output) as restored:
            self.assertEqual(restored.read("camera/notes.txt"), b"camera notes")
            self.assertEqual(restored.read("broken.jpg"), b"damaged image")
            self.assertNotIn("deleted.jpg", restored.namelist())

    def test_legacy_unknown_requires_review_before_migration(self):
        """A missing record alone cannot prove intentional deletion or rejection."""
        with ZipFile(self.source, "a") as source:
            source.writestr("unknown.jpg", b"legacy bytes")
        report = audit_upload(self.upload.pk, restore=True)
        self.assertEqual(report["unknown_entries"], 1)
        self.assertTrue(self.source.exists())
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 0)
        review_legacy_member(self.upload.pk, "unknown.jpg", "retain")
        self.assertEqual(audit_upload(self.upload.pk, restore=True)["auxiliary_restored"], 1)
        self.assertEqual(delete_verified_archive(self.upload.pk)["deleted_archives"], 1)
