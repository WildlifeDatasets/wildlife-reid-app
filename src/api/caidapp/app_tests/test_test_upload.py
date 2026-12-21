from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from caidapp import tasks
from caidapp.app_tests.factories import CaidUserFactory, UploadedArchiveFactory
from caidapp.models import MediaFile, TaskRun, UploadedArchive
from caidapp.services.archive_retirement import delete_verified_archive
from caidapp.services.original_media_audit import audit_upload
from django.test import TestCase
from django.urls import reverse


class TestUploadTest(TestCase):
    def setUp(self):
        """Store verified originals and a source ZIP with a deliberately deleted member."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "media"
        self.root.mkdir()
        self.enterContext(self.settings(MEDIA_ROOT=self.root, FILE_UPLOAD_TEMP_DIR=directory.name))
        self.source_path = self.root / "source.zip"
        with ZipFile(self.source_path, "w") as archive:
            archive.writestr(ZipInfo("camera/a.jpg", (2020, 3, 5, 6, 8, 10)), b"original")
            archive.writestr("camera/notes.txt", b"notes")
            archive.writestr("broken.jpg", b"broken")
            archive.writestr("deleted.jpg", b"deleted")
        self.source = UploadedArchiveFactory(
            name="Camera check",
            archivefile="source.zip",
            taxon_status="TAID",
            import_finished=True,
            locality_at_upload="Forest",
            path_structure_regex=r"(?P<locality>[^/]+)/",
            import_mapping={
                "read_timestamp_ocr": True,
                "directory_mapping": {},
                "source_archive_deleted_paths": ["deleted.jpg"],
                "source_archive_nonregistered_paths": ["camera/notes.txt", "broken.jpg"],
            },
        )
        MediaFile.objects.create(parent=self.source, original_filename="camera/a.jpg")
        audit_upload(self.source.pk, restore=True)
        self.admin = CaidUserFactory()
        self.admin.user.is_staff = True
        self.admin.user.save(update_fields=["is_staff"])
        self.url = reverse("caidapp:create_test_upload", args=[self.source.pk])
        self.client.force_login(self.admin.user)

    def test_only_staff_can_use_test_import(self):
        """Deny both reading the form and submitting it to regular users."""
        self.client.force_login(self.source.owner.user)
        self.assertNotContains(self.client.get(reverse("caidapp:uploads")), self.url)
        self.assertEqual(self.client.get(self.url).status_code, 403)
        self.assertEqual(self.client.post(self.url, {"name": "Test"}).status_code, 403)

    @patch("caidapp.tasks.prepare_test_upload.apply_async")
    @patch("caidapp.tasks.run_species_prediction_async")
    def test_admin_creates_fresh_upload_with_originals(self, start_import, dispatch):
        """Reconstruct an import after the original source ZIP has been retired."""
        self.assertEqual(delete_verified_archive(self.source.pk)["deleted_archives"], 1)
        response = self.client.get(self.url)
        self.assertContains(response, "Forest")
        self.assertTrue(response.context["form"].initial["read_timestamp_ocr"])
        response = self.client.post(
            self.url, {"name": "Debug import", "locality_at_upload": "Other forest", "directory_mapping": "{}"}
        )
        self.assertEqual(response.status_code, 302)
        clone = UploadedArchive.objects.exclude(pk=self.source.pk).get()
        self.assertEqual(clone.owner, self.admin)
        self.assertEqual(clone.locality_at_upload, "Other forest")
        self.assertFalse(clone.import_mapping["read_timestamp_ocr"])
        self.assertNotIn("source_archive_deleted_paths", clone.import_mapping)
        self.assertFalse(clone.import_finished)
        dispatch.assert_called_once_with(args=[clone.pk, self.source.pk], task_id=clone.taxon_task_id)
        tasks.prepare_test_upload.apply(args=[clone.pk, self.source.pk], task_id=clone.taxon_task_id, throw=True)
        clone.refresh_from_db()
        self.assertTrue(clone.source_archive_available, clone.status_message)
        with ZipFile(clone.archivefile.path) as archive:
            self.assertEqual(set(archive.namelist()), {"camera/a.jpg", "camera/notes.txt", "broken.jpg"})
            self.assertEqual(archive.read("camera/a.jpg"), b"original")
            self.assertEqual(archive.getinfo("camera/a.jpg").date_time, (2020, 3, 5, 6, 8, 10))
        start_import.assert_called_once_with(
            clone, extract_identites=False, expected_preparation_task_id=clone.taxon_task_id
        )
        self.assertFalse(self.source_path.exists())
        self.assertEqual(self.source.mediafile_set.count(), 1)
        self.assertEqual(audit_upload(self.source.pk)["verified"], 1)

    def test_temporary_zip_retired_only_after_both_branches(self):
        """Wait for sequence processing and verify originals before deleting the ZIP."""
        self.source.import_mapping["test_import_source_id"] = 123
        self.source.save(update_fields=["import_mapping"])
        run = TaskRun.objects.create(
            kind="capture_times",
            request_key=f"capture_times:{self.source.pk}",
            trigger="automatic",
            status="running",
        )
        tasks.retire_test_upload_zip(self.source.pk)
        self.assertTrue(self.source_path.exists())
        run.status = "succeeded"
        run.save()
        tasks.retire_test_upload_zip(self.source.pk)
        self.assertFalse(self.source_path.exists())
        self.source.refresh_from_db()
        self.assertFalse(self.source.archivefile)
        self.assertEqual(audit_upload(self.source.pk)["auxiliary_verified"], 2)
