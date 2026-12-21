from unittest.mock import patch

from caidapp.app_tests.factories import UploadedArchiveFactory
from caidapp.models import DuplicateProposal, DuplicateScan, MediaFile, UploadedArchive
from caidapp.services.media_deletion import DELETED_PATHS_KEY, delete_user_mediafiles, historical_deleted_paths
from django.db import transaction
from django.test import TestCase
from django.urls import reverse


class SourceArchiveMediaDeletionTest(TestCase):
    def test_explicit_bulk_deletion_records_normalized_paths_and_keeps_other_mapping(self):
        """Keep normalized deletion records across stale upload saves."""
        upload = UploadedArchiveFactory(import_mapping={"other_setting": 42}, auto_recalculate_sequences=False)
        first = MediaFile.objects.create(parent=upload, original_filename="camera/a.jpg")
        second = MediaFile.objects.create(
            parent=upload, original_filename="b.jpg", metadata_json={"original_path": "camera\\b.jpg"}
        )
        appended = MediaFile.objects.create(parent=upload, original_filename="added/extra.jpg", added_directory="added")
        invalid = MediaFile.objects.create(parent=upload, original_filename="../outside.jpg")
        stale = UploadedArchive.objects.get(pk=upload.pk)

        self.assertEqual(delete_user_mediafiles(MediaFile.objects.filter(pk__in=[first.pk, second.pk])), 2)
        self.assertEqual(delete_user_mediafiles(MediaFile.objects.filter(pk__in=[appended.pk, invalid.pk])), 2)
        upload.refresh_from_db()
        self.assertEqual(upload.import_mapping[DELETED_PATHS_KEY], ["camera/a.jpg", "camera/b.jpg"])
        self.assertEqual(upload.import_mapping["other_setting"], 42)

        stale.name = "Updated upload name"
        stale.save()
        upload.refresh_from_db()
        self.assertEqual(upload.import_mapping[DELETED_PATHS_KEY], ["camera/a.jpg", "camera/b.jpg"])

    def test_single_file_view_records_deletion(self):
        """Persist intentional deletion confirmed through the detail view's review page."""
        upload = UploadedArchiveFactory(auto_recalculate_sequences=False)
        media = MediaFile.objects.create(parent=upload, original_filename="camera/a.jpg")
        self.client.force_login(upload.owner.user)
        url = reverse("caidapp:delete_mediafile", args=[media.pk])

        review = self.client.get(url).context["delete_review"]
        response = self.client.post(url, {"delete_review": review})

        self.assertEqual(response.status_code, 302)
        self.assertFalse(MediaFile.objects.filter(pk=media.pk).exists())
        upload.refresh_from_db()
        self.assertEqual(upload.import_mapping[DELETED_PATHS_KEY], ["camera/a.jpg"])

    def test_stale_full_save_does_not_restore_retired_source_reference(self):
        """Protect a retired source pointer from a stale upload instance."""
        upload = UploadedArchiveFactory(archivefile="source.zip")
        stale = UploadedArchive.objects.get(pk=upload.pk)
        upload.archivefile = ""
        upload.import_mapping = {"source_archive_retirement": {"state": "deleted"}}
        upload.save(update_fields=["archivefile", "import_mapping"])

        stale.name = "Updated upload name"
        stale.save()
        upload.refresh_from_db()
        self.assertFalse(upload.archivefile)
        self.assertEqual(upload.import_mapping["source_archive_retirement"]["state"], "deleted")

        upload.archivefile = "replacement.zip"
        upload.save(update_fields=["archivefile"])
        upload.refresh_from_db()
        self.assertEqual(upload.archivefile.name, "replacement.zip")

    def test_rollback_and_internal_cleanup_do_not_record_deletions(self):
        """Record only committed user deletions, excluding internal cleanup."""
        upload = UploadedArchiveFactory(auto_recalculate_sequences=False)
        media = MediaFile.objects.create(parent=upload, original_filename="camera/a.jpg")
        with transaction.atomic():
            delete_user_mediafiles(MediaFile.objects.filter(pk=media.pk))
            transaction.set_rollback(True)
        upload.refresh_from_db()
        self.assertNotIn(DELETED_PATHS_KEY, upload.import_mapping)
        self.assertTrue(MediaFile.objects.filter(pk=media.pk).exists())

        upload.mediafile_set.all().delete()
        upload.refresh_from_db()
        self.assertNotIn(DELETED_PATHS_KEY, upload.import_mapping)

    def test_historical_duplicate_removals_use_explicit_audit(self):
        """Recover only explicit duplicate removals scoped to the upload."""
        upload = UploadedArchiveFactory()
        other = UploadedArchiveFactory()
        rows = [
            {"id": 1, "parent_id": upload.pk, "original_filename": "camera\\a.jpg"},
            {"id": 2, "parent_id": upload.pk, "original_filename": "camera/kept.jpg"},
            {"id": 3, "parent_id": other.pk, "original_filename": "camera/other.jpg"},
            {"id": 4, "parent_id": upload.pk, "original_filename": "../unsafe.jpg"},
            {"id": 5, "parent_id": upload.pk, "original_filename": "added/a.jpg", "added_directory": "added"},
        ]
        DuplicateProposal.objects.create(
            scan=DuplicateScan.objects.create(),
            kind="exact",
            decision={
                "merges": [{"operation": "retain-whole-media-v2", "removed": [1, 3, 4, 5], "before": {"media": rows}}]
            },
        )
        self.assertEqual(historical_deleted_paths(upload.pk), {"camera/a.jpg"})
        self.assertEqual(historical_deleted_paths(other.pk), {"camera/other.jpg"})

    def test_auxiliary_cleanup_uses_persisted_mapping_after_upload_delete_commit(self):
        """Release retained auxiliary files only after successful upload deletion."""
        upload = UploadedArchiveFactory()
        stale = UploadedArchive.objects.get(pk=upload.pk)
        mapping = {"camera/note.txt": {"file": f"{upload.pk}/auxiliary/note.txt"}}
        upload.import_mapping = {"source_archive_auxiliary_files": mapping}
        upload.save(update_fields=["import_mapping"])
        upload_id = upload.pk

        with patch("caidapp.services.original_media_auxiliary.delete_auxiliary_files") as cleanup:
            with self.captureOnCommitCallbacks(execute=True):
                stale.delete()
                cleanup.assert_not_called()
            cleanup.assert_called_once_with(upload_id, mapping)
