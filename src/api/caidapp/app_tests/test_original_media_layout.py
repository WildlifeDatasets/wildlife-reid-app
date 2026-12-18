from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from caidapp.app_tests.factories import UploadedArchiveFactory
from caidapp.models import MediaFile
from caidapp.services.original_media import canonical_original_name
from caidapp.services.original_media_auxiliary import KEY, legacy_auxiliary_path
from caidapp.services.original_media_layout import migrate_upload_layout
from django.core.exceptions import ValidationError
from django.test import TestCase


class OriginalMediaLayoutTest(TestCase):
    def setUp(self):
        """Create a private storage root in an isolated temporary directory."""
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.private = root / "media_originals"
        self.media_root = root / "media"
        self.enterContext(self.settings(MEDIA_ROOT=self.media_root))
        self.upload = UploadedArchiveFactory()

    def store(self, name, content):
        """Write a private fixture at its recorded relative path."""
        path = self.private / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def test_move_hashed_originals_and_auxiliary_entries_without_zip(self):
        """Preserve file bytes and structure, then release old private paths after commit."""
        content = b"original photo"
        old_name = f"{self.upload.pk}/abcdef.jpg"
        old = self.store(old_name, content)
        media = MediaFile.objects.create(
            parent=self.upload,
            original_filename="Camera A/IMG.JPG",
            original_file=old_name,
            metadata_json={"original_file_sha256": sha256(content).hexdigest()},
        )
        member = "Camera A/notes.txt"
        auxiliary_name = legacy_auxiliary_path(self.upload.pk, member)
        original_note = self.store(auxiliary_name, b"notes")
        self.upload.import_mapping = {
            KEY: {
                member: {
                    "file": auxiliary_name,
                    "sha256": sha256(b"notes").hexdigest(),
                    "size": 5,
                    "times": {},
                    "reason": "auxiliary",
                }
            }
        }
        self.upload.save(update_fields=["import_mapping"])
        with self.captureOnCommitCallbacks(execute=True):
            report = migrate_upload_layout(self.upload.pk)
            self.assertTrue(old.exists())
            self.assertTrue(original_note.exists())
        self.assertEqual(report["layout_migrated"], 2, report)
        media.refresh_from_db()
        self.upload.refresh_from_db()
        self.assertEqual(media.original_file, f"{self.upload.pk}/Camera A/IMG.JPG")
        self.assertEqual((self.private / media.original_file).read_bytes(), content)
        self.assertEqual((self.private / self.upload.import_mapping[KEY][member]["file"]).read_bytes(), b"notes")
        self.assertFalse(old.exists())
        self.assertFalse(original_note.exists())
        self.assertEqual(migrate_upload_layout(self.upload.pk)["layout_migrated"], 0)

    def test_conflict_never_overwrites_or_removes_legacy_original(self):
        """Keep both files and report a checksum conflict."""
        old_name = f"{self.upload.pk}/abcdef.jpg"
        old = self.store(old_name, b"original")
        destination = self.store(f"{self.upload.pk}/camera/a.jpg", b"different")
        media = MediaFile.objects.create(
            parent=self.upload,
            original_filename="camera/a.jpg",
            original_file=old_name,
            metadata_json={"original_file_sha256": sha256(b"original").hexdigest()},
        )
        report = migrate_upload_layout(self.upload.pk)
        self.assertEqual(report["problems"], 1)
        media.refresh_from_db()
        self.assertEqual(media.original_file, old_name)
        self.assertEqual(old.read_bytes(), b"original")
        self.assertEqual(destination.read_bytes(), b"different")

    def test_canonical_paths_reject_traversal(self):
        """The destination cannot escape the owning upload folder."""
        for path in ("../outside.jpg", "/absolute.jpg", r"C:\outside.jpg"):
            with self.assertRaises(ValidationError):
                canonical_original_name(self.upload.pk, path)
