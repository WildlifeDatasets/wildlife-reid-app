"""Cross-tab review conflicts and detection status in exported spreadsheets."""

from caidapp import views
from caidapp.views_mediafile import _confirm_no_detection_in_full_editor
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .factories import AnimalObservationFactory, CaidUserFactory, MediaFileFactory, TaxonFactory, UploadedArchiveFactory


class SpreadsheetRevisionTest(TestCase):
    def setUp(self):
        """Log in a workgroup admin owning an upload with one media file."""
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member)
        self.media = MediaFileFactory(parent=self.archive)

    def export(self, suffix="csv"):
        """Download the observation export in the given format and parse it as a spreadsheet."""
        response = self.client.get(reverse(f"caidapp:download_{suffix}_for_observations"))
        self.assertEqual(response.status_code, 200)
        return views._read_uploaded_spreadsheet(SimpleUploadedFile(f"test.{suffix}", response.content))

    def apply(self, frame):
        """Import the spreadsheet frame as the logged-in member."""
        return views._import_observation_dataframe(frame, self.member)

    def test_absence_export_and_roundtrip(self):
        """Export confirmed and pending no-detection placeholders and reimport them without changes."""
        pending = MediaFileFactory(parent=self.archive)
        _confirm_no_detection_in_full_editor(self.media, self.member)
        for suffix in ("csv", "xlsx"):
            with self.subTest(suffix=suffix):
                before = self.media.observations.values().get()
                frame = self.export(suffix)
                self.assertEqual(set(frame.detection_status), {"confirmed_absence", "pending"})
                self.assertTrue(frame.observation_id.fillna("").eq("").all())
                self.assertTrue(frame.record_revision.str.startswith("v1-").all())
                self.apply(frame)
                self.assertEqual(before, self.media.observations.values().get())
                self.assertFalse(pending.observations.get().taxon_verified)

    def test_stale_review_blocks_whole_batch(self):
        """Reject the whole import when one observation's review changed after the export."""
        other = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory(mediafile=self.media)
        row = AnimalObservationFactory(mediafile=other)
        frame = self.export()
        frame["mediafile_note"] = "New note"
        lynx = TaxonFactory(name="Lynx")
        other.observations.update(taxon=lynx, taxon_verified=False)
        with self.assertRaisesMessage(ValueError, "changed since export"):
            self.apply(frame)
        self.media.refresh_from_db()
        self.assertNotEqual(self.media.note, "New note")
        row.refresh_from_db()
        self.assertEqual(row.taxon, lynx)
        self.assertFalse(row.taxon_verified)

    def test_changed_media_note_blocks_import(self):
        """Reject an import when the media file note changed after the export."""
        AnimalObservationFactory(mediafile=self.media)
        frame = self.export("xlsx")
        self.media.note = "Reviewed elsewhere"
        self.media.save(update_fields=["note"])
        with self.assertRaisesMessage(ValueError, "changed since export"):
            self.apply(frame)

    def test_changed_absence_blocks_import(self):
        """Reject an import when a no-detection placeholder was confirmed after the export."""
        frame = self.export()
        _confirm_no_detection_in_full_editor(self.media, self.member)
        with self.assertRaisesMessage(ValueError, "changed since export"):
            self.apply(frame)

    def test_siblings_validate_before_shared_note_changes(self):
        """Apply a shared media file note once both sibling observations pass revision checks."""
        AnimalObservationFactory.create_batch(2, mediafile=self.media)
        frame = self.export()
        self.assertEqual(frame.record_revision.nunique(), 2)
        frame["mediafile_note"] = "Shared note"
        self.assertEqual(self.apply(frame), (0, 2))
        self.media.refresh_from_db()
        self.assertEqual(self.media.note, "Shared note")

    def test_read_only_status(self):
        """Reject an import that edits the read-only detection status column."""
        frame = self.export()
        frame["detection_status"] = "confirmed_absence"
        with self.assertRaisesMessage(ValueError, "read-only"):
            self.apply(frame)

    def test_export_cannot_drop_or_swap_revisions(self):
        """Reject imports whose record revisions were dropped, swapped or emptied."""
        AnimalObservationFactory.create_batch(2, mediafile=self.media)
        frame = self.export()
        with self.assertRaisesMessage(ValueError, "no record_revision"):
            self.apply(frame.drop(columns=["record_revision", "detection_status"]))
        frame["record_revision"] = list(reversed(frame.record_revision.tolist()))
        with self.assertRaisesMessage(ValueError, "changed since export"):
            self.apply(frame)
        frame["record_revision"] = ""
        with self.assertRaisesMessage(ValueError, "missing record_revision"):
            self.apply(frame)
