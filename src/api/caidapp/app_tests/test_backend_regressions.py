from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from caidapp import tasks, views
from caidapp.models import ObservationImport
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .factories import (
    AnimalObservationFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)


class BackendRegressionTest(TestCase):
    def setUp(self):
        """Create a taxon-verified upload with one media file and log in its owner."""
        self.archive = UploadedArchiveFactory(taxon_status="TV")
        self.member = self.archive.owner
        self.client.force_login(self.member.user)
        self.media = MediaFileFactory(parent=self.archive)

    def test_zero_area_bbox_rejects_entire_import(self):
        """Reject the whole observation import when any row has a zero-width or zero-height bbox."""
        row = AnimalObservationFactory(mediafile=self.media, bbox_width=0.25, bbox_height=0.25)
        valid = dict(mediafile_id=self.media.pk, observation_id=row.pk, bbox_cx=0.5, bbox_cy=0.5, bbox_w=1, bbox_h=1)
        for dimension in ("bbox_w", "bbox_h"):
            with self.subTest(dimension=dimension):
                invalid = dict(valid, observation_id="", **{dimension: 0})
                with self.assertRaisesRegex(ValueError, "Row 3: bbox width and height must be positive"):
                    views._import_observation_dataframe(pd.DataFrame([valid, invalid]), self.member)
                row.refresh_from_db()
                self.assertEqual((row.bbox_width, row.bbox_height), (0.25, 0.25))
                self.assertEqual(self.media.observations.count(), 1)

    def test_bbox_full_extent_and_explicit_clear(self):
        """Accept a bbox covering the full media file and clear the bbox on an explicit clear marker."""
        row = AnimalObservationFactory(mediafile=self.media)
        fields = ("bbox_cx", "bbox_cy", "bbox_w", "bbox_h")
        for values in ((0.5, 0.5, 1, 1), (views.OBSERVATION_IMPORT_CLEAR,) * 4):
            record = dict(mediafile_id=self.media.pk, observation_id=row.pk, **dict(zip(fields, values)))
            views._import_observation_dataframe(pd.DataFrame([record]), self.member)
            row.refresh_from_db()
            expected = values if values[2] == 1 else (None,) * 4
            self.assertEqual((row.bbox_x_center, row.bbox_y_center, row.bbox_width, row.bbox_height), expected)

    def test_metadata_only_rows_preserve_absences_and_siblings(self):
        """Keep no-detection placeholders and sibling observations when rows carry only media file metadata."""
        placeholder = self.media.observations.get()
        other = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory.create_batch(2, mediafile=other)
        siblings = list(other.observations.order_by("pk").values())
        rows = [{"mediafile_id": media.pk, "mediafile_note": "camera"} for media in (self.media, other)]
        self.assertEqual(views._import_observation_dataframe(pd.DataFrame(rows), self.member), (0, 0))
        self.media.refresh_from_db()
        self.assertEqual(self.media.note, "camera")
        self.assertEqual(self.media.observations.get().uuid, placeholder.uuid)
        defaults = dict(rows[0], orientation="N", taxon_verified=False, identity_is_representative=False)
        self.assertEqual(views._import_observation_dataframe(pd.DataFrame([defaults]), self.member), (0, 0))
        self.assertTrue(self.media.observations.get().is_no_detection_placeholder)
        self.assertEqual(list(other.observations.order_by("pk").values()), siblings)

    def test_representative_skips_absence_and_unidentified_object(self):
        """Skip no-detection placeholders and unidentified observations when bulk-marking representatives."""
        other = MediaFileFactory(parent=self.archive)
        animal = AnimalObservationFactory(mediafile=other)
        placeholder = self.media.observations.get()
        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [self.media.pk, other.pk],
                "btnBulkProcessing_id_identity_is_representative": "1",
                "identity_is_representative": "on",
            },
            follow=True,
        )
        self.assertContains(response, "Skipped 2 media files")
        placeholder.refresh_from_db()
        animal.refresh_from_db()
        self.assertTrue(placeholder.is_no_detection_placeholder)
        self.assertFalse(placeholder.identity_is_representative or animal.identity_is_representative)

    def test_filtered_edit_refreshes_original_targets(self):
        """Apply a filtered bulk taxon edit only to matching observations and refresh their media file and upload."""
        row = AnimalObservationFactory(mediafile=self.media, taxon_verified=True)
        sibling = AnimalObservationFactory(mediafile=self.media, taxon_verified=True)
        replacement = TaxonFactory()
        response = self.client.post(
            reverse("caidapp:observations") + f"?taxon={row.taxon_id}",
            {
                "select_all_filtered": "on",
                "btnBulkProcessing_id_taxon": "1",
                "taxon": replacement.pk,
            },
        )
        self.assertEqual(response.status_code, 302)
        for obj in (row, sibling, self.media, self.archive):
            obj.refresh_from_db()
        self.assertEqual(row.taxon, replacement)
        self.assertFalse(row.taxon_verified)
        self.assertTrue(sibling.taxon_verified)
        self.assertEqual(self.media.updated_by, self.member)
        self.assertEqual(self.archive.taxon_status, "TKN")

    def submit(self, side_effect):
        """Submit an observation import spreadsheet with a patched task publisher and return the import job."""
        upload = SimpleUploadedFile("test.csv", f"mediafile_id,mediafile_note\n{self.media.pk},new".encode())
        with patch.object(tasks.import_observations_task, "apply_async", side_effect=side_effect) as publish:
            response = self.client.post(reverse("caidapp:import_observations"), {"spreadsheet_file": upload})
        job = ObservationImport.objects.get()
        self.assertTrue(job.task_id)
        publish.assert_called_once_with(args=[job.pk], task_id=job.task_id)
        self.assertEqual(response.status_code, 302)
        return job

    def test_publication_failure_cancels_late_delivery(self):
        """Fail the import, remove its stored file and ignore a late task delivery when publishing fails."""
        job = self.submit(RuntimeError("offline"))
        self.assertEqual(job.status, ObservationImport.STATUS_FAILED)
        self.assertIsNotNone(job.finished_at)
        self.assertFalse(Path(job.stored_file).exists())
        self.assertEqual(tasks.import_observations_task.run(job.pk)["status"], "ignored")

    def test_uncertain_publication_preserves_claimed_file(self):
        """Keep the stored file when publishing fails after a worker has already claimed the import."""

        def claimed(args, task_id):
            ObservationImport.objects.filter(pk=args[0], task_id=task_id).update(
                status=ObservationImport.STATUS_PROCESSING
            )
            raise RuntimeError("lost confirmation")

        with TemporaryDirectory() as root, self.settings(PRIVATE_DATA_PATH=root):
            job = self.submit(claimed)
            self.assertEqual(job.status, ObservationImport.STATUS_PROCESSING)
            self.assertTrue(Path(job.stored_file).exists())

    def test_code_round_trip(self):
        """Preserve identity codes such as leading zeros and NA through CSV and XLSX export and re-import."""
        identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        AnimalObservationFactory(mediafile=self.media, identity=identity)
        for code in ("0012", "NA"):
            identity.code = code
            identity.save()
            for suffix in ("csv", "xlsx"):
                with self.subTest(code=code, suffix=suffix):
                    response = self.client.get(reverse(f"caidapp:download_{suffix}_for_observations"))
                    file = SimpleUploadedFile(f"test.{suffix}", response.content)
                    frame = views._read_uploaded_spreadsheet(file)
                    self.assertEqual(frame.iloc[0]["code"], code)
                    self.assertEqual(views._import_observation_dataframe(frame, self.member), (0, 1))

    def test_time_correction_recomputes_bounds_without_regrouping(self):
        """Recompute the upload's capture-time bounds after a time shift without changing the sequence."""
        sequence = SequenceFactory(uploaded_archive=self.archive)
        self.media.sequence = sequence
        self.media.save()
        start = self.media.captured_at
        other = MediaFileFactory(parent=self.archive, captured_at=start + timedelta(hours=1))
        self.archive.update_earliest_and_latest_captured_at()
        url = reverse("caidapp:sequences")
        data = {"btnChangeDatetime": "1", "selected_mediafile_ids": [self.media.pk]}
        review = self.client.post(url, data)
        self.client.post(url, dict(data, time_review=review.context["time_review"], change_by_hours=2))
        self.archive.refresh_from_db()
        self.media.refresh_from_db()
        self.assertEqual(self.archive.earliest_captured_at, other.captured_at)
        self.assertEqual(self.archive.latest_captured_at, start + timedelta(hours=2))
        self.assertEqual(self.media.sequence, sequence)

    def test_long_media_root_keeps_relative_csv_name(self):
        """Store the classification CSV name relative to a long media root."""
        with TemporaryDirectory() as directory:
            root = Path(directory) / ("a" * 105)
            with self.settings(MEDIA_ROOT=root):
                archive = UploadedArchiveFactory()
                _, _, csv = tasks._run_taxon_classification_init(archive, commit=True)
                archive.refresh_from_db()
                self.assertEqual(archive.csv_file.name, csv.relative_to(root).as_posix())
                self.assertEqual(Path(archive.csv_file.path), csv)
