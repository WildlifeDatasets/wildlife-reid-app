from io import StringIO

from caidapp import models, tasks
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import IntegrityError, transaction
from django.test import TestCase

from .factories import AnimalObservationFactory, MediaFileFactory, TaxonFactory


class ObservationInvariantTest(TestCase):
    def test_new_mediafile_has_one_no_detection_placeholder(self):
        """Create exactly one empty no-detection placeholder for every new media file."""
        mediafile = MediaFileFactory()

        observations = list(mediafile.observations.all())

        self.assertEqual(len(observations), 1)
        self.assertTrue(observations[0].is_no_detection_placeholder)
        self.assertFalse(observations[0].has_object_data)

    def test_real_observation_removes_placeholder(self):
        """Remove the placeholder when a separately created real observation replaces it."""
        mediafile = MediaFileFactory()
        placeholder_id = mediafile.observations.get().id

        observation = AnimalObservationFactory(mediafile=mediafile)

        self.assertEqual(list(mediafile.observations.values_list("id", flat=True)), [observation.id])
        self.assertNotEqual(observation.id, placeholder_id)
        self.assertFalse(observation.is_no_detection_placeholder)

    def test_adding_object_data_promotes_placeholder(self):
        """Promote a placeholder to a real observation when object data is assigned."""
        mediafile = MediaFileFactory()
        observation = mediafile.observations.get()
        observation.taxon = TaxonFactory()

        observation.save(update_fields=["taxon"])

        observation.refresh_from_db()
        self.assertFalse(observation.is_no_detection_placeholder)

    def test_deleting_last_observation_restores_placeholder(self):
        """Create a fresh placeholder when the last observation is deleted directly."""
        mediafile = MediaFileFactory(taxon=TaxonFactory())
        observation = mediafile.observations.get()

        with self.captureOnCommitCallbacks(execute=True):
            observation.delete()

        replacement = mediafile.observations.get()
        self.assertNotEqual(replacement.id, observation.id)
        self.assertTrue(replacement.is_no_detection_placeholder)

    def test_mediafile_cascade_delete_does_not_recreate_child(self):
        """Avoid recreating child observations during a media-file cascade deletion."""
        mediafile = MediaFileFactory()
        mediafile_id = mediafile.id

        with self.captureOnCommitCallbacks(execute=True):
            mediafile.delete()

        self.assertFalse(models.MediaFile.objects.filter(pk=mediafile_id).exists())
        self.assertFalse(models.AnimalObservation.objects.filter(mediafile_id=mediafile_id).exists())

    def test_only_one_placeholder_is_allowed_per_mediafile(self):
        """Reject a second no-detection placeholder for the same media file."""
        mediafile = MediaFileFactory()

        with self.assertRaises(IntegrityError), transaction.atomic():
            models.AnimalObservation.objects.create(
                mediafile=mediafile,
                is_no_detection_placeholder=True,
            )

    def test_two_detections_reuse_placeholder_then_create_second_observation(self):
        """Reuse the initial placeholder for detection one and create a second row for detection two."""
        mediafile = MediaFileFactory()
        placeholder_id = mediafile.observations.get().id
        taxon = TaxonFactory()
        detection_results = [
            {
                "bbox": [10, 20, 30, 60],
                "size": [100, 200],
                "orientation": "right",
                "orientation_score": 0.9,
            },
            {
                "bbox": [100, 10, 180, 90],
                "size": [100, 200],
                "orientation": "unknown",
                "orientation_score": 0.9,
            },
        ]

        found = tasks._sync_observations_from_detection_results(
            mediafile,
            detection_results,
            taxon=taxon,
            predicted_taxon=taxon,
            predicted_taxon_confidence=0.8,
            identity=None,
            identity_is_representative=False,
        )

        observations = list(mediafile.observations.order_by("id"))
        self.assertTrue(found)
        self.assertEqual(len(observations), 2)
        self.assertEqual(observations[0].id, placeholder_id)
        self.assertFalse(observations[0].is_no_detection_placeholder)
        self.assertAlmostEqual(observations[0].bbox_x_center, 0.1)
        self.assertAlmostEqual(observations[1].bbox_x_center, 0.7)

    def test_each_box_keeps_its_prediction_even_when_upload_taxon_is_fixed(self):
        """Keep both raw scores, the detector fallback and any fixed upload taxon separate."""
        mediafile = MediaFileFactory()
        placeholder_id = mediafile.observations.get().pk
        fixed = TaxonFactory()
        detections = [
            {
                "bbox": [x, 0, x + 20, 40],
                "size": [100, 100],
                "orientation": "unknown",
                "orientation_score": 0,
                "classification": {
                    "predicted_category": name,
                    "predicted_prob": score,
                    "predicted_category_raw": raw,
                    "predicted_prob_raw": raw_score,
                },
            }
            for x, name, score, raw, raw_score in [
                (0, "Lynx lynx", 0.9, "Lynx lynx", 0.9),
                (30, "Animalia", 0.85, "Canis lupus", 0.4),
            ]
        ]
        detections[0]["classification"]["taxon_paths"] = [
            [["kingdom", "Animalia"], ["genus", "Lynx"], ["species", "Lynx lynx"]]
        ]
        for use_detection_taxa in (True, False):
            tasks._sync_observations_from_detection_results(
                mediafile,
                detections,
                taxon=fixed,
                predicted_taxon=None,
                predicted_taxon_confidence=None,
                use_detection_taxa=use_detection_taxa,
                identity=None,
                identity_is_representative=False,
            )
            first, second = mediafile.observations.order_by("id")
            self.assertEqual(first.pk, placeholder_id)
            self.assertEqual(first.predicted_taxon.name, "Lynx lynx")
            self.assertEqual(first.predicted_taxon.rank.code, "species")
            self.assertEqual(first.predicted_taxon.parent.name, "Lynx")
            self.assertEqual(first.predicted_taxon.parent.parent.name, "Animalia")
            self.assertEqual(second.predicted_taxon.name, "Canis lupus")
            self.assertAlmostEqual(second.predicted_taxon_confidence, 0.4)
            if use_detection_taxa:
                self.assertEqual(first.taxon.name, "Lynx lynx")
                self.assertEqual(second.taxon.name, "Animalia")
                self.assertAlmostEqual(second.taxon_confidence, 0.85)
            else:
                self.assertEqual((first.taxon, second.taxon), (fixed, fixed))
                self.assertIsNone(second.taxon_confidence)

    def test_empty_detection_result_restores_single_placeholder(self):
        """Restore one empty placeholder when a detection result contains no objects."""
        mediafile = MediaFileFactory()
        taxon = TaxonFactory()
        tasks._sync_observations_from_detection_results(
            mediafile,
            [
                {
                    "bbox": [10, 20, 30, 60],
                    "size": [100, 200],
                    "orientation": "right",
                    "orientation_score": 0.9,
                }
            ],
            taxon=taxon,
            predicted_taxon=taxon,
            predicted_taxon_confidence=0.8,
            identity=None,
            identity_is_representative=False,
        )

        found = tasks._sync_observations_from_detection_results(
            mediafile,
            [],
            taxon=taxon,
            predicted_taxon=taxon,
            predicted_taxon_confidence=0.8,
            identity=None,
            identity_is_representative=False,
        )

        observation = mediafile.observations.get()
        self.assertFalse(found)
        self.assertTrue(observation.is_no_detection_placeholder)
        self.assertIsNone(observation.taxon_id)
        self.assertIsNone(observation.bbox_x_center)

    def test_detection_sync_rolls_back_all_rows_if_a_later_detection_is_invalid(self):
        """Roll back all detection rows when a later detection fails validation."""
        mediafile = MediaFileFactory()
        first = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.2)
        second = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.8)
        original_rows = list(mediafile.observations.order_by("id").values_list("id", "bbox_x_center"))
        taxon = TaxonFactory()
        detection_results = [
            {
                "bbox": [10, 20, 30, 60],
                "size": [100, 200],
                "orientation": "right",
                "orientation_score": 0.9,
            },
            {
                "size": [100, 200],
                "orientation": "left",
                "orientation_score": 0.9,
            },
        ]

        with self.assertRaises(KeyError):
            tasks._sync_observations_from_detection_results(
                mediafile,
                detection_results,
                taxon=taxon,
                predicted_taxon=taxon,
                predicted_taxon_confidence=0.8,
                identity=None,
                identity_is_representative=False,
            )

        self.assertEqual(
            list(mediafile.observations.order_by("id").values_list("id", "bbox_x_center")),
            original_rows,
        )
        self.assertEqual({first.id, second.id}, {row[0] for row in original_rows})

    def test_audit_is_read_only_by_default_and_repair_is_explicit(self):
        """Leave audit findings unchanged by default and repair them only with the explicit flag."""
        mediafile = MediaFileFactory()
        mediafile.observations.all().delete()
        output = StringIO()

        with self.assertRaises(CommandError):
            call_command("audit_mediafile_observations", stdout=output)
        self.assertFalse(mediafile.observations.exists())

        call_command("audit_mediafile_observations", "--repair", stdout=output)

        self.assertTrue(mediafile.observations.get().is_no_detection_placeholder)
        call_command("audit_mediafile_observations", stdout=output)

    def test_audit_repairs_malformed_and_conflicting_placeholders(self):
        """Promote malformed placeholders and remove conflicting empty placeholders during repair."""
        malformed_mediafile = MediaFileFactory()
        malformed_mediafile.observations.update(predicted_taxon_confidence=0.42)
        conflicting_mediafile = MediaFileFactory()
        models.AnimalObservation.objects.bulk_create([models.AnimalObservation(mediafile=conflicting_mediafile)])
        output = StringIO()

        with self.assertRaises(CommandError):
            call_command("audit_mediafile_observations", stdout=output)

        call_command("audit_mediafile_observations", "--repair", stdout=output)

        malformed = malformed_mediafile.observations.get()
        self.assertFalse(malformed.is_no_detection_placeholder)
        self.assertEqual(conflicting_mediafile.observations.count(), 1)
        self.assertFalse(conflicting_mediafile.observations.get().is_no_detection_placeholder)
        call_command("audit_mediafile_observations", stdout=output)

    def test_audit_preserves_data_on_placeholder_that_is_also_conflicting(self):
        """Preserve taxon and bbox data when a malformed placeholder also conflicts with another observation."""
        mediafile = MediaFileFactory()
        placeholder = mediafile.observations.get()
        taxon = TaxonFactory()
        models.AnimalObservation.objects.filter(pk=placeholder.pk).update(
            taxon=taxon,
            bbox_x_center=0.4,
        )
        models.AnimalObservation.objects.bulk_create([models.AnimalObservation(mediafile=mediafile)])
        output = StringIO()

        call_command("audit_mediafile_observations", "--repair", stdout=output)

        placeholder.refresh_from_db()
        self.assertFalse(placeholder.is_no_detection_placeholder)
        self.assertEqual(placeholder.taxon_id, taxon.id)
        self.assertEqual(placeholder.bbox_x_center, 0.4)
        self.assertEqual(mediafile.observations.count(), 2)
        call_command("audit_mediafile_observations", stdout=output)

    def test_repair_keeps_pending_and_confirmed_absences_across_repeated_runs(self):
        """Leave pending and confirmed no-detection placeholders unchanged across repeated repairs."""
        from django.utils import timezone

        rows = [MediaFileFactory().observations.get() for _ in range(4)]
        for row, verified, dated in zip(rows, (False, True, True, False), (False, True, False, True)):
            row.taxon_verified = verified
            row.taxon_verified_at = timezone.now() if dated else None
            row.save()
            self.assertFalse(row.has_object_data)
        saved = models.AnimalObservation.objects.filter(pk__in=[row.pk for row in rows]).order_by("pk")
        before = list(saved.values())
        call_command("audit_mediafile_observations", stdout=StringIO())

        malformed = MediaFileFactory().observations.get()
        models.AnimalObservation.objects.filter(pk=malformed.pk).update(bbox_x_center=0.0, taxon_verified=True)
        for _ in range(2):
            call_command("audit_mediafile_observations", "--repair", stdout=StringIO())
            self.assertEqual(list(saved.values()), before)
            malformed.refresh_from_db()
            self.assertTrue(malformed.has_object_data)
            self.assertFalse(malformed.is_no_detection_placeholder)
        call_command("audit_mediafile_observations", stdout=StringIO())

    def test_conflicting_reviewed_absence_requires_manual_resolution(self):
        """Refuse to repair a reviewed absence that coexists with an observation holding object data."""
        media = MediaFileFactory()
        media.observations.update(taxon_verified=True)
        models.AnimalObservation.objects.bulk_create([models.AnimalObservation(mediafile=media, bbox_width=0.3)])
        before = list(media.observations.order_by("pk").values())
        with self.assertRaisesMessage(CommandError, "Resolve this conflict manually"):
            call_command("audit_mediafile_observations", "--repair", stdout=StringIO())
        self.assertEqual(list(media.observations.order_by("pk").values()), before)

    def test_repair_preserves_full_editor_absence(self):
        """Keep the editor's exact absence decision when repairing another media file."""
        from caidapp.views_mediafile import _confirm_no_detection_in_full_editor

        media = MediaFileFactory()
        AnimalObservationFactory.create_batch(2, mediafile=media)
        _confirm_no_detection_in_full_editor(media, media.parent.owner)
        before = media.observations.values().get()
        self.assertTrue(before["taxon_verified"] and before["is_no_detection_placeholder"])
        MediaFileFactory().observations.all().delete()
        call_command("audit_mediafile_observations", "--repair", stdout=StringIO())
        self.assertEqual(media.observations.values().get(), before)
