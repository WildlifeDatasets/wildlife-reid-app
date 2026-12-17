from caidapp import models, tasks
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)
from caidapp.services.identification_dashboard import refresh_identification_dashboard_snapshot
from django.test import TestCase
from django.urls import reverse


class IdentificationEligibilityTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        """Create the workgroup and media fixtures for identification eligibility tests."""
        cls.member = CaidUserFactory()
        cls.workgroup = cls.member.workgroup
        cls.taxon = TaxonFactory()
        cls.other_taxon = TaxonFactory()
        cls.workgroup.default_taxon_for_identification = cls.taxon
        cls.workgroup.save(update_fields=["default_taxon_for_identification"])
        cls.archive = UploadedArchiveFactory(owner=cls.member, is_for_identification=True)
        cls.identity = IndividualIdentityFactory(owner_workgroup=cls.workgroup)

    def eligible_mediafiles(self, archive=None):
        """Return eligible media files for the fixture workgroup."""
        return models.get_mediafiles_with_missing_identity(self.member, uploadedarchive=archive)

    def test_one_unidentified_observation(self):
        """Include a media file with an unidentified observation in the manual queue."""
        observation = AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.taxon)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [observation.mediafile])

    def test_one_identified_observation(self):
        """Exclude a media file whose only observation already has an identity."""
        AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.taxon, identity=self.identity)

        self.assertFalse(self.eligible_mediafiles().exists())

    def test_identified_sibling_keeps_media_file_eligible(self):
        """Include a media file with both identified and unidentified observations."""
        first = AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.taxon, identity=self.identity)
        AnimalObservationFactory(mediafile=first.mediafile, taxon=self.taxon)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [first.mediafile])
        self.assertEqual(self.workgroup.number_of_media_files_with_missing_identity(), 1)

    def test_multiple_unidentified_observations_return_one_media_file(self):
        """Return a single media file even when several of its observations are unidentified."""
        mediafile = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory.create_batch(3, mediafile=mediafile, taxon=self.taxon)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [mediafile])

    def test_only_matching_unidentified_observations_are_selected_for_worker_input(self):
        """Pass only eligible unidentified observations to the identification worker."""
        mediafile = MediaFileFactory(parent=self.archive)
        match = AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.other_taxon)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, identity=self.identity)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [mediafile])
        self.assertEqual(self.suggestion_observation_ids(self.archive), {match.pk})

    def test_matching_taxon_and_missing_identity_must_be_on_same_observation(self):
        """Require the matching taxon and missing identity on the same observation."""
        mediafile = MediaFileFactory(parent=self.archive)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, identity=self.identity)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.other_taxon)

        self.assertFalse(self.eligible_mediafiles().exists())
        self.assertEqual(self.suggestion_observation_ids(self.archive), set())

    def test_placeholder_and_explicit_empty_media_are_ineligible_with_taxon_checks_disabled(self):
        """Exclude no-detection and empty media even when taxon checks are disabled."""
        MediaFileFactory(parent=self.archive)
        AnimalObservationFactory(mediafile__parent=self.archive, taxon=models.get_taxon("Nothing"))
        self.workgroup.check_taxon_before_identification = False
        self.workgroup.save(update_fields=["check_taxon_before_identification"])

        self.assertFalse(self.eligible_mediafiles().exists())

    def test_first_detection_reuses_placeholder_and_makes_media_file_eligible(self):
        """Make the media file eligible after the first real detection replaces its placeholder."""
        mediafile = MediaFileFactory(parent=self.archive)
        placeholder = mediafile.observations.get(is_no_detection_placeholder=True)
        self.assertFalse(self.eligible_mediafiles().exists())

        tasks._sync_observations_from_detection_results(
            mediafile,
            [{"bbox": [10, 20, 30, 60], "size": [100, 200], "orientation": "right", "orientation_score": 0.9}],
            taxon=self.taxon,
            predicted_taxon=self.taxon,
            predicted_taxon_confidence=0.8,
            identity=None,
            identity_is_representative=False,
        )

        self.assertEqual(mediafile.observations.get(is_no_detection_placeholder=False).pk, placeholder.pk)
        self.assertQuerySetEqual(self.eligible_mediafiles(), [mediafile])

    def test_workgroup_taxon_applies_when_no_archive_override_exists(self):
        """Use the workgroup taxon when the archive has no override."""
        match = AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.taxon)
        AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.other_taxon)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [match.mediafile])

    def test_archive_taxon_takes_precedence_in_manual_and_bulk_selection(self):
        """Apply the archive's taxon override in both manual and bulk identification."""
        override = UploadedArchiveFactory(
            owner=self.member, is_for_identification=True, taxon_for_identification=self.other_taxon
        )
        default = AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.taxon)
        matching = AnimalObservationFactory(mediafile__parent=override, taxon=self.other_taxon)
        AnimalObservationFactory(mediafile=matching.mediafile, taxon=self.taxon)
        AnimalObservationFactory(mediafile__parent=override, taxon=self.taxon)

        self.assertQuerySetEqual(self.eligible_mediafiles(override), [matching.mediafile])
        self.assertEqual(self.suggestion_observation_ids(self.archive, override), {default.pk, matching.pk})

    def test_disabled_taxon_checks_include_unclassified_and_other_taxa(self):
        """Accept eligible observations from any taxon when the taxon filter is disabled."""
        self.workgroup.check_taxon_before_identification = False
        self.workgroup.save(update_fields=["check_taxon_before_identification"])
        self.archive.taxon_for_identification = self.taxon
        self.archive.save(update_fields=["taxon_for_identification"])
        unclassified = AnimalObservationFactory(mediafile__parent=self.archive, taxon=None)
        other = AnimalObservationFactory(mediafile__parent=self.archive, taxon=self.other_taxon)
        MediaFileFactory(parent=self.archive)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [unclassified.mediafile, other.mediafile])
        self.assertEqual(self.suggestion_observation_ids(self.archive), {unclassified.pk, other.pk})

    def test_identification_media_files_remain_workgroup_and_upload_scoped(self):
        """Restrict identification media files to the authorized workgroup and selected upload."""
        teammate = CaidUserFactory()
        teammate.workgroup = self.workgroup
        teammate.save(update_fields=["workgroup"])
        team_archive = UploadedArchiveFactory(owner=teammate, is_for_identification=True)
        team_observation = AnimalObservationFactory(mediafile__parent=team_archive, taxon=self.taxon)
        foreign_archive = UploadedArchiveFactory(is_for_identification=True)
        unfinished_archive = UploadedArchiveFactory(
            owner=self.member, is_for_identification=True, import_finished=False
        )
        unrelated_archive = UploadedArchiveFactory(owner=self.member, is_for_identification=False)
        for archive in (foreign_archive, unfinished_archive, unrelated_archive):
            AnimalObservationFactory(mediafile__parent=archive, taxon=self.taxon)

        self.assertQuerySetEqual(self.eligible_mediafiles(), [team_observation.mediafile])
        self.assertFalse(self.eligible_mediafiles(foreign_archive).exists())

    def test_pending_reviews_and_dashboard_exclude_identified_placeholders_and_other_workgroups(self):
        """Exclude assigned observations, placeholders and foreign workgroups from pending reviews."""
        self.archive.contains_identities = True
        self.archive.save(update_fields=["contains_identities"])
        mediafile = MediaFileFactory(parent=self.archive)
        target = AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon)
        AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon)
        identified = AnimalObservationFactory(mediafile=mediafile, taxon=self.taxon, identity=self.identity)
        placeholder = MediaFileFactory(parent=self.archive).observations.get()
        foreign = AnimalObservationFactory()
        reviews = [
            models.MediafilesForIdentification.objects.create(observation=observation)
            for observation in (target, identified, placeholder, foreign)
        ]

        self.assertQuerySetEqual(models.get_pending_identification_reviews(self.workgroup), reviews[:1])
        self.assertFalse(models.get_pending_identification_reviews(None).exists())
        self.client.force_login(self.member.user)
        self.assertEqual(
            self.client.get(reverse("caidapp:get_individual_identity", args=[reviews[1].pk])).status_code, 404
        )

        snapshot = refresh_identification_dashboard_snapshot(self.workgroup)
        self.assertEqual(snapshot.payload["identity_queue_count"], 1)
        self.assertEqual(snapshot.payload["manual_identification_count"], 1)
        self.assertEqual(snapshot.payload["suggestion_candidate_mediafile_count"], 1)
        self.assertEqual(snapshot.payload["suggestion_candidate_archive_count"], 1)
        self.assertEqual(snapshot.payload["primary_next_step"]["code"], "manual_identification")

    def suggestion_observation_ids(self, *archives):
        """Decode the observation identifiers selected for an automatic suggestion run."""
        mediafiles, observation_taxon, _ = tasks.resolve_identification_selection(
            self.workgroup, selection={"uploaded_archive_ids": [archive.pk for archive in archives]}
        )
        csv_data = tasks._prepare_dataframe_for_identification(
            mediafiles, observation_taxon=observation_taxon, unidentified_only=True, workgroup=self.workgroup
        )
        return set(csv_data["observation_id"])
