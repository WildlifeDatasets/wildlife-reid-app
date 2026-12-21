from caidapp import models
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from caidapp.services.workgroup_next_steps import build_next_steps
from django.test import TestCase
from django.urls import reverse


class WorkgroupNextStepsServiceTest(TestCase):
    def setUp(self):
        """Prepare an admin workgroup with taxon checks disabled for next-step recommendations."""
        self.caiduser = CaidUserFactory(admin=True)
        self.workgroup = self.caiduser.workgroup
        self.workgroup.check_taxon_before_identification = False
        self.workgroup.save(update_fields=["check_taxon_before_identification"])

    def test_build_next_steps_for_empty_workgroup(self):
        """Recommend uploading and creating identities first for an empty workgroup."""
        steps = build_next_steps(self.workgroup)

        self.assertEqual([step.code for step in steps[:2]], ["no_uploads", "no_identities"])
        self.assertEqual(steps[0].url, reverse("caidapp:new_upload"))

    def test_manual_identification_is_next_for_unidentified_identification_upload(self):
        """Prioritize manual identification when an identification upload contains unidentified media."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
        )
        AnimalObservationFactory(mediafile__parent=archive)

        steps = build_next_steps(self.workgroup)

        self.assertEqual(steps[0].code, "manual_identification")
        self.assertEqual(steps[0].url, reverse("caidapp:manual_identification"))

    def test_build_next_steps_for_existing_identities(self):
        """Recommend missing media, representatives, codes, and merges for an existing identity collection."""
        UploadedArchiveFactory(owner=self.caiduser)
        identity_without_media = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Solo Identity")
        identity_with_code = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel")
        identity_with_media = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Fernet")
        mediafile = models.MediaFile.objects.create(
            parent=UploadedArchiveFactory(owner=self.caiduser),
            media_type="image",
            mediafile="images/test.jpg",
            image_file="images/test.jpg",
            preview="previews/test.jpg",
            original_filename="test.jpg",
        )
        AnimalObservationFactory(mediafile=mediafile, identity=identity_with_media)
        models.MergeIdentitySuggestionResult.objects.create(
            workgroup=self.workgroup,
            suggestions=[(identity_with_code.id, identity_with_media.id, 1)],
        )

        steps = build_next_steps(self.workgroup)
        step_codes = [step.code for step in steps]

        self.assertIn("identities_without_mediafiles", step_codes)
        self.assertIn("identities_without_representatives", step_codes)
        self.assertIn("identity_code_suggestions_available", step_codes)
        self.assertIn("merge_suggestions_available", step_codes)
        self.assertNotIn("no_uploads", step_codes)
        self.assertNotIn("no_identities", step_codes)
        self.assertEqual(steps[0].code, "identities_without_mediafiles")
        self.assertEqual(identity_without_media.count_of_mediafiles(), 0)

    def test_representative_suggestion_ignores_identities_without_mediafiles(self):
        """Count only identities with media when recommending representative selection."""
        UploadedArchiveFactory(owner=self.caiduser)
        empty_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Empty")
        identity_without_representative = IndividualIdentityFactory(
            owner_workgroup=self.workgroup, name="Needs representative"
        )
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser), identity=None)
        AnimalObservationFactory(
            mediafile=mediafile,
            identity=identity_without_representative,
            identity_is_representative=False,
        )

        steps = build_next_steps(self.workgroup)
        representative_step = next(step for step in steps if step.code == "identities_without_representatives")

        self.assertEqual(representative_step.text, "1 identities do not have a representative media file.")
        self.assertEqual(
            representative_step.url,
            reverse("caidapp:individual_identity_mediafiles", args=[identity_without_representative.id]),
        )
        self.assertEqual(empty_identity.count_of_mediafiles(), 0)


class DashIdentitiesNextStepViewTest(TestCase):
    def setUp(self):
        """Authenticate an admin with taxon checks disabled for dashboard next-step presentation."""
        self.caiduser = CaidUserFactory(admin=True)
        self.caiduser.workgroup.check_taxon_before_identification = False
        self.caiduser.workgroup.save(update_fields=["check_taxon_before_identification"])
        self.client.force_login(self.caiduser.user)

    def test_dashboard_offers_manual_identification_for_unidentified_upload(self):
        """Present manual identification as the primary action with its pending item count."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
        )
        AnimalObservationFactory(mediafile__parent=archive)

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["next_action"], "assign_identities")
        self.assertContains(response, reverse("caidapp:manual_identification"), count=1)
        self.assertContains(response, "Up next")
        self.assertContains(response, "<strong>1</strong> observation")

    def test_dashboard_puts_suggestion_review_first_and_notes_overlap(self):
        """Mark suggestion review as next and explain that suggested observations are also unidentified."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        observation = AnimalObservationFactory(mediafile__parent=archive)
        models.MediafilesForIdentification.objects.create(observation=observation)

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.context["next_action"], "review_suggestions")
        counts = {queue["action"]: queue["count"] for queue in response.context["queues"]}
        self.assertEqual(counts["review_suggestions"], 1)
        self.assertEqual(counts["assign_identities"], 1)
        self.assertContains(response, "also counted as unidentified")

    def test_empty_dashboard_has_no_next_action_or_banner(self):
        """Show an empty collection without a separate recommendation banner."""
        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context["next_action"])
        self.assertNotContains(response, "Suggested next step")
        self.assertContains(response, "No identities yet")
        self.assertContains(response, reverse("caidapp:new_upload") + "?upload_target=identification", count=1)
