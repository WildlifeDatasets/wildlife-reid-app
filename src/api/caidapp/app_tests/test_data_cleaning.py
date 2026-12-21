"""Access and review counts on the data cleaning dashboard."""

from unittest.mock import patch

from caidapp import models
from caidapp.services.identity_review import input_version
from django.test import TestCase
from django.urls import reverse

from .factories import AnimalObservationFactory, CaidUserFactory, IndividualIdentityFactory, WorkGroupFactory


class DataCleaningTest(TestCase):
    def setUp(self):
        """Log in a staff workgroup admin and resolve the data cleaning URL."""
        self.profile = CaidUserFactory(user__is_staff=True, admin=True)
        self.group = self.profile.workgroup
        self.client.force_login(self.profile.user)
        self.url = reverse("caidapp:data_cleaning")

    def test_empty_tools_and_run_actions(self):
        """Keep scan controls inside Duplicates and require a dialog for each launch."""
        response = self.client.get(self.url)
        self.assertNotContains(response, "Refresh status")
        self.assertNotContains(response, reverse("caidapp:duplicate_scan_start"))
        for tool, name in (("pairs", "run_similar_identity_pairs"), ("outliers", "run_identification_outlier_detection")):
            self.assertContains(response, f'aria-controls="launch-{tool}"')
            dialog = response.content.decode().split(f'<dialog id="launch-{tool}"')[1].split("</dialog>")[0]
            self.assertIn(f'action="{reverse("caidapp:" + name)}"', dialog)
            self.assertIn("Cancel", dialog)
            self.assertIn("Start check", dialog)
        self.assertContains(response, f'href="{self.url}"')

    def test_observer_only_sees_duplicate_review(self):
        """Show an observer only the duplicate review link without scan or identity tools."""
        observer = CaidUserFactory()
        observer.is_observer = True
        observer.workgroup_admin = False
        observer.save(update_fields=["is_observer", "workgroup_admin"])
        self.client.force_login(observer.user)
        response = self.client.get(self.url)
        self.assertContains(response, reverse("caidapp:duplicates"))
        self.assertNotContains(response, reverse("caidapp:duplicate_scan_start"))
        self.assertNotContains(response, "Similar identities")
        self.assertNotContains(response, "Identity outliers")

    def test_no_workgroup(self):
        """Deny the data cleaning page to a user without a workgroup."""
        self.profile.workgroup = None
        self.profile.save(update_fields=["workgroup"])
        self.assertEqual(self.client.get(self.url).status_code, 403)

    def test_tool_navigation(self):
        """Link every cleaning tool page back to the data cleaning overview."""
        for tool in ("duplicates", "identification_outlier_suggestions", "similar_identity_pairs"):
            with self.subTest(tool=tool):
                response = self.client.get(reverse("caidapp:" + tool))
                self.assertContains(response, f'href="{self.url}" data-current-section="true"')
                self.assertContains(response, f'class="identity-detail-back" href="{self.url}"')

    def test_pending_groups_and_unresolved_pairs(self):
        """Count only this workgroup's pending duplicate groups and unresolved similar identity pairs."""
        scan = models.DuplicateScan.objects.create(workgroup=self.group, status="succeeded")
        scan.proposals.create(kind="byte_exact")
        scan.proposals.create(kind="byte_exact", status="dismissed")
        other = WorkGroupFactory()
        models.DuplicateScan.objects.create(workgroup=other).proposals.create(kind="byte_exact")
        a, b, c = [IndividualIdentityFactory(owner_workgroup=self.group) for _ in range(3)]
        models.MergeIdentitySuggestionExclusion.objects.create(workgroup=self.group, identity_a=a, identity_b=b)
        models.IdentificationSimilarPairResult.objects.create(
            workgroup=self.group,
            status="done",
            name_pairs=[{"class_id_a": b.pk, "class_id_b": a.pk}, {"class_id_a": a.pk, "class_id_b": a.pk}],
            pixel_pairs=[{"class_id_a": b.pk, "class_id_b": c.pk}],
        )
        models.IdentificationSimilarPairResult.objects.create(workgroup=other)
        response = self.client.get(self.url)
        self.assertContains(response, "<strong>1</strong> group to review")
        self.assertContains(response, "<strong>1</strong> pair to review")

    def test_outliers_are_observation_specific(self):
        """Count current observation-specific outlier suggestions and hide the run action while one is processing."""
        identity = IndividualIdentityFactory(owner_workgroup=self.group)
        obs = AnimalObservationFactory(mediafile__parent__owner=self.profile, identity=identity)
        AnimalObservationFactory(mediafile=obs.mediafile, identity=identity)
        item = {"suspicious_mediafile_id": obs.mediafile_id, "current_identity_id": identity.pk}
        current = dict(item, observation_id=obs.pk, input_version=input_version(obs, obs.mediafile))
        models.IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.group, status="done", suggestions=[item, current, dict(current, input_version="old")]
        )
        self.assertContains(self.client.get(self.url), "<strong>1</strong> observation to review")
        models.IdentificationOutlierSuggestionResult.objects.create(workgroup=self.group, status="processing")
        response = self.client.get(self.url)
        self.assertContains(response, "Running")
        self.assertNotContains(response, reverse("caidapp:run_identification_outlier_detection"))

    @patch("caidapp.tasks.schedule_init_identification_for_workgroup")
    def test_keep_or_correct_only_the_reviewed_assignment(self, schedule):
        """Keep or correct only the reviewed observation's identity and leave its sibling observation unassigned."""
        identity, other = [IndividualIdentityFactory(owner_workgroup=self.group) for _ in range(2)]
        obs = AnimalObservationFactory(
            mediafile__parent__owner=self.profile, identity=identity, identity_is_representative=True
        )
        sibling = AnimalObservationFactory(mediafile=obs.mediafile, identity=None)
        result = models.IdentificationOutlierSuggestionResult.objects.create(workgroup=self.group, status="done")
        url = reverse("caidapp:accept_identification_outlier_suggestion")
        for action in ("keep", "correct"):
            item = dict(
                suspicious_mediafile_id=obs.mediafile_id,
                observation_id=obs.pk,
                current_identity_id=identity.pk,
                input_version=input_version(obs, obs.mediafile),
            )
            result.suggestions = [item]
            result.save()
            page = self.client.get(reverse("caidapp:identification_outlier_suggestions"))
            self.assertContains(page, "Keep current identity")
            self.assertContains(page, "Assign another identity")
            with self.captureOnCommitCallbacks(execute=True):
                response = self.client.post(
                    url,
                    {
                        "result_id": result.pk,
                        "observation_id": obs.pk,
                        "action": action,
                        "suggested_identity_id": other.pk if action == "correct" else "",
                    },
                )
            self.assertEqual(response.status_code, 302)
            obs.refresh_from_db()
            sibling.refresh_from_db()
            result.refresh_from_db()
            self.assertEqual(result.suggestions, [])
            self.assertEqual(obs.identity, identity if action == "keep" else other)
            self.assertIsNone(sibling.identity)
            schedule.assert_not_called()
            self.assertEqual(obs.identity_is_representative, action == "keep")
            if action == "keep":
                decision = models.CleaningDecision.objects.get()
                self.client.post(reverse("caidapp:undo_identity_decision", args=[decision.pk]))
        with self.captureOnCommitCallbacks(execute=True):
            obs.identity_is_representative = True
            obs.save(update_fields=["identity_is_representative"])
        schedule.assert_called_once()

    def test_outlier_review_rejects_unassigned_and_read_only(self):
        """Reject outlier corrections for an unassigned observation and for a read-only observer."""
        obs = AnimalObservationFactory(mediafile__parent__owner=self.profile, identity=None)
        other = IndividualIdentityFactory(owner_workgroup=self.group)
        item = dict(
            suspicious_mediafile_id=obs.mediafile_id,
            observation_id=obs.pk,
            current_identity_id=None,
            input_version=input_version(obs, obs.mediafile),
        )
        result = models.IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.group, status="done", suggestions=[item]
        )
        url = reverse("caidapp:accept_identification_outlier_suggestion")
        data = {
            "action": "correct",
            "suggested_identity_id": other.pk,
            "observation_id": obs.pk,
            "result_id": result.pk,
        }
        self.client.post(url, data)
        obs.refresh_from_db()
        self.assertIsNone(obs.identity)
        self.profile.workgroup_admin = False
        self.profile.is_observer = True
        self.profile.save()
        self.assertEqual(self.client.post(url, data).status_code, 403)

    def test_pending_duplicates_take_precedence_over_completed_scan(self):
        """Report duplicates as needing review while a completed scan still has pending proposals."""
        scan = models.DuplicateScan.objects.create(workgroup=self.group, status="succeeded")
        for _ in range(2):
            scan.proposals.create(kind="byte_exact")
        page = self.client.get(self.url)
        self.assertContains(page, "<strong>2</strong> groups to review")
        self.assertNotContains(page, ">Complete<")
        self.assertNotContains(page, "Recent checks")
        self.assertContains(self.client.get(reverse("caidapp:cleaning_history")), "Recent checks")
        self.assertNotContains(page, reverse("caidapp:run_identification_on_unidentified"))
