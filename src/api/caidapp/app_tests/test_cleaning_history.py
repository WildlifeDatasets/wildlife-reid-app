"""Review persistence, replay protection and safe restoration."""

from unittest.mock import patch

from caidapp import models
from caidapp.services.identity_review import input_version
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .factories import AnimalObservationFactory, CaidUserFactory, IndividualIdentityFactory


class CleaningHistoryTest(TestCase):
    def setUp(self):
        """Log in a workgroup admin with two identities and one representative observation."""
        self.member = CaidUserFactory(user__is_staff=True, admin=True)
        self.member.workgroup_admin = True
        self.member.save(update_fields=["workgroup_admin"])
        self.group = self.member.workgroup
        self.client.force_login(self.member.user)
        self.a, self.b = [IndividualIdentityFactory(owner_workgroup=self.group) for _ in range(2)]
        self.obs = AnimalObservationFactory(
            mediafile__parent__owner=self.member, identity=self.a, identity_is_representative=True
        )
        self.history = reverse("caidapp:cleaning_history")
        self.decisions = models.CleaningDecision.objects.all()

    def run_check(self, *rows):
        """Create a finished outlier check suggesting the given observations at their current versions."""
        return models.IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.group,
            status="done",
            suggestions=[
                dict(
                    observation_id=row.pk,
                    suspicious_mediafile_id=row.mediafile_id,
                    current_identity_id=row.identity_id,
                    input_version=input_version(row, row.mediafile),
                )
                for row in rows
            ],
        )

    def decide(self, result, action):
        """Post an outlier decision for the observation and reload it."""
        response = self.client.post(
            reverse("caidapp:accept_identification_outlier_suggestion"),
            {
                "result_id": result.pk,
                "observation_id": self.obs.pk,
                "action": action,
                "suggested_identity_id": self.b.pk,
            },
        )
        self.assertEqual(response.status_code, 302)
        self.obs.refresh_from_db()

    def undo_url(self):
        """Return the undo URL of the only recorded cleaning decision."""
        return reverse("caidapp:undo_identity_decision", args=[self.decisions.get().pk])

    def test_keep_applies_across_runs_only_to_the_same_observation_version(self):
        """Honor a keep decision in later runs only while the observation version is unchanged."""
        sibling = AnimalObservationFactory(mediafile=self.obs.mediafile, identity=self.a)
        self.decide(self.run_check(self.obs), "keep")
        again = self.run_check(self.obs, sibling)
        self.assertContains(
            self.client.get(reverse("caidapp:data_cleaning")), "<strong>1</strong> observation to review"
        )
        self.decide(again, "correct")
        self.assertEqual(self.obs.identity, self.a)
        self.assertEqual(self.decisions.count(), 1)
        models.AnimalObservation.objects.filter(pk=self.obs.pk).update(updated_at=timezone.now())
        self.obs.refresh_from_db()
        self.run_check(self.obs, sibling)
        self.assertContains(
            self.client.get(reverse("caidapp:data_cleaning")), "<strong>2</strong> observations to review"
        )

    @patch("caidapp.tasks.schedule_init_identification_for_workgroup")
    def test_correction_and_undo_restore_representative_without_prediction(self, schedule):
        """Restore the identity and representative flag on undo without scheduling identification."""
        result = self.run_check(self.obs)
        with self.captureOnCommitCallbacks(execute=True):
            self.decide(result, "correct")
            self.assertEqual(self.obs.identity, self.b)
            self.assertFalse(self.obs.identity_is_representative)
            self.assertContains(self.client.get(self.history, {"mine": "1", "action": "correct"}), self.undo_url())
            self.assertNotContains(self.client.get(self.history, {"action": "keep"}), self.undo_url())
            self.assertRedirects(self.client.post(self.undo_url()), self.history)
        schedule.assert_not_called()
        self.obs.refresh_from_db()
        self.assertEqual(self.obs.identity, self.a)
        self.assertTrue(self.obs.identity_is_representative)
        result.refresh_from_db()
        self.assertEqual(result.suggestions[0]["input_version"], input_version(self.obs, self.obs.mediafile))
        self.assertEqual(self.decisions.get().undone_by, self.member)
        page = self.client.get(self.history)
        self.assertContains(page, "Undone by")
        self.assertContains(page, reverse("caidapp:identification_outlier_suggestions_result", args=[result.pk]))
        self.assertEqual(self.client.post(self.undo_url()).status_code, 403)

    def test_undo_rejects_newer_edits_and_foreign_workgroups(self):
        """Refuse to undo after a newer edit and hide the decision from another workgroup."""
        self.decide(self.run_check(self.obs), "correct")
        url = self.undo_url()
        stranger = CaidUserFactory(user__is_staff=True, admin=True)
        self.client.force_login(stranger.user)
        self.assertNotContains(self.client.get(self.history), self.decisions.get().summary)
        self.assertEqual(self.client.post(url).status_code, 404)
        self.client.force_login(self.member.user)
        models.AnimalObservation.objects.filter(pk=self.obs.pk).update(identity_is_representative=True)
        self.assertContains(self.client.post(url, follow=True), "Nothing was undone")
        self.obs.refresh_from_db()
        self.assertEqual(self.obs.identity, self.b)
        self.assertIsNone(self.decisions.get().undone_at)

    def test_only_reviewer_or_authorized_admin_can_undo(self):
        """Allow undo only for the reviewer or a workgroup admin of the same workgroup."""
        self.decide(self.run_check(self.obs), "keep")
        url = self.undo_url()
        colleague = CaidUserFactory(user__is_staff=True)
        colleague.workgroup = self.group
        colleague.workgroup_admin = False
        colleague.can_edit_identity_data = True
        colleague.save()
        self.client.force_login(colleague.user)
        self.assertNotContains(self.client.get(self.history), url)
        self.assertEqual(self.client.post(url).status_code, 403)
        colleague.workgroup_admin = True
        colleague.save(update_fields=["workgroup_admin"])
        self.assertContains(self.client.get(self.history), url)
        self.assertEqual(self.client.post(url).status_code, 302)
        self.assertEqual(self.decisions.get().undone_by, colleague)

    def batch_url(self, action):
        """Create a similar-pair result for the two identities and return its batch action URL."""
        result = models.IdentificationSimilarPairResult.objects.create(
            workgroup=self.group, status="done", mega_pairs=[{"class_id_a": self.a.pk, "class_id_b": self.b.pk}]
        )
        return reverse(f"caidapp:{action}_similar_identity_pairs", args=[result.pk])

    def test_merge_preview_checks_direction_token_and_assignments(self):
        """Reject a merge whose direction, token or assignments differ from the preview and record a permanent one."""
        url = self.batch_url("merge")
        preview = self.client.post(url, {"pairs": ["0"]})
        self.assertContains(preview, "1 observation to reassign")
        data = {"pairs": ["0"], "batch_review": preview.context["batch_review"]}
        self.client.post(url, dict(data, reverse_pairs=["0"]))
        self.client.post(url, dict(data, batch_review="tampered"))
        AnimalObservationFactory(mediafile=self.obs.mediafile, identity=self.a)
        self.client.post(url, data)
        self.assertFalse(self.decisions.exists())
        self.assertTrue(models.IndividualIdentity.objects.filter(pk=self.a.pk).exists())
        data["batch_review"] = self.client.post(url, {"pairs": ["0"]}).context["batch_review"]
        self.client.post(url, data)
        self.assertEqual(self.decisions.get().details["moved"], 2)
        self.assertContains(self.client.get(self.history), "Permanent")
        self.assertEqual(self.client.post(self.undo_url()).status_code, 403)

    def test_exclusion_undo_reopens_pair(self):
        """Create an exclusion only after the preview is confirmed and remove it again on undo."""
        url = self.batch_url("exclude")
        preview = self.client.post(url, {"pairs": ["0"]})
        self.assertFalse(models.MergeIdentitySuggestionExclusion.objects.exists())
        self.client.post(url, {"pairs": ["0"], "batch_review": preview.context["batch_review"]})
        self.assertTrue(models.MergeIdentitySuggestionExclusion.objects.exists())
        self.assertEqual(self.client.post(self.undo_url()).status_code, 302)
        self.assertFalse(models.MergeIdentitySuggestionExclusion.objects.exists())
