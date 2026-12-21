import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from caidapp import tasks
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    UploadedArchiveFactory,
)
from caidapp.models import IdentificationOutlierSuggestionResult, MediaFile
from caidapp.services.identity_review import input_version
from django.conf import settings
from django.test import TestCase
from django.urls import reverse


class IdentificationOutlierSuggestionsCallbackTest(TestCase):
    def setUp(self):
        """Create current and alternative identities for worker outlier-result normalization."""
        self.caiduser = CaidUserFactory(admin=True)
        self.workgroup = self.caiduser.workgroup
        self.archive = UploadedArchiveFactory(owner=self.caiduser)
        self.current_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Current")
        self.suggested_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Suggested")

    def test_success_callback_resolves_candidate_mediafile_from_worker_path(self):
        """Resolve an alternative candidate's media file from the worker path while retaining its database index."""
        suspicious_mediafile = MediaFile.objects.create(
            parent=self.archive,
            media_type="image",
            mediafile="images/suspicious.jpg",
            image_file="images/suspicious.jpg",
            preview="previews/suspicious.jpg",
            original_filename="suspicious.jpg",
        )
        AnimalObservationFactory(mediafile=suspicious_mediafile, identity=self.current_identity)
        candidate_mediafile = MediaFile.objects.create(
            parent=self.archive,
            media_type="image",
            mediafile="images/candidate.jpg",
            image_file="images/candidate.jpg",
            preview="previews/candidate.jpg",
            original_filename="candidate.jpg",
        )
        AnimalObservationFactory(mediafile=candidate_mediafile, identity=self.suggested_identity)
        result = IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.workgroup,
            status="processing",
            suggestions=[],
        )

        output = {
            "status": "DONE",
            "message": "finished",
            "suggestions": [
                {
                    "query_idx": 0,
                    "suspicious_mediafile_id": suspicious_mediafile.id,
                    "current_identity_id": self.current_identity.id,
                    "reason": "Alternative identity matched this image better than the current identity.",
                    "suggestions": [
                        {
                            "identity_id": self.suggested_identity.id,
                            "db_idx": 7,
                            "mediafile_path": str(Path(settings.MEDIA_ROOT) / candidate_mediafile.image_file.name),
                            "score": 0.91,
                            "reason": "Top alternative identity based on identification similarity.",
                        }
                    ],
                }
            ],
        }

        tasks.identification_outlier_detection_on_success(output, result_id=result.id)
        result.refresh_from_db()

        self.assertEqual(result.status, "done")
        self.assertEqual(result.suggestions[0]["suggestions"][0]["mediafile_id"], candidate_mediafile.id)
        self.assertEqual(result.suggestions[0]["suggestions"][0]["db_idx"], 7)


class IdentificationOutlierSuggestionsAcceptViewTest(TestCase):
    def setUp(self):
        """Authenticate staff and prepare identities for accepting an outlier correction."""
        self.caiduser = CaidUserFactory(admin=True)
        self.caiduser.user.is_staff = True
        self.caiduser.user.save(update_fields=["is_staff"])
        self.client.force_login(self.caiduser.user)
        self.workgroup = self.caiduser.workgroup
        self.archive = UploadedArchiveFactory(owner=self.caiduser)
        self.current_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Current")
        self.suggested_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Suggested")

    def test_both_methods_share_one_decision_and_preserve_distinct_alternatives(self):
        media = MediaFile.objects.create(parent=self.archive, media_type="image", mediafile="images/test.jpg")
        obs = AnimalObservationFactory(mediafile=media, identity=self.current_identity)
        other = AnimalObservationFactory(mediafile=media, identity=self.suggested_identity)
        third = AnimalObservationFactory(mediafile=media, identity=IndividualIdentityFactory(owner_workgroup=self.workgroup))
        media.refresh_from_db()
        rows = [
            {"observation_id": row.pk, "class_id": row.identity_id, "mediafile_id": media.pk,
             "review_version": input_version(row, media)} for row in [obs, other, third]
        ]
        average = {"status": "DONE", "suggestions": [
            {"observation_id": obs.pk, "suggestions": [
                {"identity_id": other.identity_id, "observation_id": other.pk, "score": 0.1}
            ]}
        ]}
        closest = {"status": "DONE", "rows": [
            {"query": {"id": obs.pk}, "candidates": [
                {"role": "own", "score": 0.6}, {"role": "other", "score": 0.9, "id": other.pk}
            ]},
            {"query": {"id": other.pk}, "candidates": [{"role": "other", "score": 1.0, "id": obs.pk}]},
            {"query": {"id": third.pk}, "candidates": [
                {"role": "own", "score": 0.9}, {"role": "other", "score": 0.8, "id": obs.pk}
            ]},
        ]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps({"include_non_representative": True}))
            path.with_name("query_metadata.json").write_text(json.dumps(rows))
            path.with_name("references.jsonl").write_text("fixture")
            jobs = tasks._outlier_jobs(path, self.workgroup.pk, "both", "extended.csv")
            self.assertEqual([job.task for job in jobs.tasks], ["detect_identification_outliers", "compare_observations"])
            output = tasks.combine_outlier_results([average, closest], *jobs.body.args)
            self.assertEqual(len(output["suggestions"]), 1)
            candidates = output["suggestions"][0]["suggestions"]
            self.assertEqual(len(candidates), 1)
            self.assertEqual(len(candidates[0]["evidence"]), 2)
            closest["rows"][0]["candidates"][1]["id"] = third.pk
            output = tasks.combine_outlier_results([average, closest], *jobs.body.args)
            self.assertEqual(len(output["suggestions"][0]["suggestions"]), 2)
        result = IdentificationOutlierSuggestionResult.objects.create(workgroup=self.workgroup, status="processing")
        tasks.identification_outlier_detection_on_success(output, result_id=result.pk)
        page = self.client.get(reverse("caidapp:identification_outlier_suggestions"))
        self.assertContains(page, "Flagged by both methods", count=1)
        self.assertContains(page, "Accept suggestion", count=2)
        self.assertContains(page, "Keep current identity", count=1)
        self.assertEqual(self.client.get(reverse("caidapp:data_cleaning")).context["outlier_count"], 1)
        self.client.post(reverse("caidapp:accept_identification_outlier_suggestion"), {
            "result_id": result.pk, "observation_id": obs.pk, "action": "keep",
            "suspicious_mediafile_id": media.pk,
        })
        result.refresh_from_db()
        self.assertEqual(result.suggestions, [])

    @patch("caidapp.views.tasks.run_identification_outlier_detection_for_workgroup")
    def test_method_and_gallery_route_to_one_run(self, start):
        result = IdentificationOutlierSuggestionResult.objects.create(workgroup=self.workgroup, status="done")
        start.return_value = (result, None)
        url = reverse("caidapp:run_identification_outlier_detection")
        self.assertEqual(self.client.post(url, {"method": "bad"}).status_code, 400)
        start.assert_not_called()
        for method in ("average", "closest", "both"):
            response = self.client.post(url, {"method": method, "gallery": "representatives"})
            self.assertEqual(response.status_code, 302)
            start.assert_called_once_with(self.workgroup, method=method, gallery="representatives")
            start.reset_mock()

    def test_accept_suggestion_updates_identity_and_removes_card_from_result(self):
        """Apply the suggested identity to the observation and remove the resolved outlier card."""
        suspicious_mediafile = MediaFile.objects.create(
            parent=self.archive,
            media_type="image",
            mediafile="images/suspicious.jpg",
            image_file="images/suspicious.jpg",
            preview="previews/suspicious.jpg",
            original_filename="suspicious.jpg",
        )
        observation = AnimalObservationFactory(mediafile=suspicious_mediafile, identity=self.current_identity)
        result = IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.workgroup,
            status="done",
            suggestions=[
                {
                    "suspicious_mediafile_id": suspicious_mediafile.id,
                    "current_identity_id": self.current_identity.id,
                    "suggestions": [
                        {
                            "identity_id": self.suggested_identity.id,
                            "mediafile_id": suspicious_mediafile.id,
                            "score": 0.9,
                        }
                    ],
                }
            ],
        )

        response = self.client.post(
            reverse("caidapp:accept_identification_outlier_suggestion"),
            {
                "suspicious_mediafile_id": suspicious_mediafile.id,
                "suggested_identity_id": self.suggested_identity.id,
                "result_id": result.id,
                "next": reverse("caidapp:identification_outlier_suggestions_result", args=[result.id]),
            },
        )

        self.assertEqual(response.status_code, 302)
        observation.refresh_from_db()
        result.refresh_from_db()
        self.assertEqual(observation.identity, self.suggested_identity)
        self.assertEqual(result.suggestions, [])

    def test_accepts_explicit_box_and_rejects_changed_sibling(self):
        """Accept the selected observation box while rejecting the result for a changed sibling."""
        media = MediaFile.objects.create(parent=self.archive, media_type="image", image_file="images/suspicious.jpg")
        first = AnimalObservationFactory(mediafile=media, identity=self.current_identity)
        second = AnimalObservationFactory(mediafile=media, identity=self.current_identity)
        media.refresh_from_db()
        result = IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.workgroup,
            status="done",
            suggestions=[
                {
                    "observation_id": observation.pk,
                    "suspicious_mediafile_id": media.pk,
                    "current_identity_id": self.current_identity.pk,
                    "input_version": input_version(observation, media),
                    "suggestions": [{"identity_id": self.suggested_identity.pk, "mediafile_id": media.pk}],
                }
                for observation in (first, second)
            ],
        )
        url = reverse("caidapp:accept_identification_outlier_suggestion")
        data = {"result_id": result.pk, "suggested_identity_id": self.suggested_identity.pk}
        self.assertEqual(self.client.post(url, {**data, "observation_id": first.pk}).status_code, 302)
        second.bbox_x_center = 0.4
        second.save(update_fields=["bbox_x_center"])
        self.assertEqual(self.client.post(url, {**data, "observation_id": second.pk}).status_code, 302)
        first.refresh_from_db()
        second.refresh_from_db()
        result.refresh_from_db()
        self.assertEqual(first.identity_id, self.suggested_identity.pk)
        self.assertEqual(second.identity_id, self.current_identity.pk)
        self.assertEqual([row["observation_id"] for row in result.suggestions], [second.pk])


class IdentificationOutlierStaffAccessTest(TestCase):
    def setUp(self):
        """Authenticate a non-staff workgroup admin for outlier authorization checks."""
        self.caiduser = CaidUserFactory(admin=True)
        self.client.force_login(self.caiduser.user)

    def test_workgroup_admin_without_staff_cannot_access_outlier_actions(self):
        """Hide outlier controls and deny outlier endpoints to workgroup admins without staff access."""
        response = self.client.get(reverse("caidapp:dash_identities"))
        self.assertNotContains(response, "Outlier detection in assigned identities")
        self.assertNotContains(response, "Show ID outliers")

        self.assertEqual(self.client.get(reverse("caidapp:run_identification_outlier_detection")).status_code, 403)
        self.assertEqual(self.client.get(reverse("caidapp:identification_outlier_suggestions")).status_code, 403)
        self.assertEqual(
            self.client.post(reverse("caidapp:accept_identification_outlier_suggestion")).status_code,
            403,
        )

    @patch("caidapp.views.tasks.run_identification_outlier_detection_for_workgroup")
    def test_staff_can_see_and_run_outlier_actions(self, run_detection):
        """Allow staff to view and launch outlier detection without requiring workgroup admin status."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])
        self.caiduser.user.is_staff = True
        self.caiduser.user.save(update_fields=["is_staff"])
        result = IdentificationOutlierSuggestionResult.objects.create(
            workgroup=self.caiduser.workgroup,
            status="processing",
            suggestions=[],
        )
        run_detection.return_value = (result, None)

        response = self.client.get(reverse("caidapp:dash_identities"))
        self.assertNotContains(response, "Outlier detection in assigned identities")
        self.assertNotContains(response, "Show ID outliers")
        self.assertContains(self.client.get(reverse("caidapp:data_cleaning")), "Identity outliers")
        self.assertEqual(self.client.get(reverse("caidapp:identification_outlier_suggestions")).status_code, 200)

        run_url = reverse("caidapp:run_identification_outlier_detection")
        self.assertEqual(self.client.get(run_url).status_code, 405)
        run_detection.assert_not_called()
        response = self.client.post(run_url)
        self.assertRedirects(
            response,
            reverse("caidapp:identification_outlier_suggestions_result", args=[result.id]),
            fetch_redirect_response=False,
        )
        run_detection.assert_called_once_with(self.caiduser.workgroup, method="average", gallery="all_identified")
