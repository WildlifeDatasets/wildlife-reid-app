import json
from unittest.mock import MagicMock, patch
from urllib.parse import urlencode

from caidapp import tasks, views
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from django.test import TestCase, override_settings
from django.urls import reverse


class IdentityCodeSuggestionsViewTest(TestCase):
    def setUp(self):
        """Authenticate an admin whose workgroup extracts identity codes with a custom regex."""
        self.caiduser = CaidUserFactory(admin=True)
        self.workgroup = self.caiduser.workgroup
        self.workgroup.identity_code_regex = r"B\d+"
        self.workgroup.save()
        self.client.force_login(self.caiduser.user)

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_view_filters_suggestions_by_workgroup_regex(self, _worker_available_mock):
        """Show matching identity names only from the current workgroup."""
        matching = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel")
        non_matching = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="NoCode Identity")
        other_workgroup = IndividualIdentityFactory(name="B610 Fernet")

        response = self.client.get(reverse("caidapp:show_identity_code_suggestions"))

        self.assertEqual(response.status_code, 200)
        identities = response.context["identities"]
        self.assertEqual([identity.id for identity in identities], [matching.id])
        self.assertContains(response, "B75 Cumel")
        self.assertNotContains(response, non_matching.name)
        self.assertNotContains(response, other_workgroup.name)

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_view_uses_custom_workgroup_regex(self, _worker_available_mock):
        """Use the workgroup's custom two-letter code pattern when generating suggestions."""
        self.workgroup.identity_code_regex = r"[A-Z]{2}\d{2}"
        self.workgroup.save()
        matching = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="AB12 Kira")
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel")

        response = self.client.get(reverse("caidapp:show_identity_code_suggestions"))

        self.assertEqual(response.status_code, 200)
        identities = response.context["identities"]
        self.assertEqual([identity.id for identity in identities], [matching.id])
        self.assertContains(response, "AB12 Kira")
        self.assertContains(response, self.workgroup.identity_code_regex)

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_view_renders_bulk_selection_controls(self, _worker_available_mock):
        """Render selection controls, an apply action, and the identity's media-file count."""
        matching = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel")
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=mediafile, identity=matching)

        response = self.client.get(reverse("caidapp:show_identity_code_suggestions"))

        self.assertContains(response, 'id="select-all-identities"')
        self.assertContains(response, 'name="identity_ids"')
        self.assertContains(response, f'value="{matching.id}"')
        self.assertContains(response, "Apply to selected")
        self.assertContains(response, "1 media file")

    def test_bulk_apply_updates_only_selected_identities(self):
        """Apply extracted codes only to selected identities and retain the former code in notes."""
        selected = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel", code="old-selected")
        not_selected = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B90 Kira", code="old-other")

        response = self.client.post(
            reverse("caidapp:apply_selected_identity_code_suggestions"),
            {"identity_ids": [str(selected.id)]},
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        selected.refresh_from_db()
        not_selected.refresh_from_db()
        self.assertEqual(selected.code, "B75")
        self.assertEqual(selected.name, "Cumel")
        self.assertIn("former code: old-selected", selected.note)
        self.assertEqual(not_selected.code, "old-other")
        self.assertEqual(not_selected.name, "B90 Kira")
        messages = list(response.context["messages"])
        self.assertTrue(any("Applied code suggestions to 1 identity." in str(message) for message in messages))

    def test_single_apply_requires_post_and_keeps_review_page(self):
        """A legacy apply link cannot mutate an identity until the user submits it."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel", code="old")
        url = reverse("caidapp:apply_identity_code_suggestion", args=[identity.pk])
        self.assertEqual(self.client.get(url).status_code, 302)
        identity.refresh_from_db()
        self.assertEqual(identity.code, "old")
        return_url = reverse("caidapp:show_identity_code_suggestions") + "?page=2"
        response = self.client.post(url, {"next": return_url})
        self.assertRedirects(response, return_url, fetch_redirect_response=False)
        identity.refresh_from_db()
        self.assertEqual((identity.name, identity.code), ("Cumel", "B75"))

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_reviewed_snapshot_rejects_stale_suggestion(self, _worker_available_mock):
        """A change made since rendering the page must be reviewed again."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel", code="old")
        page = self.client.get(reverse("caidapp:show_identity_code_suggestions"))
        snapshot = page.context["identities"][0].suggestion_snapshot
        identity.name = "B90 Cumel"
        identity.save(update_fields=["name"])
        response = self.client.post(
            reverse("caidapp:apply_selected_identity_code_suggestions"),
            {"identity_ids": [identity.pk], f"expected_{identity.pk}": snapshot},
        )
        self.assertEqual(response.status_code, 302)
        identity.refresh_from_db()
        self.assertEqual((identity.name, identity.code), ("B90 Cumel", "old"))

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_code_only_name_is_retained_and_suggestion_disappears_after_apply(self, _worker_available_mock):
        """Keep a required name when the code is the entire identity name."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75", code=None)
        url = reverse("caidapp:show_identity_code_suggestions")
        page = self.client.get(url)
        self.assertContains(page, "Name retained")
        self.assertEqual(page.context["identities"][0].suggested_name, "B75")
        self.client.post(reverse("caidapp:apply_identity_code_suggestion", args=[identity.pk]))
        identity.refresh_from_db()
        self.assertEqual((identity.name, identity.code), ("B75", "B75"))
        self.assertEqual(list(self.client.get(url).context["identities"]), [])

    @patch("caidapp.tasks.compute_identity_code_suggestions_task.update_state")
    def test_worker_and_synchronous_scan_agree_on_applicable_codes(self, _update_state_mock):
        """A code-only identity already using its code no longer needs review."""
        matching = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel", code="B75")
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B90", code="B90")
        other = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B105")
        worker_result = tasks.compute_identity_code_suggestions_task.run(self.workgroup.pk)
        synchronous = views._compute_identity_code_suggestions_sync(self.workgroup)
        self.assertEqual(worker_result["suggestion_ids"], [matching.pk, other.pk])
        self.assertEqual([identity.pk for identity in synchronous], worker_result["suggestion_ids"])

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_observer_can_view_cached_suggestions_but_cannot_apply(self, _worker_available_mock):
        """Reviewers without identity edit access must have read-only controls."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel")
        self.client.get(reverse("caidapp:show_identity_code_suggestions"))
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save()
        page = self.client.get(reverse("caidapp:show_identity_code_suggestions"))
        self.assertContains(page, identity.name)
        self.assertNotContains(page, "Apply to selected")
        self.assertEqual(
            self.client.post(reverse("caidapp:apply_identity_code_suggestion", args=[identity.pk])).status_code, 403
        )

    @patch("caidapp.views._celery_worker_available", return_value=False)
    def test_suggestions_paginate_by_two_hundred_without_regenerating(self, _worker_available_mock):
        """Page synchronous and cached suggestions in stable groups of 200 without losing entries."""
        identities = IndividualIdentityFactory.build_batch(401, owner_workgroup=self.workgroup, name="B75 Cumel")
        type(identities[0]).objects.bulk_create(identities)
        url = reverse("caidapp:show_identity_code_suggestions")
        with patch(
            "caidapp.views._compute_identity_code_suggestions_sync", wraps=views._compute_identity_code_suggestions_sync
        ) as compute:
            first = self.client.get(url)
            second = self.client.get(url, {"page": 2})
            third = self.client.get(url, {"page": 3})
            invalid = self.client.get(url, {"page": "invalid"})
            beyond_last = self.client.get(url, {"page": 999})

        compute.assert_called_once_with(self.workgroup)
        self.assertEqual([len(page.context["identities"]) for page in (first, second, third)], [200, 200, 1])
        actual_ids = [identity.id for page in (first, second, third) for identity in page.context["identities"]]
        self.assertCountEqual(actual_ids, [identity.id for identity in identities])
        self.assertEqual(invalid.context["page_obj"].number, 1)
        self.assertEqual(beyond_last.context["page_obj"].number, 3)
        self.assertContains(first, "of 401 suggestions.")
        self.assertContains(first, "Select all on this page")
        self.assertContains(second, 'href="?page=3"')
        self.assertContains(second, 'href="?page=1"')
        for page in (first, second, third):
            self.assertContains(page, 'name="identity_ids"', count=len(page.context["identities"]))

    @override_settings(DATA_UPLOAD_MAX_NUMBER_FIELDS=1000)
    def test_bulk_apply_compact_selection_exceeds_a_thousand_identities(self):
        """Apply more than a thousand codes using one field while preserving workgroup isolation."""
        identities = IndividualIdentityFactory.build_batch(1001, owner_workgroup=self.workgroup, name="B75 Cumel")
        identity_model = type(identities[0])
        identity_model.objects.bulk_create(identities)
        other = IndividualIdentityFactory(name="B90 Other", code="unchanged")
        selected_ids = [str(identity.pk) for identity in identities] + [str(other.pk), str(identities[0].pk)]

        response = self.client.post(
            reverse("caidapp:apply_selected_identity_code_suggestions"),
            urlencode({"identity_ids_json": json.dumps(selected_ids)}),
            content_type="application/x-www-form-urlencoded",
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(identity_model.objects.filter(owner_workgroup=self.workgroup, code="B75").count(), 1001)
        other.refresh_from_db()
        self.assertEqual(other.code, "unchanged")
        identities[0].refresh_from_db()
        self.assertEqual(identities[0].note.count("former code:"), 1)

    def test_bulk_apply_rejects_invalid_compact_selection_before_changing_codes(self):
        """Reject malformed JSON and invalid IDs without partially applying valid entries."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel", code="original")
        for payload in ("broken", "null", "{}", json.dumps([identity.pk, "invalid"]), "[true]", "[-1]"):
            with self.subTest(payload=payload):
                response = self.client.post(
                    reverse("caidapp:apply_selected_identity_code_suggestions"), {"identity_ids_json": payload}
                )
                self.assertEqual(response.status_code, 302)
                identity.refresh_from_db()
                self.assertEqual(identity.code, "original")

    @patch("caidapp.views.tasks.compute_identity_code_suggestions_task.delay")
    @patch("caidapp.views._celery_worker_available")
    def test_view_starts_background_job_when_worker_is_available(self, worker_available_mock, delay_mock):
        """Queue code suggestions when a worker is available and retain the task ID in the session."""
        worker_available_mock.return_value = True
        delay_mock.return_value = MagicMock(id="job-123")

        response = self.client.get(reverse("caidapp:show_identity_code_suggestions"))

        self.assertEqual(response.status_code, 200)
        delay_mock.assert_called_once_with(self.workgroup.id)
        session = self.client.session
        self.assertEqual(session["identity_code_suggestions_job_id"], "job-123")
        self.assertContains(response, "Generating suggestions")
        self.assertContains(response, "Cancel generation")
        self.assertContains(response, reverse("caidapp:cancel_identity_code_suggestions"))

    @patch("caidapp.views._celery_worker_available", return_value=True)
    @patch("caidapp.views.AsyncResult")
    def test_status_endpoint_returns_progress_meta(self, async_result_mock, _worker_available_mock):
        """Return the running code-suggestion job's counters and message as progress metadata."""
        session = self.client.session
        session["identity_code_suggestions_job_id"] = "job-123"
        session.save()

        result = MagicMock()
        result.state = "PROGRESS"
        result.info = {"current": 25, "total": 100, "matches": 7, "message": "Checked 25 of 100 identities."}
        async_result_mock.return_value = result

        response = self.client.get(reverse("caidapp:identity_code_suggestions_status"))

        self.assertEqual(response.status_code, 200)
        self.assertJSONEqual(
            response.content,
            {
                "status": "progress",
                "progress": {
                    "current": 25,
                    "total": 100,
                    "matches": 7,
                    "message": "Checked 25 of 100 identities.",
                },
                "redirect_url": "",
            },
        )

    @patch("caidapp.views.current_app.control.revoke")
    def test_cancel_view_revokes_running_job(self, revoke_mock):
        """Revoke the running code-suggestion task and remove its session reference."""
        session = self.client.session
        session["identity_code_suggestions_job_id"] = "job-123"
        session.save()

        response = self.client.post(reverse("caidapp:cancel_identity_code_suggestions"))

        self.assertEqual(response.status_code, 302)
        revoke_mock.assert_called_once_with("job-123", terminate=True)
        self.assertNotIn("identity_code_suggestions_job_id", self.client.session)
        with patch("caidapp.views._start_identity_code_suggestions") as start_mock:
            response = self.client.get(reverse("caidapp:show_identity_code_suggestions"))
        self.assertContains(response, "Suggestion generation is paused.")
        start_mock.assert_not_called()

    @patch("caidapp.views._compute_identity_code_suggestions_sync")
    @patch("caidapp.views._celery_worker_available", return_value=False)
    @patch("caidapp.views.AsyncResult")
    def test_view_recovers_from_stale_job_when_worker_is_missing(
        self,
        async_result_mock,
        _worker_available_mock,
        compute_sync_mock,
    ):
        """Recover a stale background job by computing suggestions synchronously when no worker is available."""
        matching = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="B75 Cumel")
        compute_sync_mock.side_effect = lambda workgroup: [matching]
        session = self.client.session
        session["identity_code_suggestions_job_id"] = "stale-job"
        session["identity_code_suggestions_started_at"] = "2026-06-22T12:00:00+00:00"
        session.save()

        result = MagicMock()
        result.state = "PENDING"
        result.info = {}
        async_result_mock.return_value = result

        response = self.client.get(reverse("caidapp:show_identity_code_suggestions"))

        self.assertEqual(response.status_code, 200)
        compute_sync_mock.assert_called_once()
        self.assertContains(response, "B75 Cumel")
        self.assertNotIn("identity_code_suggestions_job_id", self.client.session)
