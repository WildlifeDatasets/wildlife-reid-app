from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

from caidapp import views
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from caidapp.app_tests.merge_helpers import post_reviewed_merge
from caidapp.model_extra import best_identity_merge_candidate, compute_identity_suggestions
from caidapp.models import IndividualIdentity, MergeIdentitySuggestionExclusion, MergeIdentitySuggestionResult
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone


class MergeIdentitySuggestionsComputationTest(TestCase):
    def setUp(self):
        """Prepare a workgroup for merge candidate computation."""
        self.caiduser = CaidUserFactory(admin=True)
        self.workgroup = self.caiduser.workgroup

    def test_compute_identity_suggestions_ignores_empty_codes(self):
        """Avoid generating merge pairs from identities whose codes are empty."""
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="VeryLongDifferentIdentityNameAlpha", code=None)
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Ox", code=None)

        result_id = compute_identity_suggestions(self.workgroup.id)
        result = MergeIdentitySuggestionResult.objects.get(id=result_id)

        self.assertEqual(result.suggestions, [])

    def test_compute_identity_suggestions_matches_same_non_empty_code(self):
        """Suggest a zero-distance merge for identities sharing a non-empty code."""
        first = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Alpha Identity", code="B75")
        second = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Omega Identity", code="B75")

        result_id = compute_identity_suggestions(self.workgroup.id)
        result = MergeIdentitySuggestionResult.objects.get(id=result_id)

        self.assertEqual(len(result.suggestions), 1)
        identity_a_id, identity_b_id, distance = result.suggestions[0]
        self.assertEqual({identity_a_id, identity_b_id}, {first.id, second.id})
        self.assertEqual(distance, 0)

    def test_compute_identity_suggestions_skips_different_non_empty_codes(self):
        """Reject merge suggestions for identities with different non-empty codes."""
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara juvenile", code="B101")
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara juvenile", code="B102")

        result_id = compute_identity_suggestions(self.workgroup.id)

        self.assertEqual(MergeIdentitySuggestionResult.objects.get(id=result_id).suggestions, [])

    def test_compute_identity_suggestions_skips_different_juvenile_tokens(self):
        """Keep distinct juvenile name tokens from becoming merge suggestions."""
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara_juv.22-1", code=None)
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara_juv.22-2", code=None)
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara_juv.23-1", code=None)

        result_id = compute_identity_suggestions(self.workgroup.id)

        self.assertEqual(MergeIdentitySuggestionResult.objects.get(id=result_id).suggestions, [])

    def test_compute_identity_suggestions_allows_matching_juvenile_tokens(self):
        """Allow a merge suggestion when juvenile distinguishing tokens agree."""
        first = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara_juv.22-1 L", code=None)
        second = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara_juv.22-1 R", code=None)

        result_id = compute_identity_suggestions(self.workgroup.id)
        suggestions = MergeIdentitySuggestionResult.objects.get(id=result_id).suggestions

        self.assertEqual(len(suggestions), 1)
        self.assertEqual({suggestions[0][0], suggestions[0][1]}, {first.id, second.id})

    def test_compute_identity_suggestions_uses_workgroup_distinguishing_regex(self):
        """Use the configured distinguishing regex to exclude incompatible merge candidates."""
        self.workgroup.identity_merge_distinguishing_regex = r"animal-(\d+)"
        self.workgroup.save(update_fields=["identity_merge_distinguishing_regex"])
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara animal-1", code=None)
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Sara animal-2", code=None)

        result_id = compute_identity_suggestions(self.workgroup.id)

        self.assertEqual(MergeIdentitySuggestionResult.objects.get(id=result_id).suggestions, [])

    def test_compute_identity_suggestions_skips_persistently_excluded_pair(self):
        """Honor a persisted exclusion when computing merge suggestions."""
        first = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Similar identity", code=None)
        second = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Similar identities", code=None)
        identity_a_id, identity_b_id = sorted((first.id, second.id))
        MergeIdentitySuggestionExclusion.objects.create(
            workgroup=self.workgroup,
            identity_a_id=identity_a_id,
            identity_b_id=identity_b_id,
        )

        result_id = compute_identity_suggestions(self.workgroup.id)

        self.assertEqual(MergeIdentitySuggestionResult.objects.get(id=result_id).suggestions, [])

    def test_compute_identity_suggestions_reports_pair_progress(self):
        """Report pair-comparison progress through the final current and total counters."""
        for name in ["Alpha", "Bravo", "Charlie"]:
            IndividualIdentityFactory(owner_workgroup=self.workgroup, name=name)
        progress_updates = []

        compute_identity_suggestions(self.workgroup.id, progress_callback=lambda **data: progress_updates.append(data))

        self.assertGreaterEqual(len(progress_updates), 2)
        self.assertEqual(progress_updates[0]["total"], 3)
        self.assertEqual(progress_updates[-1]["current"], 3)
        self.assertEqual(progress_updates[-1]["total"], 3)

    def test_best_identity_merge_candidate_uses_fuzzy_name_similarity(self):
        """Choose the closest identity name using fuzzy similarity."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Marta 12")
        closest = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Márta 12 L")
        IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Completely different")

        candidate = best_identity_merge_candidate(
            identity,
            IndividualIdentity.objects.filter(owner_workgroup=self.workgroup).exclude(pk=identity.pk),
        )

        self.assertEqual(candidate, closest)


class MergeIdentitySuggestionsViewTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup admin for merge suggestion UI tests."""
        self.caiduser = CaidUserFactory(admin=True)
        self.client.force_login(self.caiduser.user)

    def test_workgroup_settings_has_chatgpt_regex_consultation_link(self):
        """Include consultation constraints and preserve the exact prompt in the ChatGPT URL."""
        response = self.client.get(reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Ask ChatGPT")
        prompt = response.context["identity_merge_regex_chatgpt_prompt"]
        self.assertIn("BEFORE calculating Levenshtein distance", prompt)
        self.assertIn("First consult me", prompt)
        self.assertIn("in the language used by the user", prompt)
        self.assertIn("no quotation marks", prompt)
        self.assertIn("no Python r prefix", prompt)
        url_prompt = parse_qs(urlparse(response.context["identity_merge_regex_chatgpt_url"]).query)["q"][0]
        self.assertEqual(url_prompt, prompt)

    @patch("caidapp.views.tasks.refresh_identities_suggestions_task.delay")
    @patch("caidapp.views._celery_worker_available", return_value=True)
    def test_suggest_merge_identities_starts_generation_when_missing(self, _worker_mock, delay_mock):
        """Launch a merge-suggestion job when no existing result or job is available."""
        delay_mock.return_value = MagicMock(id="job-123")

        response = self.client.get(reverse("caidapp:suggest_merge_identities"))

        self.assertEqual(response.status_code, 200)
        delay_mock.assert_called_once_with(self.caiduser.workgroup.id, 100)
        self.assertEqual(self.client.session["refresh_job_id"], "job-123")
        self.assertContains(response, "Generating merge suggestions")
        self.assertContains(response, "Cancel generation")

    @patch("caidapp.views.compute_identity_suggestions")
    @patch("caidapp.views.current_app.control.inspect")
    def test_refresh_identities_suggestions_falls_back_to_sync_without_worker(self, inspect_mock, compute_mock):
        """Compute merge suggestions synchronously and store the result when no worker is available."""
        inspect_instance = MagicMock()
        inspect_instance.stats.return_value = None
        inspect_mock.return_value = inspect_instance
        compute_mock.return_value = 123

        request = self.client.request().wsgi_request
        request.user = self.caiduser.user
        request.session = self.client.session

        result_id = views.refresh_identities_suggestions(request)

        self.assertEqual(result_id, 123)
        compute_mock.assert_called_once_with(self.caiduser.workgroup.id, 100)
        self.assertEqual(request.session["refresh_result_id"], 123)
        self.assertNotIn("refresh_job_id", request.session)

    def test_suggest_merge_identities_renders_bulk_selection_controls(self):
        """Render bulk selection, exclusion, reverse merge, and selected-media links for suggestions."""
        first = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha", code="B75")
        second = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Omega", code="B75")
        first_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        second_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        AnimalObservationFactory(mediafile=first_mediafile, identity=first)
        AnimalObservationFactory(mediafile=second_mediafile, identity=second)
        result = MergeIdentitySuggestionResult.objects.create(
            workgroup=self.caiduser.workgroup,
            suggestions=[[first.id, second.id, 0]],
        )

        session = self.client.session
        session["refresh_result_id"] = result.id
        session.save()

        response = self.client.get(reverse("caidapp:suggest_merge_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="select-all-merge-suggestions"')
        self.assertContains(response, 'id="select-distance-zero-merge-suggestions"')
        self.assertContains(response, 'data-distance="0"')
        self.assertContains(response, "Never suggest")
        self.assertContains(response, "1 media file")
        self.assertContains(response, "Merge reverse")
        self.assertContains(
            response,
            reverse("caidapp:merge_identities_no_preview", args=[second.id, first.id]),
        )
        self.assertContains(response, f"from_mediafile_id={first_mediafile.id}")
        self.assertContains(response, f"to_mediafile_id={second_mediafile.id}")

    def test_select_second_identity_for_merge_renders_cover_mediafile(self):
        """Show the chosen identity's cover media file on the second-identity selection page."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        AnimalObservationFactory(mediafile=mediafile, identity=identity, identity_is_representative=True)

        response = self.client.get(reverse("caidapp:merge_identities", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["mediafile"], mediafile)

    def test_select_second_identity_preserves_direction_and_return_url(self):
        """The selected identity is the survivor, and the originating page is retained."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Source")
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Target")
        return_url = reverse("caidapp:individual_identity_detail", args=[source.pk])
        response = self.client.post(
            reverse("caidapp:merge_identities", args=[source.pk]),
            {"identity": target.pk, "next": return_url},
        )
        self.assertEqual(response.status_code, 302)
        destination = urlparse(response.url)
        self.assertEqual(destination.path, reverse("caidapp:merge_identities", args=[source.pk, target.pk]))
        self.assertEqual(parse_qs(destination.query)["next"], [return_url])

    def test_direct_merge_requires_post_and_preserves_survivor(self):
        """Legacy direct links open the preview; an explicit POST performs the merge."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Source")
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Target", code=None)
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        observation = AnimalObservationFactory(mediafile=mediafile, identity=source)
        url = reverse("caidapp:merge_identities_no_preview", args=[source.pk, target.pk])
        response = self.client.get(url)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(urlparse(response.url).path, reverse("caidapp:merge_identities", args=[source.pk, target.pk]))
        self.assertTrue(IndividualIdentity.objects.filter(pk=source.pk).exists())
        response = self.client.post(url, {"next": reverse("caidapp:suggest_merge_identities")})
        self.assertEqual(response.status_code, 302)
        self.assertFalse(IndividualIdentity.objects.filter(pk=source.pk).exists())
        observation.refresh_from_db()
        target.refresh_from_db()
        self.assertEqual(observation.identity_id, target.pk)
        self.assertIsNone(target.code)

    def test_merge_from_source_detail_returns_to_surviving_identity(self):
        """Do not redirect back to an identity removed by the merge."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Source")
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Target")
        source_detail = reverse("caidapp:individual_identity_detail", args=[source.pk])
        target_detail = reverse("caidapp:individual_identity_detail", args=[target.pk])
        response = post_reviewed_merge(
            self.client,
            reverse("caidapp:merge_identities", args=[source.pk, target.pk]),
            {"name": "Target", "sex": "U", "coat_type": "U", "next": source_detail},
        )
        self.assertRedirects(response, target_detail)
        self.assertFalse(IndividualIdentity.objects.filter(pk=source.pk).exists())

    def test_merge_preview_shows_direction_and_requested_mediafiles(self):
        """Show merge direction and requested media files and swap them consistently when reversing."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Source", code="SRC")
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Target", code="DST")
        source_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        target_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        AnimalObservationFactory(mediafile=source_mediafile, identity=source)
        AnimalObservationFactory(mediafile=target_mediafile, identity=target)

        url = reverse("caidapp:merge_identities", args=[source.id, target.id])
        response = self.client.get(
            url,
            {
                "from_mediafile_id": source_mediafile.id,
                "to_mediafile_id": target_mediafile.id,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Merge from")
        self.assertContains(response, "Keep as")
        self.assertContains(response, "Swap direction")
        self.assertContains(
            response,
            f'{reverse("caidapp:comparison")}?a_kind=identity&amp;a_id={source.id}'
            f"&amp;b_kind=identity&amp;b_id={target.id}",
        )
        self.assertEqual(response.context["from_mediafiles"][0], source_mediafile)
        self.assertEqual(response.context["to_mediafiles"][0], target_mediafile)
        self.assertEqual(response.context["form"].initial["name"], "Target")
        swapped = urlparse(response.context["swap_url"])
        self.assertEqual(swapped.path, reverse("caidapp:merge_identities", args=[target.id, source.id]))
        swap_query = parse_qs(swapped.query)
        self.assertEqual(swap_query["from_mediafile_id"], [str(target_mediafile.id)])
        self.assertEqual(swap_query["to_mediafile_id"], [str(source_mediafile.id)])

        reversed_response = self.client.get(response.context["swap_url"])
        self.assertEqual(reversed_response.context["form"].initial["name"], "Source")
        self.assertEqual(reversed_response.context["form"].initial["code"], "")

    def test_merge_preview_ignores_mediafile_from_other_identity(self):
        """Ignore a requested preview media file that belongs to a different identity."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        source_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        target_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        AnimalObservationFactory(mediafile=source_mediafile, identity=source)
        AnimalObservationFactory(mediafile=target_mediafile, identity=target)

        response = self.client.get(
            reverse("caidapp:merge_identities", args=[source.id, target.id]),
            {"from_mediafile_id": target_mediafile.id, "to_mediafile_id": "invalid"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["from_mediafiles"][0], source_mediafile)
        self.assertEqual(response.context["to_mediafiles"][0], target_mediafile)

    def test_invalid_merge_form_keeps_direction_and_errors(self):
        """Retain source, target, and validation errors when the merge form is invalid."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Source")
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Target")

        response = post_reviewed_merge(
            self.client,
            reverse("caidapp:merge_identities", args=[source.id, target.id]),
            {"name": "", "sex": "U", "coat_type": "U"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["individual_from"], source)
        self.assertEqual(response.context["individual_to"], target)
        self.assertIn("name", response.context["form"].errors)
        self.assertTrue(IndividualIdentity.objects.filter(pk=source.pk).exists())

    def test_merge_returns_to_suggestions_after_swap_and_invalid_submission(self):
        """Keep the originating suggestions page through swapping, validation errors, and a successful merge."""
        source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Source")
        target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Target")
        return_url = reverse("caidapp:similar_identity_pairs") + "?page=2"
        preview = self.client.get(
            reverse("caidapp:merge_identities", args=[source.pk, target.pk]), {"next": return_url}
        )
        swapped = self.client.get(preview.context["swap_url"])
        self.assertEqual(swapped.context["cancel_button_url"], return_url)
        merge_url = reverse("caidapp:merge_identities", args=[target.pk, source.pk])
        invalid = post_reviewed_merge(self.client, merge_url, {"name": "", "next": swapped.context["return_url"]})
        self.assertEqual(invalid.status_code, 200)
        self.assertEqual(invalid.context["return_url"], return_url)

        response = post_reviewed_merge(
            self.client,
            merge_url,
            {"name": "Merged", "sex": "U", "coat_type": "U", "next": invalid.context["return_url"]},
        )

        self.assertRedirects(response, return_url, fetch_redirect_response=False)
        self.assertFalse(IndividualIdentity.objects.filter(pk=target.pk).exists())

    def test_merge_uses_identity_list_when_return_url_is_missing_or_external(self):
        """Fall back to the identity list without allowing redirects to an external host or the submitted form."""
        for next_url in (None, "https://example.org/outside"):
            with self.subTest(next_url=next_url):
                source = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
                target = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
                merge_url = reverse("caidapp:merge_identities", args=[source.pk, target.pk])
                data = {"name": "Merged", "sex": "U", "coat_type": "U"}
                if next_url:
                    data["next"] = next_url

                response = post_reviewed_merge(
                    self.client, merge_url, data, HTTP_REFERER="http://testserver" + merge_url
                )

                self.assertRedirects(response, reverse("caidapp:individual_identities"), fetch_redirect_response=False)

    def test_select_second_identity_for_merge_prefills_best_fuzzy_match_and_enables_select2(self):
        """Prefill the closest fuzzy candidate and enable searchable identity selection."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Marta 12")
        closest = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Márta 12 L")
        IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Completely different")

        response = self.client.get(reverse("caidapp:merge_identities", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["form"].initial["identity"], closest)
        self.assertContains(response, "js-searchable-select")
        self.assertContains(response, "select2.full.js")

    def test_identity_detail_has_merge_action(self):
        """Offer an identity detail action that opens the merge selection workflow."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)

        response = self.client.get(reverse("caidapp:individual_identity_update", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Merge with another identity")
        self.assertContains(response, reverse("caidapp:merge_identities", args=[identity.id]))

    def test_excluding_suggestion_persists_pair_and_hides_existing_result(self):
        """Persist the excluded identity pair and hide it from already saved suggestions."""
        first = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Sara_juv.22-1")
        second = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Sara_juv.22-2")
        result = MergeIdentitySuggestionResult.objects.create(
            workgroup=self.caiduser.workgroup,
            suggestions=[[first.id, second.id, 1]],
        )
        session = self.client.session
        session["refresh_result_id"] = result.id
        session.save()

        response = self.client.post(
            reverse("caidapp:exclude_merge_identity_suggestion"),
            {"excluded_suggestion": f"{second.id}|{first.id}"},
        )

        self.assertEqual(response.status_code, 302)
        identity_a_id, identity_b_id = sorted((first.id, second.id))
        self.assertTrue(
            MergeIdentitySuggestionExclusion.objects.filter(
                workgroup=self.caiduser.workgroup,
                identity_a_id=identity_a_id,
                identity_b_id=identity_b_id,
            ).exists()
        )
        response = self.client.get(reverse("caidapp:suggest_merge_identities"))
        self.assertNotContains(response, f'value="{first.id}|{second.id}"')

    def test_suggestions_are_paginated_without_recomputation(self):
        """Paginate 205 saved suggestions in batches of 100 without recomputing candidates."""
        first = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        second = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        result = MergeIdentitySuggestionResult.objects.create(
            workgroup=self.caiduser.workgroup,
            suggestions=[[first.id, second.id, distance] for distance in range(205)],
        )
        session = self.client.session
        session["refresh_result_id"] = result.id
        session.save()

        with patch("caidapp.views.refresh_identities_suggestions") as refresh_mock:
            response = self.client.get(reverse("caidapp:suggest_merge_identities"), {"page": 2})

        self.assertEqual(response.status_code, 200)
        refresh_mock.assert_not_called()
        self.assertEqual(response.context["page_obj"].number, 2)
        self.assertEqual(response.context["page_obj"].paginator.count, 205)
        self.assertEqual(len(response.context["suggestions"]), 100)
        self.assertContains(response, "Showing 101-200 of 205 saved suggestions.")
        self.assertContains(response, "?page=3")

    @patch("caidapp.views._celery_worker_available", return_value=True)
    @patch("caidapp.views.AsyncResult")
    def test_status_endpoint_returns_progress(self, async_result_mock, _worker_mock):
        """Return the merge worker's running progress through the status endpoint."""
        session = self.client.session
        session["refresh_job_id"] = "job-123"
        session.save()
        result = MagicMock()
        result.state = "PROGRESS"
        result.info = {
            "current": 20,
            "total": 50,
            "suggestions_count": 7,
            "message": "Compared 20 of 50 identities.",
        }
        async_result_mock.return_value = result

        response = self.client.get(reverse("caidapp:merge_identity_suggestions_status"))

        self.assertEqual(response.status_code, 200)
        self.assertJSONEqual(
            response.content,
            {
                "status": "progress",
                "progress": result.info,
                "redirect_url": "",
            },
        )

    @patch("caidapp.views.current_app.control.revoke")
    def test_cancel_view_revokes_running_job(self, revoke_mock):
        """Revoke a merge-generation task and clear its session ID on cancellation."""
        session = self.client.session
        session["refresh_job_id"] = "job-123"
        session.save()

        response = self.client.post(reverse("caidapp:cancel_merge_identity_suggestions"))

        self.assertEqual(response.status_code, 302)
        revoke_mock.assert_called_once_with("job-123", terminate=True)
        self.assertNotIn("refresh_job_id", self.client.session)
        with patch("caidapp.views.refresh_identities_suggestions") as refresh_mock:
            response = self.client.get(reverse("caidapp:suggest_merge_identities"))
        self.assertContains(response, "No suggestions available.")
        refresh_mock.assert_not_called()

    @patch("caidapp.views._celery_worker_available", return_value=False)
    @patch("caidapp.views.AsyncResult")
    def test_view_recovers_from_stale_job_without_worker(self, async_result_mock, _worker_mock):
        """Recover stale merge generation synchronously when the worker is absent."""
        session = self.client.session
        session["refresh_job_id"] = "stale-job"
        session["refresh_job_started_at"] = "2026-06-22T12:00:00+00:00"
        session.save()
        stale_result = MagicMock()
        stale_result.state = "PENDING"
        stale_result.info = {}
        async_result_mock.return_value = stale_result

        with patch("caidapp.views.compute_identity_suggestions", return_value=123) as compute_mock:
            response = self.client.get(reverse("caidapp:suggest_merge_identities"))

        self.assertEqual(response.status_code, 200)
        compute_mock.assert_called_once_with(self.caiduser.workgroup.id, 100)
        self.assertNotIn("refresh_job_id", self.client.session)

    @patch("caidapp.views._celery_worker_available", return_value=False)
    @patch("caidapp.views.AsyncResult")
    def test_fresh_job_survives_temporary_worker_inspect_failure(self, async_result_mock, _worker_mock):
        """Keep a newly queued job pending through a temporary worker inspection failure."""
        session = self.client.session
        session["refresh_job_id"] = "fresh-job"
        session["refresh_job_started_at"] = timezone.now().isoformat()
        session.save()
        pending_result = MagicMock()
        pending_result.state = "PENDING"
        pending_result.info = {}
        async_result_mock.return_value = pending_result

        response = self.client.get(reverse("caidapp:merge_identity_suggestions_status"))

        self.assertEqual(response.json()["status"], "pending")
        self.assertEqual(self.client.session["refresh_job_id"], "fresh-job")

    @patch("caidapp.views.tasks.refresh_identities_suggestions_task.delay")
    @patch("caidapp.views._celery_worker_available", return_value=True)
    @patch("caidapp.views.AsyncResult")
    def test_start_does_not_enqueue_duplicate_job(self, async_result_mock, _worker_mock, delay_mock):
        """Avoid queuing another merge job while the current session job is active."""
        session = self.client.session
        session["refresh_job_id"] = "job-123"
        session.save()
        running_result = MagicMock()
        running_result.state = "PROGRESS"
        running_result.info = {}
        async_result_mock.return_value = running_result

        response = self.client.post(reverse("caidapp:start_merge_identity_suggestions"))

        self.assertEqual(response.status_code, 302)
        delay_mock.assert_not_called()
