"""Compact processing status and identity merge offers within duplicate groups."""

from unittest.mock import patch

from caidapp import duplicate_hashes, duplicate_services, models, views_duplicates
from django.test import TestCase
from django.urls import NoReverseMatch, reverse

from . import test_duplicates as fixtures
from .factories import AnimalObservationFactory, IndividualIdentityFactory, LocalityFactory, TaxonFactory


class DuplicateInterfaceTest(TestCase):
    setUp = fixtures.DuplicateReviewTest.setUp
    media = fixtures.DuplicateReviewTest.media
    proposal = fixtures.DuplicateReviewTest.proposal

    def group_proposal(self, rows, kind="pixel_exact"):
        """Create a duplicate proposal scoped to the test workgroup."""
        proposal = self.proposal(rows, kind=kind)
        proposal.scan.workgroup = self.user.workgroup
        proposal.scan.save(update_fields=["workgroup"])
        return proposal

    def copies(self, different_boxes=False):
        """Create two media files with observations that can share a bounding box."""
        first, second = self.media(), self.media()
        a = IndividualIdentityFactory(owner_workgroup=self.user.workgroup)
        b = IndividualIdentityFactory(owner_workgroup=self.user.workgroup)
        box = dict(bbox_x_center=0.3, bbox_y_center=0.5, bbox_width=0.2, bbox_height=0.2)
        obs_a = AnimalObservationFactory(mediafile=first, identity=a, **box)
        if different_boxes:
            box["bbox_x_center"] = 0.7
        obs_b = AnimalObservationFactory(mediafile=second, identity=b, **box)
        return first, second, obs_a, obs_b

    def test_undo_dismissal_preserves_earlier_review_details(self):
        """Restore a dismissed proposal to pending with its earlier decision details when the dismissal is undone."""
        proposal = self.group_proposal([self.media(), self.media()])
        proposal.decision = {"previous": "retained"}
        proposal.save(update_fields=["decision"])
        duplicate_services.dismiss_proposal(proposal.pk, self.user)
        entry = models.CleaningDecision.objects.get()
        self.assertEqual(entry.action, "dismiss")
        self.assertContains(self.client.get(reverse("caidapp:cleaning_history")), "Kept duplicate files")
        url = reverse("caidapp:undo_duplicate_decision", args=[entry.pk])
        self.assertEqual(self.client.post(url).status_code, 302)
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "pending")
        self.assertEqual(proposal.decision, {"previous": "retained"})

    def test_dismiss_from_list_keeps_all_files_and_is_undoable(self):
        """Dismiss only the suggestion and stay in the catalogue."""
        rows = [self.media() for _ in range(5)]
        proposal = self.group_proposal(rows)
        catalogue = reverse("caidapp:duplicates")
        with patch("caidapp.duplicate_hashes.recover_group"):
            self.assertContains(self.client.get(catalogue), "Dismiss group")
        response = self.client.post(
            reverse("caidapp:duplicate_review", args=[proposal.uuid]),
            {"action": "dismiss", "return_list": catalogue, "page": "2", "status": "pending"},
        )
        self.assertEqual(response.url, catalogue + "?page=2&status=pending")
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "dismissed")
        self.assertEqual(proposal.members.filter(mediafile__isnull=False).count(), 5)
        entry = models.CleaningDecision.objects.get(action="dismiss")
        self.client.post(reverse("caidapp:undo_duplicate_decision", args=[entry.pk]))
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "pending")

    def test_changed_media_cannot_reopen_old_duplicate_evidence(self):
        """Refuse to undo a dismissal after one of the media files has had its hashes invalidated."""
        first, second = self.media(), self.media()
        proposal = self.group_proposal([first, second])
        duplicate_services.dismiss_proposal(proposal.pk, self.user)
        entry = models.CleaningDecision.objects.get()
        duplicate_hashes.invalidate_hashes(models.MediaFile.objects.filter(pk=first.pk))
        url = reverse("caidapp:undo_duplicate_decision", args=[entry.pk])
        self.assertContains(self.client.post(url, follow=True), "Nothing was undone")
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "dismissed")

    def test_review_returns_to_filtered_group_after_changing_keeper(self):
        proposal = self.group_proposal([self.media(), self.media()])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        catalogue = reverse("caidapp:duplicates")
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(catalogue, {"status": "all"})
        self.assertContains(listing, f'{url}?status=all&amp;page=1')
        self.assertNotContains(listing, "data-resume")
        self.assertNotContains(listing, "#dashboard-tasks")
        review = self.client.get(url, {"status": "all", "page": 1})
        expected = f"{catalogue}?status=all&page=1#group-{proposal.uuid}"
        self.assertEqual(review.context["back_url"], expected)
        self.assertEqual(self.client.get(review.context["swap_url"]).context["back_url"], expected)
        self.assertNotContains(review, "Matching metadata")
        self.assertNotContains(review, "Technical differences")
        self.assertLess(review.content.index(b'id="duplicate-delete-form"'), review.content.index(b'class="duplicate-review-pair"'))
        self.assertContains(review, '<label for="retained-note">')
        self.assertContains(review, "No assigned identity", count=2)

    def test_dismissed_review_keeps_scan_and_status_without_deletion_controls(self):
        proposal = self.group_proposal([self.media(), self.media()])
        duplicate_services.dismiss_proposal(proposal.pk, self.user)
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        review = self.client.get(url, {"scan": proposal.scan.uuid, "status": "dismissed"})
        scan = reverse("caidapp:duplicate_scan", args=[proposal.scan.uuid])
        self.assertEqual(review.context["back_url"], f"{scan}?status=dismissed&page=1#group-{proposal.uuid}")
        self.assertNotContains(review, "Keep this one")
        self.assertNotContains(review, 'id="duplicate-delete-form"')

    def test_skip_navigates_without_changing_review_state(self):
        """Navigate between pending duplicate groups without changing any proposal status."""
        first = self.group_proposal([self.media(), self.media()])
        second = self.group_proposal([self.media(), self.media()])
        url = reverse("caidapp:duplicate_review", args=[first.uuid])
        page = self.client.get(url)
        self.assertContains(page, "Group 1 of 2 pending")
        self.assertEqual(page.context["queue"]["following"], second.uuid)
        following = self.client.get(reverse("caidapp:duplicate_review", args=[second.uuid]))
        self.assertEqual(following.context["queue"]["previous"], first.uuid)
        self.assertContains(page, "data-next")
        self.assertNotContains(following, "data-next")
        self.assertIsNone(following.context["queue"]["following"])
        self.assertContains(following, "Zoom all")
        self.assertEqual(models.DuplicateProposal.objects.filter(status="pending").count(), 2)

    def test_ring_handles_complete_partial_empty_and_failed_groups(self):
        """Show distinct progress states for complete, partial, empty and failed groups."""
        for total, ready, failed, label, pending in [
            (8969, 8969, 0, "100%", 0),
            (10, 8, 1, "80%", 1),
            (1000, 999, 1, "99%", 0),
            (10, 0, 10, "0%", 0),
            (0, 0, 0, "—", 0),
        ]:
            with self.subTest(total=total, ready=ready, failed=failed):
                summary = views_duplicates._processing_summary(total, ready, failed)
                self.assertEqual(summary["label"], label)
                self.assertEqual(summary["pending"], pending)
                ready_dash = float(summary["ready_dash"].split()[0])
                failed_dash = float(summary["error_dash"].split()[0])
                self.assertLessEqual(ready_dash + failed_dash, 100)
                self.assertNotIn("nan", str(summary).lower())

    def test_compact_summary_keeps_counts_and_removes_category_switches(self):
        """Keep aggregate counts visible in the compact duplicate summary."""
        ready, failed = self.media(), self.media()
        self.media()
        # Source-file factory hooks invalidate hashes; set the completed worker states afterwards.
        models.MediaFile.objects.filter(pk=ready.pk).update(
            hash_status="ready", hash_version=duplicate_hashes.HASH_VERSION
        )
        models.MediaFile.objects.filter(pk=failed.pk).update(hash_status="error")
        with patch("caidapp.duplicate_hashes.recover_group"):
            response = self.client.get(reverse("caidapp:duplicates"))
        self.assertEqual(response.context["summary_stats"]["total"], 3)
        self.assertEqual(response.context["summary_stats"]["ready"], 1)
        self.assertEqual(response.context["summary_stats"]["errors"], 1)
        self.assertEqual(response.context["summary_stats"]["pending"], 1)
        self.assertContains(response, 'class="duplicate-summary-ring"')
        self.assertContains(response, 'aria-labelledby="fingerprint-heading"')
        self.assertContains(response, "media files in completed imports")
        self.assertContains(response, "with current fingerprints")
        self.assertContains(response, "1 failed")
        self.assertContains(response, "1 pending")
        self.assertContains(response, "View 1 file issue")
        self.assertContains(response, "Some media files could not be fully checked.")
        self.assertLess(response.content.index(b'1 failed'), response.content.index(b'<details'))
        self.assertNotContains(response, 'aria-label="Suggestion category"')
        self.assertNotContains(response, "Identities sharing an image")
        self.assertNotContains(response, ">Media file duplicates</a>")

    def test_visual_failure_is_visible_even_with_complete_fingerprints(self):
        media = self.media()
        models.MediaFile.objects.filter(pk=media.pk).update(
            hash_status="ready", hash_version=duplicate_hashes.HASH_VERSION, hash_message="Preview unavailable"
        )
        with patch("caidapp.duplicate_hashes.recover_group"):
            response = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(response, "100%")
        self.assertContains(response, "Needs attention")
        self.assertContains(response, "1 without visual comparison")
        self.assertContains(response, "Preview unavailable")
        self.assertNotContains(response, "Up to date")


    def test_catalogue_compares_files_and_formats_observation_differences(self):
        """Show all valid boxes and readable differences even without a generated preview."""
        a = self.media(image_file="", preview="", note="Field note")
        b = self.media()
        taxon = TaxonFactory(name="Lynx")
        box = dict(bbox_x_center=0.3, bbox_y_center=0.5, bbox_width=0.2, bbox_height=0.2)
        AnimalObservationFactory(mediafile=a, predicted_taxon=taxon, predicted_taxon_confidence=0.85, **box)
        AnimalObservationFactory(mediafile=a, **box)
        AnimalObservationFactory(mediafile=b, predicted_taxon_confidence=0.65)
        proposal = self.group_proposal([a, b])
        with patch("caidapp.duplicate_hashes.recover_group"):
            page = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(page, 'class="duplicate-image"', count=2)
        self.assertContains(page, f'src="{a.mediafile.url}"')
        self.assertContains(page, 'data-boxes="[[0.3, 0.5, 0.2, 0.2], [0.3, 0.5, 0.2, 0.2]]"')
        self.assertContains(page, 'class="duplicate-list-differences"', count=2)
        self.assertContains(page, 'data-field="note"', count=2)
        self.assertContains(page, 'data-field="observation_count"', count=2)
        self.assertNotContains(page, 'data-field="captured_at"')
        self.assertNotContains(page, "Additional differences")
        self.assertContains(page, "85.00%")
        self.assertContains(page, "65.00%")
        self.assertContains(page, "Lynx")
        self.assertContains(page, "Detection boxes differ", count=1)
        self.assertNotContains(page, 'data-pick="predicted_taxon_confidence"')
        self.assertNotContains(page, "<strong>File 1</strong>")
        self.assertContains(page, 'data-pick="note"', count=2)
        self.assertNotContains(page, 'data-pick="observation_count"')
        review = self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))
        cards = page.context["page_obj"][0].summary["members"]
        for card, reviewed in zip(cards, review.context["members"], strict=True):
            self.assertEqual(card["media"].pk, reviewed["media"].pk)
            self.assertEqual(
                {fact["field"]: fact["value"] for fact in card["differences"]},
                {fact["field"]: fact["value"] for fact in reviewed["facts"] if fact["different"]},
            )
        self.assertContains(review, "Field note")
        self.assertContains(page, 'title="Counted from detections"', count=2)
        self.assertContains(review, 'title="Counted from detections"', count=2)
        self.assertContains(review, "Detection boxes differ")
        self.assertContains(review, "85.00%")
        self.assertContains(review, "Lynx")

    def test_catalogue_private_mode_uses_visible_locality(self):
        """Avoid disclosing locality names in either the card or the difference list."""
        locality = LocalityFactory(owner=self.user, name="Secret valley", visible_name="Hidden valley")
        proposal = self.group_proposal([self.media(locality=locality), self.media()])
        session = self.client.session
        session["private_mode"] = True
        session.save()
        with patch("caidapp.duplicate_hashes.recover_group"):
            page = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(page, "Hidden valley")
        self.assertNotContains(page, "Secret valley")
        review = self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))
        self.assertContains(review, "Hidden valley")
        self.assertNotContains(review, "Secret valley")

    def test_identity_offer_available_from_list(self):
        """Keep identity conflict resolution available from the list."""
        a, b, obs_a, obs_b = self.copies()
        proposal = self.group_proposal([a, b])
        before = models.IndividualIdentity.objects.count()
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        review = self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))
        pair = review.context["identity_merges"][0]
        self.assertEqual({pair["source"].pk, pair["target"].pk}, {obs_a.identity_id, obs_b.identity_id})
        url = reverse("caidapp:merge_identities", args=[pair["source"].pk, pair["target"].pk])
        self.assertContains(listing, "Identity conflict")
        self.assertContains(listing, url)
        self.assertContains(review, url)
        self.assertContains(review, "Review identity merge")
        preview = self.client.get(url, {"next": reverse("caidapp:duplicate_review", args=[proposal.uuid])})
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(models.IndividualIdentity.objects.count(), before)

    def test_different_animals_in_copies_do_not_offer_a_merge(self):
        """Suppress merge suggestions when observations in duplicate files show different animals."""
        a, b, _, _ = self.copies(different_boxes=True)
        self.assertEqual(duplicate_services.identity_merge_candidates(self.group_proposal([a, b])), [])

    def test_same_identity_needs_no_merge(self):
        """Skip merge suggestions for observations already assigned to the same identity."""
        a, b, first, second = self.copies()
        second.identity = first.identity
        second.save(update_fields=["identity"])
        self.assertEqual(duplicate_services.identity_merge_candidates(self.group_proposal([a, b])), [])

    def test_missing_boxes_do_not_infer_an_identity_match(self):
        """Leave observations unmatched when their bounding boxes are missing."""
        a, b, first, _ = self.copies()
        first.bbox_width = None
        first.save(update_fields=["bbox_width"])
        self.assertEqual(duplicate_services.identity_merge_candidates(self.group_proposal([a, b])), [])

    def test_foreign_and_excluded_identities_are_not_offered(self):
        """Exclude pairs involving foreign or manually excluded identities."""
        a, b, first, second = self.copies()
        proposal = self.group_proposal([a, b])
        pair = sorted([first.identity_id, second.identity_id])
        models.MergeIdentitySuggestionExclusion.objects.create(
            workgroup=self.user.workgroup, identity_a_id=pair[0], identity_b_id=pair[1]
        )
        self.assertEqual(duplicate_services.identity_merge_candidates(proposal), [])
        models.MergeIdentitySuggestionExclusion.objects.all().delete()
        second.identity = IndividualIdentityFactory()
        second.save(update_fields=["identity"])
        self.assertEqual(duplicate_services.identity_merge_candidates(proposal), [])

    def test_video_reference_and_legacy_private_scans_do_not_offer_merges(self):
        """Suppress merge suggestions for video references and legacy private scans."""
        a, b, _, _ = self.copies()
        self.assertEqual(
            duplicate_services.identity_merge_candidates(self.group_proposal([a, b], kind="reference_exact")), []
        )
        self.assertEqual(duplicate_services.identity_merge_candidates(self.proposal([a, b])), [])

    def test_review_shows_all_five_files_and_keeps_one(self):
        """Keep all previews in stable order when selecting the one file to keep."""
        rows = [self.media() for _ in range(5)]
        proposal = self.group_proposal(rows)
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        for params in ({}, {"keep": rows[3].pk}):
            with self.subTest(params=params):
                page = self.client.get(url, params)
                self.assertContains(page, "5 media files in this group")
                self.assertContains(page, 'data-role="delete"', count=4)
                self.assertContains(page, 'data-role="keep"', count=1)
                self.assertContains(page, "Zoom all")
                self.assertContains(page, "data-full-src=", count=5)
                self.assertNotContains(page, "Compare with zoom")
                self.assertContains(page, "Keep this one", count=4)
                self.assertEqual([card["media"] for card in page.context["members"]], rows)
                self.assertEqual(set(page.context["bbox_data"]), {row.pk for row in rows})
                plan = page.context["plan"]
                self.assertEqual(set(plan["remove_ids"]), {row.pk for row in rows} - {plan["keep_id"]})
                if params:
                    self.assertEqual(plan["keep_id"], rows[3].pk)

    def test_group_metadata_choices_are_independent_of_the_kept_file(self):
        """Keep one media file with the locality, capture time and note chosen across copies."""
        from datetime import timedelta

        kept = self.media(note="original")
        locality = LocalityFactory(owner=self.user)
        place = self.media(locality=locality, note="source")
        time = self.media()
        time.captured_at = self.when - timedelta(days=1)
        time.save(update_fields=["captured_at"])
        proposal = self.group_proposal([kept, place, time])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        page = self.client.get(url, {"keep": kept.pk})
        self.assertContains(page, 'name="take_locality"', count=2)
        self.assertContains(page, 'name="take_captured_at"', count=2)
        self.assertContains(page, 'name="note_source"', count=2)
        self.assertContains(page, 'data-field-label="Captured"')
        self.assertNotContains(page, 'name="take_sequence"')
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            response = self.client.post(url, {
                "token": page.context["token"],
                "take_locality": place.pk,
                "take_captured_at": time.pk,
                "note": "Edited source",
            })
        self.assertEqual(response.status_code, 302)
        kept.refresh_from_db()
        self.assertEqual(kept.locality_id, locality.pk)
        self.assertEqual(kept.captured_at, time.captured_at)
        self.assertEqual(kept.note, "Edited source")

    def test_ambiguous_observations_do_not_offer_taxon_or_identity_radios(self):
        """Multiple objects in one file cannot be matched by a metadata choice."""
        a, b, _, _ = self.copies()
        AnimalObservationFactory(mediafile=a)
        proposal = self.group_proposal([a, b])
        page = self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))
        self.assertNotContains(page, 'name="take_identities"')
        self.assertNotContains(page, 'name="take_taxa"')
        self.assertContains(page, "Edit observations")

    def test_accept_group_from_list_with_signed_preview(self):
        """One confirmed decision keeps the preferred file and removes all four copies."""
        kept = self.media(note="Retain this note")
        rows = [kept] + [self.media() for _ in range(4)]
        proposal = self.group_proposal(rows)
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(listing, "Keep 1, remove 4")
        self.assertNotContains(listing, "Review group")
        self.assertContains(listing, "data-note", count=1)
        self.assertContains(listing, 'data-original-note="Retain this note"')
        self.assertContains(listing, 'id="duplicate-zoom"', count=1)
        self.assertContains(listing, "data-zoom-group")
        self.assertContains(listing, "data-full-src=", count=5)
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        legacy = self.client.get(url, {"format": "json"}).json()
        self.assertEqual(len(legacy["plan"]["remove_ids"]), 1)
        preview = self.client.get(url, {"format": "json", "group": "1"}).json()
        self.assertNotIn("transfer_options", preview["plan"])
        self.assertEqual(preview["plan"]["keep_id"], kept.pk)
        self.assertEqual(len(preview["plan"]["remove_ids"]), 4)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            result = self.client.post(
                url, {"token": preview["token"], "edits": {"note": "Edited on list"}}, content_type="application/json"
            )
        self.assertEqual(result.json(), {"status": "ok", "kept_id": kept.pk})
        kept.refresh_from_db()
        self.assertEqual(kept.note, "Edited on list")
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "resolved")
        self.assertEqual(list(proposal.members.exclude(mediafile=None).values_list("mediafile_id", flat=True)), [kept.pk])

    def test_choose_keeper_directly_on_the_list(self):
        """A non-default selection drives the signed quick action."""
        suggested, chosen, other = self.media(note="default"), self.media(), self.media()
        proposal = self.group_proposal([suggested, chosen, other])
        with patch("caidapp.duplicate_hashes.recover_group"):
            page = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(page, f'name="keep-{proposal.uuid}"', count=3)
        self.assertContains(page, f'for="keep-{proposal.uuid}-{chosen.pk}"')
        self.assertContains(page, "data-keeper checked", count=1)
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        params = {"keep": chosen.pk, "format": "json", "group": "1"}
        preview = self.client.get(url, params).json()
        self.assertEqual(preview["plan"]["keep_id"], chosen.pk)
        self.assertEqual(set(preview["plan"]["remove_ids"]), {suggested.pk, other.pk})
        self.assertEqual(self.client.get(url, {"keep": chosen.pk}).context["selected_keep"], chosen.pk)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            result = self.client.post(url, {"token": preview["token"]}, content_type="application/json")
        self.assertEqual(result.json()["kept_id"], chosen.pk)
        self.assertTrue(models.MediaFile.objects.filter(pk=chosen.pk).exists())
        self.assertFalse(models.MediaFile.objects.filter(pk__in=[suggested.pk, other.pk]).exists())

    def test_list_previews_and_applies_different_sources_for_each_field(self):
        """One keeper, a note from a second file and a locality from a third."""
        kept = self.media(note="original")
        source = self.media(note="Field notes")
        place = self.media(locality=LocalityFactory(owner=self.user))
        proposal = self.group_proposal([kept, source, place])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        params = {"keep": kept.pk, "take_note": source.pk, "take_locality": place.pk}
        detail = self.client.get(url, params)
        self.assertContains(detail, "Field notes</textarea>")
        preview = self.client.get(url, dict(params, format="json", group="1")).json()
        take = {item["field"]: item["source_id"] for item in preview["transfers"]}
        self.assertEqual(take, {"note": source.pk, "locality": place.pk})
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            result = self.client.post(
                url, {"token": preview["token"], "edits": {"take": take}}, content_type="application/json"
            )
        self.assertEqual(result.status_code, 200)
        kept.refresh_from_db()
        self.assertEqual(kept.note, source.note)
        self.assertEqual(kept.locality_id, place.locality_id)

    def test_list_rejects_unrelated_or_ambiguous_sources(self):
        """An invalid choice cannot silently fall back to deletion without the requested edits."""
        a, b, _, _ = self.copies()
        AnimalObservationFactory(mediafile=a)
        proposal = self.group_proposal([a, b])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        for choice in ({"take_taxa": b.pk}, {"take_note": self.media().pk}):
            preview = self.client.get(url, dict(choice, keep=a.pk, format="json", group="1")).json()
            self.assertFalse(preview["token"])
            self.assertTrue(preview["error"])

    def test_reference_frames_and_crops_do_not_offer_quick_removal(self):
        """Only exact matches can be accepted directly from the catalogue."""
        for kind in ("reference_exact", "crop"):
            self.group_proposal([self.media(), self.media()], kind=kind)
        with patch("caidapp.duplicate_hashes.recover_group"):
            page = self.client.get(reverse("caidapp:duplicates"))
        self.assertNotContains(page, "data-accept-group")
        self.assertNotContains(page, "data-keeper")

    def test_review_offers_only_identities_from_the_selected_pair(self):
        """Restrict the duplicate review to identities on the selected pair."""
        a, b, first, second = self.copies()
        third = self.media()
        other = AnimalObservationFactory(
            mediafile=third,
            identity=IndividualIdentityFactory(owner_workgroup=self.user.workgroup),
            bbox_x_center=0.3,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.2,
        )
        proposal = self.group_proposal([a, b, third])
        response = self.client.get(
            reverse("caidapp:duplicate_review", args=[proposal.uuid]),
            {"keep": a.pk, "subset": "1", "remove": b.pk},
        )
        pairs = response.context["identity_merges"]
        self.assertEqual(len(pairs), 1)
        self.assertEqual({pairs[0]["source"].pk, pairs[0]["target"].pk}, {first.identity_id, second.identity_id})
        self.assertNotIn(other.identity_id, {pairs[0]["source"].pk, pairs[0]["target"].pk})

    def test_obsolete_identity_view_is_removed(self):
        """Verify that the retired identity review route is absent."""
        with self.assertRaises(NoReverseMatch):
            reverse("caidapp:duplicate_identity_suggestions")
        url = reverse("caidapp:duplicates").replace("duplicates/", "duplicate-identities/")
        self.assertEqual(self.client.get(url).status_code, 404)
