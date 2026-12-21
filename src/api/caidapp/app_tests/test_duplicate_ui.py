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
        self.assertContains(following, "Skip for now")
        self.assertContains(following, "Zoom all")
        self.assertEqual(models.DuplicateProposal.objects.filter(status="pending").count(), 2)

    def test_ring_handles_complete_partial_empty_and_failed_groups(self):
        """Show distinct progress states for complete, partial, empty and failed groups."""
        for total, ready, failed, label, pending in [
            (8969, 8969, 0, "100%", 0),
            (10, 8, 1, "80%", 1),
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
        self.assertContains(response, "failed inputs")
        self.assertNotContains(response, 'aria-label="Suggestion category"')
        self.assertNotContains(response, "Identities sharing an image")
        self.assertNotContains(response, ">Media file duplicates</a>")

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
        self.assertContains(page, "Metadata differs")
        self.assertNotContains(page, "85.00%")
        review = self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))
        self.assertContains(review, "Field note")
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

    def test_identity_offer_is_in_list_and_review_without_merging(self):
        """Show the suggested identity merge in both views before the user acts."""
        a, b, obs_a, obs_b = self.copies()
        proposal = self.group_proposal([a, b])
        before = models.IndividualIdentity.objects.count()
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        review = self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))
        pair = review.context["identity_merges"][0]
        self.assertEqual({pair["source"].pk, pair["target"].pk}, {obs_a.identity_id, obs_b.identity_id})
        url = reverse("caidapp:merge_identities", args=[pair["source"].pk, pair["target"].pk])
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

    def test_accept_group_from_list_with_signed_preview(self):
        """One confirmed decision keeps the preferred file and removes all four copies."""
        kept = self.media(note="Retain this note")
        rows = [kept] + [self.media() for _ in range(4)]
        proposal = self.group_proposal(rows)
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(listing, "Keep 1, remove 4")
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        legacy = self.client.get(url, {"format": "json"}).json()
        self.assertEqual(len(legacy["plan"]["remove_ids"]), 1)
        preview = self.client.get(url, {"format": "json", "group": "1"}).json()
        self.assertNotIn("transfer_options", preview["plan"])
        self.assertEqual(preview["plan"]["keep_id"], kept.pk)
        self.assertEqual(len(preview["plan"]["remove_ids"]), 4)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            result = self.client.post(url, {"token": preview["token"]}, content_type="application/json")
        self.assertEqual(result.json(), {"status": "ok", "kept_id": kept.pk})
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "resolved")
        self.assertEqual(list(proposal.members.exclude(mediafile=None).values_list("mediafile_id", flat=True)), [kept.pk])

    def test_reference_frames_and_crops_do_not_offer_quick_removal(self):
        """Only exact matches can be accepted directly from the catalogue."""
        for kind in ("reference_exact", "crop"):
            self.group_proposal([self.media(), self.media()], kind=kind)
        with patch("caidapp.duplicate_hashes.recover_group"):
            page = self.client.get(reverse("caidapp:duplicates"))
        self.assertNotContains(page, "data-accept-group")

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
