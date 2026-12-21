"""Duplicate catalogue ordering, comparison and single-group confirmations."""

from unittest.mock import patch

from caidapp import duplicate_services as service
from caidapp import models
from django.test import TestCase
from django.urls import NoReverseMatch, reverse

from . import test_duplicates as fixtures
from .factories import AnimalObservationFactory, TaxonFactory


class DuplicateCatalogueTest(TestCase):
    setUp = fixtures.DuplicateReviewTest.setUp
    media = fixtures.DuplicateReviewTest.media
    proposal = fixtures.DuplicateReviewTest.proposal

    def test_runtime_reference_ids_do_not_block_perfect_match(self):
        """Sequence-local positions and cached ReID observation references are not source facts."""
        a = self.media(
            metadata_json={
                "sequence_number": 9,
                "reid_observation_id": 194279,
                "delta_datetime": "0 days 00:00:45",
                "datetime": "2025-09-05 23:52:41",
            }
        )
        b = self.media(
            metadata_json={
                "sequence_number": 6,
                "reid_observation_id": 194460,
                "delta_datetime": "0 days 00:00:00",
                "datetime": "2025-09-05 23:52:41",
            }
        )
        proposal = self.group_proposal([a, b])
        summary = service.proposal_summary(proposal)
        self.assertTrue(summary["perfect"])
        self.assertEqual(summary["total_difference_count"], 0)
        self.assertEqual(summary["extra_differences"], [])
        a.refresh_from_db()
        self.assertEqual(a.metadata_json["reid_observation_id"], 194279)
        self.assertEqual(a.metadata_json["delta_datetime"], "0 days 00:00:45")

    def test_strict_differences_have_specific_labels_and_values(self):
        """Explain verification/geometry/EXIF differences in both catalogue and signed plan."""
        a, b = self.media(), self.media(metadata_json={"exif": {"EXIF:ISO": 640}})
        taxon = TaxonFactory()
        AnimalObservationFactory(mediafile=a, taxon=taxon, taxon_verified=True)
        AnimalObservationFactory(mediafile=b, taxon=taxon, taxon_verified=False)
        proposal = self.group_proposal([a, b])
        summary = service.proposal_summary(proposal)
        labels = [detail["label"] for detail in summary["extra_differences"]]
        self.assertTrue(any("EXIF:ISO" in label or "Source metadata" in label for label in labels))
        self.assertIn("Taxon verification differs", labels)
        self.assertEqual(summary["total_difference_count"], 2)
        plan = service.build_plan(proposal, self.user, a.pk)
        self.assertEqual(plan["total_difference_count"], summary["total_difference_count"])
        self.assertTrue(any(detail["field"] == "taxon_verified" for detail in plan["extra_differences"]))
        preview = self.preview(proposal)
        self.assertContains(preview, "Taxon verification")
        self.assertNotContains(preview, "Other metadata or observations differ")

    def test_exif_difference_names_the_exact_changed_key(self):
        """Compare nested source fields directly on the cards."""
        proposal = self.group_proposal(
            [
                self.media(metadata_json={"exif": {"EXIF:ISO": 320}}),
                self.media(metadata_json={"exif": {"EXIF:ISO": 640}}),
            ]
        )
        summary = service.proposal_summary(proposal)
        self.assertIn("exif.EXIF:ISO", summary["extra_differences"][0]["label"])

        review = self.preview(proposal)
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        for response in (listing, review):
            self.assertContains(response, "<dt>exif.EXIF:ISO", count=2)
            self.assertNotContains(response, "Source ·")
        self.assertContains(review, ">320<")
        self.assertContains(review, ">640<")
        self.assertNotContains(review, "Source metadata differs")
        self.assertNotContains(review, "mediafile-info-trigger")

    def test_imported_location_is_private_on_both_pages(self):
        proposal = self.group_proposal([self.media(metadata_json={"location": "Secret marsh"}), self.media()])
        for private in [False, True]:
            session = self.client.session
            session["private_mode"] = private
            session.save()
            with patch("caidapp.duplicate_hashes.recover_group"):
                listing = self.client.get(reverse("caidapp:duplicates"))
            for response in [listing, self.preview(proposal)]:
                if private:
                    self.assertNotContains(response, "Secret marsh")
                else:
                    self.assertContains(response, "Secret marsh")

    def test_select_imported_values_from_multiple_files(self):
        kept = self.media(metadata_json={"camera": {"iso": 100, "lens": "A"}, "image_path": "own", "score": 1})
        a = self.media(metadata_json={"camera": {"iso": 200, "lens": "B"}, "score": 2})
        b = self.media(metadata_json={"camera": {"iso": 300, "lens": "C"}, "score": 3})
        proposal = self.group_proposal([kept, a, b])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        fields = {d["path"]: d["field"] for d in service.source_details([kept, a, b])}
        iso, score = fields[("camera", "iso")], fields[("score",)]
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        self.assertContains(listing, f'data-pick="{iso}"', count=3)
        choices = {"take_" + iso: a.pk, "take_" + score: b.pk}
        review = self.client.get(url, {"keep": kept.pk, **choices})
        self.assertContains(review, f'name="take_{iso}"', count=3)
        preview = self.client.get(url, {"keep": kept.pk, "format": "json", "group": 1, **choices}).json()
        self.assertEqual(len(preview["transfers"]), 2)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            response = self.client.post(url, {"token": review.context["token"], **choices})
        self.assertEqual(response.status_code, 302)
        kept.refresh_from_db()
        self.assertEqual(kept.metadata_json, {"camera": {"iso": 200, "lens": "A"}, "image_path": "own", "score": 3})

    def test_list_source_choice_is_blocked_in_private_mode_then_saved(self):
        kept = self.media(metadata_json={"exif": {"ISO": 100, "SourceFile": "own"}})
        other = self.media(metadata_json={"exif": {"ISO": 640, "SourceFile": "other"}})
        proposal = self.group_proposal([kept, other])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        field = service.source_details([kept, other])[0]["field"]
        preview = self.client.get(url, {"keep": kept.pk, "format": "json", "group": 1}).json()
        data = {"token": preview["token"], "edits": {"take": {field: other.pk}}}
        for private, status in [(True, 409), (False, 200)]:
            session = self.client.session
            session["private_mode"] = private
            session.save()
            with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
                response = self.client.post(url, data, content_type="application/json")
            self.assertEqual(response.status_code, status)
        kept.refresh_from_db()
        self.assertEqual(kept.metadata_json["exif"], {"ISO": 640, "SourceFile": "own"})

    def test_matching_locations_have_one_choice_and_save_together(self):
        a = self.media(location="50,14", metadata_json={"location": "50,14"})
        b = self.media(location="51,15", metadata_json={"location": "51,15"})
        proposal = self.group_proposal([a, b])
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        for response in (listing, self.preview(proposal)):
            self.assertContains(response, "<dt>GPS coordinates", count=2)
            self.assertNotContains(response, "Imported location")
        plan = service.build_plan(proposal, self.user, a.pk)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            service.apply_merge(proposal.pk, self.user, service.preview_token(proposal, self.user, plan),
                                {"take": {"location": b.pk}})
        a.refresh_from_db()
        self.assertEqual(a.metadata_json["location"], str(a.location))
        self.assertEqual(a.metadata_json["location"], "51,15")

    def test_distinct_imported_locations_are_labelled_on_both_pages(self):
        proposal = self.group_proposal([
            self.media(location="50,14", metadata_json={"location": "North"}),
            self.media(location="51,15", metadata_json={"location": "South"}),
        ])
        with patch("caidapp.duplicate_hashes.recover_group"):
            listing = self.client.get(reverse("caidapp:duplicates"))
        for response in (listing, self.preview(proposal)):
            self.assertContains(response, "<dt>GPS coordinates", count=2)
            self.assertContains(response, "<dt>Imported location", count=2)

    def test_imported_aliases_and_note_choice(self):
        a = self.media(note="A", metadata_json={"location": "West", "vanilla_location": "West", "note": "A"})
        b = self.media(note="B", metadata_json={"location": "East", "vanilla_location": "East", "note": "B"})
        proposal = self.group_proposal([a, b])
        url = reverse("caidapp:duplicate_review", args=[proposal.uuid])
        review = self.client.get(url, {"keep": a.pk})
        self.assertNotContains(review, "GPS coordinates")
        self.assertNotContains(review, "Original location")
        self.assertNotContains(review, "Imported note")
        self.assertContains(review, "<dt>Imported location", count=2)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            self.client.post(url, {"token": review.context["token"], "note_source": b.pk, "note": "B"})
        a.refresh_from_db()
        self.assertEqual(a.note, "B")
        self.assertEqual(a.metadata_json["note"], "B")

    def group_proposal(self, mediafiles, kind="pixel_exact"):
        """Make an authorized durable group suggestion using real source bytes."""
        proposal = self.proposal(mediafiles, kind=kind)
        proposal.scan.workgroup = self.user.workgroup
        proposal.scan.save(update_fields=["workgroup"])
        return proposal

    def preview(self, proposal):
        """Open one group for review."""
        return self.client.get(reverse("caidapp:duplicate_review", args=[proposal.uuid]))

    def confirm(self, response):
        """Confirm only the signed group shown on the review page."""
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            return self.client.post(response.request["PATH_INFO"], {"token": response.context["token"]})

    def test_retired_actions_are_not_routable(self):
        """No batch submission or retry route can start a removal."""
        for name in ("duplicate_bulk_review", "retry_duplicate_job"):
            with self.assertRaises(NoReverseMatch):
                reverse("caidapp:" + name)
        self.assertEqual(self.client.post(reverse("caidapp:duplicates") + "bulk-review/").status_code, 404)

    def test_archived_previews_have_no_confirmation(self):
        """Historical task details remain private and read only."""
        job = models.TaskRun.objects.create(
            kind="duplicate_preview", workgroup=self.user.workgroup, requested_by=self.user, status="succeeded"
        )
        url = reverse("caidapp:duplicate_job", args=[job.uuid])
        page = self.client.get(url)
        self.assertEqual(page.status_code, 200)
        self.assertNotContains(page, 'name="token"')
        self.assertEqual(self.client.post(url).status_code, 405)

    def test_difference_count_counts_fields_not_pairs_and_does_not_hash_sources(self):
        """A triplicate with three different notes has one differing field."""
        proposal = self.group_proposal([self.media(note=value) for value in ["a", "b", "c"]])
        with patch("caidapp.duplicate_services.source_hash", side_effect=AssertionError("Unexpected hashing")):
            summary = service.proposal_summary(proposal)
        self.assertEqual(summary["difference_count"], 1)
        self.assertFalse(summary["perfect"])
        self.assertEqual(sum(m["role"] == "delete" for m in summary["members"]), 2)

    def test_hidden_annotation_and_metadata_differences_are_not_perfect(self):
        """Hidden differences prevent a perfect metadata match."""
        for difference in ["bbox", "verified", "metadata", "album", "cover"]:
            with self.subTest(difference=difference):
                a, b = self.media(), self.media()
                taxon = TaxonFactory()
                AnimalObservationFactory(mediafile=a, taxon=taxon)
                observation = AnimalObservationFactory(mediafile=b, taxon=taxon)
                if difference == "bbox":
                    observation.bbox_x_center = 0.3
                    observation.save(update_fields=["bbox_x_center"])
                elif difference == "verified":
                    observation.taxon_verified = False
                    observation.save(update_fields=["taxon_verified"])
                elif difference == "metadata":
                    b.metadata_json = {"camera": "extra"}
                    b.save(update_fields=["metadata_json"])
                elif difference == "album":
                    album = models.Album.objects.create(name="Source only", owner=self.user)
                    album.mediafiles.add(b)
                else:
                    album = models.Album.objects.create(name="Source cover", owner=self.user, cover=b)
                    album.mediafiles.add(a, b)
                summary = service.proposal_summary(self.group_proposal([a, b]))
                self.assertEqual(summary["difference_count"], 0)
                self.assertFalse(summary["perfect"])

    def test_runtime_metadata_is_included_in_perfect_preview_and_confirmation(self):
        """Reimports differ in provenance only; list, count and signed preview must agree."""
        a = self.media(
            metadata_json={
                "full_image_path": "/processing/first/image.webp",
                "exif": "{'SourceFile': '/tmp/first/image.jpg', 'File:FileModifyDate': 'first', 'EXIF:Make': 'Apple'}",
            }
        )
        b = self.media(
            metadata_json={
                "full_image_path": "/processing/second/image.webp",
                "exif": (
                    "{'SourceFile': '/tmp/second/image.jpg', 'File:FileModifyDate': 'second', " "'EXIF:Make': 'Apple'}"
                ),
            }
        )
        proposal = self.group_proposal([a, b])
        summary = service.proposal_summary(proposal)
        self.assertEqual(summary["difference_count"], 0)
        self.assertTrue(summary["perfect"])
        kept_id = summary["keep_id"]
        before = models.MediaFile.objects.filter(pk=kept_id).values().get()
        response = self.preview(proposal)
        self.assertEqual(response.context["plan"]["total_difference_count"], 0)
        self.confirm(response)
        self.assertEqual(models.MediaFile.objects.filter(pk=kept_id).values().get(), before)
        self.assertEqual(models.MediaFile.objects.filter(pk__in=[a.pk, b.pk]).count(), 1)

    def test_meaningful_exif_change_prevents_perfect_match(self):
        """Ignoring runtime provenance must not ignore capture-time facts."""
        a = self.media(metadata_json={"exif": "{'EXIF:DateTimeOriginal': '2026:09:13 21:56:16'}"})
        b = self.media(metadata_json={"exif": "{'EXIF:DateTimeOriginal': '2026:09:14 21:56:16'}"})
        proposal = self.group_proposal([a, b])
        self.assertFalse(service.proposal_summary(proposal)["perfect"])

    def test_preview_then_confirm_triplicate(self):
        """Preview changes nothing; confirmation removes both red files and preserves the green one."""
        a, b, c = [self.media() for _ in range(3)]
        proposal = self.group_proposal([a, b, c])
        before = models.MediaFile.objects.filter(pk=a.pk).values().get()
        preview = self.preview(proposal)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(len(preview.context["plan"]["remove_ids"]), 2)
        self.assertEqual(models.MediaFile.objects.filter(pk__in=[a.pk, b.pk, c.pk]).count(), 3)
        self.confirm(preview)
        self.assertEqual(models.MediaFile.objects.filter(pk=a.pk).values().get(), before)
        self.assertFalse(models.MediaFile.objects.filter(pk__in=[b.pk, c.pk]).exists())
        proposal.refresh_from_db()
        self.assertEqual(proposal.status, "resolved")

    def test_album_cover_changes_after_preview_reject_deletion(self):
        """Changing an external reference invalidates the reviewed deletion snapshot."""
        a, b = self.media(), self.media()
        proposal = self.group_proposal([a, b])
        preview = self.preview(proposal)
        models.Album.objects.create(name="New cover", owner=self.user, cover=b)
        self.confirm(preview)
        self.assertEqual(models.MediaFile.objects.filter(pk__in=[a.pk, b.pk]).count(), 2)

    def test_list_displays_roles_upload_and_info_without_visible_ids(self):
        """Catalogue display agrees with score-based preselection and exposes copyable metadata."""
        self.group_proposal([self.media(), self.media(note="richer")])
        with patch("caidapp.duplicate_hashes.recover_group"):
            response = self.client.get(reverse("caidapp:duplicates"))
        self.assertNotContains(response, 'class="mediafile-info-trigger"')
        self.assertContains(response, f"Upload: {self.archive.name}")
        self.assertNotContains(response, "Bulk actions")
        self.assertNotContains(response, "Preview perfect matches")
        self.assertNotContains(response, 'name="proposals"')
        self.assertNotContains(response, "duplicate-bulk-form")
        self.assertContains(response, 'id="proposal-status"')
        self.assertNotContains(response, '>Filter</button>')
        self.assertContains(response, "data-accept-group")
        self.assertContains(response, "Dismiss group")
        self.assertNotContains(response, "(#")

    def test_catalogue_sorts_perfect_then_fewest_differing_fields(self):
        """Perfect matches lead even when they were created later than conflicting groups."""
        high = self.group_proposal([self.media(), self.media(note="Different", location="50,14")])
        medium = self.group_proposal([self.media(), self.media(note="Different")])
        perfect = self.group_proposal([self.media(), self.media()])
        hidden = self.group_proposal([self.media(), self.media(metadata_json={"extra": 1})])
        with patch("caidapp.duplicate_hashes.recover_group"):
            response = self.client.get(reverse("caidapp:duplicates"))
        self.assertEqual([row.pk for row in response.context["page_obj"]], [perfect.pk, medium.pk, hidden.pk, high.pk])

    def test_perfect_match_moves_to_first_page_and_api_uses_same_order(self):
        """Sort before slicing pages, with stable order among equally matching groups."""
        earlier = [self.group_proposal([self.media(), self.media(note="Different")]) for _ in range(21)]
        perfect = self.group_proposal([self.media(), self.media()])
        with patch("caidapp.duplicate_hashes.recover_group"):
            first = self.client.get(reverse("caidapp:duplicates"))
            second = self.client.get(reverse("caidapp:duplicates"), {"page": 2})
        self.assertEqual(first.context["page_obj"][0].pk, perfect.pk)
        self.assertEqual([row.pk for row in second.context["page_obj"]], [earlier[-2].pk, earlier[-1].pk])
        with patch("caidapp.duplicate_services.refresh_scan"):
            api = self.client.get(reverse("caidapp:duplicate_scan_matches", args=[perfect.scan.uuid]))
        self.assertEqual(api.json()["results"][0]["uuid"], str(perfect.uuid))

    def test_show_next_follows_match_order(self):
        """Individual review advances to the next perfect match before older conflicting groups."""
        self.group_proposal([self.media(), self.media(note="Different")])
        current = self.group_proposal([self.media(), self.media()])
        following = self.group_proposal([self.media(), self.media()])
        url = reverse("caidapp:duplicate_review", args=[current.uuid])
        preview = self.client.get(url)
        with patch("caidapp.tasks.cleanup_duplicate_files.delay"):
            result = self.client.post(url, {"token": preview.context["token"]})
        self.assertEqual(result.url, reverse("caidapp:duplicate_review", args=[following.uuid]))
