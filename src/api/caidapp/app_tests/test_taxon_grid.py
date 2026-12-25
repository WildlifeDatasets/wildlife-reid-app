"""Integration checks for scoped visual taxon decisions."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from caidapp import bbox_services, models
from django.db import connections, transaction
from django.test import TestCase, TransactionTestCase, skipUnlessDBFeature
from django.urls import reverse

from .factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    LocalityFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)


class TaxonGridTest(TestCase):
    def setUp(self):
        self.member = CaidUserFactory(workgroup_admin=False, can_edit_taxon_data=True, can_edit_other_records=False)
        self.member.workgroup_admin = False
        self.member.can_edit_taxon_data = True
        self.member.can_edit_other_records = False
        self.member.save()
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member, taxon_status="TAID", contains_single_taxon=False)
        self.taxon = TaxonFactory(name="Lynx lynx")
        self.other = TaxonFactory(name="Vulpes vulpes")
        self.annotate = reverse("caidapp:missing_taxon_annotation")
        self.verify = reverse("caidapp:verify_taxa")
        self.absence = self.annotate + "?check=absence"

    def animal(self, taxon=None, media=None, **extra):
        extra.setdefault("bbox_x_center", .4 if media is None else .4 + .15 * media.observations.count())
        return AnimalObservationFactory(
            mediafile=media or MediaFileFactory(parent=self.archive), taxon=taxon,
            bbox_y_center=.5, bbox_width=.3, bbox_height=.4, taxon_verified=False, **extra
        )

    def decision(self, url, rows, action, page=None, **extra):
        page = page or self.client.get(url)
        return self.client.post(url, {
            "selected": [r.pk for r in rows], "grid_action": action, "snapshot": page.context["snapshot"], **extra,
        })

    def undo(self, url):
        token = self.client.get(url).context["undo_token"]
        self.assertTrue(token)
        return self.client.post(url, {"grid_action": "undo", "undo_token": token})

    def test_partition_and_exact_batch_assignment(self):
        missing = self.animal(predicted_taxon=self.taxon)
        vague = self.animal(TaxonFactory(name="Animalia"))
        sibling = self.animal(self.other, missing.mediafile)
        untouched = self.animal(media=missing.mediafile)
        MediaFileFactory(parent=self.archive)
        page = self.client.get(self.annotate)
        self.assertEqual([page.context[k] for k in ("missing_count", "verify_count", "absence_count")], [3, 1, 1])
        self.assertNotContains(page, 'data-detect="')
        self.assertContains(page, f'data-suggest="{self.taxon.pk}"')
        self.assertEqual(self.decision(self.annotate, [missing, vague], "assign", page, target=self.taxon.pk).status_code, 302)
        for row in (missing, vague, sibling, untouched):
            row.refresh_from_db()
        for row in (missing, vague):
            self.assertTrue(row.taxon_verified)
            self.assertEqual(row.updated_by, self.member)
            self.assertEqual(row.taxon, self.taxon)
        self.assertFalse(sibling.taxon_verified)
        self.assertEqual(sibling.taxon, self.other)
        self.assertIsNone(untouched.taxon)
        self.assertEqual(self.undo(self.annotate).status_code, 302)
        missing.refresh_from_db()
        vague.refresh_from_db()
        self.assertIsNone(missing.taxon)
        self.assertFalse(missing.taxon_verified)
        self.assertEqual(vague.taxon.name, "Animalia")

    def test_defer_correct_verify_and_reopen(self):
        row = self.animal()
        self.assertEqual(self.decision(self.annotate, [row], "defer", target=self.other.pk).status_code, 302)
        row.refresh_from_db()
        self.assertEqual(row.taxon, self.other)
        self.assertFalse(row.taxon_verified)
        self.assertEqual(self.decision(self.verify, [row], "correct", target=self.taxon.pk).status_code, 302)
        row.refresh_from_db()
        self.assertEqual(row.taxon, self.taxon)
        self.assertTrue(row.taxon_verified)
        self.archive.refresh_from_db()
        self.assertEqual(self.archive.taxon_status, "TV")
        self.assertEqual(self.undo(self.verify).status_code, 302)
        self.assertEqual(self.decision(self.verify, [row], "return").status_code, 302)
        row.refresh_from_db()
        self.assertIsNone(row.taxon)
        self.assertFalse(row.taxon_verified)

    def test_verification_rejects_other_taxon_forged_ids_and_changed_siblings(self):
        row = self.animal(self.taxon)
        sibling = self.animal(self.other, row.mediafile)
        url = self.verify + f"?taxon={self.taxon.pk}"
        page = self.client.get(url)
        self.assertEqual([c["key"] for c in page.context["cards"]], [row.pk])
        for bad in (sibling, AnimalObservationFactory(taxon=self.taxon, taxon_verified=False)):
            self.assertEqual(self.decision(url, [row, bad], "verify", page).status_code, 409)
        self.assertEqual(self.decision(self.verify, [row], "verify", page).status_code, 409)
        models.AnimalObservation.objects.filter(pk=sibling.pk).update(bbox_width=.1)
        self.assertEqual(self.decision(url, [row], "verify", page).status_code, 409)
        row.refresh_from_db()
        self.assertFalse(row.taxon_verified)
        self.assertEqual(self.decision(url, [row], "verify").status_code, 302)
        sibling.refresh_from_db()
        self.assertFalse(sibling.taxon_verified)
        models.AnimalObservation.objects.filter(pk=row.pk).update(taxon=self.other)
        self.assertEqual(self.undo(url).status_code, 409)

    def test_video_and_ambiguous_boxes_require_individual_review(self):
        video = self.animal(self.taxon, MediaFileFactory(parent=self.archive, media_type="video"))
        row = self.animal(self.taxon)
        ambiguous = AnimalObservationFactory(mediafile=row.mediafile, taxon=self.taxon, taxon_verified=False)
        page = self.client.get(self.verify)
        self.assertEqual(page.context["individual_count"], 2)
        for instance in (ambiguous, video):
            self.assertEqual(self.decision(self.verify, [instance], "verify", page).status_code, 400)
        self.assertEqual(self.decision(self.verify, [ambiguous, video], "verify", page, single_review="1").status_code, 400)
        self.assertEqual(self.decision(self.verify, [row], "verify", page).status_code, 302)
        self.assertEqual(self.decision(self.verify, [video], "verify", single_review="1").status_code, 302)
        ambiguous.refresh_from_db()
        self.assertFalse(ambiguous.taxon_verified)

    def test_batch_does_not_refill_until_requested(self):
        for _ in range(13):
            self.animal(self.taxon)
        page = self.client.get(self.verify)
        first, *remaining = [card["row"] for card in page.context["cards"]]
        self.assertEqual(self.decision(self.verify, [first], "verify", page).status_code, 302)
        retained = self.client.get(self.verify)
        self.assertEqual([card["row"].pk for card in retained.context["cards"]], [r.pk for r in remaining])
        self.assertEqual(self.undo(self.verify).status_code, 302)
        self.assertEqual([card["key"] for card in self.client.get(self.verify).context["cards"]],
                         [first.pk, *(r.pk for r in remaining)])
        self.assertEqual(self.decision(self.verify, [first], "verify").status_code, 302)
        refreshed = self.client.get(self.verify + "?next_batch=1", follow=True)
        self.assertEqual(len(refreshed.context["cards"]), 12)

    def test_duplicate_geometry_and_neighboring_sequence_context(self):
        sequence = SequenceFactory(uploaded_archive=self.archive)
        previous = MediaFileFactory(parent=self.archive, sequence=sequence)
        media = MediaFileFactory(parent=self.archive, sequence=sequence)
        first = self.animal(self.taxon, media, bbox_x_center=.4)
        second = self.animal(self.taxon, media, bbox_x_center=.4)
        following = MediaFileFactory(parent=self.archive, sequence=sequence)
        page = self.client.get(self.verify)
        self.assertEqual(page.context["individual_count"], 2)
        for card in page.context["cards"]:
            self.assertEqual([frame.pk for frame in card["neighbors"]], [previous.pk, following.pk])
        self.assertContains(page, "Inspect individually (2)")
        self.assertEqual(self.decision(self.verify, [first, second], "verify", page).status_code, 400)

    def test_model_disagreement_and_unpredicted_filters(self):
        differs = self.animal(self.taxon, predicted_taxon=self.other)
        matches = self.animal(self.taxon, predicted_taxon=self.taxon)
        unknown = self.animal(self.taxon)
        page = self.client.get(self.verify + "?order=disagreement")
        self.assertEqual([c["key"] for c in page.context["cards"]], [differs.pk, matches.pk, unknown.pk])
        self.animal(predicted_taxon=self.taxon)
        missing = self.animal()
        page = self.client.get(self.annotate + "?order=unpredicted")
        self.assertEqual([c["key"] for c in page.context["cards"]], [missing.pk])

    def test_upload_and_locality_filters_intersect(self):
        locality = LocalityFactory(owner=self.member)
        target = self.animal(self.taxon, MediaFileFactory(parent=self.archive, locality=locality))
        self.animal(self.taxon, MediaFileFactory(parent=self.archive))
        self.animal(self.taxon, MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member), locality=locality))
        page = self.client.get(self.verify, {"uploadedarchive_id": self.archive.pk, "locality_hash": locality.hash})
        self.assertEqual([c["key"] for c in page.context["cards"]], [target.pk])
        self.assertEqual(self.client.get(self.verify, {"uploadedarchive_id": "", "locality_hash": ""}).status_code, 200)

    def test_absence_legacy_and_real_siblings_are_not_bulk_confirmed(self):
        legacy = self.animal(TaxonFactory(name="Nothing"))
        mixed = MediaFileFactory(parent=self.archive)
        self.animal(legacy.taxon, mixed)
        self.animal(self.taxon, mixed)
        page = self.client.get(self.absence)
        self.assertEqual(page.context["absence_count"], 2)
        self.assertEqual(page.context["individual_count"], 2)
        self.assertContains(page, "Conflicting records")
        self.assertEqual(self.decision(self.absence, [mixed], "empty", page).status_code, 400)
        self.assertEqual(self.decision(self.absence, [legacy.mediafile], "empty", page).status_code, 400)

    def test_absence_confirms_only_placeholder_and_undo_restores_review(self):
        media = MediaFileFactory(parent=self.archive)
        other = MediaFileFactory(parent=self.archive)
        other.observations.all().delete()
        self.assertEqual(self.decision(self.absence, [media, other], "empty").status_code, 302)
        for file in (media, other):
            absence = file.observations.get()
            self.assertTrue(absence.is_no_detection_placeholder)
            self.assertTrue(absence.taxon_verified)
            self.assertIsNone(absence.taxon)
        self.assertEqual(self.undo(self.absence).status_code, 302)
        page = self.client.get(self.absence)
        self.assertEqual(page.context["absence_count"], 2)
        self.animal(self.taxon, media)
        self.assertEqual(self.decision(self.absence, [media, other], "empty", page).status_code, 409)
        self.assertFalse(other.observations.get().taxon_verified)

    def test_scoped_pagination_private_mode_and_observer(self):
        for _ in range(13):
            self.animal(self.taxon)
        self.animal(self.taxon, MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member)))
        url = reverse("caidapp:verify_taxa", args=[self.archive.pk])
        session = self.client.session
        session["private_mode"] = True
        session.save()
        page = self.client.get(url)
        self.assertEqual(page.context["verify_count"], 13)
        self.assertEqual(len(page.context["cards"]), 12)
        card = self.client.get(url + "?page=2").context["cards"][0]
        self.assertEqual(self.decision(url, [card["row"]], "verify", page).status_code, 409)
        self.assertNotContains(page, page.context["cards"][0]["media"].original_filename)
        self.member.is_observer = True
        self.member.save()
        self.assertNotContains(self.client.get(url), 'name="grid_action" value="verify"')
        self.assertEqual(self.decision(url, [card["row"]], "verify", page).status_code, 403)

    def proposal(self, media):
        media.refresh_from_db()
        return models.BboxDetectionJob.objects.create(
            batch=uuid.uuid4(), requested_by=self.member, mediafile=media, purpose="suggest", status="succeeded",
            snapshot=bbox_services.observation_snapshot(media),
            result={"status": "ok", "detections": [
                {"bbox": [.1, .2, .4, .5], "confidence": .8}, {"bbox": [.5, .2, .7, .4], "confidence": .9}
            ]},
        )

    def test_accept_image_proposals_reuses_first_placeholder_and_preserves_siblings(self):
        media = MediaFileFactory(parent=self.archive)
        placeholder = media.observations.get()
        job = self.proposal(media)
        self.assertEqual(self.decision(self.absence, [media], "boxes", job=job.pk, add=["0", "1"]).status_code, 403)
        self.member.can_edit_other_records = True
        self.member.save()
        self.assertEqual(self.decision(self.absence, [media], "boxes", job=job.pk, add=["0", "1"]).status_code, 302)
        self.assertEqual(media.observations.count(), 2)
        placeholder.refresh_from_db()
        self.assertFalse(placeholder.is_no_detection_placeholder)
        self.assertFalse(placeholder.taxon_verified)
        self.assertAlmostEqual(placeholder.bbox_width, .3)
        sibling = media.observations.exclude(pk=placeholder.pk).get()
        sibling.taxon = self.taxon
        sibling.taxon_verified = True
        sibling.save()
        self.assertEqual(self.decision(self.annotate, [placeholder], "boxes", job=job.pk, replace="1").status_code, 409)
        job = self.proposal(media)
        self.assertEqual(self.decision(self.annotate, [placeholder], "boxes", job=job.pk, replace="1").status_code, 302)
        sibling.refresh_from_db()
        self.assertTrue(sibling.taxon_verified)
        self.assertEqual(sibling.taxon, self.taxon)
        self.assertEqual(media.observations.count(), 2)

    def test_focused_verify_button_does_not_verify_siblings(self):
        row = self.animal()
        other = self.animal(self.taxon, row.mediafile)
        url = reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[row.mediafile_id])
        response = self.client.post(url, {
            "editor_revision": self.client.get(url).context["editor_revision"],
            "taxa-TOTAL_FORMS": 2, "taxa-INITIAL_FORMS": 2, "verify_row": row.pk,
            "taxa-0-id": row.pk, "taxa-0-taxon": self.taxon.pk,
            "taxa-1-id": other.pk, "taxa-1-taxon": self.taxon.pk,
        })
        self.assertEqual(response.status_code, 302)
        row.refresh_from_db()
        other.refresh_from_db()
        self.assertTrue(row.taxon_verified)
        self.assertFalse(other.taxon_verified)

    def test_correcting_search_match_does_not_prevent_undo(self):
        row = self.animal(self.taxon)
        url = self.verify + "?search=Lynx"
        self.assertEqual(self.decision(url, [row], "correct", target=self.other.pk).status_code, 302)
        self.assertEqual(self.undo(url).status_code, 302)
        row.refresh_from_db()
        self.assertEqual(row.taxon, self.taxon)
        self.assertFalse(row.taxon_verified)

    def test_refill_preserves_later_page(self):
        for _ in range(26):
            self.animal(self.taxon)
        url = self.verify + "?page=2"
        page = self.client.get(url)
        rows = [card["row"] for card in page.context["cards"]]
        self.assertEqual(self.decision(url, rows[:1], "verify", page).status_code, 302)
        refill = self.client.get(url + "&next_batch=1", follow=True)
        self.assertEqual(refill.context["page_obj"].number, 2)
        self.assertEqual([card["row"] for card in refill.context["cards"]][:11], rows[1:])

    def test_common_name_search(self):
        self.taxon.common_name = "Eurasian lynx"
        self.taxon.save()
        row = self.animal(self.taxon)
        self.assertContains(self.client.get(self.annotate + "?search=Eurasian"), "Missing taxa")
        page = self.client.get(self.verify + "?search=Eurasian")
        self.assertEqual([card["key"] for card in page.context["cards"]], [row.pk])
        self.assertContains(page, "Lynx lynx (Eurasian lynx)")

    def test_independent_review_follows_assignment_author(self):
        group = self.member.workgroup
        group.require_independent_taxon_review = True
        group.save()
        reviewer = CaidUserFactory()
        reviewer.workgroup = group
        reviewer.can_edit_taxon_data = True
        reviewer.save()
        row = self.animal()
        page = self.client.get(self.annotate)
        self.assertNotContains(page, 'value="assign"')
        self.assertEqual(self.decision(self.annotate, [row], "assign", page, target=self.taxon.pk).status_code, 403)
        self.assertEqual(self.decision(self.annotate, [row], "defer", page, target=self.taxon.pk).status_code, 302)
        models.AnimalObservation.objects.filter(pk=row.pk).update(updated_by=reviewer)
        self.assertEqual(self.client.get(self.verify).context["verify_count"], 0)
        self.client.force_login(reviewer.user)
        page = self.client.get(self.verify)
        self.assertEqual(page.context["verify_count"], 1)
        self.assertEqual(self.decision(self.verify, [row], "correct", page, target=self.other.pk).status_code, 403)
        response = self.decision(self.verify, [row], "correct_pending", page, target=self.other.pk)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.client.get(self.verify).context["verify_count"], 0)
        self.client.force_login(self.member.user)
        self.assertEqual(self.decision(self.verify, [row], "verify").status_code, 302)
        row.refresh_from_db()
        self.assertTrue(row.taxon_verified)
        self.assertEqual(row.taxon_assigned_by, reviewer)

    def test_conflicting_legacy_record_can_be_reclassified_without_confirming_absence(self):
        legacy = self.animal(TaxonFactory(name="Nothing"))
        sibling = self.animal(self.taxon, legacy.mediafile)
        self.assertEqual(self.decision(self.verify, [sibling], "verify").status_code, 302)
        page = self.client.get(self.absence)
        self.assertEqual(page.context["absence_count"], 1)
        url = reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[legacy.mediafile_id]) + "?grid=1"
        review = self.client.get(url)
        self.assertNotContains(review, "data-empty name=")
        response = self.client.post(url, {
            "editor_revision": review.context["editor_revision"],
            "taxa-TOTAL_FORMS": 2, "taxa-INITIAL_FORMS": 2, "verify_row": legacy.pk,
            "taxa-0-id": legacy.pk, "taxa-0-taxon": self.other.pk,
            "taxa-1-id": sibling.pk, "taxa-1-taxon": self.taxon.pk,
        })
        self.assertEqual(response.status_code, 302)
        self.archive.refresh_from_db()
        self.assertEqual(self.archive.taxon_status, "TV")
        self.assertEqual(self.client.get(self.absence).context["absence_count"], 0)
        sibling.refresh_from_db()
        self.assertEqual(sibling.taxon, self.taxon)
        self.assertTrue(sibling.taxon_verified)

    def test_sequence_neighbors_handle_equal_times_and_undated_frames(self):
        sequence = SequenceFactory(uploaded_archive=self.archive)
        first = MediaFileFactory(parent=self.archive, sequence=sequence)
        second = MediaFileFactory(parent=self.archive, sequence=sequence, captured_at=first.captured_at)
        third = MediaFileFactory(parent=self.archive, sequence=sequence, captured_at=None)
        last = MediaFileFactory(parent=self.archive, sequence=sequence, captured_at=None)
        for media in (first, second, third, last):
            self.animal(self.taxon, media)
        cards = self.client.get(self.verify).context["cards"]
        self.assertEqual({c["media"].pk: c["neighbors"] for c in cards}, {
            first.pk: [second], second.pk: [first, third], third.pk: [second, last], last.pk: [third],
        })


class ConcurrentTaxonReviewTest(TransactionTestCase):
    @skipUnlessDBFeature("has_select_for_update")
    def test_last_two_decisions_finish_the_same_upload(self):
        archive = UploadedArchiveFactory(taxon_status="TKN")
        rows = [
            AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon_verified=False)
            for _ in range(2)
        ]
        both_written = Barrier(2, timeout=10)

        def verify(pk):
            try:
                with transaction.atomic():
                    current = models.UploadedArchive.objects.get(pk=archive.pk)
                    models.AnimalObservation.objects.filter(pk=pk).update(taxon_verified=True)
                    both_written.wait()
                    current.update_status()
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(verify, [row.pk for row in rows]))
        archive.refresh_from_db()
        self.assertEqual(archive.taxon_status, "TV")
