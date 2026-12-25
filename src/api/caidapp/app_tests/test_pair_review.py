from tempfile import TemporaryDirectory
from unittest.mock import patch

from caidapp import beta_review, pair_review
from caidapp.models import (
    AnimalObservation,
    EmbeddingProfile,
    ObservationEmbedding,
    ObservationPairAnnotation,
    WorkflowSelection,
)
from caidapp.observation_embeddings import database_input
from django.test import TestCase
from django.urls import reverse

from .factories import AnimalObservationFactory, CaidUserFactory, MediaFileFactory


class PairReviewTests(TestCase):
    def setUp(self):
        """Log in the owner of a media file with three observations and use temporary storage."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(self.settings(MEDIA_ROOT=directory.name, PRIVATE_DATA_PATH=directory.name))
        self.media = MediaFileFactory()
        self.user = self.media.parent.owner
        self.client.force_login(self.user.user)
        self.a, self.b, self.c = AnimalObservationFactory.create_batch(
            3,
            mediafile=self.media,
            bbox_x_center=0.4,
            bbox_y_center=0.5,
            bbox_width=0.3,
            bbox_height=0.2,
        )
        self.url = reverse("caidapp:beta_review")

    def start(self, *items):
        """Start a pair review for the given observations and return its URL."""
        return self.client.post(
            self.url,
            {
                "btnAnnotatePairs": "1",
                "selected_observation_ids": [item.pk for item in items],
            },
        ).url

    def run_job(self, url):
        """Run the queued pair review job for the selection in the URL and return its final state."""
        selection = WorkflowSelection.objects.get(pk=url.split("selection=")[1])
        token = selection.payload["job"]["token"]
        pair_review.compute.run(str(selection.pk), token)
        selection.refresh_from_db()
        job = selection.payload["job"]
        self.assertNotEqual(job["status"], "failed", job)
        return job

    def test_decide_resume_correct_and_download_without_assigning_identities(self):
        """Save one answer per pair, allow revising it and export it without assigning identities."""
        library = self.client.get(reverse("caidapp:library"))
        self.assertNotContains(library, "β-Stability")
        self.assertNotContains(library, "btnAnnotatePairs")
        self.assertContains(self.client.get(self.url), "Annotate pairs")
        url = self.start(self.b, self.a)
        page = self.client.get(url)
        self.assertContains(page, "data-box=", count=2)
        answer = {"pair": page.context["pair_key"], "decision": "correct"}
        self.client.post(url, answer)
        self.client.post(url, answer)
        self.assertEqual(ObservationPairAnnotation.objects.count(), 1)
        resumed = self.start(self.a, self.b)
        self.assertContains(self.client.get(resumed), "1 answer saved")
        revise = resumed + "&revise=1"
        self.assertContains(self.client.get(revise), "Your last answer")
        self.client.post(revise, {"pair": self.client.get(revise).context["pair_key"], "decision": "incorrect"})
        self.assertEqual(ObservationPairAnnotation.objects.get().decision, "incorrect")
        self.assertContains(self.client.get(resumed), "Pair reviewed")
        csv = self.client.get(resumed + "&download=1")
        self.assertContains(csv, f"{self.a.uuid},{self.b.uuid},incorrect")
        self.assertFalse(self.media.observations.filter(identity__isnull=False).exists())

    def test_reject_stale_invalid_and_unauthorized_answers(self):
        """Reject invalid decisions, answers for a changed bbox and answers from other or unauthorized members."""
        url = self.start(self.a, self.b)
        pair = self.client.get(url).context["pair_key"]
        self.assertEqual(
            self.client.post(url, {"pair": pair, "decision": "invalid"}).status_code,
            400,
        )
        AnimalObservation.objects.filter(pk=self.a.pk).update(bbox_width=0.6)
        answer = {"pair": pair, "decision": "correct"}
        self.client.post(url, answer)
        other = CaidUserFactory(workgroup=self.user.workgroup)
        self.client.force_login(other.user)
        self.assertRedirects(self.client.get(url), self.url, fetch_redirect_response=False)
        self.user.workgroup_admin = False
        self.user.can_edit_identity_data = False
        self.user.save()
        self.client.force_login(self.user.user)
        self.assertEqual(self.client.post(url, answer).status_code, 403)
        self.assertFalse(ObservationPairAnnotation.objects.exists())

    def test_skip_placeholders_and_videos(self):
        """Skip no-detection placeholders and video observations when starting a pair review."""
        empty = MediaFileFactory(parent=self.media.parent).observations.first()
        video = AnimalObservationFactory(mediafile=MediaFileFactory(parent=self.media.parent, media_type="video"))
        page = self.client.get(self.start(empty, video, self.a, self.b))
        self.assertEqual(page.context["ids"], [self.a.pk, self.b.pk])
        self.assertEqual(page.context["skipped"], 2)
        self.assertEqual(self.start(self.a, video), self.url)

    def test_guided_review_uses_shared_current_embeddings_and_updates_groups(self):
        """Propose pairs from stored embeddings, regroup after an answer and flag a changed bbox."""
        url = self.start(self.a, self.b, self.c)
        self.assertContains(self.client.get(url), "Waiting for the review worker")
        missing = self.run_job(url)
        self.assertContains(self.client.get(url), "Generate embeddings to start guided review")
        profile = EmbeddingProfile.objects.create(dimension=2, specification={"dimension": 2})
        for item, vector in zip([self.a, self.b, self.c], [[1, 0], [0.8, 0.6], [0.8, -0.6]]):
            ObservationEmbedding.objects.create(
                observation=item,
                profile=profile,
                vector=vector,
                input_specification=database_input(item),
                input_fingerprint=str(item.pk),
            )
        self.client.post(url, {"retry": missing["token"]})
        self.run_job(url)
        page = self.client.get(url)
        self.assertContains(page, "β-Stability review")
        self.assertEqual(page.context["items"], [self.a, self.b])
        self.assertEqual(len(page.context["groups"]), 3)
        self.client.post(url, {"pair": page.context["pair_key"], "decision": "correct"})
        with (
            patch("caidapp.beta_review._prepare", side_effect=AssertionError("expected warm graph")),
            patch("caidapp.pair_review._load_vectors", side_effect=AssertionError("expected cached vectors")),
        ):
            self.run_job(url)
        updated = self.client.get(url)
        self.assertEqual(updated.context["reviewed"], 1)
        self.assertEqual(len(updated.context["groups"]), 2)
        groups = self.client.get(url + "&download=groups")
        self.assertContains(groups, f"{self.a.uuid},1,{profile.uuid}")
        self.assertContains(groups, f"{self.b.uuid},1,{profile.uuid}")
        self.assertContains(groups, f"{self.c.uuid},2,{profile.uuid}")
        self.assertNotEqual(updated.context["items"], [self.a, self.b])
        AnimalObservation.objects.filter(pk=self.a.pk).update(bbox_width=0.6)
        self.assertContains(self.client.get(url), "Review needs an update")

    def test_guided_review_uses_upstream_engine_with_contiguous_nodes(self):
        """Map sparse observation ids onto the upstream engine and advance after an undecided answer."""
        from beta_stability.stability.algorithm import BetaStabilityAlgorithm

        vectors = {7: [1, 0], 24: [0.8, 0.6], 900: [0.8, -0.6]}
        ids = sorted(vectors)
        engine, batch = beta_review._prepare(ids, vectors)
        self.assertIsInstance(engine, BetaStabilityAlgorithm)
        labels, pair, _ = beta_review.suggest(vectors, [])
        self.assertEqual(set(labels), set(ids))
        self.assertEqual(pair, tuple(sorted(ids[i] for i in batch[0][:2])))
        expected = engine.step([(*batch[0][:2], None, "ui_human")])
        updated, next_pair, _ = beta_review.suggest(vectors, [(*pair, "cant_tell")])
        self.assertEqual(labels, updated)
        self.assertNotEqual(next_pair, pair)
        self.assertEqual(next_pair, tuple(sorted(ids[i] for i in expected[0][:2])) if expected else None)

    def test_identical_embeddings_do_not_result_in_false_stability(self):
        """Raise an invalid threshold error when all embeddings are identical."""
        with self.assertRaises(beta_review.InvalidThreshold):
            beta_review.suggest({pk: [1, 0] for pk in (4, 17, 52)}, [])

    def add_embeddings(self, items):
        """Store a reproducible random embedding for each of the given observations."""
        import numpy as np

        profile = EmbeddingProfile.objects.create(dimension=16, specification={"dimension": 16})
        rng = np.random.default_rng(42)
        ObservationEmbedding.objects.bulk_create(
            [
                ObservationEmbedding(
                    observation=item,
                    profile=profile,
                    vector=rng.normal(size=16).tolist(),
                    input_specification=database_input(item),
                    input_fingerprint=str(item.pk),
                )
                for item in items
            ]
        )

    def test_contested_pair_allows_new_request_but_not_duplicate_submission(self):
        """Record a second attempt for a contested pair but ignore a duplicate submission."""
        url = self.start(self.a, self.b, self.c)
        labels = {item.pk: 0 for item in (self.a, self.b, self.c)}
        self.add_embeddings([self.a, self.b, self.c])
        with patch("caidapp.beta_review.suggest", return_value=(labels, (self.a.pk, self.b.pk), True)):
            self.run_job(url)
            page = self.client.get(url)
            first = {"pair": page.context["pair_key"], "decision": "correct"}
            self.client.post(url, first)
            self.client.post(url, first)
            self.assertEqual(ObservationPairAnnotation.objects.count(), 1)
            self.run_job(url)
            repeated = self.client.get(url)
            self.assertContains(repeated, "requested another review")
            self.client.post(url, {"pair": repeated.context["pair_key"], "decision": "cant_tell"})
            self.assertEqual(
                list(ObservationPairAnnotation.objects.order_by("attempt").values_list("attempt", "decision")),
                [(1, "correct"), (2, "cant_tell")],
            )

    def test_large_review_is_queued_private_and_paginated(self):
        """Queue a large review after commit, paginate its groups and hide it from other members."""
        items = AnimalObservationFactory.create_batch(103, mediafile=self.media)
        with patch.object(pair_review.compute, "apply_async") as publish, self.captureOnCommitCallbacks(execute=True):
            url = self.start(*items)
            publish.assert_not_called()
        publish.assert_called_once()
        key, token = publish.call_args.kwargs["args"]
        self.assertEqual(key, url.split("selection=")[1])
        history = reverse("caidapp:pair_review") + "?history=1"
        self.assertContains(self.client.get(history), key)
        self.assertContains(self.client.get(url), "Waiting for the review worker")
        self.add_embeddings(items)
        with patch("caidapp.beta_review.suggest", wraps=beta_review.suggest) as engine:
            pair_review.compute.run(key, token)
            pair_review.compute.run(key, token)
            page = self.client.get(url)
            self.assertContains(page, "Proposed groups CSV")
            self.assertEqual(len(page.context["group_page"]), 48)
            self.assertEqual(len(self.client.get(url + "&page=3").context["group_page"]), 7)
            self.assertEqual(len(self.client.get(url + "&download=groups").content.splitlines()), 104)
            engine.assert_called_once()
        self.client.force_login(CaidUserFactory(workgroup=self.user.workgroup).user)
        self.assertNotContains(self.client.get(history), key)
        self.assertRedirects(self.client.get(url), self.url, fetch_redirect_response=False)

    def test_publish_failure_and_retry_ignore_late_delivery(self):
        """Report a failed publish and ignore a delivery carrying the superseded token after a retry."""
        with (
            patch.object(pair_review.compute, "apply_async", side_effect=RuntimeError),
            self.captureOnCommitCallbacks(execute=True),
        ):
            url = self.start(self.a, self.b, self.c)
        page = self.client.get(url)
        self.assertContains(page, "Could not queue the review")
        token = page.context["job"]["token"]
        self.client.post(url, {"retry": token})
        pair_review.compute.run(url.split("selection=")[1], token)
        self.assertContains(self.client.get(url), "Waiting for the review worker")

    def test_large_mode_rechecks_weak_bridges_before_declaring_completion(self):
        """Request a weak bridge pair again before reporting a large review as complete."""
        from beta_stability.stability.graph import EdgeLabel, StabilityGraph

        vectors = {i: [1, i] for i in range(3)}
        engine, _ = beta_review._prepare(sorted(vectors), vectors)
        engine.graph = StabilityGraph()
        engine.graph.add_edge(0, 1, EdgeLabel.POSITIVE, 0.9, ranker="embedding_1")
        engine.graph.add_edge(1, 2, EdgeLabel.POSITIVE, 0.1, ranker="embedding_1")
        engine.phase = "ACTIVE_REVIEW"
        original = engine.step([])
        self.assertEqual(original, [])
        batch, unresolved = beta_review._check_completion(engine, original)
        self.assertTrue(unresolved)
        self.assertEqual(set(batch[0][:2]), {1, 2})
        next_batch = engine.step([(1, 2, None, "ui_human")])
        self.assertEqual(beta_review._check_completion(engine, next_batch), ([], True))

    def test_block_neighbors_preserve_exact_scores_and_neighbor_sets(self):
        """Match the upstream scores, positive pair counts and top neighbor edges with blocked neighbors."""
        import numpy as np
        from beta_stability.algorithm_preparation import count_pccs_from_all_positives
        from beta_stability.embeddings.embeddings import Embeddings
        from caidapp.beta_neighbors import BlockNeighbors

        vectors = np.random.default_rng(42).normal(size=(155, 16))
        original = Embeddings(vectors, dict(enumerate(range(len(vectors)))), print_func=lambda *_: None)
        blocked = BlockNeighbors(original)
        np.testing.assert_allclose(blocked.get_all_scores(), original.get_all_scores(), atol=1e-12)
        for threshold in (0.6, 0.82, 0.99):
            self.assertEqual(
                count_pccs_from_all_positives(blocked, threshold), count_pccs_from_all_positives(original, threshold)
            )
        self.assertEqual(
            {(a, b) for a, b, _ in blocked.get_edges(topk=10)},
            {(a, b) for a, b, _ in original.get_edges(topk=10, target_edges=0)},
        )

    def test_large_mode_queues_and_resumes_with_current_answers(self):
        """Report a large-mode review as busy until its job finishes."""
        items = [self.a, self.b, self.c]
        self.add_embeddings(items)
        url = self.client.post(
            self.url,
            {
                "btnAnnotatePairs": "large",
                "selected_observation_ids": [item.pk for item in items],
            },
        ).url
        self.assertTrue(self.client.get(url + "&status=1").json()["busy"])
        self.run_job(url)
        self.assertFalse(self.client.get(url + "&status=1").json()["busy"])
        self.assertContains(self.client.get(url), "Large selection mode")

    def test_embedding_request_uses_saved_review_scope(self):
        """Start embeddings for the saved review observations and reject another member's request."""
        from django.core.exceptions import ValidationError

        url = self.start(self.a, self.b, self.c)
        endpoint = reverse("caidapp:embedding_run_start") + "?" + url.split("?")[1]
        with patch("caidapp.embedding_runs.create_embedding_run", side_effect=ValidationError("test")) as start:
            self.client.post(endpoint, {"scope": "pair_review"})
            self.assertEqual(start.call_args.kwargs["observation_ids"], [self.a.pk, self.b.pk, self.c.pk])
            self.client.force_login(CaidUserFactory(workgroup=self.user.workgroup).user)
            self.assertEqual(self.client.post(endpoint, {"scope": "pair_review"}).status_code, 403)
            start.assert_called_once()
