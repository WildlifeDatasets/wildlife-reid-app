from unittest.mock import patch

from caidapp import models, tasks, views
from caidapp.app_tests.factories import CaidUserFactory, IndividualIdentityFactory, TaxonFactory, UploadedArchiveFactory
from caidapp.services.home_dashboard import (
    build_home_dashboard_payload,
    refresh_workgroup_home_dashboard_snapshot,
    render_home_dashboard_context,
)
from caidapp.services.workgroup_next_steps import build_next_steps
from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone


class HomeDashboardQueriesTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        """Create a workgroup and user for dashboard query tests."""
        cls.member = CaidUserFactory()
        cls.member.workgroup_admin = True
        cls.member.show_taxon_classification = False
        cls.member.save(update_fields=["workgroup_admin", "show_taxon_classification"])
        cls.group = cls.member.workgroup
        cls.taxon = TaxonFactory(name="Lynx lynx")
        cls.other_taxon = TaxonFactory(name="Canis lupus")
        cls.model = models.IdentificationModel.objects.create(name="Initialized model")
        cls.group.default_taxon_for_identification = cls.taxon
        cls.group.identification_model = cls.model
        cls.group.identification_initialized_model = cls.model
        cls.group.save()
        cls.identity = IndividualIdentityFactory(owner_workgroup=cls.group)

    def make_archive(self, **archive_fields):
        """Create an archive with the requested workflow and import state."""
        fields = {"owner": self.member, "is_for_identification": True, **archive_fields}
        return UploadedArchiveFactory(**fields)

    def make_mediafile(self, archive, media_type="image"):
        """Create a media file in the supplied archive."""
        return models.MediaFile.objects.create(parent=archive, media_type=media_type)

    def observe(self, mediafile, **observation_fields):
        """Create a test observation on the supplied media file."""
        fields = {"taxon": self.taxon, "taxon_verified": True, **observation_fields}
        return models.AnimalObservation.objects.create(mediafile=mediafile, **fields)

    def test_pending_archives_and_home_recommendation_scale_at_constant_query_count(self):
        """Keep archive and dashboard recommendation queries constant as the collection grows."""
        pending = set()
        baseline = None
        for size in (1, 10, 100):
            while len(pending) < size:
                archive = self.make_archive()
                mediafile = self.make_mediafile(archive)
                self.observe(mediafile)
                if not pending:
                    self.observe(mediafile, identity=self.identity, identity_is_representative=True)
                pending.add(archive.pk)

            with self.subTest(archives=size):
                with self.assertNumQueries(1):
                    ids = set(
                        tasks.get_uploaded_archives_pending_identification(self.group).values_list("pk", flat=True)
                    )
                self.assertEqual(ids, pending)
                with CaptureQueriesContext(connection) as queries:
                    recommendation = views._home_next_step(self.member)
                self.assertEqual(recommendation["url"], reverse("caidapp:pre_identify"))
                if baseline is None:
                    baseline = len(queries)
                self.assertLessEqual(len(queries), baseline)
                self.assertLessEqual(len(queries), 5)

    def test_pending_archives_match_existing_run_selection(self):
        """Use the same archive eligibility for the dashboard and identification runs."""
        default = self.make_archive()
        default_media = self.make_mediafile(default)
        self.observe(default_media, identity=self.identity)
        self.observe(default_media)
        override = self.make_archive(taxon_for_identification=self.other_taxon)
        self.observe(self.make_mediafile(override), taxon=self.other_taxon)
        siblings = self.make_archive(taxon_for_identification=self.other_taxon)
        siblings_media = self.make_mediafile(siblings)
        self.observe(siblings_media, taxon=self.other_taxon, identity=self.identity)
        self.observe(siblings_media)
        identified = self.make_archive()
        self.observe(self.make_mediafile(identified), identity=self.identity)
        self.make_mediafile(self.make_archive())  # Placeholder only.
        other_workgroup = CaidUserFactory()
        for archive in (
            self.make_archive(owner=other_workgroup),
            self.make_archive(import_finished=False),
            self.make_archive(is_for_identification=False),
        ):
            self.observe(self.make_mediafile(archive))

        candidates = models.UploadedArchive.objects.filter(
            owner__workgroup=self.group, import_finished=True, is_for_identification=True
        )
        for restrict_taxon, expected in (
            (True, {default.pk, override.pk}),
            (False, {default.pk, override.pk, siblings.pk}),
        ):
            with self.subTest(restrict_taxon=restrict_taxon):
                self.group.check_taxon_before_identification = restrict_taxon
                self.group.save(update_fields=["check_taxon_before_identification"])
                legacy_ids = {
                    archive.pk
                    for archive in candidates
                    if tasks.resolve_identification_selection(self.group, uploaded_archive=archive)[0].exists()
                }
                with self.assertNumQueries(1):
                    ids = set(
                        tasks.get_uploaded_archives_pending_identification(self.group).values_list("pk", flat=True)
                    )
                self.assertEqual(ids, expected)
                self.assertEqual(ids, legacy_ids)

    def test_empty_workgroup_skips_reference_and_manual_candidate_queries(self):
        """Skip representative and manual candidate lookups for an empty workgroup."""
        self.identity.delete()
        with patch.object(models.WorkGroup, "mediafiles_for_train_or_init_identification") as references:
            with CaptureQueriesContext(connection) as queries:
                self.assertIsNone(views._home_next_step(self.member))
            references.assert_not_called()
        self.assertLessEqual(len(queries), 2)

        with patch("caidapp.models.filter_mediafiles_with_missing_identity") as eligible:
            steps = build_next_steps(self.group)
            eligible.assert_not_called()
        self.assertEqual([step.code for step in steps], ["no_uploads", "no_identities"])

        with patch("caidapp.services.home_dashboard._chart_data") as charts:
            context = render_home_dashboard_context(self.member)
            charts.assert_not_called()
        self.assertEqual(context["media_totals"]["total_mediafiles"], 0)
        self.assertEqual(context["monthly_uploads"], [])

    def test_selected_model_controls_run_recommendation(self):
        """Recommend an identification run only when the selected model is ready."""
        mediafile = self.make_mediafile(self.make_archive())
        self.observe(mediafile, identity=self.identity, identity_is_representative=True)
        self.observe(mediafile)
        self.assertIsNone(self.group.identification_init_at)
        self.assertEqual(views._home_next_step(self.member)["label"], "Run identification")

        self.group.identification_init_at = timezone.now()
        self.group.identification_model = models.IdentificationModel.objects.create(name="Uninitialized model")
        self.group.save(update_fields=["identification_init_at", "identification_model"])
        self.assertEqual(views._home_next_step(self.member)["label"], "Init identification")
        self.assertIsNone(views._home_next_step(self.member, refresh_scheduled=True))
        models.IdentificationRunStatistic.objects.create(workgroup=self.group, operation="init")
        self.assertIsNone(views._home_next_step(self.member))

    def test_confirmation_count_matches_pending_observations(self):
        """Use the number of pending observations for the confirmation recommendation."""
        mediafile = self.make_mediafile(self.make_archive())
        identified = self.observe(mediafile, identity=self.identity)
        actionable = [self.observe(mediafile), self.observe(mediafile)]
        placeholder = self.make_mediafile(self.make_archive()).observations.get()
        foreign = self.observe(self.make_mediafile(self.make_archive(owner=CaidUserFactory())))
        for observation in [identified, placeholder, foreign, *actionable]:
            models.MediafilesForIdentification.objects.create(observation=observation)

        recommendation = views._home_next_step(self.member)
        self.assertEqual(recommendation["url"], reverse("caidapp:get_individual_identity"))
        self.assertEqual(recommendation["count"], 2)
        self.assertEqual(recommendation["count"], views._identification_queue(self.group).count())

    def test_observer_has_no_workflow_queries_or_recommendation(self):
        """Skip edit recommendations and related workflow queries for observers."""
        self.observe(self.make_mediafile(self.make_archive()))
        self.member.workgroup_admin = False
        self.member.is_observer = True
        self.member.show_taxon_classification = True
        with self.assertNumQueries(0):
            self.assertIsNone(views._home_next_step(self.member))

        self.member.save(update_fields=["workgroup_admin", "is_observer", "show_taxon_classification"])
        self.client.force_login(self.member.user)
        response = self.client.get(reverse("caidapp:dash_identities"))
        self.assertIsNone(response.context["next_action"])
        self.assertNotContains(response, reverse("caidapp:manual_identification"))
        snapshot = models.IdentificationDashboardSnapshot.objects.get(workgroup=self.group)
        self.assertEqual(snapshot.payload["primary_next_step"]["code"], "manual_identification")

    def test_empty_workgroup_dashboard_does_not_prompt_observer_to_upload(self):
        """Keep upload prompts out of an observer's empty dashboard."""
        self.member.workgroup_admin = False
        self.member.is_observer = True
        self.member.save(update_fields=["workgroup_admin", "is_observer"])
        self.client.force_login(self.member.user)

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertIsNone(response.context["next_action"])
        self.assertNotContains(response, "?upload_target=identification")

    def test_automatic_work_is_not_recommended_for_video_only_or_non_admin(self):
        """Filter automatic identification prompts by media type and workgroup role."""
        video = self.make_mediafile(self.make_archive(), media_type="video")
        self.observe(video, identity=self.identity, identity_is_representative=True)
        self.observe(video)
        self.assertEqual(views._home_next_step(self.member)["label"], "Manual identification")

        self.observe(self.make_mediafile(self.make_archive()))
        self.member.workgroup_admin = False
        self.assertEqual(views._home_next_step(self.member)["label"], "Manual identification")

    def test_taxon_recommendation_counts_only_queries_it_reaches(self):
        """Stop querying lower-priority taxon queues once a recommendation is found."""
        self.member.show_taxon_classification = True
        archive = self.make_archive(is_for_identification=False)
        mediafile = self.make_mediafile(archive)
        with self.assertNumQueries(1):
            recommendation = views._home_next_step(self.member)
        self.assertEqual((recommendation["label"], recommendation["count"]), ("Annotate missing taxa", 1))

        self.observe(mediafile, taxon_verified=False)
        with self.assertNumQueries(2):
            recommendation = views._home_next_step(self.member)
        self.assertEqual((recommendation["label"], recommendation["count"]), ("Verify taxa", 1))

    def test_snapshot_payload_reuses_the_chart_aggregates_for_summary(self):
        """Reuse the chart queries to build summary counts."""
        archive = self.make_archive()
        self.make_mediafile(archive)
        self.make_mediafile(archive, media_type="video")
        mediafiles = models.MediaFile.objects.filter(parent=archive)

        with self.assertNumQueries(2):
            payload = build_home_dashboard_payload(mediafiles)
        self.assertEqual(payload["summary"], {"total_mediafiles": 2, "images_count": 1, "videos_count": 1})

    def test_snapshot_context_keeps_personal_charts_separate_and_group_totals_live(self):
        """Separate personal statistics from workgroup snapshots and refresh group totals live."""
        archive = self.make_archive()
        self.observe(self.make_mediafile(archive))
        colleague = CaidUserFactory()
        colleague.workgroup = self.group
        colleague.save(update_fields=["workgroup"])
        colleague_archive = self.make_archive(owner=colleague)
        self.observe(self.make_mediafile(colleague_archive, media_type="video"), taxon=self.other_taxon)
        snapshot = refresh_workgroup_home_dashboard_snapshot(self.group)
        snapshot.payload.update(media_type_counts=[], monthly_uploads=[])
        snapshot.save(update_fields=["payload"])
        self.make_mediafile(archive)

        with patch("caidapp.services.home_dashboard._chart_data") as charts:
            group = render_home_dashboard_context(self.member)
            charts.assert_not_called()
        self.assertEqual(group["home_dashboard_source"], "daily snapshot")
        self.assertEqual(group["media_totals"]["total_mediafiles"], 3)
        self.assertEqual(group["monthly_uploads"][0]["image"], 1)

        with CaptureQueriesContext(connection) as queries:
            personal = render_home_dashboard_context(self.member, personal=True)
        self.assertTrue(all("homedashboardsnapshot" not in query["sql"].lower() for query in queries))
        self.assertEqual(personal["home_dashboard_source"], "live")
        self.assertEqual(personal["media_totals"]["total_mediafiles"], 2)
        self.assertEqual(personal["monthly_uploads"][0]["video"], 0)
        self.assertEqual(personal["top_taxa"], [{"taxon__name": self.taxon.name, "count": 1}])
