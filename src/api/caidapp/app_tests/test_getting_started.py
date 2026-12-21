from django.test import TestCase
from django.urls import reverse

from ..services.home_dashboard import getting_started
from .factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)


class GettingStartedTest(TestCase):
    def setUp(self):
        """Log in a new member and resolve the home URL."""
        self.member = CaidUserFactory()
        self.client.force_login(self.member.user)
        self.home = reverse("caidapp:home")

    def test_empty_collection_leads_with_upload_and_sample_page_has_a_way_back(self):
        """Place the upload step before the workflows on an empty home page and link sample data back to Home."""
        body = self.client.get(self.home).content.decode()
        self.assertLess(body.index('class="next-step"'), body.index('class="workflows"'))
        samples = self.client.get(reverse("caidapp:sample_data"))
        self.assertContains(samples, "No sample files")
        self.assertContains(samples, "Back to Home")

    def test_one_species_skips_classification_and_preselects_identification(self):
        """Offer a three-step identification checklist by default and a five-step one for the mixed guide."""
        response = self.client.get(self.home)
        self.assertEqual(len(response.context["checklist"]["steps"]), 3)
        self.assertContains(response, reverse("caidapp:new_upload") + "?upload_target=identification")
        self.assertNotContains(response, "Finish taxon processing")
        mixed = self.client.get(self.home, {"guide": "mixed"})
        self.assertContains(mixed, reverse("caidapp:new_upload") + "?upload_target=taxon_processing")
        self.assertEqual(len(mixed.context["checklist"]["steps"]), 5)

    def test_latest_personal_upload_selects_path_and_separates_progress(self):
        """Select the checklist path from the latest personal upload and count progress per path."""
        MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member))
        single = UploadedArchiveFactory(owner=self.member, contains_single_taxon=True, is_for_identification=True)
        AnimalObservationFactory(mediafile__parent=single, taxon_verified=True)
        checklist = getting_started(self.member, personal=False)
        self.assertEqual(checklist["path"], "single")
        self.assertEqual(checklist["completed"], 1)
        mixed = getting_started(self.member, personal=False, path="mixed")
        self.assertEqual(mixed["completed"], 2)
        self.assertFalse(mixed["steps"][2]["done"])
        self.member.show_taxon_classification = False
        self.assertIsNone(getting_started(self.member, personal=False, path="mixed")["path"])

    def test_collection_scope_and_permissions(self):
        """Count workgroup progress in the collection scope only and trim steps to the member's permissions."""
        peer = CaidUserFactory()
        peer.workgroup = self.member.workgroup
        peer.save(update_fields=["workgroup"])
        media = MediaFileFactory(parent=UploadedArchiveFactory(owner=peer))
        self.assertEqual(getting_started(self.member, personal=False)["completed"], 1)
        AnimalObservationFactory(
            mediafile=media, taxon_verified=True, identity=IndividualIdentityFactory(owner_workgroup=peer.workgroup)
        )
        self.assertEqual(getting_started(self.member, personal=False)["completed"], 3)
        self.assertEqual(getting_started(self.member, personal=True)["completed"], 0)
        self.member.show_reid = False
        self.assertEqual(len(getting_started(self.member, personal=False)["steps"]), 4)
        self.member.workgroup_admin = False
        self.member.is_observer = True
        self.assertEqual(len(getting_started(self.member, personal=False)["steps"]), 1)

    def test_observer_can_hide_and_restore_without_changing_other_accounts(self):
        """Let an observer hide and restore the checklist without affecting another account."""
        self.member.workgroup_admin = False
        self.member.is_observer = True
        self.member.save()
        url = reverse("caidapp:checklist_visibility")
        self.assertEqual(self.client.get(url).status_code, 405)
        response = self.client.post(url, {"action": "hide", "scope": "personal"})
        self.assertEqual(response.url, self.home + "?scope=personal#getting-started")
        self.assertContains(self.client.get(self.home), "Show checklist")
        self.client.force_login(CaidUserFactory().user)
        self.assertContains(self.client.get(self.home), "Hide checklist")
        self.client.force_login(self.member.user)
        self.client.post(url, {"action": "show"})
        self.assertContains(self.client.get(self.home), "Hide checklist")

    def test_only_nonempty_exports_count(self):
        """Mark the export step done only after an export that contains media files."""
        url = reverse("caidapp:download_csv_for_observations")
        self.client.get(url)
        self.member.refresh_from_db()
        self.assertFalse(self.member.exported_observation_metadata)
        MediaFileFactory(parent=UploadedArchiveFactory(owner=self.member))
        self.assertIn("attachment", self.client.get(url)["Content-Disposition"])
        self.assertTrue(self.client.get(self.home).context["checklist"]["steps"][-1]["done"])

    def test_help_tracks_the_current_page(self):
        """Show page-specific help questions and a link to the getting-started checklist on each page."""
        for route, question in [
            ("home", "How does progress work?"),
            ("observations", "What am I selecting?"),
            ("taxon_processing", "What does confidence mean?"),
            ("dash_identities", "How do I evaluate suggestions?"),
        ]:
            with self.subTest(route=route):
                response = self.client.get(reverse("caidapp:" + route))
                self.assertContains(response, 'data-bs-target="#page-help"')
                self.assertContains(response, question)
                if route == "home":
                    self.assertContains(response, 'data-bs-dismiss="offcanvas" data-jump-to-checklist')
                    self.assertContains(response, 'id="getting-started" tabindex="-1"')
                else:
                    self.assertContains(response, f'href="{self.home}#getting-started"')
