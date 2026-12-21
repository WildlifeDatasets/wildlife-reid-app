import datetime
import json
import logging
import tempfile
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from caidapp import forms, models, tasks, views, views_mediafile
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.messages import get_messages
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.db import connection
from django.test import Client, TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone

from .factories import (
    AlbumFactory,
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    LocalityFactory,
    MediaFileFactory,
    SequenceFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)

logger = logging.getLogger(__name__)


User = get_user_model()


def confirm_bulk_delete(test, url, data):
    """Submit exactly the selection fields and review token rendered by the server."""
    review = test.client.post(url, data)
    test.assertTemplateUsed(review, "caidapp/bulk_delete_review.html")
    payload = {"delete_review": review.context["delete_review"], review.context["action"]: "1"}
    for key, value in review.context["selection_fields"]:
        payload.setdefault(key, []).append(value)
    return test.client.post(url, payload)


class BasicFlowTest(TestCase):
    def setUp(self):
        """Initial setup for tests."""
        self.user = User.objects.create_user(
            username="testuser",
            password="secret123",
        )
        self.client = self.client  # vestavěný testovací klient
        self.wg = models.WorkGroup.objects.create(name="WG1")

    def test_login_and_view(self):
        """Do login and access to the home page."""
        # login
        login = self.client.login(username="testuser", password="secret123")
        self.assertTrue(login)  # ověř, že přihlášení fungovalo

        # přístup na redirect page
        response = self.client.get(reverse("caidapp:index"))
        self.assertEqual(response.status_code, 302)
        # self.assertContains(response, "WS1")

        response = self.client.get(reverse("caidapp:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "<h1>Home</h1>")
        self.assertContains(response, "Task history")
        self.assertNotContains(response, "Monthly Images vs Videos")
        self.assertNotContains(response, "No active tasks.")


class HomeDashboardSnapshotTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for home snapshot and settings navigation tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_refresh_home_dashboard_command_creates_snapshot(self):
        """Create a home snapshot with separate image and video totals through the refresh command."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        wolf = TaxonFactory(name="Wolf")
        image_mediafile = MediaFileFactory(parent=archive, media_type="image")
        video_mediafile = MediaFileFactory(parent=archive, media_type="video", original_filename="clip.mp4")
        AnimalObservationFactory(mediafile=image_mediafile, taxon=wolf, taxon_verified=True)
        AnimalObservationFactory(mediafile=video_mediafile, taxon=wolf, taxon_verified=True)

        output = StringIO()
        call_command("refresh_home_dashboard_stats", workgroup_id=self.caiduser.workgroup.id, stdout=output)

        snapshot = models.HomeDashboardSnapshot.objects.get(workgroup=self.caiduser.workgroup)
        summary = snapshot.payload["summary"]
        self.assertEqual(summary["total_mediafiles"], 2)
        self.assertEqual(summary["images_count"], 1)
        self.assertEqual(summary["videos_count"], 1)
        self.assertIn("Refreshed 1 home dashboard snapshot", output.getvalue())

    def test_home_view_uses_persisted_snapshot_when_available(self):
        """Render home statistics from the stored daily snapshot when one is available."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        wolf = TaxonFactory(name="Wolf")
        mediafile = MediaFileFactory(parent=archive, media_type="image")
        AnimalObservationFactory(mediafile=mediafile, taxon=wolf, taxon_verified=True)
        call_command("refresh_home_dashboard_stats", workgroup_id=self.caiduser.workgroup.id)
        MediaFileFactory(parent=archive, media_type="video")

        response = self.client.get(reverse("caidapp:home"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["media_totals"]["videos_count"], 1)
        self.assertEqual(response.context["monthly_uploads"][0]["video"], 0)
        self.assertContains(response, "daily snapshot")
        self.assertContains(response, "Top Taxa by Media Files")
        self.assertContains(response, "Monthly Images vs Videos")

    def test_personal_statistics_exclude_other_members_and_ignore_group_snapshot(self):
        """Count each personal media file once per taxon even with multiple observations."""
        colleague = CaidUserFactory()
        colleague.workgroup = self.caiduser.workgroup
        colleague.save(update_fields=["workgroup"])
        own = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        wolf = TaxonFactory(name="Wolf")
        AnimalObservationFactory.create_batch(2, mediafile=own, taxon=wolf)
        other = MediaFileFactory(parent=UploadedArchiveFactory(owner=colleague), media_type="video")
        AnimalObservationFactory(mediafile=other, taxon=TaxonFactory(name="Bear"))
        MediaFileFactory(parent=UploadedArchiveFactory(owner=CaidUserFactory()))
        call_command("refresh_home_dashboard_stats", workgroup_id=self.caiduser.workgroup.id)

        group = self.client.get(reverse("caidapp:home"))
        self.assertEqual(group.context["archive_count"], 2)
        self.assertEqual(group.context["media_totals"]["total_mediafiles"], 2)
        self.assertContains(group, "Bear")

        personal = self.client.get(reverse("caidapp:home"), {"scope": "personal"})
        self.assertEqual(personal.context["archive_count"], 1)
        self.assertEqual(personal.context["media_totals"]["total_mediafiles"], 1)
        self.assertEqual(personal.context["monthly_uploads"][0]["video"], 0)
        self.assertEqual(personal.context["top_taxa"], [{"taxon__name": "Wolf", "count": 1}])
        self.assertNotContains(personal, "Bear")
        self.assertNotContains(personal, "daily snapshot")

    def test_observer_has_no_edit_or_upload_prompt(self):
        """Show observers the collection without suggesting changes."""
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])
        MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        response = self.client.get(reverse("caidapp:home"))
        self.assertIsNone(response.context["home_next_step"])
        self.assertNotContains(response, reverse("caidapp:new_upload"))
        self.assertContains(response, "Collection overview")

    def test_no_workgroup_shows_personal_totals_without_a_scope_switch(self):
        """Limit users without a workgroup to their own collection."""
        self.caiduser.workgroup = None
        self.caiduser.save(update_fields=["workgroup"])
        MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        response = self.client.get(reverse("caidapp:home"))
        self.assertTrue(response.context["personal_scope"])
        self.assertEqual(response.context["media_totals"]["total_mediafiles"], 1)
        self.assertNotContains(response, "?scope=personal")
        self.assertNotContains(response, reverse("caidapp:dash_identities"))

    def test_home_suggests_send_to_identification_before_general_upload(self):
        """Prioritize sending ready uploads to identification over suggesting a general upload."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            taxon_status="TV",
            is_for_identification=False,
            contains_single_taxon=False,
        )
        wolf = TaxonFactory(name="Wolf")
        mediafile = MediaFileFactory(parent=archive, media_type="image")
        AnimalObservationFactory(mediafile=mediafile, taxon=wolf, taxon_verified=True)

        response = self.client.get(reverse("caidapp:home"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Suggested next step:")
        self.assertContains(response, "Send to identification")
        self.assertContains(response, reverse("caidapp:uploads_ready_for_identification"))

    def test_home_suggests_manual_identification_for_unidentified_identification_upload(self):
        """Suggest manual identification for an identification upload with missing identities."""
        self.caiduser.workgroup.check_taxon_before_identification = False
        self.caiduser.workgroup.save(update_fields=["check_taxon_before_identification"])
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            contains_single_taxon=True,
        )
        AnimalObservationFactory(mediafile__parent=archive)

        response = self.client.get(reverse("caidapp:home"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["home_next_step"]["label"], "Manual identification")
        self.assertContains(response, reverse("caidapp:manual_identification"))

    def test_user_menu_uses_personal_settings_label(self):
        """Use the Personal settings label in the user menu."""
        response = self.client.get(reverse("caidapp:home"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Personal settings")
        self.assertNotContains(response, "User Settings")

    def test_workgroup_settings_shows_add_model_from_huggingface_only_for_workgroup_admin_with_admin_access(self):
        """Show the Hub model admin link only when workgroup admin and Django admin access both allow it."""
        self.caiduser.workgroup_admin = True
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Add model from HuggingFace")

        self.user.is_staff = True
        self.user.save(update_fields=["is_staff"])
        response = self.client.get(reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))

        self.assertContains(response, "Add model from HuggingFace")
        self.assertContains(
            response,
            reverse("admin:caidapp_identificationmodel_add") + f"?workgroup={self.caiduser.workgroup.id}",
        )

    def test_workgroup_settings_shows_link_to_personal_settings(self):
        """Link workgroup settings to the current user's personal settings."""
        self.caiduser.workgroup_admin = True
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Personal settings")
        self.assertContains(response, reverse("caidapp:update_caiduser"))

    def test_personal_settings_shows_link_to_workgroup_settings_only_for_workgroup_admin(self):
        """Expose workgroup settings navigation only to a workgroup admin."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])
        response = self.client.get(reverse("caidapp:update_caiduser"))

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("Workgroup settings", response.context["nav_dict"])

        self.caiduser.workgroup_admin = True
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:update_caiduser"))

        self.assertIn("Workgroup settings", response.context["nav_dict"])
        self.assertContains(response, reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))


class MediafileExportTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for scoped CSV and file-path export tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_csv_export_uses_get_filter_scope(self):
        """Apply the current GET filter to CSV export instead of exporting unrelated media files."""
        taxon_wolf = TaxonFactory(name="Wolf")
        taxon_lynx = TaxonFactory(name="Lynx")
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality = LocalityFactory(owner=self.caiduser)

        mediafile_a = MediaFileFactory(parent=archive, locality=locality, original_filename="wolf.jpg")
        mediafile_b = MediaFileFactory(parent=archive, locality=locality, original_filename="lynx.jpg")
        AnimalObservationFactory(mediafile=mediafile_a, taxon=taxon_wolf, identity=None)
        AnimalObservationFactory(mediafile=mediafile_b, taxon=taxon_lynx, identity=None)

        response = self.client.get(
            reverse("caidapp:download_csv_for_mediafiles"),
            {"taxon": taxon_wolf.id},
        )

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["original_path"], "wolf.jpg")

    def test_export_path_uses_observations(self):
        """Build export paths from observation taxon and identity labels."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality = LocalityFactory(owner=self.caiduser, name="North Meadow")
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha Female")
        taxon = TaxonFactory(name="Canis lupus")
        mediafile = MediaFileFactory(
            parent=archive,
            locality=locality,
            original_filename="wolf.jpg",
        )
        AnimalObservationFactory(mediafile=mediafile, taxon=taxon, identity=identity)

        path = views._render_mediafile_export_path(
            "{species}/{identity}/{hash}_{species}_{identity}{dotext}",
            mediafile,
        )

        self.assertIn("Canis_lupus", path)
        self.assertIn("Alpha_Female", path)
        self.assertTrue(path.endswith(".jpg"))


class MediafileListViewTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for media-file list and selection tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_card_image_prefers_static_variant_and_variant_urls_use_stored_fields(self):
        """Use stored derivative fields and prefer a static card image over motion previews."""
        mediafile = MediaFileFactory(
            media_type="video",
            static_thumbnail=SimpleUploadedFile("static.webp", b"static", content_type="image/webp"),
            thumbnail=SimpleUploadedFile("motion.webp", b"motion", content_type="image/webp"),
            preview=SimpleUploadedFile("playback.mp4", b"video", content_type="video/mp4"),
        )

        self.assertEqual(mediafile.card_image.name, mediafile.static_thumbnail.name)
        self.assertEqual(mediafile.motion_thumbnail.name, mediafile.thumbnail.name)
        self.assertEqual(mediafile.static_thumbnail_url, mediafile.static_thumbnail.url)
        self.assertEqual(mediafile.thumbnail_url, mediafile.thumbnail.url)
        self.assertEqual(mediafile.preview_url, mediafile.preview.url)

    def test_media_files_view_shows_each_file_separately(self):
        """Render each media file independently without sequence-group controls."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        first_mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="first.jpg",
        )
        second_mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="second.jpg",
        )

        response = self.client.get(reverse("caidapp:media_files"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, first_mediafile.original_filename)
        self.assertContains(response, second_mediafile.original_filename)
        self.assertNotContains(response, "toggle-sequence")
        self.assertNotContains(response, "data-sequence=")

    def test_media_files_video_card_uses_static_image_and_lazy_motion_preview(self):
        """Show a static video thumbnail with a lazily loaded motion preview and video badge."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="video",
            original_filename="clip.mp4",
            static_thumbnail=SimpleUploadedFile("clip-static.webp", b"static", content_type="image/webp"),
            thumbnail=SimpleUploadedFile("clip-motion.webp", b"motion", content_type="image/webp"),
        )

        response = self.client.get(reverse("caidapp:media_files"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'src="{mediafile.static_thumbnail.url}"')
        self.assertContains(response, f'data-motion-src="{mediafile.thumbnail.url}"')
        self.assertContains(response, "js-motion-preview")
        self.assertContains(response, "media-type-video-badge")

    def test_bulk_identity_select_is_limited_to_workgroup_and_searchable(self):
        """Limit searchable bulk identity choices to the user's workgroup and sort their labels."""
        UploadedArchiveFactory(owner=self.caiduser)
        zeta = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Zeta", code="Z-002")
        alpha = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha", code="A-001")
        IndividualIdentityFactory(name="Other Workgroup")

        response = self.client.get(reverse("caidapp:media_files"))

        form = response.context["form_bulk_processing"]
        identities = list(form.fields["identity"].queryset)
        self.assertEqual(identities, [alpha, zeta])
        self.assertEqual(form.fields["identity"].label_from_instance(alpha), "Alpha (A-001)")
        self.assertEqual(form.fields["identity"].label_from_instance(zeta), "Zeta (Z-002)")
        self.assertIn("js-searchable-select", form.fields["identity"].widget.attrs["class"])

    def test_init_identification_candidates_use_same_filter_as_init_worker(self):
        """Use the initialization worker's taxon and representative-identity eligibility for candidate listings."""
        lynx = TaxonFactory(name="Lynx lynx")
        wolf = TaxonFactory(name="Canis lupus")
        self.caiduser.workgroup.check_taxon_before_identification = True
        self.caiduser.workgroup.default_taxon_for_identification = lynx
        self.caiduser.workgroup.save(
            update_fields=["check_taxon_before_identification", "default_taxon_for_identification"]
        )
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        init_mediafile = MediaFileFactory(parent=archive, original_filename="init-candidate.jpg")
        skipped_mediafile = MediaFileFactory(parent=archive, original_filename="other-taxon.jpg")
        missing_identity_mediafile = MediaFileFactory(
            parent=archive, original_filename="representative-without-identity.jpg"
        )
        AnimalObservationFactory(
            mediafile=init_mediafile,
            taxon=lynx,
            identity=identity,
            identity_is_representative=True,
        )
        AnimalObservationFactory(
            mediafile=skipped_mediafile,
            taxon=wolf,
            identity=identity,
            identity_is_representative=True,
        )
        AnimalObservationFactory(
            mediafile=missing_identity_mediafile,
            taxon=lynx,
            identity=None,
            identity_is_representative=True,
        )
        AnimalObservationFactory(
            mediafile=missing_identity_mediafile,
            taxon=lynx,
            identity=identity,
            identity_is_representative=False,
        )

        response = self.client.get(reverse("caidapp:media_files"), {"init_identification_candidates": "true"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["number_of_mediafiles"], 1)
        self.assertContains(response, "init-candidate.jpg")
        self.assertNotContains(response, "other-taxon.jpg")
        self.assertNotContains(response, "representative-without-identity.jpg")


class IdentityObservationAggregationTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for observation-based identity aggregation tests."""
        self.caiduser = CaidUserFactory()
        self.client.login(username=self.caiduser.user.username, password="test123")

    def test_identity_list_uses_observation_identities_for_counts_and_cover(self):
        """Aggregate identity counts and locality totals from observations and choose the representative cover."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        first_locality = LocalityFactory(owner=self.caiduser, name="Forest")
        second_locality = LocalityFactory(owner=self.caiduser, name="Meadow")
        older_mediafile = MediaFileFactory(
            parent=archive,
            locality=first_locality,
            original_filename="older.jpg",
            captured_at=pd.Timestamp("2026-01-01T10:00:00Z").to_pydatetime(),
        )
        newer_mediafile = MediaFileFactory(
            parent=archive,
            locality=second_locality,
            original_filename="newer.jpg",
            captured_at=pd.Timestamp("2026-01-02T10:00:00Z").to_pydatetime(),
        )
        other_mediafile = MediaFileFactory(parent=archive, original_filename="other.jpg")

        AnimalObservationFactory(mediafile=older_mediafile, identity=identity, identity_is_representative=False)
        AnimalObservationFactory(mediafile=newer_mediafile, identity=identity, identity_is_representative=True)
        AnimalObservationFactory(mediafile=other_mediafile, identity=other_identity, identity_is_representative=True)

        response = self.client.get(reverse("caidapp:individual_identities"), {"view": "list"})

        self.assertEqual(response.status_code, 200)
        alpha = next(item for item in response.context["page_obj"] if item.id == identity.id)
        self.assertEqual(alpha.mediafile_count, 2)
        self.assertEqual(alpha.representative_mediafile_count, 1)
        self.assertEqual(alpha.locality_count, 2)
        self.assertEqual(alpha.cover_mediafile().id, newer_mediafile.id)
        self.assertEqual(alpha.last_seen.date().isoformat(), "2026-01-02")

    def test_identity_card_displays_animal_code(self):
        """Display an identity's animal code on its list card."""
        IndividualIdentityFactory(
            owner_workgroup=self.caiduser.workgroup,
            name="Alpha",
            code="A-01",
        )

        response = self.client.get(reverse("caidapp:individual_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "<strong>Code:</strong> A-01", html=True)
        self.assertContains(response, 'class="identity-stats"')
        self.assertContains(response, 'aria-controls="identity-filters"')
        self.assertContains(response, 'aria-controls="view-options"')

    def test_identity_catalog_filters_observation_metadata_and_uses_reference_preview(self):
        """Filter identities through their observations and prefer an available reference preview."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        alpha = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        beta = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        reference = MediaFileFactory(
            parent=archive,
            static_thumbnail=SimpleUploadedFile("reference.webp", b"reference", content_type="image/webp"),
        )
        other = MediaFileFactory(
            parent=archive,
            static_thumbnail=SimpleUploadedFile("other.webp", b"other", content_type="image/webp"),
        )
        AnimalObservationFactory(mediafile=reference, identity=alpha, identity_is_representative=True)
        AnimalObservationFactory(mediafile=other, identity=alpha, identity_is_representative=False)
        AnimalObservationFactory(mediafile=other, identity=beta, identity_is_representative=False)

        response = self.client.get(reverse("caidapp:individual_identities"), {"identity_is_representative": "true"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual([identity.pk for identity in response.context["page_obj"]], [alpha.pk])
        self.assertEqual(response.context["page_obj"][0].catalog_image.name, reference.static_thumbnail.name)

    def test_identity_list_sorts_by_mediafile_count(self):
        """Order identities by their observation-derived media-file counts."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        alpha = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        beta = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        gamma = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Gamma")

        alpha_mediafile = MediaFileFactory(parent=archive, original_filename="alpha.jpg")
        beta_first_mediafile = MediaFileFactory(parent=archive, original_filename="beta-1.jpg")
        beta_second_mediafile = MediaFileFactory(parent=archive, original_filename="beta-2.jpg")

        AnimalObservationFactory(mediafile=alpha_mediafile, identity=alpha)
        AnimalObservationFactory(mediafile=beta_first_mediafile, identity=beta)
        AnimalObservationFactory(mediafile=beta_second_mediafile, identity=beta)

        response = self.client.get(
            reverse("caidapp:individual_identities"),
            {"view": "list", "sort": "mediafile_count", "dir": "desc"},
        )

        self.assertEqual(response.status_code, 200)
        ordered_ids = [identity.id for identity in response.context["page_obj"]]
        self.assertEqual(ordered_ids[:3], [beta.id, alpha.id, gamma.id])

    def test_identity_list_uses_per_page_query_parameter(self):
        """Respect the requested six-record page size on the identity list."""
        for index in range(7):
            IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name=f"Identity {index:02d}")

        response = self.client.get(
            reverse("caidapp:individual_identities"),
            {"view": "list", "per_page": "6"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["page_obj"].object_list), 6)
        self.assertEqual(response.context["records_per_page"], 6)

    def test_identity_mediafiles_view_filters_by_observation_identity(self):
        """Include only media files with observations assigned to the selected identity."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        matching_mediafile = MediaFileFactory(parent=archive, original_filename="alpha.jpg")
        other_mediafile = MediaFileFactory(parent=archive, original_filename="beta.jpg")

        AnimalObservationFactory(mediafile=matching_mediafile, identity=identity)
        AnimalObservationFactory(mediafile=other_mediafile, identity=other_identity)

        response = self.client.get(reverse("caidapp:individual_identity_mediafiles", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "alpha.jpg")
        self.assertNotContains(response, "beta.jpg")

    def test_sequence_view_filters_by_observation_identity(self):
        """Apply observation identity filters to sequence listings."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        matching_sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        matching_mediafile = MediaFileFactory(
            parent=archive, sequence=matching_sequence, original_filename="alpha-seq.jpg"
        )
        other_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence, original_filename="beta-seq.jpg")

        AnimalObservationFactory(mediafile=matching_mediafile, identity=identity)
        AnimalObservationFactory(mediafile=other_mediafile, identity=other_identity)

        response = self.client.get(reverse("caidapp:sequences"), {"individual_identity_id": identity.id})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Identity: Alpha")
        self.assertContains(response, "alpha-seq.jpg")
        self.assertNotContains(response, "beta-seq.jpg")


class ImageUploadGraphViewTest(TestCase):
    def test_upload_stats_graph_uses_date_axis_and_sorted_days(self):
        """Plot upload days chronologically on a date axis with the range slider enabled."""
        df = pd.DataFrame(
            [
                {"date": pd.Timestamp("2026-06-10").date(), "parent__owner__user__username": "alice"},
                {"date": pd.Timestamp("2026-06-01").date(), "parent__owner__user__username": "alice"},
                {"date": pd.Timestamp("2026-06-05").date(), "parent__owner__user__username": "alice"},
            ]
        )

        fig = views._build_image_upload_graph_figure(df)

        self.assertEqual(fig.layout.xaxis.type, "date")
        self.assertTrue(fig.layout.xaxis.rangeslider.visible)
        self.assertEqual(
            list(fig.data[0].x),
            [pd.Timestamp("2026-06-01").date(), pd.Timestamp("2026-06-05").date(), pd.Timestamp("2026-06-10").date()],
        )


class AnimalObservationFormTest(TestCase):
    def test_identity_queryset_is_sorted_and_searchable(self):
        """Sort identity choices alphabetically and enable searchable identity and taxon controls."""
        caiduser = CaidUserFactory()
        archive = UploadedArchiveFactory(owner=caiduser)
        mediafile = MediaFileFactory(parent=archive)
        IndividualIdentityFactory(owner_workgroup=caiduser.workgroup, name="Zebra")
        IndividualIdentityFactory(owner_workgroup=caiduser.workgroup, name="Antelope")
        observation = AnimalObservationFactory(mediafile=mediafile)

        form = views_mediafile.forms.AnimalObservationForm(instance=observation)

        self.assertEqual(
            list(form.fields["identity"].queryset.values_list("name", flat=True)),
            ["Antelope", "Zebra"],
        )
        self.assertIn("js-searchable-select", form.fields["identity"].widget.attrs["class"])
        self.assertIn("js-searchable-select", form.fields["taxon"].widget.attrs["class"])


class SpreadsheetIdentityLocalityImportExportTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for identity and locality spreadsheet round trips."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def _csv_upload(self, filename, rows):
        dataframe = pd.DataFrame(rows)
        return SimpleUploadedFile(
            filename,
            dataframe.to_csv(index=False).encode("utf-8"),
            content_type="text/csv",
        )

    def test_import_forms_show_only_applicable_options_and_reject_wrong_formats(self):
        """Keep creation options on the observation import and show file errors in each workspace."""
        for route in ("import_identities", "import_localities", "import_observations"):
            with self.subTest(route=route):
                url = reverse(f"caidapp:{route}")
                response = self.client.get(url)
                self.assertContains(response, "Column guide")
                self.assertContains(response, "__CLEAR__")
                self.assertContains(response, 'accept=".csv,.xlsx"')
                if route == "import_observations":
                    self.assertContains(response, 'name="create_missing_localities"')
                    self.assertContains(response, 'name="create_missing_identities"')
                else:
                    self.assertNotContains(response, 'name="create_missing_localities"')
                    self.assertNotContains(response, 'name="create_missing_identities"')
                response = self.client.post(url, {"spreadsheet_file": SimpleUploadedFile("unsupported.txt", b"sample")})
                self.assertContains(response, "Choose a CSV or XLSX file.")

    def test_identity_export_includes_id_column(self):
        """Export stable identity IDs and distinct media-file counts in CSV output."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha", code="A-01")
        another_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        AnimalObservationFactory(mediafile=mediafile, identity=identity)
        AnimalObservationFactory(mediafile=mediafile, identity=identity)
        AnimalObservationFactory(mediafile=mediafile, identity=another_identity)

        response = self.client.get(reverse("caidapp:export_identities_csv"))

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(
            list(df.columns),
            [
                "Unnamed: 0",
                "id",
                "name",
                "code",
                "juv_code",
                "sex",
                "coat_type",
                "birth_date",
                "death_date",
                "note",
                "mediafile_count",
                "mother_id",
            ],
        )
        self.assertEqual(int(df.iloc[0]["id"]), identity.id)
        self.assertEqual(int(df.loc[df["id"] == identity.id, "mediafile_count"].iloc[0]), 1)
        self.assertEqual(int(df.loc[df["id"] == another_identity.id, "mediafile_count"].iloc[0]), 1)

    def test_identity_export_xlsx_includes_mediafile_count(self):
        """Include distinct media-file counts in identity XLSX output."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        AnimalObservationFactory(mediafile=mediafile, identity=identity)

        response = self.client.get(reverse("caidapp:export_identities_xlsx"))

        self.assertEqual(response.status_code, 200)
        df = pd.read_excel(BytesIO(response.content))
        self.assertEqual(
            list(df.columns),
            [
                "id",
                "name",
                "code",
                "juv_code",
                "sex",
                "coat_type",
                "birth_date",
                "death_date",
                "note",
                "mediafile_count",
                "mother_id",
            ],
        )
        self.assertEqual(int(df.iloc[0]["mediafile_count"]), 1)

    def test_identity_export_optional_parent_details(self):
        """Include parent identity details only when requested in an export."""
        workgroup = self.caiduser.workgroup
        mother = IndividualIdentityFactory(owner_workgroup=workgroup, name="Terka", code="B505")
        father = IndividualIdentityFactory(owner_workgroup=workgroup, name="Viktor", code="B506")
        child = IndividualIdentityFactory(owner_workgroup=workgroup, mother=mother, father=father)
        for extension in ("csv", "xlsx"):
            with self.subTest(extension=extension):
                url = reverse(f"caidapp:export_identities_{extension}")
                response = self.client.get(url, {"include_parent_details": "1"})
                read = pd.read_excel if extension == "xlsx" else pd.read_csv
                row = read(BytesIO(response.content)).set_index("id").loc[child.id]
                self.assertEqual(row["mother_id"], mother.id)
                self.assertEqual(row["father_id"], father.id)
                self.assertEqual((row["mother_code"], row["mother_name"]), ("B505", "Terka"))
                self.assertEqual((row["father_code"], row["father_name"]), ("B506", "Viktor"))

    def test_identity_csv_import_resolves_parent_code_and_later_name(self):
        """Resolve CSV parent links by code or by a name imported later."""
        workgroup = self.caiduser.workgroup
        mother = IndividualIdentityFactory(owner_workgroup=workgroup, code="0123")
        child = IndividualIdentityFactory(owner_workgroup=workgroup)
        response = self.client.post(
            reverse("caidapp:import_identities"),
            {
                "spreadsheet_file": self._csv_upload(
                    "identities.csv",
                    [{"id": child.pk, "mother_code": "0123", "father_name": "VIKTOR"}, {"name": "Viktor"}],
                )
            },
        )
        self.assertRedirects(response, reverse("caidapp:individual_identities"))
        child.refresh_from_db()
        self.assertEqual(child.mother_id, mother.pk)
        self.assertEqual(child.father.name, "Viktor")

    def test_identity_xlsx_import_resolves_parent_id_and_rejects_ambiguous_name(self):
        """Accept unambiguous XLSX parent IDs and reject ambiguous names."""
        workgroup = self.caiduser.workgroup
        mother = IndividualIdentityFactory(owner_workgroup=workgroup)
        child = IndividualIdentityFactory(owner_workgroup=workgroup)
        other = IndividualIdentityFactory(owner_workgroup=workgroup, mother=mother)
        for _ in range(2):
            IndividualIdentityFactory(owner_workgroup=workgroup, name="Terka")
        content = BytesIO()
        pd.DataFrame([{"id": child.id, "mother_id": mother.id}, {"id": other.id, "mother_name": "Terka"}]).to_excel(
            content, index=False
        )
        response = self.client.post(
            reverse("caidapp:import_identities"),
            {"spreadsheet_file": SimpleUploadedFile("identities.xlsx", content.getvalue())},
        )
        self.assertRedirects(response, reverse("caidapp:individual_identities"))
        self.assertTrue(
            any("matched multiple identities" in str(message) for message in get_messages(response.wsgi_request))
        )
        child.refresh_from_db()
        other.refresh_from_db()
        self.assertEqual(child.mother_id, mother.pk)
        self.assertEqual(other.mother_id, mother.pk)

    def test_identity_parent_form_scopes_choices_and_rejects_cycles(self):
        """Limit parent choices by workgroup and reject ancestry cycles."""
        workgroup = self.caiduser.workgroup
        mother = IndividualIdentityFactory(owner_workgroup=workgroup, name="Terka", code="B505")
        child = IndividualIdentityFactory(owner_workgroup=workgroup, mother=mother)
        foreign = IndividualIdentityFactory()
        form = forms.IndividualIdentityForm(instance=child)
        self.assertIn("Terka (B505)", str(form["mother"]))
        self.assertNotIn(f'value="{child.pk}"', str(form["mother"]))
        self.assertNotIn(f'value="{foreign.pk}"', str(form["mother"]))
        form = forms.IndividualIdentityForm(
            {"name": mother.name, "sex": "F", "coat_type": "U", "mother": child.pk},
            instance=mother,
        )
        self.assertFalse(form.is_valid())
        self.assertIn("cycle", form.errors["mother"][0])

    def test_identity_parent_select_saves_and_clears_on_update(self):
        """Save or clear a parent identity through the edit form."""
        workgroup = self.caiduser.workgroup
        mother = IndividualIdentityFactory(owner_workgroup=workgroup, name="Terka", code="B505")
        child = IndividualIdentityFactory(owner_workgroup=workgroup)
        url = reverse("caidapp:individual_identity_update", args=[child.pk])
        response = self.client.get(url)
        self.assertContains(response, "js-identity-parent")
        self.assertContains(response, "identity_parents.js")
        self.assertContains(response, "Terka (B505)")
        data = {"name": child.name, "sex": "U", "coat_type": "U", "mother": mother.pk}
        for value, expected in ((mother.pk, mother.pk), ("", None)):
            with self.subTest(value=value):
                response = self.client.post(url, {**data, "mother": value})
                self.assertRedirects(response, reverse("caidapp:individual_identities"))
                child.refresh_from_db()
                self.assertEqual(child.mother_id, expected)

    def test_identity_merge_reassigns_offspring_and_preserves_parent(self):
        """Move offspring to the surviving identity while keeping its parent link."""
        workgroup = self.caiduser.workgroup
        grandmother = IndividualIdentityFactory(owner_workgroup=workgroup)
        source = IndividualIdentityFactory(owner_workgroup=workgroup, mother=grandmother)
        target = IndividualIdentityFactory(owner_workgroup=workgroup)
        child = IndividualIdentityFactory(owner_workgroup=workgroup, mother=source)
        views.merge_identities_helper(None, source, target)
        child.refresh_from_db()
        target.refresh_from_db()
        self.assertEqual(child.mother_id, target.pk)
        self.assertEqual(target.mother_id, grandmother.pk)

    def test_identity_import_prefers_id_for_rename(self):
        """Rename an existing identity by spreadsheet ID instead of creating a second row."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha", code="A-01")

        response = self.client.post(
            reverse("caidapp:import_identities"),
            {
                "spreadsheet_file": self._csv_upload(
                    "identities.csv",
                    [{"id": identity.id, "name": "Beta", "code": "A-01"}],
                )
            },
        )

        self.assertRedirects(response, reverse("caidapp:individual_identities"))
        identity.refresh_from_db()
        self.assertEqual(identity.name, "Beta")
        self.assertEqual(
            models.IndividualIdentity.objects.filter(owner_workgroup=self.caiduser.workgroup).count(),
            1,
        )

    def test_identity_import_blank_code_and_juv_code_keep_existing_values(self):
        """Preserve existing identity codes when spreadsheet code cells are blank."""
        identity = IndividualIdentityFactory(
            owner_workgroup=self.caiduser.workgroup,
            name="Alpha",
            code="A-01",
            juv_code="J-01",
        )

        response = self.client.post(
            reverse("caidapp:import_identities"),
            {
                "spreadsheet_file": self._csv_upload(
                    "identities.csv",
                    [{"id": identity.id, "name": "Alpha", "code": "", "juv_code": ""}],
                )
            },
        )

        self.assertRedirects(response, reverse("caidapp:individual_identities"))
        identity.refresh_from_db()
        self.assertEqual(identity.code, "A-01")
        self.assertEqual(identity.juv_code, "J-01")

    def test_identity_import_clear_token_removes_code_and_juv_code(self):
        """Remove identity codes only when the spreadsheet contains the explicit clear token."""
        identity = IndividualIdentityFactory(
            owner_workgroup=self.caiduser.workgroup,
            name="Alpha",
            code="A-01",
            juv_code="J-01",
        )

        response = self.client.post(
            reverse("caidapp:import_identities"),
            {
                "spreadsheet_file": self._csv_upload(
                    "identities.csv",
                    [
                        {
                            "id": identity.id,
                            "name": "Alpha",
                            "code": forms.SPREADSHEET_CLEAR_TOKEN,
                            "juv_code": forms.SPREADSHEET_CLEAR_TOKEN,
                        }
                    ],
                )
            },
        )

        self.assertRedirects(response, reverse("caidapp:individual_identities"))
        identity.refresh_from_db()
        self.assertIsNone(identity.code)
        self.assertIsNone(identity.juv_code)

    def test_locality_export_includes_id_column(self):
        """Include stable locality IDs alongside names and coordinates in CSV export."""
        locality = LocalityFactory(owner=self.caiduser, name="North Meadow")

        response = self.client.get(reverse("caidapp:export_localities"))

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(list(df.columns), ["Unnamed: 0", "id", "name", "location"])
        self.assertEqual(int(df.iloc[0]["id"]), locality.id)

    def test_locality_import_prefers_id_for_rename(self):
        """Rename a locality by ID while retaining its coordinates and avoiding duplicate rows."""
        locality = LocalityFactory(owner=self.caiduser, name="North Meadow", location="49.123,16.456")

        response = self.client.post(
            reverse("caidapp:import_localities"),
            {
                "spreadsheet_file": self._csv_upload(
                    "localities.csv",
                    [{"id": locality.id, "name": "South Meadow", "location": ""}],
                )
            },
        )

        self.assertRedirects(response, reverse("caidapp:localities"))
        locality.refresh_from_db()
        self.assertEqual(locality.name, "South Meadow")
        self.assertEqual(locality.location, "49.123,16.456")
        self.assertEqual(models.Locality.objects.filter(owner=self.caiduser).count(), 1)

    def test_locality_import_clear_token_removes_location(self):
        """Clear locality coordinates when the spreadsheet explicitly requests removal."""
        locality = LocalityFactory(owner=self.caiduser, name="North Meadow", location="49.123,16.456")

        response = self.client.post(
            reverse("caidapp:import_localities"),
            {
                "spreadsheet_file": self._csv_upload(
                    "localities.csv",
                    [{"id": locality.id, "name": "North Meadow", "location": forms.SPREADSHEET_CLEAR_TOKEN}],
                )
            },
        )

        self.assertRedirects(response, reverse("caidapp:localities"))
        locality.refresh_from_db()
        self.assertIsNone(locality.location)


class MediaFileListSearchTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for explicit regex filename search."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_mediafile_search_supports_explicit_regex(self):
        """Use the enabled regex option to include matching filenames and exclude nonmatches."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality_matching = LocalityFactory(owner=self.caiduser, name="Site 1234")
        locality_non_matching = LocalityFactory(owner=self.caiduser, name="Site 12345")
        matching_mediafile = MediaFileFactory(
            parent=archive,
            locality=locality_matching,
            original_filename="matching.jpg",
        )
        non_matching_mediafile = MediaFileFactory(
            parent=archive,
            locality=locality_non_matching,
            original_filename="non-matching.jpg",
        )

        response = self.client.get(
            reverse("caidapp:media_files"),
            {
                "search": r"^\D*\d\D*\d\D*\d\D*\d\D*$",
                "search_regex": "true",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, matching_mediafile.original_filename)
        self.assertNotContains(response, non_matching_mediafile.original_filename)


class MediaFileUpdateEmptyObservationTest(TestCase):
    def setUp(self):
        """Authenticate a media-file owner for observation formsets and manual identification tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")
        self.caiduser.workgroup.check_taxon_before_identification = False
        self.caiduser.workgroup.save(update_fields=["check_taxon_before_identification"])

    def _base_mediafile_update_post_data(self, mediafile, *, total_forms, initial_forms, extra_form_data=None):
        page = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.pk]))
        data = {
            "editor_revision": page.context["editor_revision"],
            "sequence_revision": page.context["sequence_revision"],
            "next": "",
            "observations-TOTAL_FORMS": str(total_forms),
            "observations-INITIAL_FORMS": str(initial_forms),
            "observations-MIN_NUM_FORMS": "0",
            "observations-MAX_NUM_FORMS": "1000",
            "locality": "",
            "location_0": "",
            "location_1": "",
            "captured_at": "",
            "note": "",
        }
        if extra_form_data:
            data.update(extra_form_data)
        return data

    def test_mediafile_update_links_to_uploadedarchive_detail(self):
        """Link media-file details to the upload detail page rather than the legacy media-file listing."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("caidapp:uploadedarchive_detail", args=[archive.id]))
        self.assertNotContains(response, reverse("caidapp:uploadedarchive_mediafiles", args=[archive.id]))
        original_url = reverse("caidapp:download_original_media", args=[mediafile.id])
        self.assertContains(response, f'href="{original_url}"', count=2)
        self.assertContains(response, f'id="imageModal{mediafile.id}"', count=1)

    def test_mediafile_update_lists_owned_albums_and_updates_membership(self):
        """Update owned album memberships and create a newly named album from the edit form."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        selected_album = AlbumFactory(owner=self.caiduser)
        removed_album = AlbumFactory(owner=self.caiduser)
        removed_album.mediafiles.add(mediafile)

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.id]))

        self.assertContains(response, 'data-allow-new-albums="true"')
        self.assertContains(response, selected_album.name)
        self.assertContains(response, removed_album.name)

        response = self.client.post(
            reverse("caidapp:media_file_update", args=[mediafile.id]),
            self._base_mediafile_update_post_data(
                mediafile,
                total_forms=0,
                initial_forms=0,
                extra_form_data={
                    "album_hashes": [str(selected_album.hash), "New album from media file"],
                },
            ),
        )

        self.assertEqual(response.status_code, 302)
        self.assertTrue(selected_album.mediafiles.filter(pk=mediafile.pk).exists())
        self.assertFalse(removed_album.mediafiles.filter(pk=mediafile.pk).exists())
        self.assertTrue(
            models.Album.objects.filter(
                owner=self.caiduser,
                name="New album from media file",
                mediafiles=mediafile,
            ).exists()
        )

    def test_mediafile_update_uses_referer_as_next_when_next_is_missing(self):
        """Use the referring page as the return destination when no next parameter is supplied."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        source_url = reverse("caidapp:sequences") + "?media_type=image&page=2"

        response = self.client.get(
            reverse("caidapp:media_file_update", args=[mediafile.id]),
            HTTP_REFERER=source_url,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["next"], source_url)

    def test_mediafile_update_save_redirects_to_next(self):
        """Redirect a successful media-file save to the supplied return destination."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        source_url = reverse("caidapp:sequences") + "?media_type=image&page=2"

        response = self.client.post(
            reverse("caidapp:media_file_update", args=[mediafile.id]),
            self._base_mediafile_update_post_data(
                mediafile,
                total_forms=0,
                initial_forms=0,
                extra_form_data={"next": source_url},
            ),
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, source_url)

    def test_mediafile_update_redirects_to_queue_after_bbox_invalidates_review(self):
        """Keep a live review link and return to the queue once a bbox change removes it."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(parent=archive, metadata_json={})
        observation = AnimalObservationFactory(
            mediafile=mediafile,
            orientation="N",
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.4,
            bbox_height=0.2,
        )
        item = models.MediafilesForIdentification.objects.create(observation=observation)
        detail_url = reverse("caidapp:media_file_update", args=[mediafile.pk])
        review_url = reverse("caidapp:get_individual_identity", args=[item.pk])
        data = self._base_mediafile_update_post_data(
            mediafile,
            total_forms=1,
            initial_forms=1,
            extra_form_data={
                "next": review_url,
                "observations-0-id": str(observation.pk),
                "observations-0-mediafile": str(mediafile.pk),
                "observations-0-orientation": "N",
                "observations-0-bbox_x_center": "0.5",
                "observations-0-bbox_y_center": "0.5",
                "observations-0-bbox_width": "0.4",
                "observations-0-bbox_height": "0.2",
            },
        )

        self.assertRedirects(self.client.post(detail_url, data), review_url)

        data["editor_revision"] = self.client.get(detail_url).context["editor_revision"]
        data["observations-0-bbox_width"] = "0.3"
        self.assertRedirects(self.client.post(detail_url, data), reverse("caidapp:get_individual_identity"))
        observation.refresh_from_db()
        self.assertAlmostEqual(observation.bbox_width, 0.3)
        self.assertFalse(models.MediafilesForIdentification.objects.filter(pk=item.pk).exists())

    def test_mediafile_update_add_related_links_keep_observation_prefix(self):
        """Preserve observation formset prefixes on add-related links, including the empty-form template."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=mediafile)

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "select_observation_prefix=observations-0")
        self.assertContains(response, "select_observation_prefix=observations-__prefix__")

    def test_create_taxon_returns_to_mediafile_with_created_selection_params(self):
        """Return a newly created taxon ID to the originating observation formset row."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        next_url = reverse("caidapp:media_file_update", args=[mediafile.id])

        response = self.client.post(
            reverse("caidapp:add_taxon"),
            {"name": "Caracal", "parent": "", "next": next_url},
            QUERY_STRING="select_observation_prefix=observations-2",
        )

        self.assertEqual(response.status_code, 302)
        self.assertIn(next_url, response.url)
        self.assertIn("created_taxon_id=", response.url)
        self.assertIn("select_observation_prefix=observations-2", response.url)

    def test_create_identity_returns_to_mediafile_with_created_selection_params(self):
        """Return a newly created identity ID to the observation row without adding an identity to MediaFile."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        next_url = reverse("caidapp:media_file_update", args=[mediafile.id])

        response = self.client.post(
            reverse("caidapp:individual_identity_create"),
            {"name": "Alpha", "code": "", "juv_code": "", "sex": "U", "coat_type": "U", "note": "", "next": next_url},
            QUERY_STRING="select_observation_prefix=observations-1",
        )

        self.assertEqual(response.status_code, 302)
        self.assertIn(next_url, response.url)
        self.assertIn("created_identity_id=", response.url)
        self.assertIn("select_observation_prefix=observations-1", response.url)
        mediafile.refresh_from_db()
        self.assertFalse(hasattr(mediafile, "identity"))

    def test_predicted_taxon_select_uses_taxon_id_and_refreshes_searchable_dropdown(self):
        """Apply predicted taxa by full taxon ID and notify the searchable dropdown of the selection."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        predicted_taxon = TaxonFactory(name="Panthera pardus")
        mediafile = MediaFileFactory(parent=archive)
        first = AnimalObservationFactory(mediafile=mediafile, taxon=None, predicted_taxon=None)
        second = AnimalObservationFactory(
            mediafile=mediafile,
            taxon=None,
            predicted_taxon=predicted_taxon,
            predicted_taxon_confidence=0.91,
        )

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.id]))

        self.assertEqual(response.status_code, 200)
        html = response.content.decode()
        rows = (
            html.split('id="observation-forms"', 1)[1].split('id="empty-form"', 1)[0].split('class="observation-form"')
        )
        first_row = next(row for row in rows if f'data-obs-id="{first.pk}"' in row)
        second_row = next(row for row in rows if f'data-obs-id="{second.pk}"' in row)
        self.assertNotIn("js-use-taxon", first_row)
        self.assertIn(f'data-taxon="{predicted_taxon.id}"', second_row)
        self.assertIn("91%", second_row)
        self.assertIn('select.dispatchEvent(new Event("change", {bubbles: true}));', html)
        self.assertIn("Reset box", first_row)
        self.assertIn("Reset box", second_row)

    def test_video_detail_has_static_animated_and_video_preview_tabs(self):
        """Provide static bbox annotation, animated preview, and original-video tabs on video details."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="video",
            original_filename="clip.mp4",
            static_thumbnail=SimpleUploadedFile("clip-static.webp", b"static", content_type="image/webp"),
            thumbnail=SimpleUploadedFile("clip-animated.webp", b"animated", content_type="image/webp"),
        )
        AnimalObservationFactory(mediafile=mediafile)

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Static frame + bounding box")
        self.assertContains(response, "Animated preview")
        self.assertContains(response, f'id="video-pane{mediafile.id}"')
        self.assertContains(response, 'id="annotCanvas"')
        self.assertContains(response, reverse("caidapp:stream_video", args=[mediafile.id]))

    def test_missing_taxon_skip_keeps_archive_scope(self):
        """Retain the archive filter when skipping to the next media file."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        first_mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="first.jpg",
            captured_at=timezone.now(),
            static_thumbnail=SimpleUploadedFile("first.webp", b"first", content_type="image/webp"),
        )
        second_mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="second.jpg",
            captured_at=timezone.now() - datetime.timedelta(minutes=1),
            static_thumbnail=SimpleUploadedFile("second.webp", b"second", content_type="image/webp"),
        )

        response = self.client.get(
            reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[first_mediafile.id]),
            {"uploadedarchive_id": archive.id},
        )

        expected_url = (
            reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[second_mediafile.id])
            + f"?uploadedarchive_id={archive.id}"
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, expected_url)

    def test_missing_taxon_mark_empty_keeps_annotation_mode(self):
        """Keep missing-taxon annotation routing after marking a media file empty."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)

        response = self.client.post(
            reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[mediafile.id])
            + f"?uploadedarchive_id={archive.id}",
            self._base_mediafile_update_post_data(
                mediafile,
                total_forms=0,
                initial_forms=0,
                extra_form_data={"mark_empty_image": "1"},
            ),
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            response.url,
            reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[mediafile.id])
            + f"?uploadedarchive_id={archive.id}",
        )

    def test_mark_empty_image_creates_confirmed_placeholder_when_none_exist(self):
        """Create a confirmed no-detection placeholder for an unannotated media file."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)

        response = self.client.post(
            reverse("caidapp:media_file_update", args=[mediafile.id]),
            self._base_mediafile_update_post_data(
                mediafile,
                total_forms=0,
                initial_forms=0,
                extra_form_data={"mark_empty_image": "1"},
            ),
        )

        self.assertContains(response, "No saved detections will be removed")
        response = self.client.post(
            reverse("caidapp:media_file_update", args=[mediafile.pk]), dict(response.context["fields"])
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("caidapp:media_file_update", args=[mediafile.id]))
        mediafile.refresh_from_db()
        observations = list(mediafile.observations.all())
        self.assertEqual(len(observations), 1)
        self.assertIsNone(observations[0].taxon_id)
        self.assertTrue(observations[0].is_no_detection_placeholder)
        self.assertTrue(observations[0].taxon_verified)
        self.assertIsNone(observations[0].bbox_x_center)
        self.assertIsNone(observations[0].bbox_y_center)
        self.assertIsNone(observations[0].bbox_width)
        self.assertIsNone(observations[0].bbox_height)

    def test_mediafile_update_shows_confirm_identity_action_for_preidentified_mediafile(self):
        """Offer identity confirmation for media files with identification suggestions."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(parent=archive)
        models.MediafilesForIdentification.objects.create(observation=AnimalObservationFactory(mediafile=mediafile))

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("caidapp:get_individual_identity_by_media_file", args=[mediafile.id]))
        self.assertContains(response, "Confirm identity")

    def test_save_sequence_uses_full_taxon_id_for_multi_digit_taxon_ids(self):
        """Use the complete multi-digit taxon ID when saving sequence annotations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        first_mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        second_mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        observations = [
            AnimalObservationFactory(mediafile=first_mediafile, taxon=None, taxon_verified=False),
            AnimalObservationFactory(mediafile=second_mediafile, taxon=None, taxon_verified=False),
        ]
        taxon = None
        for index in range(12):
            created_taxon = TaxonFactory(name=f"SequenceTaxon{index}")
            if index == 11:
                taxon = created_taxon

        response = self.client.post(
            reverse("caidapp:media_file_update", args=[first_mediafile.id]),
            self._base_mediafile_update_post_data(
                first_mediafile,
                total_forms=1,
                initial_forms=1,
                extra_form_data={
                    "observations-0-id": str(observations[0].id),
                    "observations-0-mediafile": str(first_mediafile.id),
                    "observations-0-taxon": str(taxon.id),
                    "observations-0-taxon_verified": "on",
                    "observations-0-identity": "",
                    "observations-0-identity_is_representative": "",
                    "observations-0-orientation": "N",
                    "observations-0-bbox_x_center": "",
                    "observations-0-bbox_y_center": "",
                    "observations-0-bbox_width": "",
                    "observations-0-bbox_height": "",
                    "observations-0-DELETE": "",
                    "save_set_taxon_sequence": "1",
                },
            ),
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        for observation in observations:
            observation.refresh_from_db()
            self.assertEqual(observation.taxon_id, taxon.id)

    def test_mark_empty_image_replaces_existing_observations_with_confirmed_placeholder(self):
        """Replace existing annotations with one confirmed no-detection placeholder."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        taxon_wolf = TaxonFactory(name="Wolf")
        taxon_lynx = TaxonFactory(name="Lynx")
        obs_one = AnimalObservationFactory(mediafile=mediafile, taxon=taxon_wolf)
        obs_two = AnimalObservationFactory(mediafile=mediafile, taxon=taxon_lynx)

        response = self.client.post(
            reverse("caidapp:media_file_update", args=[mediafile.id]),
            self._base_mediafile_update_post_data(
                mediafile,
                total_forms=2,
                initial_forms=2,
                extra_form_data={
                    "observations-0-id": str(obs_one.id),
                    "observations-0-mediafile": str(mediafile.id),
                    "observations-0-taxon": str(taxon_wolf.id),
                    "observations-0-taxon_verified": "on",
                    "observations-0-identity": "",
                    "observations-0-identity_is_representative": "",
                    "observations-0-orientation": "N",
                    "observations-0-bbox_x_center": "",
                    "observations-0-bbox_y_center": "",
                    "observations-0-bbox_width": "",
                    "observations-0-bbox_height": "",
                    "observations-0-DELETE": "",
                    "observations-1-id": str(obs_two.id),
                    "observations-1-mediafile": str(mediafile.id),
                    "observations-1-taxon": str(taxon_lynx.id),
                    "observations-1-taxon_verified": "on",
                    "observations-1-identity": "",
                    "observations-1-identity_is_representative": "",
                    "observations-1-orientation": "N",
                    "observations-1-bbox_x_center": "",
                    "observations-1-bbox_y_center": "",
                    "observations-1-bbox_width": "",
                    "observations-1-bbox_height": "",
                    "observations-1-DELETE": "",
                    "mark_empty_image": "1",
                },
            ),
        )

        self.assertContains(response, "Replace observations")
        response = self.client.post(
            reverse("caidapp:media_file_update", args=[mediafile.pk]), dict(response.context["fields"])
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("caidapp:media_file_update", args=[mediafile.id]))
        mediafile.refresh_from_db()
        observations = list(mediafile.observations.order_by("id"))
        self.assertEqual(len(observations), 1)
        self.assertIsNone(observations[0].taxon_id)
        self.assertTrue(observations[0].is_no_detection_placeholder)
        self.assertTrue(observations[0].taxon_verified)
        self.assertIsNone(observations[0].bbox_x_center)
        self.assertIsNone(observations[0].bbox_y_center)
        self.assertIsNone(observations[0].bbox_width)
        self.assertIsNone(observations[0].bbox_height)

    def test_manual_identification_filters_by_configured_taxon_when_enabled(self):
        """Apply configured default and override taxa to manual identification eligibility."""
        wolf = TaxonFactory(name="Wolf")
        lynx = TaxonFactory(name="Lynx")
        bear = TaxonFactory(name="Bear")
        self.caiduser.workgroup.check_taxon_before_identification = True
        self.caiduser.workgroup.default_taxon_for_identification = wolf
        self.caiduser.workgroup.save()

        default_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            taxon_for_identification=None,
        )
        matching_default = MediaFileFactory(parent=default_archive, identity=None)
        AnimalObservationFactory(mediafile=matching_default, taxon=wolf)
        wrong_default = MediaFileFactory(parent=default_archive, identity=None)
        AnimalObservationFactory(mediafile=wrong_default, taxon=lynx)

        override_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            taxon_for_identification=bear,
        )
        matching_override = MediaFileFactory(parent=override_archive, identity=None)
        AnimalObservationFactory(mediafile=matching_override, taxon=bear)
        wrong_override = MediaFileFactory(parent=override_archive, identity=None)
        AnimalObservationFactory(mediafile=wrong_override, taxon=wolf)

        mediafile_ids = set(models.get_mediafiles_with_missing_identity(self.caiduser).values_list("id", flat=True))

        self.assertEqual(mediafile_ids, {matching_default.id, matching_override.id})

    def test_manual_identification_does_not_filter_taxon_when_disabled(self):
        """Include all unidentified taxa when taxon checks before identification are disabled."""
        wolf = TaxonFactory(name="Wolf")
        lynx = TaxonFactory(name="Lynx")
        self.caiduser.workgroup.check_taxon_before_identification = False
        self.caiduser.workgroup.default_taxon_for_identification = wolf
        self.caiduser.workgroup.save()
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            taxon_for_identification=wolf,
        )
        matching = MediaFileFactory(parent=archive, identity=None)
        AnimalObservationFactory(mediafile=matching, taxon=wolf)
        nonmatching = MediaFileFactory(parent=archive, identity=None)
        AnimalObservationFactory(mediafile=nonmatching, taxon=lynx)
        placeholder_only = MediaFileFactory(parent=archive, identity=None)

        mediafile_ids = set(models.get_mediafiles_with_missing_identity(self.caiduser).values_list("id", flat=True))

        self.assertEqual(mediafile_ids, {matching.id, nonmatching.id})
        self.assertNotIn(placeholder_only.id, mediafile_ids)

    def test_manual_identification_starts_with_accessible_unidentified_mediafile(self):
        """Start manual identification with an accessible item and expose the next item in its form."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        first_mediafile = MediaFileFactory(parent=archive, identity=None)
        second_mediafile = MediaFileFactory(parent=archive, identity=None)
        AnimalObservationFactory(mediafile=first_mediafile)
        AnimalObservationFactory(mediafile=second_mediafile)
        other_user = CaidUserFactory()
        other_archive = UploadedArchiveFactory(owner=other_user, is_for_identification=True)
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=other_archive))

        response = self.client.get(reverse("caidapp:manual_identification"))

        self.assertRedirects(
            response,
            reverse("caidapp:manual_identification_mediafile", args=[first_mediafile.id]),
            fetch_redirect_response=False,
        )
        detail_response = self.client.get(response.url)
        self.assertEqual(detail_response.status_code, 200)
        self.assertContains(detail_response, "Manual identification")
        self.assertContains(
            detail_response,
            reverse("caidapp:manual_identification_mediafile", args=[second_mediafile.id]),
        )

    def test_manual_identification_skips_mediafile_when_all_observations_are_identified(self):
        """Skip media files whose observations all carry an identity."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        identified_mediafile = MediaFileFactory(parent=archive, identity=None)
        unidentified_mediafile = MediaFileFactory(parent=archive, identity=None)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        AnimalObservationFactory(mediafile=identified_mediafile, identity=identity)
        AnimalObservationFactory(mediafile=unidentified_mediafile)

        response = self.client.get(reverse("caidapp:manual_identification"))

        self.assertRedirects(
            response,
            reverse("caidapp:manual_identification_mediafile", args=[unidentified_mediafile.id]),
            fetch_redirect_response=False,
        )

    def test_manual_identification_saves_identity_and_advances(self):
        """Persist the observation identity and advance manual identification to the next item."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        current_mediafile = MediaFileFactory(parent=archive, identity=None)
        next_mediafile = MediaFileFactory(parent=archive, identity=None)
        observation = AnimalObservationFactory(mediafile=current_mediafile, identity=None)
        AnimalObservationFactory(mediafile=next_mediafile)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)

        response = self.client.post(
            reverse("caidapp:manual_identification_mediafile", args=[current_mediafile.id]),
            self._base_mediafile_update_post_data(
                current_mediafile,
                total_forms=1,
                initial_forms=1,
                extra_form_data={
                    "observations-0-id": str(observation.id),
                    "observations-0-mediafile": str(current_mediafile.id),
                    "observations-0-taxon": "",
                    "observations-0-identity": str(identity.id),
                    "observations-0-orientation": "N",
                    "observations-0-bbox_x_center": "",
                    "observations-0-bbox_y_center": "",
                    "observations-0-bbox_width": "",
                    "observations-0-bbox_height": "",
                    "observations-0-DELETE": "",
                },
            ),
        )

        self.assertRedirects(
            response,
            reverse("caidapp:manual_identification_mediafile", args=[next_mediafile.id]),
            fetch_redirect_response=False,
        )
        observation.refresh_from_db()
        self.assertEqual(observation.identity, identity)

    def test_manual_identification_keeps_eligible_sibling_and_skip_moves_forward(self):
        """Keep the current file while a sibling needs an identity and advance after a skip."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        earlier = AnimalObservationFactory(mediafile__parent=archive)
        first = AnimalObservationFactory(mediafile__parent=archive)
        sibling = AnimalObservationFactory(mediafile=first.mediafile)
        later = AnimalObservationFactory(mediafile__parent=archive)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        url = reverse("caidapp:manual_identification_mediafile", args=[first.mediafile_id])
        later_url = reverse("caidapp:manual_identification_mediafile", args=[later.mediafile_id])

        data = self._base_mediafile_update_post_data(first.mediafile, total_forms=2, initial_forms=2)
        for index, observation in enumerate((first, sibling)):
            data.update(
                {
                    f"observations-{index}-id": str(observation.pk),
                    f"observations-{index}-mediafile": str(first.mediafile_id),
                    f"observations-{index}-taxon": str(observation.taxon_id),
                    f"observations-{index}-taxon_verified": "on",
                    f"observations-{index}-orientation": "N",
                    f"observations-{index}-identity": str(identity.pk) if index == 0 else "",
                }
            )

        self.assertRedirects(self.client.post(url, data), url, fetch_redirect_response=False)
        first.refresh_from_db()
        sibling.refresh_from_db()
        self.assertEqual(first.identity, identity)
        self.assertIsNone(sibling.identity_id)
        self.assertEqual(self.client.get(url).context["skip_url"], later_url)
        self.assertIsNone(self.client.get(later_url).context["skip_url"])

        data["editor_revision"] = self.client.get(url).context["editor_revision"]
        # A save without further progress advances rather than sending the user back to an earlier file.
        self.assertRedirects(self.client.post(url, data), later_url, fetch_redirect_response=False)
        self.assertIsNone(earlier.identity_id)

        data["observations-1-identity"] = str(identity.pk)
        self.assertRedirects(self.client.post(url, data), later_url, fetch_redirect_response=False)
        self.assertEqual(self.client.get(url).status_code, 404)

        last_data = self._base_mediafile_update_post_data(later.mediafile, total_forms=1, initial_forms=1)
        last_data.update(
            {
                "observations-0-id": str(later.pk),
                "observations-0-mediafile": str(later.mediafile_id),
                "observations-0-taxon": str(later.taxon_id),
                "observations-0-taxon_verified": "on",
                "observations-0-orientation": "N",
                "observations-0-identity": str(identity.pk),
            }
        )
        response = self.client.post(later_url, last_data)
        self.assertRedirects(response, reverse("caidapp:dash_identities"), fetch_redirect_response=False)
        self.assertContains(self.client.get(response.url), "Some observations still need an identity.")
        self.assertRedirects(
            self.client.get(reverse("caidapp:manual_identification")),
            reverse("caidapp:manual_identification_mediafile", args=[earlier.mediafile_id]),
            fetch_redirect_response=False,
        )

    def test_manual_assignment_preserves_media_and_already_assigned_observations(self):
        """Apply identity edits without changing the media file, albums, or other observations."""
        profile = self.caiduser
        profile.workgroup_admin = False
        profile.can_edit_taxon_data = profile.can_edit_other_records = False
        profile.save(update_fields=["workgroup_admin", "can_edit_taxon_data", "can_edit_other_records"])
        mediafile = MediaFileFactory(
            parent=UploadedArchiveFactory(owner=profile, is_for_identification=True), note="Keep this note"
        )
        album = AlbumFactory(owner=profile)
        mediafile.album_set.add(album)
        existing = IndividualIdentityFactory(owner_workgroup=profile.workgroup)
        chosen = IndividualIdentityFactory(owner_workgroup=profile.workgroup)
        target = AnimalObservationFactory(mediafile=mediafile, bbox_width=0.4)
        assigned = AnimalObservationFactory(mediafile=mediafile, identity=existing)
        url = reverse("caidapp:manual_identification_mediafile", args=[mediafile.pk])
        response = self.client.get(url)
        self.assertTemplateUsed(response, "caidapp/manual_identification.html")
        self.assertEqual(response.context["pending_observation_count"], 1)
        self.assertContains(response, reverse("caidapp:media_file_update", args=[mediafile.pk]))

        response = self.client.post(
            url,
            {
                "editor_revision": response.context["editor_revision"],
                "assignments-TOTAL_FORMS": "2",
                "assignments-INITIAL_FORMS": "2",
                "assignments-0-id": target.pk,
                "assignments-0-identity": chosen.pk,
                "assignments-0-identity_is_representative": "on",
                "assignments-0-bbox_width": "0.9",
                "assignments-0-taxon": "",
                "assignments-1-id": assigned.pk,
                "assignments-1-identity": chosen.pk,
                "assignments-1-DELETE": "on",
                "note": "Ignored",
            },
        )

        self.assertRedirects(response, reverse("caidapp:dash_identities"), fetch_redirect_response=False)
        target.refresh_from_db()
        assigned.refresh_from_db()
        mediafile.refresh_from_db()
        self.assertEqual(target.identity, chosen)
        self.assertEqual(target.updated_by, profile)
        self.assertTrue(target.identity_is_representative)
        self.assertEqual(target.bbox_width, 0.4)
        self.assertIsNotNone(target.taxon_id)
        self.assertEqual(assigned.identity, existing)
        self.assertEqual(mediafile.note, "Keep this note")
        self.assertEqual(list(mediafile.album_set.all()), [album])

    def test_manual_identification_rejects_reference_without_identity(self):
        """Keep the observation pending when reference status is selected without an identity."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        observation = AnimalObservationFactory(mediafile__parent=archive)
        response = self.client.post(
            reverse("caidapp:manual_identification_mediafile", args=[observation.mediafile_id]),
            {
                "editor_revision": self.client.get(
                    reverse("caidapp:manual_identification_mediafile", args=[observation.mediafile_id])
                ).context["editor_revision"],
                "assignments-TOTAL_FORMS": "1",
                "assignments-INITIAL_FORMS": "1",
                "assignments-0-id": observation.pk,
                "assignments-0-identity_is_representative": "on",
            },
        )
        self.assertContains(response, "Choose an identity before marking a reference.")
        observation.refresh_from_db()
        self.assertIsNone(observation.identity_id)
        self.assertFalse(observation.identity_is_representative)


class IdentityListBulkActionsTest(TestCase):
    def setUp(self):
        """Authenticate an identity owner for list filtering, bulk actions, and return navigation."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_catalogue_shares_comparison_and_sort_controls(self):
        """Expose the same selection workflow in both identity layouts."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        for layout in ("cards", "list"):
            response = self.client.get(
                reverse("caidapp:individual_identities"), {"view": layout, "sort": "last_seen", "dir": "desc"}
            )
            self.assertContains(response, "js-compare-identities", count=1)
            self.assertContains(response, "Sort by Last seen")
            self.assertContains(response, "Descending. Sort ascending")
            self.assertContains(response, reverse("caidapp:individual_identity_update", args=[identity.pk]), count=1)

    def test_layout_link_pins_saved_identity_sort_and_page_size(self):
        """Do not switch to a different set of identities when list preferences differ."""
        url = reverse("caidapp:individual_identities")
        self.client.get(url, {"sort": "last_seen", "dir": "desc", "per_page": 12})
        response = self.client.get(url, {"search": "alpha"})
        self.assertContains(
            response, 'href="?search=alpha&amp;view=list&amp;sort=last_seen&amp;dir=desc&amp;per_page=12"'
        )

    def test_identity_search_supports_explicit_regex(self):
        """Apply the explicitly enabled regex option to identity list search."""
        matching = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha 1234")
        non_matching = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta 12345")

        response = self.client.get(
            reverse("caidapp:individual_identities"),
            {
                "search": r"^\D*\d\D*\d\D*\d\D*\d\D*$",
                "search_regex": "true",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, matching.name)
        self.assertNotContains(response, non_matching.name)

    def test_bulk_delete_confirm_and_delete_are_limited_to_user_workgroup(self):
        """Confirm and delete only identities in the user's workgroup, clearing their observation references."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Delete me")
        other_caiduser = CaidUserFactory()
        other_identity = IndividualIdentityFactory(owner_workgroup=other_caiduser.workgroup, name="Private identity")
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, identity=identity)

        confirm_response = self.client.post(
            reverse("caidapp:individual_identities"),
            {
                "bulk_action": "confirm_delete",
                "selected_identity_ids": [str(identity.id), str(other_identity.id)],
            },
        )

        self.assertEqual(confirm_response.status_code, 200)
        self.assertContains(confirm_response, "Delete me")
        self.assertNotContains(confirm_response, "Private identity")

        delete_response = self.client.post(
            reverse("caidapp:individual_identities"),
            {
                "bulk_action": "delete_selected",
                "confirm_delete": "yes",
                "delete_review": confirm_response.context["delete_review"],
                "selected_identity_ids": [str(identity.id), str(other_identity.id)],
            },
        )

        self.assertRedirects(delete_response, reverse("caidapp:individual_identities"))
        self.assertFalse(models.IndividualIdentity.objects.filter(id=identity.id).exists())
        self.assertTrue(models.IndividualIdentity.objects.filter(id=other_identity.id).exists())
        mediafile.refresh_from_db()
        self.assertFalse(mediafile.observations.exclude(identity=None).exists())

    def test_identity_delete_rejects_an_unreviewed_assignment(self):
        """A new assignment changes what would become unassigned."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        url = reverse("caidapp:individual_identities")
        data = {"bulk_action": "confirm_delete", "selected_identity_ids": [identity.pk]}
        review = self.client.post(url, data)
        mediafile = MediaFileFactory(parent__owner=self.caiduser, identity=identity)
        data.update(bulk_action="delete_selected", confirm_delete="yes", delete_review=review.context["delete_review"])
        self.client.post(url, data)
        self.assertEqual(mediafile.observations.get().identity_id, identity.pk)

    def test_bulk_delete_redirects_to_first_page_when_last_page_disappears(self):
        """Return to the first page after deleting the last identity on the current page."""
        identities = [
            IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name=f"Identity {index:02d}")
            for index in range(25)
        ]
        list_url = reverse("caidapp:individual_identities")
        return_url = f"{list_url}?view=list&sort=mediafile_count&dir=desc&page=2"

        confirm_response = self.client.post(
            return_url, {"bulk_action": "confirm_delete", "selected_identity_ids": [str(identities[-1].id)]}
        )
        response = self.client.post(
            return_url,
            {
                "bulk_action": "delete_selected",
                "confirm_delete": "yes",
                "delete_review": confirm_response.context["delete_review"],
                "selected_identity_ids": [str(identities[-1].id)],
                "return_url": return_url,
            },
        )

        expected_url = f"{list_url}?view=list&sort=mediafile_count&dir=desc&page=1"
        self.assertRedirects(response, expected_url)
        self.assertFalse(models.IndividualIdentity.objects.filter(id=identities[-1].id).exists())

    def test_bulk_open_sequences_redirects_to_multiple_identity_filter(self):
        """Open sequences with both selected identities encoded in the filter URL."""
        first = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="First")
        second = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Second")

        response = self.client.post(
            reverse("caidapp:individual_identities"),
            {
                "bulk_action": "open_sequences",
                "selected_identity_ids": [str(first.id), str(second.id)],
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("caidapp:sequences"), response["Location"])
        self.assertIn(f"individual_identity_ids={first.id}", response["Location"])
        self.assertIn(f"individual_identity_ids={second.id}", response["Location"])

    def test_list_view_edit_links_preserve_tabular_layout_in_next(self):
        """Preserve tabular layout in identity edit links' return destinations."""
        for index in range(25):
            IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name=f"Identity {index:02d}")
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Zulu")

        response = self.client.get(reverse("caidapp:individual_identities"), {"view": "list", "page": 2})

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            f'{reverse("caidapp:individual_identity_update", args=[identity.id])}'
            "?next=/caidapp/individual_identities/%3Fview%3Dlist%26page%3D2",
        )

    def test_identity_update_links_to_sequences(self):
        """Offer observation and sequence links scoped to the edited identity."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")

        response = self.client.get(reverse("caidapp:individual_identity_update", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'{reverse("caidapp:observations")}?identity={identity.id}')
        self.assertContains(response, "Sequences")
        self.assertContains(response, "Save changes", count=1)
        self.assertContains(response, f'{reverse("caidapp:sequences")}?individual_identity_id={identity.id}')

    def test_identity_detail_is_workgroup_scoped_and_observation_based(self):
        """Show the identity's own reference media while excluding foreign identities."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        sibling = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        foreign = IndividualIdentityFactory(name="Foreign identity")
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=mediafile, identity=identity, identity_is_representative=False)
        AnimalObservationFactory(mediafile=mediafile, identity=sibling, identity_is_representative=True)
        response = self.client.get(reverse("caidapp:individual_identity_detail", args=[identity.pk]))
        self.assertTemplateUsed(response, "caidapp/individual_identity_detail.html")
        self.assertEqual(response.context["mediafiles_count"], 1)
        self.assertEqual(response.context["observations_count"], 1)
        self.assertEqual(response.context["reference_count"], 0)
        self.assertContains(response, "Recent media")
        self.assertEqual(
            self.client.get(reverse("caidapp:individual_identity_detail", args=[foreign.pk])).status_code, 404
        )

    def test_identity_detail_and_edit_with_observer_permission(self):
        """Keep identity details accessible while withholding edit actions from observers."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save()
        detail = self.client.get(reverse("caidapp:individual_identity_detail", args=[identity.pk]))
        self.assertEqual(detail.status_code, 200)
        self.assertNotContains(detail, "Edit identity")
        edit = self.client.get(reverse("caidapp:individual_identity_update", args=[identity.pk]))
        self.assertEqual(edit.status_code, 200)
        self.assertNotContains(edit, "Save changes")

    def test_personal_identity_workspace_excludes_unrelated_legacy_identities(self):
        """A missing workgroup does not expose every identity with a null owner."""
        self.caiduser.workgroup = None
        self.caiduser.save()
        own = IndividualIdentityFactory(owner_workgroup=None, updated_by=self.caiduser, name="Personal identity")
        foreign = IndividualIdentityFactory(owner_workgroup=None, name="Unrelated legacy identity")
        url = reverse("caidapp:individual_identity_detail", args=[own.pk])
        self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual(
            self.client.get(reverse("caidapp:individual_identity_detail", args=[foreign.pk])).status_code, 404
        )
        self.assertEqual(
            self.client.get(reverse("caidapp:individual_identity_update", args=[foreign.pk])).status_code, 404
        )
        catalogue = self.client.get(reverse("caidapp:individual_identities"))
        self.assertContains(catalogue, own.name)
        self.assertNotContains(catalogue, foreign.name)

    def test_identity_editor_deletion_confirmation_respects_identity_permission_and_return_url(self):
        """Allow identity-only editors to review deletion and return to the edit form."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        edit_url = reverse("caidapp:individual_identity_update", args=[identity.pk])
        self.caiduser.workgroup_admin = False
        self.caiduser.can_edit_other_records = False
        self.caiduser.can_edit_identity_data = True
        self.caiduser.save()
        response = self.client.post(
            reverse("caidapp:individual_identities"),
            {"bulk_action": "confirm_delete", "selected_identity_ids": [identity.pk], "cancel_url": edit_url},
        )
        self.assertTemplateUsed(response, "caidapp/individual_identities_bulk_delete_confirm.html")
        self.assertEqual(response.context["cancel_url"], edit_url)
        self.assertTrue(models.IndividualIdentity.objects.filter(pk=identity.pk).exists())

    def test_shared_identity_requires_sign_in_to_display_record(self):
        """Keep shared identity content hidden from unauthenticated visitors."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Shared sample identity")
        url = reverse("caidapp:shared_individual_identity", args=[identity.hash])
        self.assertContains(self.client.get(url), identity.name)
        self.client.logout()
        response = self.client.get(url)
        self.assertContains(response, "Sign in to view this shared identity")
        self.assertNotContains(response, identity.name)

    def test_identity_update_redirects_back_to_tabular_list_when_next_is_set(self):
        """Save identity edits and return to the requested tabular list."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha", code="A-1")
        next_url = f"{reverse('caidapp:individual_identities')}?view=list&page=2"

        response = self.client.post(
            reverse("caidapp:individual_identity_update", args=[identity.id]),
            {
                "next": next_url,
                "name": "Alpha edited",
                "code": "A-1",
                "juv_code": "",
                "sex": "U",
                "coat_type": "U",
                "note": "",
                "birth_date": "",
                "death_date": "",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response["Location"], next_url)
        identity.refresh_from_db()
        self.assertEqual(identity.name, "Alpha edited")

    def test_identity_update_shows_mediafile_count_link(self):
        """Link the identity's two media files from its edit page."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile_one = MediaFileFactory(parent=archive)
        mediafile_two = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=mediafile_one, identity=identity)
        AnimalObservationFactory(mediafile=mediafile_two, identity=identity)

        response = self.client.get(reverse("caidapp:individual_identity_update", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["mediafiles_count"], 2)
        self.assertContains(response, reverse("caidapp:individual_identity_mediafiles", args=[identity.id]))

    def test_identity_update_nav_shows_mediafile_and_sequence_counts(self):
        """Show distinct media-file and sequence totals in identity edit navigation."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile_one = MediaFileFactory(parent=archive, sequence=sequence)
        mediafile_two = MediaFileFactory(parent=archive, sequence=sequence)
        AnimalObservationFactory(mediafile=mediafile_one, identity=identity)
        AnimalObservationFactory(mediafile=mediafile_two, identity=identity)

        response = self.client.get(reverse("caidapp:individual_identity_update", args=[identity.id]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["mediafiles_count"], 2)
        self.assertEqual(response.context["sequences_count"], 1)


def selection_payload(response):
    """Return the payload of the workflow selection named in the redirect URL."""
    return models.WorkflowSelection.objects.get(pk=response.url.split("selection=")[1]).payload


def apply_preview(client, url, data):
    """Preview the posted data and apply it with the returned preview token."""
    preview = client.post(url, {**data, "action": "preview"})
    return client.post(url, {**data, "action": "apply", "preview_token": preview.context["preview_token"]})


class SequenceViewTest(TestCase):
    def setUp(self):
        """Authenticate an archive owner for sequence grouping, bulk actions, and import/export tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_sequence_view_groups_mediafiles_by_sequence(self):
        """Display temporally grouped media files together under their sequence."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality = LocalityFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        first_mediafile = MediaFileFactory(
            parent=archive,
            locality=locality,
            sequence=sequence,
            original_filename="first.jpg",
            captured_at=pd.Timestamp("2024-01-01T10:00:00Z").to_pydatetime(),
        )
        second_mediafile = MediaFileFactory(
            parent=archive,
            locality=locality,
            sequence=sequence,
            original_filename="second.jpg",
            captured_at=pd.Timestamp("2024-01-01T10:01:00Z").to_pydatetime(),
        )
        AnimalObservationFactory(mediafile=first_mediafile)
        AnimalObservationFactory(mediafile=second_mediafile)

        response = self.client.get(reverse("caidapp:sequences"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Sequence")
        self.assertContains(response, "first.jpg")
        self.assertContains(response, "second.jpg")

    def test_sequence_view_paginates_an_upload_without_sequences(self):
        """List unsequenced files from the selected upload in both layouts."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafiles = [
            MediaFileFactory(parent=archive, sequence=None, original_filename=f"email-{index}.jpg")
            for index in range(13)
        ]
        other_archive = UploadedArchiveFactory(owner=self.caiduser)
        MediaFileFactory(parent=other_archive, sequence=None, original_filename="outside-upload.jpg")
        url = reverse("caidapp:sequences")
        filters = {"uploadedarchive_id": archive.id, "per_page": 12}

        response = self.client.get(url, filters)

        self.assertContains(response, "13 matching media files · 0 sequences")
        self.assertContains(response, "Page 1 of 2")
        self.assertContains(response, f'id="mediafile-checkbox-{mediafiles[-1].id}"')
        self.assertNotContains(response, "email-0.jpg")
        self.assertNotContains(response, "outside-upload.jpg")
        self.assertEqual(self.client.session["mediafile_ids_page"], [item.id for item in reversed(mediafiles[1:])])

        response = self.client.get(url, {**filters, "page": 2, "view": "list"})

        self.assertContains(response, f'id="mediafile-checkbox-list-{mediafiles[0].id}"')
        self.assertContains(
            response, f'href="?uploadedarchive_id={archive.id}&amp;per_page=12&amp;page=2&amp;view=cards"'
        )
        self.assertContains(response, "email-0.jpg")
        self.assertNotContains(response, "email-12.jpg")
        self.assertEqual(self.client.session["mediafile_ids_page"], [mediafiles[0].id])

        response = self.client.post(
            url + f"?uploadedarchive_id={archive.id}",
            {"btnDownloadSequences": "1", "selected_mediafile_ids": [str(mediafiles[0].id)]},
        )

        self.assertTrue(response.url.startswith(reverse("caidapp:download_sequences") + "?selection="))
        self.assertEqual(selection_payload(response)["files"], [mediafiles[0].id])

    def test_sequence_view_sorts_and_filters_standalone_files_alongside_sequences(self):
        """Apply shared ordering and keep complete sequences visible under a filename filter."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        matching = MediaFileFactory(parent=archive, sequence=sequence, original_filename="target-sequence.jpg")
        sibling = MediaFileFactory(parent=archive, sequence=sequence, original_filename="sibling.jpg")
        standalone = MediaFileFactory(parent=archive, sequence=None, original_filename="target-standalone.jpg")
        MediaFileFactory(parent=archive, sequence=None, original_filename="unrelated.jpg")
        url = reverse("caidapp:sequences")
        filters = {"uploadedarchive_id": archive.id, "search": "target"}

        for sort, expected_ids in {
            "captured_desc": [standalone.id, matching.id, sibling.id],
            "captured_asc": [matching.id, sibling.id, standalone.id],
            "count_desc": [matching.id, sibling.id, standalone.id],
            "count_asc": [standalone.id, matching.id, sibling.id],
            "sequence_asc": [matching.id, sibling.id, standalone.id],
            "sequence_desc": [matching.id, sibling.id, standalone.id],
        }.items():
            with self.subTest(sort=sort):
                response = self.client.get(url, {**filters, "sort": sort})

                self.assertContains(response, "2 matching media files · 1 sequence")
                self.assertContains(response, standalone.original_filename)
                self.assertContains(response, sibling.original_filename)
                self.assertNotContains(response, "unrelated.jpg")
                self.assertEqual(self.client.session["mediafile_ids_page"], expected_ids)

        standalone.refresh_from_db()
        self.assertIsNone(standalone.sequence_id)

    def test_sequence_bbox_preview_uses_image_area_wrapper(self):
        """Provide an image-area wrapper and synchronization hook for sequence bbox overlays."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="bbox.jpg")
        AnimalObservationFactory(
            mediafile=mediafile,
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.3,
        )

        response = self.client.get(reverse("caidapp:sequences"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "bbox-preview-frame")
        self.assertContains(response, "bbox-image-area")
        self.assertContains(response, "caidapp/js/layout.js", count=1)
        self.assertNotContains(response, "function syncBboxPreviewFrame")

    def test_video_cards_use_static_image_and_lazy_motion_preview(self):
        """Use a static video card image and load its motion preview lazily in sequences."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            media_type="video",
            original_filename="clip.mp4",
            static_thumbnail=SimpleUploadedFile("clip-static.webp", b"static", content_type="image/webp"),
            thumbnail=SimpleUploadedFile("clip-motion.webp", b"motion", content_type="image/webp"),
        )
        AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.5, bbox_y_center=0.5)

        response = self.client.get(reverse("caidapp:sequences"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'src="{mediafile.static_thumbnail.url}"')
        self.assertContains(response, f'data-motion-src="{mediafile.thumbnail.url}"')
        self.assertContains(response, "media-type-video-badge")

    def test_bulk_identity_post_rejects_identity_from_other_workgroup(self):
        """Reject another workgroup's identity in a bulk post and retain the placeholder."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="selected.jpg")
        other_identity = IndividualIdentityFactory(name="Foreign Identity")

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "identity": str(other_identity.id),
                "btnBulkProcessing_id_identity": "Apply to selection",
            },
        )

        self.assertEqual(response.status_code, 200)
        mediafile.refresh_from_db()
        self.assertTrue(mediafile.observations.get().is_no_detection_placeholder)

    def test_mediafiles_bbox_preview_uses_image_area_wrapper(self):
        """Provide the bbox image-area wrapper on media-file cards as well as sequence cards."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="bbox.jpg")
        AnimalObservationFactory(
            mediafile=mediafile,
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.3,
        )

        response = self.client.get(reverse("caidapp:media_files"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "bbox-preview-frame")
        self.assertContains(response, "bbox-image-area")
        self.assertContains(response, "caidapp/js/layout.js", count=1)
        self.assertNotContains(response, "function syncBboxPreviewFrame")

    def test_mediafiles_star_uses_first_observation_representative_flag(self):
        """Show a representative star and label from the media file's single observation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        mediafile = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=mediafile, identity=identity, identity_is_representative=True)

        response = self.client.get(reverse("caidapp:media_files"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'data-mediafile-id="{mediafile.id}"')
        self.assertContains(response, "bi-star-fill")
        self.assertContains(response, "Alpha")

    def test_mediafiles_card_shows_observation_identities_with_expand_badge(self):
        """Summarize multiple observation identities on a card with expandable additional labels."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        second_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        third_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Gamma")
        mediafile = MediaFileFactory(parent=archive, identity=None, original_filename="multi-identity.jpg")
        AnimalObservationFactory(mediafile=mediafile, identity=first_identity)
        AnimalObservationFactory(mediafile=mediafile, identity=second_identity)
        AnimalObservationFactory(mediafile=mediafile, identity=third_identity)

        response = self.client.get(reverse("caidapp:media_files"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "multi-identity.jpg")
        self.assertContains(response, "Alpha")
        self.assertContains(response, "Beta")
        self.assertContains(response, "+1")
        self.assertContains(response, f'id="mediafile-identities-{mediafile.id}"')
        self.assertContains(response, "Gamma")

    def test_mediafiles_star_is_informational_for_multiple_observations(self):
        """Make the representative star informational when a media file has multiple observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        second_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        mediafile = MediaFileFactory(parent=archive, identity=None, identity_is_representative=False)
        AnimalObservationFactory(mediafile=mediafile, identity=first_identity, identity_is_representative=True)
        AnimalObservationFactory(mediafile=mediafile, identity=second_identity, identity_is_representative=False)

        response = self.client.get(reverse("caidapp:media_files"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, f'data-mediafile-id="{mediafile.id}"')
        self.assertContains(response, "multiple observations")
        self.assertContains(response, "Edit representative flags in the media file detail.")

    def test_representative_mediafiles_star_is_informational_for_multiple_observations(self):
        """Disable ambiguous star toggling for multiple observations in the representative listing."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        taxon = TaxonFactory(name="Lynx")
        archive.taxon_for_identification = taxon
        archive.save(update_fields=["taxon_for_identification"])
        first_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        second_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        mediafile = MediaFileFactory(parent=archive, identity=None, identity_is_representative=False)
        AnimalObservationFactory(
            mediafile=mediafile, taxon=taxon, identity=first_identity, identity_is_representative=True
        )
        AnimalObservationFactory(
            mediafile=mediafile, taxon=taxon, identity=second_identity, identity_is_representative=False
        )

        response = self.client.get(reverse("caidapp:media_files"), {"identity_is_representative": "true"})

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, f'data-mediafile-id="{mediafile.id}"')
        self.assertContains(response, "multiple observations")
        self.assertContains(response, "Edit representative flags in the media file detail.")

    def test_sequence_view_search_matches_mediafile_filename_and_keeps_full_sequence(self):
        """Keep all sequence siblings visible while marking which filenames match the search."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        matching_sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        matching_mediafile = MediaFileFactory(
            parent=archive,
            sequence=matching_sequence,
            original_filename="Brdy/alpha_1234.jpg",
        )
        sibling_mediafile = MediaFileFactory(
            parent=archive,
            sequence=matching_sequence,
            original_filename="Brdy/not-matching.jpg",
        )
        MediaFileFactory(
            parent=archive,
            sequence=other_sequence,
            original_filename="Brdy/unrelated.jpg",
        )

        response = self.client.get(reverse("caidapp:sequences"), {"search": "1234"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, matching_mediafile.original_filename)
        self.assertContains(response, sibling_mediafile.original_filename)
        self.assertContains(response, "sequence-nonmatching-mediafile")
        self.assertContains(response, "1 outside the filter")
        self.assertContains(response, "Select matching media files on this page")
        self.assertContains(response, "Select whole sequences on this page")
        self.assertNotContains(response, "Brdy/unrelated.jpg")

    def test_sequence_view_shows_primary_locality_and_expandable_extra_count(self):
        """Show the primary sequence locality and an expandable count of additional localities."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality_primary = LocalityFactory(owner=self.caiduser, name="Xandovice")
        locality_secondary = LocalityFactory(owner=self.caiduser, name="Ypovice")
        sequence = SequenceFactory(uploaded_archive=archive)
        MediaFileFactory(parent=archive, locality=locality_primary, sequence=sequence, original_filename="first.jpg")
        MediaFileFactory(parent=archive, locality=locality_primary, sequence=sequence, original_filename="second.jpg")
        MediaFileFactory(parent=archive, locality=locality_secondary, sequence=sequence, original_filename="third.jpg")

        response = self.client.get(reverse("caidapp:sequences"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Xandovice")
        self.assertContains(response, "+1")
        self.assertContains(response, "Ypovice")

    def test_sequence_view_has_collapsed_bulk_controls_and_expand_all_actions(self):
        """Render collapsed bulk controls and sequence selection consistently across grid and list layouts."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        one_file_sequence = SequenceFactory(uploaded_archive=archive)
        two_file_sequence = SequenceFactory(uploaded_archive=archive)
        three_file_sequence = SequenceFactory(uploaded_archive=archive)
        one_mediafile = MediaFileFactory(parent=archive, sequence=one_file_sequence, original_filename="one.jpg")
        MediaFileFactory(parent=archive, sequence=two_file_sequence, original_filename="two-a.jpg")
        MediaFileFactory(parent=archive, sequence=two_file_sequence, original_filename="two-b.jpg")
        MediaFileFactory(parent=archive, sequence=three_file_sequence, original_filename="three-a.jpg")
        MediaFileFactory(parent=archive, sequence=three_file_sequence, original_filename="three-b.jpg")
        MediaFileFactory(parent=archive, sequence=three_file_sequence, original_filename="three-c.jpg")

        response = self.client.get(reverse("caidapp:sequences"))
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="sequence-bulk-processing"')
        self.assertContains(response, "js-expand-all-sequences")
        self.assertContains(response, "js-collapse-all-sequences")
        self.assertContains(response, 'name="btnDownloadSequences"')
        self.assertContains(response, "Change date and time")
        self.assertContains(response, "Dissolve to single-media sequences")
        self.assertContains(response, "js-requires-selection")
        self.assertNotContains(response, "Select all media files on this page and continue?")
        self.assertContains(response, 'name="btnDownloadSequences" value="matching"')
        self.assertContains(response, "Select whole sequence")
        self.assertNotContains(response, "Select all media files in sequence")
        self.assertContains(response, "No media files selected")
        self.assertLess(content.index("js-select-matching-mediafiles"), content.index('name="btnDownloadSequences"'))
        self.assertContains(response, 'aria-label="Filter media files"')
        self.assertContains(response, "Apply filters")
        self.assertContains(response, "caidapp/css/sequences.css")
        self.assertContains(response, "js-sequence-checkbox sequence-checkbox-prominent")
        self.assertContains(response, "sequence-mediafile-checkbox-overlay")
        self.assertContains(response, 'js-sequence-checkbox[data-has-matching-mediafile="true"]')
        self.assertContains(response, "if(!hasIndividualMediafileCheckbox){ setCheckboxState(checkbox, true); }")
        self.assertContains(response, 'class="media-card-actions"')
        self.assertContains(response, "Show 2 media files")
        self.assertContains(response, "Show 3 media files")
        self.assertNotContains(response, "First media file details")
        self.assertNotContains(response, 'class="metadata-disclosure sequence-disclosure" open')
        self.assertNotIn(f'data-sequence-id="{one_file_sequence.id}" class="sequence-extra-card', content)
        self.assertContains(response, f'id="sequence-checkbox-{one_file_sequence.id}"')
        self.assertNotContains(response, f'id="mediafile-checkbox-{one_mediafile.id}"')
        self.assertContains(response, f'data-sequence-id="{two_file_sequence.id}"')
        self.assertContains(response, "sequence-lead-card")
        self.assertContains(response, "sequence-extra-card")
        self.assertContains(response, f'data-sequence-id="{three_file_sequence.id}"')

        list_response = self.client.get(reverse("caidapp:sequences"), {"view": "list"})
        self.assertContains(list_response, "<table ", count=1)
        self.assertContains(list_response, 'class="sequence-list-row"', count=2)
        self.assertContains(list_response, f'id="sequence-checkbox-list-{one_file_sequence.id}"')
        self.assertContains(list_response, 'data-mediafile-count="1"')
        self.assertContains(list_response, 'data-has-matching-mediafile="true"')
        self.assertNotContains(list_response, f'id="mediafile-checkbox-list-{one_mediafile.id}"')

    def test_observer_can_browse_without_media_bulk_controls(self):
        """Keep sequence previews and comparison available to a read-only observer."""
        self.caiduser.is_observer = True
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["is_observer", "workgroup_admin"])
        archive = UploadedArchiveFactory(owner=self.caiduser)
        MediaFileFactory(parent=archive, original_filename="forest.jpg")

        response = self.client.get(reverse("caidapp:sequences"))

        self.assertContains(response, "forest.jpg")
        self.assertContains(response, reverse("caidapp:comparison"))
        self.assertNotContains(response, 'name="btnDownloadSequences"')
        self.assertNotContains(response, 'name="selected_mediafile_ids"')

    def test_sequence_bulk_verify_taxon_skips_no_detection_placeholder_without_taxon(self):
        """Leave an empty no-detection placeholder unverified during bulk taxon verification."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="empty-observation.jpg")

        response = self.client.post(
            reverse("caidapp:sequences") + "?show_overview_button=true&taxon_verified=false",
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "taxon_verified": "on",
                "btnBulkProcessing_set_taxon_verified": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        observation = mediafile.observations.get()
        self.assertTrue(observation.is_no_detection_placeholder)
        self.assertFalse(observation.taxon_verified)

    def test_sequence_bulk_set_full_image_bbox_updates_selected_mediafiles(self):
        """Set full-image bboxes only on selected sequence media files, including initially empty files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        selected_mediafile = MediaFileFactory(
            parent=archive, sequence=selected_sequence, original_filename="selected.jpg"
        )
        selected_without_observation = MediaFileFactory(
            parent=archive,
            sequence=selected_sequence,
            original_filename="selected-no-obs.jpg",
        )
        untouched_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence, original_filename="other.jpg")
        selected_observation = AnimalObservationFactory(mediafile=selected_mediafile)
        AnimalObservationFactory(mediafile=untouched_mediafile)

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_sequence_ids": [str(selected_sequence.id)],
                "btnBulkProcessing_set_full_image_bbox": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        selected_observation.refresh_from_db()
        self.assertEqual(selected_observation.bbox_x_center, 0.5)
        self.assertEqual(selected_observation.bbox_y_center, 0.5)
        self.assertEqual(selected_observation.bbox_width, 1.0)
        self.assertEqual(selected_observation.bbox_height, 1.0)

        created_observation = selected_without_observation.observations.get()
        self.assertEqual(created_observation.bbox_x_center, 0.5)
        self.assertEqual(created_observation.bbox_y_center, 0.5)
        self.assertEqual(created_observation.bbox_width, 1.0)
        self.assertEqual(created_observation.bbox_height, 1.0)

        untouched_observation = untouched_mediafile.observations.get()
        self.assertIsNone(untouched_observation.bbox_x_center)
        self.assertIsNone(untouched_observation.bbox_y_center)
        self.assertIsNone(untouched_observation.bbox_width)
        self.assertIsNone(untouched_observation.bbox_height)

    def test_sequence_bulk_remove_bbox_keeps_identities(self):
        """Remove selected bboxes without clearing identities or changing unselected observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        selected_mediafile = MediaFileFactory(parent=archive, sequence=selected_sequence)
        selected_without_observation = MediaFileFactory(parent=archive, sequence=selected_sequence)
        untouched_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence)
        selected_observation = AnimalObservationFactory(
            mediafile=selected_mediafile,
            identity=identity,
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.4,
            bbox_height=0.3,
        )
        untouched_observation = AnimalObservationFactory(
            mediafile=untouched_mediafile,
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.4,
            bbox_height=0.3,
        )

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_sequence_ids": [str(selected_sequence.id)],
                "btnBulkProcessing_remove_bbox": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        selected_observation.refresh_from_db()
        self.assertEqual(selected_observation.identity, identity)
        self.assertIsNone(selected_observation.bbox_x_center)
        self.assertIsNone(selected_observation.bbox_y_center)
        self.assertIsNone(selected_observation.bbox_width)
        self.assertIsNone(selected_observation.bbox_height)
        self.assertTrue(selected_without_observation.observations.get().is_no_detection_placeholder)

        untouched_observation.refresh_from_db()
        self.assertEqual(untouched_observation.bbox_x_center, 0.5)
        self.assertEqual(untouched_observation.bbox_y_center, 0.5)
        self.assertEqual(untouched_observation.bbox_width, 0.4)
        self.assertEqual(untouched_observation.bbox_height, 0.3)

    def test_sequence_verification_mode_groups_matching_media_for_review(self):
        """Group matching media files by sequence without offering verified siblings for bulk review."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        taxon_wolf = TaxonFactory(name="Wolf")
        taxon_lynx = TaxonFactory(name="Lynx")
        wolf_sequence = SequenceFactory(uploaded_archive=archive)
        lynx_sequence = SequenceFactory(uploaded_archive=archive)
        wolf_first = MediaFileFactory(parent=archive, sequence=wolf_sequence, original_filename="wolf-a.jpg")
        wolf_second = MediaFileFactory(parent=archive, sequence=wolf_sequence, original_filename="wolf-b.jpg")
        lynx_mediafile = MediaFileFactory(parent=archive, sequence=lynx_sequence, original_filename="lynx.jpg")
        AnimalObservationFactory(mediafile=wolf_first, taxon=taxon_wolf, taxon_verified=False)
        AnimalObservationFactory(mediafile=wolf_second, taxon=taxon_wolf, taxon_verified=True)
        AnimalObservationFactory(mediafile=lynx_mediafile, taxon=taxon_lynx, taxon_verified=False)

        response = self.client.get(
            reverse("caidapp:sequences"),
            {"show_overview_button": "true", "taxon_verified": "false"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "caidapp/taxon_verification.html")
        groups = response.context["verification_groups"]
        self.assertCountEqual([sequence.pk for sequence, _ in groups], [wolf_sequence.pk, lynx_sequence.pk])
        self.assertContains(response, "Verify selected observations")
        self.assertContains(response, "Media files view")
        self.assertNotContains(response, "wolf-b.jpg")
        self.assertEqual(
            set(self.client.session["mediafile_ids_page"]), {wolf_first.id, wolf_second.id, lynx_mediafile.id}
        )

    def test_sequence_verification_empty_state_links_taxon_processing(self):
        """Link back to Taxon classification when the verification queue is empty."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        taxon = TaxonFactory(name="Wolf")
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="verified.jpg")
        AnimalObservationFactory(mediafile=mediafile, taxon=taxon, taxon_verified=True)

        response = self.client.get(
            reverse("caidapp:sequences"),
            {"show_overview_button": "true", "taxon_verified": "false"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No media files match this review queue")
        self.assertContains(response, reverse("caidapp:taxon_processing"))

    def test_verify_taxa_url_uses_taxon_verification_view(self):
        """Route the legacy taxon verification URL through the sequence verification view."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        taxon = TaxonFactory(name="Bear")
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="bear.jpg")
        AnimalObservationFactory(mediafile=mediafile, taxon=taxon, taxon_verified=False)

        response = self.client.get(reverse("caidapp:verify_taxa"))

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "caidapp/taxon_verification.html")
        self.assertContains(response, "Media files view")
        self.assertContains(response, "bear.jpg")

    def test_media_export_requires_explicit_matching_scope(self):
        """An empty or stale selection never silently expands to all matching files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        url = reverse("caidapp:sequences")
        response = self.client.post(url, {"btnDownloadSequences": "selected"})
        self.assertEqual(selection_payload(response)["files"], [])
        response = self.client.post(url, {"btnDownloadSequences": "matching"})
        self.assertEqual(selection_payload(response)["files"], [mediafile.pk])

    def test_sequence_download_starts_from_selected_sequences(self):
        """Prepare downloads from selected sequences without including unrelated media files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        selected_mediafile = MediaFileFactory(
            parent=archive, sequence=selected_sequence, original_filename="selected.jpg"
        )
        other_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence, original_filename="other.jpg")

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnDownloadSequences": "1",
                "selected_sequence_ids": [str(selected_sequence.id)],
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.url.startswith(reverse("caidapp:download_sequences") + "?selection="))
        self.assertEqual(selection_payload(response)["files"], [selected_mediafile.id])
        self.assertNotIn(other_mediafile.id, selection_payload(response)["files"])

    def test_sequence_download_configuration_uses_sequence_urls(self):
        """Use sequence-specific configuration and ZIP download endpoints."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="selected.jpg")
        start = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnDownloadSequences": "selected",
                "selected_mediafile_ids": [mediafile.id],
            },
        )
        response = self.client.get(reverse("caidapp:download_sequences") + "?" + start.url.split("?")[1])

        self.assertContains(response, "Download sequences")
        self.assertContains(response, reverse("caidapp:download_zip_for_sequences"))
        self.assertEqual(
            {column for _, group in response.context["export_column_groups"] for column, _ in group},
            {column for column, _ in views.SEQUENCE_EXPORT_COLUMNS},
        )
        self.assertContains(response, "Restore defaults")

    def test_dissolve_selected_sequences_splits_mediafiles_into_singletons(self):
        """Split selected sequences into singleton sequences and leave unselected sequences untouched."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_sequence = SequenceFactory(uploaded_archive=archive, local_id=10)
        other_sequence = SequenceFactory(uploaded_archive=archive, local_id=20)
        first_mediafile = MediaFileFactory(parent=archive, sequence=selected_sequence, original_filename="first.jpg")
        second_mediafile = MediaFileFactory(parent=archive, sequence=selected_sequence, original_filename="second.jpg")
        untouched_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence, original_filename="other.jpg")

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnDissolveSequences": "1",
                "selected_sequence_ids": [str(selected_sequence.id)],
            },
        )

        self.assertEqual(response.status_code, 302)
        first_mediafile.refresh_from_db()
        second_mediafile.refresh_from_db()
        untouched_mediafile.refresh_from_db()
        self.assertNotEqual(first_mediafile.sequence_id, second_mediafile.sequence_id)
        self.assertNotEqual(first_mediafile.sequence_id, selected_sequence.id)
        self.assertNotEqual(second_mediafile.sequence_id, selected_sequence.id)
        self.assertEqual(untouched_mediafile.sequence_id, other_sequence.id)
        self.assertFalse(models.Sequence.objects.filter(id=selected_sequence.id).exists())
        self.assertEqual(models.MediaFile.objects.filter(sequence_id=first_mediafile.sequence_id).count(), 1)
        self.assertEqual(models.MediaFile.objects.filter(sequence_id=second_mediafile.sequence_id).count(), 1)

    def test_create_sequence_combines_selected_mediafiles_and_removes_empty_sequences(self):
        """Combine selected media files into a new sequence and remove only emptied source sequences."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_sequence = SequenceFactory(uploaded_archive=archive, local_id=10)
        second_sequence = SequenceFactory(uploaded_archive=archive, local_id=20)
        remaining_sequence = SequenceFactory(uploaded_archive=archive, local_id=30)
        first_mediafile = MediaFileFactory(parent=archive, sequence=first_sequence, original_filename="first.jpg")
        second_mediafile = MediaFileFactory(parent=archive, sequence=second_sequence, original_filename="second.jpg")
        remaining_mediafile = MediaFileFactory(
            parent=archive, sequence=remaining_sequence, original_filename="third.jpg"
        )
        sibling_mediafile = MediaFileFactory(
            parent=archive, sequence=remaining_sequence, original_filename="fourth.jpg"
        )

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnCreateSequence": "1",
                "selected_mediafile_ids": [str(first_mediafile.id), str(remaining_mediafile.id)],
            },
        )

        self.assertEqual(response.status_code, 302)
        first_mediafile.refresh_from_db()
        second_mediafile.refresh_from_db()
        remaining_mediafile.refresh_from_db()
        sibling_mediafile.refresh_from_db()

        self.assertEqual(first_mediafile.sequence_id, remaining_mediafile.sequence_id)
        self.assertNotEqual(first_mediafile.sequence_id, first_sequence.id)
        self.assertFalse(models.Sequence.objects.filter(id=first_sequence.id).exists())
        self.assertTrue(models.Sequence.objects.filter(id=remaining_sequence.id).exists())
        self.assertEqual(sibling_mediafile.sequence_id, remaining_sequence.id)
        self.assertEqual(second_mediafile.sequence_id, second_sequence.id)
        self.assertEqual(models.MediaFile.objects.filter(sequence_id=first_mediafile.sequence_id).count(), 2)

    def test_mediafiles_view_create_sequence_uses_form_selection(self):
        """Use submitted media-file selection to combine sequences from the media-file listing."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_sequence = SequenceFactory(uploaded_archive=archive, local_id=10)
        second_sequence = SequenceFactory(uploaded_archive=archive, local_id=20)
        first_mediafile = MediaFileFactory(parent=archive, sequence=first_sequence, original_filename="first.jpg")
        second_mediafile = MediaFileFactory(parent=archive, sequence=second_sequence, original_filename="second.jpg")

        response = self.client.post(
            reverse("caidapp:media_files"),
            {
                "form-TOTAL_FORMS": "2",
                "form-INITIAL_FORMS": "2",
                "form-MIN_NUM_FORMS": "0",
                "form-MAX_NUM_FORMS": "1000",
                "form-0-id": str(first_mediafile.id),
                "form-0-selected": "on",
                "form-1-id": str(second_mediafile.id),
                "form-1-selected": "on",
                "btnCreateSequence": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        first_mediafile.refresh_from_db()
        second_mediafile.refresh_from_db()

        self.assertEqual(first_mediafile.sequence_id, second_mediafile.sequence_id)
        self.assertNotEqual(first_mediafile.sequence_id, first_sequence.id)
        self.assertFalse(models.Sequence.objects.filter(id=first_sequence.id).exists())
        self.assertFalse(models.Sequence.objects.filter(id=second_sequence.id).exists())
        self.assertEqual(models.MediaFile.objects.filter(sequence_id=first_mediafile.sequence_id).count(), 2)

    def test_time_change_is_bound_to_reviewed_files_and_timestamps(self):
        """Another tab's selection and repeat submissions cannot shift the wrong capture times."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first, second = MediaFileFactory.create_batch(2, parent=archive)
        start, untouched = first.captured_at, second.captured_at
        url = reverse("caidapp:sequences")
        data = {"btnChangeDatetime": "1", "selected_mediafile_ids": [first.pk]}
        review = self.client.post(url, data)
        self.assertContains(review, "Update 1 media file")
        session = self.client.session
        session["mediafile_ids"] = [second.pk]
        session.save()
        data.update(time_review=review.context["time_review"], change_by_hours=-2)
        self.client.post(url, data)
        self.client.post(url, data)
        first.refresh_from_db()
        second.refresh_from_db()
        self.assertEqual(first.captured_at, start - datetime.timedelta(hours=2))
        self.assertEqual(second.captured_at, untouched)

    def test_deletion_ignores_files_outside_filtered_sequences(self):
        """An unrelated file cannot enter a filtered deletion through a stale checkbox."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        outside = MediaFileFactory(parent=archive, media_type="video")
        url = reverse("caidapp:sequences") + "?media_type=image"
        response = self.client.post(url, {"btnDeleteMediafiles": "1", "selected_mediafile_ids": [outside.pk]})
        self.assertRedirects(response, url, fetch_redirect_response=False)
        outside.refresh_from_db()

    def test_filtered_delete_requires_review_and_rejects_new_matches(self):
        """Do not expand an already reviewed deletion when another file arrives."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first = MediaFileFactory(parent=archive)
        AnimalObservationFactory.create_batch(2, mediafile=first)
        url = reverse("caidapp:sequences")
        data = {"btnDeleteMediafiles": "1", "select_all_filtered": "on"}
        review = self.client.post(url, data)
        self.assertContains(review, "all editable matches across all pages")
        self.assertContains(review, "2 observations")
        first.refresh_from_db()
        MediaFileFactory(parent=archive)
        response = self.client.post(url, {**data, "delete_review": review.context["delete_review"]})
        self.assertRedirects(response, url, fetch_redirect_response=False)
        self.assertEqual(archive.mediafile_set.count(), 2)

    def test_sequence_bulk_delete_respects_deselection(self):
        """Delete selected sequence members and their observations while keeping unselected members."""
        archive = UploadedArchiveFactory(owner=self.caiduser, output_updated_at=timezone.now())
        sequence = SequenceFactory(uploaded_archive=archive)
        selected = MediaFileFactory(parent=archive, sequence=sequence, media_type="video")
        unselected = MediaFileFactory(parent=archive, sequence=sequence)
        AnimalObservationFactory.create_batch(2, mediafile=selected)
        url = reverse("caidapp:sequences") + "?view=list"

        response = confirm_bulk_delete(
            self,
            url,
            {
                "btnDeleteMediafiles": "1",
                "selected_sequence_ids": [sequence.pk],
                "deselected_mediafile_ids": [unselected.pk],
            },
        )

        self.assertRedirects(response, url, fetch_redirect_response=False)
        self.assertFalse(models.MediaFile.objects.filter(pk=selected.pk).exists())
        self.assertFalse(models.AnimalObservation.objects.filter(mediafile_id=selected.pk).exists())
        unselected.refresh_from_db()
        self.assertEqual(unselected.sequence_id, sequence.pk)
        archive.refresh_from_db()
        self.assertIsNone(archive.output_updated_at)
        self.assertIn(selected.original_filename, archive.import_mapping["source_archive_deleted_paths"])

    def test_bulk_delete_all_filtered_keeps_read_only_and_nonmatching_mediafiles(self):
        """Keep media files outside the filter and files only accessible through a shared album."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        nonmatching = MediaFileFactory(parent=archive, media_type="video")
        other_owner = CaidUserFactory()
        other_archive = UploadedArchiveFactory(owner=other_owner, output_updated_at=timezone.now())
        shared = MediaFileFactory(parent=other_archive)
        album = AlbumFactory(owner=other_owner)
        album.mediafiles.add(shared)
        models.AlbumShareRole.objects.create(album=album, user=self.caiduser)

        for view_name, select_all_field in (("sequences", "select_all_filtered"), ("media_files", "select_all")):
            with self.subTest(view=view_name):
                selected = MediaFileFactory(parent=archive)
                url = reverse(f"caidapp:{view_name}") + "?media_type=image"
                self.assertContains(self.client.get(url), 'name="btnDeleteMediafiles"')

                response = confirm_bulk_delete(self, url, {"btnDeleteMediafiles": "1", select_all_field: "on"})

                self.assertRedirects(response, url, fetch_redirect_response=False)
                self.assertFalse(models.MediaFile.objects.filter(pk=selected.pk).exists())
                self.assertTrue(models.MediaFile.objects.filter(pk=shared.pk).exists())
                self.assertTrue(models.MediaFile.objects.filter(pk=nonmatching.pk).exists())
                other_archive.refresh_from_db()
                self.assertIsNotNone(other_archive.output_updated_at)

    def test_legacy_mediafiles_bulk_delete_requires_a_checked_form(self):
        """Delete only checked media files in the legacy formset."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected, unselected = MediaFileFactory.create_batch(2, parent=archive)
        url = reverse("caidapp:media_files")
        form_data = {
            "btnDeleteMediafiles": "1",
            "form-TOTAL_FORMS": "2",
            "form-INITIAL_FORMS": "2",
            "form-0-id": str(selected.pk),
            "form-1-id": str(unselected.pk),
        }

        self.assertRedirects(self.client.post(url, form_data), url, fetch_redirect_response=False)
        self.assertEqual(models.MediaFile.objects.filter(parent=archive).count(), 2)

        response = confirm_bulk_delete(self, url, {**form_data, "form-0-selected": "on"})

        self.assertRedirects(response, url, fetch_redirect_response=False)
        self.assertFalse(models.MediaFile.objects.filter(pk=selected.pk).exists())
        self.assertTrue(models.MediaFile.objects.filter(pk=unselected.pk).exists())

    def test_mediafiles_bulk_identity_update_updates_all_selected_observations(self):
        """Assign the target identity to each selected media file's single observation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        target_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        first_mediafile = MediaFileFactory(parent=archive, original_filename="first.jpg")
        second_mediafile = MediaFileFactory(parent=archive, original_filename="second.jpg")
        first_observation = AnimalObservationFactory(mediafile=first_mediafile)
        second_observation = AnimalObservationFactory(mediafile=second_mediafile)

        response = self.client.post(
            reverse("caidapp:media_files"),
            {
                "form-TOTAL_FORMS": "2",
                "form-INITIAL_FORMS": "2",
                "form-MIN_NUM_FORMS": "0",
                "form-MAX_NUM_FORMS": "1000",
                "form-0-id": str(first_mediafile.id),
                "form-0-selected": "on",
                "form-1-id": str(second_mediafile.id),
                "form-1-selected": "on",
                "identity": str(target_identity.id),
                "btnBulkProcessing_id_identity": "Apply to selection",
            },
            follow=True,
        )

        self.assertRedirects(response, reverse("caidapp:media_files"))
        first_mediafile.refresh_from_db()
        second_mediafile.refresh_from_db()
        first_observation.refresh_from_db()
        second_observation.refresh_from_db()

        self.assertEqual(first_observation.identity, target_identity)
        self.assertEqual(second_observation.identity, target_identity)

    def test_mediafiles_bulk_identity_update_skips_multiple_observations(self):
        """Skip ambiguous identity edits when a selected media file contains multiple observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        target_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        mediafile = MediaFileFactory(parent=archive, original_filename="multiple.jpg")
        first_observation = AnimalObservationFactory(mediafile=mediafile)
        second_observation = AnimalObservationFactory(mediafile=mediafile)

        response = self.client.post(
            reverse("caidapp:media_files"),
            {
                "form-TOTAL_FORMS": "1",
                "form-INITIAL_FORMS": "1",
                "form-MIN_NUM_FORMS": "0",
                "form-MAX_NUM_FORMS": "1000",
                "form-0-id": str(mediafile.id),
                "form-0-selected": "on",
                "identity": str(target_identity.id),
                "btnBulkProcessing_id_identity": "Apply to selection",
            },
            follow=True,
        )

        self.assertRedirects(response, reverse("caidapp:media_files"))
        first_observation.refresh_from_db()
        second_observation.refresh_from_db()
        self.assertIsNone(first_observation.identity)
        self.assertIsNone(second_observation.identity)
        self.assertContains(response, "Identity was not changed")
        self.assertContains(response, "multiple observations")

    def test_mediafiles_bulk_representative_false_updates_single_observation(self):
        """Allow a bulk update to clear the representative flag on a single observation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="selected.jpg")
        observation = AnimalObservationFactory(mediafile=mediafile, identity_is_representative=True)

        response = self.client.post(
            reverse("caidapp:media_files"),
            {
                "form-TOTAL_FORMS": "1",
                "form-INITIAL_FORMS": "1",
                "form-MIN_NUM_FORMS": "0",
                "form-MAX_NUM_FORMS": "1000",
                "form-0-id": str(mediafile.id),
                "form-0-selected": "on",
                "btnBulkProcessing_id_identity_is_representative": "Apply to selection",
            },
            follow=True,
        )

        self.assertRedirects(response, reverse("caidapp:media_files"))
        mediafile.refresh_from_db()
        observation.refresh_from_db()
        self.assertFalse(observation.identity_is_representative)

    def test_mediafiles_bulk_representative_skips_multiple_observations(self):
        """Preserve representative flags when a media file has multiple observations and report the ambiguity."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="multi.jpg")
        first_observation = AnimalObservationFactory(mediafile=mediafile, identity_is_representative=True)
        second_observation = AnimalObservationFactory(mediafile=mediafile, identity_is_representative=True)

        response = self.client.post(
            reverse("caidapp:media_files"),
            {
                "form-TOTAL_FORMS": "1",
                "form-INITIAL_FORMS": "1",
                "form-MIN_NUM_FORMS": "0",
                "form-MAX_NUM_FORMS": "1000",
                "form-0-id": str(mediafile.id),
                "form-0-selected": "on",
                "btnBulkProcessing_id_identity_is_representative": "Apply to selection",
            },
            follow=True,
        )

        self.assertRedirects(response, reverse("caidapp:media_files"))
        mediafile.refresh_from_db()
        first_observation.refresh_from_db()
        second_observation.refresh_from_db()
        self.assertTrue(first_observation.identity_is_representative)
        self.assertTrue(second_observation.identity_is_representative)
        self.assertContains(response, "Representative identity was not changed")
        self.assertContains(response, "multiple observations")

    def test_mediafiles_bulk_set_full_image_bbox_updates_selected_mediafiles(self):
        """Set full-image bboxes for selected media-file cards without changing unselected rows."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_mediafile = MediaFileFactory(parent=archive, original_filename="selected.jpg")
        second_selected_mediafile = MediaFileFactory(parent=archive, original_filename="selected-no-obs.jpg")
        untouched_mediafile = MediaFileFactory(parent=archive, original_filename="untouched.jpg")
        selected_observation = AnimalObservationFactory(mediafile=selected_mediafile)
        AnimalObservationFactory(mediafile=untouched_mediafile)

        response = self.client.post(
            reverse("caidapp:media_files"),
            {
                "form-TOTAL_FORMS": "3",
                "form-INITIAL_FORMS": "3",
                "form-MIN_NUM_FORMS": "0",
                "form-MAX_NUM_FORMS": "1000",
                "form-0-id": str(selected_mediafile.id),
                "form-0-selected": "on",
                "form-1-id": str(second_selected_mediafile.id),
                "form-1-selected": "on",
                "form-2-id": str(untouched_mediafile.id),
                "btnBulkProcessing_set_full_image_bbox": "1",
            },
            follow=True,
        )

        self.assertRedirects(response, reverse("caidapp:media_files"))
        selected_observation.refresh_from_db()
        self.assertEqual(selected_observation.bbox_x_center, 0.5)
        self.assertEqual(selected_observation.bbox_y_center, 0.5)
        self.assertEqual(selected_observation.bbox_width, 1.0)
        self.assertEqual(selected_observation.bbox_height, 1.0)

        created_observation = second_selected_mediafile.observations.get()
        self.assertEqual(created_observation.bbox_x_center, 0.5)
        self.assertEqual(created_observation.bbox_y_center, 0.5)
        self.assertEqual(created_observation.bbox_width, 1.0)
        self.assertEqual(created_observation.bbox_height, 1.0)

        untouched_observation = untouched_mediafile.observations.get()
        self.assertIsNone(untouched_observation.bbox_x_center)
        self.assertIsNone(untouched_observation.bbox_y_center)
        self.assertIsNone(untouched_observation.bbox_width)
        self.assertIsNone(untouched_observation.bbox_height)

    def test_sequence_csv_export_uses_one_row_per_observation(self):
        """Export one row per real observation and one empty row for a media file without detections."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        taxon_wolf = TaxonFactory(name="Wolf")
        taxon_lynx = TaxonFactory(name="Lynx")
        observed_mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="observed.jpg")
        empty_mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="empty.jpg")
        AnimalObservationFactory(mediafile=observed_mediafile, taxon=taxon_wolf)
        AnimalObservationFactory(mediafile=observed_mediafile, taxon=taxon_lynx)
        start = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnDownloadSequences": "selected",
                "selected_mediafile_ids": [observed_mediafile.id, empty_mediafile.id],
            },
        )
        response = self.client.get(reverse("caidapp:download_csv_for_sequences") + "?" + start.url.split("?")[1])

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(len(df), 3)
        self.assertEqual(list(df["original_path"]), ["observed.jpg", "observed.jpg", "empty.jpg"])
        self.assertEqual(set(df[df["original_path"] == "observed.jpg"]["predicted_category"]), {"Wolf", "Lynx"})
        self.assertTrue(pd.isna(df[df["original_path"] == "empty.jpg"].iloc[0]["observation_id"]))

    def test_mediafile_export_uses_observation_values_and_relative_bbox(self):
        """Export current observation labels and relative bboxes while keeping notes at media-file level."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observed_taxon = TaxonFactory(name="Observed taxon")
        mediafile = MediaFileFactory(
            parent=archive,
            original_filename="two.jpg",
            note="Mother with three juveniles",
        )
        first = AnimalObservationFactory(
            mediafile=mediafile,
            taxon=observed_taxon,
            bbox_x_center=0.5,
            bbox_y_center=0.4,
            bbox_width=0.2,
            bbox_height=0.4,
            identity_is_representative=True,
        )
        second = AnimalObservationFactory(mediafile=mediafile, taxon=None)

        response = self.client.get(reverse("caidapp:download_csv_for_mediafiles"))

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        rows = df[df["mediafile_id"] == mediafile.id].sort_values("observation_id")
        self.assertEqual(list(rows["observation_id"]), [first.id, second.id])
        self.assertEqual(rows.iloc[0]["predicted_category"], "Observed taxon")
        self.assertTrue(pd.isna(rows.iloc[1]["predicted_category"]))
        self.assertEqual(rows.iloc[0]["bbox_cx"], 0.5)
        self.assertEqual(rows.iloc[0]["bbox_cy"], 0.4)
        self.assertEqual(rows.iloc[0]["bbox_w"], 0.2)
        self.assertEqual(rows.iloc[0]["bbox_h"], 0.4)
        self.assertTrue(rows.iloc[0]["identity_is_representative"])
        self.assertEqual(set(rows["mediafile_note"]), {"Mother with three juveniles"})
        self.assertNotIn("note", df.columns)

    def test_mediafile_csv_and_xlsx_exports_have_same_observation_rows(self):
        """Keep observation row IDs and columns consistent between CSV and XLSX media-file exports."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="same.jpg")
        AnimalObservationFactory(mediafile=mediafile)
        AnimalObservationFactory(mediafile=mediafile)

        csv_response = self.client.get(reverse("caidapp:download_csv_for_mediafiles"))
        xlsx_response = self.client.get(reverse("caidapp:download_xlsx_for_mediafiles"))
        csv_df = pd.read_csv(StringIO(csv_response.content.decode()))
        xlsx_df = pd.read_excel(BytesIO(xlsx_response.content))

        self.assertEqual(list(csv_df.columns), list(xlsx_df.columns))
        self.assertEqual(list(csv_df["observation_id"]), list(xlsx_df["observation_id"]))

    def test_observation_import_updates_and_creates(self):
        """Update an existing observation and create another without overwriting the media-file note."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        taxon = TaxonFactory(name="Imported taxon")
        mediafile = MediaFileFactory(parent=archive)
        observation = AnimalObservationFactory(mediafile=mediafile, taxon=None)
        frame = pd.DataFrame(
            [
                {
                    "mediafile_id": mediafile.id,
                    "observation_id": observation.id,
                    "taxon_id": taxon.id,
                    "bbox_cx": 0.5,
                    "bbox_cy": 0.5,
                    "bbox_w": 0.4,
                    "bbox_h": 0.2,
                    "mediafile_note": "Original path description",
                },
                {
                    "mediafile_id": mediafile.id,
                    "observation_id": "",
                    "taxon_id": taxon.id,
                    "mediafile_note": "Original path description",
                },
            ]
        )

        created, updated = views._import_observation_dataframe(frame, self.caiduser)

        self.assertEqual((created, updated), (1, 1))
        observation.refresh_from_db()
        self.assertEqual(observation.taxon, taxon)
        self.assertEqual(observation.bbox_width, 0.4)
        self.assertEqual(mediafile.observations.count(), 2)
        mediafile.refresh_from_db()
        self.assertEqual(mediafile.note, "Original path description")

    def test_observation_import_creates_rows_for_multiple_identities(self):
        """Import separate observation rows for different identities in the same media file."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        second_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        mediafile = MediaFileFactory(parent=archive)
        observation = AnimalObservationFactory(mediafile=mediafile, identity=None)
        frame = pd.DataFrame(
            [
                {
                    "mediafile_id": mediafile.id,
                    "observation_id": observation.id,
                    "identity_id": first_identity.id,
                },
                {
                    "mediafile_id": mediafile.id,
                    "observation_id": "",
                    "identity_id": second_identity.id,
                },
            ]
        )

        created, updated = views._import_observation_dataframe(frame, self.caiduser)

        self.assertEqual((created, updated), (1, 1))
        self.assertEqual(
            set(mediafile.observations.values_list("identity_id", flat=True)),
            {first_identity.id, second_identity.id},
        )

    def test_observation_import_accepts_legacy_note_and_clear_token(self):
        """Accept the legacy note column and its explicit clear token for media-file notes."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, note="Old note")
        observation = AnimalObservationFactory(mediafile=mediafile)

        views._import_observation_dataframe(
            pd.DataFrame(
                [
                    {
                        "mediafile_id": mediafile.id,
                        "observation_id": observation.id,
                        "note": forms.SPREADSHEET_CLEAR_TOKEN,
                    }
                ]
            ),
            self.caiduser,
        )

        mediafile.refresh_from_db()
        self.assertEqual(mediafile.note, "")

    def test_observation_import_rejects_conflicting_notes_for_same_mediafile(self):
        """Reject conflicting notes for one media file without changing its stored data."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, note="Unchanged")
        observation = AnimalObservationFactory(mediafile=mediafile)
        frame = pd.DataFrame(
            [
                {
                    "mediafile_id": mediafile.id,
                    "observation_id": observation.id,
                    "mediafile_note": "First note",
                },
                {
                    "mediafile_id": mediafile.id,
                    "observation_id": "",
                    "mediafile_note": "Conflicting note",
                },
            ]
        )

        with self.assertRaisesRegex(ValueError, "Row 3: conflicting mediafile_note"):
            views._import_observation_dataframe(frame, self.caiduser)

        mediafile.refresh_from_db()
        self.assertEqual(mediafile.note, "Unchanged")
        self.assertEqual(mediafile.observations.count(), 1)

    def test_observation_import_invalid_bbox_rolls_back_all_rows(self):
        """Roll back earlier imported observations when a later row contains an invalid bbox."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon=None)
        second = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon=None)
        taxon = TaxonFactory()
        frame = pd.DataFrame(
            [
                {"mediafile_id": first.mediafile_id, "observation_id": first.id, "taxon_id": taxon.id},
                {
                    "mediafile_id": second.mediafile_id,
                    "observation_id": second.id,
                    "bbox_cx": 0.95,
                    "bbox_cy": 0.5,
                    "bbox_w": 0.2,
                    "bbox_h": 0.2,
                },
            ]
        )

        with self.assertRaisesRegex(ValueError, "Row 3: bbox must fit"):
            views._import_observation_dataframe(frame, self.caiduser)

        first.refresh_from_db()
        self.assertIsNone(first.taxon)

    @patch("caidapp.tasks.import_observations_task.apply_async")
    def test_observation_import_explains_identity_path_and_cancels_entire_file(self, delay_mock):
        """Cancel the entire import and explain when an identity field looks like a file path."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observation = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), identity=None)
        upload = SimpleUploadedFile(
            "observations.csv",
            (
                "mediafile_id,observation_id,unique_name\n"
                f"{observation.mediafile_id},{observation.id},LY20/Zadni_paste/2020-09-20_B514_Julien_P.JPG\n"
            ).encode(),
            content_type="text/csv",
        )

        response = self.client.post(reverse("caidapp:import_observations"), {"spreadsheet_file": upload})
        self.assertEqual(response.status_code, 302)
        observation_import = models.ObservationImport.objects.get()
        delay_mock.assert_called_once_with(args=[observation_import.id], task_id=observation_import.task_id)
        with patch.object(tasks.import_observations_task, "update_state"):
            tasks.import_observations_task.run(observation_import.id)
        response = self.client.get(response.url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Import cancelled — no rows were changed.")
        self.assertContains(response, "matched 0 records; it must identify exactly one record")
        self.assertContains(response, "looks like an original file path")
        observation.refresh_from_db()
        self.assertIsNone(observation.identity)

    @patch("caidapp.tasks.import_observations_task.apply_async")
    def test_observation_import_runs_on_worker_and_persists_result(self, delay_mock):
        """Queue observation import and persist its created count and final success state."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        upload = SimpleUploadedFile(
            "observations.csv",
            f"mediafile_id,taxon_id\n{mediafile.id},{TaxonFactory().pk}\n".encode(),
            content_type="text/csv",
        )

        response = self.client.post(reverse("caidapp:import_observations"), {"spreadsheet_file": upload})

        self.assertEqual(response.status_code, 302)
        observation_import = models.ObservationImport.objects.get()
        delay_mock.assert_called_once_with(args=[observation_import.id], task_id=observation_import.task_id)
        with patch.object(tasks.import_observations_task, "update_state"):
            tasks.import_observations_task.run(observation_import.id)
        observation_import.refresh_from_db()
        self.assertEqual(observation_import.status, models.ObservationImport.STATUS_SUCCEEDED)
        self.assertEqual((observation_import.created_count, observation_import.updated_count), (1, 0))
        self.assertEqual(mediafile.observations.count(), 1)

    def test_observation_import_diagnostics_collects_errors_from_all_rows(self):
        """Collect diagnostics for invalid media-file IDs from multiple spreadsheet rows."""
        errors = views._collect_observation_import_errors(
            pd.DataFrame([{"mediafile_id": "bad-first"}, {"mediafile_id": "bad-second"}]),
            self.caiduser,
        )

        self.assertEqual(len(errors), 2)
        self.assertIn("Row 2: mediafile_id must be a positive integer", errors[0])
        self.assertIn("Row 3: mediafile_id must be a positive integer", errors[1])

    def test_observation_import_option_creates_missing_locality(self):
        """Create a missing locality with the importer's ownership and workgroup defaults."""
        workgroup = self.caiduser.workgroup
        workgroup.preserve_exact_locality_coordinates_by_default = True
        workgroup.save(update_fields=["preserve_exact_locality_coordinates_by_default"])
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, locality=None)
        locality_name = "New import locality"

        created, updated = views._import_observation_dataframe(
            pd.DataFrame([{"mediafile_id": mediafile.id, "locality name": locality_name}]),
            self.caiduser,
            create_missing_localities=True,
        )

        self.assertEqual((created, updated), (0, 0))
        self.assertTrue(mediafile.observations.get().is_no_detection_placeholder)
        mediafile.refresh_from_db()
        self.assertEqual(mediafile.locality.name, locality_name)
        self.assertEqual(mediafile.locality.owner, self.caiduser)
        self.assertTrue(mediafile.locality.preserve_exact_coordinates)

    def test_observation_import_missing_locality_requires_checkbox(self):
        """Reject a missing locality unless automatic locality creation is explicitly enabled."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, locality=None)
        frame = pd.DataFrame([{"mediafile_id": mediafile.id, "locality name": "New import locality"}])

        with self.assertRaisesRegex(ValueError, "locality name 'New import locality' matched 0 records"):
            views._import_observation_dataframe(frame, self.caiduser)

        self.assertFalse(models.Locality.objects.filter(name="New import locality", owner=self.caiduser).exists())

    def test_observation_import_option_creates_missing_identity(self):
        """Create a missing identity with its code in the importer's workgroup when enabled."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)

        created, updated = views._import_observation_dataframe(
            pd.DataFrame([{"mediafile_id": mediafile.id, "unique_name": "New import identity", "code": "NI-01"}]),
            self.caiduser,
            create_missing_identities=True,
        )

        self.assertEqual((created, updated), (1, 0))
        observation = mediafile.observations.get()
        self.assertEqual(observation.identity.name, "New import identity")
        self.assertEqual(observation.identity.code, "NI-01")
        self.assertEqual(observation.identity.owner_workgroup, self.caiduser.workgroup)

    def test_observation_import_identity_path_cannot_create_identity(self):
        """Reject file paths as identity names even when identity creation is enabled."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        identity_name = "LY20/Zadni_paste/2020-09-20_B514_Julien_P.JPG"

        with self.assertRaisesRegex(ValueError, "looks like an original file path"):
            views._import_observation_dataframe(
                pd.DataFrame([{"mediafile_id": mediafile.id, "unique_name": identity_name}]),
                self.caiduser,
                create_missing_identities=True,
            )

        self.assertFalse(
            models.IndividualIdentity.objects.filter(
                name=identity_name, owner_workgroup=self.caiduser.workgroup
            ).exists()
        )

    def test_observation_import_invalid_id_does_not_create(self):
        """Reject an invalid observation ID without creating another observation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        before = mediafile.observations.count()
        frame = pd.DataFrame([{"mediafile_id": mediafile.id, "observation_id": "1.5"}])

        with self.assertRaisesRegex(ValueError, "observation_id must be a positive integer"):
            views._import_observation_dataframe(frame, self.caiduser)

        self.assertEqual(mediafile.observations.count(), before)

    def test_observation_import_rejects_partial_bbox(self):
        """Reject partially specified bbox coordinates during observation import."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observation = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))
        frame = pd.DataFrame(
            [
                {
                    "mediafile_id": observation.mediafile_id,
                    "observation_id": observation.id,
                    "bbox_cx": 0.4,
                    "bbox_cy": 0.5,
                    "bbox_w": 0.2,
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "bbox requires bbox_cx"):
            views._import_observation_dataframe(frame, self.caiduser)

    def test_sequence_select_all_filtered_uses_all_pages(self):
        """Include every filtered page in sequence download selection and exclude nonmatching media files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_ids = []
        for index in range(25):
            sequence = SequenceFactory(uploaded_archive=archive)
            mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename=f"page-{index}.jpg")
            selected_ids.append(mediafile.id)
        excluded_sequence = SequenceFactory(uploaded_archive=archive)
        excluded = MediaFileFactory(parent=archive, sequence=excluded_sequence, media_type="video")

        response = self.client.post(
            f'{reverse("caidapp:sequences")}?media_type=image',
            {"btnDownloadSequences": "1", "select_all_filtered": "on"},
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(set(selection_payload(response)["files"]), set(selected_ids))
        self.assertNotIn(excluded.id, selection_payload(response)["files"])

    def test_sequence_view_accepts_uploadedarchive_filter_alias(self):
        """Accept the alternate uploadedarchive query parameter for sequence filtering."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="first.jpg")
        other_archive = UploadedArchiveFactory(owner=self.caiduser)
        other_sequence = SequenceFactory(uploaded_archive=other_archive)
        MediaFileFactory(parent=other_archive, sequence=other_sequence, original_filename="second.jpg")

        response = self.client.get(
            reverse("caidapp:sequences"),
            {
                "search": "",
                "media_type": "",
                "orientation": "",
                "identity_is_representative": "unknown",
                "taxon": "",
                "uploadedarchive": str(archive.id),
                "captured_at_min": "",
                "captured_at_max": "",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, mediafile.original_filename)
        self.assertNotContains(response, "second.jpg")

    def test_sequence_view_shows_active_uploadedarchive_link(self):
        """Show the active upload filter as a link to the upload detail page."""
        archive = UploadedArchiveFactory(owner=self.caiduser, name="Visible upload")
        sequence = SequenceFactory(uploaded_archive=archive)
        MediaFileFactory(parent=archive, sequence=sequence, original_filename="first.jpg")

        response = self.client.get(reverse("caidapp:sequences"), {"uploadedarchive_id": archive.id})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Filtered by:")
        self.assertContains(response, "Upload: Visible upload")
        self.assertContains(response, reverse("caidapp:uploadedarchive_detail", args=[archive.id]))

    def test_sequence_filter_removal_preserves_layout_and_other_filters(self):
        """Remove one applied criterion or clear the search without losing list settings."""
        url = reverse("caidapp:sequences")
        response = self.client.get(
            url, {"view": "list", "per_page": 12, "search": "lynx", "sequence_files_min": 2, "page": 1}
        )
        self.assertContains(
            response, f'href="{url}?view=list&amp;per_page=12&amp;search=lynx" aria-label="Remove filter'
        )
        self.assertContains(response, f'class="media-clear-filters" href="{url}?view=list&amp;per_page=12"')
        self.assertContains(response, 'class="media-advanced-filters" open')

    def test_sequence_view_rejects_uploadedarchive_outside_user_workgroup(self):
        """Return not found for another workgroup's upload without disclosing its name."""
        other_caiduser = CaidUserFactory()
        other_archive = UploadedArchiveFactory(owner=other_caiduser, name="Private outside upload")
        sequence = SequenceFactory(uploaded_archive=other_archive)
        MediaFileFactory(parent=other_archive, sequence=sequence, original_filename="private.jpg")

        response = self.client.get(reverse("caidapp:sequences"), {"uploadedarchive_id": other_archive.id})

        self.assertEqual(response.status_code, 404)
        self.assertNotContains(response, "Private outside upload", status_code=404)

    def test_sequence_view_shows_active_taxon_link_and_filters_accessible_mediafiles(self):
        """Show the taxon filter link and omit accessible media files belonging only to other taxa."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        wolf = TaxonFactory(name="Wolf")
        lynx = TaxonFactory(name="Lynx")
        wolf_sequence = SequenceFactory(uploaded_archive=archive)
        lynx_sequence = SequenceFactory(uploaded_archive=archive)
        wolf_mediafile = MediaFileFactory(parent=archive, sequence=wolf_sequence, original_filename="wolf.jpg")
        lynx_mediafile = MediaFileFactory(parent=archive, sequence=lynx_sequence, original_filename="lynx.jpg")
        AnimalObservationFactory(mediafile=wolf_mediafile, taxon=wolf)
        AnimalObservationFactory(mediafile=lynx_mediafile, taxon=lynx)

        response = self.client.get(reverse("caidapp:sequences"), {"taxon": wolf.id})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Taxon: Wolf")
        self.assertContains(response, f'{reverse("caidapp:media_files")}?taxon={wolf.id}')
        self.assertContains(response, "wolf.jpg")
        self.assertNotContains(response, "lynx.jpg")

    def test_sequence_view_shows_active_identity_link(self):
        """Show the active identity detail link and exclude other identities' media files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="alpha.jpg")
        other_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence, original_filename="beta.jpg")
        AnimalObservationFactory(mediafile=mediafile, identity=identity)
        AnimalObservationFactory(mediafile=other_mediafile, identity=other_identity)

        response = self.client.get(reverse("caidapp:sequences"), {"individual_identity_id": identity.id})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Identity: Alpha")
        self.assertContains(response, reverse("caidapp:individual_identity_update", args=[identity.id]))
        self.assertContains(response, mediafile.original_filename)
        self.assertNotContains(response, other_mediafile.original_filename)

    def test_sequence_view_shows_active_locality_detail_link(self):
        """Link the active locality filter to locality details and restrict displayed media files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality = LocalityFactory(owner=self.caiduser, name="Forest Camp")
        other_locality = LocalityFactory(owner=self.caiduser, name="River Bank")
        sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive, sequence=sequence, locality=locality, original_filename="forest.jpg"
        )
        other_mediafile = MediaFileFactory(
            parent=archive,
            sequence=other_sequence,
            locality=other_locality,
            original_filename="river.jpg",
        )

        response = self.client.get(reverse("caidapp:sequences"), {"locality_hash": locality.hash})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Locality: Forest Camp")
        self.assertContains(response, reverse("caidapp:update_locality", args=[locality.id]))
        self.assertContains(response, mediafile.original_filename)
        self.assertNotContains(response, other_mediafile.original_filename)

    def test_media_files_view_shows_active_filter_detail_links(self):
        """Render upload, identity, and locality detail links for active media-file filters."""
        archive = UploadedArchiveFactory(owner=self.caiduser, name="Visible upload")
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        locality = LocalityFactory(owner=self.caiduser, name="Forest Camp")
        MediaFileFactory(parent=archive, identity=identity, locality=locality, original_filename="alpha.jpg")

        response = self.client.get(
            reverse("caidapp:media_files"),
            {
                "uploadedarchive_id": archive.id,
                "individual_identity_id": identity.id,
                "locality_hash": locality.hash,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Filtered by:")
        self.assertContains(response, "Upload: Visible upload")
        self.assertContains(response, "Identity: Alpha")
        self.assertContains(response, "Locality: Forest Camp")
        self.assertContains(response, reverse("caidapp:uploadedarchive_detail", args=[archive.id]))
        self.assertContains(response, f'{reverse("caidapp:observations")}?uploadedarchive={archive.id}')
        self.assertContains(response, f'{reverse("caidapp:sequences")}?uploadedarchive_id={archive.id}')
        self.assertContains(response, reverse("caidapp:individual_identity_update", args=[identity.id]))
        self.assertContains(response, reverse("caidapp:update_locality", args=[locality.id]))

    def test_sequence_view_rejects_identity_outside_user_workgroup(self):
        """Hide identities outside the current workgroup when filtering sequences."""
        other_caiduser = CaidUserFactory()
        identity = IndividualIdentityFactory(owner_workgroup=other_caiduser.workgroup, name="Private identity")

        response = self.client.get(reverse("caidapp:sequences"), {"individual_identity_id": identity.id})

        self.assertEqual(response.status_code, 404)
        self.assertNotContains(response, "Private identity", status_code=404)

    def test_sequence_view_filters_by_multiple_identities(self):
        """Combine two selected identities in sequence filtering and display their filter count."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        second_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Gamma")
        first_sequence = SequenceFactory(uploaded_archive=archive)
        second_sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        first_mediafile = MediaFileFactory(
            parent=archive,
            sequence=first_sequence,
            original_filename="alpha.jpg",
        )
        second_mediafile = MediaFileFactory(
            parent=archive,
            sequence=second_sequence,
            original_filename="beta.jpg",
        )
        other_mediafile = MediaFileFactory(
            parent=archive,
            sequence=other_sequence,
            original_filename="gamma.jpg",
        )
        AnimalObservationFactory(mediafile=first_mediafile, identity=first_identity)
        AnimalObservationFactory(mediafile=second_mediafile, identity=second_identity)
        AnimalObservationFactory(mediafile=other_mediafile, identity=other_identity)

        response = self.client.get(
            reverse("caidapp:sequences"),
            {
                "individual_identity_ids": [str(first_identity.id), str(second_identity.id)],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Identities: 2")
        self.assertContains(response, first_mediafile.original_filename)
        self.assertContains(response, second_mediafile.original_filename)
        self.assertNotContains(response, other_mediafile.original_filename)

    def test_sequence_view_rejects_multiple_identity_filter_outside_user_workgroup(self):
        """Reject multi-identity filters containing an identity from another workgroup."""
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Visible identity")
        other_caiduser = CaidUserFactory()
        private_identity = IndividualIdentityFactory(owner_workgroup=other_caiduser.workgroup, name="Private identity")

        response = self.client.get(
            reverse("caidapp:sequences"),
            {
                "individual_identity_ids": [str(identity.id), str(private_identity.id)],
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertNotContains(response, "Private identity", status_code=404)

    def test_sequence_view_shows_active_locality_link(self):
        """Support locality-hash filtering with a link to the locality's media-file listing."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        locality = LocalityFactory(owner=self.caiduser, name="Visible locality")
        other_locality = LocalityFactory(owner=self.caiduser, name="Other locality")
        sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive, sequence=sequence, locality=locality, original_filename="locality.jpg"
        )
        other_mediafile = MediaFileFactory(
            parent=archive, sequence=other_sequence, locality=other_locality, original_filename="other-locality.jpg"
        )

        response = self.client.get(reverse("caidapp:sequences"), {"locality_hash": locality.hash})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Locality: Visible locality")
        self.assertContains(response, reverse("caidapp:media_files_locality", args=[locality.hash]))
        self.assertContains(response, mediafile.original_filename)
        self.assertNotContains(response, other_mediafile.original_filename)

    def test_sequence_view_rejects_locality_outside_user_workgroup(self):
        """Hide private localities from sequence filters and error-page content."""
        other_caiduser = CaidUserFactory()
        locality = LocalityFactory(owner=other_caiduser, name="Private locality")

        response = self.client.get(reverse("caidapp:sequences"), {"locality_hash": locality.hash})

        self.assertEqual(response.status_code, 404)
        self.assertNotContains(response, "Private locality", status_code=404)

    def test_sequence_view_shows_active_album_link(self):
        """Filter sequences by a visible album and link back to that album."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        album = AlbumFactory(owner=self.caiduser, name="Visible album")
        other_album = AlbumFactory(owner=self.caiduser, name="Other album")
        sequence = SequenceFactory(uploaded_archive=archive)
        other_sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="album.jpg")
        other_mediafile = MediaFileFactory(parent=archive, sequence=other_sequence, original_filename="other-album.jpg")
        album.mediafiles.add(mediafile)
        other_album.mediafiles.add(other_mediafile)

        response = self.client.get(reverse("caidapp:sequences"), {"album_hash": album.hash})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Album: Visible album")
        self.assertContains(response, reverse("caidapp:album", args=[album.hash]))
        self.assertContains(response, mediafile.original_filename)
        self.assertNotContains(response, other_mediafile.original_filename)

    def test_sequence_view_rejects_album_outside_user_access(self):
        """Reject sequence filtering by an album the user cannot access."""
        other_caiduser = CaidUserFactory()
        album = AlbumFactory(owner=other_caiduser, name="Private album")

        response = self.client.get(reverse("caidapp:sequences"), {"album_hash": album.hash})

        self.assertEqual(response.status_code, 404)
        self.assertNotContains(response, "Private album", status_code=404)

    def test_taxon_list_links_to_sequences_for_taxon(self):
        """Provide observation and sequence drill-down links from taxon listings."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        wolf = TaxonFactory(name="Wolf")
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        AnimalObservationFactory(mediafile=mediafile, taxon=wolf)

        response = self.client.get(reverse("caidapp:show_taxons"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'{reverse("caidapp:observations")}?taxon={wolf.id}')
        self.assertContains(response, f'{reverse("caidapp:sequences")}?taxon={wolf.id}')

    def test_identity_locality_and_album_lists_link_to_sequences(self):
        """Provide identity, locality, and album sequence links with the appropriate filter parameters."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        locality = LocalityFactory(owner=self.caiduser, name="Visible locality")
        album = AlbumFactory(owner=self.caiduser, name="Visible album")
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, identity=identity, locality=locality)
        album.mediafiles.add(mediafile)

        response = self.client.get(reverse("caidapp:individual_identities"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'{reverse("caidapp:sequences")}?individual_identity_id={identity.id}')

        response = self.client.get(reverse("caidapp:localities"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'{reverse("caidapp:observations")}?locality={locality.id}')
        self.assertContains(response, f'{reverse("caidapp:sequences")}?locality_hash={locality.hash}')

        response = self.client.get(reverse("caidapp:albums"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'{reverse("caidapp:sequences")}?album_hash={album.hash}')

    def test_sequence_filename_metadata_uses_selected_mediafiles(self):
        """Extract filename metadata only for media files selected through the sequence action."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        selected_mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="Brdy/Charles/first.jpg",
        )
        other_mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="Brdy/Other/second.jpg",
        )

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(selected_mediafile.id)],
                "btnExtractFilenameMetadata": "1",
            },
        )

        self.assertTrue(
            response.url.startswith(reverse("caidapp:apply_filename_metadata_to_mediafiles") + "?selection=")
        )

        response = apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?:.*/)?(?P<locality>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
            },
        )

        self.assertEqual(response.status_code, 302)
        selected_mediafile.refresh_from_db()
        other_mediafile.refresh_from_db()
        self.assertEqual(selected_mediafile.locality.name, "Brdy")
        self.assertEqual(selected_mediafile.observations.get().identity.name, "Charles")
        self.assertTrue(other_mediafile.observations.get().is_no_detection_placeholder)

    def test_sequence_filename_metadata_uses_directory_mapping_without_regex(self):
        """Derive locality, taxon, and identity from directory-role mapping without an explicit regex."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="Brdy/Lynx/Charles/first.jpg",
        )

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "btnExtractFilenameMetadata": "1",
            },
        )
        response = apply_preview(
            self.client,
            response.url,
            {
                "directory_mapping": '{"locality": 0, "taxon": 1, "unique_name": 2}',
                "path_regex": "",
            },
        )

        self.assertEqual(response.status_code, 302)
        mediafile.refresh_from_db()
        observation = mediafile.observations.get()
        self.assertEqual(mediafile.locality.name, "Brdy")
        self.assertEqual(observation.taxon.name, "Lynx")
        self.assertEqual(observation.identity.name, "Charles")

    def test_filename_metadata_preview_uses_selected_pattern_without_writing(self):
        """Show the same named captures Apply uses and leave the selected records untouched."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        matching = MediaFileFactory(parent=archive, original_filename="Brdy/Charles/first.jpg", locality=None)
        unmatched = MediaFileFactory(parent=archive, original_filename="no-directories.jpg")
        manually_updated = MediaFileFactory(
            parent=archive, original_filename="Brdy/Aria/second.jpg", updated_by=self.caiduser
        )
        url = self.client.get(reverse("caidapp:apply_filename_metadata_to_uploadedarchive", args=[archive.pk])).url
        mapping = '{"locality": 0, "unique_name": 1}'
        locality_only = self.client.post(url, {"directory_mapping": '{"locality": 0}', "action": "preview"})
        self.assertEqual(locality_only.context["preview"][0]["captures"], [("Locality", "Brdy")])

        response = self.client.post(url, {"directory_mapping": mapping, "action": "preview"})

        first, second, third = response.context["preview"]
        self.assertEqual(first["captures"], [("Locality", "Brdy"), ("Identity name", "Charles")])
        self.assertEqual(second["path"], unmatched.original_filename)
        self.assertEqual(second["status"], "No match")
        self.assertEqual(third["path"], manually_updated.original_filename)
        self.assertIn("Manually updated", third["status"])
        matching.refresh_from_db()
        self.assertIsNone(matching.locality_id)
        self.assertFalse(models.Locality.objects.filter(name="Brdy").exists())
        self.assertFalse(models.IndividualIdentity.objects.filter(name="Charles").exists())

        response = self.client.post(
            url, {"directory_mapping": mapping, "action": "apply", "preview_token": response.context["preview_token"]}
        )
        self.assertRedirects(response, reverse("caidapp:uploadedarchive_mediafiles", args=[archive.pk]))
        matching.refresh_from_db()
        self.assertEqual(matching.locality.name, "Brdy")
        self.assertEqual(matching.observations.get().identity.name, "Charles")
        self.assertContains(self.client.get(url), "Selection unavailable")

    def test_sequence_filename_metadata_chatgpt_prompt_includes_sample_paths(self):
        """Include five sample paths and supported named-group guidance in the regex consultation prompt."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafiles = [
            MediaFileFactory(parent=archive, sequence=sequence, original_filename=f"Locality/Identity/file_{index}.jpg")
            for index in range(6)
        ]

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id) for mediafile in mediafiles],
                "btnExtractFilenameMetadata": "1",
            },
        )
        response = self.client.get(response.url)

        self.assertEqual(response.status_code, 200)
        prompt = response.context["regex_chatgpt_prompt"]
        self.assertIn("Locality/Identity/file_0.jpg", prompt)
        self.assertIn("Locality/Identity/file_4.jpg", prompt)
        self.assertNotIn("Locality/Identity/file_5.jpg", prompt)
        self.assertIn("Use named groups only from: taxon, locality, unique_name", prompt)
        self.assertIn("The legacy group name identity is accepted", prompt)
        self.assertIn("The following is a description of the individual path parts", prompt)
        self.assertContains(response, "Ask ChatGPT")

    def test_filename_metadata_warns_about_mediafiles_with_multiple_observations(self):
        """Warn that observation labels will be skipped for media files with multiple observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        single_observation_mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        multiple_observation_mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        AnimalObservationFactory(mediafile=multiple_observation_mediafile)
        AnimalObservationFactory(mediafile=multiple_observation_mediafile)
        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnExtractFilenameMetadata": "1",
                "selected_mediafile_ids": [
                    single_observation_mediafile.id,
                    multiple_observation_mediafile.id,
                ],
            },
        )

        response = self.client.get(response.url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["multiple_observation_mediafile_count"], 1)
        self.assertContains(response, "1 media file contains multiple observations")
        self.assertContains(response, "those values will be skipped")

    def test_sequence_filename_metadata_skips_manually_updated_mediafiles_by_default(self):
        """Preserve manually edited media files unless filename extraction explicitly allows overwriting them."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="Brdy/Charles/first.jpg",
            updated_by=self.caiduser,
        )

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "btnExtractFilenameMetadata": "1",
            },
        )
        apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?:.*/)?(?P<locality>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
            },
        )

        mediafile.refresh_from_db()
        self.assertIsNone(mediafile.locality)
        self.assertTrue(mediafile.observations.get().is_no_detection_placeholder)

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "btnExtractFilenameMetadata": "1",
            },
        )
        apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?:.*/)?(?P<locality>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
                "apply_to_manually_updated": "on",
            },
        )

        mediafile.refresh_from_db()
        self.assertEqual(mediafile.locality.name, "Brdy")
        self.assertEqual(mediafile.observations.get().identity.name, "Charles")

    def test_sequence_filename_metadata_fills_only_empty_fields_by_default(self):
        """Fill only empty metadata by default and replace existing values only with overwrite enabled."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        old_locality = LocalityFactory(owner=self.caiduser, name="OldLocality")
        old_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="OldIdentity")
        mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            locality=old_locality,
            original_filename="NewLocality/NewIdentity/first.jpg",
        )
        observation = AnimalObservationFactory(mediafile=mediafile, identity=old_identity)

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "btnExtractFilenameMetadata": "1",
            },
        )
        apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?:.*/)?(?P<locality>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
            },
        )

        mediafile.refresh_from_db()
        observation.refresh_from_db()
        self.assertEqual(mediafile.locality, old_locality)
        self.assertEqual(observation.identity, old_identity)

        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "selected_mediafile_ids": [str(mediafile.id)],
                "btnExtractFilenameMetadata": "1",
            },
        )
        apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?:.*/)?(?P<locality>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
                "force_rewrite_filled_data": "on",
            },
        )

        mediafile.refresh_from_db()
        observation.refresh_from_db()
        self.assertEqual(mediafile.locality.name, "NewLocality")
        self.assertEqual(observation.identity.name, "NewIdentity")

    def test_sequence_filename_metadata_requires_explicit_scope(self):
        """Only an explicit all-matching request may expand metadata extraction to the filter."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="Lynx/Charles/first.jpg",
        )

        url = reverse("caidapp:sequences")
        response = self.client.post(url, {"btnExtractFilenameMetadata": "1"})
        self.assertRedirects(response, url, fetch_redirect_response=False)
        self.assertNotIn("filename_metadata_mediafile_ids", self.client.session)
        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "select_all_filtered": "on",
                "btnExtractFilenameMetadata": "1",
            },
        )
        apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r'r"^(?P<taxon>[^/]+)/(?P<identity>[^/]+)/[^/]+$"',
            },
        )

        mediafile.refresh_from_db()
        observation = mediafile.observations.get()
        self.assertEqual(observation.taxon.name, "Lynx")
        self.assertEqual(observation.identity.name, "Charles")

    def test_filename_metadata_skips_observation_metadata_for_multiple_observations(self):
        """Apply file locality while skipping ambiguous taxon and identity updates on sibling observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        mediafile = MediaFileFactory(
            parent=archive,
            sequence=sequence,
            original_filename="Brdy/Lynx/Charles/first.jpg",
        )
        first_observation = AnimalObservationFactory(mediafile=mediafile, taxon=None, identity=None)
        second_observation = AnimalObservationFactory(mediafile=mediafile, taxon=None, identity=None)
        response = self.client.post(
            reverse("caidapp:sequences"),
            {
                "btnExtractFilenameMetadata": "1",
                "selected_mediafile_ids": [mediafile.id],
            },
        )

        response = apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?P<locality>[^/]+)/(?P<taxon>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
            },
        )

        self.assertRedirects(response, reverse("caidapp:sequences"))
        mediafile.refresh_from_db()
        self.assertEqual(mediafile.locality.name, "Brdy")
        first_observation.refresh_from_db()
        second_observation.refresh_from_db()
        self.assertIsNone(first_observation.taxon)
        self.assertIsNone(second_observation.taxon)
        self.assertIsNone(first_observation.identity)
        self.assertIsNone(second_observation.identity)


class AlbumCreationTest(TestCase):
    def test_create_album_redirects_to_saved_album(self):
        """Show an album form and redirect to the hash URL after one successful save."""
        member = CaidUserFactory()
        self.client.force_login(member.user)
        url = reverse("caidapp:new_album")
        self.assertContains(self.client.get(reverse("caidapp:albums")), url)
        self.assertNotContains(self.client.get(url), "Consent for Data Use")
        invalid = self.client.post(url, {"name": "", "description": "Keep this"})
        self.assertContains(invalid, "Keep this")
        self.assertFalse(models.Album.objects.filter(owner=member).exists())
        response = self.client.post(url, {"name": "Field review"})
        album = models.Album.objects.get(owner=member)
        self.assertRedirects(response, reverse("caidapp:album", args=[album.hash]))


class ObservationViewTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for observation-level selection and grouping tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_reference_loss_counts_are_filtered_across_pages(self):
        """Count an identity's reference observations across all pages of the filtered list."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        for i in range(25):
            AnimalObservationFactory(
                mediafile=MediaFileFactory(parent=archive), identity=identity, identity_is_representative=True
            )
        other = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive), identity=other, identity_is_representative=True
        )
        page = self.client.get(reverse("caidapp:observations"), {"identity": identity.pk, "per_page": 24})
        self.assertEqual(page.context["reference_counts"], {identity.pk: 25})
        self.assertContains(page, f'data-reference-identity="{identity.pk}"', count=24)
        self.assertContains(page, "Clear identity")

    def test_observations_view_lists_each_observation_separately(self):
        """Render distinct observation cards grouped by media file with explicit action-scope controls."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive, local_id=22)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="three-animals.jpg")
        first = AnimalObservationFactory(
            mediafile=mediafile, bbox_x_center=0.2, bbox_y_center=0.4, bbox_width=0.2, bbox_height=0.3
        )
        second = AnimalObservationFactory(
            mediafile=mediafile, bbox_x_center=0.7, bbox_y_center=0.5, bbox_width=0.2, bbox_height=0.3
        )

        response = self.client.get(reverse("caidapp:observations"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["group_by"], "sequence")
        self.assertContains(response, f'id="observation-{first.id}"')
        self.assertContains(response, f'id="observation-{second.id}"')
        self.assertContains(response, "observation-bbox")
        self.assertContains(response, "syncObservationMediaPreview")
        self.assertContains(response, f"#observation-{first.id}")
        self.assertContains(response, "observation-group-collapsed")
        self.assertContains(response, "observation-group-collapsed-card")
        self.assertContains(response, "observation-group-hover-highlight")
        self.assertContains(response, "animateObservationGridChange")
        self.assertContains(response, "animateObservationCollapse")
        self.assertContains(response, "js-toggle-observation-group")
        self.assertContains(response, "js-expand-all-observation-groups")
        self.assertContains(response, "groupCheckbox.indeterminate")
        self.assertContains(response, 'id="observation-action-toolbar"')
        self.assertContains(response, "Sort by")
        self.assertContains(response, ">Media file</a>", html=False)
        self.assertContains(response, "Select all matching (2)")
        self.assertContains(response, "Containing media files")
        self.assertContains(response, "All observations in selected media files")
        self.assertContains(response, "Captured: oldest")
        self.assertContains(response, 'id="observation-select-page"')
        self.assertContains(response, "Selected observations only")
        self.assertNotContains(response, "Select all 2 matching filter")
        self.assertContains(response, "Edit metadata…")
        self.assertContains(response, "Edit observations")
        self.assertContains(response, "Sequences")
        self.assertContains(
            response,
            'class="dropdown-item" type="button" data-bs-toggle="collapse" data-bs-target="#observation-bulk-fields"',
        )
        self.assertNotContains(
            response,
            'class="btn btn-sm btn-outline-primary" type="button" data-bs-toggle="collapse" '
            'data-bs-target="#observation-bulk-fields"',
        )
        self.assertContains(response, 'id="observation-actions-toggle"')
        self.assertNotContains(response, '<i class="bi bi-three-dots"></i> Actions')
        self.assertContains(response, "> Export</button>")
        self.assertContains(response, "Includes every observation in each matching media file")
        self.assertContains(response, "View options")
        self.assertNotContains(response, "Export includes every observation belonging to a matching media file")
        self.assertContains(response, 'id="observation-scope-modal"')
        self.assertContains(response, "scopeModalMessage.textContent")
        self.assertContains(response, 'data-action-scope="sequences" data-confirm-always="true"')
        self.assertContains(response, "Split complete containing sequences")
        self.assertContains(response, "Media files outside the current filter may also be affected")
        self.assertContains(response, "directSequenceMediafileCount")
        self.assertContains(response, "additional media files")
        self.assertContains(response, f'data-mediafile-id="{mediafile.id}"')
        self.assertContains(response, f'data-sequence-id="{sequence.id}"')
        self.assertNotContains(response, "Observation selection")
        self.assertNotContains(response, "Observation fields")
        self.assertContains(response, 'title="2 observations grouped by Sequence 22 · 1 media file"')
        self.assertContains(response, 'class="observation-group-controls"', count=1)
        self.assertContains(response, 'class="observation-group-show">Show 2 observations')
        self.assertContains(response, 'class="observation-group-hide">Collapse')
        self.assertContains(response, "caidapp/css/observations.css")

    def test_layout_and_preview_keep_filtered_page(self):
        """Switch display options without changing the observation scope."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        file = MediaFileFactory(parent=archive, original_filename="north.jpg")
        for _ in range(25):
            AnimalObservationFactory(mediafile=file)
        response = self.client.get(reverse("caidapp:observations"), {"search": "north", "page": 2, "per_page": 24})
        for option in ("view=list", "view=large_cards", "preview=bbox"):
            self.assertContains(response, f'href="?search=north&amp;page=2&amp;per_page=24&amp;{option}"')
        self.assertContains(response, "caidapp/js/browse-context.js", count=1)

    def test_clear_filters_keeps_observation_display_settings(self):
        """Clear search and date filtering while retaining the user's display settings."""
        url = reverse("caidapp:observations")
        response = self.client.get(
            url, {"view": "list", "group": "none", "search": "lynx", "captured_at_min": "2025-01-01", "page": 1}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["active_observation_filters"], 1)
        self.assertContains(
            response, f'href="{url}?view=list&amp;group=none&amp;search=lynx" aria-label="Remove filter Captured"'
        )
        self.assertContains(response, f'<a class="observation-clear-filters" href="{url}?view=list&amp;group=none">')
        self.assertContains(response, "No observations matched the current filter.")

    def test_single_observation_group_has_no_group_card_controls(self):
        """Omit group-card controls for a group containing only one observation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive, local_id=23)
        observation = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive, sequence=sequence))

        response = self.client.get(reverse("caidapp:observations"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'id="observation-{observation.id}"')
        self.assertNotContains(response, 'class="observation-group-controls"')
        rows = self.client.get(reverse("caidapp:observations"), {"view": "list"})
        self.assertContains(rows, f'id="observation-list-{observation.id}"')
        self.assertNotContains(rows, 'class="observation-list-group-shell"')

    def test_observations_large_cards_mode_uses_two_column_card_layout(self):
        """Use the two-column large-card layout and indicate its active view mode."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observation = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))

        response = self.client.get(reverse("caidapp:observations"), {"view": "large_cards"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["view_mode"], "large_cards")
        self.assertContains(response, f'id="observation-{observation.id}"')
        self.assertContains(response, 'class="observation-groups observation-groups-large"')
        self.assertContains(response, 'title="Large cards view" aria-label="Large cards view" aria-current="page"')
        self.assertContains(response, '<i class="bi bi-grid-3x3-gap" aria-hidden="true"></i>')
        self.assertContains(response, '<i class="bi bi-grid" aria-hidden="true"></i>')
        self.assertContains(response, '<i class="bi bi-list-ul" aria-hidden="true"></i>')

    def test_observations_bbox_preview_mode_is_validated(self):
        """Enable bbox zoom for valid preview mode and fall back to full preview for invalid input."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observation = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            bbox_x_center=0.4,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.3,
        )

        bbox_response = self.client.get(reverse("caidapp:observations"), {"preview": "bbox"})
        invalid_response = self.client.get(reverse("caidapp:observations"), {"preview": "unknown"})

        self.assertEqual(bbox_response.status_code, 200)
        self.assertEqual(bbox_response.context["preview_mode"], "bbox")
        self.assertContains(bbox_response, "Bounding box zoom")
        self.assertContains(bbox_response, "observation-preview-crop")
        self.assertContains(bbox_response, f'data-bbox-x="{observation.bbox_x_center}"')
        self.assertContains(bbox_response, "Keep four percentage points of the original media")
        self.assertContains(bbox_response, "new ResizeObserver")
        self.assertEqual(invalid_response.status_code, 200)
        self.assertEqual(invalid_response.context["preview_mode"], "full")
        self.assertNotContains(invalid_response, '<span class="observation-preview-crop-badge"')

    def test_observations_bbox_preview_falls_back_for_incomplete_bbox(self):
        """Provide full-preview fallback handling when bbox zoom lacks complete coordinates."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            bbox_x_center=0.4,
            bbox_y_center=None,
            bbox_width=None,
            bbox_height=None,
        )

        response = self.client.get(reverse("caidapp:observations"), {"preview": "bbox"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response, 'class="observation-preview js-observation-media-preview observation-preview-crop"'
        )
        self.assertContains(response, 'if (frame.classList.contains("observation-preview-crop") && !bbox)')

    def test_observation_card_shows_linked_fields_and_copyable_details_modal(self):
        """Render linked observation metadata and a details modal with copyable values."""
        locality = LocalityFactory(owner=self.caiduser, name="Forest locality")
        archive = UploadedArchiveFactory(owner=self.caiduser, name="Camera upload")
        mediafile = MediaFileFactory(
            parent=archive,
            locality=locality,
            captured_at=timezone.make_aware(datetime.datetime(2025, 4, 3, 14, 25)),
            original_filename="forest/lynx.jpg",
        )
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Lynx A")
        taxon = TaxonFactory(name="Lynx lynx")
        observation = AnimalObservationFactory(mediafile=mediafile, taxon=taxon, identity=identity)

        response = self.client.get(reverse("caidapp:observations"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, f"Observation #{observation.id}")
        self.assertContains(response, 'class="observation-taxon"')
        self.assertContains(response, 'class="observation-identity"')
        self.assertContains(response, 'class="observation-context"')
        self.assertContains(response, 'class="observation-card-actions"')
        self.assertContains(response, 'class="dropdown-item js-comparison-add"')
        self.assertContains(response, "Lynx lynx")
        self.assertContains(response, "Lynx A")
        self.assertContains(response, "Forest locality")
        self.assertContains(response, f'href="{reverse("caidapp:observations")}?taxon={taxon.id}"')
        self.assertContains(response, f'href="{reverse("caidapp:observations")}?identity={identity.id}"')
        self.assertContains(response, f'href="{reverse("caidapp:observations")}?locality={locality.id}"')
        self.assertContains(response, "2025-04-03 14:25")
        self.assertContains(response, 'id="observation-info-modal"')
        self.assertContains(response, f'id="observation-info-template-{observation.id}"')
        self.assertContains(response, 'class="dropdown-item js-observation-info"')
        self.assertContains(response, "Values can be selected and copied.")
        self.assertContains(response, "observationInfoModalBody.replaceChildren")

    def test_sequence_link_opens_only_that_sequences_observations(self):
        """Scope a sequence link to that sequence's observations rather than unrelated observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_sequence = SequenceFactory(uploaded_archive=archive, local_id=24)
        other_sequence = SequenceFactory(uploaded_archive=archive, local_id=25)
        selected = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive, sequence=selected_sequence))
        other = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive, sequence=other_sequence))

        unfiltered_response = self.client.get(reverse("caidapp:observations"))
        sequence_url = f'{reverse("caidapp:observations")}?sequence={selected_sequence.id}'
        self.assertContains(unfiltered_response, f'href="{sequence_url}"')

        filtered_response = self.client.get(sequence_url)

        self.assertEqual(filtered_response.status_code, 200)
        self.assertContains(filtered_response, f'id="observation-{selected.id}"')
        self.assertNotContains(filtered_response, f'id="observation-{other.id}"')
        self.assertEqual(filtered_response.context["number_of_observations"], 1)

    def test_observations_sort_sequences_by_newest_captured_date(self):
        """Order grouped sequences by their newest capture dates when descending capture sort is selected."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        older_sequence = SequenceFactory(uploaded_archive=archive, local_id=40)
        newer_sequence = SequenceFactory(uploaded_archive=archive, local_id=41)
        older = AnimalObservationFactory(
            mediafile=MediaFileFactory(
                parent=archive,
                sequence=older_sequence,
                captured_at=timezone.now() - datetime.timedelta(days=2),
            )
        )
        newer = AnimalObservationFactory(
            mediafile=MediaFileFactory(
                parent=archive,
                sequence=newer_sequence,
                captured_at=timezone.now() - datetime.timedelta(days=1),
            )
        )

        response = self.client.get(reverse("caidapp:observations"), {"group": "sequence", "sort": "captured_desc"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["group_by"], "sequence")
        self.assertEqual(response.context["sort_by"], "captured_desc")
        self.assertEqual(response.context["observation_groups"][0]["observations"][0].id, newer.id)
        self.assertEqual(response.context["observation_groups"][1]["observations"][0].id, older.id)

    def test_taxon_sort_keeps_sequence_grouping(self):
        """Sort sequences by their first taxon instead of dropping the grouping."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mixed_sequence = SequenceFactory(uploaded_archive=archive)
        zebra_sequence = SequenceFactory(uploaded_archive=archive)
        taxon_z = TaxonFactory(name="Zebra taxon")
        taxon_a = TaxonFactory(name="Aardvark taxon")
        zebra_only = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive, sequence=zebra_sequence), taxon=taxon_z
        )
        mixed_z = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive, sequence=mixed_sequence), taxon=taxon_z
        )
        mixed_a = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive, sequence=mixed_sequence), taxon=taxon_a
        )

        response = self.client.get(reverse("caidapp:observations"), {"group": "sequence", "sort": "taxon"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["group_by"], "sequence")
        self.assertEqual(
            [[obs.id for obs in group["observations"]] for group in response.context["observation_groups"]],
            [[mixed_a.id, mixed_z.id], [zebra_only.id]],
        )
        self.assertNotContains(response, "Grouping was disabled")

    def test_grouped_context_sort_modes_render(self):
        """Render each supported grouped-context sort mode without losing the requested sort choice."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        AnimalObservationFactory(
            mediafile=MediaFileFactory(
                parent=archive,
                sequence=sequence,
                locality=LocalityFactory(owner=self.caiduser),
                original_filename="sorted.jpg",
                captured_at=timezone.now(),
            )
        )

        for sort_by in ("captured_asc", "captured_desc", "locality", "filename", "observation_id"):
            with self.subTest(sort_by=sort_by):
                response = self.client.get(reverse("caidapp:observations"), {"sort": sort_by})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context["sort_by"], sort_by)

    def test_observations_list_mode_renders_one_collapsible_row_per_group(self):
        """Render one collapsible list shell per group while retaining individual observation rows and selection."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive, local_id=31)
        mediafile = MediaFileFactory(parent=archive, sequence=sequence, original_filename="two.jpg")
        first = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.3)
        second = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.7)

        response = self.client.get(reverse("caidapp:observations"), {"view": "list"})

        self.assertEqual(response.status_code, 200)
        group = response.context["observation_groups"][0]
        self.assertContains(response, f"#{first.id}")
        self.assertContains(response, f"#{second.id}")
        self.assertContains(response, "2 observations")
        self.assertContains(response, f'data-observation-id="{first.id}"')
        self.assertContains(response, f'data-observation-id="{second.id}"')
        self.assertContains(response, "js-observation-group-checkbox")
        self.assertContains(response, "js-toggle-observation-list-group")
        self.assertContains(response, 'class="observation-list-group-shell"', count=1)
        self.assertContains(response, 'class="observation-list-group-block"', count=1)
        self.assertContains(response, f'aria-controls="observation-list-group-details-{group["id"]}"')
        self.assertContains(
            response,
            f'id="observation-list-group-details-{group["id"]}" class="observation-list-group-details" '
            f'data-group-id="{group["id"]}" hidden',
        )
        self.assertContains(
            response, f'id="observation-list-{first.id}" class="observation-list-member" data-group-id=', count=1
        )
        self.assertContains(
            response, f'id="observation-list-{second.id}" class="observation-list-member" data-group-id=', count=1
        )
        self.assertContains(response, "<thead>", count=1)
        self.assertContains(response, "<table ", count=1)
        self.assertContains(response, "setObservationListGroupExpanded")
        self.assertContains(response, "details.hidden = !expanded")
        self.assertContains(response, 'class="metadata-disclosure js-observation-group-summary">')
        self.assertContains(response, "js-expand-all-observation-groups")
        self.assertContains(response, "js-collapse-all-observation-groups")
        self.assertContains(response, "Merge containing media files into new sequence")

    def test_observations_ungrouped_list_keeps_one_plain_row_per_observation(self):
        """Keep plain observation rows without group shells when list grouping is disabled."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="two.jpg")
        first = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.3)
        second = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.7)

        response = self.client.get(reverse("caidapp:observations"), {"view": "list", "group": "none"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "<th>Observation</th>", html=True)
        self.assertContains(response, "<th>Media file</th>", html=True)
        self.assertContains(response, f'id="observation-list-{first.id}" class="observation-list-member"', count=1)
        self.assertContains(response, f'id="observation-list-{second.id}" class="observation-list-member"', count=1)
        self.assertNotContains(response, 'class="observation-list-group-shell"')
        self.assertNotContains(response, 'aria-controls="observation-list-group-details-')

    def test_observation_bulk_bbox_updates_selected_observation_only(self):
        """Change the selected observation's bbox without changing its sibling or another media file."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_mediafile = MediaFileFactory(parent=archive)
        selected_first = AnimalObservationFactory(mediafile=selected_mediafile, bbox_x_center=0.2)
        selected_second = AnimalObservationFactory(mediafile=selected_mediafile, bbox_x_center=0.8)
        untouched = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), bbox_x_center=0.4)

        response = self.client.post(
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(selected_first.id)],
                "btnBulkProcessing_set_full_image_bbox": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        selected_first.refresh_from_db()
        selected_second.refresh_from_db()
        untouched.refresh_from_db()
        self.assertEqual(selected_first.bbox_width, 1.0)
        self.assertNotEqual(selected_second.bbox_width, 1.0)
        self.assertNotEqual(untouched.bbox_width, 1.0)

    def test_observation_bulk_taxon_updates_selected_observation_only(self):
        """Change only the selected taxon and reset its verification state without touching siblings."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        selected = AnimalObservationFactory(mediafile=mediafile, taxon_verified=True, taxon_verified_at=timezone.now())
        sibling = AnimalObservationFactory(mediafile=mediafile)
        sibling_taxon_id = sibling.taxon_id
        taxon = TaxonFactory()

        response = self.client.post(
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(selected.id)],
                "taxon": str(taxon.id),
                "btnBulkProcessing_id_taxon": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        selected.refresh_from_db()
        sibling.refresh_from_db()
        self.assertEqual(selected.taxon_id, taxon.id)
        self.assertFalse(selected.taxon_verified)
        self.assertIsNone(selected.taxon_verified_at)
        self.assertEqual(sibling.taxon_id, sibling_taxon_id)

    def test_observation_bulk_identity_updates_selected_observation_only(self):
        """Change only the selected identity and reset its representative flag without touching siblings."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        old_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        selected = AnimalObservationFactory(
            mediafile=mediafile,
            identity=old_identity,
            identity_is_representative=True,
        )
        sibling = AnimalObservationFactory(mediafile=mediafile)
        sibling_identity_id = sibling.identity_id
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)

        response = self.client.post(
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(selected.id)],
                "identity": str(identity.id),
                "btnBulkProcessing_id_identity": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        selected.refresh_from_db()
        sibling.refresh_from_db()
        self.assertEqual(selected.identity_id, identity.id)
        self.assertFalse(selected.identity_is_representative)
        self.assertEqual(sibling.identity_id, sibling_identity_id)

    def test_observation_representative_requires_identity(self):
        """Reject marking an observation representative when it has no identity."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observation = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            identity=None,
            identity_is_representative=False,
        )

        response = self.client.post(
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(observation.id)],
                "identity_is_representative": "on",
                "btnBulkProcessing_id_identity_is_representative": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        observation.refresh_from_db()
        self.assertFalse(observation.identity_is_representative)

    def test_observation_bulk_action_without_explicit_selection_is_noop(self):
        """Leave bbox data unchanged when a bulk post has no explicit selection."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observation = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            bbox_x_center=0.4,
            bbox_y_center=0.4,
            bbox_width=0.2,
            bbox_height=0.2,
        )

        response = self.client.post(
            reverse("caidapp:observations"),
            {"btnBulkProcessing_remove_bbox": "1"},
        )

        self.assertEqual(response.status_code, 302)
        observation.refresh_from_db()
        self.assertEqual(observation.bbox_x_center, 0.4)

    def test_observation_review_excludes_placeholders_and_rejects_substitution(self):
        """Review real objects only and bind the final action to their exact IDs."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        empty = MediaFileFactory(parent=archive).observations.get()
        first, second = AnimalObservationFactory.create_batch(2, mediafile=MediaFileFactory(parent=archive))
        url = reverse("caidapp:observations")
        data = {"btnDeleteObservations": "1", "selected_observation_ids": [first.pk, empty.pk]}
        review = self.client.post(url, data)
        self.assertContains(review, "Delete 1 observation?")
        self.assertContains(review, "1 no-detection placeholder excluded")
        data.update(delete_review=review.context["delete_review"], selected_observation_ids=[second.pk, empty.pk])
        self.client.post(url, data)
        for observation in (first, second, empty):
            observation.refresh_from_db()

    def test_delete_selected_observations_deletes_only_exact_selection(self):
        """Delete exactly the selected observation and preserve its sibling."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        selected = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.3)
        sibling = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.7)

        response = confirm_bulk_delete(
            self,
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(selected.id)],
                "btnDeleteObservations": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertFalse(models.AnimalObservation.objects.filter(id=selected.id).exists())
        self.assertTrue(models.AnimalObservation.objects.filter(id=sibling.id).exists())

    def test_delete_last_observation_keeps_no_detection_placeholder(self):
        """Replace the last deleted observation with a no-detection placeholder."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        selected = AnimalObservationFactory(mediafile=mediafile, bbox_x_center=0.3)

        response = confirm_bulk_delete(
            self,
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(selected.id)],
                "btnDeleteObservations": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertFalse(models.AnimalObservation.objects.filter(id=selected.id).exists())
        remaining = models.AnimalObservation.objects.get(mediafile=mediafile)
        self.assertTrue(remaining.is_no_detection_placeholder)

    def test_observation_select_all_mutates_only_workgroup_images(self):
        """Restrict select-all edits to owned media even when shared media are visible."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        editable_observation = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.2,
        )
        owner = CaidUserFactory()
        shared_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=owner))
        shared_observation = AnimalObservationFactory(
            mediafile=shared_mediafile,
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.2,
        )
        album = AlbumFactory(owner=owner)
        album.mediafiles.add(shared_mediafile)
        models.AlbumShareRole.objects.create(album=album, user=self.caiduser)

        response = self.client.post(
            reverse("caidapp:observations"),
            {"select_all_filtered": "on", "btnBulkProcessing_remove_bbox": "1"},
        )

        self.assertEqual(response.status_code, 302)
        editable_observation.refresh_from_db()
        shared_observation.refresh_from_db()
        self.assertIsNone(editable_observation.bbox_x_center)
        self.assertEqual(shared_observation.bbox_x_center, 0.5)

    def test_observation_select_all_respects_observation_filter(self):
        """Apply select-all edits only to observations matching the active filter."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        matching = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            identity=selected_identity,
            bbox_x_center=0.3,
        )
        outside = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            identity=None,
            bbox_x_center=0.7,
        )

        response = self.client.post(
            reverse("caidapp:observations") + f"?identity={selected_identity.id}",
            {"select_all_filtered": "on", "btnBulkProcessing_remove_bbox": "1"},
        )

        self.assertEqual(response.status_code, 302)
        matching.refresh_from_db()
        outside.refresh_from_db()
        self.assertIsNone(matching.bbox_x_center)
        self.assertEqual(outside.bbox_x_center, 0.7)

    def test_observation_bulk_action_rejects_editable_id_outside_current_filter(self):
        """Ignore a posted editable observation ID when it lies outside the current filter."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Selected")
        matching_observation = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            identity=selected_identity,
            bbox_x_center=0.3,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.2,
        )
        outside_observation = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            bbox_x_center=0.7,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.2,
        )

        response = self.client.post(
            reverse("caidapp:observations") + f"?identity={selected_identity.id}",
            {
                "selected_observation_ids": [str(outside_observation.id)],
                "btnBulkProcessing_remove_bbox": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        matching_observation.refresh_from_db()
        outside_observation.refresh_from_db()
        self.assertEqual(matching_observation.bbox_x_center, 0.3)
        self.assertEqual(outside_observation.bbox_x_center, 0.7)

    def test_observation_sequence_action_merges_selected_images(self):
        """Merge the containing media files of selected observations into one sequence."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first_mediafile = MediaFileFactory(parent=archive, sequence=SequenceFactory(uploaded_archive=archive))
        second_mediafile = MediaFileFactory(parent=archive, sequence=SequenceFactory(uploaded_archive=archive))
        first_observation = AnimalObservationFactory(mediafile=first_mediafile)
        first_sibling = AnimalObservationFactory(mediafile=first_mediafile)
        second_observation = AnimalObservationFactory(mediafile=second_mediafile)

        response = self.client.post(
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [
                    str(first_observation.id),
                    str(first_sibling.id),
                    str(second_observation.id),
                ],
                "btnCreateSequence": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        first_mediafile.refresh_from_db()
        second_mediafile.refresh_from_db()
        self.assertEqual(first_mediafile.sequence_id, second_mediafile.sequence_id)

    def test_observation_sequence_action_splits_complete_containing_sequences(self):
        """Split complete containing sequences while leaving unrelated sequences unchanged."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        sequence = SequenceFactory(uploaded_archive=archive)
        unrelated_sequence = SequenceFactory(uploaded_archive=archive)
        first_mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        second_mediafile = MediaFileFactory(parent=archive, sequence=sequence)
        unrelated_mediafile = MediaFileFactory(parent=archive, sequence=unrelated_sequence)
        selected_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        first_observation = AnimalObservationFactory(mediafile=first_mediafile, identity=selected_identity)
        AnimalObservationFactory(mediafile=second_mediafile, identity=other_identity)
        AnimalObservationFactory(mediafile=unrelated_mediafile)

        response = self.client.post(
            reverse("caidapp:observations") + f"?identity={selected_identity.id}",
            {
                "selected_observation_ids": [str(first_observation.id)],
                "btnDissolveSequences": "1",
            },
        )

        self.assertEqual(response.status_code, 302)
        first_mediafile.refresh_from_db()
        second_mediafile.refresh_from_db()
        unrelated_mediafile.refresh_from_db()
        self.assertNotEqual(first_mediafile.sequence_id, second_mediafile.sequence_id)
        self.assertEqual(unrelated_mediafile.sequence_id, unrelated_sequence.id)

    def test_observation_selection_download_stores_only_selected_editable_images(self):
        """Store only selected editable containing media files for observation image downloads."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_mediafile = MediaFileFactory(parent=archive)
        other_mediafile = MediaFileFactory(parent=archive)
        selected_observation = AnimalObservationFactory(mediafile=selected_mediafile)
        selected_sibling = AnimalObservationFactory(mediafile=selected_mediafile)
        AnimalObservationFactory(mediafile=other_mediafile)

        response = self.client.post(
            reverse("caidapp:observations"),
            {
                "selected_observation_ids": [str(selected_observation.id), str(selected_sibling.id)],
                "btnDownloadObservations": "1",
            },
        )

        self.assertTrue(response.url.startswith(reverse("caidapp:download_observations") + "?selection="))
        self.assertEqual(selection_payload(response)["files"], [selected_mediafile.id])

    def test_identity_filter_does_not_include_sibling_observation_from_same_image(self):
        """Exclude sibling observations with another identity from an identity-filtered observation view."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="two-animals.jpg")
        selected_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Selected")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Other")
        selected = AnimalObservationFactory(mediafile=mediafile, identity=selected_identity)
        sibling = AnimalObservationFactory(mediafile=mediafile, identity=other_identity)

        response = self.client.get(reverse("caidapp:observations"), {"identity": selected_identity.id})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'id="observation-{selected.id}"')
        self.assertNotContains(response, f'id="observation-{sibling.id}"')

    def test_quick_export_limits_siblings_to_explicit_mediafile_scope(self):
        """Include siblings only when exporting complete media files."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, original_filename="two-animals.jpg")
        selected_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Selected")
        other_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Other")
        selected = AnimalObservationFactory(mediafile=mediafile, identity=selected_identity)
        sibling = AnimalObservationFactory(mediafile=mediafile, identity=other_identity)

        for fmt in ("csv", "xlsx"):
            url = reverse(f"caidapp:download_{fmt}_for_observations")
            response = self.client.get(url, {"identity": selected_identity.id})
            rows = pd.read_csv(BytesIO(response.content)) if fmt == "csv" else pd.read_excel(BytesIO(response.content))
            self.assertEqual(list(rows["observation_id"]), [selected.id])

        response = self.client.get(
            reverse("caidapp:download_csv_for_observations"),
            {"identity": selected_identity.id, "export_scope": "mediafiles"},
        )

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(set(df["observation_id"]), {selected.id, sibling.id})
        self.assertEqual(set(df["original_path"]), {"two-animals.jpg"})
        self.assertContains(
            self.client.get(reverse("caidapp:observations")),
            reverse("caidapp:import_observations"),
        )

    def test_identity_grouping_keeps_siblings_separate_and_groups_across_mediafiles(self):
        """Group by identity across files and retain individual observation selection in every layout."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Lynx A")
        first = AnimalObservationFactory(mediafile=mediafile, identity=identity)
        second = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), identity=identity)
        unassigned = AnimalObservationFactory(mediafile=mediafile, identity=None)
        for view in ("cards", "large_cards", "list"):
            with self.subTest(view=view):
                response = self.client.get(
                    reverse("caidapp:observations"), {"group": "identity", "sort": "identity", "view": view}
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context["group_by"], "identity")
                groups = response.context["observation_groups"]
                self.assertEqual([group["label"] for group in groups], ["Lynx A", "No identity"])
                self.assertEqual({obs.id for obs in groups[0]["observations"]}, {first.id, second.id})
                self.assertEqual([obs.id for obs in groups[1]["observations"]], [unassigned.id])
                for observation in (first, second, unassigned):
                    self.assertContains(response, f'data-observation-id="{observation.id}"')
                self.assertNotContains(response, "Groups may continue on another page")

    def test_data_export_limits_metadata_and_zip_to_selected_observations(self):
        """Export exact selected rows and deduplicate containing files, rejecting inaccessible IDs."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        selected = AnimalObservationFactory(mediafile=mediafile)
        selected_sibling = AnimalObservationFactory(mediafile=mediafile)
        AnimalObservationFactory(mediafile=mediafile)
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))
        inaccessible = AnimalObservationFactory()
        response = self.client.post(
            reverse("caidapp:prepare_observation_download"),
            {"selected_observation_ids": [selected.id, selected_sibling.id, inaccessible.id]},
        )
        self.assertTrue(response.url.startswith(reverse("caidapp:download_observations") + "?selection="))
        self.assertEqual(selection_payload(response)["files"], [mediafile.id])
        query = response.url.split("?")[1]
        for endpoint in ("download_csv_for_observations_selection", "download_xlsx_for_observations_selection"):
            response = self.client.get(reverse(f"caidapp:{endpoint}") + "?" + query)
            if "xlsx" in endpoint:
                df = pd.read_excel(BytesIO(response.content))
            else:
                df = pd.read_csv(StringIO(response.content.decode()))
            self.assertEqual(set(df["observation_id"]), {selected.id, selected_sibling.id})
        from caidapp.export_runs import start_export

        with (
            patch.object(views, "_build_export_mediafiles_data", return_value=[{"output_name": "selected.jpg"}]),
            patch("caidapp.export_runs.start_export", wraps=start_export) as create_zip,
        ):
            response = self.client.get(reverse("caidapp:download_zip_for_observations") + "?" + query)
            self.assertEqual(response.status_code, 200)
            records = create_zip.call_args.args[2][3]
            self.assertEqual({row["observation_id"] for row in records}, {selected.id, selected_sibling.id})
            self.assertEqual({row["mediafile_id"] for row in records}, {mediafile.id})

    def test_export_scope_distinguishes_selected_rows_files_and_filter(self):
        """One checked observation, its complete file and the filter have different row counts."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        first = MediaFileFactory(parent=archive)
        selected = AnimalObservationFactory(mediafile=first)
        AnimalObservationFactory(mediafile=first)
        MediaFileFactory(parent=archive)
        posted = {"selected_observation_ids": [selected.pk]}
        prepare = reverse("caidapp:prepare_observation_download")
        self.assertEqual(self.client.post(prepare, {"export_scope": "selected"}).status_code, 400)
        for url, action, files, rows in (
            (prepare, {"export_scope": "selected"}, 1, 1),
            (reverse("caidapp:observations"), {"btnDownloadObservations": "1"}, 1, 2),
            (prepare, {"export_scope": "matching"}, 2, 3),
        ):
            with self.subTest(action=action):
                response = self.client.post(url, {**posted, **action}, follow=True)
                self.assertEqual(response.context["mediafile_count"], files)
                self.assertEqual(response.context["metadata_row_count"], rows)

    def test_data_export_all_filtered_respects_identity_and_resets_selection(self):
        """Apply select-all to the full filtered scope and clear a previous selection on an unselected export."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        mediafile = MediaFileFactory(parent=archive)
        selected = AnimalObservationFactory(mediafile=mediafile, identity=identity)
        sibling = AnimalObservationFactory(mediafile=mediafile)
        second = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), identity=identity)
        url = f'{reverse("caidapp:prepare_observation_download")}?identity={identity.id}'
        start = self.client.post(url, {"select_all_filtered": "on", "selected_observation_ids": [selected.id]})
        response = self.client.get(
            reverse("caidapp:download_csv_for_observations_selection") + "?" + start.url.split("?")[1]
        )
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(set(df["observation_id"]), {selected.id, second.id})
        start = self.client.post(url)
        self.assertNotIn("observation_download_observation_ids", self.client.session)
        response = self.client.get(
            reverse("caidapp:download_csv_for_observations_selection") + "?" + start.url.split("?")[1]
        )
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(set(df["observation_id"]), {selected.id, sibling.id, second.id})

    def test_observation_image_export_uses_current_filter_and_download_configuration(self):
        """Use the active observation filter to prepare media-file download configuration."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_mediafile = MediaFileFactory(parent=archive, original_filename="selected.jpg")
        other_mediafile = MediaFileFactory(parent=archive, original_filename="other.jpg")
        selected_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Selected")
        AnimalObservationFactory(mediafile=selected_mediafile, identity=selected_identity)
        AnimalObservationFactory(mediafile=other_mediafile)

        response = self.client.get(reverse("caidapp:prepare_observation_download"), {"identity": selected_identity.id})

        self.assertTrue(response.url.startswith(reverse("caidapp:download_observations") + "?selection="))
        download_response = self.client.get(response.url)
        self.assertContains(download_response, "Export 1 media file")
        self.assertContains(download_response, reverse("caidapp:download_zip_for_observations"))
        self.assertNotContains(download_response, "Import observation metadata")
        self.assertNotContains(download_response, "Download sequences")

    def test_observation_export_includes_blank_row_for_no_detection_placeholder(self):
        """Export an empty placeholder row and preserve the placeholder when importing the export again."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        observed_mediafile = MediaFileFactory(parent=archive, original_filename="observed.jpg")
        empty_mediafile = MediaFileFactory(parent=archive, original_filename="empty.jpg")
        AnimalObservationFactory(mediafile=observed_mediafile)

        response = self.client.get(reverse("caidapp:download_csv_for_observations"))

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(list(df["original_path"]), ["observed.jpg", "empty.jpg"])
        self.assertTrue(pd.isna(df[df["original_path"] == "empty.jpg"].iloc[0]["observation_id"]))
        created, updated = views._import_observation_dataframe(df, self.caiduser)
        self.assertEqual((created, updated), (0, 1))
        self.assertTrue(empty_mediafile.observations.get().is_no_detection_placeholder)

    def test_observation_export_search_includes_matching_empty_mediafile(self):
        """Include a matching empty media file in metadata export without exposing a placeholder ID."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        empty_mediafile = MediaFileFactory(parent=archive, original_filename="empty-search-target.jpg")

        response = self.client.get(reverse("caidapp:download_csv_for_observations"), {"search": "search-target"})

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        self.assertEqual(list(df["mediafile_id"]), [empty_mediafile.id])
        self.assertTrue(pd.isna(df.iloc[0]["observation_id"]))

    def test_observation_import_accepts_mediafile_exported_from_shared_album(self):
        """Accept an unchanged round-trip observation export from an accessible shared album."""
        owner = CaidUserFactory()
        archive = UploadedArchiveFactory(owner=owner)
        mediafile = MediaFileFactory(parent=archive, original_filename="shared.jpg")
        observation = AnimalObservationFactory(mediafile=mediafile)
        album = AlbumFactory(owner=owner)
        album.mediafiles.add(mediafile)
        models.AlbumShareRole.objects.create(album=album, user=self.caiduser)

        response = self.client.get(reverse("caidapp:download_csv_for_observations"))

        self.assertEqual(response.status_code, 200)
        df = pd.read_csv(StringIO(response.content.decode()))
        shared_rows = df[df["mediafile_id"] == mediafile.id]
        created, updated = views._import_observation_dataframe(shared_rows, self.caiduser)
        self.assertEqual((created, updated), (0, 1))
        self.assertTrue(models.AnimalObservation.objects.filter(id=observation.id).exists())

    def test_has_bbox_filter_excludes_legacy_observation_without_bbox(self):
        """Exclude legacy bbox-less observations when the has-bbox filter is enabled."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        with_bbox = AnimalObservationFactory(
            mediafile=mediafile, bbox_x_center=0.5, bbox_y_center=0.5, bbox_width=0.3, bbox_height=0.3
        )
        without_bbox = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))

        response = self.client.get(reverse("caidapp:observations"), {"has_bbox": "true"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'id="observation-{with_bbox.id}"')
        self.assertNotContains(response, f'id="observation-{without_bbox.id}"')

    def test_objects_per_image_filters_count_only_real_bounding_boxes(self):
        """Count actual bounding boxes for zero, one, multiple, minimum, and maximum object filters."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        no_bbox = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))
        one_bbox = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=archive),
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.3,
            bbox_height=0.3,
        )
        multi_mediafile = MediaFileFactory(parent=archive)
        two_bbox_first = AnimalObservationFactory(
            mediafile=multi_mediafile,
            bbox_x_center=0.3,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.3,
        )
        two_bbox_second = AnimalObservationFactory(
            mediafile=multi_mediafile,
            bbox_x_center=0.7,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.3,
        )

        zero_response = self.client.get(reverse("caidapp:observations"), {"objects_per_image": "0"})
        self.assertContains(zero_response, f'id="observation-{no_bbox.id}"')
        self.assertNotContains(zero_response, f'id="observation-{one_bbox.id}"')

        one_response = self.client.get(reverse("caidapp:observations"), {"objects_per_image": "1"})
        self.assertContains(one_response, f'id="observation-{one_bbox.id}"')
        self.assertNotContains(one_response, f'id="observation-{no_bbox.id}"')

        multi_response = self.client.get(reverse("caidapp:observations"), {"objects_per_image": "2"})
        self.assertContains(multi_response, f'id="observation-{two_bbox_first.id}"')
        self.assertContains(multi_response, f'id="observation-{two_bbox_second.id}"')
        self.assertNotContains(multi_response, f'id="observation-{one_bbox.id}"')

        minimum_response = self.client.get(reverse("caidapp:observations"), {"objects_per_image_min": "2"})
        self.assertContains(minimum_response, f'id="observation-{two_bbox_first.id}"')
        self.assertNotContains(minimum_response, f'id="observation-{one_bbox.id}"')

        maximum_response = self.client.get(reverse("caidapp:observations"), {"objects_per_image_max": "1"})
        self.assertContains(maximum_response, f'id="observation-{no_bbox.id}"')
        self.assertContains(maximum_response, f'id="observation-{one_bbox.id}"')
        self.assertNotContains(maximum_response, f'id="observation-{two_bbox_first.id}"')

    def test_observations_view_restricts_other_workgroup(self):
        """Omit another workgroup's observations from the review page."""
        foreign_user = CaidUserFactory()
        foreign_archive = UploadedArchiveFactory(owner=foreign_user)
        foreign_observation = AnimalObservationFactory(mediafile=MediaFileFactory(parent=foreign_archive))

        response = self.client.get(reverse("caidapp:observations"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, f'id="observation-{foreign_observation.id}"')


class IdentificationUploadsViewTest(TestCase):
    def setUp(self):
        """Authenticate a workgroup member for upload routing and identity-review workflow tests."""
        self.caiduser = CaidUserFactory()
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def test_taxon_dashboard_links_to_uploads_ready_for_identification(self):
        """Offer the ready-for-identification upload list from the taxon dashboard."""
        response = self.client.get(reverse("caidapp:taxon_processing"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("caidapp:uploads_ready_for_identification"))
        self.assertContains(response, "Send to identification")
        self.assertNotContains(response, reverse("caidapp:missing_taxon_annotation"))

    def test_confirm_identification_queue_names_observations_and_links_back(self):
        """Show separate review cards for observations in the same file and retain the queue page."""
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        first, second = AnimalObservationFactory.create_batch(2, mediafile=mediafile)
        foreign = AnimalObservationFactory(
            mediafile=MediaFileFactory(parent=UploadedArchiveFactory(owner=CaidUserFactory()))
        )
        item = models.MediafilesForIdentification.objects.create(observation=first)
        models.MediafilesForIdentification.objects.create(observation=second)
        models.MediafilesForIdentification.objects.create(observation=foreign)

        queue_url = reverse("caidapp:not_identified_mediafiles")
        response = self.client.get(queue_url, {"page": "invalid"})
        self.assertContains(response, f"Observation #{first.pk}")
        self.assertContains(response, f"Observation #{second.pk}")
        self.assertNotContains(response, f"Observation #{foreign.pk}</h3>")
        review = self.client.get(reverse("caidapp:get_individual_identity", args=[item.pk]), {"queue_page": "2"})
        self.assertContains(review, f'href="{queue_url}?page=2"')

    def test_removing_a_review_requires_post_and_preserves_observations(self):
        """Remove only the selected review, leaving the media file and its observations intact."""
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser))
        first, second = AnimalObservationFactory.create_batch(2, mediafile=mediafile)
        item = models.MediafilesForIdentification.objects.create(observation=first)
        other = models.MediafilesForIdentification.objects.create(observation=second)
        url = reverse("caidapp:remove_foridentification", args=[item.pk])

        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertRedirects(self.client.post(url), reverse("caidapp:get_individual_identity"))
        self.assertFalse(models.MediafilesForIdentification.objects.filter(pk=item.pk).exists())
        self.assertTrue(models.MediafilesForIdentification.objects.filter(pk=other.pk).exists())
        self.assertEqual(mediafile.observations.count(), 2)

    def test_observer_can_view_review_without_confirmation_controls(self):
        """Allow read-only comparison and keep the existing write checks for review actions."""
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])
        archive = UploadedArchiveFactory(owner=self.caiduser)
        reference, target = MediaFileFactory.create_batch(2, parent=archive)
        item = models.MediafilesForIdentification.objects.create(observation=AnimalObservationFactory(mediafile=target))
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        suggestion = models.MediafileIdentificationSuggestion.objects.create(
            for_identification=item, identity=identity, mediafile=reference, score=0.8
        )
        page = self.client.get(reverse("caidapp:get_individual_identity", args=[item.pk]))
        self.assertContains(page, reverse("caidapp:get_individual_identity_zoomed", args=[item.pk, suggestion.pk]))
        confirmation = reverse("caidapp:set_individual_identity", args=[item.pk, identity.pk])
        self.assertNotContains(page, confirmation)
        self.assertEqual(self.client.post(confirmation, {"review": page.context["review_token"]}).status_code, 403)

    def test_manual_identification_links_unknown_media_to_its_detail(self):
        """Link an unknown manual-identification item to its media-file detail with return navigation."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(
            parent=archive,
            image_file="output/missing/images/unknown.jpg",
            original_filename="unknown.jpg",
        )
        queue_item = models.MediafilesForIdentification.objects.create(
            observation=AnimalObservationFactory(mediafile=mediafile)
        )

        response = self.client.get(reverse("caidapp:get_individual_identity", args=[queue_item.id]))

        self.assertEqual(response.status_code, 200)
        detail_url = reverse("caidapp:media_file_update", args=[mediafile.id])
        self.assertContains(response, f'href="{detail_url}?next=', html=False)
        self.assertContains(response, "Open media detail")

    def test_reid_selection_updates_target_observation_without_legacy_identity(self):
        """Assign the selected suggestion to its target observation and remove the review queue item."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(parent=archive, metadata_json={})
        observation = AnimalObservationFactory(mediafile=mediafile)
        queue_item = models.MediafilesForIdentification.objects.create(observation=observation)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Candidate")

        page = self.client.get(reverse("caidapp:get_individual_identity", args=[queue_item.id]))
        response = self.client.post(
            reverse("caidapp:set_individual_identity", args=[queue_item.id, identity.id]),
            {"review": page.context["review_token"] or ""},
        )

        self.assertRedirects(response, reverse("caidapp:get_individual_identity"))
        observation.refresh_from_db()
        mediafile.refresh_from_db()
        self.assertEqual(observation.identity, identity)
        self.assertFalse(hasattr(mediafile, "identity"))
        self.assertFalse(models.MediafilesForIdentification.objects.filter(id=queue_item.id).exists())

    def test_observation_review_reads_saved_suggestions_and_returns_after_zoom(self):
        """Scope the review to its bbox through zoom and confirmation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, metadata_json={})
        target = AnimalObservationFactory(
            mediafile=mediafile, bbox_x_center=0.5, bbox_y_center=0.5, bbox_width=0.4, bbox_height=0.2
        )
        sibling = AnimalObservationFactory(mediafile=mediafile)
        item = models.MediafilesForIdentification.objects.create(observation=target)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        reference = MediaFileFactory(parent=archive)
        suggestion = models.MediafileIdentificationSuggestion.objects.create(
            for_identification=item, identity=identity, mediafile=reference, score=0.8, name=identity.name
        )
        target_url = reverse("caidapp:observation_identity_suggestions", args=[target.uuid])
        sibling_url = reverse("caidapp:observation_identity_suggestions", args=[sibling.uuid])
        return_url = reverse("caidapp:observations") + f"?group_by=mediafile#observation-{target.pk}"
        with CaptureQueriesContext(connection) as queries:
            page = self.client.get(target_url, {"next": return_url})
        self.assertEqual(page.status_code, 200)
        self.assertFalse(any("observationembedding" in query["sql"].lower() for query in queries))
        self.assertEqual(page.context["target_observation"], target)
        self.assertEqual(page.context["reid_suggestions"], [suggestion])
        self.assertContains(page, '<rect x="0.30000000" y="0.40000000"')
        self.assertContains(self.client.get(sibling_url), "No saved identity suggestions")

        zoom_url = reverse("caidapp:get_individual_identity_zoomed", args=[item.pk, suggestion.pk])
        token = page.context["review_token"]
        zoom = self.client.get(zoom_url, {"review": token})
        self.assertContains(zoom, token)
        for rendered in (page, zoom):
            self.assertContains(rendered, 'name="representative" value="1"', count=1)
            self.assertContains(rendered, 'aria-label="Confirm identity ', count=1)
        confirmation = reverse("caidapp:set_individual_identity", args=[item.pk, identity.pk])
        self.assertEqual(self.client.get(confirmation).status_code, 405)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.caiduser.user)
        self.assertEqual(csrf_client.post(confirmation, {"review": token}).status_code, 403)
        response = self.client.post(confirmation, {"review": token})
        self.assertRedirects(response, return_url, fetch_redirect_response=False)
        target.refresh_from_db()
        sibling.refresh_from_db()
        self.assertEqual(target.identity, identity)
        self.assertIsNone(sibling.identity_id)

    def test_observation_review_rejects_changed_crop_and_keeps_sibling_review(self):
        """A stale token cannot apply a result to an edited observation or affect its sibling."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        target = AnimalObservationFactory(mediafile=mediafile)
        sibling = AnimalObservationFactory(mediafile=mediafile)
        item = models.MediafilesForIdentification.objects.create(
            observation=target, input_version=tasks.input_version(target, mediafile)
        )
        sibling_item = models.MediafilesForIdentification.objects.create(observation=sibling)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        for queue_item in (item, sibling_item):
            models.MediafileIdentificationSuggestion.objects.create(
                for_identification=queue_item, identity=identity, mediafile=mediafile, score=0.8
            )
        url = reverse("caidapp:observation_identity_suggestions", args=[target.uuid])
        token = self.client.get(url).context["review_token"]
        target.orientation = "L"
        target.save(update_fields=["orientation"])
        confirmation = reverse("caidapp:set_individual_identity", args=[item.pk, identity.pk])
        self.assertFalse(models.MediafilesForIdentification.objects.filter(pk=item.pk).exists())
        self.assertContains(
            self.client.post(confirmation, {"review": token}),
            "The review changed. Reopen identification.",
            status_code=409,
        )
        self.assertEqual(self.client.post(confirmation, {"review": "invalid"}).status_code, 404)
        self.assertFalse(mediafile.observations.filter(identity=identity).exists())
        self.assertContains(self.client.get(url), "No saved identity suggestions")
        sibling_url = reverse("caidapp:observation_identity_suggestions", args=[sibling.uuid])
        sibling_page = self.client.get(sibling_url)
        self.assertEqual(sibling_page.context["foridentification"], sibling_item)
        self.assertEqual(
            self.client.post(confirmation, {"review": sibling_page.context["review_token"]}).status_code, 404
        )
        self.client.force_login(CaidUserFactory().user)
        self.assertEqual(self.client.get(sibling_url).status_code, 404)
        self.assertEqual(self.client.post(confirmation, {"review": token}).status_code, 404)

    def test_reid_confirmation_returns_to_highest_confidence(self):
        """Both Select variants resume at the highest score in the workgroup review list."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Candidate")
        candidate = MediaFileFactory(parent=archive, metadata_json={})
        pending = []
        for score in (None, 0.4, 0.9, 0.9, 0.6):
            mediafile = MediaFileFactory(parent=archive, metadata_json={})
            queue_item = models.MediafilesForIdentification.objects.create(
                observation=AnimalObservationFactory(mediafile=mediafile)
            )
            pending.append(queue_item)
            if score is not None:
                models.MediafileIdentificationSuggestion.objects.create(
                    for_identification=queue_item, mediafile=candidate, identity=identity, score=score
                )
        # Multiple suggestions must rank an item by its maximum, rather than its average.
        models.MediafileIdentificationSuggestion.objects.create(
            for_identification=pending[2], mediafile=candidate, identity=identity, score=0.1
        )
        foreign_mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=CaidUserFactory()))
        foreign_queue_item = models.MediafilesForIdentification.objects.create(
            observation=AnimalObservationFactory(mediafile=foreign_mediafile)
        )
        models.MediafileIdentificationSuggestion.objects.create(
            for_identification=foreign_queue_item, mediafile=candidate, identity=identity, score=1.0
        )

        self.assertEqual(
            list(views._identification_queue(self.caiduser.workgroup)),
            [pending[2], pending[3], pending[4], pending[1], pending[0]],
        )
        review = self.client.get(reverse("caidapp:get_individual_identity", args=[pending[2].id]))
        self.assertContains(review, 'aria-label="Confirm identity Candidate"', count=1)
        self.assertContains(review, "1 more reference")
        self.assertEqual(review.context["reid_suggestions"][0].score, 0.9)
        for match in pending[2].top_mediafiles.all():
            self.assertContains(
                review, reverse("caidapp:get_individual_identity_zoomed", args=[pending[2].pk, match.pk])
            )
        tied_review = self.client.get(reverse("caidapp:get_individual_identity", args=[pending[3].id]))
        self.assertEqual(tied_review.context["next_foridentification"], pending[4])

        for representative in (False, True):
            with self.subTest(representative=representative):
                mediafile = MediaFileFactory(parent=archive, metadata_json={})
                observation = AnimalObservationFactory(mediafile=mediafile)
                queue_item = models.MediafilesForIdentification.objects.create(observation=observation)
                page = self.client.get(reverse("caidapp:get_individual_identity", args=[queue_item.id]))
                response = self.client.post(
                    reverse("caidapp:set_individual_identity", args=[queue_item.id, identity.id]),
                    {"review": page.context["review_token"], "representative": "1" if representative else "0"},
                    follow=True,
                )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context["foridentification"], pending[2])
                self.assertEqual(response.context["next_foridentification"], pending[3])
                self.assertNotContains(response, ">Skip</a>")
                self.assertContains(response, reverse("caidapp:get_individual_identity", args=[pending[3].id]))
                observation.refresh_from_db()
                self.assertEqual(observation.identity, identity)
                self.assertEqual(observation.identity_is_representative, representative)
                self.assertFalse(models.MediafilesForIdentification.objects.filter(pk=queue_item.pk).exists())

    def test_manual_identification_suggestion_menu_links_candidate_media_to_its_detail(self):
        """Link candidate media details from the manual-identification suggestion action menu."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        unknown_mediafile = MediaFileFactory(parent=archive, identity=None, metadata_json={})
        queue_item = models.MediafilesForIdentification.objects.create(
            observation=AnimalObservationFactory(mediafile=unknown_mediafile)
        )
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Candidate")
        candidate_mediafile = MediaFileFactory(parent=archive, identity=identity, metadata_json={})
        models.MediafileIdentificationSuggestion.objects.create(
            for_identification=queue_item,
            mediafile=candidate_mediafile,
            identity=identity,
            score=0.9,
            name=identity.name,
        )

        response = self.client.get(reverse("caidapp:get_individual_identity", args=[queue_item.id]))

        self.assertEqual(response.status_code, 200)
        detail_url = reverse("caidapp:media_file_update", args=[candidate_mediafile.id])
        self.assertContains(response, 'aria-label="Suggestion actions"', html=False)
        self.assertContains(response, f'href="{detail_url}?next=', html=False)

    def test_taxon_dashboard_highlights_send_to_identification_when_upload_is_ready(self):
        """Highlight sending uploads to identification when a taxon upload is ready."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            taxon_status="TV",
            is_for_identification=False,
            contains_single_taxon=False,
        )
        wolf = TaxonFactory(name="Wolf")
        mediafile = MediaFileFactory(parent=archive)
        AnimalObservationFactory(mediafile=mediafile, taxon=wolf, taxon_verified=True)

        response = self.client.get(reverse("caidapp:taxon_processing"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            f'href="{reverse("caidapp:uploads_ready_for_identification")}" class="queue-row" aria-current="step"',
        )
        self.assertEqual(response.context["queues"][2]["count"], 1)

    def test_taxon_dashboard_counts_media_files_once_and_scopes_queues(self):
        """Keep multiple observations in one media file and exclude other workgroups."""
        archive = UploadedArchiveFactory(owner=self.caiduser, contains_single_taxon=False)
        mediafile = MediaFileFactory(parent=archive)
        AnimalObservationFactory.create_batch(2, mediafile=mediafile, taxon_verified=False)
        MediaFileFactory(parent=archive)
        MediaFileFactory(parent=UploadedArchiveFactory(owner=CaidUserFactory(), contains_single_taxon=False))

        response = self.client.get(reverse("caidapp:taxon_processing"))
        self.assertEqual(response.context["total_files"], 2)
        self.assertEqual(response.context["archive_count"], 1)
        self.assertEqual(response.context["queues"][0]["count"], 1)
        self.assertEqual(response.context["next_action"], "annotate_missing_taxa")
        self.assertContains(response, 'aria-current="step"', count=1)

    def test_taxon_dashboard_observer_can_browse_without_edit_prompts(self):
        """Offer collection navigation without upload or assignment actions to observers."""
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])
        MediaFileFactory(parent=UploadedArchiveFactory(owner=self.caiduser, contains_single_taxon=False))
        response = self.client.get(reverse("caidapp:taxon_processing"))
        self.assertContains(response, "Camera trap checks")
        self.assertNotContains(response, "Up next")
        self.assertNotContains(response, reverse("caidapp:missing_taxon_annotation"))
        self.assertNotContains(response, reverse("caidapp:new_upload"))

    def test_uploads_ready_for_identification_lists_verified_before_known(self):
        """List verified uploads before known-taxon uploads and omit those already sent to identification."""
        default_taxon = TaxonFactory(name="Lynx")
        self.caiduser.workgroup.default_taxon_for_identification = default_taxon
        self.caiduser.workgroup.save()
        wolf = TaxonFactory(name="Wolf")
        bear = TaxonFactory(name="Bear")
        known_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Known archive",
            taxon_status="TKN",
            is_for_identification=False,
            contains_single_taxon=False,
        )
        verified_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Verified archive",
            taxon_status="TV",
            is_for_identification=False,
            contains_single_taxon=False,
        )
        sent_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Already sent archive",
            taxon_status="TV",
            is_for_identification=True,
            contains_single_taxon=False,
        )
        known_mediafile = MediaFileFactory(parent=known_archive)
        verified_mediafile = MediaFileFactory(parent=verified_archive)
        sent_mediafile = MediaFileFactory(parent=sent_archive)
        AnimalObservationFactory(mediafile=known_mediafile, taxon=bear)
        AnimalObservationFactory(mediafile=verified_mediafile, taxon=wolf)
        AnimalObservationFactory(mediafile=sent_mediafile, taxon=wolf)

        response = self.client.get(reverse("caidapp:uploads_ready_for_identification"))
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Default identification taxon:")
        self.assertContains(response, "Lynx")
        self.assertContains(response, "Verified archive")
        self.assertContains(response, "Known archive")
        self.assertContains(response, "Wolf")
        self.assertContains(response, "Bear")
        self.assertContains(response, reverse("caidapp:select_taxon_for_identification", args=[verified_archive.id]))
        self.assertContains(response, reverse("caidapp:select_taxon_for_identification", args=[known_archive.id]))
        self.assertNotContains(response, "Already sent archive")
        self.assertLess(content.index("Verified archive"), content.index("Known archive"))

    def test_identification_queue_summarizes_media_and_taxa_without_duplicate_observations(self):
        """Show each real taxon once and count a media file independently of its observations."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser, taxon_status="TV", is_for_identification=False, contains_single_taxon=False
        )
        mediafile = MediaFileFactory(parent=archive)
        wolf = TaxonFactory(name="Canis lupus")
        AnimalObservationFactory.create_batch(2, mediafile=mediafile, taxon=wolf)
        AnimalObservationFactory(mediafile=mediafile, taxon=TaxonFactory(name="Lynx lynx"))
        empty = MediaFileFactory(parent=archive)
        empty.observations.update(taxon_verified=True)
        UploadedArchiveFactory(
            owner=CaidUserFactory(), taxon_status="TV", is_for_identification=False, contains_single_taxon=False
        )

        response = self.client.get(reverse("caidapp:uploads_ready_for_identification"))

        (row,) = response.context["uploadedarchives"]
        self.assertEqual(row.id, archive.id)
        self.assertEqual(row.identification_media_count, 2)
        self.assertEqual(row.identification_taxa, ["Canis lupus", "Lynx lynx"])

    def test_identification_queue_paginates_and_retains_the_return_path(self):
        """Keep verified archives on the first page and return from the second page's action."""
        older = UploadedArchiveFactory(
            owner=self.caiduser, taxon_status="TKN", is_for_identification=False, contains_single_taxon=False
        )
        taxon = TaxonFactory()
        verified = UploadedArchiveFactory.create_batch(25, owner=self.caiduser, taxon_status="TV")
        for archive in (*verified, older):
            AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon=taxon, taxon_verified=True)
        url = reverse("caidapp:uploads_ready_for_identification")
        first = self.client.get(url)
        self.assertEqual(len(first.context["uploadedarchives"]), 25)
        self.assertContains(first, 'href="?page=2"')
        second = self.client.get(url, {"page": 2})
        self.assertEqual([archive.id for archive in second.context["uploadedarchives"]], [older.id])
        self.assertContains(second, "%3Fpage%3D2")

    def test_identification_queue_hides_send_action_for_observers(self):
        """Keep archive details available while hiding the workflow action for observers."""
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])
        archive = UploadedArchiveFactory(
            owner=self.caiduser, taxon_status="TV", is_for_identification=False, contains_single_taxon=False
        )

        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon_verified=True)
        response = self.client.get(reverse("caidapp:uploads_ready_for_identification"))

        self.assertContains(response, reverse("caidapp:uploadedarchive_detail", args=[archive.id]))
        self.assertNotContains(response, reverse("caidapp:select_taxon_for_identification", args=[archive.id]))

    def test_uploads_ready_for_identification_empty_state_links_to_taxon_dashboard(self):
        """Offer a route back to taxon processing when no uploads are ready for identification."""
        response = self.client.get(reverse("caidapp:uploads_ready_for_identification"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No uploads ready for identification")
        self.assertContains(response, reverse("caidapp:taxon_processing"))

    def test_select_taxon_for_identification_uses_workgroup_default_and_explains_action(self):
        """Prefill the workgroup's default taxon and explain the send-to-identification action."""
        default_taxon = TaxonFactory(name="Lynx")
        self.caiduser.workgroup.default_taxon_for_identification = default_taxon
        self.caiduser.workgroup.save()
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            taxon_status="TV",
            is_for_identification=False,
            contains_single_taxon=False,
        )

        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon=default_taxon)
        response = self.client.get(reverse("caidapp:select_taxon_for_identification", args=[archive.id]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["form"].initial["taxon_for_identification"], default_taxon)
        self.assertContains(response, "Choose a recorded taxon to send its observations")
        self.assertContains(response, "Send to identification")

    def test_select_taxon_for_identification_prefers_archive_taxon_and_returns_to_queue(self):
        """Prefer an archive-specific taxon and persist identification routing before returning to the queue."""
        default_taxon = TaxonFactory(name="Lynx")
        archive_taxon = TaxonFactory(name="Wolf")
        self.caiduser.workgroup.default_taxon_for_identification = default_taxon
        self.caiduser.workgroup.save()
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            taxon_status="TV",
            taxon_for_identification=archive_taxon,
            is_for_identification=False,
            contains_single_taxon=False,
        )
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive), taxon=archive_taxon)
        next_url = reverse("caidapp:uploads_ready_for_identification")

        response = self.client.get(reverse("caidapp:select_taxon_for_identification", args=[archive.id]))
        self.assertEqual(response.context["form"].initial["taxon_for_identification"], archive_taxon)

        response = self.client.post(
            reverse("caidapp:select_taxon_for_identification", args=[archive.id]) + f"?next={next_url}",
            {
                "taxon_for_identification": str(archive_taxon.id),
                "next": next_url,
            },
        )

        self.assertRedirects(response, next_url)
        archive.refresh_from_db()
        self.assertEqual(archive.taxon_for_identification, archive_taxon)
        self.assertTrue(archive.is_for_identification)
        self.assertEqual(archive.identification_status, "IR")

    def test_upload_lists_offer_filename_metadata_extraction(self):
        """Offer filename metadata extraction across taxon, identification, and representative upload lists."""
        species_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_single_taxon=False,
            taxon_for_identification=None,
        )
        identity_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            contains_identities=False,
        )
        known_identity_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            contains_identities=True,
        )

        response = self.client.get(reverse("caidapp:uploads"))
        self.assertContains(
            response,
            reverse("caidapp:apply_filename_metadata_to_uploadedarchive", args=[species_archive.id]),
        )
        self.assertContains(response, "Extract metadata from filenames")

        response = self.client.get(reverse("caidapp:uploads_identities"))
        self.assertContains(
            response,
            reverse("caidapp:apply_filename_metadata_to_uploadedarchive", args=[identity_archive.id]),
        )

        response = self.client.get(reverse("caidapp:uploads_known_identities"))
        self.assertContains(
            response,
            reverse("caidapp:apply_filename_metadata_to_uploadedarchive", args=[known_identity_archive.id]),
        )

    def test_upload_lists_link_to_sequences_for_archive(self):
        """Link each upload listing to sequences filtered by that archive."""
        species_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_single_taxon=False,
            taxon_for_identification=None,
        )
        identity_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            contains_identities=False,
        )
        known_identity_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            contains_identities=True,
        )

        response = self.client.get(reverse("caidapp:uploads"))
        self.assertContains(
            response, f'{reverse("caidapp:sequences")}?uploadedarchive_id={species_archive.id}', count=1
        )

        details = reverse("caidapp:uploadedarchive_detail", args=[species_archive.pk])
        self.assertContains(response, f'href="{details}"', count=1)

        response = self.client.get(reverse("caidapp:uploads_identities"))
        self.assertContains(response, f'{reverse("caidapp:sequences")}?uploadedarchive_id={identity_archive.id}')

        response = self.client.get(reverse("caidapp:uploads_known_identities"))
        self.assertContains(response, f'{reverse("caidapp:sequences")}?uploadedarchive_id={known_identity_archive.id}')

    def test_taxonomy_uploads_keep_archives_sent_to_identification(self):
        """Keep taxon-origin uploads visible after sending them to identification, alongside direct ReID uploads."""
        identification_taxon = TaxonFactory(name="Lynx")
        taxonomy_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Taxonomy only archive",
            contains_single_taxon=False,
            contains_identities=False,
            is_for_identification=False,
            taxon_for_identification=None,
        )
        sent_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Taxonomy archive sent to identification",
            contains_single_taxon=False,
            contains_identities=False,
            is_for_identification=True,
            taxon_for_identification=identification_taxon,
        )
        direct_identification_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Direct identification archive",
            contains_single_taxon=False,
            contains_identities=False,
            is_for_identification=True,
            taxon_for_identification=None,
        )

        response = self.client.get(reverse("caidapp:uploads"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, taxonomy_archive.name)
        self.assertContains(response, sent_archive.name)
        self.assertContains(response, direct_identification_archive.name)

    def test_uploadedarchive_detail_links_to_observations_sequences_and_mediafiles(self):
        """Provide observation, sequence, and media-file navigation from upload details."""
        TaxonFactory(name=models.TAXON_NOT_CLASSIFIED)
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_single_taxon=False,
            taxon_for_identification=None,
        )

        response = self.client.get(reverse("caidapp:uploadedarchive_detail", args=[archive.id]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, archive.name)
        self.assertContains(response, f'{reverse("caidapp:observations")}?uploadedarchive={archive.id}')
        self.assertContains(response, f'{reverse("caidapp:sequences")}?uploadedarchive_id={archive.id}')
        self.assertContains(response, reverse("caidapp:uploadedarchive_mediafiles", args=[archive.id]))
        self.assertContains(response, "bi-three-dots")

    def test_archive_edit_updates_metadata_and_returns_to_details(self):
        """Return to the edited archive and apply a confirmed locality change to its media files."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True, contains_identities=True)
        other_archive = UploadedArchiveFactory(owner=self.caiduser)
        old_locality = LocalityFactory(owner=self.caiduser)
        new_locality = LocalityFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive, locality=old_locality)
        other_mediafile = MediaFileFactory(parent=other_archive, locality=old_locality)
        edit_url = reverse("caidapp:update_uploadedarchive", args=[archive.pk])
        detail_url = reverse("caidapp:uploadedarchive_detail", args=[archive.pk])

        invalid = self.client.post(edit_url, {"name": "Field archive", "locality_check_at": "invalid"})
        self.assertContains(invalid, "Enter a valid date/time.")
        self.assertContains(invalid, "Field archive")
        archive.refresh_from_db()
        self.assertNotEqual(archive.name, "Field archive")

        response = self.client.post(
            edit_url,
            {
                "name": "Field archive",
                "locality_at_upload": new_locality.name,
                "locality_check_at": "2026-03-04T13:15:25",
            },
        )

        self.assertRedirects(response, detail_url)
        archive.refresh_from_db()
        mediafile.refresh_from_db()
        other_mediafile.refresh_from_db()
        self.assertEqual(archive.name, "Field archive")
        self.assertEqual(archive.locality_at_upload_object, new_locality)
        self.assertEqual(mediafile.locality, new_locality)
        self.assertEqual(other_mediafile.locality, old_locality)
        self.assertContains(self.client.get(edit_url), 'value="2026-03-04T13:15:25"')

    def test_archive_edit_requires_edit_permission_and_archive_visibility(self):
        """Protect the edit page and submissions with the same permissions as the Edit button."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        foreign_archive = UploadedArchiveFactory()
        edit_url = reverse("caidapp:update_uploadedarchive", args=[archive.pk])
        foreign_edit_url = reverse("caidapp:update_uploadedarchive", args=[foreign_archive.pk])
        detail_url = reverse("caidapp:uploadedarchive_detail", args=[archive.pk])

        self.assertEqual(self.client.get(foreign_edit_url).status_code, 404)
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])
        self.assertNotContains(self.client.get(detail_url), edit_url)
        self.assertEqual(self.client.get(edit_url).status_code, 403)
        self.assertEqual(self.client.post(edit_url, {"name": "Blocked"}).status_code, 403)

    def test_archive_edit_keeps_locality_private(self):
        """Allow metadata edits in private mode while keeping locality names and assignments private."""
        locality = LocalityFactory(owner=self.caiduser, name="Private archive locality")
        archive = UploadedArchiveFactory(
            owner=self.caiduser, locality_at_upload=locality.name, locality_at_upload_object=locality
        )
        mediafile = MediaFileFactory(parent=archive, locality=locality)
        edit_url = reverse("caidapp:update_uploadedarchive", args=[archive.pk])
        session = self.client.session
        session["private_mode"] = True
        session.save()

        self.assertNotContains(self.client.get(edit_url), locality.name)
        response = self.client.post(edit_url, {"name": "Updated archive", "locality_at_upload": "Other locality"})

        self.assertRedirects(response, reverse("caidapp:uploadedarchive_detail", args=[archive.pk]))
        archive.refresh_from_db()
        mediafile.refresh_from_db()
        self.assertEqual(archive.name, "Updated archive")
        self.assertEqual(archive.locality_at_upload, locality.name)
        self.assertEqual(mediafile.locality, locality)

    def test_upload_filename_metadata_uses_all_mediafiles_in_archive(self):
        """Extract metadata across the selected archive without changing media files from another archive."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True, contains_identities=False)
        other_archive = UploadedArchiveFactory(
            owner=self.caiduser, is_for_identification=True, contains_identities=False
        )
        mediafile = MediaFileFactory(parent=archive, original_filename="Brdy/Charles/first.jpg")
        other_mediafile = MediaFileFactory(parent=other_archive, original_filename="Brdy/Other/second.jpg")

        response = self.client.get(
            reverse("caidapp:apply_filename_metadata_to_uploadedarchive", args=[archive.id]),
            {"next": reverse("caidapp:uploads_identities")},
        )

        self.assertTrue(
            response.url.startswith(reverse("caidapp:apply_filename_metadata_to_mediafiles") + "?selection=")
        )
        response = apply_preview(
            self.client,
            response.url,
            {
                "path_regex": r"^(?:.*/)?(?P<locality>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$",
            },
        )

        self.assertRedirects(response, reverse("caidapp:uploads_identities"))
        mediafile.refresh_from_db()
        other_mediafile.refresh_from_db()
        self.assertEqual(mediafile.locality.name, "Brdy")
        self.assertEqual(mediafile.identity_from_observations.name, "Charles")
        self.assertIsNone(other_mediafile.locality)
        self.assertIsNone(other_mediafile.identity_from_observations)

    def test_uploads_identities_uses_is_for_identification_without_taxon_requirement(self):
        """List identification uploads by workflow flag even without a configured target taxon."""
        visible_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Visible identification upload",
            is_for_identification=True,
            contains_identities=False,
            taxon_for_identification=None,
        )
        UploadedArchiveFactory(
            owner=self.caiduser,
            name="Hidden non-identification upload",
            is_for_identification=False,
            contains_identities=False,
            taxon_for_identification=None,
        )

        response = self.client.get(reverse("caidapp:uploads_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, visible_archive.name)
        self.assertNotContains(response, "Hidden non-identification upload")

    def test_archive_review_action_opens_a_review_from_that_archive(self):
        """Show the observation count and retain each archive's own review target."""
        first, second = UploadedArchiveFactory.create_batch(2, owner=self.caiduser, is_for_identification=True)
        other = UploadedArchiveFactory(owner=CaidUserFactory(), is_for_identification=True)
        reviews = [
            models.MediafilesForIdentification.objects.create(
                observation=AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))
            )
            for archive in (first, first, second, other)
        ]

        response = self.client.get(reverse("caidapp:uploads_identities"))

        self.assertContains(response, "2 observations to review")
        self.assertContains(response, "1 observation to review")
        self.assertContains(response, reverse("caidapp:get_individual_identity", args=[reviews[0].pk]))
        self.assertContains(response, reverse("caidapp:get_individual_identity", args=[reviews[2].pk]))
        self.assertNotContains(response, reverse("caidapp:get_individual_identity", args=[reviews[3].pk]))

    def test_identification_archive_details_use_the_list_scope_and_private_locality(self):
        """Keep linked archive details within the collection and honor private mode."""
        locality = LocalityFactory(owner=self.caiduser, name="Private camera location", visible_name="Hidden site")
        own_archive = UploadedArchiveFactory(
            owner=self.caiduser, is_for_identification=True, locality_at_upload_object=locality
        )
        foreign_archive = UploadedArchiveFactory(owner=CaidUserFactory(), is_for_identification=True)
        session = self.client.session
        session["private_mode"] = True
        session.save()

        for url in (
            reverse("caidapp:uploads_identities"),
            reverse("caidapp:uploadedarchive_detail", args=[own_archive.pk]),
        ):
            response = self.client.get(url)
            self.assertContains(response, locality.visible_name)
            self.assertNotContains(response, locality.name)
        self.assertEqual(
            self.client.get(reverse("caidapp:uploadedarchive_detail", args=[foreign_archive.pk])).status_code, 404
        )

    def test_identification_upload_lists_support_personal_collections(self):
        """List accessible archives when the member has no workgroup model or review queue."""
        self.caiduser.workgroup = None
        self.caiduser.save(update_fields=["workgroup"])
        regular = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True, contains_identities=False)
        references = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True, contains_identities=True)

        self.assertContains(self.client.get(reverse("caidapp:uploads_identities")), regular.name)
        self.assertContains(self.client.get(reverse("caidapp:uploads_known_identities")), references.name)

    @patch("caidapp.views.run_identification")
    def test_archive_identification_requires_post_and_identity_permission(self, run_identification_mock):
        """Prevent archive job submission through a link or a read-only account."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        url = reverse("caidapp:run_identification", args=[archive.pk])
        self.assertEqual(self.client.get(url).status_code, 405)
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])
        self.assertEqual(self.client.post(url).status_code, 403)
        run_identification_mock.assert_not_called()

    def test_uploads_identities_show_count_of_identified_individuals(self):
        """Show the number of distinct identified individuals in an identification upload."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Upload with identities",
            is_for_identification=True,
            contains_identities=False,
            taxon_for_identification=None,
        )
        first_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Alpha")
        second_identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Beta")
        MediaFileFactory(parent=archive, identity=first_identity)
        MediaFileFactory(parent=archive, identity=first_identity)
        MediaFileFactory(parent=archive, identity=second_identity)

        response = self.client.get(reverse("caidapp:uploads_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Identities:")
        self.assertContains(response, "2 unique identified individuals in this upload")

    def test_uploads_identities_include_base_dataset_when_show_base_between_regular_uploads_is_enabled(self):
        """Include marked base datasets among regular uploads when the workgroup option enables it."""
        self.caiduser.show_base_between_regular_uploads = True
        self.caiduser.save()
        UploadedArchiveFactory(
            owner=self.caiduser,
            name="Visible base dataset upload",
            is_for_identification=True,
            contains_identities=True,
            taxon_for_identification=None,
        )
        UploadedArchiveFactory(
            owner=self.caiduser,
            name="Visible ordinary identification upload",
            is_for_identification=True,
            contains_identities=False,
            taxon_for_identification=None,
        )

        response = self.client.get(reverse("caidapp:uploads_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Visible base dataset upload")
        self.assertContains(response, "Visible ordinary identification upload")
        self.assertContains(response, "bi-star-fill")

    def test_uploads_identities_hide_base_dataset_when_show_base_between_regular_uploads_is_disabled(self):
        """Hide base datasets from regular identification uploads when the workgroup option disables it."""
        self.caiduser.show_base_between_regular_uploads = False
        self.caiduser.save()
        UploadedArchiveFactory(
            owner=self.caiduser,
            name="Hidden base dataset upload",
            is_for_identification=True,
            contains_identities=True,
            taxon_for_identification=None,
        )
        UploadedArchiveFactory(
            owner=self.caiduser,
            name="Visible ordinary identification upload",
            is_for_identification=True,
            contains_identities=False,
            taxon_for_identification=None,
        )

        response = self.client.get(reverse("caidapp:uploads_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Hidden base dataset upload")
        self.assertContains(response, "Visible ordinary identification upload")

    def test_uploads_known_identities_uses_is_for_identification_without_taxon_requirement(self):
        """List representative identification uploads without requiring an explicit target taxon."""
        visible_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            name="Visible base dataset upload",
            is_for_identification=True,
            contains_identities=True,
            taxon_for_identification=None,
        )
        UploadedArchiveFactory(
            owner=self.caiduser,
            name="Hidden taxonomy-only upload",
            is_for_identification=False,
            contains_identities=True,
            taxon_for_identification=None,
        )

        response = self.client.get(reverse("caidapp:uploads_known_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, visible_archive.name)
        self.assertNotContains(response, "Hidden taxonomy-only upload")

    def test_dash_identities_upload_links_prefill_identification_modes(self):
        """Prefill ordinary and representative identification upload modes from dashboard links."""
        self.caiduser.workgroup_admin = True
        self.caiduser.show_base_dataset = True
        self.caiduser.save(update_fields=["workgroup_admin", "show_base_dataset"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            reverse("caidapp:new_upload") + "?upload_target=identification&amp;contains_identities=1",
        )
        self.assertContains(
            response,
            reverse("caidapp:new_upload") + "?upload_target=identification",
        )

    def test_dash_identities_without_workgroup(self):
        """Show the workgroup requirement without polling or rendering identification actions."""
        self.caiduser.workgroup = None
        self.caiduser.save(update_fields=["workgroup"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertContains(response, "Join a workgroup to use identification")
        self.assertNotContains(response, reverse("caidapp:identification_progress_api"))

    def test_dash_identities_read_only_members_do_not_see_write_actions(self):
        """Keep the collection visible to observers without upload and queue deletion controls."""
        self.caiduser.workgroup_admin = False
        self.caiduser.is_observer = True
        self.caiduser.save(update_fields=["workgroup_admin", "is_observer"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertContains(response, "Identity collection")
        self.assertNotContains(response, "?upload_target=identification")
        self.assertNotContains(response, reverse("caidapp:clear_identity_suggestions"))

    def test_dash_identities_shows_init_identification_csv_download_only_for_admin(self):
        """Show initialization and run CSV downloads only to a workgroup admin."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse("caidapp:download_init_identification_csv"))
        self.assertNotContains(response, reverse("caidapp:download_run_identification_csv"))

        self.caiduser.workgroup_admin = True
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("caidapp:download_init_identification_csv"))
        self.assertContains(response, reverse("caidapp:download_run_identification_csv"))

    def test_dash_identities_hides_run_and_model_settings_controls_for_non_admin(self):
        """Hide training, rerun, and model settings controls from regular workgroup members."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse("caidapp:train_identification"))
        self.assertNotContains(response, reverse("caidapp:pre_identify"))
        self.assertNotContains(response, reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))

    def test_dash_identities_shows_run_and_model_settings_controls_for_workgroup_admin(self):
        """Expose training, rerun, and model settings controls to a workgroup admin."""
        self.caiduser.workgroup_admin = True
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("caidapp:train_identification"))
        self.assertContains(response, reverse("caidapp:pre_identify"))
        self.assertNotContains(response, reverse("caidapp:start_observation_comparison"))
        self.assertContains(response, reverse("caidapp:workgroup-update", args=[self.caiduser.workgroup.id]))


class IdentificationRerunTest(TestCase):
    def setUp(self):
        """Authenticate an admin with a selected initialized model and taxon filtering disabled."""
        self.caiduser = CaidUserFactory(admin=True)
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")
        self.workgroup = self.caiduser.workgroup
        self.identification_model = models.IdentificationModel.objects.create(
            name="Test model",
            public=True,
            model_path="/tmp/test-model.pth",
        )
        self.workgroup.identification_model = self.identification_model
        self.workgroup.identification_initialized_model = self.identification_model
        self.workgroup.default_taxon_for_identification = None
        self.workgroup.check_taxon_before_identification = False
        self.workgroup.save()

    def test_identification_information_is_workgroup_admin_only(self):
        """Reject identification information access after the member's workgroup admin status is removed."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:identification_information"))

        self.assertEqual(response.status_code, 405)

    def test_identification_information_shows_models_runs_messages_and_counts(self):
        """Display selected models, task IDs, run messages, and reference counts on identification information."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Lynx A")
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(parent=archive, used_for_init_identification=True)
        AnimalObservationFactory(
            mediafile=mediafile,
            identity=identity,
            identity_is_representative=True,
        )
        models.IdentificationRunStatistic.objects.create(
            workgroup=self.workgroup,
            operation="init",
            status="finished",
            image_number=12,
            video_number=2,
            duration_seconds=9.5,
            finished_at=timezone.now(),
            task_id="init-info-task",
        )
        models.IdentificationRunStatistic.objects.create(
            workgroup=self.workgroup,
            operation="identify",
            status="failed",
            image_number=7,
            video_number=1,
            duration_seconds=3.0,
            finished_at=timezone.now(),
            task_id="identify-info-task",
        )
        self.workgroup.identification_init_status = "Finished"
        self.workgroup.identification_init_message = "Reference embeddings created."
        self.workgroup.identification_reid_status = "Failed"
        self.workgroup.identification_reid_message = "Worker returned an error."
        self.workgroup.save(
            update_fields=[
                "identification_init_status",
                "identification_init_message",
                "identification_reid_status",
                "identification_reid_message",
            ]
        )

        response = self.client.get(reverse("caidapp:identification_information"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.identification_model.name)
        self.assertContains(response, "Reference embeddings created.")
        self.assertContains(response, "Worker returned an error.")
        self.assertContains(response, "init-info-task")
        self.assertContains(response, "identify-info-task")
        self.assertEqual(response.context["counts"]["identities"], 1)
        self.assertEqual(response.context["counts"]["representative_mediafiles"], 1)
        self.assertEqual(response.context["counts"]["initialized_reference_mediafiles"], 1)

    def test_identification_dashboard_links_to_information_for_admin(self):
        """Link the admin identification dashboard to its detailed information page."""
        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertContains(response, reverse("caidapp:identification_information"))

    @patch("caidapp.tasks.schedule_init_identification_for_workgroup")
    def test_completed_representative_upload_schedules_identification_init(self, schedule_mock):
        """Schedule initialization after a representative upload has finished importing."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_identities=True,
            import_finished=True,
        )
        MediaFileFactory(
            parent=archive,
            with_identity=True,
            identity_is_representative=True,
        )
        schedule_mock.reset_mock()

        scheduled = tasks.schedule_init_identification_after_representative_upload(archive)

        self.assertTrue(scheduled)
        schedule_mock.assert_called_once_with(self.workgroup, delay_minutes=0)

    @patch("caidapp.tasks.schedule_init_identification_for_workgroup")
    def test_unfinished_representative_upload_does_not_schedule_identification_init(self, schedule_mock):
        """Avoid scheduling initialization while a representative upload is still unfinished."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_identities=True,
            import_finished=False,
        )
        MediaFileFactory(
            parent=archive,
            with_identity=True,
            identity_is_representative=True,
        )
        schedule_mock.reset_mock()

        scheduled = tasks.schedule_init_identification_after_representative_upload(archive)

        self.assertFalse(scheduled)
        schedule_mock.assert_not_called()

    @patch("caidapp.tasks.schedule_reid_identification_for_workgroup")
    @patch("caidapp.observation_embeddings.schedule_embeddings")
    def test_schedule_init_identification_uses_shared_timer(self, schedule_mock, schedule_reid_mock):
        """Route old initialization triggers through the refresh scheduler."""
        tasks.schedule_init_identification_for_workgroup(self.workgroup, delay_minutes=0)

        schedule_reid_mock.assert_not_called()
        schedule_mock.assert_called_once_with(self.workgroup.pk, delay_minutes=0)

    @patch("caidapp.tasks.schedule_reid_identification_for_workgroup")
    def test_failed_init_identification_does_not_schedule_reid(self, schedule_reid_mock):
        """Record initialization failure without scheduling identification afterward."""
        tasks.init_identification_on_success(
            {"status": "ERROR", "error": "Could not initialize."},
            workgroup_id=self.workgroup.id,
        )

        schedule_reid_mock.assert_not_called()
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_init_status, "ERROR")

    @patch("caidapp.tasks.schedule_init_identification_for_workgroup")
    @patch("caidapp.tasks.schedule_reid_identification_for_workgroup")
    def test_successful_init_records_initialized_model_after_completion(self, schedule_reid_mock, schedule_init_mock):
        """Record the successfully initialized model and then schedule identification."""
        tasks.init_identification_on_success(
            {"status": "DONE", "message": "Initialized."},
            workgroup_id=self.workgroup.id,
            identification_model_id=self.identification_model.id,
        )

        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_initialized_model, self.identification_model)
        schedule_reid_mock.assert_called_once()
        schedule_init_mock.assert_not_called()

    @patch("caidapp.tasks.schedule_init_identification_for_workgroup")
    @patch("caidapp.tasks.schedule_reid_identification_for_workgroup")
    def test_completed_stale_init_schedules_init_for_current_model(self, schedule_reid_mock, schedule_init_mock):
        """Reinitialize the currently selected model when a stale model's initialization finishes."""
        previous_model = self.identification_model
        current_model = models.IdentificationModel.objects.create(
            name="Current model",
            public=True,
            model_path="hf-hub:example/current-model",
        )
        self.workgroup.identification_model = current_model
        self.workgroup.save(update_fields=["identification_model"])

        tasks.init_identification_on_success(
            {"status": "DONE", "message": "Initialized."},
            workgroup_id=self.workgroup.id,
            identification_model_id=previous_model.id,
        )

        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_initialized_model, previous_model)
        schedule_reid_mock.assert_not_called()
        schedule_init_mock.assert_called_once()

    def test_dash_identities_keeps_init_enabled_without_representatives_when_idle(self):
        """Keep initialization available on an idle dashboard even with no representatives."""
        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("disabled", response.context["btn_styles"]["init_identification"]["class"])

    def test_dash_identities_disables_init_when_identification_is_running(self):
        """Disable initialization controls while identification is running."""
        self.workgroup.identification_reid_status = "Processing"
        self.workgroup.save(update_fields=["identification_reid_status"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertIn("disabled", response.context["btn_styles"]["init_identification"]["class"])

    def test_dash_identities_stop_controls_refresh_instead_of_scheduled_init(self):
        """Keep the legacy initialization status separate from the dashboard refresh controls."""
        self.workgroup.identification_init_status = "Scheduled"
        self.workgroup.identification_scheduled_init_task_id = "queued-init-task"
        self.workgroup.save(update_fields=["identification_init_status", "identification_scheduled_init_task_id"])

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse("caidapp:stop_init_identification"))
        self.assertContains(response, 'value="stop_refresh"')
        self.assertIn("disabled", response.context["btn_styles"]["init_identification"]["class"])

    def test_download_init_identification_csv_returns_latest_workgroup_csv(self):
        """Stream the latest workgroup initialization CSV as a download with its original contents."""
        csv_path = Path(settings.MEDIA_ROOT) / self.workgroup.name / "init_identification.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_bytes(b"image_path,mediafile_id\nfirst.webp,1\n")

        response = self.client.get(reverse("caidapp:download_init_identification_csv"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/csv")
        self.assertIn("attachment", response["Content-Disposition"])
        self.assertEqual(b"".join(response.streaming_content), b"image_path,mediafile_id\nfirst.webp,1\n")

    def test_download_init_identification_csv_is_admin_only(self):
        """Reject initialization CSV downloads after workgroup admin access is removed."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:download_init_identification_csv"))

        self.assertEqual(response.status_code, 405)

    def test_download_run_identification_csv_returns_latest_workgroup_csv(self):
        """Stream the latest workgroup identification-run CSV as a download."""
        reid_runs_dir = Path(settings.MEDIA_ROOT) / self.workgroup.name / "reid_runs"
        older_csv_path = reid_runs_dir / "20260625-120000" / "identification_metadata.csv"
        latest_csv_path = reid_runs_dir / "20260626-120000" / "identification_metadata.csv"
        older_csv_path.parent.mkdir(parents=True, exist_ok=True)
        latest_csv_path.parent.mkdir(parents=True, exist_ok=True)
        older_csv_path.write_bytes(b"image_path,mediafile_id\nold.webp,1\n")
        latest_csv_path.write_bytes(b"image_path,mediafile_id\nlatest.webp,2\n")

        response = self.client.get(reverse("caidapp:download_run_identification_csv"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/csv")
        self.assertIn("attachment", response["Content-Disposition"])
        self.assertEqual(b"".join(response.streaming_content), b"image_path,mediafile_id\nlatest.webp,2\n")

    def test_download_run_identification_csv_is_admin_only(self):
        """Reject identification-run CSV downloads after workgroup admin access is removed."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:download_run_identification_csv"))

        self.assertEqual(response.status_code, 405)

    def test_pre_identify_is_admin_only(self):
        """Reject pre-identification controls for a regular workgroup member."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.get(reverse("caidapp:pre_identify"))

        self.assertEqual(response.status_code, 405)

    def test_run_identification_on_unidentified_is_admin_only(self):
        """Reject rerunning unidentified media for a regular workgroup member."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.post(reverse("caidapp:run_identification_on_unidentified"))

        self.assertEqual(response.status_code, 405)

    def test_stop_init_identification_is_admin_only(self):
        """Reject stop controls for a regular workgroup member."""
        self.caiduser.workgroup_admin = False
        self.caiduser.save(update_fields=["workgroup_admin"])

        response = self.client.post(reverse("caidapp:stop_init_identification"))

        self.assertEqual(response.status_code, 405)

    @patch("caidapp.views.current_app.control.revoke")
    @patch("caidapp.views.tasks.run_identification_on_unidentified_for_workgroup")
    def test_do_suggestions_now_runs_batch_without_api_celery_worker(self, run_now_mock, revoke_mock):
        """Revoke a scheduled run and execute the immediate batch path without an API Celery worker."""
        self.workgroup.identification_reid_status = "Scheduled"
        self.workgroup.identification_scheduled_run_task_id = "scheduled-run-task"
        self.workgroup.identification_scheduled_run_eta = timezone.now() + timezone.timedelta(minutes=30)
        self.workgroup.save(
            update_fields=[
                "identification_reid_status",
                "identification_scheduled_run_task_id",
                "identification_scheduled_run_eta",
            ]
        )

        response = self.client.post(reverse("caidapp:run_identification_on_unidentified"))

        self.assertEqual(response.status_code, 302)
        revoke_mock.assert_called_once_with("scheduled-run-task", terminate=True)
        run_now_mock.assert_called_once()
        self.assertEqual(run_now_mock.call_args.args[0], self.workgroup.id)
        self.assertEqual(run_now_mock.call_args.kwargs["request"], response.wsgi_request)

    @patch("caidapp.views.AsyncResult")
    @patch("caidapp.views.current_app.control.revoke")
    @patch("caidapp.views.tasks.run_identification_on_unidentified_for_workgroup")
    def test_do_suggestions_now_does_not_duplicate_running_worker_task(
        self,
        run_now_mock,
        revoke_mock,
        async_result_mock,
    ):
        """Avoid revoking or duplicating an identification task that is already running."""
        async_result_mock.return_value.state = "PROGRESS"
        self.workgroup.identification_reid_status = "Processing"
        self.workgroup.identification_scheduled_run_task_id = "running-identify-task"
        self.workgroup.save(update_fields=["identification_reid_status", "identification_scheduled_run_task_id"])

        response = self.client.post(reverse("caidapp:run_identification_on_unidentified"))

        self.assertEqual(response.status_code, 302)
        async_result_mock.assert_called_once_with("running-identify-task")
        revoke_mock.assert_not_called()
        run_now_mock.assert_not_called()

    def test_dash_identities_counts_representatives_by_workgroup_default_taxon(self):
        """Count only representatives matching the workgroup's default identification taxon."""
        self.workgroup.check_taxon_before_identification = True
        self.workgroup.default_taxon_for_identification = TaxonFactory(name="Lynx lynx")
        self.workgroup.save(update_fields=["check_taxon_before_identification", "default_taxon_for_identification"])

        representative_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            taxon_for_identification=None,
        )
        representative_mediafile = MediaFileFactory(
            parent=representative_archive,
            with_identity=True,
            identity_is_representative=False,
        )
        AnimalObservationFactory(
            mediafile=representative_mediafile,
            identity=representative_mediafile.identity_from_observations,
            taxon=self.workgroup.default_taxon_for_identification,
            identity_is_representative=True,
        )

        response = self.client.get(reverse("caidapp:dash_identities"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["btn_styles"]["n_representative"], 1)
        self.assertEqual(self.workgroup.number_of_representative_media_files(), 1)

    @patch("caidapp.views.signature")
    @patch("caidapp.views._prepare_dataframe_for_identification")
    def test_train_identification_uses_base_model_weights_and_output_weights(
        self, prepare_dataframe_mock, signature_mock
    ):
        """Dispatch training with separate base architecture, initial checkpoint, and output checkpoint fields."""
        self.caiduser.workgroup_admin = True
        self.caiduser.save(update_fields=["workgroup_admin"])
        self.identification_model.model_path = "/models/base/source-checkpoint.pth"
        self.identification_model.base_model_path = "hf-hub:strakajk/LynxV4-MegaDescriptor-v2-T-256"
        self.identification_model.save(update_fields=["model_path", "base_model_path"])
        prepare_dataframe_mock.return_value = {
            "image_path": ["representative-1.jpg", "representative-2.jpg"],
            "class_id": [1, 1],
            "label": ["lynx-alpha", "lynx-alpha"],
        }
        signature_result = Mock()
        signature_mock.return_value = signature_result

        with tempfile.TemporaryDirectory() as media_root, override_settings(MEDIA_ROOT=media_root):
            response = self.client.post(
                reverse("caidapp:train_identification"),
                HTTP_REFERER=reverse("caidapp:dash_identities"),
            )

        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse("caidapp:dash_identities"))
        signature_mock.assert_called_once()
        payload = signature_mock.call_args.kwargs["kwargs"]["identification_model"]
        self.assertEqual(payload["base_model_source"], "hf-hub:strakajk/LynxV4-MegaDescriptor-v2-T-256")
        self.assertEqual(payload["initial_weights_path"], "/models/base/source-checkpoint.pth")
        self.assertTrue(payload["output_weights_path"].endswith(".pth"))
        self.assertNotIn("init_path", payload)
        self.assertNotIn("init_checkpoint_path", payload)
        self.assertNotIn("path", payload)
        self.assertNotIn("source_path", payload)
        signature_result.apply_async.assert_called_once()

    def test_mediafiles_representative_filter_uses_workgroup_default_taxon(self):
        """Apply the workgroup's default taxon to the representative media-file filter."""
        self.workgroup.check_taxon_before_identification = True
        self.workgroup.default_taxon_for_identification = TaxonFactory(name="Lynx lynx")
        self.workgroup.save(update_fields=["check_taxon_before_identification", "default_taxon_for_identification"])

        representative_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            taxon_for_identification=None,
        )
        representative_mediafile = MediaFileFactory(
            parent=representative_archive,
            with_identity=True,
            identity_is_representative=False,
            original_filename="representative.jpg",
        )
        AnimalObservationFactory(
            mediafile=representative_mediafile,
            identity=representative_mediafile.identity_from_observations,
            taxon=self.workgroup.default_taxon_for_identification,
            identity_is_representative=True,
        )
        mixed = MediaFileFactory(parent=representative_archive, original_filename="mixed-taxa.jpg")
        AnimalObservationFactory(
            mediafile=mixed,
            identity=representative_mediafile.identity_from_observations,
            identity_is_representative=True,
        )
        AnimalObservationFactory(mediafile=mixed, taxon=self.workgroup.default_taxon_for_identification)

        response = self.client.get(reverse("caidapp:media_files"), {"identity_is_representative": "true"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "representative.jpg")
        self.assertNotContains(response, "mixed-taxa.jpg")

    def test_representative_mediafiles_url_redirects_to_mediafiles_filter(self):
        """Redirect the legacy representative URL to the equivalent media-file filter."""
        response = self.client.get(reverse("caidapp:representative_mediafiles"))

        self.assertRedirects(
            response,
            f"{reverse('caidapp:media_files')}?identity_is_representative=true",
            fetch_redirect_response=False,
        )

    def test_toggle_identity_representative_updates_observation_flag(self):
        """Toggle the representative flag on a media file's single observation."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Alpha")
        mediafile = MediaFileFactory(parent=archive, identity=None, identity_is_representative=False)
        observation = AnimalObservationFactory(
            mediafile=mediafile,
            identity=identity,
            identity_is_representative=False,
        )

        response = self.client.post(reverse("caidapp:toggle_identity_representative", args=[mediafile.id]))

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["representative"])
        observation.refresh_from_db()
        self.assertTrue(observation.identity_is_representative)

    def test_toggle_identity_representative_rejects_multiple_observations(self):
        """Reject an ambiguous representative toggle when a media file has multiple observations."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup, name="Alpha")
        mediafile = MediaFileFactory(parent=archive)
        first = AnimalObservationFactory(mediafile=mediafile, identity=identity)
        second = AnimalObservationFactory(mediafile=mediafile, identity=identity)

        response = self.client.post(reverse("caidapp:toggle_identity_representative", args=[mediafile.id]))

        self.assertEqual(response.status_code, 400)
        first.refresh_from_db()
        second.refresh_from_db()
        self.assertFalse(first.identity_is_representative)
        self.assertFalse(second.identity_is_representative)

    @patch("caidapp.views.run_identification_bulk")
    def test_bulk_rerun_processes_identification_uploads_with_missing_identity_regardless_of_status(
        self, run_identification_bulk_mock
    ):
        """Rerun eligible uploads with missing identities regardless of their previous identification status."""
        run_identification_bulk_mock.return_value = True

        archive_ready = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            identification_status="C",
        )
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive_ready, identity=None))
        archive_ready_two = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            identification_status="IR",
        )
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive_ready_two, identity=None))

        archive_with_identity = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            identification_status="IR",
        )
        MediaFileFactory(parent=archive_with_identity, with_identity=True)

        archive_importing = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=False,
            identification_status="IR",
        )
        MediaFileFactory(parent=archive_importing, identity=None)

        archive_outside_identification = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=False,
            import_finished=True,
            identification_status="IR",
        )
        MediaFileFactory(parent=archive_outside_identification, identity=None)

        tasks.run_identification_on_unidentified_for_workgroup(self.workgroup.id)

        run_identification_bulk_mock.assert_called_once()
        called_workgroup = run_identification_bulk_mock.call_args.args[0]
        called_archives = run_identification_bulk_mock.call_args.kwargs["uploaded_archives"]
        self.assertEqual(called_workgroup.id, self.workgroup.id)
        self.assertEqual({archive.id for archive in called_archives}, {archive_ready.id, archive_ready_two.id})

    @patch("caidapp.tasks.signature")
    @patch("caidapp.views._prepare_dataframe_for_identification")
    def test_run_identification_bulk_dispatches_one_job_for_multiple_uploads(
        self,
        prepare_dataframe_mock,
        signature_mock,
    ):
        """Dispatch one identification task for several uploads with model weights and shared callback scope."""
        archive_one = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            identification_status="IR",
        )
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive_one, identity=None))
        archive_two = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            identification_status="C",
        )
        AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive_two, identity=None))
        prepare_dataframe_mock.return_value = {
            "image_path": ["one.jpg", "two.jpg"],
            "class_id": [1, 2],
            "label": ["one", "two"],
        }
        self.identification_model.model_path = "/tmp/reid-weights.pth"
        self.identification_model.base_model_path = "hf-hub:BVRA/MegaDescriptor-T-224"
        self.identification_model.save(update_fields=["model_path", "base_model_path"])

        signature_result = Mock()
        signature_mock.return_value = signature_result
        identify_task = Mock()
        identify_task.id = "bulk-identify-task-1"
        signature_result.apply_async.return_value = identify_task

        status_ok = views.run_identification_bulk(self.workgroup)

        self.assertTrue(status_ok)
        signature_mock.assert_called_once()
        self.assertEqual(signature_mock.call_args.args[0], tasks.prepare_shared_identification.name)
        self.assertEqual(signature_mock.call_args.kwargs["kwargs"]["operation"], "identify")
        bulk_kwargs = signature_mock.call_args.kwargs["kwargs"]
        self.assertEqual(bulk_kwargs["organization_id"], self.workgroup.id)
        self.assertNotIn("uploaded_archive_id", bulk_kwargs)
        self.assertEqual(bulk_kwargs["identification_model"]["model_source"], "hf-hub:BVRA/MegaDescriptor-T-224")
        self.assertEqual(bulk_kwargs["identification_model"]["weights_path"], "/tmp/reid-weights.pth")
        self.assertNotIn("path", bulk_kwargs["identification_model"])
        signature_result.apply_async.assert_called_once()
        callback_kwargs = signature_result.apply_async.call_args.kwargs["link"].kwargs
        self.assertEqual(set(callback_kwargs["uploaded_archive_ids"]), {archive_one.id, archive_two.id})
        archive_one.refresh_from_db()
        archive_two.refresh_from_db()
        self.workgroup.refresh_from_db()
        self.assertEqual(archive_one.identification_status, "IAIP")
        self.assertEqual(archive_two.identification_status, "IAIP")
        self.assertEqual(self.workgroup.identification_reid_status, "Processing")
        self.assertEqual(self.workgroup.identification_scheduled_run_task_id, identify_task.id)
        self.assertIn("Running identification for 2 uploads", self.workgroup.identification_reid_message)

    @patch("caidapp.tasks.signature")
    @patch("caidapp.views._prepare_dataframe_for_identification")
    def test_run_identification_keeps_existing_queue_until_worker_success(
        self,
        prepare_dataframe_mock,
        signature_mock,
    ):
        """Retain existing review queue entries and suggestions until replacement worker results succeed."""
        archive = UploadedArchiveFactory(
            owner=self.caiduser,
            is_for_identification=True,
            import_finished=True,
            identification_status="IAID",
        )
        mediafile = MediaFileFactory(parent=archive, identity=None)
        prepare_dataframe_mock.return_value = {
            "image_path": ["image.jpg"],
            "class_id": [1],
            "label": ["unknown"],
        }

        queue_item = models.MediafilesForIdentification.objects.create(
            observation=AnimalObservationFactory(mediafile=mediafile)
        )
        models.MediafileIdentificationSuggestion.objects.create(
            for_identification=queue_item,
            mediafile=mediafile,
            name="old suggestion",
            score=0.4,
        )
        (Path(settings.MEDIA_ROOT) / archive.outputdir).mkdir(parents=True, exist_ok=True)

        signature_result = Mock()
        signature_mock.return_value = signature_result
        identify_task = Mock()
        identify_task.id = "rerun-identify-task-1"
        signature_result.apply_async.return_value = identify_task

        status_ok = views.run_identification(archive, workgroup=self.workgroup)

        self.assertTrue(status_ok)
        self.assertEqual(signature_mock.call_args.args[0], tasks.prepare_shared_identification.name)
        self.assertEqual(signature_mock.call_args.kwargs["kwargs"]["operation"], "identify")
        self.assertTrue(models.MediafilesForIdentification.objects.filter(id=queue_item.id).exists())
        self.assertEqual(
            models.MediafileIdentificationSuggestion.objects.filter(for_identification=queue_item).count(),
            1,
        )
        signature_result.apply_async.assert_called_once()

    def test_identify_callback_only_replaces_submitted_observation(self):
        """A callback uses its original input version and preserves reviews for other boxes."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(parent=archive)
        target = AnimalObservationFactory(mediafile=mediafile)
        sibling = AnimalObservationFactory(mediafile=mediafile)
        stale = AnimalObservationFactory(mediafile=mediafile)
        items = {
            observation.pk: models.MediafilesForIdentification.objects.create(observation=observation)
            for observation in (target, sibling, stale)
        }
        output_dir = Path(settings.MEDIA_ROOT) / archive.outputdir
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = output_dir / "inputs.csv"
        manifest.write_text(
            "observation_id,input_version\n"
            + "".join(f"{o.pk},{tasks.input_version(o, mediafile)}\n" for o in (target, stale)),
            encoding="utf-8",
        )
        stale.bbox_x_center = 0.4
        stale.save(update_fields=["bbox_x_center"])
        output = output_dir / "result.json"
        output.write_text(
            json.dumps(
                {
                    "mediafile_ids": [mediafile.pk, mediafile.pk],
                    "observation_ids": [target.pk, stale.pk],
                    **{
                        key: [[], []]
                        for key in ("pred_image_paths", "pred_class_ids", "pred_labels", "scores", "keypoints")
                    },
                }
            ),
            encoding="utf-8",
        )
        tasks.identify_on_success.run(
            {"status": "DONE", "output_json_file": str(output)},
            uploaded_archive_id=archive.id,
            input_metadata_file=str(manifest),
            model_version=tasks.model_version(self.identification_model),
        )
        queryset = models.MediafilesForIdentification.objects
        self.assertFalse(queryset.filter(pk=items[target.pk].pk).exists())
        self.assertTrue(queryset.filter(pk=items[sibling.pk].pk).exists())
        self.assertFalse(queryset.filter(observation=stale).exists())

    def test_identify_callback_ignores_output_from_before_embedding_reset(self):
        """The result of an earlier matcher run cannot restore deleted suggestions."""
        from caidapp.observation_embeddings import reset_workgroup_embeddings

        reset_workgroup_embeddings(self.workgroup.pk)
        options = {
            "input_metadata_file": "old-input.csv",
            "model_version": tasks.model_version(self.identification_model),
            "embedding_generation": 0,
        }
        self.assertIsNone(tasks._store_identification_results({}, self.workgroup, [], options, None))

    @override_settings(IDENTITY_MANUAL_CONFIRMATION_THRESHOLD=0.5)
    def test_regenerated_reviews_keep_two_boxes_separate_and_ignore_duplicate_callback(self):
        """Regeneration stages high scores for review and applies a run only once."""
        archive = UploadedArchiveFactory(owner=self.caiduser, is_for_identification=True)
        mediafile = MediaFileFactory(parent=archive)
        first = AnimalObservationFactory(mediafile=mediafile)
        second = AnimalObservationFactory(mediafile=mediafile)
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup)
        reference = MediaFileFactory(parent=archive, image_file="images/review-reference.jpg")
        reference_observation = AnimalObservationFactory(
            mediafile=reference, identity=identity, identity_is_representative=True
        )
        output_dir = Path(settings.MEDIA_ROOT) / archive.outputdir
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = output_dir / "review-inputs.csv"
        manifest.write_text(
            "observation_id,input_version\n"
            + "".join(f"{o.pk},{tasks.input_version(o, mediafile)}\n" for o in (first, second)),
            encoding="utf-8",
        )
        run = models.IdentificationRunStatistic.objects.create(operation="identify", workgroup=self.workgroup)
        data = {
            "mediafile_ids": [mediafile.pk, mediafile.pk],
            "observation_ids": [first.pk, second.pk],
            "pred_image_paths": [[reference.image_file.path]] * 2,
            "pred_observation_ids": [[reference_observation.pk]] * 2,
            "pred_reference_versions": [[tasks.input_version(reference_observation, reference)]] * 2,
            "query_masked_path": [mediafile.image_file.path] * 2,
            "pred_masked_paths": [[reference.image_file.path]] * 2,
            "pred_class_ids": [[identity.pk]] * 2,
            "pred_labels": [[identity.name]] * 2,
            "scores": [[0.9], [0.8]],
            "keypoints": [[], []],
        }
        options = {
            "input_metadata_file": str(manifest),
            "model_version": tasks.model_version(self.identification_model),
        }
        self.assertEqual(
            tasks._store_identification_results(data, self.workgroup, [archive.pk], options, run.pk), {archive.pk: 2}
        )
        first_review = models.MediafilesForIdentification.objects.get(observation=first)
        second_review = models.MediafilesForIdentification.objects.get(observation=second)
        self.assertEqual(first_review.top_mediafiles.get().score, 0.9)
        self.assertEqual(second_review.top_mediafiles.get().reference_observation_id, reference_observation.pk)
        self.assertFalse(mediafile.observations.filter(identity__isnull=False).exists())
        first_review.delete()
        self.assertIsNone(tasks._store_identification_results(data, self.workgroup, [archive.pk], options, run.pk))
        self.assertFalse(models.MediafilesForIdentification.objects.filter(observation=first).exists())
        self.assertTrue(models.MediafilesForIdentification.objects.filter(pk=second_review.pk).exists())

    @patch("caidapp.views.current_app.control.revoke")
    def test_stop_init_identification_revokes_running_reid_task(self, revoke_mock):
        """Revoke a running identification task and reset its workgroup scheduling state."""
        self.workgroup.identification_reid_status = "Processing"
        self.workgroup.identification_scheduled_run_task_id = "reid-task-123"
        self.workgroup.save()

        response = self.client.post(
            reverse("caidapp:stop_init_identification"),
            HTTP_REFERER=reverse("caidapp:dash_identities"),
        )

        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse("caidapp:dash_identities"))
        revoke_mock.assert_called_once_with("reid-task-123", terminate=True)
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_reid_status, "Not initiated")
        self.assertIsNone(self.workgroup.identification_scheduled_run_task_id)
        self.assertIn("stopped manually", self.workgroup.identification_reid_message)

    @patch("caidapp.views.signature")
    def test_identification_is_blocked_until_selected_model_is_initialized(self, signature_mock):
        """Block identification dispatch until the selected model has been initialized."""
        new_model = models.IdentificationModel.objects.create(
            name="Selected model",
            public=True,
            model_path="hf-hub:example/selected-model",
        )
        self.workgroup.identification_model = new_model
        self.workgroup.save(update_fields=["identification_model"])

        started = views.run_identification_bulk(self.workgroup, uploaded_archives=[])

        self.assertFalse(started)
        signature_mock.assert_not_called()

    @patch("caidapp.views.run_identification_bulk")
    def test_scheduled_identification_waits_for_selected_model_initialization(self, run_bulk_mock):
        """Leave scheduled identification waiting and clear its task ID while model initialization is missing."""
        new_model = models.IdentificationModel.objects.create(
            name="Selected model",
            public=True,
            model_path="hf-hub:example/selected-model",
        )
        self.workgroup.identification_model = new_model
        self.workgroup.identification_reid_status = "Scheduled"
        self.workgroup.identification_scheduled_run_task_id = "scheduled-identification"
        self.workgroup.save(
            update_fields=[
                "identification_model",
                "identification_reid_status",
                "identification_scheduled_run_task_id",
            ]
        )

        started = tasks.run_identification_on_unidentified_for_workgroup(self.workgroup.id)

        self.assertFalse(started)
        run_bulk_mock.assert_not_called()
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_reid_status, "Not initiated")
        self.assertIsNone(self.workgroup.identification_scheduled_run_task_id)
        self.assertIn("Waiting for initialization", self.workgroup.identification_reid_message)

    @patch("caidapp.observation_embedding_signals.schedule_embeddings")
    def test_changing_workgroup_model_schedules_refresh_after_commit(self, schedule_mock):
        """Schedule the refresh after committing a change to the workgroup's selected model."""
        new_model = models.IdentificationModel.objects.create(
            name="New model",
            public=True,
            model_path="hf-hub:example/new-model",
        )
        data = {
            "name": self.workgroup.name,
            "default_taxon_for_identification": self.workgroup.default_taxon_for_identification_id,
            "sequence_time_limit": self.workgroup.sequence_time_limit,
            "identity_code_regex": self.workgroup.identity_code_regex,
            "identity_merge_distinguishing_regex": self.workgroup.identity_merge_distinguishing_regex,
            "identification_model": new_model.id,
            "detection_model_path": self.workgroup.detection_model_path,
            "detection_model_architecture": self.workgroup.detection_model_architecture,
        }

        with self.captureOnCommitCallbacks(execute=True):
            response = self.client.post(
                reverse("caidapp:workgroup-update", args=[self.workgroup.id]),
                data,
            )

        self.assertEqual(response.status_code, 302)
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_model, new_model)
        schedule_mock.assert_called_once_with(self.workgroup.pk)

    @patch("caidapp.views.current_app.control.revoke")
    def test_stop_init_identification_revokes_running_init_task(self, revoke_mock):
        """Revoke a running initialization task and reset its workgroup scheduling state."""
        self.workgroup.identification_init_status = "Processing"
        self.workgroup.identification_scheduled_init_task_id = "init-task-456"
        self.workgroup.save()

        response = self.client.post(reverse("caidapp:stop_init_identification"))

        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse("caidapp:dash_identities"))
        revoke_mock.assert_called_once_with("init-task-456", terminate=True)
        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_init_status, "Not initiated")
        self.assertIsNone(self.workgroup.identification_scheduled_init_task_id)
        self.assertIn("stopped manually", self.workgroup.identification_init_message)

    @patch("caidapp.tasks.signature")
    @patch("caidapp.tasks._prepare_dataframe_for_identification")
    def test_init_identification_stores_running_worker_task_id(
        self,
        prepare_dataframe_mock,
        signature_mock,
    ):
        """Persist the initialization worker task ID and dispatch separate model source and weights fields."""
        representative_archive = UploadedArchiveFactory(
            owner=self.caiduser, is_for_identification=True, import_finished=True
        )
        MediaFileFactory(
            parent=representative_archive,
            with_identity=True,
            identity_is_representative=True,
        )
        prepare_dataframe_mock.return_value = {
            "image_path": ["representative.jpg"],
            "class_id": [1],
            "label": ["known"],
        }
        self.identification_model.model_path = "/tmp/test-model.pth"
        self.identification_model.base_model_path = "hf-hub:BVRA/MegaDescriptor-T-224"
        self.identification_model.save(update_fields=["model_path", "base_model_path"])

        signature_result = Mock()
        signature_mock.return_value = signature_result
        worker_task = Mock()
        worker_task.id = "init-worker-task-1"
        signature_result.apply_async.return_value = worker_task

        tasks.init_identification(self.workgroup.id)

        self.workgroup.refresh_from_db()
        self.assertEqual(self.workgroup.identification_init_status, "Processing")
        self.assertEqual(self.workgroup.identification_scheduled_init_task_id, worker_task.id)
        self.assertIsNone(self.workgroup.identification_scheduled_init_eta)
        self.assertEqual(signature_mock.call_args.args[0], tasks.prepare_shared_identification.name)
        self.assertEqual(signature_mock.call_args.kwargs["kwargs"]["operation"], "init")
        payload = signature_mock.call_args.kwargs["kwargs"]["identification_model"]
        self.assertEqual(payload["model_source"], "hf-hub:BVRA/MegaDescriptor-T-224")
        self.assertEqual(payload["weights_path"], "/tmp/test-model.pth")
        self.assertNotIn("path", payload)

    # def test_create_workstation(self):
    #     url = reverse("workstation-create")
    #     data = {
    #         "name": "TestWS",
    #         "description": "Workstation description",
    #         "group": self.group.pk,
    #         # "takt_time_seconds": 12.5,
    #     }
    #
    #     response = self.client.post(url, data)
    #
    #     # CreateView typicky přesměruje po success
    #     self.assertEqual(response.status_code, 302)
    #
    #     # ověř, že objekt je v DB
    #     ws = Workstation.objects.get(name="TestWS")
    #     self.assertEqual(ws.group, self.group)
    #     # self.assertEqual(ws.takt_time_seconds, 12.5)
    #
    #
    # def test_create_workstation_for_this_ip(self):
    #     url = reverse("workstation-create") + "?this_ip=True"
    #     data = {
    #         "name": "TestWS3",
    #         "description": "Workstation description",
    #         "group": self.group.pk,
    #         # "takt_time_seconds": 12.5,
    #     }
    #
    #     response = self.client.post(url, data)
    #
    #     # CreateView typicky přesměruje po success
    #     self.assertEqual(response.status_code, 302)
    #
    #     # ověř, že objekt je v DB
    #     ws = Workstation.objects.get(name="TestWS3")
    #     logger.debug(f"Workstation created with IP: {ws.ip_address}")
    #     self.assertEqual(ws.group, self.group)
    #     # self.assertEqual(ws.takt_time_seconds, 12.5)
