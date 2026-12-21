import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from caidapp import tasks
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    LocalityFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)
from caidapp.models import Album, MediafileIdentificationSuggestion
from django.conf import settings
from django.db import connection
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone
from PIL import Image


def _write_test_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), color="blue").save(path, format="PNG")


class MediaFileLocationFallbackTest(TestCase):
    def setUp(self):
        """Create a workgroup admin for location and identification metadata tests."""
        self.caiduser = CaidUserFactory(admin=True)

    def test_effective_location_prefers_mediafile_location(self):
        """Prefer coordinates stored directly on the media file over locality coordinates."""
        locality = LocalityFactory(owner=self.caiduser, location="50.1,14.4")
        mediafile = MediaFileFactory(parent__owner=self.caiduser, locality=locality, location="49.9,14.2")

        self.assertEqual(str(mediafile.effective_location), "49.9,14.2")
        self.assertEqual(mediafile.effective_location_source, "mediafile")

    def test_effective_location_falls_back_to_locality(self):
        """Use locality coordinates when the media file has no location of its own."""
        locality = LocalityFactory(owner=self.caiduser, location="50.1,14.4")
        mediafile = MediaFileFactory(parent__owner=self.caiduser, locality=locality, location=None)

        self.assertEqual(str(mediafile.effective_location), "50.1,14.4")
        self.assertEqual(mediafile.effective_location_source, "locality")

    def test_prepare_dataframe_for_identification_uses_effective_location(self):
        """Export the effective media-file coordinates to the identification dataframe."""
        locality = LocalityFactory(owner=self.caiduser, location="50.1,14.4")
        mediafile = MediaFileFactory(parent__owner=self.caiduser, locality=locality, location="49.9,14.2")

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(csv_data["locality_coordinates"][0], "49.9,14.2")

    def test_prepare_dataframe_for_identification_uses_static_thumbnail_for_video(self):
        """Use a video's static thumbnail as the identification image source."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        static_thumbnail_relpath = "output/test-video/static_thumbnails/clip.webp"
        static_thumbnail_path = Path(settings.MEDIA_ROOT) / static_thumbnail_relpath
        _write_test_image(static_thumbnail_path)
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="video",
            image_file="output/test-video/videos/clip.mp4",
            static_thumbnail=static_thumbnail_relpath,
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(
            csv_data["image_path"][0],
            str(static_thumbnail_path),
        )

    def test_prepare_dataframe_for_identification_prefers_selected_video_frame(self):
        """Prefer the selected video frame over the static thumbnail for identification."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        selected_frame_relpath = "output/test-video/images/clip.jpg"
        selected_frame_path = Path(settings.MEDIA_ROOT) / selected_frame_relpath
        static_thumbnail_relpath = "output/test-video/static_thumbnails/clip.webp"
        static_thumbnail_path = Path(settings.MEDIA_ROOT) / static_thumbnail_relpath
        _write_test_image(selected_frame_path)
        _write_test_image(static_thumbnail_path)
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="video",
            image_file=selected_frame_relpath,
            static_thumbnail=static_thumbnail_relpath,
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(csv_data["image_path"][0], str(selected_frame_path))

    def test_prepare_dataframe_for_identification_falls_back_to_static_thumbnail_for_missing_image(self):
        """Fall back to a static thumbnail when the primary image source is missing."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        static_thumbnail_relpath = "output/test-image/static_thumbnails/first.webp"
        static_thumbnail_path = Path(settings.MEDIA_ROOT) / static_thumbnail_relpath
        _write_test_image(static_thumbnail_path)
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="image",
            mediafile="output/test-image/images/missing-original.jpg",
            image_file="output/test-image/images/missing.webp",
            static_thumbnail=static_thumbnail_relpath,
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(csv_data["image_path"][0], str(static_thumbnail_path))

    def test_prepare_dataframe_for_identification_skips_unreadable_image_source(self):
        """Omit unreadable image sources from identification input rows."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        image_relpath = "output/test-image/images/broken.webp"
        image_path = Path(settings.MEDIA_ROOT) / image_relpath
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"not an image")
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="image",
            mediafile="output/test-image/images/missing-original.jpg",
            image_file=image_relpath,
            static_thumbnail="output/test-image/static_thumbnails/missing.webp",
            preview="output/test-image/previews/missing.webp",
            thumbnail="output/test-image/thumbnails/missing.webp",
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(csv_data["image_path"], [])
        self.assertEqual(csv_data["mediafile_id"], [])

    def test_prepare_dataframe_for_identification_skips_mediafile_with_missing_image_sources(self):
        """Omit media files with no available image variants from identification input rows."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(
            parent=archive,
            media_type="image",
            mediafile="output/test-image/images/missing-original.jpg",
            image_file="output/test-image/images/missing.webp",
            static_thumbnail="output/test-image/static_thumbnails/missing.webp",
            preview="output/test-image/previews/missing.webp",
            thumbnail="output/test-image/thumbnails/missing.webp",
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(csv_data["image_path"], [])
        self.assertEqual(csv_data["mediafile_id"], [])

    def test_prepare_dataframe_for_identification_uses_representative_observation_identity(self):
        """Take identification class labels from the representative observation's identity."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Observed identity")
        mediafile = MediaFileFactory(
            parent=archive,
            identity=None,
            identity_is_representative=False,
        )
        AnimalObservationFactory(
            mediafile=mediafile,
            identity=identity,
            identity_is_representative=True,
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(csv_data["class_id"][0], identity.id)
        self.assertEqual(csv_data["label"][0], identity.name)

    def test_prepare_dataframe_for_identification_exports_observation_row_and_current_bbox(self):
        """Export the selected observation's current bbox and labels instead of stale detector metadata."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        taxon = TaxonFactory()
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup, name="Observed identity")
        mediafile = MediaFileFactory(
            parent=archive,
            metadata_json={"detection_results": [{"bbox": [1, 2, 3, 4], "orientation": "old"}]},
        )
        observation = AnimalObservationFactory(
            mediafile=mediafile,
            taxon=taxon,
            identity=identity,
            bbox_x_center=0.5,
            bbox_y_center=0.5,
            bbox_width=0.2,
            bbox_height=0.4,
            orientation="R",
        )

        csv_data = tasks._prepare_dataframe_for_identification([mediafile])

        self.assertEqual(len(csv_data["image_path"]), 1)
        self.assertEqual(csv_data["observation_id"][0], observation.id)
        self.assertEqual(csv_data["taxon_id"][0], taxon.id)
        self.assertEqual(csv_data["taxon"][0], taxon.name)
        self.assertEqual(csv_data["class_id"][0], identity.id)
        self.assertEqual(csv_data["label"][0], identity.name)
        self.assertEqual(csv_data["bbox_cx"][0], 0.5)
        self.assertEqual(csv_data["bbox_cy"][0], 0.5)
        self.assertEqual(csv_data["bbox_w"][0], 0.2)
        self.assertEqual(csv_data["bbox_h"][0], 0.4)
        self.assertEqual(csv_data["orientation"][0], "R")
        detection_results = json.loads(csv_data["detection_results"][0])
        with Image.open(csv_data["image_path"][0]) as image:
            width, height = image.size
        expected_bbox = list(observation.get_bbox_xyxy(width, height))
        self.assertEqual(detection_results[0]["orientation"], "R")
        self.assertEqual(detection_results[0]["bbox"], expected_bbox)
        self.assertNotEqual(detection_results[0]["bbox"], [1, 2, 3, 4])

    def test_prepare_dataframe_for_identification_filters_observations_by_taxon(self):
        """Restrict exported identification observations to the requested taxon."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        mediafile = MediaFileFactory(parent=archive)
        matching = AnimalObservationFactory(mediafile=mediafile)
        AnimalObservationFactory(mediafile=mediafile)

        csv_data = tasks._prepare_dataframe_for_identification([mediafile], observation_taxon=matching.taxon)

        self.assertEqual(csv_data["observation_id"], [matching.id])

    @override_settings(IDENTITY_MANUAL_CONFIRMATION_THRESHOLD=0.5)
    def test_shared_identification_uses_exact_reference_bbox_and_requires_review(self):
        """Use the worker's reference observation ID even if several boxes share a source."""
        archive = UploadedArchiveFactory(owner=self.caiduser)
        target = AnimalObservationFactory(mediafile=MediaFileFactory(parent=archive))
        reference_media = MediaFileFactory(parent=archive)
        identity = IndividualIdentityFactory(owner_workgroup=self.caiduser.workgroup)
        AnimalObservationFactory(mediafile=reference_media, identity=identity, identity_is_representative=True)
        match = AnimalObservationFactory(mediafile=reference_media, identity=identity, identity_is_representative=True)
        root = Path(settings.MEDIA_ROOT)
        data = {
            "observation_ids": [target.pk],
            "pred_class_ids": [[identity.pk]],
            "pred_labels": [[identity.name]],
            "pred_image_paths": [["same-source.jpg"]],
            "pred_observation_ids": [[match.pk]],
            "pred_reference_versions": [[tasks.input_version(match, reference_media)]],
            "query_masked_path": [str(root / "query.png")],
            "pred_masked_paths": [[str(root / "match.png")]],
            "scores": [[0.9]],
            "keypoints": [[]],
        }
        media = target.mediafile
        tasks._prepare_mediafile_for_identification(
            data,
            0,
            media.pk,
            {target.pk: tasks.input_version(target, media)},
            {},
            [archive.pk],
            self.caiduser.workgroup_id,
        )
        suggestion = MediafileIdentificationSuggestion.objects.get(for_identification__observation=target)
        self.assertEqual(suggestion.reference_observation_id, match.pk)
        self.assertEqual(suggestion.feature_images, ["query.png", "match.png"])
        target.refresh_from_db()
        self.assertIsNone(target.identity_id)

    def test_create_dataframe_from_mediafiles_exports_identity_codes_and_effective_location(self):
        """Export identity codes, effective coordinates, locality coordinates, and original paths."""
        locality = LocalityFactory(owner=self.caiduser, location="50.1,14.4")
        identity = IndividualIdentityFactory(
            owner_workgroup=self.caiduser.workgroup,
            name="Charles",
            code="B75",
            juv_code="J12",
        )
        mediafile = MediaFileFactory(
            parent__owner=self.caiduser,
            locality=locality,
            location="49.9,14.2",
            original_filename="Brdy/Charles/first.jpg",
        )
        AnimalObservationFactory(mediafile=mediafile, identity=identity)

        df = tasks.create_dataframe_from_mediafiles([mediafile])

        self.assertEqual(df.loc[0, "unique_name"], "Charles")
        self.assertEqual(df.loc[0, "code"], "B75")
        self.assertEqual(df.loc[0, "juv_code"], "J12")
        self.assertEqual(df.loc[0, "latitude"], "49.9")
        self.assertEqual(df.loc[0, "longitude"], "14.2")
        self.assertEqual(df.loc[0, "locality coordinates"], "50.1,14.4")
        self.assertEqual(df.loc[0, "original_path"], "Brdy/Charles/first.jpg")

    def test_create_dataframe_from_mediafiles_falls_back_to_locality_location(self):
        """Export locality coordinates when media-file coordinates are absent."""
        locality = LocalityFactory(owner=self.caiduser, location="50.1,14.4")
        mediafile = MediaFileFactory(parent__owner=self.caiduser, locality=locality, location=None)

        df = tasks.create_dataframe_from_mediafiles([mediafile])

        self.assertEqual(df.loc[0, "latitude"], "50.1")
        self.assertEqual(df.loc[0, "longitude"], "14.4")

    def test_create_dataframe_from_mediafiles_does_not_export_stale_unique_name_from_metadata_json(self):
        """Omit stale identity names from metadata when no current observation identity supplies one."""
        mediafile = MediaFileFactory(
            parent__owner=self.caiduser,
            identity=None,
            metadata_json={
                "predicted_category": "Lynx",
                "unique_name": "Lenka_0b550fe649092e358b34f12705fc7c7c8b72cff50b87299fd0b46226f8b2b18.jpg",
            },
        )

        df = tasks.create_dataframe_from_mediafiles([mediafile])

        self.assertNotIn("unique_name", df.columns)


class UploadedArchiveLocalityCompatibilityTest(TestCase):
    def setUp(self):
        """Create an archive owner for legacy locality compatibility tests."""
        self.caiduser = CaidUserFactory(admin=True)

    def test_uploaded_archive_localities_are_derived_from_mediafiles(self):
        """Derive archive locality summaries from its media files in name order."""
        uploaded_archive = UploadedArchiveFactory(owner=self.caiduser)
        locality_a = LocalityFactory(owner=self.caiduser, name="Xandovice")
        locality_b = LocalityFactory(owner=self.caiduser, name="Ypovice")
        MediaFileFactory(parent=uploaded_archive, locality=locality_b)
        MediaFileFactory(parent=uploaded_archive, locality=locality_a)

        self.assertEqual(
            list(uploaded_archive.localities().values_list("name", flat=True)),
            ["Xandovice", "Ypovice"],
        )
        self.assertEqual(uploaded_archive.locality.name, "Xandovice")
        self.assertEqual(uploaded_archive.localities_display, "Xandovice, Ypovice")

    def test_uploaded_archive_locality_falls_back_to_legacy_field(self):
        """Use the legacy archive locality when no media-file locality is available."""
        locality = LocalityFactory(owner=self.caiduser, name="Legacy Place")
        uploaded_archive = UploadedArchiveFactory(owner=self.caiduser, locality_at_upload_object=locality)

        self.assertEqual(uploaded_archive.locality, locality)
        self.assertEqual(
            list(uploaded_archive.localities().values_list("name", flat=True)),
            ["Legacy Place"],
        )


class LocalityCoverTest(TestCase):
    def setUp(self):
        """Create an owner for locality cover selection tests."""
        self.caiduser = CaidUserFactory(admin=True)

    def test_locality_save_and_cancel_keep_catalog_context(self):
        """Return to the filtered list without accepting an external destination."""
        self.client.force_login(self.caiduser.user)
        locality = LocalityFactory(owner=self.caiduser)
        edit = reverse("caidapp:update_locality", args=[locality.pk])
        catalog = reverse("caidapp:localities")
        target = catalog + "?view=list&search=field&page=2"
        response = self.client.get(edit, {"next": target})
        self.assertEqual(response.context["cancel_button_url"], target)
        response = self.client.post(edit, {"name": "Field", "next": target})
        self.assertRedirects(response, target, fetch_redirect_response=False)
        response = self.client.post(edit, {"name": "Field", "next": "https://example.org/"})
        self.assertRedirects(response, catalog, fetch_redirect_response=False)

    def test_collection_queries_do_not_grow_per_card(self):
        """Counts and fallback previews should cost the same for one or several cards."""
        self.client.force_login(self.caiduser.user)

        def add_collection():
            locality = LocalityFactory(owner=self.caiduser)
            archive = UploadedArchiveFactory(owner=self.caiduser, locality_at_upload_object=locality)
            album = Album.objects.create(owner=self.caiduser, name=locality.name)
            album.mediafiles.add(MediaFileFactory(parent=archive, locality=locality, static_thumbnail="cover.webp"))

        def query_count(url):
            with CaptureQueriesContext(connection) as queries:
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
            return len(queries)

        add_collection()
        pages = [reverse("caidapp:localities"), reverse("caidapp:albums")]
        for url in pages:
            self.client.get(url)
        baseline = [query_count(url) for url in pages]
        for _ in range(4):
            add_collection()
        self.assertEqual([query_count(url) for url in pages], baseline)
        for locality in self.client.get(pages[0]).context["localities"]:
            self.assertEqual((locality.mediafile_count, locality.check_count), (1, 1))

    def test_cover_falls_back_to_first_mediafile(self):
        """Choose the first available locality media file as its cover."""
        locality = LocalityFactory(owner=self.caiduser, name="Cover Meadow")
        self.assertIsNone(locality.cover)

        first_mediafile = MediaFileFactory(parent__owner=self.caiduser, locality=locality)

        self.assertEqual(locality.cover, first_mediafile)

    def test_collection_pages_render_missing_and_available_previews(self):
        """Skip files without previews and show a placeholder until a preview exists."""
        self.client.force_login(self.caiduser.user)
        locality = LocalityFactory(owner=self.caiduser)
        album = Album.objects.create(owner=self.caiduser, name="Meadow", created_at=timezone.now())
        locality_url = reverse("caidapp:localities")
        pages = [locality_url, locality_url + "?view=list", reverse("caidapp:albums")]
        for page in pages:
            response = self.client.get(page)
            self.assertContains(response, "No preview available")
            self.assertNotContains(response, 'src=""')

        unavailable = MediaFileFactory(locality=locality, parent__owner=self.caiduser, image_file="", preview="")
        album.mediafiles.add(unavailable)
        self.assertIsNone(locality.mediafiles.first_card_image())
        available = MediaFileFactory(locality=locality, parent=unavailable.parent, static_thumbnail="cover.webp")
        album.mediafiles.add(available)
        for page in pages:
            self.assertContains(self.client.get(page), available.static_thumbnail.url, count=1)

        selected = MediaFileFactory(parent=unavailable.parent, static_thumbnail="selected.webp")
        album.mediafiles.add(selected)
        album.cover = selected
        album.save(update_fields=["cover"])
        self.assertContains(self.client.get(reverse("caidapp:albums")), selected.static_thumbnail.url, count=1)


class SpreadsheetMetadataImportTest(TestCase):
    def setUp(self):
        """Prepare temporary media storage and an admin for spreadsheet metadata imports."""
        self.media_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.media_root)
        self.override = override_settings(MEDIA_ROOT=self.media_root)
        self.override.enable()
        self.addCleanup(self.override.disable)
        self.caiduser = CaidUserFactory(admin=True)

    def test_metadata_row_assigns_identity_codes_and_mediafile_location_outside_identification_mode(self):
        """Import observation identity codes and media-file locality without identification mode enabled."""
        uploaded_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_identities=False,
            contains_single_taxon=False,
            is_for_identification=False,
        )
        output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir
        (output_dir / "images").mkdir(parents=True, exist_ok=True)
        source_dir = Path(settings.MEDIA_ROOT) / "source_media"
        source_dir.mkdir(parents=True, exist_ok=True)

        image_path = output_dir / "images" / "first.jpg"
        image_path.write_bytes(b"fake image")
        source_media_path = source_dir / "first.jpg"
        source_media_path.write_bytes(b"fake original image")

        row_data = {
            "image_path": "first.jpg",
            "absolute_media_path": str(source_media_path),
            "datetime": "2026-05-15T10:30:00",
            "predicted_category": "Lynx",
            "media_type": "image",
            "original_path": "Brdy/Charles/first.jpg",
            "unique_name": "Charles",
            "code": "B75",
            "juv_code": "J12",
            "locality_name": "Forest Edge",
            "latitude": "49.1234",
            "longitude": "13.4564",
        }
        df = pd.DataFrame([row_data])

        with patch(
            "caidapp.models.MediaFile.make_thumbnail_for_mediafile_if_necessary", autospec=True, return_value=None
        ):
            status = tasks._update_database_by_one_row_of_metadata(
                df=df,
                index=0,
                row=df.iloc[0],
                create_missing=True,
                extract_identites=False,
                locality=None,
                output_dir=output_dir,
                thumbnail_width=400,
                uploaded_archive=uploaded_archive,
            )

        mediafile = uploaded_archive.mediafile_set.get()
        observation = mediafile.observations.get()
        self.assertEqual(status, "created and not updated by user")
        self.assertIsNotNone(observation.identity)
        self.assertEqual(observation.identity.name, "Charles")
        self.assertEqual(observation.identity.code, "B75")
        self.assertEqual(observation.identity.juv_code, "J12")
        self.assertEqual(str(mediafile.location), "49.123,13.456")
        self.assertEqual(mediafile.locality.name, "Forest Edge")

    def test_metadata_import_uses_prepared_media_variants_without_regenerating(self):
        """Reuse supplied media variants during metadata import instead of regenerating previews."""
        uploaded_archive = UploadedArchiveFactory(
            owner=self.caiduser,
            contains_identities=False,
            contains_single_taxon=False,
            is_for_identification=False,
        )
        output_dir = Path(settings.MEDIA_ROOT) / uploaded_archive.outputdir
        (output_dir / "images").mkdir(parents=True, exist_ok=True)
        image_path = output_dir / "images" / "first.webp"
        image_path.write_bytes(b"fake image")
        for relative_path in ("previews/first.webp", "thumbnails/first.webp", "static_thumbnails/first.webp"):
            path = output_dir / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"prepared")

        row_data = {
            "image_path": "first.webp",
            "absolute_media_path": str(image_path),
            "datetime": "2026-05-15T10:30:00",
            "predicted_category": "Lynx",
            "media_type": "image",
            "preview_path": "previews/first.webp",
            "thumbnail_path": "thumbnails/first.webp",
            "static_thumbnail_path": "static_thumbnails/first.webp",
        }
        df = pd.DataFrame([row_data])

        with patch(
            "caidapp.models.MediaFile.make_thumbnail_for_mediafile_if_necessary", autospec=True
        ) as make_variants:
            status = tasks._update_database_by_one_row_of_metadata(
                df=df,
                index=0,
                row=df.iloc[0],
                create_missing=True,
                extract_identites=False,
                locality=None,
                output_dir=output_dir,
                thumbnail_width=400,
                uploaded_archive=uploaded_archive,
            )

        mediafile = uploaded_archive.mediafile_set.get()
        relative_output_dir = output_dir.relative_to(Path(settings.MEDIA_ROOT)).as_posix()
        self.assertEqual(status, "created and not updated by user")
        self.assertEqual(mediafile.preview.name, f"{relative_output_dir}/previews/first.webp")
        self.assertEqual(mediafile.thumbnail.name, f"{relative_output_dir}/thumbnails/first.webp")
        self.assertEqual(
            mediafile.static_thumbnail.name,
            f"{relative_output_dir}/static_thumbnails/first.webp",
        )
        make_variants.assert_not_called()
