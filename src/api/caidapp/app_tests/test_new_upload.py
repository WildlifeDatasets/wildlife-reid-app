import json
import os
import shutil
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from caidapp import models, upload_services
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings, tag
from django.urls import reverse

from .factories import CaidUserFactory

WRAP_TEST_DATA_DIR = os.getenv("WRAP_TEST_DATA_DIR")


def make_zip_file(filename, entries):
    """Build an uploaded ZIP file containing the given path-to-content entries."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in entries.items():
            archive.writestr(path, content)
    return SimpleUploadedFile(filename, buffer.getvalue(), content_type="application/zip")


class UploadZipServiceTest(SimpleTestCase):
    def test_auxiliary_files_are_preserved_with_selected_media(self):
        """Retain auxiliary content and its original path when a directory includes media."""
        files = [SimpleUploadedFile("first.jpg", b"photo"), SimpleUploadedFile("notes.txt", b"notes")]
        manifest = [{"filename": file.name, "relative_path": f"camera/{file.name}"} for file in files]
        result = upload_services.build_upload_zip(files, relative_path_manifest=manifest)
        with zipfile.ZipFile(result.file) as archive:
            self.assertEqual(archive.read("camera/first.jpg"), b"photo")
            self.assertEqual(archive.read("camera/notes.txt"), b"notes")

    def test_media_members_use_bounded_reads_and_disk_backed_output(self):
        """Copy media files into the upload archive with bounded reads and a disk-backed result."""

        class BoundedUpload(SimpleUploadedFile):
            def read(self, size=-1):
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError(f"Unbounded upload read of {size} bytes")
                return self.file.read(size)

        content = os.urandom(2 * 1024 * 1024 + 17)
        video = BoundedUpload("camera.mp4", content)
        photo = BoundedUpload("frame.jpg", b"frame")
        result = upload_services.build_upload_zip([video, photo])
        with result.file as output:
            self.assertEqual(os.fstat(output.fileno()).st_size, output.size)
            self.assertEqual(output.tell(), 0)
            self.assertEqual(video.tell(), 0)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read(video.name), content)
                self.assertEqual(archive.read(photo.name), b"frame")

    def test_repack_streams_embedded_metadata_and_preserves_media(self):
        """Repack a ZIP with an embedded spreadsheet without reading whole members and keep its media files."""
        source = make_zip_file("camera.zip", {"a.jpg": b"photo", "data.csv": b"original_path\na.jpg\n"})
        with patch.object(zipfile.ZipFile, "read", side_effect=AssertionError("whole member read")):
            result = upload_services.build_upload_zip([source])
        with result.file as output, zipfile.ZipFile(output) as archive:
            self.assertEqual(os.fstat(output.fileno()).st_size, output.size)
            self.assertEqual(archive.read("a.jpg"), b"photo")
            csv = archive.read(upload_services.NORMALIZED_SPREADSHEET_FILENAME)
            self.assertEqual(csv.decode("utf-8-sig").splitlines(), ["original_path", "a.jpg"])

    def test_failed_copy_closes_temporary_archive(self):
        """Close the temporary archive when copying an uploaded file fails."""
        upload = SimpleUploadedFile("camera.jpg", b"photo")
        with tempfile.TemporaryFile() as output:
            with patch.object(upload_services.tempfile, "TemporaryFile", return_value=output):
                with patch.object(upload_services, "copyfileobj", side_effect=OSError("interrupted")):
                    with self.assertRaisesMessage(OSError, "interrupted"):
                        upload_services.build_upload_zip([upload])
            self.assertTrue(output.closed)

    def test_unmodified_zip_needs_no_temporary_archive(self):
        """Return a ZIP that needs no changes as-is without creating a temporary archive."""
        source = make_zip_file("camera.zip", {"a.jpg": b"photo"})
        with patch.object(upload_services.tempfile, "TemporaryFile", side_effect=AssertionError("repacked")):
            with upload_services.build_upload_zip([source]).file as output:
                self.assertIs(output, source)
                self.assertEqual(output.tell(), 0)

    def test_explicit_and_inline_spreadsheets_cannot_be_combined(self):
        """Reject an upload that has both an inline and an explicit spreadsheet."""
        with self.assertRaisesMessage(ValueError, "Keep one CSV or XLSX spreadsheet per upload."):
            upload_services.build_upload_zip(
                [SimpleUploadedFile("photo.jpg", b"photo"), SimpleUploadedFile("inside.csv", b"original_path\n")],
                spreadsheet_file=SimpleUploadedFile("outside.csv", b"original_path\n"),
            )

    def test_full_selection_manifests_skip_the_spreadsheet_at_any_position(self):
        """Keep media file paths from the manifest wherever the spreadsheet sits in the selection."""
        media = [("north/camera.jpg", b"north"), ("south/camera.jpg", b"south")]
        spreadsheet = ("dataset/metadata.csv", b"original_path\nnorth/camera.jpg\nsouth/camera.jpg\n")
        for position in range(3):
            with self.subTest(position=position):
                selection = media.copy()
                selection.insert(position, spreadsheet)
                files = [SimpleUploadedFile(Path(path).name, content) for path, content in selection]
                manifest = [
                    {"filename": file.name, "relative_path": path, "index": index}
                    for index, (file, (path, _)) in enumerate(zip(files, selection))
                ]

                result = upload_services.build_upload_zip(files, relative_path_manifest=manifest)

                with result.file, zipfile.ZipFile(result.file) as archive:
                    self.assertEqual(archive.namelist()[:2], [path for path, _ in media])
                    for path, content in media:
                        self.assertEqual(archive.read(path), content)
                    self.assertEqual(archive.read("metadata.csv"), spreadsheet[1])

    def test_manifest_cannot_assign_another_filename_to_media(self):
        """Ignore a manifest path that would rename a media file to a spreadsheet filename."""
        result = upload_services.build_upload_zip(
            [SimpleUploadedFile("photo.jpg", b"photo")],
            relative_path_manifest=[{"filename": "photo.jpg", "relative_path": "camera/metadata.csv"}],
        )
        with result.file, zipfile.ZipFile(result.file) as archive:
            self.assertEqual(archive.namelist(), ["photo.jpg"])
            self.assertEqual(archive.read("photo.jpg"), b"photo")


class NewUploadViewTest(TestCase):
    def setUp(self):
        """Prepare temporary media storage and an authenticated user for upload requests."""
        self.media_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.media_root)
        self.override = override_settings(MEDIA_ROOT=self.media_root)
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.caiduser = CaidUserFactory(admin=True)
        self.user = self.caiduser.user
        self.client.login(username=self.user.username, password="test123")

    def _set_capabilities(
        self,
        *,
        show_taxon_classification=True,
        show_reid=True,
        show_base_dataset=False,
        show_base_between_regular_uploads=False,
        workgroup_admin=True,
        is_staff=None,
    ):
        self.caiduser.show_taxon_classification = show_taxon_classification
        self.caiduser.show_reid = show_reid
        self.caiduser.show_base_dataset = show_base_dataset
        self.caiduser.show_base_between_regular_uploads = show_base_between_regular_uploads
        self.caiduser.workgroup_admin = workgroup_admin
        self.caiduser.save()
        if is_staff is not None:
            self.user.is_staff = is_staff
            self.user.save()

    def test_history_follows_upload_target(self):
        """Show the matching history when both workflows are enabled."""
        self._set_capabilities()
        for target, route in (("identification", "uploads_identities"), ("taxon_processing", "uploads")):
            with self.subTest(target=target):
                response = self.client.get(reverse("caidapp:new_upload"), {"upload_target": target})
                url = reverse(f"caidapp:{route}")
                self.assertContains(response, f'data-history-target="{target}" href="{url}">')

    def _post_upload(self, extra_data=None, files=None):
        data = {
            "locality_at_upload": "Brdy",
            "upload_target": "taxon_processing",
            "directory_structure": "",
            "ml_consent": "on",
            "upload_files": (
                files
                if files is not None
                else [
                    SimpleUploadedFile("first.jpg", b"fake image 1", content_type="image/jpeg"),
                    SimpleUploadedFile("second.jpg", b"fake image 2", content_type="image/jpeg"),
                ]
            ),
        }
        if extra_data:
            data.update(extra_data)
        return self.client.post(reverse("caidapp:new_upload"), data)

    def _make_xlsx_file(self, filename, records):
        buffer = BytesIO()
        pd.DataFrame(records).to_excel(buffer, index=False)
        buffer.seek(0)
        return SimpleUploadedFile(
            filename,
            buffer.read(),
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    @patch("caidapp.views.run_species_prediction_async")
    def test_upload_endpoints_and_navigation_require_effective_permissions(self, run_processing):
        """Deny upload endpoints and hide upload links for members without effective upload permissions."""
        routes = (
            "new_upload",
            "upload_archive",
            "upload_archive_contains_single_taxon",
            "upload_archive_contains_identities",
        )
        for profile in (
            {"show_taxon_classification": False, "show_reid": False},
            {"can_edit_other_records": False},
            {"is_observer": True},
            {"is_observer": True, "staff": True},
        ):
            with self.subTest(profile=profile):
                member = CaidUserFactory()
                member.workgroup_admin = False
                for field, value in profile.items():
                    if field != "staff":
                        setattr(member, field, value)
                member.save()
                if profile.get("staff"):
                    member.user.is_staff = True
                    member.user.save(update_fields=["is_staff"])
                self.client.force_login(member.user)
                for route in routes:
                    url = reverse(f"caidapp:{route}")
                    self.assertEqual(self.client.get(url).status_code, 403, url)
                    self.assertEqual(self.client.post(url).status_code, 403, url)
                upload_href = f'href="{reverse("caidapp:new_upload")}'
                for route in ("home", "taxon_processing", "observations", "dash_identities"):
                    response = self.client.get(reverse(f"caidapp:{route}"))
                    self.assertNotContains(response, upload_href)
        self.assertFalse(models.UploadedArchive.objects.exists())
        run_processing.assert_not_called()

    @patch("caidapp.views.run_species_prediction_async")
    def test_staff_and_workgroup_admin_keep_upload_access_without_workflow_flags(self, run_processing):
        """Allow staff and workgroup admins to upload even with both workflow flags disabled."""
        for group_admin in (False, True):
            with self.subTest(workgroup_admin=group_admin):
                self._set_capabilities(
                    show_taxon_classification=False,
                    show_reid=False,
                    workgroup_admin=group_admin,
                    is_staff=not group_admin,
                )
                self.assertContains(self.client.get(reverse("caidapp:observations")), 'class="bi bi-cloud-arrow-up"')
                self.assertEqual(self.client.get(reverse("caidapp:new_upload")).status_code, 200)
                self.assertEqual(self._post_upload().status_code, 200)
        self.assertEqual(run_processing.call_count, 2)

    def test_get_renders_for_workgroup_admin(self):
        """Show workflow routing and representative-dataset choices to a workgroup admin."""
        self._set_capabilities(show_taxon_classification=True, show_reid=True, show_base_dataset=True)

        response = self.client.get(reverse("caidapp:new_upload"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Upload")
        self.assertNotContains(response, "New Upload")
        self.assertNotContains(response, "This is a beta upload flow")
        self.assertContains(response, "Where should this upload go?")
        self.assertContains(response, "Use these media files as references for individual identification.")

    def test_taxon_only_user_does_not_see_processing_choices(self):
        """Hide workflow and base-dataset choices when only taxon processing is available."""
        self._set_capabilities(show_taxon_classification=True, show_reid=False)

        response = self.client.get(reverse("caidapp:new_upload"), {"upload_target": "identification"})

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Where should this upload go?")
        self.assertNotContains(response, "Reference upload with known identities")
        self.assertEqual(response.context["form"]["upload_target"].value(), "taxon_processing")

    def test_reid_only_non_admin_does_not_see_base_dataset_choice(self):
        """Hide workflow and base-dataset choices from a regular ReID-only member."""
        self._set_capabilities(show_taxon_classification=False, show_reid=True, workgroup_admin=False)

        response = self.client.get(reverse("caidapp:new_upload"), {"upload_target": "taxon_processing"})

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Where should this upload go?")
        self.assertNotContains(response, "Reference upload with known identities")
        self.assertEqual(response.context["form"]["upload_target"].value(), "identification")

    def test_reid_only_admin_with_dataset_access_sees_base_dataset_choice(self):
        """Offer a base-dataset choice to a ReID-only admin with dataset access."""
        self._set_capabilities(show_taxon_classification=False, show_reid=True, show_base_dataset=True)

        response = self.client.get(reverse("caidapp:new_upload"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Where should this upload go?")
        self.assertContains(response, "Reference upload with known identities")

    def test_reid_only_admin_with_base_between_regular_uploads_sees_base_dataset_choice(self):
        """Offer the base-dataset choice even when the existing base appears among regular uploads."""
        self._set_capabilities(
            show_taxon_classification=False,
            show_reid=True,
            show_base_between_regular_uploads=True,
        )

        response = self.client.get(reverse("caidapp:new_upload"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Where should this upload go?")
        self.assertContains(response, "Reference upload with known identities")

    def test_get_accepts_identification_query_defaults(self):
        """Initialize the identification target and representative-data flag from query parameters."""
        self._set_capabilities(show_taxon_classification=True, show_reid=True, show_base_dataset=True)

        response = self.client.get(
            reverse("caidapp:new_upload"),
            {"upload_target": "identification", "contains_identities": "1"},
        )

        self.assertEqual(response.status_code, 200)
        form = response.context["form"]
        self.assertEqual(form["upload_target"].value(), "identification")
        self.assertEqual(form["contains_identities"].value(), True)

    def test_metadata_section_is_present_before_files_are_selected(self):
        """Keep the metadata section visible before the user selects upload files."""
        response = self.client.get(reverse("caidapp:new_upload"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="new-upload-metadata-content"')
        self.assertNotContains(response, 'id="new-upload-metadata-content" class="d-none"')

    @override_settings(DATA_UPLOAD_MAX_NUMBER_FILES=250)
    def test_upload_steps_share_the_dashboard_and_show_the_file_limit(self):
        """Use the configured limit for both the upload guide and browser validation."""
        response = self.client.get(reverse("caidapp:new_upload"))
        self.assertTemplateUsed(response, "caidapp/dashboard_base.html")
        self.assertContains(response, 'data-max-files="250"')
        self.assertContains(response, "Select up to 250 files")
        self.assertContains(response, "Choose folder")
        self.assertContains(response, "Review and consent")
        self.assertContains(response, 'name="ml_consent"')

    def test_identification_only_history_links_to_identification_uploads(self):
        """Keep the upload history shortcut in the member's enabled workflow."""
        self._set_capabilities(show_taxon_classification=False, show_reid=True, workgroup_admin=False)
        response = self.client.get(reverse("caidapp:new_upload"))
        history = reverse("caidapp:uploads_identities")
        self.assertContains(response, f'data-history-target="identification" href="{history}">')
        self.assertNotContains(response, 'data-history-target="taxon_processing"')

    @patch("caidapp.views.run_species_prediction_async")
    def test_multiple_media_files_are_packed_into_zip(self, run_processing):
        """Bundle two images into a timestamp-named ZIP and dispatch processing once."""
        response = self._post_upload()

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertTrue(uploaded_archive.archivefile.name.endswith(".zip"))
        self.assertRegex(uploaded_archive.name, r"^upload_\d{8}-\d{6}$")
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            self.assertEqual(sorted(archive.namelist()), ["first.jpg", "second.jpg"])
            self.assertEqual(archive.read("first.jpg"), b"fake image 1")
            self.assertEqual(archive.read("second.jpg"), b"fake image 2")
        self.assertEqual(uploaded_archive.files_at_upload, 2)
        self.assertIs(uploaded_archive.import_mapping["read_timestamp_ocr"], False)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=False)

    @patch("caidapp.views.run_species_prediction_async")
    def test_upload_saves_timestamp_ocr_opt_in(self, run_processing):
        """Store the timestamp OCR opt-in in the upload's import mapping."""
        response = self._post_upload(extra_data={"read_timestamp_ocr": "on"})

        self.assertEqual(response.status_code, 200)
        archive = models.UploadedArchive.objects.get()
        self.assertIs(archive.import_mapping["read_timestamp_ocr"], True)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_browser_manifest_preserves_media_paths_and_bytes_at_each_spreadsheet_position(self, run_processing):
        """Preserve media file paths and bytes from the browser manifest at every spreadsheet position."""
        media = [("dataset/north/photo.JPG", b"north photo"), ("dataset/south/clip.mp4", b"south clip")]
        spreadsheet = b"original_path\ndataset/north/photo.JPG\ndataset/south/clip.mp4\n"
        manifest = [
            {"index": index, "filename": Path(path).name, "relative_path": path}
            for index, (path, _) in enumerate(media)
        ]
        for position in range(3):
            with self.subTest(position=position):
                files = [SimpleUploadedFile(Path(path).name, content) for path, content in media]
                files.insert(position, SimpleUploadedFile("metadata.csv", spreadsheet))

                response = self._post_upload({"upload_relative_paths": json.dumps(manifest)}, files=files)

                self.assertEqual(response.status_code, 200, response.content)
                upload = models.UploadedArchive.objects.get(pk=response.json()["uploaded_archive_id"])
                self.assertIn(reverse("caidapp:uploadedarchive_detail", args=[upload.pk]), response.json()["html"])
                self.assertEqual(upload.name, "dataset")
                self.assertEqual(upload.mediafiles_at_upload, 2)
                with zipfile.ZipFile(upload.archivefile.path) as archive:
                    self.assertEqual(
                        archive.namelist(),
                        [
                            *(path for path, _ in media),
                            "metadata.csv",
                            "mediafile.post_update.csv",
                        ],
                    )
                    for path, content in media:
                        self.assertEqual(archive.read(path), content)
                    self.assertEqual(archive.read("metadata.csv"), spreadsheet)
                    self.assertEqual(
                        archive.read("mediafile.post_update.csv").decode("utf-8-sig"), spreadsheet.decode()
                    )
        self.assertEqual(run_processing.call_count, 3)

    @patch("caidapp.views.run_species_prediction_async")
    def test_zip_upload_with_optional_external_spreadsheet(self, run_processing):
        """Accept a ZIP upload with or without an external spreadsheet and prefer the external one."""
        media = {"camera/first.jpg": b"first", "camera/second.webp": b"second"}
        internal = b"original_path,taxon\ncamera/first.jpg,Felis\n"
        external = b"original_path,taxon\ncamera/first.jpg,Lynx\n"
        for placement in ("none", "first", "last", "separate field"):
            with self.subTest(placement=placement):
                source_entries = {**media, "internal.csv": internal} if placement != "none" else media
                source = make_zip_file("camera.zip", source_entries)
                source_bytes = source.read()
                source.seek(0)
                files = [source]
                extra_data = {}
                if placement != "none":
                    spreadsheet = SimpleUploadedFile("external.csv", external)
                    if placement == "separate field":
                        extra_data["spreadsheet_file"] = spreadsheet
                    else:
                        files.insert(0 if placement == "first" else 1, spreadsheet)

                response = self._post_upload(extra_data, files=files)

                self.assertEqual(response.status_code, 200, response.content)
                upload = models.UploadedArchive.objects.get(pk=response.json()["uploaded_archive_id"])
                self.assertEqual(upload.mediafiles_at_upload, 2)
                if placement == "none":
                    self.assertEqual(Path(upload.archivefile.path).read_bytes(), source_bytes)
                with zipfile.ZipFile(upload.archivefile.path) as archive:
                    for path, content in source_entries.items():
                        self.assertEqual(archive.read(path), content)
                    if placement != "none":
                        self.assertEqual(archive.read("external.csv"), external)
                        self.assertEqual(
                            archive.read("mediafile.post_update.csv").decode("utf-8-sig"), external.decode()
                        )
        self.assertEqual(run_processing.call_count, 4)

    @patch("caidapp.views.run_species_prediction_async")
    def test_zip_with_external_xlsx_applies_column_mapping(self, run_processing):
        """Apply the column mapping to an external XLSX uploaded together with a ZIP."""
        source = make_zip_file("camera.zip", {"camera/first.jpg": b"first"})
        spreadsheet = self._make_xlsx_file("metadata.xlsx", [{"file_ref": "camera/first.jpg", "species": "Lynx"}])
        spreadsheet_bytes = spreadsheet.read()
        spreadsheet.seek(0)

        response = self._post_upload(
            {"spreadsheet_column_mapping": json.dumps({"original_path": "file_ref", "taxon": "species"})},
            files=[spreadsheet, source],
        )

        self.assertEqual(response.status_code, 200, response.content)
        upload = models.UploadedArchive.objects.get(pk=response.json()["uploaded_archive_id"])
        with zipfile.ZipFile(upload.archivefile.path) as archive:
            self.assertEqual(archive.read("camera/first.jpg"), b"first")
            self.assertEqual(archive.read("metadata.xlsx"), spreadsheet_bytes)
            self.assertEqual(
                archive.read("mediafile.post_update.csv").decode("utf-8-sig"),
                "original_path,taxon\ncamera/first.jpg,Lynx\n",
            )
        run_processing.assert_called_once_with(upload, extract_identites=False)

    @patch("caidapp.views.run_species_prediction_async")
    def test_invalid_selections_create_no_archive_and_dispatch_no_jobs(self, run_processing):
        """Reject invalid file selections without creating an upload, stored files, consent or jobs."""

        def zip_upload(name):
            return make_zip_file(name, {"camera/photo.jpg": b"photo"})

        def csv_upload():
            return SimpleUploadedFile("metadata.csv", b"original_path\nphoto.jpg\n")

        def media_upload():
            return SimpleUploadedFile("photo.jpg", b"photo")

        for files, separate, error in (
            ([zip_upload("a.zip"), zip_upload("b.ZIP")], [], "Choose only one ZIP archive"),
            ([media_upload(), zip_upload("a.zip")], [], "Upload a ZIP archive or individual media files"),
            (
                [media_upload(), csv_upload(), self._make_xlsx_file("metadata.xlsx", [{"original_path": "photo.jpg"}])],
                [],
                "Keep one CSV or XLSX spreadsheet",
            ),
            ([zip_upload("a.zip"), csv_upload()], [csv_upload()], "Keep one CSV or XLSX spreadsheet"),
            ([media_upload()], [csv_upload(), csv_upload()], "Keep one CSV or XLSX spreadsheet"),
            ([csv_upload()], [], "Upload must contain a ZIP archive or at least one media file"),
            ([], [csv_upload()], "Upload must contain a ZIP archive or at least one media file"),
            ([SimpleUploadedFile("legacy.xls", b"xls"), media_upload()], [], "XLS spreadsheets"),
            ([SimpleUploadedFile("notes.txt", b"notes")], [], "Unsupported file type"),
            (
                [make_zip_file("nested.zip", {"inner.zip": b"nested archive"})],
                [],
                "must contain at least one media file",
            ),
            ([SimpleUploadedFile("broken.zip", b"not a zip")], [], "File is not a zip file"),
        ):
            with self.subTest(error=error, files=[file.name for file in files]):
                response = self._post_upload({"spreadsheet_file": separate}, files=files)
                self.assertEqual(response.status_code, 400, response.content)
                payload = response.json()
                self.assertFalse(payload["ok"])
                self.assertIn(error, json.dumps(payload))
                self.assertFalse(models.UploadedArchive.objects.exists())
                run_processing.assert_not_called()
        self.assertFalse(any(Path(self.media_root).iterdir()))
        self.caiduser.refresh_from_db()
        self.assertFalse(self.caiduser.ml_consent_given)

    @patch("caidapp.views.run_species_prediction_async")
    def test_legacy_upload_validates_before_packaging_and_preserves_zip_metadata(self, run_processing):
        """Validate a legacy upload before packaging and keep the name and locality taken from the ZIP."""
        url = reverse("caidapp:upload_archive")
        zip_entries = {"camera/first.jpg": b"first"}
        invalid = self.client.post(
            url,
            {
                "archivefile": [make_zip_file("first.zip", zip_entries), make_zip_file("second.zip", zip_entries)],
                "locality_check_at": "2026-05-01",
                "ml_consent": "on",
            },
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertIn("Choose only one ZIP archive", invalid.json()["html"])
        self.assertFalse(models.UploadedArchive.objects.exists())
        run_processing.assert_not_called()

        valid = self.client.post(
            url,
            {
                "archivefile": [
                    SimpleUploadedFile("metadata.csv", b"original_path\ncamera/first.jpg\n"),
                    make_zip_file("Brdy_2026-05-01.zip", zip_entries),
                ],
                "locality_at_upload": "Brdy",
                "locality_check_at": "2026-05-01",
                "ml_consent": "on",
            },
        )
        self.assertEqual(valid.status_code, 200, valid.content)
        upload = models.UploadedArchive.objects.get()
        self.assertEqual(upload.name, "Brdy_2026-05-01")
        self.assertEqual(upload.locality_at_upload, "Brdy")
        self.assertEqual(upload.mediafiles_at_upload, 1)
        self.assertIs(upload.import_mapping["read_timestamp_ocr"], False)
        with zipfile.ZipFile(upload.archivefile.path) as archive:
            self.assertEqual(archive.read("camera/first.jpg"), b"first")
            self.assertIn("mediafile.post_update.csv", archive.namelist())
        run_processing.assert_called_once_with(upload, extract_identites=False)

    @patch("caidapp.views.run_species_prediction_async")
    def test_more_than_django_default_file_count_can_be_uploaded(self, run_processing):
        """Accept 101 individual files when the configured limit exceeds Django's default."""
        files = [
            SimpleUploadedFile(f"image_{index:03d}.jpg", b"fake image", content_type="image/jpeg")
            for index in range(101)
        ]

        response = self._post_upload(files=files)

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(uploaded_archive.files_at_upload, 101)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=False)

    @override_settings(DATA_UPLOAD_MAX_NUMBER_FILES=100)
    @patch("caidapp.views.run_species_prediction_async")
    def test_too_many_individual_files_returns_zip_guidance(self, run_processing):
        """Reject excessive file counts with ZIP guidance before creating an archive or dispatching work."""
        files = [
            SimpleUploadedFile(f"image_{index:03d}.jpg", b"fake image", content_type="image/jpeg")
            for index in range(101)
        ]

        response = self._post_upload(files=files)

        self.assertEqual(response.status_code, 400)
        payload = response.json()
        self.assertFalse(payload["ok"])
        self.assertIn("more than 100 individual files", payload["html"])
        self.assertIn("ZIP archive", payload["html"])
        self.assertEqual(models.UploadedArchive.objects.count(), 0)
        run_processing.assert_not_called()

    @patch("caidapp.views.run_species_prediction_async")
    def test_spreadsheet_is_stored_inside_generated_zip(self, run_processing):
        """Preserve an uploaded CSV and its detected columns inside the generated archive."""
        spreadsheet = SimpleUploadedFile(
            "metadata.csv",
            b"original path,taxon\nfirst.jpg,Lynx\n",
            content_type="text/csv",
        )

        response = self._post_upload(
            files=[
                SimpleUploadedFile("first.jpg", b"fake image 1", content_type="image/jpeg"),
                spreadsheet,
            ]
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            self.assertIn("metadata.csv", archive.namelist())
        self.assertRegex(uploaded_archive.name, r"^upload_\d{8}-\d{6}$")
        self.assertEqual(
            uploaded_archive.import_mapping["spreadsheet"]["normalized_columns"], ["original_path", "taxon"]
        )
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_xlsx_spreadsheet_mapping_creates_normalized_csv_in_generated_zip(self, run_processing):
        """Include the original XLSX and a mapped normalized CSV in the generated ZIP."""
        spreadsheet = self._make_xlsx_file(
            "metadata.xlsx",
            [{"image_name": "first.jpg", "animal_id": "Charles"}],
        )

        response = self._post_upload(
            extra_data={
                "spreadsheet_column_mapping": json.dumps({"original_path": "image_name", "unique_name": "animal_id"})
            },
            files=[
                SimpleUploadedFile("first.jpg", b"fake image 1", content_type="image/jpeg"),
                spreadsheet,
            ],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            self.assertIn("metadata.xlsx", archive.namelist())
            self.assertIn("mediafile.post_update.csv", archive.namelist())
            normalized_csv = archive.read("mediafile.post_update.csv").decode("utf-8-sig")
        self.assertIn("original_path,unique_name", normalized_csv)
        self.assertIn("first.jpg,Charles", normalized_csv)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_identity_spreadsheet_mapping_is_normalized_to_unique_name(self, run_processing):
        """Normalize a mapped identity column to the import format's unique_name column."""
        spreadsheet = self._make_xlsx_file(
            "metadata.xlsx",
            [{"image_name": "first.jpg", "animal_id": "Charles"}],
        )

        response = self._post_upload(
            extra_data={
                "spreadsheet_column_mapping": json.dumps({"original_path": "image_name", "identity": "animal_id"}),
            },
            files=[spreadsheet, SimpleUploadedFile("first.jpg", b"fake image", content_type="image/jpeg")],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            normalized_csv = archive.read("mediafile.post_update.csv").decode("utf-8-sig")
        self.assertIn("original_path,unique_name", normalized_csv)
        self.assertIn("first.jpg,Charles", normalized_csv)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_spreadsheet_path_adjustment_can_prepend_missing_prefix(self, run_processing):
        """Prepend the configured path prefix to normalized spreadsheet media paths."""
        spreadsheet = self._make_xlsx_file(
            "metadata.xlsx",
            [{"image_name": "first.jpg", "animal_id": "Charles"}],
        )

        response = self._post_upload(
            extra_data={
                "spreadsheet_column_mapping": json.dumps({"original_path": "image_name", "unique_name": "animal_id"}),
                "spreadsheet_path_adjustment": json.dumps({"remove_prefix": "", "add_prefix": "Brdy/Lynx/"}),
            },
            files=[
                SimpleUploadedFile("Brdy/Lynx/first.jpg", b"fake image 1", content_type="image/jpeg"),
                spreadsheet,
            ],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(
            uploaded_archive.import_mapping["spreadsheet"]["path_adjustment"],
            {"remove_prefix": "", "add_prefix": "Brdy/Lynx/"},
        )
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            normalized_csv = archive.read("mediafile.post_update.csv").decode("utf-8-sig")
        self.assertIn("Brdy/Lynx/first.jpg,Charles", normalized_csv)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_spreadsheet_path_adjustment_can_remove_extra_prefix(self, run_processing):
        """Remove an extra spreadsheet path prefix before matching uploaded media files."""
        spreadsheet = self._make_xlsx_file(
            "metadata.xlsx",
            [{"image_name": "dataset/Brdy/Lynx/first.jpg", "animal_id": "Charles"}],
        )

        response = self._post_upload(
            extra_data={
                "spreadsheet_column_mapping": json.dumps({"original_path": "image_name", "unique_name": "animal_id"}),
                "spreadsheet_path_adjustment": json.dumps({"remove_prefix": "dataset/", "add_prefix": ""}),
            },
            files=[
                SimpleUploadedFile("Brdy/Lynx/first.jpg", b"fake image 1", content_type="image/jpeg"),
                spreadsheet,
            ],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(
            uploaded_archive.import_mapping["spreadsheet"]["path_adjustment"],
            {"remove_prefix": "dataset/", "add_prefix": ""},
        )
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            normalized_csv = archive.read("mediafile.post_update.csv").decode("utf-8-sig")
        self.assertIn("Brdy/Lynx/first.jpg,Charles", normalized_csv)
        self.assertNotIn("dataset/Brdy/Lynx/first.jpg,Charles", normalized_csv)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_zip_internal_xlsx_mapping_creates_normalized_csv_in_archive(self, run_processing):
        """Normalize a spreadsheet already inside the uploaded ZIP and retain the original workbook."""
        spreadsheet_buffer = BytesIO()
        pd.DataFrame([{"file_ref": "Brdy/Lynx/first.jpg", "animal_id": "Charles"}]).to_excel(
            spreadsheet_buffer,
            index=False,
        )
        spreadsheet_buffer.seek(0)

        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as archive:
            archive.writestr("Brdy/Lynx/first.jpg", b"fake image")
            archive.writestr("metadata.xlsx", spreadsheet_buffer.read())
        zip_buffer.seek(0)

        response = self._post_upload(
            extra_data={
                "spreadsheet_column_mapping": json.dumps({"original_path": "file_ref", "unique_name": "animal_id"})
            },
            files=[SimpleUploadedFile("Brdy_2026-05-01.zip", zip_buffer.read(), content_type="application/zip")],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            self.assertIn("metadata.xlsx", archive.namelist())
            self.assertIn("mediafile.post_update.csv", archive.namelist())
            normalized_csv = archive.read("mediafile.post_update.csv").decode("utf-8-sig")
        self.assertIn("original_path,unique_name", normalized_csv)
        self.assertIn("Brdy/Lynx/first.jpg,Charles", normalized_csv)
        self.assertEqual(
            uploaded_archive.import_mapping["spreadsheet"]["normalized_csv_filename"],
            "mediafile.post_update.csv",
        )
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_relative_paths_and_directory_mapping_are_stored(self, run_processing):
        """Store relative archive paths and derive a named-group regex from directory roles."""
        manifest = [
            {
                "index": 0,
                "filename": "first.jpg",
                "relative_path": "2026-05-01/Brdy/Lynx/A12/first.jpg",
            }
        ]

        response = self._post_upload(
            extra_data={
                "directory_structure": "{check_date}/{locality}/{taxon}/{identity}",
                "directory_mapping": json.dumps({"check_date": 0, "locality": 1, "taxon": 2, "identity": 3}),
                "path_regex": (
                    r"(?P<check_date>\d{4}-\d{2}-\d{2})/(?P<locality>[^/]+)/" r"(?P<taxon>[^/]+)/(?P<identity>[^/]+)/.*"
                ),
                "upload_relative_paths": json.dumps(manifest),
            },
            files=[SimpleUploadedFile("first.jpg", b"fake image", content_type="image/jpeg")],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        with zipfile.ZipFile(uploaded_archive.archivefile.path) as archive:
            self.assertEqual(archive.namelist(), ["2026-05-01/Brdy/Lynx/A12/first.jpg"])
        self.assertEqual(uploaded_archive.name, "2026-05-01")
        self.assertEqual(
            uploaded_archive.import_mapping["directory_structure"],
            "{check_date}/{locality}/{taxon}/{identity}",
        )
        self.assertEqual(uploaded_archive.import_mapping["path_source"], "relative_path")
        self.assertEqual(uploaded_archive.import_mapping["directory_mapping"]["taxon"], 2)
        self.assertEqual(uploaded_archive.import_mapping["directory_mapping"]["identity"], 3)
        self.assertIn("(?P<taxon>", uploaded_archive.path_structure_regex)
        self.assertEqual(uploaded_archive.import_mapping["path_regex"], uploaded_archive.path_structure_regex)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_path_regex_python_raw_string_wrapper_is_accepted(self, run_processing):
        """Accept a pasted Python raw-string wrapper and store only the regex content."""
        response = self._post_upload(
            extra_data={
                "path_regex": r'r"^(?P<taxon>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$"',
            },
            files=[
                SimpleUploadedFile("Lynx/Charles/first.jpg", b"fake image", content_type="image/jpeg"),
            ],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(uploaded_archive.path_structure_regex, r"^(?P<taxon>[^/]+)/(?P<unique_name>[^/]+)/[^/]+$")
        self.assertEqual(uploaded_archive.import_mapping["path_regex"], uploaded_archive.path_structure_regex)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_single_directory_layer_can_be_mapped_to_taxon(self, run_processing):
        """Map a single directory level to taxon and use that directory as the archive name."""
        manifest = [
            {
                "index": 0,
                "filename": "first.jpg",
                "relative_path": "Lynx/first.jpg",
            }
        ]

        response = self._post_upload(
            extra_data={
                "directory_structure": "{taxon}",
                "directory_mapping": json.dumps({"taxon": 0}),
                "upload_relative_paths": json.dumps(manifest),
            },
            files=[SimpleUploadedFile("first.jpg", b"fake image", content_type="image/jpeg")],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(uploaded_archive.import_mapping["directory_structure"], "{taxon}")
        self.assertEqual(uploaded_archive.import_mapping["directory_mapping"], {"taxon": 0})
        self.assertEqual(uploaded_archive.path_structure_regex, r"^(?P<taxon>[^/]+)/[^/]+$")
        self.assertEqual(uploaded_archive.import_mapping["path_regex"], uploaded_archive.path_structure_regex)
        self.assertEqual(uploaded_archive.name, "Lynx")
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    def test_directory_mapping_is_allowed_for_zip_internal_paths(self, run_processing):
        """Apply directory-role mapping to paths inside an uploaded ZIP."""
        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as archive:
            archive.writestr("Brdy/Lynx/first.jpg", b"fake image")
        zip_buffer.seek(0)

        response = self._post_upload(
            extra_data={
                "directory_structure": "{locality}/{taxon}",
                "directory_mapping": json.dumps({"locality": 0, "taxon": 1}),
            },
            files=[SimpleUploadedFile("Brdy_2026-05-01.zip", zip_buffer.read(), content_type="application/zip")],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(uploaded_archive.name, "Brdy_2026-05-01")
        self.assertEqual(uploaded_archive.import_mapping["path_source"], "archive_path")
        self.assertEqual(uploaded_archive.import_mapping["directory_mapping"], {"locality": 0, "taxon": 1})
        self.assertEqual(uploaded_archive.path_structure_regex, r"^(?P<locality>[^/]+)/(?P<taxon>[^/]+)/[^/]+$")
        self.assertEqual(uploaded_archive.import_mapping["path_regex"], uploaded_archive.path_structure_regex)
        run_processing.assert_called_once()

    @patch("caidapp.views.run_species_prediction_async")
    @tag("long")
    def test_user_zip_upload_stores_inner_directory_locality_mapping(self, run_processing):
        """Store a locality mapping from inner ZIP directories and count its 11 images."""
        if not WRAP_TEST_DATA_DIR:
            self.skipTest("WRAP_TEST_DATA_DIR is not configured")
        zip_path = Path(WRAP_TEST_DATA_DIR) / "2021-05-06_Tri_lokality_XYZ.zip"
        if not zip_path.exists():
            self.skipTest(f"Missing test ZIP: {zip_path}")

        response = self._post_upload(
            extra_data={
                "directory_structure": "*/{locality}",
                "directory_mapping": json.dumps({"locality": 1}),
            },
            files=[SimpleUploadedFile(zip_path.name, zip_path.read_bytes(), content_type="application/zip")],
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertEqual(uploaded_archive.import_mapping["path_source"], "archive_path")
        self.assertEqual(uploaded_archive.import_mapping["directory_mapping"], {"locality": 1})
        self.assertEqual(uploaded_archive.files_at_upload, 11)
        self.assertEqual(uploaded_archive.images_at_upload, 11)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=False)

    @patch("caidapp.views.run_species_prediction_async")
    def test_single_taxon_metadata_is_stored(self, run_processing):
        """Persist representative single-taxon upload flags and request identity extraction."""
        self._set_capabilities(show_taxon_classification=True, show_reid=True, show_base_dataset=True)

        response = self._post_upload(
            extra_data={
                "upload_target": "identification",
                "contains_identities": "on",
            }
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertTrue(uploaded_archive.contains_single_taxon)
        self.assertTrue(uploaded_archive.contains_identities)
        self.assertTrue(uploaded_archive.is_for_identification)
        self.assertIsNone(uploaded_archive.taxon_for_identification)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=True)

    @patch("caidapp.views.run_species_prediction_async")
    def test_taxon_only_upload_stays_in_taxon_processing(self, run_processing):
        """Keep taxon-only uploads outside the identification workflow."""
        self._set_capabilities(show_taxon_classification=True, show_reid=False)

        response = self._post_upload(
            extra_data={
                "upload_target": "identification",
                "contains_identities": "on",
            }
        )

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertFalse(uploaded_archive.contains_single_taxon)
        self.assertFalse(uploaded_archive.contains_identities)
        self.assertFalse(uploaded_archive.is_for_identification)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=False)

    @patch("caidapp.views.run_species_prediction_async")
    def test_reid_only_non_admin_upload_forces_single_taxon_without_base_dataset(self, run_processing):
        """Force a regular ReID-only upload to single-taxon mode without representative identities."""
        self._set_capabilities(show_taxon_classification=False, show_reid=True, workgroup_admin=False)

        response = self._post_upload()

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertTrue(uploaded_archive.contains_single_taxon)
        self.assertFalse(uploaded_archive.contains_identities)
        self.assertTrue(uploaded_archive.is_for_identification)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=False)

    @patch("caidapp.views.run_species_prediction_async")
    def test_reid_only_admin_can_mark_upload_as_base_dataset(self, run_processing):
        """Allow an authorized ReID admin to mark an upload as a representative base dataset."""
        self._set_capabilities(show_taxon_classification=False, show_reid=True, show_base_dataset=True)

        response = self._post_upload(extra_data={"contains_identities": "on"})

        self.assertEqual(response.status_code, 200)
        uploaded_archive = models.UploadedArchive.objects.get()
        self.assertTrue(uploaded_archive.contains_single_taxon)
        self.assertTrue(uploaded_archive.contains_identities)
        self.assertTrue(uploaded_archive.is_for_identification)
        run_processing.assert_called_once_with(uploaded_archive, extract_identites=True)

    @patch("caidapp.views.run_species_prediction_async")
    def test_directory_mapping_without_relative_paths_blocks_processing(self, run_processing):
        """Reject directory mapping without usable relative paths before storing or processing an archive."""
        response = self._post_upload(extra_data={"directory_structure": "{check_date}/{locality}/{taxon}/{identity}"})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(models.UploadedArchive.objects.count(), 0)
        run_processing.assert_not_called()
