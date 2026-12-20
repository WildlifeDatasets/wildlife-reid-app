"""Interleave independent workflows using one authenticated browser session."""

from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from caidapp import models
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone


def url(name):
    """Return the URL of the named caidapp view."""
    return reverse("caidapp:" + name)


def key(response):
    """Return the selection key from the redirect URL of the response."""
    return parse_qs(urlsplit(response.url).query)["selection"][0]


class WorkflowSelectionTest(TestCase):
    pattern = {"path_regex": r"^(?P<locality>[^/]+)/[^/]+$"}

    def setUp(self):
        """Log in a workgroup admin owning an upload with two media files in separate folders."""
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member)
        self.a, self.b = [
            MediaFileFactory(parent=self.archive, original_filename=f"{name}/{name}.jpg") for name in ("North", "South")
        ]

    def start(self, *files, action="btnDownloadSequences"):
        """Start a workflow for the given media files and return the redirect response."""
        return self.client.post(
            url("sequences"),
            {
                action: "selected",
                "selected_mediafile_ids": [file.pk for file in files],
            },
        )

    def preview(self, *files):
        """Preview filename metadata extraction and return its URL with the data needed to apply it."""
        location = self.start(*files, action="btnExtractFilenameMetadata").url
        response = self.client.post(location, {**self.pattern, "action": "preview"})
        self.assertContains(response, 'name="preview_token"')
        return location, {**self.pattern, "action": "apply", "preview_token": response.context["preview_token"]}

    def test_interleaved_exports_use_their_own_files_and_return_urls(self):
        """Keep each interleaved export tied to its own media files and return URL."""
        back = url("sequences") + "?page=1&media_type=image"
        first = self.client.post(back, {"btnDownloadSequences": "selected", "selected_mediafile_ids": [self.a.pk]})
        second = self.start(self.b)
        config = self.client.get(first.url)
        self.assertEqual(config.context["return_url"], back)
        self.assertContains(config, self.a.original_filename)
        self.assertNotContains(config, self.b.original_filename)
        self.assertNotEqual(first.url, second.url)
        self.assertContains(config, f'name="selection" value="{key(first)}"')
        self.assertContains(config, f'data-query-string="selection={key(first)}"')
        for export, included, excluded in ((first, self.a, self.b), (second, self.b, self.a)):
            csv = self.client.get(
                url("download_csv_for_sequences"),
                {
                    "selection": key(export),
                    "columns": ["original_path"],
                },
            )
            self.assertContains(csv, included.original_filename)
            self.assertNotContains(csv, excluded.original_filename)
        self.assertNotIn("sequence_download_mediafile_ids", self.client.session)

    def test_sibling_selections_stay_separate_in_csv_zip_and_beta_links(self):
        """Keep two observation selections separate in their CSV, ZIP and beta stability links."""
        first, second = AnimalObservationFactory.create_batch(2, mediafile=self.a)
        starts = [
            self.client.post(
                url("prepare_observation_download"),
                {
                    "export_scope": "selected",
                    "selected_observation_ids": [obs.pk],
                },
            )
            for obs in (first, second)
        ]
        for start, obs in zip(starts, (first, second)):
            params = {"selection": key(start)}
            config = self.client.get(start.url)
            self.assertContains(config, url("beta_stability_export") + "?selection=" + key(start))
            response = self.client.get(
                url("download_csv_for_observations_selection"), {**params, "columns": ["observation_id"]}
            )
            self.assertEqual(response.content.decode().strip().splitlines()[-1], str(obs.pk))
            with patch("caidapp.export_runs.start_export") as enqueue, patch(
                "caidapp.views._export_run_response", return_value=response
            ):
                self.client.get(url("download_zip_for_observations"), params)
            records = enqueue.call_args.args[2][3]
            self.assertEqual([row["observation_id"] for row in records], [obs.pk])

    def test_no_fallback_to_another_export(self):
        """Reject missing, invalid, stale, foreign and expired selections instead of using another export."""
        old = self.start(self.a, self.b)
        other = self.start(self.b)
        endpoint = url("download_csv_for_sequences")
        AnimalObservationFactory(mediafile=self.a)
        for value in ("", "bad", key(old)):
            self.assertEqual(self.client.get(endpoint, {"selection": value}).status_code, 400)
        self.assertEqual(
            self.client.get(url("download_zip_for_observations"), {"selection": key(other)}).status_code, 400
        )
        self.client.force_login(CaidUserFactory().user)
        self.assertEqual(self.client.get(endpoint, {"selection": key(other)}).status_code, 400)
        self.client.force_login(self.member.user)
        models.WorkflowSelection.objects.filter(pk=key(other)).update(expires_at=timezone.now())
        self.assertEqual(self.client.get(endpoint, {"selection": key(other)}).status_code, 400)
        navigation = self.client.get(endpoint, {"selection": key(other)}, HTTP_SEC_FETCH_MODE="navigate")
        self.assertRedirects(navigation, url("sequences"), fetch_redirect_response=False)

    def test_two_previews_can_apply_in_either_order_but_not_swap_tokens(self):
        """Apply two previews independently and reject a token used with other data or a second time."""
        a_url, a_data = self.preview(self.a)
        b_url, b_data = self.preview(self.b)
        for data in (
            b_data,
            self.pattern,
            {**a_data, "force_rewrite_filled_data": "on"},
            {**a_data, "path_regex": r"^(?P<locality>.+)$"},
        ):
            self.assertContains(self.client.post(a_url, data), "Nothing was saved")
        self.assertFalse(models.Locality.objects.filter(owner=self.member).exists())
        self.assertEqual(self.client.post(a_url, a_data).status_code, 302)
        self.a.refresh_from_db()
        self.b.refresh_from_db()
        self.assertEqual(self.a.locality.name, "North")
        self.assertIsNone(self.b.locality_id)
        self.assertContains(self.client.post(a_url, a_data), "Selection unavailable")
        self.assertEqual(self.client.post(b_url, b_data).status_code, 302)
        self.b.refresh_from_db()
        self.assertEqual(self.b.locality.name, "South")

    def test_change_outside_sample_blocks_entire_application(self):
        """Save nothing when a media file outside the previewed sample changed or was deleted."""
        files = MediaFileFactory.create_batch(11, parent=self.archive, original_filename="Other/file.jpg")
        location, data = self.preview(self.a, *files)
        models.MediaFile.objects.filter(pk=files[-1].pk).update(original_filename="Changed/file.jpg")
        self.assertContains(self.client.post(location, data), "Nothing was saved")
        files[-1].delete()
        self.assertContains(self.client.post(location, data), "Selection unavailable")
        self.a.refresh_from_db()
        self.assertIsNone(self.a.locality_id)

    def test_overlapping_previews_cannot_overwrite_a_completed_extraction(self):
        """Reject an overlapping preview after another extraction changed one of its media files."""
        first, data = self.preview(self.a)
        other, old = self.preview(self.a, self.b)
        self.assertEqual(self.client.post(first, data).status_code, 302)
        self.assertContains(self.client.post(other, old), "Nothing was saved")
        self.b.refresh_from_db()
        self.assertIsNone(self.b.locality_id)

    def test_failed_apply_rolls_back_and_preserves_the_review(self):
        """Roll back all changes when applying fails midway and allow the same preview to be applied again."""
        from caidapp.views import _apply_filename_metadata_to_mediafile

        location, data = self.preview(self.a, self.b)

        def fail_second(file, *args):
            if file.pk == self.b.pk:
                raise RuntimeError("interrupted")
            return _apply_filename_metadata_to_mediafile(file, *args)

        with patch("caidapp.views._apply_filename_metadata_to_mediafile", side_effect=fail_second):
            with self.assertRaises(RuntimeError):
                self.client.post(location, data)
        self.a.refresh_from_db()
        self.assertIsNone(self.a.locality_id)
        self.assertFalse(models.Locality.objects.filter(owner=self.member).exists())
        self.assertEqual(self.client.post(location, data).status_code, 302)
