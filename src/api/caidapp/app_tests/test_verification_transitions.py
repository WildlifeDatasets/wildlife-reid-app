"""A no-detection review is never a review of a newly assigned object."""

import pandas as pd
from caidapp import views
from caidapp.views_mediafile import _confirm_no_detection_in_full_editor
from django.test import TestCase
from django.urls import reverse

from .factories import (
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)


class VerificationTransitionsTest(TestCase):
    def setUp(self):
        """Create a media file whose no-detection placeholder was confirmed in the full editor."""
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member, taxon_status="TV")
        self.media = MediaFileFactory(parent=self.archive, original_filename="Lynx/file.jpg")
        _confirm_no_detection_in_full_editor(self.media, self.member)
        self.row = self.media.observations.get()

    def assert_reopened(self, status="TAID"):
        """Assert the confirmed placeholder became an unverified observation and the upload has the given status."""
        current = self.media.observations.get()
        self.assertEqual(current.uuid, self.row.uuid)
        self.assertFalse(current.is_no_detection_placeholder)
        self.assertFalse(current.taxon_verified)
        self.assertIsNone(current.taxon_verified_at)
        self.archive.refresh_from_db()
        self.assertEqual(self.archive.taxon_status, status)

    def test_bulk_full_image(self):
        """Reopen the confirmed absence when a full-image bbox is set in bulk."""
        self.client.post(
            reverse("caidapp:sequences"),
            {"selected_mediafile_ids": [self.media.pk], "btnBulkProcessing_set_full_image_bbox": "1"},
        )
        self.assert_reopened()

    def test_identity_partial_save(self):
        """Reopen the confirmed absence when only the identity field is saved."""
        self.row.identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        self.row.save(update_fields=["identity"])
        self.assert_reopened()

    def test_bbox_import(self):
        """Reopen the confirmed absence when a bbox is imported for the placeholder."""
        frame = pd.DataFrame(
            [
                dict(
                    mediafile_id=self.media.pk,
                    observation_id=self.row.pk,
                    bbox_cx=0.5,
                    bbox_cy=0.5,
                    bbox_w=0.1,
                    bbox_h=0.1,
                )
            ]
        )
        views._import_observation_dataframe(frame, self.member)
        self.assert_reopened()

    def extract(self):
        """Preview and apply taxon extraction from the file path for the media file."""
        url = self.client.post(
            reverse("caidapp:sequences"), {"btnExtractFilenameMetadata": "1", "selected_mediafile_ids": [self.media.pk]}
        ).url
        data = dict(path_regex=r"^(?P<taxon>[^/]+)/", apply_to_manually_updated="on", force_rewrite_filled_data="on")
        preview = self.client.post(url, dict(data, action="preview"))
        self.assertEqual(
            self.client.post(
                url, dict(data, action="apply", preview_token=preview.context["preview_token"])
            ).status_code,
            302,
        )

    def test_extract_from_absence(self):
        """Reopen the confirmed absence when a taxon is extracted from the file path."""
        TaxonFactory(name="Lynx")
        self.extract()
        self.assert_reopened("TKN")

    def test_extract_new_taxon(self):
        """Drop the verification when the extracted taxon differs from the current one."""
        self.media.observations.update(is_no_detection_placeholder=False, taxon=TaxonFactory(name="Fox"))
        TaxonFactory(name="Lynx")
        self.extract()
        self.assert_reopened("TKN")

    def test_matching_taxon_keeps_review(self):
        """Keep the verification timestamp when the extracted taxon matches the reviewed one."""
        self.media.observations.update(is_no_detection_placeholder=False, taxon=TaxonFactory(name="Lynx"))
        self.extract()
        self.assertEqual(self.media.observations.get().taxon_verified_at, self.row.taxon_verified_at)
