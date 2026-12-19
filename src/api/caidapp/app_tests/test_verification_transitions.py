"""A no-detection review is never a review of a newly assigned object."""

import pandas as pd
from django.test import TestCase
from django.urls import reverse

from caidapp import views
from caidapp.views_mediafile import _confirm_no_detection_in_full_editor

from .factories import (
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
)


class VerificationTransitionsTest(TestCase):
    def setUp(self):
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member, taxon_status="TV")
        self.media = MediaFileFactory(parent=self.archive, original_filename="Lynx/file.jpg")
        _confirm_no_detection_in_full_editor(self.media, self.member)
        self.row = self.media.observations.get()

    def assert_reopened(self, status="TAID"):
        current = self.media.observations.get()
        self.assertEqual(current.uuid, self.row.uuid)
        self.assertFalse(current.is_no_detection_placeholder)
        self.assertFalse(current.taxon_verified)
        self.assertIsNone(current.taxon_verified_at)
        self.archive.refresh_from_db()
        self.assertEqual(self.archive.taxon_status, status)

    def test_bulk_full_image(self):
        self.client.post(
            reverse("caidapp:sequences"),
            {"selected_mediafile_ids": [self.media.pk], "btnBulkProcessing_set_full_image_bbox": "1"},
        )
        self.assert_reopened()

    def test_identity_partial_save(self):
        self.row.identity = IndividualIdentityFactory(owner_workgroup=self.member.workgroup)
        self.row.save(update_fields=["identity"])
        self.assert_reopened()

    def test_bbox_import(self):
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
        TaxonFactory(name="Lynx")
        self.extract()
        self.assert_reopened("TKN")

    def test_extract_new_taxon(self):
        self.media.observations.update(is_no_detection_placeholder=False, taxon=TaxonFactory(name="Fox"))
        TaxonFactory(name="Lynx")
        self.extract()
        self.assert_reopened("TKN")

    def test_matching_taxon_keeps_review(self):
        self.media.observations.update(is_no_detection_placeholder=False, taxon=TaxonFactory(name="Lynx"))
        self.extract()
        self.assertEqual(self.media.observations.get().taxon_verified_at, self.row.taxon_verified_at)
