"""Regression coverage for identity changes reviewed in different tabs."""

from caidapp.models import IndividualIdentity
from django.test import TestCase
from django.urls import reverse

from .factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)


class IdentityReviewTest(TestCase):
    def setUp(self):
        """Log in a workgroup admin and create a finished upload."""
        self.member = CaidUserFactory(workgroup_admin=True)
        self.client.force_login(self.member.user)
        self.archive = UploadedArchiveFactory(owner=self.member, import_finished=True)

    def identity(self, name, code, juvenile=""):
        """Create an identity with the given name and codes in the member's workgroup."""
        return IndividualIdentityFactory(owner_workgroup=self.member.workgroup, name=name, code=code, juv_code=juvenile)

    def observation(self, name="North", **kwargs):
        """Create an observation on a media file whose path encodes a code, name and juvenile code."""
        file = MediaFileFactory(parent=self.archive, original_filename=f"K17/{name}/P17/file.jpg")
        return AnimalObservationFactory(mediafile=file, **kwargs)

    def preview(self, *rows, folders=False):
        """Preview filename metadata extraction for the rows and return the URL and data needed to apply it."""
        location = self.client.post(
            reverse("caidapp:sequences"),
            {"btnExtractFilenameMetadata": "1", "selected_mediafile_ids": [row.mediafile_id for row in rows]},
        ).url
        data = dict(
            path_regex=r"^(?P<code>[^/]+)/(?P<unique_name>[^/]+)/(?P<juv_code>[^/]+)/", force_rewrite_filled_data="on"
        )
        if folders:
            data = {"directory_mapping": '{"code":0,"unique_name":1,"juv_code":2}'}
        preview = self.client.post(location, dict(data, action="preview"))
        self.assertTrue(preview.context["preview_token"])
        return location, dict(data, action="apply", preview_token=preview.context["preview_token"])

    def test_conflicting_shared_profile_is_untouched(self):
        """Leave a shared identity and the selected observation untouched when extracted values conflict with it."""
        shared = self.identity("Original", "K17", "P17")
        outside = self.observation(identity=shared)
        selected = self.observation(identity=None)
        response = self.client.post(*self.preview(selected))
        self.assertEqual(response.status_code, 302)
        shared.refresh_from_db()
        selected.refresh_from_db()
        outside.refresh_from_db()
        self.assertEqual((shared.name, shared.code, shared.juv_code), ("Original", "K17", "P17"))
        self.assertIsNone(selected.identity_id)
        self.assertEqual(outside.identity, shared)

    def test_changed_match_outside_selection_invalidates_preview(self):
        """Reject the apply step when a matching identity changed after the preview."""
        shared = self.identity("North", "K17", "P17")
        self.observation(identity=shared)
        selected = self.observation(identity=None)
        args = self.preview(selected)
        shared.name = "Reviewed elsewhere"
        shared.save()
        self.assertContains(self.client.post(*args), "Nothing was saved")
        selected.refresh_from_db()
        self.assertIsNone(selected.identity_id)
        shared.refresh_from_db()
        self.assertEqual(shared.name, "Reviewed elsewhere")

    def test_matching_profile_reassigns_only_selected_row(self):
        """Reassign only the selected observation to the matching identity and clear its representative flag."""
        shared = self.identity("North", "K17", "P17")
        old = self.identity("South", "K18")
        selected = self.observation(identity=old, identity_is_representative=True)
        outside = self.observation(identity=old)
        self.client.post(*self.preview(selected))
        selected.refresh_from_db()
        outside.refresh_from_db()
        self.assertEqual(selected.identity, shared)
        self.assertFalse(selected.identity_is_representative)
        self.assertEqual(outside.identity, old)

    def test_repeated_values_create_one_identity_with_both_codes(self):
        """Create one identity carrying both codes for observations with identical extracted values."""
        rows = [self.observation(identity=None) for _ in range(2)]
        self.client.post(*self.preview(*rows, folders=True))
        identity = IndividualIdentity.objects.get(code="K17", juv_code="P17")
        for row in rows:
            row.refresh_from_db()
            self.assertEqual(row.identity, identity)

    def test_inconsistent_names_for_new_code_are_skipped(self):
        """Create no identity when one new code is paired with different names."""
        self.client.post(*self.preview(self.observation(identity=None), self.observation("South", identity=None)))
        self.assertFalse(IndividualIdentity.objects.filter(code="K17").exists())

    def bulk(self, source, target):
        """Preview and confirm a bulk merge of the source identity into the target."""
        url = reverse("caidapp:merge_selected_identities")
        data = {"suggestions": [f"{source.pk}|{target.pk}"]}
        preview = self.client.post(url, data)
        if preview.status_code == 200:
            return self.client.post(url, dict(data, batch_review=preview.context["batch_review"]))
        return preview

    def test_bulk_preserves_codes(self):
        """Carry the source identity's codes over to a target without codes in a bulk merge."""
        source = self.identity("Source", "K17", "P17")
        target = self.identity("Target", "")
        self.bulk(source, target)
        target.refresh_from_db()
        self.assertEqual((target.code, target.juv_code), ("K17", "P17"))
        self.assertFalse(IndividualIdentity.objects.filter(pk=source.pk).exists())

    def test_conflicts_need_explicit_choices(self):
        """Require an explicit code choice when both identities have codes and note the discarded ones."""
        source = self.identity("Source", "K17", "P17")
        target = self.identity("Target", "K18", "P18")
        self.bulk(source, target)
        url = reverse("caidapp:merge_identities", args=[source.pk, target.pk])
        data = dict(name="Target", sex="U", coat_type="U", merge_review=self.client.get(url).context["merge_review"])
        self.assertContains(self.client.post(url, data), "Choose which code to keep")
        self.assertEqual(self.client.post(url, dict(data, code="K17", juv_code="P18")).status_code, 302)
        target.refresh_from_db()
        self.assertEqual((target.code, target.juv_code), ("K17", "P18"))
        self.assertIn("P17", target.note)
        self.assertIn("K18", target.note)

    def test_merge_rejects_new_assignment_after_review(self):
        """Reject a reviewed merge after a new observation was assigned to the source identity."""
        source = self.identity("Source", "K17")
        target = self.identity("Target", "")
        url = reverse("caidapp:merge_identities", args=[source.pk, target.pk])
        token = self.client.get(url).context["merge_review"]
        row = self.observation(identity=source)
        self.client.post(url, dict(name="Target", sex="U", coat_type="U", merge_review=token))
        row.refresh_from_db()
        self.assertEqual(row.identity, source)

    def test_duplicate_matches_are_never_picked_by_row_order(self):
        """Leave the observation unassigned when two identities match the extracted values."""
        for _ in range(2):
            self.identity("North", "K17", "P17")
        row = self.observation(identity=None)
        self.client.post(*self.preview(row))
        row.refresh_from_db()
        self.assertIsNone(row.identity_id)

    def test_identity_created_after_preview_requires_another_review(self):
        """Reject the apply step when a matching identity was created after the preview."""
        row = self.observation(identity=None)
        args = self.preview(row)
        self.identity("North", "K17", "P17")
        self.assertContains(self.client.post(*args), "Nothing was saved")
        row.refresh_from_db()
        self.assertIsNone(row.identity_id)
        self.assertEqual(IndividualIdentity.objects.filter(code="K17").count(), 1)

    def test_reviewed_merge_keeps_single_codes_even_if_posted_blank(self):
        """Keep each identity's only code in a reviewed merge even when blank codes are posted."""
        source = self.identity("Source", "K17")
        target = self.identity("Target", "", "P18")
        url = reverse("caidapp:merge_identities", args=[source.pk, target.pk])
        token = self.client.get(url).context["merge_review"]
        self.client.post(url, dict(name="Target", sex="U", coat_type="U", code="", juv_code="", merge_review=token))
        target.refresh_from_db()
        self.assertEqual((target.code, target.juv_code), ("K17", "P18"))
        self.assertFalse(IndividualIdentity.objects.filter(pk=source.pk).exists())
