"""One Uploads page lists every upload, with filters instead of separate pages."""

from django.test import TestCase
from django.urls import reverse

from .factories import CaidUserFactory, UploadedArchiveFactory


class UploadsPageTest(TestCase):
    """Camera trap checks, identification and reference uploads share one list."""

    def setUp(self):
        """Create one upload of each kind for a workgroup admin."""
        self.member = CaidUserFactory()
        self.member.workgroup_admin = True
        self.member.show_base_dataset = True
        self.member.save(update_fields=["workgroup_admin", "show_base_dataset"])
        self.client.force_login(self.member.user)
        self.check = UploadedArchiveFactory(owner=self.member, name="Check upload")
        self.identification = UploadedArchiveFactory(
            owner=self.member, name="Identification upload", is_for_identification=True, contains_identities=False
        )
        self.reference = UploadedArchiveFactory(
            owner=self.member, name="Reference upload", is_for_identification=True, contains_identities=True
        )

    def listed(self, **params):
        """Return the names of the uploads listed for the given query."""
        response = self.client.get(reverse("caidapp:uploads"), params)
        self.assertEqual(response.status_code, 200)
        return {archive.name for archive in response.context["page_obj"]}

    def test_all_uploads_are_listed_by_default(self):
        """Every kind of upload appears without a filter."""
        self.assertEqual(self.listed(), {"Check upload", "Identification upload", "Reference upload"})

    def test_type_filters(self):
        """Each filter keeps only its kind of upload."""
        self.assertEqual(self.listed(type="checks"), {"Check upload"})
        self.assertEqual(self.listed(type="identification"), {"Identification upload"})
        self.assertEqual(self.listed(type="references"), {"Reference upload"})

    def test_identification_filter_can_include_references(self):
        """The member setting that mixes references into identification uploads still applies."""
        self.member.show_base_between_regular_uploads = True
        self.member.save(update_fields=["show_base_between_regular_uploads"])
        self.assertEqual(self.listed(type="identification"), {"Identification upload", "Reference upload"})

    def test_unknown_type_lists_everything(self):
        """An unknown filter value falls back to all uploads."""
        self.assertEqual(len(self.listed(type="bogus")), 3)

    def test_identification_uploads_use_their_own_row(self):
        """Identification uploads keep their identification status and actions in the shared list."""
        response = self.client.get(reverse("caidapp:uploads"))
        self.assertContains(response, f'id="identification-upload-{self.identification.pk}"')
        self.assertNotContains(response, f'id="identification-upload-{self.check.pk}"')

    def test_reference_filter_is_only_offered_to_admins_who_enabled_it(self):
        """Members without the reference setting do not see the References filter."""
        self.assertContains(self.client.get(reverse("caidapp:uploads")), "?type=references")
        self.member.show_base_dataset = False
        self.member.save(update_fields=["show_base_dataset"])
        self.assertNotContains(self.client.get(reverse("caidapp:uploads")), "?type=references")

    def test_old_upload_pages_redirect(self):
        """Bookmarks to the identification and reference lists open the filtered Uploads page."""
        uploads = reverse("caidapp:uploads")
        self.assertRedirects(
            self.client.get(reverse("caidapp:uploads_identities")),
            f"{uploads}?type=identification",
            fetch_redirect_response=False,
        )
        self.assertRedirects(
            self.client.get(reverse("caidapp:uploads_known_identities")),
            f"{uploads}?type=references",
            fetch_redirect_response=False,
        )

    def test_sidebar_links_to_uploads(self):
        """The sidebar offers the Uploads page on every page."""
        response = self.client.get(reverse("caidapp:observations"))
        self.assertContains(response, f'<a class="nav-link" href="{reverse("caidapp:uploads")}"')
        self.assertContains(response, "<span>Uploads</span>", html=True)

    def test_upload_detail_returns_to_uploads(self):
        """An identification upload's detail page leads back to the Uploads page."""
        response = self.client.get(reverse("caidapp:uploadedarchive_detail", args=[self.identification.pk]))
        self.assertContains(response, f'<a class="identity-detail-back" href="{reverse("caidapp:uploads")}">')
