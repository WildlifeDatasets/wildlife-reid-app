from caidapp.app_tests.factories import CaidUserFactory
from caidapp.models import Locality
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse


class LocalityCoordinatePrecisionTest(TestCase):
    def setUp(self):
        """Authenticate a user who can create and edit localities."""
        self.owner = CaidUserFactory(admin=True)
        self.client.force_login(self.owner.user)
        self.create_url = reverse("caidapp:update_locality")
        self.data = {"name": "GP02", "location": "49.123456789, 13.654321987"}

    def test_rounding_is_the_default(self):
        """Round coordinates when no precision is supplied and allow blank locations."""
        self.assertIs(self.client.get(self.create_url).context["form"]["preserve_exact_coordinates"].value(), False)
        response = self.client.post(self.create_url, self.data)
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        locality = Locality.objects.get(owner=self.owner, name="GP02")
        self.assertFalse(locality.preserve_exact_coordinates)
        self.assertEqual(locality.location, "49.123,13.654")

        response = self.client.post(self.create_url, {"name": "No coordinates", "preserve_exact_coordinates": "True"})
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        locality = Locality.objects.get(owner=self.owner, name="No coordinates")
        self.assertFalse(locality.location)
        self.assertTrue(locality.preserve_exact_coordinates)

    def test_precision_is_saved_and_can_be_changed(self):
        """Keep exact coordinates until rounding is selected again."""
        response = self.client.post(self.create_url, {**self.data, "preserve_exact_coordinates": "True"})
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        locality = Locality.objects.get(owner=self.owner, name="GP02")
        self.assertTrue(locality.preserve_exact_coordinates)
        self.assertEqual(locality.location, "49.123456789,13.654321987")
        edit_url = reverse("caidapp:update_locality", args=[locality.pk])
        self.assertIs(self.client.get(edit_url).context["form"]["preserve_exact_coordinates"].value(), True)

        self.client.post(edit_url, self.data)
        locality.refresh_from_db()
        self.assertTrue(locality.preserve_exact_coordinates)
        self.assertEqual(locality.location, "49.123456789,13.654321987")

        self.client.post(edit_url, {**self.data, "preserve_exact_coordinates": "False"})
        locality.refresh_from_db()
        self.assertFalse(locality.preserve_exact_coordinates)
        self.assertEqual(locality.location, "49.123,13.654")

    def test_workgroup_default_applies_to_new_localities_only(self):
        """Let an administrator set the default and members override it on creation."""
        workgroup = self.owner.workgroup
        member = CaidUserFactory()
        member.workgroup = workgroup
        member.workgroup_admin = False
        member.save(update_fields=["workgroup", "workgroup_admin"])
        existing = Locality.objects.create(owner=member, name="Existing", location="49.123,13.654")
        settings_url = reverse("caidapp:workgroup-update", args=[workgroup.pk])
        response = self.client.post(
            settings_url,
            {
                "name": workgroup.name,
                "sequence_time_limit": workgroup.sequence_time_limit,
                "preserve_exact_locality_coordinates_by_default": "on",
            },
        )
        self.assertRedirects(response, reverse("caidapp:home"), fetch_redirect_response=False)
        workgroup.refresh_from_db()
        self.assertTrue(workgroup.preserve_exact_locality_coordinates_by_default)

        self.client.force_login(member.user)
        self.assertEqual(self.client.get(settings_url).status_code, 403)
        self.assertIs(self.client.get(self.create_url).context["form"]["preserve_exact_coordinates"].value(), True)
        edit_url = reverse("caidapp:update_locality", args=[existing.pk])
        self.assertIs(self.client.get(edit_url).context["form"]["preserve_exact_coordinates"].value(), False)

        response = self.client.post(self.create_url, self.data)
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        self.assertEqual(Locality.objects.get(owner=member, name="GP02").location, "49.123456789,13.654321987")
        response = self.client.post(
            self.create_url, {**self.data, "name": "GP03", "preserve_exact_coordinates": "False"}
        )
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        self.assertEqual(Locality.objects.get(owner=member, name="GP03").location, "49.123,13.654")

    def test_import_uses_workgroup_default_for_new_locality(self):
        """Apply the group's default when the spreadsheet creates a locality."""
        workgroup = self.owner.workgroup
        workgroup.preserve_exact_locality_coordinates_by_default = True
        workgroup.save(update_fields=["preserve_exact_locality_coordinates_by_default"])
        upload = SimpleUploadedFile(
            "localities.csv",
            b'name,location\nGP02,"49.123456789,13.654321987"\n',
            content_type="text/csv",
        )
        response = self.client.post(reverse("caidapp:import_localities"), {"spreadsheet_file": upload})
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        locality = Locality.objects.get(owner=self.owner, name="GP02")
        self.assertTrue(locality.preserve_exact_coordinates)
        self.assertEqual(locality.location, "49.123456789,13.654321987")

    def test_import_respects_existing_precision(self):
        """Apply the saved precision when a spreadsheet updates the coordinates."""
        locality = Locality.objects.create(owner=self.owner, name="GP02", preserve_exact_coordinates=True)
        upload = SimpleUploadedFile(
            "localities.csv",
            f'id,name,location\n{locality.pk},GP02,"49.123456789,13.654321987"\n'.encode(),
            content_type="text/csv",
        )
        response = self.client.post(reverse("caidapp:import_localities"), {"spreadsheet_file": upload})
        self.assertRedirects(response, reverse("caidapp:localities"), fetch_redirect_response=False)
        locality.refresh_from_db()
        self.assertTrue(locality.preserve_exact_coordinates)
        self.assertEqual(locality.location, "49.123456789,13.654321987")

    def test_invalid_coordinates_do_not_create_locality(self):
        """Show a field error before saving an invalid coordinate pair."""
        response = self.client.post(
            self.create_url, {**self.data, "location": "49,123,13,654", "preserve_exact_coordinates": "True"}
        )
        self.assertFormError(
            response.context["form"],
            "location",
            "Enter latitude and longitude in decimal degrees, separated by a comma.",
        )
        self.assertFalse(Locality.objects.filter(owner=self.owner, name="GP02").exists())
