from caidapp import forms
from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    IndividualIdentityFactory,
    MediaFileFactory,
    TaxonFactory,
    UploadedArchiveFactory,
    WorkGroupFactory,
)
from django.test import TestCase
from django.urls import reverse


class WorkgroupMemberManagementTest(TestCase):
    def setUp(self):
        """Create an admin, a regular member, and an outsider for workgroup management checks."""
        self.workgroup = WorkGroupFactory(name="Research team")
        self.admin = CaidUserFactory(admin=True)
        self.admin.workgroup = self.workgroup
        self.admin.workgroup_admin = True
        self.admin.save(update_fields=["workgroup", "workgroup_admin"])
        self.member = CaidUserFactory()
        self.member.workgroup = self.workgroup
        self.member.workgroup_admin = False
        self.member.save(update_fields=["workgroup", "workgroup_admin"])
        self.outsider = CaidUserFactory()

    def test_workgroup_settings_no_longer_contains_user_selector(self):
        """Keep user membership selection out of the general workgroup settings form."""
        form = forms.WorkgroupForm(instance=self.workgroup)

        self.assertNotIn("caidusers", form.fields)

    def test_admin_workflow_edit_preserves_stored_permissions(self):
        """Admin editing rights are fixed, even when changing visible workflows."""
        self.client.force_login(self.admin.user)
        url = reverse("caidapp:workgroup_member_update", args=[self.admin.pk])
        page = self.client.get(url)
        self.assertNotContains(page, 'name="is_observer"')
        self.assertNotContains(page, 'name="can_edit_identity_data"')
        self.assertEqual(self.client.post(url, {"show_reid": "on"}).status_code, 302)
        self.admin.refresh_from_db()
        self.assertTrue(self.admin.show_reid)
        self.assertFalse(self.admin.show_taxon_classification)
        self.assertTrue(self.admin.can_edit_identity_data)

    def test_invalid_identity_rule_opens_settings_section(self):
        """Keep validation feedback visible after submission."""
        self.client.force_login(self.admin.user)
        url = reverse("caidapp:workgroup-update", args=[self.workgroup.pk])
        page = self.client.post(url, {"name": "Research team", "sequence_time_limit": 120, "identity_code_regex": "["})
        self.assertIn("identity_code_regex", page.context["form"].errors)
        self.assertContains(page, 'class="identity-detail-panel workgroup-options" open', count=1)

        self.assertContains(page, 'aria-invalid="true"', count=1)
        self.assertContains(page, 'aria-describedby="id_identity_code_regex_error id_identity_code_regex_helptext"')
        self.assertContains(page, 'id="id_identity_code_regex_error"', count=1)

    def test_edit_permissions_are_enabled_by_default(self):
        """Enable record-edit permissions by default without making new members observers."""
        user = CaidUserFactory()

        self.assertTrue(user.can_edit_taxon_data)
        self.assertTrue(user.can_edit_identity_data)
        self.assertTrue(user.can_edit_other_records)
        self.assertFalse(user.is_observer)

    def test_admin_sees_only_users_from_own_workgroup(self):
        """List only the current workgroup's members with workflow edit links."""
        self.client.force_login(self.admin.user)

        response = self.client.get(reverse("caidapp:workgroup_members"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.admin.user.username)
        self.assertContains(response, self.member.user.username)
        self.assertNotContains(response, self.outsider.user.username)
        self.assertContains(response, reverse("caidapp:workgroup_member_update", args=[self.member.pk]))

    def test_regular_member_cannot_open_workgroup_user_list(self):
        """Deny the workgroup member list to regular members."""
        self.client.force_login(self.member.user)

        response = self.client.get(reverse("caidapp:workgroup_members"))

        self.assertEqual(response.status_code, 403)

    def test_member_cannot_change_workflows_through_personal_forms(self):
        """Ignore workflow and admin fields a regular member posts through the welcome and settings forms."""
        self.member.show_taxon_classification = False
        self.member.show_reid = True
        self.member.save(update_fields=["show_taxon_classification", "show_reid"])
        self.client.force_login(self.member.user)

        for route in ("wellcome", "update_caiduser"):
            with self.subTest(route=route):
                url = reverse(f"caidapp:{route}")
                page = self.client.get(url)
                self.assertNotContains(page, 'name="show_taxon_classification"')
                self.assertNotContains(page, 'name="show_reid"')
                response = self.client.post(
                    url,
                    {
                        "show_taxon_classification": "on",
                        "show_reid": "",
                        "workgroup_admin": "on",
                        "show_wellcome_message_on_next_login": "on",
                        "timezone": "UTC",
                    },
                )
                self.assertEqual(response.status_code, 302)
                self.member.refresh_from_db()
                self.assertFalse(self.member.show_taxon_classification)
                self.assertTrue(self.member.show_reid)
                self.assertFalse(self.member.workgroup_admin)
                self.assertTrue(self.member.show_wellcome_message_on_next_login)

    def test_admin_can_change_permitted_workflow_preferences(self):
        """Let a workgroup admin change only the workflow preferences each personal form offers."""
        self.client.force_login(self.admin.user)
        welcome = reverse("caidapp:wellcome")
        page = self.client.get(welcome)
        self.assertContains(page, 'name="show_taxon_classification"')
        self.assertNotContains(page, 'name="show_reid"')
        self.assertRedirects(self.client.post(welcome, {"show_reid": ""}), reverse("caidapp:home"))
        self.admin.refresh_from_db()
        self.assertFalse(self.admin.show_taxon_classification)
        self.assertTrue(self.admin.show_reid)

        settings = reverse("caidapp:update_caiduser")
        page = self.client.get(settings)
        self.assertContains(page, 'name="show_taxon_classification"')
        self.assertContains(page, 'name="show_reid"')
        response = self.client.post(settings, {"show_taxon_classification": "on", "timezone": "UTC"})
        self.assertEqual(response.status_code, 302)
        self.admin.refresh_from_db()
        self.assertTrue(self.admin.show_taxon_classification)
        self.assertFalse(self.admin.show_reid)

    def test_observer_can_save_and_dismiss_welcome_with_no_record_edit_permissions(self):
        """Let an observer save or dismiss the welcome page without gaining workflows or edit permissions."""
        self.member.is_observer = True
        self.member.can_edit_other_records = False
        self.member.show_taxon_classification = False
        self.member.show_reid = False
        self.member.save()
        self.client.force_login(self.member.user)

        welcome = reverse("caidapp:wellcome")
        self.assertContains(self.client.get(welcome), "Save and continue")
        for show_again in ("on", ""):
            with self.subTest(show_again=show_again):
                response = self.client.post(
                    welcome,
                    {
                        "show_wellcome_message_on_next_login": show_again,
                        "show_taxon_classification": "on",
                        "show_reid": "on",
                        "can_edit_other_records": "on",
                        "is_observer": "",
                    },
                )
                self.assertRedirects(response, reverse("caidapp:home"))
                self.member.refresh_from_db()
                self.assertEqual(self.member.show_wellcome_message_on_next_login, bool(show_again))
                self.assertFalse(self.member.show_taxon_classification)
                self.assertFalse(self.member.show_reid)
                self.assertTrue(self.member.is_observer)
                self.assertFalse(self.member.can_edit_other_records)
                for area in ("taxon", "identity", "other"):
                    self.assertFalse(self.member.can_edit(area))
        self.assertEqual(self.client.post(reverse("caidapp:update_caiduser"), {"timezone": "UTC"}).status_code, 403)

    def test_admin_can_update_member_workflow_access(self):
        """Allow an admin to change another member's visible workflows."""
        self.client.force_login(self.admin.user)

        response = self.client.post(
            reverse("caidapp:workgroup_member_update", args=[self.member.pk]),
            {"show_taxon_classification": "on"},
        )

        self.assertRedirects(response, reverse("caidapp:workgroup_members"))
        self.member.refresh_from_db()
        self.assertTrue(self.member.show_taxon_classification)
        self.assertFalse(self.member.show_reid)

    def test_admin_can_make_member_read_only_observer(self):
        """Disable all edit permissions when an admin makes a member a read-only observer."""
        self.client.force_login(self.admin.user)

        response = self.client.post(
            reverse("caidapp:workgroup_member_update", args=[self.member.pk]),
            {"is_observer": "on"},
        )

        self.assertRedirects(response, reverse("caidapp:workgroup_members"))
        self.member.refresh_from_db()
        self.assertTrue(self.member.is_observer)
        self.assertFalse(self.member.can_edit_taxon_data)
        self.assertFalse(self.member.can_edit_identity_data)
        self.assertFalse(self.member.can_edit_other_records)

    def test_workgroup_admin_cannot_be_made_observer(self):
        """Reject making a workgroup admin an observer and keep the existing role."""
        self.client.force_login(self.admin.user)

        response = self.client.post(
            reverse("caidapp:workgroup_member_update", args=[self.admin.pk]),
            {"is_observer": "on"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "A workgroup admin cannot be a read-only observer.")
        self.admin.refresh_from_db()
        self.assertFalse(self.admin.is_observer)

    def test_observer_cannot_submit_changes(self):
        """Reject observer writes with one visible permission explanation."""
        self.member.is_observer = True
        self.member.save(update_fields=["is_observer"])
        self.client.force_login(self.member.user)

        response = self.client.post(reverse("caidapp:update_caiduser"), {"timezone": "UTC"})

        self.assertEqual(response.status_code, 403)
        self.assertContains(response, "Editing not allowed", status_code=403)
        self.assertContains(response, "alert alert-warning", status_code=403)
        self.assertEqual(response.content.count(b"Read-only observers cannot modify records."), 1)

    def test_member_without_other_permission_cannot_change_other_records(self):
        """Deny edits to other record types when the member lacks that permission."""
        self.member.can_edit_other_records = False
        self.member.save(update_fields=["can_edit_other_records"])
        self.client.force_login(self.member.user)

        response = self.client.post(reverse("caidapp:update_caiduser"), {"timezone": "UTC"})

        self.assertEqual(response.status_code, 403)

    def test_member_without_taxon_permission_cannot_update_taxon(self):
        """Deny taxon edits and preserve the taxon name when taxon permission is disabled."""
        taxon = TaxonFactory()
        self.member.can_edit_taxon_data = False
        self.member.save(update_fields=["can_edit_taxon_data"])
        self.client.force_login(self.member.user)

        response = self.client.post(reverse("caidapp:update_taxon", args=[taxon.pk]), {"name": "Changed"})

        self.assertEqual(response.status_code, 403)
        taxon.refresh_from_db()
        self.assertNotEqual(taxon.name, "Changed")

    def test_member_without_identity_permission_cannot_update_identity(self):
        """Deny identity edits and preserve the identity name when identity permission is disabled."""
        identity = IndividualIdentityFactory(owner_workgroup=self.workgroup)
        self.member.can_edit_identity_data = False
        self.member.save(update_fields=["can_edit_identity_data"])
        self.client.force_login(self.member.user)

        response = self.client.post(
            reverse("caidapp:individual_identity_update", args=[identity.pk]),
            {"name": "Changed"},
        )

        self.assertEqual(response.status_code, 403)
        identity.refresh_from_db()
        self.assertNotEqual(identity.name, "Changed")

    def test_member_without_identity_permission_cannot_tamper_via_taxon_form(self):
        """Reject a hidden identity change submitted through a taxon-edit form."""
        archive = UploadedArchiveFactory(owner=self.member)
        mediafile = MediaFileFactory(parent=archive)
        taxon = TaxonFactory()
        current_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup)
        other_identity = IndividualIdentityFactory(owner_workgroup=self.workgroup)
        observation = AnimalObservationFactory(
            mediafile=mediafile,
            taxon=taxon,
            identity=current_identity,
        )
        self.member.can_edit_taxon_data = True
        self.member.can_edit_identity_data = False
        self.member.save(update_fields=["can_edit_taxon_data", "can_edit_identity_data"])
        self.client.force_login(self.member.user)

        response = self.client.post(
            reverse("caidapp:missing_taxon_annotation_for_mediafile", args=[mediafile.pk]),
            {
                "observations-TOTAL_FORMS": "1",
                "observations-INITIAL_FORMS": "1",
                "observations-MIN_NUM_FORMS": "0",
                "observations-MAX_NUM_FORMS": "1000",
                "observations-0-id": str(observation.pk),
                "observations-0-taxon": str(taxon.pk),
                "observations-0-identity": str(other_identity.pk),
            },
        )

        self.assertEqual(response.status_code, 403)
        observation.refresh_from_db()
        self.assertEqual(observation.identity, current_identity)

    def test_admin_cannot_update_user_from_another_workgroup(self):
        """Hide another workgroup's member from the workflow update endpoint."""
        self.client.force_login(self.admin.user)

        response = self.client.post(
            reverse("caidapp:workgroup_member_update", args=[self.outsider.pk]),
            {"show_taxon_classification": "on", "show_reid": "on"},
        )

        self.assertEqual(response.status_code, 404)

    def test_regular_member_cannot_change_own_workflow_access(self):
        """Ignore regular members' attempts to change their own workflow visibility."""
        self.client.force_login(self.member.user)
        self.member.refresh_from_db()
        self.member.show_taxon_classification = True
        self.member.show_reid = True
        self.member.save(update_fields=["show_taxon_classification", "show_reid"])

        response = self.client.post(
            reverse("caidapp:update_caiduser"),
            {
                "show_taxon_classification": "",
                "show_reid": "",
                "timezone": self.member.timezone,
            },
        )

        self.assertEqual(response.status_code, 302)
        self.member.refresh_from_db()
        self.assertTrue(self.member.show_taxon_classification)
        self.assertTrue(self.member.show_reid)

    def test_admin_can_change_own_workflow_access(self):
        """Allow workgroup admins to change their own workflow visibility."""
        self.client.force_login(self.admin.user)
        self.admin.refresh_from_db()
        self.admin.show_taxon_classification = True
        self.admin.show_reid = True
        self.admin.save(update_fields=["show_taxon_classification", "show_reid"])

        response = self.client.post(
            reverse("caidapp:update_caiduser"),
            {"timezone": self.admin.timezone},
        )

        self.assertEqual(response.status_code, 302)
        self.admin.refresh_from_db()
        self.assertFalse(self.admin.show_taxon_classification)
        self.assertFalse(self.admin.show_reid)
