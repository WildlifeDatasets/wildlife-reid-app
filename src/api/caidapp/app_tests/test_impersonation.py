from caidapp.app_tests.factories import CaidUserFactory, WorkGroupFactory
from caidapp.forms import UserSelectForm
from caidapp.user_labels import format_user_label
from django.contrib.auth import SESSION_KEY, get_user_model
from django.test import TestCase
from django.urls import reverse


class ImpersonationTest(TestCase):
    def setUp(self):
        """Create an original administrator, another administrator, and a user."""
        self.admin = CaidUserFactory(
            user__is_superuser=True,
            user__is_staff=True,
            user__first_name="Original",
            user__last_name="Admin",
        ).user
        self.other_admin = CaidUserFactory(user__is_superuser=True, user__is_staff=True).user
        self.member = CaidUserFactory().user
        self.client.force_login(self.admin)

    def test_choices_include_name_email_and_username(self):
        """Distinguish accounts even when their display names match."""
        label = UserSelectForm().fields["user"].label_from_instance(self.admin)
        for value in ("Original Admin", self.admin.email, self.admin.username):
            self.assertIn(value, label)

    def test_label_handles_missing_name_and_email(self):
        """Keep accounts without profile details identifiable."""
        user = get_user_model()(username="unique-login")
        self.assertEqual(format_user_label(user), "unique-login")

    def test_repeated_impersonation_returns_to_authenticated_account(self):
        """Switch through a second administrator without losing the original login."""
        for target in (self.other_admin, self.member):
            response = self.client.post(reverse("caidapp:impersonate_user"), {"user": target.pk})
            self.assertRedirects(response, reverse("caidapp:home"), fetch_redirect_response=False)
            self.assertEqual(self.client.session["original_user_id"], self.admin.pk)
            self.assertEqual(self.client.session["impersonate_user_id"], target.pk)
            self.assertEqual(self.client.session[SESSION_KEY], str(self.admin.pk))

        response = self.client.get(reverse("caidapp:notifications"))
        self.assertEqual(response.wsgi_request.user.pk, self.member.pk)
        self.assertContains(response, f'title="Return to {format_user_label(self.admin)}"')

        response = self.client.get(reverse("caidapp:stop_impersonation"))
        self.assertRedirects(response, reverse("caidapp:home"), fetch_redirect_response=False)
        self.assertNotIn("impersonate_user_id", self.client.session)
        self.assertNotIn("original_user_id", self.client.session)
        response = self.client.get(reverse("caidapp:notifications"))
        self.assertEqual(response.wsgi_request.user.pk, self.admin.pk)

    def test_legacy_overwritten_original_does_not_change_return_account(self):
        """Use the authenticated account even for sessions created before the fix."""
        session = self.client.session
        session["original_user_id"] = self.other_admin.pk
        session["impersonate_user_id"] = self.member.pk
        session.save()
        response = self.client.get(reverse("caidapp:notifications"))
        self.assertContains(response, f'title="Return to {format_user_label(self.admin)}"')
        self.client.get(reverse("caidapp:stop_impersonation"))
        self.assertEqual(self.client.session[SESSION_KEY], str(self.admin.pk))

    def test_switch_from_observer_preserves_original_account(self):
        """Allow switching even from a read-only account."""
        self.member.caiduser.is_observer = True
        self.member.caiduser.save(update_fields=["is_observer"])
        url = reverse("caidapp:impersonate_user")
        self.client.post(url, {"user": self.member.pk})
        response = self.client.get(url)
        self.assertContains(response, "Switch impersonated user")
        self.assertContains(response, "Impersonation active")
        self.assertNotContains(response, "Admin Tools")
        response = self.client.post(url, {"user": self.other_admin.pk})
        self.assertRedirects(response, reverse("caidapp:home"), fetch_redirect_response=False)
        self.assertEqual(self.client.session["impersonate_user_id"], self.other_admin.pk)
        self.assertEqual(self.client.session[SESSION_KEY], str(self.admin.pk))
        self.client.get(reverse("caidapp:stop_impersonation"))
        self.assertNotIn("impersonate_user_id", self.client.session)

    def test_regular_user_cannot_impersonate_even_with_stale_session(self):
        """Reject unauthorized requests and discard stale impersonation state."""
        self.client.force_login(self.member)
        session = self.client.session
        session["impersonate_user_id"] = self.admin.pk
        session["original_user_id"] = self.admin.pk
        session.save()
        url = reverse("caidapp:impersonate_user")
        self.assertEqual(self.client.get(url).status_code, 403)
        self.assertEqual(self.client.post(url, {"user": self.other_admin.pk}).status_code, 403)
        self.assertNotIn("impersonate_user_id", self.client.session)

    def test_revoked_superuser_cannot_continue_impersonation(self):
        """End impersonation when the authenticating account loses privileges."""
        url = reverse("caidapp:impersonate_user")
        self.client.post(url, {"user": self.member.pk})
        self.admin.is_superuser = False
        self.admin.save(update_fields=["is_superuser"])
        self.assertEqual(self.client.get(url).status_code, 403)
        self.assertNotIn("impersonate_user_id", self.client.session)

    def test_filter_by_workgroup_and_role_and_warn_about_missing_admin(self):
        """Show active group administrators and identify unmanaged groups."""
        group = WorkGroupFactory(name="Managed group")
        empty = WorkGroupFactory(name="Empty group")
        group_admin = CaidUserFactory(workgroup=group, workgroup_admin=True).user
        member = CaidUserFactory(workgroup=group).user
        inactive = CaidUserFactory(workgroup=empty, workgroup_admin=True, user__is_active=False).user
        for user, workgroup, is_admin in ((group_admin, group, True), (member, group, False), (inactive, empty, True)):
            profile = user.caiduser
            profile.workgroup = workgroup
            profile.workgroup_admin = is_admin
            profile.save(update_fields=["workgroup", "workgroup_admin"])
        url = reverse("caidapp:impersonate_user")
        response = self.client.get(url, {"workgroup": group.pk, "role": "admin"})
        self.assertContains(response, "No group administrator")
        self.assertContains(response, "Empty group")
        self.assertEqual(list(response.context["form"].fields["user"].queryset), [group_admin])
        # A personal workgroup with the same name can still appear in the workgroup filter.
        self.assertNotIn(inactive.username, str(response.context["form"]["user"]))
        self.assertEqual({g.pk: g.admin_count for g in response.context["groups"]}[empty.pk], 0)
        self.assertContains(response, "Group admin")
        response = self.client.post(f"{url}?workgroup={group.pk}&role=admin", {"user": member.pk})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("impersonate_user_id", self.client.session)

    def test_inactive_target_is_rejected(self):
        """Prevent impersonation of inactive accounts."""
        self.member.is_active = False
        self.member.save(update_fields=["is_active"])
        response = self.client.post(reverse("caidapp:impersonate_user"), {"user": self.member.pk})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("impersonate_user_id", self.client.session)
