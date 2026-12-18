from urllib.parse import parse_qs, urlencode, urlparse

from django.contrib.auth import SESSION_KEY, get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse


@override_settings(
    ACCOUNT_DEFAULT_HTTP_PROTOCOL="https",
    SOCIALACCOUNT_PROVIDERS={
        "google": {
            "APP": {"client_id": "migration-test-client", "secret": "migration-test-secret", "key": ""},
            "SCOPE": ["profile", "email"],
            "AUTH_PARAMS": {"access_type": "online"},
        }
    },
)
class AuthenticationTest(TestCase):
    def test_dashboard_requires_login(self):
        """Send anonymous visitors to sign-in with a return path to the dashboard."""
        response = self.client.get(reverse("caidapp:home"))
        self.assertRedirects(response, f'{reverse("account_login")}?next={reverse("caidapp:home")}')

    def test_public_landing_page(self):
        """Anonymous visitors can learn about the app before signing in."""
        response = self.client.get("/")
        self.assertTemplateUsed(response, "caidapp/landing.html")
        self.assertContains(response, reverse("account_login"))
        self.assertContains(response, "SS05010008-V9")
        self.assertNotContains(response, reverse("google_login"))

    def test_signed_in_entry_points(self):
        """Existing sessions continue directly to the dashboard."""
        self.client.force_login(get_user_model().objects.create_user(username="visitor"))
        for path in ("/", reverse("caidapp:index")):
            self.assertRedirects(self.client.get(path), reverse("caidapp:home"), fetch_redirect_response=False)

    def test_login_page_offers_both_login_methods(self):
        """Show Google and password login links on the account login page."""
        response = self.client.get(reverse("account_login"))

        self.assertEqual(response.status_code, 200)
        query = urlencode({"next": reverse("caidapp:home")})
        self.assertContains(response, f'{reverse("google_login")}?{query}')
        self.assertNotContains(response, "SS05010008-V9")
        self.assertContains(response, reverse("caidapp:djangologin"))

    def test_google_login_redirects_to_provider_with_callback(self):
        """Send the configured client, HTTPS callback, and state to Google."""
        response = self.client.get(reverse("google_login"))

        self.assertEqual(response.status_code, 302)
        destination = urlparse(response.url)
        self.assertEqual(destination.hostname, "accounts.google.com")
        parameters = parse_qs(destination.query)
        self.assertEqual(parameters["client_id"], ["migration-test-client"])
        self.assertEqual(parameters["redirect_uri"], ["https://testserver" + reverse("google_callback")])
        self.assertIn("state", parameters)

    def test_password_login_and_logout_preserve_session_behavior(self):
        """Create an authenticated session on login and clear it on logout."""
        user = get_user_model().objects.create_user(username="migration-test", password="test-password-52")

        response = self.client.post(
            reverse("caidapp:djangologin"),
            {"username": user.username, "password": "test-password-52"},
        )

        self.assertRedirects(response, reverse("caidapp:home"), fetch_redirect_response=False)
        self.assertEqual(self.client.session[SESSION_KEY], str(user.pk))
        response = self.client.post(reverse("caidapp:logout_view"))
        self.assertEqual(response.status_code, 302)
        self.assertNotIn(SESSION_KEY, self.client.session)

    def test_optional_welcome_preferences_lead_to_dashboard(self):
        """Clear the optional welcome prompt without changing workflow access."""
        user = get_user_model().objects.create_user(username="welcome", password="test-password-52")
        user.caiduser.workgroup_admin = False
        user.caiduser.show_wellcome_message_on_next_login = True
        user.caiduser.save(update_fields=["workgroup_admin", "show_wellcome_message_on_next_login"])
        response = self.client.post(
            reverse("caidapp:djangologin"),
            {"username": user.username, "password": "test-password-52"},
            follow=True,
        )
        self.assertTemplateUsed(response, "caidapp/wellcome.html")
        self.assertFalse(response.context["form"]["show_wellcome_message_on_next_login"].value())
        response = self.client.post(reverse("caidapp:wellcome"), {}, follow=True)
        self.assertTemplateUsed(response, "caidapp/home.html")
        self.assertContains(response, reverse("caidapp:taxon_processing"))
        user.caiduser.refresh_from_db()
        self.assertFalse(user.caiduser.show_wellcome_message_on_next_login)
        self.assertTrue(user.caiduser.show_taxon_classification)

    def test_invalid_password_does_not_create_authenticated_session(self):
        """Keep the session anonymous when password authentication fails."""
        get_user_model().objects.create_user(username="migration-test", password="test-password-52")

        response = self.client.post(
            reverse("caidapp:djangologin"),
            {"username": "migration-test", "password": "wrong-password"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(SESSION_KEY, self.client.session)
