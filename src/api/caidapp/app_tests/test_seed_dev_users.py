import os
from io import StringIO
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase, override_settings


@override_settings(DEBUG=True)
@patch.dict(os.environ, CAID_SEED_DEV_USERS="1", CAID_DEV_ADMIN_PASSWORD="", CAID_DEV_USER_PASSWORD="")
class SeedDevUsersTest(TestCase):
    def test_creates_default_accounts_with_workgroups(self):
        """The default accounts can sign in and have distinct admin permissions."""
        call_command("seed_dev_users", stdout=StringIO())

        users = get_user_model().objects
        admin = users.get(username="dev-admin")
        user = users.get(username="dev-user")
        self.assertTrue(admin.is_superuser)
        self.assertTrue(admin.is_staff)
        self.assertFalse(user.is_superuser)
        self.assertFalse(user.is_staff)
        for account in (admin, user):
            self.assertTrue(account.check_password("admin"))
            self.assertIsNotNone(account.caiduser.workgroup_id)

    @patch.dict(os.environ, CAID_DEV_USER_PASSWORD="local-user-password")
    def test_preserves_existing_account_and_uses_configured_password(self):
        """Repeated setup keeps existing accounts and honors passwords set before creation."""
        users = get_user_model().objects
        admin = users.create_user(username="dev-admin", password="existing-password")
        call_command("seed_dev_users", stdout=StringIO())
        call_command("seed_dev_users", stdout=StringIO())

        admin.refresh_from_db()
        self.assertTrue(admin.check_password("existing-password"))
        self.assertFalse(admin.is_staff)
        self.assertFalse(admin.is_superuser)
        self.assertTrue(users.get(username="dev-user").check_password("local-user-password"))

    @override_settings(DEBUG=False)
    def test_requires_development_settings(self):
        """An enabled environment flag alone cannot seed a non-debug database."""
        with self.assertRaises(CommandError):
            call_command("seed_dev_users", stdout=StringIO())
        self.assertFalse(get_user_model().objects.filter(username__in=["dev-admin", "dev-user"]).exists())
