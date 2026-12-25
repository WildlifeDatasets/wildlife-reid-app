import os
from functools import partial

from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.hashers import make_password
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Create the default development accounts with their personal workgroups."

    def handle(self, *args, **options):
        """Provision accounts once, using the normal profile and workgroup creation signals."""
        if not settings.DEBUG or os.getenv("CAID_SEED_DEV_USERS") != "1":
            raise CommandError("Development account setup requires DEBUG and CAID_SEED_DEV_USERS=1.")

        users = get_user_model().objects
        for username, password_variable, is_admin in (
            ("dev-admin", "CAID_DEV_ADMIN_PASSWORD", True),
            ("dev-user", "CAID_DEV_USER_PASSWORD", False),
        ):
            password = os.getenv(password_variable) or "admin"
            _, created = users.get_or_create(
                username=username,
                defaults={
                    "password": partial(make_password, password),
                    "is_staff": is_admin,
                    "is_superuser": is_admin,
                },
            )
            if created:
                self.stdout.write(f"Created development account {username}.")
