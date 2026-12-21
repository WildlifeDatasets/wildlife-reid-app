"""Development server migration and reload behavior."""

from unittest.mock import patch

from caidapp.management.commands import runserver
from django.conf import settings
from django.core.management import get_commands
from django.test import SimpleTestCase, override_settings
from django.utils.autoreload import StatReloader


@override_settings(DEBUG=True)
class RunserverTests(SimpleTestCase):
    def test_command_and_watcher(self):
        """Use the project command and detect new migration files."""
        self.assertEqual(get_commands()["runserver"], "caidapp")
        reloader = StatReloader()
        self.addCleanup(runserver.autoreload_started.disconnect, runserver.watch_migrations)
        with patch.object(runserver.StaticFilesRunserver, "run"):
            runserver.Command().run(use_reloader=True)
            runserver.autoreload_started.send(sender=reloader)
        self.assertIn(settings.BASE_DIR / "caidapp" / "migrations", reloader.extra_files)

    @patch.object(runserver, "call_command")
    @patch.object(runserver, "MigrationExecutor")
    def test_only_migrate_pending_changes(self, executor, migrate):
        """Avoid repeating migrate and its post-migration hooks on ordinary edits."""
        command = runserver.Command()
        executor.return_value.migration_plan.side_effect = [[object()], []]
        command.check_migrations()
        command.check_migrations()
        migrate.assert_called_once_with("migrate", interactive=False, stdout=command.stdout, stderr=command.stderr)

    @patch.object(runserver, "call_command", side_effect=RuntimeError("migration failed"))
    @patch.object(runserver, "MigrationExecutor")
    def test_failure_blocks_startup(self, executor, migrate):
        """Propagate migration errors before the server can accept requests."""
        executor.return_value.migration_plan.return_value = [object()]
        with self.assertRaisesRegex(RuntimeError, "migration failed"):
            runserver.Command().check_migrations()

    @override_settings(DEBUG=False)
    @patch.object(runserver.StaticFilesRunserver, "check_migrations")
    def test_non_debug_uses_django_check(self, check):
        """Leave non-development runserver invocations unchanged."""
        runserver.Command().check_migrations()
        check.assert_called_once_with()
