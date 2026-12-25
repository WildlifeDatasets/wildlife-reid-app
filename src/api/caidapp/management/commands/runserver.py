"""Keep the development database current across Django autoreloads."""

from django.conf import settings
from django.contrib.staticfiles.management.commands.runserver import Command as StaticFilesRunserver
from django.core.management import call_command
from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.utils.autoreload import autoreload_started


def watch_migrations(sender, **kwargs):
    """Watch the directory mtime so adding a new, unimported migration triggers a reload."""
    sender.extra_files.add(settings.BASE_DIR / "caidapp" / "migrations")


class Command(StaticFilesRunserver):
    def run(self, **options):
        """Register the watcher before Django starts its reloader."""
        if settings.DEBUG and options["use_reloader"]:
            autoreload_started.connect(watch_migrations)
        return super().run(**options)

    def check_migrations(self):
        """Apply pending migrations before binding the development server socket."""
        if not settings.DEBUG:
            return super().check_migrations()

        executor = MigrationExecutor(connection)
        if executor.migration_plan(executor.loader.graph.leaf_nodes()):
            self.stdout.write("Applying pending database migrations...")
            call_command("migrate", interactive=False, stdout=self.stdout, stderr=self.stderr)
