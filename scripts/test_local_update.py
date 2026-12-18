"""Exercise the local update plan without starting Docker containers."""

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from local_update import GROUPS, build_paths, update


class LocalUpdateTests(unittest.TestCase):
    def setUp(self):
        """Set up isolated deployment state and predictable build and runtime fingerprints."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name) / "state.json"
        self.compose = ["docker", "compose"]
        self.config = {"services": {name + "_dev": {"image": name} for group in GROUPS.values() for name in group}}
        self.config["services"]["nginx_dev"] = {"image": "nginx"}
        self.changed = {}
        self.commands = []
        self.pending = False
        self.fail_migration = False
        self.images = {group: group + "-image" for group in GROUPS}
        for name, value in (
            ("fingerprint", self.fingerprint),
            ("image_id", self.images.get),
            ("subprocess.run", self.run_command),
            ("wait_for", lambda *args: None),
        ):
            patcher = patch(f"local_update.{name}", side_effect=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fingerprint(self, *paths):
        """Simulate content changes scoped to the supplied Git pathspecs."""
        return json.dumps([self.changed.get(path, path) for path in paths])

    def run_command(self, command, **kwargs):
        """Record commands and simulate the pending-migration exit status."""
        self.commands.append(command[2:])
        if command[-1] == "--check" and self.pending:
            return subprocess.CompletedProcess(command, 1)
        if command[-1] == "--noinput" and self.fail_migration:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    def deploy(self, requested=None):
        """Run the update with the CPU development profile."""
        self.commands.clear()
        update(self.compose, self.config, "cpu", "_dev", requested, self.state)

    def builds(self):
        """Return the services selected for image builds."""
        return [command[1] for command in self.commands if command[0] == "build"]

    def refreshed(self):
        """Return the services selected for forced recreation."""
        return [
            command[command.index("--force-recreate") + 1 :]
            for command in self.commands
            if "--force-recreate" in command
        ]

    def test_initial_build_and_unchanged_run(self):
        """Establish the baseline once and avoid subsequent unnecessary rebuilds."""
        self.deploy()
        self.assertEqual(self.builds(), [group + "_dev" for group in GROUPS])
        self.deploy()
        self.assertEqual(self.builds(), [])
        self.assertEqual(self.refreshed(), [])
        self.assertTrue(any(command[-1] == "--check" for command in self.commands))

    def test_dependency_changes_only_rebuild_affected_image(self):
        """Rebuild and refresh only the taxon image consumers after dependency changes."""
        self.deploy()
        self.changed["src/taxon_worker/requirements*"] = "new dependencies"
        self.deploy()
        self.assertEqual(self.builds(), ["taxon_worker_dev"])
        self.assertEqual(self.refreshed(), [["duplicate_worker_dev", "taxon_worker_dev"]])

    def test_source_changes_only_restart_development_consumers(self):
        """Refresh bind-mounted source without rebuilding its image."""
        self.deploy()
        self.changed["src/identification_worker"] = "new source"
        self.deploy()
        self.assertEqual(self.builds(), [])
        self.assertEqual(self.refreshed(), [["identification_worker_dev"]])

    def test_pending_migration_refreshes_api_and_proxy_before_recording_success(self):
        """Apply pending database changes before recreating the API and proxy."""
        self.deploy()
        self.pending = True
        self.deploy()
        self.assertEqual(self.builds(), [])
        self.assertEqual(self.refreshed(), [["api_dev", "nginx_dev", "operations_monitor_dev"]])
        migration = next(index for index, command in enumerate(self.commands) if command[-1] == "--noinput")
        recreation = next(index for index, command in enumerate(self.commands) if "--force-recreate" in command)
        self.assertLess(migration, recreation)

    def test_failed_migration_leaves_previous_state_and_does_not_recreate(self):
        """Abort before recreation and retain the prior deployment state on failure."""
        self.deploy()
        previous = self.state.read_text()
        self.changed["src/api"] = "new source"
        self.pending = self.fail_migration = True
        with self.assertRaises(subprocess.CalledProcessError):
            self.deploy()
        self.assertEqual(self.state.read_text(), previous)
        self.assertEqual(self.refreshed(), [])

    def test_explicit_worker_rebuild_keeps_other_services_and_state(self):
        """Limit an explicit rebuild to the requested worker and its consumers."""
        self.deploy()
        self.deploy("taxon_worker")
        self.assertEqual(self.builds(), ["taxon_worker_dev"])
        self.assertEqual(self.refreshed(), [["duplicate_worker_dev", "taxon_worker_dev"]])
        self.assertFalse(any(command[0] == "run" for command in self.commands))

    def test_shared_cache_and_production_source_are_build_inputs(self):
        """Include copied sources and the common cache in the build fingerprint."""
        self.assertIn("src/wildlife_model_cache.py", build_paths("taxon_worker", "cpu"))
        self.assertIn("src/wildlife_model_cache.py", build_paths("identification_worker", "cpu"))
        self.assertIn("src/api", build_paths("api", "default"))
        self.assertNotIn("src/api", build_paths("api", "cpu"))
