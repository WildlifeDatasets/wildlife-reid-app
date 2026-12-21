import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


class ProductionStartupTest(TestCase):
    def test_failed_migration_stops_all_services(self):
        """Use only stub executables, including for the background processes."""
        script = Path(__file__).resolve().parents[2] / "start.sh"
        with TemporaryDirectory() as directory:
            for name in ("python", "celery", "uvicorn"):
                stub = Path(directory) / name
                stub.write_text('#!/bin/sh\necho "' + name + ' $*"\n' + ("exit 17\n" if name == "python" else ""))
                stub.chmod(0o700)
            result = subprocess.run(
                ["/bin/bash", str(script)], env={"PATH": directory}, capture_output=True, text=True, timeout=10
            )
            self.assertEqual(result.returncode, 17)
            self.assertEqual(result.stdout.splitlines(), ["python manage.py migrate --noinput --verbosity 2"])
