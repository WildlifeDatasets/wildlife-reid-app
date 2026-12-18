import os
import re
import subprocess
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from django.contrib.staticfiles import finders
from django.test import TestCase
from django.urls import reverse

from .factories import CaidUserFactory
from .test_new_upload import make_zip_file


class NewUploadBrowserTest(TestCase):
    def test_selection_validation_manifest_and_retry(self):
        """Run the rendered wizard in Chromium by setting WRID_CHROME_BIN to the browser executable."""
        browser = os.environ.get("WRID_CHROME_BIN")
        if not browser:
            self.skipTest("Set WRID_CHROME_BIN to run the upload browser regression.")

        self.client.force_login(CaidUserFactory().user)
        response = self.client.get(reverse("caidapp:new_upload"))
        self.assertEqual(response.status_code, 200)

        # Use the actual wizard markup and script without CDN dependencies.
        document = re.sub(r'<script\b(?![^>]*type="application/json")[^>]*>.*?</script>', "", response.text, flags=re.S)
        document = re.sub(r"<link\b[^>]*>", "", document)
        wizard = Path(finders.find("caidapp/new_upload.js")).read_text()
        tests = Path(__file__).with_name("new_upload_browser.js").read_text()
        archive = make_zip_file("camera.zip", {"camera/first.jpg": b"first"})
        empty_archive = make_zip_file("empty.zip", {"metadata.csv": b"original_path\n"})
        fixture = b64encode(archive.read()).decode("ascii")
        empty_fixture = b64encode(empty_archive.read()).decode("ascii")
        document = document.replace(
            "</body>",
            '<img src="/wait-for-tests" alt="" hidden>'
            f'<script id="zip-fixture" type="application/json">"{fixture}"</script>'
            f'<script id="empty-zip-fixture" type="application/json">"{empty_fixture}"</script>'
            f"<script>{wizard}</script><script>{tests}</script></body>",
        )
        finished = Event()

        class WizardHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(document.encode())
                elif self.path == "/wait-for-tests":
                    # Keep the load event pending while the wizard performs asynchronous file reads.
                    finished.wait(20)
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/test-finished":
                    finished.set()
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_error(404)

            def log_message(self, format, *args):
                pass

        with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), WizardHandler) as server:
            server_thread = Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            try:
                result = subprocess.run(
                    [
                        browser,
                        "--headless",
                        "--disable-gpu",
                        "--disable-background-networking",
                        "--no-first-run",
                        f"--user-data-dir={directory}/profile",
                        "--dump-dom",
                        f"http://127.0.0.1:{server.server_port}/",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
            finally:
                finished.set()
                server.shutdown()
                server_thread.join()
        self.assertEqual(result.returncode, 0, result.stderr)
        marker = re.search(r'<output id="browser-test-result"[^>]*>.*?</output>', result.stdout, flags=re.S)
        self.assertIsNotNone(marker, result.stderr)
        self.assertIn('data-result="passed"', marker.group())
