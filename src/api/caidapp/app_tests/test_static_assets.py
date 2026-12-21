import re
from pathlib import Path
from tempfile import TemporaryDirectory

from django.conf import settings
from django.core.management import call_command
from django.template import Context, Template
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from ..models import ArchiveCollection
from .factories import CaidUserFactory, MediaFileFactory, UploadedArchiveFactory


class BaseTemplateStaticAssetsTest(SimpleTestCase):
    def test_base_template_assets_render_with_production_manifest(self):
        """Collect real app assets and resolve the base template's static tags with DEBUG disabled."""
        app_dir = Path(settings.BASE_DIR) / "caidapp"
        source = (app_dir / "templates" / "base.html").read_text(encoding="utf8")
        tags = re.findall(r"{%\s*static\s+['\"][^'\"]+['\"]\s*%}", source)
        self.assertTrue(tags)
        with TemporaryDirectory() as static_root, self.settings(
            DEBUG=False,
            STATIC_ROOT=static_root,
            STATICFILES_DIRS=[app_dir / "static"],
            STATICFILES_FINDERS=["django.contrib.staticfiles.finders.FileSystemFinder"],
            STORAGES={
                "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
                "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage"},
            },
        ):
            call_command("collectstatic", interactive=False, verbosity=0)
            rendered = Template("{% load static %}" + "\n".join(tags)).render(Context())
            self.assertNotIn("{%", rendered)
            self.assertTrue((Path(static_root) / "staticfiles.json").is_file())


class SignedInLayoutTest(TestCase):
    def test_existing_page_inherits_shared_shell_and_legacy_libraries(self):
        """Apply the shared shell to signed-in pages that use the base template directly."""
        user = CaidUserFactory(user__is_staff=True)
        self.client.force_login(user.user)

        ArchiveCollection.objects.create(name="sample_data")
        response = self.client.get(reverse("caidapp:sample_data"))

        self.assertTemplateUsed(response, "base.html")
        self.assertContains(response, 'class="dashboard ')
        self.assertContains(response, "caidapp/css/app-shell.css", count=1)
        self.assertContains(response, "caidapp/public/dm-sans.woff2", count=1)
        self.assertContains(response, "caidapp/css/color_scheme.css", count=1)
        self.assertContains(response, "caidapp/vendor/bootstrap/bootstrap.bundle.min.js", count=1)
        self.assertContains(response, "caidapp/vendor/bootstrap-icons/bootstrap-icons.css", count=1)
        self.assertNotContains(response, "cdn.jsdelivr.net/npm/bootstrap")
        self.assertNotContains(response, "bootstrap.min.css")
        self.assertNotContains(response, "fonts.googleapis.com")
        self.assertContains(response, "jquery.min.js")
        self.assertContains(response, "annotorious.js")
        self.assertNotContains(response, "caidapp/css/home.css")

    def test_redesigned_media_editor_loads_its_own_libraries(self):
        """Keep the shared shell and the editor's jQuery dependency in the redesigned media detail."""
        user = CaidUserFactory()
        self.client.force_login(user.user)
        mediafile = MediaFileFactory(parent=UploadedArchiveFactory(owner=user))

        response = self.client.get(reverse("caidapp:media_file_update", args=[mediafile.pk]))

        self.assertTemplateUsed(response, "base.html")
        self.assertContains(response, "caidapp/css/app-shell.css", count=1)
        self.assertContains(response, "jquery.min.js")
        self.assertNotContains(response, "annotorious.js")

    def test_identity_catalog_uses_shared_workspace_controls(self):
        """Keep the identity catalog on the dashboard layout without legacy libraries."""
        self.client.force_login(CaidUserFactory().user)
        response = self.client.get(reverse("caidapp:individual_identities"))
        self.assertTemplateUsed(response, "caidapp/dashboard_base.html")
        self.assertContains(response, "caidapp/css/app-shell.css", count=1)
        self.assertNotContains(response, "annotorious.js")

    def test_redesigned_page_inherits_shared_shell_once(self):
        """Keep redesigned pages on their lean dependency set and shared shell."""
        self.client.force_login(CaidUserFactory().user)

        response = self.client.get(reverse("caidapp:home"))

        self.assertContains(response, 'class="dashboard dashboard-page"')
        self.assertContains(response, 'href="#main-content"', count=1)
        self.assertContains(response, '<main id="main-content" tabindex="-1"', count=1)
        self.assertContains(response, 'aria-label="Main navigation"', count=1)
        self.assertContains(response, "caidapp/css/app-shell.css", count=1)
        self.assertContains(response, "caidapp/css/home.css", count=1)
        self.assertNotContains(response, "annotorious.js")
