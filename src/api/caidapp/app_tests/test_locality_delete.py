from caidapp.app_tests.factories import CaidUserFactory, LocalityFactory, MediaFileFactory
from django.test import TestCase
from django.urls import reverse


class LocalityBrowserTest(TestCase):
    def test_display_options_sort_filtered_localities_and_respect_read_only_access(self):
        """Show the same filtered order and actions in both layouts."""
        member = CaidUserFactory()
        member.workgroup_admin = False
        member.is_observer = True
        member.save()
        self.client.force_login(member.user)
        first = LocalityFactory(owner=member, name="Grove A")
        second = LocalityFactory(owner=member, name="Grove B")
        LocalityFactory(owner=member, name="Other")
        MediaFileFactory(parent__owner=member, locality=second)
        for layout in ("cards", "list"):
            response = self.client.get(
                reverse("caidapp:localities"),
                {"view": layout, "search": "Grove", "sort": "mediafile_count", "dir": "desc"},
            )
            self.assertEqual(list(response.context["localities"]), [second, first])
            self.assertNotContains(response, reverse("caidapp:update_locality", args=[second.pk]))
            self.assertContains(response, "Clear filters")
            self.assertContains(response, 'aria-controls="view-options"')
            self.assertContains(response, "Sort &amp; page size")
            self.assertContains(response, "data-browse-view", count=2)
            self.assertContains(response, f'?view={layout}&amp;sort=mediafile_count&amp;dir=desc">Clear filters')


class DeleteLocalityTest(TestCase):
    def setUp(self):
        """Authenticate a locality owner for delete confirmation and preservation tests."""
        self.caiduser = CaidUserFactory(admin=True)
        self.client.force_login(self.caiduser.user)

    def test_delete_locality_keeps_linked_mediafiles_and_clears_locality(self):
        """Delete a locality after confirmation while keeping its media files and clearing their locality."""
        locality = LocalityFactory(owner=self.caiduser, name="Old Meadow")
        mediafile = MediaFileFactory(parent__owner=self.caiduser, locality=locality)
        url = reverse("caidapp:delete_locality", kwargs={"locality_id": locality.id})

        response = self.client.get(url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "You are about to delete locality")
        self.assertContains(response, "1")
        self.assertTrue(locality.__class__.objects.filter(id=locality.id).exists())

        response = self.client.post(url, {"delete_review": response.context["delete_review"]})

        self.assertRedirects(response, reverse("caidapp:localities"))
        self.assertFalse(locality.__class__.objects.filter(id=locality.id).exists())
        mediafile.refresh_from_db()
        self.assertIsNone(mediafile.locality)
        self.assertEqual(mediafile.parent.owner, self.caiduser)
