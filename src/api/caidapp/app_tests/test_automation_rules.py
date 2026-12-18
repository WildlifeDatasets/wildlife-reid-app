from datetime import date
from tempfile import TemporaryDirectory

from caidapp.app_tests.factories import CaidUserFactory, MediaFileFactory, UploadedArchiveFactory
from caidapp.models import AutomationRule, Notification, NotificationRecipient, Taxon
from caidapp.tasks import apply_added_image_inference
from caidapp.views_mediafile import _set_taxon_for_sequence
from django.test import TestCase
from django.urls import reverse


class AutomationRuleTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        """Create a workgroup administrator and an email upload."""
        cls.admin = CaidUserFactory(admin=True)
        cls.wolf = Taxon.objects.get(name="Canis lupus")
        cls.upload = UploadedArchiveFactory(
            owner=cls.admin,
            email_import_workgroup=cls.admin.workgroup,
            email_import_month=date(2026, 12, 1),
        )

    def setUp(self):
        """Keep test media in temporary storage."""
        self.enterContext(self.settings(MEDIA_ROOT=self.enterContext(TemporaryDirectory())))

    def _image(self, key, note="Podyjí CAMERA"):
        return MediaFileFactory(parent=self.upload, addition_key=key, added_directory=f"added_{key}", note=note)

    def _classify(self, image, *, confidence=0.8, detected=True, final_taxon=None, final_score=None):
        detection = {"bbox": [1, 1, 7, 7], "size": [8, 8], "orientation": "unknown", "orientation_score": 0}
        apply_added_image_inference(
            [
                {
                    "media_id": image.pk,
                    "predicted_category": final_taxon or self.wolf.name,
                    "predicted_prob": confidence if final_score is None else final_score,
                    "predicted_category_raw": self.wolf.name,
                    "predicted_prob_raw": confidence,
                    "detection_results": [detection, detection] if detected else [],
                }
            ],
            image.pk,
        )

    def test_form_rule_notifies_its_owner_once_when_all_conditions_match(self):
        """Exercise the normal save, classification and notification entry points."""
        self.client.force_login(self.admin.user)
        create = reverse("caidapp:automation_rule_create")
        self.assertContains(self.client.get(create), "Email photo classification completed")
        response = self.client.post(
            create,
            {
                "name": "Wolf alert",
                "enabled": "on",
                "predicted_taxon": self.wolf.pk,
                "minimum_confidence_percent": "80",
                "note_contains": "camera",
            },
        )
        self.assertRedirects(response, reverse("caidapp:automation_rules"))
        self._classify(self._image("gmail:1"), confidence=0.79)
        self._classify(self._image("gmail:2", note="Other note"))
        self._classify(self._image("gmail:3"), detected=False)
        self._classify(self._image("manual"))
        self.assertFalse(Notification.objects.exists())

        image = self._image("gmail:4")
        self._classify(image)
        self._classify(image)
        self.assertEqual(image.observations.count(), 2)
        notification = Notification.objects.get()
        self.assertIn("Possible match for Canis lupus", notification.message)
        self.assertEqual(notification.get_link_url(), reverse("caidapp:media_file_update", args=[image.pk]))
        self.assertEqual(NotificationRecipient.objects.get(notification=notification).user, self.admin)

        rule = AutomationRule.objects.get()
        edit = reverse("caidapp:automation_rule_edit", args=[rule.pk])
        self.assertContains(self.client.get(edit), "camera")
        self.assertRedirects(
            self.client.post(edit, {"name": rule.name, "note_contains": "camera"}),
            reverse("caidapp:automation_rules"),
        )
        self._classify(self._image("gmail:5"))
        self.assertEqual(Notification.objects.count(), 1)

    def test_rule_uses_the_observation_taxon_and_its_assigned_score(self):
        """Match Animalia with its detector score, and clear the score on manual taxon changes."""
        animalia, _ = Taxon.objects.get_or_create(name="Animalia")
        rule = AutomationRule.objects.create(
            owner=self.admin,
            workgroup=self.admin.workgroup,
            name="Animalia alert",
            conditions={"taxon_id": animalia.pk, "minimum_confidence_percent": 35},
        )
        image = self._image("gmail:1")
        self._classify(image, confidence=0.2, final_taxon=animalia.name, final_score=0.91)
        observation = image.observations.first()
        self.assertEqual(observation.taxon, animalia)
        self.assertEqual(observation.taxon_confidence, 0.91)
        self.assertEqual(Notification.objects.count(), 1)

        self.client.force_login(self.admin.user)
        url = reverse("caidapp:automation_rule_test", args=[rule.pk])
        preview = self.client.get(url)
        self.assertContains(preview, "Animalia (91.0%)")
        self.assertContains(preview, "Would notify")
        self.assertEqual(Notification.objects.count(), 1)
        self._classify(self._image("gmail:3"), confidence=0.9, final_taxon=animalia.name, final_score=0.34)
        self.assertEqual(Notification.objects.count(), 1)

        _set_taxon_for_sequence(image, animalia, self.admin)
        self.assertEqual(image.observations.filter(taxon_confidence=0.91).count(), 2)
        observation.taxon_verified = True
        observation.save(update_fields=["taxon_verified"])
        observation.refresh_from_db()
        self.assertEqual(observation.taxon_confidence, 0.91)
        observation.taxon = self.wolf
        observation.save(update_fields=["taxon"])
        observation.refresh_from_db()
        self.assertIsNone(observation.taxon_confidence)
        self.assertEqual(observation.predicted_taxon_confidence, 0.2)
        _set_taxon_for_sequence(image, self.wolf, self.admin, replace_existing=True)
        self.assertEqual(image.observations.filter(taxon=self.wolf, taxon_confidence__isnull=True).count(), 2)

    def test_rules_cannot_be_edited_by_another_user(self):
        """Enforce ownership and workgroup administration."""
        rule = AutomationRule.objects.create(
            owner=self.admin,
            workgroup=self.admin.workgroup,
            name="Camera alert",
            conditions={"note_contains": "camera"},
        )
        admin = CaidUserFactory(admin=True)
        admin.workgroup = self.admin.workgroup
        admin.save(update_fields=["workgroup"])
        self.client.force_login(admin.user)
        edit = reverse("caidapp:automation_rule_edit", args=[rule.pk])
        self.assertEqual(self.client.post(edit, {"name": "New name", "note_contains": "camera"}).status_code, 404)
        self.assertNotContains(self.client.get(reverse("caidapp:automation_rules")), rule.name)

        admin.workgroup_admin = False
        admin.save(update_fields=["workgroup_admin"])
        self.assertEqual(self.client.get(reverse("caidapp:automation_rule_create")).status_code, 403)
