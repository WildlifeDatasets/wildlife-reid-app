"""Exercise note processing through saves, review, filtering and bulk submission."""

import json
import re
from html import unescape
from unittest.mock import patch

import pandas as pd
from caidapp import views
from caidapp.app_tests.merge_helpers import post_reviewed_merge
from caidapp.models import MediaFile, TaskRun
from caidapp.services import note_mention_review, note_mentions
from django.test import TestCase
from django.urls import reverse

from .factories import AnimalObservationFactory, IndividualIdentityFactory, MediaFileFactory


class NoteMentionTests(TestCase):
    def setUp(self):
        """Create an editable media file and two identities in its workgroup."""
        self.mediafile = MediaFileFactory()
        self.user = self.mediafile.parent.owner
        self.group = self.user.workgroup
        self.terka = IndividualIdentityFactory(owner_workgroup=self.group, name="Terka", code="B567")
        self.young = IndividualIdentityFactory(
            owner_workgroup=self.group, name="Marcel", code="X765", juv_code="Terka_Juv.20-1"
        )
        self.client.force_login(self.user.user)

    def set_note(self, note):
        """Save a note using the ordinary model entry point."""
        self.mediafile.note = note
        self.mediafile.save(update_fields=["note"])
        self.mediafile.refresh_from_db()

    def test_saved_codes_preserve_names_and_do_not_cross_workgroups(self):
        """Normalize codes while preserving prose, names and unknown markers."""
        elsewhere = IndividualIdentityFactory(code="Z998")
        self.set_note("Terka and B567, X765 Terka juv.20-1, Terka_Juv.20-1. @Z998")
        self.assertEqual(self.mediafile.note, "Terka and @B567, @X765 Terka juv.20-1, @{Terka_Juv.20-1}. @Z998")
        self.assertEqual(
            set(self.mediafile.note_mentions.values_list("identity_id", flat=True)), {self.terka.pk, self.young.pk}
        )
        parts = note_mentions.note_parts(self.mediafile, workgroup_id=self.group.pk)
        self.assertIn("Marcel · X765 · Terka_Juv.20-1", [part.get("tooltip") for part in parts])
        self.assertFalse(any(str(elsewhere.pk) in part.get("url", "") for part in parts if part["text"] == "@Z998"))

    def test_saved_links_survive_reassigned_codes_and_disappear_when_removed(self):
        """Preserve an existing association when its code is reassigned."""
        self.set_note("B567")
        self.terka.code = "A555"
        self.terka.save(update_fields=["code"])
        IndividualIdentityFactory(owner_workgroup=self.group, code="B567")
        self.set_note("@B567 after renaming")
        self.assertEqual(self.mediafile.note_mentions.get().identity, self.terka)
        self.set_note("no mentions")
        self.assertFalse(self.mediafile.note_mentions.exists())

    def test_ambiguous_codes_and_complete_matches(self):
        """Leave ambiguous tokens and incomplete code fragments in place."""
        IndividualIdentityFactory(owner_workgroup=self.group, code="A123", juv_code="B567")
        self.set_note("B567 @B567 AB567 X765-3 X765, Nara_X765_Marcel")
        self.assertEqual(self.mediafile.note, "B567 @B567 AB567 X765-3 @X765, Nara_@X765_Marcel")
        self.assertEqual(self.mediafile.note_mentions.get().identity, self.young)

    def test_autocomplete_returns_primary_or_juvenile_code_with_scope(self):
        """Search by name or code and offer an unambiguous insertable token."""
        self.terka.name = "B567 Terka"
        self.terka.save(update_fields=["name"])
        IndividualIdentityFactory(owner_workgroup=self.group, name="Terka young", juv_code="Terka 2021-2")
        IndividualIdentityFactory(code="Ter999", name="Terka elsewhere")
        url = reverse("caidapp:note_identity_suggestions")
        response = self.client.get(url, {"q": "Terka", "mediafile": self.mediafile.pk})
        self.assertEqual(
            {item["token"] for item in response.json()["suggestions"]}, {"@B567", "@X765", "@{Terka 2021-2}"}
        )

    def test_observations_bulk_append_and_filter_by_mentioned_identity(self):
        """Append once per selected file and filter independently of identity assignments."""
        first = AnimalObservationFactory(mediafile=self.mediafile)
        second = AnimalObservationFactory(mediafile=self.mediafile)
        unrelated = MediaFileFactory(parent=self.mediafile.parent)
        AnimalObservationFactory(mediafile=unrelated, identity=self.terka)
        url = reverse("caidapp:observations")
        for unused in range(2):
            response = self.client.post(
                url,
                {
                    "btnAppendNote": "",
                    "append_note": "B567 Terka",
                    "selected_observation_ids": [first.pk, second.pk],
                },
            )
            self.assertEqual(response.status_code, 302)
        self.mediafile.refresh_from_db()
        self.assertEqual(self.mediafile.note, "@B567 Terka")
        response = self.client.get(url, {"mentioned_identity": self.terka.pk})
        self.assertEqual(response.context["number_of_editable_observations"], 2)
        unrelated.refresh_from_db()
        self.assertFalse(unrelated.note)

    def test_media_files_append_honors_the_formset_selection(self):
        """Use the existing media file checkboxes to scope the append."""
        other = MediaFileFactory(parent=self.mediafile.parent)
        url = reverse("caidapp:media_files")
        response = self.client.get(url)
        formset = response.context["form_objects"]
        data = {
            "btnAppendNote": "",
            "append_note": "Marcel X765",
            **{field.html_name: field.value() for field in formset.management_form},
        }
        for form in formset:
            data[form["id"].html_name] = form.instance.pk
            if form.instance.pk == self.mediafile.pk:
                data[form["selected"].html_name] = "on"
        self.assertEqual(self.client.post(url, data).status_code, 302)
        self.mediafile.refresh_from_db()
        other.refresh_from_db()
        self.assertEqual(self.mediafile.note, "Marcel @X765")
        self.assertFalse(other.note)

    def test_review_previews_codes_and_accepts_names_individually(self):
        """Offer exact-code changes separately from optional name matches."""
        self.user.user.is_staff = True
        self.user.user.save(update_fields=["is_staff"])
        MediaFile.objects.filter(pk=self.mediafile.pk).update(note="X765 and Terka")
        with patch("caidapp.tasks.scan_note_mentions.delay") as launch:
            response = self.client.post(reverse("caidapp:do_admin_stuff", args=["review_note_mentions"]))
        run = TaskRun.objects.get(pk=launch.call_args.args[0])
        note_mention_review.prepare(run.pk)
        item = run.note_review_items.get()
        self.assertEqual(item.proposed, "@X765 and Terka")
        self.assertContains(self.client.get(response.url), "Exact-code proposal")
        self.mediafile.refresh_from_db()
        self.assertEqual(self.mediafile.note, "X765 and Terka")
        apply_url = reverse("caidapp:apply_note_review", args=[run.uuid])
        self.client.post(apply_url, {"apply_exact": "1"})
        self.mediafile.refresh_from_db()
        self.assertEqual(self.mediafile.note, "@X765 and Terka")
        self.client.post(apply_url, {"item": item.pk, "candidate_0": self.terka.pk})
        self.mediafile.refresh_from_db()
        self.assertEqual(self.mediafile.note, "@X765 and @B567 Terka")

    def test_review_rejects_an_edited_note(self):
        """Keep changes made after the preview was generated."""
        MediaFile.objects.filter(pk=self.mediafile.pk).update(note="X765")
        run = TaskRun.objects.create(kind=note_mention_review.KIND, workgroup=self.group, requested_by=self.user)
        note_mention_review.prepare(run.pk)
        self.set_note("different note")
        item = run.note_review_items.get()
        self.assertFalse(note_mention_review.apply_item(run, item.pk, note_mentions.Catalog(self.group.pk), self.user))

    def test_spreadsheet_import_and_link_preview(self):
        """Index an imported note and render both resolved and unresolved codes."""
        observation = AnimalObservationFactory(mediafile=self.mediafile)
        MediaFile.objects.filter(pk=self.mediafile.pk).update(note="@B567 Terka @ZZ000")
        views._import_observation_dataframe(
            pd.DataFrame(
                [
                    {
                        "mediafile_id": self.mediafile.pk,
                        "observation_id": observation.pk,
                        "mediafile_note": "@B567 Terka @ZZ000",
                    }
                ]
            ),
            self.user,
        )
        self.assertEqual(self.mediafile.note_mentions.get().identity, self.terka)
        response = self.client.get(reverse("caidapp:media_file_update", args=[self.mediafile.pk]))
        identity_url = reverse("caidapp:individual_identity_mediafiles", args=[self.terka.pk])
        match = re.search(r'data-note-links="([^"]*)"', response.content.decode())
        self.assertIsNotNone(match)
        links = json.loads(unescape(match.group(1)))
        self.assertEqual(links["@b567"]["url"], identity_url)
        self.assertEqual(links["@b567"]["tooltip"], "Terka · B567")
        self.assertEqual(links["@zz000"]["url"], "")
        self.assertIn("could not be resolved", links["@zz000"]["tooltip"])
        self.assertNotContains(response, 'aria-label="Saved note"')

    def test_identity_merge_reassigns_saved_reference(self):
        """Keep the note link and source text when an identity is merged."""
        self.set_note("B567 Terka")
        url = reverse("caidapp:merge_identities", args=[self.terka.pk, self.young.pk])
        response = post_reviewed_merge(
            self.client,
            url,
            {
                "name": self.young.name,
                "code": self.young.code,
                "sex": "U",
                "coat_type": "U",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.mediafile.note_mentions.get().identity, self.young)
        self.mediafile.refresh_from_db()
        self.assertEqual(self.mediafile.note, "@B567 Terka")
