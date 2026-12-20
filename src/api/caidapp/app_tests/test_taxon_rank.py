from caidapp.app_tests.factories import (
    AnimalObservationFactory,
    CaidUserFactory,
    MediaFileFactory,
    UploadedArchiveFactory,
)
from caidapp.forms import TaxonForm
from caidapp.models import Taxon, TaxonRank
from caidapp.services.taxon_hierarchy import import_taxon_paths
from django.test import TestCase
from django.urls import reverse


class TaxonRankTest(TestCase):
    def test_rank_and_parent_in_both_catalog_views(self):
        """Display a custom rank and its taxon's parent in both layouts."""
        profile = CaidUserFactory()
        self.client.force_login(profile.user)
        media = MediaFileFactory(parent=UploadedArchiveFactory(owner=profile))
        rank = TaxonRank.objects.create(code="subtype", name="Vehicle subtype")
        taxon = Taxon.objects.create(name="Bicycle", rank=rank, parent=Taxon.objects.get(name="Vehicle"))
        AnimalObservationFactory(mediafile=media, taxon=taxon)
        for view in ("cards", "list"):
            response = self.client.get(reverse("caidapp:show_taxons"), {"view": view})
            self.assertContains(response, "Vehicle subtype")
            self.assertContains(response, "· Vehicle")

    def test_seeded_categories_and_custom_rank(self):
        """Allow repeated categories, skipped ranks and new choices."""
        vehicle = Taxon.objects.get(name="Vehicle")
        self.assertEqual(vehicle.parent.name, "Technology")
        self.assertEqual(vehicle.parent.rank, vehicle.rank)
        self.assertEqual(vehicle.rank.code, "category")
        self.assertEqual(Taxon.objects.get(name="Nothing").rank.code, "special")
        custom = TaxonRank.objects.create(code="subtype", name="Subtype")
        form = TaxonForm(data={"name": "Bicycle", "rank": custom.pk, "parent": vehicle.pk})
        self.assertTrue(form.is_valid(), form.errors)
        bicycle = form.save()
        self.assertEqual(bicycle.rank, custom)
        form = TaxonForm(instance=vehicle, data={"name": "Vehicle", "parent": bicycle.pk})
        self.assertIn("parent", form.errors)
        self.assertTrue(TaxonForm(data={"name": "Unknown"}).is_valid())

    def test_import_preserves_manual_assignments_and_avoids_cycles(self):
        """An inferred path must not override a curated hierarchy."""
        custom = TaxonRank.objects.create(code="custom", name="Custom")
        root = Taxon.objects.create(name="Manual")
        genus = Taxon.objects.create(name="Lynx", parent=root)
        species = Taxon.objects.create(name="Lynx lynx", rank=custom)
        family = Taxon.objects.create(name="Felidae", parent=genus)
        path = [["family", "Felidae"], ["genus", "Lynx"], ["species", "Lynx lynx"]]
        import_taxon_paths([path])
        genus.refresh_from_db()
        species.refresh_from_db()
        self.assertEqual(genus.parent, root)
        self.assertEqual(genus.rank.code, "genus")
        self.assertEqual(species.rank, custom)
        genus.parent = None
        genus.save()
        import_taxon_paths([path])
        genus.refresh_from_db()
        self.assertIsNone(genus.parent)
        self.assertEqual(family.parent, genus)

    def test_backfill_ranks_existing_taxa_only(self):
        """Rank known taxa and add their ancestors, but not unused vocabulary or curated ranks."""
        from caidapp.management.commands.backfill_taxon_ranks import backfill_taxon_ranks

        custom = TaxonRank.objects.create(code="custom", name="Custom")
        Taxon.objects.create(name="Bos taurus")
        Taxon.objects.create(name="Leporidae")
        Taxon.objects.create(name="Curated", rank=custom)
        animalia = [["kingdom", "Animalia"], ["class", "Mammalia"]]
        bovidae = animalia + [["order", "Cetartiodactyla"], ["family", "Bovidae"]]
        paths = [
            bovidae + [["genus", "Bos"], ["species", "Bos taurus"]],
            animalia + [["order", "Lagomorpha"], ["family", "Leporidae"]],
            animalia + [["order", "Lagomorpha"], ["family", "Leporidae"], ["genus", "Lepus"]],
            [["kingdom", "Animalia"], ["class", "Curated"]],
        ]
        result = backfill_taxon_ranks(paths)

        bos = Taxon.objects.get(name="Bos taurus")
        self.assertEqual(bos.rank.code, "species")
        self.assertEqual(bos.parent.name, "Bos")
        self.assertEqual(bos.parent.parent.rank.code, "family")
        self.assertEqual(Taxon.objects.get(name="Leporidae").rank.code, "family")
        self.assertEqual(Taxon.objects.get(name="Curated").rank, custom)
        self.assertFalse(Taxon.objects.filter(name="Lepus").exists())
        self.assertNotIn("Bos taurus", result["unranked"])
        self.assertEqual(result["paths"], 3)
