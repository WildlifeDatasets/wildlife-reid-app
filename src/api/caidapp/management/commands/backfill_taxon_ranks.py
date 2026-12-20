"""Fill missing taxon ranks and parents from the SpeciesNet vocabulary."""

import json

from caidapp.models import Taxon
from caidapp.services.taxon_hierarchy import import_taxon_paths
from celery import signature
from django.core.management.base import BaseCommand
from django.db import transaction


def backfill_taxon_ranks(paths):
    """Import only paths ending at an existing taxon; never overwrite a rank or parent.

    Ancestors missing from the catalog (for example the family of a known species) are
    created, as they would be for a new upload. Unused SpeciesNet leaves are not.
    """
    existing = set(Taxon.objects.values_list("name", flat=True))
    relevant = [path for path in paths if path and path[-1][1] in existing]
    before = Taxon.objects.filter(rank__isnull=True).count()
    with transaction.atomic():
        import_taxon_paths(relevant)
    return {
        "paths": len(relevant),
        "ranked": before - Taxon.objects.filter(rank__isnull=True).count(),
        "created": Taxon.objects.exclude(name__in=existing).count(),
        "unranked": list(Taxon.objects.filter(rank__isnull=True).order_by("name").values_list("name", flat=True)),
    }


class Command(BaseCommand):
    help = "Assign missing taxon ranks and parents using the taxon worker's SpeciesNet vocabulary."

    def add_arguments(self, parser):
        parser.add_argument("--timeout", type=int, default=600, help="Seconds to wait for the taxon worker.")
        parser.add_argument(
            "--paths-file",
            help="JSON list of paths, e.g. saved from speciesnet_taxon_paths() in the taxon worker, "
            "to skip the Celery round trip.",
        )

    def handle(self, *args, timeout, paths_file, **options):
        if paths_file:
            with open(paths_file, encoding="utf-8") as fp:
                paths = json.load(fp)
        else:
            self.stdout.write("Requesting SpeciesNet taxon paths from the taxon worker...")
            paths = signature("speciesnet_taxon_paths", queue="taxon_worker").apply_async().get(timeout=timeout)
        result = backfill_taxon_ranks(paths)
        self.stdout.write(
            self.style.SUCCESS(
                f"Matched {result['paths']} paths, assigned {result['ranked']} ranks, "
                f"created {result['created']} ancestor taxa."
            )
        )
        if result["unranked"]:
            self.stdout.write(f"Still without a rank ({len(result['unranked'])}): " + ", ".join(result["unranked"]))
