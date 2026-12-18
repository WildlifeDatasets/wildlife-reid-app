"""Import SpeciesNet paths inside the observation transaction."""

from django.core.exceptions import ValidationError

from caidapp.models import Taxon, TaxonRank


def import_taxon_paths(paths):
    """Fill missing links only, skipping ambiguous names and conflicting ranks."""
    names = {name for path in paths for code, name in path}
    ranks = dict(TaxonRank.objects.values_list("code", "pk"))
    taxa = {}
    ambiguous = set()
    for taxon in Taxon.objects.filter(name__in=names).order_by("pk"):
        if taxon.name in taxa:
            ambiguous.add(taxon.name)
        else:
            taxa[taxon.name] = taxon

    for path in paths:
        parent = None
        for code, name in path:
            if name in ambiguous or code not in ranks:
                parent = None
                continue
            rank_id = ranks[code]
            taxon = taxa.get(name)
            if taxon is None:
                taxon = taxa[name] = Taxon.objects.create(name=name, rank_id=rank_id, parent=parent)
            elif taxon.rank_id not in (None, rank_id):
                parent = None
                continue
            else:
                if taxon.rank_id is None:
                    Taxon.objects.filter(pk=taxon.pk, rank__isnull=True).update(rank_id=rank_id)
                    taxon.rank_id = rank_id
                if parent and taxon.parent_id is None:
                    taxon.parent = parent
                    try:
                        taxon.clean()
                    except ValidationError:
                        taxon.parent = None
                    else:
                        Taxon.objects.filter(pk=taxon.pk, parent__isnull=True).update(parent=parent)
            parent = taxon
    return {name: taxon for name, taxon in taxa.items() if name not in ambiguous}
