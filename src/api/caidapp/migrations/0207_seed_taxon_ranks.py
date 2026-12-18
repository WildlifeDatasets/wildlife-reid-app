from django.db import migrations


def seed_ranks(apps, schema_editor):
    """Assign only known names and retain existing parent links."""
    alias = schema_editor.connection.alias
    ranks = apps.get_model("caidapp", "TaxonRank").objects.using(alias)
    taxa = apps.get_model("caidapp", "Taxon").objects.using(alias)
    known = {
        "kingdom": ("Animalia", "Plantae", "Fungi"),
        "phylum": ("Chordata",),
        "class": ("Mammalia", "Aves", "Reptilia", "Amphibia"),
        "order": ("Carnivora", "Primates", "Artiodactyla"),
        "family": ("Felidae", "Canidae", "Hominidae", "Cervidae"),
        "genus": ("Lynx", "Homo", "Canis", "Cervus"),
        "species": ("Homo sapiens", "Lynx lynx", "Lynx rufus", "Canis lupus", "Cervus elaphus"),
        "category": ("Technology", "Vehicle", "Bicycle", "Motorcycle", "Car"),
        "special": ("Nothing", "Unclassifiable", "Not classified"),
    }
    for name in ("Animalia", "Technology", "Vehicle", *known["special"]):
        if not taxa.filter(name=name).exists():
            taxa.create(name=name)
    for index, (code, names) in enumerate(known.items(), start=1):
        rank, _ = ranks.get_or_create(
            code=code, defaults={"name": code.capitalize(), "sort_order": index * 10}
        )
        taxa.filter(name__in=names, rank__isnull=True).update(rank=rank)

    technology = taxa.filter(name="Technology", parent__isnull=True)
    if technology.count() == 1:
        taxa.filter(name="Vehicle", parent__isnull=True).update(parent=technology.first())


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0206_taxon_rank")]
    operations = [migrations.RunPython(seed_ranks, migrations.RunPython.noop)]
