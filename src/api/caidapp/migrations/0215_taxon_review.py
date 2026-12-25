from django.db import migrations, models


def seed_assignment_authors(apps, schema_editor):
    observations = apps.get_model("caidapp", "AnimalObservation").objects.using(schema_editor.connection.alias)
    observations.filter(taxon__isnull=False, taxon_verified=False, updated_by__isnull=False).update(
        taxon_assigned_by_id=models.F("updated_by_id")
    )


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0214_album_to_tag")]
    operations = [
        migrations.AddField(
            model_name="taxon", name="common_name", field=models.CharField(max_length=150, blank=True, default="")
        ),
        migrations.AddField(
            model_name="workgroup", name="require_independent_taxon_review",
            field=models.BooleanField("Require a different reviewer for taxon assignments", default=False),
        ),
        migrations.AddField(
            model_name="animalobservation", name="taxon_assigned_by",
            field=models.ForeignKey(
                to="caidapp.caiduser", on_delete=models.SET_NULL, null=True, editable=False, related_name="+"
            ),
        ),
        migrations.AddIndex(
            model_name="mediafile",
            index=models.Index(fields=["sequence", "captured_at", "id"], name="media_sequence_time_idx"),
        ),
        migrations.RunPython(seed_assignment_authors, migrations.RunPython.noop),
    ]
