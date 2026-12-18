from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0207_seed_taxon_ranks")]
    operations = [
        migrations.AddField(
            model_name="uploadedarchive",
            name="auto_recalculate_sequences",
            field=models.BooleanField(default=True, editable=False),
        ),
    ]
