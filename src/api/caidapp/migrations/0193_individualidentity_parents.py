import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0192_mediafile_note_mentions")]

    operations = [
        migrations.AddField(
            model_name="individualidentity",
            name="mother",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="maternal_offspring",
                to="caidapp.individualidentity",
            ),
        ),
        migrations.AddField(
            model_name="individualidentity",
            name="father",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="paternal_offspring",
                to="caidapp.individualidentity",
            ),
        ),
    ]
