from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0211_cleaning_decision")]

    operations = [
        migrations.AddField(
            model_name="caiduser",
            name="hide_getting_started",
            field=models.BooleanField(default=False, editable=False),
        ),
        migrations.AddField(
            model_name="caiduser",
            name="exported_observation_metadata",
            field=models.BooleanField(default=False, editable=False),
        ),
    ]
