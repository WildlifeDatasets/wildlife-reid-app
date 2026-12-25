from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0195_merge_identity_parents_and_cloud_import")]

    operations = [
        migrations.AddField(
            model_name="identificationoutliersuggestionresult",
            name="task_id",
            field=models.CharField(blank=True, default="", max_length=255),
        ),
    ]
