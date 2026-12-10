from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0196_outlier_result_task_id")]

    operations = [
        migrations.AddField(
            model_name="locality",
            name="preserve_exact_coordinates",
            field=models.BooleanField(default=False),
        ),
    ]
