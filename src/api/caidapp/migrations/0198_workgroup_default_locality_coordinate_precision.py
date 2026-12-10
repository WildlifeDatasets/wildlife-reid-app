from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0197_locality_preserve_exact_coordinates")]

    operations = [
        migrations.AddField(
            model_name="workgroup",
            name="preserve_exact_locality_coordinates_by_default",
            field=models.BooleanField(
                default=False,
                help_text=(
                    "To help protect camera traps, their coordinates are normally rounded to three decimal places. "
                    "Enable this option to keep exact coordinates for new localities by default. "
                    "You can change the precision for each locality."
                ),
                verbose_name="Keep exact locality coordinates by default",
            ),
        ),
    ]
