from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0209_observation_pair_annotation")]

    operations = [
        migrations.AddField(
            model_name="observationpairannotation",
            name="attempt",
            field=models.PositiveIntegerField(default=1),
        ),
        migrations.RemoveConstraint(model_name="observationpairannotation", name="unique_pair_review"),
        migrations.AddConstraint(
            model_name="observationpairannotation",
            constraint=models.UniqueConstraint(
                fields=["reviewer", "left", "right", "input_version", "attempt"], name="unique_pair_review_attempt"
            ),
        ),
    ]
