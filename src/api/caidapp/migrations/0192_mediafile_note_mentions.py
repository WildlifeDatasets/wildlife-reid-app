import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0191_taskrun_optional_workgroup")]

    operations = [
        migrations.CreateModel(
            name="MediaFileNoteMention",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("code", models.CharField(max_length=255)),
                (
                    "identity",
                    models.ForeignKey(
                        null=True, on_delete=django.db.models.deletion.SET_NULL, to="caidapp.individualidentity"
                    ),
                ),
                (
                    "mediafile",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="note_mentions",
                        to="caidapp.mediafile",
                    ),
                ),
            ],
            options={
                "constraints": [
                    models.UniqueConstraint(fields=("mediafile", "code"), name="unique_mediafile_note_code")
                ],
            },
        ),
        migrations.CreateModel(
            name="NoteMentionReviewItem",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("original", models.TextField()),
                ("proposed", models.TextField()),
                ("candidates", models.JSONField(default=list)),
                ("code_matches", models.JSONField(default=dict)),
                ("pending_codes", models.BooleanField(default=False)),
                ("reviewed", models.BooleanField(default=False)),
                ("mediafile", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, to="caidapp.mediafile")),
                (
                    "run",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="note_review_items",
                        to="caidapp.taskrun",
                    ),
                ),
            ],
        ),
    ]
