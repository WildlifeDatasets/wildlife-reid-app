from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0209_uploadedarchive_archivefile_optional")]
    operations = [
        migrations.AlterField(
            model_name="mediafile",
            name="original_file",
            field=models.CharField(blank=True, default="", max_length=4096, editable=False),
        ),
    ]
