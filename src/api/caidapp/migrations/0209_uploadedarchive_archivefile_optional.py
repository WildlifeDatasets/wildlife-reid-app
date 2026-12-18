import caidapp.model_tools
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0208_uploadedarchive_auto_recalculate_sequences")]
    operations = [
        migrations.AlterField(
            model_name="uploadedarchive",
            name="archivefile",
            field=models.FileField(
                blank=True,
                max_length=500,
                upload_to=caidapp.model_tools.get_zip_path_in_unique_folder,
                verbose_name="Archive File",
            ),
        ),
    ]
