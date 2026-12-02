from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [("caidapp", "0192_mediafile_note_mentions")]

    operations = [
        migrations.RemoveField(model_name="caiduser", name="import_dir"),
        migrations.RemoveField(model_name="caiduser", name="dir_import_status"),
        migrations.RemoveField(model_name="caiduser", name="dir_import_message"),
    ]
