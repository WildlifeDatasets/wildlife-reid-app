from django.db import migrations, models


class Migration(migrations.Migration):
    """Albums become tags: same members, hashes and sharing grants, without covers."""

    dependencies = [
        ("caidapp", "0213_merge_original_storage_and_workflow"),
    ]

    operations = [
        migrations.RenameModel("Album", "Tag"),
        migrations.RenameModel("AlbumShareRoleType", "TagShareRoleType"),
        migrations.RenameModel("AlbumShareRole", "TagShareRole"),
        migrations.RenameField("tagsharerole", "album", "tag"),
        migrations.RemoveField("tag", "cover"),
        migrations.RemoveField("tag", "public_hash"),
        migrations.AddField(
            model_name="tag",
            name="color",
            field=models.CharField(
                choices=[
                    ("slate", "Slate"),
                    ("blue", "Blue"),
                    ("teal", "Teal"),
                    ("green", "Green"),
                    ("amber", "Amber"),
                    ("orange", "Orange"),
                    ("red", "Red"),
                    ("purple", "Purple"),
                ],
                default="slate",
                max_length=16,
            ),
        ),
        migrations.AlterModelOptions(name="tag", options={"ordering": ["name", "id"]}),
    ]
