from caidapp.models import UploadedArchive
from caidapp.services.sequences import recalculate_upload_sequences
from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction


class Command(BaseCommand):
    help = "Recalculate sequences for one upload using its current capture times and localities."

    def add_arguments(self, parser):
        """Accept the ID of one upload."""
        parser.add_argument("upload_id", type=int)
        parser.add_argument("--enable-auto", action="store_true", help="Also recalculate after future media edits.")
        parser.add_argument("--disable-auto", action="store_true", help="Disable automatic updates without regrouping.")

    @transaction.atomic
    def handle(self, *args, **options):
        """Run the sequence calculation and report its result."""
        upload_id = options["upload_id"]
        try:
            if options["enable_auto"] and options["disable_auto"]:
                raise CommandError("Choose only one automatic update option.")
            if options["enable_auto"] or options["disable_auto"]:
                upload = UploadedArchive.objects.select_for_update().get(pk=upload_id)
                if options["enable_auto"] and (not upload.import_finished or upload.taxon_status == "TAIP"):
                    raise CommandError("Wait until upload processing is complete.")
                upload.auto_recalculate_sequences = options["enable_auto"]
                upload.save(update_fields=["auto_recalculate_sequences"])
                if options["disable_auto"]:
                    self.stdout.write(f"Disabled automatic updates for upload {upload_id}.")
                    return
            count = recalculate_upload_sequences(upload_id)
        except UploadedArchive.DoesNotExist as exc:
            raise CommandError(f"Upload {upload_id} does not exist.") from exc
        except ValidationError as exc:
            raise CommandError(exc.messages[0]) from exc
        self.stdout.write(f"Recalculated {count} sequences for upload {upload_id}.")
