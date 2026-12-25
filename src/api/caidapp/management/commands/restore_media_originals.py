from caidapp.models import UploadedArchive
from caidapp.services.original_media_audit import audit_upload
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Restore and verify originals for registered media while retaining the source ZIPs."

    def add_arguments(self, parser):
        """Allow operators to select uploads or resume by upload ID."""
        parser.add_argument("--upload-id", type=int, action="append")
        parser.add_argument("--after-id", type=int, default=0)

    def handle(self, *args, **options):
        """Restore originals for completed uploads, reporting entries that need attention."""
        ids = UploadedArchive.objects.filter(import_finished=True, pk__gt=options["after_id"])
        if options["upload_id"]:
            ids = ids.filter(pk__in=options["upload_id"])
        failures = 0
        for upload_id in ids.order_by("pk").values_list("pk", flat=True).iterator():
            report = audit_upload(upload_id, restore=True)
            for error in report["errors"]:
                self.stderr.write(f"Upload {upload_id}: {error}")
            self.stdout.write(
                f"Upload {upload_id}: {report['verified']} originals verified, "
                f"{report['restored']} restored, {report['problems']} problems."
            )
            failures += report["problems"]
        if failures:
            raise CommandError(f"{failures} media files or uploads need attention. All input ZIPs were retained.")
