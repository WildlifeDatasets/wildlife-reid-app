from caidapp.models import UploadedArchive
from caidapp.services.reclassification import prediction_batches, refresh_predictions
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Count eligible image crops, or refresh raw taxon predictions in batches with --apply."

    def add_arguments(self, parser):
        """Scope work to one upload and optionally selected media files."""
        parser.add_argument("upload_id", type=int)
        parser.add_argument("--media-id", action="append", type=int)
        parser.add_argument("--apply", action="store_true", help="Run inference and save raw predictions.")

    def handle(self, *args, **options):
        """Commit each completed batch independently and report stale observations."""
        upload = UploadedArchive.objects.filter(pk=options["upload_id"]).first()
        if not upload or not upload.import_finished or upload.taxon_status == "TAIP":
            raise CommandError("Select an existing, completed upload with no active taxon processing.")
        media_ids = set(options["media_id"] or [])
        if media_ids and upload.mediafile_set.filter(pk__in=media_ids).count() != len(media_ids):
            raise CommandError("All selected media files must belong to this upload.")
        total = updated = 0
        for files, snapshots in prediction_batches(upload.pk, media_ids or None):
            total += len(snapshots)
            if options["apply"]:
                try:
                    updated += refresh_predictions(upload.pk, files, snapshots)
                except Exception as exc:
                    raise CommandError(f"Batch failed after {updated} saved predictions. {exc}") from exc
                self.stdout.write(f"Processed {total}, saved {updated}, skipped {total - updated}.")
        self.stdout.write(f"Eligible image observations: {total}. Saved predictions: {updated}.")
