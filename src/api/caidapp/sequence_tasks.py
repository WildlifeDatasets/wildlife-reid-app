import logging

from celery import shared_task
from django.core.exceptions import ValidationError

from .services.sequences import recalculate_upload_sequences

logger = logging.getLogger("app")


@shared_task(name="caidapp.tasks.recalculate_upload_sequences", queue="celery")
def recalculate_sequences_task(upload_id, deleted_sequence_ids=(), using="default"):
    """Recalculate against committed data, serializing concurrent work per upload."""
    try:
        return recalculate_upload_sequences(
            upload_id,
            deleted_sequence_ids=deleted_sequence_ids,
            only_ready=True,
            using=using,
        )
    except ValidationError:
        logger.warning("Skipping automatic sequence recalculation for upload %s with shared sequences", upload_id)
