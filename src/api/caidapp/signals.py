from caidapp.models import IdentificationModel
from django.db import transaction
from django.db.models.signals import post_delete, post_migrate, post_save, pre_delete, pre_save
from django.dispatch import receiver

from . import models


def _ensure_mediafile_has_observation(mediafile_id, using="default"):
    """Restore the no-detection placeholder if the media file still exists and is empty."""
    observations = models.AnimalObservation.objects.using(using)
    if not models.MediaFile.objects.using(using).filter(pk=mediafile_id).exists():
        return
    if observations.filter(mediafile_id=mediafile_id).exists():
        return
    placeholder, _ = observations.get_or_create(
        mediafile_id=mediafile_id,
        is_no_detection_placeholder=True,
    )
    if observations.filter(mediafile_id=mediafile_id).exclude(pk=placeholder.pk).exists():
        placeholder.delete(using=using)


@receiver(post_migrate)
def create_default_models(sender, **kwargs):
    """Create default IdentificationModel entries after migrations."""
    defaults = [
        {
            "name": "LynxV4-MegaDescriptor-v2-T-256",
            "description": "Default description for Model1",
            "public": True,
            "model_path": "hf-hub:strakajk/LynxV4-MegaDescriptor-v2-T-256",
        },
        {
            "name": "LynxV3-MegaDescriptor-T-224",
            "description": "strakajk/LynxV3-MegaDescriptor-T-224",
            "public": True,
            "model_path": "hf-hub:strakajk/LynxV3-MegaDescriptor-T-224",
        },
    ]

    for default in defaults:
        IdentificationModel.objects.update_or_create(
            name=default["name"],
            defaults=default,
        )


@receiver(post_save, sender=models.CaIDUser)
def create_personal_workgroup(sender, instance, created, **kwargs):
    """Automatically create a personal workgroup for each new user."""
    if not created:
        return

    user = instance.user

    wg = models.WorkGroup.objects.create(
        name=f"{user.username}",
        default_taxon_for_identification=models.get_taxon("Animalia"),
    )

    instance.workgroup = wg
    instance.workgroup_admin = True
    instance.save(update_fields=["workgroup", "workgroup_admin"])


@receiver(post_save, sender=models.MediaFile)
def create_no_detection_placeholder(sender, instance, created, raw=False, using="default", **kwargs):
    """Give every newly created media file one observation row immediately."""
    if created and not raw:
        _ensure_mediafile_has_observation(instance.pk, using=using)


@receiver(pre_save, sender=models.MediaFile)
def remember_sequence_inputs(sender, instance, raw=False, update_fields=None, using="default", **kwargs):
    """Compare only sequence inputs included in this save with their persisted values."""
    instance._sequence_inputs_changed = False
    if raw or instance._state.adding or not instance.pk:
        return
    fields = ("captured_at", "locality_id")
    if update_fields is not None:
        fields = tuple(
            field for field in fields if field in update_fields or field.removesuffix("_id") in update_fields
        )
    if not fields:
        return
    previous = (
        sender.objects.using(using)
        .filter(pk=instance.pk, parent__import_finished=True, parent__auto_recalculate_sequences=True)
        .exclude(parent__taxon_status="TAIP")
        .values_list(*fields)
        .first()
    )
    instance._sequence_inputs_changed = previous is not None and previous != tuple(
        getattr(instance, field) for field in fields
    )


@receiver(post_save, sender=models.MediaFile)
def schedule_changed_sequence_inputs(sender, instance, created, raw=False, using="default", **kwargs):
    """Request regrouping after a successful change to time or locality."""
    if not (raw or created) and getattr(instance, "_sequence_inputs_changed", False):
        from .services.sequences import schedule_upload_sequences

        schedule_upload_sequences(instance.parent_id, using=using)


@receiver(post_delete, sender=models.MediaFile)
def schedule_deleted_sequence_member(sender, instance, using="default", origin=None, **kwargs):
    """Handle a removal that could split a sequence or leave it empty."""
    # Archive/user cascades delete the sequences along with their media files.
    if origin is not None and not isinstance(origin, models.MediaFile) and getattr(origin, "model", None) is not sender:
        return
    from .services.sequences import schedule_upload_sequences

    schedule_upload_sequences(instance.parent_id, deleted_sequence_id=instance.sequence_id, using=using)


@receiver(pre_delete, sender=models.Locality)
def schedule_removed_locality(sender, instance, using="default", **kwargs):
    """Remember affected uploads before Django clears the locality references."""
    # SET_NULL updates the related media files in bulk, bypassing save signals.
    from .services.sequences import schedule_upload_sequences

    upload_ids = (
        models.MediaFile.objects.using(using)
        .filter(locality=instance)
        .order_by()
        .values_list("parent_id", flat=True)
        .distinct()
    )
    for upload_id in upload_ids:
        schedule_upload_sequences(upload_id, using=using)


@receiver(pre_delete, sender=models.Taxon)
def clear_deleted_taxon_confidence(sender, instance, using, **kwargs):
    """Clear the score when taxon deletion unassigns its observations."""
    models.AnimalObservation.objects.using(using).filter(taxon=instance).update(taxon_confidence=None)


@receiver(post_save, sender=models.AnimalObservation)
def remove_superseded_placeholder(sender, instance, raw=False, using="default", **kwargs):
    """Remove a placeholder once a real observation is stored for the same media file."""
    if raw or instance.is_no_detection_placeholder:
        return
    models.AnimalObservation.objects.using(using).filter(
        mediafile_id=instance.mediafile_id,
        is_no_detection_placeholder=True,
    ).exclude(pk=instance.pk).delete()


@receiver(post_delete, sender=models.AnimalObservation)
def restore_placeholder_after_last_observation_delete(sender, instance, using="default", **kwargs):
    """Restore the invariant after deletion, but only once the transaction commits.

    Deferring the check avoids recreating a child while its MediaFile is being
    cascade-deleted.
    """
    mediafile_id = instance.mediafile_id
    transaction.on_commit(
        lambda: _ensure_mediafile_has_observation(mediafile_id, using=using),
        using=using,
    )


@receiver(post_delete, sender=models.MediaFile)
def invalidate_duplicate_proposals(sender, instance, **kwargs):
    """Remove obsolete duplicate suggestions even after deletion outside the duplicate UI."""
    from .duplicate_services import invalidate_deleted_media

    invalidate_deleted_media(instance.pk)


@receiver(post_delete, sender=models.MediaFile)
def release_private_original(sender, instance, using, **kwargs):
    """Clean up an original only after the media deletion has committed."""
    if instance.original_file:
        from .services.original_media import delete_unreferenced_original

        name = instance.original_file
        upload_id = instance.parent_id
        transaction.on_commit(lambda: delete_unreferenced_original(name, upload_id, using), using=using, robust=True)


@receiver(pre_delete, sender=models.UploadedArchive)
def release_auxiliary_originals(sender, instance, using, **kwargs):
    """Remove auxiliary ZIP members after the containing upload deletion commits."""
    mapping = (
        sender.objects.using(using)
        .select_for_update()
        .filter(pk=instance.pk)
        .values_list("import_mapping", flat=True)
        .first()
    )
    auxiliary = (mapping or {}).get("source_archive_auxiliary_files", {})
    if auxiliary:
        from .services.original_media_auxiliary import delete_auxiliary_files

        upload_id = instance.pk
        transaction.on_commit(lambda: delete_auxiliary_files(upload_id, auxiliary), using=using, robust=True)
