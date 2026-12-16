from caidapp.models import AutomationRule, Notification


def notify_for_email_image(media, predicted_taxon, confidence):
    """Evaluate the workgroup's rules from the transaction saving the classification."""
    if not (media.addition_key or "").startswith("gmail:"):
        return
    archive = media.parent
    if not archive or not archive.email_import_workgroup_id or not archive.owner:
        return
    if archive.owner.workgroup_id != archive.email_import_workgroup_id:
        return

    rules = AutomationRule.objects.filter(
        workgroup_id=archive.email_import_workgroup_id,
        trigger=AutomationRule.Trigger.EMAIL_IMAGE_CLASSIFIED,
        enabled=True,
        owner__workgroup_id=archive.email_import_workgroup_id,
        owner__workgroup_admin=True,
        owner__user__is_active=True,
    ).select_related("owner")
    note = media.note.casefold()
    taxon_id = predicted_taxon.pk if predicted_taxon else None
    for rule in rules:
        conditions = rule.conditions
        required_taxon = conditions.get("taxon_id")
        required_text = conditions.get("note_contains")
        threshold = conditions.get("minimum_confidence_percent")
        if not (required_taxon or required_text):
            continue
        if required_taxon and required_taxon != taxon_id:
            continue
        if required_text and required_text.casefold() not in note:
            continue
        if threshold is not None and (confidence is None or not confidence >= threshold / 100):
            continue

        message = f"{rule.name} — Possible match for {predicted_taxon}." if required_taxon else rule.name
        Notification.create_for(
            message=message,
            users=[rule.owner],
            link_url_name="caidapp:media_file_update",
            link_url_kwargs={"pk": media.pk},
            link_label="Open photo",
        )
