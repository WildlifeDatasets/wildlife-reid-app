from caidapp.models import AutomationRule, Notification


def email_image_taxa(media):
    """Read the assigned taxa and their scores from real observations."""
    return list(
        media.observations.filter(is_no_detection_placeholder=False)
        .order_by()
        .values_list("taxon_id", "taxon__name", "taxon_confidence")
        .distinct()
    )


def evaluate_email_rule(conditions, note, taxa):
    """Return whether the rule matches and the reason shown in a test."""
    required_taxon = conditions.get("taxon_id")
    required_text = conditions.get("note_contains")
    threshold = conditions.get("minimum_confidence_percent")
    if not (required_taxon or required_text):
        return False, "No conditions were set."
    if required_text and required_text.casefold() not in note.casefold():
        return False, "The note does not contain the requested text."
    if required_taxon:
        matches = [score for taxon_id, _, score in taxa if taxon_id == required_taxon]
        if not matches:
            return False, "No observation has the requested taxon."
        if threshold is not None and not any(score is not None and score >= threshold / 100 for score in matches):
            return False, "The matching taxon's score is missing or below the rule's minimum."
    return True, "All conditions match."


def notify_for_email_image(media):
    """Evaluate the workgroup's rules from the transaction saving the classification."""
    if not (media.addition_key or "").startswith("gmail:"):
        return
    archive = media.parent
    if not archive or not archive.email_import_workgroup_id or not archive.owner:
        return
    if archive.owner.workgroup_id != archive.email_import_workgroup_id:
        return

    rules = list(
        AutomationRule.objects.filter(
            workgroup_id=archive.email_import_workgroup_id,
            trigger=AutomationRule.Trigger.EMAIL_IMAGE_CLASSIFIED,
            enabled=True,
            owner__workgroup_id=archive.email_import_workgroup_id,
            owner__workgroup_admin=True,
            owner__user__is_active=True,
        ).select_related("owner")
    )
    if not rules:
        return
    taxa = email_image_taxa(media)
    for rule in rules:
        conditions = rule.conditions
        matched, _ = evaluate_email_rule(conditions, media.note, taxa)
        if not matched:
            continue

        required_taxon = conditions.get("taxon_id")
        taxon_name = next((name for taxon_id, name, _ in taxa if taxon_id == required_taxon), None)
        message = f"{rule.name} — Possible match for {taxon_name}." if taxon_name else rule.name
        Notification.create_for(
            message=message,
            users=[rule.owner],
            link_url_name="caidapp:media_file_update",
            link_url_kwargs={"pk": media.pk},
            link_label="Open photo",
        )
