import math

from django import template

from .. import media_access, models
from ..permissions import can_send_taxon_archive

register = template.Library()


@register.simple_tag
def form_control(field):
    """Connect the shared control to its help and all validation messages."""
    widget = field.field.widget
    classes = {"checkbox": "form-check-input", "select": "form-select"}
    control_class = classes.get(getattr(widget, "input_type", None), "form-control")
    attrs = {"class": f"{widget.attrs.get('class', '')} {control_class}".strip()}
    descriptions = widget.attrs.get("aria-describedby", "").split()
    if field.errors:
        attrs["aria-invalid"] = "true"
        descriptions.append(f"{field.auto_id}_error")
    if field.help_text:
        descriptions.append(f"{field.auto_id}_helptext")
    if descriptions:
        attrs["aria-describedby"] = " ".join(dict.fromkeys(descriptions))
    return field.as_widget(attrs=attrs)


@register.simple_tag
def querystring(querydict, **updates):
    """Build a filtered query string on the project's pinned Django 4.2."""
    params = querydict.copy()
    for key, value in updates.items():
        if value is None:
            params.pop(key, None)
        else:
            params[key] = value
    encoded = params.urlencode()
    return f"?{encoded}" if encoded else ""


@register.filter
def mul(value, arg):
    """Multiplies the value by the argument."""
    try:
        return float(value) * float(arg)
    except (ValueError, TypeError):
        return ""


@register.filter
def floor(value):
    """Floors the float to the nearest lower integer."""
    try:
        return math.floor(float(value))
    except (ValueError, TypeError):
        return ""


@register.filter
def chunk(queryset, size):
    """Split a queryset into chunks of the specified size."""
    for i in range(0, len(queryset), size):
        yield queryset[i : i + size]


@register.filter
def order_by(queryset, field):
    """Order a queryset by the specified field."""
    return queryset.order_by(field)


@register.filter
def get_verbose_name_plural(model):
    """Return the plural verbose name of a model."""
    return model._meta.verbose_name_plural


@register.filter
def get_model_fields(model):
    """Return the fields of a model."""
    return model._meta.fields


@register.simple_tag
def taxon_archive_actions(profile, archive):
    """Expose available taxon actions at an archive's current processing state."""
    ready = (
        archive.import_finished and archive.taxon_status in {"TAID", "TKN", "TV"} and not archive.contains_single_taxon
    )
    can_annotate = ready and profile.show_taxon_classification and profile.can_edit("taxon")
    can_verify = ready and archive.taxon_status in {"TAID", "TKN"}
    can_send = (
        ready
        and archive.taxon_status in {"TKN", "TV"}
        and not archive.is_for_identification
        and can_send_taxon_archive(profile)
    )
    if can_send:
        can_send = (
            archive._card_ready_for_identification
            if hasattr(archive, "_card_ready_for_identification")
            else models.get_taxon_archives_ready_for_identification(profile).filter(pk=archive.pk).exists()
        )
    next_step = None
    if can_annotate and archive.taxon_status == "TAID":
        next_step = archive.next_processing_step_structure()
    elif can_verify and archive.taxon_status == "TKN":
        next_step = archive.next_processing_step_structure()
    elif can_send and archive.taxon_status == "TV":
        next_step = archive.next_processing_step_structure()
    return {
        "annotate": can_annotate and archive.taxon_status == "TAID",
        "verify": can_verify,
        "send": can_send,
        "manage": profile.can_edit("other"),
        "delete": profile.can_edit("other") and archive.taxon_status != "TAIP",
        "next_step": next_step,
    }


@register.filter
def public_media_url(field_file):
    """Return a time-limited media URL for a page that visitors open without signing in."""
    return media_access.public_media_url(field_file)
