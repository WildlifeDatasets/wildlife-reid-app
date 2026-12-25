"""Shared wording helpers for counts shown to users."""

from django.contrib.humanize.templatetags.humanize import intcomma


def count_label(count, singular: str, plural: str | None = None) -> str:
    """Return a count with a thousands separator and the matching noun, e.g. "1,204 media files"."""
    if plural is None:
        plural = singular[:-1] + "ies" if singular.endswith("y") else singular + "s"
    return f"{intcomma(count)} {singular if count == 1 else plural}"
