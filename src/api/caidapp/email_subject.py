import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from string import Formatter

from django.core.exceptions import ValidationError
from django.utils import timezone

DEFAULT_EMAIL_SUBJECT_TEMPLATE = "{datetime:MMM D YYYY H:mm:ss}, {locality}"
MAX_SUBJECT_LENGTH = 1000
TEXT_FIELDS = {"locality", "taxon", "identity"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DATE_MARKERS = {
    "YYYY": ("year", r"[0-9]{4}"),
    "MMM": ("month", r"[A-Za-z]{3}"),
    "MM": ("month", r"[0-9]{2}"),
    "M": ("month", r"[0-9]{1,2}"),
    "DD": ("day", r"[0-9]{2}"),
    "D": ("day", r"[0-9]{1,2}"),
    "HH": ("hour", r"[0-9]{2}"),
    "H": ("hour", r"[0-9]{1,2}"),
    "mm": ("minute", r"[0-9]{2}"),
    "ss": ("second", r"[0-9]{2}"),
}
FORMAT_TOKENS = re.compile(r"YYYY|MMM|MM|DD|HH|mm|ss|M|D|H|[ \t]+|.")
FORWARD_PREFIX = re.compile(r"^(?:(?:fwd?|přep(?:\.|osláno)?)\s*:\s*)+", re.IGNORECASE)


@dataclass(frozen=True)
class EmailSubject:
    captured_at: datetime
    locality: str = ""
    taxon: str = ""
    identity: str = ""


def _literal_pattern(text):
    return "".join(r"[ \t]*" if part.isspace() else re.escape(part) for part in re.split(r"(\s+)", text))


def _datetime_pattern(date_format):
    parts = []
    seen = set()
    for token in FORMAT_TOKENS.findall(date_format):
        if token in DATE_MARKERS:
            component, pattern = DATE_MARKERS[token]
            if component in seen:
                raise ValidationError("Each component of the date and time can appear only once.")
            seen.add(component)
            parts.append(f"(?P<{component}>{pattern})")
        elif token.isspace():
            parts.append(r"[ \t]+")
        elif token.isalpha() and token != "T":
            raise ValidationError("Unknown date formatting marker. Use the markers listed in the template help.")
        else:
            parts.append(re.escape(token))
    if not {"year", "month", "day"} <= seen:
        raise ValidationError("The datetime format must include a year, month and day.")
    if seen & {"hour", "minute", "second"} and not {"hour", "minute"} <= seen:
        raise ValidationError("Include both hours (H or HH) and minutes (mm) when specifying a time.")
    return "".join(parts)


@lru_cache(maxsize=128)
def compile_subject_template(template):
    """Compile literal separators and the supported placeholders into a subject matcher."""
    if "\n" in template or "\r" in template:
        raise ValidationError("Enter the subject template on one line.")
    try:
        fields = list(Formatter().parse(template.strip()))
    except ValueError as exc:
        raise ValidationError("Use matching braces around each placeholder, such as {locality}.") from exc

    pattern = []
    seen = set()
    for index, (literal, name, date_format, conversion) in enumerate(fields):
        pattern.append(_literal_pattern(literal))
        if name is None:
            continue
        if conversion or name not in {*TEXT_FIELDS, "datetime"}:
            raise ValidationError("Use only the datetime, locality, taxon and identity placeholders.")
        if name in seen:
            raise ValidationError("Each placeholder can appear only once.")
        seen.add(name)
        following = fields[index + 1][0] if index + 1 < len(fields) else ""
        if index + 1 < len(fields) and not following.strip():
            raise ValidationError("Separate placeholders with punctuation, such as a comma or a vertical bar.")
        if name == "datetime":
            pattern.append(_datetime_pattern(date_format))
        elif date_format:
            raise ValidationError("Only the datetime placeholder accepts a format.")
        elif following:
            # Use the first separator following a text value.
            pattern.append(f"(?P<{name}>(?>.+?(?={_literal_pattern(following)})))")
        else:
            pattern.append(f"(?P<{name}>.+)")
    if "datetime" not in seen:
        raise ValidationError("Include a datetime placeholder with the date format.")
    return re.compile("".join(pattern))


def subject_preview(subject):
    """Return a bounded subject with control characters escaped for diagnostics."""
    preview = subject[:200]
    if len(subject) > len(preview):
        preview += "…"
    return repr(preview)


def _invalid_subject(subject, reason):
    return ValidationError(f"{reason} Received subject: {subject_preview(subject)}.")


def parse_subject(subject, template=DEFAULT_EMAIL_SUBJECT_TEMPLATE):
    """Apply the subject template and interpret its time in the application time zone."""
    if len(subject) > MAX_SUBJECT_LENGTH:
        raise _invalid_subject(subject, "The subject is too long.")
    pattern = compile_subject_template(template)
    text = subject.strip()
    if template == DEFAULT_EMAIL_SUBJECT_TEMPLATE:
        text = FORWARD_PREFIX.sub("", text)
    match = pattern.fullmatch(text)
    if not match:
        raise _invalid_subject(subject, "The subject does not match the configured template.")

    values = match.groupdict()
    month = values["month"]
    try:
        captured_at = datetime(
            int(values["year"]),
            int(month) if month.isascii() and month.isdigit() else MONTHS.index(month.title()) + 1,
            int(values["day"]),
            int(values.get("hour", 0)),
            int(values.get("minute", 0)),
            int(values.get("second", 0)),
        )
    except ValueError as exc:
        raise _invalid_subject(subject, "Invalid capture date or time in the subject.") from exc
    return EmailSubject(
        timezone.make_aware(captured_at, timezone.get_default_timezone()),
        **{field: values.get(field, "").strip() for field in TEXT_FIELDS},
    )
