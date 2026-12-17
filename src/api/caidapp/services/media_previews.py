from django.db.models import Q


def static_card_preview_filter(prefix=""):
    """Find media with a card preview without using full-size images or animated videos."""
    return Q(**{f"{prefix}media_file_corrupted": False}) & (
        Q(**{f"{prefix}static_thumbnail__gt": ""})
        | Q(**{f"{prefix}media_type": "image"})
        & (Q(**{f"{prefix}thumbnail__gt": ""}) | Q(**{f"{prefix}preview__gt": ""}))
        | Q(**{f"{prefix}media_type": "video", f"{prefix}image_file__gt": ""})
    )
