"""Render already saved identity mentions without changing note text."""

import json

from django import template

from ..services.note_mentions import note_parts

register = template.Library()


@register.simple_tag(takes_context=True)
def note_mention_data(context, mediafile):
    """Provide the editor with saved links in the viewer's workgroup."""
    parts = note_parts(mediafile, workgroup_id=context["request"].user.caiduser.workgroup_id)
    return json.dumps({part["text"].lower(): part for part in parts if "tooltip" in part})
