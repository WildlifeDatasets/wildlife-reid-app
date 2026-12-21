"""Short guides for the current workspace, keyed by Django route name."""

from django import template

register = template.Library()

GUIDES = {
    "home": (
        "Getting started",
        (
            "Where do I begin?",
            "If both workflows are available, choose One species to go straight to identification. "
            "Choose Mixed or unknown to classify taxa first. The checklist follows your latest upload.",
        ),
        (
            "How does progress work?",
            "Home checks the current collection each time you visit. Switching to My uploads limits collection "
            "progress to your own media files. Your first CSV or XLSX export from Observations counts across "
            "both views.",
        ),
    ),
    "upload": (
        "Uploading media",
        (
            "Do I need taxon classification?",
            "If you already know the species, choose Individual identification for a single-species upload. "
            "Choose Taxon classification for mixed or unknown species. If only one workflow is enabled, "
            "it is selected automatically.",
        ),
        (
            "What can I upload?",
            "Start with a few images or videos. You can also add a folder or ZIP file. Check the upload "
            "settings before submitting.",
        ),
        (
            "What happens next?",
            "Follow progress in Uploads. A media file starts with a no-detection placeholder. When objects are "
            "detected, each gets its own observation.",
        ),
    ),
    "taxon": (
        "Reviewing taxa",
        (
            "What should I check?",
            "Inspect each bounding box and the suggested taxon. Annotate missing taxa first, then verify the "
            "classifications. Confirm an empty capture only after checking the whole media file.",
        ),
        (
            "What does confidence mean?",
            "The score describes the model’s prediction. Check the visible features yourself, especially when "
            "an animal is partly hidden. Use a broader taxon if the species is unclear.",
        ),
    ),
    "observations": (
        "Working in the Library",
        (
            "What is an observation?",
            "One observation describes one object in a media file. Two animals in the same capture can have "
            "separate boxes, taxa and identities. A no-detection placeholder records that no object was found.",
        ),
        (
            "What am I selecting?",
            "Grouping changes the display. Check the selection count before editing. Actions that mention "
            "containing media files can affect other observations in those files.",
        ),
        (
            "How do I export?",
            "Open Export. Quick CSV and Quick XLSX include matching observations across all pages and "
            "ignore checkboxes. To limit the export, use Selected observations only when available.",
        ),
        (
            "How do tags work?",
            "A tag labels whole media files, so every observation in a tagged file shows it. Select observations "
            "and choose Add or remove tag to change their media files. Filter by several tags at once.",
        ),
    ),
    "sequences": (
        "Understanding sequences",
        (
            "What belongs together?",
            "A sequence groups media files captured close together in time. It can contain several animals, and "
            "an animal can disappear between captures.",
        ),
        (
            "Is it the same individual?",
            "Timing alone cannot establish identity. Compare distinctive markings before assigning an identity "
            "across observations.",
        ),
    ),
    "identity": (
        "Identifying individuals",
        (
            "How do I evaluate suggestions?",
            "Compare the same side of the animal and look for several matching features, such as spot patterns "
            "or scars. A high ranking alone does not confirm a match.",
        ),
        (
            "What if I’m unsure?",
            "Leave the observation unassigned until you have better evidence. An identity can link the same "
            "individual across sequences, dates and locations.",
        ),
        (
            "When should I merge?",
            "Merge only when two catalogue entries describe the same individual. Review observations from both "
            "entries first. A merge brings their observations under one identity.",
        ),
    ),
    "export": (
        "Exporting results",
        (
            "What will be included?",
            "Check the media file and row counts. A single media file can contribute several observation rows. "
            "Return to the selection if the scope looks too broad.",
        ),
        (
            "Which format should I use?",
            "Choose CSV for analysis or XLSX for a spreadsheet. Choose ZIP to include media files. Check the "
            "selected columns before downloading.",
        ),
    ),
}

TOPICS = {
    "home": "home",
    "new_upload": "upload",
    "uploads": "upload",
    "uploadedarchive_detail": "upload",
    "taxon_processing": "taxon",
    "verify_taxa": "taxon",
    "missing_taxon_annotation": "taxon",
    "missing_taxon_annotation_in_uploadedarchive": "taxon",
    "missing_taxon_annotation_for_mediafile": "taxon",
    "library": "observations",
    "tags": "observations",
    "media_file_update": "observations",
    "sequences": "sequences",
    "dash_identities": "identity",
    "individual_identities": "identity",
    "individual_identity_detail": "identity",
    "manual_identification": "identity",
    "manual_identification_mediafile": "identity",
    "get_individual_identity": "identity",
    "get_individual_identity_by_media_file": "identity",
    "merge_identities": "identity",
    "suggest_merge_identities": "identity",
    "download_observations": "export",
    "download_sequences": "export",
}


@register.simple_tag
def page_help(route):
    """Return a title and question/answer pairs only on supported pages."""
    topic = TOPICS.get(route)
    if topic:
        title, *questions = GUIDES[topic]
        return {"title": title, "questions": questions}
