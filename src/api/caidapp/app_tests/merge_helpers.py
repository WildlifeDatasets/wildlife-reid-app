"""Submit the same signed identity review that a browser receives."""


def post_reviewed_merge(client, url, data, **kwargs):
    """Fetch the merge preview and post the data together with its review token."""
    preview = client.get(url)
    return client.post(url, {**data, "merge_review": preview.context["merge_review"]}, **kwargs)
