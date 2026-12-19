"""Submit the same signed identity review that a browser receives."""


def post_reviewed_merge(client, url, data, **kwargs):
    preview = client.get(url)
    return client.post(url, {**data, "merge_review": preview.context["merge_review"]}, **kwargs)
