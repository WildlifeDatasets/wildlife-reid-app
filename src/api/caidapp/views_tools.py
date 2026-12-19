from django.utils.http import url_has_allowed_host_and_scheme


def catalog_return_url(request):
    """Use the same validated return target for Save and Cancel."""
    target = request.POST.get("next") or request.GET.get("next")
    if target and url_has_allowed_host_and_scheme(
        target, allowed_hosts={request.get_host()}, require_https=request.is_secure()
    ):
        return target
    return None


def add_querystring_to_context(request, context):
    """Add the query string to the context so it can be used in the template for pagination."""
    query_params = request.GET.copy()
    query_params.pop("page", None)
    context["query_string"] = query_params.urlencode()
    return context
