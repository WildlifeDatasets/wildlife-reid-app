import sqlite3

from django.conf import settings
from django.contrib import admin
from django.core.exceptions import PermissionDenied
from django.http import JsonResponse
from django.template.response import TemplateResponse
from django.views.decorators.http import require_GET

from .operations_monitor import read_samples


@require_GET
def dashboard(request):
    """Render operational monitoring for application superusers."""
    if not request.user.is_superuser:
        raise PermissionDenied
    log_services = "api taxon_worker identification_worker duplicate_worker operations_monitor"
    log_command = f"docker compose logs --tail=100 -f {log_services}"
    if settings.DEBUG:
        dev_services = " ".join(f"{name}_dev" for name in log_services.split())
        log_command = f"docker compose -f docker-compose.dev.yml logs --tail=100 -f {dev_services}"
    return TemplateResponse(
        request,
        "admin/operations.html",
        {**admin.site.each_context(request), "title": "Operations monitoring", "log_command": log_command},
    )


@require_GET
def data(request):
    """Serve the latest cached sample and requested hourly history."""
    if not request.user.is_superuser:
        raise PermissionDenied
    try:
        samples = read_samples(include_history=request.GET.get("history") == "1")
    except sqlite3.Error:
        return JsonResponse({"error": "Monitoring storage is temporarily unavailable."}, status=503)
    return JsonResponse(samples)
