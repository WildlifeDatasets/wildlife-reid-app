"""Workgroup overview of the existing review queues."""

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db.models import Max, Q
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from . import duplicate_hashes, models
from .services import cleaning
from .services.identity_review import outlier_is_current
from .views_duplicates import _visible_proposals


def _pair_count(result):
    """Count unique pairs across all search methods, excluding resolved and suppressed pairs."""
    if result.status not in {"done", "error"}:
        return 0
    rows = (result.name_pairs or []) + (result.pixel_pairs or [])
    if result.status == "done":
        rows += (result.mega_pairs or []) + (result.local_pairs or [])
    pairs = [(row.get("class_id_a"), row.get("class_id_b")) for row in rows]
    ids = {pk for pair in pairs for pk in pair if pk}
    current = set(
        models.IndividualIdentity.objects.filter(owner_workgroup=result.workgroup_id, pk__in=ids).values_list(
            "pk", flat=True
        )
    )
    excluded = models.MergeIdentitySuggestionExclusion.excluded_pair_ids(result.workgroup_id)
    return len(
        {
            tuple(sorted((a, b)))
            for a, b in pairs
            if a in current and b in current and a != b and tuple(sorted((a, b))) not in excluded
        }
    )


def _outlier_count(result):
    items = result.suggestions or []
    media_ids = {item["suspicious_mediafile_id"] for item in items if item.get("suspicious_mediafile_id")}
    rows = (
        models.AnimalObservation.objects.filter(
            mediafile_id__in=media_ids, mediafile__parent__owner__workgroup_id=result.workgroup_id
        )
        .select_related("mediafile")
        .defer("metadata_json", "mediafile__metadata_json", "mediafile__hash_details")
    )
    by_id = {}
    single = {}
    for row in rows:
        by_id[row.pk] = row
        # Older results only identify a media file. Any second observation makes it ambiguous.
        single[row.mediafile_id] = None if row.mediafile_id in single else row
    # Include siblings when checking legacy suggestions, even if they are unassigned.
    identities = set(
        models.IndividualIdentity.objects.filter(
            owner_workgroup_id=result.workgroup_id, pk__in={r.identity_id for r in by_id.values() if r.identity_id}
        ).values_list("pk", flat=True)
    )
    reviewed = cleaning.reviewed_versions(result.workgroup_id, by_id.values())
    pending = set()
    stale = False
    for item in items:
        row = (
            by_id.get(item["observation_id"])
            if item.get("observation_id")
            else single.get(item.get("suspicious_mediafile_id"))
        )
        if item.get("current_identity_id") not in identities or not outlier_is_current(item, row):
            stale = True
        elif (row.uuid, cleaning.input_version(row, row.mediafile)) not in reviewed:
            pending.add(row.pk)
    return len(pending), stale


@login_required
@require_GET
def dashboard(request):
    """Show only the tools and results available to the current workgroup member."""
    profile = request.user.caiduser
    group = profile.workgroup
    if not group:
        raise PermissionDenied("Select a working group first")

    scan = models.DuplicateScan.objects.filter(workgroup=group).only("created_at", "status").last()
    schedule = models.DuplicateHashSchedule.objects.filter(workgroup=group).first()
    status = scan.status if scan else ""
    if schedule and schedule.active_scan_id:
        status = "processing"
    elif schedule and schedule.task_id:
        status = "scheduled"
    pending = status in {"queued", "processing", "scheduled"}
    incomplete = bool(
        scan
        and not pending
        and duplicate_hashes.group_media(group.pk)
        .exclude(hash_status="ready", hash_version=duplicate_hashes.HASH_VERSION, hash_message="")
        .exists()
    )
    context = {
        "pending": pending,
        "schedule": schedule,
        "incomplete": incomplete,
        "workgroup": group,
        "scan": scan,
        "scan_status": {"succeeded": "done", "failed": "error"}.get(status, status),
        "duplicate_count": _visible_proposals(request, scan, "pending").count(),
        "can_start": profile.can_edit("other"),
    }
    if profile.workgroup_admin and not request.user.is_staff:
        context["known_run"] = (
            models.TaskRun.objects.filter(workgroup=group, kind="review_known")
            .only("uuid", "created_at", "status")
            .order_by("-pk")
            .first()
        )
        known = context["known_run"]
        context["known_active"] = bool(known and known.status in {"queued", "running"})
        pending = context["pending"] = pending or context["known_active"]
    if request.user.is_staff:
        pairs = models.IdentificationSimilarPairResult.objects.filter(workgroup=group).first()
        outliers = models.IdentificationOutlierSuggestionResult.objects.filter(workgroup=group).last()
        pair_status = getattr(pairs, "status", "")
        if pairs and pairs.pixel_status == "processing":
            pair_status = "processing"
        elif pairs and pairs.pixel_status == "error" and pair_status == "done":
            pair_status = "partial"
        latest = None
        if pairs or outliers:
            changes = models.AnimalObservation.objects.filter(
                identity__owner_workgroup=group,
                mediafile__parent__owner__workgroup=group,
                mediafile__parent__import_finished=True,
                is_no_detection_placeholder=False,
            ).aggregate(edit=Max("updated_at"), upload=Max("mediafile__parent__uploaded_at"))
            latest = max((value for value in changes.values() if value), default=None)
        outlier_count, stale = _outlier_count(outliers) if outliers and outliers.status == "done" else (0, False)
        context.update(
            pending=pending
            or pair_status == "processing"
            or bool(outliers and outliers.status in {"pending", "processing"}),
            pairs=pairs,
            pair_status=pair_status,
            pairs_stale=pairs and latest and latest > pairs.created_at,
            outliers_stale=outliers and ((latest and latest > outliers.created_at) or stale),
            pair_count=_pair_count(pairs) if pairs else 0,
            outliers=outliers,
            outlier_count=outlier_count,
        )
    return render(request, "caidapp/data_cleaning.html", context)


RUN_ROUTES = {
    models.DuplicateScan: ("Duplicate media files", "caidapp:duplicate_scan"),
    models.IdentificationSimilarPairResult: ("Similar identities", "caidapp:similar_identity_pairs_result"),
    models.IdentificationOutlierSuggestionResult: (
        "Identity outliers",
        "caidapp:identification_outlier_suggestions_result",
    ),
}


def _recent_checks(member):
    checks = []
    for model, (label, route) in RUN_ROUTES.items():
        if model != models.DuplicateScan and not member.user.is_staff:
            continue
        key = "uuid" if model == models.DuplicateScan else "pk"
        runs = model.objects.filter(workgroup=member.workgroup).only("id" if key == "pk" else key, "status", "created_at").order_by("-pk")[:5]
        checks.extend((label, route, getattr(run, key), run) for run in runs)
    return sorted(checks, key=lambda row: row[3].created_at, reverse=True)[:10]


def _link_history_runs(member, page):
    """Keep archived decisions readable even if their original check was deleted."""
    for model, (label, route) in RUN_ROUTES.items():
        if model == models.DuplicateScan:
            actions = (cleaning.Action.DISMISS, cleaning.Action.REMOVE)
            key = "uuid"
        elif not member.user.is_staff:
            continue
        else:
            actions = (
                (cleaning.Action.KEEP, cleaning.Action.CORRECT)
                if model == models.IdentificationOutlierSuggestionResult
                else (cleaning.Action.MERGE, cleaning.Action.EXCLUDE)
            )
            key = "pk"
        entries = [entry for entry in page if entry.run_id and entry.action in actions]
        runs = dict(
            model.objects.filter(
                workgroup_id=member.workgroup_id, pk__in=[entry.run_id for entry in entries]
            ).values_list("pk", key)
        )
        for entry in entries:
            if entry.run_id in runs:
                entry.run_url = reverse(route, args=[runs[entry.run_id]])
                entry.run_label = label


def _history(member):
    if not member.workgroup_id:
        raise PermissionDenied
    rows = models.CleaningDecision.objects.filter(workgroup_id=member.workgroup_id)
    if not member.user.is_staff:
        rows = rows.exclude(action__in=[cleaning.Action.KEEP, cleaning.Action.CORRECT])
        if not member.workgroup_admin:
            rows = rows.filter(Q(reviewer=member) | Q(action__in=[cleaning.Action.DISMISS, cleaning.Action.REMOVE]))
    return rows


@login_required
@require_GET
def history(request):
    """Show the workgroup's cleaning history with an optional action filter."""
    member = request.user.caiduser
    rows = _history(member)
    action = request.GET.get("action", "")
    choices = [
        (key, label)
        for key, label in cleaning.Action.choices
        if request.user.is_staff or key not in (cleaning.Action.KEEP, cleaning.Action.CORRECT)
    ]
    if action in dict(choices):
        rows = rows.filter(action=action)
    if request.GET.get("mine"):
        rows = rows.filter(reviewer=member)
    page = Paginator(rows, 25).get_page(request.GET.get("page"))
    _link_history_runs(member, page)
    for entry in page:
        entry.can_undo = cleaning.can_undo(member, entry)
        entry.permanent = entry.action in cleaning.PERMANENT
        entry.identity_action = entry.action in cleaning.IDENTITY_ACTIONS
    return render(
        request,
        "caidapp/cleaning_history.html",
        {
            "page_obj": page,
            "choices": choices,
            "history": _recent_checks(member),
            "action": action,
            "workgroup": member.workgroup,
        },
    )


@login_required
@require_POST
def undo(request, pk, identity=False):
    """Undo one cleaning decision from the history."""
    member = request.user.caiduser
    entry = get_object_or_404(_history(member), pk=pk)
    if identity != (entry.action in cleaning.IDENTITY_ACTIONS):
        raise PermissionDenied
    try:
        cleaning.undo(member, entry.pk)
    except cleaning.Changed:
        messages.warning(request, "The reviewed records changed or are unavailable. Nothing was undone.")
    else:
        messages.success(request, "Decision undone. The history entry has been retained.")
    url = reverse("caidapp:cleaning_history")
    if request.GET:
        url += "?" + request.GET.urlencode()
    return redirect(url)
