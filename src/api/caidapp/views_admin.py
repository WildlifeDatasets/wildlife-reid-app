"""Staff navigation and installation-wide maintenance."""

from functools import wraps

from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.core import signing
from django.db.models import Count, Max
from django.http import Http404, HttpResponseForbidden
from django.shortcuts import redirect, render
from django.views.decorators.http import require_GET, require_POST

from . import admin_runs, model_weight_runs
from .models import MediaFile, TaskRun


def installation_admin_required(view):
    """Allow the view only to accounts that may manage the installation."""

    @wraps(view)
    def checked(request, *args, **kwargs):
        if not model_weight_runs.can_manage(request.user):
            return HttpResponseForbidden()
        return view(request, *args, **kwargs)

    return checked


def _review(kind):
    if kind == admin_runs.CLEANUP:
        ids = list(admin_runs.empty_files().values_list("pk", flat=True))
        return {"count": len(ids), "snapshot": admin_runs.snapshot(ids)}
    return (
        MediaFile.objects.exclude(mediafile="")
        .exclude(mediafile__isnull=True)
        .aggregate(count=Count("pk"), max_id=Max("pk"))
    )


def _salt(request, kind):
    return f"administration:{request.user.pk}:{kind}"


@staff_member_required
@require_GET
def administration(request):
    """Show staff links and only expose installation jobs to superusers."""
    template = "caidapp/administration.html"
    if not model_weight_runs.can_manage(request.user):
        return render(request, template)
    kind = request.GET.get("review")
    if kind:
        if kind not in (admin_runs.CLEANUP, admin_runs.FORCE):
            raise Http404
        review = _review(kind)
        return render(
            request,
            template,
            {
                "review": admin_runs.OPERATIONS[kind],
                "kind": kind,
                "deleting": kind == admin_runs.CLEANUP,
                "count": review["count"],
                "confirmation": signing.dumps(review, salt=_salt(request, kind)),
            },
        )

    group = request.user.caiduser.workgroup
    jobs = TaskRun.objects.filter(kind__in=[model_weight_runs.KIND, *admin_runs.OPERATIONS])
    latest = {job.kind: job for job in jobs.filter(workgroup=None).order_by("kind", "-created_at").distinct("kind")}
    if group:
        latest[admin_runs.ASSIGN] = jobs.filter(kind=admin_runs.ASSIGN, workgroup=group).order_by("-created_at").first()
    rows = {
        key: {
            "kind": key,
            "operation": op,
            "last": latest.get(key),
            "confirm": key in (admin_runs.FORCE, admin_runs.CLEANUP),
        }
        for key, op in admin_runs.OPERATIONS.items()
    }
    return render(
        request,
        template,
        {
            "group": group,
            "weights": latest.get(model_weight_runs.KIND),
            "assignment": rows.pop(admin_runs.ASSIGN),
            "cleanup": rows.pop(admin_runs.CLEANUP),
            "maintenance": rows.values(),
        },
    )


@staff_member_required
@require_POST
@installation_admin_required
def download_model_weights(request):
    """Start the shared model download and open its task details."""
    run = model_weight_runs.start(request.user.caiduser)
    return redirect("caidapp:task_detail", run_uuid=run.uuid)


@staff_member_required
@require_POST
def do_admin_stuff(request, process_name):
    """Preserve staff note reviews while restricting maintenance to installation admins."""
    if process_name == "review_note_mentions":
        from .views_note_mentions import start_review

        return start_review(request)
    if not model_weight_runs.can_manage(request.user):
        return HttpResponseForbidden()
    if process_name not in admin_runs.OPERATIONS:
        raise Http404
    member = request.user.caiduser
    if process_name == admin_runs.ASSIGN and (
        not member.workgroup_id or request.POST.get("workgroup") != str(member.workgroup_id)
    ):
        messages.warning(request, "Check the active workgroup and try again.")
        return redirect("caidapp:administration")
    review = {}
    if process_name in (admin_runs.CLEANUP, admin_runs.FORCE):
        try:
            review = signing.loads(
                request.POST.get("confirmation", ""),
                salt=_salt(request, process_name),
                max_age=900,
            )
        except signing.BadSignature:
            review = {}
        if not review.get("count") or review != _review(process_name):
            messages.warning(
                request,
                "The selection changed or the confirmation expired. Review the records again.",
            )
            return redirect("caidapp:administration")
    run = admin_runs.start(member, process_name, review)
    if run.kind != process_name:
        messages.warning(request, "Another thumbnail job is active. Wait for it to finish before starting this one.")
    return redirect("caidapp:task_detail", run_uuid=run.uuid)
