"""Identity suggestions and staff review of existing media file notes."""

from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required
from django.db.models import Q
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from .models import IndividualIdentity, MediaFile, TaskRun
from .services import note_mention_review, note_mentions
from .text_format import count_label


@login_required
@require_GET
def suggestions(request):
    """Return selectable codes from the workgroup that owns the note."""
    user = request.user.caiduser
    workgroup_id = user.workgroup_id
    mediafile_id = request.GET.get("mediafile")
    if mediafile_id is not None:
        if not mediafile_id.isascii() or not mediafile_id.isdecimal() or len(mediafile_id) > 18:
            return JsonResponse({"suggestions": []}, status=400)
        mediafile = get_object_or_404(MediaFile.objects.for_user(user).select_related("parent__owner"), pk=mediafile_id)
        workgroup_id = mediafile.parent.owner.workgroup_id

    query = request.GET.get("q", "").strip()
    if not workgroup_id or not 1 <= len(query) <= 100:
        return JsonResponse({"suggestions": []})
    identities = IndividualIdentity.objects.filter(owner_workgroup_id=workgroup_id)
    candidates = list(
        identities.filter(
            Q(name__istartswith=query)
            | Q(name__icontains=f" {query}")
            | Q(code__istartswith=query)
            | Q(juv_code__istartswith=query)
        ).order_by("name", "id")[:20]
    )
    codes = {code for item in candidates for code in (item.code, item.juv_code) if code}
    if not codes:
        return JsonResponse({"suggestions": []})
    matches = Q()
    for code in codes:
        matches |= Q(code__iexact=code) | Q(juv_code__iexact=code)
    by_code = {}
    keys = {code.casefold() for code in codes}
    for pk, code, juvenile in identities.filter(matches).values_list("pk", "code", "juv_code"):
        for value in (code, juvenile):
            if value and value.casefold() in keys:
                by_code.setdefault(value.casefold(), set()).add(pk)

    results = []
    for item in candidates:
        for code in (item.code, item.juv_code):
            if code and not any(char in code for char in "{}@\r\n") and by_code.get(code.casefold()) == {item.pk}:
                results.append(
                    {
                        "token": note_mentions.code_token(code),
                        "label": " · ".join(filter(None, (item.name, item.code, item.juv_code))),
                        "url": f"{reverse('caidapp:library')}?identity={item.pk}",
                        "aliases": [
                            note_mentions.code_token(value)
                            for value in (item.code, item.juv_code)
                            if value
                            and by_code.get(value.casefold()) == {item.pk}
                            and not any(char in value for char in "{}@\r\n")
                        ],
                    }
                )
                break
    return JsonResponse({"suggestions": results[:10]})


@staff_member_required
@require_POST
def start_review(request):
    """Queue a review of notes editable in the active workgroup."""
    from .tasks import scan_note_mentions

    user = request.user.caiduser
    if not user.workgroup_id:
        messages.warning(request, "Select a workgroup first.")
        return redirect("caidapp:task_list")
    run = TaskRun.objects.create(kind=note_mention_review.KIND, requested_by=user, workgroup_id=user.workgroup_id)
    try:
        scan_note_mentions.delay(run.pk)
    except Exception:
        note_mention_review.fail(run.pk, "Could not queue the note mention review.")
    return redirect("caidapp:task_detail", run_uuid=run.uuid)


@staff_member_required
@require_POST
def apply_review(request, run_uuid):
    """Apply exact-code proposals or the selected suggestions from one note."""
    user = request.user.caiduser
    run = get_object_or_404(
        TaskRun,
        uuid=run_uuid,
        kind=note_mention_review.KIND,
        requested_by=user,
        workgroup_id=user.workgroup_id,
        status="succeeded",
    )
    items = run.note_review_items.filter(reviewed=False).order_by("pk")
    if request.POST.get("apply_exact") == "1":
        item_ids = items.filter(pending_codes=True).values_list("pk", flat=True)
        choices = None
    else:
        item_id = request.POST.get("item", "")
        if not item_id.isascii() or not item_id.isdecimal() or len(item_id) > 18:
            raise Http404
        item = get_object_or_404(items, pk=item_id)
        choices = request.POST
        item_ids = [item.pk]
    catalog = note_mentions.Catalog(run.workgroup_id)
    updated = skipped = 0
    for item_id in item_ids:
        if note_mention_review.apply_item(run, item_id, catalog, user, choices):
            updated += 1
        else:
            skipped += 1
    if updated:
        messages.success(request, f"Reviewed {count_label(updated, 'media file note')}.")
    if skipped:
        messages.warning(request, (
            f"Skipped {count_label(skipped, 'note')}. The note, "
            f"permissions or identity codes may have changed."
        ))
    return redirect("caidapp:task_detail", run_uuid=run.uuid)
