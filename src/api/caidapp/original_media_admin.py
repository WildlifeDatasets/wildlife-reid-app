"""Staff interface for auditing and restoring stored original media files."""

from django import forms
from django.contrib import admin, messages
from django.core.exceptions import PermissionDenied, ValidationError
from django.shortcuts import redirect
from django.template.response import TemplateResponse
from django.views.decorators.http import require_http_methods


class OriginalMediaJobForm(forms.Form):
    scope = forms.ChoiceField(
        choices=[("upload", "One upload"), ("all", "All uploads (completed only for restoration and deletion)")],
        widget=forms.RadioSelect,
        initial="upload",
    )
    upload_id = forms.IntegerField(required=False, min_value=1, label="Upload ID")
    confirm_restore = forms.BooleanField(
        required=False, label="I confirm restoration of original media files in the chosen scope."
    )
    confirm_delete = forms.BooleanField(
        required=False,
        label="I confirm permanent ZIP removal after the original media and retained auxiliary files are verified.",
    )
    action = forms.ChoiceField(
        choices=[
            ("audit", "Audit"),
            ("restore", "Restore"),
            ("layout", "Migrate stored paths"),
            ("delete", "Delete source ZIPs"),
        ]
    )

    def clean(self):
        """Require an explicit scope and confirmation before starting a restore."""
        cleaned = super().clean()
        if cleaned.get("scope") == "upload" and not cleaned.get("upload_id"):
            self.add_error("upload_id", "Enter the ID of the upload.")
        if cleaned.get("scope") == "all" and cleaned.get("upload_id") is not None:
            self.add_error("upload_id", "Clear the upload ID to select all uploads.")
        if cleaned.get("action") == "restore" and not cleaned.get("confirm_restore"):
            self.add_error("confirm_restore", "Confirm restoration before starting this operation.")
        if cleaned.get("action") == "delete" and not cleaned.get("confirm_delete"):
            self.add_error("confirm_delete", "Confirm permanent removal before starting this operation.")
        return cleaned


class LegacyMemberReviewForm(forms.Form):
    upload_id = forms.IntegerField(min_value=1)
    member = forms.CharField(label="Exact ZIP member path")
    disposition = forms.ChoiceField(
        choices=[("retain", "Preserve original"), ("deleted", "Previously intentionally deleted")]
    )
    confirm = forms.BooleanField(label="I have checked the source entry and confirm this decision.")


@require_http_methods(["GET", "POST"])
def dashboard(request):
    """Show recent audit and restore runs and accept staff-authorized job submissions."""
    if not request.user.is_staff or request.user.pk != request.authenticated_user.pk:
        raise PermissionDenied

    from .services.original_media_jobs import latest_original_media_jobs, start_original_media_job

    review_post = request.method == "POST" and "review_legacy" in request.POST
    form = OriginalMediaJobForm(request.POST if request.method == "POST" and not review_post else None)
    review = LegacyMemberReviewForm(request.POST if review_post else None, prefix="review")
    if review_post and review.is_valid():
        from zipfile import BadZipFile

        from .services.original_media_auxiliary import review_legacy_member

        try:
            review_legacy_member(
                review.cleaned_data["upload_id"], review.cleaned_data["member"], review.cleaned_data["disposition"]
            )
        except (ValidationError, OSError, BadZipFile) as exc:
            review.add_error(None, exc)
        else:
            messages.success(request, "Source entry reviewed. Run the audit again to update the report.")
            return redirect("original_media_admin")
    if request.method == "POST" and form.is_valid():
        action = form.cleaned_data["action"]
        try:
            start_original_media_job(request.user.caiduser, action, upload_id=form.cleaned_data["upload_id"])
        except ValidationError as exc:
            form.add_error(None, exc)
        else:
            messages.success(request, f"Original media {action} queued.")
            return redirect("original_media_admin")

    jobs = latest_original_media_jobs().order_by("-created_at", "-pk")
    latest_audit = jobs.filter(model_snapshot__action="audit").first()
    latest_restore = jobs.filter(model_snapshot__action="restore").first()
    latest_delete = jobs.filter(model_snapshot__action="delete").first()
    latest_layout = jobs.filter(model_snapshot__action="layout").first()
    return TemplateResponse(
        request,
        "admin/original_media.html",
        {
            **admin.site.each_context(request),
            "title": "Original media audit and restoration",
            "form": form,
            "review": review,
            "latest_audit": latest_audit,
            "latest_restore": latest_restore,
            "latest_delete": latest_delete,
            "latest_layout": latest_layout,
        },
    )
