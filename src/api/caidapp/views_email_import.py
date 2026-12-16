from caidapp.email_subject import MAX_SUBJECT_LENGTH, compile_subject_template, parse_subject
from caidapp.models import EmailImport, WorkGroup
from caidapp.services.email_import import password_cipher
from django import forms
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods


class EmailImportForm(forms.ModelForm):
    app_password = forms.CharField(
        required=False,
        max_length=128,
        widget=forms.PasswordInput,
        help_text="Use a Gmail app password for the receiving mailbox. Leave blank to keep the saved password.",
    )

    class Meta:
        model = EmailImport
        fields = ["enabled", "mailbox", "allowed_sender", "app_password", "subject_template"]
        labels = {"mailbox": "Receiving Gmail address", "allowed_sender": "Allowed sender address"}

    def clean_subject_template(self):
        """Validate the template before saving mailbox settings."""
        template = self.cleaned_data["subject_template"]
        compile_subject_template(template)
        return template

    def clean(self):
        """Validate changes and encrypt the password before saving."""
        data = super().clean()
        mailbox = data.get("mailbox")
        password = data.get("app_password", "")
        mailbox_changed = mailbox and self.instance.mailbox.casefold() != mailbox.casefold()
        if password:
            data["encrypted_password"] = password_cipher().encrypt("".join(password.split()).encode()).decode("ascii")
        elif mailbox_changed or (data.get("enabled") and not self.instance.encrypted_password):
            self.add_error("app_password", "Enter an app password for this Gmail address.")
        if self.instance.polling_until and self.instance.polling_until > timezone.now():
            raise forms.ValidationError(
                "The mailbox is being checked. Save your changes again when the check finishes."
            )
        return data

    def save(self, commit=True):
        """Save the credentials and restart discovery if the source changed."""
        instance = super().save(commit=False)
        if "encrypted_password" in self.cleaned_data:
            instance.encrypted_password = self.cleaned_data["encrypted_password"]
        if any(field in self.changed_data for field in ("mailbox", "allowed_sender")):
            instance.last_uid = instance.uid_validity = 0
            instance.last_checked_at = None
            instance.last_rejection = ""
        instance.last_error = ""
        if commit:
            instance.save()
        return instance


@login_required
@require_http_methods(["GET", "POST"])
@sensitive_post_parameters("app_password")
def email_import_settings(request):
    """Manage the current workgroup's receiving mailbox."""
    user = request.user.caiduser
    if not user.workgroup_id or not user.workgroup_admin:
        raise PermissionDenied

    if request.method == "POST" and request.POST.get("action") == "preview_subject":
        template = request.POST.get("subject_template", "").strip()
        example = request.POST.get("example_subject", "")
        try:
            if len(template) > EmailImport._meta.get_field("subject_template").max_length:
                raise ValidationError("The subject template is too long.")
            if not example.strip() or len(example) > MAX_SUBJECT_LENGTH:
                raise ValidationError("Enter a sample subject of up to 1000 characters.")
            subject = parse_subject(example, template)
        except ValidationError as exc:
            return JsonResponse({"error": exc.messages[0]}, status=400)
        return JsonResponse(
            {
                "captured_at": subject.captured_at.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "locality": subject.locality,
                "taxon": subject.taxon,
                "identity": subject.identity,
            }
        )

    if request.method == "POST":
        with transaction.atomic():
            WorkGroup.objects.select_for_update().get(pk=user.workgroup_id)
            config = EmailImport.objects.select_for_update().filter(workgroup_id=user.workgroup_id).first()
            form = EmailImportForm(request.POST, instance=config or EmailImport(workgroup_id=user.workgroup_id))
            if form.is_valid():
                form.save()
                messages.success(request, "Email import settings saved.")
                return redirect("caidapp:email_import_settings")
    else:
        config = EmailImport.objects.filter(workgroup_id=user.workgroup_id).first()
        form = EmailImportForm(instance=config)

    details = ["Gmail IMAP · imap.gmail.com:993 · TLS"]
    if config and config.last_checked_at:
        details.append(f"Last successful check: {timezone.localtime(config.last_checked_at):%Y-%m-%d %H:%M:%S %Z}")
    if config and config.last_error:
        details.append(config.last_error)
    if config and config.last_rejection:
        details.append(f"Last skipped message: {config.last_rejection}")
    return render(
        request,
        "caidapp/email_import_settings.html",
        {
            "form": form,
            "headline": "Email photo import",
            "nav_dict": {"Workgroup Settings": reverse("caidapp:workgroup-update", args=[user.workgroup_id])},
            "details": details,
        },
    )
