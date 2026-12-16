from caidapp.models import EmailImport, WorkGroup
from caidapp.services.email_import import password_cipher
from django import forms
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.html import format_html_join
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
        fields = ["enabled", "mailbox", "allowed_sender", "app_password"]
        labels = {"mailbox": "Receiving Gmail address", "allowed_sender": "Allowed sender address"}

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
        "caidapp/update_form.html",
        {
            "form": form,
            "headline": "Email photo import",
            "button": "Save",
            "nav_dict": {"Workgroup Settings": reverse("caidapp:workgroup-update", args=[user.workgroup_id])},
            "text_note": format_html_join("", "<p>{}</p>", ((detail,) for detail in details)),
        },
    )
