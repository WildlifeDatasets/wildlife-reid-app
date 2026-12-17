import logging
from datetime import date, timedelta

from caidapp.email_subject import MAX_SUBJECT_LENGTH, compile_subject_template, parse_subject
from caidapp.models import EmailImport, WorkGroup
from caidapp.services.email_import import BATCH_SIZE, OLDER_EMAIL_DAYS, password_cipher
from caidapp.tasks import import_older_emails
from celery import states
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
from kombu.exceptions import OperationalError

logger = logging.getLogger("app.email_import")


class OlderEmailImportForm(forms.Form):
    received_from = forms.DateField(
        required=False, label="Received from", widget=forms.DateInput(format="%Y-%m-%d", attrs={"type": "date"})
    )
    received_through = forms.DateField(
        required=False, label="Received through", widget=forms.DateInput(format="%Y-%m-%d", attrs={"type": "date"})
    )
    target_uid = forms.IntegerField(required=False, min_value=1, max_value=2**32 - 1, label="Message UID")

    def clean(self):
        """Check the order of the inclusive dates when importing by date."""
        data = super().clean()
        start, end = data.get("received_from"), data.get("received_through")
        if not data.get("target_uid") and start and end and start > end:
            self.add_error("received_through", "The end date must be on or after the start date.")
        return data


def _older_import_status(task_id):
    if not task_id:
        return None
    try:
        task = import_older_emails.AsyncResult(task_id)
        if task.successful():
            return task.result
        if task.state in states.READY_STATES:
            return {"status": "failed", "error": "The task ended before reporting results. See the worker log."}
        return {"status": "pending"}
    except Exception:
        logger.exception("Could not read the older email import result.")
        return {"status": "unknown"}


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
            instance.last_rejection_at = None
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

    older_session_key = f"older_email_import:{user.workgroup_id}"
    today = timezone.localdate()
    older_form = OlderEmailImportForm(
        initial={"received_from": today - timedelta(days=OLDER_EMAIL_DAYS - 1), "received_through": today}
    )
    if request.method == "POST" and request.POST.get("action") == "import_older":
        config = EmailImport.objects.filter(workgroup_id=user.workgroup_id).first()
        form = EmailImportForm(instance=config)
        older_form = OlderEmailImportForm(request.POST)
        if not config or not config.encrypted_password:
            older_form.add_error(None, "Save the mailbox address and app password first.")
        elif older_form.is_valid():
            day_from = older_form.cleaned_data["received_from"]
            day_through = older_form.cleaned_data["received_through"]
            uid = older_form.cleaned_data["target_uid"]
            first_day = day_from or day_through
            day_after = day_through + timedelta(days=1) if day_through and day_through < date.max else None
            try:
                task = import_older_emails.delay(
                    config.pk,
                    uid,
                    first_day.isoformat() if first_day and uid is None else None,
                    day_after.isoformat() if day_after and uid is None else None,
                )
            except OperationalError:
                logger.exception("Could not queue an older email import for workgroup %s.", user.workgroup_id)
                older_form.add_error(None, "Could not queue the import. Try again shortly.")
            else:
                request.session[older_session_key] = task.id
                return redirect("caidapp:email_import_settings")
    elif request.method == "POST":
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
        checked_at = (
            f"{timezone.localtime(config.last_rejection_at):%Y-%m-%d %H:%M:%S %Z}"
            if config.last_rejection_at
            else "check time unavailable"
        )
        details.append(f"Last skipped message ({checked_at}): {config.last_rejection}")
    return render(
        request,
        "caidapp/email_import_settings.html",
        {
            "form": form,
            "headline": "Email photo import",
            "nav_dict": {"Workgroup Settings": reverse("caidapp:workgroup-update", args=[user.workgroup_id])},
            "details": details,
            "older_form": older_form,
            "older_result": _older_import_status(request.session.get(older_session_key)),
            "older_enabled": bool(config and config.encrypted_password),
            "older_days": OLDER_EMAIL_DAYS,
            "older_batch_size": BATCH_SIZE,
        },
    )
