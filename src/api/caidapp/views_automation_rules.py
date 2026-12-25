from django import forms
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods, require_safe

from .models import AutomationRule, MediaFile, Taxon
from .services.automation_rules import email_image_taxa, evaluate_email_rule


class AutomationRuleForm(forms.ModelForm):
    predicted_taxon = forms.ModelChoiceField(
        queryset=Taxon.objects.order_by("name", "pk"), required=False, label="Taxon"
    )
    minimum_confidence_percent = forms.IntegerField(
        required=False,
        min_value=0,
        max_value=100,
        label="Minimum confidence (%)",
        help_text="Checks the score of the observation's assigned taxon. A missing score fails the minimum.",
    )
    note_contains = forms.CharField(
        required=False, max_length=200, label="Note contains", help_text="Matches text regardless of letter case."
    )

    class Meta:
        model = AutomationRule
        fields = ["name", "enabled", "predicted_taxon", "minimum_confidence_percent", "note_contains"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        conditions = self.instance.conditions
        self.initial["predicted_taxon"] = conditions.get("taxon_id")
        self.initial["minimum_confidence_percent"] = conditions.get("minimum_confidence_percent")
        self.initial["note_contains"] = conditions.get("note_contains", "")

    def clean(self):
        """Require a condition and associate a confidence threshold with a taxon."""
        data = super().clean()
        if self.errors:
            return data
        if not (data["predicted_taxon"] or data["note_contains"]):
            raise forms.ValidationError("Choose a taxon or enter text to match in the note.")
        if data["minimum_confidence_percent"] is not None and not data["predicted_taxon"]:
            self.add_error("minimum_confidence_percent", "Choose a taxon to set a confidence threshold.")
        return data

    def save(self, commit=True):
        """Store the validated conditions as structured values."""
        taxon = self.cleaned_data["predicted_taxon"]
        self.instance.conditions = {
            "taxon_id": taxon.pk if taxon else None,
            "minimum_confidence_percent": self.cleaned_data["minimum_confidence_percent"],
            "note_contains": self.cleaned_data["note_contains"],
        }
        return super().save(commit=commit)


def _own_rules(request):
    member = request.user.caiduser
    if not member.workgroup_id or not member.workgroup_admin:
        raise PermissionDenied
    return AutomationRule.objects.filter(
        owner=member, workgroup_id=member.workgroup_id, trigger=AutomationRule.Trigger.EMAIL_IMAGE_CLASSIFIED
    )


@login_required
@require_safe
def automation_rule_list(request):
    """List the current workgroup administrator's rules."""
    rules = list(_own_rules(request).order_by("name", "pk"))
    taxon_ids = {rule.conditions.get("taxon_id") for rule in rules} - {None}
    taxa = Taxon.objects.in_bulk(taxon_ids)
    for rule in rules:
        rule.condition_taxon = taxa.get(rule.conditions.get("taxon_id"))
    return render(
        request,
        "caidapp/automation_rules.html",
        {
            "rules": rules,
            "headline": "Automation rules",
            "enabled_count": sum(rule.enabled for rule in rules),
        },
    )


@login_required
@require_http_methods(["GET", "POST"])
def automation_rule_edit(request, rule_id=None):
    """Create or edit a rule owned by the current workgroup administrator."""
    rules = _own_rules(request)
    member = request.user.caiduser
    rule = (
        get_object_or_404(rules, pk=rule_id)
        if rule_id is not None
        else AutomationRule(workgroup_id=member.workgroup_id, owner=member)
    )
    form = AutomationRuleForm(request.POST if request.method == "POST" else None, instance=rule)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Automation rule saved.")
        return redirect("caidapp:automation_rules")

    return render(
        request,
        "caidapp/automation_rule_edit.html",
        {
            "form": form,
            "headline": "Edit automation rule" if rule_id is not None else "New automation rule",
            "rule": rule,
        },
    )


@login_required
@require_safe
def automation_rule_test(request, rule_id):
    """Preview a saved rule on recent email photos without sending notifications."""
    rule = get_object_or_404(_own_rules(request), pk=rule_id)
    photos = MediaFile.objects.filter(
        parent__email_import_workgroup_id=rule.workgroup_id,
        parent__owner__workgroup_id=rule.workgroup_id,
        media_type="image",
        addition_key__startswith="gmail:",
    ).order_by("-pk")[:10]
    previews = []
    for photo in photos:
        taxa = email_image_taxa(photo)
        if not (photo.metadata_json or {}).get("taxon_inference_complete"):
            matches, reason = False, "Classification is pending."
        elif not rule.enabled:
            matches, reason = False, "The rule is disabled."
        else:
            matches, reason = evaluate_email_rule(rule.conditions, photo.note, taxa)
        summary = ", ".join(f"{name} ({score:.1%})" if score is not None else name for _, name, score in taxa if name)
        previews.append(
            {
                "photo": photo,
                "matches": matches,
                "reason": reason,
                "taxa": summary,
            }
        )
    return render(request, "caidapp/automation_rule_test.html", {"rule": rule, "previews": previews})
