import logging

from django import forms
from django.contrib.auth import get_user_model
from django.db.models import Q
from django.utils import timezone

from . import models, upload_services
from .models import (
    Album,
    AnimalObservation,
    CaIDUser,
    IndividualIdentity,
    Locality,
    MediaFile,
    UploadedArchive,
    WorkGroup,
)
from .user_labels import format_user_label

logger = logging.getLogger(__name__)
User = get_user_model()
SPREADSHEET_CLEAR_TOKEN = "__CLEAR__"


def format_identity_choice_label(identity: IndividualIdentity) -> str:
    """Return a searchable identity label with code when available."""
    if identity.code:
        return f"{identity.name} ({identity.code})"
    return str(identity.name)


class WorkGroupInvitationForm(forms.ModelForm):
    user_identifier = forms.CharField(
        label="Username or email",
        help_text="Enter the exact username or email address of the user.",
    )

    class Meta:
        model = models.WorkGroupInvitation
        fields = []

    def __init__(self, *args, target_workgroup=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_workgroup = target_workgroup

    def clean_user_identifier(self):
        """Resolve one invited user and reject existing members or duplicate invitations."""
        identifier = self.cleaned_data["user_identifier"].strip()
        matches = models.CaIDUser.objects.filter(
            Q(user__username__iexact=identifier) | Q(user__email__iexact=identifier)
        ).distinct()
        if matches.count() != 1:
            raise forms.ValidationError("No unique user was found for that username or email.")

        invited_user = matches.get()
        if invited_user.workgroup_id == getattr(self.target_workgroup, "pk", None):
            raise forms.ValidationError("This user is already a member of the workgroup.")
        if models.WorkGroupInvitation.objects.filter(
            invited_user=invited_user,
            target_workgroup=self.target_workgroup,
        ).exists():
            raise forms.ValidationError("An invitation for this user and workgroup already exists.")
        self.instance.invited_user = invited_user
        return identifier


def normalize_regex_input(value: str) -> str:
    """Accept regex pasted as a Python string literal, e.g. r"...", from chat tools."""
    if not value:
        return value
    value = value.strip()
    prefix = value[:1].lower()
    quote_start = 1 if prefix == "r" and len(value) >= 2 and value[1] in ("'", '"') else 0
    if value[quote_start : quote_start + 1] not in ("'", '"'):
        return value
    quote = value[quote_start]
    if value.endswith(quote):
        return value[quote_start + 1 : -1]
    return value


class SmallTextarea(forms.Textarea):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("attrs", {})
        kwargs["attrs"].setdefault("rows", 3)
        super().__init__(*args, **kwargs)


# Nastav globálně jako výchozí Textarea
forms.Textarea = SmallTextarea


class CompareLocalitiesForm(forms.Form):
    locality = forms.ModelChoiceField(queryset=Locality.objects.all(), label="Locality")


class UserIdentificationModelForm(forms.Form):
    identification_model = forms.ModelChoiceField(queryset=models.IdentificationModel.objects.all(), required=True)


class WorkgroupForm(forms.ModelForm):
    class Meta:
        model = WorkGroup
        fields = [
            "name",
            "preserve_exact_locality_coordinates_by_default",
            "default_taxon_for_identification",
            "sequence_time_limit",
            "check_taxon_before_identification",
            "identity_code_regex",
            "identity_merge_distinguishing_regex",
            "identification_model",
            "detection_model_path",
            "detection_model_architecture",
        ]
        labels = {
            "sequence_time_limit": "Sequence time limit (seconds)",
            "check_taxon_before_identification": "Only identify observations with a matching taxon",
            "identity_code_regex": "Identity code pattern",
            "identity_merge_distinguishing_regex": "Merge exclusion pattern",
            "detection_model_path": "Model path or URL",
            "detection_model_architecture": "Architecture",
        }
        help_texts = {
            "default_taxon_for_identification": (
                "Changing this resets the default for all members and existing uploads."
            ),
            "check_taxon_before_identification": "",
            "identity_code_regex": "Regular expression for extracting codes such as B75 from identity names.",
            "identity_merge_distinguishing_regex": (
                "When both names match this regular expression, different extracted values prevent a merge suggestion."
            ),
            "detection_model_path": (
                "Use weights compatible with the architecture. Leave blank to analyze whole media files."
            ),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["identification_model"].empty_label = "Use the first available public model"
        self.fields["default_taxon_for_identification"].empty_label = "Use Animalia"


# class MergeIdentityForm(forms.Form):
#     queryset = IndividualIdentity.objects.filter()
#     models.get_content_owner_filter_params()
#     identity = forms.ModelChoiceField(queryset=IndividualIdentity.objects.all(), required=False)
#
#     def __init__(self, *args, **kwargs):
#         super(MergeIdentityForm, self).__init__(*args, **kwargs)
#         self.fields["identity"].queryset = self.queryset


class TaxonForm(forms.ModelForm):
    class Meta:
        model = models.Taxon
        fields = ("name", "rank", "parent")


# class CaIDForm(forms.ModelForm):
#     class Meta:
#         model = models.CaIDUser
#         fields = ("default_taxon_for_identification", "timezone", "ml_consent_given", )

# widgets = {
#     'locality': forms.TextInput(attrs={'class': 'autocomplete'}),
# }


class WellcomeForm(forms.ModelForm):
    class Meta:
        model = CaIDUser
        fields = ("show_taxon_classification", "show_wellcome_message_on_next_login")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.instance.workgroup_admin:
            self.fields.pop("show_taxon_classification")


class CaIDUserSettingsForm(forms.ModelForm):
    class Meta:
        model = CaIDUser
        fields = (
            "show_taxon_classification",
            "show_reid",
            "show_base_between_regular_uploads",
            "default_taxon_for_identification",
            "timezone",
            "ml_consent_given",
            "show_wellcome_message_on_next_login",
        )

        labels = {
            "show_taxon_classification": "Show taxon classification",
            "show_reid": "Show individual identification",
            "show_base_between_regular_uploads": "Include reference uploads in Identification uploads",
            "default_taxon_for_identification": "Default taxon for identification",
            "timezone": "Time zone",
            "ml_consent_given": "I agree to the use of my uploaded images and videos for training AI models.",
            "show_wellcome_message_on_next_login": "Show the welcome screen next time I sign in",
        }
        help_texts = {
            "timezone": "Use a time zone name such as Europe/Prague or UTC.",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.instance.workgroup_admin:
            self.fields.pop("show_taxon_classification")
            self.fields.pop("show_reid")


class WorkgroupMemberWorkflowForm(forms.ModelForm):
    class Meta:
        model = CaIDUser
        fields = (
            "show_taxon_classification",
            "show_reid",
            "can_edit_taxon_data",
            "can_edit_identity_data",
            "can_edit_other_records",
            "is_observer",
        )
        labels = {
            "show_taxon_classification": "Taxon classification",
            "show_reid": "Individual identification",
            "can_edit_taxon_data": "Edit taxon annotations",
            "can_edit_identity_data": "Edit identities and identity assignments",
            "can_edit_other_records": "Edit other records",
            "is_observer": "Read-only observer",
        }
        help_texts = {
            "is_observer": "Saving as read-only clears all editing permissions.",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance.workgroup_admin:
            for name in ("can_edit_taxon_data", "can_edit_identity_data", "can_edit_other_records"):
                self.fields[name].disabled = True

    def clean(self):
        """Disable edit flags for observers and reject making a workgroup admin read-only."""
        cleaned_data = super().clean()
        if cleaned_data.get("is_observer"):
            if self.instance.workgroup_admin:
                raise forms.ValidationError("A workgroup admin cannot be a read-only observer.")
            cleaned_data["can_edit_taxon_data"] = False
            cleaned_data["can_edit_identity_data"] = False
            cleaned_data["can_edit_other_records"] = False
        return cleaned_data


class AlbumForm(forms.ModelForm):
    class Meta:
        model = Album
        fields = ("name", "description")


class LocalityForm(forms.ModelForm):
    preserve_exact_coordinates = forms.TypedChoiceField(
        label="Coordinate precision",
        choices=[(False, "Round to three decimal places"), (True, "Keep exact coordinates")],
        coerce=lambda value: value == "True",
        required=False,
        empty_value=None,
        help_text="Rounding reduces the precision of the saved camera location.",
    )

    class Meta:
        model = models.Locality
        fields = ("name", "visible_name", "location", "preserve_exact_coordinates", "note")

    def clean_preserve_exact_coordinates(self):
        """Keep the saved setting when a submission omits the precision field."""
        preserve_exact = self.cleaned_data["preserve_exact_coordinates"]
        if preserve_exact is None:
            return self.instance.preserve_exact_coordinates
        return preserve_exact

    def clean_location(self):
        """Validate decimal coordinates before any part of the locality is saved."""
        location = self.cleaned_data["location"]
        if not location:
            return location
        try:
            latitude, longitude = map(float, location.split(","))
        except ValueError:
            raise forms.ValidationError("Enter latitude and longitude in decimal degrees, separated by a comma.")
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise forms.ValidationError("Latitude must be within ±90° and longitude within ±180°.")
        return location


class IndividualIdentityForm(forms.ModelForm):
    def __init__(self, *args, workgroup=None, excluded_parent_ids=(), **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance._state.adding and workgroup is not None:
            self.instance.owner_workgroup = workgroup
        parent_ids_to_exclude = {*excluded_parent_ids, self.instance.pk} - {None}
        choices = IndividualIdentity.objects.none()
        if self.instance.owner_workgroup_id is not None:
            choices = (
                IndividualIdentity.objects.filter(owner_workgroup_id=self.instance.owner_workgroup_id)
                .exclude(pk__in=parent_ids_to_exclude)
                .only("name", "code")
                .order_by("name", "code", "pk")
            )
        for field_name in IndividualIdentity.PARENT_FIELDS:
            field = self.fields[field_name]
            field.queryset = choices
            field.label_from_instance = format_identity_choice_label
            # Older clients may omit the new fields. A submitted empty choice clears the parent.
            if self.is_bound and self.add_prefix(field_name) not in self.data:
                field.disabled = True

    class Media:
        css = {"all": ("admin/css/vendor/select2/select2.min.css",)}
        js = ("admin/js/vendor/select2/select2.full.js", "caidapp/js/identity_parents.js")

    class Meta:
        model = IndividualIdentity
        fields = (
            "name",
            "code",
            "juv_code",
            "sex",
            "coat_type",
            "note",
            "birth_date",
            "death_date",
            "mother",
            "father",
        )

        widgets = {
            "birth_date": forms.DateInput(format="%Y-%m-%d", attrs={"type": "date"}),
            "death_date": forms.DateInput(format="%Y-%m-%d", attrs={"type": "date"}),
            "mother": forms.Select(attrs={"class": "js-identity-parent"}),
            "father": forms.Select(attrs={"class": "js-identity-parent"}),
        }
        labels = {"juv_code": "Juvenile code"}

    # birth_date = forms.DateField(
    #     widget=forms.TextInput(attrs={'type': 'date'}),
    #     required=False,
    # )
    # death_date = forms.DateField(
    #     widget=forms.TextInput(attrs={'placeholder': 'YYYY-MM-DD'}),
    #     required=False,
    # )


class ReviewedIdentityMergeForm(IndividualIdentityForm):
    """Require a deliberate choice for each conflicting structured code."""

    def __init__(self, *args, source, target, **kwargs):
        from .identity_changes import CODE_FIELDS, code_options

        super().__init__(*args, **kwargs)
        self.conflicts = {}
        for field, values in code_options(source, target).items():
            if len(values) > 1:
                self.conflicts[field] = values
                self.initial[field] = ""
                self.fields[field] = forms.ChoiceField(
                    label=CODE_FIELDS[field],
                    choices=[
                        ("", "Choose a code to keep"),
                        (values[0], f"{values[0]} · {target.name}"),
                        (values[1], f"{values[1]} · {source.name}"),
                    ],
                    error_messages={"required": "Choose which code to keep before merging."},
                )
            elif values:
                self.initial[field] = values[0]
                self.fields[field].disabled = True

    def clean(self):
        """Keep the values not chosen for conflicting fields in the note."""
        data = super().clean()
        note = data.get("note", "")
        for field, values in self.conflicts.items():
            if field in data:
                other = next(value for value in values if value != data[field])
                entry = f"Previous {self.fields[field].label.lower()}: {other}"
                if entry not in note.splitlines():
                    note = f"{note}\n{entry}".strip()
        data["note"] = note
        return data


class MergeIdentitiesForm(forms.Form):
    class Meta:
        model = IndividualIdentity
        fields = (
            "name",
            "code",
            "juv_code",
            "sex",
            "coat_type",
            "note",
            "birth_date",
            "death_date",
        )

        widgets = {
            "birth_date": forms.DateInput(attrs={"type": "date"}),
            "death_date": forms.DateInput(attrs={"type": "date"}),
        }

    # birth_date = forms.DateField(
    #     widget=forms.TextInput(attrs={'placeholder': 'YYYY-MM-DD'}),
    #     required=False,
    # )
    # death_date = forms.DateField(
    #     widget=forms.TextInput(attrs={'placeholder': 'YYYY-MM-DD'}),
    #     required=False,
    # )


class UploadedArchiveSelectTaxonForIdentificationForm(forms.ModelForm):
    taxon_for_identification = forms.ModelChoiceField(
        queryset=models.Taxon.objects.all().order_by("name"), required=True
    )

    class Meta:
        model = UploadedArchive
        fields = ("taxon_for_identification",)


class IndividualIdentitySelectSecondForMergeForm(forms.Form):
    def __init__(self, *args, identities=None, **kwargs):
        super().__init__(*args, **kwargs)
        if identities is not None:
            logger.debug(f"identities: {identities}")
            self.fields["identity"] = forms.ModelChoiceField(
                queryset=identities,
                required=True,
                widget=forms.Select(attrs={"class": "js-searchable-select js-identity-parent"}),
            )
            self.fields["identity"].label_from_instance = format_identity_choice_label


class UploadedArchiveUpdateBySpreadsheetForm(forms.Form):
    def __init__(self, *args, upload_to=None, **kwargs):
        super(UploadedArchiveUpdateBySpreadsheetForm, self).__init__(*args, **kwargs)

        # take only CSV or XLSX
        self.fields["spreadsheet_file"] = forms.FileField(
            label="Spreadsheet File",
            required=True,
            help_text="Select a CSV or XLSX file with the following columns: "
            "mediafile, locality_at_upload, locality_check_at, taxon_for_identification",
            widget=forms.FileInput(attrs={"accept": ".csv,.xlsx"}),
            # "Spreadsheet File"
            # upload_to=upload_to
        )


class UploadedArchiveUpdateForm(forms.ModelForm):

    from .models import UploadedArchive

    locality_at_upload = forms.CharField(label="Locality at upload", max_length=255, required=False)

    class Meta:
        model = UploadedArchive
        fields = ("name", "locality_at_upload", "locality_check_at")
        labels = {"name": "Upload name", "locality_check_at": "Check date and time"}
        widgets = {
            "locality_check_at": forms.DateTimeInput(
                format="%Y-%m-%dT%H:%M:%S", attrs={"type": "datetime-local", "step": "1"}
            ),
        }


class MultipleFileInput(forms.ClearableFileInput):
    allow_multiple_selected = True


class MultipleFileField(forms.FileField):
    def __init__(self, *args, **kwargs):
        # Automatically use our custom widget
        kwargs.setdefault("widget", MultipleFileInput())
        super().__init__(*args, **kwargs)

    def clean(self, data, initial=None):
        """User-friendly validation for multiple files."""
        single_clean = super().clean

        # validate every file if multiple files are uploaded
        if isinstance(data, (list, tuple)):
            return [single_clean(d, initial) for d in data]

        return single_clean(data, initial)


class UploadedArchiveForm(forms.ModelForm):

    # archivefile = forms.FileField(
    #     widget=forms.FileInput(
    #         # attrs={'multiple': True}
    #     ),
    #     required=True,
    #     label="Upload files",
    #     help_text=(
    #         "Select one or more files. If multiple files are uploaded, "
    #         "they will automatically be zipped before processing."
    #     ),
    # )
    archivefile = MultipleFileField(
        required=True,
        label="Upload files",
        help_text="Select individual media files or one ZIP archive. You can add one CSV or XLSX.",
    )

    locality_at_upload = forms.CharField(
        label="Locality",
        widget=forms.TextInput(attrs={"class": "autocomplete"}),
        required=False,
    )

    ml_consent = forms.BooleanField(
        widget=forms.CheckboxInput(),
        label="I agree to the use of my uploaded images and videos for training AI models.",
        required=True,
    )

    locality_check_at = forms.DateField(
        widget=forms.DateInput(
            attrs={"class": "datepicker", "placeholder": "yyyy-mm-dd"},
            format="%Y-%m-%d",
        ),
        input_formats=["%Y-%m-%d"],
    )

    class Meta:
        model = UploadedArchive
        fields = ("locality_at_upload", "locality_check_at")
        exclude = ("archivefile",)  # ← 🔥 přidat sem
        labels = {
            "locality_at_upload": "Locality at Upload",
            "locality_check_at": "Locality Check Date",
        }

    def __init__(self, *args, **kwargs):
        user = kwargs.pop("user", None)
        super().__init__(*args, **kwargs)
        self.fields["ml_consent"].initial = user.caiduser.ml_consent_given if user else False


# class UploadedArchiveForm(forms.ModelForm):
#
#     # 🔥 vlastní pole mimo Meta — to je klíčové
#     archivefile = forms.FileField(
#         widget=forms.FileInput(attrs={'multiple': True}),
#         required=True,
#         label="Upload files",
#         help_text=(
#             "Select one or more files. If multiple files are uploaded, "
#             "they will automatically be zipped before processing."
#         ),
#     )
#
#     locality_at_upload = forms.CharField(
#         widget=forms.TextInput(attrs={"class": "autocomplete"}),
#         required=False,
#     )
#
#     ml_consent = forms.BooleanField(
#         widget=forms.CheckboxInput(),
#         label="I agree to the use of my uploaded images and videos for training AI models.",
#         required=True,
#     )
#
#     locality_check_at = forms.DateField(
#         widget=forms.DateInput(
#             attrs={"class": "datepicker", "placeholder": "yyyy-mm-dd"},
#             format="%Y-%m-%d",
#         ),
#         input_formats=["%Y-%m-%d"],
#     )
#
#     class Meta:
#         model = UploadedArchive
#
#         # 🔥 ARCHIVEFILE NESMÍ BÝT V fields
#         fields = ("locality_at_upload", "locality_check_at")
#
#         # 🔥 taktéž nesmíš mít help_texts nebo labels pro archivefile
#         labels = {
#             "locality_at_upload": "Locality at Upload",
#             "locality_check_at": "Locality Check Date",
#         }
#
#     def __init__(self, *args, **kwargs):
#         user = kwargs.pop("user", None)
#         super().__init__(*args, **kwargs)
#         self.fields["ml_consent"].initial = user.caiduser.ml_consent_given if user else False


class UploadedArchiveFormWithTaxon(forms.ModelForm):

    # archivefile = forms.FileField(
    #     widget=forms.FileInput(
    #         # attrs={'multiple': True}
    #     ),
    #     required=True,
    #     label="Upload files",
    # )
    archivefile = MultipleFileField(
        required=True,
        label="Upload files",
        help_text="Select individual media files or one ZIP archive. You can add one CSV or XLSX.",
    )

    locality_at_upload = forms.CharField(
        label="Locality", widget=forms.TextInput(attrs={"class": "autocomplete"}), required=False
    )

    taxon_for_identification = forms.ModelChoiceField(
        queryset=models.Taxon.objects.all().order_by("name"),
        required=True,
    )

    ml_consent = forms.BooleanField(
        widget=forms.CheckboxInput(),
        label="I agree to the use of my uploaded images and videos for training AI models.",
        required=True,
    )

    class Meta:
        model = UploadedArchive

        fields = ("locality_at_upload", "taxon_for_identification")
        exclude = ("archivefile",)  # <– pořád nutné!

        # again NO archivefile here

    def __init__(self, *args, **kwargs):
        user = kwargs.pop("user", None)
        super().__init__(*args, **kwargs)
        self.fields["ml_consent"].initial = user.caiduser.ml_consent_given if user else False


# class UploadedArchiveForm(forms.ModelForm):
#
#     locality_at_upload = forms.CharField(widget=forms.TextInput(attrs={"class": "autocomplete"}), required=False)
#     ml_consent = forms.BooleanField(
#         widget=forms.CheckboxInput(),
#         label="I agree to the use of my uploaded images and videos for training AI models.",
#         required=True,
#     )
#     locality_check_at = forms.DateField(
#         widget=forms.DateInput(
#             attrs={"class": "datepicker", "placeholder": "yyyy-mm-dd"},
#             format="%Y-%m-%d",
#         ),
#         input_formats=["%Y-%m-%d"],
#         # widget=forms.TextInput(attrs={'class': 'datepicker'})
#     )
#     archivefile = forms.FileField(
#         widget=forms.FileInput(attrs={'multiple': True}),
#         required=True
#     )
#
#     class Meta:
#         model = UploadedArchive
#         fields = (
#             # "archivefile",
#                   "locality_at_upload", "locality_check_at")
#         help_texts = {
#             "archivefile": "Select a zip file. Date and locality should be detected automatically, "
#             "e.g., '2023-02-21_Horni Lukavice.zip', 'Horni Lukavice 20230221.zip'",
#         }
#         labels = {
#             "archivefile": "Upload Archive File",
#             "locality_at_upload": "Locality at Upload",
#             "locality_check_at": "Locality Check Date",
#         }
#         # widgets = {
#         #     "archivefile": forms.FileInput(attrs={"multiple": True}),
#         # }
#
#     def __init__(self, *args, **kwargs):
#         user = kwargs.pop("user", None)
#         super().__init__(*args, **kwargs)
#         self.fields["ml_consent"].initial = user.caiduser.ml_consent_given if user else False
#         # if user and user.caiduser.ml_consent_given:
#         #     # Don't show the checkbox if already agreed
#         #     self.fields.pop("ml_consent")


# class UploadedArchiveFormWithTaxon(forms.ModelForm):
#
#     locality_at_upload = forms.CharField(widget=forms.TextInput(attrs={"class": "autocomplete"}), required=False)
#     taxon_for_identification = forms.ModelChoiceField(
#         queryset=models.Taxon.objects.all().order_by("name"), required=True
#     )
#
#     ml_consent = forms.BooleanField(
#         label="I agree to the use of my uploaded images and videos for training AI models.",
#         required=True,
#     )
#     archivefile = forms.FileField(
#         widget=forms.FileInput(attrs={'multiple': True}),
#         required=True
#     )
#
#     class Meta:
#         model = UploadedArchive
#         # widgets = {
#         #     "archivefile": forms.FileInput(attrs={"multiple": True}),
#         # }
#         fields = (
#             # "archivefile",
#             "locality_at_upload",
#         )
#
#     def __init__(self, *args, **kwargs):
#         user = kwargs.pop("user", None)
#         super().__init__(*args, **kwargs)
#         self.fields["ml_consent"].initial = user.caiduser.ml_consent_given if user else False
#         # if user and user.caiduser.ml_consent_given:
#         #     # Don't show the checkbox if already agreed
#         #     self.fields.pop("ml_consent")


class NewUploadForm(forms.Form):
    UPLOAD_TARGET_CHOICES = (
        ("taxon_processing", "Classify taxa first"),
        ("identification", "Use for identification / re-identification"),
    )
    TAXON_MODE_CHOICES = (
        ("recognize_taxa", "Recognize taxa"),
        ("single_taxon", "Single known taxon"),
    )

    upload_files = MultipleFileField(
        required=True,
        label="Upload files",
        help_text="Select individual media files or one ZIP archive. You can add one CSV or XLSX.",
    )
    spreadsheet_file = MultipleFileField(
        required=False,
        label="Spreadsheet",
    )
    locality_at_upload = forms.CharField(
        label="Locality",
        widget=forms.TextInput(attrs={"class": "autocomplete"}),
        required=False,
    )
    locality_check_at = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date"}),
        input_formats=["%Y-%m-%d"],
    )
    upload_target = forms.ChoiceField(
        choices=UPLOAD_TARGET_CHOICES,
        required=False,
        widget=forms.RadioSelect,
        label="Where should this upload go?",
    )
    taxon_mode = forms.ChoiceField(choices=TAXON_MODE_CHOICES, initial="recognize_taxa", required=False)
    taxon_for_identification = forms.ModelChoiceField(
        queryset=models.Taxon.objects.all().order_by("name"),
        required=False,
    )
    contains_identities = forms.BooleanField(required=False)
    read_timestamp_ocr = forms.BooleanField(
        required=False,
        label="Read timestamps printed on media (OCR)",
        help_text="Enable this for camera-trap media with timestamps printed on the image or video. "
        "Reading these timestamps can add substantial processing time.",
    )
    is_for_identification = forms.BooleanField(
        required=False,
        label="Use this upload for identification / re-identification",
    )
    directory_structure = forms.CharField(required=False, widget=forms.HiddenInput())
    directory_mapping = forms.CharField(required=False, widget=forms.HiddenInput())
    path_regex = forms.CharField(required=False, widget=forms.HiddenInput())
    spreadsheet_column_mapping = forms.CharField(required=False, widget=forms.HiddenInput())
    spreadsheet_path_adjustment = forms.CharField(required=False, widget=forms.HiddenInput())
    upload_relative_paths = forms.CharField(required=False, widget=forms.HiddenInput())
    ml_consent = forms.BooleanField(
        widget=forms.CheckboxInput(),
        label="I agree to the use of my uploaded images and videos for training AI models.",
        required=True,
    )

    @staticmethod
    def user_can_choose_identified_dataset(user):
        """Match the representative upload option to the user's workflow and role."""
        return bool(
            user
            and user.caiduser.show_reid
            and (user.caiduser.show_base_dataset or user.caiduser.show_base_between_regular_uploads)
            and (user.is_staff or user.caiduser.workgroup_admin)
        )

    def __init__(self, *args, **kwargs):
        user = kwargs.pop("user", None)
        super().__init__(*args, **kwargs)
        self.fields["ml_consent"].initial = user.caiduser.ml_consent_given if user else False
        self.can_use_taxon_classification = bool(user and user.caiduser.show_taxon_classification)
        self.can_use_reid = bool(user and user.caiduser.show_reid)
        self.show_upload_target_choice = self.can_use_taxon_classification and self.can_use_reid
        self.can_choose_identified_dataset = self.user_can_choose_identified_dataset(user)
        self.show_reid_options = self.can_use_reid and (
            self.show_upload_target_choice or not self.can_use_taxon_classification
        )

        if self.show_upload_target_choice:
            self.fields["upload_target"].required = True
            self.fields["upload_target"].initial = "taxon_processing"
        elif self.can_use_reid:
            self.fields["upload_target"].initial = "identification"
            self.fields["upload_target"].widget = forms.HiddenInput()
        else:
            self.fields["upload_target"].initial = "taxon_processing"
            self.fields["upload_target"].widget = forms.HiddenInput()
        if self.can_use_taxon_classification != self.can_use_reid:
            self.initial["upload_target"] = self.fields["upload_target"].initial

        self.fields["taxon_mode"].widget = forms.HiddenInput()
        self.fields["taxon_for_identification"].widget = forms.HiddenInput()
        self.fields["is_for_identification"].widget = forms.HiddenInput()
        if not self.can_choose_identified_dataset:
            self.fields["contains_identities"].widget = forms.HiddenInput()

    def clean(self):
        """Normalize upload routing and validate the submitted file selection."""
        cleaned_data = super().clean()
        cleaned_data["path_regex"] = normalize_regex_input(cleaned_data.get("path_regex", ""))
        upload_target = cleaned_data.get("upload_target") or self.fields["upload_target"].initial
        if self.can_use_taxon_classification != self.can_use_reid:
            upload_target = self.fields["upload_target"].initial
        cleaned_data["upload_target"] = upload_target

        if upload_target == "identification":
            cleaned_data["is_for_identification"] = True
            cleaned_data["contains_single_taxon"] = True
            cleaned_data["taxon_mode"] = "single_taxon"
            if not self.can_choose_identified_dataset:
                cleaned_data["contains_identities"] = False
        else:
            cleaned_data["is_for_identification"] = False
            cleaned_data["contains_single_taxon"] = False
            cleaned_data["contains_identities"] = False
            cleaned_data["taxon_mode"] = "recognize_taxa"
        cleaned_data["taxon_for_identification"] = None

        if "upload_files" in cleaned_data and "spreadsheet_file" in cleaned_data:
            spreadsheets = cleaned_data["spreadsheet_file"] or []
            if len(spreadsheets) > 1:
                self.add_error("spreadsheet_file", upload_services.MULTIPLE_SPREADSHEETS_ERROR)
            else:
                spreadsheet = spreadsheets[0] if spreadsheets else None
                try:
                    cleaned_data["upload_files"], cleaned_data["spreadsheet_file"] = upload_services.split_upload_files(
                        cleaned_data["upload_files"], spreadsheet
                    )
                except ValueError as exc:
                    self.add_error("upload_files", str(exc))

        return cleaned_data


class TestUploadForm(forms.ModelForm):
    """Settings for a fresh import from the stored originals of another upload."""

    read_timestamp_ocr = NewUploadForm.base_fields["read_timestamp_ocr"]
    directory_mapping = forms.JSONField(required=False, widget=forms.Textarea(attrs={"rows": 3}))

    class Meta:
        model = UploadedArchive
        fields = (
            "name",
            "locality_at_upload",
            "locality_check_at",
            "contains_single_taxon",
            "is_for_identification",
            "contains_identities",
            "taxon_for_identification",
            "path_structure_regex",
        )
        widgets = {
            "locality_check_at": forms.DateInput(attrs={"type": "date"}, format="%Y-%m-%d"),
            "path_structure_regex": forms.Textarea(attrs={"rows": 3}),
        }

    def __init__(self, *args, source, **kwargs):
        super().__init__(*args, **kwargs)
        mapping = source.import_mapping or {}
        self.initial.update({field: getattr(source, field) for field in self.Meta.fields if field != "name"})
        self.initial.update(
            name=f"Test import #{source.pk} – {source.name or source.get_name()}"[:255],
            read_timestamp_ocr=mapping.get("read_timestamp_ocr", False),
            directory_mapping=mapping.get("directory_mapping", {}),
        )
        self.fields["name"].required = True

    def clean_path_structure_regex(self):
        """Accept regex literals copied from the original upload settings."""
        return normalize_regex_input(self.cleaned_data["path_structure_regex"])

    def clean_directory_mapping(self):
        """Require a mapping object of the same kind as the normal upload."""
        value = self.cleaned_data["directory_mapping"] or {}
        if not isinstance(value, dict):
            raise forms.ValidationError("Directory mapping must be a JSON object.")
        return value


class CaIDUserForm(forms.ModelForm):
    class Meta:
        model = CaIDUser
        fields = ("show_taxon_classification",)

        help_texts = {
            "show_taxon_classification": "Do you plan to use taxon classification?",
        }


class MediaFileForm(forms.ModelForm):
    class Meta:
        model = MediaFile
        fields = (
            # "taxon",
            # "taxon_verified",
            "locality",
            "location",
            # "identity",
            # "identity_is_representative",
            "captured_at",
            "note",
            # "orientation",
        )

    def __init__(self, *args, **kwargs):
        mediafile = kwargs.get("instance")
        super().__init__(*args, **kwargs)
        # Only show the identities accessible to the given user.
        caiduser = mediafile.parent.owner
        if "identity" in self.fields:
            if caiduser.workgroup is not None:
                self.fields["identity"].queryset = IndividualIdentity.objects.filter(
                    # adjust this filter to however your user-Identity relationship is defined
                    owner_workgroup=caiduser.workgroup
                )
            else:
                # fields identity is empty
                self.fields["identity"].queryset = IndividualIdentity.objects.none()

        self.fields["locality"].queryset = models.Locality.objects.filter(
            **models.user_has_access_filter_params(caiduser, "owner")
        ).order_by("name")
        self.fields["locality"].widget.attrs["class"] = (
            self.fields["locality"].widget.attrs.get("class", "") + " js-searchable-select"
        ).strip()
        # self.fields["taxon"].queryset = models.Taxon.objects.order_by("name")


class MediaFileBulkForm(forms.Form):
    """Bulk operation inputs, deliberately independent of legacy MediaFile fields."""

    taxon = forms.ModelChoiceField(queryset=models.Taxon.objects.none(), required=False)
    identity = forms.ModelChoiceField(
        queryset=IndividualIdentity.objects.none(), required=False, empty_label="Clear identity"
    )
    identity_is_representative = forms.BooleanField(required=False, label="Use as reference")
    taxon_verified = forms.BooleanField(required=False)

    def __init__(self, *args, **kwargs):
        workgroup = kwargs.pop("workgroup", None)
        super().__init__(*args, **kwargs)
        self.fields["taxon"].queryset = models.Taxon.objects.order_by("name")
        if workgroup is not None:
            self.fields["identity"].queryset = IndividualIdentity.objects.filter(owner_workgroup=workgroup)
        self.fields["identity"].queryset = self.fields["identity"].queryset.order_by("name")
        self.fields["identity"].label_from_instance = format_identity_choice_label
        self.fields["identity"].widget.attrs["class"] = (
            self.fields["identity"].widget.attrs.get("class", "") + " js-searchable-select"
        ).strip()


class MediaFileSelectionForm(forms.ModelForm):
    selected = forms.BooleanField(
        widget=forms.CheckboxInput(attrs={"class": "select-mediafile-checkbox"}),
        initial=False,
        required=False,
    )

    class Meta:
        model = MediaFile
        fields = ()


class MediaFileSetQueryForm(forms.Form):
    query = forms.CharField(max_length=100, required=False)
    pagenumber = forms.IntegerField(widget=forms.HiddenInput(), initial=1)
    filter_show_videos = forms.BooleanField(label="Show videos", initial=True, required=False)
    filter_show_images = forms.BooleanField(label="Show images", initial=True, required=False)
    filter_hide_empty = forms.BooleanField(label="Hide empty", initial=True, required=False)
    filter_orientation = forms.ChoiceField(
        label="Orientation",
        choices=(
            ("All", "All"),
            ("L", "Left"),
            ("R", "Right"),
            ("F", "Front"),
            ("B", "Back"),
            ("U", "Unknown"),
        ),
        initial="all",
        required=False,
    )


class MediaFileFilenameMetadataForm(forms.Form):
    directory_mapping = forms.CharField(required=False, widget=forms.HiddenInput())
    path_regex = forms.CharField(
        label="Path / filename regex",
        required=False,
        widget=forms.Textarea(attrs={"rows": 3}),
        help_text=(
            "Use named groups such as (?P<locality>...), (?P<taxon>...), "
            "(?P<unique_name>...), (?P<code>...), (?P<juv_code>...), or (?P<check_date>...). "
            "(?P<identity>...) is accepted as a legacy alias for (?P<unique_name>...)."
        ),
    )
    apply_to_manually_updated = forms.BooleanField(
        label="Include manually updated media files",
        required=False,
        help_text="By default, the extraction skips media files that were updated by hand.",
    )
    force_rewrite_filled_data = forms.BooleanField(
        label="Overwrite existing values",
        required=False,
        help_text=(
            "By default, the extraction fills only empty fields. Overwriting can reassign selected observations. "
            "Existing identity profiles stay unchanged."
        ),
    )

    def clean_path_regex(self):
        """Normalize a filename metadata regex copied from user input."""
        return normalize_regex_input(self.cleaned_data["path_regex"])


class ChangeMediaFilesTimeForm(forms.Form):
    change_by_hours = forms.FloatField(label="Change by hours", required=False)
    change_by_days = forms.FloatField(label="Change by days", required=False)
    change_by_years = forms.IntegerField(label="Change by years", required=False)

    def clean(self):
        """Require a nonzero time adjustment."""
        values = super().clean()
        if not self.errors and not any(values.values()):
            raise forms.ValidationError("Enter a nonzero time adjustment.")
        return values


class SpreadsheetFileImportForm(forms.Form):
    spreadsheet_file = forms.FileField(
        label="Spreadsheet file",
        widget=forms.ClearableFileInput(attrs={"accept": ".csv,.xlsx"}),
    )

    def clean_spreadsheet_file(self):
        """Accept only the spreadsheet formats supported by the import workflows."""
        uploaded_file = self.cleaned_data["spreadsheet_file"]
        if not uploaded_file.name.lower().endswith((".csv", ".xlsx")):
            raise forms.ValidationError("Choose a CSV or XLSX file.")
        return uploaded_file


class ObservationSpreadsheetImportForm(SpreadsheetFileImportForm):
    create_missing_localities = forms.BooleanField(
        required=False,
        label="Create missing localities",
        help_text="Create a locality only when locality_id is blank and locality name has no existing match.",
    )
    create_missing_identities = forms.BooleanField(
        required=False,
        label="Create missing identities",
        help_text=(
            "Create an identity only when identity_id is blank and unique_name is an explicit name, not a file path."
        ),
    )


class UploadedArchiveFilterForm:
    pass


class UserSelectForm(forms.Form):
    user = forms.ModelChoiceField(
        queryset=User.objects.filter(is_active=True).order_by("username"),
        label="Select User",
        widget=forms.Select(attrs={"class": "form-select"}),
    )

    def __init__(self, *args, workgroup="", role="", **kwargs):
        super().__init__(*args, **kwargs)
        field = self.fields["user"]
        queryset = field.queryset.select_related("caiduser__workgroup")
        if workgroup == "none":
            queryset = queryset.filter(caiduser__workgroup__isnull=True)
        elif workgroup.isdecimal():
            queryset = queryset.filter(caiduser__workgroup_id=workgroup)
        if role == "admin":
            queryset = queryset.filter(caiduser__workgroup_admin=True, caiduser__workgroup__isnull=False)
        elif role == "observer":
            queryset = queryset.filter(caiduser__workgroup_admin=False, caiduser__is_observer=True)
        elif role == "member":
            queryset = queryset.filter(
                caiduser__workgroup_admin=False, caiduser__is_observer=False, caiduser__workgroup__isnull=False
            )
        elif role == "superuser":
            queryset = queryset.filter(is_superuser=True)
        elif role == "staff":
            queryset = queryset.filter(is_staff=True)
        field.queryset = queryset
        field.label_from_instance = self.user_label

    @staticmethod
    def user_label(user):
        """Identify the account, its workgroup, and its effective roles."""
        profile = getattr(user, "caiduser", None)
        group = profile.workgroup if profile else None
        roles = []
        if group and profile.workgroup_admin:
            roles.append("Group admin")
        elif profile and profile.is_observer:
            roles.append("Observer")
        elif group:
            roles.append("Member")
        if user.is_superuser:
            roles.append("Superuser")
        if user.is_staff:
            roles.append("Staff")
        return f"{format_user_label(user)} — {group or 'No workgroup'}" + (f" ({', '.join(roles)})" if roles else "")


class ColumnMappingForm(forms.Form):
    original_path = forms.ChoiceField(choices=[], required=True)
    unique_name = forms.ChoiceField(choices=[], required=False)
    code = forms.ChoiceField(choices=[], required=False)
    juv_code = forms.ChoiceField(choices=[], required=False)
    taxon = forms.ChoiceField(choices=[], required=False)
    locality_name = forms.ChoiceField(choices=[], required=False)
    datetime = forms.ChoiceField(choices=[], required=False)
    latitude = forms.ChoiceField(choices=[], required=False)
    longitude = forms.ChoiceField(choices=[], required=False)

    def __init__(self, *args, **kwargs):
        column_choices = kwargs.pop("column_choices", [])
        super().__init__(*args, **kwargs)

        choices = [("", "----")] + [(col, col) for col in column_choices]  # možnost nevybrat

        for field_name in self.fields:
            self.fields[field_name].choices = choices

        # Předvyplnění pokud název sloupce odpovídá očekávanému jménu
        for field_name in self.fields:
            if field_name in column_choices:
                self.initial[field_name] = field_name


class AnimalObservationForm(forms.ModelForm):
    class Meta:
        model = AnimalObservation
        fields = "__all__"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance and self.instance.mediafile_id:
            workgroup = self.instance.mediafile.parent.owner.workgroup
            self.fields["identity"].queryset = self.fields["identity"].queryset.filter(owner_workgroup=workgroup)

        self.fields["identity"].queryset = self.fields["identity"].queryset.order_by("name")
        self.fields["identity"].label_from_instance = format_identity_choice_label
        self.fields["taxon"].queryset = models.Taxon.objects.exclude(
            Q(name="Nothing") & ~Q(pk=self.instance.taxon_id)
        ).order_by("name")
        self.fields["identity"].widget.attrs["class"] = (
            self.fields["identity"].widget.attrs.get("class", "") + " js-searchable-select"
        ).strip()
        self.fields["taxon"].widget.attrs["class"] = (
            self.fields["taxon"].widget.attrs.get("class", "") + " js-searchable-select"
        ).strip()

    def clean(self):
        """Require a taxon for new verification and preserve historical no-detection records."""
        data = super().clean()
        if data.get("identity_is_representative") and not data.get("identity"):
            self.add_error("identity_is_representative", "Choose an identity before marking a representative.")
        if {"taxon", "taxon_verified"}.intersection(self.changed_data):
            taxon = data.get("taxon")
            if data.get("taxon_verified") and (not taxon or taxon.name == models.TAXON_NOT_CLASSIFIED):
                self.add_error("taxon_verified", "Choose a classified taxon or use Confirm no detection.")
        return data

    def save(self, commit=True):
        """Update the verification date when the classification or verification changes."""
        if {"taxon", "taxon_verified"}.intersection(self.changed_data):
            self.instance.taxon_verified_at = timezone.now() if self.instance.taxon_verified else None
        return super().save(commit=commit)


class TaxonReviewForm(forms.ModelForm):
    """Edit the taxon and verification of an existing observation only."""

    confirm_no_detection = forms.BooleanField(required=False, label="Confirm no detection")

    class Meta:
        model = models.AnimalObservation
        fields = ("taxon", "taxon_verified")
        widgets = {
            "taxon": forms.Select(attrs={"class": "form-select"}),
            "taxon_verified": forms.CheckboxInput(attrs={"class": "form-check-input"}),
        }

    def __init__(self, *args, can_edit, **kwargs):
        super().__init__(*args, **kwargs)
        self.was_verified = self.instance.taxon_verified
        self.original_taxon_id = self.instance.taxon_id
        self.fields["taxon"].queryset = models.Taxon.objects.exclude(name="Nothing").order_by("name")
        self.fields["taxon"].empty_label = "Choose a taxon"
        self.no_detection = self.instance.is_no_detection_placeholder or (
            self.instance.taxon_id and self.instance.taxon.name == "Nothing"
        )
        self.can_review = can_edit and not (self.no_detection and self.instance.taxon_verified)
        if self.can_review and self.was_verified:
            self.initial["taxon_verified"] = False
        self.fields["confirm_no_detection"].disabled = not self.can_review or not self.no_detection
        if self.no_detection and self.instance.taxon_id:
            self.fields["taxon"].queryset = models.Taxon.objects.all().order_by("name")
            self.fields["taxon"].disabled = True
        if not self.can_review:
            for field in self.fields.values():
                field.disabled = True

    def clean(self):
        """Require a classification before allowing verification."""
        data = super().clean()
        if not self.can_review:
            return data
        taxon = data.get("taxon")
        if data.get("confirm_no_detection"):
            if taxon and taxon.name != "Nothing":
                self.add_error("confirm_no_detection", "Clear the taxon to confirm no detection.")
            else:
                data["taxon"] = self.instance.taxon
                data["taxon_verified"] = True
        elif data.get("taxon_verified") and (not taxon or taxon.name in {models.TAXON_NOT_CLASSIFIED, "Nothing"}):
            self.add_error("taxon_verified", "Choose a classified taxon before verifying.")
        elif self.was_verified and taxon and taxon.pk == self.original_taxon_id:
            data["taxon_verified"] = True
        return data


class ManualIdentityAssignmentForm(forms.ModelForm):
    """Edit the identity and reference status of one eligible observation."""

    class Meta:
        model = AnimalObservation
        fields = ("identity", "identity_is_representative")
        widgets = {
            "identity": forms.Select(attrs={"class": "form-select"}),
            "identity_is_representative": forms.CheckboxInput(attrs={"class": "form-check-input"}),
        }

    def __init__(self, *args, identities, eligible_ids, can_edit, **kwargs):
        super().__init__(*args, **kwargs)
        self.needs_assignment = self.instance.pk in eligible_ids
        self.can_assign = can_edit and self.needs_assignment
        self.fields["identity"].queryset = identities
        self.fields["identity"].label_from_instance = format_identity_choice_label
        self.fields["identity"].empty_label = "Choose an identity"
        for field in self.fields.values():
            field.disabled = not self.can_assign

    def clean(self):
        """Require an assigned identity before marking an observation as a reference."""
        cleaned_data = super().clean()
        if self.can_assign and cleaned_data.get("identity_is_representative") and not cleaned_data.get("identity"):
            self.add_error("identity_is_representative", "Choose an identity before marking a reference.")
        return cleaned_data


# class AnimalObservationForm(forms.ModelForm):
#     class Meta:
#         model = AnimalObservation
#         fields = [
#             "taxon",
#             "identity", "identity_is_representative",
#             "bbox_x_center", "bbox_y_center", "bbox_width", "bbox_height",
#         ]
#
#         widgets = {
#             "bbox_x_center": HiddenInput(),
#             "bbox_y_center": HiddenInput(),
#             "bbox_width": HiddenInput(),
#             "bbox_height": HiddenInput(),
#         }

# def __init__(self, *args, **kwargs):
#     request = kwargs.pop("request", None)  # ← získáme request správně
#     super().__init__(*args, **kwargs)
#
#     # request = getattr(self, "request", None)
#     print("AnimalObservationForm __init__")
#     print(f"request: {request}")
#     if True:
#         # if request:
#         # next_url is the
#         # next_url = request.path
#         # we dont know the actual path, because we do not have request here
#         next_url = reverse("caidapp:media_file_update", args=[self.instance.mediafile.id])
#         create_url = reverse("caidapp:individual_identity_create",
#                              args=[self.instance.mediafile.id]) + f"?next={next_url}"
#         self.helper = FormHelper()
#         self.helper.layout = Layout(
#             "taxon",
#             Row(
#                 Column("identity", css_class="col-auto"),
#                 Column(
#                     HTML(f"""
#                         <a href="{create_url}" class="btn btn-outline-primary btn-sm" title="Add new identity">
#                             <i class="bi bi-plus"></i>
#                         </a>
#                     """),
#                     css_class="col-auto"
#                 ),
#             ),
#             "identity_is_representative",
#         )
