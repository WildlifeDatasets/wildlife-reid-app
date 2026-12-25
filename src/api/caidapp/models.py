import hashlib
import json
import logging
import os.path
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import codenamize
import numpy as np
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.core.exceptions import SuspiciousFileOperation, ValidationError
from django.db import models, router, transaction
from django.db.models import Count, Exists, F, OuterRef, Q
from django.db.models.query import QuerySet
from django.db.models.signals import post_save
from django.dispatch import receiver
from django.urls import NoReverseMatch, reverse, reverse_lazy
from django.utils.text import slugify
from location_field.models.plain import PlainLocationField

from . import fs_data
from .email_subject import DEFAULT_EMAIL_SUBJECT_TEMPLATE
from .fs_data import convert_to_mp4
from .model_tools import generate_sha1, get_output_dir, get_zip_path_in_unique_folder, random_string, random_string12

# Create your models here.
logger = logging.getLogger("database")

UA_STATUS_CHOICES = (
    ("C", "Created"),
    ("F", "Failed"),
    ("TAIP", "Importing"),  # former Taxon Processing
    ("TAID", "Missing taxa"),
    ("TKN", "Taxa known"),
    ("TV", "Taxa verified"),
    ("IR", "Ready for ID"),
    ("IAIP", "ID processing"),
    ("IAID", "ID AI done"),
    ("ID", "Identified"),
    ("U", "Unknown"),
)
UA_STATUS_CHOICES_DICT = dict(UA_STATUS_CHOICES)

ORIENTATION_CHOICES = (
    ("L", "Left"),
    ("R", "Right"),
    ("F", "Front"),
    ("B", "Back"),
    ("N", "None"),
    ("U", "Unknown"),
)
TAXON_NOT_CLASSIFIED = "Not Classified"
DEFAULT_IDENTITY_CODE_REGEX = r"B\d+"
DEFAULT_IDENTITY_MERGE_DISTINGUISHING_REGEX = r"(?i)(?<![a-z0-9])juv[._ -]*(\d{2,4})[._ -]+(\d+)(?!\d)"
IDENTIFICATION_MODEL_HF_PREFIX = "hf-hub:"
IDENTIFICATION_MODEL_TIMM_PREFIX = "timm:"
IDENTIFICATION_MODEL_FILE_PREFIX = "file:"
LEGACY_TRAINING_BASE_MODEL_SOURCE = "hf-hub:BVRA/MegaDescriptor-T-224"
IDENTIFICATION_MODEL_CHECKPOINT_SUFFIXES = {".pth", ".pt", ".ckpt", ".bin", ".safetensors"}
IDENTIFICATION_MODEL_TIMESTAMP_RE = re.compile(r"([._-])\d{8}-\d{6}$")


def validate_identity_code_regex(value: str):
    """Validate the workgroup regex used for identity code extraction."""
    if value in (None, ""):
        return
    try:
        re.compile(value)
    except re.error as exc:
        from django.core.exceptions import ValidationError

        raise ValidationError(f"Invalid regular expression: {exc}") from exc


def validate_identity_merge_distinguishing_regex(value: str):
    """Validate a regex used to distinguish identities during merge suggestion generation."""
    validate_identity_code_regex(value)


def normalize_identification_model_source(value: str) -> str:
    """Normalize a persisted model source string."""
    return str(value or "").strip()


def identification_model_source_is_hf(value: str) -> bool:
    """Return whether the model source points to Hugging Face hub."""
    return normalize_identification_model_source(value).startswith(IDENTIFICATION_MODEL_HF_PREFIX)


def identification_model_source_is_timm(value: str) -> bool:
    """Return whether the model source explicitly names a timm architecture."""
    return normalize_identification_model_source(value).startswith(IDENTIFICATION_MODEL_TIMM_PREFIX)


def identification_model_source_is_prefixed_file(value: str) -> bool:
    """Return whether the source is an explicitly prefixed checkpoint path."""
    return normalize_identification_model_source(value).startswith(IDENTIFICATION_MODEL_FILE_PREFIX)


def identification_model_source_looks_like_local_path(value: str) -> bool:
    """Return whether the source string looks like a local checkpoint path."""
    value = normalize_identification_model_source(value)
    if not value:
        return False
    if identification_model_source_is_prefixed_file(value):
        return True
    if value.startswith(("~/", "/", "\\\\")):
        return True
    if re.match(r"^[A-Za-z]:[\\/]", value):
        return True
    return Path(value).suffix.lower() in IDENTIFICATION_MODEL_CHECKPOINT_SUFFIXES


def strip_identification_model_file_prefix(value: str) -> str:
    """Return a filesystem path without the file: prefix."""
    value = normalize_identification_model_source(value)
    if value.startswith(IDENTIFICATION_MODEL_FILE_PREFIX):
        return value[len(IDENTIFICATION_MODEL_FILE_PREFIX) :]
    return value


def strip_identification_model_timestamp_suffix(value: str) -> str:
    """Strip a trailing YYYYMMDD-HHMMSS suffix from a model name."""
    value = str(value or "").strip()
    if not value:
        return value
    return IDENTIFICATION_MODEL_TIMESTAMP_RE.sub("", value)


def build_trained_identification_model_name(
    source_name: str,
    workgroup_name: str,
    created_at: datetime,
    *,
    max_length: int = 120,
) -> str:
    """Build a readable trained-model name with workgroup and timestamp."""
    base_name = strip_identification_model_timestamp_suffix(source_name) or "IdentificationModel"
    workgroup_slug = slugify(workgroup_name or "")
    timestamp = created_at.strftime("%Y%m%d-%H%M%S")
    if workgroup_slug and workgroup_slug not in slugify(base_name):
        base_name = f"{base_name}-{workgroup_slug}"
    max_base_length = max_length - len(timestamp) - 1
    if max_base_length < 1:
        return timestamp[:max_length]
    trimmed_base_name = base_name[:max_base_length].rstrip(" ._-")
    if not trimmed_base_name:
        trimmed_base_name = "IdentificationModel"
    return f"{trimmed_base_name}-{timestamp}"


def get_hash():
    """Return a hash composed from date and random string."""
    dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    hash_str = generate_sha1(dt, salt=random_string())
    return hash_str


def get_hash8():
    """Return a hash composed from date and random string."""
    return get_hash()[:8]


def human_readable_hash():
    """Return a human readable hash composed from words."""
    number_of_words = 3
    return codenamize.codenamize(get_hash(), number_of_words - 1, 0, " ", True)


class TaxonRank(models.Model):
    """Named rank independent of a taxon's depth in the tree."""

    code = models.SlugField(unique=True)
    name = models.CharField(max_length=50)
    sort_order = models.PositiveIntegerField(default=100)

    class Meta:
        ordering = ("sort_order", "name")

    def __str__(self):
        return self.name


class Taxon(models.Model):
    common_name = models.CharField(max_length=150, blank=True, default="")

    @property
    def review_label(self):
        return f"{self.name} ({self.common_name})" if self.common_name else self.name

    name = models.CharField(max_length=50)
    parent = models.ForeignKey("self", on_delete=models.SET_NULL, null=True, blank=True)
    rank = models.ForeignKey(TaxonRank, on_delete=models.PROTECT, null=True, blank=True)

    def clean(self):
        """Allow skipped and repeated ranks but reject parent cycles."""
        super().clean()
        seen = {self.pk}
        parent_id = self.parent_id
        while parent_id is not None:
            if parent_id in seen:
                raise ValidationError({"parent": "A taxon cannot be its own ancestor."})
            seen.add(parent_id)
            parent_id = Taxon.objects.filter(pk=parent_id).values_list("parent_id", flat=True).first()

    def __str__(self):
        return str(self.name)


class IdentificationModel(models.Model):
    name = models.CharField(max_length=120)
    created_at = models.DateTimeField(auto_now_add=True, null=True, blank=True)
    description = models.CharField(max_length=255, blank=True, default="")
    public = models.BooleanField(default=False)
    model_path = models.CharField(
        max_length=512,
        blank=True,
        default="",
        help_text=(
            "Primary model source. Supported values include hf-hub:owner/model, timm:model_name, "
            "or a local checkpoint path such as file:/shared_data/media/.../model.pth."
        ),
    )
    base_model_path = models.CharField(
        max_length=512,
        blank=True,
        default="",
        help_text=(
            "Optional base model source used when model_path points to a local checkpoint. "
            "Use hf-hub:... or timm:... here."
        ),
    )
    workgroup = models.ForeignKey(
        "WorkGroup",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="identification_models",
    )
    source_identification_model = models.ForeignKey(
        "self",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="trained_models",
    )

    def clean(self):
        """Validate supported source combinations."""
        self.model_path = normalize_identification_model_source(self.model_path)
        self.base_model_path = normalize_identification_model_source(self.base_model_path)

        if not self.model_path:
            raise ValidationError({"model_path": "Model source is required."})

        if identification_model_source_looks_like_local_path(self.model_path):
            if not (self.base_model_path or self.source_identification_model_id or self.source_identification_model):
                raise ValidationError(
                    {"base_model_path": ("Base model source is required when model_path points to a local checkpoint.")}
                )

    def get_runtime_model_source(self) -> str:
        """Return the model identifier understood by timm.create_model()."""
        source = normalize_identification_model_source(self.model_path)
        if identification_model_source_looks_like_local_path(source):
            base_source = self.get_runtime_base_model_source()
            if not base_source:
                raise ValidationError("Local checkpoint models require a base model source.")
            source = base_source
        if identification_model_source_is_timm(source):
            return source[len(IDENTIFICATION_MODEL_TIMM_PREFIX) :]
        return source

    def get_runtime_checkpoint_path(self) -> str:
        """Return the optional local checkpoint path for runtime loading."""
        source = normalize_identification_model_source(self.model_path)
        if identification_model_source_looks_like_local_path(source):
            return strip_identification_model_file_prefix(source)
        return ""

    def get_runtime_base_model_source(self) -> str:
        """Return the base model source used for a local checkpoint model."""
        base_source = normalize_identification_model_source(self.base_model_path)
        if base_source:
            if identification_model_source_is_timm(base_source):
                return base_source[len(IDENTIFICATION_MODEL_TIMM_PREFIX) :]
            return base_source
        if self.source_identification_model_id and self.source_identification_model:
            return self.source_identification_model.get_runtime_model_source()
        return LEGACY_TRAINING_BASE_MODEL_SOURCE if self.get_runtime_checkpoint_path() else ""

    def __str__(self):
        return str(self.name)


class IdentificationRunStatistic(models.Model):
    OPERATION_CHOICES = (
        ("init", "Init identification"),
        ("identify", "Identify"),
    )

    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(blank=True, null=True)
    duration_seconds = models.FloatField(blank=True, null=True)
    operation = models.CharField(max_length=32, choices=OPERATION_CHOICES)
    image_number = models.PositiveIntegerField(default=0)
    video_number = models.PositiveIntegerField(default=0)
    workgroup = models.ForeignKey(
        "WorkGroup",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="identification_run_statistics",
    )
    task_id = models.CharField(max_length=255, blank=True, default="")
    status = models.CharField(max_length=64, blank=True, default="started")

    class Meta:
        ordering = ("-created_at", "-id")

    def __str__(self):
        return (
            f"{self.operation} for {self.workgroup or 'unknown workgroup'} "
            f"({self.image_number} images, {self.video_number} videos)"
        )


class IdentificationWorkerGpuHeartbeat(models.Model):
    """One five-minute CUDA runtime health sample sent by the identification worker."""

    recorded_at = models.DateTimeField(auto_now_add=True)
    available = models.BooleanField(default=False)
    device = models.CharField(max_length=64, default="cuda:0")
    device_name = models.CharField(max_length=255, blank=True, default="")
    free_memory_gb = models.FloatField(null=True, blank=True)
    total_memory_gb = models.FloatField(null=True, blank=True)
    error_message = models.TextField(blank=True, default="")

    class Meta:
        ordering = ("-recorded_at", "-id")
        indexes = [models.Index(fields=("-recorded_at",), name="gpu_heartbeat_time_idx")]

    def __str__(self):
        status = "available" if self.available else "unavailable"
        return f"Identification worker GPU {status} at {self.recorded_at:%Y-%m-%d %H:%M:%S}"


def get_taxon(name: str) -> Optional[Taxon]:
    """Return taxon according to the name, create it if necessary."""
    if (name is None) or (name == ""):
        return None
    objs = Taxon.objects.filter(name=name)
    if len(objs) == 0:
        taxon = Taxon(name=name)
        taxon.save()
    else:
        taxon = objs[0]
    return taxon


def _unique_sorted_model_objects(objects):
    """Return unique model instances sorted by their string representation."""
    unique_objects = {obj for obj in objects if obj is not None}
    return sorted(unique_objects, key=lambda obj: str(obj))


def _join_model_names(objects) -> Optional[str]:
    """Return comma-separated names for a list of model instances."""
    if not objects:
        return None
    return ", ".join(str(obj) for obj in objects)


class WorkGroup(models.Model):
    name = models.CharField(max_length=50)
    preserve_exact_locality_coordinates_by_default = models.BooleanField(
        "Keep exact locality coordinates by default",
        default=False,
        help_text=(
            "To help protect camera traps, their coordinates are normally rounded to three decimal places. "
            "Enable this option to keep exact coordinates for new localities by default. "
            "You can change the precision for each locality."
        ),
    )
    hash = models.CharField(max_length=50, default=random_string12)
    identification_init_at = models.DateTimeField("Identification init at", blank=True, null=True)
    identification_init_status = models.CharField(max_length=255, blank=True, default="Not initiated")
    identification_init_model_path = models.CharField(max_length=512, blank=True, default="")
    identification_init_message = models.TextField(blank=True, default="")
    identification_reid_at = models.DateTimeField("Identification reid at", blank=True, null=True)
    identification_reid_status = models.CharField(max_length=255, blank=True, default="Not initiated")
    identification_reid_message = models.TextField(blank=True, default="")
    identification_train_status = models.CharField(max_length=255, blank=True, default="")
    sequence_time_limit = models.IntegerField("Sequence time limit [s]", default=120)
    identification_scheduled_init_task_id = models.CharField(max_length=255, null=True, blank=True)
    identification_scheduled_init_eta = models.DateTimeField(null=True, blank=True)
    identification_scheduled_run_task_id = models.CharField(max_length=255, null=True, blank=True)
    identification_scheduled_run_eta = models.DateTimeField(null=True, blank=True)
    require_independent_taxon_review = models.BooleanField(
        "Require a different reviewer for taxon assignments", default=False
    )
    check_taxon_before_identification = models.BooleanField(
        "Check taxon before identification",
        default=True,
        help_text="Do the identification only for media files and observations with the correct taxon. "
        + "Ignore the other observations and media files.",
    )
    default_taxon_for_identification = models.ForeignKey(
        Taxon,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    identification_model = models.ForeignKey(
        IdentificationModel,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="actual_workgroup_identification_model",
    )
    identification_initialized_model = models.ForeignKey(
        IdentificationModel,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="initialized_workgroups",
        help_text="Identification model used by the last successfully completed re-identification initialization.",
    )
    detection_model_path = models.CharField(
        max_length=512,
        blank=True,
        default=r"https://github.com/ecologize/CameraTraps/releases/download/v5.0/md_v5a.0.0.pt",
        help_text="Model compatible with 'ultralytics/yolov5:915bbf2'. "
        "Leave empty to use whole media file for analysis.",
    )
    detection_model_architecture = models.CharField(
        max_length=255,
        blank=True,
        default="ultralytics/yolov5:915bbf2",
    )
    identity_code_regex = models.CharField(
        max_length=128,
        blank=True,
        default=DEFAULT_IDENTITY_CODE_REGEX,
        validators=[validate_identity_code_regex],
        help_text="Regular expression used to detect identity code suggestions in identity names.",
    )
    identity_merge_distinguishing_regex = models.CharField(
        max_length=256,
        blank=True,
        default=DEFAULT_IDENTITY_MERGE_DISTINGUISHING_REGEX,
        validators=[validate_identity_merge_distinguishing_regex],
        help_text=(
            "Regex whose match or capture groups distinguish identities during merge suggestions. "
            "If both names match but the extracted values differ, the pair is excluded."
        ),
    )

    # next_step_text = models.CharField(max_length=255, blank=True, default="")
    # next_step_link = models.CharField(max_length=255, blank=True, default="")
    # next_step_updated_at = models.DateTimeField("Next step updated at", blank=True, null=True)

    def get_identity_code_regex(self) -> str:
        """Return the configured identity code regex, falling back when empty or invalid."""
        pattern = self.identity_code_regex or DEFAULT_IDENTITY_CODE_REGEX
        try:
            re.compile(pattern)
        except re.error:
            logger.warning("Invalid identity_code_regex for workgroup %s. Falling back to default.", self.pk)
            return DEFAULT_IDENTITY_CODE_REGEX
        return pattern

    def get_identity_merge_distinguishing_regex(self) -> str:
        """Return the merge distinguishing regex, falling back when empty or invalid."""
        pattern = self.identity_merge_distinguishing_regex or DEFAULT_IDENTITY_MERGE_DISTINGUISHING_REGEX
        try:
            re.compile(pattern)
        except re.error:
            logger.warning(
                "Invalid identity_merge_distinguishing_regex for workgroup %s. Falling back to default.",
                self.pk,
            )
            return DEFAULT_IDENTITY_MERGE_DISTINGUISHING_REGEX
        return pattern

    def save(self, *args, **kwargs):
        """Save workgroup and set default taxon and identification model if not set.

        Propagate changes of default_taxon_for_identification into users and their UploadedArchive.
        """
        old_default = None
        if self.pk:
            try:
                old = WorkGroup.objects.get(pk=self.pk)
                old_default = old.default_taxon_for_identification
            except WorkGroup.DoesNotExist:
                old_default = None
        if not self.default_taxon_for_identification:
            self.default_taxon_for_identification = get_taxon("Animalia")

        if not self.identification_model:
            model = IdentificationModel.objects.filter(public=True).first()
            self.identification_model = model

        super().save(*args, **kwargs)

        # pokud došlo ke změně default taxonu, aktualizuj uživatele a uploaded archives
        try:
            if old_default != self.default_taxon_for_identification:
                # aktualizace UploadedArchive
                # UploadedArchive.objects.filter(owner__workgroup=self).update(
                #     default_taxon_for_identification=self.default_taxon_for_identification
                # )

                CaIDUser.objects.filter(workgroup=self).update(
                    default_taxon_for_identification=self.default_taxon_for_identification
                )

        except Exception as e:
            logger.exception("Error propagating default_taxon_for_identification: %s", e)

    def __str__(self):
        return str(self.name)

    def identification_model_is_initialized(self) -> bool:
        """Return whether the selected model matches the initialized reference embeddings."""
        return bool(
            self.identification_model_id and self.identification_model_id == self.identification_initialized_model_id
        )

    def number_of_uploaded_archives(self) -> int:
        """Return number of uploaded archives."""
        return UploadedArchive.objects.filter(owner__workgroup=self).count()

    def number_of_uploaded_media_files(self) -> int:
        """Return number of uploaded files."""
        return MediaFile.objects.filter(parent__owner__workgroup=self).count()

    def number_of_media_files_with_taxon_for_identification(self) -> int:
        """Return number of uploaded files with taxon for identification."""
        return MediaFile.objects.filter(
            parent__owner__workgroup=self, parent__taxon_for_identification__isnull=False
        ).count()

    def number_of_uploaded_archives_with_taxon_for_identification(self) -> int:
        """Return number of uploaded archives with taxon for identification."""
        return UploadedArchive.objects.filter(owner__workgroup=self, taxon_for_identification__isnull=False).count()

    def number_of_media_files_with_missing_identity(self) -> int:
        """Count media files with at least one observation awaiting identification."""
        return filter_mediafiles_with_missing_identity(
            MediaFile.objects.filter(parent__owner__workgroup=self), self
        ).count()

    def number_of_representative_media_files(self):
        """Return number of representative media files."""
        return self.mediafiles_for_train_or_init_identification().count()

    def number_of_uploaded_archives_ready_for_identification(self) -> int:
        """Return number of uploaded archives ready for identification."""
        return UploadedArchive.objects.filter(
            owner__workgroup=self,
            # taxon_for_identification__isnull=False,
            identification_status="IR",
            is_for_identification=True,
        ).count()

    def number_of_media_files_in_uploaded_archives_ready_for_identification(self) -> int:
        """Return number of media files in uploaded archives ready for identification."""
        return MediaFile.objects.filter(
            parent__owner__workgroup=self,
            parent__taxon_for_identification__isnull=False,
            parent__identification_status="IR",
        ).count()

    def mediafiles_for_train_or_init_identification(
        self,
        # request,
        # workgroup, taxon=None, identity_is_representative=True
    ):
        """Get mediafiles for training or initialization of identification."""
        observation_taxon_id = (
            self.default_taxon_for_identification_id if self.check_taxon_before_identification else None
        )
        if self.check_taxon_before_identification and observation_taxon_id is None:
            logger.warning(
                f"No default taxon for identification set in {self=}. Filtering only by representative mediafiles."
            )

        return self.mediafiles_for_identification(
            representative_only=True,
            require_identity=True,
            observation_taxon=observation_taxon_id,
        )

    def mediafiles_for_identification(
        self,
        *,
        uploaded_archive_ids: list[int] | int | None = None,
        sequence_ids: list[int] | int | None = None,
        mediafile_ids: list[int] | int | None = None,
        require_import_finished: bool = True,
        representative_only: bool = False,
        require_identity: bool | None = None,
        observation_taxon: Taxon | int | None = None,
        require_observations: bool = False,
        use_configured_taxon: bool = False,
    ):
        """Return mediafiles that match a reusable identification selection spec."""
        qs = MediaFile.objects.filter(parent__owner__workgroup=self)

        def _as_list(value):
            if value is None:
                return None
            if isinstance(value, (list, tuple, set)):
                return list(value)
            return [value]

        uploaded_archive_ids = _as_list(uploaded_archive_ids)
        sequence_ids = _as_list(sequence_ids)
        mediafile_ids = _as_list(mediafile_ids)

        if uploaded_archive_ids:
            qs = qs.filter(parent_id__in=uploaded_archive_ids)
        if sequence_ids:
            qs = qs.filter(sequence_id__in=sequence_ids)
        if mediafile_ids:
            qs = qs.filter(id__in=mediafile_ids)
        if require_import_finished:
            qs = qs.filter(parent__import_finished=True)

        if (
            representative_only
            or require_identity is not None
            or observation_taxon is not None
            or require_observations
            or (use_configured_taxon and self.check_taxon_before_identification)
        ):
            matching = filter_observations_for_identification(
                AnimalObservation.objects.filter(mediafile=OuterRef("pk")),
                workgroup=self if use_configured_taxon else None,
                require_identity=require_identity,
                representative_only=representative_only,
                observation_taxon=observation_taxon,
            )
            qs = qs.filter(Exists(matching))

        return qs

    def file_path(self, filename: str):
        """Build a media-root path namespaced by the workgroup's slug and hash."""
        workgroup = self
        # turn workgroup name into url firendly string
        pth = Path(settings.MEDIA_ROOT) / f"workgroups/{slugify(workgroup.name)}/{workgroup.hash}/{str(filename)}"
        logger.debug(f"{pth=}")
        logger.debug(f"{pth.exists()=}")
        return pth

    def file_url(self, filename: str):
        """Build a media URL namespaced by the workgroup's slug and hash."""
        workgroup = self
        download_url = settings.MEDIA_URL + f"workgroups/{slugify(workgroup.name)}/{workgroup.hash}/{str(filename)}"
        # wrapp into url
        logger.debug(f"{download_url=}")

        return download_url


class EmailImport(models.Model):
    workgroup = models.OneToOneField(WorkGroup, on_delete=models.CASCADE)
    enabled = models.BooleanField(default=False)
    mailbox = models.EmailField()
    subject_template = models.CharField(max_length=255, default=DEFAULT_EMAIL_SUBJECT_TEMPLATE)
    allowed_sender = models.EmailField(blank=True, help_text="Leave blank to accept messages from any sender.")
    encrypted_password = models.TextField(editable=False)
    uid_validity = models.PositiveBigIntegerField(default=0, editable=False)
    last_uid = models.PositiveBigIntegerField(default=0, editable=False)
    polling_until = models.DateTimeField(null=True, editable=False)
    last_checked_at = models.DateTimeField(null=True, editable=False)
    last_error = models.TextField(blank=True, editable=False)
    last_rejection = models.TextField(blank=True, editable=False)
    last_rejection_at = models.DateTimeField(null=True, editable=False)


class AutomationRule(models.Model):
    class Trigger(models.TextChoices):
        EMAIL_IMAGE_CLASSIFIED = "email_image_classified", "Email photo classification completed"

    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE)
    owner = models.ForeignKey("CaIDUser", on_delete=models.CASCADE)
    name = models.CharField(max_length=100)
    enabled = models.BooleanField(default=True)
    trigger = models.CharField(max_length=32, choices=Trigger.choices, default=Trigger.EMAIL_IMAGE_CLASSIFIED)
    conditions = models.JSONField(default=dict)

    class Meta:
        indexes = [models.Index(fields=["workgroup", "trigger", "enabled"], name="automation_rule_trigger_idx")]


class ObservationImport(models.Model):
    """A persisted, user-owned observation spreadsheet import."""

    STATUS_QUEUED = "QUEUED"
    STATUS_PROCESSING = "PROCESSING"
    STATUS_SUCCEEDED = "SUCCEEDED"
    STATUS_FAILED = "FAILED"
    STATUS_CHOICES = (
        (STATUS_QUEUED, "Queued"),
        (STATUS_PROCESSING, "Processing"),
        (STATUS_SUCCEEDED, "Succeeded"),
        (STATUS_FAILED, "Failed"),
    )

    caiduser = models.ForeignKey("CaIDUser", on_delete=models.CASCADE, related_name="observation_imports")
    source_filename = models.CharField(max_length=255)
    stored_file = models.CharField(max_length=512)
    task_id = models.CharField(max_length=255, blank=True, default="")
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=STATUS_QUEUED)
    create_missing_localities = models.BooleanField(default=False)
    create_missing_identities = models.BooleanField(default=False)
    created_count = models.PositiveIntegerField(default=0)
    updated_count = models.PositiveIntegerField(default=0)
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("-created_at", "-id")


class CaIDUser(models.Model):
    DjangoUser = get_user_model()
    id = models.AutoField(primary_key=True)
    user = models.OneToOneField(DjangoUser, on_delete=models.CASCADE)
    hash = models.CharField(max_length=50, default=random_string12)
    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    workgroup_admin = models.BooleanField(default=False)
    # identification_model = models.ForeignKey(IdentificationModel, on_delete=models.SET_NULL, null=True, blank=True)
    show_taxon_classification = models.BooleanField(default=True)
    show_reid = models.BooleanField(default=True)
    hide_getting_started = models.BooleanField(default=False, editable=False)
    exported_observation_metadata = models.BooleanField(default=False, editable=False)
    show_wellcome_message_on_next_login = models.BooleanField(default=False)
    show_base_dataset = models.BooleanField(default=False)
    show_base_between_regular_uploads = models.BooleanField(default=False)
    can_edit_taxon_data = models.BooleanField(default=True)
    can_edit_identity_data = models.BooleanField(default=True)
    can_edit_other_records = models.BooleanField(default=True)
    is_observer = models.BooleanField(default=False)
    default_taxon_for_identification = models.ForeignKey(
        Taxon,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    timezone = models.CharField(max_length=50, blank=True, default=settings.TIME_ZONE)
    ml_consent_given = models.BooleanField(default=False)
    ml_consent_given_date = models.DateTimeField("ML consent given date", blank=True, null=True)

    @receiver(post_save, sender=DjangoUser)
    def create_user_profile(sender, instance, created, **kwargs):  # NOSONAR
        """Create object when django user is created."""
        if created:
            CaIDUser.objects.create(user=instance)

    @receiver(post_save, sender=DjangoUser)
    def save_user_profile(sender, instance, **kwargs):  # NOSONAR
        """Save object when django user is saved."""
        # logger.debug(sender)
        # logger.debug(instance)
        # logger.debug(kwargs)
        # pdb.set_trace()

        if not hasattr(instance, "caiduser"):
            profile, _ = CaIDUser.objects.get_or_create(user=instance)
            instance.caiduser = profile
        # UserProfile.objects.get_or_create(user=request.user)
        instance.caiduser.save()

    def save(self, *args, **kwargs):
        """Save user and set default taxon if not set."""
        if not self.default_taxon_for_identification:
            self.default_taxon_for_identification = get_taxon("Animalia")
        super().save(*args, **kwargs)

    def can_edit(self, area: str) -> bool:
        """Return whether this user may write records in the requested area."""
        if self.workgroup_admin:
            return True
        if self.is_observer:
            return False
        return {
            "taxon": self.can_edit_taxon_data,
            "identity": self.can_edit_identity_data,
            "other": self.can_edit_other_records,
        }.get(area, False)

    def __str__(self):
        user_str = str(self.user)
        if self.user.first_name:
            user_str += " " + self.user.first_name
        if self.user.last_name:
            user_str += " " + self.user.last_name
        return user_str

    def number_of_uploaded_archives(self) -> int:
        """Return number of uploaded archives."""
        return UploadedArchive.objects.filter(owner=self).count()

    def number_of_uploaded_media_files(self) -> int:
        """Return number of uploaded files."""
        return MediaFile.objects.filter(parent__owner=self).count()

    def number_of_uploaded_media_files_with_known_taxon(self) -> int:
        """Return number of uploaded files with known taxon."""
        return MediaFile.objects.filter(parent__owner=self, observations__taxon__isnull=False).distinct().count()

    def number_of_media_files_with_missing_taxa_general(self) -> int:
        """Return number of uploaded files with missing taxon.

        If possible, we use data for whole workgroup.
        """
        return len(get_mediafiles_with_missing_taxon(self))

    def number_of_media_files_general(self) -> int:
        """Return number of uploaded files.

        If possible, we use data for whole workgroup.
        """
        return MediaFile.objects.filter(**user_has_access_filter_params(self, "parent__owner")).count()

    def number_of_media_files_with_missing_taxa_verification_general(self) -> int:
        """Return number of uploaded files with missing verification.

        If possible, we use data for whole workgroup.
        """
        unverified_observation = AnimalObservation.objects.filter(
            mediafile=OuterRef("pk"),
            taxon_verified=False,
        )
        return (
            MediaFile.objects.filter(**user_has_access_filter_params(self, "parent__owner"))
            .annotate(has_unverified_observation=Exists(unverified_observation))
            .filter(has_unverified_observation=True)
            .count()
        )

    def number_of_identities(self) -> int:
        """Return number of identities."""
        return IndividualIdentity.objects.filter(owner_workgroup=self.workgroup).count()

    def number_of_media_files_with_missing_identity(self) -> int:
        """Count accessible media files with an eligible unidentified observation."""
        return get_mediafiles_with_missing_identity(self).count()

    def number_of_media_files_with_known_identity(self) -> int:
        """Return number of uploaded files with at least one identified observation."""
        return (
            MediaFile.objects.filter(
                parent__owner__workgroup=self.workgroup,
                observations__identity__isnull=False,
                parent__taxon_for_identification__isnull=False,
            )
            .distinct()
            .count()
        )

    def number_of_media_files_for_identification(self) -> int:
        """Return number of media files for identification."""
        return MediaFile.objects.filter(
            parent__owner__workgroup=self.workgroup,
            parent__taxon_for_identification__isnull=False,
        ).count()


class WorkGroupInvitation(models.Model):
    invited_user = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, related_name="workgroup_invitations")
    target_workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, related_name="invitations")

    invited_by = models.ForeignKey(
        CaIDUser, on_delete=models.SET_NULL, null=True, related_name="sent_workgroup_invitations"
    )

    created_at = models.DateTimeField(auto_now_add=True)

    status = models.CharField(
        max_length=20,
        choices=[
            ("pending", "Pending"),
            ("accepted", "Accepted"),
            ("rejected", "Rejected"),
        ],
        default="pending",
    )

    responded_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        unique_together = ("invited_user", "target_workgroup")

    def __str__(self):
        return f"{self.invited_user} -> {self.target_workgroup} ({self.status})"


class Locality(models.Model):
    name = models.CharField(max_length=50)
    visible_name = models.CharField(max_length=255, blank=True, default=human_readable_hash)
    location = PlainLocationField(
        based_fields=["city"],
        zoom=7,
        null=True,
        blank=True,
    )
    preserve_exact_coordinates = models.BooleanField(default=False)
    hash = models.CharField(max_length=50, default=get_hash8)
    # If the user is deleted, then we will keep the locality but it does not
    # belong to any user which is not good.
    owner = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, blank=True)
    note = models.TextField(blank=True, default="")
    area = models.ForeignKey("Area", on_delete=models.SET_NULL, null=True, blank=True)

    def __str__(self):
        return str(self.name)

    @classmethod
    def new_for_owner(cls, owner: CaIDUser, *, name: str = ""):
        """Create an unsaved locality with the owner's workgroup precision default."""
        workgroup = owner.workgroup
        return cls(
            name=name,
            owner=owner,
            preserve_exact_coordinates=workgroup.preserve_exact_locality_coordinates_by_default if workgroup else False,
        )

    def set_location_from_str(self, location_str: str, order: int = 3):
        """Save coordinates supplied as a latitude and longitude pair."""
        if "," in location_str:
            lat, lon = location_str.split(",")
            self.set_location(lat, lon, order=order)
        else:
            logger.debug(f"Location {location_str} is not in format 'lat,lon'.")

    def set_location(self, lat: Union[float, str], lon: Union[float, str], order: int = 3):
        """Save coordinates at the configured precision and update the nearest area."""
        if self.preserve_exact_coordinates:
            lat, lon = str(lat).strip(), str(lon).strip()
        else:
            lat, lon = round(float(lat), order), round(float(lon), order)
        self.location = f"{lat},{lon}"
        self.save()
        self.set_closest_area()

    # remove and use mediafile_set
    def mediafiles(self):
        """Return mediafiles."""
        return MediaFile.objects.filter(locality=self).all()

    @property
    def cover(self):
        """Return preferred cover mediafile for the locality.

        If a dedicated `mediafile` field is introduced later, prefer it.
        Otherwise fall back to the first related mediafile.
        """
        explicit_cover = getattr(self, "mediafile", None)
        if explicit_cover is not None:
            return explicit_cover
        return self.mediafiles.first()

    def identities(self):
        """Return identities."""
        return IndividualIdentity.objects.filter(mediafile__locality=self).all()

    def set_closest_area(self):
        """Find area for the locality."""
        areas = Area.objects.all()

        if "," in str(self.location):
            lat, lon = str(self.location).split(",")
            lat = float(lat)
            lon = float(lon)

            closest_area = None
            closest_distance = 1000000
            for area in areas:
                if "," in str(area.location):
                    alat, alon = str(area.location).split(",")
                    alat = float(alat)
                    alon = float(alon)
                    distance = np.sqrt((lat - alat) ** 2 + (lon - alon) ** 2)

                    if distance < closest_distance:
                        closest_distance = distance
                        closest_area = area

            if closest_area is not None:
                self.area = closest_area
                self.save()

    def closest_localities(self, distance_threshold=0.1):
        """Find closest localities."""
        localities = Locality.objects.all()

        if "," in str(self.location):
            lat, lon = str(self.location).split(",")
            lat = float(lat)
            lon = float(lon)

            closest_localities = []
            for locality in localities:
                if "," in str(locality.location):
                    alat, alon = str(locality.location).split(",")
                    alat = float(alat)
                    alon = float(alon)
                    distance = np.sqrt((lat - alat) ** 2 + (lon - alon) ** 2)

                    if distance < distance_threshold:
                        closest_localities.append(locality)

            return closest_localities
        return []


class Area(models.Model):
    name = models.CharField(max_length=50)
    visible_name = models.CharField(max_length=255, blank=True, default=human_readable_hash)
    location = PlainLocationField(
        based_fields=["city"],
        zoom=5,
        null=True,
        blank=True,
    )
    hash = models.CharField(max_length=50, default=get_hash8)
    # If the user is deleted, then we will keep the locality but it does not
    # belong to any user which is not good.
    # owner = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, blank=True)
    note = models.TextField(blank=True, default="")

    def __str__(self):
        return str(self.name)

    # on location change, update all localities
    def save(self, *args, **kwargs):
        """Save area and update localities."""
        super(Area, self).save(*args, **kwargs)
        localities = Locality.objects.all()
        for locality in localities:
            locality.set_closest_area()

    # def mediafiles(self):
    #     """Return mediafiles."""
    #     return MediaFile.objects.filter(locality=self).all()
    #
    # def identities(self):
    #     """Return identities."""
    #     return IndividualIdentity.objects.filter(mediafile__locality=self).all()


class UploadedArchive(models.Model):
    name = models.CharField(max_length=255, blank=True, default="")
    email_import_workgroup = models.ForeignKey(WorkGroup, on_delete=models.SET_NULL, null=True, editable=False)
    email_import_month = models.DateField(null=True, editable=False)
    uploaded_at = models.DateTimeField("Uploaded at", default=datetime.now)
    archivefile = models.FileField(
        "Archive File",
        upload_to=get_zip_path_in_unique_folder,
        max_length=500,
        blank=True,
    )
    preview = models.ImageField(blank=True, null=True)
    outputdir = models.CharField(max_length=255, blank=True, default=get_output_dir)
    thumbnail = models.ImageField(upload_to=outputdir, blank=True)
    zip_file = models.FileField(upload_to=outputdir, blank=True, null=True)
    csv_file = models.FileField(upload_to=outputdir, blank=True, null=True)
    output_updated_at = models.DateTimeField("Output updated at", blank=True, null=True)
    hash = models.CharField(max_length=255, blank=True, default=get_hash)
    taxon_status = models.CharField(
        max_length=255,
        blank=True,
        choices=UA_STATUS_CHOICES,
        default="C",
    )
    status_message = models.TextField(blank=True)
    taxon_task_id = models.CharField(max_length=255, blank=True, default="")
    started_at = models.DateTimeField("Started at", blank=True, null=True)
    finished_at = models.DateTimeField("Finished at", blank=True, null=True)
    identification_status = models.CharField(
        max_length=255,
        blank=True,
        choices=UA_STATUS_CHOICES,
        default="C",
    )
    # Sends the upload's media files to the individual identification queue.
    is_for_identification = models.BooleanField(default=False)
    identification_started_at = models.DateTimeField("Started at", blank=True, null=True)
    identification_finished_at = models.DateTimeField("Finished at", blank=True, null=True)
    locality_at_upload = models.CharField(max_length=255, blank=True, default="")
    locality_at_upload_object = models.ForeignKey(Locality, on_delete=models.SET_NULL, null=True, blank=True)
    owner = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)
    contains_identities = models.BooleanField(default=False)
    contains_single_taxon = models.BooleanField(default=False)
    taxon_for_identification_at_upload = models.CharField(max_length=255, blank=True, default="")
    taxon_for_identification = models.ForeignKey(Taxon, on_delete=models.SET_NULL, null=True, blank=True)
    auto_recalculate_sequences = models.BooleanField(default=True, editable=False)
    import_finished = models.BooleanField(
        "Media Files Import Finished Correctly", default=False
    )  # TODO rename to import_finished

    earliest_captured_at = models.DateTimeField("Earliest Captured at", blank=True, null=True)
    latest_captured_at = models.DateTimeField("Latest Captured at", blank=True, null=True)
    locality_check_at = models.DateTimeField("Locality Check at", blank=True, null=True)
    mediafiles_at_upload = models.IntegerField("Media Files at Upload", default=0)
    images_at_upload = models.IntegerField("Images at Upload", default=0)
    videos_at_upload = models.IntegerField("Videos at Upload", default=0)
    files_at_upload = models.IntegerField("Files at Upload", default=0)
    import_error_spreadsheet = models.FileField(upload_to=outputdir, blank=True, null=True)
    import_log = models.TextField(blank=True, default="")
    import_mapping = models.JSONField(blank=True, default=dict)
    path_structure_regex = models.TextField(blank=True, default="")

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["email_import_workgroup", "email_import_month"], name="unique_email_upload_month"
            ),
        ]

    def save(self, *args, **kwargs):
        """Preserve source archive provenance managed by explicit transactional updates."""
        update_fields = kwargs.get("update_fields", args[3] if len(args) > 3 else None)
        if self._state.adding or update_fields is not None or "import_mapping" in self.get_deferred_fields():
            return super().save(*args, **kwargs)
        using = (
            kwargs.get("using")
            or (args[2] if len(args) > 2 else None)
            or router.db_for_write(type(self), instance=self)
        )
        with transaction.atomic(using=using):
            previous = (
                type(self)
                .objects.using(using)
                .select_for_update()
                .filter(pk=self.pk)
                .values_list("import_mapping", "archivefile")
                .first()
            )
            previous_mapping, previous_archivefile = previous or ({}, "")
            mapping = dict(self.import_mapping or {})
            for key in (
                "source_archive_deleted_paths",
                "source_archive_reviewed_retained_paths",
                "source_archive_auxiliary_files",
                "source_archive_retirement",
                "source_archive_nonregistered_paths",
                "source_archive_force_rebuild_paths",
            ):
                if key in (previous_mapping or {}):
                    mapping[key] = previous_mapping[key]
                else:
                    mapping.pop(key, None)
            self.import_mapping = mapping
            if not previous_archivefile and mapping.get("source_archive_retirement", {}).get("state") == "deleted":
                self.archivefile = ""
            return super().save(*args, **kwargs)

    def refresh_status_after_migration(self, request: Optional[object] = None):
        """Refresh possible old setup of object to 'migrated' one."""
        # couples [[old_status, new_status], ...]

        new_old_status = [
            ["Created", "C"],
            ["Failed", "F"],
            ["Taxon processing", "TAIP"],
            ["Taxon AI done", "TAID"],
            ["Taxon classification finished", "TAID"],
            ["TAAI", "TAID"],
            ["Taxons classified", "TAID"],
            ["Taxa known", "TKN"],
            ["Taxons done", "TKN"],
            ["Taxa verified", "TV"],
            ["Taxons verified", "TV"],
            ["ID processing", "IAIP"],
            ["ID AI done", "IAID"],
            ["Identification finished", "IAID"],
        ]

        applied = False
        for old_status, new_status in new_old_status:
            if self.taxon_status == old_status:
                self.taxon_status = new_status
                self.save()
                applied = True
        if not applied:
            logger.debug(f"Status {self.taxon_status} not found in refresh.")
            if request:
                messages.debug(request, f"Status {self.taxon_status} not found in refresh.")

    def next_processing_step_structure(self) -> Optional[tuple]:
        """Return suggestion for next processing step in structure."""
        if self.taxon_status == "C":
            return None
        elif self.taxon_status == "F":
            return None
        elif self.taxon_status == "TAIP":
            return None
        elif self.taxon_status == "TAID":
            return "Annotate taxa", reverse_lazy(
                "caidapp:missing_taxon_annotation_in_uploadedarchive", kwargs={"uploaded_archive_id": self.id}
            )
        elif self.taxon_status == "TKN":
            return "Verify taxa", reverse_lazy("caidapp:verify_taxa", kwargs={"uploaded_archive_id": self.id})
        elif (self.taxon_status == "TV") and (self.owner.workgroup is not None):
            return "Send to identification", reverse_lazy(
                "caidapp:select_taxon_for_identification", kwargs={"uploadedarchive_id": self.id}
            )
        else:
            return None

    def extract_locality_check_at_from_filename(self, commit=True):
        """Extract location check at from filename."""
        logger.debug(f"{self.locality_check_at=}")
        if self.locality_check_at is None:
            archive_name = Path(self.get_name()).stem
            logger.debug(f"{archive_name=}")
            # find date in archive_name {YYYY-MM-DD}
            date_match = re.search(r"\d{4}-\d{2}-\d{2}", archive_name)
            logger.debug(f"{date_match=}")

            if date_match:
                date_match = date_match.group()
                logger.debug(f"{date_match=}")
                self.locality_check_at = datetime.strptime(date_match, "%Y-%m-%d")
                if commit:
                    self.save()

    @property
    def reclassification_status(self):
        """Return the latest web prediction refresh progress on the upload detail."""
        from .services.reclassification import reclassification_status

        return reclassification_status(self.pk)

    def count_of_mediafiles(self):
        """Return number of mediafiles in the archive."""
        if self.taxon_status in (
            "C",
            "TAIP",
            # "TAID"
        ):
            return self.mediafiles_at_upload
        if hasattr(self, "_card_counts"):
            return self._card_counts.get("mediafiles", 0)
        return MediaFile.objects.filter(parent=self).count()

    def count_of_representative_mediafiles(self):
        """Return number of representative mediafiles in the archive."""
        return MediaFile.objects.filter(parent=self, observations__identity_is_representative=True).distinct().count()

    def count_of_mediafiles_with_taxon_for_identification(self):
        """Return number of mediafiles with taxon for identification in the archive."""
        if self.taxon_for_identification is None:
            return None
        if hasattr(self, "_card_counts"):
            return self._card_counts.get("identification_taxon", 0)
        return (
            MediaFile.objects.filter(parent=self, observations__taxon=self.taxon_for_identification).distinct().count()
        )

    @transaction.atomic
    def update_location_in_mediafiles(self, location: Union[str, Locality]):
        """Update location in mediafiles."""
        if isinstance(location, str):
            location = get_locality(self.owner, location)
        mediafiles = MediaFile.objects.filter(parent=self)
        for mediafile in mediafiles:
            mediafile.locality = location
            mediafile.save(update_fields=["locality"])
        self.locality_at_upload_object = location
        self.locality_at_upload = location.name if location else ""
        self.save(update_fields=["locality_at_upload_object", "locality_at_upload"])

    def localities(self):
        """Return unique localities used by media files in this upload."""
        if hasattr(self, "_card_localities"):
            return self._card_localities
        localities = Locality.objects.filter(mediafiles__parent=self).distinct().order_by("name")
        if localities.exists():
            return localities
        if self.locality_at_upload_object_id:
            return Locality.objects.filter(id=self.locality_at_upload_object_id)
        return Locality.objects.none()

    @property
    def locality(self) -> Optional[Locality]:
        """Compatibility accessor returning the first locality in the upload."""
        if hasattr(self, "_card_localities"):
            return next(iter(self._card_localities), None)
        return self.localities().first()

    @property
    def localities_display(self) -> Optional[str]:
        """Return comma-separated locality names for templates and debugging."""
        localities = list(self.localities())
        if not localities:
            return None
        return ", ".join(locality.name for locality in localities)

    def earliest_captured_taxon(self):
        """Return earliest captured taxon in the archive."""
        mediafile = MediaFile.objects.filter(parent=self).order_by("captured_at").first()
        return mediafile.taxon_from_observations if mediafile else None

    def latest_captured_taxon(self):
        """Return latest captured taxon in the archive."""
        mediafile = MediaFile.objects.filter(parent=self).order_by("-captured_at").first()
        return mediafile.taxon_from_observations if mediafile else None

    def update_earliest_and_latest_captured_at(self):
        """Update the earliest and latest captured at in the archive based on media files."""
        mediafiles = MediaFile.objects.filter(parent=self)
        earliest_captured_at = None
        latest_captured_at = None
        for mediafile in mediafiles:
            if mediafile.captured_at is not None:
                if earliest_captured_at is None or mediafile.captured_at < earliest_captured_at:
                    earliest_captured_at = mediafile.captured_at
                if latest_captured_at is None or mediafile.captured_at > latest_captured_at:
                    latest_captured_at = mediafile.captured_at
        # logger.debug(f"{earliest_captured_at=}, {latest_captured_at=}")
        self.earliest_captured_at = earliest_captured_at
        self.latest_captured_at = latest_captured_at
        self.save()

    def get_name(self):
        """Return name of the archive."""
        retirement = (self.import_mapping or {}).get("source_archive_retirement", {})
        archive_name = self.archivefile.name or retirement.get("original_name")
        return Path(archive_name).name if archive_name else self.name or f"Upload {self.pk or ''}".strip()

    @property
    def source_archive_available(self):
        """Return whether the original upload ZIP is still available on disk."""
        try:
            return bool(self.archivefile and Path(self.archivefile.path).is_file())
        except (OSError, SuspiciousFileOperation, ValueError):
            return False

    def __str__(self):
        if self.name:
            return str(self.name)
        else:
            return Path(self.get_name()).stem

    def taxons_are_verified(self):
        """Return True if all taxons are verified."""
        return not AnimalObservation.objects.filter(mediafile__parent=self, taxon_verified=False).exists()

    def mediafiles_with_missing_taxon(self, **kwargs):
        """Return media files with missing taxon."""
        return get_mediafiles_with_missing_taxon(self.owner, uploadedarchive=self, **kwargs)

    def count_of_mediafiles_with_missing_taxon(self):
        """Return number of media files with missing taxon."""
        if hasattr(self, "_card_counts"):
            return self._card_counts.get("missing", 0)
        return self.mediafiles_with_missing_taxon().count()

    def count_of_mediafiles_with_taxon(self):
        """Return number of media files with taxon."""
        return self.count_of_mediafiles() - self.count_of_mediafiles_with_missing_taxon()

    def percents_of_mediafiles_with_taxon(self) -> float:
        """Return percents of media files with taxon."""
        if self.count_of_mediafiles() == 0:
            return 0
        return (
            100
            * (self.count_of_mediafiles() - self.count_of_mediafiles_with_missing_taxon())
            / self.count_of_mediafiles()
        )

    def count_of_mediafiles_with_verified_taxon(self):
        """Return number of media files with verified taxon."""
        return (
            self.mediafile_set.filter(observations__isnull=False)
            .exclude(observations__taxon_verified=False)
            .distinct()
            .count()
        )

    def count_of_mediafiles_with_unverified_taxon(self):
        """Return number of media files with unverified taxon."""
        if hasattr(self, "_card_counts"):
            return self._card_counts.get("unverified", 0)
        return self.mediafile_set.filter(observations__taxon_verified=False).distinct().count()

    def percents_of_mediafiles_with_verified_taxon(self) -> float:
        """Return percents of media files with verified taxon."""
        if self.count_of_mediafiles() == 0:
            return 0
        return 100 * self.count_of_mediafiles_with_verified_taxon() / self.count_of_mediafiles()

    def has_all_taxons(self):
        """Return True if all media files have taxon."""
        return self.count_of_mediafiles_with_missing_taxon() == 0

    def count_of_identities(self):
        """Return number of unique identities in the archive."""
        if hasattr(self, "_card_counts"):
            return self._card_counts.get("identities", 0)
        return IndividualIdentity.objects.filter(animalobservation__mediafile__parent=self).distinct().count()

    def count_of_taxons(self):
        """Return number of unique taxons in the archive."""
        return (
            AnimalObservation.objects.filter(mediafile__parent=self, taxon__isnull=False)
            .values("taxon_id")
            .distinct()
            .count()
        )

    def number_of_media_files_in_archive(self) -> dict:
        """Return number of media files in the archive and update UploadedArchive."""
        if not self.source_archive_available:
            if not self.import_finished:
                raise ValidationError("The source ZIP is unavailable for this unfinished upload.")
            if self.files_at_upload or self.images_at_upload or self.videos_at_upload:
                return {
                    "file_count": self.files_at_upload,
                    "image_count": self.images_at_upload,
                    "video_count": self.videos_at_upload,
                }
            # The original ZIP counts cannot be reconstructed if they were never recorded.
            # Use the registered media for estimates without altering historical upload counters.
            counts = dict(
                self.mediafile_set.order_by()
                .values("media_type")
                .annotate(total=Count("pk"))
                .values_list("media_type", "total")
            )
            return {
                "file_count": sum(counts.values()),
                "image_count": counts.get("image", 0),
                "video_count": counts.get("video", 0),
            }
        counts = fs_data.count_files_in_archive(self.archivefile.path)
        if self.files_at_upload != counts["file_count"]:
            self.images_at_upload = counts["image_count"]
            self.videos_at_upload = counts["video_count"]
            self.files_at_upload = counts["file_count"]
            self.mediafiles_at_upload = self.images_at_upload + self.videos_at_upload
            self.save()
        return counts

    def _review_status(self):
        if self.taxon_status not in ("TV", "TKN", "TAID"):
            return self.taxon_status
        if self.count_of_mediafiles_with_missing_taxon():
            return "TAID"
        return "TKN" if self.count_of_mediafiles_with_unverified_taxon() else "TV"

    def update_status(self):
        """Use cached counts only to skip unchanged upload cards."""
        if hasattr(self, "_card_counts") and self._review_status() == self.taxon_status:
            return
        with transaction.atomic():
            locked = type(self).objects.select_for_update(no_key=True).get(pk=self.pk)
            locked._save_review_status()
            self.taxon_status = locked.taxon_status
            self.status_message = locked.status_message

    def _save_review_status(self):
        """Count after locking so concurrent decisions in the same upload are visible."""
        status = self._review_status()
        if status in UA_STATUS_CHOICES_DICT:
            if status != self.taxon_status:
                logger.debug(f"Status of {self} is changed: {self.taxon_status} -> {status}")
                self.taxon_status = status
                self.save(update_fields=["taxon_status"])
        else:
            status_message = f"Unknown status '{status}'. Prev. message: " + str(self.status_message)
            logger.warning(f"Status of {self} is unknown: {status}, status_message: {self.status_message}")
            status = "U"
            self.status_message = status_message
            self.taxon_status = status
            self.save()

    def get_identification_status(self) -> dict:
        """Describe import and matching progress for identification archives."""
        if self.taxon_status in {"C", "TAIP", "F"}:
            return self.get_status()

        status = self.identification_status
        if status == "C" and self.import_finished:
            label, style = "Imported", "secondary"
        else:
            label, style = {
                "IR": ("Ready for identification", "primary"),
                "IAIP": ("Identifying", "primary"),
                "IAID": ("AI matching complete", "success"),
                "ID": ("Identified", "success"),
                "F": ("Identification failed", "danger"),
                "U": ("Unknown", "warning"),
            }.get(status, (UA_STATUS_CHOICES_DICT.get(status, "Unknown"), "secondary"))
        return {"status": label, "status_message": self.processing_status_message, "status_style": style}

    def get_status(self) -> dict:
        """Return short status message, long message and color-style for the status."""
        # find 'F' in self.STATUS_CHOICES[]
        status = self.taxon_status
        status_message = self.processing_status_message
        status_style = "dark"
        if self.taxon_status == "TAID":  # "Taxons classified":
            status_style = "secondary"
        elif self.taxon_status == "F":
            status_style = "danger"

        if status == "TKN":
            status_message = "All media files have taxon."
            status_style = "primary"
        if self.taxon_status == "TV":
            status_message = "All taxons are verified."
            status_style = "success"
        if self.taxon_status == "U":
            status_style = "warning"

        status = UA_STATUS_CHOICES_DICT.get(status, "Unknown")

        return dict(
            status=status,
            status_message=status_message,
            status_style=status_style,
        )

    @property
    def processing_status_message(self):
        """Return the public status text while an upload is processing."""
        if self.taxon_status == "TAIP" and self.status_message.startswith("Processing will be done "):
            return "Processing upload"
        return self.status_message

    def make_sequences(self):
        """Recalculate sequences from current capture times and localities."""
        from .services.sequences import recalculate_upload_sequences

        return recalculate_upload_sequences(self.pk)

    @property
    def metadata_csv_url(self):
        """Return URL to metadata CSV file."""
        # relativní cesta vzhledem k MEDIA_ROOT
        rel_path = (Path(self.outputdir) / "metadata.csv").relative_to(settings.MEDIA_ROOT)
        return f"{settings.MEDIA_URL}{rel_path}".replace("\\", "/")


class IndividualIdentity(models.Model):
    PARENT_FIELDS = ("mother", "father")
    SEX_CHOICES = (
        ("M", "Male"),
        ("F", "Female"),
        ("U", "Unknown"),
    )
    COAT_TYPE_CHOICES = (
        ("S", "Spotted"),
        ("M", "Marble"),
        ("N", "Unspotted"),
        ("U", "Unknown"),
    )
    name = models.CharField(max_length=100)
    id_worker = models.IntegerField(null=True, blank=True)
    owner_workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    updated_by = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)
    sex = models.CharField(max_length=2, choices=SEX_CHOICES, default="U")
    coat_type = models.CharField(max_length=2, choices=COAT_TYPE_CHOICES, default="U")
    note = models.TextField(blank=True)
    code = models.CharField(max_length=50, blank=True, null=True)
    juv_code = models.CharField("Juv. Code", max_length=50, null=True, blank=True)
    hash = models.CharField(max_length=50, blank=True)
    birth_date = models.DateField("Birth date", blank=True, null=True)
    death_date = models.DateField("Death date", blank=True, null=True)
    mother = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL, related_name="maternal_offspring"
    )
    father = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL, related_name="paternal_offspring"
    )

    @classmethod
    def ancestry_includes(cls, parent_ids, identity_ids):
        """Check whether any starting identity or ancestor is in identity_ids."""
        pending = set(parent_ids) - {None}
        visited = set()
        while pending and identity_ids:
            if pending.intersection(identity_ids):
                return True
            visited.update(pending)
            pending = {
                pk
                for parents in cls.objects.filter(pk__in=pending).values_list("mother_id", "father_id")
                for pk in parents
                if pk is not None and pk not in visited
            }
        return False

    def clean(self):
        """Validate the pedigree for identity forms and spreadsheet updates."""
        super().clean()
        errors = {}
        parents = {"mother": self.mother_id, "father": self.father_id}
        identities = type(self).objects.filter(owner_workgroup_id=self.owner_workgroup_id)
        available = set(identities.filter(pk__in=set(parents.values()) - {None}).values_list("pk", flat=True))
        for field, pk in parents.items():
            if pk is None:
                continue
            if self.owner_workgroup_id is None or pk not in available:
                errors[field] = "Choose a parent from the same workgroup."
            elif self.pk is not None and self.ancestry_includes([pk], {self.pk}):
                errors[field] = "This parent would create a cycle in the pedigree."
        if self.mother_id is not None and self.mother_id == self.father_id:
            errors["father"] = "Choose different identities for the mother and father."
        if errors:
            raise ValidationError(errors)

    def observation_mediafiles(self):
        """Return distinct mediafiles linked through observation identities."""
        return MediaFile.objects.filter(observations__identity=self).distinct()

    # remove mediefiles and use mediafile_set
    def mediafiles(self):
        """Return mediafiles."""
        return self.observation_mediafiles()

    def cover_mediafile(self):
        """Return representative mediafile when available, otherwise any linked mediafile."""
        representative = (
            MediaFile.objects.filter(
                observations__identity=self,
                observations__identity_is_representative=True,
            )
            .order_by("-captured_at", "-id")
            .distinct()
            .first()
        )
        if representative is not None:
            return representative
        return self.observation_mediafiles().order_by("-captured_at", "-id").first()

    def last_seen(self):
        """Return last seen date."""
        last = self.observation_mediafiles().order_by("-captured_at", "-id").first()
        return last.captured_at if last else None

    def count_of_representative_mediafiles(self):
        """Return number of representative media files."""
        return (
            MediaFile.objects.filter(
                observations__identity=self,
                observations__identity_is_representative=True,
            )
            .distinct()
            .count()
        )

    def count_of_mediafiles(self):
        """Return number of media files."""
        return self.observation_mediafiles().count()

    def count_of_localities(self):
        """Return number of localities."""
        return self.observation_mediafiles().values("locality").distinct().count()

    def localities(self):
        """Return localities ordered by count of media files."""
        return (
            Locality.objects.filter(mediafiles__observations__identity=self)
            .annotate(count=Count("mediafiles", filter=Q(mediafiles__observations__identity=self), distinct=True))
            .order_by("-count", "name")
            .distinct()
        )

    def __str__(self):
        return str(self.name)

    def save(self, *args, **kwargs):
        """Save object."""
        if not self.hash:
            self.hash = get_hash8()
        super().save(*args, **kwargs)

    def get_sex_display(self):
        """Return human readable sex."""
        return dict(self.SEX_CHOICES).get(self.sex, "Unknown")

    def get_coat_type_display(self):
        """Return human readable coat type."""
        return dict(self.COAT_TYPE_CHOICES).get(self.coat_type, "Unknown")

    def suggested_code_from_name(self):
        """Find code in identity name.

        The code is extracted using the regex configured on the owning workgroup.
        """
        pattern = DEFAULT_IDENTITY_CODE_REGEX
        if self.owner_workgroup is not None:
            pattern = self.owner_workgroup.get_identity_code_regex()

        code = None
        code_match = re.search(pattern, self.name or "")
        if code_match:
            code = code_match.group()
        return code

    def suggested_name_without_code(self):
        """Return name without code."""
        code = self.suggested_code_from_name()
        name = None
        if code:
            name = self.name.replace(code, "").strip()
        return name

    def identity_code_suggestion(self):
        """Return the proposed code and name when applying it would change this identity."""
        code = self.suggested_code_from_name()
        if not code or len(code) > self._meta.get_field("code").max_length:
            return None
        name = self.name.replace(code, "").strip() or self.name
        if (code, name) == (self.code, self.name):
            return None
        return code, name


class Sequence(models.Model):
    uploaded_archive = models.ForeignKey(UploadedArchive, on_delete=models.CASCADE, null=True)
    local_id = models.IntegerField(null=True, blank=True)

    @property
    def individuals_summary(self):
        """Summarize recorded individuals without treating video bboxes as simultaneous."""
        from .services.individual_summary import summarize_individuals

        return summarize_individuals(
            (mediafile.media_type, mediafile.observations.all()) for mediafile in self.mediafile_set.all()
        )

    @property
    def taxons(self):
        """Return unique taxons aggregated from all observations in the sequence."""
        return _unique_sorted_model_objects(
            observation.taxon for mediafile in self.mediafile_set.all() for observation in mediafile.observations.all()
        )

    @property
    def identities(self):
        """Return unique identities aggregated from all observations in the sequence."""
        return _unique_sorted_model_objects(
            observation.identity
            for mediafile in self.mediafile_set.all()
            for observation in mediafile.observations.all()
        )

    @property
    def taxons_display(self) -> Optional[str]:
        """Return human-readable taxon list aggregated from observations in the sequence."""
        return _join_model_names(self.taxons)

    @property
    def identities_display(self) -> Optional[str]:
        """Return human-readable identity list aggregated from observations in the sequence."""
        return _join_model_names(self.identities)

    @property
    def captured_at_start(self):
        """Return earliest capture time in the sequence."""
        mediafiles = [mediafile for mediafile in self.mediafile_set.all() if mediafile.captured_at is not None]
        if not mediafiles:
            return None
        return min(mediafile.captured_at for mediafile in mediafiles)

    @property
    def captured_at_end(self):
        """Return latest capture time in the sequence."""
        mediafiles = [mediafile for mediafile in self.mediafile_set.all() if mediafile.captured_at is not None]
        if not mediafiles:
            return None
        return max(mediafile.captured_at for mediafile in mediafiles)


class BBoxSequence(models.Model):
    local_id = models.IntegerField(null=True, blank=True)


class WorkgroupAccessQuerySet(models.QuerySet):
    def for_user(self, caiduser: CaIDUser, owner_path: str):
        """Filter queryset for user based on workgroup access or ownership."""
        if caiduser.workgroup:
            return self.filter(**{f"{owner_path}__workgroup": caiduser.workgroup})
        return self.filter(**{owner_path: caiduser})


class MediaFileManager(models.Manager):
    def card_candidates(self):
        """Keep cover selection consistent for individual and batched previews."""
        return self.filter(
            Q(static_thumbnail__gt="")
            | Q(image_file__gt="")
            | Q(media_type__in=["image", "video"], thumbnail__gt="")
            | Q(media_type="image", preview__gt="")
        ).order_by("pk")

    def first_card_image(self):
        """Find a displayable preview among the related media files."""
        candidate = self.card_candidates().only(*self.card_fields).first()
        return candidate.card_image if candidate else None

    card_fields = ("media_type", "static_thumbnail", "thumbnail", "preview", "image_file")

    def load_collection_previews(self, collections):
        """Load only the chosen thumbnails, never all files in a collection."""
        covers = self.only(*self.card_fields).in_bulk({item.preview_id for item in collections if item.preview_id})
        for item in collections:
            cover = covers.get(item.preview_id)
            item.collection_preview = cover.card_image if cover else None

    def get_queryset(self):
        """Return queryset with workgroup access filtering."""
        return WorkgroupAccessQuerySet(self.model, using=self._db)

    def for_user(self, caiduser: CaIDUser):
        """Filter media files for user based on workgroup access or ownership."""
        return self.get_queryset().for_user(caiduser, "parent__owner")


class MediaFile(models.Model):
    # ORIENTATION_CHOICES = (
    #     ("L", "Left"),
    #     ("R", "Right"),
    #     ("F", "Front"),
    #     ("B", "Back"),
    #     ("N", "None"),
    #     ("U", "Unknown"),
    # )
    objects = MediaFileManager()
    file_sha256 = models.CharField(max_length=64, blank=True, default="", db_index=True, editable=False)
    pixel_sha256 = models.CharField(max_length=64, blank=True, default="", db_index=True, editable=False)
    reference_sha256 = models.CharField(max_length=64, blank=True, default="", db_index=True, editable=False)
    hash_version = models.CharField(max_length=32, blank=True, default="", editable=False)
    hash_status = models.CharField(max_length=16, blank=True, default="", editable=False)
    hash_revision = models.PositiveIntegerField(default=0, editable=False)
    hash_details = models.JSONField(default=dict, editable=False)
    hash_message = models.TextField(blank=True, default="", editable=False)
    hash_computed_at = models.DateTimeField(null=True, blank=True, editable=False)
    MEDIA_TYPE_CHOICES = (
        ("image", "Image"),
        ("video", "Video"),
    )
    parent = models.ForeignKey(UploadedArchive, on_delete=models.CASCADE, null=True)
    locality = models.ForeignKey(
        Locality,
        blank=True,
        null=True,
        on_delete=models.SET_NULL,
        related_name="mediafiles",
    )
    location = PlainLocationField(
        zoom=7,
        null=True,
        blank=True,
    )
    captured_at = models.DateTimeField("Captured at", blank=True, null=True)
    mediafile = models.FileField(
        "Media File",
        blank=True,
        null=True,
        max_length=500,
    )
    # image representation of mediafile (orig file for images, single frame for videos
    image_file = models.FileField(
        "Image File",
        blank=True,
        null=True,
        max_length=500,
    )
    thumbnail = models.ImageField(blank=True, null=True, max_length=500)
    static_thumbnail = models.ImageField(blank=True, null=True, max_length=500)
    preview = models.ImageField(blank=True, null=True, max_length=500)  # 1200 x 800 px preview
    updated_by = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, blank=True)
    updated_at = models.DateTimeField("Updated at", blank=True, null=True)
    metadata_json = models.JSONField(blank=True, null=True)
    media_type = models.CharField(
        max_length=255,
        blank=True,
        default="image",
        choices=MEDIA_TYPE_CHOICES,
    )
    original_filename = models.CharField(max_length=512, blank=True, default="")
    original_file = models.CharField(blank=True, default="", max_length=4096, editable=False)
    added_directory = models.CharField(max_length=40, null=True, blank=True, editable=False)
    addition_key = models.CharField(max_length=255, null=True, blank=True, editable=False)

    sequence = models.ForeignKey(Sequence, on_delete=models.SET_NULL, null=True, blank=True)
    note = models.TextField(blank=True, default="")
    media_file_corrupted = models.BooleanField("Media file corrupted", default=False)
    used_for_init_identification = models.BooleanField("Used for init identification", default=False)

    class Meta:
        ordering = ["captured_at", "id"]
        indexes = [models.Index(fields=["sequence", "captured_at", "id"], name="media_sequence_time_idx")]
        constraints = [
            models.UniqueConstraint(fields=["parent", "added_directory"], name="unique_added_media_directory"),
            models.UniqueConstraint(fields=["parent", "addition_key"], name="unique_media_addition_key"),
        ]

    def save(self, *args, **kwargs):
        """Keep note mentions synchronized when the note changes."""
        from .services.note_mentions import save_mediafile

        return save_mediafile(self, super().save, args, kwargs)

    def __str__(self):
        return str(self.original_filename)

    @property
    def effective_location(self):
        """Return explicit mediafile location or fallback to locality location."""
        if self.location:
            return self.location
        if self.locality and self.locality.location:
            return self.locality.location
        return None

    @property
    def effective_location_source(self) -> Optional[str]:
        """Return source of effective location."""
        if self.location:
            return "mediafile"
        if self.locality and self.locality.location:
            return "locality"
        return None

    def extract_original_filename(self, commit=True):
        """Extract original filename from metadata_json or mediafile."""
        if self.metadata_json:
            if "original_path" in self.metadata_json:
                self.original_filename = Path(self.metadata_json["original_path"]).name
                if commit:
                    self.save()
                return self.original_filename
        self.original_filename = Path(self.mediafile.name).name
        if commit:
            self.save()
        return self.original_filename

    def get_static_thumbnail(self, force: bool = True, width: int = 400) -> models.ImageField:
        """Return static thumbnail for mediafile."""
        logger.debug(f"Getting static thumbnail for {self.mediafile.name=}")

        if self.static_thumbnail:
            return self.static_thumbnail
        else:
            logger.debug(f"static_thumbnail Does not exist for {self.mediafile.name=}")
            return None

    @property
    def card_image(self):
        """Return a small, static image suitable for cards and bbox overlays."""
        candidates = [self.static_thumbnail]
        if self.media_type == "image":
            candidates.extend([self.thumbnail, self.preview])
        candidates.append(self.image_file)
        if self.media_type == "video":
            candidates.append(self.thumbnail)
        return next((candidate for candidate in candidates if candidate and candidate.name), None)

    @property
    def motion_thumbnail(self):
        """Return the optional animated card preview for a video."""
        if self.media_type == "video" and self.thumbnail and self.thumbnail.name:
            return self.thumbnail
        return None

    def is_preidentified(self):
        """Return whether the media file has an observation awaiting identity review."""
        if hasattr(self, "_is_preidentified"):
            return self._is_preidentified
        if self.parent_id is None:
            return False
        return (
            get_pending_identification_reviews(self.parent.owner.workgroup).filter(observation__mediafile=self).exists()
        )

    @property
    def taxons(self):
        """Return list of taxons from observations."""
        taxons = _unique_sorted_model_objects(obs.taxon for obs in self.observations.all())
        if len(taxons) == 0:
            return None
        else:
            return taxons

    @property
    def identities(self):
        """Return unique identities from observations."""
        identities = _unique_sorted_model_objects(obs.identity for obs in self.observations.all())
        if len(identities) == 0:
            return None
        else:
            return identities

    @property
    def taxons_display(self) -> Optional[str]:
        """Return human-readable taxon list from observations."""
        return _join_model_names(self.taxons)

    @property
    def identities_display(self) -> Optional[str]:
        """Return human-readable identity list from observations."""
        return _join_model_names(self.identities)

    @property
    def taxon_from_observations(self):
        """Return taxon from observations."""
        taxons = set()
        for obs in self.observations.all():
            if obs.taxon is not None:
                taxons.add(obs.taxon)
        if len(taxons) == 1:
            return taxons.pop()
        elif len(taxons) > 1:
            return get_taxon("Mixed")
        return None

    @property
    def identity_from_observations(self):
        """Return identity from observations."""
        identities = set()
        for obs in self.observations.all():
            if obs.identity is not None:
                identities.add(obs.identity)
        if len(identities) == 1:
            return identities.pop()
        return None

    @property
    def is_verified_from_observations(self):
        """Return True if taxon is verified from observations."""
        for obs in self.observations.all():
            if obs.taxon_verified is False:
                return False
        return True

    def is_for_suggestion(self):
        """Return True when at least one observation has an unconfirmed taxon prediction."""
        for observation in self.observations.all():
            if observation.predicted_taxon is None:
                continue
            if (
                observation.taxon is None
                or observation.taxon.name == TAXON_NOT_CLASSIFIED
                or (observation.taxon.name == "Animalia" and not observation.taxon_verified)
            ):
                return True
        return False

    def is_consistent_with_uploaded_archive_taxon_for_identification(self) -> bool:
        """Return True if mediafile is consistent with uploaded archive taxo for identification."""
        taxons = self.taxons
        return bool(taxons) and all(taxon == self.parent.taxon_for_identification for taxon in taxons)

    def make_thumbnail_for_mediafile_if_necessary(
        self,
        # mediafile: MediaFile,
        thumbnail_width: int = 400,
        preview_width: int = 1200,
        force=False,
    ):
        """Make small image representing the upload."""
        # logger.debug("Making thumbnail for mediafile")
        # mediafile = image or video
        # image_file = static image created from mediafile

        # preview: image or video in mp4 format with a bit smaller size than the original
        # thumbnail: small image with fixed size, or GIF (stored in webP)
        # static_preview: image with fixed size
        mediafile_path = Path(settings.MEDIA_ROOT) / self.mediafile.name
        if self.parent is None:
            logger.error(f"Mediafile {self.id} has no parent.")
            return
        output_dir = Path(settings.MEDIA_ROOT) / self.parent.outputdir
        preview_abs_pth = output_dir / "previews" / Path(self.mediafile.name).name
        thumbnail_abs_pth = output_dir / "thumbnails" / Path(self.mediafile.name).name
        thumbnail_abs_pth = thumbnail_abs_pth.with_suffix(".webp")
        static_thumbnail_abs_pth = output_dir / "static_thumbnails" / Path(self.mediafile.name).name
        static_thumbnail_abs_pth = static_thumbnail_abs_pth.with_suffix(".webp")

        if self.media_type == "video":
            preview_abs_pth = preview_abs_pth.with_suffix(".mp4")
            # thumbnail_abs_pth = thumbnail_abs_pth.with_suffix(".gif")
        else:
            preview_abs_pth = preview_abs_pth.with_suffix(".webp")

        preview_rel_pth = os.path.relpath(preview_abs_pth, settings.MEDIA_ROOT).replace("\\", "/")
        thumbnail_rel_pth = os.path.relpath(thumbnail_abs_pth, settings.MEDIA_ROOT).replace("\\", "/")
        static_thumbnail_rel_pth = os.path.relpath(static_thumbnail_abs_pth, settings.MEDIA_ROOT).replace("\\", "/")

        if (not self.preview) or (not self.preview.name) or (not preview_abs_pth.exists()) or force:
            if not force:
                logger.debug(f"preview does not exist for {self.mediafile.name=}")
            if preview_abs_pth.exists() and not force:
                self.preview = str(preview_rel_pth)
                self.save(update_fields=["preview"])
            else:
                preview_abs_pth.parent.mkdir(exist_ok=True, parents=True)
                # logger.debug(f"Creating preview for {preview_rel_pth}")
                if self.media_type == "video":
                    convert_to_mp4(mediafile_path, preview_abs_pth)
                else:
                    fs_data.make_thumbnail_from_file(mediafile_path, preview_abs_pth, width=preview_width)
                self.preview = str(preview_rel_pth)
                self.save(update_fields=["preview"])

        if (not self.thumbnail) or (not self.thumbnail.name) or (not thumbnail_abs_pth.exists()) or force:
            if not force:
                logger.debug(f"thumbnail does not exist for {self.mediafile.name=}")
            if thumbnail_abs_pth.exists() and not force:
                self.thumbnail = str(thumbnail_rel_pth)
                self.save(update_fields=["thumbnail"])
            else:
                thumbnail_abs_pth.parent.mkdir(exist_ok=True, parents=True)
                if self.media_type == "video":
                    fs_data.make_gif_from_video_file(mediafile_path, thumbnail_abs_pth, width=thumbnail_width)
                else:
                    fs_data.make_thumbnail_from_file(mediafile_path, thumbnail_abs_pth, width=thumbnail_width)
                self.thumbnail = str(thumbnail_rel_pth)
                self.save(update_fields=["thumbnail"])

        if (
            (not self.static_thumbnail)
            or (not self.static_thumbnail.name)
            or (not static_thumbnail_abs_pth.exists())
            or force
        ):
            if not force:
                logger.debug(f"static_thumbnail does not exist for {self.mediafile.name=}")
            if static_thumbnail_abs_pth.exists() and not force:
                self.static_thumbnail = str(static_thumbnail_rel_pth)
                self.save(update_fields=["static_thumbnail"])
            else:
                static_source_path = mediafile_path
                if self.image_file and self.image_file.name:
                    image_file_path = Path(settings.MEDIA_ROOT) / self.image_file.name
                    if image_file_path.exists():
                        static_source_path = image_file_path
                fs_data.make_thumbnail_from_file(static_source_path, static_thumbnail_abs_pth, width=thumbnail_width)
                self.static_thumbnail = str(static_thumbnail_rel_pth)
                self.save(update_fields=["static_thumbnail"])
            # self.get_static_thumbnail(force=force)

    @property
    def first_observation(self) -> Optional["AnimalObservation"]:
        """Return the first AnimalObservation related to this MediaFile."""
        obs = self.observations.first()
        if obs:
            return obs
        return None

    @property
    def first_observation_get_or_create(self) -> "AnimalObservation":
        """Return the first AnimalObservation related to this MediaFile, or create one if none exists."""
        obs = self.observations.order_by("id").first()
        if obs is not None:
            return obs
        return AnimalObservation.objects.create(mediafile=self, is_no_detection_placeholder=True)

    def mediafile_variant_url(self, variant: str = "images") -> str:
        """Get mediafile variant URL."""
        # relative path to MEDIA_ROOT
        rel_path = Path(self.parent.outputdir).relative_to(settings.MEDIA_ROOT)
        rel_path = rel_path / variant / Path(self.mediafile.name).name
        return f"{settings.MEDIA_URL}{rel_path}".replace("\\", "/")

    @property
    def detection_url(self):
        """Get detection image URL."""
        return self.mediafile_variant_url("detection_images")

    @property
    def thumbnail_url(self):
        """Get thumbnail URL."""
        return self.thumbnail.url if self.thumbnail and self.thumbnail.name else ""

    @property
    def static_thumbnail_url(self):
        """Get static thumbnail URL."""
        return self.static_thumbnail.url if self.static_thumbnail and self.static_thumbnail.name else ""

    @property
    def preview_url(self):
        """Get preview URL."""
        return self.preview.url if self.preview and self.preview.name else ""


class MediaFileNoteMention(models.Model):
    """A resolved code in a media file note, including former codes."""

    mediafile = models.ForeignKey(MediaFile, on_delete=models.CASCADE, related_name="note_mentions")
    code = models.CharField(max_length=255)
    identity = models.ForeignKey(IndividualIdentity, on_delete=models.SET_NULL, null=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["mediafile", "code"], name="unique_mediafile_note_code"),
        ]


class TaskRun(models.Model):
    """Durable application outcome, independent of transient Celery results."""

    uuid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    kind = models.CharField(max_length=40, default="embedding")
    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    requested_by = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, blank=True)
    trigger = models.CharField(max_length=16, default="manual")
    request_key = models.CharField(max_length=100, unique=True, null=True, blank=True)
    status = models.CharField(max_length=20, default="preparing", db_index=True)
    message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)
    prepare_task_id = models.CharField(max_length=255, blank=True)
    compute_task_id = models.CharField(max_length=255, blank=True)
    store_task_id = models.CharField(max_length=255, blank=True)
    manifest_path = models.TextField(blank=True)
    model_snapshot = models.JSONField(default=dict)
    result = models.JSONField(default=dict)


class NoteMentionReviewItem(models.Model):
    """Snapshot used for one media file in a note mention review."""

    run = models.ForeignKey(TaskRun, on_delete=models.CASCADE, related_name="note_review_items")
    mediafile = models.ForeignKey(MediaFile, on_delete=models.CASCADE)
    original = models.TextField()
    proposed = models.TextField()
    candidates = models.JSONField(default=list)
    code_matches = models.JSONField(default=dict)
    pending_codes = models.BooleanField(default=False)
    reviewed = models.BooleanField(default=False)


class ExportArtifact(models.Model):
    """Private downloadable result whose lifetime is independent of task history."""

    run = models.OneToOneField(TaskRun, on_delete=models.CASCADE, related_name="artifact")
    path = models.TextField()
    filename = models.CharField(max_length=255)
    size = models.PositiveBigIntegerField(default=0)
    expires_at = models.DateTimeField(null=True, blank=True)


class EmbeddingRunItem(models.Model):
    """Keep the requested scope even when the underlying observation is removed."""

    run = models.ForeignKey(TaskRun, on_delete=models.CASCADE, related_name="items")
    observation = models.ForeignKey("AnimalObservation", on_delete=models.SET_NULL, null=True)
    observation_id_snapshot = models.PositiveBigIntegerField()
    mediafile_id_snapshot = models.PositiveBigIntegerField()
    input_fingerprint = models.CharField(max_length=64, blank=True)
    input_specification = models.JSONField(default=dict)
    status = models.CharField(max_length=20, default="pending")
    message = models.TextField(blank=True)
    embedding = models.ForeignKey("ObservationEmbedding", on_delete=models.SET_NULL, null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["run", "observation_id_snapshot"], name="unique_embedding_run_item")
        ]


class ObservationEmbeddingSchedule(models.Model):
    """The pending timer and feature reset generation for a workgroup."""

    workgroup = models.OneToOneField(WorkGroup, on_delete=models.CASCADE, primary_key=True)
    task_id = models.CharField(max_length=255, null=True, blank=True)
    eta = models.DateTimeField(null=True, blank=True)
    generation = models.PositiveBigIntegerField(default=0)


class EmbeddingProfile(models.Model):
    """Immutable, content-addressed specification of one embedding space."""

    uuid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    fingerprint = models.CharField(max_length=64, unique=True, editable=False)
    specification = models.JSONField()
    dimension = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    def save(self, *args, **kwargs):
        """Reject profile edits so historical vectors keep their meaning."""
        fingerprint = hashlib.sha256(
            json.dumps(self.specification, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        if self.dimension <= 0 or self.specification.get("dimension") != self.dimension:
            raise ValidationError("Embedding profile dimension must match its specification.")
        if self.pk:
            old = type(self).objects.get(pk=self.pk)
            if old.specification != self.specification or old.dimension != self.dimension or old.uuid != self.uuid:
                raise ValidationError("Embedding profiles are immutable; create a new profile.")
        self.fingerprint = fingerprint
        super().save(*args, **kwargs)


class ObservationEmbedding(models.Model):
    """A vector for a particular observation input version and encoder profile."""

    observation = models.ForeignKey("AnimalObservation", on_delete=models.CASCADE, related_name="embeddings")
    profile = models.ForeignKey(EmbeddingProfile, on_delete=models.PROTECT, related_name="embeddings")
    input_fingerprint = models.CharField(max_length=64)
    input_specification = models.JSONField()
    vector = models.JSONField()
    local_features = models.JSONField(null=True, blank=True)
    feature_image = models.CharField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["observation", "profile", "input_fingerprint"], name="unique_observation_embedding_input"
            )
        ]


_UNCHANGED_TAXON_CONFIDENCE = object()


class AnimalObservation(models.Model):
    uuid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    mediafile = models.ForeignKey(
        MediaFile,
        on_delete=models.CASCADE,
        related_name="observations",
        # null=True, blank=True
    )
    taxon = models.ForeignKey(Taxon, on_delete=models.SET_NULL, null=True, blank=True)
    taxon_assigned_by = models.ForeignKey(
        CaIDUser, on_delete=models.SET_NULL, null=True, editable=False, related_name="+"
    )
    taxon_confidence = models.FloatField(null=True, editable=False)
    taxon_verified = models.BooleanField("Taxon verified", default=False)
    taxon_verified_at = models.DateTimeField("Taxon verified at", blank=True, null=True)
    predicted_taxon = models.ForeignKey(
        Taxon,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="predicted_observations",
    )
    predicted_taxon_confidence = models.FloatField(null=True, blank=True)

    identity = models.ForeignKey(IndividualIdentity, on_delete=models.SET_NULL, null=True, blank=True)
    identity_is_representative = models.BooleanField(default=False)

    bbox_x_center = models.FloatField(null=True, blank=True)
    bbox_y_center = models.FloatField(null=True, blank=True)
    bbox_width = models.FloatField(null=True, blank=True)
    bbox_height = models.FloatField(null=True, blank=True)

    orientation = models.CharField(max_length=2, choices=ORIENTATION_CHOICES, default="N")

    updated_by = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, blank=True)
    updated_at = models.DateTimeField("Updated at", blank=True, null=True)
    metadata_json = models.JSONField(blank=True, null=True)
    is_no_detection_placeholder = models.BooleanField(
        default=False,
        editable=False,
        help_text="Temporary observation representing a media file where no object was detected.",
    )

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["mediafile"],
                condition=Q(is_no_detection_placeholder=True),
                name="unique_no_detection_placeholder_per_mediafile",
            )
        ]

    # Verification describes the review, including a confirmed absence.
    # Only object attributes distinguish a detection from a placeholder.
    OBJECT_VALUE_FIELDS = (
        "taxon_id",
        "predicted_taxon_id",
        "predicted_taxon_confidence",
        "identity_id",
        "bbox_x_center",
        "bbox_y_center",
        "bbox_width",
        "bbox_height",
        "metadata_json",
    )

    @classmethod
    def object_data_query(cls):
        """Database equivalent of has_object_data for audits and repairs."""
        query = Q(identity_is_representative=True) | ~Q(orientation="N")
        for field in cls.OBJECT_VALUE_FIELDS:
            query |= Q(**{f"{field}__isnull": False})
        return query

    @property
    def has_object_data(self) -> bool:
        """Return whether this row contains data belonging to an actual observation."""
        return (
            any(getattr(self, field) is not None for field in self.OBJECT_VALUE_FIELDS)
            or self.identity_is_representative
            or self.orientation != "N"
        )

    def save(self, *args, taxon_confidence=_UNCHANGED_TAXON_CONFIDENCE, schedule_identification=True, **kwargs):
        """Save the observation and schedule ReID initialization after representative changes."""
        update_fields = kwargs.get("update_fields")
        if update_fields is not None:
            update_fields = set(update_fields)
        if taxon_confidence is not _UNCHANGED_TAXON_CONFIDENCE:
            self.taxon_confidence = taxon_confidence if self.taxon_id is not None else None
            if update_fields is not None:
                update_fields.add("taxon_confidence")
        reopened_absence = False
        if self.is_no_detection_placeholder and self.has_object_data:
            self.is_no_detection_placeholder = False
            # A confirmed absence never verifies the first object found in its place.
            reopened_absence = self.taxon_verified or self.taxon_verified_at is not None
            self.taxon_verified = False
            self.taxon_verified_at = None
            if update_fields is not None:
                update_fields.update({"taxon_verified", "taxon_verified_at"})
                update_fields.add("is_no_detection_placeholder")

        representative_changed = False
        if self.pk:
            previous = (
                AnimalObservation.objects.filter(pk=self.pk)
                .values_list("identity_is_representative", "taxon_id")
                .first()
            )
            if previous is not None:
                representative_changed = previous[0] != self.identity_is_representative
                writes_taxon = update_fields is None or bool({"taxon", "taxon_id"} & update_fields)
                if writes_taxon and previous[1] != self.taxon_id and taxon_confidence is _UNCHANGED_TAXON_CONFIDENCE:
                    self.taxon_confidence = None
                    if update_fields is not None:
                        update_fields.add("taxon_confidence")
        if update_fields is not None:
            kwargs["update_fields"] = update_fields
        super().save(*args, **kwargs)
        if reopened_absence and self.mediafile.parent_id:
            UploadedArchive.objects.get(pk=self.mediafile.parent_id).update_status()
        if representative_changed and schedule_identification:
            from .tasks import schedule_init_identification_for_workgroup

            workgroup = self.mediafile.parent.owner.workgroup
            transaction.on_commit(
                lambda: schedule_init_identification_for_workgroup(
                    workgroup,
                    delay_minutes=10,
                )
            )

    def set_bbox_from_xyxy(self, x_min, y_min, x_max, y_max, img_w, img_h):
        """YOLO-style relative bbox from absolute in px."""
        self.bbox_x_center = ((x_min + x_max) / 2) / img_w
        self.bbox_y_center = ((y_min + y_max) / 2) / img_h
        self.bbox_width = (x_max - x_min) / img_w
        self.bbox_height = (y_max - y_min) / img_h

    def get_bbox_xyxy(self, img_w, img_h):
        """Get absolute pixel coordinates (x_min, y_min, x_max, y_max)."""
        x_min = int((self.bbox_x_center - self.bbox_width / 2) * img_w)
        y_min = int((self.bbox_y_center - self.bbox_height / 2) * img_h)
        x_max = int((self.bbox_x_center + self.bbox_width / 2) * img_w)
        y_max = int((self.bbox_y_center + self.bbox_height / 2) * img_h)
        return x_min, y_min, x_max, y_max

    @property
    def bbox_xywh_percent_as_str(self) -> Optional[str]:
        """Get bbox according to W3C media-fragments specification.

        https://www.w3.org/TR/media-frags/
        """
        # print("Getting bbox as string")
        # logger.debug("Getting bbox as string")
        if self.bbox_x_center is None:
            # return "nic"
            return None
        x = self.bbox_x_center - self.bbox_width / 2
        y = self.bbox_y_center - self.bbox_height / 2
        logger.debug(f"{x=}, {y=}, {self.bbox_width=}, {self.bbox_height=}")

        # return f"xywh=percent:{x:.4f},{y:.4f},{self.bbox_width:.4f},{self.bbox_height:.4f}"
        return f"xywh=percent:{x*100:.4f},{y*100:.4f},{self.bbox_width*100:.4f},{self.bbox_height*100:.4f}"


class DuplicateScan(models.Model):
    """Persistent, independent duplicate scan; Redis is only a transport."""

    request_key = models.UUIDField(default=uuid.uuid4)
    uuid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    requested_by = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, blank=True)
    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    purpose = models.CharField(max_length=16, default="legacy")
    total = models.PositiveIntegerField(default=0)
    processed = models.PositiveIntegerField(default=0)
    failed_count = models.PositiveIntegerField(default=0)
    skipped = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=16, default="queued")
    task_id = models.CharField(max_length=64, blank=True)
    include_crops = models.BooleanField(default=True)
    items = models.JSONField(default=list)
    algorithm = models.CharField(max_length=64, blank=True)
    message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["requested_by", "request_key"], name="unique_duplicate_request")]


class DuplicateProposal(models.Model):
    """An exact equivalence group or a directed crop pair, with durable review history."""

    uuid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    fingerprint = models.CharField(max_length=64, unique=True, null=True, blank=True)
    scan = models.ForeignKey(DuplicateScan, on_delete=models.CASCADE, related_name="proposals")
    kind = models.CharField(max_length=16)
    status = models.CharField(max_length=16, default="pending", db_index=True)
    evidence = models.JSONField(default=dict)
    decision = models.JSONField(default=dict)
    reviewed_at = models.DateTimeField(null=True, blank=True)


class DuplicateProposalMember(models.Model):
    """Nullable live reference plus immutable evidence survives permanent deletion."""

    proposal = models.ForeignKey(DuplicateProposal, on_delete=models.CASCADE, related_name="members")
    mediafile = models.ForeignKey(MediaFile, on_delete=models.SET_NULL, null=True)
    original_id = models.BigIntegerField()
    snapshot = models.JSONField(default=dict)
    position = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["position", "pk"]
        constraints = [models.UniqueConstraint(fields=["proposal", "original_id"], name="unique_duplicate_member")]


class DuplicateHashSchedule(models.Model):
    """One debounced timer and one active hashing run per workgroup."""

    workgroup = models.OneToOneField(WorkGroup, on_delete=models.CASCADE)
    task_id = models.CharField(max_length=64, null=True, blank=True)
    eta = models.DateTimeField(null=True, blank=True)
    active_scan = models.ForeignKey(DuplicateScan, on_delete=models.SET_NULL, null=True, blank=True)
    dirty = models.BooleanField(default=False)
    message = models.TextField(blank=True)


class DuplicateHashBatch(models.Model):
    """A bounded worker input, not a limit on the workgroup's size."""

    uuid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    scan = models.ForeignKey(DuplicateScan, on_delete=models.CASCADE, related_name="hash_batches")
    status = models.CharField(max_length=16, default="pending")
    items = models.JSONField(default=list)
    message = models.TextField(blank=True)
    dispatched_at = models.DateTimeField(null=True, blank=True)


class DuplicateIdentitySuggestion(models.Model):
    """Human-reviewed identity candidates supported by matching observations in exact image copies."""

    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE)
    identity_a = models.ForeignKey(IndividualIdentity, on_delete=models.CASCADE, related_name="duplicate_candidates_a")
    identity_b = models.ForeignKey(IndividualIdentity, on_delete=models.CASCADE, related_name="duplicate_candidates_b")
    active = models.BooleanField(default=True)
    evidence = models.JSONField(default=list)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["workgroup", "identity_a", "identity_b"],
                name="unique_duplicate_identity_pair",
            )
        ]


class DuplicateFileCleanup(models.Model):
    """Durable post-commit deletion intent, not a trash or restore mechanism."""

    storage_name = models.CharField(max_length=500)
    status = models.CharField(max_length=16, default="pending")
    message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)


class BboxDetectionJob(models.Model):
    """One media file in a detection batch; also caches non-mutating proposals."""

    batch = models.UUIDField(db_index=True)
    requested_by = models.ForeignKey(CaIDUser, on_delete=models.CASCADE)
    mediafile = models.ForeignKey(MediaFile, on_delete=models.CASCADE)
    purpose = models.CharField(max_length=16, default="replace")
    status = models.CharField(max_length=16, default="queued")
    task_id = models.CharField(max_length=64, blank=True)
    options = models.JSONField(default=dict)
    snapshot = models.JSONField(default=dict)
    result = models.JSONField(default=dict)
    message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["batch", "mediafile"], name="unique_bbox_batch_mediafile")]


class MediafilesForIdentification(models.Model):
    """One pending review for an observation."""

    observation = models.OneToOneField(AnimalObservation, on_delete=models.CASCADE, related_name="identity_review")
    paired_points = models.JSONField(blank=True, null=True)
    input_version = models.CharField(max_length=64, blank=True)
    model_version = models.JSONField(default=dict, blank=True)
    provenance = models.CharField(max_length=20, default="reid")
    generated_at = models.DateTimeField(auto_now=True)
    run = models.ForeignKey(IdentificationRunStatistic, on_delete=models.SET_NULL, null=True, blank=True)

    @property
    def mediafile(self):
        """Return the media file containing the target observation."""
        return self.observation.mediafile


class MediafileIdentificationSuggestion(models.Model):
    reference_observation = models.ForeignKey(
        AnimalObservation, on_delete=models.CASCADE, null=True, blank=True, related_name="identity_references"
    )
    for_identification = models.ForeignKey(
        MediafilesForIdentification, related_name="top_mediafiles", on_delete=models.CASCADE
    )
    mediafile = models.ForeignKey(MediaFile, on_delete=models.SET_NULL, null=True, blank=True)
    video_sequence_frame_super_id = models.IntegerField(default=0)
    score = models.FloatField(null=True, blank=True)
    name = models.CharField(max_length=255, blank=True, default="")
    paired_points = models.JSONField(blank=True, null=True)
    feature_images = models.JSONField(default=list, blank=True)
    identity = models.ForeignKey(IndividualIdentity, on_delete=models.SET_NULL, null=True, blank=True)

    class Meta:
        ordering = ["-score"]  # Order by score descending by default


TAG_COLOR_CHOICES = [
    ("slate", "Slate"),
    ("blue", "Blue"),
    ("teal", "Teal"),
    ("green", "Green"),
    ("amber", "Amber"),
    ("orange", "Orange"),
    ("red", "Red"),
    ("purple", "Purple"),
]


class Tag(models.Model):
    """A member's named label for media files, shown and filtered in the Library."""

    name = models.CharField(max_length=50)
    description = models.CharField(max_length=255, blank=True, default="")
    color = models.CharField(max_length=16, choices=TAG_COLOR_CHOICES, default="slate")
    owner = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)
    mediafiles = models.ManyToManyField(MediaFile, blank=True)
    created_at = models.DateTimeField("Created at", default=datetime.now)
    hash = models.CharField(max_length=255, blank=True, default=get_hash)

    class Meta:
        ordering = ["name", "id"]

    def __str__(self):
        return str(self.name)

    def get_absolute_url(self):
        """Return the Library filtered to this tag."""
        return f"/library/?tag={self.hash}"


class ArchiveCollection(models.Model):
    name = models.CharField(max_length=50)
    owner = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)
    archives = models.ManyToManyField(UploadedArchive, blank=True)
    created_at = models.DateTimeField("Created at", default=datetime.now)
    hash = models.CharField(max_length=255, blank=True, default=get_hash)
    starts_at = models.DateTimeField("Starts at", blank=True, null=True)
    ends_at = models.DateTimeField("Ends at", blank=True, null=True)

    def __str__(self):
        return str(self.name)


class TagShareRoleType(models.Model):
    name = models.CharField(max_length=50)

    def __str__(self):
        return str(self.name)


class TagShareRole(models.Model):
    tag = models.ForeignKey(Tag, on_delete=models.CASCADE, null=True, blank=True)
    user = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)
    role = models.ForeignKey(TagShareRoleType, on_delete=models.CASCADE, null=True, blank=True)

    def __str__(self):
        return str(self.tag.name) + " " + str(self.user.user.username)


class CaptureDevice(models.Model):
    """Capture device model."""

    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True, default="")
    owner = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)

    # JSON pole pro rozpoznávací znaky
    exif_features = models.JSONField(
        blank=True,
        default=dict,
        help_text="Dictionary of EXIF keys and expected values for identifying this device.",
    )

    def __str__(self):
        return self.name


def get_unique_name(name: str, workgroup: WorkGroup) -> Optional[IndividualIdentity]:
    """Return taxon according to the name, create it if necessary."""
    if (name is None) or (name == ""):
        return None
    # make sure name is string
    name = str(name)
    if len(name) > 100:
        name = name[:100]
    objs = IndividualIdentity.objects.filter(name=name, owner_workgroup=workgroup)
    if len(objs) == 0:
        identity = IndividualIdentity(name=name, owner_workgroup=workgroup)
        identity.save()
    else:
        identity = objs[0]
    return identity


def get_unique_code(code: str, workgroup: WorkGroup) -> Optional[IndividualIdentity]:
    """Return taxon according to the code, create it if necessary."""
    if (code is None) or (code == ""):
        return None
    # make sure code is string
    code = str(code)
    if len(code) > 50:
        code = code[:50]
    objs = IndividualIdentity.objects.filter(code=code, owner_workgroup=workgroup)
    if len(objs) == 0:
        identity = IndividualIdentity(code=code, owner_workgroup=workgroup)
        identity.save()
    else:
        identity = objs[0]
    return identity


def get_locality(caiduser: CaIDUser, name: str) -> Union[Locality, None]:
    """Return location according to the name, create it if necessary."""
    if (name is None) or (name == ""):
        return None

    objs = Locality.objects.filter(name=name, **user_has_access_filter_params(caiduser, "owner"))
    if len(objs) == 0:
        location = Locality.new_for_owner(caiduser, name=name)
        location.save()
    else:
        location = objs[0]
    return location


@receiver(models.signals.post_delete, sender=UploadedArchive)
def auto_delete_file_on_delete(sender, instance, **kwargs):
    """Deletes file from filesystem when corresponding `MediaFile` object is deleted."""
    if instance.archivefile and os.path.isfile(instance.archivefile.path):
        os.remove(instance.archivefile.path)
    if instance.outputdir and os.path.isdir(instance.outputdir):
        shutil.rmtree(instance.outputdir)


def missing_taxon_observation_q():
    """Identify observations still requiring a taxon or explicit no-detection review."""
    return Q(is_no_detection_placeholder=True, taxon_verified=False) | (
        Q(is_no_detection_placeholder=False)
        & (
            Q(taxon__isnull=True)
            | Q(taxon__name=TAXON_NOT_CLASSIFIED)
            | Q(taxon__name="Animalia", taxon_verified=False)
        )
    )


def taxon_review_ready_mediafiles(queryset):
    """Exclude uploads whose media and detections are still being prepared."""
    return queryset.filter(parent__import_finished=True, parent__contains_single_taxon=False).exclude(
        parent__taxon_status__in=["C", "TAIP", "F"]
    )


def get_mediafiles_with_missing_taxon(
    caiduser: CaIDUser, uploadedarchive: Optional[UploadedArchive] = None, **kwargs
) -> QuerySet:
    """Return ready media files with at least one observation requiring annotation."""
    if uploadedarchive is not None:
        kwargs["parent"] = uploadedarchive
    observations = AnimalObservation.objects.filter(mediafile=OuterRef("pk"))
    return (
        taxon_review_ready_mediafiles(MediaFile.objects.for_user(caiduser))
        .filter(**kwargs)
        .filter(Q(Exists(observations.filter(missing_taxon_observation_q()))) | ~Q(Exists(observations)))
        .select_related("parent", "locality", "updated_by", "sequence")
        .prefetch_related("observations__taxon", "observations__predicted_taxon", "observations__identity")
    )


def verifiable_taxon_observations(queryset):
    """Select classified objects that can be verified without making an annotation decision."""
    return queryset.filter(taxon__isnull=False, is_no_detection_placeholder=False).exclude(
        taxon__name__in=[TAXON_NOT_CLASSIFIED, "Nothing"]
    )


def bulk_verifiable_taxon_observations(queryset):
    """Exclude unresolved taxa from file-wide verification."""
    return verifiable_taxon_observations(queryset).exclude(taxon__name="Animalia", taxon_verified=False)


def independent_taxon_review(member):
    return bool(member.workgroup_id and member.workgroup.require_independent_taxon_review)


def taxon_review_queues(mediafiles, member=None):
    """Split ready files into two observation queues and a separate absence check."""
    files = taxon_review_ready_mediafiles(mediafiles)
    objects = AnimalObservation.objects.filter(mediafile__in=files.order_by().values("pk"))
    missing = objects.filter(missing_taxon_observation_q(), is_no_detection_placeholder=False)
    assigned = bulk_verifiable_taxon_observations(objects).filter(taxon_verified=False)
    if member and independent_taxon_review(member):
        assigned = assigned.exclude(taxon_assigned_by=member)
    siblings = AnimalObservation.objects.filter(mediafile_id=OuterRef("pk"))
    absence = files.filter(
        ~Exists(siblings) | Exists(siblings.filter(
            Q(is_no_detection_placeholder=True) | Q(taxon__name="Nothing"), taxon_verified=False
        ))
    )
    return missing, assigned, absence


def filter_observations_for_identification(
    queryset: QuerySet[AnimalObservation],
    *,
    workgroup: WorkGroup | None = None,
    require_identity: bool | None = None,
    representative_only: bool = False,
    observation_taxon: Taxon | int | None = None,
) -> QuerySet[AnimalObservation]:
    """Apply object, identity and taxon criteria to an already access-scoped observation queryset."""
    queryset = queryset.filter(is_no_detection_placeholder=False).exclude(taxon__name="Nothing")
    if require_identity is not None:
        queryset = queryset.filter(identity__isnull=not require_identity)
    if representative_only:
        queryset = queryset.filter(identity_is_representative=True)
    if observation_taxon is not None:
        return queryset.filter(taxon=observation_taxon)
    if workgroup is None or not workgroup.check_taxon_before_identification:
        return queryset

    archive_taxon = "mediafile__parent__taxon_for_identification"
    without_override = Q(**{f"{archive_taxon}__isnull": True})
    if workgroup.default_taxon_for_identification_id is not None:
        without_override &= Q(taxon_id=workgroup.default_taxon_for_identification_id)
    return queryset.filter(Q(taxon_id=F(archive_taxon)) | without_override)


def filter_mediafiles_by_identification_taxon(queryset: QuerySet, workgroup: WorkGroup | None) -> QuerySet:
    """Apply configured identification taxon restrictions to a media-file queryset."""
    if workgroup is None or not workgroup.check_taxon_before_identification:
        return queryset
    matching = filter_observations_for_identification(
        AnimalObservation.objects.filter(mediafile=OuterRef("pk")), workgroup=workgroup
    )
    return queryset.filter(Exists(matching))


def filter_mediafiles_with_missing_identity(
    queryset: QuerySet[MediaFile], workgroup: WorkGroup | None
) -> QuerySet[MediaFile]:
    """Keep finished identification media with eligible unidentified observations in an access-scoped queryset."""
    unidentified = filter_observations_for_identification(
        AnimalObservation.objects.filter(mediafile=OuterRef("pk")), workgroup=workgroup, require_identity=False
    )
    return queryset.filter(Exists(unidentified), parent__is_for_identification=True, parent__import_finished=True)


def get_mediafiles_with_missing_identity(
    caiduser: CaIDUser, uploadedarchive: Optional[UploadedArchive] = None
) -> QuerySet[MediaFile]:
    """Return the user's manual identification queue in upload and media-file order."""
    mediafiles = MediaFile.objects.for_user(caiduser)
    if uploadedarchive is not None:
        mediafiles = mediafiles.filter(parent=uploadedarchive)
    return (
        filter_mediafiles_with_missing_identity(mediafiles, caiduser.workgroup)
        .select_related("parent", "locality", "sequence")
        .order_by("parent__uploaded_at", "pk")
    )


def get_pending_identification_reviews(workgroup: WorkGroup | None) -> QuerySet[MediafilesForIdentification]:
    """Return reviews of still-unidentified objects accessible in the current workgroup."""
    if workgroup is None:
        return MediafilesForIdentification.objects.none()
    observations = filter_observations_for_identification(
        AnimalObservation.objects.filter(mediafile__parent__owner__workgroup=workgroup), require_identity=False
    )
    return MediafilesForIdentification.objects.filter(observation__in=observations)


def get_taxon_archives_ready_for_identification(profile):
    """List completed archives with eligible recorded taxa and no missing annotations."""
    missing = get_mediafiles_with_missing_taxon(profile).filter(parent_id=OuterRef("pk"))
    labelled = verifiable_taxon_observations(AnimalObservation.objects.filter(mediafile__parent_id=OuterRef("pk")))
    return UploadedArchive.objects.filter(
        **user_has_access_filter_params(profile, "owner"),
        contains_single_taxon=False,
        is_for_identification=False,
        import_finished=True,
        taxon_status__in=["TV", "TKN"],
    ).filter(Exists(labelled), ~Exists(missing))


def get_mediafiles_with_missing_verification(
    caiduser: CaIDUser, uploadedarchive: Optional[UploadedArchive] = None, *, taxon_id: int | None = None, **kwargs
) -> QuerySet:
    """Return ready media files with unverified or unresolved observations."""
    if uploadedarchive is not None:
        kwargs["parent"] = uploadedarchive
    observations = AnimalObservation.objects.filter(mediafile=OuterRef("pk"))
    pending = observations.filter(Q(taxon_verified=False) | missing_taxon_observation_q())
    queue = taxon_review_ready_mediafiles(MediaFile.objects.for_user(caiduser)).filter(**kwargs)
    if taxon_id is None:
        queue = queue.filter(Q(Exists(pending)) | ~Q(Exists(observations)))
    else:
        queue = queue.filter(Exists(pending.filter(taxon_id=taxon_id)))
    return queue.select_related("parent", "locality", "updated_by", "sequence").prefetch_related(
        "observations__taxon", "observations__predicted_taxon", "observations__identity"
    )


def get_all_relevant_localities(request):
    """Get all users localities."""
    params = user_has_access_filter_params(request.user.caiduser, "owner")
    # logger.debug(f"{params=}")
    localities = (
        Locality.objects.filter(**params)
        # .annotate(mediafile_count=Count('uploadedarchive__mediafile'))
        .annotate(mediafile_count=Count("mediafiles")).order_by("name")
    )
    return localities


def user_has_access_filter_params(caiduser: CaIDUser, prefix: str) -> dict:
    """Parameters for filtering user content based on existence of workgroup.

    Parameters
    ----------
    caiduser: CaIDUser
        User who want to access the data.
    prefix : str
        Prefix for filtering with ciduser.
        If the filter will be used in MediaFile, the prefix should be "parent__owner".
        If the filter will be used in Location or UploadedArchive, the prefix should be "owner".
    """
    if caiduser.workgroup:
        filter_params = {f"{prefix}__workgroup": caiduser.workgroup}
    else:
        filter_params = {f"{prefix}": caiduser}
    return filter_params


class Notification(models.Model):
    """Notification model."""

    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40
    CRITICAL = 50

    LEVEL_CHOICES = [
        (DEBUG, "Debug"),
        (INFO, "Info"),
        (WARNING, "Warning"),
        (ERROR, "Error"),
        (CRITICAL, "Critical"),
    ]
    BOOTSTRAP_CLASSES = {
        DEBUG: "secondary",  # šedá
        INFO: "info",  # modrá
        WARNING: "warning",  # žlutá
        ERROR: "danger",  # červená
        CRITICAL: "dark",  # tmavá (nebo taky danger, podle vkusu)
    }

    user = models.ForeignKey(CaIDUser, on_delete=models.CASCADE, null=True, blank=True)
    # workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    message = models.TextField(blank=True, default="")
    json_message = models.JSONField(blank=True, null=True)
    link_url_name = models.CharField(max_length=255, blank=True, default="")
    link_url_kwargs = models.JSONField(blank=True, default=dict)
    link_label = models.CharField(max_length=100, blank=True, default="")
    created_at = models.DateTimeField("Created at", auto_now_add=True)
    level = models.PositiveSmallIntegerField(choices=LEVEL_CHOICES, default=INFO)

    def __str__(self):
        created_at = self.created_at.strftime("%Y-%m-%d %H:%M:%S")
        msg = f"{created_at}: {self.level}: "
        if self.user:
            msg += f"{self.user}: "
        if self.message:
            msg += self.message[:50]
        return msg

    def bootstrap_class(self):
        """Return bootstrap class for the notification level."""
        return self.BOOTSTRAP_CLASSES.get(self.level, "secondary")

    def get_link_url(self):
        """Resolve an internal notification link without accepting arbitrary URLs."""
        if not self.link_url_name:
            return ""
        try:
            return reverse(self.link_url_name, kwargs=self.link_url_kwargs)
        except NoReverseMatch:
            logger.warning("Invalid notification route %s", self.link_url_name)
            return ""

    @classmethod
    def create_for(
        cls,
        *,
        message="",
        level=INFO,
        users=None,
        workgroups=None,
        json_message=None,
        link_url_name="",
        link_url_kwargs=None,
        link_label="",
    ):
        """Create notification and send it to users and workgroups."""
        notif = cls.objects.create(
            message=message,
            level=level,
            json_message=json_message,
            link_url_name=link_url_name,
            link_url_kwargs=link_url_kwargs or {},
            link_label=link_label,
        )

        final_users = set()

        # Uživatelé
        if users:
            for u in users:
                final_users.add(u)

        # Workgroup uživatelé
        if workgroups:
            for wg in workgroups:
                for u in wg.caiduser_set.all():
                    final_users.add(u)

        # Vytvoření vazeb NotificationRecipient
        for user in final_users:
            NotificationRecipient.objects.create(notification=notif, user=user)

        return notif


class NotificationRecipient(models.Model):
    notification = models.ForeignKey(
        Notification,
        on_delete=models.CASCADE,
        related_name="recipients",
    )
    user = models.ForeignKey(CaIDUser, on_delete=models.CASCADE)
    read = models.BooleanField(default=False)
    read_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        unique_together = ("notification", "user")  # aby nedošlo k duplicitám


class MergeIdentitySuggestionResult(models.Model):
    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    suggestions = models.JSONField()  # uloží [(id1, id2, distance), ...]

    def __str__(self):
        return f"Suggestions for {self.workgroup} at {self.created_at}"


class MergeIdentitySuggestionExclusion(models.Model):
    """A workgroup-specific identity pair that must not be suggested for merging."""

    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, related_name="merge_suggestion_exclusions")
    identity_a = models.ForeignKey(
        IndividualIdentity,
        on_delete=models.CASCADE,
        related_name="merge_suggestion_exclusions_as_a",
    )
    identity_b = models.ForeignKey(
        IndividualIdentity,
        on_delete=models.CASCADE,
        related_name="merge_suggestion_exclusions_as_b",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    @classmethod
    def excluded_pair_ids(cls, workgroup):
        """Return direction-independent exclusions shared by all merge suggestion methods."""
        return {
            tuple(sorted(pair))
            for pair in cls.objects.filter(workgroup=workgroup).values_list("identity_a_id", "identity_b_id")
        }

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["workgroup", "identity_a", "identity_b"],
                name="unique_merge_identity_suggestion_exclusion",
            )
        ]

    def __str__(self):
        return f"Do not merge {self.identity_a} with {self.identity_b}"


class IdentificationOutlierSuggestionResult(models.Model):
    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=32, default="pending")
    task_id = models.CharField(max_length=255, blank=True, default="")
    message = models.TextField(blank=True, default="")
    suggestions = models.JSONField(default=list, blank=True)

    def __str__(self):
        return f"Identification outliers for {self.workgroup} at {self.created_at}"


class IdentificationSimilarPairResult(models.Model):
    """One manual search for visual and name-based identity merge candidates."""

    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE, related_name="similar_pair_results")
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=32, default="processing")
    message = models.TextField(blank=True, default="")
    task_id = models.CharField(max_length=255, blank=True, default="")
    input_csv_filename = models.CharField(max_length=255, blank=True, default="")
    output_csv_filename = models.CharField(max_length=255, blank=True, default="")
    mega_pairs = models.JSONField(default=list, blank=True)
    local_pairs = models.JSONField(default=list, blank=True)
    name_pairs = models.JSONField(default=list, blank=True)
    pixel_pairs = models.JSONField(default=list, blank=True)
    pixel_status = models.CharField(max_length=16, blank=True, default="")
    pixel_message = models.TextField(blank=True, default="")

    def ordered_pairs(self):
        """Keep stable review indices across visual, name, and exact-pixel methods."""
        return (self.mega_pairs or []) + (self.local_pairs or []) + (self.name_pairs or []) + (self.pixel_pairs or [])

    class Meta:
        ordering = ("-created_at", "-id")

    def __str__(self):
        return f"Similar identity pairs for {self.workgroup} at {self.created_at}"


class IdentificationDashboardSnapshot(models.Model):
    """Persisted identification statistics shared by members of a workgroup."""

    workgroup = models.OneToOneField(WorkGroup, on_delete=models.CASCADE)
    payload = models.JSONField(default=dict)
    updated_at = models.DateTimeField(auto_now=True)


class HomeDashboardSnapshot(models.Model):
    """Persisted dashboard aggregates for one workgroup home screen."""

    workgroup = models.OneToOneField(WorkGroup, on_delete=models.CASCADE, null=True, blank=True)
    payload = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        scope = self.workgroup.name if self.workgroup else "global"
        return f"Home dashboard snapshot for {scope} at {self.updated_at}"


class WorkflowSelection(models.Model):
    """Short-lived, private selection shared only by requests carrying its UUID."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(CaIDUser, on_delete=models.CASCADE)
    workgroup = models.ForeignKey(WorkGroup, null=True, on_delete=models.CASCADE)
    kind = models.CharField(max_length=24)
    payload = models.JSONField()
    expires_at = models.DateTimeField(db_index=True)


class ObservationPairAnnotation(models.Model):
    """One reviewer's judgment for an unordered pair of specific observation inputs."""

    class Decision(models.TextChoices):
        SAME = "correct", "Same individual"
        DIFFERENT = "incorrect", "Different individuals"
        UNSURE = "cant_tell", "Unsure"

    reviewer = models.ForeignKey(CaIDUser, on_delete=models.CASCADE)
    workgroup = models.ForeignKey(WorkGroup, null=True, on_delete=models.CASCADE)
    left = models.ForeignKey(AnimalObservation, related_name="+", on_delete=models.CASCADE)
    right = models.ForeignKey(AnimalObservation, related_name="+", on_delete=models.CASCADE)
    input_version = models.CharField(max_length=64)
    attempt = models.PositiveIntegerField(default=1)
    decision = models.CharField(max_length=12, choices=Decision.choices)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.CheckConstraint(condition=Q(left_id__lt=F("right_id")), name="ordered_annotation_pair"),
            models.UniqueConstraint(
                fields=["reviewer", "left", "right", "input_version", "attempt"], name="unique_pair_review_attempt"
            ),
        ]


class CleaningDecision(models.Model):
    """A workgroup review decision that survives deletion of the reviewed records."""

    class Action(models.TextChoices):
        KEEP = "keep", "Kept current identity"
        CORRECT = "correct", "Changed identity"
        EXCLUDE = "exclude", "Marked different individuals"
        MERGE = "merge", "Merged identities"
        DISMISS = "dismiss", "Kept duplicate files"
        REMOVE = "remove", "Removed duplicate files"

    workgroup = models.ForeignKey(WorkGroup, on_delete=models.CASCADE)
    reviewer = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, related_name="+")
    reviewer_name = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)
    action = models.CharField(max_length=12, choices=Action.choices)
    summary = models.TextField()
    run_id = models.PositiveBigIntegerField(null=True)
    batch = models.UUIDField(null=True)
    observation_uuid = models.UUIDField(null=True)
    version = models.CharField(max_length=64, blank=True)
    details = models.JSONField(default=dict)
    undone_at = models.DateTimeField(null=True)
    undone_by = models.ForeignKey(CaIDUser, on_delete=models.SET_NULL, null=True, related_name="+")
    undone_by_name = models.CharField(max_length=255, blank=True)

    class Meta:
        ordering = ["-pk"]
        indexes = [
            models.Index(fields=["workgroup", "-id"], name="cleaning_history_idx"),
            models.Index(fields=["workgroup", "observation_uuid", "version"], name="cleaning_observation_idx"),
        ]
