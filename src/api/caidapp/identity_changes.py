"""Preserve identity codes across merges and resolve filename matches without editing profiles."""

from collections import defaultdict

from django.core.exceptions import ValidationError
from django.db.models import Q

from . import bulk_review, models

CODE_FIELDS = {"code": "Identity code", "juv_code": "Juvenile code"}


def code_options(source, target):
    """Keep distinct, non-empty values, with the survivor first."""
    return {
        field: list(
            dict.fromkeys(
                value.strip() for identity in (target, source) if (value := getattr(identity, field)) and value.strip()
            )
        )
        for field in CODE_FIELDS
    }


def automatic_codes(source, target):
    """Return the codes for a merge without preview, refusing conflicting values."""
    options = code_options(source, target)
    conflicts = [CODE_FIELDS[field] for field, values in options.items() if len(values) > 1]
    if conflicts:
        raise ValidationError(
            f"Conflicting {', '.join(conflicts)} for {source.name} (#{source.pk}) and {target.name} "
            f"(#{target.pk}). Open the merge preview to choose which codes to keep."
        )
    return {field: values[0] if values else None for field, values in options.items()}


def merge_scope(request, source, target):
    """Describe both identities and their observations so a changed merge can be detected."""
    records = [
        tuple(getattr(identity, field.attname) for field in identity._meta.concrete_fields)
        for identity in (source, target)
    ]
    assignments = models.AnimalObservation.objects.filter(identity_id__in=[source.pk, target.pk]).order_by("pk")
    if request.method == "POST":
        assignments = assignments.select_for_update()
    return bulk_review.review_scope(
        request, "identity-merge", records, list(assignments.values_list("pk", "identity_id", "mediafile_id"))
    )


class FilenameIdentityPlan:
    """Resolve all captures against the same pre-apply workspace state."""

    def __init__(self, candidates, current, identities, lock):

        self.labels = {}
        self.targets = {}
        self.created = {}
        self.skipped = []
        captures = sorted(set(candidates.values()))
        fields = ("name", "code", "juv_code")
        matches = defaultdict(set)
        profiles = {}
        proposed = defaultdict(set)
        if lock:
            identities = identities.select_for_update(of=("self",))
        for start in range(0, len(captures), 250):
            query = Q()
            for field, column in zip(fields, zip(*captures[start : start + 250])):
                query |= Q(**{field + "__in": set(column) - {""}})
            for pk, *values in identities.filter(query).order_by("pk").values_list("pk", *fields):
                profiles[pk] = values
                for key in enumerate(values):
                    if key[1]:
                        matches[key].add(pk)

        for capture in captures:
            for key in enumerate(capture):
                if key[1]:
                    proposed[key].add(capture)

        for file_id, capture in candidates.items():
            keys = [key for key in enumerate(capture) if key[1]]
            ids = set().union(*(matches[key] for key in keys))
            if len(ids) == 1 and all(ids == matches[key] for key in keys):
                pk = next(iter(ids))
                self.targets[file_id] = pk
                self.labels[file_id] = f"Use existing identity #{pk} ({profiles[pk][0]})."
            elif (
                not ids
                and any(capture[:2])
                and all(len(proposed[key]) == 1 for key in keys)
                and all(len(value) <= limit for value, limit in zip(capture, (100, 50, 50)))
            ):
                self.targets[file_id] = capture
                self.labels[file_id] = "Create identity once for these matching values."
            else:
                self.skipped.append(file_id)
                self.labels[file_id] = "Skip identity. Values are ambiguous, incomplete or inconsistent."
        self.change_count = sum(current[pk] != target for pk, target in self.targets.items())
        self.create_count = len({target for target in self.targets.values() if isinstance(target, tuple)})
        self.snapshot = (list(candidates.items()), sorted(profiles.items()), list(self.targets.items()))

    def target_id(self, file_id, member):
        """Return the identity for a media file, creating a planned identity once."""
        target = self.targets.get(file_id)
        if not isinstance(target, tuple):
            return target
        if target not in self.created:
            name, code, juvenile = target
            self.created[target] = models.IndividualIdentity.objects.create(
                name=name,
                code=code or None,
                juv_code=juvenile or None,
                updated_by=member if not member.workgroup_id else None,
                owner_workgroup=member.workgroup,
            ).pk
        return self.created[target]
