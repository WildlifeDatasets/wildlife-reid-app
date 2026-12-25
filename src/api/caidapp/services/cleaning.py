"""Transactional data cleaning decisions. Prediction jobs are never started here."""

from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.utils import timezone

from .. import models
from .identity_review import input_version

Decision = models.CleaningDecision
Action = Decision.Action
IDENTITY_ACTIONS = (Action.KEEP, Action.CORRECT, Action.EXCLUDE, Action.MERGE)
PERMANENT = (Action.MERGE, Action.REMOVE)


def record(member, action, summary, **values):
    """Store one cleaning decision in the workgroup's history."""
    return Decision.objects.create(
        reviewer=member,
        reviewer_name=str(member.user),
        workgroup_id=member.workgroup_id,
        action=action,
        summary=summary,
        **values,
    )


def reviewed_versions(group_id, observations):
    """Match exact observations and input versions, independently of the detection run."""
    return set(
        Decision.objects.filter(
            workgroup_id=group_id,
            observation_uuid__in=[row.uuid for row in observations],
            undone_at__isnull=True,
        ).values_list("observation_uuid", "version")
    )


def set_assignment(member, observation, media, identity, representative):
    """Assign an identity to an observation and reset identification state that depended on it."""
    if observation.identity_is_representative or representative or media.used_for_init_identification:
        models.WorkGroup.objects.filter(pk=member.workgroup_id).update(identification_initialized_model=None)
    models.MediafileIdentificationSuggestion.objects.filter(reference_observation=observation).delete()
    observation.identity = identity
    observation.identity_is_representative = representative
    observation.updated_by = member
    observation.updated_at = timezone.now()
    observation.save(
        update_fields=["identity", "identity_is_representative", "updated_by", "updated_at"],
        schedule_identification=False,
    )


def decide_outlier(member, result, index, observation, media, replacement):
    """Caller holds row locks on the result, media file and observation."""
    if (observation.uuid, input_version(observation, media)) in reviewed_versions(member.workgroup_id, [observation]):
        return False
    old = observation.identity
    details = {
        "observation": observation.pk,
        "media": media.pk,
        "before": old.pk,
        "representative": observation.identity_is_representative,
        "suggestion": result.suggestions.pop(index),
    }
    summary = f"Observation #{observation.pk} · {old.name} (#{old.pk})"
    if replacement:
        set_assignment(member, observation, media, replacement, False)
        summary += f" → {replacement.name} (#{replacement.pk})"
    details["after"] = observation.identity_id
    record(
        member,
        Action.CORRECT if replacement else Action.KEEP,
        summary,
        run_id=result.pk,
        observation_uuid=observation.uuid,
        version=input_version(observation, media),
        details=details,
    )
    result.save(update_fields=["suggestions"])
    return True


def exclude_pair(member, left, right, run_id=None, batch=None):
    """Remember that two identities must not be suggested for merging."""
    a, b = sorted((left, right), key=lambda identity: identity.pk)
    exclusion, created = models.MergeIdentitySuggestionExclusion.objects.get_or_create(
        workgroup_id=member.workgroup_id,
        identity_a=a,
        identity_b=b,
    )
    if created:
        record(
            member,
            Action.EXCLUDE,
            f"{a.name} (#{a.pk}) and {b.name} (#{b.pk})",
            details={"exclusion": exclusion.pk, "a": a.pk, "b": b.pk},
            run_id=run_id,
            batch=batch,
        )


def record_merge(member, source, target, run_id=None, batch=None):
    """Record an identity merge in the workgroup's cleaning history."""
    if not member.workgroup_id:
        # Personal collections have no shared cleaning history.
        return
    count = models.AnimalObservation.objects.filter(identity=source).count()
    record(
        member,
        Action.MERGE,
        f"{source.name} (#{source.pk}) → {target.name} (#{target.pk})",
        details={"source": source.pk, "target": target.pk, "moved": count},
        run_id=run_id,
        batch=batch,
    )


def can_undo(member, decision):
    """Return whether the member may undo this cleaning decision."""
    if decision.undone_at or decision.action in PERMANENT:
        return False
    if not member.workgroup_admin and member.pk != decision.reviewer_id:
        return False
    if decision.action in (Action.KEEP, Action.CORRECT) and not member.user.is_staff:
        return False
    return member.can_edit("identity" if decision.action in IDENTITY_ACTIONS else "other")


class Changed(Exception):
    """A later change prevents safe restoration."""


def _restore_outlier(member, decision):
    data = decision.details
    group = member.workgroup_id
    # Match the group-first lock order used by identity merges before updating references.
    models.WorkGroup.objects.select_for_update(no_key=True).only("pk").get(pk=group)
    result = (
        models.IdentificationOutlierSuggestionResult.objects.select_for_update()
        .filter(pk=decision.run_id, workgroup_id=group, status="done")
        .first()
    )
    media = (
        models.MediaFile.objects.select_for_update(of=("self",))
        .filter(pk=data["media"], parent__owner__workgroup_id=group)
        .first()
    )
    row = (
        models.AnimalObservation.objects.select_for_update()
        .filter(
            pk=data["observation"],
            uuid=decision.observation_uuid,
            mediafile=media,
            identity_id=data["after"],
            is_no_detection_placeholder=False,
        )
        .first()
    )
    if not media or not row or input_version(row, media) != decision.version:
        raise Changed
    original = models.IndividualIdentity.objects.filter(pk=data["before"], owner_workgroup_id=group).first()
    if not original:
        raise Changed
    if decision.action == Action.CORRECT:
        set_assignment(member, row, media, original, data["representative"])
    if result:
        suggestion = dict(data["suggestion"], observation_id=row.pk, input_version=input_version(row, media))
        if not any(item.get("observation_id") == row.pk for item in result.suggestions):
            result.suggestions.append(suggestion)
            result.save(update_fields=["suggestions"])


def _reopen_duplicate(member, decision):
    from ..duplicate_services import dismissal_version, proposal_media

    data = decision.details
    proposal = models.DuplicateProposal.objects.filter(
        uuid=data["proposal"], scan__workgroup_id=member.workgroup_id
    ).first()
    if not proposal:
        raise Changed
    try:
        members = proposal_media(proposal, member, lock=True)
    except ValueError as exc:
        raise Changed from exc
    proposal = models.DuplicateProposal.objects.select_for_update().filter(pk=proposal.pk).first()
    if (
        not proposal
        or not proposal.reviewed_at
        or proposal.status != "dismissed"
        or proposal.reviewed_at.isoformat() != data["reviewed_at"]
        or [m.pk for m in members] != data["members"]
        or len(members) < 2
        or dismissal_version(proposal, members) != decision.version
    ):
        raise Changed
    proposal.decision.pop("dismissed_by", None)
    proposal.status = "pending"
    proposal.reviewed_at = None
    proposal.save(update_fields=["status", "reviewed_at", "decision"])


@transaction.atomic
def undo(member, pk):
    """Reverse one cleaning decision after checking permission."""
    decision = Decision.objects.select_for_update().get(pk=pk, workgroup_id=member.workgroup_id)
    if not can_undo(member, decision):
        raise PermissionDenied
    if decision.action == Action.DISMISS:
        _reopen_duplicate(member, decision)
    elif decision.action == Action.EXCLUDE:
        data = decision.details
        deleted, _ = models.MergeIdentitySuggestionExclusion.objects.filter(
            pk=data["exclusion"],
            workgroup_id=member.workgroup_id,
            identity_a_id=data["a"],
            identity_b_id=data["b"],
            identity_a__owner_workgroup_id=member.workgroup_id,
            identity_b__owner_workgroup_id=member.workgroup_id,
        ).delete()
        if not deleted:
            raise Changed
    elif decision.action in (Action.KEEP, Action.CORRECT):
        _restore_outlier(member, decision)
    else:
        raise PermissionDenied
    decision.undone_at = timezone.now()
    decision.undone_by = member
    decision.undone_by_name = str(member.user)
    decision.save(update_fields=["undone_at", "undone_by", "undone_by_name"])
