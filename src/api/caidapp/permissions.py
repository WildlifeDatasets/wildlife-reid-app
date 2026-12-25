def user_can_use_new_upload(user) -> bool:
    """Require a profile with record-edit access and an enabled workflow or upload admin access."""
    if not user.is_authenticated:
        return False
    profile = getattr(user, "caiduser", None)
    return bool(
        profile
        and profile.can_edit("other")
        and (user.is_staff or profile.workgroup_admin or profile.show_taxon_classification or profile.show_reid)
    )


def can_send_taxon_archive(profile):
    """Match the identification handoff permission across its entry points."""
    return (
        profile.workgroup_id
        and profile.show_taxon_classification
        and profile.show_reid
        and all(profile.can_edit(area) for area in ("taxon", "identity", "other"))
    )
