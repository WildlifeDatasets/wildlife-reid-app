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
