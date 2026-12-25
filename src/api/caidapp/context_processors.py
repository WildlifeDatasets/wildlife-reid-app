from .models import NotificationRecipient
from .permissions import user_can_use_new_upload


def upload_permissions(request):
    """Expose the upload endpoint's access rule to navigation templates."""
    return {"can_upload": user_can_use_new_upload(request.user)}


def notification_status(request):
    """Expose whether the signed-in user has an unread notification."""
    if not request.user.is_authenticated or not hasattr(request.user, "caiduser"):
        return {"has_unread_notifications": False}
    return {
        "has_unread_notifications": NotificationRecipient.objects.filter(
            user=request.user.caiduser,
            read=False,
        ).exists()
    }
