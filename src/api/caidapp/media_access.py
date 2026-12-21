"""Serve files under MEDIA_ROOT only to members who may see them.

Nginx forwards ``/media/`` requests here and announces an internal location in
the ``X-Media-Accel-Prefix`` header. After the access check the response hands
the transfer back to nginx with ``X-Accel-Redirect``. Without that header, for
example behind ``runserver``, Django sends the file itself.

Access is denied unless a rule below grants it, so working files that share
MEDIA_ROOT (manifests, embeddings, model checkpoints) are never served.
"""

from pathlib import PurePosixPath
from urllib.parse import quote, urlencode

from django.conf import settings
from django.contrib.auth.views import redirect_to_login
from django.core import signing
from django.core.cache import cache
from django.core.exceptions import PermissionDenied
from django.db.models import Q
from django.http import Http404, HttpResponse
from django.views.decorators.http import require_safe
from django.views.static import serve

from .models import ArchiveCollection, MediaFile, UploadedArchive, user_has_access_filter_params

ACCEL_HEADER = "X-Media-Accel-Prefix"
PUBLIC_TOKEN_PARAMETER = "access"
PUBLIC_TOKEN_SALT = "caidapp.media_access.public"
PUBLIC_TOKEN_MAX_AGE = 24 * 60 * 60
DECISION_CACHE_SECONDS = 60
SAMPLE_COLLECTION_NAME = "sample_data"
MEDIAFILE_FILE_FIELDS = ("mediafile", "image_file", "thumbnail", "static_thumbnail", "preview")


def public_media_url(field_file) -> str:
    """Return a time-limited URL that needs no sign-in, for pages meant to be public."""
    if not field_file or not field_file.name:
        return ""
    name = _normalize(field_file.name)
    token = signing.dumps(name, salt=PUBLIC_TOKEN_SALT)
    return f"{field_file.url}?{urlencode({PUBLIC_TOKEN_PARAMETER: token})}"


def _normalize(path: str) -> str:
    """Return a clean MEDIA_ROOT-relative path, or raise 404 for anything that could escape it."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if not parts or any(part in ("..", "/") for part in parts):
        raise Http404
    return "/".join(part for part in parts if part != ".")


def _has_public_token(request, path: str) -> bool:
    token = request.GET.get(PUBLIC_TOKEN_PARAMETER)
    if not token:
        return False
    try:
        return signing.loads(token, salt=PUBLIC_TOKEN_SALT, max_age=PUBLIC_TOKEN_MAX_AGE) == path
    except signing.BadSignature:
        return False


def _archives_for(parts):
    """Return the uploads whose stored files live in the requested directory."""
    directory = f"{parts[0]}/{parts[1]}"
    if parts[0] == "upload":
        return UploadedArchive.objects.filter(archivefile__contains=f"{directory}/")
    return UploadedArchive.objects.filter(Q(outputdir__endswith=directory) | Q(outputdir__contains=f"{directory}/"))


def _may_read_archive_directory(caiduser, parts) -> bool:
    """Allow members of the owning workgroup, and everyone for the shared sample uploads."""
    archives = _archives_for(parts)
    if archives.filter(**user_has_access_filter_params(caiduser, "owner")).exists():
        return True
    return ArchiveCollection.objects.filter(name=SAMPLE_COLLECTION_NAME, archives__in=archives).exists()


def _is_shared_album_file(caiduser, path: str) -> bool:
    """Allow exactly the media files of albums the member owns or was given."""
    names = (path, f"./{path}")
    stored = Q()
    for field in MEDIAFILE_FILE_FIELDS:
        stored |= Q(**{f"{field}__in": names})
    return (
        MediaFile.objects.filter(stored)
        .filter(Q(album__owner=caiduser) | Q(album__albumsharerole__user=caiduser))
        .exists()
    )


def _cached(user, scope: str, decide) -> bool:
    """Remember a decision briefly so a page of thumbnails costs one lookup per directory."""
    key = f"media-access:{user.pk}:{scope}"
    allowed = cache.get(key)
    if allowed is None:
        allowed = bool(decide())
        cache.set(key, allowed, DECISION_CACHE_SECONDS)
    return allowed


def user_may_read(user, path: str) -> bool:
    """Return whether the signed-in user may read the MEDIA_ROOT-relative path."""
    if not user.is_authenticated:
        return False
    caiduser = getattr(user, "caiduser", None)
    if caiduser is None:
        return False
    if user.is_superuser:
        return True
    parts = path.split("/")
    if len(parts) < 3:
        return False
    if parts[0] in ("output", "upload"):
        directory = "/".join(parts[:2])
        if _cached(user, f"dir:{directory}", lambda: _may_read_archive_directory(caiduser, parts)):
            return True
        # Album grants cover single media files, never the rest of the upload.
        return parts[0] == "output" and _cached(user, f"file:{path}", lambda: _is_shared_album_file(caiduser, path))
    if parts[0] == "users":
        return bool(caiduser.hash) and parts[1] == str(caiduser.hash)
    if parts[0] == "workgroups" and len(parts) >= 4:
        workgroup = caiduser.workgroup
        return workgroup is not None and bool(workgroup.hash) and parts[2] == str(workgroup.hash)
    return False


@require_safe
def protected_media(request, path: str):
    """Check access to a media file, then let nginx or Django send it."""
    path = _normalize(path)
    if not _has_public_token(request, path) and not user_may_read(request.user, path):
        if not request.user.is_authenticated and "text/html" in request.headers.get("Accept", ""):
            return redirect_to_login(request.get_full_path())
        raise PermissionDenied

    accel_prefix = request.headers.get(ACCEL_HEADER)
    if accel_prefix:
        response = HttpResponse()
        # Let nginx choose the content type from the file it sends.
        del response.headers["Content-Type"]
        response["X-Accel-Redirect"] = accel_prefix.rstrip("/") + "/" + quote(path)
    else:
        response = serve(request, path, document_root=settings.MEDIA_ROOT)
    response["Cache-Control"] = "private"
    return response
