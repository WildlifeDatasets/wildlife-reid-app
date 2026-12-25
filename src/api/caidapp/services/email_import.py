import imaplib
import logging
import re
import ssl
from datetime import timedelta
from email import policy
from email.errors import MessageError
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
from pathlib import PureWindowsPath
from time import monotonic

from caidapp.email_subject import MONTHS, parse_subject, subject_preview
from caidapp.models import CaIDUser, EmailImport, Locality, MediaFile, UploadedArchive, WorkGroup
from caidapp.services.media_append import IMAGE_FORMAT_EXTENSIONS, append_image
from cryptography.fernet import Fernet, InvalidToken
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone
from PIL import Image

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993
IMAP_TIMEOUT_SECONDS = 15
BATCH_SIZE = 20
OLDER_EMAIL_DAYS = 7
MAX_MESSAGE_BYTES = 20 * 1024 * 1024
GMAIL_ID = re.compile(rb"\bX-GM-MSGID ([0-9]+)\b")
logger = logging.getLogger("app.email_import")


class MailboxTimeout(TimeoutError):
    """A timeout in a specific IMAP operation."""


def password_cipher():
    """Return the cipher configured for mailbox credentials."""
    try:
        return Fernet(settings.EMAIL_IMPORT_ENCRYPTION_KEY)
    except (ValueError, TypeError) as exc:
        raise ValidationError("Configure a valid EMAIL_IMPORT_ENCRYPTION_KEY on the application server.") from exc


def resolve_camera_locality(owner, name):
    """Find or create a locality within the receiving workgroup."""
    if not name or len(name) > Locality._meta.get_field("name").max_length:
        return None

    with transaction.atomic():
        WorkGroup.objects.select_for_update().get(pk=owner.workgroup_id)
        matches = list(Locality.objects.filter(owner__workgroup_id=owner.workgroup_id, name__iexact=name)[:2])
        if matches:
            return matches[0] if len(matches) == 1 else None
        locality = Locality.new_for_owner(owner, name=name)
        locality.save()
        return locality


def _probe_image_attachment(part):
    """Recognize a supported raster image from an attachment's bytes."""
    content = part.get_payload(decode=True)
    if not content:
        return None
    try:
        with Image.open(BytesIO(content), formats=tuple(IMAGE_FORMAT_EXTENSIONS)) as image:
            extensions = IMAGE_FORMAT_EXTENSIONS[image.format]
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return None
    filename = PureWindowsPath(part.get_filename() or "camera")
    if filename.suffix.lower() not in extensions:
        return ContentFile(content, name=(filename.stem or "camera") + extensions[0])
    return ContentFile(content, name=filename.name)


def import_message(config, owner, gmail_id, raw_message):
    """Register one matching photo, then publish its classification task."""
    from caidapp.tasks import queue_added_image_inference

    try:
        message = BytesParser(policy=policy.default).parsebytes(raw_message)
        sender_headers = message.get_all("From", [])
        if len(sender_headers) != 1 or sender_headers[0].defects:
            return "skipped"
        addresses = sender_headers[0].addresses
        if len(addresses) != 1:
            return "skipped"
        sender = addresses[0]
        if config.allowed_sender and sender.addr_spec.casefold() != config.allowed_sender.casefold():
            return "skipped"
        raw_subject = str(message.get("Subject", ""))
        subject = parse_subject(raw_subject, config.subject_template)
        parts = list(message.walk())
        declared_images = [part for part in parts if part.get_content_maintype() == "image"]
        attachments = [part for part in parts if part.get_content_disposition() == "attachment"]
        detected_images = []
        for part in attachments:
            if part.get_content_maintype() != "image" and not part.is_multipart():
                image_file = _probe_image_attachment(part)
                if image_file is not None:
                    detected_images.append(image_file)
        if len(declared_images) + len(detected_images) != 1:
            image_attachments = sum(part.get_content_maintype() == "image" for part in attachments)
            reason = (
                f"Expected exactly one image in the message. Received subject: {subject_preview(raw_subject)}. "
                f"Attachments: {len(attachments)}, image attachments: {image_attachments}, "
                f"image parts (including inline): {len(declared_images)}."
            )
            if detected_images:
                reason += f" Images identified from attachment contents: {len(detected_images)}."
            if attachments:
                details = [
                    f"{(part.get_filename() or '(unnamed)')[:120]!r} ({part.get_content_type()[:80]})"
                    for part in attachments[:5]
                ]
                if len(attachments) > len(details):
                    details.append(f"{len(attachments) - len(details)} more")
                reason += f" Attachment details: {', '.join(details)}."
            raise ValidationError(reason)
        if declared_images:
            image = declared_images[0]
            content = image.get_payload(decode=True)
            if not content:
                raise ValidationError("The image is empty.")
            image_file = ContentFile(content, name=image.get_filename() or "camera.jpg")
        else:
            image_file = detected_images[0]
        body = message.get_body(preferencelist=("plain",))
        note = f"From: {sender}"
        body_text = body.get_content(errors="replace").strip() if body else ""
        if body_text:
            note += f"\n\n{body_text}"
    except (MessageError, ValueError, LookupError) as exc:
        raise ValidationError("The email has invalid MIME headers or content.") from exc

    month = subject.captured_at.date().replace(day=1)
    key = f"gmail:{sha256(config.mailbox.casefold().encode()).hexdigest()}:{gmail_id}"
    month_scope = {"email_import_workgroup_id": config.workgroup_id, "email_import_month": month}
    media = (
        MediaFile.objects.filter(
            parent__email_import_workgroup_id=config.workgroup_id,
            parent__owner__workgroup_id=config.workgroup_id,
            addition_key=key,
        )
        .order_by("pk")
        .first()
    )
    outcome = "existing" if media else "imported"
    if media is None:
        upload, _ = UploadedArchive.objects.select_related("owner").get_or_create(
            **month_scope,
            defaults={
                "owner": owner,
                "name": f"Email photos {month:%Y-%m}",
                "import_finished": True,
                "taxon_status": "TAID",
                "uploaded_at": timezone.now(),
            },
        )
        if upload.owner is None or upload.owner.workgroup_id != config.workgroup_id:
            raise RuntimeError("The monthly upload is no longer owned by this workgroup.")
        locality = resolve_camera_locality(owner, subject.locality)
        reported_values = {
            name: value for name, value in (("taxon", subject.taxon), ("identity", subject.identity)) if value
        }
        media = append_image(
            upload.pk,
            image_file,
            addition_key=key,
            captured_at=subject.captured_at,
            locality=locality,
            note=note,
            metadata={"email_subject": reported_values} if reported_values else None,
            schedule_inference=False,
        )
    if not (media.metadata_json or {}).get("taxon_inference_complete"):
        # Leave the IMAP cursor in place if publishing fails. The next poll reuses the saved photo.
        queue_added_image_inference(media.pk)
    return outcome


def _imap_date(day):
    return f"{day.day:02d}-{MONTHS[day.month - 1]}-{day.year:04d}"


def _imap_call(operation, command, *args, **kwargs):
    try:
        return command(*args, **kwargs)
    except TimeoutError as exc:
        raise MailboxTimeout(f"Gmail IMAP timed out while {operation}.") from exc


def read_matching_messages(config, password, *, since=None, before=None, target_uid=None):
    """Read bounded batches from Gmail without modifying the mailbox."""
    deadline = monotonic() + 40
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    if settings.EMAIL_IMPORT_CA_FILE:
        try:
            context.load_verify_locations(cafile=settings.EMAIL_IMPORT_CA_FILE)
        except OSError as exc:
            raise ValidationError("Could not load the trusted CA file configured for Gmail IMAP.") from exc
    with _imap_call(
        "opening the connection",
        imaplib.IMAP4_SSL,
        IMAP_HOST,
        IMAP_PORT,
        ssl_context=context,
        timeout=IMAP_TIMEOUT_SECONDS,
    ) as client:
        _imap_call("signing in", client.login, config.mailbox, password)
        status, _ = _imap_call("opening the inbox", client.select, "INBOX", readonly=True)
        if status != "OK":
            raise imaplib.IMAP4.error("Could not select Gmail inbox")
        _, values = client.response("UIDVALIDITY")
        uid_validity = int(values[0])
        if target_uid is not None:
            last_uid = 0
            search_terms = ["UID", str(target_uid)]
        elif since is None:
            last_uid = config.last_uid if config.uid_validity == uid_validity else 0
            search_terms = ["UID", f"{last_uid + 1}:*"]
        else:
            last_uid = 0
            search_terms = ["SINCE", _imap_date(since)]
            if before is not None:
                search_terms.extend(["BEFORE", _imap_date(before)])
        if config.allowed_sender:
            sender = config.allowed_sender.replace("\\", "\\\\").replace('"', '\\"')
            search_terms.extend(["FROM", f'"{sender}"'])
        status, results = _imap_call("searching the inbox", client.uid, "SEARCH", None, *search_terms)
        if status != "OK":
            raise imaplib.IMAP4.error("Could not search Gmail inbox")
        uids = sorted(
            (int(uid) for uid in (results[0] or b"").split() if int(uid) > last_uid), reverse=since is not None
        )
        for uid in uids[:BATCH_SIZE]:
            if monotonic() >= deadline:
                break
            status, data = _imap_call(
                f"reading message UID {uid}",
                client.uid,
                "FETCH",
                str(uid),
                f"(X-GM-MSGID BODY.PEEK[]<0.{MAX_MESSAGE_BYTES + 1}>)",
            )
            if status != "OK":
                raise imaplib.IMAP4.error("Could not fetch Gmail message")
            entry = next((item for item in data if isinstance(item, tuple)), None)
            if entry is None:
                # The message may have been removed from the inbox since SEARCH.
                yield uid_validity, uid, None, None
                continue
            metadata, raw_message = entry
            # A server can list the stable ID after the message literal.
            response_metadata = b" ".join([metadata, *(item for item in data if isinstance(item, bytes))])
            message_id = GMAIL_ID.search(response_metadata)
            if message_id is None:
                raise imaplib.IMAP4.error("Gmail did not return a stable message identifier")
            yield uid_validity, uid, message_id[1].decode("ascii"), raw_message


def poll_mailbox(config_id, *, older=False, target_uid=None, since=None, before=None):
    """Claim the mailbox and import a regular batch or a bounded batch of older messages."""
    with transaction.atomic():
        configs = EmailImport.objects.select_for_update().filter(pk=config_id)
        config = (configs if older else configs.filter(enabled=True)).first()
        now = timezone.now()
        if config is None:
            return {"status": "unavailable"}
        if config.polling_until and config.polling_until > now:
            return {"status": "busy"}
        config.polling_until = now + timedelta(seconds=90)
        config.save(update_fields=["polling_until"])

    counts = dict.fromkeys(("imported", "existing", "skipped"), 0)
    error = ""
    timed_out = False
    last_rejection = "" if older else config.last_rejection
    last_rejection_at = None if older else config.last_rejection_at
    try:
        owner = (
            CaIDUser.objects.filter(workgroup_id=config.workgroup_id, workgroup_admin=True, user__is_active=True)
            .order_by("pk")
            .first()
        )
        if owner is None:
            raise ValidationError("The workgroup needs an active administrator to own email uploads.")
        try:
            password = password_cipher().decrypt(config.encrypted_password.encode("ascii")).decode()
        except InvalidToken as exc:
            raise ValidationError(
                "Could not decrypt the Gmail password. Save it again in email import settings."
            ) from exc

        if older and since is None and target_uid is None:
            since = timezone.localdate(now) - timedelta(days=OLDER_EMAIL_DAYS - 1)
        for validity, uid, message_id, raw_message in read_matching_messages(
            config, password, since=since, before=before, target_uid=target_uid
        ):
            outcome = "skipped"
            try:
                if raw_message is not None:
                    if len(raw_message) > MAX_MESSAGE_BYTES:
                        raise ValidationError("The message exceeds the 20 MiB size limit.")
                    outcome = import_message(config, owner, message_id, raw_message)
            except ValidationError as exc:
                last_rejection = f"Message UID {uid}: {exc.messages[0]}"
                last_rejection_at = timezone.now()
                logger.warning("Email import skipped for workgroup %s: %s", config.workgroup_id, last_rejection)
            counts[outcome] += 1
            if older:
                continue
            updated = EmailImport.objects.filter(pk=config.pk, polling_until=config.polling_until).update(
                uid_validity=validity, last_uid=uid, last_rejection=last_rejection, last_rejection_at=last_rejection_at
            )
            if not updated:
                return
        config.last_checked_at = timezone.now()
    except ValidationError as exc:
        error = exc.messages[0]
    except ssl.SSLCertVerificationError:
        error = "Gmail IMAP certificate verification failed. Check the container's trusted CAs."
        raise
    except imaplib.IMAP4.error:
        error = "Could not read the Gmail inbox. Check the address and app password."
    except MailboxTimeout as exc:
        error = str(exc)
        timed_out = True
    except Exception:
        error = "Email import was interrupted. The next check will retry."
        raise
    finally:
        updates = {"polling_until": None}
        if not older:
            updates.update(last_checked_at=config.last_checked_at, last_error=error)
        EmailImport.objects.filter(pk=config.pk, polling_until=config.polling_until).update(**updates)
        if error:
            logger.warning("Email import check failed for workgroup %s: %s", config.workgroup_id, error)
    return {
        "status": "timeout" if timed_out else "failed" if error else "finished",
        **counts,
        "last_rejection": last_rejection,
        "last_rejection_at": (
            timezone.localtime(last_rejection_at).strftime("%Y-%m-%d %H:%M:%S %Z") if last_rejection_at else ""
        ),
        "error": error,
    }
