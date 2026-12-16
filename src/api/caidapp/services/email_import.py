import imaplib
import logging
import re
import ssl
from datetime import timedelta
from email import policy
from email.errors import MessageError
from email.parser import BytesParser
from hashlib import sha256
from time import monotonic

from caidapp.email_subject import parse_subject, subject_preview
from caidapp.models import CaIDUser, EmailImport, Locality, UploadedArchive, WorkGroup
from caidapp.services.media_append import append_image
from cryptography.fernet import Fernet, InvalidToken
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993
BATCH_SIZE = 20
MAX_MESSAGE_BYTES = 20 * 1024 * 1024
GMAIL_ID = re.compile(rb"\bX-GM-MSGID ([0-9]+)\b")
logger = logging.getLogger("app.email_import")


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


def import_message(config, owner, gmail_id, raw_message):
    """Register one matching photo, then publish its classification task."""
    from caidapp.tasks import queue_added_image_inference

    try:
        message = BytesParser(policy=policy.default).parsebytes(raw_message)
        sender_headers = message.get_all("From", [])
        if len(sender_headers) != 1 or sender_headers[0].defects:
            return
        addresses = sender_headers[0].addresses
        if len(addresses) != 1:
            return
        sender = addresses[0]
        if config.allowed_sender and sender.addr_spec.casefold() != config.allowed_sender.casefold():
            return
        raw_subject = str(message.get("Subject", ""))
        subject = parse_subject(raw_subject, config.subject_template)
        images = [part for part in message.walk() if part.get_content_maintype() == "image"]
        if len(images) != 1:
            attachments = [part for part in message.walk() if part.get_content_disposition() == "attachment"]
            image_attachments = sum(part.get_content_maintype() == "image" for part in attachments)
            raise ValidationError(
                f"Expected exactly one image in the message. Received subject: {subject_preview(raw_subject)}. "
                f"Attachments: {len(attachments)}, image attachments: {image_attachments}, "
                f"image parts (including inline): {len(images)}."
            )
        image = images[0]
        content = image.get_payload(decode=True)
        if not content:
            raise ValidationError("The image is empty.")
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
    upload = UploadedArchive.objects.select_related("owner").filter(**month_scope).first()
    if upload is not None and (upload.owner is None or upload.owner.workgroup_id != config.workgroup_id):
        raise RuntimeError("The monthly upload is no longer owned by this workgroup.")
    media = upload.mediafile_set.filter(addition_key=key).first() if upload else None
    if media is None:
        locality = resolve_camera_locality(owner, subject.locality)
        if upload is None:
            upload, _ = UploadedArchive.objects.get_or_create(
                **month_scope,
                defaults={
                    "owner": owner,
                    "name": f"Email photos {month:%Y-%m}",
                    "import_finished": True,
                    "taxon_status": "TAID",
                    "uploaded_at": timezone.now(),
                },
            )
        reported_values = {
            name: value for name, value in (("taxon", subject.taxon), ("identity", subject.identity)) if value
        }
        media = append_image(
            upload.pk,
            ContentFile(content, name=image.get_filename() or "camera.jpg"),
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


def read_matching_messages(config, password):
    """Read bounded batches from Gmail without modifying the mailbox."""
    deadline = monotonic() + 40
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    if settings.EMAIL_IMPORT_CA_FILE:
        try:
            context.load_verify_locations(cafile=settings.EMAIL_IMPORT_CA_FILE)
        except OSError as exc:
            raise ValidationError("Could not load the trusted CA file configured for Gmail IMAP.") from exc
    with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT, ssl_context=context, timeout=10) as client:
        client.login(config.mailbox, password)
        status, _ = client.select("INBOX", readonly=True)
        if status != "OK":
            raise imaplib.IMAP4.error("Could not select Gmail inbox")
        _, values = client.response("UIDVALIDITY")
        uid_validity = int(values[0])
        last_uid = config.last_uid if config.uid_validity == uid_validity else 0
        search_terms = ["UID", f"{last_uid + 1}:*"]
        if config.allowed_sender:
            sender = config.allowed_sender.replace("\\", "\\\\").replace('"', '\\"')
            search_terms.extend(["FROM", f'"{sender}"'])
        status, results = client.uid("SEARCH", None, *search_terms)
        if status != "OK":
            raise imaplib.IMAP4.error("Could not search Gmail inbox")
        uids = sorted(int(uid) for uid in (results[0] or b"").split() if int(uid) > last_uid)
        for uid in uids[:BATCH_SIZE]:
            if monotonic() >= deadline:
                break
            status, data = client.uid("FETCH", str(uid), f"(X-GM-MSGID BODY.PEEK[]<0.{MAX_MESSAGE_BYTES + 1}>)")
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


def poll_mailbox(config_id):
    """Claim the mailbox, import new messages, and record the most recent check."""
    with transaction.atomic():
        config = EmailImport.objects.select_for_update().filter(pk=config_id, enabled=True).first()
        now = timezone.now()
        if config is None or (config.polling_until and config.polling_until > now):
            return
        config.polling_until = now + timedelta(seconds=90)
        config.save(update_fields=["polling_until"])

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

        for validity, uid, message_id, raw_message in read_matching_messages(config, password):
            try:
                if raw_message is not None:
                    if len(raw_message) > MAX_MESSAGE_BYTES:
                        raise ValidationError("The message exceeds the 20 MiB size limit.")
                    import_message(config, owner, message_id, raw_message)
            except ValidationError as exc:
                config.last_rejection = f"Message UID {uid}: {exc.messages[0]}"
                logger.warning("Email import skipped for workgroup %s: %s", config.workgroup_id, config.last_rejection)
            updated = EmailImport.objects.filter(pk=config.pk, polling_until=config.polling_until).update(
                uid_validity=validity, last_uid=uid, last_rejection=config.last_rejection
            )
            if not updated:
                return
        config.last_checked_at = timezone.now()
        config.last_error = ""
    except ValidationError as exc:
        config.last_error = exc.messages[0]
    except ssl.SSLCertVerificationError:
        config.last_error = "Gmail IMAP certificate verification failed. Check the container's trusted CAs."
        raise
    except imaplib.IMAP4.error:
        config.last_error = "Could not read the Gmail inbox. Check the address and app password."
    except Exception:
        config.last_error = "Email import was interrupted. The next check will retry."
        raise
    finally:
        EmailImport.objects.filter(pk=config.pk, polling_until=config.polling_until).update(
            polling_until=None, last_checked_at=config.last_checked_at, last_error=config.last_error
        )
        if config.last_error:
            logger.warning("Email import check failed for workgroup %s: %s", config.workgroup_id, config.last_error)
