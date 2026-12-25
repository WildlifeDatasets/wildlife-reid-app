import ssl
from datetime import date, timedelta
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from caidapp.app_tests.factories import CaidUserFactory, LocalityFactory
from caidapp.email_subject import DEFAULT_EMAIL_SUBJECT_TEMPLATE
from caidapp.models import EmailImport, Locality, MediaFile, UploadedArchive
from caidapp.services.email_import import password_cipher, poll_mailbox, read_matching_messages
from caidapp.tasks import import_older_emails
from celery.exceptions import Retry
from cryptography.fernet import Fernet
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone
from django.utils.formats import date_format
from PIL import Image

SENDER = "camera@example.com"
MAILBOX = "photos@gmail.com"
APP_PASSWORD = "abcd efgh ijkl mnop"
NOTE = "Battery: Full\nTemperature: 1 degree Celsius"


def camera_message(subject, sender=SENDER, *, sender_name="Camera"):
    """Build a message with the camera's subject, diagnostics and one image."""
    content = BytesIO()
    Image.new("RGB", (8, 8), "red").save(content, format="JPEG")
    message = EmailMessage()
    message["From"] = f"{sender_name} <{sender}>" if sender_name else sender
    message["Subject"] = subject
    message.set_content(NOTE)
    message.add_attachment(content.getvalue(), maintype="image", subtype="jpeg", filename="photo.jpg")
    return message.as_bytes()


class EmailImportTest(TestCase):
    def setUp(self):
        """Create a workgroup with a receiving mailbox and known camera locality."""
        root = self.enterContext(TemporaryDirectory())
        self.media_root = Path(root) / "media"
        self.enterContext(self.settings(EMAIL_IMPORT_ENCRYPTION_KEY=Fernet.generate_key(), MEDIA_ROOT=self.media_root))
        self.admin = CaidUserFactory(admin=True)
        self.locality = LocalityFactory(owner=self.admin, name="podyji1")
        self.config = EmailImport.objects.create(
            workgroup=self.admin.workgroup,
            enabled=True,
            mailbox=MAILBOX,
            allowed_sender=SENDER,
            encrypted_password=password_cipher().encrypt(APP_PASSWORD.replace(" ", "").encode()).decode(),
        )

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.read_matching_messages")
    def test_imports_binary_jpeg_and_rejects_non_image_with_jpeg_extension(self, read, queue):
        """Recognize a JPEG from its payload even with a generic MIME type."""
        subject = "Dec 17 2026 13:06:01, podyji1"
        message = BytesParser(policy=policy.default).parsebytes(camera_message(subject))
        attachment = next(message.iter_attachments())
        attachment.replace_header("Content-Type", "application/octet-stream")
        attachment.replace_header("Content-Disposition", "attachment; filename=IMAG0257.jpg")
        original_bytes = attachment.get_payload(decode=True)
        valid = message.as_bytes()
        attachment.set_payload("This is not a JPEG.")
        del attachment["Content-Transfer-Encoding"]
        read.return_value = iter([(7, 536, "101", valid), (7, 537, "102", message.as_bytes())])

        poll_mailbox(self.config.pk)

        image = MediaFile.objects.get()
        self.assertTrue(image.original_filename.endswith("/IMAG0257.jpg"))
        with image.mediafile.open("rb") as saved:
            self.assertEqual(saved.read(), original_bytes)
        private_original = self.media_root.parent / "media_originals" / image.original_file
        self.assertEqual(private_original.read_bytes(), original_bytes)
        self.assertEqual(image.metadata_json["original_file_sha256"], sha256(original_bytes).hexdigest())
        queue.assert_called_once_with(image.pk)
        self.config.refresh_from_db()
        self.assertIn("Message UID 537", self.config.last_rejection)
        self.assertIn("'IMAG0257.jpg' (application/octet-stream)", self.config.last_rejection)

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.read_matching_messages")
    def test_attachment_rejection_reports_subject_and_mime_counts(self, read, queue):
        """Report inline images separately from attachments on a rejected message."""
        subject = "Dec 11 2026 10:05:11, podyji1"
        message = BytesParser(policy=policy.default).parsebytes(camera_message(subject))
        message.add_attachment(b"image", maintype="image", subtype="png", disposition="inline")
        message.add_attachment(b"document", maintype="application", subtype="pdf", filename="report.pdf")
        read.return_value = iter([(7, 483, "101", message.as_bytes())])
        with self.assertLogs("app.email_import", level="WARNING") as logs:
            poll_mailbox(self.config.pk)

        self.config.refresh_from_db()
        self.assertIn("Message UID 483", self.config.last_rejection)
        self.assertIn(f"Received subject: {subject!r}", self.config.last_rejection)
        self.assertIn("Attachments: 2, image attachments: 1, image parts (including inline): 2", logs.output[0])
        self.assertIn("Attachment details: 'photo.jpg' (image/jpeg), 'report.pdf' (application/pdf).", logs.output[0])
        self.assertIn(self.config.last_rejection, logs.output[0])
        self.assertFalse(MediaFile.objects.exists())
        queue.assert_not_called()
        skipped_at = self.config.last_rejection_at
        self.assertIsNotNone(skipped_at)

        read.return_value = iter(())
        later = skipped_at + timedelta(minutes=1)
        with patch("caidapp.services.email_import.timezone.now", return_value=later):
            poll_mailbox(self.config.pk)
        self.config.refresh_from_db()
        self.assertEqual(self.config.last_rejection_at, skipped_at)
        self.assertEqual(self.config.last_checked_at, later)

        self.client.force_login(self.admin.user)
        self.assertContains(
            self.client.get(reverse("caidapp:email_import_settings")),
            f"Last skipped message ({date_format(timezone.localtime(skipped_at), 'j M Y, H:i:s T')}): Message UID 483",
        )

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.read_matching_messages")
    def test_import_groups_by_capture_month_and_dispatches_only_matching_images(self, read, queue):
        """Import the accepted photos and use each photo's capture month."""
        foreign_locality = LocalityFactory(name="new-camera")
        LocalityFactory(owner=self.admin, name="ambiguous")
        LocalityFactory(owner=self.admin, name="AMBIGUOUS")
        read.return_value = iter(
            [
                (7, 1, "101", camera_message("Jan 01 2027 00:01:00, podyji1")),
                (7, 2, "102", camera_message("Dec 11 2026  8:24:31, podyji1")),
                (7, 3, "103", camera_message("Dec 12 2026 14:01:06, podyji1", "other@example.com")),
                (7, 4, "104", camera_message("Fwd: Fw: Dec 31 2026 23:59:00, PODYJI1")),
                (7, 5, "105", camera_message("bad subject")),
                (7, 6, "106", camera_message("Dec 30 2026 08:04:00, new-camera")),
                (7, 7, "107", camera_message("Dec 30 2026 08:05:00, NEW-CAMERA")),
                (7, 8, "108", camera_message("Dec 30 2026 08:06:00, ambiguous")),
                (7, 9, "109", camera_message("Dec 32 2026 08:00:00, podyji1")),
            ]
        )
        with self.assertLogs("app.email_import", level="WARNING") as logs:
            poll_mailbox(self.config.pk)

        uploads = UploadedArchive.objects.filter(email_import_workgroup=self.admin.workgroup)
        self.assertEqual(uploads.count(), 2)
        december = uploads.get(email_import_month=date(2026, 12, 1))
        january = uploads.get(email_import_month=date(2027, 1, 1))
        self.assertEqual(december.mediafile_set.count(), 5)
        self.assertEqual(january.mediafile_set.count(), 1)
        self.assertEqual(timezone.localtime(december.earliest_captured_at).day, 11)
        self.assertEqual(timezone.localtime(december.latest_captured_at).day, 31)
        first = december.mediafile_set.first()
        self.assertEqual(first.locality, self.locality)
        self.assertEqual(timezone.localtime(first.captured_at).strftime("%H:%M:%S"), "08:24:31")
        self.assertEqual(first.note, f"From: Camera <{SENDER}>\n\n{NOTE}")
        self.assertTrue(first.observations.get().is_no_detection_placeholder)
        new_locality = Locality.objects.get(owner__workgroup=self.admin.workgroup, name="new-camera")
        self.assertNotEqual(new_locality, foreign_locality)
        self.assertFalse(new_locality.location)
        self.assertEqual(december.mediafile_set.filter(locality=new_locality).count(), 2)
        self.assertEqual(december.mediafile_set.filter(locality__isnull=True).count(), 1)
        queued_media = [call.args[0] for call in queue.call_args_list]
        self.assertCountEqual(queued_media, MediaFile.objects.values_list("pk", flat=True))
        self.config.refresh_from_db()
        self.assertEqual(self.config.last_uid, 9)
        self.assertIsNotNone(self.config.last_checked_at)
        self.assertIn("Message UID 9: Invalid capture date or time", self.config.last_rejection)
        self.assertIn("Received subject: 'Dec 32 2026 08:00:00, podyji1'.", self.config.last_rejection)
        self.assertIn("Message UID 5:", logs.output[0])
        self.assertIn("Received subject: 'bad subject'.", logs.output[0])
        self.assertIn(self.config.last_rejection, logs.output[1])

        detail = reverse("caidapp:uploadedarchive_detail", args=[december.pk])
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.client.force_login(CaidUserFactory(admin=True).user)
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.client.force_login(self.admin.user)
        self.assertContains(self.client.get(detail), "Email photos 2026-12")

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.read_matching_messages")
    def test_preview_and_import_use_the_same_saved_subject_template(self, read, queue):
        """Preview an unsaved template, then use it in the normal mailbox poll."""
        self.client.force_login(self.admin.user)
        url = reverse("caidapp:email_import_settings")
        page = self.client.get(url)
        self.assertContains(page, DEFAULT_EMAIL_SUBJECT_TEMPLATE)
        self.assertContains(page, "Test template")
        self.assertContains(page, "Help with placeholders and date formatting")
        template = "{locality} | {datetime:YYYY-MM-DD HH:mm} | {taxon} | {identity}"
        example = "podyji1 | 2026-12-11 10:05 | Lynx lynx | Karel"
        preview = {"action": "preview_subject", "subject_template": template, "example_subject": example}
        response = self.client.post(url, preview)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "captured_at": "2026-12-11 10:05:00 CET",
                "locality": "podyji1",
                "taxon": "Lynx lynx",
                "identity": "Karel",
            },
        )
        self.config.refresh_from_db()
        self.assertEqual(self.config.subject_template, DEFAULT_EMAIL_SUBJECT_TEMPLATE)
        self.assertFalse(MediaFile.objects.exists())

        data = {"enabled": "on", "mailbox": MAILBOX, "allowed_sender": SENDER, "subject_template": template}
        invalid = self.client.post(url, {**data, "subject_template": "{datetime:YYYY-MM-DD}{locality}"})
        self.assertContains(invalid, "Separate placeholders with punctuation")
        self.assertRedirects(self.client.post(url, data), url)

        read.return_value = iter([(7, 1, "101", camera_message(example))])
        poll_mailbox(self.config.pk)
        image = MediaFile.objects.get()
        self.assertEqual(image.parent.email_import_month, date(2026, 12, 1))
        self.assertEqual(image.locality, self.locality)
        self.assertEqual(image.metadata_json["email_subject"], {"taxon": "Lynx lynx", "identity": "Karel"})
        self.assertTrue(image.observations.get().is_no_detection_placeholder)
        queue.assert_called_once_with(image.pk)

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.read_matching_messages")
    def test_broker_failure_leaves_message_retryable_without_duplicating_image(self, read, queue):
        """Retry dispatch if the broker was unavailable after storage."""
        row = (7, 2, "102", camera_message("Dec 11 2026 10:05:11, podyji1"))
        read.side_effect = [iter([row]), iter([row])]
        queue.side_effect = [OSError("broker unavailable"), None]
        with self.assertRaises(OSError):
            poll_mailbox(self.config.pk)
        self.config.refresh_from_db()
        self.assertEqual(self.config.last_uid, 0)
        media = MediaFile.objects.get()

        poll_mailbox(self.config.pk)

        self.assertEqual(MediaFile.objects.count(), 1)
        self.assertEqual([call.args for call in queue.call_args_list], [(media.pk,), (media.pk,)])
        self.config.refresh_from_db()
        self.assertEqual(self.config.last_uid, 2)
        self.assertEqual(self.config.last_error, "")

    @patch("caidapp.services.email_import.imaplib.IMAP4_SSL")
    def test_older_message_search_ignores_the_regular_cursor(self, connect):
        """Search the recent inbox or a specific older UID independently."""
        self.config.uid_validity = 7
        self.config.last_uid = 10
        client = connect.return_value.__enter__.return_value
        client.select.return_value = ("OK", [b"2"])
        client.response.return_value = ("UIDVALIDITY", [b"7"])
        client.uid.side_effect = [
            ("OK", [b"5 6"]),
            ("OK", [None]),
            ("OK", [None]),
            ("OK", [b"5"]),
            ("OK", [None]),
        ]
        recent = list(
            read_matching_messages(self.config, "test-password", since=date(2026, 12, 11), before=date(2026, 12, 15))
        )
        specific = list(read_matching_messages(self.config, "test-password", target_uid=5))

        self.assertEqual([row[1] for row in recent], [6, 5])
        self.assertEqual([row[1] for row in specific], [5])
        self.assertEqual(
            client.uid.call_args_list[0].args,
            ("SEARCH", None, "SINCE", "11-Dec-2026", "BEFORE", "15-Dec-2026", "FROM", f'"{SENDER}"'),
        )
        self.assertEqual(client.uid.call_args_list[3].args, ("SEARCH", None, "UID", "5", "FROM", f'"{SENDER}"'))

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.read_matching_messages")
    def test_older_import_keeps_the_cursor_and_deduplicates_across_months(self, read, queue):
        """Replay older messages without duplicating media or disturbing the regular poll."""
        december = (7, 10, "101", camera_message("Dec 17 2026 8:24:31, podyji1"))
        read.return_value = iter([december])
        poll_mailbox(self.config.pk)
        self.config.refresh_from_db()
        checked_at = self.config.last_checked_at
        MediaFile.objects.update(metadata_json={"taxon_inference_complete": True})
        queue.reset_mock()

        read.return_value = iter(
            [
                (7, 5, "101", camera_message("Nov 12 2026 8:24:31, podyji1")),
                (7, 4, "102", camera_message("Nov 12 2026 9:24:31, podyji1")),
                (7, 3, "103", camera_message("invalid subject")),
            ]
        )
        outcome = poll_mailbox(self.config.pk, older=True)

        self.assertEqual(outcome["status"], "finished")
        self.assertEqual([outcome[key] for key in ("imported", "existing", "skipped")], [1, 1, 1])
        self.assertTrue(outcome["last_rejection_at"])
        self.assertEqual(MediaFile.objects.count(), 2)
        older_photo = MediaFile.objects.get(parent__email_import_month=date(2026, 11, 1))
        queue.assert_called_once_with(older_photo.pk)
        self.config.refresh_from_db()
        self.assertEqual((self.config.uid_validity, self.config.last_uid), (7, 10))
        self.assertEqual(self.config.last_checked_at, checked_at)
        self.assertEqual(self.config.last_rejection, "")
        self.assertIsNone(self.config.last_rejection_at)

    @patch("caidapp.views_email_import.import_older_emails")
    def test_workgroup_admin_can_queue_an_older_import_and_see_the_result(self, task):
        """Queue the optional UID and display the result on the email settings page."""
        task.delay.return_value.id = "older-job"
        task.AsyncResult.return_value = SimpleNamespace(
            successful=lambda: True, result={"status": "finished", "imported": 1, "existing": 2, "skipped": 0}
        )
        self.client.force_login(self.admin.user)
        url = reverse("caidapp:email_import_settings")
        self.assertContains(self.client.get(url), "Import older emails")
        date_range = {"action": "import_older", "received_from": "2026-12-11", "received_through": "2026-12-14"}
        invalid = self.client.post(url, {**date_range, "received_through": "2026-12-10"})
        self.assertContains(invalid, "The end date must be on or after the start date.")
        task.delay.assert_not_called()
        self.assertRedirects(self.client.post(url, date_range), url)
        task.delay.assert_called_once_with(self.config.pk, None, "2026-12-11", "2026-12-15")
        task.delay.reset_mock()
        self.assertRedirects(self.client.post(url, {**date_range, "target_uid": "526"}), url)
        task.delay.assert_called_once_with(self.config.pk, 526, None, None)
        self.assertContains(self.client.get(url), "Imported: 1. Already imported: 2.")

    @patch("caidapp.services.email_import.imaplib.IMAP4_SSL")
    def test_fetch_timeout_reports_the_uid_without_changing_the_regular_cursor(self, connect):
        """Report a manual read timeout separately from a rejected message."""
        self.config.last_uid = 600
        self.config.save(update_fields=["last_uid"])
        client = connect.return_value.__enter__.return_value
        client.select.return_value = ("OK", [b"1"])
        client.response.return_value = ("UIDVALIDITY", [b"7"])
        client.uid.side_effect = [("OK", [b"536"]), TimeoutError("read timed out")]

        outcome = poll_mailbox(self.config.pk, older=True, target_uid=536)

        self.assertEqual(outcome["status"], "timeout")
        self.assertEqual(outcome["error"], "Gmail IMAP timed out while reading message UID 536.")
        self.assertEqual(outcome["skipped"], 0)
        self.config.refresh_from_db()
        self.assertEqual(self.config.last_uid, 600)
        self.assertEqual(self.config.last_rejection, "")
        self.assertIsNone(self.config.polling_until)

    @patch("caidapp.services.email_import.poll_mailbox")
    def test_manual_import_retries_timeouts_and_returns_a_useful_error(self, poll):
        """Retry transient IMAP timeouts twice and report the last diagnostic."""
        poll.return_value = {"status": "timeout", "error": "Gmail IMAP timed out while searching the inbox."}
        with patch.object(import_older_emails, "retry", side_effect=Retry()) as retry:
            with self.assertRaises(Retry):
                import_older_emails.run(self.config.pk)
            retry.assert_called_once_with(countdown=10)

        with patch.object(import_older_emails.request, "retries", 2):
            outcome = import_older_emails.run(self.config.pk)
        self.assertEqual(outcome, {**poll.return_value, "status": "failed"})

    @patch("caidapp.services.email_import.imaplib.IMAP4_SSL")
    def test_reads_gmail_inbox_in_read_only_mode_from_saved_uid(self, connect):
        """Read only previously unseen UIDs without modifying the inbox."""
        self.config.uid_validity = 7
        self.config.last_uid = 10
        client = connect.return_value.__enter__.return_value
        client.select.return_value = ("OK", [b"2"])
        client.response.return_value = ("UIDVALIDITY", [b"7"])
        client.uid.side_effect = [("OK", [b"10 11"]), ("OK", [(b"1 (X-GM-MSGID 203 BODY[]<0> {3}", b"raw")])]

        self.assertEqual(list(read_matching_messages(self.config, "test-password")), [(7, 11, "203", b"raw")])
        client.select.assert_called_once_with("INBOX", readonly=True)
        self.assertEqual(client.uid.call_args_list[0].args, ("SEARCH", None, "UID", "11:*", "FROM", f'"{SENDER}"'))
        self.assertIn("BODY.PEEK", client.uid.call_args_list[1].args[2])

    @patch("caidapp.tasks.queue_added_image_inference")
    @patch("caidapp.services.email_import.imaplib.IMAP4_SSL")
    def test_blank_sender_removes_the_filter_and_records_the_message_sender(self, connect, queue):
        """Accept other senders when the administrator clears the filter."""
        self.client.force_login(self.admin.user)
        url = reverse("caidapp:email_import_settings")
        settings_data = {"enabled": "on", "mailbox": MAILBOX, "subject_template": DEFAULT_EMAIL_SUBJECT_TEMPLATE}
        self.assertRedirects(self.client.post(url, settings_data), url)
        self.config.refresh_from_db()
        self.assertEqual(self.config.allowed_sender, "")

        message = camera_message("Přep.: Dec 11 2026 10:05:11, podyji1", "other@example.com", sender_name="")
        client = connect.return_value.__enter__.return_value
        client.select.return_value = ("OK", [b"1"])
        client.response.return_value = ("UIDVALIDITY", [b"7"])
        client.uid.side_effect = [("OK", [b"11"]), ("OK", [(b"1 (X-GM-MSGID 203 BODY[]<0>", message)])]
        poll_mailbox(self.config.pk)

        self.assertEqual(client.uid.call_args_list[0].args, ("SEARCH", None, "UID", "1:*"))
        image = MediaFile.objects.get()
        self.assertEqual(image.note, f"From: other@example.com\n\n{NOTE}")
        queue.assert_called_once_with(image.pk)

    @patch("caidapp.services.email_import.imaplib.IMAP4_SSL", side_effect=ssl.SSLCertVerificationError())
    @patch("caidapp.services.email_import.ssl.SSLContext")
    def test_tls_failure_records_the_error_without_advancing_the_cursor(self, ssl_context, connect):
        """Load the configured CA and record a verification failure before login."""
        self.config.last_uid = 10
        self.config.save(update_fields=["last_uid"])
        with self.settings(EMAIL_IMPORT_CA_FILE="/private_data/mail-proxy-ca.pem"):
            with self.assertRaises(ssl.SSLCertVerificationError):
                poll_mailbox(self.config.pk)

        ssl_context.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
        ssl_context.return_value.load_default_certs.assert_called_once_with()
        ssl_context.return_value.load_verify_locations.assert_called_once_with(cafile="/private_data/mail-proxy-ca.pem")
        connect.return_value.login.assert_not_called()
        self.config.refresh_from_db()
        self.assertIn("certificate verification failed", self.config.last_error)
        self.assertEqual(self.config.last_uid, 10)
        self.assertIsNone(self.config.polling_until)

    def test_only_admin_can_configure_own_group_and_password_is_never_displayed(self):
        """Limit settings to group administrators and leave stored passwords in the database."""
        url = reverse("caidapp:email_import_settings")
        member = CaidUserFactory(workgroup=self.admin.workgroup)
        member.workgroup = self.admin.workgroup
        member.workgroup_admin = False
        member.save(update_fields=["workgroup", "workgroup_admin"])
        self.client.force_login(member.user)
        self.assertEqual(self.client.get(url).status_code, 403)
        data = {
            "enabled": "on",
            "mailbox": MAILBOX,
            "allowed_sender": SENDER,
            "app_password": APP_PASSWORD,
            "subject_template": DEFAULT_EMAIL_SUBJECT_TEMPLATE,
        }
        self.assertEqual(self.client.post(url, data).status_code, 403)

        other_admin = CaidUserFactory(admin=True)
        self.client.force_login(other_admin.user)
        self.assertNotContains(self.client.get(url), MAILBOX)

        self.client.force_login(self.admin.user)
        response = self.client.post(url, data)
        self.assertRedirects(response, url)
        self.config.refresh_from_db()
        self.assertNotIn(APP_PASSWORD.replace(" ", ""), self.config.encrypted_password)
        self.assertNotContains(self.client.get(url), self.config.encrypted_password)
        self.assertNotContains(self.client.get(url), APP_PASSWORD)
