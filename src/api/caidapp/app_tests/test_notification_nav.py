from caidapp.app_tests.factories import CaidUserFactory, NotificationFactory, NotificationRecipientFactory
from django.test import TestCase
from django.urls import reverse


class NotificationNavbarTest(TestCase):
    def setUp(self):
        """Authenticate a notification recipient for navigation and read-state tests."""
        self.caiduser = CaidUserFactory()
        self.client.force_login(self.caiduser.user)

    def test_unread_notification_shows_indicator_in_top_navigation(self):
        """Show one accessible bell with an unread indicator when unread notifications exist."""
        NotificationRecipientFactory(
            notification=NotificationFactory(),
            user=self.caiduser,
            read=False,
        )

        response = self.client.get(reverse("caidapp:notifications"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "notification-unread-indicator")
        self.assertContains(response, 'aria-label="Notifications, unread notifications available"')
        self.assertEqual(response.content.count(b'<i class="bi bi-bell"></i>'), 1)

    def test_read_notifications_do_not_show_indicator(self):
        """Omit the unread badge when all notifications have been read."""
        NotificationRecipientFactory(
            notification=NotificationFactory(),
            user=self.caiduser,
            read=True,
        )

        response = self.client.get(reverse("caidapp:notifications"))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "notification-unread-indicator")
        self.assertContains(response, 'aria-label="Notifications"')

    def test_mark_all_notifications_as_read_only_updates_current_user(self):
        """Mark only the current user's notifications as read and record read timestamps."""
        own_unread = NotificationRecipientFactory(
            notification=NotificationFactory(),
            user=self.caiduser,
            read=False,
        )
        other_user = CaidUserFactory()
        other_unread = NotificationRecipientFactory(
            notification=NotificationFactory(),
            user=other_user,
            read=False,
        )

        response = self.client.post(reverse("caidapp:notifications-mark-all-as-read"))

        self.assertRedirects(response, reverse("caidapp:notifications"))
        own_unread.refresh_from_db()
        other_unread.refresh_from_db()
        self.assertTrue(own_unread.read)
        self.assertIsNotNone(own_unread.read_at)
        self.assertFalse(other_unread.read)

    def test_notification_list_includes_mark_all_as_read_button(self):
        """Only offer the action when the inbox contains unread messages."""
        self.assertNotContains(self.client.get(reverse("caidapp:notifications")), "Mark all as read")
        NotificationRecipientFactory(notification=NotificationFactory(), user=self.caiduser, read=False)
        response = self.client.get(reverse("caidapp:notifications"))

        self.assertContains(response, "Mark all as read")
        self.assertContains(
            response,
            reverse("caidapp:notifications-mark-all-as-read"),
        )

    def test_unread_filter_and_detail_preserve_recipient_read_state(self):
        """Show only the user's unread records and mark only their own receipt as read."""
        notification = NotificationFactory(
            message="Review completed",
            link_url_name="caidapp:home",
            link_label="Open dashboard",
        )
        own = NotificationRecipientFactory(notification=notification, user=self.caiduser)
        other = NotificationRecipientFactory(notification=notification)
        NotificationRecipientFactory(
            notification=NotificationFactory(message="Already read"), user=self.caiduser, read=True
        )
        foreign = NotificationRecipientFactory(notification=NotificationFactory(message="Foreign notification"))
        inbox = reverse("caidapp:notifications")
        response = self.client.get(inbox, {"state": "unread"})
        self.assertContains(response, notification.message)
        self.assertNotContains(response, "Already read")
        self.assertNotContains(response, foreign.notification.message)
        self.assertEqual(response.context["unread_count"], 1)

        detail = self.client.get(reverse("caidapp:notification-detail", args=[notification.pk]))
        self.assertContains(detail, "Open dashboard")
        self.assertNotContains(detail, "notification-unread-indicator")
        own.refresh_from_db()
        other.refresh_from_db()
        self.assertTrue(own.read)
        self.assertFalse(other.read)
        self.assertEqual(
            self.client.get(reverse("caidapp:notification-detail", args=[foreign.notification_id])).status_code, 404
        )
        self.assertContains(self.client.get(inbox, {"state": "unread"}), "You're all caught up")

    def test_related_action_opens_record_and_marks_only_this_receipt_read(self):
        """Keep the original message accessible while linking directly to its destination."""
        note = NotificationFactory(message="Review ready", link_url_name="caidapp:home", link_label="Open dashboard")
        own = NotificationRecipientFactory(notification=note, user=self.caiduser, read=False)
        other = NotificationRecipientFactory(notification=note, read=False)
        detail = reverse("caidapp:notification-detail", args=[note.pk])
        page = self.client.get(reverse("caidapp:notifications"))
        self.assertContains(page, f'href="{detail}?open=related"')
        self.assertContains(page, f'href="{detail}"')
        self.assertRedirects(
            self.client.get(detail + "?open=related"), reverse("caidapp:home"), fetch_redirect_response=False
        )
        own.refresh_from_db()
        other.refresh_from_db()
        self.assertTrue(own.read)
        self.assertFalse(other.read)
