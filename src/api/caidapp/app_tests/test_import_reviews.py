from datetime import timedelta

import pandas as pd
from caidapp import views
from django.test import TestCase
from django.utils import timezone

from .factories import AnimalObservationFactory, IndividualIdentityFactory, MediaFileFactory, TaxonFactory


class SpreadsheetReviewTest(TestCase):
    def setUp(self):
        """Create a media file with a verified, representative observation and replacement labels."""
        self.media = MediaFileFactory()
        self.member = self.media.parent.owner
        self.old = timezone.now() - timedelta(days=1)
        self.row = AnimalObservationFactory(
            mediafile=self.media,
            taxon_verified=True,
            taxon_verified_at=self.old,
            identity=IndividualIdentityFactory(owner_workgroup=self.member.workgroup),
            identity_is_representative=True,
        )
        self.labels = {
            "taxon_id": TaxonFactory().pk,
            "identity_id": IndividualIdentityFactory(owner_workgroup=self.member.workgroup).pk,
        }

    def apply_row(self, **fields):
        """Import one spreadsheet row for the observation and reload it."""
        frame = pd.DataFrame([dict(mediafile_id=self.media.pk, observation_id=self.row.pk, **fields)])
        views._import_observation_dataframe(frame, self.member)
        self.row.refresh_from_db()

    def test_changed_labels_do_not_inherit_review(self):
        """Drop taxon verification and the representative flag when imported labels change."""
        self.apply_row(**self.labels)
        self.media.parent.refresh_from_db()
        self.assertEqual(self.media.parent.taxon_status, "TKN")
        self.assertFalse(self.row.taxon_verified)
        self.assertIsNone(self.row.taxon_verified_at)
        self.assertFalse(self.row.identity_is_representative)

    def test_explicit_decision_replaces_old_timestamp_once(self):
        """Stamp an explicit verification once and clear the timestamp when it is withdrawn."""
        self.apply_row(**self.labels, taxon_verified=True, identity_is_representative=True)
        self.assertTrue(self.row.taxon_verified and self.row.identity_is_representative)
        stamp = self.row.taxon_verified_at
        self.assertGreater(stamp, self.old)
        self.apply_row(**self.labels, taxon_verified=True)
        self.assertEqual(self.row.taxon_verified_at, stamp)
        self.assertTrue(self.row.identity_is_representative)
        self.apply_row(taxon_verified=False)
        self.assertIsNone(self.row.taxon_verified_at)

    def test_clear_identity_preserves_taxon_review(self):
        """Clear the identity and its representative flag while keeping the taxon review timestamp."""
        self.apply_row(identity_id=views.OBSERVATION_IMPORT_CLEAR)
        self.assertIsNone(self.row.identity_id)
        self.assertFalse(self.row.identity_is_representative)
        self.assertEqual(self.row.taxon_verified_at, self.old)

    def test_invalid_review_rejected(self):
        """Reject a representative flag without an identity and a verification without a classified taxon."""
        with self.assertRaisesRegex(ValueError, "requires an identity"):
            self.apply_row(identity_id=views.OBSERVATION_IMPORT_CLEAR, identity_is_representative=True)
        with self.assertRaisesRegex(ValueError, "requires a classified taxon"):
            self.apply_row(taxon_id=views.OBSERVATION_IMPORT_CLEAR, taxon_verified=True)
