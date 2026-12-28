"""Integration tests for repository CRUD (in-memory SQLite)."""

import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from src.models.listing import Listing, PriceSnapshot, MarketStats, UnmatchedListing
from src.models.relist import RelistEvent
from src.storage.repository import (
    upsert_listing,
    add_price_snapshot,
    apply_freshness_refresh,
    upsert_unmatched,
    mark_inactive,
    revalidate_recent_sold,
    heal_mass_sweeps,
    compute_market_stats,
    deduplicate_cross_platform,
    deduplicate_market,
    deduplicate_same_platform,
    deactivate_import_missing,
    expire_import_listings,
    get_import_listings_df,
    retire_import_listings,
    get_listings_df,
    get_relist_events_df,
    get_unmatched_df,
    known_import_ids,
    record_relist_events,
    upsert_import_listings,
    _utcnow,
)
from src.models.listing import Listing


class TestSellerColumnsInListingsDf:
    def test_seller_cols_present_when_no_sellers(
        self, db_session, sample_listing_data,
    ):
        """Fresh DB shape: listings carry no seller_uuid yet, sellers
        table is empty. get_listings_df must still emit every seller_*
        column (NULL-filled) so downstream code can reference them
        unconditionally — Pandas raises on missing columns at access
        time, which would crash the dashboard mid-load."""
        upsert_listing(db_session, sample_listing_data)
        df = get_listings_df(db_session)
        for col in [
            "seller_uuid", "seller_displayed_as", "seller_profile_url",
            "seller_is_business", "seller_total_ads", "seller_cars_count",
            "seller_parts_count", "seller_distinct_car_brands",
            "seller_family_lifestyle_count", "seller_electronics_count",
            "seller_realestate_count", "seller_tools_industrial_count",
            "seller_pets_hobby_count", "seller_services_jobs_count",
            "seller_social_account_type", "seller_has_user_photo",
            "seller_position_lat", "seller_position_lon",
            "seller_account_age_days",
        ]:
            assert col in df.columns, f"missing seller column: {col}"
        row = df.iloc[0]
        assert row["seller_is_business"] is None

    def test_seller_cols_filled_after_join(
        self, db_session, sample_listing_data,
    ):
        """When the listing's seller_uuid resolves to a sellers row, the
        flattened columns mirror the seller's snapshot."""
        from src.models.seller import Seller
        seller = Seller(
            uuid="u-1",
            profile_url="https://www.olx.pt/ads/user/abc/",
            short_id="abc",
            name="Filipe",
            is_business=True,
            total_ads=9,
            cars_count=8,
            parts_count=0,
            distinct_car_brands=7,
            family_lifestyle_count=1,
            electronics_count=0,
            social_account_type=None,
            has_user_photo=False,
            created_at=datetime.utcnow() - timedelta(days=365 * 9),
            profile_fetched_at=datetime.utcnow(),
        )
        db_session.add(seller)
        db_session.commit()

        data = {**sample_listing_data,
                "seller_uuid": "u-1",
                "seller_displayed_as": "Utilizador",
                "seller_profile_url": "https://www.olx.pt/ads/user/abc/"}
        upsert_listing(db_session, data)
        row = get_listings_df(db_session).iloc[0]
        assert row["seller_uuid"] == "u-1"
        assert bool(row["seller_is_business"]) is True
        assert row["seller_total_ads"] == 9
        assert row["seller_cars_count"] == 8
        assert row["seller_distinct_car_brands"] == 7
        assert row["seller_family_lifestyle_count"] == 1
        assert row["seller_account_age_days"] >= 365 * 8

    def test_seller_listings_count_90d_aggregates_recent_rotation(
        self, db_session, sample_listing_data,
    ):
        """Per-seller 90d rotation count is computed off the listings
        table (not the sellers snapshot) — captures flippers whose
        concurrent inventory is small but whose throughput is high."""
        from src.models.seller import Seller
        db_session.add(Seller(
            uuid="rotater", profile_url="x", is_business=False,
            cars_count=2,  # snapshot says only 2 cars listed RIGHT NOW
            profile_fetched_at=datetime.utcnow(),
        ))
        db_session.commit()
        # Five listings under the same seller, all first-seen within 90d.
        for i in range(5):
            upsert_listing(db_session, {**sample_listing_data,
                                        "olx_id": f"R-{i}",
                                        "seller_uuid": "rotater"})
        df = get_listings_df(db_session)
        assert (df["seller_listings_count_90d"] == 5).all()
        assert (df["seller_cars_count"] == 2).all()  # snapshot stays small

    def test_seller_listings_count_90d_excludes_old_listings(
        self, db_session, sample_listing_data,
    ):
        """Listings older than 90 days don't count toward the rotation
        rate — first_seen_at filtering must exclude them."""
        from src.models.seller import Seller
        db_session.add(Seller(uuid="vet", profile_url="x",
                              profile_fetched_at=datetime.utcnow()))
        db_session.commit()
        # Recent listing (default first_seen_at = now)
        upsert_listing(db_session, {**sample_listing_data,
                                    "olx_id": "RECENT", "seller_uuid": "vet"})
        # Stale listing — manually backdate its first_seen_at.
        upsert_listing(db_session, {**sample_listing_data,
                                    "olx_id": "OLD", "seller_uuid": "vet"})
        old_listing = db_session.query(Listing).filter_by(olx_id="OLD").first()
        old_listing.first_seen_at = datetime.utcnow() - timedelta(days=120)
        db_session.commit()

        df = get_listings_df(db_session)
        # Both rows still render (we don't filter listings by age in the
        # output); only the OLD one's first_seen_at is outside the 90d
        # window, so the GROUP BY should yield count=1 for both rows.
        assert (df["seller_listings_count_90d"] == 1).all()


class TestUpsertListing:
    def test_insert_new(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        db_session.commit()
        assert listing.id is not None
        assert listing.olx_id == "test-001"
        assert listing.brand == "Volkswagen"
        assert listing.generation == "Mk7"
        assert listing.is_active is True

    def test_update_existing(self, db_session, sample_listing_data):
        upsert_listing(db_session, sample_listing_data)
        db_session.commit()

        updated = {**sample_listing_data, "mileage_km": 110000}
        listing = upsert_listing(db_session, updated)
        db_session.commit()

        assert listing.mileage_km == 110000
        assert db_session.query(Listing).count() == 1

    def test_reactivates_on_update(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        listing.is_active = False
        db_session.commit()

        upsert_listing(db_session, sample_listing_data)
        db_session.commit()
        assert listing.is_active is True

    def test_drops_future_posted_at(self, db_session, sample_listing_data):
        """A posted_at far in the future (warranty/inspection date that
        slipped past the parser) must not become first_seen_at — fall back
        to scrape time instead."""
        future = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=365 * 5)
        listing = upsert_listing(db_session, {**sample_listing_data, "posted_at": future})
        db_session.commit()
        assert listing.first_seen_at < future
        assert listing.last_seen_at < future

    def test_last_scraped_at_tracks_scrape_time_not_posted_date(
        self, db_session, sample_listing_data
    ):
        """``last_seen_at`` mirrors the (old) OLX posted date; ``last_scraped_at``
        must be the actual scrape clock. They diverge for an old-but-still-live
        ad — which is exactly why posted-date can't be read as scrape staleness.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        old_post = now - timedelta(days=40)
        listing = upsert_listing(
            db_session, {**sample_listing_data, "posted_at": old_post})
        db_session.commit()
        assert listing.last_seen_at == old_post          # posted date preserved
        assert listing.last_scraped_at >= now - timedelta(minutes=1)  # set to now
        assert listing.last_scraped_at > listing.last_seen_at


class TestUpsertUnmatched:
    def test_insert_unmatched(self, db_session):
        data = {"olx_id": "um-001", "url": "https://olx.pt/um", "brand": "Ligier", "model": "JS 50", "year": 2020}
        row = upsert_unmatched(db_session, data, reason="no_generation_match")
        db_session.commit()
        assert row.reason == "no_generation_match"
        assert row.brand == "Ligier"

    def test_update_unmatched(self, db_session):
        data = {"olx_id": "um-002", "url": "https://olx.pt/um2", "brand": "DS", "model": "DS7", "year": 2021}
        upsert_unmatched(db_session, data, reason="no_generation_match")
        db_session.commit()

        data2 = {**data, "price_eur": 25000}
        row = upsert_unmatched(db_session, data2, reason="no_generation_match")
        db_session.commit()
        assert row.price_eur == 25000
        assert db_session.query(UnmatchedListing).count() == 1


class TestPriceSnapshot:
    def test_add_snapshot(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        db_session.commit()

        add_price_snapshot(db_session, listing.id, 12500.0, negotiable=True)
        db_session.commit()

        snap = db_session.query(PriceSnapshot).filter_by(listing_id=listing.id).first()
        assert snap.price_eur == 12500.0
        assert snap.negotiable is True

    def test_snapshot_on_change_skips_unchanged(self, db_session, sample_listing_data):
        # Under full-coverage-every-run, a same-price re-observation must NOT
        # add a redundant row; a price change must.
        listing = upsert_listing(db_session, sample_listing_data)
        db_session.commit()

        add_price_snapshot(db_session, listing.id, 5000.0)
        db_session.commit()
        add_price_snapshot(db_session, listing.id, 5000.0)  # unchanged → skip
        db_session.commit()
        assert (db_session.query(PriceSnapshot)
                .filter_by(listing_id=listing.id).count()) == 1

        add_price_snapshot(db_session, listing.id, 4800.0)  # change → record
        db_session.commit()
        prices = [s.price_eur for s in db_session.query(PriceSnapshot)
                  .filter_by(listing_id=listing.id)
                  .order_by(PriceSnapshot.id).all()]
        assert prices == [5000.0, 4800.0]


class TestApplyFreshnessRefresh:
    def test_price_change_creates_new_snapshot(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        add_price_snapshot(db_session, listing.id, 5500.0)
        db_session.commit()

        res = apply_freshness_refresh(
            db_session, sample_listing_data["olx_id"],
            {"price_eur": 9000.0, "negotiable": False},
        )
        db_session.commit()

        assert res["old_price"] == 5500.0
        assert res["new_price"] == 9000.0
        assert res["price_changed"] is True
        snaps = (db_session.query(PriceSnapshot)
                 .filter_by(listing_id=listing.id)
                 .order_by(PriceSnapshot.scraped_at).all())
        assert [s.price_eur for s in snaps] == [5500.0, 9000.0]

    def test_unchanged_price_no_new_snapshot(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        add_price_snapshot(db_session, listing.id, 5500.0)
        db_session.commit()

        res = apply_freshness_refresh(
            db_session, sample_listing_data["olx_id"],
            {"price_eur": 5500.0},
        )
        db_session.commit()

        assert res["price_changed"] is False
        snap_count = (db_session.query(PriceSnapshot)
                      .filter_by(listing_id=listing.id).count())
        assert snap_count == 1

    def test_missing_price_does_not_crash(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        add_price_snapshot(db_session, listing.id, 5500.0)
        db_session.commit()
        before_seen = listing.last_seen_at

        res = apply_freshness_refresh(
            db_session, sample_listing_data["olx_id"], {},
        )
        db_session.commit()

        assert res["new_price"] is None
        assert res["price_changed"] is False
        # last_seen_at still bumped — listing was seen, just price unparseable.
        db_session.refresh(listing)
        assert listing.last_seen_at >= before_seen

    def test_unknown_olx_id_returns_empty(self, db_session):
        res = apply_freshness_refresh(db_session, "ghost-id", {"price_eur": 1000.0})
        assert res["new_price"] is None
        assert res["price_changed"] is False


class TestBindParamChunking:
    """PostgreSQL rejects a statement with more than 65535 bound parameters.
    Chunking must not change which rows a query touches — the exclusion
    list in particular, since NOT IN over a split set is only equivalent
    as an AND of the parts."""

    def test_chunked_splits_and_preserves_every_value(self):
        from src.storage.repository import _chunked

        values = list(range(25))
        chunks = list(_chunked(values, size=10))
        assert [len(c) for c in chunks] == [10, 10, 5]
        assert [v for c in chunks for v in c] == values

    def test_chunked_accepts_a_generator(self):
        from src.storage.repository import _chunked

        assert list(_chunked((i for i in range(5)), size=2)) == [[0, 1], [2, 3], [4]]

    def test_split_exclusion_list_deactivates_exactly_the_unseen(
        self, db_session, sample_listing_data, monkeypatch,
    ):
        import src.storage.repository as repo

        for i in range(6):
            upsert_listing(db_session, {
                **sample_listing_data, "olx_id": f"chunk-{i}",
                "url": f"https://olx.pt/chunk-{i}", "source": "olx",
            })
        db_session.commit()

        # Force several chunks out of a six-element set.
        monkeypatch.setattr(repo, "_MAX_BIND_PARAMS", 2)
        seen = {"chunk-0", "chunk-3", "chunk-5"}
        mark_inactive(db_session, "olx", seen, verify_via_url=False)
        db_session.commit()

        still_active = {
            l.olx_id for l in db_session.query(Listing).filter_by(is_active=True)
        }
        assert still_active == seen


class TestMarkInactive:
    def test_marks_unseen_inactive(self, db_session, sample_listing_data):
        upsert_listing(db_session, {**sample_listing_data, "source": "olx"})
        upsert_listing(db_session, {
            **sample_listing_data, "olx_id": "test-002",
            "url": "https://olx.pt/test-002", "source": "olx",
        })
        db_session.commit()

        mark_inactive(db_session, "olx", {"test-001"}, verify_via_url=False)
        db_session.commit()

        l1 = db_session.query(Listing).filter_by(olx_id="test-001").one()
        l2 = db_session.query(Listing).filter_by(olx_id="test-002").one()
        assert l1.is_active is True
        assert l2.is_active is False

    def test_does_not_touch_other_sources(self, db_session, sample_listing_data):
        """An OLX scrape must not deactivate StandVirtual rows even if
        the SV ids aren't in active_olx_ids — bug from 2026-05 where a
        single global mark_inactive wiped one source whenever the other
        scrape returned 0 results."""
        upsert_listing(db_session, {**sample_listing_data, "olx_id": "olx-1",
                                    "url": "https://olx.pt/olx-1", "source": "olx"})
        upsert_listing(db_session, {**sample_listing_data, "olx_id": "sv-1",
                                    "url": "https://standvirtual.com/sv-1",
                                    "source": "standvirtual"})
        db_session.commit()

        # Simulate a successful OLX scrape that just didn't see olx-1.
        mark_inactive(db_session, "olx", {"olx-other"}, verify_via_url=False)
        db_session.commit()

        olx_row = db_session.query(Listing).filter_by(olx_id="olx-1").one()
        sv_row = db_session.query(Listing).filter_by(olx_id="sv-1").one()
        assert olx_row.is_active is False
        # SV must remain active — its scrape wasn't part of this call.
        assert sv_row.is_active is True

    def test_empty_scraped_ids_is_noop(self, db_session, sample_listing_data):
        """If a source's scrape returned zero ids the call must not
        deactivate everything — empty set means "scrape failed", not
        "everything sold"."""
        upsert_listing(db_session, {**sample_listing_data, "source": "olx"})
        db_session.commit()

        updated = mark_inactive(db_session, "olx", set(), verify_via_url=False)
        db_session.commit()

        assert updated == 0
        l = db_session.query(Listing).filter_by(olx_id="test-001").one()
        assert l.is_active is True

    def test_legacy_null_source_treated_as_olx(self, db_session, sample_listing_data):
        """Old rows predate the source column and stored NULL. They must
        be deactivated by an OLX scrape (NULL-source listings only ever
        came from OLX before SV support was added)."""
        listing = upsert_listing(db_session, sample_listing_data)
        listing.source = None  # legacy row
        db_session.commit()

        mark_inactive(db_session, "olx", {"olx-other"}, verify_via_url=False)
        db_session.commit()

        legacy = db_session.query(Listing).filter_by(olx_id="test-001").one()
        assert legacy.is_active is False


class TestMarkInactiveURLVerify:
    """The 2026-05-03 audit found Alfa Romeo 147 ``JmEjz`` flagged as
    ``deactivation_reason='sold'`` while still live on OLX — the
    listing dropped out of one scrape's promoted-slot rotation but
    nothing actually changed. URL verify probes each candidate before
    marking it sold so a transient miss can't false-positive."""

    def _seed(self, db_session, sample_listing_data, n: int):
        """Seed N listings, return [(olx_id, url), ...]."""
        from src.storage.repository import upsert_listing
        rows = []
        for i in range(n):
            oid = f"v-{i:03d}"
            url = f"https://olx.pt/d/anuncio/{oid}.html"
            upsert_listing(db_session, {
                **sample_listing_data, "olx_id": oid, "url": url,
                "source": "olx",
            })
            rows.append((oid, url))
        db_session.commit()
        return rows

    def test_alive_listing_is_NOT_marked_sold(
        self, db_session, sample_listing_data,
    ):
        """The literal JmEjz scenario: scrape didn't see the listing
        (passed empty active_olx_ids), but the URL still returns 200
        with valid HTML → listing stays active."""
        from unittest.mock import patch, Mock
        rows = self._seed(db_session, sample_listing_data, 1)

        fake_resp = Mock(status_code=200, text="<html>Alfa Romeo 147 ...</html>")
        with patch("src.storage.repository._PROBE_CLIENT.get", return_value=fake_resp):
            mark_inactive(db_session, "olx", {"some-other-id"})
        db_session.commit()
        l = db_session.query(Listing).filter_by(olx_id=rows[0][0]).one()
        assert l.is_active is True
        assert l.deactivation_reason is None

    def test_404_marks_sold(self, db_session, sample_listing_data):
        from unittest.mock import patch, Mock
        rows = self._seed(db_session, sample_listing_data, 1)

        fake_resp = Mock(status_code=404, text="")
        with patch("src.storage.repository._PROBE_CLIENT.get", return_value=fake_resp):
            mark_inactive(db_session, "olx", {"some-other-id"})
        db_session.commit()
        l = db_session.query(Listing).filter_by(olx_id=rows[0][0]).one()
        assert l.is_active is False
        assert l.deactivation_reason == "sold"

    def test_dead_marker_in_html_marks_sold(
        self, db_session, sample_listing_data,
    ):
        """OLX/SV sometimes return 200 with a 'this advert no longer
        exists' page instead of 404. We pattern-match the message."""
        from unittest.mock import patch, Mock
        rows = self._seed(db_session, sample_listing_data, 1)

        fake_resp = Mock(
            status_code=200,
            text="<html>O anúncio que tentas aceder não existe ou foi eliminado</html>",
        )
        with patch("src.storage.repository._PROBE_CLIENT.get", return_value=fake_resp):
            mark_inactive(db_session, "olx", {"some-other-id"})
        db_session.commit()
        l = db_session.query(Listing).filter_by(olx_id=rows[0][0]).one()
        assert l.is_active is False
        assert l.deactivation_reason == "sold"

    def test_network_error_defers_decision(
        self, db_session, sample_listing_data,
    ):
        """Timeout / connection error → don't deactivate, wait for next
        cycle. Better one false negative than a misclassified sold."""
        from unittest.mock import patch
        import httpx
        rows = self._seed(db_session, sample_listing_data, 1)

        with patch(
            "src.storage.repository._PROBE_CLIENT.get",
            side_effect=httpx.TimeoutException("timeout"),
        ):
            mark_inactive(db_session, "olx", {"some-other-id"})
        db_session.commit()
        l = db_session.query(Listing).filter_by(olx_id=rows[0][0]).one()
        assert l.is_active is True
        assert l.deactivation_reason is None

    def test_mixed_population(self, db_session, sample_listing_data):
        """Three candidates, one per outcome (alive / dead / deferred):
        only the dead one gets marked sold."""
        from unittest.mock import patch, Mock
        import httpx
        rows = self._seed(db_session, sample_listing_data, 3)
        alive_url = rows[0][1]
        dead_url = rows[1][1]

        def _fake(url, **_kw):
            if url == alive_url:
                return Mock(status_code=200, text="<html>listing alive</html>")
            if url == dead_url:
                return Mock(status_code=404, text="")
            raise httpx.TimeoutException("timeout")

        with patch("src.storage.repository._PROBE_CLIENT.get", side_effect=_fake):
            mark_inactive(db_session, "olx", {"some-other-id"}, max_workers=1)
        db_session.commit()

        states = {
            r[0]: db_session.query(Listing).filter_by(olx_id=r[0]).one().is_active
            for r in rows
        }
        assert states[rows[0][0]] is True   # alive
        assert states[rows[1][0]] is False  # confirmed dead
        assert states[rows[2][0]] is True   # deferred (network error)


class TestRevalidateRecentSold:
    """``revalidate_recent_sold`` runs each scrape cycle to undo false-
    positive deactivations. The literal scenario it fixes: Alfa Romeo
    JmEjz dropped out of one promoted-slot rotation, mark_inactive
    flagged it sold, but the URL was still live."""

    def _seed_sold(
        self, db_session, sample_listing_data, n: int,
        days_ago: int = 1,
    ):
        from datetime import datetime, timezone, timedelta
        from src.storage.repository import upsert_listing
        rows = []
        deact = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days_ago)
        for i in range(n):
            oid = f"r-{i:03d}"
            url = f"https://olx.pt/d/anuncio/{oid}.html"
            l = upsert_listing(db_session, {
                **sample_listing_data, "olx_id": oid, "url": url,
                "source": "olx",
            })
            l.is_active = False
            l.deactivation_reason = "sold"
            l.deactivated_at = deact
            rows.append((oid, url, l))
        db_session.commit()
        return rows

    def test_alive_url_restores_listing(
        self, db_session, sample_listing_data,
    ):
        from unittest.mock import patch, Mock
        rows = self._seed_sold(db_session, sample_listing_data, 1)
        fake = Mock(status_code=200, text="<html>still listed</html>")
        with patch("src.storage.repository._PROBE_CLIENT.get", return_value=fake):
            stats = revalidate_recent_sold(db_session, "olx")
        db_session.commit()
        assert stats["restored"] == 1
        l = db_session.query(Listing).filter_by(olx_id=rows[0][0]).one()
        assert l.is_active is True
        assert l.deactivation_reason is None
        assert l.deactivated_at is None

    def test_404_url_stays_sold(self, db_session, sample_listing_data):
        from unittest.mock import patch, Mock
        rows = self._seed_sold(db_session, sample_listing_data, 1)
        fake = Mock(status_code=404, text="")
        with patch("src.storage.repository._PROBE_CLIENT.get", return_value=fake):
            stats = revalidate_recent_sold(db_session, "olx")
        db_session.commit()
        assert stats["restored"] == 0
        assert stats["still_dead"] == 1
        l = db_session.query(Listing).filter_by(olx_id=rows[0][0]).one()
        assert l.is_active is False  # unchanged

    def test_old_sold_outside_window_skipped(
        self, db_session, sample_listing_data,
    ):
        """Listings deactivated >max_age_days ago aren't candidates —
        keeps the per-cycle HTTP budget bounded."""
        from unittest.mock import patch
        rows = self._seed_sold(
            db_session, sample_listing_data, 1, days_ago=30,
        )
        with patch("src.storage.repository._PROBE_CLIENT.get") as mock_get:
            stats = revalidate_recent_sold(
                db_session, "olx", max_age_days=14,
            )
        mock_get.assert_not_called()
        assert stats["checked"] == 0

    def test_source_scoped(self, db_session, sample_listing_data):
        """An OLX revalidate call must not probe StandVirtual rows even
        when their URL is included in the candidate query — same source
        isolation as mark_inactive."""
        from datetime import datetime, timezone, timedelta
        from unittest.mock import patch, Mock
        from src.storage.repository import upsert_listing

        l = upsert_listing(db_session, {
            **sample_listing_data, "olx_id": "sv-x",
            "url": "https://standvirtual.com/sv-x", "source": "standvirtual",
        })
        l.is_active = False
        l.deactivation_reason = "sold"
        l.deactivated_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=1)
        db_session.commit()

        with patch("src.storage.repository._PROBE_CLIENT.get") as mock_get:
            stats = revalidate_recent_sold(db_session, "olx")
        mock_get.assert_not_called()
        assert stats["checked"] == 0


class TestHealMassSweeps:
    def _seed(self, db_session, n, source, ts, reason="sold"):
        from src.models.listing import Listing
        for i in range(n):
            db_session.add(Listing(
                olx_id=f"{source}-{i}",
                url=f"https://example.com/{source}-{i}",
                brand="VW", model="Golf", year=2015,
                source=source, is_active=False,
                deactivated_at=ts, deactivation_reason=reason,
            ))
        db_session.commit()

    def test_restores_cluster_above_threshold(self, db_session):
        from datetime import datetime
        from src.models.listing import Listing
        sweep_ts = datetime(2026, 4, 1, 12, 0, 0, 123456)
        self._seed(db_session, 600, "olx", sweep_ts)

        restored = heal_mass_sweeps(db_session, threshold=500)
        assert restored == 600

        rows = db_session.query(Listing).filter_by(source="olx").all()
        assert all(r.is_active for r in rows)
        assert all(r.deactivated_at is None for r in rows)
        assert all(r.deactivation_reason is None for r in rows)

    def test_leaves_normal_churn_alone(self, db_session):
        """A normal mark_inactive batch (~50–200 rows / cycle) must not
        trip the healer."""
        from datetime import datetime
        from src.models.listing import Listing
        normal_ts = datetime(2026, 4, 1, 12, 0, 0, 123456)
        self._seed(db_session, 80, "olx", normal_ts)

        restored = heal_mass_sweeps(db_session, threshold=500)
        assert restored == 0
        assert db_session.query(Listing).filter_by(is_active=False).count() == 80

    def test_idempotent(self, db_session):
        from datetime import datetime
        sweep_ts = datetime(2026, 4, 1, 12, 0, 0, 123456)
        self._seed(db_session, 600, "olx", sweep_ts)

        first = heal_mass_sweeps(db_session, threshold=500)
        second = heal_mass_sweeps(db_session, threshold=500)
        assert first == 600
        assert second == 0

    def test_only_heals_one_source_per_bucket(self, db_session):
        """Two different sources happening to share the same
        deactivated_at must each be evaluated separately."""
        from datetime import datetime
        from src.models.listing import Listing
        ts = datetime(2026, 4, 1, 12, 0, 0, 123456)
        self._seed(db_session, 600, "olx", ts)
        self._seed(db_session, 50, "standvirtual", ts)

        restored = heal_mass_sweeps(db_session, threshold=500)
        # Only the OLX cluster (600) is above threshold
        assert restored == 600
        sv_inactive = db_session.query(Listing).filter_by(
            source="standvirtual", is_active=False,
        ).count()
        assert sv_inactive == 50

    def test_skips_sweeps_after_cutoff(self, db_session):
        """Post-fix sweeps must be left alone — once mark_inactive is
        source-scoped, a 500+ row batch is genuine churn (or a separate
        bug), not the source-blind regression. Auto-reverting it would
        silently resurrect truly sold rows."""
        from datetime import datetime
        from src.models.listing import Listing
        from src.storage.repository import _HEAL_CUTOFF
        # Anything at-or-after the cutoff is out of scope for the healer.
        post_fix_ts = _HEAL_CUTOFF + timedelta(days=14)
        self._seed(db_session, 600, "olx", post_fix_ts)

        restored = heal_mass_sweeps(db_session, threshold=500)
        assert restored == 0
        still_inactive = db_session.query(Listing).filter_by(is_active=False).count()
        assert still_inactive == 600


class TestComputeMarketStats:
    def test_computes_stats(self, db_session, sample_listing_data):
        for i, price in enumerate([10000, 12000, 14000]):
            data = {**sample_listing_data, "olx_id": f"ms-{i}", "url": f"https://olx.pt/ms-{i}"}
            listing = upsert_listing(db_session, data)
            add_price_snapshot(db_session, listing.id, price)
        db_session.commit()

        compute_market_stats(db_session, target_date=date(2024, 1, 15))

        stats = db_session.query(MarketStats).first()
        assert stats is not None
        assert stats.brand == "Volkswagen"
        assert stats.model == "Golf"
        assert stats.listing_count == 3
        assert stats.median_price_eur == 12000.0
        assert stats.min_price_eur == 10000.0
        assert stats.max_price_eur == 14000.0


class TestGetDataFrames:
    def test_get_listings_df(self, db_session, sample_listing_data):
        listing = upsert_listing(db_session, sample_listing_data)
        add_price_snapshot(db_session, listing.id, 11000)
        db_session.commit()

        df = get_listings_df(db_session)
        assert len(df) == 1
        assert df.iloc[0]["brand"] == "Volkswagen"
        assert df.iloc[0]["price_eur"] == 11000

    def test_an_ad_that_ran_out_is_told_apart_and_the_table_keeps_sold(
        self, db_session, sample_listing_data,
    ):
        start = _utcnow() - timedelta(days=60)
        for name, lived, until in (("ran", 34, 34), ("taken", 20, 34), ("old", 30, None)):
            row = upsert_listing(db_session, {
                **sample_listing_data, "olx_id": name, "url": f"https://olx.pt/{name}",
                "source": "olx", "posted_at": start,
                "valid_until": start + timedelta(days=until) if until else None,
            })
            row.first_seen_at = start
            row.last_scraped_at = start + timedelta(days=lived, hours=-4)
            row.deactivated_at = start + timedelta(days=lived, hours=2)
            row.is_active = False
            row.deactivation_reason = "sold"
        db_session.commit()

        df = get_listings_df(db_session).set_index("olx_id")
        assert df.loc["ran", "deactivation_reason"] == "ran_out"
        assert df.loc["taken", "deactivation_reason"] == "sold"
        assert df.loc["old", "deactivation_reason"] == "ran_out"
        assert {r for (r,) in db_session.query(Listing.deactivation_reason)} == {"sold"}

    def test_get_unmatched_df_empty(self, db_session):
        df = get_unmatched_df(db_session)
        assert df.empty

    def test_get_unmatched_df(self, db_session):
        upsert_unmatched(db_session, {
            "olx_id": "u1", "url": "https://olx.pt/u1", "brand": "DS", "model": "DS7", "year": 2021,
        }, reason="no_generation_match")
        db_session.commit()

        df = get_unmatched_df(db_session)
        assert len(df) == 1
        assert df.iloc[0]["reason"] == "no_generation_match"


class TestDeduplicateCrossPlatform:
    def _make_listing(self, db_session, olx_id, source, brand="Volkswagen",
                      model="Golf", year=2015, mileage=100000, price=12000,
                      district="Porto"):
        data = {
            "olx_id": olx_id,
            "url": f"https://{'standvirtual.com' if source == 'standvirtual' else 'olx.pt'}/{olx_id}",
            "brand": brand, "model": model, "year": year, "generation": "Mk7",
            "mileage_km": mileage, "city": district, "district": district,
            "source": source,
        }
        listing = upsert_listing(db_session, data)
        add_price_snapshot(db_session, listing.id, price)
        return listing

    def test_marks_duplicate_when_same_car_on_both(self, db_session):
        self._make_listing(db_session, "olx-1", "olx")
        self._make_listing(db_session, "sv-1", "standvirtual")
        db_session.commit()

        count = deduplicate_cross_platform(db_session)
        assert count == 1

        olx = db_session.query(Listing).filter_by(olx_id="olx-1").one()
        sv = db_session.query(Listing).filter_by(olx_id="sv-1").one()
        # One should be marked as duplicate of the other
        assert (olx.duplicate_of is not None) or (sv.duplicate_of is not None)

    def test_no_dedup_when_different_year(self, db_session):
        self._make_listing(db_session, "olx-2", "olx", year=2015)
        self._make_listing(db_session, "sv-2", "standvirtual", year=2018)
        db_session.commit()

        count = deduplicate_cross_platform(db_session)
        assert count == 0

    def test_no_dedup_when_mileage_too_different(self, db_session):
        self._make_listing(db_session, "olx-3", "olx", mileage=100000)
        self._make_listing(db_session, "sv-3", "standvirtual", mileage=200000)
        db_session.commit()

        count = deduplicate_cross_platform(db_session)
        assert count == 0

    def test_no_dedup_when_price_too_different(self, db_session):
        self._make_listing(db_session, "olx-4", "olx", price=10000)
        self._make_listing(db_session, "sv-4", "standvirtual", price=20000)
        db_session.commit()

        count = deduplicate_cross_platform(db_session)
        assert count == 0

    def test_no_dedup_within_same_platform(self, db_session):
        self._make_listing(db_session, "olx-5a", "olx")
        self._make_listing(db_session, "olx-5b", "olx")
        db_session.commit()

        count = deduplicate_cross_platform(db_session)
        assert count == 0

    def test_dedup_with_close_price_and_mileage(self, db_session):
        """5% difference in price and mileage should still match."""
        self._make_listing(db_session, "olx-6", "olx", price=10000, mileage=100000)
        self._make_listing(db_session, "sv-6", "standvirtual", price=10500, mileage=105000)
        db_session.commit()

        count = deduplicate_cross_platform(db_session)
        assert count == 1

    def test_merges_attributes_into_canonical(self, db_session):
        """Canonical listing gets missing fields filled from the duplicate."""
        from datetime import datetime

        # OLX listing: more recently updated, but no color
        olx = self._make_listing(db_session, "olx-7", "olx")
        olx.last_seen_at = datetime(2026, 3, 30)
        # SV listing: older, but has color and engine details
        sv = self._make_listing(db_session, "sv-7", "standvirtual")
        sv.last_seen_at = datetime(2026, 3, 20)
        sv.color = "Vermelho"
        sv.horsepower = 130
        sv.engine_cc = 1598
        db_session.commit()

        deduplicate_cross_platform(db_session)

        # OLX is canonical (more recent), gets SV's attributes
        canonical = db_session.query(Listing).filter_by(olx_id="olx-7").one()
        assert canonical.duplicate_of is None
        assert canonical.color == "Vermelho"
        assert canonical.engine_cc == 1598

    def test_most_recently_updated_is_canonical(self, db_session):
        """The listing with the latest last_seen_at becomes canonical."""
        from datetime import datetime, timedelta

        olx = self._make_listing(db_session, "olx-8", "olx")
        sv = self._make_listing(db_session, "sv-8", "standvirtual")
        # SV was updated more recently
        olx.last_seen_at = datetime(2026, 3, 1)
        sv.last_seen_at = datetime(2026, 3, 28)
        # SV has a fresher description, OLX has color
        sv.description = "Carro recém-revisado, tudo em ordem"
        olx.color = "Preto"
        db_session.commit()

        deduplicate_cross_platform(db_session)

        sv = db_session.query(Listing).filter_by(olx_id="sv-8").one()
        olx = db_session.query(Listing).filter_by(olx_id="olx-8").one()
        # SV is canonical (more recent), OLX is duplicate
        assert olx.duplicate_of == "sv-8"
        assert sv.duplicate_of is None
        # SV got OLX's color
        assert sv.color == "Preto"
        # SV kept its own description
        assert "recém-revisado" in sv.description


class TestDeduplicateSamePlatform:
    """Same-platform near-duplicate dedup added 2026-05-02 to catch the
    Peugeot 206 ``8Q0ll0`` / ``8Q0ll4`` case (both StandVirtual, identical
    €700 / 43200 km / 2008 / district). Cross-platform dedup explicitly
    skips groups that don't have one OLX + one SV side, so these were
    silently surfacing as twin signals."""

    def _make(self, db_session, olx_id, source="standvirtual",
              brand="Peugeot", model="206", year=2008, mileage=43200,
              price=700, district="Porto"):
        from datetime import datetime
        data = {
            "olx_id": olx_id,
            "url": f"https://standvirtual.com/{olx_id}" if source == "standvirtual"
                   else f"https://olx.pt/{olx_id}",
            "brand": brand, "model": model, "year": year,
            "mileage_km": mileage, "city": district, "district": district,
            "source": source,
        }
        listing = upsert_listing(db_session, data)
        listing.first_seen_at = datetime(2026, 1, 1)
        add_price_snapshot(db_session, listing.id, price)
        return listing

    def test_marks_identical_same_source_listings(self, db_session):
        """The audit case: both StandVirtual, exact mileage + price match."""
        from datetime import datetime
        canon = self._make(db_session, "8Q0ll0")
        canon.first_seen_at = datetime(2026, 4, 1)
        dup = self._make(db_session, "8Q0ll4")
        dup.first_seen_at = datetime(2026, 4, 15)
        db_session.commit()

        count = deduplicate_same_platform(db_session)
        assert count == 1
        canon_row = db_session.query(Listing).filter_by(olx_id="8Q0ll0").one()
        dup_row = db_session.query(Listing).filter_by(olx_id="8Q0ll4").one()
        assert canon_row.duplicate_of is None
        assert dup_row.duplicate_of == "8Q0ll0"

    def test_does_not_merge_different_mileage(self, db_session):
        """Even on the same platform, different mileage = different unit
        from the same dealer's inventory."""
        self._make(db_session, "lst-a", mileage=43200)
        self._make(db_session, "lst-b", mileage=85000)
        db_session.commit()
        assert deduplicate_same_platform(db_session) == 0

    def test_does_not_merge_different_price(self, db_session):
        """Different prices on identical specs probably means two real
        units (or one was repriced) — refuse to merge."""
        self._make(db_session, "lst-c", price=700)
        self._make(db_session, "lst-d", price=900)
        db_session.commit()
        assert deduplicate_same_platform(db_session) == 0

    def test_does_not_cross_platforms(self, db_session):
        """Cross-platform pairs are deduplicate_cross_platform's job —
        the same-platform pass must skip them so we don't double-mark."""
        self._make(db_session, "olx-a", source="olx")
        self._make(db_session, "sv-a", source="standvirtual")
        db_session.commit()
        assert deduplicate_same_platform(db_session) == 0


class TestImportListings:
    """Foreign-market rows: kept apart from the corpus, refreshed in place."""

    @staticmethod
    def _rows(n=3, price=10000):
        return [{
            "source": "autoscout24", "external_id": f"de-{i}",
            "url": f"https://www.autoscout24.de/angebote/x{i}",
            "brand": "Citroen", "model": "C3", "year": 2018,
            "price_eur": price + i, "co2_g_km": 110, "engine_cc": 1199,
            "fuel_type": "Gasolina", "mileage_km": 90000,
            "vat_label": "inkl. MwSt.", "vat_reclaimable": False,
        } for i in range(n)]

    def test_a_card_repeated_inside_one_batch_lands_once(self, db_session):
        """AutoScout24 repeats a promoted listing further down the same page.

        Both copies miss the database lookup, so a row per copy means two
        INSERTs for one key and the unique constraint kills the whole batch —
        which is how the first live crawl died.
        """
        batch = self._rows(2)
        batch.append(dict(batch[0], price_eur=8888))
        assert upsert_import_listings(db_session, batch) == (2, 1)
        df = get_import_listings_df(db_session)
        assert len(df) == 2
        assert float(df.loc[df["external_id"] == "de-0", "price_eur"].iloc[0]) == 8888.0

    def test_insert_then_refresh_keeps_one_row_per_listing(self, db_session):
        assert upsert_import_listings(db_session, self._rows()) == (3, 0)
        assert upsert_import_listings(db_session, self._rows(price=9000)) == (0, 3)
        df = get_import_listings_df(db_session)
        assert len(df) == 3
        assert sorted(df["price_eur"]) == [9000.0, 9001.0, 9002.0]

    def test_the_first_sighting_is_not_overwritten(self, db_session):
        upsert_import_listings(db_session, self._rows(1))
        first = get_import_listings_df(db_session)["first_seen_at"].iloc[0]
        upsert_import_listings(db_session, self._rows(1, price=8000))
        after = get_import_listings_df(db_session).iloc[0]
        assert after["first_seen_at"] == first
        assert after["last_seen_at"] >= first

    def test_the_german_spelling_of_a_make_is_canonicalised(self, db_session):
        upsert_import_listings(db_session, self._rows(1))
        assert get_import_listings_df(db_session)["brand"].iloc[0] == "Citroën"

    def test_a_row_without_an_id_is_dropped_not_stored_blank(self, db_session):
        rows = self._rows(2)
        rows[0]["external_id"] = ""
        assert upsert_import_listings(db_session, rows) == (1, 0)

    def test_german_rows_never_enter_the_portuguese_corpus(self, db_session):
        upsert_import_listings(db_session, self._rows())
        assert get_listings_df(db_session).empty

    def test_an_empty_batch_costs_nothing(self, db_session):
        assert upsert_import_listings(db_session, []) == (0, 0)
        assert get_import_listings_df(db_session).empty

    def test_a_row_seen_again_is_active_again(self, db_session):
        upsert_import_listings(db_session, self._rows(1))
        n = deactivate_import_missing(db_session, "autoscout24",
                                      [("Citroën", "C3", 2018)], set())
        assert n == 1
        gone = get_import_listings_df(db_session).iloc[0]
        assert gone["is_active"] is False or gone["is_active"] == False  # noqa: E712
        assert not pd.isna(gone["deactivated_at"])
        upsert_import_listings(db_session, self._rows(1))
        back = get_import_listings_df(db_session).iloc[0]
        assert back["is_active"] == True  # noqa: E712
        assert pd.isna(back["deactivated_at"])

    def test_deactivation_touches_only_the_named_cells_of_the_named_source(self, db_session):
        rows = self._rows(3)
        rows[2]["year"] = 2019
        other = dict(rows[0], source="as24_fr", external_id="fr-0")
        upsert_import_listings(db_session, rows + [other])
        n = deactivate_import_missing(db_session, "autoscout24",
                                      [("Citroën", "C3", 2018)], {"de-0"})
        assert n == 1
        df = get_import_listings_df(db_session, source=None)
        state = {ext: bool(active) for ext, active in zip(df["external_id"], df["is_active"])}
        assert state == {"de-0": True, "de-1": False, "de-2": True, "fr-0": True}

    def test_a_refresh_keeps_the_extras_the_card_does_not_carry(self, db_session):
        first = dict(self._rows(1)[0], extras={"previous_owners": 2, "photo_urls": ["old"]})
        upsert_import_listings(db_session, [first])
        upsert_import_listings(db_session, [dict(self._rows(1)[0], photo_urls=["a", "b"])])
        row = db_session.query(Listing).filter(Listing.external_id == "de-0").one()
        assert json.loads(row.extras) == {"previous_owners": 2, "photo_urls": ["a", "b"]}

    def test_retiring_touches_only_the_named_rows_of_the_named_source(self, db_session):
        rows = self._rows(2)
        other = dict(rows[0], source="as24_fr")
        upsert_import_listings(db_session, rows + [other])
        assert retire_import_listings(db_session, "autoscout24", ["de-0", "nope"]) == 1
        assert retire_import_listings(db_session, "autoscout24", ["de-0"]) == 0
        state = {(r.source, r.external_id): (r.is_active, r.deactivation_reason)
                 for r in db_session.query(Listing).all()}
        assert state == {("autoscout24", "de-0"): (False, "expired"),
                         ("autoscout24", "de-1"): (True, None),
                         ("as24_fr", "de-0"): (True, None)}

    def test_deactivation_with_no_cells_is_a_no_op(self, db_session):
        upsert_import_listings(db_session, self._rows(1))
        assert deactivate_import_missing(db_session, "autoscout24", [], set()) == 0
        assert bool(get_import_listings_df(db_session)["is_active"].iloc[0]) is True

    def test_expiry_respects_the_cutoff(self, db_session):
        rows = self._rows(2) + [dict(self._rows(1)[0], source="as24_fr", external_id="fr-0")]
        upsert_import_listings(db_session, rows)
        now = _utcnow()
        stale = now - timedelta(days=30)
        (db_session.query(Listing)
         .filter(Listing.external_id.in_(["de-0", "fr-0"]))
         .update({Listing.last_seen_at: stale}, synchronize_session="fetch"))
        db_session.commit()
        n = expire_import_listings(db_session, "autoscout24", max_age_days=21, now=now)
        assert n == 1
        df = get_import_listings_df(db_session, source=None).set_index("external_id")
        assert bool(df.loc["de-0", "is_active"]) is False
        assert df.loc["de-0", "deactivated_at"] == now
        assert bool(df.loc["de-1", "is_active"]) is True
        assert bool(df.loc["fr-0", "is_active"]) is True
        assert expire_import_listings(db_session, "autoscout24", max_age_days=21, now=now) == 0

    @pytest.mark.parametrize("retire", [
        lambda s, now: deactivate_import_missing(s, "autoscout24", [("Citroën", "C3", 2018)],
                                                 set(), now=now),
        lambda s, now: retire_import_listings(s, "autoscout24", ["de-0"], now=now),
        lambda s, now: expire_import_listings(s, "autoscout24", max_age_days=21, now=now),
    ], ids=["missing from its cell", "missing from a search", "too old"])
    def test_leaving_the_market_is_not_a_sighting(self, db_session, retire):
        upsert_import_listings(db_session, self._rows(1))
        now = _utcnow()
        seen = now - timedelta(days=30)
        (db_session.query(Listing)
         .update({Listing.last_seen_at: seen}, synchronize_session="fetch"))
        db_session.commit()
        assert retire(db_session, now) == 1
        db_session.expire_all()
        row = db_session.query(Listing).one()
        assert (row.is_active, row.deactivated_at, row.last_seen_at) == (False, now, seen)

    def test_the_default_frame_is_the_german_benchmark_only(self, db_session):
        rows = self._rows(2) + [dict(self._rows(1)[0], source="as24_fr", external_id="fr-0")]
        upsert_import_listings(db_session, rows)
        default = get_import_listings_df(db_session)
        assert len(default) == 2 and set(default["source"]) == {"autoscout24"}
        everything = get_import_listings_df(db_session, source=None)
        assert len(everything) == 3 and set(everything["source"]) == {"autoscout24", "as24_fr"}
        assert get_import_listings_df(db_session, source="as24_it").empty

    def test_the_country_columns_round_trip(self, db_session):
        row = dict(self._rows(1)[0], region="Bayern", photo_count=12, version="1.2 PureTech",
                   price_label="Guter Preis", offer_type="U", body_type="Kleinwagen",
                   image_url="https://prod.pictures.autoscout24.net/x/720x540.webp")
        upsert_import_listings(db_session, [row])
        got = get_import_listings_df(db_session).iloc[0]
        assert got["region"] == "Bayern"
        assert got["photo_count"] == 12
        assert got["version"] == "1.2 PureTech"
        assert got["price_label"] == "Guter Preis"
        assert got["offer_type"] == "U"
        assert got["body_type"] == "Kleinwagen"
        assert got["image_url"].endswith("/720x540.webp")


    def test_the_ids_a_reader_need_not_open_again(self, db_session):
        rows = self._rows(2) + [dict(self._rows(1)[0], source="ka_de", external_id="de-9")]
        upsert_import_listings(db_session, rows)
        retire_import_listings(db_session, "autoscout24", ["de-1"])
        assert known_import_ids(db_session, "autoscout24", ["de-0", "de-1", "de-9", "", None]) == {
            "de-0", "de-1"}
        assert known_import_ids(db_session, "ka_de", []) == set()


class TestDeduplicateMarket:
    """A foreign dealer's car on AutoScout24 and on a classified is one car."""

    CAR = {"brand": "Volkswagen", "model": "Golf", "year": 2019, "mileage_km": 81_000,
           "zip_code": "38518", "price_eur": 14_900}

    def _store(self, session, external_id, source="as24_de", **over):
        upsert_import_listings(session, [{
            **self.CAR, "source": source, "external_id": external_id,
            "url": f"https://example.org/{external_id}", **over}])

    @staticmethod
    def _marks(session):
        session.expire_all()
        return {row.olx_id: row.duplicate_of for row in session.query(Listing)
                if row.duplicate_of}

    def test_the_classified_copy_points_at_autoscout(self, db_session):
        self._store(db_session, "a")
        self._store(db_session, "1", "ka_de", mileage_km=81_300, price_eur=14_500)
        assert deduplicate_market(db_session, "DE") == 1
        assert self._marks(db_session) == {"ka_de:1": "as24_de:a"}
        assert deduplicate_market(db_session, "DE") == 0

    def test_a_car_autoscout_filed_under_another_model_is_still_the_same_car(self, db_session):
        self._store(db_session, "a", model="Golf Plus")
        self._store(db_session, "1", "ka_de")
        assert deduplicate_market(db_session, "DE") == 1

    @pytest.mark.parametrize("other", [
        {"year": 2018}, {"zip_code": "10115"}, {"mileage_km": 82_000}, {"price_eur": 13_900},
        {"brand": "Skoda"}, {"zip_code": None}, {"mileage_km": None}, {"price_eur": None},
    ])
    def test_a_different_car_stays_its_own(self, db_session, other):
        self._store(db_session, "a")
        self._store(db_session, "1", "ka_de", **other)
        assert deduplicate_market(db_session, "DE") == 0
        assert self._marks(db_session) == {}

    def test_a_row_of_new_cars_needs_the_model_too(self, db_session):
        self._store(db_session, "a", model="Polo", mileage_km=10)
        self._store(db_session, "1", "ka_de", mileage_km=10)
        assert deduplicate_market(db_session, "DE") == 0
        self._store(db_session, "b", mileage_km=10)
        assert deduplicate_market(db_session, "DE") == 1
        assert self._marks(db_session) == {"ka_de:1": "as24_de:b"}

    def test_the_latest_price_is_the_one_compared(self, db_session):
        self._store(db_session, "a")
        self._store(db_session, "1", "ka_de", price_eur=16_900)
        assert deduplicate_market(db_session, "DE") == 0
        self._store(db_session, "1", "ka_de", price_eur=14_900)
        assert deduplicate_market(db_session, "DE") == 1

    def test_a_copy_outlives_its_original(self, db_session):
        """Taken off AutoScout24 and still on the classified: a car for sale."""
        self._store(db_session, "a")
        self._store(db_session, "1", "ka_de")
        deduplicate_market(db_session, "DE")
        retire_import_listings(db_session, "as24_de", ["a"])
        assert deduplicate_market(db_session, "DE") == 0
        assert self._marks(db_session) == {}
        self._store(db_session, "a")
        assert deduplicate_market(db_session, "DE") == 1

    def test_linking_and_freeing_a_copy_are_not_sightings(self, db_session):
        self._store(db_session, "a")
        self._store(db_session, "1", "ka_de")
        seen = _utcnow() - timedelta(days=20)
        db_session.query(Listing).update({Listing.last_seen_at: seen}, synchronize_session="fetch")
        db_session.commit()
        for marks in ({"ka_de:1": "as24_de:a"}, {}):
            deduplicate_market(db_session, "DE")
            assert self._marks(db_session) == marks
            assert (db_session.query(Listing.last_seen_at)
                    .filter(Listing.olx_id == "ka_de:1").scalar()) == seen
            retire_import_listings(db_session, "as24_de", ["a"])

    def test_other_markets_are_not_touched(self, db_session):
        self._store(db_session, "a", "as24_fr")
        self._store(db_session, "1", "pv_fr")
        self._store(db_session, "b", "as24_de")
        self._store(db_session, "2", "ka_de")
        assert deduplicate_market(db_session, "FR") == 1
        assert self._marks(db_session) == {"pv_fr:1": "as24_fr:a"}

    def test_the_weekly_benchmark_is_neither_a_copy_nor_an_original(self, db_session):
        self._store(db_session, "a", "autoscout24")
        self._store(db_session, "1", "ka_de")
        assert deduplicate_market(db_session, "DE") == 0
        self._store(db_session, "b", "as24_de")
        assert deduplicate_market(db_session, "DE") == 1
        assert self._marks(db_session) == {"ka_de:1": "as24_de:b"}


def _relist_candidate(original, relist, **kw):
    return {"original_olx_id": original, "relist_olx_id": relist, "gap_days": 5.0,
            "match_score": 0.9, "original_price_eur": 10_000.0,
            "relist_price_eur": 9_500.0, "price_delta_eur": -500.0,
            "price_delta_pct": -5.0, "mileage_delta_km": 100,
            "photo_matches": None, "photo_score": None, **kw}


class TestRelistEventsReader:
    def _accepted(self, db_session, *rows):
        record_relist_events(db_session, pd.DataFrame(list(rows)))
        df = get_relist_events_df(db_session)
        return set(df["original_olx_id"]) if not df.empty else set()

    def test_only_pairs_that_are_one_car_reach_the_readers(self, db_session):
        assert self._accepted(
            db_session,
            _relist_candidate("text", "t2"),
            _relist_candidate("weak-text", "w2", match_score=0.7),
            _relist_candidate("no-odometer", "n2", mileage_delta_km=None),
            _relist_candidate("photo", "p2", match_score=0.55, mileage_delta_km=None,
                              photo_matches=4, photo_score=0.8),
            _relist_candidate("other-car", "o2", photo_matches=0, photo_score=0.0),
        ) == {"text", "photo"}

    def test_every_candidate_stays_in_the_table(self, db_session):
        assert self._accepted(db_session, _relist_candidate("a", "b", match_score=0.7)) == set()
        assert db_session.query(RelistEvent).count() == 1

    def test_a_zero_share_from_before_the_frame_count_still_rejects(self, db_session):
        assert self._accepted(
            db_session, _relist_candidate("old-zero", "z2", photo_score=0.0),
            _relist_candidate("old-share", "s2", photo_score=0.5)) == {"old-share"}

    def test_a_run_without_fingerprints_keeps_the_stored_verdict(self, db_session):
        assert self._accepted(
            db_session, _relist_candidate("a", "b", photo_matches=0, photo_score=0.0)) == set()
        assert self._accepted(db_session, _relist_candidate("a", "b")) == set()
        assert self._accepted(
            db_session, _relist_candidate("a", "b", photo_matches=3, photo_score=0.6)) == {"a"}
