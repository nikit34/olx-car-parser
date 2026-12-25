"""The detection job end to end: listings and photographs in, one car out."""

from datetime import datetime

from src.models.photo import ListingPhoto
from src.models.relist import RelistEvent
from src.storage.repository import (
    add_price_snapshot, get_relist_events_df, save_listing_photos, upsert_listing,
)

SAME = ["0f1e2d3c4b5a6978", "7a3b19e5c2d40816"]
OTHER = ["f0e1d2c3b4a59687", "85c4e61a3d2bf7e9"]


def _advert(session, olx_id, seen, hashes, gone=None, **kw):
    listing = upsert_listing(session, {
        "olx_id": olx_id, "url": f"https://olx.pt/{olx_id}",
        "brand": "Opel", "model": "Astra", "year": 2012, "mileage_km": 150_000,
        "engine_cc": 1686, "horsepower": 110, "fuel_type": "Diesel",
        "transmission": "Manual", "district": "Porto", "city": "Porto",
        "color": "Preto", "source": "olx", **kw})
    listing.first_seen_at = seen
    if gone:
        listing.is_active = False
        listing.deactivation_reason = "sold"
        listing.deactivated_at = gone
    add_price_snapshot(session, listing.id, 5_000)
    save_listing_photos(session, olx_id, [(f"{olx_id}-{i}", None) for i in range(len(hashes))])
    session.flush()
    for row, h in zip(session.query(ListingPhoto).filter_by(olx_id=olx_id)
                      .order_by(ListingPhoto.pos), hashes):
        row.phash = h


def test_photographs_choose_the_car_and_reject_its_lookalike(fresh_schema, monkeypatch):
    import scripts.detect_relists as job
    from src.storage.database import get_session, init_db

    monkeypatch.setenv("OLX_DB_URL", fresh_schema)
    monkeypatch.setattr("sys.argv", ["detect_relists"])
    init_db()
    session = get_session()
    _advert(session, "gone", datetime(2026, 11, 1), SAME, gone=datetime(2026, 11, 20))
    _advert(session, "lookalike", datetime(2026, 11, 21), OTHER)
    _advert(session, "same", datetime(2026, 11, 25), SAME, district="Lisboa", color=None)
    _advert(session, "alone", datetime(2026, 11, 2), OTHER, gone=datetime(2026, 11, 24),
            year=2015)
    _advert(session, "stranger", datetime(2026, 11, 26), SAME[::-1] + ["1111222233334444"],
            year=2015)
    session.commit()

    assert job.main() == 0

    session.expire_all()
    assert session.query(RelistEvent).count() == 2
    pairs = get_relist_events_df(session)
    assert list(zip(pairs["original_olx_id"], pairs["relist_olx_id"])) == [("gone", "same")]
    assert pairs["photo_matches"].tolist() == [2]
    session.close()
