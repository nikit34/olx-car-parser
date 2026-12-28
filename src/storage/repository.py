"""CRUD operations for listings and price snapshots."""

from dataclasses import asdict
from datetime import datetime, date, timedelta, timezone

from src.parser.tls_fingerprint import build_ssl_context


def _utcnow() -> datetime:
    """Timezone-aware UTC now, then stripped to naive for schema compat.

    SQLAlchemy columns were defined as naive datetime, so we keep writes
    naive but use timezone-aware arithmetic to avoid Python 3.12+
    DeprecationWarning on `datetime.utcnow()`.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)

import json
import threading

import httpx
import pandas as pd
from sqlalchemy import func, or_ as _or_, select, text as sa_text
from sqlalchemy.orm import Session, aliased

from src.models.listing import Listing, PriceSnapshot, MarketStats, UnmatchedListing
from src.models.photo import ListingPhoto
from src.models.portfolio import PortfolioDeal
from src.models.relist import RelistEvent
from src.models.seller import Seller


# Pooled probe client: ``revalidate_recent_sold`` and ``mark_inactive``
# fan out _verify_listing_alive across a ThreadPoolExecutor, so each
# scrape can fire hundreds of probes against olx.pt / standvirtual.com.
# Sharing a Client gives HTTP keep-alive and bounds the open-socket
# count to ``max_connections`` instead of one ephemeral port per probe
# (the pattern that hit the 16 384-port pool ceiling on 2026-05-10 and
# made the host reject every outbound TCP connect for ~10 minutes).
_PROBE_CLIENT = httpx.Client(
    # Same CDN wall as the scraper: with httpx's stock TLS context every
    # olx.pt probe comes back 403, which _verify_listing_alive reads as
    # "unknown" and mark_inactive then skips — so nothing gets deactivated
    # and nothing complains. See src/parser/tls_fingerprint. The fingerprint
    # is only half of it: since 2026-08-25 the host's address is blocked
    # outright, which is why olx.pt probes go through the Worker relay.
    verify=build_ssl_context(),
    headers={
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    },
    follow_redirects=True,
    limits=httpx.Limits(
        max_keepalive_connections=20,
        max_connections=50,
        keepalive_expiry=60.0,
    ),
)


def upsert_listing(session: Session, data: dict) -> Listing:
    """Insert or update a listing by olx_id. Returns the Listing object."""
    # Canonicalise brand at write time so "VW" / "Citroen" don't land
    # alongside "Volkswagen" / "Citroën" in the segment ranker. The
    # ``scripts/normalize_brands.py`` one-shot fixes legacy rows that
    # were written before this hook landed.
    from src.parser.brand_normalize import normalize_brand
    if "brand" in data:
        data["brand"] = normalize_brand(data["brand"])
    # Same idea for fuel_type: OLX "Eléctrico" / SV "Elétrico" and the
    # Plug-in/Plug-In case split are the same powertrain — collapse them so
    # the model doesn't see fragmented categories. Heals existing rows on the
    # next (full-coverage) scrape, which re-upserts everything.
    from src.parser.fuel_normalize import normalize_fuel_type
    if "fuel_type" in data:
        data["fuel_type"] = normalize_fuel_type(data["fuel_type"])

    listing = session.query(Listing).filter_by(olx_id=data["olx_id"]).first()
    now = _utcnow()
    # Use the site-parsed date if available, fall back to scrape time.
    # Drop future-dated posted_at: SV pages mix in warranty/inspection dates
    # that the parser used to misread, and any value past now is implausible.
    posted_at = data.pop("posted_at", None)
    if posted_at and posted_at > now + timedelta(days=1):
        posted_at = None
    seen_at = posted_at or now

    if listing:
        for key, value in data.items():
            if key != "olx_id" and value is not None:
                setattr(listing, key, value)
        listing.last_seen_at = seen_at      # OLX posted/refresh date
        listing.last_scraped_at = now       # actual scrape wall-clock — every upsert means we just enumerated it
        listing.is_active = True
        listing.deactivated_at = None
        listing.deactivation_reason = None
    else:
        listing = Listing(**data, first_seen_at=seen_at, last_seen_at=seen_at,
                          last_scraped_at=now, is_active=True)
        session.add(listing)

    session.flush()
    return listing


def save_listing_photos(session: Session, olx_id: str, refs) -> int:
    """Record this listing's gallery fingerprints. Returns rows inserted.

    Additive on purpose: a photo the seller has since deleted stays, because
    the question these rows answer is "has this car been advertised before",
    and the evidence for that is what the ad showed at any point.

    ``phash`` is left NULL — filling it costs one thumbnail download per photo
    and is the ``hash-photos`` job's work, not the scrape's.
    """
    if not refs:
        return 0
    known = {
        row[0] for row in session.query(ListingPhoto.photo_id)
        .filter(ListingPhoto.olx_id == olx_id)
    }
    added = 0
    for pos, ref in enumerate(refs):
        photo_id, url = ref if isinstance(ref, (tuple, list)) else (ref, None)
        if not photo_id or photo_id in known:
            continue
        session.add(ListingPhoto(olx_id=olx_id, pos=pos,
                                 photo_id=photo_id, url=url))
        known.add(photo_id)
        added += 1
    return added


def add_price_snapshot(session: Session, listing_id: int, price_eur: float,
                       negotiable: bool = False):
    # Snapshot-on-change. Under full-coverage-every-run the scraper re-sees
    # ~all listings each cycle; recording a row every time would add hundreds
    # of thousands of identical same-price snapshots per day. Only write when
    # the price actually differs from the listing's most recent snapshot —
    # price *history* (every change) is preserved, the table doesn't bloat.
    # ``listing_id`` is indexed and ``id`` is the autoincrement PK, so this is
    # a cheap point lookup. OLX/SV prices are integer-valued floats, so the
    # equality check is exact.
    last = (
        session.query(PriceSnapshot.price_eur)
        .filter(PriceSnapshot.listing_id == listing_id)
        .order_by(PriceSnapshot.id.desc())
        .first()
    )
    if last is not None and last[0] == price_eur:
        return
    snap = PriceSnapshot(
        listing_id=listing_id,
        price_eur=price_eur,
        negotiable=negotiable,
        scraped_at=_utcnow(),
    )
    session.add(snap)


def apply_freshness_refresh(session: Session, olx_id: str, details: dict) -> dict:
    """Update last_seen_at + add a price_snapshot for an existing listing.

    Used by the alerts pipeline to re-check a candidate's current price
    before sending: if the seller raised the price after our last scrape,
    the stale snapshot's discount no longer reflects reality.

    Returns ``{olx_id, old_price, new_price, price_changed}``. ``new_price``
    is None when the detail page didn't yield a parseable price (treat as
    "no useful refresh"; caller decides whether to still alert on the
    stale snapshot).
    """
    listing = session.query(Listing).filter_by(olx_id=olx_id).first()
    if not listing:
        return {"olx_id": olx_id, "old_price": None,
                "new_price": None, "price_changed": False}

    new_price = details.get("price_eur")
    listing.last_seen_at = _utcnow()
    last_snap = (
        session.query(PriceSnapshot)
        .filter_by(listing_id=listing.id)
        .order_by(PriceSnapshot.scraped_at.desc())
        .first()
    )
    old_price = last_snap.price_eur if last_snap else None

    result = {"olx_id": olx_id, "old_price": old_price,
              "new_price": new_price, "price_changed": False}
    if new_price is None:
        return result
    # 0.5 EUR tolerance — float round-trip noise from JSON-LD shouldn't
    # spawn a new snapshot row.
    if last_snap is None or abs(last_snap.price_eur - new_price) > 0.5:
        result["price_changed"] = True
        add_price_snapshot(session, listing.id, new_price,
                           bool(details.get("negotiable", False)))
    return result


def upsert_unmatched(session: Session, data: dict, reason: str) -> UnmatchedListing:
    """Insert or update an unmatched listing."""
    row = session.query(UnmatchedListing).filter_by(olx_id=data["olx_id"]).first()
    now = _utcnow()
    fields = {
        "url": data.get("url", ""),
        "title": data.get("title"),
        "brand": data.get("brand", ""),
        "model": data.get("model", ""),
        "year": data.get("year"),
        "price_eur": data.get("price_eur"),
        "mileage_km": data.get("mileage_km"),
        "fuel_type": data.get("fuel_type"),
        "city": data.get("city"),
        "district": data.get("district"),
        "seller_type": data.get("seller_type"),
        "description": data.get("description"),
        "reason": reason,
        "source": data.get("source", "olx"),
    }
    if row:
        for k, v in fields.items():
            if v is not None:
                setattr(row, k, v)
        row.last_seen_at = now
        row.is_active = True
    else:
        row = UnmatchedListing(olx_id=data["olx_id"], **fields,
                               first_seen_at=now, last_seen_at=now, is_active=True)
        session.add(row)
    session.flush()
    return row


def get_enriched_hashes(session: Session) -> dict[str, str]:
    """Return {olx_id: description_hash} for listings that have llm_extras."""
    rows = session.query(Listing.olx_id, Listing.llm_description_hash).filter(
        Listing.llm_extras.isnot(None),
        Listing.llm_description_hash.isnot(None),
    ).all()
    return {r[0]: r[1] for r in rows}


def get_duplicate_ids(session: Session) -> set[str]:
    """Return olx_ids of listings marked as duplicates."""
    rows = session.query(Listing.olx_id).filter(
        Listing.duplicate_of.isnot(None),
    ).all()
    return {r[0] for r in rows}


# OLX / StandVirtual phrases that confirm a listing is no longer
# available (page returns 200 with a "removed" message rather than a
# proper 404). Lowercased for case-insensitive substring match.
_DEAD_LISTING_MARKERS = (
    # OLX.pt
    "anúncio que tentas aceder não existe ou foi eliminado",
    "anúncio que pretende aceder não existe",
    "this advert no longer exists",
    "página que estás à procura não existe",
    # StandVirtual
    "página não encontrada",
    "anúncio não disponível",
    "anúncio que procuras não está disponível",
)


_PROBE_LIMITER = None
_PROBE_LIMITER_LOCK = threading.Lock()


def _probe_limiter():
    """Space probes out instead of firing them eight at a time.

    A bounded pool caps how many requests are in flight, not how fast they
    leave: eight threads fire together, drain, fire together again, which is
    the shape a CDN's reputation rules are built to notice (see
    tests/test_scrape_pacing.py). The relay does not make that free — bursts
    would get the Worker's addresses blocked instead of this host's.
    """
    global _PROBE_LIMITER
    if _PROBE_LIMITER is None:
        with _PROBE_LIMITER_LOCK:
            if _PROBE_LIMITER is None:
                from src.parser.scraper import _OLX_MAX_RPS, _RateLimiter

                _PROBE_LIMITER = _RateLimiter(_OLX_MAX_RPS)
    return _PROBE_LIMITER


def _verify_listing_alive(url: str, timeout: float = 8.0) -> bool | None:
    """Probe a listing URL.

    Returns:
      - True   — alive (HTTP 200, no dead-marker phrases on page)
      - False  — confirmed dead (HTTP 404 / 410, or 200-page with a
                 known "removed/expired" message)
      - None   — transient/unknown (timeout, 5xx, network error,
                 unexpected status). Caller should NOT deactivate on
                 None — better to wait one more cycle than misclassify.

    Used by ``mark_inactive`` to verify before deactivating, so a
    listing that just dropped out of the scraper's search-result page
    one cycle (promoted-slot rotation, pagination drift) doesn't get
    flagged "sold" while still actively listed.
    """
    from src.parser.relay import relay_rewrite

    request_url, relay_headers = relay_rewrite(
        url, _PROBE_CLIENT.headers.get("User-Agent"))
    _probe_limiter().acquire()
    try:
        resp = _PROBE_CLIENT.get(request_url, timeout=timeout,
                                 headers=relay_headers or None)
    except (httpx.TimeoutException, httpx.HTTPError, OSError):
        return None
    if resp.status_code in (404, 410):
        return False
    if resp.status_code != 200:
        return None
    text = (resp.text or "").lower()
    if any(m in text for m in _DEAD_LISTING_MARKERS):
        return False
    return True


def revalidate_recent_sold(
    session: Session, source: str,
    max_age_days: int = 14, limit: int = 300, max_workers: int = 4,
) -> dict:
    """Probe the URLs of recently-deactivated listings and restore the
    ones that turn out to still be live on the source.

    Self-heals the false-positive 'sold' deactivations ``mark_inactive``
    produces when a listing temporarily drops out of the scraper's
    search-results page — promoted-slot rotation, pagination drift,
    anti-bot blocks. Without this, the only way to undo such a flag
    was the one-shot ``heal_false_sold.py`` script. Wiring it into
    every scrape (called BEFORE ``mark_inactive``) means the dashboard
    self-corrects within one cycle.

    Source-scoped: an OLX revalidation never probes StandVirtual URLs
    and vice-versa. ``max_age_days`` keeps the candidate set small —
    ancient sold listings are far more likely to be genuinely gone, so
    re-probing them is a waste of HTTP budget. ``limit`` caps the
    per-cycle work so we don't blow up scrape duration; the rest get
    picked up over subsequent cycles in deactivated_at order.

    Returns a stats dict: {checked, restored, still_dead, deferred}.
    """
    import logging
    from sqlalchemy import or_
    from concurrent.futures import ThreadPoolExecutor

    log = logging.getLogger(__name__)

    if source == "olx":
        source_filter = or_(Listing.source == "olx", Listing.source.is_(None))
    else:
        source_filter = Listing.source == source

    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=max_age_days)
    candidates = (
        session.query(Listing)
        .filter(
            Listing.is_active == False,
            Listing.deactivation_reason == "sold",
            Listing.deactivated_at >= cutoff,
            source_filter,
        )
        .order_by(Listing.deactivated_at.desc())
        .limit(limit)
        .all()
    )

    if not candidates:
        return {"checked": 0, "restored": 0, "still_dead": 0, "deferred": 0}

    log.info(
        "revalidate_recent_sold(%s): probing %d candidates "
        "(max_age=%dd, workers=%d)",
        source, len(candidates), max_age_days, max_workers,
    )

    restored_ids: list[int] = []
    still_dead = 0
    deferred = 0

    def _probe(listing):
        return listing.id, _verify_listing_alive(listing.url)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for lid, status in executor.map(_probe, candidates):
            if status is True:
                restored_ids.append(lid)
            elif status is False:
                still_dead += 1
            else:
                deferred += 1

    if restored_ids:
        for chunk in _chunked(restored_ids):
            session.query(Listing).filter(Listing.id.in_(chunk)).update(
                {
                    "is_active": True,
                    "deactivated_at": None,
                    "deactivation_reason": None,
                },
                synchronize_session="evaluate",
            )

    log.info(
        "revalidate_recent_sold(%s): restored %d, still dead %d, deferred %d",
        source, len(restored_ids), still_dead, deferred,
    )
    return {
        "checked": len(candidates),
        "restored": len(restored_ids),
        "still_dead": still_dead,
        "deferred": deferred,
    }


def mark_inactive(
    session: Session, source: str, active_olx_ids: set[str],
    verify_via_url: bool = True, max_workers: int = 8,
) -> int:
    """Mark listings of one source not seen in this scrape as inactive.

    Source-scoped: an OLX outage (anti-bot, broken selector, network) must
    not sweep StandVirtual rows and vice-versa. Refuses to do anything if
    *active_olx_ids* is empty — that almost certainly means the scrape
    failed completely, and deactivating every row of that source is the
    wrong default.

    ``verify_via_url=True`` (default) probes each candidate's URL before
    marking it inactive — eliminates the false-positive "marked sold but
    still on OLX" pattern caused by promoted-slot rotation, pagination
    drift, and other transient scrape misses (the 2026-05-03 audit
    flagged Alfa Romeo 147 ``JmEjz`` as one such case). Listings that
    don't return a definitive 404 / dead-marker stay active.

    Pass ``verify_via_url=False`` for tests or for the legacy
    "trust scrape results" behaviour.
    """
    import logging
    from sqlalchemy import or_
    log = logging.getLogger(__name__)
    if not active_olx_ids:
        log.warning(
            "mark_inactive(%s): empty scraped_ids, refusing to deactivate", source,
        )
        return 0
    if source == "olx":
        source_filter = or_(Listing.source == "olx", Listing.source.is_(None))
    else:
        source_filter = Listing.source == source

    # NOT IN over a set decomposes into AND of NOT IN over its parts, so
    # the exclusion list survives chunking unchanged. A deep sweep hands
    # this tens of thousands of ids.
    not_seen = [~Listing.olx_id.in_(chunk) for chunk in _chunked(active_olx_ids)]
    candidates = session.query(Listing).filter(
        Listing.is_active == True,
        source_filter,
        *not_seen,
    ).all()
    if not candidates:
        return 0

    if not verify_via_url:
        now = _utcnow()
        count = 0
        for chunk in _chunked(c.id for c in candidates):
            count += session.query(Listing).filter(
                Listing.id.in_(chunk),
            ).update({
                "is_active": False,
                "deactivated_at": now,
                "deactivation_reason": "sold",
            }, synchronize_session="evaluate")
        log.info("Marked %d %s listings as inactive (no URL verify)", count, source)
        return count

    log.info(
        "mark_inactive(%s): verifying %d candidates by URL probe (%d workers)",
        source, len(candidates), max_workers,
    )

    from concurrent.futures import ThreadPoolExecutor

    confirmed_dead_ids: list[int] = []
    alive = 0
    deferred = 0

    def _probe(listing):
        return listing.id, _verify_listing_alive(listing.url)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for lid, status in executor.map(_probe, candidates):
            if status is True:
                alive += 1
            elif status is False:
                confirmed_dead_ids.append(lid)
            else:
                deferred += 1

    if not confirmed_dead_ids:
        log.info(
            "mark_inactive(%s): no confirmed dead (alive=%d, deferred=%d)",
            source, alive, deferred,
        )
        return 0

    now = _utcnow()
    count = 0
    for chunk in _chunked(confirmed_dead_ids):
        count += session.query(Listing).filter(
            Listing.id.in_(chunk),
        ).update({
            "is_active": False,
            "deactivated_at": now,
            "deactivation_reason": "sold",
        }, synchronize_session="evaluate")
    log.info(
        "mark_inactive(%s): %d marked sold, %d still alive, %d deferred (transient)",
        source, count, alive, deferred,
    )
    return count


# Bug-fix cutoff for `heal_mass_sweeps`. Commit 92cfa8c on this date made
# `mark_inactive` source-scoped and added the <10 % anomaly gate, so any
# >threshold-row sweep deactivated on/after this timestamp is *real*
# market churn (or a separate bug) — auto-reverting it would silently
# resurrect genuinely sold rows. Healer scope is therefore frozen to
# pre-cutoff sweeps; the only follow-up needed if a future bug regresses
# this is a fresh, dated cutoff.
_HEAL_CUTOFF = datetime(2026, 5, 1)


def heal_mass_sweeps(session: Session, threshold: int = 500) -> int:
    """Reverse mass-deactivation sweeps left by the source-blind mark_inactive.

    Until 2026-05, ``mark_inactive`` ignored ``Listing.source``: a single
    failed OLX (or SV) scrape would mark every row of that source ``sold``
    in one bulk UPDATE. All those rows share an identical
    ``deactivated_at`` (one ``_utcnow()`` call applied to the whole batch),
    so the bug's fingerprint is a ``(source, deactivated_at)`` bucket of
    hundreds-to-thousands of rows. Real per-cycle churn is ~50–200 per
    source, so a threshold of 500 cleanly separates "buggy sweep" from
    "normal mark_inactive batch".

    Bounded by ``_HEAL_CUTOFF`` so post-fix sweeps are never auto-undone.
    Once the buggy code is gone any 500+ row deactivation in a single
    timestamp is genuine churn (or a different bug worth investigating
    by hand), not something to silently resurrect.

    Runs at the start of every scrape so any historical sweep is
    auto-recovered. Idempotent — once healed, the query finds nothing
    and the function is a fast no-op.

    Returns the number of rows restored.
    """
    import logging
    log = logging.getLogger(__name__)

    bad_buckets = (
        session.query(Listing.source, Listing.deactivated_at, func.count(Listing.id))
        .filter(
            Listing.is_active == False,  # noqa: E712
            Listing.deactivation_reason == "sold",
            Listing.deactivated_at.isnot(None),
            Listing.deactivated_at < _HEAL_CUTOFF,
        )
        .group_by(Listing.source, Listing.deactivated_at)
        .having(func.count(Listing.id) > threshold)
        .all()
    )
    if not bad_buckets:
        return 0

    total_restored = 0
    for source, ts, count in bad_buckets:
        log.warning(
            "Auto-healing buggy mark_inactive sweep: source=%s deactivated_at=%s rows=%d",
            source, ts, count,
        )
        restored = session.query(Listing).filter(
            Listing.is_active == False,  # noqa: E712
            Listing.source.is_(source) if source is None else Listing.source == source,
            Listing.deactivated_at == ts,
            Listing.deactivation_reason == "sold",
        ).update({
            "is_active": True,
            "deactivated_at": None,
            "deactivation_reason": None,
        }, synchronize_session=False)
        total_restored += restored

    session.commit()
    log.warning(
        "Auto-healed %d rows across %d buggy sweep events. "
        "Next scrape will re-confirm live rows; truly sold ones get "
        "re-deactivated correctly by the now source-scoped mark_inactive.",
        total_restored, len(bad_buckets),
    )
    return total_restored


def backfill_deactivated_at(session: Session) -> int:
    """Backfill deactivated_at from last_seen_at for old inactive listings."""
    import logging
    log = logging.getLogger(__name__)
    rows = session.query(Listing).filter(
        Listing.is_active == False,
        Listing.deactivated_at.is_(None),
    ).all()
    for listing in rows:
        listing.deactivated_at = listing.last_seen_at
        listing.deactivation_reason = "sold"
    if rows:
        session.commit()
    log.info("Backfilled deactivated_at for %d listings", len(rows))
    return len(rows)


_MERGE_FIELDS = [
    "model", "engine_cc", "fuel_type", "horsepower", "transmission",
    "segment", "doors", "seats", "color", "condition", "drive_type", "origin", "co2_g_km",
    "registration_month", "city", "district",
    "seller_type", "description", "llm_extras", "llm_description_hash",
    "desc_mentions_repair", "desc_mentions_accident", "real_mileage_km", "desc_mentions_num_owners",
    "desc_mentions_customs_cleared", "right_hand_drive", "generation",
]


def _merge_into_canonical(canonical: "Listing", duplicate: "Listing"):
    """Fill empty fields on the canonical listing from the duplicate."""
    for field in _MERGE_FIELDS:
        canon_val = getattr(canonical, field, None)
        dup_val = getattr(duplicate, field, None)
        if (canon_val is None or canon_val == "") and dup_val not in (None, ""):
            setattr(canonical, field, dup_val)


def deduplicate_cross_platform(session: Session) -> int:
    """Detect likely duplicates between OLX and StandVirtual.

    When the same car is manually posted on both platforms, match by
    (brand, model, year, mileage ±10%, price ±10%, district).
    The earlier-seen listing is canonical; the duplicate gets ``duplicate_of`` set.
    Missing attributes on the canonical listing are filled from the duplicate.
    Returns the number of newly marked duplicates.
    """
    import logging
    log = logging.getLogger("dedup")

    active = session.query(Listing).filter(
        Listing.is_active == True,
        Listing.duplicate_of.is_(None),
        Listing.brand != "",
        Listing.model != "",
        Listing.year.isnot(None),
        Listing.mileage_km.isnot(None),
        Listing.mileage_km != 0,
    ).all()

    log.info("Dedup: loaded %d active candidates", len(active))

    # Pre-fetch latest price per listing in one query (avoid N+1 lazy loads)
    latest_sub = (
        session.query(
            PriceSnapshot.listing_id,
            func.max(PriceSnapshot.scraped_at).label("max_at"),
        )
        .group_by(PriceSnapshot.listing_id)
        .subquery()
    )
    price_rows = (
        session.query(PriceSnapshot.listing_id, PriceSnapshot.price_eur)
        .join(latest_sub,
              (PriceSnapshot.listing_id == latest_sub.c.listing_id)
              & (PriceSnapshot.scraped_at == latest_sub.c.max_at))
        .all()
    )
    latest_prices: dict[int, float | None] = {lid: price for lid, price in price_rows}

    by_key: dict[tuple, list[Listing]] = {}
    for l in active:
        # Group by (brand, model, year, district) for candidate pairs
        key = (l.brand.lower(), (l.model or "").lower(), l.year, (l.district or "").lower())
        by_key.setdefault(key, []).append(l)

    marked = 0
    for key, group in by_key.items():
        if len(group) < 2:
            continue
        # Only check cross-platform pairs
        olx_listings = [l for l in group if (l.source or "olx") == "olx"]
        sv_listings = [l for l in group if (l.source or "olx") == "standvirtual"]
        if not olx_listings or not sv_listings:
            continue

        for sv in sv_listings:
            for olx in olx_listings:
                if sv.duplicate_of or olx.duplicate_of:
                    continue
                # Mileage within 10% (require both to have mileage)
                if not sv.mileage_km or not olx.mileage_km:
                    continue
                ratio = sv.mileage_km / olx.mileage_km
                if not (0.9 <= ratio <= 1.1):
                    continue
                # Price within 10% (use pre-fetched latest prices)
                sv_price = latest_prices.get(sv.id)
                olx_price = latest_prices.get(olx.id)
                if sv_price and olx_price:
                    p_ratio = sv_price / olx_price
                    if not (0.9 <= p_ratio <= 1.1):
                        continue
                # Match! Keep the most recently updated as canonical
                if (olx.last_seen_at or datetime.min) >= (sv.last_seen_at or datetime.min):
                    canonical, duplicate = olx, sv
                else:
                    canonical, duplicate = sv, olx
                duplicate.duplicate_of = canonical.olx_id
                _merge_into_canonical(canonical, duplicate)
                log.info("Dedup: %s %s is duplicate of %s %s (%s %s %s)",
                         duplicate.source, duplicate.olx_id,
                         canonical.source, canonical.olx_id,
                         sv.brand, sv.model, sv.year)
                marked += 1
                break  # each SV listing matches at most one OLX listing

    if marked:
        session.commit()
        log.info("Dedup: marked %d cross-platform duplicates", marked)
    return marked


SAME_PLATFORM_KM_TOLERANCE = 0.05


def _mileage_agrees(a, b, tolerance: float = SAME_PLATFORM_KM_TOLERANCE) -> bool:
    """Whether two odometer readings are close enough to be one car."""
    if not a or not b:
        return False
    return abs(a - b) / max(a, b) <= tolerance


def _photo_hashes_for(session: Session, olx_ids) -> dict:
    """``{olx_id: [phash, ...]}`` for the listings about to be compared."""
    from src.analytics.photo_match import load_photo_hashes
    return load_photo_hashes(session, olx_ids)


def _same_car_evidence(a_hashes, b_hashes, a_km, b_km,
                       a_price, b_price) -> str | None:
    """Why these two listings are one car, or None if they are not.

    Photographs decide whenever both sides have them. Without them the old
    attribute rule still applies, so listings recorded before the fingerprint
    table keep being deduplicated exactly as they were.
    """
    from src.analytics.photo_match import MIN_MATCHED_PHOTOS, photo_overlap
    if a_hashes and b_hashes:
        matched, _score = photo_overlap(a_hashes, b_hashes)
        if matched >= MIN_MATCHED_PHOTOS:
            return f"{matched} shared photos"
        return None
    if a_km != b_km:
        return None
    if a_price and b_price:
        return "price+mileage" if 0.99 <= b_price / a_price <= 1.01 else None
    if a_price or b_price:
        return None
    return "mileage"


def deduplicate_same_platform(session: Session) -> int:
    """Detect duplicate listings posted twice on the *same* platform.

    Some StandVirtual dealers re-post the same car under a fresh listing
    ID for visibility, leaving two near-identical entries in the corpus.
    The cross-platform dedup explicitly skips these (its loop requires one
    OLX + one SV side per group), so the dashboard's deal scorer sees both
    rows and emits twin signals — the 2026-05-02 audit caught this with
    Peugeot 206 ``8Q0ll0`` / ``8Q0ll4`` (both StandVirtual, same
    €700 / 43200 km / 2008 / district).

    Candidates share source, brand, model, year and district, and their
    mileage agrees within 5 %. What settles it is the photographs: the pair is
    one car when the two galleries share a frame at Hamming distance 2 or less.

    The attribute rule this replaces asked for an identical odometer reading
    and a price within 1 %, which is why it found almost nothing. Of 163
    candidate pairs sampled from live OLX listings on 2026-09-20, photographs
    confirmed 34 as one car — and every one of those carried two different
    prices, from 6500/6399 to 7500/5000. Requiring the prices to agree rejects
    duplicates by definition, because the point of the second ad is usually the
    new price. Mileage drifts too, by re-typing or by driving (265000/275000,
    210000/200000), and the exact-match rule gave up a fifth of what was
    findable for it. Beyond 5 % apart nothing was ever confirmed, and neither
    was anything in the control group, so the window closes there.

    Two shared frames are required, not one. Dealers open their galleries with
    a branded card and close them with a certificate, and those frames are
    identical across their stock: the first two matches found on live data were
    a Golf tied to a Spacetourer by one dealer's logo card, and two different
    Teslas tied by the same battery-certificate template.

    Pairs where either side has no stored photo hashes — everything from
    before the fingerprint table — fall back to the old attribute rule, so
    this never marks fewer duplicates than it did.

    The earlier-seen listing is canonical.
    """
    import logging
    log = logging.getLogger("dedup")

    active = session.query(Listing).filter(
        Listing.is_active == True,
        Listing.duplicate_of.is_(None),
        Listing.brand != "",
        Listing.model != "",
        Listing.year.isnot(None),
        Listing.mileage_km.isnot(None),
        Listing.mileage_km != 0,
    ).all()

    log.info("Same-platform dedup: loaded %d active candidates", len(active))

    latest_sub = (
        session.query(
            PriceSnapshot.listing_id,
            func.max(PriceSnapshot.scraped_at).label("max_at"),
        )
        .group_by(PriceSnapshot.listing_id)
        .subquery()
    )
    price_rows = (
        session.query(PriceSnapshot.listing_id, PriceSnapshot.price_eur)
        .join(latest_sub,
              (PriceSnapshot.listing_id == latest_sub.c.listing_id)
              & (PriceSnapshot.scraped_at == latest_sub.c.max_at))
        .all()
    )
    latest_prices: dict[int, float | None] = {lid: price for lid, price in price_rows}

    by_key: dict[tuple, list[Listing]] = {}
    for l in active:
        key = (
            (l.source or "olx"),
            l.brand.lower(),
            (l.model or "").lower(),
            l.year,
            (l.district or "").lower(),
        )
        by_key.setdefault(key, []).append(l)

    groups = [g for g in by_key.values() if len(g) > 1]
    hashes = _photo_hashes_for(session, [l.olx_id for g in groups for l in g])

    marked = 0
    for group in groups:
        group.sort(key=lambda l: l.first_seen_at or datetime.max)
        for i, canonical in enumerate(group):
            if canonical.duplicate_of:
                continue
            canonical_price = latest_prices.get(canonical.id)
            for duplicate in group[i + 1:]:
                if duplicate.duplicate_of:
                    continue
                if not _mileage_agrees(canonical.mileage_km, duplicate.mileage_km):
                    continue
                dup_price = latest_prices.get(duplicate.id)
                evidence = _same_car_evidence(
                    hashes.get(canonical.olx_id), hashes.get(duplicate.olx_id),
                    canonical.mileage_km, duplicate.mileage_km,
                    canonical_price, dup_price,
                )
                if not evidence:
                    continue
                duplicate.duplicate_of = canonical.olx_id
                _merge_into_canonical(canonical, duplicate)
                log.info("Same-platform dedup: %s %s is duplicate of %s by %s "
                         "(%s %s %s, %d km, EUR %s)",
                         duplicate.source, duplicate.olx_id, canonical.olx_id,
                         evidence, canonical.brand, canonical.model,
                         canonical.year, canonical.mileage_km, canonical_price)
                marked += 1

    if marked:
        session.commit()
        log.info("Same-platform dedup: marked %d duplicates", marked)
    return marked


MARKET_COPY_KM_TOLERANCE = 0.005
MARKET_COPY_PRICE_TOLERANCE = 0.05
MARKET_COPY_MIN_KM = 1000


def deduplicate_market(session: Session, country_code: str) -> int:
    """Point a classified's copy of a car at the AutoScout24 row of the same car.

    A foreign dealer advertises one car on every site, so a market read from two
    platforms holds it twice. A pair is one car when make, year and postcode are
    equal, the odometers agree within 0.5 % and the prices within 5 %. The model
    is not asked for, because the two sites name one car differently often enough
    to hide half of the pairs. Under 1000 km, where a dealer has a row of
    identical cars, the model has to agree as well.

    A copy whose AutoScout24 row is no longer for sale is a car of its own again,
    otherwise a car still advertised would vanish from its market. Neither step
    is a sighting, so ``last_seen_at`` stays on the day the advert was last read.

    Returns the number of newly marked copies.
    """
    from src.countries import platforms_for, source_for

    primary = source_for(country_code)
    classifieds = [p.source for p in platforms_for(country_code)
                   if p.source != primary and not p.legacy]
    original = aliased(Listing)
    session.query(Listing).filter(
        Listing.source.in_(classifieds),
        Listing.duplicate_of.isnot(None),
        ~session.query(original.id).filter(original.olx_id == Listing.duplicate_of,
                                           original.is_active.isnot(False)).exists(),
    ).update({Listing.duplicate_of: None, Listing.last_seen_at: Listing.last_seen_at},
             synchronize_session=False)

    rows = (session.query(Listing.id, Listing.olx_id, Listing.source, Listing.brand,
                          Listing.model, Listing.year, Listing.mileage_km, Listing.zip_code)
            .filter(Listing.source.in_([primary, *classifieds]),
                    Listing.is_active.isnot(False),
                    Listing.duplicate_of.is_(None),
                    Listing.year.isnot(None),
                    Listing.mileage_km > 0,
                    Listing.zip_code.isnot(None))
            .all())
    originals: dict[tuple, list] = {}
    copies = []
    for row in rows:
        if row.source == primary:
            key = (row.brand.lower(), row.year, row.zip_code)
            originals.setdefault(key, []).append(row)
        else:
            copies.append(row)

    pairs = [(copy, [row for row in originals.get(
                         (copy.brand.lower(), copy.year, copy.zip_code), [])
                     if _mileage_agrees(row.mileage_km, copy.mileage_km,
                                        MARKET_COPY_KM_TOLERANCE)
                     and (copy.mileage_km >= MARKET_COPY_MIN_KM or row.model == copy.model)])
             for copy in copies]
    pairs = [(copy, found) for copy, found in pairs if found]
    ids = {row.id for copy, found in pairs for row in (copy, *found)}
    latest: dict[int, float] = {}
    for chunk in _chunked(ids):
        latest.update(session.query(PriceSnapshot.listing_id, PriceSnapshot.price_eur)
                      .filter(PriceSnapshot.listing_id.in_(chunk),
                              PriceSnapshot.price_eur.isnot(None))
                      .order_by(PriceSnapshot.scraped_at).all())

    marked = 0
    for copy, found in pairs:
        price = latest.get(copy.id)
        same = [row for row in found if price and latest.get(row.id)
                and abs(latest[row.id] - price) / price <= MARKET_COPY_PRICE_TOLERANCE]
        if not same:
            continue
        closest = min(same, key=lambda row: abs(row.mileage_km - copy.mileage_km))
        session.query(Listing).filter(Listing.id == copy.id).update(
            {Listing.duplicate_of: closest.olx_id, Listing.last_seen_at: Listing.last_seen_at},
            synchronize_session=False)
        marked += 1
    session.commit()
    return marked


def compute_market_stats(
    session: Session,
    target_date: date | None = None,
    changed_pairs: set[tuple[str, str]] | None = None,
):
    """Compute and store daily aggregate stats per brand+model.

    If *changed_pairs* is provided, only recompute stats for those
    (brand, model) pairs — much faster during incremental scraping.
    Pass None (or omit) for a full recompute.
    """
    import logging
    from statistics import median as _median
    log = logging.getLogger(__name__)

    target_date = target_date or date.today()

    query = (
        session.query(
            Listing.brand, Listing.model, Listing.year, PriceSnapshot.price_eur,
        )
        .join(PriceSnapshot, PriceSnapshot.listing_id == Listing.id)
        .filter(Listing.is_active == True, PriceSnapshot.price_eur.isnot(None))
    )
    from sqlalchemy import or_, tuple_
    if changed_pairs:
        # A pair costs two parameters, so chunk at half the budget.
        query = query.filter(or_(*[
            tuple_(Listing.brand, Listing.model).in_(chunk)
            for chunk in _chunked(changed_pairs, _MAX_BIND_PARAMS // 2)
        ]))

    rows = query.all()
    log.info("Market stats: fetched %d price rows%s", len(rows),
             f" for {len(changed_pairs)} pairs" if changed_pairs else " (full)")

    # Aggregate in Python — no N+1 queries
    groups: dict[tuple[str, str], dict] = {}
    for brand, model, year, price in rows:
        key = (brand, model)
        if key not in groups:
            groups[key] = {"prices": [], "years": []}
        groups[key]["prices"].append(float(price))
        if year is not None:
            groups[key]["years"].append(year)

    # Pre-fetch existing MarketStats for target_date (only relevant pairs)
    existing_query = session.query(MarketStats).filter_by(date=target_date)
    if changed_pairs:
        existing_query = existing_query.filter(or_(*[
            tuple_(MarketStats.brand, MarketStats.model).in_(chunk)
            for chunk in _chunked(changed_pairs, _MAX_BIND_PARAMS // 2)
        ]))
    existing_map: dict[tuple, MarketStats] = {}
    for ms in existing_query.all():
        existing_map[(ms.brand, ms.model, ms.year_from, ms.year_to)] = ms

    log.info("Market stats: computing for %d brand+model groups...", len(groups))

    for (brand, model), data in groups.items():
        prices = data["prices"]
        years = data["years"]

        median_price = _median(prices) if prices else None
        avg_price = sum(prices) / len(prices) if prices else None
        min_price = min(prices) if prices else None
        max_price = max(prices) if prices else None
        count = len(prices)
        year_from = min(years) if years else None
        year_to = max(years) if years else None

        stats_key = (brand, model, year_from, year_to)
        existing = existing_map.get(stats_key)

        if existing:
            existing.median_price_eur = median_price
            existing.avg_price_eur = avg_price
            existing.min_price_eur = min_price
            existing.max_price_eur = max_price
            existing.listing_count = count
        else:
            ms = MarketStats(
                brand=brand, model=model,
                year_from=year_from, year_to=year_to,
                date=target_date,
                median_price_eur=median_price,
                avg_price_eur=avg_price,
                min_price_eur=min_price,
                max_price_eur=max_price,
                listing_count=count,
            )
            session.add(ms)
            existing_map[stats_key] = ms

    session.commit()
    log.info("Market stats: saved %d groups for %s", len(groups), target_date)


# ---------------------------------------------------------------------------
# Queries for dashboard
# ---------------------------------------------------------------------------

# PostgreSQL's wire protocol caps a statement at 65535 bound parameters,
# and an id list is one parameter per element. SQLite never complained, so
# these queries grew unbounded: the snapshot load reached 103k ids and
# mark_inactive's exclusion list grows with every deep sweep. 20k leaves
# room for the rest of the statement's parameters.
_MAX_BIND_PARAMS = 20_000


def _chunked(values, size: int = _MAX_BIND_PARAMS):
    """Split *values* into lists small enough for one bound statement."""
    values = list(values)
    for start in range(0, len(values), size):
        yield values[start:start + size]


def get_listings_df(session: Session, country_code: str = "PT") -> pd.DataFrame:
    """One market's listings as a DataFrame. Portugal unless asked otherwise.

    The market is a parameter and not a filter the caller remembers to add,
    because one table now holds every country this project reads and a German
    price is a different quantity in a different market with a different tax on
    it. A frame that quietly mixed the two would not raise anything; it would
    ship a Portuguese median that is part German. Defaulting to ``PT`` keeps
    every existing caller reading exactly the corpus it has always read, and
    makes reaching for another market something you have to write down.

    ``country_code=None`` returns every market at once, which is for migrations
    and audits rather than for anything that prices a car.

    Batches the price-snapshot load into one query keyed by listing id,
    replacing the old N+1 lazy-relationship access that fired one SELECT
    per listing on the hot dashboard-load path.

    An ad whose run ended is handed out as ``ran_out`` although the table says
    ``sold``, see ``analytics.ad_expiry``.
    """
    from src.analytics.ad_expiry import with_ran_out

    query = session.query(Listing)
    if country_code is not None:
        code = str(country_code).upper()
        if code == "PT":
            query = query.filter(_or_(Listing.country_code == code,
                                      Listing.country_code.is_(None)))
        else:
            query = query.filter(Listing.country_code == code)
    q = query.all()
    no_rows = not q
    if no_rows:
        q = [Listing(olx_id="", url="", brand="", model="")]

    # Every listing is in *q*, so the id set is expressible as a subquery —
    # zero bound parameters instead of one per listing.
    snap_rows = [] if no_rows else (
        session.query(PriceSnapshot)
        .filter(PriceSnapshot.listing_id.in_(
            query.with_entities(Listing.id).scalar_subquery()))
        .order_by(PriceSnapshot.listing_id, PriceSnapshot.scraped_at.desc())
        .all()
    )
    snaps_by_listing: dict[int, list] = {}
    for s in snap_rows:
        snaps_by_listing.setdefault(s.listing_id, []).append(s)

    # Batch-load sellers keyed by uuid. The dashboard's hot path runs
    # this every load — issuing one IN-query is O(unique sellers) rather
    # than O(listings) which would lazy-load through ``Listing.seller``.
    # An empty dict on a fresh DB (no backfill yet) lets the row loop
    # stay branch-free; missing sellers map to all-None columns.
    seller_uuids = {l.seller_uuid for l in q if l.seller_uuid}
    if seller_uuids:
        sellers_by_uuid = {
            s.uuid: s
            for chunk in _chunked(seller_uuids)
            for s in session.query(Seller).filter(Seller.uuid.in_(chunk)).all()
        }
    else:
        sellers_by_uuid = {}

    # Per-seller rotation rate for flipper detection. Counts how many
    # distinct listings each ``seller_uuid`` has had first-seen in the
    # last 90 days — a flipper rotates many cars over time even if their
    # current snapshot ``seller_cars_count`` is small. Capturing the time
    # axis (rotation) separately from the snapshot (concurrent inventory)
    # gives the price model two complementary primitives instead of one
    # ambiguous count.
    #
    # Computed in SQL (single grouped count) rather than via DataFrame
    # ``groupby`` so we don't pay an N-listing pandas pass when the
    # dashboard hot path already takes ~3s. Listings without a resolved
    # ``seller_uuid`` (backfill pending) map to NaN in the column,
    # matching how every other seller_* field handles missing data.
    listings_count_90d_by_uuid: dict[str, int] = {}
    if seller_uuids:
        cutoff_90d = _utcnow() - timedelta(days=90)
        rows_90d = session.execute(
            sa_text(
                "SELECT seller_uuid, COUNT(*) FROM listings "
                "WHERE seller_uuid IS NOT NULL "
                "  AND first_seen_at >= :cutoff "
                "GROUP BY seller_uuid"
            ),
            {"cutoff": cutoff_90d},
        ).fetchall()
        listings_count_90d_by_uuid = {uuid: int(n) for uuid, n in rows_90d}

    rows = []
    for l in q:
        snaps = snaps_by_listing.get(l.id, [])
        latest_price = snaps[0].price_eur if snaps else None
        first_price = snaps[-1].price_eur if snaps else None

        # --- Price dynamics from snapshot history ---
        num_price_drops = 0
        max_drop_pct = 0.0
        price_drop_velocity = None
        days_since_last_drop = None
        if len(snaps) >= 2:
            last_drop_at = None
            # snaps are newest-first; walk from oldest to newest
            for i in range(len(snaps) - 1, 0, -1):
                older_price = snaps[i].price_eur
                newer_price = snaps[i - 1].price_eur
                if newer_price < older_price and older_price > 0:
                    num_price_drops += 1
                    drop_pct = (older_price - newer_price) / older_price * 100
                    if drop_pct > max_drop_pct:
                        max_drop_pct = drop_pct
                    last_drop_at = snaps[i - 1].scraped_at
            if num_price_drops > 0 and first_price and first_price > 0:
                total_drop_pct = max((first_price - latest_price) / first_price * 100, 0)
                first_ts = snaps[-1].scraped_at
                last_ts = snaps[0].scraped_at
                span_days = max((last_ts - first_ts).total_seconds() / 86400, 1)
                price_drop_velocity = round(total_drop_pct / span_days, 3)
            if last_drop_at is not None:
                days_since_last_drop = max(
                    (snaps[0].scraped_at - last_drop_at).total_seconds() / 86400, 0
                )

        rows.append({
            "olx_id": l.olx_id, "url": l.url, "title": l.title,
            "brand": l.brand, "model": l.model, "year": l.year,
            "price_eur": latest_price,
            "first_price_eur": first_price,
            "num_price_drops": num_price_drops,
            "max_drop_pct": round(max_drop_pct, 1),
            "price_drop_velocity": price_drop_velocity,
            "days_since_last_drop": round(days_since_last_drop, 1) if days_since_last_drop is not None else None,
            "mileage_km": l.mileage_km, "engine_cc": l.engine_cc,
            "fuel_type": l.fuel_type, "horsepower": l.horsepower,
            "transmission": l.transmission, "segment": l.segment,
            "doors": l.doors, "seats": l.seats, "color": l.color,
            "condition": l.condition, "drive_type": l.drive_type,
            "photo_count": l.photo_count, "description_length": l.description_length,
            "city": l.city, "district": l.district,
            "seller_type": l.seller_type, "is_active": l.is_active,
            # ``generation`` is populated by the scrape pipeline at
            # upsert time (cli.py:185 calls get_generation). We surface
            # it here so the dashboard's segment-detail and ranker
            # pages can group by (brand, model, generation) without
            # rerunning prepare_active_for_model just to recover it.
            "generation": l.generation,
            # ``description`` was previously excluded for memory reasons,
            # but the dashboard's hard-block scan needs to see phrases like
            # "junta queimada" / "só reboque" that often live only in the
            # description, never the title. Active descriptions on a
            # 18k-listing release total ~3–4 MB raw — well below the
            # threshold that motivated the original exclusion. Inactive
            # rows also keep the field; downstream consumers that don't
            # need it ignore the column.
            "description": l.description,
            "llm_extras": l.llm_extras,
            "first_seen_at": l.first_seen_at,
            "last_seen_at": l.last_seen_at,
            "last_scraped_at": l.last_scraped_at,
            "valid_until": l.valid_until,
            # Enrichment columns
            "sub_model": l.sub_model,
            "trim_level": l.trim_level,
            "desc_mentions_repair": l.desc_mentions_repair,
            "desc_mentions_accident": l.desc_mentions_accident,
            "real_mileage_km": l.real_mileage_km,
            "desc_mentions_num_owners": l.desc_mentions_num_owners,
            "desc_mentions_customs_cleared": l.desc_mentions_customs_cleared,
            "right_hand_drive": l.right_hand_drive,
            "mechanical_condition": l.mechanical_condition,
            "damage_severity": l.damage_severity,
            "urgency": l.urgency,
            "warranty": l.warranty,
            "tuning_or_mods": l.tuning_or_mods,
            "taxi_fleet_rental": l.taxi_fleet_rental,
            "first_owner_selling": l.first_owner_selling,
            "source": l.source or "olx",
            "registration_month": l.registration_month,
            "co2_g_km": l.co2_g_km,
            "origin": l.origin,
            "is_damaged": l.is_damaged,
            "country": l.country_code or "PT",
            "country_code": l.country_code or "PT",
            "external_id": l.external_id,
            "image_url": l.image_url,
            "price_label": l.price_label,
            "zip_code": l.zip_code,
            "body_type": l.body_type,
            "power_kw": l.power_kw,
            "vat_label": l.vat_label,
            "vat_reclaimable": l.vat_reclaimable,
            "extras": l.extras,
            "duplicate_of": l.duplicate_of,
            "deactivated_at": l.deactivated_at,
            "deactivation_reason": l.deactivation_reason,
            # Seller pointer + per-listing trader-title claim. ``seller_uuid``
            # stays NULL until the backfill job resolves it from the
            # profile page (see scripts/backfill_sellers.py).
            "seller_uuid": l.seller_uuid,
            "seller_displayed_as": l.seller_displayed_as,
            "seller_profile_url": l.seller_profile_url,
            # Rotation rate (distinct listings under this uuid in last 90d).
            # Complements the snapshot ``seller_cars_count`` from the profile
            # page: a flipper rotates many cars over time even when only
            # 1-2 are concurrently active.
            "seller_listings_count_90d": (
                listings_count_90d_by_uuid.get(l.seller_uuid)
                if l.seller_uuid is not None else None
            ),
            **_seller_columns_for(sellers_by_uuid.get(l.seller_uuid)),
        })
    frame = pd.DataFrame(rows)
    return frame.iloc[0:0] if no_rows else with_ran_out(frame)


def _seller_columns_for(seller) -> dict:
    """Flatten a ``Seller`` row into seller_* keys for ``get_listings_df``.

    Returns all-None columns when *seller* is None (i.e. the listing's
    seller_uuid hasn't been backfilled yet) — keeps the DataFrame schema
    stable so downstream consumers can reference these columns
    unconditionally without testing for presence.
    """
    if seller is None:
        return {
            "seller_is_business": None,
            "seller_business_type": None,
            "seller_account_age_days": None,
            "seller_total_ads": None,
            "seller_cars_count": None,
            "seller_parts_count": None,
            "seller_commercial_count": None,
            "seller_motos_count": None,
            "seller_boats_count": None,
            "seller_other_auto_count": None,
            "seller_non_auto_count": None,
            "seller_distinct_car_brands": None,
            "seller_family_lifestyle_count": None,
            "seller_electronics_count": None,
            "seller_realestate_count": None,
            "seller_tools_industrial_count": None,
            "seller_pets_hobby_count": None,
            "seller_services_jobs_count": None,
            "seller_social_account_type": None,
            "seller_has_user_photo": None,
            "seller_position_lat": None,
            "seller_position_lon": None,
            "seller_profile_fetched_at": None,
        }
    age_days = None
    if seller.created_at is not None:
        # Rows written before the PostgreSQL move can still carry the
        # source ``+01:00`` offset: ``backfill_sellers`` stored the value as
        # an ISO string and SQLite kept it verbatim. ``_utcnow()`` is naive
        # (project convention), so subtracting one from the other raises.
        # Coerce the stored side to naive; the offset's wall-clock value is
        # close enough to UTC for an age-in-days computation.
        created_naive = seller.created_at
        if created_naive.tzinfo is not None:
            created_naive = created_naive.replace(tzinfo=None)
        age_days = max(int((_utcnow() - created_naive).total_seconds() / 86400), 0)
    is_biz = bool(seller.is_business) if seller.is_business is not None else None
    return {
        "seller_is_business": is_biz,
        "seller_business_type": seller.business_type,
        "seller_account_age_days": age_days,
        "seller_total_ads": seller.total_ads,
        "seller_cars_count": seller.cars_count,
        "seller_parts_count": seller.parts_count,
        "seller_commercial_count": seller.commercial_count,
        "seller_motos_count": seller.motos_count,
        "seller_boats_count": seller.boats_count,
        "seller_other_auto_count": seller.other_auto_count,
        "seller_non_auto_count": seller.non_auto_count,
        "seller_distinct_car_brands": seller.distinct_car_brands,
        "seller_family_lifestyle_count": seller.family_lifestyle_count,
        "seller_electronics_count": seller.electronics_count,
        "seller_realestate_count": seller.realestate_count,
        "seller_tools_industrial_count": seller.tools_industrial_count,
        "seller_pets_hobby_count": seller.pets_hobby_count,
        "seller_services_jobs_count": seller.services_jobs_count,
        "seller_social_account_type": seller.social_account_type,
        "seller_has_user_photo": seller.has_user_photo,
        "seller_position_lat": seller.position_lat,
        "seller_position_lon": seller.position_lon,
        "seller_profile_fetched_at": seller.profile_fetched_at,
    }


def get_price_snapshots_df(
    session: Session,
    since_days: int | None = 365,
) -> pd.DataFrame:
    """All price snapshots joined to their listing's brand/model/generation
    metadata, optionally restricted to the last ``since_days`` days.

    Used by the dashboard's segment-detail and market-trend pages to
    plot median ASK over time using the *real* price observed at each
    scrape, not just the first-seen value. ~25 MB for a 5-week window
    on the production DB; ``since_days=365`` is the default cap to
    keep memory bounded as the corpus grows.

    Returns columns: olx_id, brand, model, generation, fuel_type, year,
    price_eur, scraped_at, is_active, deactivation_reason,
    deactivated_at, duplicate_of.
    """
    query = (
        session.query(
            PriceSnapshot.price_eur,
            PriceSnapshot.scraped_at,
            Listing.olx_id, Listing.brand, Listing.model, Listing.generation,
            Listing.fuel_type, Listing.year, Listing.is_active,
            Listing.deactivation_reason, Listing.deactivated_at,
            Listing.duplicate_of,
        )
        .join(Listing, PriceSnapshot.listing_id == Listing.id)
    )
    if since_days is not None and since_days > 0:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=since_days)
        query = query.filter(PriceSnapshot.scraped_at >= cutoff)
    rows = query.all()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{
        "price_eur": r.price_eur,
        "scraped_at": r.scraped_at,
        "olx_id": r.olx_id,
        "brand": r.brand,
        "model": r.model,
        "generation": r.generation,
        "fuel_type": r.fuel_type,
        "year": r.year,
        "is_active": r.is_active,
        "deactivation_reason": r.deactivation_reason,
        "deactivated_at": r.deactivated_at,
        "duplicate_of": r.duplicate_of,
    } for r in rows])


def get_price_history_df(session: Session) -> pd.DataFrame:
    """Market stats history as DataFrame."""
    q = session.query(MarketStats).order_by(MarketStats.date).all()
    if not q:
        return pd.DataFrame()
    return pd.DataFrame([{
        "brand": s.brand, "model": s.model, "date": s.date,
        "median_price_eur": s.median_price_eur, "avg_price_eur": s.avg_price_eur,
        "min_price_eur": s.min_price_eur, "max_price_eur": s.max_price_eur,
        "listing_count": s.listing_count,
    } for s in q])


def get_unmatched_df(session: Session) -> pd.DataFrame:
    """Unmatched listings as DataFrame."""
    q = session.query(UnmatchedListing).filter(UnmatchedListing.is_active == True).all()
    if not q:
        return pd.DataFrame()
    return pd.DataFrame([{
        "olx_id": u.olx_id, "url": u.url, "title": u.title,
        "brand": u.brand, "model": u.model, "year": u.year,
        "price_eur": u.price_eur, "mileage_km": u.mileage_km,
        "fuel_type": u.fuel_type, "city": u.city, "district": u.district,
        "reason": u.reason, "source": u.source or "olx",
        "first_seen_at": u.first_seen_at,
    } for u in q])


# ---------------------------------------------------------------------------
# Portfolio CRUD
# ---------------------------------------------------------------------------

def add_portfolio_deal(session: Session, data: dict) -> PortfolioDeal:
    deal = PortfolioDeal(**data)
    session.add(deal)
    session.commit()
    return deal


def update_portfolio_deal(session: Session, deal_id: int, data: dict):
    deal = session.query(PortfolioDeal).get(deal_id)
    if deal:
        for k, v in data.items():
            setattr(deal, k, v)
        session.commit()


def delete_portfolio_deal(session: Session, deal_id: int):
    deal = session.query(PortfolioDeal).get(deal_id)
    if deal:
        session.delete(deal)
        session.commit()


# ---------------------------------------------------------------------------
# Re-listing events
# ---------------------------------------------------------------------------


def record_relist_events(session: Session, events_df: pd.DataFrame) -> int:
    """Upsert detected re-listing events. Returns number of new rows.

    Existing rows (matched by the (original_olx_id, relist_olx_id)
    unique constraint) get their score / gap / price fields refreshed
    in place — re-runs of the detection job with newer data or
    different threshold tunables can update an existing row without
    duplicating it. The detected_at timestamp is preserved on update.

    ``photo_score`` and ``photo_matches`` are the exception to refreshing in
    place: a run that could not check the photographs leaves whatever is stored
    alone, because NULL there means "not checked" and must never be written
    over a real score by a pass that simply had no fingerprints to look at.
    """
    if events_df is None or events_df.empty:
        return 0
    # Detection can surface the same (original, relist) pair more than once;
    # keep the last so the no-autoflush loop below can't insert a duplicate
    # that trips the unique constraint at commit.
    events_df = events_df.drop_duplicates(
        subset=["original_olx_id", "relist_olx_id"], keep="last")

    inserted = 0
    # Disable autoflush for the loop: each per-row existence ``.first()``
    # would otherwise flush pending INSERTs on every iteration. Deferring
    # them all to the single commit is one round-trip instead of thousands.
    session.autoflush = False
    for _, row in events_df.iterrows():
        existing = session.query(RelistEvent).filter_by(
            original_olx_id=row["original_olx_id"],
            relist_olx_id=row["relist_olx_id"],
        ).first()
        if existing:
            existing.match_score = float(row["match_score"])
            existing.gap_days = float(row["gap_days"])
            existing.original_price_eur = (
                float(row["original_price_eur"])
                if pd.notna(row.get("original_price_eur")) else None
            )
            existing.relist_price_eur = (
                float(row["relist_price_eur"])
                if pd.notna(row.get("relist_price_eur")) else None
            )
            existing.price_delta_eur = (
                float(row["price_delta_eur"])
                if pd.notna(row.get("price_delta_eur")) else None
            )
            existing.price_delta_pct = (
                float(row["price_delta_pct"])
                if pd.notna(row.get("price_delta_pct")) else None
            )
            existing.mileage_delta_km = (
                int(row["mileage_delta_km"])
                if pd.notna(row.get("mileage_delta_km")) else None
            )
            if pd.notna(row.get("photo_score")):
                existing.photo_score = float(row["photo_score"])
            if pd.notna(row.get("photo_matches")):
                existing.photo_matches = int(row["photo_matches"])
            continue

        ev = RelistEvent(
            original_olx_id=row["original_olx_id"],
            relist_olx_id=row["relist_olx_id"],
            gap_days=float(row["gap_days"]),
            match_score=float(row["match_score"]),
            original_price_eur=(
                float(row["original_price_eur"])
                if pd.notna(row.get("original_price_eur")) else None
            ),
            relist_price_eur=(
                float(row["relist_price_eur"])
                if pd.notna(row.get("relist_price_eur")) else None
            ),
            price_delta_eur=(
                float(row["price_delta_eur"])
                if pd.notna(row.get("price_delta_eur")) else None
            ),
            price_delta_pct=(
                float(row["price_delta_pct"])
                if pd.notna(row.get("price_delta_pct")) else None
            ),
            mileage_delta_km=(
                int(row["mileage_delta_km"])
                if pd.notna(row.get("mileage_delta_km")) else None
            ),
            photo_score=(
                float(row["photo_score"])
                if pd.notna(row.get("photo_score")) else None
            ),
            photo_matches=(
                int(row["photo_matches"])
                if pd.notna(row.get("photo_matches")) else None
            ),
        )
        session.add(ev)
        inserted += 1
    try:
        session.commit()
    finally:
        session.autoflush = True
    return inserted


def get_relist_events_df(session: Session) -> pd.DataFrame:
    """Re-listings of the same car, unconfirmed candidates left out.

    The table keeps every candidate the matcher proposed; the bar in
    ``relist.is_same_car`` is applied here, once, for every reader. Rows
    checked before ``photo_matches`` existed still carry a ``photo_score`` of
    zero, which already says the photographs disagree.
    """
    from src.analytics.relist import is_same_car

    rows = []
    for r in session.query(RelistEvent).order_by(RelistEvent.detected_at.desc()):
        matches = r.photo_matches
        if matches is None and r.photo_score == 0:
            matches = 0
        if is_same_car(matches, r.match_score, r.mileage_delta_km,
                       r.original_price_eur, r.relist_price_eur):
            rows.append(r)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{
        "original_olx_id": r.original_olx_id,
        "relist_olx_id": r.relist_olx_id,
        "gap_days": r.gap_days,
        "match_score": r.match_score,
        "original_price_eur": r.original_price_eur,
        "relist_price_eur": r.relist_price_eur,
        "price_delta_eur": r.price_delta_eur,
        "price_delta_pct": r.price_delta_pct,
        "mileage_delta_km": r.mileage_delta_km,
        "photo_matches": r.photo_matches,
        "detected_at": r.detected_at,
    } for r in rows])


def get_portfolio_df(session: Session) -> pd.DataFrame:
    q = session.query(PortfolioDeal).order_by(PortfolioDeal.buy_date.desc()).all()
    if not q:
        return pd.DataFrame()
    rows = []
    for d in q:
        total_cost = (d.buy_price_eur or 0) + (d.repair_cost_eur or 0) + (d.registration_cost_eur or 0)
        gross_profit = (d.sell_price_eur - total_cost) if d.sell_price_eur else None
        roi = (gross_profit / total_cost * 100) if gross_profit is not None and total_cost > 0 else None
        days_inv = (d.sell_date - d.buy_date).days if d.sell_date and d.buy_date else None
        rows.append({
            "id": d.id,
            "brand": d.brand, "model": d.model, "year": d.year,
            "mileage_km": d.mileage_km, "fuel_type": d.fuel_type,
            "transmission": d.transmission, "color": d.color, "district": d.district,
            "buy_date": d.buy_date, "buy_price_eur": d.buy_price_eur,
            "repair_cost_eur": d.repair_cost_eur or 0,
            "registration_cost_eur": d.registration_cost_eur or 0,
            "total_cost_eur": total_cost,
            "sell_date": d.sell_date, "sell_price_eur": d.sell_price_eur,
            "gross_profit_eur": gross_profit,
            "roi_pct": round(roi, 1) if roi is not None else None,
            "days_in_inventory": days_inv,
            "notes": d.notes, "olx_listing_id": d.olx_listing_id,
        })
    return pd.DataFrame(rows)


_MARKET_FIELDS = (
    "url", "brand", "model", "vat_label", "vat_reclaimable",
    "year", "registration_month", "mileage_km", "engine_cc", "horsepower",
    "power_kw", "fuel_type", "transmission", "co2_g_km", "seller_type",
    "country_code", "city", "zip_code", "photo_count", "price_label",
    "image_url", "body_type", "title", "description", "color", "doors",
    "seats", "drive_type", "origin", "condition", "segment", "is_damaged",
    "description_length", "seller_displayed_as",
)

_MARKET_RENAMES = {"region": "district", "motor_type": "sub_model"}

_MARKET_EXTRAS = ("model_group", "variant", "version", "offer_type", "photo_urls")


def _extras_dict(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return dict(value) if isinstance(value, dict) else {}


def _market_values(data: dict) -> dict:
    """A reader's payload as Listing column values, extras packed into JSON.

    Three shapes of field arrive here. Ones the Portuguese corpus already has a
    column for pass straight through. Two mean the same thing under a different
    word on a foreign card — a region is a district, a version is a sub-model —
    and are renamed rather than given a second column that splits the same
    quantity in two. The rest belong to one site and go to ``extras``, so a
    classified with its own vocabulary costs no column that is NULL everywhere
    else.
    """
    values = {k: data.get(k) for k in _MARKET_FIELDS if k in data}
    for foreign, native in _MARKET_RENAMES.items():
        if data.get(foreign) is not None and values.get(native) is None:
            values[native] = data[foreign]
    extras = _extras_dict(data.get("extras"))
    for key in _MARKET_EXTRAS:
        if data.get(key) is not None:
            extras[key] = data[key]
    values["extras"] = (json.dumps(extras, ensure_ascii=False, sort_keys=True)
                        if extras else None)
    if not values.get("title"):
        parts = (values.get("brand"), values.get("model"), data.get("version"))
        title = " ".join(str(p) for p in parts if p)
        if title:
            values["title"] = title
    if values.get("body_type") and not values.get("segment"):
        values["segment"] = values["body_type"]
    return values


def upsert_import_listings(session: Session, listings) -> tuple[int, int]:
    """Insert or refresh listings from a card-and-advert reader. Returns (inserted, updated).

    Price does not live on the row. It goes to ``price_snapshots`` the same way
    a Portuguese price does, which is what gives a foreign listing the one
    thing it never had while it sat in its own table: a history. A car that has
    been asking the same money for three months and one that dropped twice last
    week are different cars to a buyer, and until now that was knowable only
    for Portugal.

    Brands are canonicalised on the way in, as they are for the Portuguese
    corpus: AutoScout24 writes "Citroen" where OLX writes "Citroën", and the two
    have to be the same make or the import pages join against nothing.

    One SELECT for the whole batch, not one per listing. The crawler writes
    twenty rows per request and runs against a database it may reach over a
    tunnel, where forty round trips cost far more than the polite delay between
    requests — on the first ad-hoc run that turned a 30-minute pass into a
    four-hour one while AutoScout24 was answering in half a second.

    One car can appear twice in a single batch: AutoScout24 repeats a promoted
    listing further down the same result page. Both copies miss the database
    lookup, so adding a row per copy sends two INSERTs for one key and the whole
    batch dies on the unique constraint. Rows created here therefore join the
    same map the lookup filled, and the second copy updates the first.

    Every row is stamped with a market, taken from the payload or resolved from
    the source, and a source that resolves to no market is dropped rather than
    written. The dangerous direction here is the silent one: a row with no
    country reads as Portuguese, and one German price inside the Portuguese
    median is a wrong number that nothing raises.

    Keyed on (source, external_id). A listing seen again only moves
    ``last_seen_at`` and whatever the seller changed, so the table records how
    long a German ad has been up as a side effect — the same lifecycle signal
    the Portuguese corpus carries. Being seen also means being for sale: every
    upsert re-activates the row and clears ``deactivated_at``, so a car that
    vanished from one pass and reappeared on the next is live again without a
    separate path for it.
    """
    from src.parser.brand_normalize import normalize_brand

    from src.countries import code_for_source

    inserted = updated = 0
    now = _utcnow()
    incoming: list[tuple[str, str, dict]] = []
    for item in listings:
        data = item if isinstance(item, dict) else asdict(item)
        if data.get("brand"):
            data["brand"] = normalize_brand(data["brand"])
        source = str(data.get("source") or "")
        external_id = str(data.get("external_id") or "")
        if not source or not external_id:
            continue
        code = str(data.get("country_code") or "").upper() or code_for_source(source)
        if not code:
            continue
        data["country_code"] = code
        incoming.append((source, external_id, data))
    if not incoming:
        return 0, 0

    existing: dict[tuple[str, str], Listing] = {}
    for source in {src for src, _, _ in incoming}:
        ids = [ext for src, ext, _ in incoming if src == source]
        for chunk in _chunked(ids):
            for row in (session.query(Listing)
                        .filter(Listing.source == source,
                                Listing.external_id.in_(chunk)).all()):
                existing[(row.source, row.external_id)] = row

    for source, external_id, data in incoming:
        values = _market_values(data)
        row = existing.get((source, external_id))
        if row is None:
            row = Listing(olx_id=f"{source}:{external_id}",
                          source=source, external_id=external_id,
                          first_seen_at=now, last_seen_at=now,
                          last_scraped_at=now,
                          is_active=True, deactivated_at=None, **values)
            session.add(row)
            existing[(source, external_id)] = row
            inserted += 1
        else:
            for key, value in values.items():
                if key == "extras" and value is not None:
                    value = json.dumps({**_extras_dict(row.extras), **_extras_dict(value)},
                                       ensure_ascii=False, sort_keys=True)
                if value is not None:
                    setattr(row, key, value)
            row.last_seen_at = now
            row.last_scraped_at = now
            row.is_active = True
            row.deactivated_at = None
            updated += 1

    session.flush()
    for source, external_id, data in incoming:
        price = data.get("price_eur")
        row = existing.get((source, external_id))
        if row is None or row.id is None or price in (None, ""):
            continue
        try:
            add_price_snapshot(session, row.id, float(price))
        except (TypeError, ValueError):
            continue
    session.commit()
    return inserted, updated


def listings_with_body(session: Session, source: str, external_ids) -> set[str]:
    """Which of these cars of *source* already carry a body type.

    An advert is read once. The body, the colour, the doors and the seller's
    own text do not change while the car is for sale, so a car that has them is
    a car no further request should be spent on — and on a market whose adverts
    are closed, the body is also what says a car has already been through the
    body filter. Without this the deepening cost is paid again every time a
    cell comes round, which on a mature corpus is half the rows in a pass.

    One SELECT for the whole batch, like the upsert above, because the crawler
    asks this twenty rows at a time against a database it may reach over a
    tunnel.
    """
    ids = [str(e) for e in external_ids if str(e or "")]
    if not ids:
        return set()
    out: set[str] = set()
    for chunk in _chunked(ids):
        rows = (session.query(Listing.external_id)
                .filter(Listing.source == source,
                        Listing.external_id.in_(chunk),
                        Listing.body_type.isnot(None))
                .all())
        out.update(str(row[0]) for row in rows)
    return out


def known_import_ids(session: Session, source: str, external_ids) -> set[str]:
    """Which of these cars of *source* are stored already, for sale or not."""
    out: set[str] = set()
    for chunk in _chunked({str(e) for e in external_ids if str(e or "")}):
        out.update(row[0] for row in session.query(Listing.external_id)
                   .filter(Listing.source == source, Listing.external_id.in_(chunk)))
    return out


def deactivate_import_missing(session: Session, source: str,
                              cells: list[tuple[str, str, int]], seen_ids: set[str],
                              now: datetime | None = None) -> int:
    """Retire the rows of fully enumerated model-years that the pass did not see.

    Only the named ``(brand, model, year)`` cells of the named source are
    touched: the crawler calls this right after reading every page a cell has,
    which is the one moment "not on the page" means "not for sale" rather than
    "on a page we did not ask for". Rows whose ``external_id`` is in *seen_ids*
    stay. Returns the number of rows deactivated.
    """
    from sqlalchemy import and_, or_

    if not cells:
        return 0
    stamp = now or _utcnow()
    seen = {str(s) for s in seen_ids}
    count = 0
    for chunk in _chunked(list(cells), size=max(1, _MAX_BIND_PARAMS // 3)):
        clauses = [and_(Listing.brand == brand, Listing.model == model,
                        Listing.year == year)
                   for brand, model, year in chunk]
        rows = (session.query(Listing)
                .filter(Listing.source == source,
                        Listing.is_active.isnot(False),
                        or_(*clauses))
                .all())
        for row in rows:
            if row.external_id in seen:
                continue
            _retire_import(row, stamp)
            count += 1
    session.commit()
    return count


def _retire_import(row: Listing, at: datetime) -> None:
    """Take one row off sale and leave ``last_seen_at`` on the day it was last seen.

    The column carries an ``onupdate``, so without the flag the retirement
    itself would read as a sighting.
    """
    from sqlalchemy.orm.attributes import flag_modified

    row.is_active = False
    row.deactivated_at = at
    row.deactivation_reason = "expired"
    flag_modified(row, "last_seen_at")


def retire_import_listings(session: Session, source: str, external_ids,
                           now: datetime | None = None) -> int:
    """Retire the named rows of one source that a complete search no longer lists."""
    stamp = now or _utcnow()
    count = 0
    for chunk in _chunked({str(e) for e in external_ids}):
        rows = (session.query(Listing)
                .filter(Listing.source == source,
                        Listing.external_id.in_(chunk),
                        Listing.is_active.isnot(False))
                .all())
        for row in rows:
            _retire_import(row, stamp)
            count += 1
    session.commit()
    return count


def expire_import_listings(session: Session, source: str, max_age_days: int = 21,
                           now: datetime | None = None) -> int:
    """Retire every active row of *source* not seen for ``max_age_days``.

    The safety net under ``deactivate_import_missing``: a model-year the crawl
    stopped visiting (dropped below the inventory floor, ran out of budget for
    weeks) would otherwise keep its rows for sale forever. Returns the number of
    rows deactivated.
    """
    stamp = now or _utcnow()
    cutoff = stamp - timedelta(days=max_age_days)
    count = (session.query(Listing)
             .filter(Listing.source == source,
                     Listing.is_active.isnot(False),
                     Listing.last_seen_at < cutoff)
             .update({Listing.is_active: False,
                      Listing.deactivated_at: stamp,
                      Listing.deactivation_reason: "expired",
                      Listing.last_seen_at: Listing.last_seen_at},
                     synchronize_session="fetch"))
    session.commit()
    return int(count or 0)


def get_import_listings_df(session: Session,
                           source: str | None = "autoscout24") -> pd.DataFrame:
    """One source's listings as a DataFrame, in this project's vocabulary.

    The default is the weekly German benchmark crawl, which is what the import
    pages have always read; ``source=None`` returns every source at once. A
    whole country is read through ``get_country_listings_df`` instead, which
    gives the same shape every market comes in.

    The columns are the ones the import pages were written against, so several
    are unpacked back out of where a single table keeps them: the price from
    the latest snapshot, the trim words from ``extras``, and ``region`` from
    the district column it shares a meaning with. Keeping the frame's shape is
    deliberate — the storage changed, the question the import pages ask did
    not.

    ``read_at`` is the day the price was read. ``last_seen_at`` answers that
    only for rows stored before readings were stamped, because any update of a
    row moves it.
    """
    q = session.query(Listing)
    if source is not None:
        q = q.filter(Listing.source == source)
    rows = q.all()
    if not rows:
        return pd.DataFrame()

    latest_sub = (
        session.query(PriceSnapshot.listing_id,
                      func.max(PriceSnapshot.scraped_at).label("max_at"))
        .filter(PriceSnapshot.listing_id.in_(q.with_entities(Listing.id).scalar_subquery()))
        .group_by(PriceSnapshot.listing_id)
        .subquery()
    )
    prices = {lid: price for lid, price in (
        session.query(PriceSnapshot.listing_id, PriceSnapshot.price_eur)
        .join(latest_sub,
              (PriceSnapshot.listing_id == latest_sub.c.listing_id)
              & (PriceSnapshot.scraped_at == latest_sub.c.max_at))
        .all())}

    def unpack(row):
        try:
            return json.loads(row.extras) if row.extras else {}
        except ValueError:
            return {}

    out = []
    for r in rows:
        extra = unpack(r)
        out.append({
            "source": r.source, "external_id": r.external_id, "url": r.url,
            "brand": r.brand, "model": r.model,
            "model_group": extra.get("model_group"),
            "variant": extra.get("variant"),
            "motor_type": r.sub_model,
            "version": extra.get("version"),
            "price_eur": prices.get(r.id), "price_label": r.price_label,
            "vat_label": r.vat_label, "vat_reclaimable": r.vat_reclaimable,
            "year": r.year, "registration_month": r.registration_month,
            "mileage_km": r.mileage_km, "engine_cc": r.engine_cc,
            "horsepower": r.horsepower, "power_kw": r.power_kw,
            "fuel_type": r.fuel_type, "transmission": r.transmission,
            "co2_g_km": r.co2_g_km, "seller_type": r.seller_type,
            "offer_type": extra.get("offer_type"), "body_type": r.body_type,
            "country_code": r.country_code, "region": r.district, "city": r.city,
            "zip_code": r.zip_code, "is_damaged": extra.get("is_damaged"),
            "photo_count": r.photo_count, "image_url": r.image_url,
            "is_active": r.is_active, "deactivated_at": r.deactivated_at,
            "first_seen_at": r.first_seen_at, "last_seen_at": r.last_seen_at,
            "read_at": r.last_scraped_at or r.last_seen_at,
        })
    return pd.DataFrame(out)


def get_country_listings_df(session: Session, country_code: str) -> pd.DataFrame:
    """One country's corpus, in the same shape every other country comes in.

    A thin name over ``get_listings_df`` now that one table holds every market:
    the shaping this used to do by hand is what the frame builder already does,
    and two builders for one shape is how the two drift apart. Kept as its own
    function because the call sites read as a question about a country, and
    because it is the place to put anything a foreign corpus ever needs doing
    to it that the home market does not.

    What Germany needs is care with the weekly import benchmark, which reads a
    model-year once in a few weeks. Its car counts while it is on sale and the
    nightly crawl does not have the same advert. One that it lost sight of is
    left out, because the day it went is unknown and would pass for a selling
    time. A paused platform's cars are left out whether on sale or not.
    """
    from src.countries import PLATFORMS

    frame = get_listings_df(session, country_code=str(country_code).upper())
    frame = frame[~frame["source"].isin([p.source for p in PLATFORMS.values() if p.paused])]
    weekly = frame["source"].isin([p.source for p in PLATFORMS.values() if p.legacy])
    on_sale = frame["is_active"] == True  # noqa: E712
    nightly = frame.loc[on_sale & ~weekly, "external_id"]
    return frame[~weekly | (on_sale & ~frame["external_id"].isin(nightly))].reset_index(drop=True)
