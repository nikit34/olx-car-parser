"""CLI for OLX.pt Car Parser."""

import fcntl
import json
import logging
import signal
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

_LOCK_PATH = Path(__file__).resolve().parent.parent / "data" / "scrape.lock"

from src.parser.scraper import OlxScraper, StandVirtualScraper, ScraperConfig, SV_BASE_URL
from src.storage.jsonsql import json_field
from src.storage.database import get_session, init_db
from src.models.generations import get_generation, infer_model_from_title
from src.storage.repository import (
    add_price_snapshot, compute_market_stats, deduplicate_cross_platform,
    deduplicate_same_platform, revalidate_recent_sold,
    get_duplicate_ids, get_listings_df, heal_mass_sweeps, mark_inactive,
    save_listing_photos, upsert_listing, upsert_unmatched,
)

app = typer.Typer(help="OLX.pt Car Parser — scrape, store, analyze")
console = Console()
log = logging.getLogger("cli")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def _load_scraper_config() -> dict:
    """Load scraper defaults from settings.yaml."""
    from pathlib import Path
    import yaml
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return (yaml.safe_load(f) or {}).get("scraper", {})
    return {}


def _db_worker(db_queue: Queue, result: dict):
    """Thread: reads raw listings off db_queue and saves them.

    Raw only. Description NLP is a separate value-gated step over the ranked
    top deals (``enrich-cloud``) and writes its columns directly, so nothing
    here needs an LLM result. Note that upsert_listing skips None values, so a
    re-scrape of an enriched listing never blanks its llm_extras.
    """
    session = get_session()
    saved = 0
    unmatched = 0
    active_ids: set[str] = set()
    processed = 0

    while True:
        raw = db_queue.get()
        if raw is None:
            break

        if not raw.brand and not raw.title:
            processed += 1
            continue

        # StandVirtual detail pages frequently leave model="" (the
        # data-testid="model" container isn't always populated). The title
        # ("Peugeot 308 SW 1.6 HDi …") still carries the model — recover it
        # via the brand→known-models lexicon before generation lookup.
        if not raw.model and raw.brand and raw.title:
            inferred = infer_model_from_title(raw.brand, raw.title, raw.year)
            if inferred:
                raw.model = inferred

        data = {
            "olx_id": raw.olx_id, "url": raw.url, "title": raw.title,
            "brand": raw.brand, "model": raw.model or "", "year": raw.year,
            "mileage_km": raw.mileage_km, "engine_cc": raw.engine_cc,
            "fuel_type": raw.fuel_type, "horsepower": raw.horsepower,
            "transmission": raw.transmission, "segment": raw.segment,
            "doors": raw.doors, "seats": raw.seats, "color": raw.color,
            "condition": raw.condition, "drive_type": raw.drive_type,
            "origin": getattr(raw, "origin", None),
            "co2_g_km": getattr(raw, "co2_g_km", None),
            "photo_count": raw.photo_count,
            "description_length": len(raw.description) if raw.description else None,
            "registration_month": raw.registration_month,
            "city": raw.city, "district": raw.district,
            "seller_type": raw.seller_type, "description": raw.description,
            "source": getattr(raw, "source", "olx"),
            "posted_at": getattr(raw, "_posted_at", None),
            "valid_until": getattr(raw, "valid_until", None),
            # Seller-profile pointer (resolved to seller_uuid asynchronously
            # by scripts/backfill_sellers.py). seller_uuid is intentionally
            # omitted here — it requires the profile-page fetch.
            "seller_profile_url": getattr(raw, "seller_profile_url", None),
            "seller_displayed_as": getattr(raw, "seller_displayed_as", None),
        }

        generation = get_generation(raw.brand, raw.model or "", raw.year)
        if generation is None and raw.brand and raw.title:
            inferred = infer_model_from_title(raw.brand, raw.title, raw.year)
            if inferred and inferred != raw.model:
                retry = get_generation(raw.brand, inferred, raw.year)
                if retry:
                    raw.model = inferred
                    data["model"] = inferred
                    generation = retry
        if generation:
            data["generation"] = generation
            listing = upsert_listing(session, data)
            save_listing_photos(session, raw.olx_id,
                                getattr(raw, "photo_refs", None))
            if raw.price_eur is not None:
                add_price_snapshot(session, listing.id, raw.price_eur, raw.negotiable)
            active_ids.add(raw.olx_id)
            saved += 1
        else:
            reason = "no_year" if not raw.year else "no_generation_match"
            data["price_eur"] = raw.price_eur
            upsert_unmatched(session, data, reason)
            unmatched += 1

        processed += 1
        if processed % 100 == 0:
            session.commit()
            log.info("DB save progress: %d saved, %d unmatched", saved, unmatched)

    # Dedup + market stats used to run incrementally inside this loop every
    # 500 saves, but the final passes after the whole pipeline drains already
    # recompute everything — the incremental runs were duplicated work that
    # added seconds per batch.  Keep only the final passes (see main scrape()).
    session.commit()
    session.close()
    log.info("DB worker done: %d saved, %d unmatched", saved, unmatched)
    result["saved"] = saved
    result["unmatched"] = unmatched
    result["active_ids"] = active_ids


@app.command()
def scrape(
    pages: int = typer.Option(None, help="Max pages to scrape (default from config)"),
    delay_min: float = typer.Option(None, help="Min delay between requests (sec)"),
    delay_max: float = typer.Option(None, help="Max delay between requests (sec)"),
    private_only: bool = typer.Option(None, help="Only private sellers (Particular)"),
    concurrency: int = typer.Option(None, help="Parallel detail page workers (default 8)"),
    deep: bool = typer.Option(False, "--deep", help="Disable early-stop: walk all pages so stale tail listings get last_seen_at + price refreshed. Already-known olx_ids skip detail-fetch (just SERP-card refresh) so the cost stays flat."),
):
    """Scrape OLX.pt + StandVirtual car listings and save them to the database.

    Streaming pipeline: Scraper -> DB. Nothing here calls a language model.
    Description NLP is a separate, value-gated step (``enrich-cloud``): the
    GBM prices every listing from structured fields first, and only the
    top-ranked undervalued deals are worth a cloud call. Enriching inline
    would mean one call per scraped listing — tens of thousands a day against
    a free tier that allows a few hundred.

    Listings are written as they arrive, without waiting for the full scrape
    to complete.
    """
    _LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(_LOCK_PATH, "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.error("Another scrape is already running. Exiting.")
        raise typer.Exit(1)

    init_db()
    session = get_session()

    # Self-heal historical mark_inactive sweeps before doing anything else.
    # Cheap when there's nothing to heal (one indexed GROUP BY) and the
    # only way to recover from the source-blind bug that wiped 4500 OLX
    # rows in a single cycle.
    healed = heal_mass_sweeps(session)
    if healed:
        log.warning("Auto-healed %d falsely-deactivated rows before scrape.", healed)

    cfg = _load_scraper_config()
    config = ScraperConfig(
        max_pages=pages if pages is not None else cfg.get("max_pages", 25),
        delay_min=delay_min if delay_min is not None else cfg.get("request_delay_min", 2.0),
        delay_max=delay_max if delay_max is not None else cfg.get("request_delay_max", 5.0),
        private_only=private_only if private_only is not None else cfg.get("private_only", True),
        concurrency=concurrency if concurrency is not None else cfg.get("concurrency", 5),
    )

    log.info("Starting scrape of OLX.pt: up to %d pages...", config.max_pages)

    duplicate_ids = get_duplicate_ids(session)
    # Already-known olx_ids drive scrape early-stop: when a search page is
    # ≥95% revisits across 3 pages in a row, OLX has nothing new this cycle
    # and we exit the pagination loop. Cuts a 999-page worst-case to ~30
    # pages on a steady-state DB.
    from src.models.listing import Listing as _Listing
    known_ids: set[str] = {
        olx_id for (olx_id,) in session.query(_Listing.olx_id).all()
    }
    session.close()
    log.info("%d duplicates, %d known olx_ids in DB", len(duplicate_ids), len(known_ids))

    # Deep sweep: walk every page (no early-stop), but skip detail-fetch for
    # already-known olx_ids. SERP card alone refreshes last_seen_at and adds
    # a price snapshot, so listings that sank below page ~30 — invisible to
    # the shallow 4h cycle — still get their prices kept current. Detail
    # fetch still fires for genuinely new listings.
    if deep:
        log.info(
            "DEEP SWEEP: early-stop disabled, %d known olx_ids will skip detail-fetch",
            len(known_ids),
        )
        scrape_skip_ids = duplicate_ids | known_ids
        scrape_early_stop_ratio = 2.0  # impossible threshold ⇒ never trips
    else:
        # Skip detail-fetch for already-known ids even on the shallow cycle.
        # After the JSON-API cutover (2026-06-09) OLX needs no detail-fetch at
        # all, and neither API returns results in a stable newest-first order,
        # so early-stop can no longer be relied on to bound the walk. Without
        # skipping known ids here, StandVirtual re-detail-fetched the whole
        # corpus every run and timed the 90-min scrape out. New listings still
        # get full detail-fetch + enrichment; known ones just refresh their
        # SERP-card price snapshot + last_seen_at.
        scrape_skip_ids = duplicate_ids | known_ids
        scrape_early_stop_ratio = 0.95

    # --- Streaming pipeline: Scraper -> DB ---

    db_queue: Queue = Queue()
    raw_by_id: dict = {}

    # DB worker thread: saves listings as they arrive
    db_result: dict = {}
    db_thread = threading.Thread(target=_db_worker, args=(db_queue, db_result), daemon=True)
    db_thread.start()

    # Scraper callback: hands each listing straight to the DB writer.
    skipped_no_photos = 0

    def _on_batch(batch):
        nonlocal skipped_no_photos
        for listing in batch:
            # Drop listings the detail page confirmed have zero photos —
            # they're typically reposts of expired ads or low-effort scams,
            # and they pollute the dashboard with cards that have nothing
            # to show. We only skip on a definite 0; None means the gallery
            # selector didn't fire (detail-fetch failed / page restructure)
            # so we can't tell.
            if listing.photo_count == 0:
                skipped_no_photos += 1
                continue
            raw_by_id[listing.olx_id] = listing
            db_queue.put(listing)
        log.info("Page done: %d listings -> DB, %d dropped (no photos)",
                 len(batch), skipped_no_photos)

    with OlxScraper(config) as scraper:
        # Full coverage: price-band bisection over the whole cars category
        # (parallel), escaping OLX's ~1000-per-query cap. OLX listings carry
        # complete data in the list payload, so no detail-fetch/enrichment.
        raw_listings = scraper.scrape_full(
            on_batch_ready=_on_batch,
            known_ids=known_ids,
        )

    # --- Scrape StandVirtual (same pipeline) ---
    sv_config = ScraperConfig(
        base_url=SV_BASE_URL,
        max_pages=config.max_pages,
        delay_min=config.delay_min,
        delay_max=config.delay_max,
        private_only=True,
        concurrency=config.concurrency,
    )
    log.info("Starting full-coverage scrape of StandVirtual (GraphQL)...")
    with StandVirtualScraper(sv_config) as sv_scraper:
        # Full coverage via the listingScreen GraphQL API (parallel pages).
        # New listings get a detail-page fetch for colour/drive_type; known
        # ones (in scrape_skip_ids) keep card-level fields.
        sv_listings = sv_scraper.scrape_full(
            on_batch_ready=_on_batch,
            known_ids=known_ids,
            skip_enrichment_ids=scrape_skip_ids,
        )
    raw_listings.extend(sv_listings)

    # Collect scraped IDs now; mark_inactive runs after the DB worker
    # finishes so it sees the full set of what this run actually saw.
    # Group by source so an OLX outage can't sweep SV rows (and vice-versa) —
    # mark_inactive is source-scoped.
    scraped_by_source: dict[str, set[str]] = {}
    for olx_id, raw in raw_by_id.items():
        src = getattr(raw, "source", None) or "olx"
        scraped_by_source.setdefault(src, set()).add(olx_id)

    def _mark_inactive_safely(session) -> None:
        """Per-source mark_inactive with anomaly gate + revalidate.

        Two phases per source:
          1. ``revalidate_recent_sold`` — probe URLs of listings marked
             sold in the last 14 days; restore the ones that turn out
             to still be live (false-positive heal, see heal_false_sold
             one-shot for the historical equivalent).
          2. ``mark_inactive`` — the usual "not in scrape results" sweep.
             Skipped for any source whose scrape returned <10% of its
             currently-active rows — almost always a partial scrape,
             not real churn (real per-cycle churn is ≤1–2%).
        """
        from src.models.listing import Listing as _Listing
        from sqlalchemy import or_ as _or_
        for src, ids in scraped_by_source.items():
            if not ids:
                log.warning("No %s listings scraped — skipping mark_inactive(%s)", src, src)
                continue
            try:
                stats = revalidate_recent_sold(session, src)
                if stats["restored"]:
                    session.commit()
                    log.info(
                        "Revalidate(%s): restored %d false-positive sold rows",
                        src, stats["restored"],
                    )
            except Exception as e:
                log.warning("revalidate_recent_sold(%s) failed: %s", src, e)
                session.rollback()

            if src == "olx":
                src_filter = _or_(_Listing.source == "olx", _Listing.source.is_(None))
            else:
                src_filter = _Listing.source == src
            active_count = session.query(_Listing).filter(
                _Listing.is_active == True, src_filter,
            ).count()
            if active_count > 100 and len(ids) < active_count * 0.10:
                log.warning(
                    "Refusing mark_inactive(%s): scraped %d, active %d "
                    "(%.1f%%, gate 10%%). Likely partial scrape — skip.",
                    src, len(ids), active_count,
                    len(ids) / max(active_count, 1) * 100,
                )
                continue
            mark_inactive(session, src, ids)

    # --- SIGTERM handler: graceful shutdown on timeout ---
    def _sigterm_handler(signum, frame):
        log.warning("SIGTERM received — initiating graceful shutdown...")
        db_queue.put(None)
        db_thread.join(timeout=30)
        if any(scraped_by_source.values()):
            try:
                s = get_session()
                _mark_inactive_safely(s)
                s.commit()
                s.close()
            except Exception as e:
                log.warning("mark_inactive failed on SIGTERM: %s", e)
        log.info("Graceful shutdown complete: %d saved, %d unmatched",
                 db_result.get("saved", 0), db_result.get("unmatched", 0))
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # --- Shutdown: drain pipeline in order ---
    log.info("Scraping done (%d OLX + %d SV = %d total). Waiting for pipeline to drain...",
             len(raw_listings) - len(sv_listings), len(sv_listings), len(raw_listings))

    # Stop the DB worker and let it flush.
    db_queue.put(None)
    db_thread.join()

    if not raw_listings:
        log.error("No listings scraped.")
        raise typer.Exit(1)

    # Mark inactive, dedup & market stats (single session, no contention)
    final_session = get_session()
    total_scraped = sum(len(v) for v in scraped_by_source.values())
    if total_scraped:
        log.info(
            "Marking inactive listings per source: %s",
            {s: len(v) for s, v in scraped_by_source.items()},
        )
        _mark_inactive_safely(final_session)
        final_session.commit()
    log.info("Final deduplication...")
    dedup_count = deduplicate_cross_platform(final_session)
    if dedup_count:
        log.info("Marked %d cross-platform duplicates", dedup_count)
    same_dedup = deduplicate_same_platform(final_session)
    if same_dedup:
        log.info("Marked %d same-platform duplicates", same_dedup)
    # Market stats roll up per day, so there's no point recomputing them on
    # every 8-hour scrape — only do the full pass if today hasn't been stamped
    # yet. The three-per-day full pass was the single slowest step for a
    # large DB.
    from datetime import date as _date
    from src.models.listing import MarketStats
    latest_stats_date = (
        final_session.query(MarketStats.date)
        .order_by(MarketStats.date.desc())
        .limit(1)
        .scalar()
    )
    if latest_stats_date == _date.today():
        log.info("Market stats already computed today — skipping full pass.")
    else:
        log.info("Final market stats...")
        compute_market_stats(final_session)
    final_session.commit()
    final_session.close()

    log.info("Saved %d listings, %d unmatched",
             db_result.get("saved", 0), db_result.get("unmatched", 0))
    log.info("Done!")


@app.command("enrich-cloud")
def enrich_cloud(
    per_run_cap: int = typer.Option(
        None, help="Override how many LLM requests this run may spend across all "
                   "providers. Default from config/settings.yaml llm.per_run_request_cap."),
    dry_run: bool = typer.Option(
        False, help="Rank + select candidates and print them, but make NO API calls "
                    "and touch neither the DB nor the budget state file."),
):
    """Value-gated description NLP on the top deals, via the provider cascade.

    The order matters and is the whole point of the design. The GBM needs no
    LLM to value a car, so we price and rank EVERY fresh listing first, and
    only the top-K most-undervalued rows that clear the gate (not the cheap
    tail, not the spec-poor ones, not the ones already enriched) are sent to a
    model. Ranking is free; a cloud call is the scarce thing.

    Providers cascade in ``llm.providers`` order — Gemini, then OpenRouter —
    and each listing takes the first usable answer. Spend is metered per
    provider per UTC day, so a Gemini outage drains OpenRouter's much smaller
    free tier no faster than its own ceiling allows.

    Safe to run on every scheduled scrape: it exits 0 when no provider has a
    key, when every provider's budget is spent, or when nothing clears the
    gate.
    """
    from src.models.listing import Listing
    from src.parser.cloud_enrichment import (
        get_llm_config, available_providers, cloud_corrections,
        enrich_from_description as cloud_enrich, BudgetLedger, KEY_ENV,
    )
    from src.analytics.value_gate import rank_deal_olx_ids

    cfg = get_llm_config()
    if per_run_cap is not None:
        cfg["per_run_request_cap"] = per_run_cap

    # --dry-run only ranks + prints candidates: it makes no API calls, so it
    # needs neither a key nor budget headroom (useful for validating the gate
    # anywhere, e.g. on the scrape host without the secrets exported).
    providers = available_providers(cfg)
    if not dry_run and not providers:
        log.warning("No LLM provider has an API key (%s) — skipping enrichment.",
                    ", ".join(f"{p}→${KEY_ENV[p]}" for p in cfg["providers"]))
        return

    ledger = BudgetLedger(cfg["budget_state_file"])
    daily_left = {p: ledger.remaining(p, cfg) for p in cfg["providers"]}
    run_request_budget = min(int(cfg["per_run_request_cap"]), sum(daily_left.values()))
    if not dry_run and run_request_budget <= 0:
        log.info("Daily LLM budget spent on every provider (%s) — skipping.",
                 ", ".join(f"{p}: {ledger.used(p)}" for p in cfg["providers"]))
        return

    init_db()
    session = get_session()

    # Exclude listings already cloud-enriched (marker stored in llm_extras).
    already = {
        oid for (oid,) in session.query(Listing.olx_id).filter(
            json_field(Listing.llm_extras, "_or_enriched").isnot(None)
        ).all()
    }

    # Fetch a few more candidates than the request budget — some are skipped
    # (too-short descriptions cost 0 requests) so we can still fill the budget.
    # For a dry run the budget may be 0, so fall back to the per-run cap to show
    # a meaningful candidate list.
    candidate_limit = (run_request_budget or int(cfg["per_run_request_cap"])) + 5
    ranked_ids = rank_deal_olx_ids(
        session, gate=cfg["gate"], limit=candidate_limit, exclude_ids=already,
    )
    if not ranked_ids:
        log.info("Value gate: no candidate deals to enrich.")
        return

    if dry_run:
        log.info("DRY RUN — %d candidate deals (run budget %d req; daily left %s):",
                 len(ranked_ids), run_request_budget,
                 ", ".join(f"{p}={n}" for p, n in daily_left.items()))
        for oid in ranked_ids:
            log.info("  candidate olx_id=%s", oid)
        return

    rows = {
        l.olx_id: l for l in session.query(Listing).filter(Listing.olx_id.in_(ranked_ids)).all()
    }
    log.info("Cloud enrichment: up to %d requests this run; providers %s; daily left %s",
             run_request_budget, " → ".join(providers),
             ", ".join(f"{p}={n}" for p, n in daily_left.items()))

    requests_spent = 0
    enriched = 0
    failed = 0
    consecutive_failures = 0
    for oid in ranked_ids:
        if requests_spent >= run_request_budget:
            break
        listing = rows.get(oid)
        if listing is None:
            continue
        remaining = run_request_budget - requests_spent
        try:
            result, n_req = cloud_enrich(
                listing.description or "", listing.title or "", cfg,
                ledger=ledger, request_cap=remaining,
            )
        except Exception as e:  # noqa: BLE001 — one bad listing must not abort the run
            log.warning("Cloud enrichment raised for %s: %s", oid, e)
            result, n_req = None, 0
        requests_spent += n_req
        # The ledger persists inside every charge(), so a SIGKILL mid-run can
        # lose at most the request in flight — never a whole run's spend.
        if result:
            try:
                listing._llm_extras = result
                corrections = cloud_corrections(listing)
                if "damage_severity" in corrections:
                    result["damage_severity"] = corrections["damage_severity"]
                result["_or_enriched"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                listing.llm_extras = json.dumps(result, ensure_ascii=False)
                for field, value in corrections.items():
                    if hasattr(listing, field):
                        setattr(listing, field, value)
                session.commit()
            except Exception as e:  # noqa: BLE001 — DB lock contention etc. must not abort
                log.warning("Cloud enrichment DB write failed for %s: %s — rolling back", oid, e)
                session.rollback()
                continue
            enriched += 1
            consecutive_failures = 0
            log.info("Enriched %s (%d/%d req)", oid, requests_spent, run_request_budget)
        elif n_req > 0:
            # A real API attempt that failed: every provider in the cascade
            # refused or returned junk.
            failed += 1
            consecutive_failures += 1
            if consecutive_failures >= 3:
                log.warning("3 consecutive failures across the whole cascade "
                            "— stopping run to preserve the daily budget.")
                break
        # n_req == 0 → description too short (or no provider had budget); skip.
    log.info("Cloud enrichment done: %d enriched, %d failed, %d requests "
             "(today: %s).", enriched, failed, requests_spent,
             ", ".join(f"{p}={ledger.used(p)}" for p in cfg["providers"]))


@app.command("verify-deals")
def verify_deals(
    top_k: int = typer.Option(
        None, help="How many surfaced deals to check. Default: whatever the "
                   "vision daily budget still allows."),
    dry_run: bool = typer.Option(
        False, help="Pick and print the deals that would be checked; download "
                    "nothing, call nothing, write nothing."),
    recheck: bool = typer.Option(
        False, help="Re-verify deals that already carry a verdict."),
    budget: int = typer.Option(
        None, help="Manual override of how many requests this run may spend, "
                   "for a full pass over the surfaced deals. The configured "
                   "daily budget is a self-imposed ceiling under the provider's "
                   "own per-model quota; the chain falls back to a second model "
                   "on 429, so real same-day capacity is roughly double. Spend "
                   "is still charged to the ledger."),
):
    """Vision check on the deals a buyer is actually shown — the photo veto.

    The corpus-wide classifier no longer removes anything: at precision 0.20 it
    was vetoing four good listings for every bad one. The veto now lives here
    instead, on the ~20 deals per day that reach the top of the feed, where an
    accurate but rate-limited model is affordable — the free tier allows about
    20 requests per day per model, which is hopeless for 90 000 listings and
    ample for twenty.

    Only BUY/WATCH verdicts are checked, ranked by decision score, because a
    listing nobody is shown does not need a veto. Each deal costs one request:
    its first few photos go up as a single side-by-side image.

    Writes ``llm_extras.vlm_damage``; ``_blocking_deal_reason`` reads it and
    blocks at severity ≥ 2. Exits 0 when there is no key, no budget or no deal
    to check.
    """
    import tempfile
    from src.models.listing import Listing
    from src.parser.cloud_enrichment import BudgetLedger, get_llm_config, get_api_key
    from src.parser.photo_verdict import (
        PROVIDER_KEY, get_vision_config, build_sheet, judge_sheet, verdict_blocks,
    )
    from src.parser.photo_fetch import fetch_photos, download_photo

    vcfg = get_vision_config()
    if not dry_run and not get_api_key("gemini"):
        log.warning("GEMINI_API_KEY not set — skipping photo verification.")
        return

    # The ledger is shared with the text cascade but keyed per channel, so the
    # vision budget is its own; see photo_verdict.PROVIDER_KEY.
    llm_cfg = get_llm_config()
    llm_cfg["providers_cfg"][PROVIDER_KEY] = vcfg
    ledger = BudgetLedger(llm_cfg["budget_state_file"])
    left = budget if budget is not None else ledger.remaining(PROVIDER_KEY, llm_cfg)
    budget = min(top_k, left) if top_k else left
    if not dry_run and budget <= 0:
        log.info("Vision daily budget spent (%d used) — skipping.", ledger.used(PROVIDER_KEY))
        return

    init_db()
    session = get_session()

    from src.storage.repository import (
        get_listings_df, get_price_history_df, get_relist_events_df,
    )
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.turnover import compute_turnover_stats
    from src.parser.llm_enrichment import merge_real_mileage
    from src.dashboard.data_loader import compute_signals
    from src.analytics.decision import build_context, decide_many, VERDICT_BUY, VERDICT_WATCH

    listings = merge_real_mileage(enrich_listings(get_listings_df(session)))
    if listings is None or listings.empty:
        log.info("No listings.")
        return
    try:
        signals, *_ = compute_signals(
            listings, get_price_history_df(session),
            turnover=compute_turnover_stats(listings, pairs=get_relist_events_df(session)))
    except Exception as e:  # noqa: BLE001 — a stale model must not fail the step
        log.warning("compute_signals failed (%s) — nothing to verify", e)
        return
    if signals is None or signals.empty:
        log.info("No surfaced deals.")
        return

    try:
        relist_pairs = get_relist_events_df(session)
    except Exception as e:  # noqa: BLE001
        log.warning("relist events unavailable (%s) — DoM counts every disappearance", e)
        relist_pairs = pd.DataFrame()
    decisions = decide_many(signals, build_context(listings, pairs=relist_pairs))
    shown = decisions[decisions["verdict"].isin([VERDICT_BUY, VERDICT_WATCH])]
    shown = shown.sort_values("score", ascending=False)
    log.info("Surfaced deals: %d of %d signals", len(shown), len(signals))
    if shown.empty:
        return

    already = set()
    if not recheck:
        already = {
            oid for (oid,) in session.query(Listing.olx_id).filter(
                json_field(Listing.llm_extras, "vlm_damage").isnot(None)
            ).all()
        }
    queue = [o for o in shown["olx_id"].tolist() if o not in already][: max(budget, 0) or None]

    if dry_run:
        log.info("DRY RUN — %d deals would be checked (budget %d, %d already verified):",
                 len(queue), budget, len(already))
        for oid in queue:
            log.info("  %s", oid)
        return
    if not queue:
        log.info("Every surfaced deal already has a photo verdict.")
        return

    rows = {l.olx_id: l for l in session.query(Listing).filter(Listing.olx_id.in_(queue)).all()}
    log.info("Photo veto: checking %d deals (budget %d, models %s)",
             len(queue), budget, vcfg["models"])

    checked = blocked = failed = spent = 0
    with tempfile.TemporaryDirectory() as tmp:
        for oid in queue:
            if spent >= budget:
                break
            listing = rows.get(oid)
            if listing is None or not listing.url:
                continue
            try:
                urls = fetch_photos(listing.url)[: int(vcfg["max_photos"])]
            except Exception as e:  # noqa: BLE001 — a dead listing must not abort
                log.warning("photo fetch failed for %s: %s", oid, e)
                continue
            paths = []
            for i, u in enumerate(urls):
                dest = Path(tmp) / f"{oid}_{i}.jpg"
                if download_photo(u, dest):
                    paths.append(dest)
            if not paths:
                log.info("%s: no photos reachable — skipped (no verdict written)", oid)
                continue
            sheet = build_sheet(paths, int(vcfg["sheet_height"]))
            if sheet is None:
                continue
            verdict, n_req = judge_sheet(sheet, vcfg, request_cap=budget - spent)
            spent += n_req
            ledger.charge(PROVIDER_KEY, n_req)
            if not verdict:
                failed += 1
                continue
            verdict["checked_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            verdict["n_photos"] = len(paths)
            try:
                extras = json.loads(listing.llm_extras) if listing.llm_extras else {}
                if not isinstance(extras, dict):
                    extras = {}
                extras["vlm_damage"] = verdict
                listing.llm_extras = json.dumps(extras, ensure_ascii=False)
                session.commit()
            except Exception as e:  # noqa: BLE001 — lock contention must not abort
                log.warning("verdict write failed for %s: %s — rolling back", oid, e)
                session.rollback()
                continue
            checked += 1
            if verdict_blocks(verdict, vcfg):
                blocked += 1
                log.info("%s BLOCKED severity=%s — %s", oid,
                         verdict.get("severity"), str(verdict.get("evidence"))[:70])
            else:
                log.info("%s ok severity=%s", oid, verdict.get("severity"))

    log.info("Photo veto done: %d checked, %d blocked, %d failed, %d requests "
             "(today %d/%d).", checked, blocked, failed, spent,
             ledger.used(PROVIDER_KEY), vcfg["daily_request_budget"])


@app.command("verify-photos")
def verify_photos(
    threshold: float = typer.Option(0.20, help="P(damaged) threshold (0.20 = production default, F1=0.818 R=100%% on gold)."),
    workers: int = typer.Option(4, help="Concurrent listing workers — overlaps photo fetch I/O with classifier inference. Default 4; use 1 for sequential."),
    only_text_flagged: bool = typer.Option(
        False, help="Process only listings with text damage_severity >= 2 "
                    "(verifier mode). Off = scan all listings (full coverage)."),
    upgrade_legacy: bool = typer.Option(
        False,
        help="Re-run inference on rows whose photo_damage_flagged was "
             "written by the 2026-05-02 backfill script (legacy max-rule "
             "decision persisted as a schema-consistency stop-gap). "
             "Selects rows with photo_damage_flag_source = "
             "'legacy_max_rule_backfill', overwrites with proper "
             "multi-photo agreement, and clears the marker."),
    backfill_plates: bool = typer.Option(
        False,
        help="Plate-only pass over rows that already have damage scores "
             "but no plate_readable yet. Selects "
             "photo_damage_p IS NOT NULL AND plate_readable IS NULL, "
             "skips the damage classifier (preserves existing damage "
             "scores untouched), and runs only photo download + CLIP "
             "filter + plate OCR. Use to retro-fit the four ``plate_*`` "
             "fields onto listings verified before plate detection landed."),
    backfill_first_photo: bool = typer.Option(
        False,
        help="First-photo backfill over every rating-eligible row missing "
             "the ``first_photo_exterior`` flag: legacy damage-verified rows "
             "(no per-photo positions), old no-photo rows (possibly transient "
             "fetch failures), and never-verified rows alike. Re-runs photo "
             "download + CLIP filter + damage inference and persists fresh "
             "damage scores together with ``first_photo_exterior``, so the "
             "rating gate sees current galleries. Stage with --limit; the "
             "text-flagged + newest-first order drains high-signal rows first."),
    cache_dir: Path = typer.Option(
        Path("/tmp/photo_verify/cache"), help="Local photo cache directory."),
    dry_run: bool = typer.Option(
        False, help="Print what would change without writing to DB."),
    limit: int | None = typer.Option(
        None, help="Optional cap on listings processed (useful for staged rollouts)."),
):
    """Run the v2 damage classifier on listings' photos and store ``photo_damage_p`` in llm_extras.

    Non-destructive: keeps the text-derived ``damage_severity`` column intact.
    Adds five JSON keys:
      • ``photo_damage_p`` — max P(damaged) across photos
      • ``photo_damage_n_photos`` — photos checked
      • ``photo_damages`` — per-photo ``[{"idx": int, "p": float}, ...]``;
        ``idx`` is 1-based and matches the ``fetch_photos(url)`` ordering so
        the originating URL is recoverable by re-running fetch (issue #4).
      • ``photo_damage_flagged`` — listing-level damaged decision under the
        multi-photo agreement rule (issue #2): True iff at least
        ``FLAG_MIN_PHOTOS`` photos exceed ``FLAG_PHOTO_THRESHOLD``. Decoupled
        from ``photo_damage_p`` so alerts/dashboard threshold logic on the
        max-score keeps working untouched (additive field).
      • ``first_photo_exterior`` — True iff the gallery's first photo passed
        the CLIP exterior filter, False iff it downloaded but was filtered
        (or the gallery is empty), None iff the lead frame never downloaded.
        The rating gate (``_blocking_deal_reason``) blocks only on False.

    Plus four plate-detection keys (PT license-plate OCR), written ONLY by
    the ``--backfill-plates`` pass — the steady-state damage pass no longer
    runs EasyOCR inline (it was the dominant per-listing cost; the plate
    signal is weak). Rows verified for damage land with these keys absent and
    are picked up by the dedicated plate pass later. On the same exterior
    photos as the damage classifier:
      • ``plate_texts`` — per-photo ``[{"idx": int, "text": "AA-00-AA",
        "confidence": float}, ...]`` for photos where a PT-formatted plate
        was readable. ``idx`` matches ``photo_damages`` so a listing's
        photos line up across both signals.
      • ``plate_n_readable`` — count of exterior photos with a readable
        plate. ``0`` means no photo in the listing showed a recognizable
        plate; useful as a soft "obscured listing" hint.
      • ``plate_readable`` — bool: ``plate_n_readable > 0``.
      • ``plate_text_primary`` — highest-confidence plate text across the
        listing, or ``None``. Stored on the listing for dedup / search.

    Coverage: both OLX (``apollo.olxcdn.com`` URL scrape) and StandVirtual
    (``__NEXT_DATA__`` JSON). Listings from other sources are skipped.

    Blocked source: OLX 403s the scrape host's address outright (every
    request since 2026-08-25), so ``fetch_photos`` returns an empty list
    that is indistinguishable from a genuinely empty gallery. An unreadable
    page therefore writes NOTHING — not the empty-gallery shape, not a
    ``first_photo_exterior = False`` — and the row stays queued for a later
    run. That matters beyond this command: the rating gate reads False as
    "proven no car photo", so writing it during a block would drop
    thousands of photographed cars from the feed. StandVirtual is unaffected
    (its photos come from a ``__NEXT_DATA__`` fetch that answers).

    Pipeline (issue #3): per-listing photos are first run through a CLIP
    zero-shot exterior / non-exterior filter; only exterior photos are scored
    by the damage classifier. The audit (#1) showed the v2 classifier was
    trained on full-vehicle exterior shots and confidently mis-fires on
    interiors / engine bays / wheel close-ups / dashboards / seats / trunks.
    Filtered photos contribute ``photo_damage_n_exterior`` (additive field).
    Listings whose every photo is filtered out persist as the same empty
    record as the no-photos path (``photo_damage_n_photos=len(original)``,
    ``photo_damage_n_exterior=0``, no flag). The plate reader runs on the
    same exterior set; non-exterior shots are skipped (plates rarely
    survive a wheel close-up or dashboard frame anyway) — but only in
    ``--backfill-plates`` mode, see below.

    ``--backfill-plates``: one-shot retro-fit for rows verified before the
    plate reader landed. Selects ``photo_damage_p IS NOT NULL AND
    plate_readable IS NULL``, skips the damage classifier entirely (no
    inference cost, existing damage scores preserved bit-for-bit), and
    writes only the four ``plate_*`` fields. Mutually exclusive with
    ``--upgrade-legacy``.

    ``--backfill-first-photo``: one-shot retro-fit for the rating's
    first-photo gate — every active row missing ``first_photo_exterior``
    (legacy damage-verified rows, old no-photo rows, never-verified rows).
    Re-runs the full damage path on current galleries and persists fresh
    damage scores plus the flag. Mutually exclusive with both flags above.
    """
    # Flag validation happens before any heavy imports / DB init so an
    # operator typo aborts in milliseconds rather than after loading torch.
    if upgrade_legacy and backfill_plates:
        raise typer.BadParameter(
            "--upgrade-legacy and --backfill-plates are mutually exclusive: "
            "the first re-runs damage inference, the second deliberately skips it."
        )
    if backfill_first_photo and (upgrade_legacy or backfill_plates):
        raise typer.BadParameter(
            "--backfill-first-photo is mutually exclusive with --upgrade-legacy "
            "and --backfill-plates: it selects its own cohort (rows missing "
            "first_photo_exterior) and always re-runs damage inference."
        )

    import time
    from src.parser.photo_damage import DamageClassifier
    from src.parser.photo_viewpoint import ExteriorFilter
    from src.parser.photo_plate import PlateReader
    from src.parser.photo_fetch import (
        fetch_photos, download_photo, photo_gallery_reachable,
    )

    init_db()
    session = get_session()
    from src.models.listing import Listing
    from sqlalchemy import and_, or_

    cache_dir.mkdir(parents=True, exist_ok=True)
    if backfill_plates:
        log.info("Backfill-plates mode: skipping damage classifier load.")
        clf = None
    else:
        log.info("Loading classifier (threshold=%.2f)...", threshold)
        clf = DamageClassifier(threshold=threshold)
        log.info("Device: %s, classes: %s", clf.device, clf.classes)
    log.info("Loading CLIP exterior filter (issue #3 OOD pre-filter)...")
    exterior_filter = ExteriorFilter()
    log.info("CLIP filter device: %s", exterior_filter.device)
    if backfill_plates:
        log.info("Loading EasyOCR plate reader (CPU)...")
        plate_reader = PlateReader()
    else:
        # Steady-state damage pass no longer runs plate OCR inline. EasyOCR
        # on CPU was the dominant per-listing cost (the verify step was
        # crawling at ~0.1 listing/s on the 8 GB runner and timing out at
        # its 90-min cap), and the plate signal is weak — ``plate_obscured``
        # is a low-weight, noise-prone flipper feature slated for downweight.
        # Plates are filled by the dedicated ``--backfill-plates`` pass,
        # which selects exactly these rows once they have a damage score
        # (``photo_damage_p IS NOT NULL AND plate_readable IS NULL``).
        # Leaving the reader unloaded keeps the heavy model off the hot path.
        plate_reader = None

    # Default selection: active OLX/StandVirtual listings missing
    # photo_damage_p in llm_extras (steady-state cron). The
    # ``--upgrade-legacy`` flag swaps this for rows the 2026-05-02
    # backfill stamped with photo_damage_flag_source = 'legacy_max_rule_backfill'
    # — those have photo_damage_p but their photo_damage_flagged came from
    # the v2 max-rule (~32.8% over-flag rate), not real multi-photo
    # inference. Re-running inference replaces the boolean with the
    # multi-photo decision and clears the marker.
    from sqlalchemy import or_
    if upgrade_legacy:
        legacy_marker = json_field(
            Listing.llm_extras, "photo_damage_flag_source",
        ) == "legacy_max_rule_backfill"
        selection_filter = legacy_marker
    elif backfill_plates:
        # One-shot plate retro-fit: pick rows already verified for damage
        # (so we don't re-process listings still in the steady-state
        # damage queue) but missing the plate fields entirely.
        has_damage = json_field(
            Listing.llm_extras, "photo_damage_p",
        ).isnot(None)
        needs_plate = json_field(
            Listing.llm_extras, "plate_readable",
        ).is_(None)
        selection_filter = and_(has_damage, needs_plate)
    elif backfill_first_photo:
        # First-photo backfill cohort: every rating-eligible row whose extras
        # lack the flag — legacy damage-verified rows (no per-photo idx set),
        # old no-photo rows (gallery may have appeared since, or the fetch
        # failed transiently), and never-verified rows alike. Re-runs the
        # full damage path so the persisted damage scores match the current
        # gallery rather than going stale under the new flag.
        selection_filter = json_field(
            Listing.llm_extras, "first_photo_exterior",
        ).is_(None)
    else:
        needs_photo = json_field(
            Listing.llm_extras, "photo_damage_p",
        ).is_(None)
        selection_filter = needs_photo
    # Priority order:
    #  1. Listings with text-derived damage_severity >= 2 — alerts already
    #     see them as suspect; photo verifier confirms or downgrades.
    #  2. desc_mentions_accident — same logic, smaller bucket.
    #  3. Newest first — drain the steady-state backlog of normal listings.
    # On the production DB (2698 pending) this floats ~120 high-signal
    # rows to the front, so a single cron's --limit budget pays maximal
    # alert-quality dividend before grinding through clean dealer photos.
    text_sev_ge2_order = json_field(
        Listing.llm_extras, "damage_severity", numeric=True,
    ) >= 2
    q = (
        session.query(Listing)
        .filter(
            Listing.is_active == True,  # noqa: E712
            or_(
                Listing.url.like("%standvirtual%"),
                Listing.url.like("%olx.pt%"),
            ),
            # The backfill pass covers never-verified rows too (llm_extras
            # NULL) — json_extract on NULL yields NULL, so they match the
            # IS NULL cohort filter above. Every other mode keeps the
            # non-NULL requirement: enrichment writes extras before verify
            # runs, and NULL rows there mean "not yet enrichable".
            *([] if backfill_first_photo else [Listing.llm_extras.isnot(None)]),
            selection_filter,
        )
        .order_by(
            text_sev_ge2_order.desc(),
            Listing.desc_mentions_accident.desc(),
            Listing.first_seen_at.desc(),
        )
    )
    if only_text_flagged:
        text_sev_ge2 = json_field(
            Listing.llm_extras, "damage_severity", numeric=True,
        ) >= 2
        q = q.filter(text_sev_ge2)
    if limit is not None and limit > 0:
        q = q.limit(limit)
    pending = q.all()
    if not pending:
        log.info("Nothing to verify.")
        return
    if backfill_first_photo:
        log.info(
            "Backfill-first-photo mode: %d rows missing the flag — "
            "re-running damage inference with fresh galleries.", len(pending),
        )
    else:
        log.info("Pending: %d listings.", len(pending))

    # Worker pool: each thread fetches photos + downloads + runs classifier
    # for one listing at a time, then returns the result. The main thread
    # owns the SQLAlchemy session — listings are looked up by olx_id and
    # llm_extras updated in batch commits, never inside a worker (Session
    # isn't thread-safe and ORM attribute lazy-loads expire on commit).
    #
    # Snapshot (olx_id, url) on the main thread so workers don't touch
    # ORM state at all.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    listing_by_id = {l.olx_id: l for l in pending}
    work_items = [(l.olx_id, l.url) for l in pending]

    def _verify_one(
        olx_id: str, url: str
    ) -> tuple[
        str, float, int, int, list[dict], bool,
        list[dict], str | None, str | None, bool | None, bool,
    ]:
        """Returns the per-listing tuple consumed by the main loop.

        Tuple fields (in order):
          ``olx_id, max_p, n_photos, n_exterior, per_photo, flagged,
           plate_per_photo, plate_primary, error_msg, first_exterior, blocked``

        ``n_photos`` is the count of photos that successfully downloaded —
        same as the legacy semantics so ``photo_damage_n_photos`` keeps
        meaning "how many photos did we try to score on this listing".
        ``n_exterior`` is the subset of those that passed the CLIP filter
        and were actually fed to the damage classifier (issue #3).

        ``per_photo`` is a list of ``{"idx": int, "p": float}`` ordered by
        ``idx`` ascending. ``idx`` is 1-based and aligned to the
        ``fetch_photos(url)`` enumeration so consumers can recover the source
        URL by re-running fetch (deterministic ordering, see issue #4). The
        array contains entries only for *exterior* photos — non-exterior
        ones are dropped before scoring. Their original ``idx`` is preserved
        (not renumbered), so a re-fetch can still join URLs by idx.

        ``flagged`` is the listing-level multi-photo agreement decision
        (``ListingPrediction.is_damaged``, see issue #2). Decoupled from
        ``max_p`` so existing consumers that threshold on the max-score keep
        working unchanged.

        ``plate_per_photo`` is a list of ``{"idx", "text", "confidence"}``
        for exterior photos with a recognized PT plate (same idx convention
        as ``per_photo``; photos without a readable plate are absent).
        ``plate_primary`` is the single highest-confidence plate text across
        the listing, or ``None``.

        ``first_exterior`` answers "is the gallery's first photo an exterior
        car shot" — True / False / None (unknown). False covers both "lead
        frame downloaded but CLIP-filtered as non-exterior" and "gallery
        empty"; None covers "lead frame never downloaded, so its content
        is unknowable" (transient fetch failure — must not permanently
        exclude the listing).

        ``blocked`` is True when the listing page itself could not be read
        (OLX 403s this host outright). That is not a verdict about the car
        and not an empty gallery, so the caller must write nothing at all
        and leave the row queued for a later run.
        """
        def _first_exterior(
            n_urls: int,
            downloaded: set[int],
            exterior: set[int],
        ) -> bool | None:
            """See _verify_one's docstring for what each outcome means."""
            if n_urls == 0:
                return False
            if 1 not in downloaded:
                return None
            return 1 in exterior

        try:
            # Probe reachability BEFORE reading the gallery: under an OLX
            # block every fetch returns an empty list, and an empty gallery
            # writes ``first_photo_exterior = False`` — which the rating
            # reads as "proven no car photo" and drops the listing. When we
            # simply could not look, the verdict must be ``None``.
            reachable = photo_gallery_reachable(url)
            photo_urls = fetch_photos(url)
            blocked = reachable is False and not photo_urls
            listing_dir = cache_dir / olx_id
            # Track the (idx, path) pairs we successfully downloaded so we
            # can stitch per-photo scores back to their original position
            # even when some downloads fail in the middle of the sequence.
            indexed_paths: list[tuple[int, Path]] = []
            for j, purl in enumerate(photo_urls, 1):
                p = listing_dir / f"{olx_id}_{j}.jpg"
                if download_photo(purl, p):
                    indexed_paths.append((j, p))
            if not indexed_paths:
                _fe = None if blocked else _first_exterior(len(photo_urls), set(), set())
                return olx_id, 0.0, 0, 0, [], False, [], None, None, _fe, blocked
            # CLIP pre-filter: drop OOD viewpoints before damage scoring.
            # Single forward pass over all of the listing's photos — same
            # CLIP model instance is reused across listings.
            all_paths = [p for _, p in indexed_paths]
            mask = exterior_filter.is_exterior_batch(all_paths)
            exterior_indexed = [
                ip for ip, keep in zip(indexed_paths, mask) if keep
            ]
            n_total = len(indexed_paths)
            n_exterior = len(exterior_indexed)
            _downloaded = {idx for idx, _ in indexed_paths}
            _exterior = {idx for idx, _ in exterior_indexed}
            if not exterior_indexed:
                # Every photo was OOD — same persistence shape as no_photos
                # but ``n_photos`` keeps the original count so the listing
                # records "we did look at N photos, none were exterior".
                _fe = _first_exterior(len(photo_urls), _downloaded, _exterior)
                return olx_id, 0.0, n_total, 0, [], False, [], None, None, _fe, False
            photo_paths = [p for _, p in exterior_indexed]
            if clf is None:
                # Backfill-plates mode: skip damage inference. We still
                # need n_total / n_exterior accounting and the exterior
                # photo set for the plate reader, but the damage tuple
                # fields are placeholders — the persistence layer below
                # is wired to leave existing damage_* values untouched
                # in this mode.
                pred_max_p = 0.0
                pred_is_damaged = False
                per_photo: list[dict] = []
            else:
                pred = clf.predict_listing(olx_id, photo_paths)
                pred_max_p = pred.max_p
                pred_is_damaged = bool(pred.is_damaged)
                per_photo = [
                    {"idx": idx, "p": round(float(photo.p_damaged), 4)}
                    for (idx, _), photo in zip(exterior_indexed, pred.photos)
                ]
            # Plate OCR on the same exterior set — only in --backfill-plates
            # mode (``plate_reader`` is None on the steady-state damage path,
            # see the load guard above). ``read_photos`` preserves ordering
            # and emits ``None`` for photos with no readable PT plate; we pair
            # those back with the original idx and drop blanks before
            # persisting.
            plate_per_photo: list[dict] = []
            plate_primary: str | None = None
            if plate_reader is not None:
                plate_results = plate_reader.read_photos(photo_paths)
                best_conf: float = -1.0
                for (idx, _), pr in zip(exterior_indexed, plate_results):
                    if pr is None:
                        continue
                    plate_per_photo.append({
                        "idx": idx,
                        "text": pr.text,
                        "confidence": round(float(pr.confidence), 4),
                    })
                    if pr.confidence > best_conf:
                        best_conf = float(pr.confidence)
                        plate_primary = pr.text
                plate_per_photo.sort(key=lambda d: d["idx"])
            return (
                olx_id, pred_max_p, n_total, n_exterior,
                per_photo, pred_is_damaged,
                plate_per_photo, plate_primary, None,
                _first_exterior(len(photo_urls), _downloaded, _exterior),
                False,
            )
        except Exception as exc:  # noqa: BLE001
            return olx_id, 0.0, 0, 0, [], False, [], None, str(exc), None, False

    flagged = downgraded = no_photos = errors = 0
    blocked_count = 0
    processed = 0
    updated_count = 0
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = {
            pool.submit(_verify_one, olx_id, url): olx_id
            for olx_id, url in work_items
        }
        for fut in as_completed(futures):
            (olx_id, max_p, n_photos, n_exterior,
             per_photo, flagged_pred,
             plate_per_photo, plate_primary, err,
             first_exterior, blocked) = fut.result()
            processed += 1
            if err:
                log.warning("Classifier failed on %s: %s", olx_id, err)
                errors += 1
                continue
            if n_photos == 0:
                no_photos += 1
            # Blocked source (OLX 403s this host outright): the listing page
            # never loaded, so we have no opinion about its photos. Persisting
            # the empty-gallery shape here would write a false "no car photo"
            # verdict AND mark the row as verified, permanently keeping it out
            # of the pending queue — the listing would lose its place in the
            # rating for a reason that has nothing to do with the car. Leave
            # llm_extras untouched so the next run retries it.
            if blocked:
                blocked_count += 1
                if blocked_count <= 20:
                    log.warning(
                        "Source unreachable for %s — skipped (no verdict written, "
                        "stays queued for the next run)", olx_id,
                    )
                continue
            listing = listing_by_id[olx_id]
            try:
                extras = json.loads(listing.llm_extras) if listing.llm_extras else {}
            except (json.JSONDecodeError, TypeError):
                extras = {}
            text_sev = extras.get("damage_severity") or 0
            if not backfill_plates:
                extras["photo_damage_p"] = round(max_p, 4)
                extras["photo_damage_n_photos"] = n_photos
                # CLIP exterior pre-filter count (issue #3) — how many of the
                # ``n_photos`` downloaded actually got fed to the damage
                # classifier. ``n_exterior <= n_photos``; equal means no
                # filtering happened on this listing, zero means every photo
                # was OOD (interiors / engine bay / wheel close-up / etc.).
                extras["photo_damage_n_exterior"] = n_exterior
                # Per-photo scores (issue #4) — keep listing-level fields above
                # untouched for backward compat with alerts/dashboard. Sorted by
                # idx ascending so downstream consumers don't have to. After
                # issue #3 only exterior photos appear here; their ``idx`` is
                # the original 1-based position in ``fetch_photos(url)``.
                extras["photo_damages"] = sorted(per_photo, key=lambda d: d["idx"])
                # Listing-level multi-photo agreement decision (issue #2). New,
                # additive field — alerts/dashboard still threshold on
                # ``photo_damage_p`` (max across photos) and keep working
                # unchanged.
                extras["photo_damage_flagged"] = bool(flagged_pred)
                # Lead-frame exterior verdict — the rating gate in
                # data_loader._blocking_deal_reason reads exactly this:
                # True = first gallery photo is a car exterior, False =
                # proven not (downloaded but CLIP-filtered, or gallery
                # empty), None = first frame never downloaded (unknown,
                # allowed through so a transient fetch failure can't
                # permanently exclude the listing).
                extras["first_photo_exterior"] = first_exterior
                # Drop the 2026-05-02 backfill marker once a row gets real
                # multi-photo inference — the boolean above is now authoritative.
                extras.pop("photo_damage_flag_source", None)
            # PT plate OCR fields — written ONLY by the --backfill-plates
            # pass (the only mode that runs EasyOCR now). The steady-state
            # damage pass deliberately leaves them absent: writing
            # ``plate_readable=False`` here would strand the row, because the
            # backfill selection filter is ``plate_readable IS NULL`` (NULL
            # != False) and it would then never be picked up. Absent plate
            # fields read as "not yet verified" (None) everywhere downstream
            # (computed_columns / flipper / price_model are all tri-state on
            # ``plate_readable``). ``plate_per_photo`` already sorted by idx.
            if backfill_plates:
                extras["plate_texts"] = plate_per_photo
                extras["plate_n_readable"] = len(plate_per_photo)
                extras["plate_readable"] = bool(plate_per_photo)
                extras["plate_text_primary"] = plate_primary
            if not dry_run:
                listing.llm_extras = json.dumps(extras, ensure_ascii=False)
            # Count real writes (vs. error/skip rows). Used by the
            # post-loop sanity guard below to detect "step ran but produced
            # zero output" failure modes that ``continue-on-error: true``
            # would otherwise hide from the workflow's run summary
            # (see issue #7, masking pattern from runs 25220681021 /
            # 25222655513 — fixed in b13e6c8 / 2e649c8).
            updated_count += 1
            # Count under the new rule so the on-screen tally matches what
            # downstream consumers see in ``photo_damage_flagged``.
            if flagged_pred:
                flagged += 1
            elif text_sev >= 2:
                downgraded += 1

            if processed % 25 == 0:
                if not dry_run:
                    session.commit()
                rate = processed / max(time.monotonic() - t0, 1e-3)
                log.info("Verify progress: %d/%d  flagged=%d  no_photos=%d  errs=%d  (%.1f listing/s)",
                         processed, len(pending), flagged, no_photos, errors, rate)

    if not dry_run:
        session.commit()
    elapsed = time.monotonic() - t0
    log.info(
        "Done in %.1f min  flagged=%d  text_overcalls_downgrade_candidates=%d  "
        "no_photos=%d  errors=%d  blocked=%d  (%.1fs/listing)",
        elapsed / 60, flagged, downgraded, no_photos, errors, blocked_count,
        elapsed / max(len(pending), 1),
    )
    if blocked_count:
        log.warning(
            "%d of %d listings were unreadable (source 403s this host) — "
            "nothing was written for them and they stay queued. The rating "
            "gate never sees a false 'no photo' verdict from a block.",
            blocked_count, len(pending),
        )
    if dry_run:
        log.info("Dry-run — no DB writes. Re-run without --dry-run to persist.")

    # Sanity guard (issue #7): the workflow step has ``continue-on-error:
    # true`` because verify-photos is a slow, opt-in enrichment that
    # shouldn't block train/upload. The downside is it also masks real
    # zero-output failures — runs 25220681021 (transformers ImportError,
    # fixed in b13e6c8) and 25222655513 (MPS thread-safety SIGTRAP, fixed
    # in 2e649c8) both completed "successfully" while writing nothing,
    # caught only by manually inspecting llm_extras counts in the DB.
    # When there's a non-trivial pending queue but every listing produced
    # an error, raise typer.Exit(2) and emit a workflow ``::warning::`` so
    # the failure surfaces in the run summary even though the step keeps
    # going. Skip the check on dry-run (zero writes is the point).
    if not dry_run and len(pending) >= 50 and updated_count == 0:
        print(
            f"::warning::verify-photos processed 0 of {len(pending)} pending "
            "listings — likely a startup crash; check logs."
        )
        raise typer.Exit(2)


@app.command()
def stats():
    """Show current market stats."""
    init_db()
    session = get_session()
    df = get_listings_df(session)

    if df.empty:
        console.print("[yellow]No data yet. Run 'scrape' first.[/yellow]")
        raise typer.Exit()

    table = Table(title="OLX.pt Market Overview")
    table.add_column("Brand")
    table.add_column("Model")
    table.add_column("Count", justify="right")
    table.add_column("Median", justify="right")
    table.add_column("Min", justify="right")
    table.add_column("Max", justify="right")

    active = df[df["is_active"] & df["price_eur"].notna()]
    if active.empty:
        console.print("[yellow]No active listings with prices.[/yellow]")
        raise typer.Exit()

    grouped = (
        active.groupby(["brand", "model"])
        .agg(count=("price_eur", "size"), median=("price_eur", "median"),
             min_p=("price_eur", "min"), max_p=("price_eur", "max"))
        .reset_index()
        .sort_values("count", ascending=False)
    )

    for _, row in grouped.head(30).iterrows():
        table.add_row(
            row["brand"], row["model"], str(row["count"]),
            f"{row['median']:,.0f} EUR", f"{row['min_p']:,.0f} EUR", f"{row['max_p']:,.0f} EUR",
        )

    console.print(table)

    city_table = Table(title="Listings by District")
    city_table.add_column("District")
    city_table.add_column("Count", justify="right")
    city_counts = active["district"].value_counts().head(15)
    for district, count in city_counts.items():
        if district:
            city_table.add_row(str(district), str(count))
    console.print(city_table)


@app.command()
def dashboard():
    """Launch Streamlit dashboard."""
    import subprocess
    from pathlib import Path
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    console.print("[bold]Launching dashboard...[/bold]")
    subprocess.run(["streamlit", "run", str(app_path)])


@app.command()
def alerts():
    """Check for deal alerts and send to Telegram."""
    init_db()
    from src.alerts.telegram_bot import check_and_send_alerts
    count = check_and_send_alerts()
    if count:
        console.print(f"[green]Sent {count} deal alerts to Telegram.[/green]")
    else:
        console.print("[yellow]No new alerts to send.[/yellow]")


_COUNTRY_MIN_TRAIN_ROWS = 1500


def _refuse_bad_model(
    cc: str, metrics: dict, models: dict, cat_maps: dict, calibrator,
    oof_preds: dict, cars: pd.DataFrame, accept: bool,
) -> None:
    """Exit before anything is saved when the new model fails the publish gate.

    Exit code 3 means the previous bundle is still usable, so the feeds can be
    built with it; 1 means there is nothing to fall back on. ``accept`` lets
    the model through and restarts the comparison baseline from this run.
    """
    import math

    from src.analytics.model_gate import (
        ACCEPTED_BY_HAND, REJECTED_EXIT_CODE, USABLE_MODEL_AGE_HOURS, review_model,
    )
    from src.analytics.price_model import (
        load_metrics_history, load_model, load_oof_history,
    )

    problems = review_model(
        country=cc, metrics=metrics, models=models, cat_maps=cat_maps,
        median_calibrator=calibrator, oof_preds=oof_preds, cars=cars,
        history=load_metrics_history(cc),
        published=load_oof_history(cc, max_age_hours=math.inf)[0],
    )
    if not problems:
        typer.echo(f"{cc} model passed the publish gate")
        return
    if accept:
        metrics[ACCEPTED_BY_HAND] = True
        for problem in problems:
            typer.echo(f"::warning::{cc} model accepted by hand although {problem}")
        return
    for problem in problems:
        typer.echo(f"::error::{cc} model rejected: {problem}")
    if load_model(max_age_hours=USABLE_MODEL_AGE_HOURS, country=cc) is None:
        typer.echo(f"{cc}: no earlier model is usable, nothing to publish")
        raise typer.Exit(1)
    typer.echo(f"{cc}: the previous model stays in use")
    raise typer.Exit(REJECTED_EXIT_CODE)


def _train_country_model(cc: str, accept: bool = False) -> None:
    """``train-model --country`` for an AutoScout24 market (DE/FR/IT).

    Reads that country's rows from ``import_listings`` in the listings-frame
    shape, keeps only what is still on sale (no sold-price haircut: a foreign
    listing that vanished tells us nothing about its sale price) and writes
    every artefact with the ``_{cc}`` suffix, so the Portuguese bundle is never
    touched. Under ``_COUNTRY_MIN_TRAIN_ROWS`` priced rows the command refuses
    to train: a model fit on a few hundred cars would ship confident nonsense
    to the country pages, and whatever bundle was there stays in place.
    """
    from src.storage.repository import get_country_listings_df
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.turnover import compute_turnover_stats
    from src.analytics.price_model import (
        artifact_paths, train_price_model, save_model, save_importance,
        save_grouped_importance, save_shap_importance,
    )
    from src.dashboard.data_loader import prepare_active_for_model

    init_db()
    session = get_session()
    listings = get_country_listings_df(session, cc)
    session.close()

    if not listings.empty and "is_active" in listings.columns:
        listings = listings[listings["is_active"].fillna(False).astype(bool)].copy()
    priced = 0
    if not listings.empty and "price_eur" in listings.columns:
        priced = int((pd.to_numeric(listings["price_eur"], errors="coerce") > 0).sum())
    if priced < _COUNTRY_MIN_TRAIN_ROWS:
        console.print(
            f"[red]{cc}: {priced} priced active listings, need at least "
            f"{_COUNTRY_MIN_TRAIN_ROWS} to train — skipping; the previous "
            f"{artifact_paths(cc)['model'].name}, if any, stays in place.[/red]"
        )
        raise typer.Exit(1)

    listings = enrich_listings(listings)
    turnover = compute_turnover_stats(listings)
    active = prepare_active_for_model(listings, turnover=turnover)
    console.print(f"{cc}: training on {len(active)} active listings...")
    result = train_price_model(active)
    if result is None:
        console.print(f"[red]{cc}: training failed: insufficient data after filtering.[/red]")
        raise typer.Exit(1)

    (
        models, cat_maps, metrics, oof_preds, calibrator, uncertainty,
        importance_df, grouped_importance_df, shap_importance_df,
    ) = result
    _refuse_bad_model(cc, metrics, models, cat_maps, calibrator, oof_preds, active, accept)
    save_model(
        models, cat_maps, metrics,
        oof_preds=oof_preds,
        median_calibrator=calibrator,
        uncertainty_bundle=uncertainty,
        country=cc,
    )
    save_importance(importance_df, country=cc)
    save_grouped_importance(grouped_importance_df, country=cc)
    save_shap_importance(shap_importance_df, country=cc)
    console.print(
        f"[green]{cc} model saved to {artifact_paths(cc)['model'].name}.[/green] "
        f"MAE={metrics['mae']:.0f} € · MAPE={metrics['mape']:.1f}% · "
        f"R²={metrics['r2']:.3f} · n={metrics['n_samples']}"
    )


@app.command("train-model")
def train_model(
    country: str = typer.Option(
        "PT", "--country",
        help="Market to train: PT (OLX, default) or an AutoScout24 country code "
             "(DE/FR/IT) read from import_listings; artefacts get a _{cc} suffix.",
    ),
    accept: bool = typer.Option(
        False, "--accept",
        help="Publish the model even if the gate rejects it, after a deliberate change "
             "of the target or the data.",
    ),
):
    """Train price model and save to data/price_model.joblib.

    Intended for CI: runs after scrape+enrich, uploads to the release alongside
    the DB. Dashboard loads the shipped model and never trains inline.
    """
    cc = (country or "PT").strip().upper()
    if cc != "PT":
        _train_country_model(cc, accept)
        return

    from src.storage.repository import get_listings_df
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.turnover import compute_turnover_stats
    from src.analytics.price_model import (
        average_oof_preds, load_oof_history,
        train_price_model, save_model, save_importance,
        save_grouped_importance, save_shap_importance,
    )
    from src.dashboard.data_loader import prepare_active_for_model

    from src.storage.repository import get_relist_events_df

    init_db()
    session = get_session()
    listings = get_listings_df(session)
    relists = get_relist_events_df(session)
    session.close()

    if listings.empty:
        console.print("[yellow]No listings in DB — nothing to train on.[/yellow]")
        raise typer.Exit(1)

    if not relists.empty and "olx_id" in listings.columns:
        originals = set(relists["original_olx_id"].dropna())
        listings["was_relisted"] = listings["olx_id"].isin(originals)
        console.print(
            f"[dim]{len(originals)} re-listed originals excluded from the "
            f"sold-price target — those cars never sold.[/dim]"
        )

    listings = enrich_listings(listings)
    from src.parser.llm_enrichment import merge_real_mileage
    listings = merge_real_mileage(listings)

    turnover = compute_turnover_stats(listings)
    active = prepare_active_for_model(listings, turnover=turnover, include_sold=True)

    n_active_only = int(active["is_active"].sum()) if "is_active" in active.columns else len(active)
    n_sold = len(active) - n_active_only
    console.print(
        f"Training on {len(active)} listings ({n_active_only} active + "
        f"{n_sold} sold; sold rows get a days-on-market target/weight haircut)..."
    )
    result = train_price_model(active)
    if result is None:
        console.print("[red]Training failed: insufficient data after filtering.[/red]")
        raise typer.Exit(1)

    (
        models, cat_maps, metrics, oof_preds, calibrator, uncertainty,
        importance_df, grouped_importance_df, shap_importance_df,
    ) = result
    _refuse_bad_model(cc, metrics, models, cat_maps, calibrator, oof_preds, active, accept)
    oof_preds, oof_state = average_oof_preds(oof_preds, active, load_oof_history())
    run_counts = [runs for runs, _car in oof_state.values()]
    console.print(
        f"Fair prices averaged with earlier runs for "
        f"{sum(r > 1 for r in run_counts)} of {len(run_counts)} listings "
        f"(up to {max(run_counts, default=0)} runs)"
    )
    save_model(
        models, cat_maps, metrics,
        oof_preds=oof_preds,
        median_calibrator=calibrator,
        uncertainty_bundle=uncertainty,
        oof_state=oof_state,
    )

    # All three importance frames are CV-honest — computed on val folds
    # inside _cv_metrics during the same 5-fold CV that produced OOF preds.
    # No extra fits, no in-sample bias to disclaim.
    save_importance(importance_df)
    save_grouped_importance(grouped_importance_df)
    save_shap_importance(shap_importance_df)

    console.print(
        f"[green]Model saved.[/green] MAE={metrics['mae']:.0f} € · "
        f"MAPE={metrics['mape']:.1f}% · R²={metrics['r2']:.3f} · "
        f"n={metrics['n_samples']} · "
        f"importance rows={len(importance_df)} · "
        f"grouped rows={len(grouped_importance_df)} · "
        f"shap rows={len(shap_importance_df)}"
    )


@app.command(name="eval-model")
def eval_model(
    time_backtest: bool = typer.Option(
        False, "--time-backtest",
        help="Run rolling-window time-aware backtest (slow: retrains 4 models).",
    ),
    backtest_splits: int = typer.Option(
        5, "--splits", help="Number of folds for time backtest.",
    ),
    top_n_worst: int = typer.Option(
        20, "--top-n", help="Number of worst residuals to print.",
    ),
):
    """Print quality diagnostics for the saved price model.

    Reads ``data/price_model.joblib`` (no retraining) and reports:
      - global MAE/MAPE/R²/coverage on out-of-fold predictions
      - per-bucket slices (price tier, year, brand) so you can see *where*
        the model is wrong, not just the headline number
      - top-N listings with the largest absolute residual %
      - reliability curve: empirical 80% coverage by predicted-price decile

    With ``--time-backtest`` it also retrains on rolling windows (~30 min on
    5k listings) and persists the result to ``data/price_backtest.json``.
    """
    from src.storage.repository import get_listings_df
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.turnover import compute_turnover_stats
    from src.analytics.price_model import load_model
    from src.analytics.model_eval import (
        evaluate_oof, worst_residuals, reliability_curve,
        time_backtest as run_time_backtest, save_backtest,
    )
    from src.dashboard.data_loader import prepare_active_for_model

    saved = load_model(max_age_hours=14 * 24)
    if saved is None:
        console.print(
            "[red]No fresh model bundle found.[/red] "
            "Run [bold]train-model[/bold] first."
        )
        raise typer.Exit(1)
    _models, _maps, metrics, oof_preds, _calibrator, _uncertainty = saved

    if not oof_preds:
        console.print(
            "[yellow]Bundle has no oof_preds — likely trained with an older "
            "schema. Retrain to populate them.[/yellow]"
        )
        raise typer.Exit(1)

    init_db()
    session = get_session()
    listings = get_listings_df(session)
    session.close()
    if listings.empty:
        console.print("[red]No listings in DB.[/red]")
        raise typer.Exit(1)

    listings = enrich_listings(listings)
    from src.parser.llm_enrichment import merge_real_mileage
    listings = merge_real_mileage(listings)
    turnover = compute_turnover_stats(listings)
    # Match the training-side row set so eval_oof can join sold-row OOF
    # predictions back to the rows they were trained on.
    active = prepare_active_for_model(listings, turnover=turnover, include_sold=True)

    # --- Global ---
    report = evaluate_oof(active, oof_preds)
    g = report["global"]
    if g["n"] == 0:
        console.print(
            "[yellow]No overlap between active listings and bundled OOF preds. "
            "DB may have rotated since the model was trained.[/yellow]"
        )
        raise typer.Exit(1)

    console.print()
    console.print(f"[bold cyan]OOF diagnostics[/bold cyan] (n={g['n']:,})")
    console.print(
        f"  MAE: €{g['mae']:,.0f} · MAPE: {g['mape']:.1f}% · "
        f"R²: {g['r2']:.3f}"
    )
    console.print(
        f"  Coverage(80%): {g['coverage_80']:.1%} · "
        f"Bias: {g['bias_pct']:+.2f}%"
    )
    if g["n_inverted_band"]:
        console.print(
            f"  [red]⚠ {g['n_inverted_band']} inverted bands found "
            f"(should be 0 — bundle may be from before the crossing-repair fix)[/red]"
        )

    # --- Bucket tables ---
    def _print_bucket_table(title: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        t = Table(title=title, show_header=True, header_style="bold")
        t.add_column("Bucket")
        t.add_column("n", justify="right")
        t.add_column("MAE €", justify="right")
        t.add_column("MAPE %", justify="right")
        t.add_column("Bias %", justify="right")
        t.add_column("Cov 80%", justify="right")
        for _, r in df.iterrows():
            bias = r["bias_pct"]
            bias_color = "green" if abs(bias) < 2 else ("yellow" if abs(bias) < 5 else "red")
            cov = r["coverage_80"]
            cov_color = "green" if 0.75 <= cov <= 0.85 else "yellow"
            t.add_row(
                str(r["bucket"]),
                f"{int(r['n']):,}",
                f"{r['mae']:,.0f}",
                f"{r['mape']:.1f}",
                f"[{bias_color}]{bias:+.2f}[/{bias_color}]",
                f"[{cov_color}]{cov:.1%}[/{cov_color}]",
            )
        console.print(t)

    _print_bucket_table("By price bucket", report["by_price"])
    _print_bucket_table("By year bucket", report["by_year"])
    _print_bucket_table("By brand (top 10)", report["by_brand"])

    # --- Reliability curve ---
    rel = reliability_curve(active, oof_preds, n_bins=10)
    if not rel.empty:
        t = Table(title="Reliability curve (target 80% coverage per decile)",
                  show_header=True, header_style="bold")
        t.add_column("Pred range €")
        t.add_column("n", justify="right")
        t.add_column("Empirical cov", justify="right")
        t.add_column("Gap", justify="right")
        for _, r in rel.iterrows():
            gap = r["calibration_gap"]
            gap_color = "green" if abs(gap) < 0.05 else ("yellow" if abs(gap) < 0.10 else "red")
            t.add_row(
                f"{r['predicted_min']:,.0f} – {r['predicted_max']:,.0f}",
                f"{int(r['n']):,}",
                f"{r['empirical_coverage']:.1%}",
                f"[{gap_color}]{gap:+.3f}[/{gap_color}]",
            )
        console.print(t)

    # --- Worst residuals ---
    worst = worst_residuals(active, oof_preds, n=top_n_worst)
    if not worst.empty:
        t = Table(
            title=f"Top {top_n_worst} worst residuals (by |residual %|)",
            show_header=True, header_style="bold",
        )
        t.add_column("olx_id")
        t.add_column("Brand")
        t.add_column("Model")
        t.add_column("Year", justify="right")
        t.add_column("Price €", justify="right")
        t.add_column("Pred €", justify="right")
        t.add_column("Δ %", justify="right")
        t.add_column("In band")
        for _, r in worst.iterrows():
            pct = r["abs_residual_pct"]
            pct_color = "red" if pct > 50 else ("yellow" if pct > 25 else "white")
            sign = "−" if r["residual"] < 0 else "+"
            t.add_row(
                str(r.get("olx_id", "")),
                str(r.get("brand", "")),
                str(r.get("model", "")),
                f"{int(r['year']) if pd.notna(r.get('year')) else '–'}",
                f"{r['price_eur']:,.0f}",
                f"{r['oof_median']:,.0f}",
                f"[{pct_color}]{sign}{pct:.1f}[/{pct_color}]",
                "✓" if r.get("in_band") else "✗",
            )
        console.print(t)

    # --- Time backtest (opt-in, slow) ---
    if time_backtest:
        console.print()
        console.print("[bold]Running time-aware backtest...[/bold]")
        n_per_q = metrics.get("best_n_estimators_per_q") or {
            name: 400 for name in ("low", "median", "high")
        }
        bt = run_time_backtest(
            listings,
            n_splits=backtest_splits,
            n_estimators_per_q=n_per_q,
            # Apply the bundle's active CQR widening so backtest coverage
            # reflects the deployed model, not raw uncalibrated bands.
            conformal_q=float(metrics.get("conformal_q", 0.0)),
        )
        if bt.empty:
            console.print("[yellow]Backtest returned no folds — too little data.[/yellow]")
        else:
            t = Table(title="Time backtest (rolling window, train→next slice)",
                      show_header=True, header_style="bold")
            t.add_column("Fold", justify="right")
            t.add_column("Train until")
            t.add_column("Test from → to")
            t.add_column("n_train", justify="right")
            t.add_column("n_test", justify="right")
            t.add_column("MAE €", justify="right")
            t.add_column("MAPE %", justify="right")
            t.add_column("Bias %", justify="right")
            t.add_column("Cov 80%", justify="right")
            for _, r in bt.iterrows():
                t.add_row(
                    str(r["fold"]),
                    str(r["train_until"])[:10],
                    f"{str(r['test_from'])[:10]} → {str(r['test_to'])[:10]}",
                    f"{int(r['n_train']):,}",
                    f"{int(r['n_test']):,}",
                    f"{r['mae']:,.0f}",
                    f"{r['mape']:.1f}",
                    f"{r['bias_pct']:+.2f}",
                    f"{r['coverage_80']:.1%}",
                )
            console.print(t)
            save_backtest(bt)
            console.print(
                "[green]Backtest saved to data/price_backtest.json — "
                "uploaded to the latest-data release; nothing renders it "
                "yet.[/green]"
            )


def _load_predictions_for_model_consumers(active: "pd.DataFrame"):
    """Helper: get aligned price-model predictions for the active set.

    Returns a DataFrame with predicted_price / fair_price_low /
    fair_price_high indexed to ``active.index``, or None when no fresh
    price model bundle exists. Both ``train-anomaly`` and
    ``train-hazard`` need this because residual_pct + band_pct are
    their dominant features and they have to be aligned to the same
    index the trainer iterates.
    """
    from src.analytics.price_model import load_model as load_price_model
    from src.analytics.price_model import predict_prices

    saved = load_price_model(max_age_hours=14 * 24)
    if saved is None:
        return None
    models, cat_maps, metrics, oof_preds, calibrator, uncertainty = saved
    edges_raw = metrics.get("conformal_q_bucket_edges")
    bucket_edges = [tuple(e) for e in edges_raw] if edges_raw else None
    return predict_prices(
        models, cat_maps, active,
        conformal_q=metrics.get("conformal_q", 0.0),
        oof_preds=oof_preds,
        median_calibrator=calibrator,
        conformal_q_per_bucket=metrics.get("conformal_q_per_bucket"),
        conformal_q_bucket_edges=bucket_edges,
        uncertainty_bundle=uncertainty,
    )


@app.command("train-anomaly")
def train_anomaly():
    """Train IsolationForest anomaly model and save to
    ``data/anomaly_model.joblib``.

    Mirrors ``train-model``: runs after scrape+enrich, intended for CI
    so the dashboard always loads a fresh bundle. Pulls price-model
    predictions when available so residual_pct + band_pct enter the
    feature set; falls back to base features otherwise.
    """
    from src.storage.repository import get_listings_df
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.turnover import compute_turnover_stats
    from src.analytics.anomaly import save_model, train_anomaly_detector
    from src.dashboard.data_loader import prepare_active_for_model

    init_db()
    session = get_session()
    listings = get_listings_df(session)
    session.close()
    if listings.empty:
        console.print("[yellow]No listings in DB — nothing to train on.[/yellow]")
        raise typer.Exit(1)

    listings = enrich_listings(listings)
    from src.parser.llm_enrichment import merge_real_mileage
    listings = merge_real_mileage(listings)
    turnover = compute_turnover_stats(listings)
    active = prepare_active_for_model(listings, turnover=turnover, include_sold=True)

    predictions_df = _load_predictions_for_model_consumers(active)
    if predictions_df is None:
        console.print(
            "[yellow]No fresh price model — anomaly trains on base "
            "features only. Run train-model first to enable "
            "residual_pct / band_pct.[/yellow]"
        )

    bundle = train_anomaly_detector(active, predictions_df)
    if bundle is None:
        console.print(
            "[red]Training failed: insufficient data after NaN filter.[/red]"
        )
        raise typer.Exit(1)
    save_model(bundle)
    console.print(
        f"[green]Anomaly model saved.[/green] schema=v{bundle['schema_version']} · "
        f"contamination={bundle['contamination']} · "
        f"uses_predictions={bundle['uses_predictions']} · "
        f"n_samples={bundle['n_samples']}"
    )


@app.command("train-hazard")
def train_hazard(
    horizon_days: int = typer.Option(
        30, "--horizon", help="Sale-window horizon in days (default 30).",
    ),
):
    """Train per-listing hazard model (P(sold within horizon)) and
    save to ``data/hazard_model.joblib``.

    Mirrors ``train-model`` for the binary classifier. Pulls price-model
    predictions for residual_pct + band_pct features when available.
    """
    from src.storage.repository import get_listings_df
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.turnover import compute_turnover_stats
    from src.analytics.hazard import save_model, train_hazard_model
    from src.dashboard.data_loader import prepare_active_for_model

    init_db()
    session = get_session()
    listings = get_listings_df(session)
    session.close()
    if listings.empty:
        console.print("[yellow]No listings in DB — nothing to train on.[/yellow]")
        raise typer.Exit(1)

    listings = enrich_listings(listings)
    from src.parser.llm_enrichment import merge_real_mileage
    listings = merge_real_mileage(listings)
    turnover = compute_turnover_stats(listings)
    active = prepare_active_for_model(listings, turnover=turnover, include_sold=True)

    predictions_df = _load_predictions_for_model_consumers(active)
    if predictions_df is None:
        console.print(
            "[yellow]No fresh price model — hazard trains without "
            "residual_pct / band_pct features.[/yellow]"
        )

    bundle = train_hazard_model(
        active, predictions_df, horizon_days=horizon_days,
    )
    if bundle is None:
        console.print(
            "[red]Training failed: insufficient labeled data after "
            "censoring (active+young rows are dropped) and price-NaN "
            "filter.[/red]"
        )
        raise typer.Exit(1)
    save_model(bundle)
    m = bundle["metrics"]
    console.print(
        f"[green]Hazard model saved.[/green] schema=v{bundle['schema_version']} · "
        f"horizon={bundle['horizon_days']}d · AUC={m['auc']:.3f} · "
        f"logloss={m['logloss']:.3f} · split={m['split_mode']} · "
        f"n_train={m['n_train']} · n_val={m['n_val']} · "
        f"censored={m['n_dropped_censored']}"
    )


@app.command()
def init():
    """Initialize database (create tables)."""
    init_db()
    console.print("[green]Database initialized.[/green]")






@app.command("hash-photos")
def hash_photos(
    limit: int = typer.Option(5000, help="Max photos to hash in this run"),
    workers: int = typer.Option(8, help="Parallel thumbnail downloads"),
    active_only: bool = typer.Option(True, help="Hash photos of live listings first"),
):
    """Fill in perceptual hashes for stored photos that have none.

    Split off from the scrape on purpose: recording a gallery costs no request
    because both platforms hand it over in payloads we already fetch, but
    hashing it costs one thumbnail download per photo. Keeping that here makes
    it restartable and lets it run at whatever pace the CDN tolerates without
    ever holding up a scrape.
    """
    from concurrent.futures import ThreadPoolExecutor

    from src.models.listing import Listing
    from src.models.photo import ListingPhoto
    from src.parser.photo_hash import _utcnow, fetch_hash

    init_db()
    session = get_session()

    q = session.query(ListingPhoto).filter(ListingPhoto.phash.is_(None))
    if active_only:
        live = session.query(Listing.olx_id).filter(Listing.is_active.is_(True))
        q = q.filter(ListingPhoto.olx_id.in_(live.scalar_subquery()))
    rows = q.order_by(ListingPhoto.id.desc()).limit(limit).all()
    if not rows:
        console.print("[green]Nothing to hash.[/green]")
        return

    console.print(f"[bold]Hashing {len(rows)} photos[/bold] ({workers} workers)")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        hashes = list(ex.map(lambda r: fetch_hash(r.photo_id, r.url), rows))

    done = failed = 0
    now = _utcnow()
    for row, phash in zip(rows, hashes):
        if not phash:
            failed += 1
            continue
        row.phash = phash
        row.hashed_at = now
        row.url = None
        done += 1
    session.commit()
    session.close()
    console.print(f"[green]Hashed {done}[/green], failed {failed}")


if __name__ == "__main__":
    app()
