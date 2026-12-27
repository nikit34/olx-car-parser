#!/usr/bin/env python3
"""Precompute dashboard witnesses for the stlite static dashboard.

The browser-side dashboard (stlite on Cloudflare Pages) can't run the
LightGBM / sklearn inference pipeline that ``src.dashboard.data_loader.load_all``
fires on every cold start. This script runs that pipeline ONCE in CI
against the database, then serialises every artifact the dashboard
needs into ``data/dashboard/`` as parquet / JSON.

Outputs (uploaded to the ``latest-data`` GitHub Release by scrape-ci):

  listings.parquet              full enriched listings DataFrame
  history.parquet               aggregated daily market stats (trend charts)
  snapshots.parquet             per-listing price_snapshots (deal cards: "dropped €X")
  signals.parquet               compute_signals output — the deal feed
  predictions.parquet           per-olx_id predicted_price + bands
  contributions.parquet         long-form TreeSHAP deltas (olx_id, label, delta_eur)
  importance.parquet            feature importance
  grouped_importance.parquet    grouped feature importance
  shap_importance.parquet       SHAP-based feature importance
  turnover.parquet              compute_turnover_stats output
  portfolio.parquet             portfolio_deals (currently empty)
  unmatched.parquet             unmatched_listings
  brands_models.json            {brand: [model, ...]} for filter dropdowns
  manifest.json                 build timestamp + row counts + file sizes

Use:
    python scripts/build_dashboard_data.py
    python scripts/build_dashboard_data.py --out data/dashboard
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _model_quality(metrics: dict | None) -> dict | None:
    if not metrics:
        return None
    out: dict = {}
    for src, dst, nd in (("mae", "mae", 0), ("mape", "mape", 1), ("r2", "r2", 3),
                         ("coverage_80_calibrated", "cov", 3)):
        v = metrics.get(src)
        if v is None or not math.isfinite(float(v)):
            continue
        out[dst] = round(float(v), nd) if nd else int(round(float(v)))
    n = metrics.get("n_samples")
    if n:
        out["n"] = int(n)
    folds = metrics.get("cv_folds")
    if folds:
        out["folds"] = int(folds)
    ts = metrics.get("timestamp")
    if ts:
        out["ts"] = str(ts)[:10]
    return out if {"mae", "mape", "cov"} <= set(out) else None


def _to_parquet(df: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", compression_level=15, index=False)
    return path.stat().st_size


def _contributions_to_long(
    contributions: dict[str, dict],
) -> pd.DataFrame:
    """Flatten ``{olx_id: {baseline_eur, predicted_eur, deltas: [(label, eur), ...]}}``
    into a long-form table with one row per (olx_id, feature)."""
    rows: list[dict] = []
    for olx_id, payload in contributions.items():
        if not isinstance(payload, dict):
            continue
        baseline = payload.get("baseline_eur")
        predicted = payload.get("predicted_eur")
        for rank, item in enumerate(payload.get("deltas") or []):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            label, delta = item[0], item[1]
            rows.append({
                "olx_id": str(olx_id),
                "rank": rank,
                "feature_label": str(label),
                "delta_eur": float(delta) if delta is not None else None,
                "baseline_eur": float(baseline) if baseline is not None else None,
                "predicted_eur": float(predicted) if predicted is not None else None,
            })
    if not rows:
        return pd.DataFrame(columns=[
            "olx_id", "rank", "feature_label", "delta_eur",
            "baseline_eur", "predicted_eur",
        ])
    return pd.DataFrame(rows)


MODELS_RELEASE_URL = ("https://github.com/nikit34/olx-car-parser/releases/"
                      "download/latest-data/models.json")


DEDUP_STATS_FROM = "2026-10-04"

SEO_BLOB_CADENCE = os.environ.get("SEO_BLOB_CADENCE", "daily").strip().lower()


def _seo_blob_already_built_today(published: dict | None) -> bool:
    """True when models.json live was already rebuilt on the current UTC day.

    models.json is the whole indexable surface: /pt/preco, /pt/vender,
    /pt/liquidez, /pt/depreciacao, /pt/comparar, /pt/diesel-ou-gasolina and the
    sitemap lastmod of every one of those URLs. It is rebuilt on every scrape
    cron (11x/day), and ``_stamp_changes`` advances a model's ``u`` whenever the
    model's own numbers move. OLX inventory turns over continuously, so medians
    drift every few hours and 323 of 362 models carried today's date on
    2026-09-30 — a site where no URL is stable for a single day.

    Holding the public blob to one rebuild per UTC day makes ``u`` mean what
    ``lastmod`` claims: the day the numbers last actually changed. It does NOT
    falsify the stamp — on a skipped build the medians on the page are the ones
    that were published, so they genuinely did not change.

    ``hourly`` restores the old behaviour for a day of comparison.
    """
    if SEO_BLOB_CADENCE != "daily" or not isinstance(published, dict):
        return False
    stamp = str(published.get("built_at") or "")[:10]
    return bool(stamp) and stamp == time.strftime("%Y-%m-%d", time.gmtime())


def _one_per_car(listings: pd.DataFrame) -> pd.DataFrame:
    if time.strftime("%Y-%m-%d") < DEDUP_STATS_FROM or "duplicate_of" not in listings.columns:
        return listings
    return listings[listings["duplicate_of"].isna()]


PRE_HYSTERESIS_PUBLISHED = ("ford-ka", "citroen-c-elysee")
PRE_HYSTERESIS_UNTIL = "2026-10-15"


def _seed_pre_hysteresis(doc: dict | None) -> dict | None:
    """Treat as published the pages we served before the blob could record it.

    ``_published_page_set`` learns what was published from the previous blob, so
    anything that dropped out BEFORE that memory existed is invisible to it and
    has to re-clear the entry floor — even though the published rule keeps such
    a page down to the retirement floor. These two were live and ranking, still
    clear the retirement floor, and are locked out only by the ratchet. Inert
    after ``PRE_HYSTERESIS_UNTIL``, by which they have either re-earned the
    entry floor on their own or genuinely gone.
    """
    if time.strftime("%Y-%m-%d") > PRE_HYSTERESIS_UNTIL or not PRE_HYSTERESIS_PUBLISHED:
        return doc
    out = doc if isinstance(doc, dict) else {}
    models = out.setdefault("models", {})
    for slug in PRE_HYSTERESIS_PUBLISHED:
        models.setdefault(slug, {"yr": []})
    return out


def _published_models(out_dir: Path) -> dict | None:
    """The models.json currently live, so a published page can hold its address.

    The page set is a function of live inventory: a model or year-cell sitting on
    its sample floor drops out on a normal dip and takes an indexed, ranking URL
    with it. ``build_model_pages`` keeps such a page down to a lower retirement
    floor, and this is how it learns which pages those are. Prefers the copy this
    runner wrote last time; falls back to the Release asset the Worker serves.
    None means no hysteresis for this build, i.e. the old behaviour.
    """
    local = out_dir / "models.json"
    if local.exists():
        try:
            return _seed_pre_hysteresis(json.loads(local.read_text()))
        except (OSError, ValueError) as e:
            print(f"[build]   previous models.json unreadable ({e}); "
                  f"trying the Release", flush=True)
    try:
        import urllib.request
        with urllib.request.urlopen(MODELS_RELEASE_URL, timeout=30) as r:
            return _seed_pre_hysteresis(json.loads(r.read().decode("utf-8")))
    except Exception as e:
        print(f"[build]   no previous models.json ({e}); publishing without "
              f"hysteresis, pages on the sample floor may drop out", flush=True)
        return _seed_pre_hysteresis(None)


def _write_shards(out_dir: Path, valuations: dict, sizes: dict) -> None:
    from src.analytics.valuations import car_shards, year_car_shards

    for prefix, shards in (("yearcars", year_car_shards(valuations)), ("cars", car_shards(valuations))):
        for i, shard in enumerate(shards):
            path = out_dir / f"{prefix}_{i:02d}.json"
            path.write_text(json.dumps(shard, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            sizes[path.name] = path.stat().st_size
        largest = max(sizes[f"{prefix}_{i:02d}.json"] for i in range(len(shards)))
        print(f"[build]   {prefix}: {len(shards)} shards, largest {largest / 1e3:.0f} KB", flush=True)


def _build(db_url: str | None, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # One build timestamp reused by the manifest AND models.json (the public
    # "preços atualizados em …" freshness signal the Worker renders).
    built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Import here so the ``--help`` path doesn't pay the cost of loading
    # the whole analytics stack (LightGBM, sklearn, etc.).
    from src.storage.database import init_db, get_session
    from src.storage.repository import (
        get_import_listings_df, get_listings_df, get_price_history_df,
        get_price_snapshots_df, get_relist_events_df,
        get_unmatched_df, get_portfolio_df,
    )
    from src.analytics.computed_columns import enrich_listings
    from src.analytics.text_signals import TEXT_SIGNAL_COLUMNS, add_text_signals
    from src.analytics.turnover import compute_turnover_stats
    from src.analytics.liquidity import build_liquidity, page_records, sell_speed_frame
    from src.analytics.valuations import build_valuations
    from src.analytics.import_deal import build_import_pages
    from src.analytics.model_pages import build_model_pages
    from src.analytics.price_model import load_model, value_configs
    from src.dashboard.data_loader import compute_signals

    print("[build] loading DB", flush=True)
    init_db(db_url)
    session = get_session()

    t0 = time.perf_counter()
    listings = get_listings_df(session)
    history = get_price_history_df(session)
    print(f"[build]   listings: {len(listings):>6}  history: {len(history):>6}  "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    if listings.empty:
        raise SystemExit("DB has no listings — nothing to build")

    listings = enrich_listings(listings)

    # Sanity-gate the LLM mileage read against the structured attribute
    # before letting it override (absolute cap + 10× relative gate). Without
    # the relative gate, pre-2026-05-11 dirty-title rows like JltT9 (price
    # leaked as mileage: 9000 vs the real 355000) would render as 9 km on
    # the deal card.
    from src.parser.llm_enrichment import merge_real_mileage
    listings = merge_real_mileage(listings)

    t0 = time.perf_counter()
    turnover = compute_turnover_stats(listings)
    print(f"[build]   turnover stats: {len(turnover):>6}  "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    t0 = time.perf_counter()
    (
        signals, importance, grouped_importance, predictions,
        contributions, shap_importance,
    ) = compute_signals(listings, history, turnover=turnover)
    print(f"[build]   compute_signals: signals={len(signals):>5}  "
          f"predictions={len(predictions):>5}  contributions={len(contributions):>5}  "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    # Per-listing price snapshots — pages 2/3 query with since_days=365
    # and the deal-card "dropped €X" widget reads it via since_days=120.
    # 530k rows fit in ~5 MB zstd parquet — small enough to ship the full
    # year and let the browser filter, beats shipping multiple windows.
    snapshots = get_price_snapshots_df(session, since_days=365)
    # Two lossless passes that together cut this witness from 22.96 MiB to
    # 8.24 MiB on the 2.09M-row year window — it was the next file due to hit
    # Cloudflare's 25 MiB asset cap, which is what broke deploys on 08-24.
    #
    # Sorting groups each listing's history together, so the repeated brand /
    # model / generation values and the near-adjacent timestamps compress as
    # runs instead of as noise (-37% on its own). Flooring to the second drops
    # microseconds that only record when the scraper happened to write the row
    # (another -27pp). No consumer depends on row order or on sub-second
    # precision: they all group by week or by segment.
    if not snapshots.empty:
        for _col in ("scraped_at", "deactivated_at"):
            if _col in snapshots.columns:
                snapshots[_col] = pd.to_datetime(
                    snapshots[_col], errors="coerce").dt.floor("s")
        _sort_by = [c for c in ("olx_id", "scraped_at") if c in snapshots.columns]
        if _sort_by:
            snapshots = snapshots.sort_values(_sort_by).reset_index(drop=True)
    portfolio = get_portfolio_df(session)
    unmatched = get_unmatched_df(session)

    # The filter dropdowns are built from whatever spellings the sellers used, so
    # "SEAT" and "Seat" arrived as two separate brands with two partial model
    # lists — picking either one analysed half the sample. Canonicalise the brand
    # and fold model spellings that differ only by case or accent ("MiTo"/"Mito",
    # "C-MAX"/"C-Max"), keeping the spelling that appears most often.
    from src.analytics.model_pages import slugify as _slugify
    from src.parser.brand_normalize import normalize_brand as _norm_brand

    brands_models: dict[str, list[str]] = {}
    _pairs = listings[["brand", "model"]].dropna()
    if not _pairs.empty:
        _pairs = _pairs.assign(
            _b=_pairs["brand"].astype(str).map(_norm_brand),
            _m=_pairs["model"].astype(str),
        )
        _counts = _pairs.groupby(["_b", "_m"]).size()
        _best: dict[tuple[str, str], tuple[int, str]] = {}
        for (_b, _m), _n in _counts.items():
            _key = (_b, _slugify(_m))
            if _key[1] and (_key not in _best or _n > _best[_key][0]):
                _best[_key] = (int(_n), _m)
        for (_b, _), (_, _m) in sorted(_best.items()):
            brands_models.setdefault(_b, []).append(_m)
        for _b in brands_models:
            brands_models[_b] = sorted(set(brands_models[_b]))

    contributions_df = _contributions_to_long(contributions)

    sizes: dict[str, int] = {}
    # The witness ships without the raw prose. ``description`` was 57% of the
    # file (15.75 MB zstd of 27.6 MB) and pushed it past Cloudflare's 25 MiB
    # per-asset cap, breaking every Worker deploy from 2026-08-24. Nothing
    # renders it: the three consumers that scanned it (ISV import flags,
    # condition-NLP faults, salvage hard block) read the precomputed columns
    # instead. Dropped only on the way to parquet — build_valuations and
    # build_model_pages below still get the full frame.
    #
    # The scans cost ~26 s over the full corpus (47 MB of text, four regexes),
    # which is why they run here and not in enrich_listings: every CLI command
    # calls that, and none of them need the columns — they still hold the prose
    # and scan it inline.
    # Scans mutate ``listings`` in place (four narrow columns, harmless to the
    # valuations/model-pages consumers below) rather than copying a 100k×90
    # frame — the scrape host has 8 GB. The drop is copy-on-write cheap.
    listings = add_text_signals(listings)
    listings_witness = listings.drop(columns=["description"], errors="ignore")
    missing_signals = [c for c in TEXT_SIGNAL_COLUMNS if c not in listings_witness.columns]
    if missing_signals:
        raise SystemExit(
            "text-signal columns missing from the witness — the browser would "
            f"silently lose these scans: {', '.join(missing_signals)}"
        )
    sizes["listings.parquet"] = _to_parquet(listings_witness, out_dir / "listings.parquet")
    sizes["history.parquet"] = _to_parquet(history, out_dir / "history.parquet")
    sizes["snapshots.parquet"] = _to_parquet(snapshots, out_dir / "snapshots.parquet")
    sizes["signals.parquet"] = _to_parquet(signals, out_dir / "signals.parquet")
    sizes["predictions.parquet"] = _to_parquet(predictions, out_dir / "predictions.parquet")
    sizes["contributions.parquet"] = _to_parquet(contributions_df, out_dir / "contributions.parquet")
    sizes["importance.parquet"] = _to_parquet(importance, out_dir / "importance.parquet")
    sizes["grouped_importance.parquet"] = _to_parquet(grouped_importance, out_dir / "grouped_importance.parquet")
    sizes["shap_importance.parquet"] = _to_parquet(shap_importance, out_dir / "shap_importance.parquet")
    sizes["turnover.parquet"] = _to_parquet(turnover, out_dir / "turnover.parquet")
    sizes["portfolio.parquet"] = _to_parquet(portfolio, out_dir / "portfolio.parquet")
    sizes["unmatched.parquet"] = _to_parquet(unmatched, out_dir / "unmatched.parquet")

    # Asset-size guard. Cloudflare refuses any single static asset over 25 MiB,
    # and the failure surfaces as a red Workers build with no hint that data
    # size is the cause — production sat on stale code for a day and a half in
    # August before anyone connected the two. Warn with room to act, fail
    # before the deploy does.
    _CF_ASSET_LIMIT = 25 * 1024 * 1024
    _WARN_AT = int(_CF_ASSET_LIMIT * 0.8)
    _oversized = []
    for _name, _bytes in sorted(sizes.items(), key=lambda kv: -kv[1]):
        if _bytes > _CF_ASSET_LIMIT:
            _oversized.append(f"{_name} ({_bytes / 1048576:.1f} MiB)")
        elif _bytes > _WARN_AT:
            print(f"::warning::{_name} is {_bytes / 1048576:.1f} MiB — approaching "
                  f"Cloudflare's 25 MiB per-asset limit; the Worker deploy fails "
                  f"outright once it crosses.", flush=True)
    if _oversized:
        raise SystemExit(
            "witness over Cloudflare's 25 MiB asset limit: " + ", ".join(_oversized)
            + " — the Worker deploy would fail and production would keep serving "
              "the previous build."
        )

    brands_path = out_dir / "brands_models.json"
    brands_path.write_text(json.dumps(brands_models, ensure_ascii=False))
    sizes["brands_models.json"] = brands_path.stat().st_size

    # valuations.json — the public "value any listing" lookup (Tier-2), fetched
    # by the Worker's /avaliar paste-a-link tool. Active+priced listings only;
    # ~0.9 MB gzipped for ~18k cars. Uploaded to the Release by the existing
    # ``data/dashboard/*.json`` glob in scrape-ci (no workflow change needed).
    _relisted = set()
    _rel = pd.DataFrame()
    try:
        _rel = get_relist_events_df(session)
        if not _rel.empty:
            _relisted = set(_rel["original_olx_id"].astype(str))
    except Exception as e:
        print(f"[build]   relist events unavailable ({e}) — liquidity ships without them",
              flush=True)
    _published = _published_models(out_dir)
    _skip_seo_blob = _seo_blob_already_built_today(_published)
    if _skip_seo_blob:
        print(f"[build]   models.json already published for "
              f"{str((_published or {}).get('built_at'))[:10]} UTC — keeping it "
              f"(SEO_BLOB_CADENCE={SEO_BLOB_CADENCE}); public prices carry "
              f"yesterday's medians until the next UTC day", flush=True)
    liquidity = build_liquidity(_one_per_car(listings), relisted=_relisted, pairs=_rel)
    liq_pages = page_records(liquidity, published=_published)
    sell_speed = sell_speed_frame(liquidity)
    print(f"[build]   liquidity: {len(liquidity.get('models', {})):>6} models  "
          f"({len(liq_pages)} deep enough for a page)", flush=True)
    from src.analytics.negotiation import (age_conditional_norms, merge_age_cells,
                                           price_band_norms)
    from src.analytics.outcomes import build_outcomes
    _outcomes = build_outcomes(listings, snapshots, _rel)
    _norms = merge_age_cells(price_band_norms(_outcomes),
                             age_conditional_norms(_outcomes))
    print(f"[build]   negotiation norms: {len(_norms)} price bands over "
          f"{len(_outcomes):,} cars, "
          f"{sum(len(b.get('ag', [])) for b in _norms)} age cells", flush=True)
    valuations = build_valuations(listings, predictions, sell_speed,
                                  snapshots=snapshots, pairs=_rel)
    val_path = out_dir / "valuations.json"
    # allow_nan=False: a non-finite value (pandas NaN leaking through) emits the
    # literal `NaN`, which is valid for Python's json.load but breaks the Worker's
    # JSON.parse. Fail LOUDLY and skip the file rather than ship an unparseable
    # blob (or crash the other witnesses).
    try:
        blob = json.dumps(valuations, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        val_path.write_text(blob)
        sizes["valuations.json"] = val_path.stat().st_size
        print(f"[build]   valuations: {len(valuations.get('cars', {})):>6} cars  "
              f"({sizes['valuations.json']/1e6:.2f} MB)", flush=True)
        _write_shards(out_dir, valuations, sizes)
    except ValueError as e:
        print(f"[build]   valuations.json SKIPPED — non-finite value leaked: {e}", flush=True)

    from src.analytics.archive import archive_shards, build_archive
    try:
        _arc = build_archive(listings, snapshots)
        _arc_rows = sum(len(r) for y in _arc["m"].values() for r in y.values())
        _arc_shards = archive_shards(_arc, built_at)
        for i, shard in enumerate(_arc_shards):
            shard_path = out_dir / f"archive_{i:02d}.json"
            shard_path.write_text(json.dumps(shard, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            sizes[shard_path.name] = shard_path.stat().st_size
        print(f"[build]   archive: {_arc_rows:>6} listings over {len(_arc['m'])} models, "
              f"{len(_arc_shards)} shards, largest "
              f"{max(sizes[f'archive_{i:02d}.json'] for i in range(len(_arc_shards)))/1e3:.0f} KB",
              flush=True)
    except Exception as e:
        print(f"[build]   archive SKIPPED — {type(e).__name__}: {e}", flush=True)
        _arc = None

    from src.analytics.market_year import MARKET_YEAR, build_market_year
    try:
        _my = build_market_year(_arc, MARKET_YEAR, built_at) if _arc else None
        if _my:
            _my["built_at"] = built_at
            my_path = out_dir / f"market_year_{MARKET_YEAR}.json"
            my_path.write_text(json.dumps(_my, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            sizes[my_path.name] = my_path.stat().st_size
            print(f"[build]   market year {MARKET_YEAR}: {_my['ads']} ads to {_my['d1']}", flush=True)
    except Exception as e:
        print(f"[build]   market year SKIPPED — {type(e).__name__}: {e}", flush=True)

    # models.json — evergreen per-model SEO pages (Tier-3): /preco/{slug}, /precos,
    # /sitemap.xml. Asking-price quantiles per model + per year, PLUS the model's
    # fair-value band (gl/gm/gh) wherever it clears the cheap-tail/ceiling guards.
    # ~50 KB gzipped for ~264 models. Same Release glob upload + allow_nan guard.
    #
    # The GBM valuator runs host-side here (LightGBM can't run in the Worker /
    # Pyodide). One shared bundle load feeds one batched value_configs call over
    # ~2k synthetic model/year configs. If no fresh model, pages ship asking-only.
    _loaded = load_model(max_age_hours=14 * 24)
    _valuator = None
    if _loaded is not None:
        _m, _cm, _mt, _of, _cal, _unc = _loaded
        _bundle = {"models": _m, "cat_maps": _cm, "metrics": _mt,
                   "median_calibrator": _cal, "uncertainty_bundle": _unc}
        _valuator = lambda cfg: value_configs(cfg, bundle=_bundle)  # noqa: E731
    else:
        print("[build]   model pages: no fresh price model — shipping asking-only", flush=True)
    model_pages = build_model_pages(_one_per_car(listings), sell_speed, valuator=_valuator,
                                    liquidity=liq_pages,
                                    published=_published)
    if liquidity.get("market"):
        model_pages["lqm"] = liquidity["market"]
    if _norms:
        model_pages["ngc"] = _norms
    _acc, _accepted_preds = _accuracy_on_accepted_prices(listings, _outcomes)
    if _acc:
        model_pages["acc"] = _acc
        print(f"[build]   published error: {len(_acc)} price bands, "
              f"{sum(b['n'] for b in _acc):,} cars that left at their ask", flush=True)
    _imf = _import_effect(listings, _outcomes, _accepted_preds)
    if _imf:
        model_pages["imf"] = _imf
        _s30 = _imf.get("s30")
        if _s30:
            print(f"[build]   import flag: {_s30['v']:+.1f} pp of 30-day sales "
                  f"[{_s30['lo']:+.1f}, {_s30['hi']:+.1f}] over {_s30['cells']} "
                  f"matched cells", flush=True)
    model_pages["built_at"] = built_at   # freshness signal the Worker renders ("atualizado em")
    _mq = _model_quality(_mt if _loaded is not None else None)
    if _mq:
        model_pages["mq"] = _mq
    _n_models = len(model_pages.get("models", {}))
    _n_gbm = sum(1 for r in model_pages.get("models", {}).values() if "gm" in r)
    _n_facets = sum(len(r.get(k, [])) for r in model_pages.get("models", {}).values()
                    for k in ("fx", "tx", "dt"))
    _n_duel = sum(1 for r in model_pages.get("models", {}).values() if "dg" in r)
    models_path = out_dir / "models.json"
    if _skip_seo_blob:
        print(f"[build]   models.json SKIPPED — SEO_BLOB_CADENCE={SEO_BLOB_CADENCE} "
              f"and today's blob is already live; not overwriting a stable set",
              flush=True)
        # Drop the stale local copy so this run's upload glob does not re-clobber
        # the Release asset with identical bytes. Re-uploading would bump the
        # asset's updated_at every 4h while its content stands still, and
        # audit_release.stale_assets would then never notice a pipeline that had
        # actually stopped. The next build reads `published` from the Release
        # instead — the fallback path _published_models already handles.
        try:
            models_path.unlink()
            print("[build]   removed the stale local models.json so the upload "
                  "leaves the asset's timestamp alone", flush=True)
        except OSError as e:
            print(f"[build]   could not remove the local models.json ({e}); the "
                  f"upload may re-clobber an unchanged asset", flush=True)
    # Collapse guard: refuse to overwrite a healthy blob with a gutted one (a
    # data/query regression that halves the corpus would silently 404 hundreds of
    # SEO pages). <50 = catastrophic → skip the write, keep the live Release asset.
    elif _n_models < 50:
        print(f"[build]   models.json SKIPPED — collapsed to {_n_models} models (<50); "
              f"keeping the previously published blob", flush=True)
    else:
        if _n_models < 200:
            print(f"[build]   ⚠ models.json has {_n_models} models (<200, usual ~264) — "
                  f"check the corpus/query", flush=True)
        try:
            mblob = json.dumps(model_pages, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            models_path.write_text(mblob)
            sizes["models.json"] = models_path.stat().st_size
            print(f"[build]   model pages: {_n_models:>6} models  ({_n_gbm} with GBM band)  "
                  f"{_n_facets} facet cells, {_n_duel} fuel-retention fits  "
                  f"({sizes['models.json']/1e3:.0f} KB)", flush=True)
        except ValueError as e:
            print(f"[build]   models.json SKIPPED — non-finite value leaked: {e}", flush=True)

    import_doc = build_import_pages(listings, get_import_listings_df(session))
    import_doc["built_at"] = built_at
    _n_import = len(import_doc.get("models", {}))
    if _n_import:
        import_path = out_dir / "import.json"
        try:
            iblob = json.dumps(import_doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            import_path.write_text(iblob)
            sizes["import.json"] = import_path.stat().st_size
            print(f"[build]   import pages: {_n_import:>6} models  "
                  f"({sizes['import.json']/1e3:.0f} KB)", flush=True)
        except ValueError as e:
            print(f"[build]   import.json SKIPPED — non-finite value leaked: {e}", flush=True)
    else:
        print("[build]   import pages: no model has both sides of a year yet — "
              "run scripts/crawl_autoscout.py", flush=True)

    manifest = {
        "built_at": built_at,
        "rows": {
            "listings": len(listings),
            "history": len(history),
            "snapshots": len(snapshots),
            "signals": len(signals),
            "predictions": len(predictions),
            "contributions": len(contributions_df),
            "turnover": len(turnover),
            "portfolio": len(portfolio),
            "unmatched": len(unmatched),
            "valuations": len(valuations.get("cars", {})),
            "model_pages": len(model_pages.get("models", {})),
        },
        "files_bytes": sizes,
        "total_bytes": sum(sizes.values()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    total_mb = manifest["total_bytes"] / 1e6
    print(f"[build] DONE — {total_mb:.2f} MB across {len(sizes)} files", flush=True)
    for name, sz in sorted(sizes.items(), key=lambda kv: -kv[1]):
        print(f"           {sz/1e6:>6.2f} MB  {name}")
    return manifest


def _import_effect(listings, outcomes, predictions):
    """Matched import-vs-national gaps for the methodology page, or None."""
    from src.analytics.import_effect import import_effect

    try:
        return import_effect(listings, outcomes, predictions)
    except Exception as exc:  # noqa: BLE001
        print(f"[build]   import effect skipped: {exc}", flush=True)
        return None


def _accuracy_on_accepted_prices(listings, outcomes) -> tuple[list[dict], dict]:
    """Model error per price band, scored on the cars the market took at the ask.

    Predictions come from the bundle's out-of-fold CV wherever the row was in
    training, so the published number is not the model grading its own memory.
    Returns [] when the bundle is missing — the page then shows no table rather
    than a number nobody can stand behind.
    """
    from src.analytics.accuracy import accepted_price_rows, accuracy_by_band
    from src.analytics.price_model import load_model, predict_prices

    rows = accepted_price_rows(outcomes)
    if rows.empty:
        return [], {}
    saved = load_model(max_age_hours=14 * 24)
    if saved is None:
        print("[build]   no model bundle — published error skipped", flush=True)
        return [], {}
    models, cat_maps, _metrics, oof, calibrator, uncertainty = saved
    ads = listings[listings["olx_id"].astype(str).isin(set(rows["car_id"].astype(str)))]
    ads = ads.drop_duplicates("olx_id").reset_index(drop=True)
    if ads.empty:
        return [], {}
    preds = predict_prices(models, cat_maps, ads, oof_preds=oof,
                           median_calibrator=calibrator,
                           uncertainty_bundle=uncertainty)
    by_id = dict(zip(ads["olx_id"].astype(str),
                     preds["predicted_price"].reindex(ads.index).values))
    return accuracy_by_band(outcomes, by_id), by_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--db", default=None,
        help="Engine URL (default: OLX_DB_URL)",
    )
    ap.add_argument(
        "--out", type=Path,
        default=REPO_ROOT / "data" / "dashboard",
        help="Output directory for parquet/json artifacts (default: data/dashboard)",
    )
    args = ap.parse_args()
    _build(args.db, args.out)


if __name__ == "__main__":
    main()
