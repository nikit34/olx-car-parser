"""Load data from the configured database, or from precomputed release witnesses."""

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# Read-time mileage sanity ceiling — mirrors the write-time cap in
# :func:`src.parser.llm_enrichment.correct_listing_data`. Any odometer above
# this is a parse error in the LLM's km extraction (the loudest 2026-05-02
# case was Honda Civic JmuYR at 278_000_000 km, "278 mil km" mis-read).
_SANITY_MAX_MILEAGE_KM = 1_000_000


def _fuel_group(value) -> str:
    """Coarse fuel-type bucket used for filtering and chart legends.

    Lives here (not in app.py) so the multipage dashboard's segment-detail
    and market-trend pages can reuse the exact same canonicalisation as
    the deal feed without re-importing the Streamlit entrypoint.
    """
    import pandas as _pd
    if value is None or (isinstance(value, float) and _pd.isna(value)) or str(value).strip() == "":
        return "Unknown"
    fl = str(value).lower()
    if "diesel" in fl:
        return "Diesel"
    if "eléctric" in fl or "elétric" in fl or "electr" in fl:
        return "Electric"
    if "plug" in fl:
        return "Plug-in Hybrid"
    if "híbrido" in fl or "hybrid" in fl:
        return "Hybrid"
    if "gpl" in fl or "lpg" in fl:
        return "GPL"
    return "Petrol"

# Repair-cost heuristic for ``damage_severity == 2`` listings (needs repair
# OR accident history). We don't block these — they can still be flippable
# if the asking price is far enough below the GB-predicted "clean" price to
# absorb the bodywork / mechanical work on top. Without a parts/labor
# database the only honest approach is a percentage of the predicted clean
# price, with a higher pct + floor when ``mechanical_condition == "poor"``
# (engine / gearbox work runs much wider than panel paint). The 2026-05-02
# audit Citroën C5 8Q0kOc — starter + EGR + MAF + water leak stacked up to
# €2.5–4k easily, so the "poor" branch needs to be conservative.
_REPAIR_COST_PCT_DEFAULT = 0.12
_REPAIR_COST_PCT_POOR = 0.18
_REPAIR_COST_FLOOR_DEFAULT = 1000.0
_REPAIR_COST_FLOOR_POOR = 1500.0

# Deal-quality gates. The flip_score ranking used to be dominated by
# cheap / end-of-life cars: the metric is relative (% under predicted) and
# the cheap segment has huge relative price dispersion + concentrates
# salvage stock the price model can't price (a €700 dead Mazda 6 gets
# predicted €3.5k because the features don't encode "engine gone"). The
# 2026-06-03 audit on signals.parquet measured price↔flip_score Spearman
# −0.52 and a published feed that was 93% sub-€3k. Three gates fix it
# (simulated 2396→194 deals, median €1.1k→€11.6k):
#   1. BAND_PCT hard gate — when the CQR [low,high] band is wide relative
#      to its own median the model is saying "I don't know"; drop instead
#      of merely down-weighting (the old band_confidence_mult=0.4 was too
#      soft to overcome a 35% raw discount).
#   2. UNDERVALUATION cap — the band misses *confidently-wrong* floor
#      predictions (€700→€3.5k carries a tight band); no genuine private
#      sale is 60%+ under fair value, so treat it as a model artefact.
#   3. NET-€ floor after fees — economic sanity; nearly redundant after (1)
#      but kills thin-margin survivors. Fee = decision.py default
#      (150 flat + 1.30/day × 45-day default hold ≈ 208).
_FLIP_BAND_PCT_MAX = 0.40
_FLIP_UNDERVALUATION_PCT_MAX = 60.0
_FLIP_FEES_EUR = 210.0
_FLIP_NET_EUR_MIN = 500.0


def _estimate_repair_cost(
    severity: int | None,
    mech_condition: str | None,
    predicted_price: float,
) -> float:
    """Heuristic repair cost (€) for damage-severity-2 listings.

    Returns 0 for pristine / normal-wear / unknown-severity rows so the
    caller can subtract unconditionally. Severity 3 is hard-blocked
    upstream; if it ever reaches here we return ``predicted_price`` so any
    profit calc collapses to <=0 and the listing drops out.
    """
    if severity is None or severity < 2:
        return 0.0
    if severity >= 3:
        return predicted_price
    poor = isinstance(mech_condition, str) and mech_condition.strip().lower() == "poor"
    pct = _REPAIR_COST_PCT_POOR if poor else _REPAIR_COST_PCT_DEFAULT
    floor = _REPAIR_COST_FLOOR_POOR if poor else _REPAIR_COST_FLOOR_DEFAULT
    return max(predicted_price * pct, floor)


_CHECK_INTERVAL_SECONDS = 2 * 3600  # check for new release every 2 hours


def _github_token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok
    try:
        import streamlit as st
        return st.secrets.get("GITHUB_TOKEN")
    except Exception:
        return None


_LAST_RELEASE_ERROR: str | None = None


def get_last_release_error() -> str | None:
    """Surface the most recent release-fetch failure to the empty-state UI.

    Without this the dashboard says "No data yet" with zero hint why —
    rate limit, network, missing release, etc. all look identical to the
    user."""
    return _LAST_RELEASE_ERROR


def _list_release_assets(repo: str) -> dict[str, dict] | None:
    """Return {asset_name: asset_dict} for the latest-data release.

    On failure stamps ``_LAST_RELEASE_ERROR`` with a human-readable
    reason (HTTP status / exception class) so the empty-state banner
    can explain what's going on.
    """
    global _LAST_RELEASE_ERROR
    import httpx

    api_url = f"https://api.github.com/repos/{repo}/releases/tags/latest-data"
    headers = {"Accept": "application/vnd.github+json"}
    token = _github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = httpx.get(api_url, headers=headers, timeout=10)
        if resp.status_code != 200:
            hint = ""
            if resp.status_code in (403, 429):
                hint = (
                    " (likely rate-limited — set GITHUB_TOKEN in env or "
                    "Streamlit secrets to lift the 60-req/hour cap)"
                )
            _LAST_RELEASE_ERROR = (
                f"GitHub API returned HTTP {resp.status_code} for "
                f"releases/tags/latest-data{hint}"
            )
            return None
        _LAST_RELEASE_ERROR = None
        return {a["name"]: a for a in resp.json().get("assets", [])}
    except Exception as e:
        _LAST_RELEASE_ERROR = f"GitHub API call failed: {type(e).__name__}: {e}"
        return None


def _public_download_url(repo: str, asset_name: str) -> str:
    """CDN-backed direct URL for a public release asset.

    Bypasses the GitHub API rate limit entirely — works even when
    ``_list_release_assets`` returned None due to a 403/429. Costs us
    the ``updated_at`` comparison (we always download on this path),
    but on a fresh cold-start the local file doesn't exist anyway so
    the comparison wouldn't have skipped the download.
    """
    return f"https://github.com/{repo}/releases/download/latest-data/{asset_name}"


def _asset_url_if_newer(asset: dict, local_path: Path) -> str | None:
    """Return the asset API URL if remote is newer than local_path (or local is missing)."""
    from datetime import datetime, timezone
    remote_dt = datetime.fromisoformat(asset["updated_at"].replace("Z", "+00:00"))
    if local_path.exists():
        local_dt = datetime.fromtimestamp(local_path.stat().st_mtime, tz=timezone.utc)
        if remote_dt <= local_dt:
            return None
    # Use API URL (not browser_download_url) — required to auth private-repo assets.
    return asset["url"]


def _download_asset(url: str, dest: Path) -> bool:
    import httpx

    headers = {"Accept": "application/octet-stream"}
    token = _github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=60)
        if resp.status_code == 200:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(resp.content)
            print(f"Downloaded {dest.name} from release ({len(resp.content)} bytes)")
            return True
    except Exception as e:
        print(f"Warning: could not download {dest.name} from release: {e}")
    return False


# Marker file we touch after every successful release-asset sync. The TTL
# gate reads this rather than any synced file's mtime, so a half-written
# artefact can't shadow the real release for the whole window.
_RELEASE_CHECK_MARKER = PROJECT_ROOT / "data" / ".last_release_check"


def _database_is_configured() -> bool:
    """Whether an engine URL exists at all — reachability is the caller's."""
    from src.storage.database import DatabaseNotConfigured, resolve_db_url

    try:
        resolve_db_url()
        return True
    except DatabaseNotConfigured:
        return False


def _force_next_check():
    """Invalidate the local dashboard-data cache so the next fetch hits CDN.

    Browser path: ``_load_witness`` always prefers a local file when it
    exists. Removing the manifest forces the witnesses to be refetched
    on next call (since ``dashboard_data_signature`` falls through to
    the CDN once the local manifest is gone).
    """
    if _RELEASE_CHECK_MARKER.exists():
        try:
            _RELEASE_CHECK_MARKER.unlink()
        except OSError:
            pass
    local_manifest = DASHBOARD_DATA_DIR / "manifest.json"
    if local_manifest.exists():
        try:
            local_manifest.unlink()
        except OSError:
            pass


def reboot_dashboard():
    """Closest user-code equivalent of Streamlit's "Reboot app".

    Drops the local-witness cache and clears Streamlit's @cache_data /
    @cache_resource so the next rerun re-fetches the latest-data release.
    """
    import streamlit as st

    global _LAST_RELEASE_ERROR
    _force_next_check()
    _LAST_RELEASE_ERROR = None
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()


# Metrics are shipped to the data release by CI (see
# .github/workflows/scrape.yml `train-model` step). The dashboard never
# trains locally; it just consumes what the pipeline produced. Neither the
# database nor the model bundles are in the release — they live only on the
# scrape host, which is also the only thing that reads them.
_MODEL_PATH = PROJECT_ROOT / "data" / "price_model.joblib"
_METRICS_PATH = PROJECT_ROOT / "data" / "price_metrics.json"
_IMPORTANCE_PATH = PROJECT_ROOT / "data" / "price_importance.json"
_GROUPED_IMPORTANCE_PATH = PROJECT_ROOT / "data" / "price_grouped_importance.json"
_SHAP_IMPORTANCE_PATH = PROJECT_ROOT / "data" / "price_shap_importance.json"

_RELEASE_ASSETS: tuple[tuple[str, Path], ...] = (
    ("price_metrics.json", _METRICS_PATH),
    ("price_importance.json", _IMPORTANCE_PATH),
    ("price_grouped_importance.json", _GROUPED_IMPORTANCE_PATH),
    ("price_shap_importance.json", _SHAP_IMPORTANCE_PATH),
)


def _ensure_release_assets() -> bool:
    """Sync model + metrics from the latest-data release (once per TTL).

    The database itself is never published, so this only refreshes the
    derived artefacts and reports whether an engine is configured at all —
    callers fall back to the parquet witness path when it isn't.
    """
    import time

    global _LAST_RELEASE_ERROR

    # TTL gate is keyed on the marker we write after a successful API
    # sync — never on a synced file's mtime. A half-written artefact
    # would otherwise let the TTL silently shadow the real release for
    # two hours.
    if (
        _RELEASE_CHECK_MARKER.exists()
        and (time.time() - _RELEASE_CHECK_MARKER.stat().st_mtime) <= _CHECK_INTERVAL_SECONDS
    ):
        return _database_is_configured()

    repo = os.environ.get("GITHUB_REPOSITORY", "nikit34/olx-car-parser")
    if not repo:
        return _database_is_configured()

    assets = _list_release_assets(repo)
    if assets:
        for name, dest in _RELEASE_ASSETS:
            asset = assets.get(name)
            if not asset:
                continue
            url = _asset_url_if_newer(asset, dest)
            if url:
                _download_asset(url, dest)
        _RELEASE_CHECK_MARKER.parent.mkdir(parents=True, exist_ok=True)
        _RELEASE_CHECK_MARKER.touch()
    else:
        # API failed / returned empty. Fall through to the public CDN URL —
        # it has no API rate limit and works for public release assets. We
        # download unconditionally because we lost the ability to compare
        # remote.updated_at vs local.mtime. Marker is NOT stamped so the
        # next call retries the API in case the rate-limit window cleared
        # (which would let us recover the mtime short-circuit).
        recovered = True
        for name, dest in _RELEASE_ASSETS:
            recovered = _download_asset(_public_download_url(repo, name), dest) and recovered
        if recovered:
            _LAST_RELEASE_ERROR = None

    if not _database_is_configured() and not _LAST_RELEASE_ERROR:
        _LAST_RELEASE_ERROR = (
            "No database configured — set OLX_DB_URL to the scrape host's "
            "PostgreSQL (see .claude/skills/release-db)"
        )
    return _database_is_configured()


def _ensure_db() -> bool:
    """Sync all release assets, report whether a database is configured."""
    return _ensure_release_assets()


def load_from_db() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Try loading real data from the configured DB. (listings_df, history_df) or None."""
    if not _ensure_db():
        return None

    try:
        from src.storage.database import init_db, get_session
        from src.storage.repository import get_listings_df, get_price_history_df

        init_db()
        session = get_session()

        listings = get_listings_df(session)
        history = get_price_history_df(session)

        if listings.empty:
            return None

        return listings, history
    except Exception as e:
        print(f"Warning: could not load DB data: {e}")
        return None



def _sub_segment(fuel_type, engine_cc) -> str:
    """Market sub-segment from fuel type and engine displacement.

    E.g. "diesel_mid", "petrol_small", "electric".
    """
    import pandas as _pd
    fuel = "unk"
    if _pd.notna(fuel_type) and fuel_type:
        fl = str(fuel_type).lower()
        if "diesel" in fl:
            fuel = "diesel"
        elif "eléctric" in fl or "elétric" in fl or "electr" in fl:
            fuel = "electric"
        elif "híbrido" in fl or "hybrid" in fl:
            fuel = "hybrid"
        elif "gpl" in fl:
            fuel = "gpl"
        else:
            fuel = "petrol"
    if fuel == "electric":
        return "electric"
    if not _pd.notna(engine_cc) or not engine_cc or engine_cc <= 0:
        return fuel
    if engine_cc < 1400:
        return f"{fuel}_small"
    if engine_cc <= 2000:
        return f"{fuel}_mid"
    return f"{fuel}_large"


def _load_llm_extras(raw_extras) -> dict:
    """Best-effort parse of serialized LLM extras stored on a listing row."""
    if isinstance(raw_extras, dict):
        return raw_extras
    if not isinstance(raw_extras, str) or not raw_extras.strip():
        return {}
    try:
        parsed = json.loads(raw_extras)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalized_text_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip().lower() for item in value if item not in (None, "")]


# Salvage / non-runner phrasing lives in src.analytics.text_signals, which also
# precomputes the match into the ``text_hard_block_phrase`` column at build
# time — that is what lets the witness ship without the ``description`` column
# (57% of it) and stay under Cloudflare's 25 MiB per-asset limit. The pattern is
# still imported here for the fallback path: CLI runs off the DB and older
# witnesses carry the prose but not the column.
from src.analytics.text_signals import hard_block_phrase  # noqa: E402
from src.analytics.ad_mismatch import text_mismatch  # noqa: E402
from src.analytics.price_terms import incomplete_price_phrase  # noqa: E402


# Severity at which the vision verdict removes a deal from the feed. Kept in
# lock-step with gemini_vision.veto_min_severity in settings.yaml; duplicated
# as a constant because this module is also mounted in the browser dashboard,
# where settings.yaml is not present.
_VLM_VETO_MIN_SEVERITY = 2


def _first_photo_exterior_status(extras: dict, photo_count=None) -> bool | None:
    """Is the gallery's first photo an exterior car shot?

    Returns True / False / None (unknown). The explicit
    ``first_photo_exterior`` flag written by ``verify-photos`` wins; older
    rows without it fall back to the ``photo_damages`` idx set (exterior
    photos only, 1-based positions into ``fetch_photos(url)`` order), so a
    missing idx 1 means the first frame was filtered as non-exterior (or
    failed to download — either way it is not a proven car shot).
    Aggregate counts cover the all-OOD / no-photos shapes; rows that were
    never verified (or legacy rows with no per-photo array) report None
    rather than guessing, so a verification lag can't empty the feed.
    """
    if isinstance(extras, dict) and "first_photo_exterior" in extras:
        v = extras.get("first_photo_exterior")
        if v is True:
            return True
        if v is False:
            return False
        # Explicit None (lead frame never downloaded) means "unknowable",
        # not "proven non-exterior" — a transient fetch failure must not
        # permanently exclude the listing. Return unknown without falling
        # through to the idx inference below (an empty damages array would
        # otherwise read as a confident False).
        return None
    damages = extras.get("photo_damages") if isinstance(extras, dict) else None
    if isinstance(damages, list):
        idxs = {d.get("idx") for d in damages if isinstance(d, dict)}
        return 1 in idxs
    if isinstance(extras, dict):
        n_photos = extras.get("photo_damage_n_photos")
        n_ext = extras.get("photo_damage_n_exterior")
        if isinstance(n_photos, bool):
            n_photos = None
        if isinstance(n_ext, bool):
            n_ext = None
        if isinstance(n_photos, int):
            if n_photos == 0:
                return False
            if isinstance(n_ext, int) and n_ext == 0:
                return False
            if "photo_damage_p" in extras:
                return None
    try:
        if photo_count is not None and pd.notna(photo_count) and int(photo_count) == 0:
            return False
    except (TypeError, ValueError):
        pass
    # A foreign corpus (DE/FR/IT from the AutoScout crawl) never runs
    # verify-photos, so the keys above are all absent and only ``photo_count``
    # speaks. Zero there is the site's own answer — the card's images block
    # arrived empty — so it is as real a "no photo" as the Portuguese shape.
    # Null still means unknown: the aggregates crawler writes no photo_count
    # at all when the block never arrived, and that is missing data, not a
    # statement about the car.
    return None


def _first_photo_block_reason(extras: dict, photo_count=None) -> str | None:
    """Hard-stop reason when the first gallery photo is not a car exterior."""
    status = _first_photo_exterior_status(extras or {}, photo_count)
    if status is False:
        damages = (extras or {}).get("photo_damages") if isinstance(extras, dict) else None
        if isinstance(damages, list) and damages:
            return "first photo is not an exterior car shot"
        n_photos = (extras or {}).get("photo_damage_n_photos") if isinstance(extras, dict) else None
        if n_photos == 0:
            return "no photos reachable for verification"
        n_ext = (extras or {}).get("photo_damage_n_exterior") if isinstance(extras, dict) else None
        if isinstance(n_ext, int) and n_ext == 0:
            return "no exterior car photos in the gallery"
        try:
            if photo_count is not None and pd.notna(photo_count) and int(photo_count) == 0:
                return "listing has no photos"
        except (TypeError, ValueError):
            pass
        return "first photo is not an exterior car shot"
    return None


def _blocking_deal_reason(listing: pd.Series) -> str | None:
    """Return a hard-stop reason for listings that should not be shown as deals.

    Six signals, evaluated in decreasing order of certainty:

    1. ``desc_mentions_accident`` (DB column).
    2. ``damage_severity >= 3`` (DB column, derived in
       :func:`src.parser.llm_enrichment._derive_damage_severity`) — covers
       parts-only / non-runner / salvage phrasings without an LLM round-trip.
    3. ``right_hand_drive`` (DB column) — the PT market doesn't accept RHD
       cars at any meaningful resale price, so they never qualify as deals.
    4. ``text_hard_block_phrase`` — the salvage-phrasing scan over
       title + description, precomputed by
       :func:`src.analytics.text_signals.add_text_signals`; scanned inline
       when the column is absent. Defense-in-depth for listings whose
       enrichment hasn't run yet (``damage_severity`` and
       ``mechanical_condition`` are both NULL on freshly scraped rows).
    5. ``mechanical_condition == "poor"`` (from ``llm_extras``).
    6. First gallery photo is not an exterior car shot (from
       ``verify-photos`` CLIP data — ``first_photo_exterior`` flag, falling
       back to the ``photo_damages`` idx set; scrape-time ``photo_count``.

    Note what is NOT here: the photo classifier. It vetoed until 2026-08-24 at
    precision 0.20, and now contributes a ranking weight in decide() instead.
    """

    # Cheap scrape-time photo gate first: a confirmed zero-photo gallery
    # never qualifies, even before any enrichment has run.
    try:
        _pc = listing.get("photo_count")
        if _pc is not None and pd.notna(_pc) and int(_pc) == 0:
            return "listing has no photos"
    except (TypeError, ValueError):
        pass

    desc_mentions_accident = listing.get("desc_mentions_accident")
    if pd.notna(desc_mentions_accident) and bool(desc_mentions_accident):
        return "description mentions accident"

    damage_severity = listing.get("damage_severity")
    if pd.notna(damage_severity):
        try:
            sev = int(damage_severity)
        except (TypeError, ValueError):
            sev = None
        if sev is not None and sev >= 3:
            return f"damage severity {sev} (salvage / parts-only)"

    right_hand_drive = listing.get("right_hand_drive")
    if pd.notna(right_hand_drive) and bool(right_hand_drive):
        return "right-hand drive (PT market mismatch)"

    has_precomputed = (
        "text_hard_block_phrase" in listing.index
        if hasattr(listing, "index") else "text_hard_block_phrase" in listing
    )
    if has_precomputed:
        phrase = listing.get("text_hard_block_phrase")
        phrase = phrase if isinstance(phrase, str) and phrase else None
    else:
        phrase = hard_block_phrase(listing.get("title"), listing.get("description"))
    if phrase:
        return f"salvage phrasing in text: '{phrase}'"

    extras = _load_llm_extras(listing.get("llm_extras"))
    if not extras:
        return None

    if str(extras.get("mechanical_condition") or "").strip().lower() == "poor":
        return "poor mechanical condition"

    # First gallery photo must show the car exterior. verify-photos records
    # the CLIP exterior verdict per photo (photo_damages carries exterior
    # shots only, 1-based idx into fetch_photos order), so a missing idx 1
    # means the lead frame is an interior / detail / document shot — the
    # buyer can't see the car at first glance and the deal must not rank.
    # Unverified / legacy rows without per-photo positions report unknown
    # and pass here; the scrape-time photo_count==0 gate above still drops
    # confirmed photo-less galleries.
    _first_reason = _first_photo_block_reason(
        extras, listing.get("photo_count"),
    )
    if _first_reason:
        return _first_reason

    # The vision verdict from `verify-deals` — this IS the photo veto now.
    # Written only for deals that actually surfaced, because the model behind
    # it is accurate but capped at ~20 requests/day/model: hopeless for 90k
    # listings, ample for the twenty a buyer sees. Blocks at severity >= 2
    # ("needs repair" and above); severity 1 is wear for age and vetoing on it
    # would repeat the mistake below.
    vlm = extras.get("vlm_damage")
    if isinstance(vlm, dict):
        if vlm.get("interior_only") is True:
            return "photos show no exterior view of the car"
        try:
            sev = int(vlm.get("severity"))
        except (TypeError, ValueError):
            sev = None
        if sev is not None and sev >= _VLM_VETO_MIN_SEVERITY:
            ev = str(vlm.get("evidence") or "").strip()
            return f"photo check: {ev}" if ev else f"photo check: damage severity {sev}"

    # The photo classifier used to veto here. It no longer does, and the
    # reason is measured, not stylistic: on a stratified sample of production
    # photos its flag had precision 0.20 — 8 of its 10 most confident calls
    # were undamaged cars — while removing 571 of 20 497 active listings from
    # the feed, more than every text veto combined. As a RANKER the same score
    # is fine (ROC-AUC 0.74 on held-out hand-labelled photos), so it now feeds
    # decide() as a resale-difficulty weight instead. The precise instrument
    # for an actual veto is a vision model on the handful of surfaced deals,
    # where the per-call cost is affordable.
    return None


def prepare_active_for_model(
    listings_df: pd.DataFrame,
    turnover: pd.DataFrame | None = None,
    include_sold: bool = False,
) -> pd.DataFrame:
    """Listings enriched with generation, sub_segment, avg_days_to_sell.

    Shared by compute_signals (dashboard) and the `train-model` CLI so the
    model sees the exact same feature prep in both paths.

    ``include_sold=True`` keeps inactive listings whose
    ``deactivation_reason`` is ``"sold"`` or ``"ran_out"`` in the result,
    alongside actives.
    Used by training to roughly 3× the row count (~6 k active vs ~12 k
    sold on the 2026-05-03 release); the price-model side of training
    applies a per-row target discount + sample-weight haircut to those
    rows so the unknown gap between last ask and actual sold price
    doesn't bias the model toward "what didn't sell".

    Dashboard scoring keeps the default (active-only) — we only need
    fair-price predictions for listings the user can actually buy.
    """
    from src.models.generations import get_generation
    from src.analytics.ad_expiry import GONE
    from src.analytics.turnover import compute_turnover_stats

    if listings_df.empty:
        return listings_df.copy()

    if "is_active" in listings_df.columns:
        if include_sold:
            mask = listings_df["is_active"].astype(bool)
            if "deactivation_reason" in listings_df.columns:
                mask = mask | (
                    (~listings_df["is_active"].astype(bool))
                    & listings_df["deactivation_reason"].astype(str).isin(GONE)
                )
            active = listings_df[mask].copy()
        else:
            active = listings_df[listings_df["is_active"]].copy()
    else:
        active = listings_df.copy()
    if "duplicate_of" in active.columns:
        active = active[active["duplicate_of"].isna()].copy()

    gen_keys = active[["brand", "model", "year"]].drop_duplicates()
    gen_map = {
        (b, m, y if pd.notna(y) else None): get_generation(b, m, y if pd.notna(y) else None)
        for b, m, y in gen_keys.itertuples(index=False, name=None)
    }
    active["generation"] = [
        gen_map.get((b, m, y if pd.notna(y) else None))
        for b, m, y in zip(active["brand"], active["model"], active["year"])
    ]

    def _sub_key(f, e):
        fk = f if (isinstance(f, str) and f) else None
        ek = float(e) if pd.notna(e) and e else None
        return (fk, ek)

    # Tolerate fixtures/tests that omit these optional columns — fall back
    # to None for the missing one so the original apply-based behavior holds.
    fuel_series = active["fuel_type"] if "fuel_type" in active.columns else pd.Series([None] * len(active), index=active.index)
    cc_series = active["engine_cc"] if "engine_cc" in active.columns else pd.Series([None] * len(active), index=active.index)

    sub_keys = pd.DataFrame({"fuel_type": fuel_series, "engine_cc": cc_series}).drop_duplicates()
    sub_map = {
        _sub_key(f, e): _sub_segment(f, e)
        for f, e in sub_keys.itertuples(index=False, name=None)
    }
    active["sub_segment"] = [
        sub_map.get(_sub_key(f, e))
        for f, e in zip(fuel_series, cc_series)
    ]

    if turnover is None:
        turnover = compute_turnover_stats(listings_df)
    liquidity_map: dict[tuple, float] = {}
    if not turnover.empty:
        for row in turnover.itertuples(index=False):
            days = getattr(row, "avg_days_to_sell", None)
            if pd.notna(days):
                gen = getattr(row, "generation", None)
                liquidity_map[(row.brand, row.model, gen if pd.notna(gen) else None)] = float(days)
    if liquidity_map:
        active["avg_days_to_sell"] = [
            liquidity_map.get((b, m, g if pd.notna(g) else None))
            for b, m, g in zip(active["brand"], active["model"], active["generation"])
        ]

    return active


def compute_signals(
    listings_df: pd.DataFrame,
    history_df: pd.DataFrame,
    turnover: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Find undervalued listings and rank by flip potential.

    Price model (gradient boosting) uses 20 features including LLM-extracted
    fields (accident, RHD, condition, etc.) to predict fair market value.

    Flip score = undervaluation % × opportunity multipliers:
    - Liquidity: how fast this model sells
    - Trend: market price direction
    - Motivated seller: long listing + price drops
    - Urgency: seller desperation signals
    - Warranty: easier resale with warranty
    - Velocity: fast-selling segments
    - Sample confidence: comparable listing count
    - Band confidence: how tight the model's own [low, high] band is — a
      30% discount on a row whose band spans ±30% is noise; a 15% discount
      on a row whose band spans ±5% is an actionable flip. Decile-CQR
      surfaces this honestly per price tier (cheap segment legitimately
      gets ±27% bands).
    """
    if listings_df.empty:
        return (
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            pd.DataFrame(), {}, pd.DataFrame(),
        )

    import numpy as np
    import time as _time
    _cs_t0 = _time.perf_counter()
    _cs_ts = _cs_t0
    def _cs_step(label: str):
        nonlocal _cs_ts
        now = _time.perf_counter()
        print(f"[compute_signals]   {label}: {now - _cs_ts:.2f}s (cs total {now - _cs_t0:.2f}s)", flush=True)
        _cs_ts = now

    signals = []
    active = prepare_active_for_model(listings_df, turnover=turnover)
    _cs_step("prepare_active_for_model")

    # Composite flipper score — soft weighted vote across seller-rotation,
    # snapshot inventory, pseudo-private flag, and obscured-plate signal.
    # Pure no-op until backfill_sellers + verify-photos populate the
    # primitive columns; see src/analytics/flipper.py for the weighting
    # rationale. Computed on `active` so downstream signal construction
    # can attach flipper_score/flipper_confidence to each output row by
    # olx_id without a second pass.
    from src.analytics.flipper import compute_flipper_score
    active = compute_flipper_score(active)
    _cs_step("compute_flipper_score")

    # --- Generation-level stats ---
    priced_gen = active[(active["price_eur"] > 0) & active["generation"].notna()]
    gen_stats = (
        priced_gen
        .groupby(["brand", "model", "generation"])
        .agg(gen_median=("price_eur", "median"), gen_count=("price_eur", "count"),
             gen_year_median=("year", "median"), gen_mileage_median=("mileage_km", "median"))
        .reset_index()
    )

    # --- Model-level fallback stats (includes cars without generation) ---
    priced_all = active[active["price_eur"] > 0]
    model_stats = (
        priced_all
        .groupby(["brand", "model"])
        .agg(model_median=("price_eur", "median"), model_count=("price_eur", "count"),
             model_year_median=("year", "median"), model_mileage_median=("mileage_km", "median"))
        .reset_index()
    )

    # --- Sub-segment stats (fuel + engine size within generation) ---
    sub_stats = (
        priced_gen
        .groupby(["brand", "model", "generation", "sub_segment"])
        .agg(sub_median=("price_eur", "median"), sub_count=("price_eur", "count"),
             sub_year_median=("year", "median"), sub_mileage_median=("mileage_km", "median"))
        .reset_index()
    )

    # --- Liquidity map (keyed by (brand, model, generation|None)) ---
    from src.analytics.turnover import compute_turnover_stats
    if turnover is None:
        turnover = compute_turnover_stats(listings_df)
    liquidity_map: dict[tuple, float] = {}
    if not turnover.empty:
        for row in turnover.itertuples(index=False):
            days = getattr(row, "avg_days_to_sell", None)
            if pd.notna(days):
                gen = getattr(row, "generation", None)
                liquidity_map[(row.brand, row.model, gen if pd.notna(gen) else None)] = float(days)

    # --- Price trend from history (last 60 days) ---
    trend_map: dict[tuple, float] = {}
    if not history_df.empty and "date" in history_df.columns:
        hist = history_df.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=60)
        recent = hist[hist["date"] >= cutoff]
        for (brand, model), group in recent.groupby(["brand", "model"]):
            sorted_g = group.sort_values("date")
            if len(sorted_g) < 2:
                continue
            old_med = sorted_g.iloc[0]["median_price_eur"]
            new_med = sorted_g.iloc[-1]["median_price_eur"]
            if old_med and old_med > 0:
                trend_map[(brand, model)] = round((new_med - old_med) / old_med * 100, 1)

    # --- Sale velocity: fraction of recently deactivated listings sold within 21 days ---
    from src.analytics.ad_expiry import not_sold

    velocity_map: dict[tuple, float] = {}
    inactive = listings_df[~listings_df["is_active"]].copy() if "is_active" in listings_df.columns else pd.DataFrame()
    if not inactive.empty and {"deactivated_at", "first_seen_at", "brand", "model"}.issubset(inactive.columns):
        sold = inactive[inactive["deactivated_at"].notna() & inactive["first_seen_at"].notna()].copy()
        if not sold.empty:
            sold["_lifespan"] = (
                pd.to_datetime(sold["deactivated_at"]) - pd.to_datetime(sold["first_seen_at"])
            ).dt.days
            sold = sold[(sold["_lifespan"] > 0)
                        & ~(not_sold(sold) & (sold["_lifespan"] <= 21))]
            group_keys = ["brand", "model", "generation"] if "generation" in sold.columns else ["brand", "model"]
            for keys, group in sold.groupby(group_keys, dropna=False):
                if len(group) < 3:
                    continue
                velocity_map[keys] = float((group["_lifespan"] <= 21).mean())

    # avg_days_to_sell already populated by prepare_active_for_model.

    # --- Gradient boosting price model (uses LLM fields + market data) ---
    from src.analytics.price_model import (
        predict_prices,
        compute_price_contributions,
        compute_feature_completeness,
        load_importance,
        load_grouped_importance,
        load_shap_importance,
        load_model,
    )

    _cs_step("stats+liquidity+trend+velocity")
    feature_fill = compute_feature_completeness(active)

    # Model is trained in CI (see `train-model` CLI) and shipped in the data
    # release. Dashboard never trains inline — if the model is missing or
    # too old, we skip predictions instead of blocking the user for minutes.
    saved = load_model(max_age_hours=14 * 24)  # tolerate up to 2 weeks
    _cs_step("load_model")
    gb_models = None
    gb_cat_maps: dict = {}
    _gb_metrics: dict | None = None
    _gb_oof_preds: dict[str, tuple[float, float, float]] = {}
    _gb_calibrator = None
    _gb_uncertainty = None
    if saved is not None:
        (
            gb_models, gb_cat_maps, _gb_metrics, _gb_oof_preds,
            _gb_calibrator, _gb_uncertainty,
        ) = saved
    else:
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "No fresh price model available — skipping predictions. "
            "Run `python -m src.cli train-model` or wait for the next CI run."
        )

    gb_predictions: dict[str, float] = {}
    gb_fair_low: dict[str, float] = {}
    gb_fair_high: dict[str, float] = {}
    gb_spec_fill: dict[str, float] = {}
    # TreeSHAP attribution of the median price prediction. Populated only
    # for active listings (the sold-side block doesn't compute contribs —
    # dashboard surfaces them on deal cards, which are active by
    # definition). Shape: {olx_id: {"baseline_eur", "predicted_eur",
    # "deltas": [(label, eur_delta), ...]}}. Empty dict when no model.
    gb_contributions: dict[str, dict] = {}
    # Defined here so the anomaly/hazard scoring blocks below can
    # safely read it whether or not the price model branch ran.
    price_df: pd.DataFrame | None = None
    # Importance is computed once during training (CI) and shipped in the
    # data release — loading it here costs one JSON read instead of a
    # 690-predict permutation loop per signal recompute.
    importance_df = load_importance()
    grouped_importance_df = load_grouped_importance()
    shap_importance_df = load_shap_importance()
    if gb_models is not None:
        _conformal_q = _gb_metrics.get("conformal_q", 0.0) if _gb_metrics else 0.0
        _per_bucket_q = (
            _gb_metrics.get("conformal_q_per_bucket", {}) if _gb_metrics else {}
        )
        # Dynamic decile edges persisted at train time. Tuple format is
        # (low, high, label). joblib round-trip preserves Python tuples
        # but JSON serialisation in metrics_history may turn them into
        # lists — normalise either way.
        _bucket_edges_raw = (
            _gb_metrics.get("conformal_q_bucket_edges") if _gb_metrics else None
        )
        _bucket_edges = (
            [tuple(e) for e in _bucket_edges_raw] if _bucket_edges_raw else None
        )
        # OOF preds (built during CV training) override model.predict for any
        # listing the model was trained on, so the deal-scoring loop compares
        # asking price against an out-of-fold "fair price" rather than an
        # in-sample one. The calibrator only applies to non-OOF rows since
        # OOF preds already have isotonic calibration baked in.
        # conformal_q_per_bucket gives class-conditional widening — each
        # row's q depends on its predicted-price tier.
        price_df = predict_prices(
            gb_models, gb_cat_maps, active,
            conformal_q=_conformal_q,
            oof_preds=_gb_oof_preds,
            median_calibrator=_gb_calibrator,
            conformal_q_per_bucket=_per_bucket_q,
            conformal_q_bucket_edges=_bucket_edges,
            uncertainty_bundle=_gb_uncertainty,
        )
        _cs_step(f"predict_prices(active n={len(active)})")
        if "olx_id" in active.columns:
            olx_ids = active["olx_id"].reindex(price_df.index).values
            preds = price_df["predicted_price"].values
            lows = price_df["fair_price_low"].values
            highs = price_df["fair_price_high"].values
            fills = (price_df["spec_fill"].values if "spec_fill" in price_df.columns
                     else [None] * len(preds))
            for oid, pred, lo, hi, fill in zip(olx_ids, preds, lows, highs, fills):
                if oid and pred > 0:
                    gb_predictions[oid] = float(pred)
                    gb_fair_low[oid] = float(lo)
                    gb_fair_high[oid] = float(hi)
                    if fill is not None and pd.notna(fill):
                        gb_spec_fill[oid] = float(fill)

        # Per-listing feature attribution for the deal-card "why this
        # price?" expander. TreeSHAP on the median model — fast (one tree
        # walk per row), no extra dependency. Computed once here next to
        # predict_prices so it lands in the same cache entry.
        try:
            gb_contributions = compute_price_contributions(
                gb_models, gb_cat_maps, active, top_k=5,
            )
            _cs_step(f"contributions(active n={len(gb_contributions)})")
        except Exception as _c_err:  # noqa: BLE001
            import logging as _l
            _l.getLogger(__name__).warning(
                "price contributions skipped: %s", _c_err,
            )
            gb_contributions = {}

        # Sold-side predictions — feed the calibration_resid_pct map in
        # ``decision.build_context``. We re-run the GB pipeline on the
        # sold subset rather than including sold rows in `active` because
        # the deal-scoring lookups (gen_stats / model_stats medians) need
        # to reflect what's currently buyable, not historical sale prices.
        try:
            combined = prepare_active_for_model(
                listings_df, turnover=turnover, include_sold=True,
            )
            if "is_active" in combined.columns:
                sold_only = combined[~combined["is_active"].astype(bool)].copy()
            else:
                sold_only = combined.iloc[0:0]
            if not sold_only.empty:
                sold_pred_df = predict_prices(
                    gb_models, gb_cat_maps, sold_only,
                    conformal_q=_conformal_q,
                    oof_preds=_gb_oof_preds,
                    median_calibrator=_gb_calibrator,
                    conformal_q_per_bucket=_per_bucket_q,
                    conformal_q_bucket_edges=_bucket_edges,
                    uncertainty_bundle=_gb_uncertainty,
                )
                _cs_step(f"predict_prices(sold n={len(sold_only)})")
                sold_olx_ids = sold_only["olx_id"].reindex(sold_pred_df.index).values
                sold_preds = sold_pred_df["predicted_price"].values
                sold_lows = sold_pred_df["fair_price_low"].values
                sold_highs = sold_pred_df["fair_price_high"].values
                for oid, pred, lo, hi in zip(sold_olx_ids, sold_preds, sold_lows, sold_highs):
                    if oid and pred > 0 and oid not in gb_predictions:
                        gb_predictions[oid] = float(pred)
                        gb_fair_low[oid] = float(lo)
                        gb_fair_high[oid] = float(hi)
        except Exception as _sold_err:  # noqa: BLE001
            import logging as _l
            _l.getLogger(__name__).warning(
                "sold-side prediction skipped: %s", _sold_err,
            )

    # --- Anomaly + hazard scores per listing -----------------------
    # Both ship as best-effort negative-filter signals: missing or
    # incompatible bundles → empty lookups, downstream decide() degrades
    # gracefully (the gate / multiplier just no-ops). We score the SAME
    # ``active`` frame the price model used so olx_id alignment holds.
    anomaly_lookup: dict[str, float] = {}
    anomaly_flag_lookup: dict[str, bool] = {}
    hazard_lookup: dict[str, float] = {}
    if not active.empty:
        try:
            from src.analytics.anomaly import (
                load_model as load_anomaly_model,
                score_anomalies,
            )
            anomaly_bundle = load_anomaly_model()
            if anomaly_bundle is not None:
                # The bundle's uses_predictions flag tells us whether
                # the residual feature set (residual_pct + band_pct)
                # was part of training. Pass price_df only when both
                # the bundle expects it AND we actually computed
                # predictions this run.
                _need_pred = bool(anomaly_bundle.get("uses_predictions"))
                _anom_pred = (
                    price_df if (_need_pred and gb_models is not None) else None
                )
                if _need_pred and _anom_pred is None:
                    # Bundle expects predictions but we don't have them
                    # — skip rather than passing the wrong feature set.
                    raise RuntimeError(
                        "anomaly bundle was trained with predictions but "
                        "no fresh price model is available this run",
                    )
                _anom_df = score_anomalies(anomaly_bundle, active, _anom_pred)
                _cs_step(f"score_anomalies(n={len(active)})")
                for _, _row in _anom_df.iterrows():
                    _oid = _row.get("olx_id")
                    if _oid and pd.notna(_row.get("anomaly_score")):
                        anomaly_lookup[str(_oid)] = float(_row["anomaly_score"])
                    if _oid and pd.notna(_row.get("is_anomaly")):
                        anomaly_flag_lookup[str(_oid)] = bool(_row["is_anomaly"])
        except Exception as _anom_err:  # noqa: BLE001
            import logging as _l
            _l.getLogger(__name__).warning(
                "anomaly scoring skipped: %s", _anom_err,
            )

        try:
            from src.analytics.hazard import (
                load_model as load_hazard_model,
                predict_sold_probability,
            )
            hazard_bundle = load_hazard_model()
            if hazard_bundle is not None:
                _need_pred = bool(hazard_bundle.get("uses_predictions"))
                _haz_pred = (
                    price_df if (_need_pred and gb_models is not None) else None
                )
                if _need_pred and _haz_pred is None:
                    raise RuntimeError(
                        "hazard bundle was trained with predictions but "
                        "no fresh price model is available this run",
                    )
                _haz_df = predict_sold_probability(
                    hazard_bundle, active, _haz_pred,
                )
                _cs_step(f"predict_sold_probability(n={len(active)})")
                for _, _row in _haz_df.iterrows():
                    _oid = _row.get("olx_id")
                    _p = _row.get("prob_sold_within_horizon")
                    if _oid and pd.notna(_p):
                        hazard_lookup[str(_oid)] = float(_p)
        except Exception as _haz_err:  # noqa: BLE001
            import logging as _l
            _l.getLogger(__name__).warning(
                "hazard scoring skipped: %s", _haz_err,
            )

    # --- Precompute stat lookups (dict by tuple) to avoid per-row boolean
    # indexing over sub_stats/gen_stats/model_stats in the scoring loop.
    sub_lookup: dict[tuple, tuple] = {
        (r.brand, r.model, r.generation, r.sub_segment):
            (r.sub_median, int(r.sub_count), r.sub_year_median, r.sub_mileage_median)
        for r in sub_stats.itertuples(index=False)
    }
    gen_lookup: dict[tuple, tuple] = {
        (r.brand, r.model, r.generation):
            (r.gen_median, int(r.gen_count), r.gen_year_median, r.gen_mileage_median)
        for r in gen_stats.itertuples(index=False)
    }
    model_lookup: dict[tuple, tuple] = {
        (r.brand, r.model):
            (r.model_median, int(r.model_count), r.model_year_median, r.model_mileage_median)
        for r in model_stats.itertuples(index=False)
    }

    # --- Score each listing ---
    _dropped: Counter = Counter()

    for _, listing in active.iterrows():
        price = listing.get("price_eur")
        if pd.isna(price) or price <= 0:
            _dropped["no price"] += 1
            continue

        year = listing.get("year")
        mileage = listing.get("mileage_km")
        brand = listing["brand"]
        model = listing["model"]
        generation = listing.get("generation")

        # Resolve comparison group: sub-segment → generation → model. Each
        # level requires ≥5 comparables — fewer is statistical noise and
        # downstream the resale-decision algorithm hard-rejects them as
        # NO_OPINION anyway. The previous gen/model fallbacks were
        # ungated, surfacing 1–2-listing "deals" in orphan brands
        # (Lancia Y, MG ZS, …) that a user couldn't act on.
        median = None
        sample = 0
        group_year_median = None
        group_mileage_median = None
        sub_seg = listing.get("sub_segment")

        if generation and sub_seg:
            hit = sub_lookup.get((brand, model, generation, sub_seg))
            if hit is not None and hit[1] >= 5:
                median, sample, group_year_median, group_mileage_median = hit

        if median is None and generation:
            hit = gen_lookup.get((brand, model, generation))
            if hit is not None and hit[1] >= 5:
                median, sample, group_year_median, group_mileage_median = hit

        if median is None:
            hit = model_lookup.get((brand, model))
            if hit is None or hit[1] < 5:
                _dropped["fewer than 5 comparables"] += 1
                continue
            median, sample, group_year_median, group_mileage_median = hit

        if not median or price >= median * 0.85:
            _dropped["asking price within 15% of the group median"] += 1
            continue

        if _blocking_deal_reason(listing):
            _dropped["blocked by a veto rule"] += 1
            continue

        if incomplete_price_phrase(listing.get("title"), listing.get("description"), price,
                                   listing.get("first_price_eur")):
            _dropped["advertised price is not the full price"] += 1
            continue

        if text_mismatch(listing.get("title"), listing.get("description"), brand, model,
                         year, mileage, listing.get("country")):
            _dropped["advert text describes another car, mileage or year"] += 1
            continue

        # 1. Undervaluation: gradient boosting predicted price (now includes LLM features).
        # Quality-over-coverage: a listing only qualifies as a deal when the
        # GB model has produced a prediction *and* the asking price is
        # below it. The previous median-discount fallback let listings
        # through even when the model said "fairly priced", which the
        # 2026-05-02 audit traced to ~37 % of the false-positive top-30
        # (Mercedes CLA, BMW X2, Toyota C-HR all surfaced via that path).
        # Coverage drops on segments where the model never trains, but
        # those segments produced bad recommendations anyway.
        olx_id = listing.get("olx_id", "")
        predicted = gb_predictions.get(olx_id)
        if not predicted or predicted <= 0:
            _dropped["no model prediction"] += 1
            continue
        undervaluation_pct = round((1 - price / predicted) * 100, 1)
        if undervaluation_pct <= 0:
            _dropped["model says it is not underpriced"] += 1
            continue
        # Implausible-discount guard: a band-width gate alone misses
        # *confidently-wrong* floor predictions (the model can be tight-banded
        # and still value a €700 dead car at €3.5k). No genuine private sale
        # sits 60%+ under fair value — treat it as a model artefact, not a deal.
        if undervaluation_pct > _FLIP_UNDERVALUATION_PCT_MAX:
            _dropped["discount too big to believe"] += 1
            continue

        # Severity-2 listings (needs repair / accident history) aren't
        # blocked but get their flip_score basis discounted by an
        # estimated repair cost — a €4k flip thesis on a "junta queimada"
        # Punto evaporates once you book €1.5k of head-gasket work.
        # Non-severity-2 rows pass through unchanged (repair_cost == 0).
        sev_raw = listing.get("damage_severity")
        try:
            severity_int = int(sev_raw) if pd.notna(sev_raw) else None
        except (TypeError, ValueError):
            severity_int = None
        mech_condition = listing.get("mechanical_condition")
        repair_cost = _estimate_repair_cost(
            severity_int, mech_condition, float(predicted),
        )
        profit_after_repair = float(predicted) - float(price) - repair_cost
        adjusted_pct = round(profit_after_repair / float(predicted) * 100, 1)
        if adjusted_pct <= 0:
            _dropped["repair cost eats the margin"] += 1
            continue
        # Absolute net-€ floor after transaction costs. A relative metric
        # rates a €450 gross gap the same as a €4 500 one; this keeps the
        # ranking honest about what actually clears the fees + a 45-day hold.
        if profit_after_repair - _FLIP_FEES_EUR < _FLIP_NET_EUR_MIN:
            _dropped["net euro margin below the floor"] += 1
            continue
        discount_pct = round((1 - price / median) * 100, 1)

        # Price range from quantile regression
        fair_low = gb_fair_low.get(olx_id)
        fair_high = gb_fair_high.get(olx_id)
        fill_rate = float(feature_fill.loc[listing.name]) if listing.name in feature_fill.index else 0.0
        sample_conf = min(sample / 20, 1.0)
        completeness = round(0.6 * fill_rate + 0.4 * sample_conf, 3)

        # --- Opportunity multipliers (deal quality, not market value) ---

        # 2. Liquidity multiplier (30 days = 1.0 baseline).
        # Key matches how the map is built: (brand, model, generation|None),
        # with a 2-level fallback if the generation-specific stat is missing.
        gen_key = generation if pd.notna(generation) and generation else None
        days_to_sell = liquidity_map.get((brand, model, gen_key))
        if days_to_sell is None and gen_key is not None:
            days_to_sell = liquidity_map.get((brand, model, None))
        if days_to_sell and days_to_sell > 0:
            liquidity_mult = min(max(30 / days_to_sell, 0.5), 2.0)
        else:
            liquidity_mult = 1.0

        # 3. Trend multiplier (rising market = bonus)
        trend_pct = trend_map.get((brand, model), 0.0)
        trend_mult = min(max(1 + trend_pct / 100, 0.8), 1.2)

        # 4. Motivated seller — long listing + price drops = negotiation room
        days_listed = listing.get("days_listed") if "days_listed" in listing.index else None
        price_change = listing.get("price_change_eur") if "price_change_eur" in listing.index else None
        if pd.notna(days_listed) and days_listed > 30 and pd.notna(price_change) and price_change < 0:
            motivated_mult = min(1.0 + abs(float(price_change)) / float(price) * 0.5, 1.3)
        elif pd.notna(days_listed) and days_listed > 60:
            motivated_mult = 1.1
        else:
            motivated_mult = 1.0

        # 5. Urgency — desperate seller = negotiation opportunity
        urgency = listing.get("urgency")
        if pd.notna(urgency) and urgency == "high":
            urgency_mult = 1.3
        elif pd.notna(urgency) and urgency == "medium":
            urgency_mult = 1.1
        else:
            urgency_mult = 1.0

        # 6. Warranty — easier to resell with warranty
        has_warranty = listing.get("warranty")
        if pd.notna(has_warranty) and has_warranty:
            warranty_mult = 1.15
        else:
            warranty_mult = 1.0

        # 7. Sale velocity — fast-selling segments = better for flipping
        velocity = velocity_map.get((brand, model, listing.get("generation")))
        if velocity is not None:
            velocity_mult = min(max(0.7 + velocity * 0.8, 0.7), 1.5)
        else:
            velocity_mult = 1.0

        # 8. Sample confidence — more comparable listings = more reliable estimate
        if sample >= 10:
            confidence_mult = 1.2
        elif sample >= 7:
            confidence_mult = 1.1
        elif sample >= 5:
            confidence_mult = 1.0
        else:
            confidence_mult = 0.7

        # 9. Band-width gate — when the model's [low, high] band is wide
        # relative to its own median, the model is saying "I don't know".
        # Decile-CQR surfaces this honestly: <€3k bin gets ±27% bands
        # because salvage / commercial / orphan-brand cars cluster there.
        # A band wider than ``_FLIP_BAND_PCT_MAX`` of its own median means the
        # model has no real opinion, so we now hard-drop those rows rather
        # than merely down-weighting them — the old band_confidence_mult=0.4
        # was too soft to stop a 35% raw discount from topping the list.
        # Surviving rows still get a tie-break multiplier by tightness. None
        # when the bundle didn't ship bands — gracefully no-op (kept, not
        # gated, so a missing-band run doesn't empty the feed).
        if (
            fair_low is not None and fair_high is not None
            and predicted and predicted > 0
        ):
            band_pct = (fair_high - fair_low) / predicted
            if band_pct > _FLIP_BAND_PCT_MAX:
                _dropped["prediction band too wide"] += 1
                continue
            if band_pct <= 0.15:
                band_confidence_mult = 1.15
            elif band_pct <= 0.25:
                band_confidence_mult = 1.0
            else:  # ≤ _FLIP_BAND_PCT_MAX
                band_confidence_mult = 0.7
        else:
            band_pct = None
            band_confidence_mult = 1.0  # no band → don't penalise

        # Use repair-adjusted basis when severity 2 is in play; for
        # severity 0/1/None this is identical to ``undervaluation_pct``.
        flip_score = round(
            adjusted_pct * liquidity_mult * trend_mult * motivated_mult
            * urgency_mult * warranty_mult * velocity_mult * confidence_mult
            * band_confidence_mult, 1
        )

        # --- Build signal dict ---
        # Photo-damage probability travels in llm_extras, not as a column.
        # It is surfaced here because decide() now uses it as a RANKING weight
        # (a resale-difficulty penalty), and a weight is a different thing from
        # the veto it used to drive: measured on 33 held-out hand-labelled
        # photos it ranks damaged above clean with ROC-AUC 0.74, which is a
        # useful ordering signal and nowhere near a reliable classifier.
        photo_damage_p = _load_llm_extras(listing.get("llm_extras")).get("photo_damage_p")
        try:
            photo_damage_p = float(photo_damage_p) if photo_damage_p is not None else None
        except (TypeError, ValueError):
            photo_damage_p = None
        # First-photo exterior status for decide()'s hard gate. compute_signals
        # already dropped False rows via _blocking_deal_reason, so signals
        # carry True (proven car lead) or None (unverified/legacy — allowed
        # through so a verification lag can't empty the feed).
        first_photo_exterior = _first_photo_exterior_status(
            _load_llm_extras(listing.get("llm_extras")), listing.get("photo_count"),
        )

        desc_mentions_accident = listing.get("desc_mentions_accident")
        desc_mentions_repair = listing.get("desc_mentions_repair")
        desc_mentions_num_owners = listing.get("desc_mentions_num_owners")
        desc_mentions_customs_cleared = listing.get("desc_mentions_customs_cleared")
        right_hand_drive = listing.get("right_hand_drive")
        engine_cc = listing.get("engine_cc")

        sig = {
            "olx_id": olx_id,
            "url": listing.get("url", ""),
            "brand": brand,
            "model": model,
            "year": year,
            "generation": "" if pd.isna(generation) else (generation or ""),
            "sub_segment": sub_seg or "",
            "price_eur": price,
            "predicted_price": round(predicted) if predicted and predicted > 0 else None,
            "fair_price_low": fair_low,
            "fair_price_high": fair_high,
            "data_completeness": completeness,
            "median_price_eur": round(median),
            "discount_pct": discount_pct,
            "undervaluation_pct": undervaluation_pct,
            "damage_severity": severity_int,
            "photo_damage_p": photo_damage_p,
            "first_photo_exterior": first_photo_exterior,
            # 0 (not None) when no repair: pandas upcasts the column to
            # float64 once any row has a real cost and turns None → NaN,
            # which downstream `decide()` couldn't tell apart from a real
            # cost and used to poison net_margin → score.
            "repair_cost_eur": round(repair_cost) if repair_cost > 0 else 0,
            "est_profit_after_repair_eur": (
                round(profit_after_repair) if repair_cost > 0 else None
            ),
            "adjusted_undervaluation_pct": adjusted_pct,
            "engine_cc": int(engine_cc) if pd.notna(engine_cc) and engine_cc else None,
            "liquidity_mult": round(liquidity_mult, 2),
            "trend_mult": round(trend_mult, 2),
            "motivated_mult": round(motivated_mult, 2),
            "urgency_mult": round(urgency_mult, 2),
            "warranty_mult": round(warranty_mult, 2),
            "velocity_mult": round(velocity_mult, 2),
            "confidence_mult": round(confidence_mult, 2),
            "band_pct": round(band_pct * 100, 1) if band_pct is not None else None,
            "band_confidence_mult": round(band_confidence_mult, 2),
            "avg_days_to_sell": days_to_sell,
            "price_trend_pct": trend_pct,
            "flip_score": flip_score,
            "sample_size": sample,
            "city": listing.get("city", ""),
            "district": listing.get("district", ""),
            "mileage_km": mileage,
            # Explicit missing-odometer flag for decide(): in high-mileage PT
            # segments a null odometer makes the price model over-predict
            # (it can't apply depreciation), so decide() widens the band +
            # cuts confidence on these rows.
            "mileage_missing": bool(pd.isna(mileage)),
            # Discriminative-spec completeness (0–1) from predict_prices —
            # decide() abstains below _MIN_SPEC_FILL (the model could only
            # baseline-guess). None when the prediction carried no fill.
            "spec_fill": gb_spec_fill.get(olx_id),
            "fuel_type": listing.get("fuel_type", ""),
            # LLM fields for display/warnings
            "desc_mentions_accident": bool(desc_mentions_accident) if pd.notna(desc_mentions_accident) else None,
            "desc_mentions_repair": bool(desc_mentions_repair) if pd.notna(desc_mentions_repair) else None,
            "desc_mentions_num_owners": (
                int(desc_mentions_num_owners)
                if pd.notna(desc_mentions_num_owners) and desc_mentions_num_owners
                else None
            ),
            "desc_mentions_customs_cleared": (
                bool(desc_mentions_customs_cleared)
                if pd.notna(desc_mentions_customs_cleared)
                else None
            ),
            "right_hand_drive": bool(right_hand_drive) if pd.notna(right_hand_drive) else None,
            "urgency": urgency if pd.notna(urgency) else None,
            "warranty": bool(has_warranty) if pd.notna(has_warranty) else None,
            "taxi_fleet_rental": bool(listing.get("taxi_fleet_rental")) if pd.notna(listing.get("taxi_fleet_rental")) else None,
            "first_owner_selling": bool(listing.get("first_owner_selling")) if pd.notna(listing.get("first_owner_selling")) else None,
            # Anomaly + hazard signals — None when bundle missing.
            # decide() reads these as a hard-gate (anomaly ≥ 0.90)
            # and a velocity multiplier (P(sold≤30d) tails).
            "anomaly_score": (
                round(anomaly_lookup[olx_id], 3)
                if olx_id in anomaly_lookup else None
            ),
            "is_anomaly": (
                bool(anomaly_flag_lookup[olx_id])
                if olx_id in anomaly_flag_lookup else None
            ),
            "prob_sold_within_horizon": (
                round(hazard_lookup[olx_id], 3)
                if olx_id in hazard_lookup else None
            ),
            # Flipper composite — populated from compute_flipper_score
            # earlier in this function. ``flipper_score`` is None on
            # rows where every primitive was NaN (typical pre-backfill
            # state); ``flipper_confidence`` reflects the fraction of
            # primitive weight that contributed and lets the dashboard
            # decide whether to display the score or hide it.
            "flipper_score": (
                round(float(listing["flipper_score"]), 3)
                if "flipper_score" in listing.index
                and pd.notna(listing.get("flipper_score"))
                else None
            ),
            "flipper_confidence": (
                round(float(listing["flipper_confidence"]), 2)
                if "flipper_confidence" in listing.index
                and pd.notna(listing.get("flipper_confidence"))
                else None
            ),
            "seller_listings_count_90d": (
                int(listing["seller_listings_count_90d"])
                if "seller_listings_count_90d" in listing.index
                and pd.notna(listing.get("seller_listings_count_90d"))
                else None
            ),
            "seller_parts_count": (
                int(listing["seller_parts_count"])
                if "seller_parts_count" in listing.index
                and pd.notna(listing.get("seller_parts_count"))
                else None
            ),
            "seller_is_business": (
                bool(listing["seller_is_business"])
                if "seller_is_business" in listing.index
                and pd.notna(listing.get("seller_is_business"))
                else None
            ),
            # Definitive flipper indicator on top of the composite: a
            # private account with cars from 3+ distinct brands looks
            # like Sergio's pattern (4 brands across 5 cars under the
            # Particular label), which sits well above the typical
            # 1-brand private seller (86% of population).
            "seller_distinct_car_brands": (
                int(listing["seller_distinct_car_brands"])
                if "seller_distinct_car_brands" in listing.index
                and pd.notna(listing.get("seller_distinct_car_brands"))
                else None
            ),
            # Positive-trust signals — surface as green tags / decision
            # multipliers on the dashboard. Facebook-linked accounts
            # (24% of corpus) are harder to spin up for one-off scams;
            # ``has_user_photo`` is rare (13.5% of private) and indicates
            # the seller actually finished profile setup. ``account_age_days``
            # supports rules like "veteran seller" (≥7y, top 45% of corpus).
            "seller_social_account_type": listing.get("seller_social_account_type") or None,
            "seller_has_user_photo": (
                bool(listing["seller_has_user_photo"])
                if "seller_has_user_photo" in listing.index
                and pd.notna(listing.get("seller_has_user_photo"))
                else None
            ),
            "seller_account_age_days": (
                int(listing["seller_account_age_days"])
                if "seller_account_age_days" in listing.index
                and pd.notna(listing.get("seller_account_age_days"))
                else None
            ),
        }
        for col in ("days_listed", "price_change_eur", "price_change_pct", "eur_per_km"):
            if col in listing.index:
                sig[col] = listing[col]
        signals.append(sig)

    _cs_step(f"scoring loop (n_active={len(active)}, n_signals={len(signals)})")
    if _dropped:
        _funnel = "  ".join(f"{k}: {v:,}" for k, v in _dropped.most_common())
        print(f"[compute_signals]   dropped {sum(_dropped.values()):,} of "
              f"{len(active):,} — {_funnel}", flush=True)
    df = pd.DataFrame(signals)
    if not df.empty:
        df = df.sort_values("flip_score", ascending=False)

    # Per-listing GB predictions for the FULL active set, regardless of
    # whether the listing qualified as a deal. The deal-card scatter
    # band overlay needs predictions for every comparable listing in
    # the segment — not just the ones that scored above the
    # undervaluation threshold and made it into ``df``.
    predictions_df = pd.DataFrame({
        "olx_id": list(gb_predictions.keys()),
        "predicted_price": list(gb_predictions.values()),
        "fair_price_low": [gb_fair_low.get(o) for o in gb_predictions],
        "fair_price_high": [gb_fair_high.get(o) for o in gb_predictions],
    })
    return (
        df, importance_df, grouped_importance_df, predictions_df,
        gb_contributions, shap_importance_df,
    )



def load_unmatched() -> pd.DataFrame:
    """Load unmatched listings from database."""
    if not _ensure_db():
        return pd.DataFrame()
    try:
        from src.storage.database import init_db, get_session
        from src.storage.repository import get_unmatched_df
        init_db()
        session = get_session()
        return get_unmatched_df(session)
    except Exception as e:
        print(f"Warning: could not load unmatched: {e}")
        return pd.DataFrame()


def load_portfolio() -> pd.DataFrame:
    """Load portfolio deals from database."""
    if not _ensure_db():
        return pd.DataFrame()
    try:
        from src.storage.database import init_db, get_session
        from src.storage.repository import get_portfolio_df
        init_db()
        session = get_session()
        return get_portfolio_df(session)
    except Exception as e:
        print(f"Warning: could not load portfolio: {e}")
        return pd.DataFrame()



# ---------------------------------------------------------------------------
# Browser data path: fetch precomputed witnesses from the latest-data release.
#
# scripts/build_dashboard_data.py runs compute_signals + predict_prices +
# TreeSHAP in CI and uploads parquets to ``latest-data``. The browser
# dashboard (stlite on Cloudflare Pages) can't run LightGBM/sklearn
# inference in Pyodide, so load_all() fetches those parquets instead of
# computing them.
#
# The database + compute_signals stack remains in this file for
# server-side callers (CLI, alerts/telegram_bot, tests) — only load_all
# has been switched to the parquet path.
# ---------------------------------------------------------------------------

def _dashboard_data_dir() -> Path:
    """Where ``_load_witness`` looks for the precomputed parquets.

    In CPython this is ``<repo>/data/dashboard/`` — what
    ``scripts/build_dashboard_data.py`` writes to. In Pyodide (stlite)
    the entry file sits at MEMFS root, so ``Path(__file__).resolve()
    .parent.parent.parent`` walks past root and lands at ``/``, losing
    the project anchor. Use the current working directory as fallback,
    matching where stlite mounts user files (``/home/pyodide`` by
    default) — the witnesses are mounted at ``data/dashboard/…`` under
    that root via ``index.html``'s files map.
    """
    import sys as _sys
    if "pyodide" in _sys.modules:
        return Path.cwd() / "data" / "dashboard"
    return PROJECT_ROOT / "data" / "dashboard"


DASHBOARD_DATA_DIR = _dashboard_data_dir()

# Files produced by build_dashboard_data.py. Map: (attribute_name, filename,
# kind) where kind is "parquet" (DataFrame) or "json" (raw dict/list).
_DASHBOARD_WITNESSES: tuple[tuple[str, str, str], ...] = (
    ("listings",            "listings.parquet",            "parquet"),
    ("history",             "history.parquet",             "parquet"),
    ("signals",             "signals.parquet",             "parquet"),
    ("predictions",         "predictions.parquet",         "parquet"),
    ("contributions_long",  "contributions.parquet",       "parquet"),
    ("importance",          "importance.parquet",          "parquet"),
    ("grouped_importance",  "grouped_importance.parquet",  "parquet"),
    ("shap_importance",     "shap_importance.parquet",     "parquet"),
    ("turnover",            "turnover.parquet",            "parquet"),
    ("portfolio",           "portfolio.parquet",           "parquet"),
    ("unmatched",           "unmatched.parquet",           "parquet"),
    ("brands_models",       "brands_models.json",          "json"),
)


def _dashboard_repo() -> str:
    """GitHub repo slug that hosts the latest-data release."""
    return os.environ.get("DASHBOARD_DATA_REPO") or os.environ.get(
        "GITHUB_REPOSITORY", "nikit34/olx-car-parser",
    )


def _dashboard_release_url(filename: str) -> str:
    """Public CDN URL for a witness file in the latest-data release."""
    return f"https://github.com/{_dashboard_repo()}/releases/download/latest-data/{filename}"


def _fetch_bytes(url: str) -> bytes | None:
    """Best-effort sync GET — CPython only.

    The stlite bundle preloads every witness into MEMFS at mount time
    (see dashboard-static/index.html), so the browser path never hits
    this function. CPython callers (local dev without a prior
    ``build_dashboard_data.py`` run) fall through here and use urllib.
    """
    try:
        from urllib.request import Request, urlopen
        with urlopen(Request(url, headers={"User-Agent": "olx-dashboard-fetch"}), timeout=30) as r:
            return r.read()
    except Exception as exc:  # noqa: BLE001
        global _LAST_RELEASE_ERROR
        _LAST_RELEASE_ERROR = f"fetch {url} failed: {type(exc).__name__}: {exc}"
        return None


def _fetch_witness_bytes(filename: str) -> bytes | None:
    """Fetch a witness from the release, whole or in parts.

    Assets past a few megabytes are uploaded split, because the scrape
    host's link is cut before a larger one finishes; the manifest names
    the parts and the digest they must add up to. Deliberately not shared
    with ``scripts/release_chunks.py``: this module is bundled into the
    browser dashboard and must not import from ``scripts``.
    """
    import hashlib

    raw = _fetch_bytes(_dashboard_release_url(filename))
    if raw is not None:
        return raw

    meta_raw = _fetch_bytes(_dashboard_release_url(f"{filename}.chunks.json"))
    if meta_raw is None:
        return None
    meta = json.loads(meta_raw.decode("utf-8"))

    blob = bytearray()
    for index in range(meta["parts"]):
        part = _fetch_bytes(
            _dashboard_release_url(f"{filename}.{meta['digest']}.p{index:02d}"))
        if part is None:
            return None
        blob.extend(part)

    if len(blob) != meta["size"] or hashlib.sha256(blob).hexdigest() != meta["sha256"]:
        global _LAST_RELEASE_ERROR
        _LAST_RELEASE_ERROR = f"{filename}: reassembled copy does not match its manifest"
        return None
    return bytes(blob)


def _load_witness(filename: str, kind: str):
    """Fetch a witness — prefer local (built by ``build_dashboard_data.py``),
    else fall back to release CDN.

    Local-first lets a developer iterate on the dashboard without pushing
    a fresh release; CI builds local artifacts before deploy, browser
    only sees the release URL (no local FS exists in Pyodide).
    """
    import io
    local = DASHBOARD_DATA_DIR / filename
    if local.exists():
        if kind == "parquet":
            return pd.read_parquet(local)
        return json.loads(local.read_text(encoding="utf-8"))

    raw = _fetch_witness_bytes(filename)
    if raw is None:
        return None
    if kind == "parquet":
        return pd.read_parquet(io.BytesIO(raw))
    return json.loads(raw.decode("utf-8"))


def _contributions_long_to_dict(long_df: pd.DataFrame) -> dict[str, dict]:
    """Inverse of build_dashboard_data._contributions_to_long.

    Rehydrates ``{olx_id: {"baseline_eur", "predicted_eur", "deltas": [(label, delta), ...]}}``
    so downstream deal-card code that expects the dict shape keeps working
    without per-call lookup.
    """
    if long_df is None or long_df.empty:
        return {}
    out: dict[str, dict] = {}
    for olx_id, grp in long_df.sort_values("rank").groupby("olx_id", sort=False):
        first = grp.iloc[0]
        out[str(olx_id)] = {
            "baseline_eur": float(first["baseline_eur"]) if pd.notna(first.get("baseline_eur")) else None,
            "predicted_eur": float(first["predicted_eur"]) if pd.notna(first.get("predicted_eur")) else None,
            "deltas": [
                (str(r.feature_label), float(r.delta_eur) if pd.notna(r.delta_eur) else 0.0)
                for r in grp.itertuples(index=False)
            ],
        }
    return out


def load_snapshots(since_days: int) -> pd.DataFrame:
    """Per-listing price snapshots filtered to ``since_days``.

    Replaces the database-backed ``get_price_snapshots_df`` for browser use.
    The full 365-day snapshot parquet ships in the release; we filter in
    pandas to avoid shipping multiple windowed files.
    """
    df = _load_witness("snapshots.parquet", "parquet")
    if df is None or df.empty:
        return pd.DataFrame()
    if "scraped_at" not in df.columns:
        return df
    df = df.copy()
    df["scraped_at"] = pd.to_datetime(df["scraped_at"], errors="coerce")
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=int(since_days))
    return df[df["scraped_at"] >= cutoff].reset_index(drop=True)


def dashboard_data_signature() -> tuple[str, int]:
    """Cache key that changes whenever the witnesses are refreshed.

    Reads ``manifest.json`` for the build timestamp + total bytes — local
    first, release CDN second. The current Streamlit ``@st.cache_data``
    hashes the tuple so we don't need a stable monotonic value, just
    something that changes when data changes.
    """
    manifest = _load_witness("manifest.json", "json")
    if not isinstance(manifest, dict):
        return ("", 0)
    return (str(manifest.get("built_at", "")), int(manifest.get("total_bytes", 0)))


def load_all():
    """Load every dashboard witness from the release / local build dir.

    Returns the same 12-tuple shape ``load_all`` has always returned, so
    page code (``_recommendations_page``, ``pages/2_*``, ``pages/3_*``)
    keeps working without changes. The heavy ML inference that the old
    database-backed path ran on every cold start now lives in
    ``scripts/build_dashboard_data.py`` and runs once per CI cycle.
    """
    import time as _time
    _t0 = _time.perf_counter()

    fetched: dict[str, object] = {}
    for attr, filename, kind in _DASHBOARD_WITNESSES:
        _ts = _time.perf_counter()
        fetched[attr] = _load_witness(filename, kind)
        print(f"[load_all] {filename}: {_time.perf_counter() - _ts:.2f}s", flush=True)

    listings = fetched.get("listings")
    if not isinstance(listings, pd.DataFrame) or listings.empty:
        # Empty-state — release missing / fetch failed. Mirror the legacy
        # tuple shape so pages render the "no data yet" banner instead
        # of crashing on attribute access.
        empty = pd.DataFrame()
        return (
            empty, empty, empty, {}, empty,
            empty, empty, empty, empty, empty, {}, empty,
        )

    contributions = _contributions_long_to_dict(fetched.get("contributions_long"))
    brands_models = fetched.get("brands_models") or {}

    def _df(name: str) -> pd.DataFrame:
        v = fetched.get(name)
        return v if isinstance(v, pd.DataFrame) else pd.DataFrame()

    print(f"[load_all] DONE total {_time.perf_counter() - _t0:.2f}s", flush=True)
    return (
        listings, _df("history"), _df("signals"), brands_models,
        _df("turnover"), _df("portfolio"), _df("unmatched"),
        _df("importance"), _df("predictions"),
        _df("grouped_importance"), contributions, _df("shap_importance"),
    )
