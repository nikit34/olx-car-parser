"""Resale-decision algorithm — pure function over signals + context.

Consumes already-computed dashboard artefacts (``signals_df`` rows,
``listings_df``, ``price_snapshots`` for trend, sold subset for DoM and
calibration) and emits a verdict per listing:

    BUY        — open the wallet
    WATCH      — set a price-drop alert
    SKIP       — margin too thin / market softening
    REJECT     — hard-block (accident, salvage, RHD, …) or model says
                 "fair price"
    NO_OPINION — model has no basis to score this segment

Algorithm follows the 15-step decision tree described in the planning
discussion: hard gates → model trust → economics → market direction →
liquidity → seller signals → final score. Each step appends to
``Decision.reasons`` so the UI can show *why* a verdict came out.

Designed as a thin layer: every input that this module reads is already
materialised by ``data_loader.compute_signals`` or by the existing
``get_price_snapshots_df`` / sold-subset queries. There is no new data
collection, no new model training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

# Module-level (not lazy) so the stlite bundler's import tracer
# (scripts/build_stlite_bundle.py walks only top-level imports) pulls
# condition_signal.py into the browser bundle. It has no heavy deps (re only).
from src.analytics.condition_signal import fault_cost_from_flag, minor_fault_cost
from src.analytics.price_model import _build_sold_target_adjustment


# Public types --------------------------------------------------------------


VERDICT_BUY = "BUY"
VERDICT_WATCH = "WATCH"
VERDICT_SKIP = "SKIP"
VERDICT_REJECT = "REJECT"
VERDICT_NO_OPINION = "NO_OPINION"

VERDICT_ICON = {
    VERDICT_BUY: "🟢",
    VERDICT_WATCH: "🟡",
    VERDICT_SKIP: "⚫",
    VERDICT_REJECT: "⛔",
    VERDICT_NO_OPINION: "❔",
}


@dataclass
class DecisionContext:
    """Segment-level state pre-computed once per dashboard load.

    All maps are keyed on (brand, model, generation_or_None) with a
    tuple-(brand, model) fallback handled inside the lookup helpers
    below — that mirrors how the deal scorer in ``data_loader`` already
    treats the generation key.
    """

    dom_median: Mapping[tuple, float] = field(default_factory=dict)
    """Median days-on-market in the segment, off the Kaplan-Meier curve — see
    ``_dom_curves``. Listings still on sale and endings that came back as a new
    listing are censored, not counted as sales."""

    dom_fast_share: Mapping[tuple, float] = field(default_factory=dict)
    """Share gone by day 21 on the same curve. Reported on every verdict, gated
    on by nothing: measured against what listings first seen after a cutoff
    actually did, at five cutoffs between 60 and 120 days back, it has no
    predictive value (Spearman +0.19, -0.00, +0.08, -0.05, -0.05 against the
    realised 30-day sale rate — the sign flips with the cutoff). The median in
    ``dom_median`` does hold up at the same cutoffs, so that is what the gates
    read."""

    trend_90d_pct: Mapping[tuple, float] = field(default_factory=dict)
    """Δ% of segment median ask between first and last tercile of a 90d window."""

    calibration_resid_pct: Mapping[tuple, float] = field(default_factory=dict)
    """Median (sale price − predicted) / predicted × 100 per segment, where the
    sale price is what the price model was trained on: see ``_sale_prices``."""

    seg_mileage_p90: Mapping[tuple, float] = field(default_factory=dict)
    """90th-percentile odometer of the segment's comps. A listing whose
    mileage sits far past this is in the model's extrapolation zone — the
    price prediction is unreliable (it's being valued against materially
    lower-mileage cars), so :func:`decide` treats it like a low-feature row."""

    coverage_80: float | None = None
    """Latest CQR 80%-band empirical coverage; <0.7 → distrust the band."""


@dataclass
class Decision:
    verdict: str
    score: float
    reasons: list[str]
    components: dict[str, float | None]


# Context construction ------------------------------------------------------


def _segkey(brand, model, generation) -> tuple:
    gen = generation if (generation is not None and pd.notna(generation) and str(generation) != "") else None
    return (brand, model, gen)


def _lookup_with_fallback(table: Mapping[tuple, float], brand, model, gen):
    """Try (b,m,gen) then (b,m,None). Returns NaN when no entry."""
    v = table.get(_segkey(brand, model, gen))
    if v is not None:
        return v
    v = table.get((brand, model, None))
    return v if v is not None else float("nan")


def _dom_curves(df: pd.DataFrame, relisted: set[str] | None,
                pairs: pd.DataFrame | None = None):
    """``(segment key, median DoM, share gone by day 21)`` from the curve.

    The numbers come from the same Kaplan-Meier estimator the public liquidity
    pages use, so the gates at steps 8 and 9 see what the pages print: listings
    still on sale are censored rather than dropped, the exit time is the last
    cycle that confirmed the listing alive, and an ending that later came back
    as a new listing of the same car does not count as a sale. With ``pairs``
    the unit is the car and the chain of adverts is glued back together.

    Measured on the Portuguese corpus on 2026-09-19, the older count-what-
    disappeared version handed 127 of 544 segments a median under 30 days — the
    "fast segment" bonus — that the curve does not support: VW Golf 25 against
    45 days, BMW 320 30 against 80, Renault Mégane 20 against 64. Those
    segments carry 61% of the active listings the feed scores.
    """
    from src.analytics.liquidity import dom_by_segment

    for key, rec in dom_by_segment(df, relisted=relisted, pairs=pairs).items():
        yield _segkey(*key), rec["md"], rec["f21"]


def _sale_prices(sold: pd.DataFrame, relisted: set[str] | None,
                 pairs: pd.DataFrame | None) -> pd.Series:
    """What each sold listing is assumed to have fetched, NaN when it did not sell.

    The price model never learns the last asking price of a sold car. It learns
    that price less a haggling discount that grows with the days on market, and
    it skips cars that came back under a new id. Its predictions therefore sit
    below the asking prices on purpose, and measuring them against the raw last
    ask reads the discount as an error and hands it back to every valuation.
    """
    back = set(relisted or ())
    if pairs is not None and "original_olx_id" in pairs.columns:
        back |= set(pairs["original_olx_id"].dropna())
    multiplier, weight = _build_sold_target_adjustment(
        sold.assign(was_relisted=sold["olx_id"].isin(back)))
    return (sold["price_eur"] * multiplier).where(weight > 0)


def build_context(
    listings_df: pd.DataFrame,
    snapshots_df: pd.DataFrame | None = None,
    *,
    coverage_80: float | None = None,
    predicted_lookup: Mapping[str, float] | None = None,
    relisted: set[str] | None = None,
    pairs: pd.DataFrame | None = None,
) -> DecisionContext:
    """Compute segment-level context shared across all listings on a page.

    Parameters
    ----------
    listings_df
        Same shape as ``data_loader.load_all()[0]`` — must have
        ``brand``, ``model``, ``generation``, ``is_active``,
        ``first_seen_at``, ``deactivated_at``, ``deactivation_reason``,
        ``price_eur``.
    snapshots_df
        Output of ``get_price_snapshots_df`` (joined with listing meta).
        If ``None`` or empty the trend map stays empty and the algorithm
        skips the trend step.
    coverage_80
        Latest CQR 80%-band coverage from ``load_metrics_history()[-1]``.
    predicted_lookup
        ``olx_id → predicted_price`` for sold listings — used by the
        calibration map. Pass the full GB predictions dict, not the
        signals subset (signals only covers actives surfaced as deals).
    """
    dom_median: dict[tuple, float] = {}
    dom_fast_share: dict[tuple, float] = {}
    trend_90d_pct: dict[tuple, float] = {}
    calibration_resid_pct: dict[tuple, float] = {}

    if listings_df is None or listings_df.empty:
        return DecisionContext(coverage_80=coverage_80)

    df = listings_df.copy()
    if "generation" not in df.columns:
        df["generation"] = pd.NA
    if "duplicate_of" in df.columns:
        df = df[df["duplicate_of"].isna()].copy()

    # --- Sold-side DoM stats (algorithm step 8 + 9). -----------------------
    is_active = df["is_active"].astype(bool) if "is_active" in df.columns else pd.Series(True, index=df.index)
    reason = df.get("deactivation_reason", pd.Series("", index=df.index)).astype(str)
    sold = df[~is_active & (reason == "sold")].copy()
    if not sold.empty and "first_seen_at" in sold.columns and "deactivated_at" in sold.columns:
        lived = ((pd.to_datetime(sold["deactivated_at"], errors="coerce", utc=True)
                  - pd.to_datetime(sold["first_seen_at"], errors="coerce", utc=True))
                 .dt.total_seconds() / 86400)
        sold = sold[lived.between(0, 365)]
    for key, med, fast in _dom_curves(df, relisted, pairs):
        dom_median[key] = med
        dom_fast_share[key] = fast

    # --- Calibration residuals (algorithm step 4). -------------------------
    if predicted_lookup and not sold.empty:
        sold = sold.copy()
        sold["__pred"] = sold["olx_id"].map(predicted_lookup)
        sold["__paid"] = _sale_prices(sold, relisted, pairs)
        cal = sold[(sold["__pred"].notna()) & (sold["__pred"] > 0) & (sold["__paid"] > 0)].copy()
        if not cal.empty:
            cal["__resid_pct"] = (cal["__paid"] - cal["__pred"]) / cal["__pred"] * 100
            grouped = cal.groupby(["brand", "model", "generation"], dropna=False)
            for (b, m, g), grp in grouped:
                if len(grp) >= 3:
                    calibration_resid_pct[_segkey(b, m, g)] = float(grp["__resid_pct"].median())
            grouped_bm = cal.groupby(["brand", "model"], dropna=False)
            for (b, m), grp in grouped_bm:
                key = (b, m, None)
                if key not in calibration_resid_pct and len(grp) >= 5:
                    calibration_resid_pct[key] = float(grp["__resid_pct"].median())

    # --- 90d trend (algorithm step 7). -------------------------------------
    if snapshots_df is not None and not snapshots_df.empty:
        snap = snapshots_df.copy()
        if "duplicate_of" in snap.columns:
            snap = snap[snap["duplicate_of"].isna()]
        snap = snap[snap["price_eur"].fillna(0) > 0].copy()
        snap["scraped_at"] = pd.to_datetime(snap["scraped_at"], errors="coerce", utc=True)
        cutoff = snap["scraped_at"].max() - pd.Timedelta(days=90)
        snap = snap[snap["scraped_at"] >= cutoff]
        if not snap.empty:
            snap["__bucket"] = snap["scraped_at"].dt.to_period("W").dt.start_time
            per_listing = (
                snap.groupby(["brand", "model", "generation", "olx_id", "__bucket"])["price_eur"]
                .median().reset_index()
            )
            grouped = per_listing.groupby(["brand", "model", "generation"], dropna=False)
            for (b, m, g), grp in grouped:
                buckets = grp.groupby("__bucket")["price_eur"].median().sort_index()
                if len(buckets) < 2:
                    continue
                n = len(buckets)
                early = float(buckets.iloc[: max(1, n // 3)].median())
                late = float(buckets.iloc[-max(1, n // 3):].median())
                if early > 0:
                    trend_90d_pct[_segkey(b, m, g)] = round((late - early) / early * 100, 2)
            # Brand+model fallback.
            grouped_bm = per_listing.groupby(["brand", "model"], dropna=False)
            for (b, m), grp in grouped_bm:
                key = (b, m, None)
                if key in trend_90d_pct:
                    continue
                buckets = grp.groupby("__bucket")["price_eur"].median().sort_index()
                if len(buckets) < 2:
                    continue
                n = len(buckets)
                early = float(buckets.iloc[: max(1, n // 3)].median())
                late = float(buckets.iloc[-max(1, n // 3):].median())
                if early > 0:
                    trend_90d_pct[key] = round((late - early) / early * 100, 2)

    # --- Segment odometer distribution (extrapolation guard). --------------
    # p90 mileage of each segment's comps — the bar past which a listing is
    # being valued against materially lower-mileage cars (model extrapolation).
    # Active, non-duplicate listings with a real odometer; needs a few comps
    # for the percentile to mean anything (segments below this are caught by
    # the ≥_MIN_SAMPLE gate in decide anyway).
    seg_mileage_p90: dict[tuple, float] = {}
    if "mileage_km" in df.columns:
        mdf = df[is_active].copy()
        mdf["__km"] = pd.to_numeric(mdf["mileage_km"], errors="coerce")
        mdf = mdf[mdf["__km"] > 0]
        if not mdf.empty:
            for (b, m, gn), grp in mdf.groupby(["brand", "model", "generation"], dropna=False):
                if len(grp) >= _MIN_SAMPLE:
                    seg_mileage_p90[_segkey(b, m, gn)] = float(grp["__km"].quantile(0.90))
            for (b, m), grp in mdf.groupby(["brand", "model"], dropna=False):
                key = (b, m, None)
                if key not in seg_mileage_p90 and len(grp) >= _MIN_SAMPLE:
                    seg_mileage_p90[key] = float(grp["__km"].quantile(0.90))

    return DecisionContext(
        dom_median=dom_median,
        dom_fast_share=dom_fast_share,
        trend_90d_pct=trend_90d_pct,
        calibration_resid_pct=calibration_resid_pct,
        seg_mileage_p90=seg_mileage_p90,
        coverage_80=coverage_80,
    )


# Decision algorithm --------------------------------------------------------


# Tunables grouped at module scope so future calibration is one diff.
# Re-tuned 2026-05-03 against the production active set (the original
# BUY_SCORE=25 / SAMPLE_CONF_DIVISOR=20 shut everything to NO_OPINION
# because most PT segments carry 5-12 comparables, not 20+).
_BAND_TIGHT = 0.25      # ≤25%: confident
_BAND_WIDE = 0.40       # >40%: NO_OPINION
_MIN_SAMPLE = 5         # comparables needed before model is trusted
_SAMPLE_CONF_DIVISOR = 10  # min(sample / divisor, 1.0)
_MIN_NET_MARGIN_PCT = 12.0
_MIN_NET_MARGIN_PCT_SLOW = 18.0     # if median DoM > 60d
_MAX_SOFTENING_PCT = -3.0
_DOM_LIMIT_DAYS = 120                # > this: REJECT regardless of margin
# Resale-cost model (private resident, intra-PT flip — no IVA, no broker).
# Replaces the previous 3% + €200 stub which over-penalised expensive cars
# and missed the holding cost that dominates slow segments. Components:
#   flat (one-off)   — registo automóvel ~€65 + detailing ~€50 + transport
#                      / ads ~€35 ≈ €150
#   holding cost/day — seguro 3rd party (€25-40/mo) + IUC prorated
#                      (€5-20/mo, cat. B) ≈ €30-50/mo ≈ €1.30/day
# Hold time uses the segment's median DoM (capped at _DOM_LIMIT_DAYS so a
# slow-segment lookup before the DoM gate doesn't double-count). When DoM
# is unknown we fall back to a 45-day default (rough median of the active
# set's resolved DoM histogram).
_FEES_FLAT_EUR = 150.0
_HOLDING_COST_EUR_PER_DAY = 1.30
_DEFAULT_HOLD_DAYS = 45
_BUY_SCORE = 20.0
_WATCH_SCORE = 16.5
# Cheap-tail value-trust guard (2026-06-25 audit: 50 blind live-OLX appraisals
# + 12.8k-car population pass). Below _CHEAP_TIER_EUR (asking) the spec-only
# model predicts ≈ comp-median and is blind to condition; the asking price
# (set by someone who saw the car) is a far better value anchor — model MAPE
# 54% vs asking 17% on <€4k, and raw pred>ask "BUY" precision is ~9% there.
# Two deal-conservative guards in step 4b:
#   (a) divergence cap — a model value > _CHEAP_DIVERGENCE_CAP× ask in this
#       tier is almost always a condition/bait artefact (C180 €875→pred €11.1k),
#       not a deal → NO_OPINION.
#   (b) asking blend — value := _CHEAP_PRED_W·model + (1−_CHEAP_PRED_W)·ask,
#       the audit's "blend70" winner. Only ever shrinks a positive margin.
# Set _CHEAP_PRED_W=1.0 and _CHEAP_DIVERGENCE_CAP=inf to disable.
_CHEAP_TIER_EUR = 4000.0
_CHEAP_PRED_W = 0.30
_CHEAP_DIVERGENCE_CAP = 2.0
# Photo-damage ranking weight (2026-08-24). Below the floor the score carries
# nothing worth acting on — the classifier's low end is dominated by ordinary
# reflections — so nothing happens. Above it the penalty ramps linearly to the
# cap.
#
# The cap is deliberately small, and the reason is a NULL RESULT rather than
# caution. The penalty asserts that likely body damage makes a car harder to
# resell. That was tested against outcomes and the assertion did not survive:
#
#   * 59 505 closed listings with a photo score — share closing early (<25d,
#     the closest proxy to a sale, since OLX expires listings at 30 days):
#     42.3% for scores ≥0.30 vs 43.2% below. Spearman(score, days) = +0.03.
#   * 44 421 listings with ≥2 price snapshots — median asking-price cut
#     +4.00% vs +4.04%; 61.1% vs 61.5% cut at all. Spearman = +0.01.
#
# Two readings, and current data cannot separate them: either the score is too
# noisy to expose a real effect (it ranks damage at ROC-AUC 0.74, so a true
# relationship would be heavily attenuated), or damaged cars are simply
# priced for it already and therefore sell no slower. Either way, raising this
# cap would be inventing an effect nobody has measured. Raise it only after an
# outcome test that actually finds one — on hand-labelled damage, not on this
# score.
#
# What IS justified is the direction and the smallness: 0.10 is milder than
# the taxi/rental penalty (0.92), it moves 15 of 188 surfaced deals by at most
# 2.4 points, and it leaves the visible top-20 unchanged.
_PHOTO_DAMAGE_FLOOR = 0.30
_PHOTO_DAMAGE_MAX_PENALTY = 0.10

# Low-feature-confidence penalty (audit 2026-06-08). When the
# discriminative per-car features are absent the price model collapses to a
# coarse brand+generation+year baseline (enc_plat alone is 54% of model
# gain) and over-predicts — yet still ships a deceptively tight CQR band
# because it was trained on ~97% full-feature rows, so its NaN branches are
# under-trained. Measured for Renault Mégane ST Mk4: P50/ask = 0.95 with
# mileage present (n=62) vs 1.87 with mileage absent (n=2). A 2017 with no
# km was valued at €17.5k against an €11k segment median → phantom 52%
# "deal" that scored BUY 46.5. We don't trust the model's band there —
# widen it (so borderline rows cross the _BAND_WIDE gate into NO_OPINION)
# and cut confidence as a floor for rows that shipped no band.
#
# Two triggers: a missing odometer (the validated, high-precision case) and
# a low ``spec_fill`` (≤1 of the {mileage, horsepower, engine, fuel} specs
# present — a stripped listing the model could only baseline-guess). The
# spec-fill trigger is the conservative extension; the odometer one carries
# the evidence.
_LOW_FEATURE_BAND_ADD = 0.12    # absolute, added to band_frac
_LOW_FEATURE_CONF = 0.55        # multiplier on final confidence
_MIN_SPEC_FILL = 0.5            # need ≥2 of 4 discriminative specs present
# Odometer extrapolation guard (2026-06-10). A third low-confidence trigger,
# orthogonal to the missing-spec ones above: all specs may be present and the
# CQR band tight, yet the car's mileage sits far past anything in its segment
# (e.g. a 205k-km Smart 0.8 CDI valued against ~78k-km comps — often because
# the generation is mislabelled, but the symptom generalises to any car priced
# off materially lower-mileage peers). The GBM then values it like a much
# lower-mileage car → phantom "deal". When mileage > this factor × the
# segment's p90, treat it like a low-feature row (widen band → NO_OPINION at
# the gate, cut confidence). Systematic — no per-model curation.
_MILEAGE_OOD_FACTOR = 1.25
# Anomaly hard-gate (feature-space outlier from
# ``src.analytics.anomaly``). 0.90 keeps v2's contamination=0.05
# top-tail but only rejects on the very tip — plenty of legitimately
# rare expensive cars score 0.85 and we don't want to lock them out.
_ANOMALY_REJECT_SCORE = 0.90
# Per-listing hazard signal (P(sold within horizon) from
# ``src.analytics.hazard``). Tightens / loosens velocity_conf on top
# of the segment-level dom_median / fast_share that already feed into
# step 8. Thresholds are conservative: only the tails (top / bottom
# quintile of the v2 distribution: median 0.52, p25 0.35, p75 0.71)
# trigger an adjustment so we don't double-count signals that already
# correlate with segment liquidity.
_HAZARD_FAST_PROB = 0.70
_HAZARD_SLOW_PROB = 0.25


def _is_truthy(v) -> bool:
    return pd.notna(v) and bool(v)


def decide(
    listing: pd.Series | Mapping,
    ctx: DecisionContext,
) -> Decision:
    """Run the 15-step decision tree on one listing.

    ``listing`` is a row from ``signals_df`` (i.e. it has ``predicted_price``,
    ``fair_price_low``, ``fair_price_high``, ``sample_size``,
    ``band_pct``, ``repair_cost_eur``, plus the descriptive flags
    ``desc_mentions_accident`` etc). Hard-block guards work even if
    ``signals_df`` already filtered most of those out — the row may
    still carry sev-2 / repair flags that affect economics.
    """
    g = listing.get if hasattr(listing, "get") else lambda k, d=None: listing[k] if k in listing else d
    # Membership probe so we can tell "column present but NaN" (a real
    # missing-odometer signal) apart from "column absent entirely" (a caller
    # that simply doesn't carry mileage — must not be penalised).
    _has = (lambda k: k in listing.index) if hasattr(listing, "index") else (lambda k: k in listing)
    reasons: list[str] = []
    components: dict[str, float | None] = {}

    # NaN-safe coercion. `float(v or 0)` looks safe but breaks on numpy.NaN
    # because `nan or 0` short-circuits to nan (nan is truthy), and the
    # resulting NaN poisons net_margin → score and forces every row into SKIP.
    # Hits in production whenever signals_df has any row with a real
    # repair_cost — pandas upcasts the column to float64 and the None
    # sentinels turn into NaN.
    def _num(v, default=0.0):
        return float(v) if v is not None and pd.notna(v) else float(default)

    brand = g("brand")
    model = g("model")
    gen = g("generation") or None
    price = _num(g("price_eur"))
    predicted = g("predicted_price")
    predicted = float(predicted) if predicted is not None and pd.notna(predicted) else None
    fair_low = g("fair_price_low")
    fair_low = float(fair_low) if fair_low is not None and pd.notna(fair_low) else None
    fair_high = g("fair_price_high")
    fair_high = float(fair_high) if fair_high is not None and pd.notna(fair_high) else None
    sample = int(_num(g("sample_size")))
    band_pct_value = g("band_pct")  # 0–100, *not* fraction. None when bundle missing.
    band_frac = float(band_pct_value) / 100 if band_pct_value is not None and pd.notna(band_pct_value) else None
    repair_cost = _num(g("repair_cost_eur"))

    # ---- Step 1: hard gates. signals_df already drops most of these,
    # but we re-check so the function works on raw listings_df rows too.
    accident = _is_truthy(g("desc_mentions_accident"))
    rhd = _is_truthy(g("right_hand_drive"))
    sev_raw = g("damage_severity")
    try:
        sev = int(sev_raw) if pd.notna(sev_raw) else None
    except (TypeError, ValueError):
        sev = None

    if accident:
        reasons.append("description mentions accident")
        return Decision(VERDICT_REJECT, 0.0, reasons, components)
    if sev is not None and sev >= 3:
        reasons.append(f"damage severity {sev} (salvage / parts-only)")
        return Decision(VERDICT_REJECT, 0.0, reasons, components)
    if rhd:
        reasons.append("right-hand drive — PT market mismatch")
        return Decision(VERDICT_REJECT, 0.0, reasons, components)

    # First gallery photo must show the car exterior. compute_signals already
    # drops these via _blocking_deal_reason; this re-check keeps decide()
    # safe for callers feeding raw rows (and pins the rule in unit tests).
    # None/NaN = unverified/legacy (no per-photo positions) — allowed through
    # so a verification lag can't empty the feed; only an explicit False blocks.
    first_ext = g("first_photo_exterior")
    if first_ext is not None and not (isinstance(first_ext, float) and pd.isna(first_ext)) and first_ext == False:
        reasons.append("first photo is not an exterior car shot")
        return Decision(VERDICT_REJECT, 0.0, reasons, components)

    # ---- Step 1b: feature-space anomaly gate (from src.analytics.anomaly).
    # Catches parser artefacts (engine_cc=10000, mileage 9_999_999) and
    # unflagged salvage that the explicit gates above miss. Only the
    # very tip of the contamination tail (≥0.90) blocks; legitimately
    # rare expensive cars sit at 0.80–0.88 and pass through.
    anomaly_score = g("anomaly_score")
    if anomaly_score is not None and pd.notna(anomaly_score):
        anomaly_score = float(anomaly_score)
        components["anomaly_score"] = round(anomaly_score, 2)
        if anomaly_score >= _ANOMALY_REJECT_SCORE:
            reasons.append(
                f"feature-space outlier (anomaly_score={anomaly_score:.2f}) "
                "— likely parser artefact / undocumented salvage"
            )
            return Decision(VERDICT_REJECT, 0.0, reasons, components)

    # ---- Step 2: model coverage.
    if predicted is None or predicted <= 0:
        reasons.append("model has no prediction for this listing")
        return Decision(VERDICT_NO_OPINION, 0.0, reasons, components)
    if sample < _MIN_SAMPLE:
        reasons.append(f"only {sample} comparables (need ≥{_MIN_SAMPLE})")
        return Decision(VERDICT_NO_OPINION, 0.0, reasons, components)

    # ---- Step 2b: feature-completeness gate. Two triggers (see the
    # _LOW_FEATURE_* note above). (1) Missing odometer: explicit
    # ``mileage_missing`` flag from signals_df wins, else infer from a
    # present-but-NaN ``mileage_km``. A column absent entirely (raw
    # listings_df rows / unit fixtures that never carried mileage) is treated
    # as present so we don't penalise callers that simply don't pass it.
    # (2) Low ``spec_fill`` — fewer than _MIN_SPEC_FILL of the discriminative
    # specs present (None when the prediction shipped no fill → no trigger).
    mileage_missing = False
    if _is_truthy(g("mileage_missing")):
        mileage_missing = True
    elif _has("mileage_km"):
        mv = g("mileage_km")
        mileage_missing = mv is None or pd.isna(mv)

    spec_fill = g("spec_fill")
    has_spec_fill = spec_fill is not None and pd.notna(spec_fill)
    low_spec = has_spec_fill and float(spec_fill) < _MIN_SPEC_FILL

    # (3) Odometer extrapolation: specs may all be present, but the car's
    # mileage sits far past its segment's p90 — the model is valuing it
    # against materially lower-mileage comps (the 205k-km Smart 0.8 CDI case).
    # Same low-confidence treatment as the missing-spec triggers.
    mileage_ood = False
    seg_p90 = _lookup_with_fallback(ctx.seg_mileage_p90, brand, model, gen)
    mv_ood = g("mileage_km")
    if (not mileage_missing and not pd.isna(seg_p90) and seg_p90 > 0
            and mv_ood is not None and pd.notna(mv_ood)
            and float(mv_ood) > seg_p90 * _MILEAGE_OOD_FACTOR):
        mileage_ood = True
        components["mileage_km"] = float(mv_ood)
        components["seg_mileage_p90"] = round(seg_p90)

    low_feature_conf = mileage_missing or low_spec or mileage_ood
    if low_feature_conf:
        if mileage_missing:
            components["mileage_missing"] = True
        if has_spec_fill:
            components["spec_fill"] = round(float(spec_fill), 2)
        if mileage_ood:
            why = (f"odometer {float(mv_ood):,.0f} km ≫ segment p90 "
                   f"{seg_p90:,.0f} km — valued against lower-mileage comps")
        elif mileage_missing:
            why = "odometer missing"
        else:
            why = f"only {float(spec_fill):.0%} of key specs present"
        reasons.append(
            f"{why} — model could only baseline-guess; band widened + confidence cut"
        )

    # ---- Step 3: band confidence. Low-feature-confidence rows get their
    # band widened first: the model can't see the discriminative specs, so
    # its CQR interval understates the true spread. Widening before the gate
    # routes borderline rows into NO_OPINION instead of letting an inflated
    # prediction ride a deceptively tight band.
    band_conf = 1.0
    if low_feature_conf and band_frac is not None:
        band_frac += _LOW_FEATURE_BAND_ADD
    if band_frac is not None:
        components["band_pct"] = band_frac * 100
        if band_frac > _BAND_WIDE:
            reasons.append(f"model band ±{band_frac * 50:.0f}% — too uncertain")
            return Decision(VERDICT_NO_OPINION, 0.0, reasons, components)
        if band_frac > _BAND_TIGHT:
            band_conf = 0.7
            reasons.append(f"wide band (±{band_frac * 50:.0f}%) — lowering confidence")
        else:
            band_conf = 1.15
            reasons.append(f"tight band (±{band_frac * 50:.0f}%)")

    # ---- Step 4: calibration correction on predicted price.
    seg_resid_pct = _lookup_with_fallback(ctx.calibration_resid_pct, brand, model, gen)
    calibration_conf = 1.0
    predicted_corrected = predicted
    if not pd.isna(seg_resid_pct):
        components["calibration_resid_pct"] = seg_resid_pct
        predicted_corrected = predicted * (1 + seg_resid_pct / 100)
        if abs(seg_resid_pct) > 5:
            calibration_conf = 0.85
            direction = "under" if seg_resid_pct > 0 else "over"
            reasons.append(
                f"sold-side calibration: model {direction}-predicts "
                f"this segment by {seg_resid_pct:+.1f}% — corrected"
            )
        if predicted_corrected <= price:
            reasons.append("after calibration, ask is at/above fair value")
            return Decision(VERDICT_REJECT, 0.0, reasons, components)

    components["predicted_corrected"] = round(predicted_corrected, 0)

    # ---- Step 4b: cheap-tail value-trust guard (2026-06-25 cheap-tail audit).
    # See the _CHEAP_* tunables. The spec-only model can't see condition in the
    # <€4k tail, where it predicts ≈ comp-median and the asking price is the
    # better anchor. (a) implausible model/ask divergence → abstain; (b) blend
    # the value estimate toward asking. Both purely reduce BUY propensity here.
    if 0 < price < _CHEAP_TIER_EUR:
        if predicted_corrected > price * _CHEAP_DIVERGENCE_CAP:
            ratio = predicted_corrected / price
            components["cheap_divergence_ratio"] = round(ratio, 2)
            reasons.append(
                f"cheap tier (<€{_CHEAP_TIER_EUR:,.0f}): model value {ratio:.1f}× "
                "ask — implausible, spec model is blind to condition here"
            )
            return Decision(VERDICT_NO_OPINION, 0.0, reasons, components)
        if predicted_corrected > price:
            predicted_corrected = (
                _CHEAP_PRED_W * predicted_corrected + (1.0 - _CHEAP_PRED_W) * price
            )
            components["cheap_blend_applied"] = True
            components["predicted_corrected"] = round(predicted_corrected, 0)
            reasons.append(
                f"cheap tier (<€{_CHEAP_TIER_EUR:,.0f}): value blended "
                f"{int(_CHEAP_PRED_W * 100)}% model / "
                f"{int((1 - _CHEAP_PRED_W) * 100)}% ask — condition-blind here"
            )

    # ---- Step 5: net margin after repair + fees.
    # Look up DoM here (the gate at step 8 reuses it) so the holding-cost
    # component of fees is segment-aware rather than a flat stub.
    dom_med = _lookup_with_fallback(ctx.dom_median, brand, model, gen)
    fast_share = _lookup_with_fallback(ctx.dom_fast_share, brand, model, gen)
    expected_hold_days = float(dom_med) if not pd.isna(dom_med) else float(_DEFAULT_HOLD_DAYS)
    expected_hold_days = min(expected_hold_days, float(_DOM_LIMIT_DAYS))
    fees = _FEES_FLAT_EUR + _HOLDING_COST_EUR_PER_DAY * expected_hold_days
    raw_margin = predicted_corrected - price

    # ISV — nationalisation tax: a real cost a PT reseller must pay on a
    # NOT-YET-LEGALISED import. Only subtracted when we can compute it honestly
    # otherwise 0 (no adjustment). The fair_median is a PT-registered price, so
    # an import's real margin is raw_margin − ISV.
    isv_eur = 0.0
    try:
        from src.analytics.isv import compute_isv
        # Precomputed at build time (text_signals.add_text_signals) so the
        # browser dashboard never has to carry the raw description. Falls back
        # to scanning the text for callers that still hold it: CLI runs off the
        # DB, older witnesses, bare rows in tests.
        if _has("text_import_pending"):
            pending = int(_num(g("text_import_pending")))
        else:
            from src.analytics.valuations import _import_flags
            _imp, _leg, pending = _import_flags(g("title") or "", g("description") or "",
                                                g("origin"))
        if pending:
            ry = g("year")
            res = compute_isv(g("co2_g_km"), g("engine_cc"), g("fuel_type"),
                              int(ry) if ry is not None and pd.notna(ry) else None)
            if res and res.get("isv_eur"):
                isv_eur = float(res["isv_eur"])
    except Exception:  # noqa: BLE001 — ISV is best-effort; never break a verdict
        isv_eur = 0.0

    # ---- Step 5b: condition NLP — disclosed minor faults (2026-06-25 audit).
    # The spec-only model can't see "check-engine on / catalisador a precisar /
    # precisa de reparação" — these land at damage_severity 1 (normal wear) yet
    # are real €-costs that erase a thin flip margin. Never blocks a verdict;
    # adds to repair_cost so it flows through net margin.
    #
    # Detection is precomputed (text_minor_fault, carried via Recommendations
    # _extra_cols); only the €-sizing, which needs the asking price, happens
    # here. Same fallback as the ISV flags.
    if _has("text_minor_fault"):
        flag = g("text_minor_fault")
        fault_cost, fault_flag = fault_cost_from_flag(
            flag if isinstance(flag, str) and flag else None, price)
    else:
        fault_cost, fault_flag = minor_fault_cost(
            g("title") or "", g("description") or "", price)
    if fault_cost > 0:
        repair_cost += fault_cost
        components["condition_fault_cost_eur"] = round(fault_cost, 0)
        components["condition_fault"] = fault_flag
        reasons.append(f"−€{fault_cost:.0f} disclosed fault ({fault_flag})")

    net_margin = raw_margin - repair_cost - fees - isv_eur
    net_margin_pct = (net_margin / predicted_corrected) * 100 if predicted_corrected else 0.0
    components["net_margin_eur"] = round(net_margin, 0)
    components["net_margin_pct"] = round(net_margin_pct, 1)
    components["repair_cost_eur"] = round(repair_cost, 0)
    components["fees_eur"] = round(fees, 0)
    components["isv_eur"] = round(isv_eur, 0)
    if isv_eur:
        reasons.append(f"−€{isv_eur:.0f} ISV (importado por legalizar)")

    if net_margin_pct < _MIN_NET_MARGIN_PCT:
        reasons.append(
            f"net margin {net_margin_pct:.1f}% below {_MIN_NET_MARGIN_PCT:.0f}% floor"
        )
        return Decision(VERDICT_SKIP, max(0.0, net_margin_pct), reasons, components)

    # ---- Step 6: position vs P10/P50.
    if fair_low is not None and price <= fair_low:
        reasons.append(f"ask €{price:,.0f} ≤ P10 €{fair_low:,.0f} — outlier-buy zone")
        band_conf *= 1.15
    elif predicted is not None and price > predicted:
        reasons.append("ask above P50 even before correction")
        return Decision(VERDICT_REJECT, 0.0, reasons, components)
    else:
        reasons.append("ask between P10 and P50 — fair value zone")

    # ---- Step 7: market direction.
    trend_pct = _lookup_with_fallback(ctx.trend_90d_pct, brand, model, gen)
    components["trend_90d_pct"] = None if pd.isna(trend_pct) else round(trend_pct, 2)
    expected_drop_pct = 0.0
    if not pd.isna(trend_pct):
        if trend_pct < _MAX_SOFTENING_PCT:
            # Market falling fast: only proceed if margin is >2× expected drop.
            expected_drop_pct = abs(trend_pct)
            if net_margin_pct < 2 * expected_drop_pct:
                reasons.append(
                    f"segment softening {trend_pct:+.1f}%/90d, net margin "
                    f"{net_margin_pct:.1f}% < 2× drop"
                )
                return Decision(VERDICT_SKIP, net_margin_pct, reasons, components)
            reasons.append(f"segment softening {trend_pct:+.1f}%/90d but margin still covers 2× drop")
        elif trend_pct < 0:
            expected_drop_pct = abs(trend_pct)
            reasons.append(f"segment slightly soft {trend_pct:+.1f}%/90d — discounted")
        else:
            reasons.append(f"segment firming {trend_pct:+.1f}%/90d")

    # ---- Step 8 + 9: liquidity gates. (dom_med / fast_share were looked
    # up earlier in step 5 so the fees holding-cost can use them.)
    components["dom_median"] = None if pd.isna(dom_med) else round(dom_med, 0)
    components["dom_fast_share"] = None if pd.isna(fast_share) else round(fast_share, 2)

    velocity_conf = 1.0
    if not pd.isna(dom_med):
        if dom_med > _DOM_LIMIT_DAYS:
            reasons.append(f"median DoM {dom_med:.0f}d > {_DOM_LIMIT_DAYS}d — capital trap")
            return Decision(VERDICT_SKIP, net_margin_pct, reasons, components)
        if dom_med > 60:
            if net_margin_pct < _MIN_NET_MARGIN_PCT_SLOW:
                reasons.append(
                    f"slow segment (DoM {dom_med:.0f}d) → margin floor "
                    f"raised to {_MIN_NET_MARGIN_PCT_SLOW:.0f}%"
                )
                return Decision(VERDICT_SKIP, net_margin_pct, reasons, components)
            reasons.append(f"slow segment (DoM {dom_med:.0f}d), margin still clears")
            velocity_conf = 0.85
        elif dom_med <= 30:
            velocity_conf = 1.1
            reasons.append(f"fast segment (DoM {dom_med:.0f}d)")


    # ---- Step 9b: per-listing hazard signal (from src.analytics.hazard).
    # Refines the segment-level dom_median / fast_share above with a
    # per-listing P(sold ≤ horizon) — same Golf in Porto can score 0.45
    # at €18k and 0.92 at €11k because price-vs-fair-value is the
    # dominant feature. Conservative thresholds: only the tails of the
    # v2 production distribution (median 0.52) trigger a multiplier so
    # we don't double-count signals that already correlate with the
    # segment-level inputs.
    prob_sold = g("prob_sold_within_horizon")
    if prob_sold is not None and pd.notna(prob_sold):
        prob_sold = float(prob_sold)
        components["prob_sold_within_horizon"] = round(prob_sold, 2)
        if prob_sold >= _HAZARD_FAST_PROB:
            velocity_conf *= 1.10
            reasons.append(
                f"per-listing P(sold≤30d)={prob_sold:.2f} — fast (hazard)"
            )
        elif prob_sold <= _HAZARD_SLOW_PROB:
            velocity_conf *= 0.85
            reasons.append(
                f"per-listing P(sold≤30d)={prob_sold:.2f} — slow (hazard)"
            )

    # ---- Step 10–13: seller signals (deal-quality multipliers).
    motivated_conf = 1.0
    days_listed = g("days_listed")
    price_change = g("price_change_eur")
    if pd.notna(days_listed) and days_listed and float(days_listed) > 30 and \
       pd.notna(price_change) and float(price_change) < 0:
        motivated_conf *= 1.15
        reasons.append(f"motivated seller: {int(days_listed)}d listed, dropped €{abs(float(price_change)):,.0f}")
    elif pd.notna(days_listed) and days_listed and float(days_listed) > 60:
        motivated_conf *= 1.05
        reasons.append(f"long-listed ({int(days_listed)}d) — negotiation room likely")

    urgency = g("urgency")
    if isinstance(urgency, str):
        if urgency == "high":
            motivated_conf *= 1.15
            reasons.append("seller urgency: high")
        elif urgency == "medium":
            motivated_conf *= 1.05
            reasons.append("seller urgency: medium")

    exit_penalty = 1.0
    if _is_truthy(g("warranty")):
        exit_penalty *= 1.05
        reasons.append("warranty present — easier resale")
    if _is_truthy(g("first_owner_selling")):
        exit_penalty *= 1.05
        reasons.append("first-owner sale — easier resale")
    if _is_truthy(g("taxi_fleet_rental")):
        exit_penalty *= 0.92
        reasons.append("taxi/rental history — exit penalty")
    n_owners = g("desc_mentions_num_owners")
    if pd.notna(n_owners) and n_owners and int(n_owners) >= 3:
        exit_penalty *= 0.95
        reasons.append(f"{int(n_owners)} prior owners — exit penalty")

    # Photo-damage probability as a RANKING weight, not a veto (2026-08-24).
    #
    # The same score used to gate the feed outright and was wrong four times
    # out of five doing it: precision 0.20 on a stratified sample of production
    # photos, 571 of 20 497 active listings removed. But precision at a
    # threshold and ordering quality are different properties, and the ordering
    # holds up — on 33 held-out hand-labelled photos it ranks damaged above
    # clean with ROC-AUC 0.74. So it belongs here, next to the taxi-history and
    # many-owners penalties, expressing the same idea: likely body damage makes
    # a car harder to resell.
    #
    # Deliberately gentle. A signal that is right ~3 times in 4 must not move a
    # listing further than "was a rental" does (0.92), so the worst case is
    # capped at _PHOTO_DAMAGE_MAX_PENALTY and scales linearly with the score.
    # It nudges the ordering; it never decides.
    photo_damage_p = g("photo_damage_p")
    if pd.notna(photo_damage_p):
        try:
            p_dmg = max(0.0, min(1.0, float(photo_damage_p)))
        except (TypeError, ValueError):
            p_dmg = 0.0
        if p_dmg > _PHOTO_DAMAGE_FLOOR:
            span = (p_dmg - _PHOTO_DAMAGE_FLOOR) / (1.0 - _PHOTO_DAMAGE_FLOOR)
            exit_penalty *= 1.0 - _PHOTO_DAMAGE_MAX_PENALTY * span
            reasons.append(f"photos suggest body damage (p={p_dmg:.2f}) — exit penalty")

    # ---- Step 14: expected profit + score.
    expected_drop_eur = price * (expected_drop_pct / 100)
    expected_profit = (net_margin - expected_drop_eur) * exit_penalty
    expected_profit_pct = (expected_profit / predicted_corrected) * 100 if predicted_corrected else 0.0

    sample_conf = min(sample / _SAMPLE_CONF_DIVISOR, 1.0)
    # Low-feature-confidence floor — bites even when no band shipped
    # (band-widening above is a no-op then), so the penalty can't be bypassed.
    feature_conf = _LOW_FEATURE_CONF if low_feature_conf else 1.0
    confidence = (
        band_conf * sample_conf * calibration_conf
        * motivated_conf * velocity_conf * feature_conf
    )
    score = expected_profit_pct * confidence

    components["expected_profit_eur"] = round(expected_profit, 0)
    components["expected_profit_pct"] = round(expected_profit_pct, 1)
    components["confidence"] = round(confidence, 2)
    components["score"] = round(score, 1)

    # ---- Step 15: verdict bucket.
    if score >= _BUY_SCORE:
        verdict = VERDICT_BUY
    elif score >= _WATCH_SCORE:
        verdict = VERDICT_WATCH
    else:
        verdict = VERDICT_SKIP

    return Decision(verdict, round(score, 1), reasons, components)


def decide_many(
    signals_df: pd.DataFrame,
    ctx: DecisionContext,
) -> pd.DataFrame:
    """Vectorised wrapper — returns a frame aligned to ``signals_df.index``
    with verdict / score / top-3 reasons columns. Internally it still
    loops; profile shows ~3 ms per row on the production active set,
    which is negligible compared to the surrounding chart renders."""
    if signals_df is None or signals_df.empty:
        return pd.DataFrame(columns=["olx_id", "verdict", "score", "reasons"])
    out = []
    for _, row in signals_df.iterrows():
        d = decide(row, ctx)
        out.append({
            "olx_id": row.get("olx_id"),
            "verdict": d.verdict,
            "score": d.score,
            "reasons": d.reasons,
            "components": d.components,
        })
    return pd.DataFrame(out)
