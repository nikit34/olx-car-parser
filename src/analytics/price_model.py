"""LightGBM price model with quantile regression, cross-validation, and persistence.

Uses all available features including LLM-extracted fields (accident,
condition, RHD, etc.) and market data (avg_days_to_sell).

Three models: median (predicted price), 10th percentile (low), 90th percentile (high).
LightGBM handles NaN natively and supports native categorical features.

Cross-validation provides MAE/MAPE/R² quality metrics.  Model can be
saved/loaded to avoid retraining on every dashboard visit.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics.ad_expiry import GONE

# joblib / lightgbm / sklearn are all unavailable under Pyodide unless we
# explicitly pin them in the stlite ``requirements``. The dashboard only
# calls ``load_metrics_history`` from this module — a pure-JSON reader —
# so we tolerate missing libs at import time and let the training / predict
# functions fail at call site instead. CPython server-side callers (CLI,
# alerts, build_dashboard_data.py) have all libs installed and work as before.
try:
    import joblib  # noqa: F401
except ImportError:
    joblib = None  # type: ignore[assignment]
try:
    import lightgbm as lgb  # noqa: F401
except ImportError:
    lgb = None  # type: ignore[assignment]
try:
    from sklearn.inspection import permutation_importance  # noqa: F401
    from sklearn.isotonic import IsotonicRegression  # noqa: F401
    from sklearn.metrics import make_scorer, mean_pinball_loss  # noqa: F401
    from sklearn.model_selection import KFold  # noqa: F401
except ImportError:
    permutation_importance = None  # type: ignore[assignment]
    IsotonicRegression = None  # type: ignore[assignment]
    make_scorer = None  # type: ignore[assignment]
    mean_pinball_loss = None  # type: ignore[assignment]
    KFold = None  # type: ignore[assignment]


_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data"
_MODEL_PATH = _MODEL_DIR / "price_model.joblib"
_METRICS_PATH = _MODEL_DIR / "price_metrics.json"
_IMPORTANCE_PATH = _MODEL_DIR / "price_importance.json"
_GROUPED_IMPORTANCE_PATH = _MODEL_DIR / "price_grouped_importance.json"
_SHAP_IMPORTANCE_PATH = _MODEL_DIR / "price_shap_importance.json"
_ARTIFACT_FILES = {
    "model": "price_model.joblib",
    "metrics": "price_metrics.json",
    "importance": "price_importance.json",
    "grouped_importance": "price_grouped_importance.json",
    "shap_importance": "price_shap_importance.json",
}
_DEFAULT_ARTIFACT_PATHS = {key: _MODEL_DIR / name for key, name in _ARTIFACT_FILES.items()}
_HOME_COUNTRY = "PT"
_MODEL_MAX_AGE_HOURS = 24
_MIN_CATEGORY_COUNT = 3
_OTHER_CATEGORY = "__other__"
# Bumped whenever the bundle on-disk shape changes (feature list, log target,
# CQR semantics, OOF preds, etc.). load_model rejects mismatches so the
# dashboard can't accidentally consume an artifact trained against a different
# feature set or target transform.
# v4: rule-based damage signals + TF-IDF text PCs + per-bucket conformal_q +
# monotonic constraints + inverse-log sample weights
# v5: LLM-extracted damage_severity (0-3) — replaces the rule-based score's
# role as the primary damage feature. Keyword rules stay as a cheap backup.
# v7: drop near-zero LLM/text features (ablation 2026-04). The columns
# stopped feeding the model, but the TF-IDF→SVD pipeline and damage-keyword
# scan kept running on every train/predict for nothing.
# v8: drop the dead pipeline + helpers entirely. Bundle no longer carries
# `text_pipeline`; `_prepare_X` stops fitting a TF-IDF/SVD on every call.
# v12: add `enc_plat` (credibility-smoothed brand+generation target-encoding).
# v13: REMOVE enc_plat from the feature set — it held ~54% of model gain yet
# washed on the time-aware forward split (turning it off gave ΔMAPE ≈ 0, CI∋0,
# coverage unchanged, both before and after the spec-dropout retrain), i.e.
# target-leakage self-correlation that masked the real drivers
# (project_missing_feature_overprediction). _ALL_FEATURES shrinks by one →
# load_model rejects v12 bundles, forcing a retrain. The platform-encoding
# plumbing was fully removed in the same change.
_SCHEMA_VERSION = 13
# Fraction of the dataset (newest rows by first_seen_at) used as the
# time-honest conformal calibration window. Random-KFold CQR mixes
# time-adjacent rows across folds and over-estimates coverage on real future
# listings — backtest showed 80% nominal coverage delivering 61–69% on
# tomorrow's data. Calibrating on a held-out time-tail closes that gap.
_TIME_CALIBRATION_FRAC = 0.2


NUMERIC_FEATURES = [
    "year", "mileage_km", "engine_cc", "horsepower",
    "avg_days_to_sell",
    "photo_count", "description_length", "seats",
    # v9: flipper-detection primitives. The 2026-05-05 pilot study and
    # design discussion concluded that *plate_readable* alone is too
    # noisy (43% obscuring rate dominated by privacy-conscious private
    # sellers, not actual flippers), but the combination of
    # ``seller_listings_count_90d`` (rotation rate from the listings
    # table) and ``plate_obscured`` (= plate_readable=False AND
    # n_exterior >= 5, threshold defended in computed_columns.py) carries
    # complementary signal: rotation captures TIME-axis flipper activity,
    # plate captures SELLER-BEHAVIOR. Raw signals fed in (not the
    # ``flipper_score`` composite from src/analytics/flipper.py) so the
    # tree can learn the interaction itself instead of inheriting our
    # arbitrary weights.
    #
    # Both float NaN until ``backfill_sellers`` (resolves seller_uuid)
    # and ``verify-photos --backfill-plates`` (computes plate fields)
    # finish their first passes on the production corpus. LightGBM
    # handles missing values natively, so these features only contribute
    # to splits once data is there. Permutation-importance in the next
    # ablation pass (post-backfill) determines whether they survive the
    # 0.003 threshold the team has applied to all soft signals since v7.
    "seller_listings_count_90d",
    "plate_obscured",
    # v13: enc_plat (brand+generation target-encoding) REMOVED. It was a v12 add
    # that washed on the time-aware holdout; after the spec-dropout retrain
    # (project_missing_feature_overprediction) an ablation showed it actively
    # HARMS — removing it improves MAPE (ALL −0.23, CI [−0.44,−0.03]; PHEV −0.83).
    # A redundant coarse aggregate the dropout-trained model is better without.
    # The _platform_* helpers + _PLAT_CRED_K were fully removed in the same change.
    # NOTE: price-history features (num_price_drops, max_drop_pct,
    # price_drop_velocity, days_since_last_drop) are intentionally excluded.
    # They are post-hoc — known only after observing the listing for days —
    # and create circular logic: model learns "listings that dropped are
    # cheaper" instead of explaining price from the car's own attributes.
    # Dashboard still displays them as separate indicators.
    #
    # NOTE: LLM-extracted damage_severity and rule-based damage_score were
    # dropped in schema v7 — the 2026-04 ablation showed median permutation
    # importance ≤ 0.002 and removing them gave +0.7 % MAPE drift inside
    # CV noise while improving tail pinball. text_pc_0..7 (TF-IDF→SVD on
    # title+description) dropped for the same reason — none of the 8
    # components ranked above 0.003. The TF-IDF pipeline + damage-keyword
    # scan are gone in v8 (no callers, no consumers).
]

BOOL_FEATURES: list[str] = []
# All boolean LLM/rule signals were dropped in schema v7 — see ablation
# note above. desc_mentions_*, right_hand_drive, taxi_fleet_rental,
# warranty, first_owner_selling, title_has_parts_only,
# title_has_severe_damage all sat at near-zero permutation importance.
# (``plate_obscured`` is exposed as nullable bool by ``computed_columns``
# but enters the model via NUMERIC_FEATURES — _prepare_X coerces it to
# {0.0, 1.0, NaN} and lets LightGBM treat NaN-handling natively.)

CATEGORICAL_FEATURES = [
    "brand", "model", "fuel_type", "transmission", "segment",
    "generation",
    "district", "sub_model", "trim_level",
    # urgency and mechanical_condition (LLM-inferred) dropped in v7.
    # color, drive_type, doors dropped in v11 (schema v11, 2026-05-10).
    # Ablation on 18,376 listings: dropping all three improved R² +0.001,
    # MAE −7 €, conformal_q_pct −0.6 pp (≈120 € narrower interval on a
    # 20k € car), and cut training time 2.9× (186→64s). drive_type alone
    # is recoverable from (brand, model, generation, segment, horsepower);
    # color and doors carried no signal at all (median permutation
    # importance ≤0.001). Raw fields still scraped and persisted —
    # dashboard listing cards still show them, relist matching still
    # uses them — they just don't enter the gradient-boosting model.
]

_ALL_FEATURES = NUMERIC_FEATURES + BOOL_FEATURES + CATEGORICAL_FEATURES

# Per-car "spec" features a buyer needs to value a car and that the model
# uses for the fine-grained adjustment away from the coarse
# brand+model+generation+year baseline. These are also the features that
# actually go missing in scraped listings — brand/model/generation/year are
# ~always present.
# When too few are present the model collapses to the coarse baseline and
# over-predicts with a deceptively tight band (audit 2026-06-08: a Mégane
# with no odometer predicted at €17.5k vs €11k market). Consumers read the
# ``spec_fill`` column predict_prices emits and abstain below a threshold —
# see ``decision._MIN_SPEC_FILL``.
DISCRIMINATIVE_SPEC_FEATURES = ["mileage_km", "horsepower", "engine_cc", "fuel_type"]


# --- Monotonic constraints -------------------------------------------------
# Domain priors: more mileage / damage / RHD / taxi-rental → cheaper; newer /
# warranty / first-owner → more expensive. LightGBM enforces these per-tree
# splits, which dramatically reduces variance in sparse subgroups (e.g. a
# 2003 Honda Civic with 50k km can otherwise produce nonsense). Categoricals
# get 0 (no constraint — ordering is arbitrary). horsepower-vs-price isn't
# strictly monotone (small electric cars are pricey) so leave 0.
_MONOTONE_BY_FEATURE: dict[str, int] = {
    "year": 1,
    "mileage_km": -1,
}


def _monotone_constraints() -> list[int]:
    return [_MONOTONE_BY_FEATURE.get(f, 0) for f in _ALL_FEATURES]


def _build_categorical_mapping(vals: pd.Series) -> dict[str, int]:
    """Build a stable mapping, grouping rare categories into __other__."""
    non_missing = vals.dropna().astype(str)
    if non_missing.empty:
        return {}

    counts = non_missing.value_counts()
    frequent = sorted(counts[counts >= _MIN_CATEGORY_COUNT].index.tolist())

    if len(frequent) < len(counts):
        values = [*frequent, _OTHER_CATEGORY]
    else:
        values = frequent

    return {value: i for i, value in enumerate(values)}


def _encode_categoricals(
    df: pd.DataFrame,
    cat_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Ordinal-encode categoricals for LightGBM."""
    out = df.copy()
    maps: dict[str, dict[str, int]] = cat_maps or {}

    for col in CATEGORICAL_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
            continue

        if col not in maps:
            maps[col] = _build_categorical_mapping(out[col])

        mapping = maps[col]
        encoded = pd.Series(np.nan, index=out.index, dtype=float)
        non_missing = out[col].notna()

        if non_missing.any():
            vals = out.loc[non_missing, col].astype(str)
            if _OTHER_CATEGORY in mapping:
                known = set(mapping)
                known.discard(_OTHER_CATEGORY)
                vals = vals.where(vals.isin(known), _OTHER_CATEGORY)
            encoded.loc[non_missing] = vals.map(mapping).astype(float)

        out[col] = encoded

    return out, maps


# --- Platform target-encoding (schema v12) — REMOVED in v13 ----------------
# enc_plat (credibility-smoothed brand|generation target-encoding) was dropped
# in v13: it held ~54% of model gain yet added nothing on the time-aware forward
# split (washed both before and after the spec-dropout retrain — turning it off
# gave ΔMAPE ≈ 0, CI∋0, coverage unchanged). It was target-leakage self-
# correlation that masked the real drivers' importance. See
# project_mileage_not_the_lever / scripts/sweep_constant.py.


def _prepare_X(
    df: pd.DataFrame,
    cat_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    """Prepare feature matrix from listings DataFrame.

    Returns (X_arr, cat_maps). cat_maps is the ordinal-encoding mapping
    fitted on this dataframe; pass it back in to reuse the encoding for
    new rows (CV folds, calibration slice, ``predict_prices``).
    """
    X = df.reindex(columns=_ALL_FEATURES).copy()

    for col in BOOL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype(float)

    for col in NUMERIC_FEATURES:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    X, maps = _encode_categoricals(X, cat_maps)
    X_arr = X[_ALL_FEATURES].values.astype(float)
    return X_arr, maps


_LGB_PARAMS = dict(
    # Ceiling only — the actual tree count comes from early stopping in CV
    # (`best_n_estimators`), so this just has to be high enough not to cap
    # the search.  On ~8k rows early stopping was pegged at 699/700 before
    # this bump, meaning the old cap was the bottleneck, not overfitting.
    n_estimators=2000,
    # max_depth and num_leaves must be consistent: a tree of depth d has at
    # most 2^d leaves (2^9=512 ≥ 41, fine).
    # v12 retune (2026-06-08): joint time-aware random search (scripts/
    # tune_lgb_params.py, 150 trials), HOLDOUT-confirmed ROBUST (5/8 top-CV
    # configs clear the untouched newest-30% holdout, 0 worse; ΔMAPE −0.32, CI
    # [−0.48,−0.16]). As the corpus grew, the old shallow/fast config was
    # under-capacity; deeper + slower-learning wins. See data/price_lgb_tuned.json.
    max_depth=9,           # was 6
    learning_rate=0.023,   # was 0.05
    min_child_samples=8,   # was 10
    reg_lambda=0.73,       # was 1.5
    num_leaves=41,         # was 31
    random_state=42,
    verbose=-1,
    n_jobs=-1,
    # NOTE: monotone_constraints intentionally NOT set here. LightGBM
    # rejects them with the ``quantile`` objective the tail models use, so
    # we apply them only to the median model (which uses ``regression_l1``,
    # whose loss minimum equals the α=0.5 pinball loss). See
    # _model_for_quantile() for the construction.
)


def _model_for_quantile(
    name: str, alpha: float, n_estimators: int,
) -> lgb.LGBMRegressor:
    """Build a quantile regressor with monotone constraints applied where
    LGBM allows them.

    Median uses the standard L2 ``regression`` objective so we can enforce
    domain priors (year↑ → price↑, mileage↑ → price↓, etc.). LGBM 4.6
    rejects monotone constraints with ``quantile`` AND with
    ``regression_l1``, so plain L2 is the only path. The optimum of L2 is
    the conditional mean rather than the median — but in log1p(price)
    space (which we train on) the conditional distribution is close to
    symmetric, so mean ≈ median. The tails keep the standard ``quantile``
    objective; LGBM doesn't let us apply monotone there, but the median's
    monotonic shape indirectly stabilizes them via the post-band-assembly
    sort anyway.
    """
    params = {**_LGB_PARAMS, "n_estimators": n_estimators}
    if name == "median":
        return lgb.LGBMRegressor(
            objective="regression",
            monotone_constraints=_monotone_constraints(),
            monotone_constraints_method="advanced",
            **params,
        )
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **params)


# Days-on-market tiers used to estimate the gap between last ask and the
# actual (unknown) sold price for inactive ``deactivation_reason == "sold"``
# listings. Cars that cleared quickly were likely priced near the market;
# slow movers were over-priced and the closing transaction probably came
# in lower. The discounts approximate typical PT used-car negotiation
# margins (3-7 %) padded for over-asking on the long-tail. Sample weights
# step down in parallel so a 200-day-old sold listing contributes less
# signal than a 5-day-old one — both the target estimate and our trust
# in it weaken with time-on-market.
#
# These numbers are heuristic; CI's time-aware backtest is the place to
# tune them. Default tiers were picked to keep median sold-target ≈ 95 %
# of last ask, matching aggregate price-drop telemetry on the 2026-05-03
# corpus (median price_change_pct on sold listings = -4.8 %).
_SOLD_TIERS = (
    # (max_days_inclusive, price_multiplier, sample_weight)
    (14,  1.00, 1.0),
    (60,  0.94, 1.0),
    (180, 0.91, 1.0),
    (365, 0.88, 1.0),
)
_SOLD_MAX_DAYS = 365  # rows beyond this are parser noise (e.g. 2915-day "sold")


def _sold_row_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows the sold-target adjustment applies to.

    An ad that ran out stays among them although nobody bought the car. Leaving
    those 31 355 rows out raised the mean error on cars above 15 000 euro that
    later went within two weeks from 15.4% to 17.0%, and on an earlier split
    from 15.3% to 16.5%, while the median error over all cars did not move.
    """
    if "is_active" not in df.columns or "deactivation_reason" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return (~df["is_active"].astype(bool).values) & (
        df["deactivation_reason"].astype(str).isin(GONE).values
    )


def _build_sold_target_adjustment(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row (target_multiplier, sample_weight) for sold-listing inclusion.

    Active rows pass through unchanged — multiplier=1.0, weight=1.0. Sold
    rows (``deactivation_reason == "sold"``) are scaled by their
    days-on-market bucket. Sold rows with bogus dates (negative or
    > _SOLD_MAX_DAYS) get weight=0 so LightGBM ignores them entirely
    rather than the row being silently dropped — keeps the index aligned
    with the rest of the training arrays.

    An optional ``was_relisted`` column marks originals whose car came back
    under a new id. Those never sold, so they also get weight=0; the relist
    row carries the same car at a fresher price.
    """
    n = len(df)
    multiplier = np.ones(n, dtype=float)
    weight = np.ones(n, dtype=float)

    sold_mask = _sold_row_mask(df)
    if not sold_mask.any():
        return multiplier, weight

    deactivated = pd.to_datetime(
        df.get("deactivated_at"), errors="coerce", utc=True,
    )
    first_seen = pd.to_datetime(
        df.get("first_seen_at"), errors="coerce", utc=True,
    )
    days = (deactivated - first_seen).dt.days.fillna(-1).values

    for i in np.where(sold_mask)[0]:
        d = days[i]
        if d < 0 or d > _SOLD_MAX_DAYS:
            weight[i] = 0.0
            continue
        for max_d, mult, w in _SOLD_TIERS:
            if d <= max_d:
                multiplier[i] = mult
                weight[i] = w
                break

    if "was_relisted" in df.columns:
        relisted = df["was_relisted"].fillna(False).astype(bool).values
        weight[sold_mask & relisted] = 0.0

    return multiplier, weight


def _compute_sample_weights(y_price: np.ndarray) -> np.ndarray:
    """Inverse-log sample weights so pinball loss is balanced across price
    tiers.

    Without weights, a €30k car contributes ~10× the absolute pinball loss
    of a €3k car for the same relative error — the optimizer over-fits the
    expensive end and under-fits the cheap segment. weight ∝ 1/log1p(price)
    re-scales contributions so a 10% miss costs roughly the same in loss
    regardless of price tier. Normalized so mean weight = 1, which keeps
    the absolute loss magnitude comparable to the unweighted baseline (so
    early-stopping thresholds don't have to be retuned).
    """
    y = np.maximum(y_price, 0).astype(float)
    raw = 1.0 / np.log1p(y + 1.0)  # +1 avoids 1/log1p(0) = inf
    if raw.sum() == 0:
        return np.ones_like(raw)
    return raw * (len(raw) / raw.sum())

_QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}
_EARLY_STOPPING_ROUNDS = 40
_MIN_N_ESTIMATORS = 50

# Missingness-aware training (project_missing_feature_overprediction, shipped
# 2026-06-09). On a fraction of the *fitting* rows (each CV fold + the final
# fit) we NaN a random subset (k∈{1..K}) of DISCRIMINATIVE_SPEC_FEATURES, so the
# median head learns an honest lower marginal and the low/high CQR heads learn
# to WIDEN when the per-car specs are absent — instead of collapsing to the
# coarse brand+model+generation+year baseline behind a deceptively tight band. Validated on a
# time-aware holdout (scripts/exp_feature_dropout.py): at frac 0.25 the stripped-
# row phantom-deal rate falls 34-41%→~16% and CQR coverage 70%→~80% is restored,
# at ~zero full-feature cost (MAPE Δ +0.02 [-0.21,+0.28]), robust across seeds.
# No new feature → no schema bump. Set frac to 0.0 to disable. The dropout is
# applied to fitting data ONLY (never to val/OOF/calibration rows, which keep
# real features so metrics + conformal q reflect honest serving behaviour).
_SPEC_DROPOUT_FRAC = 0.25
_SPEC_DROPOUT_SEED = 1234


def _apply_spec_dropout(
    df: pd.DataFrame, frac: float, rng: np.random.Generator,
) -> pd.DataFrame:
    """Return a copy of ``df`` with a random subset (k∈{1..K}) of the
    discriminative spec features NaN'd on ``frac`` of rows. Training-time
    augmentation only; the original is untouched and all other columns
    are preserved."""
    cols = [c for c in DISCRIMINATIVE_SPEC_FEATURES if c in df.columns]
    if frac <= 0 or not cols:
        return df
    d = df.copy()
    for c in cols:
        if d[c].dtype.kind in "iu":      # int → float so NaN is assignable
            d[c] = d[c].astype("float64")
    locs = [d.columns.get_loc(c) for c in cols]
    touched = np.flatnonzero(rng.random(len(d)) < frac)
    for i in touched:
        k = int(rng.integers(1, len(cols) + 1))
        for j in rng.choice(locs, size=k, replace=False):
            d.iat[int(i), int(j)] = np.nan
    return d


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Quantile (pinball) loss — the native metric for quantile regression."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


# Fixed price sanity bounds for training-row inclusion. These REPLACE the
# earlier [1st, 99th] percentile clip (schema ≤v13). The percentile clip
# discarded the cheapest and priciest ~1% of cars, so the tree never trained
# on the tails and developed a hard prediction FLOOR (~€1.5–2k) and CEILING
# (~€50k) — a GBM cannot predict outside its training-target range, and log vs
# raw target is a monotone relabel that cannot move either bound.
#
# Time-aware backtest on the 2026-07-17 corpus (61k rows, train ≤06-21 →
# newest 20% test, scripts sweep in exp_relax_clip) — swapping the percentile
# clip for these fixed bounds, everything else identical:
#   • LUXURY ceiling fixed: >€50k median bias −21.9% → −6.2%, MAPE 26.2 → 19.1%,
#     80% coverage 0.28 → 0.73  (the top ~1% >€76k the clip was cutting)
#   • cheap tail improved: <€2k median bias +22.6% → +14.4%, MAPE −3.6pp
#     (residual over-prediction is condition-blindness, not the clip — the
#     cheap-tail abstain/blend fix still stacks on top)
#   • €2–50k core unchanged (within-noise); overall R² 0.855 → 0.905
# Only ~1.7% more rows admitted (the real tails); the €300 floor + 10× swing +
# mileage-sanity steps still drop parts/scrap and data-entry noise (spot-check:
# the re-admitted €300–650 band is 1990s runners, not junk).
#
# No bundle-shape change (features/target/CQR semantics identical), so
# _SCHEMA_VERSION stays 13 — the currently-shipped bundle keeps loading; the
# next scheduled retrain picks this up. The €250k ceiling still caps genuine
# data-entry errors (corpus max was €284k).
_PRICE_FLOOR_EUR = 300.0
_PRICE_CEIL_EUR = 250_000.0


def _filter_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop outliers that would poison the quantile targets.

    Returns (filtered_df, drop_stats) for logging.  Filters:
      1. Price that moved 10× in either direction (data-entry noise, wrong currency)
      2. Prices outside [€300, €250k] fixed bounds — parts/scrap floor + data-entry
         ceiling. REPLACED the old 1st/99th percentile clip, which truncated the
         cheap/luxury tails and gave the model a hard floor+ceiling; see
         _PRICE_FLOOR_EUR / _PRICE_CEIL_EUR.
      3. km / max(age, 1) outside [500, 100 000] (implausible mileage)
    """
    start = len(df)
    out = df.copy()
    stats = {"start": start}

    # 1. 10× price swings from first known price
    if "first_price_eur" in out.columns:
        first = pd.to_numeric(out["first_price_eur"], errors="coerce")
        last = pd.to_numeric(out["price_eur"], errors="coerce")
        ratio = last / first.where(first > 0)
        extreme = (ratio >= 10) | (ratio <= 0.1)
        dropped = int(extreme.fillna(False).sum())
        if dropped:
            out = out[~extreme.fillna(False)]
        stats["dropped_10x_swing"] = dropped

    # 2. Fixed price sanity bounds (see _PRICE_FLOOR_EUR / _PRICE_CEIL_EUR).
    # Fixed — not percentile — so the model trains on the real cheap/luxury
    # tails instead of a truncated middle. Empty-safe (no quantile call).
    prices = pd.to_numeric(out["price_eur"], errors="coerce")
    price_mask = (prices >= _PRICE_FLOOR_EUR) & (prices <= _PRICE_CEIL_EUR)
    stats["dropped_price_bounds"] = int((~price_mask.fillna(False)).sum())
    out = out[price_mask.fillna(False)]

    # 3. Mileage sanity (km per year of age)
    current_year = datetime.now(timezone.utc).year
    years = pd.to_numeric(out["year"], errors="coerce")
    km = pd.to_numeric(out["mileage_km"], errors="coerce")
    age = (current_year - years).clip(lower=1)
    km_per_year = km / age
    implausible = (km_per_year < 500) | (km_per_year > 100_000)
    stats["dropped_mileage_sanity"] = int(implausible.fillna(False).sum())
    out = out[~implausible.fillna(False)]

    stats["kept"] = len(out)
    return out, stats


def _conformal_q_from_scores(
    scores: np.ndarray,
    target_coverage: float = 0.80,
) -> float:
    """The standard CQR quantile-of-scores formula, separated so both the
    random-KFold and time-aware paths use exactly the same statistic."""
    n = len(scores)
    if n == 0:
        return 0.0
    q_level = min(np.ceil(target_coverage * (n + 1)) / n, 1.0)
    return float(np.quantile(scores, q_level))


# Meta-features specific to the uncertainty model. They describe "how
# trustworthy is this listing's data" — orthogonal to the price-relevant
# fields used by the main quantile models. Listings with low completeness
# / few LLM-filled flags / no photos / bare-bones descriptions are exactly
# the rows where huge residuals come from in the cheap-price decile, so
# making the uncertainty model see them explicitly is the targeted fix.
_LLM_FLAG_COLS = (
    "desc_mentions_accident", "desc_mentions_repair",
    "desc_mentions_num_owners", "desc_mentions_customs_cleared",
    "right_hand_drive", "taxi_fleet_rental",
    "warranty", "first_owner_selling",
)


def _uncertainty_extra_features(df: pd.DataFrame) -> np.ndarray:
    """Per-row meta-features that signal listing-data trustworthiness.

    Returns an ``(n_rows, 3)`` float array with these columns:

      0. ``data_completeness`` — fraction of ``_ALL_FEATURES`` non-null.
         Mirrors the runtime helper used elsewhere; computed locally
         here to avoid circular dependence with ``compute_feature_completeness``.
      1. ``llm_flags_filled`` — count (0..8) of LLM-extracted flags
         that are non-null on this row. A serious seller fills these
         out; a salvage / call-only listing leaves them all blank.
      2. ``desc_quality`` — ``log1p(description_length) × log1p(photo_count)``.
         Captures the interaction "long description AND many photos →
         well-documented listing"; either alone is weaker.
    """
    n = len(df)
    if n == 0:
        return np.empty((0, 3))

    # 1. Data completeness — fraction of main-model features non-null.
    cols_present = [c for c in _ALL_FEATURES if c in df.columns]
    if cols_present:
        completeness = df[cols_present].notna().mean(axis=1).values
    else:
        completeness = np.zeros(n)

    # 2. LLM flag fill count.
    flag_count = np.zeros(n)
    for col in _LLM_FLAG_COLS:
        if col in df.columns:
            flag_count = flag_count + df[col].notna().astype(int).values

    # 3. Description × photo interaction.
    desc_len = df.get("description_length", pd.Series(0, index=df.index))
    photos = df.get("photo_count", pd.Series(0, index=df.index))
    desc_log = np.log1p(np.maximum(desc_len.fillna(0).values.astype(float), 0))
    photo_log = np.log1p(np.maximum(photos.fillna(0).values.astype(float), 0))
    desc_quality = desc_log * photo_log

    return np.column_stack([completeness, flag_count, desc_quality])


def _train_uncertainty_model(
    df_train: pd.DataFrame,
    X_train_main: np.ndarray,
    scores_train: np.ndarray,
    df_cal: pd.DataFrame,
    X_cal_main: np.ndarray,
    scores_cal: np.ndarray,
    cat_indices: list[int],
    target_coverage: float = 0.80,
) -> tuple[lgb.LGBMRegressor, float] | None:
    """Per-row CQR-score model + additive conformal correction.

    Trains a regressor ``s ≈ f(features)`` on one half of the cal-set
    where the target is the *signed* CQR score
    (``s_i = max(low_i − y_i, y_i − high_i)`` — negative when ``y`` lies
    safely inside the band, positive when outside). MAE objective keeps
    the fit robust to extreme outliers from salvage rows.

    On the held-out half computes the additive correction ``q_offset``
    such that ``coverage_at(g(x) + q_offset) ≈ target_coverage``. This
    is the classic locally-adaptive conformal recipe — the same
    statistical guarantee as the per-bucket scheme but with the bucket
    replaced by a learned per-row prediction.

    The final inference-time widening (built in ``_per_row_uncertainty_q``)
    is ``max(0, g(x) + q_offset)`` (floored against the global conformal q
    so we never shrink below the marginal-coverage value).

    Feature set is the main model's ``_ALL_FEATURES`` ⊕ three extra
    meta-features built by ``_uncertainty_extra_features`` (data
    completeness, LLM-flag fill count, description × photo interaction)
    that explicitly signal listing-data trustworthiness.

    Returns ``None`` when either half is too small to fit reliably —
    callers fall back to the per-bucket conformal q.
    """
    if len(X_train_main) < 30 or len(X_cal_main) < 20:
        return None

    extras_train = _uncertainty_extra_features(df_train)
    extras_cal = _uncertainty_extra_features(df_cal)
    X_train_unc = np.hstack([X_train_main, extras_train])
    X_cal_unc = np.hstack([X_cal_main, extras_cal])

    model = lgb.LGBMRegressor(
        objective="regression_l1",     # MAE — robust to score outliers
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_data_in_leaf=20,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        verbose=-1,
        random_state=42,
    )
    # Train on signed scores so rows safely inside the band (negative s)
    # contribute to lowering predicted q, not just zero them out — that's
    # what lets per-row q get *narrower* than per-bucket on easy rows.
    # Categorical indices are unchanged: the 3 extras are appended *after*
    # _ALL_FEATURES, all numeric, so cat_indices still points to the same
    # columns by position.
    model.fit(
        X_train_unc, scores_train,
        categorical_feature=cat_indices,
    )

    # Additive conformal correction: pick q_offset so that
    # Pr(s_i <= g(x_i) + q_offset) = target_coverage on the held-out half.
    # Equivalent to running the marginal conformal recipe on the residuals
    # (s_i - g(x_i)) instead of raw scores.
    pred_cal = model.predict(X_cal_unc)
    residuals = scores_cal - pred_cal
    q_offset = _conformal_q_from_scores(residuals, target_coverage=target_coverage)
    return model, float(q_offset)


def _per_row_uncertainty_q(
    df: pd.DataFrame,
    X_main: np.ndarray,
    uncertainty_model: lgb.LGBMRegressor,
    q_offset: float,
    floor_q: float,
) -> np.ndarray:
    """Predict per-row CQR widening: ``max(g(x) + q_offset, floor_q, 0)``.

    Builds the extended uncertainty-feature matrix on the fly by
    concatenating ``X_main`` (the prepared main-model features) with
    the 3 extras from ``_uncertainty_extra_features``. Caller passes
    the raw DataFrame so we can read ``description_length``,
    ``photo_count`` and the LLM-flag columns directly.

    The floor at ``floor_q`` (typically the global conformal q) keeps
    bands from collapsing to zero on rows where the regressor predicts
    very low scores. The floor at 0 prevents a *negative* widening,
    which would tighten the band — for rows where the model predicts
    "this row is well inside the band" we keep the original quantile
    edges, not narrower."""
    extras = _uncertainty_extra_features(df)
    X_unc = np.hstack([X_main, extras])
    raw = uncertainty_model.predict(X_unc) + q_offset
    return np.maximum(np.maximum(raw, 0.0), floor_q)


def _time_aware_conformal_q(
    df: pd.DataFrame,
    best_iters_per_q: dict[str, int],
    calibration_frac: float = _TIME_CALIBRATION_FRAC,
) -> tuple[
    float,
    dict[str, float],
    list[tuple[float, float, str]],
    tuple[lgb.LGBMRegressor, float] | None,
] | None:
    """Compute conformal_q from a time-honest holdout, globally, per
    price bucket, and as a per-row uncertainty model.

    Trains the three quantile models on the oldest ``(1 - calibration_frac)``
    of the data (sorted by ``first_seen_at``), predicts the newest fraction,
    and computes:
      - global q from all band-miss scores
      - bucket edges from the empirical decile distribution of the cal-set
        predicted prices (10 bins by default; falls back to the static
        5-bucket scheme on small data)
      - per-bucket q from scores grouped by those edges
      - per-row uncertainty model + q_scale (option C): a regressor that
        predicts the CQR score from features, trained on half the cal
        set and calibrated on the other half. Replaces the bucket-q
        lookup at inference time with a per-row width — addresses the
        bottleneck where 77% of deals end up NO_OPINION because the
        cheap-decile bucket-q is dominated by salvage outliers.

    Per-bucket q on dynamic deciles closes the within-bucket coverage gap
    the static 5-bucket scheme leaves — reliability curve showed deciles
    1-3 spanning 14pp of coverage even though they all sit inside the
    static ``<€3k`` bucket.

    Returns (global_q, per_bucket_q, bucket_edges, uncertainty_bundle)
    or None if the data lacks ``first_seen_at`` or is too small to split.
    ``uncertainty_bundle`` is ``(model, q_scale)`` when training
    succeeded, else ``None`` (the caller falls back to bucket-q).
    """
    if "first_seen_at" not in df.columns:
        return None
    sorted_df = df.copy()
    sorted_df["_fsa"] = pd.to_datetime(sorted_df["first_seen_at"], errors="coerce")
    sorted_df = sorted_df.dropna(subset=["_fsa"]).sort_values("_fsa").reset_index(drop=True)
    if len(sorted_df) < 200:
        return None

    cutoff = int(len(sorted_df) * (1 - calibration_frac))
    train = sorted_df.iloc[:cutoff]
    cal = sorted_df.iloc[cutoff:]
    if len(train) < 100 or len(cal) < 50:
        return None

    X_train, cat_maps = _prepare_X(train)
    X_cal, _ = _prepare_X(cal, cat_maps)
    y_train_price = train["price_eur"].astype(float).values
    y_train_log = np.log1p(np.maximum(y_train_price, 0))
    y_cal_log = np.log1p(np.maximum(cal["price_eur"].astype(float).values, 0))
    cat_indices = [_ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    sample_weight = _compute_sample_weights(y_train_price)

    # Need median preds too so we can bucketize the calibration rows by
    # predicted price (matches what predict_prices does at inference time).
    log_preds: dict[str, np.ndarray] = {}
    for name, alpha in _QUANTILES.items():
        model = _model_for_quantile(name, alpha, best_iters_per_q[name])
        model.fit(
            X_train, y_train_log,
            sample_weight=sample_weight,
            categorical_feature=cat_indices,
        )
        log_preds[name] = model.predict(X_cal)

    scores = np.maximum(
        log_preds["low"] - y_cal_log, y_cal_log - log_preds["high"],
    )
    global_q = _conformal_q_from_scores(scores)

    # Per-bucket q. Bucketize by predicted median in price space (what the
    # dashboard sees). Edges are dynamic deciles of the calibration-set
    # predicted prices — closes the within-bucket coverage gap the static
    # 5-bucket scheme leaves. Falls back to the static scheme on tiny sets.
    cal_pred_price = np.expm1(log_preds["median"])
    bucket_edges = _compute_decile_edges(cal_pred_price)
    bucket_labels = _bucketize_price(cal_pred_price, edges=bucket_edges)
    per_bucket: dict[str, float] = {}
    for label in set(bucket_labels):
        if label is None:
            continue
        mask = np.array([b == label for b in bucket_labels])
        if mask.sum() < 30:
            continue  # too few rows for a reliable per-bucket q
        per_bucket[label] = _conformal_q_from_scores(scores[mask])

    # Per-row uncertainty model (option C). Split the cal-set in half:
    # first half trains ``score = f(features)``, second half calibrates
    # the global q_scale so empirical 80% coverage holds. Falls back to
    # None if either half is too small — caller then keeps bucket-q.
    uncertainty_bundle: tuple[lgb.LGBMRegressor, float] | None = None
    n_cal = len(X_cal)
    if n_cal >= 50:
        half = n_cal // 2
        cal_df = cal.reset_index(drop=True)
        uncertainty_bundle = _train_uncertainty_model(
            cal_df.iloc[:half], X_cal[:half], scores[:half],
            cal_df.iloc[half:], X_cal[half:], scores[half:],
            cat_indices,
        )

    return global_q, per_bucket, bucket_edges, uncertainty_bundle


# Default bucket boundaries used when no decile edges are stored in the
# bundle (e.g. a tiny synthetic test set, or a v5 bundle predating decile
# persistence). 5 fixed price ranges, kept in sync with
# src.analytics.model_eval._PRICE_BUCKETS for the diagnostic side.
_DEFAULT_BUCKET_EDGES: list[tuple[float, float, str]] = [
    (0, 3000, "<€3k"),
    (3000, 7000, "€3–7k"),
    (7000, 15000, "€7–15k"),
    (15000, 30000, "€15–30k"),
    (30000, float("inf"), "€30k+"),
]
# How many dynamic deciles to compute when training data is large enough.
# 10 is fine-grained enough to close the within-bucket coverage gap shown by
# the reliability curve, while keeping ~480 samples per bin on the local DB
# (enough for a stable 80th-percentile q estimate).
_DECILE_BUCKETS = 10
# Below this row count we fall back to the 5-bucket default — a fixed edge
# set is more reliable than 10 deciles each holding 5–20 samples.
_MIN_ROWS_FOR_DECILES = 200


def _compute_decile_edges(
    predicted_prices: np.ndarray,
    n_bins: int = _DECILE_BUCKETS,
) -> list[tuple[float, float, str]]:
    """Build dynamic bucket edges from the empirical distribution of predicted
    prices on the calibration set. Edges are emitted as (low, high, label)
    triples matching the static-edge format so downstream lookup logic stays
    identical.

    Falls back to the static 5-bucket scheme when there are too few rows for
    a stable decile estimate, or when many predictions tie at the same value
    (which would collapse multiple deciles to identical edges).
    """
    valid = predicted_prices[~np.isnan(predicted_prices)]
    if len(valid) < _MIN_ROWS_FOR_DECILES:
        return list(_DEFAULT_BUCKET_EDGES)

    # n_bins-1 internal edges → n_bins buckets. Skip the first/last quantiles
    # because we want bucket extents to span (-inf, +inf) on the ends.
    quantiles = np.linspace(1.0 / n_bins, 1.0 - 1.0 / n_bins, n_bins - 1)
    edges = list(np.quantile(valid, quantiles))

    # Collapse consecutive identical edges (happens when a price is hugely
    # over-represented, e.g. dealers listing many cars at €9999). If we lose
    # too many bins this way, fall back to the static scheme.
    deduped: list[float] = []
    for e in edges:
        if not deduped or e > deduped[-1]:
            deduped.append(float(e))
    if len(deduped) < n_bins - 2:
        return list(_DEFAULT_BUCKET_EDGES)

    bounds = [-float("inf"), *deduped, float("inf")]
    out: list[tuple[float, float, str]] = []
    for i in range(len(bounds) - 1):
        low, high = bounds[i], bounds[i + 1]
        # Human-readable label using the actual € range. For the leftmost
        # bin we render "<€X" and for the rightmost ">=€Y" so users
        # reading metrics don't see "-inf" garbage.
        if low == -float("inf"):
            label = f"<€{high:,.0f}"
        elif high == float("inf"):
            label = f"≥€{low:,.0f}"
        else:
            label = f"€{low:,.0f}–{high:,.0f}"
        out.append((low, high, label))
    return out


def _bucketize_price(
    values: np.ndarray,
    edges: list[tuple[float, float, str]] | None = None,
) -> list[str | None]:
    """Map an array of prices to bucket labels for class-conditional CQR.
    Uses *edges* when supplied (e.g. dynamic deciles persisted in the model
    bundle), or the static 5-bucket fallback otherwise."""
    bucket_edges = edges if edges is not None else _DEFAULT_BUCKET_EDGES
    out: list[str | None] = []
    for v in values:
        label: str | None = None
        if not np.isnan(v):
            for low, high, name in bucket_edges:
                if low <= v < high:
                    label = name
                    break
        out.append(label)
    return out


def _per_row_conformal_q(
    predicted_price: np.ndarray,
    global_q: float,
    per_bucket_q: dict[str, float],
    edges: list[tuple[float, float, str]] | None = None,
) -> np.ndarray:
    """Look up the per-row conformal_q based on the predicted-price bucket.

    Rows whose bucket has no calibrated q (small bucket, or predicted price
    out of range) fall back to the global q. Pass *edges* to use dynamic
    decile boundaries persisted in the model bundle; without it the static
    5-bucket scheme is used.
    """
    labels = _bucketize_price(predicted_price, edges=edges)
    out = np.full(len(predicted_price), float(global_q))
    for i, label in enumerate(labels):
        if label is not None and label in per_bucket_q:
            out[i] = per_bucket_q[label]
    return out


_IMPORTANCE_MAX_ROWS = 5000
_IMPORTANCE_SEED = 4242


def _importance_rows(n_rows: int, fold_idx: int) -> np.ndarray:
    if n_rows <= _IMPORTANCE_MAX_ROWS:
        return np.arange(n_rows)
    rng = np.random.default_rng(_IMPORTANCE_SEED + fold_idx)
    return np.sort(rng.choice(n_rows, _IMPORTANCE_MAX_ROWS, replace=False))


def _cv_metrics(
    df: pd.DataFrame,
    n_splits: int = 5,
    n_perm_repeats: int = 10,
) -> tuple[
    dict, dict[str, int], np.ndarray, IsotonicRegression | None,
    tuple[lgb.LGBMRegressor, float] | None,
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
]:
    """K-fold CV for all three quantile models with per-fold categorical
    encoding (no leakage) and early stopping to tune n_estimators.

    Models are trained in log1p(price) space (heavy-tailed targets bias raw-EUR
    pinball toward expensive listings; log-target evens the influence and
    typically improves MAPE on the cheap end). User-facing metrics (MAE, MAPE,
    R², pinball) are reported on the price scale by back-transforming OOF
    predictions with expm1.

    Three importance frames are computed on val folds inside the same loop —
    each fold model scores its held-out slice, so in-sample bias disappears.
    Cost is essentially zero extra fits (fold models are already trained for
    OOF preds + early-stop), just extra predicts on permuted inputs:
      * cv_perm_df       — per-feature permutation (single column shuffled)
      * cv_grouped_df    — block permutation over `_FEATURE_GROUPS`
                           (correlated features shuffled together)
      * cv_shap_df       — mean(|TreeSHAP|) via LGBM `pred_contrib=True`,
                           inherently correlation-aware

    Returns:
      metrics: dict of CV metrics for the dashboard
      suggested: per-quantile early-stop iteration counts (log-pinball converges
                 at different rates for α=0.1/0.5/0.9, so each tail tunes its own)
      oof_band: (3, n) array of [low, median, high] OOF predictions in price
                space — already calibrated with conformal_q, sorted to repair
                crossings, and clamped at 0. Indexed by df row position.
      median_calibrator: isotonic post-cal for the median quantile.
      uncertainty_bundle: per-row CQR widening bundle or None.
      cv_perm_df, cv_grouped_df, cv_shap_df: CV-honest importance frames.
    """
    raw_price = df["price_eur"].values.astype(float)
    # Apply the same sold-listing target discount + sample-weight haircut
    # the final fit uses, so CV metrics reflect the actual training
    # objective. Active rows pass through unchanged.
    sold_mult, sold_w = _build_sold_target_adjustment(df)
    y_all = raw_price * sold_mult
    # Train on log1p — clamp at 0 first so log1p never sees a negative input
    # (filter step normally already enforces this, but be defensive)
    y_log = np.log1p(np.maximum(y_all, 0))
    sample_weight_all = _compute_sample_weights(y_all) * sold_w
    n_splits = min(n_splits, max(2, len(df) // 20))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    cat_indices = [_ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]

    # OOF in log space (raw model output, before back-transform)
    oof_log = {name: np.full(len(y_all), np.nan) for name in _QUANTILES}
    best_iters: dict[str, list[int]] = {name: [] for name in _QUANTILES}

    # Honest-importance accumulators. Each fold contributes its val-fold view;
    # we average after the loop. Same scoring convention as the OOF metrics
    # above (pinball loss in log space, sample-weighted), so the numbers are
    # directly comparable across quantiles.
    n_features = len(_ALL_FEATURES)
    feat_to_idx = {f: i for i, f in enumerate(_ALL_FEATURES)}
    expanded_groups = _expand_groups(_FEATURE_GROUPS)
    perm_accum = {name: np.zeros(n_features) for name in _QUANTILES}
    grouped_perm_accum: dict[str, dict[str, float]] = {
        name: {g: 0.0 for g in expanded_groups} for name in _QUANTILES
    }
    shap_abs_sum = {name: np.zeros(n_features) for name in _QUANTILES}
    shap_n: dict[str, int] = {name: 0 for name in _QUANTILES}

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(df)):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        # Fit the categorical maps on the FULL train fold (no category loss),
        # then build the fitting matrix from a spec-dropout-augmented copy. val
        # rows keep real features so OOF preds + conformal q reflect honest
        # serving behaviour.
        _, cat_maps_fold = _prepare_X(train_df)
        train_df_aug = _apply_spec_dropout(
            train_df, _SPEC_DROPOUT_FRAC, np.random.default_rng(_SPEC_DROPOUT_SEED + fold_idx),
        )
        X_train, _ = _prepare_X(train_df_aug, cat_maps_fold)
        X_val, _ = _prepare_X(val_df, cat_maps_fold)
        y_train_log = y_log[train_idx]
        y_val_log = y_log[val_idx]
        sw_train = sample_weight_all[train_idx]
        sw_val = sample_weight_all[val_idx]
        imp_rows = _importance_rows(len(val_idx), fold_idx)
        X_imp = X_val[imp_rows]
        y_imp_log = y_val_log[imp_rows]
        sw_imp = sw_val[imp_rows]

        for name, alpha in _QUANTILES.items():
            model = _model_for_quantile(
                name, alpha, _LGB_PARAMS["n_estimators"],
            )
            model.fit(
                X_train, y_train_log,
                sample_weight=sw_train,
                eval_set=[(X_val, y_val_log)],
                eval_sample_weight=[sw_val],
                categorical_feature=cat_indices,
                callbacks=[lgb.early_stopping(_EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            base_val_pred = model.predict(X_val)
            oof_log[name][val_idx] = base_val_pred
            best_iters[name].append(
                int(model.best_iteration_ or _LGB_PARAMS["n_estimators"])
            )

            # CV permutation importance — sklearn helper handles n_repeats +
            # parallelism. Different seed per fold so the val-fold shuffles
            # aren't identical across folds.
            scorer = make_scorer(
                mean_pinball_loss, alpha=alpha, greater_is_better=False,
            )
            perm_result = permutation_importance(
                model, X_imp, y_imp_log,
                n_repeats=n_perm_repeats,
                random_state=42 + fold_idx,
                n_jobs=1,
                scoring=scorer,
                sample_weight=sw_imp,
            )
            perm_accum[name] += perm_result.importances_mean

            # CV grouped permutation — synchronized intra-group shuffle on
            # val rows. Same baseline (no perm) loss subtracted; same set
            # of permutations reused across groups for apples-to-apples.
            base_loss = mean_pinball_loss(
                y_imp_log, base_val_pred[imp_rows], alpha=alpha, sample_weight=sw_imp,
            )
            rng = np.random.default_rng(42 + fold_idx)
            perms = [rng.permutation(len(X_imp)) for _ in range(n_perm_repeats)]
            for grp_name, feats in expanded_groups.items():
                cols = [feat_to_idx[f] for f in feats if f in feat_to_idx]
                if not cols:
                    continue
                losses = []
                for perm in perms:
                    X_perm = X_imp.copy()
                    X_perm[:, cols] = X_imp[perm][:, cols]
                    losses.append(mean_pinball_loss(
                        y_imp_log, model.predict(X_perm),
                        alpha=alpha, sample_weight=sw_imp,
                    ))
                grouped_perm_accum[name][grp_name] += float(
                    np.mean(losses) - base_loss
                )

            # CV mean(|TreeSHAP|) — LightGBM's path-dependent contributions in
            # log1p(EUR) space. Sum |contrib| across val rows, divide by total
            # val count at the end → arithmetic mean over the OOF distribution.
            # Last column is the expected_value (baseline), drop it.
            contribs = model.predict(X_imp, pred_contrib=True)
            shap_abs_sum[name] += np.abs(contribs[:, :n_features]).sum(axis=0)
            shap_n[name] += len(X_imp)

    # Per-quantile early-stop suggestion (median across folds). Tails converge
    # at different rates than median, so each gets its own count. Compute now
    # because the time-aware CQR helper needs them.
    suggested: dict[str, int] = {}
    for name in _QUANTILES:
        iters = best_iters[name]
        median_iters = int(np.median(iters)) if iters else _LGB_PARAMS["n_estimators"]
        suggested[name] = max(median_iters, _MIN_N_ESTIMATORS)

    # Random-KFold CQR — score = max(log_low − log_y, log_y − log_high). The
    # widening factor stays in log space and is applied to log predictions at
    # predict time, then expm1 back. This is asymmetric in price space (which
    # is what we want for heavy-tailed targets: a € band that grows with
    # price). Kept for diagnostic comparison vs the time-aware value below.
    scores = np.maximum(oof_log["low"] - y_log, y_log - oof_log["high"])
    conformal_q_log_random = _conformal_q_from_scores(scores)

    # Time-aware CQR — re-train on oldest 80% by first_seen_at, score the
    # newest 20%. Honest answer to "how wide must the band be to cover 80%
    # of *tomorrow's* listings". Returns (global_q, per_bucket_q,
    # bucket_edges) where bucket_edges are dynamic deciles of cal-set
    # predicted prices. Falls back to random + static buckets when the
    # dataset has no first_seen_at column or is too small to split.
    time_result = _time_aware_conformal_q(df, suggested)
    per_bucket_q: dict[str, float] = {}
    bucket_edges: list[tuple[float, float, str]] = list(_DEFAULT_BUCKET_EDGES)
    uncertainty_bundle: tuple[lgb.LGBMRegressor, float] | None = None
    if time_result is not None:
        (
            conformal_q_log_time, per_bucket_q, bucket_edges,
            uncertainty_bundle,
        ) = time_result
        conformal_q_log = conformal_q_log_time
    else:
        conformal_q_log_time = None
        conformal_q_log = conformal_q_log_random

    # Isotonic post-calibration of the median quantile. Fit
    # ``predicted → actual`` on out-of-fold pairs to remove systematic shifts
    # in the global pred-vs-actual relationship (locally we observed +€1.3k
    # under-prediction in the €30k+ tier). Only the median is calibrated this
    # way — for low/high the isotonic target (=actual) is the wrong reference
    # (those predict the 10th and 90th percentile, not the actual price).
    # Caveat: 1D isotonic cannot fix subgroup mispricing where the model
    # mis-reads features (e.g. the −27% bias on ``<€3k`` cars whose actual
    # price is depressed by undetected damage/salvage flags). That needs
    # feature-level work, not post-hoc calibration.
    median_oof_price_raw = np.maximum(np.expm1(oof_log["median"]), 0)
    median_calibrator = IsotonicRegression(
        out_of_bounds="clip", increasing=True,
    )
    median_calibrator.fit(median_oof_price_raw, y_all)
    calibrated_median_price = median_calibrator.predict(median_oof_price_raw)

    # Back-transform OOF band edges to price scale and assemble the band
    # around the isotonic-calibrated median. Per-row q from class-conditional
    # CQR (each row uses its bucket's q where available, falling back to the
    # global q). We can't naive-sort all three because isotonic can move the
    # median *outside* [raw_low, raw_high] (e.g. for the cheap-segment
    # over-prediction case where the model says €4500 and isotonic
    # compresses it to €1500). A blind sort would then put raw_low into the
    # median slot and the calibrated value into low — silently dropping the
    # calibration. Instead:
    #   1. Repair true low/high crossing (rare independent-quantile artifact)
    #   2. Bracket the band around the calibrated median by min/max
    per_row_q = _per_row_conformal_q(
        calibrated_median_price, conformal_q_log, per_bucket_q,
        edges=bucket_edges,
    )
    raw_low_price = np.expm1(oof_log["low"] - per_row_q)
    raw_high_price = np.expm1(oof_log["high"] + per_row_q)
    fixed_low = np.minimum(raw_low_price, raw_high_price)
    fixed_high = np.maximum(raw_low_price, raw_high_price)
    band_low = np.minimum(fixed_low, calibrated_median_price)
    band_high = np.maximum(fixed_high, calibrated_median_price)
    oof_band = np.maximum(
        np.stack([band_low, calibrated_median_price, band_high]),
        0,
    )

    # User-facing metrics on price scale (back-transformed + calibrated)
    median_oof = oof_band[1]
    low_oof_calibrated = oof_band[0]
    high_oof_calibrated = oof_band[2]

    mae = float(np.mean(np.abs(y_all - median_oof)))
    mape = float(np.mean(np.abs((y_all - median_oof) / np.maximum(y_all, 1))) * 100)
    ss_res = float(np.sum((y_all - median_oof) ** 2))
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Pinball on price scale uses the raw (uncalibrated) OOF quantile
    # predictions — that's the thing the model directly optimizes (after
    # expm1 the relative ordering is preserved for monotonic transforms).
    raw_low = np.maximum(np.expm1(oof_log["low"]), 0)
    raw_high = np.maximum(np.expm1(oof_log["high"]), 0)
    pinball = {
        "low": _pinball_loss(y_all, raw_low, _QUANTILES["low"]),
        "median": _pinball_loss(y_all, median_oof, _QUANTILES["median"]),
        "high": _pinball_loss(y_all, raw_high, _QUANTILES["high"]),
    }

    # Coverage: invariant under monotonic transforms, so log/price agree.
    coverage_raw = float(np.mean((y_all >= raw_low) & (y_all <= raw_high)))
    coverage_calibrated = float(np.mean(
        (y_all >= low_oof_calibrated) & (y_all <= high_oof_calibrated)
    ))

    metrics = {
        "mae": round(mae, 0),
        "mape": round(mape, 1),
        "r2": round(r2, 3),
        "pinball_low": round(pinball["low"], 1),
        "pinball_median": round(pinball["median"], 1),
        "pinball_high": round(pinball["high"], 1),
        "coverage_80": round(coverage_raw, 3),
        "coverage_80_calibrated": round(coverage_calibrated, 3),
        # conformal_q is in LOG space (the band-widening exponent). Apply it
        # to log predictions in predict_prices, then expm1 to price scale.
        # The active value is time-aware when first_seen_at is available,
        # otherwise random-KFold (older fallback path).
        "conformal_q": round(conformal_q_log, 4),
        "conformal_q_random": round(conformal_q_log_random, 4),
        "conformal_q_time": (
            round(conformal_q_log_time, 4)
            if conformal_q_log_time is not None else None
        ),
        "conformal_q_source": "time" if conformal_q_log_time is not None else "random",
        # Class-conditional q — one entry per price bucket where the cal slice
        # had ≥30 samples. predict_prices looks up each row's bucket and
        # widens the band by that q (vs the marginal q above). Buckets are
        # dynamic deciles of the cal-set predicted prices, persisted as
        # ``conformal_q_bucket_edges`` so predict_prices uses the same
        # boundaries at inference.
        "conformal_q_per_bucket": {
            k: round(v, 4) for k, v in per_bucket_q.items()
        },
        "conformal_q_bucket_edges": [
            (low, high, label) for low, high, label in bucket_edges
        ],
        # Approximate ± multiplicative band widening for human display:
        # a row's price band stretches by roughly (exp(q) − 1) × 100 % on
        # each side relative to the raw model band.
        "conformal_q_pct": round(float(np.expm1(conformal_q_log) * 100), 1),
        # Back-compat single number for the dashboard's "Trees (early-stop)"
        # KPI; the actual fit uses the per-quantile dict below.
        "best_n_estimators": suggested["median"],
        "best_n_estimators_per_q": suggested,
        "n_samples": int(len(y_all)),
        "cv_folds": n_splits,
        "log_target": True,
        "median_calibrated": True,
        "sample_weighted": True,
        "monotone_constraints": True,
        "n_features": len(_ALL_FEATURES),
    }

    cv_perm_df = _build_importance_df(perm_accum, n_splits)
    cv_grouped_df = _build_grouped_importance_df(
        grouped_perm_accum, n_splits, expanded_groups,
    )
    cv_shap_df = _build_shap_importance_df(shap_abs_sum, shap_n)
    return (
        metrics, suggested, oof_band, median_calibrator, uncertainty_bundle,
        cv_perm_df, cv_grouped_df, cv_shap_df,
    )


def _build_importance_df(
    accum: dict[str, np.ndarray], n_splits: int,
) -> pd.DataFrame:
    """Average per-fold permutation accumulators → tidy DataFrame."""
    rows = []
    for name in ("low", "median", "high"):
        rows.append(pd.Series(
            accum[name] / max(n_splits, 1),
            index=_ALL_FEATURES, name=f"{name}_importance",
        ))
    imp = pd.concat(rows, axis=1).reset_index()
    imp.columns = ["feature", "low_importance", "median_importance", "high_importance"]
    return imp.sort_values("median_importance", ascending=False).reset_index(drop=True)


def _build_grouped_importance_df(
    accum: dict[str, dict[str, float]], n_splits: int,
    expanded: dict[str, tuple[str, ...]],
) -> pd.DataFrame:
    """Average per-fold grouped permutation accumulators → tidy DataFrame."""
    rows = []
    for name in ("low", "median", "high"):
        rows.append(pd.Series(
            {g: v / max(n_splits, 1) for g, v in accum[name].items()},
            name=f"{name}_importance",
        ))
    imp = pd.concat(rows, axis=1).reset_index()
    imp.columns = ["group", "low_importance", "median_importance", "high_importance"]
    imp["members"] = imp["group"].map(lambda g: ", ".join(expanded[g]))
    return imp.sort_values("median_importance", ascending=False).reset_index(drop=True)


def _build_shap_importance_df(
    abs_sum: dict[str, np.ndarray], n: dict[str, int],
) -> pd.DataFrame:
    """Mean |TreeSHAP| per feature → tidy DataFrame.

    Values are in log1p(EUR) space (LightGBM's `pred_contrib` units). Not
    directly comparable to permutation importance numbers (which are pinball
    deltas); the chart x-axis label spells this out.
    """
    rows = []
    for name in ("low", "median", "high"):
        rows.append(pd.Series(
            abs_sum[name] / max(n[name], 1),
            index=_ALL_FEATURES, name=f"{name}_importance",
        ))
    imp = pd.concat(rows, axis=1).reset_index()
    imp.columns = ["feature", "low_importance", "median_importance", "high_importance"]
    return imp.sort_values("median_importance", ascending=False).reset_index(drop=True)


def train_price_model(
    listings_df: pd.DataFrame,
    min_samples: int = 50,
) -> tuple[
    dict[str, lgb.LGBMRegressor],
    dict[str, dict[str, int]],
    dict,
    dict[str, tuple[float, float, float]],
    IsotonicRegression | None,
    tuple[lgb.LGBMRegressor, float] | None,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
] | None:
    """Train quantile regression models: median, low (10th), high (90th).

    Returns (models, category_maps, metrics, oof_preds, median_calibrator,
    uncertainty_bundle, cv_perm_df, cv_grouped_df, cv_shap_df) or None if
    insufficient data.

    - ``oof_preds``: dict olx_id → (low, median, high) of cross-validated,
      calibrated, crossing-repaired predictions in price space.
    - ``median_calibrator``: IsotonicRegression for median post-calibration
      on new rows; OOF preds already have it baked in.
    - ``uncertainty_bundle``: ``(LGBMRegressor, q_scale)`` for per-row
      CQR widening, or ``None`` if the time-aware split was too small
      to fit. ``predict_prices`` prefers this over the per-bucket q
      lookup when present.
    - ``cv_perm_df`` / ``cv_grouped_df`` / ``cv_shap_df``: importance
      frames computed on val folds inside the CV loop (no in-sample bias).
      Persisted alongside the model by ``cli.py train-model``.
    """
    needed = {"price_eur", "year", "mileage_km"}
    if not needed.issubset(listings_df.columns):
        return None

    df = listings_df[
        listings_df["price_eur"].notna()
        & listings_df["year"].notna()
        & listings_df["mileage_km"].notna()
    ].copy()

    df, filter_stats = _filter_training_data(df)

    if len(df) < min_samples:
        return None

    raw_price = df["price_eur"].values.astype(float)
    sold_mult, sold_w = _build_sold_target_adjustment(df)
    y_price = raw_price * sold_mult
    y_log = np.log1p(np.maximum(y_price, 0))
    sample_weight = _compute_sample_weights(y_price) * sold_w

    # CV with per-fold cat encoding + per-quantile early stopping → tuned
    # n_estimators dict + OOF predictions in price space + isotonic calibrator
    # for the median quantile. Importance frames (perm/grouped/shap) are
    # computed on val folds inside the same CV loop — free of in-sample bias.
    (
        metrics, best_iters_per_q, oof_band, median_calibrator,
        uncertainty_bundle, cv_perm_df, cv_grouped_df, cv_shap_df,
    ) = _cv_metrics(df)
    metrics["filter_stats"] = filter_stats

    sold_mask_all = _sold_row_mask(df)
    n_sold = int(sold_mask_all.sum())
    if "was_relisted" in df.columns:
        n_relisted = int(
            (sold_mask_all & df["was_relisted"].fillna(False).astype(bool).values).sum()
        )
    else:
        n_relisted = 0
    n_dropped_sold = int((sold_w == 0.0).sum())
    metrics["sold_inclusion"] = {
        "total_rows": len(df),
        "sold_rows_used": n_sold - n_dropped_sold,
        "sold_rows_dropped_bad_dates": n_dropped_sold - n_relisted,
        "sold_rows_dropped_relisted": n_relisted,
        "active_rows": len(df) - n_sold,
    }

    # Final models: fit on full filtered data with CV-tuned per-quantile iters.
    # Ship cat_maps fit on the full data (no category loss), but fit the models
    # on a spec-dropout-augmented copy (dropout only blanks per-car spec cells).
    # See _SPEC_DROPOUT_FRAC.
    _, cat_maps = _prepare_X(df)
    df_aug = _apply_spec_dropout(
        df, _SPEC_DROPOUT_FRAC, np.random.default_rng(_SPEC_DROPOUT_SEED),
    )
    X_arr, _ = _prepare_X(df_aug, cat_maps)
    cat_indices = [_ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]

    models = {}
    for name, quantile in _QUANTILES.items():
        model = _model_for_quantile(name, quantile, best_iters_per_q[name])
        model.fit(
            X_arr, y_log,
            sample_weight=sample_weight,
            categorical_feature=cat_indices,
        )
        models[name] = model

    # Build OOF map keyed by olx_id (the stable join key the dashboard uses).
    # Listings without an olx_id fall back to model.predict at score time.
    oof_preds: dict[str, tuple[float, float, float]] = {}
    if "olx_id" in df.columns:
        for i, oid in enumerate(df["olx_id"].values):
            if oid is None or (isinstance(oid, float) and np.isnan(oid)):
                continue
            oof_preds[str(oid)] = (
                float(oof_band[0, i]),
                float(oof_band[1, i]),
                float(oof_band[2, i]),
            )

    return (
        models, cat_maps, metrics, oof_preds, median_calibrator,
        uncertainty_bundle, cv_perm_df, cv_grouped_df, cv_shap_df,
    )


def predict_prices(
    models: dict[str, lgb.LGBMRegressor],
    cat_maps: dict[str, dict[str, int]],
    listings_df: pd.DataFrame,
    conformal_q: float = 0.0,
    oof_preds: dict[str, tuple[float, float, float]] | None = None,
    median_calibrator: IsotonicRegression | None = None,
    conformal_q_per_bucket: dict[str, float] | None = None,
    conformal_q_bucket_edges: list[tuple[float, float, str]] | None = None,
    uncertainty_bundle: tuple[lgb.LGBMRegressor, float] | None = None,
) -> pd.DataFrame:
    """Predict fair price range for each listing.

    Models predict in log1p space; this function back-transforms with expm1.

    Per-row band widening (CQR) is selected in this priority order:
      1. ``uncertainty_bundle`` — a regressor predicting score directly
         from features, scaled by ``q_scale`` (option C). Replaces the
         bucket-q lookup at inference time and lets each listing carry
         its own band width. Falls through to (2) when None.
      2. ``conformal_q_per_bucket`` + ``conformal_q_bucket_edges`` —
         class-conditional CQR keyed on predicted-price decile. Falls
         through to (3) when None.
      3. ``conformal_q`` — single global widening factor, always used
         as a floor under (1) so the band never shrinks below the
         marginal-coverage value.

    *oof_preds* — dict olx_id → (low, median, high) of out-of-fold CV
    predictions, shipped with the bundle. Listings whose olx_id is in this
    dict get OOF preds instead of in-sample model.predict (prevents the
    deal-scoring loop from comparing against a memorized fair price).

    *median_calibrator* — IsotonicRegression mapping raw_predicted → actual,
    applied to the median for new rows only (OOF preds are already
    calibrated). The band assembly below brackets the calibrated median by
    min/max so isotonic-induced crossings don't leak into the [low, high].
    """
    X_arr, _ = _prepare_X(listings_df, cat_maps)

    # Model output is in log1p(price) space.
    log_median = models["median"].predict(X_arr)
    raw_median = np.expm1(log_median)

    # Apply isotonic calibration to the median for new rows. OOF preds (set
    # below) skip this since they were already calibrated at training time.
    # We track whether calibration ran so the band-assembly step below can
    # bracket the median by min/max instead of naive-sorting (which would
    # silently swap a calibrated median out of position when isotonic moves
    # it outside the raw [low, high] range).
    median_was_calibrated = median_calibrator is not None
    if median_was_calibrated:
        median = median_calibrator.predict(np.maximum(raw_median, 0))
    else:
        median = raw_median

    # Per-row CQR widening — priority order documented in the docstring:
    #   1. uncertainty_bundle (option C, per-row from features)
    #   2. conformal_q_per_bucket (class-conditional, by price decile)
    #   3. conformal_q (single global value)
    if uncertainty_bundle is not None:
        unc_model, q_scale = uncertainty_bundle
        per_row_q = _per_row_uncertainty_q(
            listings_df, X_arr, unc_model, q_scale, floor_q=conformal_q,
        )
    elif conformal_q_per_bucket:
        per_row_q = _per_row_conformal_q(
            median, conformal_q, conformal_q_per_bucket,
            edges=conformal_q_bucket_edges,
        )
    else:
        per_row_q = np.full(len(median), float(conformal_q))

    log_low = models["low"].predict(X_arr) - per_row_q
    log_high = models["high"].predict(X_arr) + per_row_q

    low = np.expm1(log_low)
    high = np.expm1(log_high)

    # Override with OOF predictions for listings the model was trained on.
    if oof_preds and "olx_id" in listings_df.columns:
        olx_ids = listings_df["olx_id"].values
        for i, oid in enumerate(olx_ids):
            if oid is None or (isinstance(oid, float) and np.isnan(oid)):
                continue
            entry = oof_preds.get(str(oid))
            if entry is None:
                continue
            low[i], median[i], high[i] = entry

    # Repair quantile crossing without losing the calibrated median.
    # Two crossing sources: (1) independent quantile fits can produce raw
    # low > raw high; (2) isotonic calibration can move the median outside
    # [raw_low, raw_high]. A blind sort fixes (1) but breaks (2) — it would
    # bury the calibrated median in the low or high slot. So we fix the band
    # edges first, then bracket the median by min/max.
    if median_was_calibrated:
        fixed_low = np.minimum(low, high)
        fixed_high = np.maximum(low, high)
        low = np.minimum(fixed_low, median)
        high = np.maximum(fixed_high, median)
    else:
        # Pre-isotonic behaviour — naive sort is fine when median sits
        # naturally inside [low, high].
        stacked = np.sort(np.stack([low, median, high]), axis=0)
        low, median, high = stacked[0], stacked[1], stacked[2]

    out = pd.DataFrame({
        "predicted_price": np.maximum(median, 0),
        "fair_price_low": np.maximum(low, 0),
        "fair_price_high": np.maximum(high, 0),
    }, index=listings_df.index).round(0)
    # Discriminative-spec completeness rides with the prediction so every
    # consumer (deal feed, decide(), dashboard) can abstain on rows the
    # model could only baseline-guess. Kept unrounded (0–1).
    out["spec_fill"] = spec_feature_fill(listings_df).reindex(out.index).values
    return out


def _configs_vocab_ok(
    configs_df: pd.DataFrame,
    cat_maps: dict[str, dict[str, int]],
) -> pd.Series:
    """True where BOTH brand and model are in the trained categorical vocab.

    A config whose brand/model isn't in ``cat_maps`` collapses to
    ``__other__`` (or NaN) inside ``_encode_categoricals`` → the model falls
    back to a coarse baseline and over-predicts, especially on the cheap/rare
    tail (project_price_model_cheap_tail_audit). Callers publishing a public
    number MUST gate on this: an out-of-vocab config gets asking-only.
    """
    ok = pd.Series(True, index=configs_df.index)
    for col in ("brand", "model"):
        known = {k for k in cat_maps.get(col, {}) if k != _OTHER_CATEGORY}
        ok &= (configs_df[col].astype(str).isin(known)
               if col in configs_df.columns else False)
    return ok


def value_configs(
    configs_df: pd.DataFrame,
    bundle: dict | None = None,
) -> pd.DataFrame:
    """Value ARBITRARY (unlisted) car configs with the trained GBM.

    This is the "value any car" primitive behind the per-model SEO fair-value
    band and the embeddable widget. ``configs_df`` needs only car-attribute
    columns (any subset of ``_ALL_FEATURES``: brand, model, year, mileage_km,
    fuel_type, transmission, engine_cc, horsepower, seats, generation, segment,
    district, sub_model, trim_level). Missing columns are NaN-filled by
    ``_prepare_X`` and LightGBM handles them natively; spec-dropout training
    makes the band widen honestly when the config is under-specified.

    Returns the ``predict_prices`` frame (predicted_price, fair_price_low,
    fair_price_high, spec_fill) PLUS ``vocab_ok`` (see ``_configs_vocab_ok``).
    ``oof_preds`` is deliberately NOT applied — synthetic configs carry no
    ``olx_id``, so every row takes the fresh isotonic-calibrated inference path
    rather than a memorised in-sample price.

    Deployment: CPython + LightGBM only — this CANNOT run in the Cloudflare
    Worker or the stlite/Pyodide browser (see valuations.py / the joblib guard
    at the top of this module). Call it host-side at CI build time and ship the
    results as a precomputed blob, exactly like predictions.parquet /
    models.json.
    """
    if bundle is None:
        loaded = load_model()
        if loaded is None:
            raise RuntimeError(
                "value_configs: no fresh price model available (load_model() → None)")
        models, cat_maps, metrics, _oof, calibrator, uncertainty = loaded
    else:
        models = bundle["models"]
        cat_maps = bundle["cat_maps"]
        metrics = bundle.get("metrics", {}) or {}
        calibrator = bundle.get("median_calibrator")
        uncertainty = bundle.get("uncertainty_bundle")

    edges_raw = metrics.get("conformal_q_bucket_edges")
    edges = [tuple(e) for e in edges_raw] if edges_raw else None
    out = predict_prices(
        models, cat_maps, configs_df,
        conformal_q=metrics.get("conformal_q", 0.0),
        oof_preds=None,
        median_calibrator=calibrator,
        conformal_q_per_bucket=metrics.get("conformal_q_per_bucket", {}),
        conformal_q_bucket_edges=edges,
        uncertainty_bundle=uncertainty,
    )
    out["vocab_ok"] = _configs_vocab_ok(configs_df, cat_maps).reindex(out.index).values
    return out


# ---------------------------------------------------------------------------
# SHAP-style feature attribution for the dashboard
# ---------------------------------------------------------------------------

def _format_contrib_label(feat: str, val) -> str:
    """Render 'year=2018', 'mileage=85k', 'generation=C7' for the waterfall.

    Listings come in with raw categorical strings (LightGBM ordinal-encodes
    them inside ``_prepare_X``, but the source df is untouched), so we read
    the displayable value directly from ``listings_df``.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return f"{feat}=—"
    if feat == "mileage_km":
        try:
            return f"mileage={int(round(float(val) / 1000))}k"
        except (TypeError, ValueError):
            return f"{feat}={val}"
    if feat in ("year", "engine_cc", "horsepower", "photo_count",
                "description_length", "seats", "doors",
                "seller_listings_count_90d"):
        try:
            return f"{feat}={int(float(val))}"
        except (TypeError, ValueError):
            return f"{feat}={val}"
    if feat == "plate_obscured":
        try:
            return "plate_obscured=" + ("yes" if int(float(val)) else "no")
        except (TypeError, ValueError):
            return f"{feat}={val}"
    if isinstance(val, float):
        return f"{feat}={val:.2f}"
    return f"{feat}={val}"


def compute_price_contributions(
    models: dict[str, lgb.LGBMRegressor],
    cat_maps: dict[str, dict[str, int]],
    listings_df: pd.DataFrame,
    top_k: int = 5,
) -> dict[str, dict]:
    """TreeSHAP attribution of the median price prediction to features.

    Uses LightGBM's built-in ``pred_contrib=True`` (path-dependent TreeSHAP)
    on the median model. Contributions are returned in log1p(EUR) by LGBM;
    we convert them to a EUR waterfall by walking the features in order of
    descending |contrib| and recording the EUR delta at each step:

        running_log = baseline_log
        for feat in sorted(feats, key=|contrib| desc):
            new_log = running_log + contrib[feat]
            delta_eur = expm1(new_log) - expm1(running_log)
            running_log = new_log

    This makes ``baseline_eur + sum(deltas) == raw_median_eur`` exactly,
    independent of how the dashboard displays it. Note the displayed
    ``predicted_price`` may differ from ``raw_median_eur`` because of
    isotonic calibration and OOF overrides applied downstream in
    ``predict_prices`` — the waterfall explains the *model's raw view*,
    which is what the user asks when they click "why this price".

    Returns ``{olx_id: {"baseline_eur": float, "predicted_eur": float,
    "deltas": [(label, eur_delta), ...]}}``. ``deltas`` is sorted by
    |eur_delta| desc, truncated to ``top_k``, with the tail bundled
    into a single ``("прочие", sum)`` entry when it exists.
    """
    if "olx_id" not in listings_df.columns or listings_df.empty:
        return {}

    X_arr, _ = _prepare_X(listings_df, cat_maps)
    median_model = models["median"]

    # Shape: (n_samples, n_features + 1). Last column is expected_value.
    contribs = median_model.predict(X_arr, pred_contrib=True)
    n_features = len(_ALL_FEATURES)
    feat_contribs = contribs[:, :n_features]                 # (n, F)
    baseline_log = contribs[:, -1]                           # (n,)

    # Vectorized waterfall — replaces the per-row Python loop. Profiling
    # showed the previous shape ate ~18s on 10k listings, dominated by
    # ``listings_df.iloc[i].get(feat)`` in the inner loop (each call goes
    # through pandas row-construction). All the math here is O(n × F) in
    # numpy, and the per-row work that remains is bounded by
    # top_k + 1 cells — ~50k label formats at most.
    order = np.argsort(-np.abs(feat_contribs), axis=1, kind="stable")
    sorted_contribs = np.take_along_axis(feat_contribs, order, axis=1)

    # Running log1p price after each step; expm1 it to get EUR; diff gives
    # the EUR delta per step. Prepending baseline makes the first diff be
    # ``expm1(base + c0) - expm1(base)`` — the delta from baseline.
    cumlog = baseline_log[:, None] + np.cumsum(sorted_contribs, axis=1)
    cumlog_full = np.concatenate([baseline_log[:, None], cumlog], axis=1)
    cum_eur = np.expm1(cumlog_full)                          # (n, F+1)
    deltas_eur = np.diff(cum_eur, axis=1)                    # (n, F)

    baseline_eur_arr = cum_eur[:, 0]                         # (n,)
    predicted_eur_arr = cum_eur[:, -1]                       # (n,)

    # Skip features with effectively-zero contribution so they don't
    # crowd the top_k slots or inflate the "прочие" count.
    nonzero_mask = np.abs(sorted_contribs) >= 1e-9           # (n, F)

    head_slice = slice(0, top_k)
    head_deltas = deltas_eur[:, head_slice]
    head_idx = order[:, head_slice]
    head_mask = nonzero_mask[:, head_slice]

    if n_features > top_k:
        tail_deltas = deltas_eur[:, top_k:]
        tail_mask = nonzero_mask[:, top_k:]
        rest_sum_arr = (tail_deltas * tail_mask).sum(axis=1)
        rest_count_arr = tail_mask.sum(axis=1).astype(int)
    else:
        rest_sum_arr = np.zeros(len(deltas_eur))
        rest_count_arr = np.zeros(len(deltas_eur), dtype=int)

    # Pre-extract feature columns as numpy arrays for O(1) per-cell lookup
    # in the label loop. Going through ``listings_df.iloc[i].get(feat)``
    # was the bottleneck — pandas rebuilds a Series per row.
    feat_values: dict[str, np.ndarray] = {}
    src = listings_df.reset_index(drop=True)
    for f in _ALL_FEATURES:
        if f in src.columns:
            feat_values[f] = src[f].to_numpy()
        else:
            feat_values[f] = np.full(len(src), None, dtype=object)

    result: dict[str, dict] = {}
    olx_ids = listings_df["olx_id"].astype(str).to_numpy()

    for i in range(len(olx_ids)):
        oid = olx_ids[i]
        if not oid or oid == "nan":
            continue

        deltas: list[tuple[str, float]] = []
        for j in range(head_idx.shape[1]):
            if not head_mask[i, j]:
                continue
            f_idx = int(head_idx[i, j])
            feat = _ALL_FEATURES[f_idx]
            label = _format_contrib_label(feat, feat_values[feat][i])
            deltas.append((label, float(head_deltas[i, j])))

        if rest_count_arr[i] > 0:
            deltas.append(
                (f"прочие (×{int(rest_count_arr[i])})",
                 float(rest_sum_arr[i])),
            )

        baseline_eur = float(baseline_eur_arr[i])
        predicted_eur = float(predicted_eur_arr[i])

        result[oid] = {
            "baseline_eur": baseline_eur,
            "predicted_eur": predicted_eur,
            "deltas": deltas,
        }

    return result


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def _country_suffix(country: str | None) -> str:
    """``""`` for the home market, ``_de`` / ``_fr`` / ``_it`` for any other."""
    cc = (country or _HOME_COUNTRY).strip().upper()
    if len(cc) != 2 or not cc.isalpha():
        raise ValueError(f"country must be a two-letter ISO code, got {country!r}")
    return "" if cc == _HOME_COUNTRY else f"_{cc.lower()}"


def artifact_paths(country: str | None = None) -> dict[str, Path]:
    """Where one market's price-model bundle and its companion files live.

    Keys: ``model``, ``metrics``, ``importance``, ``grouped_importance``,
    ``shap_importance``. The home market (``None`` or ``"PT"``) keeps today's
    file names; every other country gets ``_{cc}`` before the extension
    (``price_model_de.joblib``, ``price_metrics_de.json``, ...), so several
    markets' bundles sit side by side in ``_MODEL_DIR`` and none of them can
    overwrite the Portuguese one.

    Resolved at call time from the module constants, so a test may point
    either ``_MODEL_DIR`` or an individual ``_MODEL_PATH``-style constant at a
    temporary directory: an individual constant that was reassigned wins,
    everything else follows ``_MODEL_DIR``.
    """
    suffix = _country_suffix(country)
    if suffix:
        out: dict[str, Path] = {}
        for key, name in _ARTIFACT_FILES.items():
            stem, ext = name.rsplit(".", 1)
            out[key] = _MODEL_DIR / f"{stem}{suffix}.{ext}"
        return out
    current = {
        "model": _MODEL_PATH,
        "metrics": _METRICS_PATH,
        "importance": _IMPORTANCE_PATH,
        "grouped_importance": _GROUPED_IMPORTANCE_PATH,
        "shap_importance": _SHAP_IMPORTANCE_PATH,
    }
    return {
        key: (path if path != _DEFAULT_ARTIFACT_PATHS[key] else _MODEL_DIR / _ARTIFACT_FILES[key])
        for key, path in current.items()
    }


_OOF_AVERAGE_RUNS = 8
_OOF_HISTORY_MAX_AGE_HOURS = 7 * 24
_OOF_IDENTITY_NUMERIC = ("year", "mileage_km", "engine_cc", "horsepower")
_OOF_IDENTITY_TEXT = (
    "brand", "model", "fuel_type", "transmission", "generation",
    "sub_model", "trim_level",
)

OofPreds = dict[str, tuple[float, float, float]]
OofState = dict[str, tuple[int, int]]


def _oof_identity(listings_df: pd.DataFrame) -> dict[str, int]:
    parts: dict[str, np.ndarray] = {}
    for col in _OOF_IDENTITY_NUMERIC:
        if col in listings_df.columns:
            parts[col] = pd.to_numeric(listings_df[col], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan)
    for col in _OOF_IDENTITY_TEXT:
        if col in listings_df.columns:
            text = listings_df[col]
            parts[col] = np.where(text.isna(), "", text.astype(str)).astype(object)
    hashes = pd.util.hash_pandas_object(pd.DataFrame(parts), index=False)
    return dict(zip(listings_df["olx_id"].astype(str), hashes.tolist()))


def load_oof_history(
    country: str | None = None, max_age_hours: float = _OOF_HISTORY_MAX_AGE_HOURS,
) -> tuple[OofPreds, OofState]:
    model_path = artifact_paths(country)["model"]
    if not model_path.exists():
        return {}, {}
    if (time.time() - model_path.stat().st_mtime) / 3600 > max_age_hours:
        return {}, {}
    try:
        bundle = joblib.load(model_path)
        if bundle.get("schema_version") != _SCHEMA_VERSION:
            return {}, {}
        if bundle.get("feature_names") != list(_ALL_FEATURES):
            return {}, {}
        return bundle.get("oof_preds") or {}, bundle.get("oof_state") or {}
    except Exception:
        return {}, {}


def average_oof_preds(
    oof_preds: OofPreds,
    listings_df: pd.DataFrame,
    history: tuple[OofPreds, OofState],
) -> tuple[OofPreds, OofState]:
    if not oof_preds:
        return {}, {}
    past_preds, past_state = history
    identity = _oof_identity(listings_df)
    ids = list(oof_preds)
    cars = [identity[oid] for oid in ids]
    past = [past_state.get(oid, (1, car)) for oid, car in zip(ids, cars)]
    unseen = (np.nan, np.nan, np.nan)
    now = np.array([oof_preds[oid] for oid in ids], dtype=float)
    before = np.array([past_preds.get(oid, unseen) for oid in ids], dtype=float)
    known = ~np.isnan(before).any(axis=1) & np.array(
        [past_car == car for (_, past_car), car in zip(past, cars)])
    runs = np.where(
        known, np.minimum([n + 1 for n, _ in past], _OOF_AVERAGE_RUNS), 1)
    log_before, log_now = np.log1p(before), np.log1p(now)
    mean = np.expm1(log_before + (log_now - log_before) / runs[:, None])
    bands = np.where(known[:, None], mean, now).tolist()
    return (
        {oid: tuple(band) for oid, band in zip(ids, bands)},
        dict(zip(ids, zip(runs.tolist(), cars))),
    )


def save_model(
    models: dict[str, lgb.LGBMRegressor],
    cat_maps: dict[str, dict[str, int]],
    metrics: dict,
    oof_preds: dict[str, tuple[float, float, float]] | None = None,
    median_calibrator: IsotonicRegression | None = None,
    uncertainty_bundle: tuple[lgb.LGBMRegressor, float] | None = None,
    country: str | None = None,
    oof_state: OofState | None = None,
) -> None:
    """Save trained model bundle to disk and append metrics to history.

    ``country`` selects the market's artefact set (see ``artifact_paths``);
    the default writes the Portuguese bundle exactly as before.
    """
    model_path = artifact_paths(country)["model"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": _SCHEMA_VERSION,
        "feature_names": list(_ALL_FEATURES),
        "models": models,
        "cat_maps": cat_maps,
        "metrics": metrics,
        "oof_preds": oof_preds or {},
        "oof_state": oof_state or {},
        "median_calibrator": median_calibrator,
        "uncertainty_bundle": uncertainty_bundle,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, model_path)
    _append_metrics(dict(metrics), country=country)


def load_model(
    max_age_hours: float = _MODEL_MAX_AGE_HOURS,
    country: str | None = None,
) -> tuple[
    dict, dict, dict, dict, IsotonicRegression | None,
    tuple[lgb.LGBMRegressor, float] | None,
] | None:
    """Load saved model if it exists, is fresh, and matches current schema.

    Returns (models, cat_maps, metrics, oof_preds, median_calibrator) or
    None.

    Mismatches that cause rejection:
      - file age > max_age_hours
      - schema_version != _SCHEMA_VERSION (e.g. text features were added,
        isotonic calibrator was added)
      - feature_names != _ALL_FEATURES (training features were renamed/
        added/removed)

    Returning None falls through to "no fresh model" — the dashboard then logs
    a warning and skips price predictions until the next CI training run.

    ``country`` reads that market's bundle (``artifact_paths``); the default
    is the Portuguese one.
    """
    model_path = artifact_paths(country)["model"]
    if not model_path.exists():
        return None
    age_hours = (time.time() - model_path.stat().st_mtime) / 3600
    if age_hours > max_age_hours:
        return None
    try:
        bundle = joblib.load(model_path)
        if bundle.get("schema_version") != _SCHEMA_VERSION:
            return None
        if bundle.get("feature_names") != list(_ALL_FEATURES):
            return None
        return (
            bundle["models"],
            bundle["cat_maps"],
            bundle.get("metrics", {}),
            bundle.get("oof_preds", {}),
            bundle.get("median_calibrator"),
            bundle.get("uncertainty_bundle"),
        )
    except Exception:
        return None


def _append_metrics(metrics: dict, country: str | None = None) -> None:
    """Append metrics entry to the JSON history file."""
    metrics_path = artifact_paths(country)["metrics"]
    history: list[dict] = []
    if metrics_path.exists():
        try:
            history = json.loads(metrics_path.read_text())
        except (json.JSONDecodeError, ValueError):
            pass
    history.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **metrics,
    })
    history = history[-100:]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(history, indent=2))


def load_metrics_history(country: str | None = None) -> list[dict]:
    """Load full metrics history for dashboard display."""
    metrics_path = artifact_paths(country)["metrics"]
    if not metrics_path.exists():
        return []
    try:
        return json.loads(metrics_path.read_text())
    except (json.JSONDecodeError, ValueError):
        return []


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(frame.to_json(orient="records"))


def _read_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_json(path, orient="records")
    except (ValueError, json.JSONDecodeError):
        return pd.DataFrame()


def save_importance(importance_df: pd.DataFrame, country: str | None = None) -> None:
    """Persist permutation importance next to the model.

    Computed once at training time and shipped in the data release so the
    dashboard doesn't rerun a 690-predict permutation loop on every load.
    """
    if importance_df is None or importance_df.empty:
        return
    _write_frame(artifact_paths(country)["importance"], importance_df)


def load_importance(country: str | None = None) -> pd.DataFrame:
    """Return the shipped importance frame, or empty if missing."""
    return _read_frame(artifact_paths(country)["importance"])


# ---------------------------------------------------------------------------
# Feature analysis
# ---------------------------------------------------------------------------

def compute_feature_completeness(listings_df: pd.DataFrame) -> pd.Series:
    """Fraction of model features that are non-null per listing (0–1)."""
    cols = [c for c in _ALL_FEATURES if c in listings_df.columns]
    if not cols:
        return pd.Series(0.0, index=listings_df.index, name="feature_fill_rate")
    present = listings_df[cols].notna().sum(axis=1)
    return (present / len(_ALL_FEATURES)).rename("feature_fill_rate")


def spec_feature_fill(listings_df: pd.DataFrame) -> pd.Series:
    """Fraction (0–1) of the discriminative per-car spec features present.

    Unlike ``compute_feature_completeness`` (which dilutes the signal across
    all ~20 model features, most of which are derived/always-present), this
    counts only ``DISCRIMINATIVE_SPEC_FEATURES`` — the spec fields whose
    absence makes the model fall back to its coarse baseline. ``decide()``
    abstains when this drops below ``_MIN_SPEC_FILL``.
    """
    cols = [c for c in DISCRIMINATIVE_SPEC_FEATURES if c in listings_df.columns]
    if not cols:
        # No spec columns at all → unknown, not "empty". Return NaN so
        # downstream treats it as "no signal" rather than "fully missing".
        return pd.Series(np.nan, index=listings_df.index, name="spec_fill")
    present = listings_df[cols].notna().sum(axis=1)
    return (present / len(DISCRIMINATIVE_SPEC_FEATURES)).rename("spec_fill")


def compute_data_completeness(
    feature_fill_rate: pd.Series,
    sample_sizes: pd.Series,
) -> pd.Series:
    """Combined data completeness: feature fill (60%) + sample confidence (40%)."""
    sample_conf = (sample_sizes.fillna(0) / 20).clip(upper=1.0)
    return (0.6 * feature_fill_rate + 0.4 * sample_conf).rename("data_completeness")


def compute_permutation_importance(
    models: dict[str, lgb.LGBMRegressor],
    cat_maps: dict[str, dict[str, int]],
    listings_df: pd.DataFrame,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Permutation importance for each feature across all three quantile models.

    Scorer: alpha-aligned negative pinball loss (the metric each quantile model
    is actually optimizing) instead of the sklearn default R², which makes no
    sense for the tail quantiles. Targets are in log space because the models
    predict log1p(price).

    On-sample fallback. The CI path inside ``_cv_metrics`` computes a CV-honest
    version (val-fold permutation, no in-sample bias) that ships as
    ``price_importance.json``. This function stays around for the dev-mode
    local-train path in ``visualizations.get_model_data`` and any standalone
    re-compute over a single (model, dataset) pair where running full CV
    would be overkill.
    """
    df = listings_df[
        listings_df["price_eur"].notna()
        & listings_df["year"].notna()
        & listings_df["mileage_km"].notna()
    ].copy()

    y_log = np.log1p(np.maximum(df["price_eur"].values.astype(float), 0))
    X_arr, _ = _prepare_X(df, cat_maps)

    rows = []
    for name, alpha in _QUANTILES.items():
        scorer = make_scorer(
            mean_pinball_loss, alpha=alpha, greater_is_better=False,
        )
        result = permutation_importance(
            models[name], X_arr, y_log,
            n_repeats=n_repeats, random_state=42, n_jobs=-1,
            scoring=scorer,
        )
        rows.append(pd.Series(
            result.importances_mean, index=_ALL_FEATURES, name=f"{name}_importance",
        ))

    imp = pd.concat(rows, axis=1).reset_index()
    imp.columns = ["feature", "low_importance", "median_importance", "high_importance"]
    return imp.sort_values("median_importance", ascending=False).reset_index(drop=True)


# Per-feature permutation under-counts the contribution of correlated
# features: shuffling `brand` alone leaves `model`/`generation`/`sub_model`
# intact, and the tree recovers the brand from those siblings, so the
# measured drop in pinball loss is small. Grouping the correlated columns
# and applying a SINGLE row-permutation to the whole block forces the
# model to lose all the correlated signal at once, which exposes the true
# joint contribution.
_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "vehicle_identity": ("brand", "model", "sub_model", "generation", "trim_level"),
    "powertrain": ("engine_cc", "horsepower", "fuel_type", "transmission"),
    "body": ("segment", "seats"),
}


def _expand_groups(
    groups: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Return groups + a singleton group for every feature not yet covered."""
    covered = {f for fs in groups.values() for f in fs}
    expanded = dict(groups)
    for feat in _ALL_FEATURES:
        if feat not in covered:
            expanded[feat] = (feat,)
    return expanded


def compute_grouped_permutation_importance(
    models: dict[str, lgb.LGBMRegressor],
    cat_maps: dict[str, dict[str, int]],
    listings_df: pd.DataFrame,
    groups: dict[str, tuple[str, ...]] | None = None,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Permutation importance with synchronized intra-group shuffling.

    For each group, all member columns are shuffled together with the SAME
    row permutation: row i gets row j's entire (brand, model, sub_model,
    generation, trim_level) tuple. Singleton groups (one feature) reduce
    to ordinary per-feature permutation, so the chart still surfaces
    `year`, `mileage_km`, etc. individually.

    Returns a DataFrame with columns
    [group, members, low_importance, median_importance, high_importance].
    Importance = mean increase in pinball loss when the group is permuted,
    averaged over `n_repeats` trials. Same scoring convention as
    `compute_permutation_importance`.
    """
    df = listings_df[
        listings_df["price_eur"].notna()
        & listings_df["year"].notna()
        & listings_df["mileage_km"].notna()
    ].copy()

    y_log = np.log1p(np.maximum(df["price_eur"].values.astype(float), 0))
    X_arr, _ = _prepare_X(df, cat_maps)
    n_rows = len(X_arr)

    expanded = _expand_groups(groups or _FEATURE_GROUPS)
    feat_to_idx = {f: i for i, f in enumerate(_ALL_FEATURES)}
    rng = np.random.default_rng(random_state)

    # Pre-generate one permutation index per repeat so all groups and all
    # quantile models see the same set of perturbations — keeps comparisons
    # apples-to-apples and the result deterministic.
    perms = [rng.permutation(n_rows) for _ in range(n_repeats)]

    rows = []
    for name, alpha in _QUANTILES.items():
        baseline_pred = models[name].predict(X_arr)
        baseline_loss = mean_pinball_loss(y_log, baseline_pred, alpha=alpha)

        importances: dict[str, float] = {}
        for grp_name, feats in expanded.items():
            cols = [feat_to_idx[f] for f in feats if f in feat_to_idx]
            if not cols:
                continue
            losses = []
            for perm in perms:
                X_perm = X_arr.copy()
                X_perm[:, cols] = X_arr[perm][:, cols]
                pred = models[name].predict(X_perm)
                losses.append(mean_pinball_loss(y_log, pred, alpha=alpha))
            importances[grp_name] = float(np.mean(losses) - baseline_loss)

        rows.append(pd.Series(importances, name=f"{name}_importance"))

    imp = pd.concat(rows, axis=1).reset_index()
    imp.columns = ["group", "low_importance", "median_importance", "high_importance"]
    imp["members"] = imp["group"].map(lambda g: ", ".join(expanded[g]))
    return imp.sort_values("median_importance", ascending=False).reset_index(drop=True)


def save_grouped_importance(importance_df: pd.DataFrame, country: str | None = None) -> None:
    """Persist grouped permutation importance alongside the model."""
    if importance_df is None or importance_df.empty:
        return
    _write_frame(artifact_paths(country)["grouped_importance"], importance_df)


def load_grouped_importance(country: str | None = None) -> pd.DataFrame:
    """Return the shipped grouped-importance frame, or empty if missing."""
    return _read_frame(artifact_paths(country)["grouped_importance"])


def save_shap_importance(importance_df: pd.DataFrame, country: str | None = None) -> None:
    """Persist mean(|TreeSHAP|) global importance next to the model.

    Same column shape as permutation importance — feature/low/median/high —
    so the dashboard renders both with the same chart code. Values are in
    log1p(EUR) units (LightGBM `pred_contrib` output), which is a different
    scale from the permutation pinball deltas — chart axes label this.
    """
    if importance_df is None or importance_df.empty:
        return
    _write_frame(artifact_paths(country)["shap_importance"], importance_df)


def load_shap_importance(country: str | None = None) -> pd.DataFrame:
    """Return the shipped SHAP-importance frame, or empty if missing."""
    return _read_frame(artifact_paths(country)["shap_importance"])
