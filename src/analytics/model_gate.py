"""Publish gate for the price model.

``train-model`` calls :func:`review_model` before it overwrites the bundle on
disk. Any returned problem keeps the previous bundle in place, so the site goes
on with the last model that passed.

Limits are set per market from the metric history kept in the release (100 runs
per market, up to 2026-12-27). The largest change a run showed against the median
of the ten runs before it, without the first week of the foreign markets:

    ==================  =====  ========
    measure             PT     DE/FR/IT
    ==================  =====  ========
    MAPE, MAE            1.4%       13%
    1 - R²               6.7%       31%
    80% band coverage   0.007     0.067
    training rows        0.2%       33%
    ==================  =====  ========

An independent Portuguese fit on 153 522 cars moved the median estimate by 0.3%
and 1.4% of cars by more than a quarter; its final model left its own
cross-validation by that much for 2.5% of cars, against 10% on 8 000 cars.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analytics.price_model import predict_prices

REJECTED_EXIT_CODE = 3
USABLE_MODEL_AGE_HOURS = 14 * 24
ACCEPTED_BY_HAND = "accepted_by_hand"

_BASELINE_RUNS = 10
_BASELINE_KEYS = ("mape", "mae", "r2", "coverage_80_calibrated", "n_samples")
_MIN_COMMON_CARS = 500
_MOVED_BY = 0.25
_FINAL_SAMPLE_ROWS = 20_000
_FINAL_LEVEL_SHIFT = 0.03


@dataclass(frozen=True)
class Limits:
    error_rise: float
    unexplained_rise: float
    coverage_change: float
    rows_drop: float
    level_shift: float
    cars_moved: float
    final_cars_moved: float


_HOME_LIMITS = Limits(
    error_rise=0.05, unexplained_rise=0.20, coverage_change=0.03,
    rows_drop=0.10, level_shift=0.03, cars_moved=0.10, final_cars_moved=0.10,
)
_FOREIGN_LIMITS = Limits(
    error_rise=0.20, unexplained_rise=0.50, coverage_change=0.10,
    rows_drop=0.50, level_shift=0.05, cars_moved=0.20, final_cars_moved=0.20,
)


def limits_for(country: str | None) -> Limits:
    return _HOME_LIMITS if (country or "PT").upper() == "PT" else _FOREIGN_LIMITS


def _baseline(history: Sequence[Mapping]) -> dict[str, float] | None:
    by_hand = [i for i, run in enumerate(history) if run.get(ACCEPTED_BY_HAND)]
    recent = history[by_hand[-1] if by_hand else 0:][-_BASELINE_RUNS:]
    complete = [run for run in recent if all(run.get(k) is not None for k in _BASELINE_KEYS)]
    if not complete:
        return None
    return {k: float(np.median([run[k] for run in complete])) for k in _BASELINE_KEYS}


def _against_recent_runs(
    metrics: Mapping, history: Sequence[Mapping], limits: Limits,
) -> list[str]:
    usual = _baseline(history)
    if usual is None:
        return []
    now = {k: float(metrics[k]) for k in _BASELINE_KEYS}
    problems = []
    for key, unit in (("mape", "%"), ("mae", " EUR")):
        if not now[key] <= usual[key] * (1 + limits.error_rise):
            problems.append(
                f"{key.upper()} is {now[key]:g}{unit}, recent runs had {usual[key]:g}{unit} "
                f"(limit +{limits.error_rise:.0%})")
    if not 1 - now["r2"] <= (1 - usual["r2"]) * (1 + limits.unexplained_rise):
        problems.append(
            f"R2 is {now['r2']:g}, recent runs had {usual['r2']:g} "
            f"(limit +{limits.unexplained_rise:.0%} of unexplained variance)")
    coverage, usual_coverage = now["coverage_80_calibrated"], usual["coverage_80_calibrated"]
    if not abs(coverage - usual_coverage) <= limits.coverage_change:
        problems.append(
            f"the 80% band covers {coverage:.1%} of prices, recent runs had "
            f"{usual_coverage:.1%} (limit {limits.coverage_change * 100:g} points)")
    if not now["n_samples"] >= usual["n_samples"] * (1 - limits.rows_drop):
        problems.append(
            f"trained on {now['n_samples']:.0f} cars, recent runs had "
            f"{usual['n_samples']:.0f} (limit -{limits.rows_drop:.0%})")
    return problems


def compare_estimates(before: np.ndarray, after: np.ndarray) -> tuple[float, float]:
    """Median relative change and the share of cars that moved by a quarter."""
    step = np.log(np.maximum(after, 1.0)) - np.log(np.maximum(before, 1.0))
    return float(np.expm1(np.median(step))), float(np.mean(~(np.abs(step) <= np.log1p(_MOVED_BY))))


def _estimate_problems(
    before: np.ndarray, after: np.ndarray, level_shift: float, cars_moved: float, subject: str,
) -> list[str]:
    shift, moved = compare_estimates(before, after)
    problems = []
    if not abs(shift) <= level_shift:
        problems.append(
            f"{subject} differ by {shift:+.1%} at the median car "
            f"(limit {level_shift:.0%}, {len(before)} cars)")
    if not moved <= cars_moved:
        problems.append(
            f"{subject} differ by more than {_MOVED_BY:.0%} for {moved:.1%} of cars "
            f"(limit {cars_moved:.0%}, {len(before)} cars)")
    return problems


def _against_published(
    oof_preds: Mapping[str, tuple], published: Mapping[str, tuple], limits: Limits,
) -> list[str]:
    common = [oid for oid in oof_preds if oid in published]
    if len(common) < _MIN_COMMON_CARS:
        return []
    return _estimate_problems(
        np.array([published[oid][1] for oid in common], dtype=float),
        np.array([oof_preds[oid][1] for oid in common], dtype=float),
        limits.level_shift, limits.cars_moved,
        "estimates of the same cars and the published ones")


def _against_cross_validation(
    models: Mapping, cat_maps: Mapping, median_calibrator, oof_preds: Mapping[str, tuple],
    cars: pd.DataFrame, limits: Limits,
) -> list[str]:
    known = cars[cars["olx_id"].astype(str).isin(oof_preds.keys())]
    if len(known) < _MIN_COMMON_CARS:
        return []
    if len(known) > _FINAL_SAMPLE_ROWS:
        known = known.sample(_FINAL_SAMPLE_ROWS, random_state=0)
    final = predict_prices(models, cat_maps, known, median_calibrator=median_calibrator)
    return _estimate_problems(
        np.array([oof_preds[oid][1] for oid in known["olx_id"].astype(str)], dtype=float),
        final["predicted_price"].to_numpy(dtype=float),
        _FINAL_LEVEL_SHIFT, limits.final_cars_moved,
        "the final model and its own cross-validation")


def review_model(
    *,
    country: str | None,
    metrics: Mapping,
    models: Mapping,
    cat_maps: Mapping,
    median_calibrator,
    oof_preds: Mapping[str, tuple],
    cars: pd.DataFrame,
    history: Sequence[Mapping],
    published: Mapping[str, tuple],
) -> list[str]:
    """Reasons not to publish this model, empty when it may go out."""
    limits = limits_for(country)
    return [
        *_against_recent_runs(metrics, history, limits),
        *_against_published(oof_preds, published, limits),
        *_against_cross_validation(
            models, cat_maps, median_calibrator, oof_preds, cars, limits),
    ]
