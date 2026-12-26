from __future__ import annotations

import os
import time
from unittest.mock import MagicMock

import joblib
import numpy as np
import pandas as pd
import pytest

from src.analytics import price_model as pm


@pytest.fixture
def bundle_path(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "_MODEL_DIR", tmp_path)
    return tmp_path / "price_model.joblib"


def _cars(**overrides) -> pd.DataFrame:
    row = {
        "olx_id": "JAAA1", "brand": "Renault", "model": "Clio", "generation": "IV",
        "fuel_type": "Diesel", "transmission": "Manual", "sub_model": None,
        "trim_level": None, "year": 2015, "mileage_km": 150000, "engine_cc": 1461,
        "horsepower": 90, "price_eur": 7000,
    }
    return pd.DataFrame([{**row, **overrides}])


def _run(bands: dict, cars: pd.DataFrame, history=({}, {})):
    return pm.average_oof_preds(bands, cars, history)


def test_first_run_keeps_the_raw_estimate():
    preds, state = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, _cars())
    assert preds == {"JAAA1": (8000.0, 9000.0, 10000.0)}
    assert state["JAAA1"][0] == 1


def test_nothing_to_average():
    assert _run({}, _cars()) == ({}, {})


def test_second_run_is_the_middle_of_both():
    first = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, _cars())
    preds, state = _run({"JAAA1": (8000.0, 11000.0, 12000.0)}, _cars(), first)
    low, median, high = preds["JAAA1"]
    assert low == pytest.approx(8000)
    assert median == pytest.approx(np.sqrt(9001 * 11001) - 1)
    assert high == pytest.approx(np.sqrt(10001 * 12001) - 1)
    assert state["JAAA1"][0] == 2


def test_one_outlier_moves_a_settled_estimate_by_an_eighth():
    history = ({}, {})
    for _ in range(20):
        history = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, _cars(), history)
    assert history[1]["JAAA1"][0] == pm._OOF_AVERAGE_RUNS == 8
    preds, _ = _run({"JAAA1": (8000.0, 11000.0, 13000.0)}, _cars(), history)
    assert np.log1p(preds["JAAA1"][1]) - np.log1p(9000) == pytest.approx(
        (np.log1p(11000) - np.log1p(9000)) / 8)


def test_a_lasting_market_move_is_followed():
    history = ({}, {})
    for _ in range(8):
        history = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, _cars(), history)
    for _ in range(24):
        history = _run({"JAAA1": (7000.0, 8000.0, 9000.0)}, _cars(), history)
    assert history[0]["JAAA1"][1] == pytest.approx(8000, rel=0.01)


def test_noise_between_runs_shrinks_at_least_fivefold():
    rng = np.random.default_rng(7)
    ids = [f"J{i:04d}" for i in range(400)]
    cars = pd.concat([_cars(olx_id=i) for i in ids], ignore_index=True)
    history, raw_steps, steps, raw = ({}, {}), [], [], None
    for run in range(24):
        medians = 9000 * np.exp(rng.normal(0, 0.065, len(ids)))
        bands = {i: (m * 0.85, m, m * 1.15) for i, m in zip(ids, medians)}
        before = history[0]
        history = _run(bands, cars, history)
        if run >= 12:
            raw_steps.append(np.log(medians / raw))
            steps.append([np.log(history[0][i][1] / before[i][1]) for i in ids])
        raw = medians
    assert np.std(steps) < np.std(raw_steps) / 5


@pytest.mark.parametrize("change", [
    {"mileage_km": 250000}, {"year": 2012}, {"model": "Megane"}, {"horsepower": 75},
    {"fuel_type": "Gasolina"}, {"generation": "V"}, {"trim_level": "RS"},
])
def test_a_corrected_ad_starts_over(change):
    first = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, _cars())
    preds, state = _run({"JAAA1": (4000.0, 5000.0, 6000.0)}, _cars(**change), first)
    assert preds["JAAA1"] == (4000.0, 5000.0, 6000.0)
    assert state["JAAA1"][0] == 1


def test_price_cut_and_column_types_do_not_start_over():
    first = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, _cars())
    later = _cars(price_eur=5500, mileage_km=150000.0, sub_model=np.nan, photo_count=12)
    _, state = _run({"JAAA1": (8000.0, 9000.0, 10000.0)}, later, first)
    assert state["JAAA1"][0] == 2


def test_new_and_gone_cars_next_to_a_known_one():
    first = _run({"JAAA1": (10.0, 20.0, 30.0), "JBBB2": (10.0, 20.0, 30.0)},
                 pd.concat([_cars(), _cars(olx_id="JBBB2")]))
    preds, state = _run({"JCCC3": (1.0, 2.0, 3.0), "JAAA1": (10.0, 20.0, 30.0)},
                        pd.concat([_cars(olx_id="JCCC3"), _cars()]), first)
    assert preds["JCCC3"] == (1.0, 2.0, 3.0)
    assert preds["JAAA1"] == pytest.approx((10.0, 20.0, 30.0))
    assert {i: runs for i, (runs, _) in state.items()} == {"JCCC3": 1, "JAAA1": 2}


def test_history_round_trip_and_old_bundle_without_counts(bundle_path):
    band = {"JAAA1": (8000.0, 9000.0, 10000.0)}
    preds, state = _run(band, _cars())
    pm.save_model({"median": "m"}, {}, {"mae": 1}, oof_preds=preds, oof_state=state)
    assert pm.load_oof_history() == (preds, state)
    assert len(pm.load_model(max_age_hours=1)) == 6

    pm.save_model({"median": "m"}, {}, {"mae": 1}, oof_preds=preds)
    assert pm.load_oof_history() == (preds, {})
    _, resumed = _run(band, _cars(), pm.load_oof_history())
    assert resumed["JAAA1"][0] == 2


@pytest.mark.parametrize("damage", ["missing", "garbage", "schema", "features", "stale"])
def test_unusable_history_means_a_fresh_start(bundle_path, damage):
    pm.save_model({"median": "m"}, {}, {"mae": 1}, oof_preds={"JAAA1": (1.0, 2.0, 3.0)})
    assert pm.load_oof_history()[0]
    bundle = joblib.load(bundle_path)
    if damage == "missing":
        bundle_path.unlink()
    elif damage == "garbage":
        bundle_path.write_bytes(b"not a bundle")
    elif damage == "schema":
        joblib.dump({**bundle, "schema_version": -1}, bundle_path)
    elif damage == "features":
        joblib.dump({**bundle, "feature_names": ["year"]}, bundle_path)
    else:
        old = time.time() - 8 * 24 * 3600
        os.utime(bundle_path, (old, old))
    assert pm.load_oof_history() == ({}, {})


def test_train_model_command_averages_with_the_previous_bundle(bundle_path, monkeypatch):
    from typer.testing import CliRunner

    import src.cli as cli_mod
    from src.storage import repository

    cars = _cars(is_active=True)
    bands = iter([{"JAAA1": (8000.0, 9000.0, 10000.0)}, {"JAAA1": (8000.0, 11000.0, 12000.0)}])
    metrics = {"mae": 1.0, "mape": 1.0, "r2": 0.9, "n_samples": 1}
    monkeypatch.setattr(cli_mod, "init_db", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod, "get_session", lambda: MagicMock())
    monkeypatch.setattr(repository, "get_listings_df", lambda session: cars.copy())
    monkeypatch.setattr(repository, "get_relist_events_df", lambda session: pd.DataFrame())
    monkeypatch.setattr("src.analytics.computed_columns.enrich_listings", lambda df: df)
    monkeypatch.setattr("src.parser.llm_enrichment.merge_real_mileage", lambda df: df)
    monkeypatch.setattr("src.analytics.turnover.compute_turnover_stats", lambda df: pd.DataFrame())
    monkeypatch.setattr("src.dashboard.data_loader.prepare_active_for_model",
                        lambda df, **k: df)
    empty = pd.DataFrame()
    monkeypatch.setattr(pm, "train_price_model", lambda df: (
        {"median": "m"}, {}, metrics, next(bands), None, None, empty, empty, empty))
    for name in ("save_importance", "save_grouped_importance", "save_shap_importance"):
        monkeypatch.setattr(pm, name, lambda *a, **k: None)

    for expected in ("for 0 of 1 listings", "for 1 of 1 listings"):
        result = CliRunner().invoke(cli_mod.app, ["train-model"])
        assert result.exit_code == 0, result.output
        assert expected in " ".join(result.output.split())
    oof = pm.load_model(max_age_hours=1)[3]
    assert oof["JAAA1"][1] == pytest.approx(np.sqrt(9001 * 11001) - 1)
