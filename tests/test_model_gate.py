"""The price model may only replace the published one when it is not worse."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import yaml

from src.analytics import model_gate as gate
from src.analytics import price_model as pm

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
GOOD = {"mape": 28.5, "mae": 1690.0, "r2": 0.893, "coverage_80_calibrated": 0.809,
        "n_samples": 153000}
IDS = [f"J{i:04d}" for i in range(1000)]
PRICES = np.linspace(1500, 40000, len(IDS))


def _bands(factor=1.0):
    return {oid: (p * 0.8, p, p * 1.2) for oid, p in zip(IDS, PRICES * factor)}


class _Final:
    def __init__(self, factor=1.0):
        self.factor = factor

    def predict(self, X):
        return np.log1p(PRICES[:len(X)] * self.factor)


def _review(country="PT", history=(GOOD,) * 5, published=None, final=1.0, cars=None,
            oof=None, **changes):
    model = _Final(final)
    return gate.review_model(
        country=country, metrics={**GOOD, **changes},
        models={"low": model, "median": model, "high": model}, cat_maps={},
        median_calibrator=None, oof_preds=_bands() if oof is None else oof,
        cars=pd.DataFrame({"olx_id": IDS}) if cars is None else cars,
        history=list(history), published=_bands() if published is None else published,
    )


@pytest.fixture(autouse=True)
def plain_features(monkeypatch):
    monkeypatch.setattr(pm, "_prepare_X", lambda df, maps=None: (np.zeros((len(df), 1)), {}))


def test_a_usual_run_goes_out():
    assert _review() == []
    assert _review(mape=28.9, mae=1705.0, r2=0.888, coverage_80_calibrated=0.802) == []


@pytest.mark.parametrize("change, reason", [
    ({"mape": 31.0}, "MAPE is 31%"),
    ({"mae": 1900.0}, "MAE is 1900 EUR"),
    ({"r2": 0.86}, "R2 is 0.86"),
    ({"coverage_80_calibrated": 0.70}, "covers 70.0%"),
    ({"coverage_80_calibrated": 0.90}, "covers 90.0%"),
    ({"n_samples": 90000}, "trained on 90000 cars"),
])
def test_one_worse_figure_is_enough_to_stop_it(change, reason):
    problems = _review(**change)
    assert len(problems) == 1 and reason in problems[0]


@pytest.mark.parametrize("key", list(GOOD))
def test_a_figure_that_is_not_a_number_stops_it(key):
    assert len(_review(**{key: float("nan")})) == 1


def test_a_better_model_goes_out():
    assert _review(mape=20.0, mae=1100.0, r2=0.95, n_samples=300000) == []


def test_small_foreign_markets_get_the_room_they_have_used_before():
    usual = {"mape": 25.2, "mae": 3930.0, "r2": 0.885, "coverage_80_calibrated": 0.81,
             "n_samples": 32300}
    cleaned = {"mape": 27.9, "mae": 4405.0, "r2": 0.85, "coverage_80_calibrated": 0.833,
               "n_samples": 21778}
    assert _review("IT", history=[usual] * 10, **cleaned) == []
    assert len(_review("PT", history=[usual] * 10, **cleaned)) == 4
    assert _review("IT", history=[usual] * 10, **{**usual, "mape": 31.0}) != []


def test_one_bad_run_in_the_history_does_not_move_the_baseline():
    assert _review(history=[GOOD] * 5 + [{**GOOD, "mape": 60.0}], mape=31.0) != []


def test_only_recent_runs_count():
    assert _review(history=[{**GOOD, "mape": 15.0}] * 50 + [GOOD] * 10) == []


def test_a_run_accepted_by_hand_becomes_the_new_baseline():
    accepted = {**GOOD, "mape": 34.0, gate.ACCEPTED_BY_HAND: True}
    assert _review(history=[GOOD] * 10, mape=34.0) != []
    assert _review(history=[GOOD] * 10 + [accepted], mape=34.2) == []


def test_the_first_model_of_a_market_has_nothing_to_compare_with():
    assert _review("ES", history=[], published={}) == []
    assert _review(history=[{"mape": 28.5}]) == []


@pytest.mark.parametrize("factor", [0.93, 1.08])
def test_a_price_level_that_moved_overnight_stops_it(factor):
    problems = _review(oof=_bands(factor), final=factor)
    assert len(problems) == 1 and "published ones differ by" in problems[0]


def test_a_broken_group_of_cars_stops_it_when_the_level_holds():
    published = _bands()
    for oid in IDS[:150]:
        published[oid] = tuple(v * 1.6 for v in published[oid])
    problems = _review(published=published)
    assert len(problems) == 1 and "15.0% of cars" in problems[0]


def test_too_few_common_cars_say_nothing():
    few = {oid: (1.0, 1.0, 1.0) for oid in IDS[:100]}
    assert _review(published=few) == []


@pytest.mark.parametrize("country, stopped", [("PT", True), ("DE", False)])
def test_a_large_market_allows_fewer_cars_to_differ_from_cross_validation(country, stopped):
    oof = _bands()
    for oid in IDS[:150]:
        oof[oid] = tuple(v * 1.6 for v in oof[oid])
    problems = _review(country, oof=oof, published=oof)
    assert [("its own cross-validation" in p) for p in problems] == [True] * stopped


@pytest.mark.parametrize("final", [1.1, 0.5, float("nan")])
def test_a_final_model_unlike_its_cross_validation_stops_it(final):
    assert any("its own cross-validation" in p for p in _review(final=final))


def test_cars_outside_the_training_set_are_ignored():
    cars = pd.DataFrame({"olx_id": IDS + ["JNEW1", "JNEW2"]})
    assert _review(cars=cars) == []


@pytest.fixture
def train(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import src.cli as cli_mod
    from src.storage import repository

    monkeypatch.setattr(pm, "_MODEL_DIR", tmp_path)
    cars = pd.DataFrame({"olx_id": IDS, "is_active": True, "price_eur": PRICES,
                         "year": 2015, "mileage_km": 100000})
    empty = pd.DataFrame()
    monkeypatch.setattr(cli_mod, "init_db", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod, "get_session", lambda: MagicMock())
    monkeypatch.setattr(cli_mod, "_COUNTRY_MIN_TRAIN_ROWS", 1)
    monkeypatch.setattr(repository, "get_listings_df", lambda s: cars.copy())
    monkeypatch.setattr(repository, "get_country_listings_df", lambda s, cc: cars.copy())
    monkeypatch.setattr(repository, "get_relist_events_df", lambda s: empty)
    monkeypatch.setattr("src.analytics.computed_columns.enrich_listings", lambda df: df)
    monkeypatch.setattr("src.parser.llm_enrichment.merge_real_mileage", lambda df: df)
    monkeypatch.setattr("src.analytics.turnover.compute_turnover_stats", lambda df: empty)
    monkeypatch.setattr("src.dashboard.data_loader.prepare_active_for_model",
                        lambda df, **k: df)

    def _train(*args, **changes):
        model = _Final()
        monkeypatch.setattr(pm, "train_price_model", lambda df: (
            {"low": model, "median": model, "high": model}, {}, {**GOOD, **changes},
            _bands(), None, None, empty, empty, empty))
        return CliRunner().invoke(cli_mod.app, ["train-model", *args])

    return _train


@pytest.mark.parametrize("args, country", [((), None), (("--country", "DE"), "DE")])
def test_a_rejected_model_leaves_every_file_as_it_was(train, tmp_path, args, country):
    assert train(*args).exit_code == 0
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = train(*args, mape=60.0)
    assert result.exit_code == gate.REJECTED_EXIT_CODE == 3
    assert "::error::" in result.output and "MAPE is 60%" in result.output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert pm.load_model(max_age_hours=1, country=country)[2]["mape"] == GOOD["mape"]


def test_with_no_usable_earlier_model_the_run_fails_outright(train, tmp_path):
    train()
    old = time.time() - 15 * 24 * 3600
    os.utime(tmp_path / "price_model.joblib", (old, old))
    assert train(mape=60.0).exit_code == 1


def test_a_long_block_does_not_switch_the_price_level_check_off(train, tmp_path, monkeypatch):
    train()
    old = time.time() - 10 * 24 * 3600
    os.utime(tmp_path / "price_model.joblib", (old, old))
    monkeypatch.setitem(globals(), "PRICES", PRICES * 1.08)
    result = train()
    assert result.exit_code == 3 and "published ones differ by +8.0%" in result.output


def test_accept_publishes_the_model_and_the_next_run_follows_it(train):
    train()
    assert train(mape=34.0).exit_code == 3
    accepted = train("--accept", mape=34.0)
    assert accepted.exit_code == 0 and "accepted by hand" in accepted.output
    assert pm.load_metrics_history()[-1][gate.ACCEPTED_BY_HAND] is True
    assert train(mape=34.0).exit_code == 0


def _steps(workflow, job):
    return yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"][job]["steps"]


def _run_training_step(tmp_path, workflow, job, step_id, rc, env=None):
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/bash\ncase "$*" in *train-model*) exit {rc};; esac\n')
    python.chmod(0o755)
    (tmp_path / "out").touch()
    script = next(s for s in _steps(workflow, job) if s.get("id") == step_id)["run"]
    script = script.replace("${{ inputs.accept_model && '--accept' || '' }}", "")
    script = script.replace("/tmp/", f"{tmp_path}/")
    assert "${{" not in script
    result = subprocess.run(
        ["bash", "-e", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=20,
        env={**os.environ, "GITHUB_OUTPUT": str(tmp_path / "out"), **(env or {})})
    outputs = dict(line.split("=", 1) for line in (tmp_path / "out").read_text().splitlines())
    return result, outputs


@pytest.mark.parametrize("workflow, job", [("scrape.yml", "scrape"), ("retrain-model.yml", "retrain")])
@pytest.mark.parametrize("rc, usable", [(0, "true"), (3, "true"), (1, None)])
def test_the_feeds_are_built_only_when_some_model_is_usable(tmp_path, workflow, job, rc, usable):
    result, outputs = _run_training_step(tmp_path, workflow, job, "train_model", rc)
    assert result.returncode == rc
    assert outputs["train_rc"] == str(rc) and outputs.get("model_usable") == usable
    assert ("was rejected" in result.stdout) == (rc == 3)


@pytest.mark.parametrize("workflow, job", [("scrape.yml", "scrape"), ("retrain-model.yml", "retrain")])
def test_a_rejected_model_keeps_the_feeds_fresh_but_not_the_metrics(workflow, job):
    steps = {s.get("id") or s["name"]: s for s in _steps(workflow, job) if "name" in s}
    for step in ("train_aux_models", "build_dashboard", "build_hot_deals"):
        assert "model_usable == 'true'" in steps[step]["if"]
    assert "train_rc == '0'" in steps["Verify fresh bundle is loadable"]["if"]
    upload = next(s for s in steps.values() if s["name"].startswith("Upload"))
    assert '[ "$TRAIN_RC" = "0" ]' in upload["run"]


@pytest.mark.parametrize("rc, trained, code", [(0, "DE,FR", 0), (3, "", 3), (1, "", 0)])
def test_foreign_markets_report_a_rejected_model(tmp_path, rc, trained, code):
    result, outputs = _run_training_step(
        tmp_path, "eu-market.yml", "eu-market", "train", rc, {"COUNTRIES": "DE,FR"})
    assert result.returncode == code
    assert outputs["trained"] == trained
    assert ("rejected price models: DE FR" in result.stdout) == (rc == 3)
