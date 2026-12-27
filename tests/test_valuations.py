"""Tests for the /avaliar lookup blob (src.analytics.valuations)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.valuations import build_valuations, year_car_shards


NOW = pd.Timestamp.now(tz="UTC")


def _listings(**over):
    row = {
        "olx_id": "AAA", "is_active": True, "title": "VW Golf 1.6 TDI",
        "description": "", "brand": "Volkswagen", "model": "Golf", "year": 2015,
        "mileage_km": 150000, "fuel_type": "Diesel", "price_eur": 9000,
        "city": "Porto", "origin": None, "first_seen_at": NOW - pd.Timedelta(days=68),
        "text_minor_fault": float("nan"), "text_hard_block_phrase": float("nan"),
    }
    row.update(over)
    return pd.DataFrame([row])


def _predictions():
    return pd.DataFrame([{
        "olx_id": "AAA", "predicted_price": 11000,
        "fair_price_low": 9500, "fair_price_high": 12500,
    }])


def _snapshots(points):
    return pd.DataFrame([
        {"olx_id": "AAA", "price_eur": p, "scraped_at": NOW - pd.Timedelta(days=d)}
        for d, p in points
    ])


class TestImportFlagsInTheBlob:
    def _car(self, **over):
        return build_valuations(_listings(**over), _predictions())["cars"]["AAA"]

    def test_a_registered_import_carries_no_pending_marker(self):
        car = self._car(origin="imported")
        assert car["imp"] == 1
        assert "ip" not in car
        assert "il" not in car

    def test_an_advert_on_foreign_plates_is_marked_pending(self):
        car = self._car(description="ainda por legalizar, matrícula alemã")
        assert car["imp"] == 1 and car["ip"] == 1

    def test_a_national_car_carries_nothing(self):
        car = self._car(origin="national")
        assert "imp" not in car and "ip" not in car


class TestPriceTrack:
    def test_a_seller_who_came_down_ships_the_track(self):
        snaps = _snapshots([(68, 10500), (40, 9900), (6, 9000)])
        car = build_valuations(_listings(), _predictions(), snapshots=snaps)["cars"]["AAA"]
        assert car["ph"] == [[68, 10500], [40, 9900], [6, 9000]]

    def test_a_price_that_never_moved_ships_nothing(self):
        snaps = _snapshots([(68, 9000)])
        car = build_valuations(_listings(), _predictions(), snapshots=snaps)["cars"]["AAA"]
        assert "ph" not in car

    def test_repeated_identical_prices_collapse(self):
        snaps = _snapshots([(68, 9000), (40, 9000), (6, 9000)])
        car = build_valuations(_listings(), _predictions(), snapshots=snaps)["cars"]["AAA"]
        assert "ph" not in car

    def test_only_the_last_six_points_travel(self):
        snaps = _snapshots([(90 - i * 5, 12000 - i * 100) for i in range(10)])
        car = build_valuations(_listings(), _predictions(), snapshots=snaps)["cars"]["AAA"]
        assert len(car["ph"]) == 6

    def test_no_snapshots_at_all_is_not_an_error(self):
        car = build_valuations(_listings(), _predictions())["cars"]["AAA"]
        assert "ph" not in car
        assert car["p"] == 9000


class TestDaysOnMarket:
    def test_age_comes_from_the_posting_date(self):
        car = build_valuations(_listings(), _predictions())["cars"]["AAA"]
        assert car["dom"] == 68

    def test_a_missing_posting_date_is_left_out(self):
        car = build_valuations(_listings(first_seen_at=None), _predictions())["cars"]["AAA"]
        assert "dom" not in car


class TestFaultPhrases:
    def test_a_missing_phrase_is_not_a_flag(self):
        """pandas-missing is a float NaN and NaN is truthy — the whole corpus
        came back flagged when this was a plain boolean test."""
        car = build_valuations(_listings(), _predictions())["cars"]["AAA"]
        assert "mf" not in car
        assert "hb" not in car

    def test_the_seller_own_words_travel(self):
        car = build_valuations(
            _listings(text_minor_fault="fuga de óleo",
                      text_hard_block_phrase="para peças"),
            _predictions())["cars"]["AAA"]
        assert car["mf"] == "fuga de óleo"
        assert car["hb"] == "para peças"


class TestIncompletePrice:
    def _car(self, **over):
        return build_valuations(_listings(**over), _predictions())["cars"]["AAA"]

    @pytest.mark.parametrize("description,kind,quote", [
        ("9000 euros + crédito associado no valor de 5.890 euros", "loan", "+ crédito associado"),
        ("Ao valor apresentado acresce IVA", "vat", "acresce iva"),
        ("Preço 11000€ Posso aceitar 9000€ mas com retoma", "tradein", "mas com retoma"),
        ("Preço válido para financiamento", "financing", "preço válido para financiamento"),
        ("Bateria alugada à Renault", "battery", "alugada"),
        ("Valor: 13000€ (o olx não deixa colocar o valor real)", "listed", "valor: 13000€"),
    ])
    def test_the_condition_travels_with_the_car(self, description, kind, quote):
        car = self._car(description=description)
        assert car["pc"] == kind
        assert car["pq"] == quote

    @pytest.mark.parametrize("description", ["", None, float("nan"), "Aceito retoma"])
    def test_a_full_price_carries_no_condition(self, description):
        car = self._car(description=description)
        assert "pc" not in car
        assert "pq" not in car

    def test_a_reduced_price_with_the_old_text_carries_no_condition(self):
        text = "Bom estado Preço: 15000 EUR"
        assert self._car(description=text, first_price_eur=15000).get("pc") is None
        assert self._car(description=text, first_price_eur=9000)["pc"] == "listed"

    def test_the_year_shards_keep_the_condition(self):
        blob = build_valuations(_listings(description="Valor + IVA"), _predictions())
        shards = year_car_shards(blob)
        rec = next(s["cars"]["AAA"] for s in shards if s["cars"])
        assert rec["pc"] == "vat"
        assert rec["pq"] == "valor + iva"


class TestTextContradictsTheFields:
    def _car(self, **over):
        return build_valuations(_listings(**over), _predictions())["cars"]["AAA"]

    @pytest.mark.parametrize("description,fields,kind,quote", [
        ("Quilometragem: 365 130 km", {"mileage_km": 36513}, "mileage", "Quilometragem: 365 130"),
        ("Matrícula: 09/2009", {"year": 2015}, "year", "Matrícula: 09/2009"),
        ("Peugeot 308 em bom estado", {}, "car", "Peugeot"),
    ])
    def test_the_seller_words_travel_as_written(self, description, fields, kind, quote):
        car = self._car(description=description, **fields)
        assert car["xc"] == kind
        assert car["xq"] == quote

    @pytest.mark.parametrize("description", ["", None, float("nan"), "Bom estado"])
    def test_an_honest_ad_carries_no_mark(self, description):
        car = self._car(description=description)
        assert "xc" not in car
        assert "xq" not in car

    def test_foreign_ads_are_left_alone(self):
        text = "Zahnriemen bei 365.130 km gewechselt"
        assert self._car(description=text, mileage_km=36513, country="PT")["xc"] == "mileage"
        assert "xc" not in self._car(description=text, mileage_km=36513, country="DE")

    def test_the_year_shards_keep_the_mark(self):
        blob = build_valuations(_listings(description="Peugeot 308"), _predictions())
        rec = next(s["cars"]["AAA"] for s in year_car_shards(blob) if s["cars"])
        assert (rec["xc"], rec["xq"]) == ("car", "Peugeot")


class TestAHoleInTheTextColumns:
    """A foreign corpus has descriptions on some rows and not others.

    A text column holds None only while every row is None; let one row carry a
    description and pandas turns the rest into NaN, which is truthy. Every
    country blob build died on that the first time the readers started filling
    descriptions in.
    """

    def test_a_nan_description_reads_as_no_text(self):
        rows = _listings().to_dict("records")[0]
        listings = pd.DataFrame([
            dict(rows, olx_id="AAA", description="importado da Alemanha"),
            dict(rows, olx_id="BBB", description=None),
        ])
        predictions = pd.concat([_predictions(),
                                 _predictions().assign(olx_id="BBB")],
                                ignore_index=True)
        assert isinstance(listings["description"].iloc[1], float), "the hole is a NaN"

        cars = build_valuations(listings, predictions)["cars"]

        assert set(cars) == {"AAA", "BBB"}

    def test_a_nan_title_does_not_stop_the_build(self):
        cars = build_valuations(_listings(title=float("nan")),
                                _predictions())["cars"]
        assert "AAA" in cars


class TestListingSource:
    def test_a_standvirtual_row_says_so(self):
        blob = build_valuations(_listings(source="standvirtual"), _predictions())
        assert blob["cars"]["AAA"]["sv"] == 1

    def test_an_olx_row_carries_no_flag(self):
        blob = build_valuations(_listings(source="olx"), _predictions())
        assert "sv" not in blob["cars"]["AAA"]

    def test_a_missing_source_reads_as_olx(self):
        rows = _listings().to_dict("records")[0]
        rows.pop("source", None)
        blob = build_valuations(pd.DataFrame([rows]), _predictions())
        assert "sv" not in blob["cars"]["AAA"]

    def test_the_blob_announces_the_version_that_carries_the_source(self):
        assert build_valuations(_listings(), _predictions())["v"] == 3
        assert build_valuations(pd.DataFrame(), pd.DataFrame())["v"] == 3


class TestCarHistoryAndNorms:
    """A car on its third advert has been for sale far longer than the advert
    admits, and a listing that has not moved still sits in a band where most
    sellers do. Both are facts the buyer can check; neither was in the blob."""

    def _two_ads(self):
        first = _listings().to_dict("records")[0]
        first.update({"olx_id": "OLD", "is_active": False,
                      "first_seen_at": NOW - pd.Timedelta(days=200)})
        second = _listings().to_dict("records")[0]
        second["first_seen_at"] = NOW - pd.Timedelta(days=68)
        return pd.DataFrame([first, second])

    def _pairs(self):
        return pd.DataFrame([{"original_olx_id": "OLD", "relist_olx_id": "AAA",
                              "match_score": 0.9, "gap_days": 12.0}])

    def test_the_car_clock_runs_from_the_first_advert_not_the_current_one(self):
        car = build_valuations(self._two_ads(), _predictions(),
                               pairs=self._pairs())["cars"]["AAA"]
        assert car["dom"] == 68
        assert car["dc"] == 200
        assert car["na"] == 2

    def test_a_car_with_one_advert_carries_no_chain_fields(self):
        car = build_valuations(_listings(), _predictions(),
                               pairs=self._pairs())["cars"]["AAA"]
        assert "dc" not in car and "na" not in car

    def test_without_the_pairs_the_relist_stays_invisible(self):
        car = build_valuations(self._two_ads(), _predictions())["cars"]["AAA"]
        assert "dc" not in car



SHARD_PARITY = {"volkswagen-golf": 21, "audi-a3": 31, "dacia-sandero": 2, "citroen-c1": 22,
                "peugeot-508-sw": 5, "mercedes-benz-c-220": 20, "a": 12}


def test_year_car_shard_matches_the_worker():
    from src.analytics.valuations import year_car_shard
    assert {s: year_car_shard(s) for s in SHARD_PARITY} == SHARD_PARITY


def test_year_car_shards_split_every_car_into_its_models_shard():
    from src.analytics.valuations import YEAR_CAR_SHARDS, year_car_shard, year_car_shards
    blob = {"v": 3, "cars": {
        "A1": {"ms": "volkswagen-golf", "y": 2015, "p": 9000, "fm": 10000, "ph": [[1, 9500]], "sd": 30},
        "A2": {"ms": "volkswagen-golf", "y": 2016, "p": 9500, "fm": 11000},
        "B1": {"ms": "audi-a3", "y": 2015, "p": 12000, "fm": 12500},
        "C1": {"y": 2015, "p": 5000, "fm": 6000},
    }}
    shards = year_car_shards(blob)
    assert len(shards) == YEAR_CAR_SHARDS
    assert all(s["v"] == 3 for s in shards)
    assert set(shards[year_car_shard("volkswagen-golf")]["cars"]) == {"A1", "A2"}
    assert set(shards[year_car_shard("audi-a3")]["cars"]) == {"B1"}
    assert sum(len(s["cars"]) for s in shards) == 3
    assert shards[year_car_shard("volkswagen-golf")]["cars"]["A1"] == {
        "ms": "volkswagen-golf", "y": 2015, "p": 9000, "fm": 10000}


CAR_PARITY = {"JFn0I": 26,
              "8Q17BB": 30,
              "as24_de:bb920d7a-1111-4222-8333-444455556666": 13,
              "autoscout24:bb920d7a-1111-4222-8333-444455556666": 13,
              "ka_de:3470578973": 20}


def test_car_shard_matches_the_worker():
    from src.analytics.valuations import car_shard
    assert {i: car_shard(i) for i in CAR_PARITY} == CAR_PARITY


def test_car_shards_answer_every_id_from_its_own_part():
    from src.analytics.valuations import CAR_SHARDS, car_shard, car_shards
    cars = {f"Car{i}": {"y": 2015, "p": 9000 + i, "fm": 10000, "ph": [[1, 9500]]} for i in range(200)}
    alias = {f"8QT{i}": [f"Car{i}", 9100, 1] for i in range(50)}
    alias["8QGONE"] = ["Missing", 9100, 1]
    shards = car_shards({"v": 3, "cars": cars, "alias": alias})
    assert len(shards) == CAR_SHARDS
    assert all(s["v"] == 3 for s in shards)
    for olx_id, rec in cars.items():
        assert shards[car_shard(olx_id)]["cars"][olx_id] == rec
    for i in range(50):
        part = shards[car_shard(f"8QT{i}")]
        assert part["alias"][f"8QT{i}"] == [f"Car{i}", 9100, 1]
        assert part["cars"][f"Car{i}"] == cars[f"Car{i}"]
    assert not any("8QGONE" in s["alias"] for s in shards)
    assert max(len(s["cars"]) for s in shards) < 30


def test_car_shards_of_a_file_without_twins_or_cars():
    from src.analytics.valuations import CAR_SHARDS, car_shards
    assert car_shards({"v": 3}) == [{"v": 3, "cars": {}, "alias": {}}] * CAR_SHARDS


def test_the_build_writes_the_files_the_worker_reads(tmp_path):
    import json

    from scripts.build_dashboard_data import _write_shards
    from src.analytics.valuations import CAR_SHARDS, YEAR_CAR_SHARDS, car_shard, year_car_shard
    rec = {"t": "Citroën C3", "ms": "citroen-c3", "y": 2015, "p": 9000, "fm": 10000, "imp": 1}
    sizes = {}
    _write_shards(tmp_path, {"v": 3, "cars": {"JFn0I": rec}, "alias": {"8Q17BB": ["JFn0I", 9100, 1]}}, sizes)
    assert set(sizes) == {p.name for p in tmp_path.iterdir()} == (
        {f"cars_{i:02d}.json" for i in range(CAR_SHARDS)}
        | {f"yearcars_{i:02d}.json" for i in range(YEAR_CAR_SHARDS)})

    def read(name):
        return json.loads((tmp_path / name).read_text())

    assert read(f"cars_{car_shard('JFn0I'):02d}.json")["cars"]["JFn0I"] == rec
    assert read(f"cars_{car_shard('8Q17BB'):02d}.json")["alias"] == {"8Q17BB": ["JFn0I", 9100, 1]}
    year = read(f"yearcars_{year_car_shard('citroen-c3'):02d}.json")["cars"]["JFn0I"]
    assert year == {k: v for k, v in rec.items() if k != "imp"}


class TestTwinAliases:
    def _pair(self, sv_price=9000, district_b="Porto", km_b=150000):
        rows = pd.concat([
            _listings(olx_id="AAA", source="olx", district="Porto"),
            _listings(olx_id="8QSV1", source="standvirtual", district=district_b,
                      mileage_km=km_b, price_eur=sv_price),
        ], ignore_index=True)
        return build_valuations(rows, _predictions())

    def test_a_standvirtual_twin_points_at_the_priced_olx_advert(self):
        blob = self._pair(sv_price=8800)
        assert "8QSV1" not in blob["cars"]
        assert blob["alias"]["8QSV1"] == ["AAA", 8800, 1]

    def test_a_different_car_gets_no_alias(self):
        assert "alias" not in self._pair(km_b=151000)
        assert "alias" not in self._pair(district_b="Lisboa")

    def test_an_ambiguous_key_gets_no_alias(self):
        rows = pd.concat([
            _listings(olx_id="AAA", source="olx", district="Porto"),
            _listings(olx_id="BBB", source="olx", district="Porto"),
            _listings(olx_id="8QSV1", source="standvirtual", district="Porto"),
        ], ignore_index=True)
        preds = pd.concat([_predictions(), _predictions().assign(olx_id="BBB")], ignore_index=True)
        assert "alias" not in build_valuations(rows, preds)

