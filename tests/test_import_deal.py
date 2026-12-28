"""The import comparison: what has to be true before a saving is published.

The claim on these pages is the strongest one on the site — buy there, pay the
tax, and you still come out ahead — so the gates matter more than the arithmetic.
Pinned here: both sides of the same model year or no cell; the same engines in the
same proportions on both sides; one car counted once however many sites carry it;
the ISV computed per German listing rather than off a median car; the fee band
carried through to both ends of the answer; and nothing published for a model that
only one market has.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.import_deal import (
    MIN_CELLS,
    MIN_DE_YEAR_N,
    MIN_ISV_N,
    MIN_PT_YEAR_N,
    POWER_TOL,
    build_import_pages,
    fees_band,
)

NOW_YEAR = 2026


def _de(n, *, year=2016, price=10000, brand="Volkswagen", model="Golf",
        co2=120, cc=1598, fuel="Diesel", km=150000, hp=110, taxable=None):
    """n German listings; ``taxable`` limits how many carry a usable CO2."""
    taxable = n if taxable is None else taxable
    return [{
        "brand": brand, "model": model, "year": year,
        "price_eur": price + (i % 5) * 100,
        "co2_g_km": co2 if i < taxable else None,
        "engine_cc": cc, "fuel_type": fuel, "mileage_km": km, "horsepower": hp,
    } for i in range(n)]


def _pt(n, *, year=2016, price=14000, brand="Volkswagen", model="Golf", km=180000,
        hp=110, fuel="Diesel"):
    return [{
        "brand": brand, "model": model, "year": year,
        "price_eur": price + (i % 5) * 100, "mileage_km": km, "is_active": True,
        "horsepower": hp, "fuel_type": fuel,
    } for i in range(n)]


def _build(de_rows, pt_rows):
    return build_import_pages(pd.DataFrame(pt_rows), pd.DataFrame(de_rows),
                              now_year=NOW_YEAR)


def _two_good_years(**over):
    de = _de(MIN_DE_YEAR_N, year=2016, **over) + _de(MIN_DE_YEAR_N, year=2017, **over)
    fuel = over.get("fuel", "Diesel")
    pt = _pt(MIN_PT_YEAR_N, year=2016, fuel=fuel) + _pt(MIN_PT_YEAR_N, year=2017, fuel=fuel)
    return de, pt


class TestTheAnswer:
    def test_the_landed_cost_is_the_german_price_plus_tax_plus_fees(self):
        de, pt = _two_good_years()
        doc = _build(de, pt)
        rec = doc["models"]["volkswagen-golf"]
        lo, hi = fees_band()
        cell = rec["yr"][0]
        assert cell["ll"] == round(cell["dm"] + cell["isv"] + lo)
        assert cell["lh"] == round(cell["dm"] + cell["isv"] + hi)
        assert cell["isv"] > 0

    def test_the_saving_is_a_band_because_the_fees_are(self):
        de, pt = _two_good_years()
        cell = _build(de, pt)["models"]["volkswagen-golf"]["yr"][0]
        lo, hi = fees_band()
        assert cell["gh"] - cell["gl"] == pytest.approx(hi - lo, abs=1)
        assert cell["gl"] == cell["ptm"] - cell["lh"]

    def test_a_model_that_lands_dearer_is_published_as_a_loss(self):
        de, pt = _two_good_years(price=20000)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert rec["wins"] == 0
        assert rec["med_gap"] < 0

    def test_both_markets_carry_their_own_sample_size(self):
        de = _de(12, year=2016) + _de(11, year=2017)
        pt = _pt(9, year=2016) + _pt(7, year=2017)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert [c["nde"] for c in rec["yr"]] == [11, 12]
        assert [c["npt"] for c in rec["yr"]] == [7, 9]


class TestGates:
    def test_a_year_only_germany_has_is_not_a_cell(self):
        de = _de(MIN_DE_YEAR_N, year=2016) + _de(MIN_DE_YEAR_N, year=2017) \
            + _de(MIN_DE_YEAR_N, year=2011)
        pt = _pt(MIN_PT_YEAR_N, year=2016) + _pt(MIN_PT_YEAR_N, year=2017)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert {c["y"] for c in rec["yr"]} == {2016, 2017}

    def test_a_thin_german_year_is_not_a_cell(self):
        de = _de(MIN_DE_YEAR_N - 1, year=2016) + _de(MIN_DE_YEAR_N, year=2017)
        pt = _pt(MIN_PT_YEAR_N, year=2016) + _pt(MIN_PT_YEAR_N, year=2017)
        assert _build(de, pt)["models"] == {}

    def test_a_thin_portuguese_year_is_not_a_cell(self):
        de = _de(MIN_DE_YEAR_N, year=2016) + _de(MIN_DE_YEAR_N, year=2017)
        pt = _pt(MIN_PT_YEAR_N - 1, year=2016) + _pt(MIN_PT_YEAR_N, year=2017)
        assert _build(de, pt)["models"] == {}

    def test_a_year_where_too_few_cars_can_be_taxed_is_dropped(self):
        de = _de(MIN_DE_YEAR_N, year=2016, taxable=MIN_ISV_N - 1) \
            + _de(MIN_DE_YEAR_N, year=2017)
        pt = _pt(MIN_PT_YEAR_N, year=2016) + _pt(MIN_PT_YEAR_N, year=2017)
        assert _build(de, pt)["models"] == {}

    def test_one_good_year_is_not_a_page(self):
        assert MIN_CELLS == 2
        de = _de(MIN_DE_YEAR_N, year=2016)
        pt = _pt(MIN_PT_YEAR_N, year=2016)
        assert _build(de, pt)["models"] == {}

    def test_a_model_portugal_does_not_sell_never_appears(self):
        de, pt = _two_good_years()
        de += _de(MIN_DE_YEAR_N, year=2016, brand="Opel", model="Insignia") \
            + _de(MIN_DE_YEAR_N, year=2017, brand="Opel", model="Insignia")
        assert set(_build(de, pt)["models"]) == {"volkswagen-golf"}

    def test_an_empty_german_side_publishes_nothing_but_still_states_the_costs(self):
        doc = build_import_pages(pd.DataFrame(_pt(30)), pd.DataFrame(), now_year=NOW_YEAR)
        assert doc["models"] == {}
        assert doc["costs"]["lo"] > 0 and doc["costs"]["hi"] > doc["costs"]["lo"]


class TestSameEngine:
    @staticmethod
    def _golf(de, pt):
        years = (2016, 2017)
        doc = _build([row for y in years for part in de for row in _de(part[0], year=y, **part[1])],
                     [row for y in years for part in pt for row in _pt(part[0], year=y, **part[1])])
        return doc["models"].get("volkswagen-golf")

    def test_a_version_only_portugal_sells_does_not_set_the_price(self):
        rec = self._golf([(10, {"hp": 150})],
                         [(5, {"hp": 150, "price": 15000}), (20, {"hp": 300, "price": 40000})])
        assert [(c["ptm"], c["npt"]) for c in rec["yr"]] == [(15200, 5), (15200, 5)]

    def test_versions_weigh_here_what_they_weigh_in_germany(self):
        rec = self._golf([(12, {"hp": 115}), (4, {"hp": 245, "price": 20000})],
                         [(6, {"hp": 115, "km": 100000}),
                          (18, {"hp": 245, "price": 30000, "km": 10000})])
        assert all((c["nde"], c["npt"]) == (16, 24) for c in rec["yr"])
        assert all(c["ptm"] < 14500 and c["ptkm"] == 100000 for c in rec["yr"])

    def test_power_may_differ_by_fifteen_percent_and_no_more(self):
        assert self._golf([(10, {"hp": 100})], [(5, {"hp": 115})])
        assert self._golf([(10, {"hp": 115})], [(5, {"hp": 100})])
        assert self._golf([(10, {"hp": 100})], [(5, {"hp": 116})]) is None

    def test_a_version_resting_on_one_portuguese_car_is_not_published(self):
        assert self._golf([(11, {"hp": 150}), (3, {"hp": 245})],
                          [(1, {"hp": 150}), (8, {"hp": 245})]) is None

    def test_a_car_of_unknown_power_counts_on_neither_side(self):
        rec = self._golf([(10, {}), (3, {"hp": None})], [(5, {}), (7, {"hp": None, "price": 40000})])
        assert all((c["nde"], c["npt"], c["ptm"]) == (10, 5, 14200) for c in rec["yr"])

    @pytest.mark.parametrize("other", ["Híbrido Plug-in", "Híbrido", "Eléctrico"])
    def test_hybrids_and_electric_cars_meet_only_their_own_kind(self, other):
        rec = self._golf([(10, {"fuel": "Gasolina"})],
                         [(5, {"fuel": "Diesel"}), (9, {"fuel": other, "price": 9000})])
        assert all((c["npt"], c["ptm"]) == (5, 14200) for c in rec["yr"])

    def test_with_equal_votes_the_price_is_the_plain_median(self):
        rec = self._golf([(10, {})], [(6, {})])
        assert all(c["ptm"] == 14150 for c in rec["yr"])

    def test_a_german_car_without_a_pair_leaves_no_trace(self):
        def build(extra):
            de, pt = _two_good_years()
            rows = [{**row, "read_at": pd.Timestamp("2026-12-27")} for row in de]
            rows += [{**row, "read_at": pd.Timestamp("2026-08-30")} for year in (2016, 2017)
                     for row in _de(extra, year=year, hp=300, price=50000, co2=250, cc=2998, km=9000)]
            return _build(rows, pt)
        assert build(15) == build(0)

    def test_the_power_compared_is_the_german_one(self):
        assert _build(*_two_good_years())["power_tol"] == POWER_TOL == 0.15
        rec = self._golf([(10, {"hp": 100})], [(5, {"hp": 110})])
        assert all(c["hp"] == 100 for c in rec["yr"])


class TestOneCarOnTwoSites:
    @staticmethod
    def _npt(advert_ids, **over):
        rows = [{**row, "olx_id": f"{year}-{own}", "duplicate_of": of and f"{year}-{of}", **over.get(own, {})}
                for year in (2016, 2017)
                for row, (own, of) in zip(_pt(len(advert_ids), year=year), advert_ids)]
        doc = _build(_de(MIN_DE_YEAR_N, year=2016) + _de(MIN_DE_YEAR_N, year=2017), rows)
        return [c["npt"] for y in doc["models"].values() for c in y["yr"]]

    def test_two_adverts_of_one_car_count_as_one(self):
        cars = [(own, None) for own in "abcde"]
        copies = [(own.upper(), own) for own in "abcde"]
        assert self._npt(cars + copies) == [5, 5]
        assert self._npt(cars[:4] + copies[:4]) == [], "four cars pass for eight"

    def test_a_copy_stands_in_for_an_advert_that_is_gone(self):
        cars = [(own, None) for own in "abcd"]
        assert self._npt(cars + [("E", "e")]) == [5, 5]
        assert self._npt(cars[:3] + [("E", "e"), ("F", "e")]) == [], "two copies of one car count as two"

    def test_a_copy_stands_in_for_an_advert_that_hides_the_power(self):
        cars = [(own, None) for own in "abcde"]
        assert self._npt(cars + [("A", "a")], a={"horsepower": None}) == [5, 5]

    def test_the_first_advert_sets_the_price(self):
        rows = [{**row, "olx_id": f"{year}-{i}{tag}", "duplicate_of": of and f"{year}-{i}", "price_eur": price}
                for year in (2016, 2017) for tag, of, price in (("B", True, 9000), ("", None, 14000))
                for i, row in enumerate(_pt(MIN_PT_YEAR_N, year=year))]
        doc = _build(_de(MIN_DE_YEAR_N, year=2016) + _de(MIN_DE_YEAR_N, year=2017), rows)
        assert [c["ptm"] for c in doc["models"]["volkswagen-golf"]["yr"]] == [14000, 14000]


class TestWhenTheGermanPricesWereRead:
    def _dated(self, year, day, n=MIN_DE_YEAR_N, **over):
        return [{**row, "is_active": True, "read_at": pd.Timestamp(day), **over}
                for row in _de(n, year=year)]

    def test_the_page_carries_the_first_and_the_last_day(self):
        de = (self._dated(2016, "2026-08-30 23:10") + self._dated(2017, "2026-12-29 04:02")
              + self._dated(2010, "2026-06-01 10:00"))
        pt = _pt(MIN_PT_YEAR_N, year=2016) + _pt(MIN_PT_YEAR_N, year=2017)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert rec["seen"] == ["2026-08-30", "2026-12-29"], "a year off the page has no say"

    def test_a_car_taken_off_sale_no_longer_counts(self):
        de = (self._dated(2016, "2026-12-29") + self._dated(2017, "2026-12-29")
              + self._dated(2016, "2026-08-30", n=30, is_active=False, price_eur=1))
        pt = _pt(MIN_PT_YEAR_N, year=2016) + _pt(MIN_PT_YEAR_N, year=2017)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert rec["seen"] == ["2026-12-29", "2026-12-29"]
        assert [c["nde"] for c in rec["yr"]] == [MIN_DE_YEAR_N, MIN_DE_YEAR_N]
        assert all(c["dl"] > 1 for c in rec["yr"])


class TestSpellingAndTax:
    def test_the_two_markets_spell_the_same_car_differently(self):
        de = _de(MIN_DE_YEAR_N, year=2016, brand="Citroen", model="Megane") \
            + _de(MIN_DE_YEAR_N, year=2017, brand="Citroen", model="Megane")
        pt = _pt(MIN_PT_YEAR_N, year=2016, brand="Citroën", model="Mégane") \
            + _pt(MIN_PT_YEAR_N, year=2017, brand="Citroën", model="Mégane")
        assert "citroen-megane" in _build(de, pt)["models"]

    def test_an_electric_car_is_exempt_and_still_gets_a_cell(self):
        de, pt = _two_good_years(fuel="Eléctrico", co2=0)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert all(c["isv"] == 0 for c in rec["yr"])

    def test_a_plug_in_hybrid_cannot_be_taxed_here_so_it_is_not_published(self):
        de, pt = _two_good_years(fuel="Híbrido Plug-in")
        assert _build(de, pt)["models"] == {}

    def test_older_cars_pay_less_of_the_same_tax(self):
        de = _de(MIN_DE_YEAR_N, year=2013) + _de(MIN_DE_YEAR_N, year=2023)
        pt = _pt(MIN_PT_YEAR_N, year=2013) + _pt(MIN_PT_YEAR_N, year=2023)
        cells = {c["y"]: c["isv"] for c in _build(de, pt)["models"]["volkswagen-golf"]["yr"]}
        assert cells[2013] < cells[2023]

    def test_the_mileage_of_both_sides_is_carried_so_the_reader_can_see_the_mismatch(self):
        de = _de(MIN_DE_YEAR_N, year=2016, km=90000) + _de(MIN_DE_YEAR_N, year=2017, km=90000)
        pt = _pt(MIN_PT_YEAR_N, year=2016, km=180000) + _pt(MIN_PT_YEAR_N, year=2017, km=180000)
        rec = _build(de, pt)["models"]["volkswagen-golf"]
        assert all(c["dkm"] == 90000 and c["ptkm"] == 180000 for c in rec["yr"])
        assert rec["km_gap"] == pytest.approx(-0.5, abs=0.01)
