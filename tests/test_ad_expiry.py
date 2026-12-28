"""An ad that ran out must not pass for a sold car, and a sold car must not
pass for an ad that ran out: both mistakes shift the days-to-sell figure of
every model and neither shows on the page.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.accuracy import accepted_price_rows
from src.analytics.ad_expiry import not_sold, ran_out, with_ran_out
from src.analytics.hazard import _build_target
from src.analytics.liquidity import build_liquidity, chain_relists
from src.analytics.outcomes import build_outcomes
from src.analytics.relist import find_relists
from src.analytics.turnover import compute_turnover_stats
from src.dashboard.data_loader import prepare_active_for_model

START = pd.Timestamp("2026-06-01 09:00:00")


def _ad(seen, gone, source="olx", until=None, reason="sold", active=False, **more):
    day = pd.Timedelta(days=1)
    return {
        "olx_id": "a1", "brand": "Volkswagen", "model": "Golf", "year": 2015,
        "price_eur": 9000.0, "first_price_eur": 9000.0, "source": source, "is_active": active,
        "deactivation_reason": None if active else reason,
        "first_seen_at": START,
        "last_scraped_at": pd.NaT if seen is None else START + seen * day,
        "deactivated_at": pd.NaT if gone is None else START + gone * day,
        "valid_until": pd.NaT if until is None else START + until * day,
        **more,
    }


def _one(*args, **kw) -> bool:
    return bool(ran_out(pd.DataFrame([_ad(*args, **kw)])).iloc[0])


class TestRule:
    @pytest.mark.parametrize("source, days", [
        ("olx", 15), ("olx", 30), ("olx", 60), ("olx", 90),
        ("standvirtual", 15), ("standvirtual", 30), ("standvirtual", 45), ("standvirtual", 60),
    ])
    def test_an_ad_gone_on_the_last_day_of_its_run_ran_out(self, source, days):
        assert _one(days - 0.2, days + 0.1, source)

    @pytest.mark.parametrize("seen, gone", [(28.5, 28.9), (31.0, 31.3), (15.4, 15.8), (3.0, 3.2)])
    def test_an_ad_gone_on_any_other_day_was_taken_down(self, seen, gone):
        assert not _one(seen, gone)

    def test_a_run_only_one_site_has_does_not_count_on_the_other(self):
        assert _one(44.8, 45.1, "standvirtual")
        assert not _one(44.8, 45.1, "olx")

    def test_a_long_blind_spell_counts_only_where_running_out_is_likelier(self):
        assert _one(25, 35)
        assert not _one(8, 18)
        assert not _one(20, 40)

    def test_an_ad_never_confirmed_alive_goes_by_the_day_it_was_missed(self):
        assert _one(None, 30.2)
        assert not _one(None, 33.0)

    def test_the_end_date_the_site_gave_beats_the_length_of_the_run(self):
        assert _one(33.8, 34.1, until=34)
        assert not _one(29.8, 30.1, until=34)

    def test_only_portuguese_ads_the_scrape_saw_end_are_judged(self):
        assert not _one(29.8, 30.1, "as24_de")
        assert not _one(29.8, 30.1, reason="expired")
        assert not _one(29.8, None, active=True)

    def test_dates_with_and_without_a_zone_read_the_same(self):
        ad = _ad(29.8, 30.1)
        ad["first_seen_at"] = ad["first_seen_at"].tz_localize("UTC")
        assert bool(ran_out(pd.DataFrame([ad])).iloc[0])

    def test_a_frame_without_the_columns_is_left_alone(self):
        bare = pd.DataFrame([{"olx_id": "a1"}])
        assert not ran_out(bare).any()
        assert not not_sold(bare).any()
        assert with_ran_out(bare) is bare
        assert with_ran_out(pd.DataFrame()).empty

    def test_the_label_replaces_only_what_ran_out_and_survives_a_second_pass(self):
        frame = pd.DataFrame([_ad(29.8, 30.1), _ad(10, 10.2, olx_id="a2"),
                              _ad(5, None, active=True, olx_id="a3")])
        once = with_ran_out(frame)
        assert list(once["deactivation_reason"].fillna("-")) == ["ran_out", "sold", "-"]
        assert list(frame["deactivation_reason"].fillna("-")) == ["sold", "sold", "-"]
        assert list(with_ran_out(once)["deactivation_reason"].fillna("-")) == ["ran_out", "sold", "-"]


def _market():
    ads = [_ad(29.8, 30.1, olx_id=f"x{i}") for i in range(60)]
    ads += [_ad(10 + i % 5, 10.2 + i % 5, olx_id=f"s{i}") for i in range(60)]
    ads += [_ad(100, None, active=True, olx_id=f"l{i}") for i in range(20)]
    return pd.DataFrame(ads)


class TestReaders:
    def test_a_car_whose_ad_ran_out_is_still_for_sale_on_the_curve(self):
        now = START + pd.Timedelta(days=100)
        before = build_liquidity(_market(), now=now)["market"]
        after = build_liquidity(with_ran_out(_market()), now=now)["market"]
        assert before["s30"] == pytest.approx(120 / 140, abs=0.01)
        assert after["s30"] == pytest.approx(60 / 140, abs=0.01)
        assert (after["n"], after["cn"], after["xn"]) == (60, 80, 60)
        assert "xn" not in before

    def test_a_chain_ends_the_way_its_last_ad_ended(self):
        ads = with_ran_out(pd.DataFrame([
            _ad(29.8, 30.1, olx_id="first"),
            _ad(50, 50.2, olx_id="second", first_seen_at=START + pd.Timedelta(days=40)),
        ]))
        pairs = pd.DataFrame([{"original_olx_id": "first", "relist_olx_id": "second",
                               "match_score": 0.9, "gap_days": 10.0}])
        assert list(chain_relists(ads, pairs)["deactivation_reason"]) == ["sold"]

    def test_the_outcome_is_not_a_sale_and_its_price_was_not_accepted(self):
        ads = with_ran_out(pd.DataFrame([_ad(29.8, 30.1, olx_id="x"), _ad(12, 12.2, olx_id="s")]))
        out = build_outcomes(ads, None, None).set_index("car_id")
        assert not out.loc["x", "sold"] and not out.loc["x", "still_active"]
        assert out.loc["s", "sold"]
        assert list(accepted_price_rows(out.reset_index())["car_id"]) == ["s"]

    def test_the_sale_model_learns_that_day_thirty_came_without_a_buyer(self):
        ads = with_ran_out(pd.DataFrame([_ad(29.8, 30.1), _ad(14.8, 15.1), _ad(12, 12.2)]))
        y, labeled = _build_target(ads, 30, now=pd.Timestamp("2026-12-01", tz="UTC"))
        assert list(labeled) == [True, False, True]
        assert (y[0], y[2]) == (0, 1)

    def test_the_weekly_turnover_leaves_it_out(self):
        ads = _market()
        ads["last_seen_at"] = pd.Timestamp.now()
        before = compute_turnover_stats(ads)["weekly_turnover"].iloc[0]
        after = compute_turnover_stats(with_ran_out(ads))["weekly_turnover"].iloc[0]
        assert after == pytest.approx(before / 2, abs=0.1)

    def test_its_next_ad_is_still_searched_for(self):
        spec = {"mileage_km": 80_000, "engine_cc": 1968, "horsepower": 150, "fuel_type": "Diesel",
                "transmission": "Manual", "color": "Cinzento", "district": "Porto",
                "generation": "Mk7", "doors": "4-5", "seats": 5, "duplicate_of": None}
        ads = with_ran_out(pd.DataFrame([
            _ad(29.8, 30.1, olx_id="first", **spec),
            _ad(45, None, active=True, olx_id="second", **{
                **spec, "first_seen_at": START + pd.Timedelta(days=36)}),
        ]))
        ads["first_seen_at"] = pd.to_datetime(ads["first_seen_at"], utc=True)
        ads["deactivated_at"] = pd.to_datetime(ads["deactivated_at"], utc=True)
        assert ads["deactivation_reason"].iloc[0] == "ran_out"
        found = find_relists(ads, dom_median_by_segment={})
        assert list(found["original_olx_id"]) == ["first"]

    def test_the_price_model_keeps_the_row_at_the_discount_it_had(self):
        from src.analytics.price_model import _build_sold_target_adjustment

        plain = pd.DataFrame([_ad(29.8, 30.1, mileage_km=100_000)])
        rows = prepare_active_for_model(with_ran_out(plain), include_sold=True)
        assert list(rows["deactivation_reason"]) == ["ran_out"]
        assert prepare_active_for_model(with_ran_out(plain)).empty
        got = _build_sold_target_adjustment(rows)
        want = _build_sold_target_adjustment(plain)
        assert got[0][0] == want[0][0] == pytest.approx(0.94)
        assert got[1][0] == want[1][0] == 1.0
