from src.analytics import market_year
from src.analytics.archive import ARCHIVE_FUELS
from src.analytics.market_year import build_market_year

DL = ["Central Anatolia", "Ilha da Madeira", "Lisboa"]


def _row(fs, ls, price, *changes, km=150, fuel=2, district=2):
    return [fs, ls, km, fuel, 110, district, price, *changes]


def _archive(models):
    return {"v": 1, "d0": "2026-03-27", "fl": list(ARCHIVE_FUELS), "dl": DL, "m": models}


def _golf_rows():
    may = [_row(40 + i, 92, 10000) for i in range(5)]
    june = [_row(70 + i, 92, 9000) for i in range(5)]
    return may + june


def test_price_change_compares_new_listings_of_the_same_model_and_year():
    doc = build_market_year(_archive({"volkswagen-golf": {"2015": _golf_rows()}}), 2026, "2026-06-30T23:00:00Z")
    ch = doc["change"]
    assert (ch["from"], ch["to"]) == ("2026-05", "2026-06")
    assert ch["by_month"] == [["2026-05", 0.0], ["2026-06", -10.0]]
    assert ch["pct"] == -10.0 and ch["cells"] == 1 and ch["ads"] == 5
    assert ch["lo"] is None and ch["hi"] is None
    assert doc["d1"] == "2026-06-30" and doc["ads"] == 10


def test_price_change_days_are_absolute_not_deltas():
    rows = _golf_rows() + [_row(40, 70, 10000, 60, 9000)]
    doc = build_market_year(_archive({"volkswagen-golf": {"2015": rows}}), 2026, "2026-06-30")
    cuts = doc["cuts"]
    assert cuts["ads"] == 1
    assert cuts["share"] == 100.0 and cuts["median_pct"] == 10.0 and cuts["median_eur"] == 1000
    assert cuts["by_days"] == [["31-60", 100.0, 1]]


def test_window_stops_at_the_through_date_and_drops_listings_gone_before_the_year():
    rows = _golf_rows() + [_row(-400, -300, 5000)]
    doc = build_market_year(_archive({"volkswagen-golf": {"2015": rows}}), 2026, "2026-05-20")
    assert doc["d1"] == "2026-05-20"
    assert doc["ads"] == 5
    assert doc["change"] is None
    assert build_market_year(_archive({}), 2026, "2026-06-30") is None
    assert build_market_year(_archive({"volkswagen-golf": {"2015": rows}}), 2025, "2026-06-30") is None


def test_regions_keep_portugal_only_and_fuel_shares_skip_unknown(monkeypatch):
    monkeypatch.setattr(market_year, "MIN_REGION", 1)
    monkeypatch.setattr(market_year, "MIN_REL_CELL", 2)
    rows = [
        _row(40, 92, 10000, district=2), _row(41, 92, 10000, district=2),
        _row(42, 92, 11500, district=1), _row(43, 92, 1000, district=0),
        _row(44, 92, 10000, district=None, fuel=0),
    ]
    clio = [_row(45, 92, 20000, fuel=5), _row(46, 92, 20000, fuel=5)]
    doc = build_market_year(_archive({"volkswagen-golf": {"2015": rows}, "renault-clio": {"2024": clio}}),
                            2026, "2026-06-30")
    assert [r[0] for r in doc["regions"]] == ["Ilha da Madeira", "Lisboa"]
    assert doc["regions"][0][1] == 15.0
    assert dict(doc["fuel"]["all"]) == {"Diesel": 66.7, "Elétrico": 33.3}
    assert doc["fuel"]["young"] == [["Elétrico", 100.0]] and doc["fuel"]["young_from"] == 2023
    assert doc["top"][0][:2] == ["volkswagen-golf", 5]
    assert doc["typical"]["km"] == 150000


def test_age_step_is_what_one_year_older_asks_less(monkeypatch):
    monkeypatch.setattr(market_year, "MIN_REL_CELL", 1)
    golf = {"2015": [_row(40, 92, 10000), _row(41, 92, 10000)], "2014": [_row(42, 92, 9000), _row(43, 92, 9000)]}
    doc = build_market_year(_archive({"volkswagen-golf": golf}), 2026, "2026-06-30")
    assert doc["age_step"] == {"pct": -10.0, "pairs": 1}
