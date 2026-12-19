import pandas as pd

from src.analytics.archive import (
    ARCHIVE_FUELS, archive_shards, build_archive, fuel_code,
)
from src.analytics.valuations import YEAR_CAR_SHARDS, year_car_shard


def _listing(olx_id, **kw):
    row = {
        "olx_id": olx_id, "source": "olx", "duplicate_of": None,
        "brand": "Volkswagen", "model": "Golf", "year": 2015,
        "mileage_km": 150400, "fuel_type": "Diesel", "horsepower": 110,
        "district": "Lisboa", "price_eur": 9000.0,
        "first_seen_at": pd.Timestamp("2026-04-01 10:00"),
        "last_scraped_at": pd.Timestamp("2026-05-01 06:00"),
        "last_seen_at": pd.Timestamp("2026-04-01 10:00"),
    }
    row.update(kw)
    return row


def _snap(olx_id, when, price):
    return {"olx_id": olx_id, "scraped_at": pd.Timestamp(when), "price_eur": price}


def test_rows_carry_online_days_and_only_price_changes():
    listings = pd.DataFrame([_listing("a")])
    snaps = pd.DataFrame([
        _snap("a", "2026-04-01 10:00", 9500), _snap("a", "2026-04-05 10:00", 9500),
        _snap("a", "2026-04-10 10:00", 9000), _snap("a", "2026-04-20 10:00", 9000),
    ])
    doc = build_archive(listings, snaps)
    assert doc["d0"] == "2026-03-27"
    assert doc["fl"] == list(ARCHIVE_FUELS)
    assert doc["dl"] == ["Lisboa"]
    assert doc["m"]["volkswagen-golf"]["2015"] == [[5, 35, 150, 2, 110, 0, 9500, 14, 9000]]


def test_last_day_takes_the_later_of_scrape_and_seen():
    listings = pd.DataFrame([_listing("a", last_scraped_at=None,
                                      last_seen_at=pd.Timestamp("2026-06-15 08:00"))])
    doc = build_archive(listings, pd.DataFrame(columns=["olx_id", "scraped_at", "price_eur"]))
    row = doc["m"]["volkswagen-golf"]["2015"][0]
    assert row[:2] == [5, 80]
    assert row[6] == 9000


def test_duplicates_foreign_sources_junk_prices_and_gone_cars_are_dropped():
    listings = pd.DataFrame([
        _listing("keep"),
        _listing("dupe", source="standvirtual", duplicate_of="keep"),
        _listing("de", source="as24_de"),
        _listing("cheap", price_eur=150.0),
        _listing("old", last_scraped_at=pd.Timestamp("2026-03-01"),
                 last_seen_at=pd.Timestamp("2026-03-01")),
        _listing("nameless", brand=float("nan")),
        _listing("noyear", year=None),
    ])
    doc = build_archive(listings, None)
    rows = doc["m"]["volkswagen-golf"]["2015"]
    assert len(rows) == 1 and rows[0][6] == 9000
    assert list(doc["m"]) == ["volkswagen-golf"]


def test_unknown_mileage_power_and_district_stay_empty():
    listings = pd.DataFrame([_listing("a", mileage_km=None, horsepower=None, district=None,
                                      fuel_type="Híbrido Plug-In")])
    row = build_archive(listings, None)["m"]["volkswagen-golf"]["2015"][0]
    assert row[2] is None and row[4] is None and row[5] is None
    assert ARCHIVE_FUELS[row[3]] == "Híbrido plug-in"


def test_fuel_codes_cover_the_spellings_in_the_database():
    seen = {v: ARCHIVE_FUELS[fuel_code(v)] for v in (
        "Diesel", "Gasolina", "Eléctrico", "Elétrico", "Híbrido Plug-in", "Híbrido Plug-In",
        "Híbrido", "Híbrido (Gasolina)", "Híbrido (Diesel)", "GPL", "GNC", "Hidrogénio", None, float("nan"))}
    assert seen["Eléctrico"] == seen["Elétrico"] == "Elétrico"
    assert seen["Híbrido Plug-in"] == seen["Híbrido Plug-In"] == "Híbrido plug-in"
    assert seen["Híbrido (Gasolina)"] == seen["Híbrido (Diesel)"] == "Híbrido"
    assert seen["GNC"] == "GPL ou GNC"
    assert seen["Hidrogénio"] == seen[None] == ""


def test_shards_split_by_the_same_hash_as_year_cars():
    listings = pd.DataFrame([_listing("a"), _listing("b", brand="Renault", model="Mégane")])
    doc = build_archive(listings, None)
    shards = archive_shards(doc, "2026-12-18T06:00:00Z")
    assert len(shards) == YEAR_CAR_SHARDS
    for slug in ("volkswagen-golf", "renault-megane"):
        shard = shards[year_car_shard(slug)]
        assert slug in shard["m"]
        assert shard["d0"] == "2026-03-27" and shard["built_at"] == "2026-12-18T06:00:00Z"
    assert sum(len(s["m"]) for s in shards) == 2
