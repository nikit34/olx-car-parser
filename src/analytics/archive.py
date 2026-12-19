from __future__ import annotations

import pandas as pd

from src.analytics.model_pages import slugify
from src.analytics.valuations import YEAR_CAR_SHARDS, year_car_shard

ARCHIVE_SINCE = "2026-03-27"
ARCHIVE_SOURCES = ("olx", "standvirtual")
ARCHIVE_MIN_PRICE = 300
ARCHIVE_MAX_PRICE = 500_000
ARCHIVE_FUELS = ("", "Gasolina", "Diesel", "Híbrido", "Híbrido plug-in", "Elétrico", "GPL ou GNC")


def fuel_code(value) -> int:
    if not isinstance(value, str):
        return 0
    k = slugify(value)
    if "plug" in k:
        return 4
    if k.startswith("hibrido"):
        return 3
    if k.startswith("eletrico") or k.startswith("electrico"):
        return 5
    if k == "diesel":
        return 2
    if k == "gasolina":
        return 1
    if k in ("gpl", "gnc"):
        return 6
    return 0


def _days(series: pd.Series, origin: pd.Timestamp) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce", utc=True)
    return (ts.dt.floor("D") - origin).dt.days


def _int_or_none(v):
    if v is None or pd.isna(v):
        return None
    return int(round(float(v)))


def build_archive(listings: pd.DataFrame, snapshots: pd.DataFrame | None,
                  since: str = ARCHIVE_SINCE) -> dict:
    origin = pd.Timestamp(since, tz="UTC")
    empty = {"v": 1, "d0": since, "fl": list(ARCHIVE_FUELS), "dl": [], "m": {}}
    if listings is None or listings.empty:
        return empty
    df = listings
    if "source" in df.columns:
        df = df[df["source"].isin(ARCHIVE_SOURCES)]
    if "duplicate_of" in df.columns:
        df = df[~df["duplicate_of"].map(lambda v: isinstance(v, str) and v != "")]
    df = df.assign(
        fs_day=_days(df["first_seen_at"], origin),
        ls_day=pd.concat([_days(df[c], origin) for c in ("last_scraped_at", "last_seen_at")
                          if c in df.columns], axis=1).max(axis=1),
        year_num=pd.to_numeric(df["year"], errors="coerce"),
    )
    df = df[df["ls_day"].notna() & df["fs_day"].notna() & df["year_num"].notna()]
    df = df[(df["ls_day"] >= 0) & (df["fs_day"] <= df["ls_day"])]
    slugs = [slugify(f"{b}-{m}") if isinstance(b, str) and isinstance(m, str) else ""
             for b, m in zip(df["brand"], df["model"])]
    df = df.assign(slug_key=slugs)
    df = df[df["slug_key"] != ""]
    if df.empty:
        return empty

    prices: dict[str, list] = {}
    if snapshots is not None and not snapshots.empty:
        s = snapshots[snapshots["olx_id"].isin(set(df["olx_id"]))]
        s = s.assign(_d=_days(s["scraped_at"], origin),
                     _p=pd.to_numeric(s["price_eur"], errors="coerce"))
        s = s[s["_d"].notna() & s["_p"].between(ARCHIVE_MIN_PRICE, ARCHIVE_MAX_PRICE)]
        s = s.sort_values(["olx_id", "scraped_at"])
        s = s.assign(_p=s["_p"].round().astype(int), _d=s["_d"].astype(int))
        changed = (s["olx_id"] != s["olx_id"].shift()) | (s["_p"] != s["_p"].shift())
        s = s[changed]
        for olx_id, d, p in zip(s["olx_id"], s["_d"], s["_p"]):
            prices.setdefault(olx_id, []).append((d, p))

    km_col = "mileage_km" if "mileage_km" in df.columns else None
    districts = sorted({d for d in df.get("district", pd.Series(dtype=object))
                        if isinstance(d, str) and d.strip()})
    dindex = {d: i for i, d in enumerate(districts)}
    models: dict[str, dict[str, list]] = {}
    for r in df.itertuples(index=False):
        series = prices.get(r.olx_id)
        if not series:
            p = pd.to_numeric(getattr(r, "price_eur", None), errors="coerce")
            if p is None or pd.isna(p) or not ARCHIVE_MIN_PRICE <= p <= ARCHIVE_MAX_PRICE:
                continue
            series = [(int(r.fs_day), int(round(p)))]
        km = _int_or_none(getattr(r, km_col)) if km_col else None
        row = [
            int(r.fs_day), int(r.ls_day),
            None if km is None or km < 0 else int(round(km / 1000)),
            fuel_code(getattr(r, "fuel_type", None)),
            _int_or_none(getattr(r, "horsepower", None)),
            dindex.get(getattr(r, "district", None)),
            series[0][1],
        ]
        for d, p in series[1:]:
            row += [d, p]
        models.setdefault(r.slug_key, {}).setdefault(str(int(r.year_num)), []).append(row)
    for years in models.values():
        for rows in years.values():
            rows.sort(key=lambda x: (x[0], x[1]))
    return {"v": 1, "d0": since, "fl": list(ARCHIVE_FUELS), "dl": districts, "m": models}


def archive_shards(archive: dict, built_at: str | None = None,
                   shards: int = YEAR_CAR_SHARDS) -> list[dict]:
    head = {k: archive.get(k) for k in ("v", "d0", "fl", "dl")}
    if built_at:
        head["built_at"] = built_at
    out = [dict(head, m={}) for _ in range(shards)]
    for slug, years in (archive.get("m") or {}).items():
        out[year_car_shard(slug, shards)]["m"][slug] = years
    return out
