from __future__ import annotations

import numpy as np
import pandas as pd

PT_DISTRICTS = (
    "Aveiro", "Beja", "Braga", "Bragança", "Castelo Branco", "Coimbra", "Évora", "Faro",
    "Guarda", "Leiria", "Lisboa", "Portalegre", "Porto", "Santarém", "Setúbal",
    "Viana do Castelo", "Vila Real", "Viseu",
)
MARKET_YEAR = 2026
PRICE_BANDS = (0, 2500, 5000, 10000, 15000, 20000, 30000)
CHANGE_BANDS = (0, 5000, 10000, 20000)
CUT_BUCKETS = ((1, 14), (15, 30), (31, 60), (61, 120), (121, None))
MIN_CELL = 5
MIN_REL_CELL = 10
MIN_REGION = 200
YOUNG_AGE = 3
TOP_MODELS = 10
BOOTSTRAP = 2000


def _flatten(archive: dict) -> pd.DataFrame:
    cols = ("slug", "year", "fs", "ls", "km", "fu", "di", "days", "prices")
    out = []
    for slug, years in (archive.get("m") or {}).items():
        for y, rows in years.items():
            for r in rows:
                days = [-(10 ** 9)] + r[7::2]
                prices = [r[6]] + r[8::2]
                out.append((slug, int(y), r[0], r[1], r[2], r[3], r[5], days, prices))
    return pd.DataFrame(out, columns=cols)


def _price_on(days: list, prices: list, day: int) -> float:
    return prices[int(np.searchsorted(np.asarray(days), day, side="right")) - 1]


def _active(df: pd.DataFrame, day: int) -> pd.DataFrame:
    act = df[(df["fs"] <= day) & (df["ls"] >= day)]
    return act.assign(p=[_price_on(d, p, day) for d, p in zip(act["days"], act["prices"])])


def _cells(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["slug", "year"])["p"].agg(["median", "size"])


def _paired(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j["size_a"] >= MIN_CELL) & (j["size_b"] >= MIN_CELL)].copy()
    j["r"] = np.log(j["median_b"] / j["median_a"])
    j["w"] = np.minimum(j["size_a"], j["size_b"])
    return j


def _wchange(j: pd.DataFrame) -> float | None:
    if j.empty:
        return None
    return float(np.exp(np.average(j["r"], weights=j["w"])) - 1)


def _pct(v: float | None) -> float | None:
    return None if v is None else round(v * 100, 1)


def _band_label(lo: int, hi: int | None) -> str:
    return f"{lo}-{hi}" if hi is not None else f"{lo}+"


def build_market_year(archive: dict, year: int, through: str) -> dict | None:
    df = _flatten(archive)
    if df.empty:
        return None
    d0 = pd.Timestamp(archive["d0"])
    y0 = max(pd.Timestamp(f"{year}-01-01"), d0)
    y1 = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(through[:10]))
    if y1 < y0:
        return None
    a, b = (y0 - d0).days, (y1 - d0).days
    df = df[(df["fs"] <= b) & (df["ls"] >= a)].copy()
    if df.empty:
        return None
    df["p_first"] = [_price_on(d, p, f) for d, p, f in zip(df["days"], df["prices"], df["fs"])]
    df["p_last"] = [_price_on(d, p, b) for d, p in zip(df["days"], df["prices"])]
    fuels = archive.get("fl") or []
    regions = archive.get("dl") or []
    new = df[df["fs"] >= a]

    start = (y0 + pd.Timedelta(days=35)).to_period("M").to_timestamp()
    months = []
    for m in pd.date_range(start, y1, freq="MS"):
        if (min(m + pd.offsets.MonthEnd(0), y1) - m).days < 14:
            continue
        months.append((m.strftime("%Y-%m"), min((m + pd.Timedelta(days=14) - d0).days, b)))
    stock = [[k, int(len(_active(df, day)))] for k, day in months]

    born = new.assign(p=new["p_first"],
                      mon=(d0 + pd.to_timedelta(new["fs"], unit="D")).dt.strftime("%Y-%m"))
    change = None
    if len(months) >= 2:
        first, last = months[0][0], months[-1][0]
        base = _cells(born[born["mon"] == first])
        by_month = [[k, _pct(_wchange(_paired(base, _cells(born[born["mon"] == k]))))] for k, _ in months]
        j = _paired(base, _cells(born[born["mon"] == last]))
        lo = hi = None
        if len(j) >= 20:
            rng = np.random.default_rng(1)
            idx = rng.integers(0, len(j), size=(BOOTSTRAP, len(j)))
            r, w = j["r"].to_numpy(), j["w"].to_numpy()
            boot = np.exp((r[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)) - 1
            lo, hi = (round(float(v) * 100, 1) for v in np.percentile(boot, [2.5, 97.5]))
        bands = []
        edges = list(CHANGE_BANDS) + [None]
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            g = j[(j["median_a"] >= lo_e) & ((j["median_a"] < hi_e) if hi_e else True)]
            bands.append([_band_label(lo_e, hi_e), _pct(_wchange(g)), int(len(g))])
        change = {"from": first, "to": last, "pct": _pct(_wchange(j)), "lo": lo, "hi": hi,
                  "cells": int(len(j)), "ads": int(j["w"].sum()), "by_month": by_month, "by_band": bands}

    cells = new.groupby(["slug", "year"])["p_first"].agg(["median", "size"]).reset_index()
    cells = cells[cells["size"] >= MIN_REL_CELL]
    pairs = cells.merge(cells.assign(year=cells["year"] + 1), on=["slug", "year"], suffixes=("", "_older"))
    age_step = None
    if not pairs.empty:
        r = np.log(pairs["median_older"] / pairs["median"])
        w = np.minimum(pairs["size"], pairs["size_older"])
        age_step = {"pct": _pct(float(np.exp(np.average(r, weights=w)) - 1)), "pairs": int(len(pairs))}

    ended = new[new["ls"] < b - 3]
    cuts = None
    if not ended.empty:
        cut = ended["p_last"] < ended["p_first"]
        rel = (ended["p_last"] / ended["p_first"] - 1)[cut]
        dur = ended["ls"] - ended["fs"] + 1
        buckets = []
        for lo_d, hi_d in CUT_BUCKETS:
            m = (dur >= lo_d) & ((dur <= hi_d) if hi_d else True)
            if m.sum():
                buckets.append([_band_label(lo_d, hi_d), _pct(float(cut[m].mean())), int(m.sum())])
        cuts = {"ads": int(len(ended)), "share": _pct(float(cut.mean())),
                "median_pct": _pct(float(-rel.median())) if len(rel) else None,
                "median_eur": int(round(float((ended["p_first"] - ended["p_last"])[cut].median()), -1)) if len(rel) else None,
                "by_days": buckets}

    def fuel_shares(sub: pd.DataFrame) -> list:
        named = sub[sub["fu"].map(lambda i: 0 < i < len(fuels))]
        if named.empty:
            return []
        s = named["fu"].map(lambda i: fuels[i]).value_counts(normalize=True)
        return [[k, round(float(v) * 100, 1)] for k, v in s.items()]

    young_from = year - YOUNG_AGE
    rel_cells = new.groupby(["slug", "year"])["p_first"].transform("median")
    rel_n = new.groupby(["slug", "year"])["p_first"].transform("size")
    rel = new.assign(rel=new["p_first"] / rel_cells)[(rel_n >= MIN_REL_CELL) & new["di"].notna()]
    rel = rel.assign(region=rel["di"].map(lambda i: regions[int(i)] if 0 <= int(i) < len(regions) else ""))
    rel = rel[rel["region"].map(lambda n: n in PT_DISTRICTS or n.startswith("Ilha d")).astype(bool)]
    reg = rel.groupby("region")["rel"].agg(["median", "size"])
    reg = reg[reg["size"] >= MIN_REGION].sort_values("median", ascending=False)
    region_rows = [[k, round((float(v["median"]) - 1) * 100, 1), int(v["size"])] for k, v in reg.iterrows()]

    edges = list(PRICE_BANDS) + [None]
    band_rows = []
    for lo_e, hi_e in zip(edges[:-1], edges[1:]):
        m = (new["p_first"] > lo_e) & ((new["p_first"] <= hi_e) if hi_e else True)
        band_rows.append([_band_label(lo_e, hi_e), round(float(m.mean()) * 100, 1)])

    top = new.groupby("slug").agg(n=("p_first", "size"), price=("p_first", "median"))
    top = top.sort_values(["n", "price"], ascending=[False, True]).head(TOP_MODELS)

    km = new["km"].dropna()
    return {
        "v": 1, "year": year, "d0": y0.strftime("%Y-%m-%d"), "d1": y1.strftime("%Y-%m-%d"),
        "ads": int(len(df)), "new_ads": int(len(new)), "stock": stock,
        "typical": {"age": int(round(float((year - new["year"]).median()))),
                    "km": int(round(float(km.median()))) * 1000 if len(km) else None,
                    "price": int(round(float(new["p_first"].median()), -1)),
                    "under5k": round(float((new["p_first"] <= 5000).mean()) * 100, 1)},
        "bands": band_rows, "change": change, "age_step": age_step, "cuts": cuts,
        "fuel": {"all": fuel_shares(new), "young": fuel_shares(new[new["year"] >= young_from]),
                 "young_from": young_from},
        "regions": region_rows,
        "top": [[slug, int(r["n"]), int(round(float(r["price"]), -1))] for slug, r in top.iterrows()],
    }
