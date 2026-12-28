"""Does importing this model from Germany beat buying it in Portugal?

Everyone in this market sells the same half-answer: an ISV calculator. An ISV
number on its own decides nothing — the question a buyer actually has is
whether the German price plus the tax plus getting the car here plus the
paperwork lands under what the same car asks in Portugal today. The Portuguese
half of that equation is this project's own corpus, the German half arrives via
``parser.autoscout``, and the tax is ``analytics.isv``. This module is where the
three meet.

The comparison is made **year by year**, never model against model: a German
sample skewed two years newer than the Portuguese one would show a saving that
is just the age difference. Each cell therefore needs both sides of the same
model year, and a cell missing either side is absent rather than estimated.

Inside the year the cars are paired by engine. Portugal advertises the GTI
where Germany advertises the 1.5, so two medians of one Golf year can sit
thousands of euros apart with nothing to gain from the import. A German car is
compared only with Portuguese ones of about its power and its kind of drive, and
the Portuguese median carries the German mix of versions (``_pair_up``).

The ISV is computed per German listing and then taken as a median, for the same
reason ``model_pages`` prices real configurations instead of one archetype: a
median car's CO2 and cilindrada, run through a progressive bracket table, is not
the median of the tax. Only listings carrying a plausible CO2 can be taxed at
all (AutoScout24 leaves that field to the seller), so the ISV sample is smaller
than the price sample and is published with its own count.

What this deliberately does NOT do is quote one number for "legalização". The
fees are a range with named parts (``COST_ITEMS``), the comparison is carried
through at both ends of that range, and the page shows the band. A single
"custos: 900 €" would be the most confident-looking number on the page and the
least defensible.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.analytics.isv import compute_isv, fuel_class
from src.analytics.model_pages import slugify

MIN_DE_YEAR_N = 10
MIN_PT_YEAR_N = 5
MIN_ISV_N = 6
MIN_CELLS = 2
MAX_CELLS = 14
MIN_YEAR = 1990
POWER_TOL = 0.15

COST_SOURCE_YEAR = 2026

COST_ITEMS = (
    {"k": "transporte", "lbl": "Transporte da Alemanha", "lo": 400.0, "hi": 800.0,
     "src": "orçamentos correntes de transportadoras 2026"},
    {"k": "coc", "lbl": "Certificado de Conformidade (COC)", "lo": 160.0, "hi": 370.0,
     "src": "varia com a marca"},
    {"k": "inspecao", "lbl": "Inspeção tipo B", "lo": 93.52, "hi": 93.52,
     "src": "tarifa IMT 2026"},
    {"k": "matricula", "lbl": "Matrícula (modelo 9, IMT)", "lo": 45.0, "hi": 45.0,
     "src": "taxa IMT"},
    {"k": "registo", "lbl": "Registo de propriedade (IRN, online)", "lo": 55.30, "hi": 55.30,
     "src": "Automóvel Online"},
)


def fees_band() -> tuple[float, float]:
    """(low, high) euros of everything except the ISV and the car itself."""
    return (round(sum(i["lo"] for i in COST_ITEMS), 2),
            round(sum(i["hi"] for i in COST_ITEMS), 2))


def _q(values: pd.Series) -> tuple[int, int, int] | None:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return None
    p25, p50, p75 = np.percentile(v, [25, 50, 75])
    return int(round(p25)), int(round(p50)), int(round(p75))


def _isv_values(rows: pd.DataFrame, as_of_year: int) -> list[float]:
    """One ISV per German listing that carries enough to be taxed."""
    out: list[float] = []
    for r in rows.itertuples():
        est = compute_isv(
            getattr(r, "co2_g_km", None),
            getattr(r, "engine_cc", None),
            getattr(r, "fuel_type", None),
            getattr(r, "year", None),
            as_of_year=as_of_year,
        )
        if est is not None:
            out.append(float(est["isv_eur"]))
    return out


def _drive(fuel_type) -> str | None:
    """combustion, hybrid, phev or bev; None when the advert names no fuel.

    German adverts call a plug-in a plain hybrid. A hybrid is therefore a kind
    of its own, and a Portuguese plug-in finds no pair, which is right for a car
    whose tax cannot be worked out here.
    """
    kind = fuel_class(fuel_type)
    if kind in ("petrol", "diesel"):
        return "hybrid" if "brido" in fuel_type.lower() else "combustion"
    return kind


def _comparable(listings: pd.DataFrame) -> pd.DataFrame:
    """The listings with a price, a year, a power and a fuel, as clean columns."""
    df = listings.copy()
    for col, name in (("_p", "price_eur"), ("_y", "year"),
                      ("_hp", "horsepower"), ("_km", "mileage_km")):
        df[col] = pd.to_numeric(df[name], errors="coerce") if name in df else np.nan
    df["_drive"] = df["fuel_type"].map(_drive) if "fuel_type" in df else None
    return df[(df["_p"] > 0) & (df["_y"] >= MIN_YEAR) & (df["_hp"] > 0) & df["_drive"].notna()]


def _pt_cells(pt: pd.DataFrame) -> dict[tuple[str, int], pd.DataFrame]:
    """{(slug, year): the comparable Portuguese listings on sale}.

    Keyed on the slug rather than on the raw pair because the two markets spell
    the same car differently — AutoScout24 has "Citroen Megane" where OLX has
    "Citroën Mégane" — and a join on raw strings silently matches nothing, which
    looks exactly like "Germany does not sell this model". Of two names that
    share a slug, "206" and "206+", the one with more listings stands for it.

    A car advertised on both Portuguese sites is one car. It counts by its first
    advert, or by the copy when only the copy is on sale or states the power.
    """
    if pt is None or pt.empty:
        return {}
    if "is_active" in pt.columns:
        pt = pt[pt["is_active"] == True]  # noqa: E712
    cars = _comparable(pt)
    if "duplicate_of" in cars.columns:
        cars = cars.sort_values("duplicate_of", na_position="first", kind="stable")
        cars = cars[~cars["duplicate_of"].fillna(cars["olx_id"]).duplicated()]
    out: dict[tuple[str, int], pd.DataFrame] = {}
    for (brand, model, y), rows in cars.groupby(["brand", "model", "_y"]):
        key = (slugify(f"{brand}-{model}"), int(y))
        if key not in out or len(rows) > len(out[key]):
            out[key] = rows
    return out


def _pair_up(de: pd.DataFrame, pt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(German cars that have a pair, their Portuguese pairs, the pairs' weights).

    A pair has the same kind of drive and a power within ``POWER_TOL``. Each
    German car has one vote and splits it evenly between its pairs. Leaving out
    the cars without a pair is not enough: eleven 150 hp Golfs there and one
    here would still be measured against whatever version fills the rest of the
    Portuguese year.
    """
    apart = np.abs(np.log(pt["_hp"].to_numpy(float)[:, None] / de["_hp"].to_numpy(float)))
    pairs = ((apart <= np.log1p(POWER_TOL) + 1e-9)
             & (pt["_drive"].to_numpy()[:, None] == de["_drive"].to_numpy()))
    found = pairs.sum(axis=0)
    votes = (pairs[:, found > 0] / found[found > 0]).sum(axis=1)
    return de[found > 0], pt[votes > 0], votes[votes > 0]


def _equal_votes(votes: np.ndarray) -> float:
    """How many cars of equal weight the weighted sample is worth."""
    return round(float(votes.sum() ** 2 / (votes ** 2).sum()), 6) if len(votes) else 0.0


def _weighted_median(values: pd.Series, votes: np.ndarray) -> int:
    """The median with a vote per car; with equal votes it is the plain median."""
    order = np.argsort(values.to_numpy(float), kind="stable")
    v, w = values.to_numpy(float)[order], votes[order]
    return int(round(float(np.interp(w.sum() / 2, np.cumsum(w) - w / 2, v))))


def build_import_pages(pt_listings: pd.DataFrame, de_listings: pd.DataFrame,
                       now_year: int | None = None) -> dict:
    """``{"v":1, "costs": {...}, "models": {slug: rec}}`` for the /importar pages.

    A model reaches ``models`` only with ``MIN_CELLS`` model-years that have a
    German sample, a Portuguese sample and a taxable subsample on the German
    side, all counted over paired cars. Everything else — a model Germany sells
    and we do not, a year we have and Germany does not — is simply absent.

    Only German cars still on sale count. ``seen`` is the first and the last day
    their prices were read, because the two sides are not read on the same day:
    Portugal several times a day, a German model-year once in a few weeks.
    """
    now_year = now_year or time.gmtime().tm_year
    lo_fees, hi_fees = fees_band()
    doc: dict = {"v": 1, "models": {}, "power_tol": POWER_TOL,
                 "costs": {"items": [dict(i) for i in COST_ITEMS],
                           "lo": lo_fees, "hi": hi_fees, "year": COST_SOURCE_YEAR}}
    if de_listings is None or de_listings.empty:
        return doc
    pt_cells = _pt_cells(pt_listings)
    if not pt_cells:
        return doc

    de = de_listings
    if "is_active" in de.columns:
        de = de[de["is_active"] != False]  # noqa: E712
    de = _comparable(de)
    if de.empty:
        return doc

    de = de.assign(_slug=[slugify(f"{b}-{m}") for b, m in zip(de["brand"], de["model"])])
    for slug, grp in de.groupby("_slug"):
        if not slug:
            continue
        brand = str(grp["brand"].iloc[0])
        model = str(grp["model"].iloc[0])
        cells = []
        paired: dict[int, pd.DataFrame] = {}
        for y, rows in grp.groupby("_y"):
            year = int(y)
            if (slug, year) not in pt_cells:
                continue
            rows, pt_rows, votes = _pair_up(rows, pt_cells[slug, year])
            if len(rows) < MIN_DE_YEAR_N or _equal_votes(votes) < MIN_PT_YEAR_N:
                continue
            q = _q(rows["_p"])
            if not q:
                continue
            isvs = _isv_values(rows, now_year)
            if len(isvs) < MIN_ISV_N:
                continue
            isv_med = int(round(float(np.median(isvs))))
            landed_lo = q[1] + isv_med + lo_fees
            landed_hi = q[1] + isv_med + hi_fees
            pt_price = _weighted_median(pt_rows["_p"], votes)
            cell = {
                "y": year, "nde": int(len(rows)), "npt": int(len(pt_rows)),
                "hp": int(round(float(rows["_hp"].median()))),
                "dl": q[0], "dm": q[1], "dh": q[2],
                "isv": isv_med, "isvn": len(isvs),
                "ll": int(round(landed_lo)), "lh": int(round(landed_hi)),
                "ptm": pt_price,
                "gl": int(round(pt_price - landed_hi)),
                "gh": int(round(pt_price - landed_lo)),
            }
            if rows["_km"].notna().any():
                cell["dkm"] = int(round(float(rows["_km"].median())))
            known = pt_rows["_km"].notna().to_numpy()
            if known.any():
                cell["ptkm"] = _weighted_median(pt_rows["_km"][known], votes[known])
            cells.append(cell)
            paired[year] = rows
        if len(cells) < MIN_CELLS:
            continue
        cells.sort(key=lambda c: -c["y"])
        cells = cells[:MAX_CELLS]
        wins = [c for c in cells if c["gl"] > 0]
        rec = {
            "b": str(brand), "m": str(model),
            "nde": int(sum(c["nde"] for c in cells)),
            "npt": int(sum(c["npt"] for c in cells)),
            "yr": cells,
            "wins": len(wins),
            "med_gap": int(round(float(np.median([c["gl"] for c in cells])))),
            "isv_med": int(round(float(np.median([c["isv"] for c in cells])))),
        }
        if "read_at" in grp.columns:
            shown = pd.concat([paired[c["y"]]["read_at"] for c in cells])
            seen = pd.to_datetime(shown, errors="coerce").dropna()
            if len(seen):
                rec["seen"] = [f"{day:%Y-%m-%d}" for day in (seen.min(), seen.max())]
        km_pairs = [(c["dkm"], c["ptkm"]) for c in cells
                    if c.get("dkm") and c.get("ptkm")]
        if km_pairs:
            rec["km_gap"] = round(float(np.median([d / p for d, p in km_pairs if p])) - 1, 3)
        doc["models"][slug] = rec
    return doc
