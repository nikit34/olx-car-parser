#!/usr/bin/env python3
"""Read the German, French and Italian used-car markets from AutoScout24.

Each country becomes its own corpus in ``listings`` under the source
``src.countries`` assigns it (``as24_de``, ``as24_fr``, ``as24_it``), from which
it gets its own price model and its own pages. Every market shares one table
now, kept apart by ``country_code``; nothing here touches the Portuguese
corpus, and nothing here touches the weekly German benchmark crawl
(``scripts/crawl_autoscout.py``, source ``autoscout24``), which keeps stamping
its rows with Portuguese model names for the import pages.

The work is three passes per country, in this order, all inside one request
budget:

1. Discovery. A make page (``/lst/{make}``) carries AutoScout24's own model
   list for that make, so the crawl learns its vocabulary from the site instead
   of a hand-kept table. Refreshed once a month.
2. Inventory. One newest-first page per (make, model) says how many cars the
   model has for sale. The German site answers for a model it does not carry
   with the whole series, "E 550" with every E-Klasse, so the count is cut to
   the share of the page's cars that are the model asked for, and every car is
   filed under the model on its own card. Models under ``min_model_results``
   are not worth a year by year walk and are left out of the harvest; the
   page's twenty cars are still real data and are stored.
3. Harvest. The (make, model, year) cells of kept models, at most
   ``daily_cells`` a night, in order of cars times days: how many cars the site
   has in the cell, times how long since it was last read. A cell comes round
   as often as it is big, so the corpus takes the shape of the market instead
   of the shape of the queue. A cell read inside ``cell_max_age_days`` waits.
   A cell whose result count fits in the pages read was enumerated in full, and
   the rows it no longer lists are retired then and there; everything else is
   retired by age at the end of the pass.
4. Deepening. A search card carries no body type, no colour, no drive train,
   no seller text and — outside Germany — no CO2, and those are the difference
   between a row that can be priced beside a Portuguese one and a row that
   cannot. Each market is deepened by whichever road its ``robots.txt`` leaves
   open, and the crawler asks the file rather than remembering the answer.

   France and Italy leave the advert open, so every card that needs it is
   opened. Germany does not — ``autoscout24.de`` disallows ``/angebote/`` — so
   its cars get their body type from the site's own body filter instead: the
   same cell asked again through ``bt_kombi`` and friends, where everything
   that comes back has that body. It is the one advert field reachable without
   the advert, and the rest is simply not had there.

   Two things keep this from eating the pass. A car is deepened once: the body
   already in the database says the advert has been read, and a cell that comes
   round again costs nothing for the cars it already knows. And the deepening
   may spend at most ``enrich_share`` of the country's budget, and adverts at
   most half of the inventory pass, so the harvest keeps the rest and a model
   or a cell still comes round inside ``expire_after_days`` — without that cap
   a cell of twenty cars costs twenty-one requests instead of one, and the
   corpus starts retiring rows faster than the crawl re-reads them.
   ``--no-adverts`` skips the deepening entirely.

Discovery, inventory and the cells the harvest read live in a JSON state file,
so a run that is killed or runs out of budget loses at most one make of work.
The database cannot say when a cell was read: the monthly probe and the feed
refresh store a few cars of a cell without reading it, and a queue ordered by
``last_seen_at`` took those cells for fresh. That kept 27 600 German Golfs at
one to four stored cars a year while the crawl confirmed empty cells.

Countries run in parallel threads because each is a different host and the
per-host pacing is what has to stay polite; the wall clock does not. Every
request still goes through ``AutoScoutClient``, so the robots rules, the delay,
the budget and the 403/429 stop are in one place. A blocked country stops that
country only; the run exits 2 if any country was blocked.

Use:
    python scripts/crawl_eu_market.py --dry-run
    python scripts/crawl_eu_market.py --country DE --budget 300
    python scripts/crawl_eu_market.py --pages 1 --years 10
    python scripts/crawl_eu_market.py --country IT --no-adverts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.analytics.model_pages import slugify  # noqa: E402
from src.countries import EU_COUNTRIES, Country, country  # noqa: E402
from src.parser import autoscout  # noqa: E402
from src.parser.autoscout import (  # noqa: E402
    AutoScoutBlocked,
    AutoScoutUnreachable,
    adverts_allowed,
)
from src.parser.market_card import merge_patch  # noqa: E402
from src.parser.brand_normalize import normalize_brand  # noqa: E402
from src.storage.repository import (  # noqa: E402
    _utcnow,
    deactivate_import_missing,
    expire_import_listings,
    listings_with_body,
    retire_import_listings,
    upsert_import_listings,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "eu_markets.yaml"
DEFAULT_STATE = REPO_ROOT / "data" / "eu_crawl_state.json"
DEFAULT_FEED_DIR = REPO_ROOT / "data" / "intl"
PAGE_SIZE = 20
STATE_FLUSH_EVERY = 20
DRY_RUN_CELLS = 30

_OTHER_MODEL_LABELS = {"sonstige", "andere", "autres", "autre", "altro", "altri", "other", "others"}


@dataclass
class MarketConfig:
    """One country's block of ``config/eu_markets.yaml`` merged over ``defaults``."""

    makes: list[str]
    years_back: int = 15
    pages_per_cell: int = 2
    daily_cells: int = 30
    min_model_results: int = 40
    daily_budget: int = 450
    enrich_share: float = 0.5
    delay_min: float = 3.0
    delay_max: float = 6.0
    cell_max_age_days: int = 7
    discovery_max_age_days: int = 30
    expire_after_days: int = 21
    inventory_share: float = 0.4


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, MarketConfig]:
    """{country code: MarketConfig}. Unknown keys fail loudly rather than silently."""
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    defaults = dict(doc.get("defaults") or {})
    out: dict[str, MarketConfig] = {}
    for code, block in (doc.get("countries") or {}).items():
        block = dict(block or {})
        makes = [str(m).strip() for m in (block.pop("makes", None) or []) if str(m).strip()]
        out[str(code).upper()] = MarketConfig(makes=makes, **{**defaults, **block})
    return out


@dataclass(frozen=True)
class Cell:
    """One (make, model, year) search, with the names the database stores it under."""

    make_slug: str
    model_slug: str
    brand: str
    model: str
    year: int

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.brand, self.model, self.year)

    @property
    def slug_key(self) -> str:
        """How the state file names this cell, which is by what the site calls it.

        The database keys a cell by the names the rows are stored under, but a
        cell with no rows has no names to be keyed by, and the state file has
        to remember that it was read all the same.
        """
        return f"{self.make_slug}/{self.model_slug}/{self.year}"


class CrawlState:
    """The JSON file of what discovery and inventory learned, per country.

    Shape: ``{code: {"discovered": {make_slug: {"at", "label", "models": [
    {"label", "slug", "model_id"}]}}, "inventory": {"make/model": {"results",
    "listed", "at"}}, "cells": {"make/model/year": {"at", "results"}}}}``.
    ``listed`` is the count the site printed and ``results`` the part of it that
    is this model. One lock covers reads, writes and the save, since each
    country runs in its own thread and the file is shared.
    """

    def __init__(self, path: str | Path, data: dict | None = None):
        self.path = Path(path)
        self.data: dict = data if data is not None else {}
        self.lock = threading.RLock()

    @classmethod
    def load(cls, path: str | Path) -> "CrawlState":
        path = Path(path)
        data: dict = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                data = loaded if isinstance(loaded, dict) else {}
            except json.JSONDecodeError:
                data = {}
        return cls(path, data)

    def country(self, code: str) -> dict:
        with self.lock:
            entry = self.data.setdefault(code.upper(), {})
            entry.setdefault("discovered", {})
            entry.setdefault("inventory", {})
            cells = entry.setdefault("cells", {})
            for key, at in (entry.pop("empty_cells", None) or {}).items():
                cells.setdefault(key, {"at": at, "results": 0})
            return entry

    def save(self) -> None:
        with self.lock:
            payload = json.dumps(self.data, ensure_ascii=False, indent=1, sort_keys=True)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self.path)


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


def _parse_iso(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed.replace(tzinfo=None) if parsed.tzinfo is not None else parsed


def _fresh(at_iso, now: datetime, max_age_days: int) -> bool:
    at = _parse_iso(at_iso)
    return at is not None and at >= now - timedelta(days=max_age_days)


def _budget_left(client) -> bool:
    return client.spent < client.config.budget


def _ceiling(client, ceiling: int | None) -> int:
    """How many requests this pass may spend on deepening rather than coverage."""
    return client.config.budget if ceiling is None else max(0, int(ceiling))


def make_label(make_slug: str, listings) -> str:
    """The brand the rows are stored under: the site's own spelling, canonicalised."""
    for item in listings:
        brand = getattr(item, "brand", None)
        if brand:
            return normalize_brand(brand)
    return normalize_brand(make_slug.replace("-", " ").title())


def model_entries(make_models) -> list[dict]:
    """State entries for a make page's model list; the "other" bucket is dropped."""
    out = []
    for item in make_models or []:
        label = str(item.get("label") or "").strip()
        if not label or label.lower() in _OTHER_MODEL_LABELS:
            continue
        slug = slugify(label)
        if not slug:
            continue
        out.append({"label": label, "slug": slug, "model_id": item.get("value")})
    return out


def used_only(listings):
    """Drop the cars offered as new.

    The used-only filter cannot be left to the URL: ``autoscout24.de`` accepts
    ``ustate=U`` and then echoes back no ``ustate`` at all, so a query that
    looks filtered may not be. A new car's asking price is not a used-market
    price, and the recent model years are exactly where one would leak in, so
    the offer type printed on the card is what decides.
    """
    return [item for item in listings
            if str(getattr(item, "offer_type", "") or "").strip().upper() != "N"]


def stamp(listings, source: str, brand: str, labels: dict[int, str]) -> list:
    """File each car under the model its own card names; one filed under "other" is dropped.

    The model a search asked for is no evidence: on the German site "E 550"
    brings every E-Klasse and "Atego" the cars that have no model at all.
    """
    out = []
    for item in listings:
        item.source, item.brand = source, brand
        item.model = labels.get(item.model_id, item.model)
        if item.model.lower() not in _OTHER_MODEL_LABELS:
            out.append(item)
    return out


def own_count(results, cards, model: str) -> int:
    """How many of the cars a search found are *model*, judged by the stamped page."""
    if not cards:
        return int(results)
    return round(int(results) * sum(card.model == model for card in cards) / len(cards))


@dataclass
class CountryResult:
    code: str
    source: str
    feed_found: int = 0
    feed_missed: int = 0
    feed_retired: int = 0
    makes_read: int = 0
    makes_empty: int = 0
    models_probed: int = 0
    models_kept: int = 0
    cells_pending: int = 0
    cells_read: int = 0
    cells_empty: int = 0
    cells_failed: int = 0
    covered_pct: int = 0
    inventory_requests: int = 0
    inserted: int = 0
    updated: int = 0
    adverts_read: int = 0
    adverts_missed: int = 0
    bodies_labelled: int = 0
    enrich_requests: int = 0
    deactivated: int = 0
    expired: int = 0
    requests: int = 0
    retried: int = 0
    seconds: float = 0.0
    blocked: bool = False
    unreachable: bool = False
    expiry_held: str | None = None
    window_days: int = 0
    error: str | None = None

    @property
    def cut_short(self) -> bool:
        """Whether something other than the budget ended the pass.

        What the exit code is read off. Age-based expiry asks a narrower
        question and does not use this: a country the site turned away was
        still looked at, while one whose link went down was not, and only the
        second would have rows retired for nothing.
        """
        return self.blocked or self.unreachable or self.error is not None


def discover(client, cfg: MarketConfig, state: CrawlState, code: str, *,
             now: datetime, log=print) -> tuple[int, int]:
    """Refresh the model list of every make whose discovery is older than a month.

    Returns (makes read, makes that came back without models). A page that did
    not parse at all is not recorded, so a transient error is retried next run;
    a page that parsed with no taxonomy is recorded empty and left alone for
    ``discovery_max_age_days``.
    """
    cstate = state.country(code)
    read = empty = 0
    for make in cfg.makes:
        with state.lock:
            entry = cstate["discovered"].get(make)
        if entry and _fresh(entry.get("at"), now, cfg.discovery_max_age_days):
            continue
        if not _budget_left(client):
            break
        listings, meta = client.make_page(make)
        read += 1
        if not meta:
            log(f"[{code}] make page for {make} did not parse, will retry next run")
            continue
        models = model_entries(meta.get("make_models"))
        if not models:
            empty += 1
            log(f"[{code}] make page for {make} lists no models, skipped")
        with state.lock:
            cstate["discovered"][make] = {
                "at": _iso(now), "label": make_label(make, listings), "models": models,
            }
        state.save()
    return read, empty


def advert_path(url: str) -> str:
    """A card's advert as a path the client can ask for.

    The card stores an absolute URL and ``AutoScoutClient.fetch`` prepends the
    national host, so the origin has to come off or the request is built twice.
    """
    text = str(url or "")
    if not text.startswith("http"):
        return text if text.startswith("/") else "/" + text
    rest = text.split("//", 1)[-1]
    slash = rest.find("/")
    return rest[slash:] if slash >= 0 else "/"


def deepen(client, rows: list[dict], result: CountryResult, *, session, cty: Country,
           make_slug: str, model_slug: str, year: int | None, bodies, ceiling: int) -> None:
    """Fill what the card could not, by whichever road this market leaves open.

    A car is deepened once. The body type already stored says its advert has
    been read — or, where adverts are closed, that it has already been through
    the body filter — and nothing here is spent on it again. On a mature corpus
    that is half the rows of a pass, which is the difference between a crawl
    that keeps up with its own expiry and one that falls behind it.

    Once, too, within the page: AutoScout24 repeats a promoted listing further
    down its own result page, and both copies are the same car. One of them is
    deepened and the other is given what it learned, rather than the same
    advert being bought twice.
    """
    if not rows:
        return
    known = listings_with_body(session, cty.source,
                               [row.get("external_id") for row in rows])
    copies: dict[str, list[dict]] = {}
    for row in rows:
        copies.setdefault(str(row.get("external_id")), []).append(row)
    pending = [group[0] for ext, group in copies.items()
               if ext not in known and not group[0].get("body_type")]
    if pending:
        if adverts_allowed(cty.as24_tld):
            read_adverts(client, pending, result, ceiling=ceiling)
        else:
            label_bodies(client, pending, result, tld=cty.as24_tld, make_slug=make_slug,
                         model_slug=model_slug, year=year, bodies=bodies, ceiling=ceiling)
    for group in copies.values():
        for other in group[1:]:
            for key, value in group[0].items():
                if value is not None and other.get(key) is None:
                    other[key] = value


def read_adverts(client, rows: list[dict], result: CountryResult, *, ceiling: int) -> None:
    """Open each card's advert and fold what it says into the row.

    What it buys is the fields no search card carries: the body type, which is
    why ``segment`` was null for every foreign row; CO2, which the ISV formula
    needs and which the French and Italian cards omit; and the colour, the
    doors, the drive train and the seller's own text, which is what a
    Portuguese row has always had.

    A missing advert is never a missing car: the row is stored either way, and
    ``adverts_missed`` counts the difference — budget gone, ceiling reached, or
    a page that would not parse — so a pass that quietly stopped enriching shows
    up in the summary rather than only in the data.
    """
    for row in rows:
        if result.enrich_requests >= ceiling or not _budget_left(client):
            result.adverts_missed += 1
            continue
        before = client.spent
        patch = client.advert(advert_path(row.get("url")))
        result.enrich_requests += client.spent - before
        if patch:
            merge_patch(row, patch, autoscout.CORRECTS)
            result.adverts_read += 1
        else:
            result.adverts_missed += 1


def body_order(bodies, filters: dict) -> list[str]:
    """Which body filters to ask through, in which order.

    The page's own facet list is the short answer: it is the bodies that model
    actually has, so anything outside it is a request that can only come back
    empty. A page that shipped no list — which is what a model with a single
    body does — leaves the whole vocabulary, walked until every car is
    accounted for.
    """
    listed = [slug for slug in (bodies or []) if slug in filters]
    return listed or list(filters)


def label_bodies(client, rows: list[dict], result: CountryResult, *, tld: str,
                 make_slug: str, model_slug: str, year: int | None, bodies,
                 ceiling: int) -> None:
    """Give a market with no advert the one advert field it can still have.

    ``autoscout24.de`` disallows ``/angebote/``, so the body type — the field
    ``segment`` is built from, and the reason every German row had none — has
    to come from a page we are allowed to ask for. A search filtered to one
    body returns only cars of that body, so the filter labels every car it
    returns, and the walk stops as soon as the cell's cars are all accounted
    for. Nothing is inferred: a car no filter returned keeps no body at all.
    """
    filters = autoscout.market(tld).body_filters
    if not filters:
        return
    waiting = {str(row.get("external_id")): row for row in rows}
    for slug in body_order(bodies, filters):
        if not waiting or result.enrich_requests >= ceiling or not _budget_left(client):
            break
        before = client.spent
        listings, meta = client.search(make_slug, model_slug, year=year, body=slug,
                                       ustate="U", sort="age", desc=True)
        result.enrich_requests += client.spent - before
        if not meta:
            continue
        body = filters.get(slug)
        for item in used_only(listings):
            row = waiting.pop(str(item.external_id), None)
            if row is not None and body:
                row["body_type"] = body
                result.bodies_labelled += 1


def probe_inventory(client, cfg: MarketConfig, state: CrawlState, cty: Country, session, *,
                    now: datetime, result: CountryResult, adverts: bool = True,
                    ceiling: int | None = None, budget_ceiling: int | None = None,
                    log=print) -> None:
    """One newest-first page per (make, model) not probed inside a month.

    The page is asked for its result count, but its twenty cars are real and
    are stored, so their adverts are opened here too. Without that, a model
    under ``min_model_results`` — one this pass will never walk year by year —
    would keep its rows card-shallow for as long as it stays small, which is
    exactly the corner where nobody would think to look for the gap.

    ``budget_ceiling`` is what stops this pass from being the whole run. Two
    thousand models fall due a month apart but not evenly: they were learned in
    waves, so they come back in waves, and a day when six hundred of them are
    stale at once used to spend every request here and leave the harvest none.
    Capped, a wave takes a few days to work through and the harvest keeps its
    share of every one of them, which is the difference between a corpus that
    deepens and one that only ever holds the twenty cars a probe brings back.

    Adverts get at most half of it. At twenty a page one model cost twenty-one
    requests, a night walked eighteen models of two thousand, and the small
    ones, which nothing else reads, expired before their turn.
    """
    cstate = state.country(cty.code)
    ceiling = _ceiling(client, ceiling)
    budget_ceiling = _ceiling(client, budget_ceiling)
    if adverts_allowed(cty.as24_tld):
        ceiling = min(ceiling, budget_ceiling // 2)
    opening = client.spent
    try:
        _probe_models(client, cfg, state, cty, session, cstate=cstate, now=now,
                      result=result, adverts=adverts, ceiling=ceiling,
                      budget_ceiling=budget_ceiling, opening=opening)
    finally:
        result.inventory_requests = client.spent - opening


def _probe_models(client, cfg: MarketConfig, state: CrawlState, cty: Country, session, *,
                  cstate: dict, now: datetime, result: CountryResult, adverts: bool,
                  ceiling: int, budget_ceiling: int, opening: int) -> None:
    """The walk itself, so its early returns cannot skip the request count."""
    with state.lock:
        known = known_models(cfg, cstate)
        due = models_to_probe(cfg, cstate, now=now)
    labels = model_labels(state, cty.code)
    for index, key in enumerate(due, start=1):
        if not _budget_left(client) or client.spent - opening >= budget_ceiling:
            break
        make, brand, model = known[key]
        listings, meta = client.search(make, model["slug"], page=1, ustate="U",
                                       sort="age", desc=True)
        result.models_probed += 1
        if not meta or meta.get("results") is None:
            continue
        cards = used_only(listings)
        listings = stamp(cards, cty.source, brand, labels)
        listed = int(meta["results"])
        own = own_count(listed, cards, model["label"])
        with state.lock:
            checked = "listed" in (cstate["inventory"].get(key) or {})
            cstate["inventory"][key] = {"results": own, "listed": listed, "at": _iso(now)}
        if listings:
            rows = [asdict(item) for item in listings]
            if adverts:
                deepen(client, rows, result, session=session, cty=cty,
                       make_slug=make, model_slug=model["slug"], year=None,
                       bodies=meta.get("body_types"), ceiling=ceiling)
            ins, upd = upsert_import_listings(session, rows)
            result.inserted += ins
            result.updated += upd
        if not checked and 2 * own < listed:
            result.deactivated += retire_misfiled(
                session, cty.source, brand, model["label"],
                {str(item.external_id) for item in listings})
        if index % STATE_FLUSH_EVERY == 0:
            state.save()
    state.save()


def retire_misfiled(session, source: str, brand: str, model: str, seen_ids: set[str]) -> int:
    """Retire the cars stored as *model* before the crawl read the names off the cards.

    Called once per model, when its first checked page turns out to be mostly
    other cars. One that is still for sale comes back under its own name the
    next time it is seen.
    """
    cells = [cell for cell in cell_rows(session, source) if cell[:2] == (brand, model)]
    return deactivate_import_missing(session, source, cells, seen_ids)


def known_models(cfg: MarketConfig, cstate: dict) -> dict[str, tuple[str, str, dict]]:
    """{make/slug: (make slug, brand, model entry)}, one entry for models that share a slug."""
    out: dict[str, tuple[str, str, dict]] = {}
    for make in cfg.makes:
        entry = cstate["discovered"].get(make) or {}
        brand = normalize_brand(entry.get("label") or make)
        for model in entry.get("models") or []:
            out.setdefault(f"{make}/{model['slug']}", (make, brand, dict(model)))
    return out


def models_to_probe(cfg: MarketConfig, cstate: dict, *, now: datetime) -> list[str]:
    """The models whose count is due: new ones, then unchecked counts, then the oldest.

    A count with no ``listed`` beside it was never compared with the cards it
    came with. Those are due at once, the biggest first, because a series
    counted as a model would otherwise lead the harvest.
    """
    def turn(key: str) -> tuple:
        inv = cstate["inventory"].get(key)
        if not inv:
            return 0, 0
        if "listed" not in inv:
            return 1, -int(inv.get("results") or 0)
        return 2, str(inv.get("at"))

    due = [key for key in known_models(cfg, cstate)
           if turn(key)[0] < 2 or not _fresh(cstate["inventory"][key].get("at"), now,
                                             cfg.discovery_max_age_days)]
    return sorted(due, key=turn)


def model_labels(state: CrawlState, code: str) -> dict[int, str]:
    """{the site's model id: the name discovery learned for it}."""
    with state.lock:
        return {model["model_id"]: model["label"]
                for entry in state.country(code)["discovered"].values()
                for model in entry.get("models") or [] if model.get("model_id")}


def kept_models(cfg: MarketConfig, state: CrawlState, code: str) -> list[tuple[str, str, dict]]:
    """[(make_slug, brand, model entry)] with enough cars for sale to walk year by year."""
    with state.lock:
        cstate = state.country(code)
        return [entry for key, entry in known_models(cfg, cstate).items()
                if int((cstate["inventory"].get(key) or {}).get("results") or 0)
                >= cfg.min_model_results]


def build_cells(models: list[tuple[str, str, dict]], *, now_year: int,
                years_back: int) -> list[Cell]:
    """Every (make, model, year) of the kept models, newest year first."""
    return [
        Cell(make, model["slug"], brand, model["label"], year)
        for make, brand, model in models
        for year in range(now_year, now_year - years_back - 1, -1)
    ]


def cell_rows(session, source: str) -> dict[tuple, int]:
    """{(brand, model, year): active rows} for one source."""
    from sqlalchemy import func
    from src.models.listing import Listing

    rows = (session.query(Listing.brand, Listing.model, Listing.year, func.count())
            .filter(Listing.source == source, Listing.is_active.is_(True))
            .group_by(Listing.brand, Listing.model, Listing.year)
            .all())
    return {(b, m, y): int(n) for b, m, y, n in rows}


def reads_on_record(state: CrawlState, code: str, cells: list[Cell], *, now: datetime,
                    keep_days: int) -> dict[str, tuple[datetime, int]]:
    """{slug key: (when the harvest read it, how many cars the site had)}.

    A cell that is no longer built is forgotten once its read is older than
    ``keep_days``, so a hand run over fewer years costs the rest nothing.
    """
    live = {cell.slug_key for cell in cells}
    horizon = now - timedelta(days=keep_days)
    out: dict[str, tuple[datetime, int]] = {}
    with state.lock:
        recorded = state.country(code)["cells"]
        for key, entry in list(recorded.items()):
            at = _parse_iso(entry.get("at"))
            if at is not None and (key in live or at >= horizon):
                out[key] = (at, int(entry.get("results") or 0))
            else:
                del recorded[key]
    return out


def expected_cars(cells: list[Cell], inventory: dict, rows: dict[tuple, int],
                  read: dict[str, tuple[datetime, int]], *, now: datetime,
                  trust_days: int) -> dict[str, float]:
    """How many cars the site has in each cell.

    The site says so itself whenever the cell is read, and that count stands
    for ``trust_days``. The other cells of the model share what it leaves over,
    split the way the model's stored cars are split between the years.
    """
    models: dict[tuple[str, str], list[Cell]] = {}
    for cell in cells:
        models.setdefault((cell.make_slug, cell.model_slug), []).append(cell)
    stored: dict[tuple[str, str], int] = {}
    for (brand, model, _), n in rows.items():
        stored[(brand, model)] = stored.get((brand, model), 0) + n
    horizon = now - timedelta(days=trust_days)
    out: dict[str, float] = {}
    for (make, model), group in models.items():
        known = {c.slug_key: read[c.slug_key][1] for c in group
                 if c.slug_key in read and read[c.slug_key][0] >= horizon}
        weights = {c.slug_key: rows.get(c.key, 0) + 0.5 for c in group
                   if c.slug_key not in known}
        total = int((inventory.get(f"{make}/{model}") or {}).get("results") or 0)
        left = max(total - sum(known.values()), 0)
        other_years = (stored.get((group[0].brand, group[0].model), 0)
                       - sum(rows.get(c.key, 0) for c in group))
        spread = sum(weights.values()) + other_years
        out.update(known)
        out.update({key: left * weight / spread for key, weight in weights.items()})
    return out


def order_cells(cells: list[Cell], expected: dict[str, float],
                read: dict[str, tuple[datetime, int]], *, now: datetime,
                cell_max_age_days: int, unread_days: int) -> list[Cell]:
    """Most cars times days since the last read first; freshly read cells drop out.

    A cell nobody has read yet has waited ``unread_days`` longer than the
    oldest read on record.
    """
    cutoff = now - timedelta(days=cell_max_age_days)
    unread_since = (min((at for at, _ in read.values()), default=now)
                    - timedelta(days=unread_days))

    def last_read(cell: Cell) -> datetime:
        return read[cell.slug_key][0] if cell.slug_key in read else unread_since

    pending = [c for c in cells if c.slug_key not in read or last_read(c) < cutoff]
    return sorted(pending, key=lambda c: -expected.get(c.slug_key, 0.0)
                  * ((now - last_read(c)) / timedelta(days=1)))


def harvest_queue(session, cfg: MarketConfig, state: CrawlState, cty: Country, kept, *,
                  now: datetime, years_back: int
                  ) -> tuple[list[Cell], dict[str, float], dict[str, tuple[datetime, int]]]:
    """The cells due, in order, with the cars expected in each and the reads on record."""
    built = build_cells(kept, now_year=now.year, years_back=years_back)
    read = reads_on_record(state, cty.code, built, now=now, keep_days=cfg.expire_after_days)
    with state.lock:
        inventory = dict(state.country(cty.code)["inventory"])
    expected = expected_cars(built, inventory, cell_rows(session, cty.source), read,
                             now=now, trust_days=cfg.expire_after_days)
    cells = order_cells(built, expected, read, now=now,
                        cell_max_age_days=cfg.cell_max_age_days,
                        unread_days=cfg.expire_after_days)
    return cells, expected, read


def covered_pct(state: CrawlState, code: str, kept, *, now: datetime,
                window_days: int) -> int:
    """How many of the kept models' cars, in percent, sit in cells read inside the window.

    The number that says whether the harvest is getting anywhere: the queue
    itself never empties, because small cells are meant to wait.
    """
    horizon = now - timedelta(days=window_days)
    names = {f"{make}/{model['slug']}" for make, _, model in kept}
    with state.lock:
        cstate = state.country(code)
        on_site = sum(int((cstate["inventory"].get(name) or {}).get("results") or 0)
                      for name in names)
        read = sum(int(entry.get("results") or 0) for key, entry in cstate["cells"].items()
                   if key.rpartition("/")[0] in names
                   and (_parse_iso(entry.get("at")) or datetime.min) >= horizon)
    return min(100, round(100 * read / on_site)) if on_site else 0


def harvest(client, cfg: MarketConfig, cells: list[Cell], state: CrawlState, cty: Country,
            session, *, pages_per_cell: int, result: CountryResult, adverts: bool = True,
            ceiling: int | None = None, now: datetime | None = None, log=print) -> None:
    """Read the first ``daily_cells`` cells, store them, retire what a full read no longer lists."""
    ceiling = _ceiling(client, ceiling)
    now = now or _utcnow()
    labels = model_labels(state, cty.code)
    for index, cell in enumerate(cells, start=1):
        if not _budget_left(client) or result.cells_read >= cfg.daily_cells:
            break
        cards = []
        pages_fetched = 0
        results = None
        total_pages = 1
        bodies = None
        for page in range(1, max(1, pages_per_cell) + 1):
            if page > 1 and (page > total_pages or not _budget_left(client)):
                break
            listings, meta = client.search(cell.make_slug, cell.model_slug, year=cell.year,
                                           page=page, ustate="U", sort="age", desc=True)
            if not meta:
                break
            pages_fetched += 1
            if page == 1:
                results = meta.get("results")
                total_pages = int(meta.get("pages") or 1)
                bodies = meta.get("body_types")
            cards.extend(used_only(listings))
        if pages_fetched == 0:
            result.cells_failed += 1
            continue
        result.cells_read += 1
        batch = stamp(cards, cty.source, cell.brand, labels)
        with state.lock:
            state.country(cty.code)["cells"][cell.slug_key] = {
                "at": _iso(now),
                "results": own_count(len(cards) if results is None else results, cards,
                                     cell.model)}
        if not batch:
            result.cells_empty += 1
        seen_ids = {str(item.external_id) for item in batch}
        if batch:
            rows = [asdict(item) for item in batch]
            if adverts:
                deepen(client, rows, result, session=session, cty=cty,
                       make_slug=cell.make_slug, model_slug=cell.model_slug,
                       year=cell.year, bodies=bodies, ceiling=ceiling)
            ins, upd = upsert_import_listings(session, rows)
            result.inserted += ins
            result.updated += upd
        if results is not None and int(results) <= PAGE_SIZE * pages_fetched:
            result.deactivated += deactivate_import_missing(
                session, cty.source, [cell.key], seen_ids)
        if index % STATE_FLUSH_EVERY == 0:
            state.save()


def feed_deals(code: str, feed_dir: str | Path = DEFAULT_FEED_DIR) -> list[dict]:
    """The AutoScout24 deals of the country feed the last build published, or none.

    The feed also carries cars of the country's other platforms. Searching for
    one of those here can only end in "not found", so ``crawl_classifieds``
    opens them on the site they came from.
    """
    path = Path(feed_dir) / f"hot_deals_{code.lower()}_all.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    deals = doc.get("deals") if isinstance(doc, dict) else None
    own = f"{country(code).source}:"
    return [d for d in deals if isinstance(d, dict) and str(d.get("olx_id")).startswith(own)
            ] if isinstance(deals, list) else []


def model_slugs(state: CrawlState, code: str) -> dict[tuple[str, str], tuple[str, str]]:
    """{(brand, model): (make slug, model slug)} for every model discovery learned."""
    cstate = state.country(code)
    out: dict[tuple[str, str], tuple[str, str]] = {}
    with state.lock:
        for make, entry in cstate["discovered"].items():
            brand = normalize_brand(entry.get("label") or make)
            for model in entry.get("models") or []:
                out.setdefault((brand, model["label"]), (make, model["slug"]))
    return out


def _feed_target(deal: dict, slugs: dict[tuple[str, str], tuple[str, str]]
                 ) -> tuple[str, str, str, int, int] | None:
    """(external id, make slug, model slug, year, km) of a deal, or None if unsearchable."""
    external_id = str(deal.get("olx_id") or "").partition(":")[2]
    where = slugs.get((deal.get("brand"), deal.get("model")))
    year, km = deal.get("year"), deal.get("mileage_km")
    if not external_id or where is None or not isinstance(year, int) or not isinstance(km, int):
        return None
    return external_id, where[0], where[1], year, km


def refresh_feed(client, cty: Country, session, deals: list[dict], state: CrawlState, *,
                 result: CountryResult, log=print) -> None:
    """Find each published deal again by its model, year and exact mileage, and store it.

    A deal missing from a search that answered in full is retired, and so is one
    the site files under no model, unless such misses outnumber the deals found.
    """
    slugs = model_slugs(state, cty.code)
    labels = model_labels(state, cty.code)
    gone: list[str] = []
    for deal in deals:
        if not _budget_left(client):
            break
        target = _feed_target(deal, slugs)
        if target is None:
            result.feed_missed += 1
            continue
        external_id, make_slug, model_slug, year, km = target
        listings, meta = client.search(make_slug, model_slug, year=year, km=km,
                                       ustate="U", sort="age", desc=True)
        cards = [item for item in used_only(listings) if str(item.external_id) == external_id]
        found = stamp(cards[:1], cty.source, deal["brand"], labels)
        if not found:
            result.feed_missed += 1
            if cards or (meta.get("results") is not None
                         and int(meta["results"]) <= PAGE_SIZE):
                gone.append(external_id)
            continue
        upsert_import_listings(session, [asdict(found[0])])
        result.feed_found += 1
    if gone and len(gone) <= result.feed_found:
        result.feed_retired = retire_import_listings(session, cty.source, gone)
    if deals:
        log(f"[{cty.source}] feed: {result.feed_found}/{len(deals)} deals found again, "
            f"{result.feed_retired}/{len(gone)} missing ones retired", flush=True)


def unseen_window(state: CrawlState, code: str, cfg: MarketConfig, *,
                  now: datetime) -> int:
    """How long a row may go unseen before it is retired, in days.

    ``expire_after_days`` is a statement about the harvest, because a row is
    only seen again when its cell is read again, so the window means what it
    says only while passes keep harvesting. A day when none did is a day no row
    could have been confirmed, and charging it to the rows retires cars for the
    crawl's absence instead of for leaving the market. Those days are added to
    the window, which holds the backlog back until the harvest has had as long
    to walk the queue as it was away from it.
    """
    last = _parse_iso(state.country(code).get("last_harvest"))
    if last is None:
        return cfg.expire_after_days
    return cfg.expire_after_days + max(0, (now - last).days - 1)


def expiry_hold(result: CountryResult, budget: int, cfg: MarketConfig) -> str | None:
    """Why this pass may not retire rows, or None when it may.

    Retiring a row says the crawl looked for that car and did not find it, so a
    pass that could not look has nothing to say about it. One whose link went
    down never reached the site; one given less than the configured budget
    could not read its usual share of the queue, which is what a hand-run check
    is; and one that read no cell at all looked nowhere, whatever it spent
    everywhere else.
    """
    if result.unreachable:
        return "link down"
    if budget < cfg.daily_budget:
        return f"budget {budget} under the configured {cfg.daily_budget}"
    if result.cells_pending and not result.cells_read:
        return "harvest read no cells"
    return None


def crawl_country(cty: Country, cfg: MarketConfig, state: CrawlState, client, session, *,
                  now: datetime | None = None, pages_per_cell: int | None = None,
                  years_back: int | None = None, adverts: bool = True,
                  deals: list[dict] | None = None, log=print) -> CountryResult:
    """The published deals found again, the three passes, then the age-based expiry."""
    now = now or _utcnow()
    pages = pages_per_cell if pages_per_cell is not None else cfg.pages_per_cell
    years = years_back if years_back is not None else cfg.years_back
    result = CountryResult(code=cty.code, source=cty.source)
    t0 = time.perf_counter()
    try:
        if deals:
            refresh_feed(client, cty, session, deals, state, result=result, log=log)
        ceiling = int(client.config.budget * cfg.enrich_share)
        result.makes_read, result.makes_empty = discover(client, cfg, state, cty.code,
                                                         now=now, log=log)
        probe_inventory(client, cfg, state, cty, session, now=now, result=result,
                        adverts=adverts, ceiling=ceiling,
                        budget_ceiling=int(client.config.budget * cfg.inventory_share),
                        log=log)
        kept = kept_models(cfg, state, cty.code)
        result.models_kept = len(kept)
        cells, _, _ = harvest_queue(session, cfg, state, cty, kept, now=now, years_back=years)
        result.cells_pending = len(cells)
        harvest(client, cfg, cells, state, cty, session, pages_per_cell=pages,
                result=result, adverts=adverts, ceiling=ceiling, now=now, log=log)
        result.covered_pct = covered_pct(state, cty.code, kept, now=now,
                                         window_days=cfg.expire_after_days)
    except AutoScoutBlocked as exc:
        result.blocked = True
        log(f"[{cty.source}] stopped: {exc} — the site asked us to back off", flush=True)
    except AutoScoutUnreachable as exc:
        result.unreachable = True
        log(f"[{cty.source}] stopped: {exc} — the link to the site is down", flush=True)
    finally:
        state.save()
    result.window_days = unseen_window(state, cty.code, cfg, now=now)
    result.expiry_held = expiry_hold(result, client.config.budget, cfg)
    if result.expiry_held is None:
        state.country(cty.code)["last_harvest"] = _iso(now)
        state.save()
        result.expired = expire_import_listings(session, cty.source,
                                                result.window_days, now=now)
    result.requests = client.spent
    result.retried = getattr(client, "retried", 0)
    result.seconds = time.perf_counter() - t0
    return result


def summary(result: CountryResult) -> str:
    if result.error:
        return f"[{result.source}] failed: {result.error}"
    return (f"[{result.source}] {result.makes_read} makes read ({result.makes_empty} empty), "
            f"{result.models_probed} models probed in {result.inventory_requests} "
            f"requests, {result.models_kept} kept, "
            f"{result.cells_read}/{result.cells_pending} cells read "
            f"({result.cells_empty} with nothing, {result.cells_failed} failed), "
            f"cells on record hold {result.covered_pct}% of the site's cars, "
            f"{result.feed_found} feed deals found again ({result.feed_missed} not, "
            f"{result.feed_retired} retired), "
            f"{result.inserted} new listings, {result.updated} refreshed, "
            f"{result.adverts_read} adverts read "
            f"({result.adverts_missed} not read), "
            f"{result.bodies_labelled} bodies from the filter, "
            f"{result.deactivated} retired, "
            f"{result.expired} expired at {result.window_days}d, "
            f"{result.requests} requests in {result.seconds:.0f}s"
            + (f", {result.retried} retried" if result.retried else "")
            + (" — blocked" if result.blocked else "")
            + (" — unreachable" if result.unreachable else "")
            + (f" — expiry held, {result.expiry_held}" if result.expiry_held else ""))


def starved(results: list[CountryResult]) -> list[str]:
    """A line per country that finished its pass without reading one cell.

    The quietest way for this crawl to fail is to succeed: discovery and
    inventory come first and are allowed the whole budget, so a month when
    their entries fall due together leaves nothing for the harvest, and the run
    is green with a corpus that only got twenty cars per model. Worth a line of
    its own because every other number in the summary looks healthy.
    """
    return [f"[{r.source}] harvest read none of its {r.cells_pending} stale cells: "
            f"discovery and inventory spent the budget first"
            for r in results
            if not r.cut_short and r.cells_pending and not r.cells_read]


def exit_code(results: list[CountryResult]) -> int:
    """0 when every country finished, 1 when none did, 2 when some did.

    One country is not the run. A link that drops under Germany says nothing
    about whether France and Italy were read, and a step that goes red for it
    throws away the signal that would show when all three are gone — which is
    the only case anybody needs to be woken for. Being asked to back off stays
    2 whatever else happened, because that is a reason to stop rather than a
    failure to fix.
    """
    if any(r.blocked for r in results):
        return 2
    if results and all(r.cut_short for r in results):
        return 1
    return 2 if any(r.cut_short for r in results) else 0


def run(countries: list[Country], configs: dict[str, MarketConfig], state: CrawlState, *,
        client_factory, session_factory, pages_per_cell: int | None = None,
        years_back: int | None = None, adverts: bool = True,
        feed_dir: str | Path | None = None, log=print) -> list[CountryResult]:
    """One thread per country; a blocked or crashed country leaves the others running."""
    results: dict[str, CountryResult] = {}
    for cty in countries:
        state.country(cty.code)

    def worker(cty: Country) -> None:
        cfg = configs[cty.code]
        session = session_factory()
        try:
            with client_factory(cty, cfg) as client:
                results[cty.code] = crawl_country(cty, cfg, state, client, session,
                                                  pages_per_cell=pages_per_cell,
                                                  years_back=years_back,
                                                  adverts=adverts,
                                                  deals=(feed_deals(cty.code, feed_dir)
                                                         if feed_dir is not None else None),
                                                  log=log)
        except Exception as exc:
            results[cty.code] = CountryResult(code=cty.code, source=cty.source,
                                              error=f"{type(exc).__name__}: {exc}")
            log(f"[{cty.source}] crashed: {exc!r}", flush=True)
        finally:
            close = getattr(session, "close", None)
            if callable(close):
                close()

    threads = [threading.Thread(target=worker, args=(cty,), name=f"crawl-{cty.code}")
               for cty in countries]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [results[cty.code] for cty in countries]


def _client_factory(budget: int | None, delay_min: float | None, delay_max: float | None):
    from src.parser.autoscout import AutoScoutClient, AutoScoutConfig

    def make(cty: Country, cfg: MarketConfig):
        config = AutoScoutConfig(
            tld=cty.as24_tld, country=cty.as24_cy,
            budget=budget if budget is not None else cfg.daily_budget,
            delay_min=delay_min if delay_min is not None else cfg.delay_min,
            delay_max=delay_max if delay_max is not None else cfg.delay_max,
        )
        return AutoScoutClient(config=config)

    return make


def dry_run(countries: list[Country], configs: dict[str, MarketConfig], state: CrawlState,
            session, *, budget: int | None = None, years_back: int | None = None,
            now: datetime | None = None, feed_dir: str | Path | None = None,
            log=print) -> None:
    """Print each country's queue as the run would see it, without one request."""
    now = now or _utcnow()
    for cty in countries:
        cfg = configs[cty.code]
        cstate = state.country(cty.code)
        stale_makes = [m for m in cfg.makes
                       if not _fresh((cstate["discovered"].get(m) or {}).get("at"), now,
                                     cfg.discovery_max_age_days)]
        to_probe = len(models_to_probe(cfg, cstate, now=now))
        kept = kept_models(cfg, state, cty.code)
        years = years_back if years_back is not None else cfg.years_back
        cells, expected, read = harvest_queue(session, cfg, state, cty, kept, now=now,
                                              years_back=years)
        deals = feed_deals(cty.code, feed_dir) if feed_dir is not None else []
        slugs = model_slugs(state, cty.code)
        findable = sum(1 for d in deals if _feed_target(d, slugs) is not None)
        log(f"[{cty.source}] discovery: {len(stale_makes)}/{len(cfg.makes)} makes to read; "
            f"inventory: {to_probe} models to probe; harvest: {len(kept)} models kept, "
            f"{len(cells)} cells stale enough to fetch, {cfg.daily_cells} a night; "
            f"budget {budget if budget is not None else cfg.daily_budget}; "
            f"feed: {findable}/{len(deals)} deals to find again", flush=True)
        for cell in cells[:DRY_RUN_CELLS]:
            last = read.get(cell.slug_key)
            log(f"       {cell.brand} {cell.model} {cell.year}  "
                f"→ /lst/{cell.make_slug}/{cell.model_slug} fregfrom={cell.year}  "
                f"(about {expected[cell.slug_key]:.0f} cars, "
                f"last read {_iso(last[0]) if last else 'never'})", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--country", action="append", default=None,
                    help="country code, repeatable (default: every EU country)")
    ap.add_argument("--budget", type=int, default=None,
                    help="hard cap on requests per country this run (default: yaml)")
    ap.add_argument("--pages", type=int, default=None, help="pages per cell (default: yaml)")
    ap.add_argument("--no-adverts", action="store_true",
                    help="Read search cards only, with no deepening at all: no "
                         "advert opened where robots allows it, and no body "
                         "filter asked where it does not. Cheap and shallow - "
                         "no body type, no CO2, no colour, no description.")
    ap.add_argument("--years", type=int, default=None,
                    help="how many years back to harvest (default: yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the queue per country and exit without a single request")
    ap.add_argument("--db", default=None)
    ap.add_argument("--delay-min", type=float, default=None)
    ap.add_argument("--delay-max", type=float, default=None)
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--feed-dir", default=str(DEFAULT_FEED_DIR),
                    help="where the last build left hot_deals_{cc}_all.json; its deals "
                         "are found again first, one search each")
    args = ap.parse_args(argv)

    codes = [c.upper() for c in (args.country or list(EU_COUNTRIES))]
    countries = [country(code) for code in codes]
    configs = load_config(args.config)
    missing = [c for c in codes if c not in configs]
    if missing:
        print(f"[eu] no block in {args.config} for: {', '.join(missing)}", flush=True)
        return 1
    state = CrawlState.load(args.state)

    from src.storage.database import get_session, init_db

    init_db(args.db)
    if args.dry_run:
        session = get_session()
        try:
            dry_run(countries, configs, state, session, budget=args.budget,
                    years_back=args.years, feed_dir=args.feed_dir)
        finally:
            session.close()
        return 0

    results = run(countries, configs, state,
                  client_factory=_client_factory(args.budget, args.delay_min, args.delay_max),
                  session_factory=get_session, pages_per_cell=args.pages,
                  years_back=args.years, adverts=not args.no_adverts,
                  feed_dir=args.feed_dir)
    for result in results:
        print(summary(result), flush=True)
    for line in starved(results):
        print(line, flush=True)
    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
