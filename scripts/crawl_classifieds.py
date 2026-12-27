"""Read the open classifieds, Kleinanzeigen and ParuVendu, into ``listings``.

Separate from ``crawl_eu_market`` on purpose. That script is AutoScout24's, and
its shape — discover makes, build one cell per make/model/year, enumerate a cell
fully so that "not on the page" can mean "sold" — is a shape AutoScout24 allows
and these sites do not. Both of them open five pages of a search, so what a pass
holds is a refreshing sample, and nothing in it may be read as a sale: a row
leaves only when its own advert says it is gone, or when it has not been seen
for ``expire_after_days``.

One night is one budget per platform, counted in requests and spent in this
order: the adverts behind the deals we have published, so that a sold car leaves
the feed the next morning, then the makes, the longest unread first. A make gets
pages in proportion to its stock. A car we already hold costs nothing but its
card; a new one costs its advert, because fuel, power and the seller's words
live there.

A car is stored only under a model name the country's AutoScout24 corpus uses.
"3er" and "Classe C" would otherwise open a second page for cars that already
have one, next to "320" and "C 220".

robots.txt is read live before the first page. A 403 or a 429 ends the night for
that platform then and there. A platform marked ``paused`` in ``src.countries``
is not read at all.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from urllib.parse import urljoin, urlsplit

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.countries import PLATFORMS, code_for_source, source_for  # noqa: E402
from src.models.listing import Listing  # noqa: E402
from src.parser import kleinanzeigen_de as ka  # noqa: E402
from src.parser import paruvendu_fr as pv  # noqa: E402
from src.parser.ad_filter import unsellable  # noqa: E402
from src.parser.market_card import merge_patch  # noqa: E402
from src.parser.model_vocabulary import ModelVocabulary  # noqa: E402
from src.parser.robots import Robots  # noqa: E402
from src.storage.database import get_session, init_db  # noqa: E402
from src.storage.repository import (  # noqa: E402
    deduplicate_market,
    expire_import_listings,
    known_import_ids,
    retire_import_listings,
    upsert_import_listings,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "eu_markets.yaml"
DEFAULT_STATE_DIR = REPO_ROOT / "data"
DEFAULT_EU_STATE = REPO_ROOT / "data" / "eu_crawl_state.json"
DEFAULT_FEED_DIR = REPO_ROOT / "data" / "intl"
AGENT = "CarsbuyerBot"
MAX_REDIRECTS = 3
MAX_FAILURES = 3
TURNED_AWAY_DAYS = 30
BUDGET_SPENT = "budget spent"
OFF_THE_MARKET = frozenset({"sold", "damaged", "wanted", "lease", "placeholder price"})


class Stop(RuntimeError):
    """The night is over for this platform: budget, refusal or a dead link."""


@dataclass(frozen=True)
class Reader:
    name: str
    module: ModuleType

    @property
    def source(self) -> str:
        return self.module.SOURCE

    @property
    def country(self) -> str:
        return self.module.COUNTRY


READERS: dict[str, Reader] = {
    ka.SOURCE: Reader("Kleinanzeigen", ka),
    pv.SOURCE: Reader("ParuVendu", pv),
}


@dataclass(frozen=True)
class PlatformConfig:
    makes: tuple[str, ...]
    budget: int = 400
    cars_per_page: int = 5000
    expire_after_days: int = 30


def load_platforms(path: str | Path = DEFAULT_CONFIG) -> dict[str, PlatformConfig]:
    """The ``platforms`` section, each platform with the makes of its country.

    A paused one is left out, so its settings wait in the file for its return.
    """
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: dict[str, PlatformConfig] = {}
    for source, settings in (doc.get("platforms") or {}).items():
        if source not in READERS:
            raise ValueError(f"no reader for platform {source!r}")
        if PLATFORMS[source].paused:
            continue
        makes = tuple(doc["countries"][code_for_source(source)]["makes"])
        out[source] = PlatformConfig(makes=makes, **(settings or {}))
    return out


@dataclass
class Result:
    source: str
    requests: int = 0
    cards: int = 0
    adverts: int = 0
    inserted: int = 0
    updated: int = 0
    retired: int = 0
    expired: int = 0
    makes: int = 0
    turned_away: Counter = field(default_factory=Counter)
    unknown: Counter = field(default_factory=Counter)
    stopped: str | None = None
    error: str | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def cut_short(self) -> bool:
        """Whether the night ended for any reason but its own budget."""
        return bool(self.error) or self.stopped not in (None, BUDGET_SPENT)


def load_state(path: str | Path) -> dict:
    """What earlier nights learned: when each make was read, and what was rejected."""
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    state = state if isinstance(state, dict) else {}
    state.setdefault("makes", {})
    state.setdefault("turned_away", {})
    return state


def save_state(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True),
                   encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class Page:
    html: str | None = None
    gone: bool = False


class Fetcher:
    """Polite GETs for one platform: robots, budget, pause, and when to stop."""

    def __init__(self, reader: Reader, client: httpx.Client, budget: int, result: Result,
                 sleep: Callable[[float], None] = time.sleep):
        self.reader = reader
        self.client = client
        self.left = int(budget)
        self.result = result
        self.sleep = sleep
        self.rules = Robots()
        self.failures = 0

    def read_robots(self) -> None:
        """The live file decides; a site that will not show it is not read."""
        response = self._request("/robots.txt")
        if response is not None and response.status_code == 200:
            self.rules = Robots.parse(response.text, AGENT)
        elif response is None or response.status_code not in (404, 410):
            raise Stop("robots.txt is not available")

    def allows(self, path: str) -> bool:
        return self.reader.module.robots_allows(path) and self.rules.allows(path)

    def _request(self, path: str) -> httpx.Response | None:
        """One GET as a visitor without cookies, who is served the lighter pages."""
        module = self.reader.module
        if self.left <= 0:
            raise Stop(BUDGET_SPENT)
        if self.result.requests:
            self.sleep(random.uniform(module.DELAY_MIN, module.DELAY_MAX))
        self.left -= 1
        self.result.requests += 1
        self.client.cookies.clear()
        try:
            response = self.client.get(f"https://{module.HOST}{path}")
        except httpx.HTTPError as exc:
            self._failed(path, type(exc).__name__)
            return None
        if response.status_code in (403, 429):
            raise Stop(f"HTTP {response.status_code}")
        if response.status_code >= 500:
            self._failed(path, f"HTTP {response.status_code}")
            return None
        self.failures = 0
        return response

    def _failed(self, path: str, why: str) -> None:
        self.failures += 1
        self.result.errors.append(f"{path}: {why}")
        if self.failures >= MAX_FAILURES:
            raise Stop(why)

    def get(self, path: str, advert_id: str | None = None) -> Page:
        """One page, following a redirect only to where the same thing now lives.

        A classified answers for a deleted advert with 410 or by sending the
        reader to a list of others, and both mean the car is gone.
        """
        for _ in range(MAX_REDIRECTS):
            if not self.allows(path):
                self.result.errors.append(f"{path}: closed by robots.txt")
                return Page()
            response = self._request(path)
            if response is None:
                return Page()
            if response.status_code in (404, 410):
                return Page(gone=True)
            if response.has_redirect_location:
                target = urlsplit(urljoin(str(response.url), response.headers["location"]))
                if target.hostname != self.reader.module.HOST:
                    return Page(gone=True)
                if advert_id and not re.search(rf"(?<!\d){advert_id}(?!\d)", target.path):
                    return Page(gone=True)
                path = target.path + (f"?{target.query}" if target.query else "")
                continue
            if response.status_code != 200:
                self.result.errors.append(f"{path}: HTTP {response.status_code}")
                return Page()
            return Page(html=response.text)
        return Page()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _path(url: str) -> str:
    return urlsplit(url).path


def headline(row: dict) -> str:
    """The seller's own headline when it names the car, else make, model and headline."""
    written = str(row.get("version") or "").strip()
    first = str(row["model"]).split()[0].lower()
    if first in written.lower():
        return written
    return " ".join(part for part in (row["brand"], row["model"], written) if part)


def judge(reader: Reader, row: dict, vocabulary: ModelVocabulary) -> str | None:
    """Settle a row's model name in place; return why it must not be stored."""
    if row.get("is_damaged"):
        return "damaged"
    if row.pop("offer_type", None) not in (None, "Angebot"):
        return "wanted"
    reason = unsellable(reader.country, row.get("version"), row.get("description"),
                        seller_type=row.get("seller_type"), price_eur=row.get("price_eur"),
                        year=row.get("year"), mileage_km=row.get("mileage_km"))
    if reason:
        return reason
    named = vocabulary.resolve(row.get("brand"), row.get("model"),
                               row.get("version") or "", row.get("fuel_type"))
    if named is None:
        return "unknown model"
    row["brand"], row["model"] = named
    row["title"] = headline(row)
    return None


def read_advert(fetcher: Fetcher, card, vocabulary: ModelVocabulary) -> tuple[dict | None, str]:
    """A storable row for one new card, or None with the reason."""
    page = fetcher.get(_path(card.url), card.external_id)
    if page.html is None:
        return None, "gone" if page.gone else "unread"
    row = card.as_row()
    module = fetcher.reader.module
    try:
        merge_patch(row, module.parse_detail(page.html), module.CORRECTS)
    except (RuntimeError, ValueError) as exc:
        fetcher.result.errors.append(f"{card.external_id}: {exc}")
        return None, "unread"
    fetcher.result.adverts += 1
    asked = f"{row.get('brand')} {row.get('model')}"
    reason = judge(fetcher.reader, row, vocabulary)
    if reason == "unknown model":
        fetcher.result.unknown[asked] += 1
    return (None, reason) if reason else (row, "")


def published(source: str, feed_dir: str | Path) -> list[dict]:
    """The deals of the last published feed that came from this platform."""
    path = Path(feed_dir) / f"hot_deals_{code_for_source(source).lower()}_all.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    deals = doc.get("deals") if isinstance(doc, dict) else None
    return [deal for deal in deals or []
            if isinstance(deal, dict) and str(deal.get("olx_id")).startswith(f"{source}:")]


def recheck_feed(fetcher: Fetcher, session, deals: list[dict]) -> None:
    """Open every published deal again: refresh what is alive, retire what is gone.

    A night on which every deal looks gone says more about the site than about
    the cars, so nothing is retired on it.
    """
    source, module = fetcher.reader.source, fetcher.reader.module
    ids = [str(deal["olx_id"]).partition(":")[2] for deal in deals]
    urls = dict(session.query(Listing.external_id, Listing.url)
                .filter(Listing.source == source, Listing.external_id.in_(ids)).all())
    alive, gone = [], []
    try:
        for external_id in ids:
            if not urls.get(external_id):
                continue
            page = fetcher.get(_path(urls[external_id]), external_id)
            if page.gone:
                gone.append(external_id)
            if page.html is None:
                continue
            try:
                advert = module.parse_detail(page.html)
            except (RuntimeError, ValueError) as exc:
                fetcher.result.errors.append(f"{external_id}: {exc}")
                continue
            reason = "damaged" if advert.get("is_damaged") else unsellable(
                fetcher.reader.country, advert.get("version"), advert.get("description"),
                seller_type=advert.get("seller_type"), price_eur=advert.get("price_eur"),
                year=advert.get("year"), mileage_km=advert.get("mileage_km"))
            if reason in OFF_THE_MARKET:
                gone.append(external_id)
            elif reason is None:
                alive.append({"source": source, "external_id": external_id,
                              "price_eur": advert["price_eur"]})
    finally:
        fetcher.result.updated += upsert_import_listings(session, alive)[1]
        if gone and (alive or len(gone) < 4):
            fetcher.result.retired += retire_import_listings(session, source, gone)
        elif gone:
            fetcher.result.errors.append(f"all {len(gone)} published deals look gone, none retired")


def rotation(makes: tuple[str, ...], state: dict) -> list[str]:
    """The makes in the order they are due: never read first, then the oldest."""
    return sorted(makes, key=lambda make: (state["makes"].get(make) or {}).get("at") or "")


def depth(total: int | None, config: PlatformConfig, max_page: int) -> int:
    return max(1, min(max_page, math.ceil((total or 0) / config.cars_per_page)))


def read_make(fetcher: Fetcher, session, make: str, config: PlatformConfig, state: dict,
              vocabulary: ModelVocabulary, seen: set[str], *, now: datetime, log=print) -> bool:
    """Every page a make is due tonight. False when its first page held no cars."""
    reader, result = fetcher.reader, fetcher.result
    module, source = reader.module, reader.source
    pages = 1
    page = 0
    while page < pages:
        page += 1
        answer = fetcher.get(module.search_path(make, page))
        try:
            if answer.html is None:
                raise ValueError("no such search page" if answer.gone else "page not read")
            cards, meta = module.parse_search(answer.html, make)
        except (RuntimeError, ValueError) as exc:
            result.errors.append(f"{make} p{page}: {exc}")
            return page > 1
        if page == 1:
            pages = depth(meta.get("total"), config, module.MAX_PAGE)
            result.makes += 1
        result.cards += len(cards)

        known = known_import_ids(session, source, [card.external_id for card in cards])
        rows, sold, fresh = [], [], 0
        try:
            for card in cards:
                if card.external_id in seen:
                    continue
                seen.add(card.external_id)
                reason = unsellable(reader.country, card.version, price_eur=card.price_eur,
                                    year=card.year, mileage_km=card.mileage_km)
                if card.external_id in known:
                    if reason is None:
                        rows.append({"source": source, "external_id": card.external_id,
                                     "price_eur": card.price_eur})
                    elif reason in OFF_THE_MARKET:
                        sold.append(card.external_id)
                    continue
                if card.external_id in state["turned_away"]:
                    continue
                fresh += 1
                row = None
                if reason is None:
                    row, reason = read_advert(fetcher, card, vocabulary)
                if row is not None:
                    rows.append(row)
                else:
                    result.turned_away[reason] += 1
                    if reason != "unread":
                        state["turned_away"][card.external_id] = now.date().isoformat()
        finally:
            inserted, updated = upsert_import_listings(session, rows)
            result.inserted += inserted
            result.updated += updated
            if sold:
                result.retired += retire_import_listings(session, source, sold)
        state["makes"][make] = {"at": now.isoformat(), "total": meta.get("total")}
        log(f"[{source}] {make} p{page}/{pages}: {len(cards)} cards, {fresh} new, "
            f"{inserted} stored, {fetcher.left} requests left", flush=True)
        if not fresh:
            break
    return True


def crawl(reader: Reader, config: PlatformConfig, state_path: str | Path, session,
          vocabulary: ModelVocabulary, *, client: httpx.Client, budget: int | None = None,
          feed: list[dict] | tuple = (), sleep: Callable[[float], None] = time.sleep,
          now: datetime | None = None, log=print) -> Result:
    """One platform's night."""
    now = now or _utcnow()
    result = Result(source=reader.source)
    if not len(vocabulary):
        result.error = "no model names to file cars under"
        return result
    state = load_state(state_path)
    oldest = (now - timedelta(days=TURNED_AWAY_DAYS)).date().isoformat()
    state["turned_away"] = {key: day for key, day in state["turned_away"].items()
                            if day >= oldest}
    fetcher = Fetcher(reader, client, config.budget if budget is None else budget, result, sleep)
    seen: set[str] = set()
    empty = 0
    try:
        fetcher.read_robots()
        if feed:
            recheck_feed(fetcher, session, list(feed))
        for make in rotation(config.makes, state):
            found = read_make(fetcher, session, make, config, state, vocabulary, seen,
                              now=now, log=log)
            save_state(state_path, state)
            empty = 0 if found else empty + 1
            if empty >= MAX_FAILURES:
                raise Stop(f"{empty} makes in a row without a car")
    except Stop as stop:
        result.stopped = str(stop)
    finally:
        save_state(state_path, state)
    result.expired = expire_import_listings(session, reader.source,
                                            max_age_days=config.expire_after_days, now=now)
    return result


def load_vocabulary(session, code: str, eu_state: str | Path) -> ModelVocabulary:
    """The model names of the country's AutoScout24 corpus.

    The crawl's own state has every name the site lists. Without it the names
    already in the database do.
    """
    try:
        state = json.loads(Path(eu_state).read_text(encoding="utf-8")).get(code) or {}
    except (OSError, ValueError, AttributeError):
        state = {}
    vocabulary = ModelVocabulary.from_state(state)
    if len(vocabulary):
        return vocabulary
    return ModelVocabulary.from_pairs(
        session.query(Listing.brand, Listing.model)
        .filter(Listing.source == source_for(code)).distinct().all())


def new_client(reader: Reader) -> httpx.Client:
    """A connection per request: the pause outlives the one a server keeps open,
    and a request sent down a closed connection comes back as an unread advert.
    """
    return httpx.Client(headers={"User-Agent": reader.module.USER_AGENT,
                                 "Accept-Language": reader.module.ACCEPT_LANGUAGE},
                        timeout=reader.module.TIMEOUT, follow_redirects=False,
                        limits=httpx.Limits(keepalive_expiry=1.0))


def summary(result: Result) -> str:
    head = (f"[{result.source}] {result.requests} requests, {result.makes} makes, "
            f"{result.cards} cards, {result.adverts} adverts read: {result.inserted} new, "
            f"{result.updated} refreshed, {result.retired} retired, {result.expired} expired")
    if result.turned_away:
        reasons = ", ".join(f"{why} {n}" for why, n in result.turned_away.most_common())
        head += f"; turned away: {reasons}"
    if result.unknown:
        names = ", ".join(f"{name} {n}" for name, n in result.unknown.most_common(8))
        head += f"; unknown models: {names}"
    if result.stopped:
        head += f"; stopped: {result.stopped}"
    if result.errors:
        head += f"; {len(result.errors)} errors, first: {result.errors[0]}"
    if result.error:
        head += f"; failed: {result.error}"
    return head


def exit_code(results: list[Result]) -> int:
    """0 when every platform was read, 1 when none was, 2 when one was cut short."""
    cut = [result for result in results if result.cut_short]
    if cut and all(result.cut_short and not result.cards for result in results):
        return 1
    return 2 if cut else 0


def run(sources: list[str], configs: dict[str, PlatformConfig], state_dir: str | Path, *,
        session_factory, eu_state: str | Path, feed_dir: str | Path,
        budget: int | None = None, client_factory=new_client,
        sleep: Callable[[float], None] = time.sleep, log=print) -> list[Result]:
    """One thread per platform; a refused or crashed one leaves the other running."""
    results: dict[str, Result] = {}

    def worker(source: str) -> None:
        reader = READERS[source]
        session = session_factory()
        try:
            with client_factory(reader) as client:
                results[source] = crawl(
                    reader, configs[source], Path(state_dir) / f"classifieds_{source}.json", session,
                    load_vocabulary(session, reader.country, eu_state), client=client,
                    budget=budget, feed=published(source, feed_dir), sleep=sleep, log=log)
        except Exception as exc:
            results[source] = Result(source=source, error=f"{type(exc).__name__}: {exc}")
        finally:
            session.close()
        log(summary(results[source]), flush=True)

    threads = [threading.Thread(target=worker, args=(source,), name=f"crawl-{source}")
               for source in sources]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [results[source] for source in sources]


def dry_run(sources: list[str], configs: dict[str, PlatformConfig], makes: int,
            log=print) -> None:
    """The first page of a few makes per platform, printed and stored nowhere."""
    for source in sources:
        reader, config = READERS[source], configs[source]
        result = Result(source=source)
        with new_client(reader) as client:
            fetcher = Fetcher(reader, client, makes + 1, result)
            try:
                fetcher.read_robots()
                for make in config.makes[:makes]:
                    page = fetcher.get(reader.module.search_path(make, 1))
                    try:
                        cards, meta = reader.module.parse_search(page.html or "", make)
                    except RuntimeError as exc:
                        log(f"[{source}] {make}: {exc}", flush=True)
                        continue
                    pages = depth(meta["total"], config, reader.module.MAX_PAGE)
                    log(f"[{source}] {make}: {len(cards)} cards of {meta['total']}, "
                        f"{pages} pages due; first: {cards[0].version} {cards[0].year} "
                        f"{cards[0].mileage_km} km {cards[0].price_eur} EUR", flush=True)
            except Stop as stop:
                log(f"[{source}] stopped: {stop}", flush=True)
        for error in result.errors:
            log(f"[{source}] {error}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--country", action="append", default=[],
                        help="market to read, repeatable; every one by default")
    parser.add_argument("--source", action="append", choices=sorted(READERS), default=[],
                        help="platform to read, repeatable; every one by default")
    parser.add_argument("--budget", type=int, default=None,
                        help="requests per platform; the config decides by default")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--eu-state", default=str(DEFAULT_EU_STATE),
                        help="state of crawl_eu_market.py, read for the model names")
    parser.add_argument("--feed-dir", default=str(DEFAULT_FEED_DIR),
                        help="where the published deal feeds lie")
    parser.add_argument("--dry-run", type=int, nargs="?", const=1, default=None, metavar="MAKES",
                        help="read the first page of this many makes and print it")
    parser.add_argument("--link-duplicates", action="store_true",
                        help="only mark the cars AutoScout24 already gave us, then exit")
    args = parser.parse_args(argv)

    countries = {code.strip().upper() for code in args.country if code.strip()}
    configs = load_platforms(args.config)
    sources = [source for source in configs
               if (not countries or code_for_source(source) in countries)
               and (not args.source or source in args.source)]
    if not sources:
        print("no classified is read for these countries", flush=True)
        return 0
    if args.dry_run is not None:
        dry_run(sources, configs, args.dry_run)
        return 0

    init_db()
    if args.link_duplicates:
        session = get_session()
        try:
            for code in dict.fromkeys(code_for_source(source) for source in sources):
                print(f"[{code}] {deduplicate_market(session, code)} cars linked to their "
                      f"AutoScout24 row", flush=True)
        finally:
            session.close()
        return 0
    return exit_code(run(sources, configs, args.state_dir, session_factory=get_session,
                         eu_state=args.eu_state, feed_dir=args.feed_dir, budget=args.budget))


if __name__ == "__main__":
    raise SystemExit(main())
