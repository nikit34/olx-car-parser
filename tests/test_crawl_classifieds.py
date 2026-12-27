"""One night on a classified, with the site replaced by a fake transport.

The rules that matter here are the ones nobody would notice breaking: a site
that says no is left alone, a car that merely slid off the first pages is not
sold, a wreck never becomes a row, and the names cars are filed under are the
ones the country's pages already use.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta

import httpx
import pytest

from scripts import crawl_classifieds as crawl
from src.countries import PLATFORMS
from src.models.listing import Listing, PriceSnapshot
from src.parser.model_vocabulary import ModelVocabulary
from src.storage.repository import upsert_import_listings
from tests.test_classifieds_readers import _german_advert

NOW = datetime(2026, 12, 27, 2, 0)
KA = crawl.READERS["ka_de"]
NAMES = ModelVocabulary.from_pairs([
    ("Volkswagen", "Golf"), ("Volkswagen", "Polo"), ("BMW", "320"), ("BMW", "318")])


def _card(adid, title="VW Polo 1.0", price="9.900 €", km="142.300 km", ez="EZ 10/2018"):
    ld = json.dumps({"creditText": "Kleinanzeigen", "title": title, "contentUrl": "https://img/x",
                     "@type": "ImageObject"})
    return (f'<article data-adid="{adid}"><div data-href="/s-anzeige/x/{adid}-216-1">{ld}</div>'
            f"<div>38518 Gifhorn</div><p>{price}</p><i>{km}</i><i>{ez}</i></article>")


class Site:
    """Kleinanzeigen as a dictionary: path to a page, a status or a redirect."""

    def __init__(self, robots="User-agent: *\nDisallow: /*/anbieter:*\n"):
        self.pages = {"/robots.txt": robots}
        self.asked: list[str] = []

    def search(self, make, *cards, page=1, total=40):
        path = KA.module.search_path(make, page)
        self.pages[path] = f"<h1>1 von {total} Gebrauchtwagen</h1>" + "".join(cards)
        return path

    def advert(self, adid, html=None, **over):
        self.pages[f"/s-anzeige/x/{adid}-216-1"] = html or _german_advert(**over)

    def __call__(self, request):
        path = request.url.path
        self.asked.append(path)
        page = self.pages.get(path, 404)
        if isinstance(page, Exception):
            raise page
        if isinstance(page, int):
            return httpx.Response(page)
        if isinstance(page, tuple):
            return httpx.Response(301, headers={"location": page[0]})
        return httpx.Response(200, text=page)

    def adverts(self):
        return [path for path in self.asked if path.startswith("/s-anzeige/")]


@pytest.fixture
def site():
    return Site()


@pytest.fixture
def nothing_paused(monkeypatch):
    monkeypatch.setattr(crawl, "PLATFORMS",
                        {source: replace(p, paused=False) for source, p in PLATFORMS.items()})


@pytest.fixture
def night(db_session, tmp_path):
    """Run one night and return its result; the pauses are recorded, not slept."""
    pauses: list[float] = []

    def run(site, makes=("volkswagen",), budget=100, now=NOW, vocabulary=NAMES, feed=(),
            cars_per_page=1000):
        site.asked.clear()
        config = crawl.PlatformConfig(makes=makes, budget=budget, cars_per_page=cars_per_page)
        with httpx.Client(transport=httpx.MockTransport(site), follow_redirects=False) as client:
            return crawl.crawl(KA, config, tmp_path / "state.json", db_session, vocabulary,
                               client=client, feed=feed, sleep=pauses.append, now=now,
                               log=lambda *a, **k: None)

    run.pauses = pauses
    run.state = lambda: json.loads((tmp_path / "state.json").read_text())
    return run


def _stored(session, adid):
    session.expire_all()
    return session.query(Listing).filter_by(source="ka_de", external_id=str(adid)).one_or_none()


def _price(session, adid):
    row = _stored(session, adid)
    return (session.query(PriceSnapshot).filter_by(listing_id=row.id)
            .order_by(PriceSnapshot.id.desc()).first().price_eur)


class TestANewCar:

    def test_it_is_stored_under_the_name_its_country_uses(self, site, night, db_session):
        site.search("bmw", _card(1, "BMW 320d Touring | TÜV neu"))
        site.advert(1, title="BMW 320d Touring | TÜV neu", Marke="bmw", Modell="3er",
                    Fahrzeugtyp="kombi", Leistung="184", Verkaeufer="Privat")
        result = night(site, makes=("bmw",))
        assert (result.inserted, result.adverts, result.stopped) == (1, 1, None)
        row = _stored(db_session, 1)
        assert (row.brand, row.model, row.title) == ("BMW", "320", "BMW 320d Touring | TÜV neu")
        assert (row.country_code, row.seller_type, row.horsepower) == ("DE", "Particular", 184)
        assert (row.year, row.mileage_km, row.zip_code) == (2018, 142300, "38518")
        assert row.description == "Scheckheft\ngepflegt"
        assert _price(db_session, 1) == 9900

    def test_a_headline_that_does_not_name_the_car_gets_its_name_in_front(self, site, night,
                                                                         db_session):
        site.search("volkswagen", _card(1, "Verkaufe mein Auto"))
        site.advert(1, title="Verkaufe mein Auto")
        night(site)
        assert _stored(db_session, 1).title == "Volkswagen Polo Verkaufe mein Auto"

    @pytest.mark.parametrize("card, advert, reason", [
        ({"title": "VW Polo Motorschaden"}, None, "damaged"),
        ({"price": "1 €"}, None, "placeholder price"),
        ({"km": "142 km"}, None, "implausible mileage"),
        ({}, {"Fahrzeugzustand": "ja"}, "damaged"),
        ({}, {"Angebotstyp": "Gesuch"}, "wanted"),
        ({}, {"text": "Der Motor ist defekt"}, "damaged"),
        ({"title": "Oldtimer"}, {"Modell": "andere"}, "unknown model"),
    ])
    def test_what_is_not_a_car_for_sale_is_turned_away_and_remembered(
            self, site, night, db_session, card, advert, reason):
        site.search("volkswagen", _card(1, **card))
        site.advert(1, **(advert or {}))
        assert dict(night(site).turned_away) == {reason: 1}
        assert _stored(db_session, 1) is None
        assert site.adverts() == ([] if advert is None else ["/s-anzeige/x/1-216-1"])
        assert night(site, now=NOW + timedelta(days=1)).turned_away == {}
        assert site.adverts() == []
        night(site, now=NOW + timedelta(days=40))
        assert len(site.adverts()) == (0 if advert is None else 1)

    def test_an_advert_that_failed_to_open_is_tried_again(self, site, night, db_session):
        site.search("volkswagen", _card(1))
        site.pages["/s-anzeige/x/1-216-1"] = 500
        assert dict(night(site).turned_away) == {"unread": 1}
        site.advert(1)
        assert night(site).inserted == 1


class TestAKnownCar:

    def _first_night(self, site, night):
        site.search("volkswagen", _card(1))
        site.advert(1)
        assert night(site).inserted == 1

    def test_the_card_is_enough_to_refresh_it(self, site, night, db_session):
        self._first_night(site, night)
        site.search("volkswagen", _card(1, price="8.900 €"))
        result = night(site, now=NOW + timedelta(days=1))
        assert (result.updated, result.inserted, site.adverts()) == (1, 0, [])
        row = _stored(db_session, 1)
        assert (row.brand, row.model, row.title) == ("Volkswagen", "Polo", "VW Polo 1.0")
        assert row.description == "Scheckheft\ngepflegt"
        assert _price(db_session, 1) == 8900

    def test_a_headline_that_now_says_reserved_retires_it(self, site, night, db_session):
        self._first_night(site, night)
        site.search("volkswagen", _card(1, "Reserviert VW Polo 1.0"))
        assert night(site).retired == 1
        assert _stored(db_session, 1).is_active is False

    def test_a_card_without_a_price_retires_nothing(self, site, night, db_session):
        self._first_night(site, night)
        site.search("volkswagen", _card(1, price="VB"))
        assert night(site).retired == 0
        assert _stored(db_session, 1).is_active is True

    def test_missing_from_the_pages_is_not_sold(self, site, night, db_session):
        """Five pages are a window; only a month without a sighting expires a car."""
        self._first_night(site, night)
        site.search("volkswagen", _card(2))
        site.advert(2)
        night(site)
        row = _stored(db_session, 1)
        assert row.is_active is True
        row.last_seen_at = NOW - timedelta(days=31)
        db_session.commit()
        assert night(site).expired == 1
        assert _stored(db_session, 1).is_active is False
        assert _stored(db_session, 2).is_active is True


class TestWhenTheSiteSaysNo:

    @pytest.mark.parametrize("status", [403, 429])
    def test_the_first_refusal_ends_the_night(self, site, night, status):
        site.search("volkswagen", _card(1))
        site.pages[site.search("bmw")] = status
        site.advert(1)
        result = night(site, makes=("bmw", "volkswagen"))
        assert result.stopped == f"HTTP {status}"
        assert site.asked == ["/robots.txt", KA.module.search_path("bmw")]
        assert crawl.exit_code([result]) == 1

    @pytest.mark.parametrize("robots", [403, 500, httpx.ConnectError("down")])
    def test_no_robots_file_no_reading(self, night, robots):
        site = Site(robots=robots)
        site.search("volkswagen", _card(1))
        result = night(site)
        assert site.asked == ["/robots.txt"] and result.cut_short

    def test_a_site_without_the_file_has_no_rules(self, night):
        site = Site(robots=404)
        site.search("volkswagen", _card(1))
        site.advert(1)
        assert night(site).inserted == 1

    def test_the_live_file_is_asked_about_every_path(self, night):
        site = Site(robots="User-agent: *\nDisallow: /s-anzeige/*1-216\n")
        site.search("volkswagen", _card(1), _card(2))
        site.advert(1)
        site.advert(2)
        result = night(site)
        assert site.adverts() == ["/s-anzeige/x/2-216-1"]
        assert (result.inserted, dict(result.turned_away)) == (1, {"unread": 1})
        assert "closed by robots.txt" in result.errors[0]

    def test_a_dead_link_stops_after_three_tries(self, site, night):
        cards = [_card(i) for i in range(1, 9)]
        site.search("volkswagen", *cards)
        for i in range(1, 9):
            site.pages[f"/s-anzeige/x/{i}-216-1"] = httpx.ReadTimeout("slow")
        result = night(site)
        assert len(site.adverts()) == 3
        assert result.stopped == "ReadTimeout" and crawl.exit_code([result]) == 2

    def test_pages_without_cars_are_a_refusal_in_disguise(self, site, night):
        for make in ("a", "b", "c", "d"):
            site.pages[KA.module.search_path(make)] = "<html>please wait</html>"
        result = night(site, makes=("a", "b", "c", "d"))
        assert len(site.asked) == 4 and result.cut_short

    def test_cookies_are_never_sent_back(self, site, night):
        seen = []
        site.search("volkswagen", _card(1))
        site.advert(1)
        answer = site.__call__

        def with_cookie(request):
            seen.append(request.headers.get("cookie"))
            response = answer(request)
            response.headers["set-cookie"] = "layout=new; Path=/"
            return response

        with_cookie.asked = site.asked
        night(with_cookie)
        assert seen == [None, None, None]

    def test_a_pause_before_every_request_but_the_first(self, site, night):
        site.search("volkswagen", _card(1), _card(2))
        site.advert(1)
        site.advert(2)
        result = night(site)
        assert len(night.pauses) == result.requests - 1 == 3
        assert all(KA.module.DELAY_MIN <= p <= KA.module.DELAY_MAX for p in night.pauses)


class TestTheBudget:

    def test_what_was_read_before_it_ran_out_is_kept(self, site, night, db_session):
        site.search("volkswagen", _card(1), _card(2), _card(3))
        for i in (1, 2, 3):
            site.advert(i)
        result = night(site, budget=4)
        assert (result.requests, result.inserted, result.stopped) == (4, 2, crawl.BUDGET_SPENT)
        assert crawl.exit_code([result]) == 0
        assert night.state()["makes"] == {}

    def test_the_make_nobody_read_longest_goes_first(self, site, night):
        for number, make in enumerate(("volkswagen", "bmw", "audi"), start=1):
            site.search(make, _card(number, "VW Polo"))
            site.advert(number)
        makes = ("volkswagen", "bmw", "audi")
        night(site, makes=makes, budget=3)
        night(site, makes=makes, budget=2, now=NOW + timedelta(days=1))
        assert site.asked[1] == KA.module.search_path("bmw")

    def test_a_make_gets_pages_by_the_size_of_its_stock(self):
        config = crawl.PlatformConfig(makes=(), cars_per_page=7000)
        assert [crawl.depth(total, config, 5) for total in (137_110, 20_000, 300, None)] == [
            5, 3, 1, 1]

    def test_a_page_of_known_cars_ends_the_make(self, site, night):
        site.search("volkswagen", _card(1), total=5000)
        site.search("volkswagen", _card(2), page=2, total=5000)
        for i in (1, 2):
            site.advert(i)
        night(site, budget=5)
        night(site)
        assert KA.module.search_path("volkswagen", 2) not in site.asked


class TestThePublishedDeals:

    def _stored_deals(self, site, night, count):
        site.search("volkswagen", *(_card(i) for i in range(1, count + 1)))
        for i in range(1, count + 1):
            site.advert(i)
        night(site)
        return [{"olx_id": f"ka_de:{i}"} for i in range(1, count + 1)]

    def test_a_sold_car_leaves_and_a_cheaper_one_gets_its_price(self, site, night, db_session):
        deals = self._stored_deals(site, night, 3)
        site.pages["/s-anzeige/x/1-216-1"] = ("https://www.kleinanzeigen.de/s-autos/c216",)
        site.pages["/s-anzeige/x/2-216-1"] = 410
        site.advert(3, ExactPreis="8500")
        result = night(site, feed=deals, budget=4)
        assert result.retired == 2
        assert [_stored(db_session, i).is_active for i in (1, 2, 3)] == [False, False, True]
        assert _price(db_session, 3) == 8500

    def test_an_advert_that_moved_is_still_the_same_advert(self, site, night, db_session):
        deals = self._stored_deals(site, night, 1)
        site.pages["/s-anzeige/x/1-216-1"] = ("/s-anzeige/neuer-titel/1-216-1",)
        site.pages["/s-anzeige/neuer-titel/1-216-1"] = _german_advert(ExactPreis="9000")
        night(site, feed=deals, budget=3)
        assert _stored(db_session, 1).is_active is True and _price(db_session, 1) == 9000

    def test_a_night_on_which_everything_is_gone_retires_nothing(self, site, night, db_session):
        deals = self._stored_deals(site, night, 4)
        for i in range(1, 5):
            site.pages[f"/s-anzeige/x/{i}-216-1"] = 410
        result = night(site, feed=deals, budget=5)
        assert result.retired == 0 and "none retired" in result.errors[-1]
        assert all(_stored(db_session, i).is_active for i in range(1, 5))

    def test_an_advert_robots_closes_is_not_a_sold_car(self, site, night, db_session):
        deals = self._stored_deals(site, night, 1)
        site.pages["/robots.txt"] = "User-agent: *\nDisallow: /s-anzeige/\n"
        night(site, feed=deals)
        assert _stored(db_session, 1).is_active is True

    def test_only_this_platforms_deals_are_opened(self, tmp_path):
        path = tmp_path / "hot_deals_de_all.json"
        assert crawl.published("ka_de", tmp_path) == []
        path.write_text(json.dumps({"deals": [{"olx_id": "as24_de:a"}, "junk",
                                              {"olx_id": "ka_de:7"}]}), encoding="utf-8")
        assert crawl.published("ka_de", tmp_path) == [{"olx_id": "ka_de:7"}]


class TestTheRun:

    def test_nothing_is_read_without_names_to_file_cars_under(self, site, night):
        site.search("volkswagen", _card(1))
        result = night(site, vocabulary=ModelVocabulary())
        assert site.asked == [] and crawl.exit_code([result]) == 1

    def test_the_names_come_from_the_crawl_state_and_then_from_the_table(self, db_session,
                                                                        tmp_path):
        state = tmp_path / "eu.json"
        state.write_text(json.dumps({"DE": {"discovered": {"opel": {
            "label": "Opel", "models": [{"label": "Corsa", "slug": "corsa"}]}}}}))
        found = crawl.load_vocabulary(db_session, "DE", state)
        assert found.resolve("opel", "corsa", "Opel Corsa") == ("Opel", "Corsa")
        upsert_import_listings(db_session, [
            {"source": "as24_fr", "external_id": "a", "url": "https://www.autoscout24.fr/offres/a",
             "brand": "Renault", "model": "Clio", "year": 2019, "price_eur": 9000}])
        found = crawl.load_vocabulary(db_session, "FR", state)
        assert found.resolve("renault", "Clio V", "Clio") == ("Renault", "Clio")
        assert len(crawl.load_vocabulary(db_session, "IT", tmp_path / "none.json")) == 0

    def test_a_crash_on_one_platform_leaves_the_other_running(self, tmp_path, nothing_paused):
        class Session:
            def close(self):
                pass

            def __getattr__(self, name):
                raise RuntimeError("no database")

        results = crawl.run(["ka_de", "pv_fr"], crawl.load_platforms(), tmp_path,
                            session_factory=Session, eu_state=tmp_path / "none.json",
                            feed_dir=tmp_path, log=lambda *a, **k: None)
        assert [r.source for r in results] == ["ka_de", "pv_fr"]
        assert all("no database" in r.error for r in results)
        assert crawl.exit_code(results) == 1

    def test_one_platform_cut_short_is_a_warning(self):
        good = crawl.Result("ka_de", cards=25, stopped=crawl.BUDGET_SPENT)
        cut = crawl.Result("pv_fr", cards=25, stopped="HTTP 403")
        dead = crawl.Result("pv_fr", stopped="HTTP 403")
        assert crawl.exit_code([good, good]) == 0
        assert crawl.exit_code([good, cut]) == crawl.exit_code([good, dead]) == 2
        assert crawl.exit_code([dead, dead]) == 1

    def test_a_broken_state_file_starts_over(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{not json")
        assert crawl.load_state(path) == {"makes": {}, "turned_away": {}}


class TestTheConfig:

    def test_a_paused_platform_is_not_read_even_by_name(self, monkeypatch, capsys):
        def opened(*args, **kwargs):
            raise AssertionError("a paused platform was opened")

        for step in ("init_db", "run", "dry_run"):
            monkeypatch.setattr(crawl, step, opened)
        assert PLATFORMS["ka_de"].paused and set(crawl.load_platforms()) == {"pv_fr"}
        for asked in (["--source", "ka_de"], ["--country", "DE"], ["--source", "ka_de", "--dry-run"]):
            assert crawl.main(asked) == 0
        assert capsys.readouterr().out.count("no classified is read") == 3

    def test_every_platform_reads_the_makes_of_its_country(self, nothing_paused):
        platforms = crawl.load_platforms()
        assert set(platforms) == set(crawl.READERS)
        for source, config in platforms.items():
            assert "volkswagen" in config.makes and config.budget > 0
            module = crawl.READERS[source].module
            for make in config.makes:
                assert module.robots_allows(module.search_path(make, module.MAX_PAGE))

    def test_a_platform_without_a_reader_is_an_error(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("countries: {DE: {makes: [bmw]}}\nplatforms: {xx_de: {budget: 1}}\n")
        with pytest.raises(ValueError, match="xx_de"):
            crawl.load_platforms(path)
