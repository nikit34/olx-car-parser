"""A blocked scraper must not look like an empty market.

``build_hot_deals`` drops a deal whose OLX page carries no usable photo — the
listing is 410/redirected and its link would be dead anyway. That rule is right
only when the page was actually fetched. On 2026-08-25 OLX started 403ing our
address, every photo fetch raised, and all 21 BUY/WATCH deals were discarded as
"dead": the feed shipped 72-byte files and the site showed "Sem negócios" while
the decision engine was working perfectly.

So the fetch now reports three outcomes and these tests pin them apart.
"""

import importlib.util
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

_spec = importlib.util.spec_from_file_location(
    "build_hot_deals", Path(__file__).resolve().parent.parent / "scripts" / "build_hot_deals.py")
bhd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bhd)


@pytest.fixture(autouse=True)
def _clear_cache():
    bhd._PHOTO_CACHE.clear()
    yield
    bhd._PHOTO_CACHE.clear()


def _raise(exc):
    def _fake(*a, **kw):
        raise exc
    return _fake


class TestFetchPhotoUrls:
    @pytest.mark.parametrize("code", [404, 410])
    def test_gone_listing_returns_empty_so_the_deal_is_dropped(self, code, monkeypatch):
        monkeypatch.setattr(bhd, "urlopen", _raise(
            HTTPError("u", code, "gone", {}, None)))
        assert bhd.fetch_photo_urls("https://www.olx.pt/d/anuncio/x-IDa.html") == []

    @pytest.mark.parametrize("code", [403, 429, 500, 503])
    def test_block_returns_none_so_the_deal_survives(self, code, monkeypatch):
        """The distinction that matters: 403 says something about us, not
        about the listing."""
        monkeypatch.setattr(bhd, "urlopen", _raise(
            HTTPError("u", code, "blocked", {}, None)))
        assert bhd.fetch_photo_urls("https://www.olx.pt/d/anuncio/x-IDb.html") is None

    def test_network_error_returns_none(self, monkeypatch):
        monkeypatch.setattr(bhd, "urlopen", _raise(URLError("dns")))
        assert bhd.fetch_photo_urls("https://www.olx.pt/d/anuncio/x-IDc.html") is None

    def test_photos_parsed_in_page_order(self, monkeypatch):
        html = (
            '<img src="https://ireland.apollo.olxcdn.com:443/v1/files/aaa-PT/image;s=1000x700">'
            '<img src="https://ireland.apollo.olxcdn.com:443/v1/files/bbb-PT/image;s=1000x700">'
            # A related-listing thumbnail: no >=1000px variant, must be filtered.
            '<img src="https://ireland.apollo.olxcdn.com:443/v1/files/ccc-PT/image;s=200x150">'
        )

        class _Resp:
            def read(self): return html.encode()
            def __enter__(self): return self
            def __exit__(self, *a): return False

        monkeypatch.setattr(bhd, "urlopen", lambda *a, **kw: _Resp())
        got = bhd.fetch_photo_urls("https://www.olx.pt/d/anuncio/x-IDd.html")
        assert [u.split("/files/")[1].split("-PT")[0] for u in got] == ["aaa", "bbb"]

    @staticmethod
    def _standvirtual(monkeypatch, body):
        class _Resp:
            def read(self): return body.encode()
            def __enter__(self): return self
            def __exit__(self, *a): return False

        monkeypatch.setattr(bhd, "urlopen", lambda *a, **kw: _Resp())
        return bhd.fetch_photo_urls(
            "https://www.standvirtual.com/carros/anuncio/porsche-panamera-ID8PTKvY.html")

    @staticmethod
    def _next_data(page_props):
        doc = json.dumps({"props": {"pageProps": page_props}})
        return ('<img src="https://ireland.apollo.olxcdn.com/v1/files/logo-PT/image;s=1000x700">'
                f'<script id="__NEXT_DATA__" type="application/json">{doc}</script>')

    def test_a_standvirtual_gallery_comes_from_the_advert_json(self, monkeypatch):
        """Its photo links are signed tokens with no ``-PT`` id in them, so the
        OLX pattern found none and every StandVirtual deal was dropped as dead."""
        cdn = "https://ireland.apollo.olxcdn.com/v1/files"
        body = self._next_data({"advert": {"images": {"photos": [
            {"id": "1", "url": f"{cdn}/eyJmbiI6ImEifQ.sig-a/image"}, {"id": "2"},
            {"id": "3", "url": f"{cdn}/eyJmbiI6ImIifQ.sig_b/image"}]}}})
        assert self._standvirtual(monkeypatch, body) == [
            f"{cdn}/eyJmbiI6ImEifQ.sig-a/image;s=1000x700",
            f"{cdn}/eyJmbiI6ImIifQ.sig_b/image;s=1000x700"]

    @pytest.mark.parametrize("advert", [{}, {"images": None}, {"images": {"photos": []}}])
    def test_a_standvirtual_advert_without_photos_is_dropped(self, advert, monkeypatch):
        assert self._standvirtual(monkeypatch, self._next_data({"advert": advert})) == []

    @pytest.mark.parametrize("page_props", [None, {}, {"advert": None}])
    def test_a_standvirtual_page_without_an_advert_proves_nothing(self, page_props, monkeypatch):
        body = "<html>captcha</html>" if page_props is None else self._next_data(page_props)
        assert self._standvirtual(monkeypatch, body) is None

    def test_result_is_cached_per_url(self, monkeypatch):
        calls = []
        monkeypatch.setattr(bhd, "urlopen", _raise(HTTPError("u", 403, "b", {}, None)))
        url = "https://www.olx.pt/d/anuncio/x-IDe.html"
        assert bhd.fetch_photo_urls(url) is None
        monkeypatch.setattr(bhd, "urlopen", lambda *a, **kw: calls.append(1))
        assert bhd.fetch_photo_urls(url) is None
        assert calls == [], "second call must come from the cache"


class TestPhotoPolicy:
    """Every shipped card must carry a car photo. ``_resolve_photos`` is the
    single decision point: photos found → ship; page fetched but no usable
    photo → dead, drop; OLX not reached → no photo proven, drop.

    The third outcome used to ship imageless cards ("a blocked scraper must
    not look like an empty market") — that is the hole this policy closes.
    """

    def test_photos_found_ships(self, monkeypatch):
        monkeypatch.setattr(bhd, "fetch_photo_urls",
                            lambda url: ["https://cdn/one.jpg", "https://cdn/two.jpg"])
        photos, dropped = bhd._resolve_photos("https://www.olx.pt/d/anuncio/x-1.html", True, 0.0)
        assert photos == ["https://cdn/one.jpg", "https://cdn/two.jpg"]
        assert dropped is None

    def test_gone_listing_is_dropped_as_dead(self, monkeypatch):
        monkeypatch.setattr(bhd, "fetch_photo_urls", lambda url: [])
        photos, dropped = bhd._resolve_photos("https://www.olx.pt/d/anuncio/x-2.html", True, 0.0)
        assert photos == []
        assert dropped == "dead"

    def test_blocked_is_dropped_not_shipped_imageless(self, monkeypatch):
        """403/timeout proves nothing about the listing — but also no car
        photo, so the card must not ship."""
        monkeypatch.setattr(bhd, "fetch_photo_urls", lambda url: None)
        photos, dropped = bhd._resolve_photos("https://www.olx.pt/d/anuncio/x-3.html", True, 0.0)
        assert photos == []
        assert dropped == "unreachable"

    def test_no_fetch_flag_ships_imageless(self, monkeypatch):
        """--no-fetch-photos is an explicit dev override: skip HTTP entirely
        and let the JSON ship without photos."""
        def _boom(url):
            raise AssertionError("must not fetch when disabled")
        monkeypatch.setattr(bhd, "fetch_photo_urls", _boom)
        photos, dropped = bhd._resolve_photos("https://www.olx.pt/d/anuncio/x-4.html", False, 0.0)
        assert photos == []
        assert dropped is None


class TestZoneFunnelIsCounted:
    """Same failure, one step earlier: a feed that collapses between the
    verdict counts and the final number used to leave no trace of which gate
    took the deals, so a silent collapse read exactly like a quiet market."""

    def _frame(self):
        import pandas as pd
        recent = (pd.Timestamp.now() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        return pd.DataFrame([
            dict(olx_id="a", is_active=True, first_seen_at=recent,
                 district="Porto", verdict="BUY", decision_score=1),
            dict(olx_id="b", is_active=True, first_seen_at="2020-01-01",
                 district="Porto", verdict="BUY", decision_score=2),
            dict(olx_id="c", is_active=False, first_seen_at=recent,
                 district="Porto", verdict="BUY", decision_score=3),
            dict(olx_id="d", is_active=True, first_seen_at=recent,
                 district="Porto", verdict="SKIP", decision_score=4),
            dict(olx_id="e", is_active=True, first_seen_at=recent,
                 district="Faro", verdict="BUY", decision_score=5),
        ])

    def test_every_gate_reports_what_it_dropped(self):
        stages = {}
        got = bhd._pick_zone_deals(self._frame(), "norte", ["Porto"], 0, 30, stages)
        assert stages == {"signals": 5, "active": 4, "fresh": 3, "in_zone": 2, "vetted": 1}
        assert len(got) == 1

    def test_the_all_zone_skips_the_district_gate_without_losing_the_count(self):
        stages = {}
        bhd._pick_zone_deals(self._frame(), "all", None, 0, 30, stages)
        assert stages["in_zone"] == stages["fresh"] == 3
        assert stages["vetted"] == 2

    def test_stages_are_optional(self):
        assert len(bhd._pick_zone_deals(self._frame(), "norte", ["Porto"], 0, 30)) == 1


class TestAdAgeGate:
    def test_the_gate_reads_the_posting_date_not_the_scrape_date(self):
        import pandas as pd
        now = pd.Timestamp.now()
        df = pd.DataFrame([
            {"olx_id": "a", "is_active": True, "district": "Lisboa", "verdict": "BUY",
             "first_seen_at": now - pd.Timedelta(days=10)},
            {"olx_id": "b", "is_active": True, "district": "Lisboa", "verdict": "BUY",
             "first_seen_at": now - pd.Timedelta(days=100)},
            {"olx_id": "c", "is_active": True, "district": "Lisboa", "verdict": "BUY",
             "first_seen_at": now - pd.Timedelta(days=200)},
        ])
        stages: dict = {}
        kept = bhd._pick_zone_deals(df, "all", None, 0, 120, stages)
        assert stages["fresh"] == 2
        assert set(kept["olx_id"]) == {"a", "b"}


class TestAHoleInTheDescriptionColumn:
    """A foreign corpus fills descriptions on some rows and not others.

    ``_format_deal`` already knows this hazard — its own ``_s`` helper says
    string fields off a pandas row can be float NaN — but the description is
    handled a few lines above that helper and went past it. The country blob
    build reaches this function one step after the valuations, so an unguarded
    NaN here is the same outage a day later.
    """

    def test_a_nan_description_becomes_empty_text(self):
        deal = bhd._format_deal(
            {"olx_id": "X", "title": "VW Golf", "brand": "VW", "model": "Golf",
             "description": float("nan")}, [])
        assert deal["description"] == ""
        assert deal["title"] == "VW Golf"

    def test_a_real_description_still_arrives(self):
        deal = bhd._format_deal(
            {"olx_id": "X", "title": "VW Golf", "brand": "VW", "model": "Golf",
             "description": "Scheckheft\r\ngepflegt"}, [])
        assert deal["description"] == "Scheckheft\ngepflegt"
