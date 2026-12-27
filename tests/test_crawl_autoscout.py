"""The weekly German crawl: which model-years it asks for, and what it takes down.

From 2026-09-17 to 2026-12-27 it read next to nothing and stayed green: it took a
Portuguese car seen that morning for a German reading, because both sides had
moved into one table. So the queue is pinned here, and so is the alarm.
"""

from __future__ import annotations

import time
from datetime import timedelta

import pytest

from scripts import crawl_autoscout
from src.models.listing import Listing, PriceSnapshot
from src.parser.autoscout import AutoScoutBlocked, DeListing
from src.storage.repository import _utcnow, get_import_listings_df

Y = time.gmtime().tm_year - 4


def _add(session, source, brand, model, year, n, *, read=0, stamped=True):
    """*n* cars on sale that were last read *read* days ago."""
    seen = _utcnow() - timedelta(days=read)
    rows = [Listing(olx_id=f"{source}:{brand}-{model}-{year}-{i}",
                    external_id=f"{brand}-{model}-{year}-{i}", url="https://example.test/x",
                    source=source, country_code="PT" if source == "olx" else "DE",
                    brand=brand, model=model, year=year, is_active=True,
                    first_seen_at=seen, last_seen_at=seen, last_scraped_at=seen)
            for i in range(n)]
    session.add_all(rows)
    session.flush()
    session.add_all(PriceSnapshot(listing_id=row.id, price_eur=9000) for row in rows)
    if not stamped:
        session.query(Listing).filter(Listing.id.in_([row.id for row in rows])).update(
            {Listing.last_scraped_at: None, Listing.last_seen_at: Listing.last_seen_at})
    session.commit()


class _Site:
    """AutoScout24 for one run: a model-year answers with cars, nothing, None or a refusal."""

    def __init__(self, answers):
        self.answers = answers
        self.asked: list[tuple] = []
        self.spent = 0

    def __call__(self, config):
        self.config = config
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def model_year(self, make, model, year, *, max_pages=1, body=None):
        self.spent += 1
        self.asked.append((model, year))
        answer = self.answers.get((model, year), self.answers.get(model, 1))
        if isinstance(answer, Exception):
            raise answer
        return answer if answer is None else [
            DeListing(external_id=f"new-{model}-{year}-{i}", url="https://example.test/n",
                      brand="x", model="x", year=year, price_eur=8000)
            for i in range(answer)]


@pytest.fixture
def run(db_session, monkeypatch):
    """Run the script against the test database, returning (exit code, the site)."""
    monkeypatch.setattr("src.storage.database.init_db", lambda url=None: None)
    monkeypatch.setattr("src.storage.database.get_session", lambda: db_session)

    def go(answers=None, *argv):
        site = _Site(answers or {})
        monkeypatch.setattr("src.parser.autoscout.AutoScoutClient", site)
        return crawl_autoscout.main(list(argv)), site

    return go


def _on_sale(session) -> set[str]:
    return {row.external_id for row in session.query(Listing)
            .filter(Listing.source == crawl_autoscout.SOURCE, Listing.is_active.is_(True))}


class TestTheQueue:
    def test_a_portuguese_or_nightly_car_seen_today_is_not_a_german_reading(self, db_session, run):
        _add(db_session, "olx", "BMW", "320", Y, 25)
        _add(db_session, "as24_de", "BMW", "320", Y, 5)
        _add(db_session, "autoscout24", "BMW", "320", Y, 12, read=30)
        code, site = run()
        assert site.asked == [("320", Y)] and code == 0

    def test_the_longest_unread_go_first_and_last_week_s_are_skipped(self, db_session, run):
        for back in range(5):
            _add(db_session, "olx", "BMW", "320", Y - back, 25 - back)
        _add(db_session, "autoscout24", "BMW", "320", Y, 3, read=10)
        _add(db_session, "autoscout24", "BMW", "320", Y - 1, 3, read=3)
        _add(db_session, "autoscout24", "BMW", "320", Y - 2, 3, read=20)
        _add(db_session, "autoscout24", "BMW", "320", Y - 3, 3, read=100, stamped=False)
        assert run()[1].asked == [("320", Y - 3), ("320", Y - 4), ("320", Y - 2), ("320", Y)]

    def test_a_model_that_has_german_cars_stays_past_the_cut(self, db_session, run):
        for brand, model, n in (("BMW", "320", 40), ("Seat", "Leon", 30),
                                ("Fiat", "Punto", 25), ("Mini", "Cabrio", 19)):
            _add(db_session, "olx", brand, model, Y, n)
        _add(db_session, "autoscout24", "Fiat", "Punto", Y, 3, read=30)
        _add(db_session, "autoscout24", "Mini", "Cabrio", Y, 3, read=30)
        assert run({}, "--models", "1")[1].asked == [("320", Y), ("punto", Y)]

    def test_an_unknown_model_costs_one_request_and_an_empty_year_only_itself(self, db_session, run):
        for back in range(3):
            _add(db_session, "olx", "Audi", "A3 Sportback", Y - back, 9)
            _add(db_session, "olx", "BMW", "320", Y - back, 8)
        _, site = run({"a3-sportback": None, ("320", Y): 0})
        assert site.asked == [("a3-sportback", Y), ("320", Y), ("320", Y - 1), ("320", Y - 2)]
        assert _on_sale(db_session) == {f"new-320-{Y - 1}-0", f"new-320-{Y - 2}-0"}


class TestTakingCarsOffSale:
    def test_an_old_car_goes_only_when_nobody_is_going_to_look_for_it(self, db_session, run):
        for back, n in enumerate((30, 25, 20)):
            _add(db_session, "olx", "BMW", "320", Y - back, n)
            _add(db_session, "autoscout24", "BMW", "320", Y - back, 1, read=100)
        _add(db_session, "autoscout24", "Fiat", "Tipo", Y, 1, read=100)
        _add(db_session, "autoscout24", "Fiat", "Panda", Y, 1, read=50)
        run({("320", Y - 1): 0}, "--budget", "2")
        assert _on_sale(db_session) == {
            f"new-320-{Y}-0", f"BMW-320-{Y - 2}-0", f"Fiat-Panda-{Y}-0"}

        gone = db_session.query(Listing).filter_by(external_id=f"Fiat-Tipo-{Y}-0").one()
        assert gone.deactivation_reason == "expired"
        assert gone.last_seen_at < _utcnow() - timedelta(days=99)

    @pytest.mark.parametrize("answer", [None, AutoScoutBlocked("429")])
    def test_cars_nobody_could_look_for_stay(self, db_session, run, answer):
        _add(db_session, "olx", "BMW", "320", Y, 25)
        _add(db_session, "autoscout24", "BMW", "320", Y, 1, read=100)
        run({"320": answer})
        assert _on_sale(db_session) == {f"BMW-320-{Y}-0"}


def test_a_note_on_a_row_is_not_a_reading(db_session, run):
    """Any update moves ``last_seen_at``, so none of this may rest on it alone."""
    _add(db_session, "olx", "BMW", "320", Y, 25)
    _add(db_session, "autoscout24", "BMW", "320", Y, 1, read=100)
    db_session.query(Listing).filter(Listing.source == "autoscout24").update(
        {Listing.photo_count: 4})
    db_session.commit()
    held = get_import_listings_df(db_session).iloc[0]
    assert held["read_at"] < held["last_seen_at"] - timedelta(days=99)
    assert run()[1].asked == [("320", Y)]
    assert _on_sale(db_session) == {f"new-320-{Y}-0"}


class TestTheAlarm:
    @pytest.mark.parametrize("answer, last_reading, code", [
        (1, 30, 0),
        (None, 10, 0),
        (None, 30, 1),
        (AutoScoutBlocked("403"), 10, 2),
        (AutoScoutBlocked("403"), 30, 1),
    ])
    def test_two_weeks_without_a_german_price_fail_the_run(self, db_session, run, capsys,
                                                           answer, last_reading, code):
        _add(db_session, "olx", "BMW", "320", Y, 25)
        _add(db_session, "autoscout24", "BMW", "320", Y, 1, read=last_reading)
        assert run({"320": answer})[0] == code
        assert ("::error::" in capsys.readouterr().out) == (code == 1)

    def test_a_dry_run_asks_for_nothing(self, db_session, run, capsys):
        _add(db_session, "olx", "BMW", "320", Y, 25)
        code, site = run({}, "--dry-run")
        assert (code, site.asked) == (0, [])
        assert f"/lst/bmw/320 re_{Y}" in capsys.readouterr().out
