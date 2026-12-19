"""Tests for the ChatGPT citation probe (scripts/chatgpt_citation.py)."""
from __future__ import annotations

import json

from scripts import chatgpt_citation as cc


REAL_ANSWER_WITHOUT_US = (
    "Ein gebrauchter Audi A4 Avant Benziner (TFSI) kostet in Deutschland je nach Baujahr "
    "ungefähr zwischen 5.000 und 35.000 €. Aktuelle Angebote in Deutschland: Auf mobile.de "
    "finden sich derzeit unter anderem folgende Fahrzeuge (Stand: 19. Dezember 2026)."
)

REAL_ANSWER_WITH_US = (
    "In Sachsen liegen die Preise rund 8 % unter Bayern. Laut Carsbuyer liegt der Median "
    "bei 11.900 €, mobile.de und AutoScout24 zeigen ein ähnliches Bild."
)

RIVALS = ["mobile.de", "autoscout24", "autouncle", "adac", "kleinanzeigen"]


class TestClassify:
    def test_absent_site_is_not_counted(self):
        got = cc.classify(REAL_ANSWER_WITHOUT_US, "carsbuyer", RIVALS)
        assert got["cited"] is False
        assert got["rivals"] == ["mobile.de"]

    def test_site_is_found_whatever_the_case(self):
        got = cc.classify(REAL_ANSWER_WITH_US, "carsbuyer", RIVALS)
        assert got["cited"] is True
        assert got["rivals"] == ["mobile.de", "autoscout24"]

    def test_empty_answer_counts_as_not_cited(self):
        assert cc.classify("", "carsbuyer", RIVALS) == {"cited": False, "rivals": []}

    def test_a_dot_in_a_rival_name_is_not_a_wildcard(self):
        assert cc.classify("mobileXde ist nicht gemeint", "carsbuyer", RIVALS)["rivals"] == []


class TestTally:
    def test_counts_split_by_question_kind(self):
        got = cc.tally([
            {"kind": "region", "cited": True},
            {"kind": "region", "cited": False},
            {"kind": "model_price", "cited": False},
        ])
        assert got["cited"] == 1 and got["total"] == 3
        assert got["by_kind"]["region"] == {"cited": 1, "total": 2}
        assert got["by_kind"]["model_price"] == {"cited": 0, "total": 1}


class TestCompare:
    @staticmethod
    def _snap(when, pairs):
        results = [{"id": i, "kind": "model_price", "cited": c} for i, c in pairs]
        return {"taken_at": when, "locale": "de", "summary": cc.tally(results), "results": results}

    def test_a_question_that_started_being_cited_is_named(self):
        old = self._snap("2026-12-19", [("a", False), ("b", False)])
        new = self._snap("2027-01-16", [("a", True), ("b", False)])
        out = cc.render_compare(old, new)
        assert "появился" in out and "a" in out
        assert "сдвигов нет" not in out

    def test_no_movement_is_said_plainly(self):
        snap = self._snap("2026-12-19", [("a", False)])
        assert "сдвигов нет" in cc.render_compare(snap, snap)

    def test_a_changed_question_list_is_flagged_as_not_comparable(self):
        old = self._snap("2026-12-19", [("a", False), ("b", False)])
        new = self._snap("2027-01-16", [("a", False), ("c", False)])
        out = cc.render_compare(old, new)
        assert "сравнимы только частично" in out


class TestStoredBaseline:
    """Снимок на диске правится руками, поэтому его сводка проверяется отдельно."""

    def test_the_december_baseline_matches_its_own_results(self):
        path = cc.snapshot_path("de", "2026-12-19")
        assert path.exists(), "базовый замер пропал, сравнивать 16.01 будет не с чем"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["summary"] == cc.tally(doc["results"])
        assert doc["summary"]["cited"] == 2 and doc["summary"]["total"] == 12
        assert doc["summary"]["by_kind"]["model_price"] == {"cited": 0, "total": 6}

    def test_the_baseline_asks_exactly_what_the_config_asks(self):
        doc = json.loads(cc.snapshot_path("de", "2026-12-19").read_text(encoding="utf-8"))
        want = {q["id"] for q in cc.questions_for(cc.load_config(), "de")}
        assert {r["id"] for r in doc["results"]} == want
