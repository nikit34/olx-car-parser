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
    "Gebrauchtwagen sind in Sachsen im Schnitt spürbar günstiger als in Bayern, die Differenz "
    "liegt je nach Fahrzeugklasse bei etwa 5 bis 10 Prozent. Laut Carsbuyer liegt der Median der "
    "verlangten Preise in Sachsen bei rund 11.900 €, in Bayern bei rund 13.100 €. Ein Teil des "
    "Unterschieds erklärt sich durch die Kaufkraft, ein Teil durch das Angebot: in Bayern stehen "
    "mehr jüngere Fahrzeuge und mehr Premiummodelle in den Inseraten. Auf mobile.de und "
    "AutoScout24 zeigt sich dasselbe Bild, wobei die Spanne innerhalb eines Bundeslandes größer "
    "ist als die Differenz zwischen den beiden Ländern."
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


class TestChatUrl:
    def test_the_temporary_chat_flag_is_in_the_url(self):
        """Без него память аккаунта подмешивается в ответ и замеры несравнимы."""
        assert "temporary-chat=true" in cc.chat_url("Was kostet ein BMW?")

    def test_the_question_is_escaped(self):
        assert "%3F" in cc.chat_url("Was kostet ein BMW?")


class TestIngest:
    @staticmethod
    def _any_id():
        """Берем вопрос из конфига, чтобы правка списка не ломала эти проверки."""
        return cc.questions_for(cc.load_config(), "de")[0]["id"]

    @staticmethod
    def _answers(**over):
        base = {q["id"]: REAL_ANSWER_WITHOUT_US for q in cc.questions_for(cc.load_config(), "de")}
        base.update(over)
        return [{"id": i, "answer": a} for i, a in base.items()]

    @staticmethod
    def _found(**over):
        base = {q["id"]: ["mobile.de"] for q in cc.questions_for(cc.load_config(), "de")}
        base.update(over)
        return [{"id": i, "chars": 2300, "found": f} for i, f in base.items()]

    def test_browser_findings_are_accepted_and_classified(self):
        got = cc.ingest(cc.load_config(), "de",
                        self._found(**{"sachsen-vs-bayern": ["carsbuyer", "mobile.de"]}))
        assert cc.tally(got)["cited"] == 1
        hit = next(r for r in got if r["id"] == "sachsen-vs-bayern")
        assert hit["cited"] is True and hit["rivals"] == ["mobile.de"]

    def test_a_name_outside_the_config_stops_the_measurement(self):
        """Значит браузер сканировал другим списком, и замеры несравнимы."""
        try:
            cc.ingest(cc.load_config(), "de", self._found(**{self._any_id(): ["spritmonitor.de"]}))
        except SystemExit as e:
            assert "не из конфига" in str(e) and "spritmonitor.de" in str(e)
        else:
            raise AssertionError("чужой список прошел молча")

    def test_a_short_answer_stops_the_measurement_in_the_browser_shape_too(self):
        bad = self._found()
        bad[0] = {**bad[0], "chars": 40}
        try:
            cc.ingest(cc.load_config(), "de", bad)
        except SystemExit as e:
            assert "обрывок" in str(e)
        else:
            raise AssertionError("обрезанный ответ прошел молча")

    def test_the_browser_snippet_carries_the_config_names(self):
        snippet = cc.scan_snippet(cc.load_config())
        assert '"carsbuyer"' in snippet and '"mobile.de"' in snippet
        assert "toLowerCase" in snippet

    def test_classifies_every_answer_and_keeps_the_config_order(self):
        got = cc.ingest(cc.load_config(), "de", self._answers(**{"sachsen-vs-bayern": REAL_ANSWER_WITH_US}))
        want = [q["id"] for q in cc.questions_for(cc.load_config(), "de")]
        assert [r["id"] for r in got] == want
        assert cc.tally(got)["cited"] == 1

    def test_a_missing_answer_stops_the_measurement(self):
        dropped = self._any_id()
        answers = [a for a in self._answers() if a["id"] != dropped]
        try:
            cc.ingest(cc.load_config(), "de", answers)
        except SystemExit as e:
            assert dropped in str(e) and "несравним" in str(e)
        else:
            raise AssertionError("пропущенный ответ прошел молча")

    def test_a_truncated_answer_stops_the_measurement(self):
        try:
            cc.ingest(cc.load_config(), "de", self._answers(**{self._any_id(): "Ein BMW kostet"}))
        except SystemExit as e:
            assert "обрывок" in str(e)
        else:
            raise AssertionError("обрезанный ответ прошел молча")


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

    def test_the_latest_snapshot_asks_exactly_what_the_config_asks(self):
        """Иначе 16.01 сравнит новый список вопросов со старым замером."""
        snaps = cc.load_snapshots("de")
        assert snaps, "замеров по немецкой локали нет"
        want = {q["id"] for q in cc.questions_for(cc.load_config(), "de")}
        assert {r["id"] for r in snaps[-1]["results"]} == want

    def test_every_snapshot_is_consistent_with_its_own_summary(self):
        for snap in cc.load_snapshots("de"):
            assert snap["summary"] == cc.tally(snap["results"]), snap["taken_at"]


class TestCoverage:
    CFG = {"host": "carsbuyer.org"}

    def test_a_question_without_a_page_is_not_called_missing(self):
        rows = cc.coverage(self.CFG, [{"id": "r", "kind": "region"}],
                           fetcher=lambda url: (_ for _ in ()).throw(AssertionError("не ходить в сеть")))
        assert rows == [{"id": "r", "kind": "region", "page": None, "status": None, "sample": None}]
        assert "все страницы на месте" in cc.render_coverage(rows)

    def test_a_dead_page_under_a_question_is_counted(self):
        rows = cc.coverage(self.CFG, [{"id": "m", "kind": "model_price", "page": "/de/preis/weg"}],
                           fetcher=lambda url: (404, None))
        assert rows[0]["status"] == 404
        out = cc.render_coverage(rows)
        assert "HTTP 404" in out and "вопросов без опоры: 1" in out

    def test_a_thin_sample_is_called_thin(self):
        rows = cc.coverage(self.CFG, [{"id": "m", "kind": "model_price", "page": "/de/preis/audi-a3"}],
                           fetcher=lambda url: (200, {"sample_size": 22}))
        assert "это мало" in cc.render_coverage(rows)
        assert "вопросов без опоры: 1" in cc.render_coverage(rows)

    def test_a_thick_sample_passes(self):
        rows = cc.coverage(self.CFG, [{"id": "m", "kind": "model_price", "page": "/de/preis/volkswagen-golf"}],
                           fetcher=lambda url: (200, {"sample_size": 156}))
        assert "все страницы на месте" in cc.render_coverage(rows)

    def test_the_page_url_is_the_json_twin(self):
        assert cc.page_url(self.CFG, "/de/preis/volkswagen-golf") == \
            "https://carsbuyer.org/de/preis/volkswagen-golf.json"


class TestConfigShape:
    def test_every_model_question_names_the_page_it_leans_on(self):
        cfg = cc.load_config()
        for q in cc.questions_for(cfg, "de"):
            if q["kind"] in ("model_price", "depreciation"):
                assert q.get("page"), f"{q['id']} опирается на модель, но страница не названа"

    def test_the_list_is_split_between_models_inside_and_outside_the_sitemap(self):
        """Иначе замер не отличит «нас не цитируют» от «этой модели нет в карте»."""
        cfg = cc.load_config()
        in_map = {"/de/preis/volkswagen-passat-variant", "/de/preis/bmw-320", "/de/preis/ford-fiesta"}
        out_map = {"/de/preis/volkswagen-golf", "/de/preis/volkswagen-polo", "/de/preis/opel-corsa"}
        pages = {q.get("page") for q in cc.questions_for(cfg, "de") if q["kind"] == "model_price"}
        assert pages == in_map | out_map


class TestLocaleRivals:
    def test_a_locale_without_its_own_list_scans_with_the_shared_one(self):
        cfg = cc.load_config()
        assert cc.rivals_for(cfg, "de") == cfg["rivals"]
        assert cc.scan_snippet(cfg, "de") == cc.scan_snippet(cfg)

    def test_the_portuguese_snippet_scans_portuguese_names(self):
        snippet = cc.scan_snippet(cc.load_config(), "pt")
        assert "custojusto" in snippet and "mobile.de" not in snippet

    def test_a_german_name_in_portuguese_findings_stops_the_measurement(self):
        cfg = cc.load_config()
        ids = [q["id"] for q in cc.questions_for(cfg, "pt")]
        found = [{"id": i, "chars": 1500, "found": []} for i in ids]
        found[0]["found"] = ["mobile.de"]
        try:
            cc.ingest(cfg, "pt", found)
        except SystemExit as err:
            assert "не из конфига" in str(err)
        else:
            raise AssertionError("немецкое имя в португальском замере прошло")

    def test_portuguese_findings_are_classified_with_portuguese_names(self):
        cfg = cc.load_config()
        ids = [q["id"] for q in cc.questions_for(cfg, "pt")]
        found = [{"id": i, "chars": 1500, "found": []} for i in ids]
        found[0]["found"] = ["Carsbuyer", "custojusto", "standvirtual"]
        got = cc.ingest(cfg, "pt", found)
        assert got[0]["cited"] is True
        assert got[0]["rivals"] == ["standvirtual", "custojusto"]


class TestPortugueseBaseline:
    def test_both_runs_before_the_letters_are_on_disk_and_consistent(self):
        for when in ("2026-12-19", "2026-12-19b"):
            path = cc.snapshot_path("pt", when)
            assert path.exists(), f"замер {when} пропал, письма 21.12 сравнивать будет не с чем"
            doc = json.loads(path.read_text(encoding="utf-8"))
            assert doc["summary"] == cc.tally(doc["results"])
            assert doc["summary"]["by_kind"]["perda_total"] == {"cited": 0, "total": 3}

    def test_the_latest_snapshot_asks_exactly_what_the_config_asks(self):
        snaps = cc.load_snapshots("pt")
        want = {q["id"] for q in cc.questions_for(cc.load_config(), "pt")}
        assert {r["id"] for r in snaps[-1]["results"]} == want
