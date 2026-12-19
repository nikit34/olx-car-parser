"""Tests for the corpus-depth probe (scripts/corpus_depth.py)."""
from __future__ import annotations

import json

from scripts import corpus_depth as cd


HUB_DE = """
<h2>Modelle</h2>
<a class="mchip" href="/de/preis/mercedes-benz-atego">Mercedes-Benz Atego <span class="mut">· Median 26.983&#8239;€ · 371</span></a>
<a class="mchip" href="/de/preis/volkswagen-golf">Volkswagen Golf <span class="mut">· Median 15.985&#8239;€ · 156</span></a>
<a class="mchip" href="/de/preis/opel-corsa">Opel Corsa <span class="mut">· Median 7.950&#8239;€ · 1&#8239;146</span></a>
<a class="mchip" href="/de/preis/volkswagen-golf">Volkswagen Golf <span class="mut">· Median 15.985&#8239;€ · 156</span></a>
<a href="/de/regionen/bayern">Bayern</a>
<a class="mchip" href="/pt/preco/renault-clio">Renault Clio <span class="mut">· Mediana 8.990&#8239;€ · 389</span></a>
"""


class TestParseHub:
    def test_reads_slug_label_and_sample_size(self):
        rows = cd.parse_hub(HUB_DE, "de")
        assert [r["slug"] for r in rows] == ["opel-corsa", "mercedes-benz-atego", "volkswagen-golf"]
        assert rows[0]["n"] == 1146
        assert rows[1]["label"] == "Mercedes-Benz Atego"

    def test_a_model_listed_twice_is_counted_once(self):
        rows = cd.parse_hub(HUB_DE, "de")
        assert [r["slug"] for r in rows].count("volkswagen-golf") == 1

    def test_another_locale_on_the_same_page_is_not_picked_up(self):
        """Хаб несет ссылки на соседние рынки, и смешивать корпуса нельзя."""
        assert all(r["slug"] != "renault-clio" for r in cd.parse_hub(HUB_DE, "de"))

    def test_links_that_are_not_model_pages_are_skipped(self):
        assert all("bayern" not in r["slug"] for r in cd.parse_hub(HUB_DE, "de"))

    def test_a_hub_whose_markup_changed_yields_nothing_rather_than_guesses(self):
        assert cd.parse_hub("<a href='/de/preis/golf'>Golf</a>", "de") == []


class TestHubUrl:
    def test_each_locale_has_its_own_hub_word(self):
        assert cd.hub_url("de").endswith("/de/preise")
        assert cd.hub_url("fr").endswith("/fr/prix")
        assert cd.hub_url("it").endswith("/it/prezzi")
        assert cd.hub_url("pt").endswith("/pt/precos")

    def test_an_unknown_locale_stops_the_run(self):
        try:
            cd.hub_url("es")
        except SystemExit as e:
            assert "es" in str(e)
        else:
            raise AssertionError("неизвестная локаль прошла молча")


class TestSummarise:
    def test_counts_models_listings_and_the_middle(self):
        rows = [{"slug": "a", "n": 10}, {"slug": "b", "n": 20}, {"slug": "c", "n": 300}]
        s = cd.summarise(rows)
        assert s["models"] == 3 and s["listings"] == 330
        assert s["median"] == 20
        assert s["deepest"] == "a" and s["deepest_n"] == 10

    def test_the_thresholds_count_models_not_listings(self):
        rows = [{"slug": "a", "n": 59}, {"slug": "b", "n": 60}, {"slug": "c", "n": 150}]
        s = cd.summarise(rows)
        assert s["at_least_60"] == 2 and s["at_least_150"] == 1

    def test_an_empty_corpus_does_not_divide_by_zero(self):
        s = cd.summarise([])
        assert s["models"] == 0 and s["median"] == 0 and s["deepest"] is None


class TestCompare:
    OLD = {"taken_at": "2026-12-19", "locale": "de",
           "summary": cd.summarise([{"slug": "golf", "n": 156}, {"slug": "atego", "n": 371},
                                    {"slug": "polo", "n": 153}, {"slug": "weg", "n": 40}]),
           "models": [{"slug": "atego", "n": 371}, {"slug": "golf", "n": 156},
                      {"slug": "polo", "n": 153}, {"slug": "weg", "n": 40}]}
    NEW = {"taken_at": "2026-12-24", "locale": "de",
           "summary": cd.summarise([{"slug": "golf", "n": 600}, {"slug": "atego", "n": 371},
                                    {"slug": "polo", "n": 153}, {"slug": "neu", "n": 90}]),
           "models": [{"slug": "golf", "n": 600}, {"slug": "atego", "n": 371},
                      {"slug": "polo", "n": 153}, {"slug": "neu", "n": 90}]}

    def test_names_how_many_grew_and_fell(self):
        out = cd.render_compare(self.OLD, self.NEW)
        assert "выросли 1" in out and "упали 0" in out

    def test_models_that_left_and_arrived_are_both_named(self):
        out = cd.render_compare(self.OLD, self.NEW)
        assert "ушли из корпуса (1): weg" in out
        assert "появились (1): neu" in out

    def test_a_watched_model_shows_its_depth_and_its_place(self):
        out = cd.render_compare(self.OLD, self.NEW, ["golf"])
        assert "golf: 156 -> 600 объявлений, место 2 -> 1" in out

    def test_a_watched_model_absent_from_both_is_said_so_not_crashed(self):
        assert "нет ни в одном замере" in cd.render_compare(self.OLD, self.NEW, ["skoda-octavia"])


class TestStoredSnapshots:
    def test_the_december_snapshots_match_their_own_summaries(self):
        for locale in ("de", "fr", "it", "pt"):
            path = cd.snapshot_path(locale, "2026-12-19")
            assert path.exists(), f"замер {locale} пропал, сравнивать будет не с чем"
            doc = json.loads(path.read_text(encoding="utf-8"))
            assert doc["summary"] == cd.summarise(doc["models"]), locale

    def test_the_german_snapshot_holds_the_skew_it_was_taken_for(self):
        """Грузовик впереди Golf, и узкий разброс глубины - это и есть замер «до»."""
        doc = json.loads(cd.snapshot_path("de", "2026-12-19").read_text(encoding="utf-8"))
        assert doc["summary"]["deepest"] == "mercedes-benz-atego"
        assert doc["summary"]["median"] < 60
