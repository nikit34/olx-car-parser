"""One car, one page: the names two classifieds use, turned into AutoScout24's.

The labels below are real ones from the crawl state of the German and French
sites, cut down to the makes where a wrong pick is easy: a BMW series, a
Mercedes class, a Golf with six siblings, a Mini named after its engine.
"""

from __future__ import annotations

import pytest

from src.parser.model_vocabulary import ModelVocabulary

GERMAN = {
    "Volkswagen": ["Golf", "Golf Variant", "Golf GTI", "Golf R", "Golf Plus", "Golf Sportsvan",
                   "Passat", "Passat Variant", "up!", "e-up!", "Käfer", "T5", "T5 Multivan",
                   "T6 Transporter", "T-Roc", "Tiguan", "Tiguan Allspace", "ID.3"],
    "BMW": ["116", "118", "316", "318", "320", "330", "340", "M3", "M550", "550", "X5", "X5 M", "Z4"],
    "Mercedes-Benz": ["A 180", "A 45 AMG", "C 180", "C 220", "C 43 AMG", "E 350", "GLC 220",
                      "ML 350", "SLK", "SLK 200", "V", "V 250", "Vito"],
    "Audi": ["A3", "A4", "A4 allroad"],
    "Opel": ["Corsa", "Corsa-e", "Zafira", "Zafira Tourer"],
    "MINI": ["One", "Cooper", "Cooper S", "Cooper S Cabrio", "Cooper S Countryman",
             "Cooper D Countryman"],
    "Kia": ["Ceed / cee'd", "Ceed SW / cee'd SW"],
    "Fiat": ["500", "500C", "500X"],
    "Peugeot": ["208", "e-208"],
    "Land Rover": ["Range Rover Evoque", "Range Rover Sport"],
    "DS Automobiles": ["DS 3", "DS 3 Crossback", "DS 7 Crossback"],
}
FRENCH = {
    "Renault": ["Clio", "Scenic", "Grand Scenic", "Megane", "Megane E-Tech", "R 4", "R 19", "ZOE",
                "Kangoo"],
    "BMW": ["118", "318", "320"],
    "Mercedes-Benz": ["A 180", "C 220"],
    "Citroen": ["C3", "C3 Aircross"],
}


def _vocabulary(labels: dict[str, list[str]]) -> ModelVocabulary:
    return ModelVocabulary.from_pairs(
        (brand, model) for brand, models in labels.items() for model in models)


DE, FR = _vocabulary(GERMAN), _vocabulary(FRENCH)


@pytest.mark.parametrize("brand, model, headline, fuel, expected", [
    ("volkswagen", "golf", "VW Golf V 1.6", None, "Golf"),
    ("volkswagen", "golf", "VW Golf 7 Variant 1.6 TDI", None, "Golf Variant"),
    ("volkswagen", "golf", "VW Golf 2.0 TDI Variant Highline", None, "Golf Variant"),
    ("volkswagen", "golf", "VW Golf 7 GTI Performance", None, "Golf GTI"),
    ("volkswagen", "golf", "VW Golf 7 R 4Motion DSG", None, "Golf R"),
    ("volkswagen", "kaefer", "VW Käfer 1200", None, "Käfer"),
    ("volkswagen", "t5_multivan", "VW T5 Multivan", None, "T5 Multivan"),
    ("volkswagen", "transporter", "VW T6 Transporter 2.0 TDI", None, "T6 Transporter"),
    ("bmw", "3er", "BMW 320d Touring", None, "320"),
    ("bmw", "3er", "BMW M340i xDrive Touring", None, "340"),
    ("bmw", "3er", "BMW E46 330Ci Cabrio 231 PS", None, "330"),
    ("bmw", "x5", "BMW X5 M Paket 30d", None, "X5"),
    ("mercedes_benz", "c_klasse", "Mercedes C220 CDI T-Modell", None, "C 220"),
    ("mercedes_benz", "c_klasse", "Mercedes-Benz C-Klasse T 180 Avantgarde", None, "C 180"),
    ("mercedes_benz", "c_klasse", "Mercedes-AMG C 43 4Matic", None, "C 43 AMG"),
    ("mercedes_benz", "m_klasse", "Mercedes ML 350 CDI", None, "ML 350"),
    ("mercedes_benz", "v_klasse", "Mercedes V-Klasse Edition", None, "V"),
    ("audi", "a4", "Audi A4 Allroad quattro", None, "A4 allroad"),
    ("opel", "zafira", "Opel Zafira Tourer 2.0 CDTI", None, "Zafira Tourer"),
    ("mini", "countryman", "Mini Cooper S Countryman ALL4", None, "Cooper S Countryman"),
    ("kia", "cee_d", "Kia Ceed SW 1.6 CRDI", None, "Ceed SW / cee'd SW"),
    ("fiat", "500", "Fiat 500 C Cabrio", None, "500C"),
    ("land_rover", "evoque", "Range Rover Evoque", None, "Range Rover Evoque"),
    ("ds", "3_crossback", "DS 3 Crossback", None, "DS 3 Crossback"),
])
def test_a_german_car_lands_on_the_page_it_already_has(brand, model, headline, fuel, expected):
    assert DE.resolve(brand, model, headline, fuel)[1] == expected


@pytest.mark.parametrize("brand, model, headline, fuel, expected", [
    ("Renault", "Scenic IV", "Renault Scenic IV TCe 140", None, "Scenic"),
    ("Renault", "Grand Scenic IV", "Grand Scenic IV", None, "Grand Scenic"),
    ("Renault", "Megane IV Estate", "RENAULT MEGANE IV ESTATE Blue dCi", None, "Megane"),
    ("Renault", "R4", "Renault 4 GTL Clan", None, "R 4"),
    ("BMW", "Série 3", "BMW Serie 3 (F30) 320d 184ch M Sport", None, "320"),
    ("Mercedes", "Classe C", "Mercedes Classe C (W205) 220 d 170ch", None, "C 220"),
    ("Citroen", "C3 Aircross", "C3 Aircross PureTech", None, "C3 Aircross"),
])
def test_a_french_car_lands_on_the_page_it_already_has(brand, model, headline, fuel, expected):
    assert FR.resolve(brand, model, headline, fuel)[1] == expected


@pytest.mark.parametrize("brand, model, headline", [
    ("volkswagen", "golf", "VW Golf 7 R-Line 2.0 TDI"),
    ("volkswagen", "golf", "VW Golf 7 R Line 2.0 TDI"),
    ("volkswagen", "golf", "VW Golf GTI Look 1.4"),
    ("volkswagen", "golf", "VW Golf 4 R32"),
])
def test_a_trim_that_only_sounds_like_a_model_stays_the_plain_car(brand, model, headline):
    assert DE.resolve(brand, model, headline)[1] == "Golf"


@pytest.mark.parametrize("vocabulary, brand, model, headline, plain, electric", [
    (DE, "opel", "corsa", "Opel Corsa E 1.4 Turbo", "Corsa", "Corsa-e"),
    (DE, "peugeot", "208", "Peugeot e-208 GT", "208", "e-208"),
    (FR, "Renault", "Megane IV", "Renault Megane E-Tech Plug-in 160", "Megane", "Megane E-Tech"),
])
def test_the_electric_twin_needs_an_electric_car(vocabulary, brand, model, headline, plain,
                                                 electric):
    """"Corsa E" is a petrol generation and "Megane E-Tech Plug-in" a hybrid."""
    assert vocabulary.resolve(brand, model, headline, "Gasolina")[1] == plain
    assert vocabulary.resolve(brand, model, headline, "Eléctrico")[1] == electric


@pytest.mark.parametrize("brand, model, headline", [
    ("bmw", "3er", "BMW 3er Limousine E46"),
    ("bmw", "1er", "BMW 130 PS 1er"),
    ("mercedes_benz", "c_klasse", "Mercedes C Klasse Kombi TÜV neu"),
    ("volkswagen", "andere", "Tausche gegen Golf"),
    ("trabant", "601", "Trabant 601"),
])
def test_a_car_nobody_can_place_is_not_guessed(brand, model, headline):
    assert DE.resolve(brand, model, headline) is None


def test_other_is_read_from_the_start_of_the_headline_only():
    assert DE.resolve("volkswagen", "andere", "VW Golf 3 Europe")[1] == "Golf"


def test_the_make_comes_back_in_the_spelling_the_table_uses():
    assert DE.resolve("mercedes_benz", "vito", "Mercedes Vito 111 CDI") == ("Mercedes-Benz", "Vito")
    assert DE.resolve("vw", "golf", "Golf 1.6")[0] == "Volkswagen"


class TestWhereTheLabelsComeFrom:

    STATE = {
        "discovered": {"opel": {"label": "Opel", "models": [
            {"label": "Corsa", "slug": "corsa"}, {"label": "Ampera", "slug": "ampera"},
            {"label": "Astra", "slug": "astra"}]}},
        "inventory": {"opel/corsa": {"results": 13879}, "opel/ampera": {"results": 0}},
    }

    def test_a_model_the_site_has_no_cars_of_is_not_a_name(self):
        vocabulary = ModelVocabulary.from_state(self.STATE)
        assert len(vocabulary) == 2
        assert vocabulary.resolve("opel", "ampera", "Opel Ampera") is None
        assert vocabulary.resolve("opel", "astra", "Opel Astra") == ("Opel", "Astra")

    def test_an_empty_state_knows_nothing(self):
        assert len(ModelVocabulary.from_state({})) == 0

    def test_a_missing_name_in_the_table_is_skipped(self):
        assert len(ModelVocabulary.from_pairs([("Opel", None), (float("nan"), "Corsa"),
                                               ("Opel", "Corsa"), ("OPEL", "Corsa")])) == 1
