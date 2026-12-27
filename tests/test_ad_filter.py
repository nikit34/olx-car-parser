"""What a classified carries that is not a car at its market price.

Every phrase here was read on Kleinanzeigen or ParuVendu, or is the honest
sentence it is easily confused with: "kein Motorschaden" next to
"Motorschaden", a dealer who buys wrecks next to a wreck.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.parser.ad_filter import unsellable, without_contacts

PRIVATE, DEALER = "Particular", "Profissional"


def _verdict(code, title, description="", seller=PRIVATE, price=4500, year=2015, km=150_000):
    return unsellable(code, title, description, seller_type=seller, price_eur=price, year=year,
                      mileage_km=km, today=date(2026, 12, 27))


@pytest.mark.parametrize("code, title, description", [
    ("DE", "VW Golf 6 1.4 Motorschaden", ""),
    ("DE", "VW Golf 6", "Der Motor ist defekt, Rest top"),
    ("DE", "VW Golf 6", "springt nicht an"),
    ("DE", "VW Golf 6", "Nur für Bastler oder Export"),
    ("DE", "VW Golf ohne Motor", ""),
    ("DE", "Audi A4", "Hagelschaden am Dach"),
    ("DE", "Audi A4", "Batterie ohne Memory. Unfallwagen repariert"),
    ("FR", "Renault Clio pour pièces", ""),
    ("FR", "Renault Clio", "véhicule accidenté avant gauche"),
    ("FR", "Renault Clio", "Moteur HS"),
    ("FR", "Renault Clio", "joint de culasse à refaire"),
])
def test_a_wreck_is_turned_away(code, title, description):
    assert _verdict(code, title, description) == "damaged"


@pytest.mark.parametrize("code, title, description", [
    ("DE", "VW Golf 6 kein Motorschaden", ""),
    ("DE", "VW Golf 6", "Kein Unfallwagen, Scheckheft"),
    ("DE", "VW Golf 6", "Das Auto ist nie ein Unfallwagen gewesen"),
    ("DE", "VW Golf 6", "Kein Bastlerfahrzeug!"),
    ("DE", "VW Golf", "läuft ohne Motor und Getriebeprobleme"),
    ("DE", "Audi A4", "ohne Unfall, ohne Rost, ohne Motorschaden"),
    ("DE", "Audi A4", "Verkaufe mein Auto weil ich ein neues gekauft habe"),
    ("DE", "Golf 4 wird verkauft", ""),
    ("DE", "Verkauft wird ein Golf", ""),
    ("DE", "Audi A4 Leasingrückläufer", ""),
    ("FR", "Renault Clio", "jamais accidentée, entretien Renault"),
    ("FR", "Renault Clio", "véhicule non accidenté"),
    ("FR", "Renault Clio", "joint de culasse refait à neuf"),
    ("FR", "Renault Clio", "kit distribution remplacé, pas de panne"),
    ("FR", "Vendue en l'état Clio", ""),
])
def test_a_sound_car_described_in_the_same_words_stays(code, title, description):
    assert _verdict(code, title, description) is None


def test_a_dealers_boilerplate_says_nothing_about_the_car():
    """Dealers end every advert with an offer to buy cars "auch mit Motorschaden"."""
    text = "Wir kaufen auch mit Motorschaden"
    assert _verdict("DE", "VW Golf 6", text, seller=DEALER) is None
    assert _verdict("DE", "VW Golf 6 an Bastler", "", seller=DEALER) == "damaged"


@pytest.mark.parametrize("code, title, price, reason", [
    ("DE", "Suche VW Golf", 4000, "wanted"),
    ("FR", "Recherche Renault Clio", 4900, "wanted"),
    ("DE", "Leasingübernahme Audi A4", 4000, "lease"),
    ("DE", "Audi A4 Leasing 249", 1249, "lease"),
    ("FR", "Reprise LOA Peugeot 208", 4900, "lease"),
    ("DE", "Reserviert • VW Polo", 4500, "sold"),
    ("FR", "VENDU Clio", 4500, "sold"),
    ("DE", "Audi A4", 1, "placeholder price"),
    ("FR", "Renault Clio", None, "no price"),
])
def test_an_advert_that_is_not_an_offer(code, title, price, reason):
    assert _verdict(code, title, price=price) == reason


@pytest.mark.parametrize("year, km, reason", [
    (2004, 166, "implausible mileage"),
    (2010, 2_500_000, "implausible mileage"),
    (2026, 10, "implausible mileage"),
    (None, 90_000, "no year or mileage"),
    (2015, None, "no year or mileage"),
    (2004, 166_214, None),
    (2025, 14_573, None),
])
def test_an_odometer_typed_in_thousands_is_not_a_bargain(year, km, reason):
    assert _verdict("DE", "VW Golf", year=year, km=km) == reason


def test_a_language_nobody_wrote_rules_for_is_left_alone():
    assert _verdict("IT", "Fiat Panda incidentata") is None


class TestContacts:

    @pytest.mark.parametrize("text, left", [
        ("Ruf an 0176/12345678 danke", "Ruf an  danke"),
        ("Tel: (+49) 0179 86 144 69.", "Tel: ."),
        ("Büro 0351 / 4567890", "Büro "),
        ("06 12 34 56 78", ""),
        ("+33 6 12 34 56 78", ""),
        ("mail an verkauf@example.com bitte", "mail an  bitte"),
    ])
    def test_a_private_sellers_number_is_not_stored(self, text, left):
        assert without_contacts(text) == left

    @pytest.mark.parametrize("text", [
        "TÜV 03/2027 160.581 km 2.0 TDI",
        "EZ 09/2016 145000 km 4.500 Euro",
        "2015 120 000 km 10 490 €",
        "Scheckheft 01.2019 bei 85.000 km",
        "1.6 TDI 2011 144000",
    ])
    def test_the_figures_of_a_car_are_not_phone_numbers(self, text):
        assert without_contacts(text) == text
