"""The two classified readers: what they take off a card, and what the advert adds.

Both are pinned against payloads shaped like the real ones rather than against
the live sites, so a failure here means the parser changed and not that a site
had a slow morning. What the tests care about is the boundary the rest of the
project relies on: values arrive in this project's Portuguese vocabulary, the
robots limits are enforced in code, and an advert fills gaps without overwriting
what the card already got right.
"""

from __future__ import annotations

import json

import pytest

from src.parser import kleinanzeigen_de as ka
from src.parser import paruvendu_fr as pv
from src.parser.market_card import merge_patch


def _german_card(price="16.600 € VB", km="160.581 km", ez="EZ 03/2016",
                 title="VW Sharan 2.0 TDI", before="") -> str:
    ld = json.dumps({"creditText": "Kleinanzeigen", "title": title,
                     "description": "gepflegt", "contentUrl": "https://img/x.jpg",
                     "representativeOfPage": False,
                     "@context": "https://schema.org", "@type": "ImageObject"})
    return (f'<article class="aditem" data-adid="3470578973">'
            f'<div data-href="/s-anzeige/vw-sharan/3470578973-216-3466">{ld}</div>'
            f'<div>20</div><div>13125 Pankow</div><h3>{title}</h3>'
            f'<p>{price}</p><p>{before}</p><span>{km}</span><span>{ez}</span>'
            f'</article>')


def _shown(**values) -> str:
    return "".join(f'<li class="addetailslist--detail">\n{label.replace("_", " ")}'
                   f'<span class="addetailslist--detail--value" >\n{value}</span></li>'
                   for label, value in values.items())


def _german_advert(shown=None, text="Scheckheft <br />gepflegt", title="VW Polo 1.0",
                   gallery=2, layout="old", **over) -> str:
    attrs = {
        "Aussenfarbe": "weiss", "Erstzulassungsjahr": "2018",
        "Erstzulassungsmonat": "10", "Leistung": "95", "Kraftstoffart": "diesel",
        "Fahrzeugtyp": "limousine", "Getriebe": "manuell", "Marke": "volkswagen",
        "Modell": "polo", "Kilometerstand": "150000", "Schadstoffklasse": "euro6",
        "Verkaeufer": "Privat", "Angebotstyp": "Angebot", "Fahrzeugzustand": "nein",
        "ExactPreis": "9900", "Anzahl_tueren": "4_5",
    }
    attrs.update(over)
    body = ", ".join(f'"{k}":"{v}"' for k, v in attrs.items())
    shown = shown if shown is not None else {
        "Kilometerstand": "142.300 km", "Erstzulassung": "Oktober 2018", "HU_bis": "Mai 2028"}
    address = "https://img.kleinanzeigen.de/api/v1/prod-ads/images/aa/"
    photos = "".join(f'<img src="{address}{i}?rule=$_59.AUTO"' + (
        f' data-imgsrc="{address}{i}?rule=$_59.AUTO">' if layout == "old" else ' alt="Polo">')
        for i in range(gallery))
    return (f'<html><h1 id="viewad-title">{title}</h1>{photos}<script>var p = {{{body}}};</script>'
            f'<ul>{_shown(**shown)}</ul>'
            f'<p id="viewad-description-text">{text}</p>'
            f'<img src="https://img.kleinanzeigen.de/api/v1/prod-ads/images/zz/9?rule=$_2.AUTO">'
            f'</html>')


class TestKleinanzeigenCard:

    def test_the_card_gives_price_mileage_and_registration(self):
        cards, meta = ka.parse_search(
            "<h1>1 - 25 von 137.110 Volkswagen Gebrauchtwagen</h1>" + _german_card(), "volkswagen")
        assert meta == {"cards": 1, "articles": 1, "total": 137110}
        card = cards[0]
        assert card.external_id == "3470578973"
        assert card.price_eur == 16600.0
        assert card.mileage_km == 160581
        assert (card.year, card.registration_month) == (2016, "03/2016")
        assert (card.zip_code, card.city, card.region) == ("13125", "Pankow", "Berlin")
        assert (card.country_code, card.photo_count) == ("DE", 20)
        assert card.extras["negotiable"] is True

    def test_a_figure_inside_the_headline_is_not_the_cars(self):
        """Sellers put the price when new and the tyre mileage in the headline."""
        card = ka.parse_search(_german_card(
            title="VW ID.7 | NP 77.310 € | Reifen 500 km | EZ 01/2020",
            price="49.900 €", km="39.640 km", ez="EZ 02/2025"), "volkswagen")[0][0]
        assert (card.price_eur, card.mileage_km, card.year) == (49900.0, 39640, 2025)

    def test_a_reduced_price_keeps_the_old_one_apart(self):
        card = ka.parse_search(_german_card(price="24.900 €", before="25.900 €"),
                               "volkswagen")[0][0]
        assert card.price_eur == 24900.0
        assert card.extras == {"price_before_eur": 25900}

    def test_the_card_does_not_guess_a_seller_or_a_model(self):
        card = ka.parse_search(_german_card(), "volkswagen")[0][0]
        assert card.seller_type is None
        assert (card.brand, card.model) == ("volkswagen", "")

    def test_a_page_with_no_cards_is_a_refusal_not_an_empty_make(self):
        with pytest.raises(ka.KleinanzeigenBlocked):
            ka.parse_search("<html>200 but empty</html>", "volkswagen")

    def test_the_make_is_the_sites_own_filter(self):
        assert ka.search_path("volkswagen") == "/s-autos/volkswagen/c216+autos.marke_s:volkswagen"
        assert ka.search_path("mercedes-benz", 3) == (
            "/s-autos/mercedes_benz/seite:3/c216+autos.marke_s:mercedes_benz")
        assert ka.search_path("ds-automobiles") == "/s-autos/ds/c216+autos.marke_s:ds"

    def test_robots_limits_are_enforced_in_code(self):
        assert ka.robots_allows("/s-autos/volkswagen/c216")
        assert ka.robots_allows("/s-autos/seite:5/c216")
        assert not ka.robots_allows("/s-autos/seite:6/c216")
        assert not ka.robots_allows("/s-autos/anbieter:privat/c216")
        with pytest.raises(ValueError):
            ka.search_path("volkswagen", 6)


class TestKleinanzeigenAdvert:

    def test_the_advert_supplies_what_the_card_has_no_room_for(self):
        patch = ka.parse_detail(_german_advert(text="Scheckheft <br />gepflegt. Hubraum: 1.598 ccm"))
        assert patch["fuel_type"] == "Diesel"
        assert patch["transmission"] == "Manual"
        assert patch["body_type"] == "Sedan"
        assert patch["color"] == "Branco"
        assert (patch["horsepower"], patch["engine_cc"], patch["doors"]) == (95, 1598, "4-5")
        assert patch["description"].startswith("Scheckheft\ngepflegt")
        assert patch["price_eur"] == 9900.0
        assert patch["version"] == "VW Polo 1.0"

    @pytest.mark.parametrize("raw, seller", [("Privat", "Particular"),
                                             ("Gewerblich", "Profissional")])
    def test_the_advert_says_who_is_selling(self, raw, seller):
        """robots.txt closes the seller filter of the search and not the advert."""
        assert ka.parse_detail(_german_advert(Verkaeufer=raw))["seller_type"] == seller

    def test_a_damaged_car_and_a_wanted_notice_are_told_apart(self):
        assert ka.parse_detail(_german_advert())["is_damaged"] is False
        assert ka.parse_detail(_german_advert(Fahrzeugzustand="ja"))["is_damaged"] is True
        assert ka.parse_detail(_german_advert(Angebotstyp="Gesuch"))["offer_type"] == "Gesuch"

    def test_the_list_people_read_beats_the_rounded_block(self):
        patch = ka.parse_detail(_german_advert())
        assert (patch["mileage_km"], patch["year"]) == (142300, 2018)
        assert patch["registration_month"] == "10/2018"
        assert patch["extras"]["mileage_bucket_km"] == 150000
        assert patch["extras"]["inspection_until"] == "Mai 2028"

    def test_a_rounded_mileage_is_never_passed_off_as_the_mileage(self):
        patch = ka.parse_detail(_german_advert(shown={}))
        assert "mileage_km" not in patch
        assert patch["extras"]["mileage_bucket_km"] == 150000

    @pytest.mark.parametrize("layout", ["old", "new"])
    def test_only_the_cars_own_photos_are_counted(self, layout):
        """The rest of the pictures on the page belong to similar cars."""
        patch = ka.parse_detail(_german_advert(gallery=3, layout=layout))
        assert patch["photo_count"] == len(set(patch["photo_urls"])) == 3
        assert patch["photo_urls"][0].endswith("/aa/0?rule=$_59.AUTO")

    def test_a_gallery_nobody_recognised_is_not_an_advert_without_photos(self):
        patch = ka.parse_detail(_german_advert(gallery=0))
        assert "photo_count" not in patch and "photo_urls" not in patch

    def test_a_private_sellers_phone_number_is_not_kept(self):
        patch = ka.parse_detail(_german_advert(text="Ruf an 0176/12345678", title="Polo 0176 12345678"))
        assert "12345678" not in patch["description"] + patch["version"]

    def test_it_corrects_the_make_and_the_model(self):
        patch = ka.parse_detail(_german_advert())
        assert (patch["brand"], patch["model"]) == ("Volkswagen", "Polo")
        assert ka.CORRECTS == ("brand", "model")

    def test_an_advert_with_no_attribute_block_is_a_refusal(self):
        with pytest.raises(ka.KleinanzeigenBlocked):
            ka.parse_detail("<html>blocked</html>")


CHIP = '<span class="text-xs text-grey-600 py-1 rounded-xl font-normal">{}</span>'


def _french_card(adid="1299029981", link=None, dealer=True, photos=9, price="10 490 &euro;",
                 model="scenic-iv", chips=("Année 2019", "135 000 km", "Essence",
                                           "Boîte automatique", "Monospace"),
                 title="RENAULT SCENIC IV 1.3 TCe 140 FAP EDC Intens", attrs="") -> str:
    href = f"https://www.paruvendu.fr/a/voiture-occasion/renault/{model}/{link or adid}A1KVVORESC4"
    count = f'<span class="text-sm font-bold">{photos}</span>' if photos else ""
    seller = '<a href="/x" title="Toutes les annonces de Simplici Car">Simplici</a>' if dealer else ""
    return (f'<div {attrs}class="blocAnnonce lazyload_bloc relative p-4" data-id="{adid}" data-cdp="">'
            f'<a href="{href}"><img src="data:image/png;base64,iVBO" /><script>'
            f"imageElement.src = 'https://img.paruvendu.fr/media_ext/{adid}.jpg';</script>{count}</a>"
            f'<div>\n{price}\n</div><a href="{href}"><h3 class="text-base">{title}</h3>'
            + CHIP.format('<img src="marker.svg"> Lagny-sur-Marne (77400)')
            + "".join(CHIP.format(chip) for chip in chips) + f"</a>{seller}</div>")


def _french_search(*cards, total="18 273") -> str:
    return f'<h1 id="liste-h1">{total} annonces</h1>' + "".join(cards)


def _french_advert(seller="AutoDealer", month="Juillet 2019", text="Toit panoramique", **over) -> str:
    vehicle = {
        "@type": "Vehicle", "name": "RENAULT Scenic IV", "model": "Scenic IV",
        "description": "resume", "color": "BLANC NACRE",
        "vehicleConfiguration": "Scenic TCe 140 FAP EDC Intens",
        "dateVehicleFirstRegistered": 2019, "emissionsCO2": "132.00", "numberOfDoors": "5",
        "vehicleSeatingCapacity": "5", "image": ["https://img/1.jpg", "https://img/2.jpg"],
        "vehicleEngine": {"enginePower": {"value": 140, "unitText": "ch"}},
        "mileageFromOdometer": {"value": 135000, "unitText": "km"},
        "offers": {"price": 10490, "seller": {"@type": seller, "name": "Simplici Car",
                                               "telephone": "0160319059"}},
        "additionalProperty": [
            {"propertyID": "bodyType", "value": "Monospace"},
            {"propertyID": "driveWheelConfiguration", "value": "Traction avant"},
            {"propertyID": "fuelType", "value": "Essence"},
            {"propertyID": "vehicleTransmission", "value": "Automatique"}],
    }
    vehicle.update(over)
    return (f'<script type="application/ld+json">{json.dumps(vehicle)}</script>'
            f'<ul><li><span class="uppercase">Année</span><br /><span class="x">\n{month}\n'
            f'<span>cote</span></span></li></ul>'
            f'<div class="t" id="txtAnnonceTrunc">{text}<br><br><div id="mes-ht">'
            f'<style type="text/css">.im13{{padding:0}}</style>Couleur</div></div>')


class TestParuVenduCard:

    def test_the_card_arrives_in_portuguese(self):
        cards, meta = pv.parse_search(_french_search(_french_card()), "renault")
        assert meta == {"cards": 1, "articles": 1, "total": 18273}
        card = cards[0]
        assert (card.external_id, card.country_code) == ("1299029981", "FR")
        assert (card.brand, card.model) == ("renault", "scenic iv")
        assert (card.price_eur, card.year, card.mileage_km) == (10490.0, 2019, 135000)
        assert (card.fuel_type, card.transmission, card.body_type) == (
            "Gasolina", "Automática", "Monovolume")
        assert (card.city, card.zip_code, card.region) == (
            "Lagny-sur-Marne", "77400", "Île-de-France")
        assert (card.photo_count, card.image_url) == (
            9, "https://img.paruvendu.fr/media_ext/1299029981.jpg")
        assert card.url.endswith("/renault/scenic-iv/1299029981A1KVVORESC4")

    def test_only_a_dealer_has_a_page_of_other_adverts(self):
        dealer, private = pv.parse_search(_french_search(
            _french_card(), _french_card("1299111956", dealer=False, photos=0)))[0]
        assert (dealer.seller_type, private.seller_type) == ("Profissional", "Particular")
        assert private.photo_count == 0

    def test_a_block_with_an_unusual_tag_does_not_lend_its_figures_to_a_neighbour(self):
        first, second = pv.parse_search(_french_search(
            _french_card(), _french_card("1299111956", attrs='id="annonce_6" ', price="4 200 &euro;",
                                         model="clio", chips=("Année 2011", "98 000 km"))))[0]
        assert (first.price_eur, first.year) == (10490.0, 2019)
        assert (second.price_eur, second.year, second.fuel_type) == (4200.0, 2011, None)

    def test_a_card_that_links_to_another_advert_is_refused(self):
        cards, meta = pv.parse_search(_french_search(_french_card(link="1111111111")))
        assert cards == [] and meta["articles"] == 1

    def test_a_monthly_rate_is_not_the_price(self):
        card = pv.parse_search(_french_search(_french_card(price="249 &euro; /mois")))[0][0]
        assert card.price_eur is None

    @pytest.mark.parametrize("title, power", [
        ("Renault Clio III (K85) 1.5 dCi 70ch Dynamique", 70),
        ("RENAULT CAPTUR 2021 - BLEU FONCE - Captur E-Tech 145 - 21B", 145),
        ("RENAULT ESPACE E-Tech Full Hybrid 200 TECHNO", 200),
        ("Renault Zoe R110 40KWH LOCATION CHARGE", 110),
        ("PEUGEOT 5008 II 1.2 PURETECH 130 S&S 6CV ALLURE", 130),
        ("BMW 320d 184 ch Edition Sport", 184),
        ("TOYOTA AYGO X 1.0 VVT-i 72 S-CVT Design", 72),
        ("RENAULT SCENIC 1.7 BluedCi 120 EDC Business", 120),
        ("PEUGEOT 2008 100 S&S BVM6 Style", 100),
        ("PEUGEOT 308 Hybrid 145 e-DCS6 GT", 145),
        ("Renault Austral mild hybrid 48V", None),
        ("Peugeot 308 1.6 HDi 90 000 km", None),
        ("Renault Clio 6 CV clim", None),
        ("500 (3) 24kWh", None),
        ("Audi A3 TDI 2015", None),
        ("Fiat Panda 1.2 multijet 4x4", None),
    ])
    def test_a_power_written_in_the_headline(self, title, power):
        card = pv.parse_search(_french_search(_french_card(title=title)))[0][0]
        assert card.horsepower == power

    def test_a_page_with_no_cards_is_a_refusal(self):
        with pytest.raises(pv.ParuVenduBlocked):
            pv.parse_search("<html>rien</html>", "renault")

    def test_five_pages_and_no_filters(self):
        assert pv.search_path("renault") == "/a/voiture-occasion/renault/"
        assert pv.search_path("mercedes-benz", 5) == "/a/voiture-occasion/mercedes/?p=5"
        assert pv.robots_allows(pv.search_path("ds-automobiles", 2))
        for closed in ("/a/voiture-occasion/renault/?tri=prix", "/a/geo/renault",
                       "/a/voiture-occasion/renault/?p=2&fulltext=clio"):
            assert not pv.robots_allows(closed)
        for bad in (0, 6):
            with pytest.raises(ValueError):
                pv.search_path("renault", bad)
        with pytest.raises(ValueError):
            pv.search_path("")


class TestParuVenduAdvert:

    def test_the_advert_adds_power_trim_colour_and_month(self):
        patch = pv.parse_detail(_french_advert())
        assert (patch["model"], patch["version"]) == ("Scenic IV", "Scenic TCe 140 FAP EDC Intens")
        assert (patch["horsepower"], patch["co2_g_km"], patch["seats"]) == (140, 132, 5)
        assert (patch["color"], patch["drive_type"], patch["doors"]) == ("Branco", "Dianteira", "4-5")
        assert (patch["year"], patch["registration_month"]) == (2019, "07/2019")
        assert (patch["price_eur"], patch["mileage_km"], patch["photo_count"]) == (10490, 135000, 2)

    def test_the_dealers_phone_is_left_on_the_site(self):
        patch = pv.parse_detail(_french_advert())
        assert (patch["seller_type"], patch["seller_displayed_as"]) == ("Profissional", "Simplici Car")
        assert "0160319059" not in json.dumps(patch)

    def test_a_private_advert_names_no_seller(self):
        patch = pv.parse_detail(_french_advert(seller="Person"))
        assert "seller_type" not in patch and "seller_displayed_as" not in patch

    def test_the_text_ends_where_the_sellers_words_end(self):
        """The site puts its own colour table and a stylesheet inside the same block."""
        patch = pv.parse_detail(_french_advert(text="Toit panoramique<br />Appelez le 06 12 34 56 78"))
        assert patch["description"] == "Toit panoramique\nAppelez le"
        assert patch["description_length"] == len(patch["description"])

    def test_a_power_in_another_unit_is_not_horsepower(self):
        patch = pv.parse_detail(_french_advert(vehicleConfiguration="Intens",
            vehicleEngine={"enginePower": {"value": 103, "unitText": "kW"}}))
        assert "horsepower" not in patch

    def test_an_empty_power_is_read_from_the_trim(self):
        patch = pv.parse_detail(_french_advert(vehicleEngine={}))
        assert patch["horsepower"] == 140

    def test_the_sites_own_power_beats_the_headline(self):
        row = pv.parse_search(_french_search(_french_card(title="Scenic 130 ch")))[0][0].as_row()
        assert row["horsepower"] == 130
        merge_patch(row, pv.parse_detail(_french_advert()), pv.CORRECTS)
        assert row["horsepower"] == 140

    def test_a_page_without_a_vehicle_is_a_refusal(self):
        with pytest.raises(pv.ParuVenduBlocked):
            pv.parse_detail("<html>annonce supprimee</html>")


class TestTheMerge:

    def test_a_german_advert_fills_gaps_without_overwriting_the_card(self):
        row = ka.parse_search(_german_card(), "volkswagen")[0][0].as_row()
        merge_patch(row, ka.parse_detail(_german_advert()), ka.CORRECTS)
        assert row["mileage_km"] == 160581
        assert row["brand"] == "Volkswagen" and row["model"] == "Polo"
        assert row["fuel_type"] == "Diesel"
        assert row["extras"]["negotiable"] is True
        assert row["extras"]["mileage_bucket_km"] == 150000

    def test_a_french_advert_corrects_the_model_the_link_only_hints_at(self):
        row = pv.parse_search(_french_search(_french_card()))[0][0].as_row()
        merge_patch(row, pv.parse_detail(_french_advert()), pv.CORRECTS)
        assert row["model"] == "Scenic IV"
        assert row["version"].startswith("RENAULT SCENIC IV 1.3 TCe 140")
        assert row["horsepower"] == 140 and row["photo_count"] == 9
