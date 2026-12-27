"""ParuVendu, the general classified of the French market that lets a robot in.

Leboncoin and La Centrale hold more cars and refuse every automated reader, so
ParuVendu is where the private half of the French market can be seen at all.
A search card already names the fuel, the gearbox, the body, the postcode and
whether a dealer stands behind it; the advert adds the power, the trim, the
colour, the doors, the month of registration and the seller's text.

robots.txt leaves ``/a/voiture-occasion/`` and ``?p=`` open and closes the
sorted, filtered and map variants of the same pages, which ``robots_allows``
repeats. The site links five pages of a search and answers 404 further down,
so what a pass holds is a refreshing sample: a car that is missing from it was
not necessarily sold.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import unicodedata

from src.parser.ad_filter import without_contacts
from src.parser.market_card import MarketCard
from src.parser.regions import region_for

SOURCE = "pv_fr"
COUNTRY = "FR"
HOST = "www.paruvendu.fr"
BASE_URL = f"https://{HOST}"
USER_AGENT = ("Mozilla/5.0 (compatible; CarsbuyerBot/1.0; "
              "+https://carsbuyer.org/pt/sobre)")
ACCEPT_LANGUAGE = "fr-FR,fr;q=0.9"
DELAY_MIN = 3.0
DELAY_MAX = 6.0
TIMEOUT = 30.0
SEARCH_PATH = "/a/voiture-occasion"
MAX_PAGE = 5
CORRECTS: tuple[str, ...] = ("model", "registration_month", "horsepower")
SLUGS = {"mercedes-benz": "mercedes", "ds-automobiles": "ds"}

_BLOCK_RE = re.compile(r'class="[^"]*\bblocAnnonce\b[^"]*"\s+data-id="(\d+)"')
_HREF_RE = re.compile(
    r'href="(?:https://www\.paruvendu\.fr)?(/a/voiture-occasion/([^/"]+)/([^/"]+)/(\d+)[^/"]*)"')
_HEADLINE_RE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S)
_CHIP_RE = re.compile(r'<span class="text-xs text-grey-600[^"]*">(.*?)</span>', re.S)
_PRICE_RE = re.compile(r">\s*(\d[\d\s\xa0\u202f]*)(?:&euro;|€)(?!\s*/)")
_PLACE_RE = re.compile(r"^(.*?)\s*\((\d{5})\)$")
_PHOTOS_RE = re.compile(r'<span class="text-sm font-bold">\s*(\d+)\s*</span>')
_IMAGE_RE = re.compile(r"""(?:<img\s+src="|imageElement\.src = ')(https://img\.paruvendu\.fr/media_ext/[^"']+)""")
_DEALER_RE = re.compile(r'title="Toutes les annonces de ([^"]+)"')
_TOTAL_RE = re.compile(r'id="liste-h1"[^>]*>\s*([\d\s\xa0\u202f]+)\s*annonces?')
_LD_RE = re.compile(r'<script type="application/ld\+json">(.*?)</script>', re.S)
_FIELD_RE = re.compile(
    r'<span class="uppercase">([^<]+)</span>\s*<br\s*/?>\s*<span[^>]*>(.*?)</li>', re.S)
_STATED_POWER_RE = re.compile(r"(?<![\d.,])(\d{2,3}) ?(?:ch|cv|chevaux|s&s)(?![a-z])", re.I)
_ENGINE_POWER_RE = re.compile(
    r"(?<![a-z])(?:(?:blue ?)?dci|hybride?|tce|sce|e-?hdi|bluehdi|hdi|puretech|thp|vti|tdi|tsi|tfsi|tgi|e-?tech"
    r"(?: hybride| full hybrid| plug-in)?|e-?hybrid|tdci|ecoboost|ecoblue|vvt-?i|crdi|t-?gdi|gdi|"
    r"cdti|jtdm?|multijet|dig-t|skyactiv-?[dg]?|r(?=\d{2,3}\b)) ?(\d{2,3})(?![\d.,]| ?(?:\d{3}\b|km|kwh|v\b|%|€|x\d))",
    re.I)
_POWER = (40, 800)
_TEXT_RE = re.compile(r'id="txtAnnonceTrunc"[^>]*>(.*?)</?div', re.S)

_BLOCKED = (
    re.compile(r"[?&](?:tri|pagv|d|mobile|partenaire|utm_medium|ajax|fulltext|iframe)="),
    re.compile(r"^/auto-moto/(?:listefo|annonceautofo|rechercheautofo)/"),
    re.compile(r"^/a/geo/"),
    re.compile(r"^/[^/]+/pro/.*/carte/"),
    re.compile(r"/communfo"),
)

_FUELS = {
    "diesel": "Diesel",
    "essence": "Gasolina",
    "electrique": "Eléctrico",
    "hybride": "Híbrido (Gasolina)",
    "hybride essence": "Híbrido (Gasolina)",
    "hybride essence electrique": "Híbrido (Gasolina)",
    "hybride rechargeable": "Híbrido (Gasolina)",
    "hybride diesel": "Híbrido (Diesel)",
    "hybride diesel electrique": "Híbrido (Diesel)",
    "gpl": "GPL",
    "gpl ou gnl": "GPL",
    "gnv": "GNC",
    "hydrogene": "Hidrogénio",
}
_GEARBOXES = {
    "manuelle": "Manual", "boite manuelle": "Manual",
    "automatique": "Automática", "boite automatique": "Automática",
    "semi automatique": "Automática", "boite semi automatique": "Automática",
    "robotisee": "Automática", "boite robotisee": "Automática",
}
_BODY_TYPES = {
    "berline": "Sedan", "break": "Carrinha", "citadine": "Citadino",
    "monospace": "Monovolume", "coupe": "Coupé", "cabriolet": "Cabrio",
    "4x4 suv": "SUV/TT", "4x4": "SUV/TT", "suv": "SUV/TT", "pick up": "Comercial",
    "utilitaire": "Comercial", "vehicule societe": "Comercial", "ludospace": "Monovolume",
    "minibus": "Monovolume",
}
_COLOURS = {
    "blanc": "Branco", "noir": "Preto", "gris": "Cinzento", "argent": "Prateado",
    "bleu": "Azul", "rouge": "Vermelho", "bordeaux": "Vermelho", "vert": "Verde",
    "jaune": "Amarelo", "marron": "Castanho", "beige": "Bege", "orange": "Laranja",
    "or": "Dourado", "violet": "Roxo", "bronze": "Bronze",
}
_DRIVES = {
    "traction avant": "Dianteira", "traction": "Dianteira", "propulsion": "Traseira",
    "transmission integrale": "Integral", "integrale": "Integral", "4x4": "Integral",
    "4 roues motrices": "Integral",
}
_MONTHS = ("janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
           "septembre", "octobre", "novembre", "decembre")


class ParuVenduBlocked(RuntimeError):
    """The page is not the one that was asked for: no cards, or no vehicle."""


def robots_allows(path: str) -> bool:
    """Whether ``User-agent: *`` leaves this path open."""
    p = path if path.startswith("/") else "/" + path
    return not any(rule.search(p) for rule in _BLOCKED)


def search_path(brand_slug: str, page: int = 1) -> str:
    """The path of one make's cars, newest first, at most five pages deep."""
    if page > MAX_PAGE or page < 1:
        raise ValueError(f"page {page} is outside the crawlable range 1..{MAX_PAGE}")
    slug = str(brand_slug or "").strip().strip("/").lower()
    if not slug:
        raise ValueError("a ParuVendu search needs a make")
    path = f"{SEARCH_PATH}/{SLUGS.get(slug, slug)}/"
    return f"{path}?p={page}" if page > 1 else path


def _text(fragment) -> str:
    plain = re.sub(r"<[^>]+>", " ", str(fragment or ""))
    return re.sub(r"\s+", " ", html_lib.unescape(html_lib.unescape(plain))).strip()


def _key(text) -> str:
    folded = unicodedata.normalize("NFKD", str(text or "").lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return re.sub(r"[^0-9a-z]+", " ", folded).strip()


def _int(text) -> int | None:
    digits = re.sub(r"[^\d]", "", str(text or ""))
    return int(digits) if digits else None


def _power_in(headline: str) -> int | None:
    """The horsepower a headline states: "184 ch", or the number after an engine name.

    A dealer leaves the field empty four times out of five and writes "dCi 100"
    in the headline. "6 CV" is the French tax rating, which the floor keeps out.
    """
    for pattern in (_STATED_POWER_RE, _ENGINE_POWER_RE):
        for number in map(int, pattern.findall(headline)):
            if _POWER[0] <= number <= _POWER[1]:
                return number
    return None


def _colour(raw) -> str | None:
    words = _key(raw).split()
    return next((_COLOURS[word] for word in words if word in _COLOURS), None)


def _card(adid: str, body: str) -> MarketCard | None:
    href = _HREF_RE.search(body)
    headline = _HEADLINE_RE.search(body)
    if not href or not headline or href.group(4) != adid:
        return None
    title = without_contacts(_text(headline.group(1)))
    card = MarketCard(
        source=SOURCE, external_id=adid, url=BASE_URL + href.group(1),
        brand=href.group(2), model=href.group(3).replace("-", " "), country_code=COUNTRY,
        version=title or None, seller_type="Particular", horsepower=_power_in(title))

    price = _PRICE_RE.search(body)
    if price:
        card.price_eur = float(_int(price.group(1)))
    for chip in map(_text, _CHIP_RE.findall(body)):
        place = _PLACE_RE.match(chip)
        key = _key(chip)
        if place:
            card.city, card.zip_code = place.group(1), place.group(2)
            card.region = region_for(COUNTRY, card.zip_code, card.city)
        elif re.fullmatch(r"annee \d{4}", key):
            card.year = int(key[-4:])
        elif re.fullmatch(r"[\d ]+ km", key):
            card.mileage_km = _int(chip)
        elif key in _FUELS:
            card.fuel_type = _FUELS[key]
        elif key in _GEARBOXES:
            card.transmission = _GEARBOXES[key]
        elif key in _BODY_TYPES:
            card.body_type = _BODY_TYPES[key]
    photos = _PHOTOS_RE.search(body)
    card.photo_count = int(photos.group(1)) if photos else 0
    image = _IMAGE_RE.search(body)
    if image:
        card.image_url = html_lib.unescape(image.group(1))
    dealer = _DEALER_RE.search(body)
    if dealer:
        card.seller_type = "Profissional"
    if re.search(r"à débattre|&agrave; d&eacute;battre", body):
        card.extras["negotiable"] = True
    return card


def parse_search(html: str, brand_slug: str | None = None) -> tuple[list[MarketCard], dict]:
    """Cards out of one search page, and how many cars the make has in total."""
    page = html or ""
    starts = list(_BLOCK_RE.finditer(page))
    if not starts:
        raise ParuVenduBlocked("page carries no ad cards")
    ends = [match.start() for match in starts[1:]] + [len(page)]
    cards = [card for card in (_card(match.group(1), page[match.start():end])
                               for match, end in zip(starts, ends)) if card is not None]
    total = _TOTAL_RE.search(page)
    return cards, {"cards": len(cards), "articles": len(starts),
                   "total": _int(total.group(1)) if total else None}


def _vehicle(page: str) -> dict:
    for block in _LD_RE.findall(page):
        try:
            doc = json.loads(block, strict=False)
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("@type") == "Vehicle":
            return doc
    return {}


def _number(value) -> int | None:
    if isinstance(value, dict):
        value = value.get("value")
    try:
        return round(float(str(value).replace(",", "."))) or None
    except (TypeError, ValueError):
        return None


def parse_detail(html: str) -> dict:
    """What the advert adds to its card, from the page's own ``Vehicle`` record."""
    page = html or ""
    vehicle = _vehicle(page)
    if not vehicle:
        raise ParuVenduBlocked("advert page carries no vehicle")
    named = {str(item.get("propertyID")): _key(item.get("value"))
             for item in vehicle.get("additionalProperty") or [] if isinstance(item, dict)}
    fields = {_key(label): _text(value) for label, value in _FIELD_RE.findall(page)}

    patch: dict = {
        "model": _text(vehicle.get("model")) or None,
        "version": _text(vehicle.get("vehicleConfiguration")) or None,
        "fuel_type": _FUELS.get(named.get("fuelType", "")),
        "transmission": _GEARBOXES.get(named.get("vehicleTransmission", "")),
        "body_type": _BODY_TYPES.get(named.get("bodyType", "")),
        "drive_type": _DRIVES.get(named.get("driveWheelConfiguration", "")),
        "color": _colour(vehicle.get("color")),
        "year": _number(vehicle.get("dateVehicleFirstRegistered")),
        "mileage_km": _number(vehicle.get("mileageFromOdometer")),
        "co2_g_km": _number(vehicle.get("emissionsCO2")),
        "seats": _number(vehicle.get("vehicleSeatingCapacity")),
    }
    month = re.match(r"([a-z]+) (\d{4})", _key(fields.get("annee")))
    if month and month.group(1) in _MONTHS:
        patch["registration_month"] = f"{_MONTHS.index(month.group(1)) + 1:02d}/{month.group(2)}"
    doors = _number(vehicle.get("numberOfDoors"))
    if doors:
        patch["doors"] = "1-3" if doors <= 3 else "4-5"
    engine = vehicle.get("vehicleEngine")
    power = engine.get("enginePower") if isinstance(engine, dict) else None
    if isinstance(power, dict) and power.get("unitText") in (None, "ch"):
        patch["horsepower"] = _number(power)
    if not patch.get("horsepower"):
        patch["horsepower"] = _power_in(patch["version"] or "")

    offer = vehicle.get("offers") if isinstance(vehicle.get("offers"), dict) else {}
    patch["price_eur"] = _number(offer.get("price"))
    seller = offer.get("seller") if isinstance(offer.get("seller"), dict) else {}
    if seller.get("@type") == "AutoDealer":
        patch["seller_type"] = "Profissional"
        patch["seller_displayed_as"] = _text(seller.get("name")) or None

    images = vehicle.get("image")
    photos = [images] if isinstance(images, str) else images
    if isinstance(photos, list):
        patch["photo_urls"] = [url for url in photos if isinstance(url, str) and url] or None
        patch["photo_count"] = len(patch["photo_urls"] or ()) or None

    written = _TEXT_RE.search(page)
    description = ""
    if written:
        lines = re.split(r"<br\s*/?>|\n", written.group(1))
        description = "\n".join(line for line in map(_text, lines) if line)
    description = without_contacts(description or _text(vehicle.get("description"))).strip()
    if description:
        patch["description"] = description
        patch["description_length"] = len(description)
    if patch["body_type"]:
        patch["segment"] = patch["body_type"]
    return {key: value for key, value in patch.items() if value is not None}
