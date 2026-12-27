"""Kleinanzeigen — the private half of the German market, which AutoScout24 is not.

AutoScout24 is a dealer's site. Kleinanzeigen is where German private sellers
advertise, and the two price the same car differently; a German corpus read
only through AutoScout24 is a corpus of forecourt prices. This reader is here
for that gap, not for volume.

There is no JSON payload: the search page ships the cards as server-rendered
markup, and what this module reads is the tokens the site prints for humans —
``16.600 € VB``, ``160.581 km``, ``EZ 03/2016``. That sounds fragile and is in
fact the opposite: those are the site's own user-facing conventions and outlive
the Tailwind class names around them, which change between deploys. Each card
also embeds a small ``ld+json`` object with the title and image, and that is
taken as given rather than scraped out of the markup.

**What robots.txt allows, and what it therefore costs.** Two limits shape this
reader and both come from the file:

* Only the first five pages of any search are open. Five pages of twenty-five
  is a hundred and twenty-five cars per make, newest first, so what we hold
  refreshes rather than accumulates. Nothing downstream may read a car's
  absence here as a sale.
* ``/*/anbieter:*`` is disallowed, which is the seller-type filter. A search
  cannot be narrowed to private sellers, but every advert names its own seller
  type, so the answer comes from there.

The make is a filter of the site's own, ``autos.marke_s``, and not a word in
the path: without it "volkswagen" is a text search that returns any advert
mentioning a Volkswagen.

The card carries no fuel, gearbox, engine or seller, so the advert is always
read too. Its machine-readable block rounds the mileage to a bracket and the
registration to a year; the list the site shows to people carries both exactly,
which is why the exact values are taken from the list.

The site serves two layouts of the advert, the second one to visitors who send
its cookies back, and that one weighs eight times as much. The crawler keeps no
cookies; the reader understands both.
"""

from __future__ import annotations

import html as html_lib
import json
import re

from src.parser.ad_filter import without_contacts
from src.parser.market_card import MarketCard
from src.parser.regions import region_for

SOURCE = "ka_de"
COUNTRY = "DE"
HOST = "www.kleinanzeigen.de"
BASE_URL = f"https://{HOST}"
USER_AGENT = ("Mozilla/5.0 (compatible; CarsbuyerBot/1.0; "
              "+https://carsbuyer.org/pt/sobre)")
ACCEPT_LANGUAGE = "de-DE,de;q=0.9"
DELAY_MIN = 6.0
DELAY_MAX = 10.0
TIMEOUT = 30.0
CATEGORY = "c216"
MAX_PAGE = 5
SLUGS = {"ds-automobiles": "ds"}

_ARTICLE_RE = re.compile(r'<article[^>]*data-adid="(\d+)"(.*?)</article>', re.S)
_LD_RE = re.compile(r'\{"creditText".*?"@type":\s*"ImageObject"\}', re.S)
_HREF_RE = re.compile(r'data-href="(/s-anzeige/[^"]+)"')
_TAG_RE = re.compile(r'<[^>]+>')
_PRICE_RE = re.compile(r'([\d.]+)\s*€(\s*VB)?')
_KM_RE = re.compile(r'([\d.]+)\s*km', re.I)
_EZ_RE = re.compile(r'EZ\s*(\d{1,2})/(\d{4})')
_ZIP_RE = re.compile(r'(\d{5})\s+(\D.*)')
_PHOTO_COUNT_RE = re.compile(r'\d{1,2}')
_TOTAL_RE = re.compile(r'\bvon\s+([\d.]+)\s+[^<]*Gebrauchtwagen')


class KleinanzeigenBlocked(RuntimeError):
    """The site asked us to stop: 403, 429, or a page with no cards on it."""


def robots_allows(path: str) -> bool:
    """Whether ``User-agent: *`` leaves this path open.

    The page-depth ceiling and the seller-type filter are both robots rules
    rather than conventions, so they are enforced here and the crawler asks
    before every fetch. A path this returns False for is skipped, not retried.
    """
    p = path if path.startswith("/") else "/" + path
    if re.search(r'/(?:anbieter|sortierung|preis):', p):
        return False
    page = re.search(r'/seite:(\d+)', p)
    if page and int(page.group(1)) > MAX_PAGE:
        return False
    for blocked in ("/s-feed.rss", "/s-kategorie-baum.html", "/s-bestandsliste.html",
                    "/s-suchanfrage.html", "/s-oac", "/s-poac", "/s-direktkaufen:aktiv"):
        if p.startswith(blocked):
            return False
    if re.search(r'/s-anzeige:(gesuche|angebote)', p) or "/anzeige:" in p:
        return False
    return True


def search_path(brand_slug: str | None = None, page: int = 1) -> str:
    """The path for one make's car listings, at most five pages deep.

    Pages beyond the ceiling are not silently clamped: asking for one is a bug
    in the caller, and returning page five under a page-nine label would make
    the crawler re-read the same cars believing it had moved on.
    """
    if page > MAX_PAGE or page < 1:
        raise ValueError(f"page {page} is outside the crawlable range 1..{MAX_PAGE}")
    slug = str(brand_slug or "").strip().strip("/").lower()
    slug = SLUGS.get(slug, slug).replace("-", "_")
    parts = ["/s-autos"]
    if slug:
        parts.append(slug)
    if page > 1:
        parts.append(f"seite:{page}")
    parts.append(f"{CATEGORY}+autos.marke_s:{slug}" if slug else CATEGORY)
    return "/".join(parts)


def _int(text) -> int | None:
    if text is None:
        return None
    digits = re.sub(r"[^\d]", "", str(text))
    return int(digits) if digits else None


def _text(fragment) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(_TAG_RE.sub(" ", str(fragment or "")))).strip()


def _ld(body: str) -> dict:
    match = _LD_RE.search(body)
    if not match:
        return {}
    try:
        doc = json.loads(match.group(0), strict=False)
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def _card(adid: str, body: str, brand_hint: str | None) -> MarketCard | None:
    """One card. Every figure is a text node of its own, so only a whole node
    counts: a headline is free to say "NP 77.310 €" about the price when new.
    """
    href_match = _HREF_RE.search(body)
    if not href_match:
        return None
    ld = _ld(body)
    nodes = [_text(node) for node in _TAG_RE.split(_LD_RE.sub(" ", body))]

    def shown(pattern: re.Pattern) -> list[re.Match]:
        return [match for match in map(pattern.fullmatch, nodes) if match]

    prices = [match.groups() for match in shown(_PRICE_RE)]
    price_eur = _int(prices[0][0]) if prices else None
    negotiable = bool(prices and prices[0][1])

    km_match = next(iter(shown(_KM_RE)), None)
    ez_match = next(iter(shown(_EZ_RE)), None)
    zip_match = next(iter(shown(_ZIP_RE)), None)
    photo_match = next(iter(shown(_PHOTO_COUNT_RE)), None)

    year = int(ez_match.group(2)) if ez_match else None
    reg_month = f"{int(ez_match.group(1)):02d}/{year}" if ez_match else None
    zip_code = zip_match.group(1) if zip_match else None
    city = zip_match.group(2) if zip_match else None

    extras = {}
    if negotiable:
        extras["negotiable"] = True
    if len(prices) > 1:
        extras["price_before_eur"] = _int(prices[1][0])

    return MarketCard(
        source=SOURCE,
        external_id=str(adid),
        url=BASE_URL + href_match.group(1),
        brand=str(brand_hint or ""),
        model="",
        country_code=COUNTRY,
        price_eur=float(price_eur) if price_eur else None,
        version=without_contacts(_text(ld.get("title"))).strip() or None,
        year=year,
        registration_month=reg_month,
        mileage_km=_int(km_match.group(1)) if km_match else None,
        zip_code=zip_code,
        city=city,
        region=region_for(COUNTRY, zip_code, city),
        image_url=str(ld.get("contentUrl") or "").strip() or None,
        photo_count=_int(photo_match.group(0)) if photo_match else None,
        extras=extras,
    )


def parse_search(html: str, brand_slug: str | None = None
                 ) -> tuple[list[MarketCard], dict]:
    """Cards out of one search page, with what the page says about itself.

    An empty page raises rather than returning nothing: the site answers a
    blocked request with a 200 and a page that simply has no articles on it, so
    "no cards" is the shape a refusal arrives in and must not be mistaken for
    a make with no cars for sale.
    """
    blocks = _ARTICLE_RE.findall(html or "")
    if not blocks:
        raise KleinanzeigenBlocked("page carries no ad cards")
    cards = [c for c in (_card(adid, body, brand_slug) for adid, body in blocks)
             if c is not None]
    total = _TOTAL_RE.search(html_lib.unescape(html))
    return cards, {"cards": len(cards), "articles": len(blocks),
                   "total": _int(total.group(1)) if total else None}


CORRECTS: tuple[str, ...] = ("brand", "model")

_ATTR_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_%]*)"\s*:\s*"([^"]*)"')
_SHOWN_RE = re.compile(r'<li class="addetailslist--detail">\s*([^<]+)'
                       r'<span class="addetailslist--detail--value"[^>]*>(.*?)</span>', re.S)
_PHOTO_RE = re.compile(r'(?<![\w-])src="(https://img\.kleinanzeigen\.de/api/v1/prod-ads/images/'
                       r'[^"?]+)\?rule=\$_59\.AUTO"')
_TITLE_RE = re.compile(r'<h1[^>]*>(.*?)</h1>', re.S)
_ENGINE_RE = re.compile(r"Hubraum:?\s*([\d.]{3,6})\s*(?:cm|ccm)")
_DESC_RE = re.compile(
    r'id="viewad-description-text"[^>]*>(.*?)</p>', re.S)

_ATTR_KEYS = {
    "kraftstoffart", "getriebe", "leistung", "fahrzeugtyp", "aussenfarbe",
    "anzahl_tueren", "kilometerstand", "erstzulassungsjahr",
    "marke", "modell", "schadstoffklasse", "verkaeufer", "angebotstyp",
    "fahrzeugzustand", "material_innenausstattung", "umweltplakette", "exactpreis",
}

_FUELS = {
    "diesel": "Diesel",
    "benzin": "Gasolina",
    "elektro": "Eléctrico",
    "hybrid": "Híbrido (Gasolina)",
    "autogas": "GPL",
    "lpg": "GPL",
    "erdgas": "GNC",
    "cng": "GNC",
    "wasserstoff": "Hidrogénio",
    "andere": None,
    "sonstige": None,
}

_GEARBOXES = {"manuell": "Manual", "automatik": "Automática"}

_BODY_TYPES = {
    "limousine": "Sedan", "kleinwagen": "Pequeno Citadino", "kombi": "Carrinha",
    "suv": "SUV/TT", "gelaendewagen": "SUV/TT", "cabrio": "Cabrio",
    "sportwagen": "Coupé", "coupe": "Coupé", "van": "Monovolume",
    "bus": "Monovolume", "andere": None,
}

_COLOURS = {
    "weiss": "Branco", "schwarz": "Preto", "grau": "Cinzento", "silber": "Prateado",
    "blau": "Azul", "rot": "Vermelho", "gruen": "Verde", "gelb": "Amarelo",
    "braun": "Castanho", "beige": "Bege", "orange": "Laranja", "gold": "Dourado",
    "andere": None,
}

_SELLERS = {"privat": "Particular", "gewerblich": "Profissional"}
_DOORS = {"2_3": "1-3", "4_5": "4-5", "6_7": "4-5"}
_MONTHS = ("januar", "februar", "märz", "april", "mai", "juni", "juli", "august",
           "september", "oktober", "november", "dezember")


def _attributes(html: str) -> dict:
    """The advert's own key-value block, lowercased and deduplicated.

    The block is repeated on the page with the same keys, so the first value
    for a key wins and later copies are ignored rather than fighting over it.
    Only the keys this reader knows are kept: the page carries a few hundred,
    most of them equipment booleans and ad-targeting noise.
    """
    found: dict[str, str] = {}
    for key, value in _ATTR_RE.findall(html or ""):
        slug = key.lower()
        if slug in _ATTR_KEYS and slug not in found and value:
            found[slug] = value
    return found


def _lookup(table: dict[str, str | None], raw: str | None) -> str | None:
    """A site word through a table, passed through unchanged when unknown.

    An unmapped value stays itself rather than becoming None, so a body style
    or a colour the site adds next month shows up in the data as itself instead
    of disappearing; a value the table maps to None is the seller declining to
    answer and is dropped on purpose.
    """
    if not raw:
        return None
    key = str(raw).strip().lower()
    if key in table:
        return table[key]
    for name, mapped in table.items():
        if key.startswith(name):
            return mapped
    return str(raw).strip() or None


def parse_detail(html: str) -> dict:
    """What the advert page adds to a card: specs, seller and the seller's text.

    Only ``CORRECTS`` overwrites what the card already knew; everything else
    fills a gap. The make and the model are corrected because the card has only
    the make that was searched for and no model at all, while ``Marke`` and
    ``Modell`` here are the site's own structured values.
    """
    attrs = _attributes(html)
    if not attrs:
        raise KleinanzeigenBlocked("advert page carries no attribute block")
    shown = {_text(label).lower(): _text(value) for label, value in _SHOWN_RE.findall(html)}

    patch: dict = {}
    extras: dict = {}

    fuel = _lookup(_FUELS, attrs.get("kraftstoffart"))
    if fuel:
        patch["fuel_type"] = fuel
    gearbox = _lookup(_GEARBOXES, attrs.get("getriebe"))
    if gearbox:
        patch["transmission"] = gearbox
    body = _lookup(_BODY_TYPES, attrs.get("fahrzeugtyp"))
    if body:
        patch["body_type"] = body
        patch["segment"] = body
    colour = _lookup(_COLOURS, attrs.get("aussenfarbe"))
    if colour:
        patch["color"] = colour
    seller = _SELLERS.get(attrs.get("verkaeufer", "").lower())
    if seller:
        patch["seller_type"] = seller
    if attrs.get("fahrzeugzustand"):
        patch["is_damaged"] = attrs["fahrzeugzustand"].lower() == "ja"
    if attrs.get("angebotstyp"):
        patch["offer_type"] = attrs["angebotstyp"]

    title = _TITLE_RE.search(html)
    if title:
        patch["version"] = without_contacts(_text(title.group(1))).strip()
    price = _int(attrs.get("exactpreis"))
    if price:
        patch["price_eur"] = float(price)
    if attrs.get("leistung"):
        patch["horsepower"] = _int(attrs["leistung"])
    if attrs.get("kilometerstand"):
        extras["mileage_bucket_km"] = _int(attrs["kilometerstand"])
    if shown.get("kilometerstand"):
        patch["mileage_km"] = _int(shown["kilometerstand"])
    if attrs.get("anzahl_tueren"):
        patch["doors"] = _DOORS.get(attrs["anzahl_tueren"], attrs["anzahl_tueren"])
    if attrs.get("marke"):
        patch["brand"] = attrs["marke"].replace("_", " ").title()
    if attrs.get("modell"):
        patch["model"] = attrs["modell"].replace("_", " ").title()

    registered = re.fullmatch(r"(?:(\w+) )?(\d{4})", shown.get("erstzulassung", "").lower())
    if registered:
        patch["year"] = int(registered.group(2))
        if registered.group(1) in _MONTHS:
            month = _MONTHS.index(registered.group(1)) + 1
            patch["registration_month"] = f"{month:02d}/{registered.group(2)}"

    for key in ("schadstoffklasse", "material_innenausstattung", "umweltplakette"):
        if attrs.get(key):
            extras[key] = attrs[key]
    if shown.get("hu bis"):
        extras["inspection_until"] = shown["hu bis"]

    photos = list(dict.fromkeys(_PHOTO_RE.findall(html)))
    if photos:
        patch["photo_count"] = len(photos)
        patch["photo_urls"] = [f"{url}?rule=$_59.AUTO" for url in photos]

    match = _DESC_RE.search(html or "")
    if match:
        lines = [_text(line) for line in re.split(r"<br\s*/?>", match.group(1))]
        text = without_contacts("\n".join(line for line in lines if line)).strip()
        engine = _ENGINE_RE.search(text)
        if engine:
            patch["engine_cc"] = _int(engine.group(1))
        if text:
            patch["description"] = text
            patch["description_length"] = len(text)

    if extras:
        patch["extras"] = extras
    return patch
