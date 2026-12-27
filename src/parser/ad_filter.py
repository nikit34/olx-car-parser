"""Adverts on an open classified that are not a car at its market price.

AutoScout24 is asked for undamaged cars and answers with them. Kleinanzeigen
and ParuVendu carry everything a private person types: wrecks, cars for parts,
"wanted" notices, lease takeovers priced by the month, odometers typed in
thousands. Stored next to real offers they would lower a median and top the
list of bargains, so they are turned away here, before a row exists.

The headline is read for every seller, the description only for a private one:
a dealer's description ends with boilerplate such as "Ankauf auch mit
Motorschaden", which says nothing about the car above it.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

MIN_PRICE_EUR = 500
MONTHLY_PRICE_MAX_EUR = 1500
KM_PER_YEAR = (500, 100_000)

_NEGATED = {
    "DE": r"(?:kein\w*|nicht|nie|niemals|ohne|null|frei von|weder|noch nie)",
    "FR": r"(?:non|pas|jamais|aucun\w*|sans|ni|rien|zero)",
}

_BROKEN = {
    "DE": (
        r"motorschaden", r"getriebeschaden", r"totalschaden", r"turboschaden",
        r"unfallschaden", r"hagelschaden", r"wasserschaden", r"brandschaden",
        r"bastler\w*", r"bastelfahrzeug", r"bastelauto", r"restaurationsobjekt",
        r"nicht (?:mehr )?(?:fahrbereit|fahrtuechtig|fahrfaehig)",
        r"(?:springt|geht) nicht (?:mehr )?an", r"laeuft nicht", r"faehrt nicht",
        r"(?:zum )?ausschlachten", r"schlachtfest", r"schlachtfahrzeug", r"schlachtauto",
        r"teiletraeger", r"teilespender", r"ersatzteilspender", r"ersatzteiltraeger",
        r"unfall ?(?:wagen|fahrzeug|auto)", r"mit unfall",
        r"(?:motor|getriebe|kupplung|turbo|turbolader|zylinderkopf\w*|steuerkette) "
        r"(?:ist |leider )*(?:defekt|kaputt|gerissen|hinueber)",
        r"defekte\w* (?:motor|getriebe|kupplung|turbolader|steuerkette)",
        r"ohne (?:motor|getriebe)(?! und \w+(?:probleme|schaeden|schaden))", r"rohkarosse",
    ),
    "FR": (
        r"pour pieces?", r"pieces detachees", r"en pieces",
        r"(?:moteur|boite|boite de vitesses?|turbo|embrayage|culasse|injecteurs?) "
        r"(?:\w+ )?(?:hs|casse\w*|mort\w*|a changer|a refaire|a faire|a remplacer)",
        r"(?:courroie|chaine|distribution|courroie de distribution|chaine de distribution) "
        r"(?:hs|casse\w*)",
        r"en panne", r"epave", r"non roulante?", r"ne roule (?:pas|plus)",
        r"ne demarre (?:pas|plus)", r"accidente\w*", r"a reparer", r"gros travaux",
        r"a restaurer", r"procedure ve[ig]", r"vge",
    ),
}
_SALVAGE = {
    "DE": (r"(?:fuer|an|nur) bastler\w*", r"als ersatzteil\w*"),
    "FR": (r"vendu\w* pour pieces?",),
}
_WANTED = {
    "DE": r"^(?:ich |wir )?(?:suche?n?|gesucht|ankauf|kaufe?n?)\b",
    "FR": r"^(?:je |nous )?(?:recherch\w+|cherch\w+|achete\w*|achat|rachat)\b",
}
_TAKEOVER = {
    "DE": r"leasing ?uebernahme|leasing ?abgabe|uebernahme leasing|zu vermieten|vermiet\w*|"
          r"auto ?abo|mietwagen zu|mieten",
    "FR": r"(?:reprise|transfert|cession|rachat) (?:de |du )?(?:loa|lld|leasing|credit bail)|"
          r"a louer",
}
_SOLD = {
    "DE": r"^(?:verkauft|reserviert|geloescht)\b(?! wird)|\b(?:ist|schon|bereits) verkauft\b",
    "FR": r"^(?:vendue?|reservee?)\b(?! (?:en|avec|pour|sans|par|cause))",
}
_MONTHLY = {
    "DE": r"leasing|mietkauf|finanzierung ab|monatlich|mtl|rate ab",
    "FR": r"leasing|loa|lld|loyer|par mois|mensualite\w*",
}


def _plain(text) -> str:
    lowered = str(text or "").lower()
    for umlaut, spelt in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        lowered = lowered.replace(umlaut, spelt)
    folded = unicodedata.normalize("NFKD", lowered)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    folded = re.sub(r"[.!?;\n]+", " | ", folded)
    return re.sub(r"[^0-9a-z|]+", " ", folded).strip()


def _broken(code: str, text: str) -> str | None:
    negated = _NEGATED[code]
    for phrase in _BROKEN[code]:
        for match in re.finditer(rf"\b{phrase}\b", text):
            before = text[max(0, match.start() - 40):match.start()].rsplit("|", 1)[-1]
            if not re.search(rf"\b{negated}(?: \w+){{0,3}} ?$", before):
                return match.group(0)
    for phrase in _SALVAGE[code]:
        match = re.search(rf"\b{phrase}\b", text)
        if match:
            return match.group(0)
    return None


_CONTACTS = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+"
    r"|(?<!\d)(?:\(?(?:\+|00)49\)?[\s/-]*(?:\(0\)|0)?|0)[\s/-]*(?:1[5-7]\d|[2-9]\d{1,4})"
    r"[\s/)-]*\d(?:[\s/-]?\d){4,9}(?!\d)"
    r"|(?<!\d)(?:(?:\+|00)33[\s.]?(?:\(0\))?|0)[\s.]?[1-9](?:[\s.-]?\d{2}){4}(?!\d)")


def without_contacts(text: str) -> str:
    """The seller's words without phone numbers and addresses to write to.

    A private person published them on the classified, not on a page that quotes
    the advert, so they are not stored at all.
    """
    return _CONTACTS.sub("", text)


def unsellable(country_code: str, title, description=None, *, seller_type: str | None = None,
               price_eur: float | None = None, year: int | None = None,
               mileage_km: int | None = None, today: date | None = None) -> str | None:
    """Why this advert must not become a row, or None when it is a car for sale.

    ``KM_PER_YEAR`` is the window the price model trains on: below it is a new
    car or "166 km" typed for 166 000, and both read as a bargain.
    """
    code = str(country_code or "").upper()
    if code not in _BROKEN:
        return None
    if price_eur is None:
        return "no price"
    if price_eur < MIN_PRICE_EUR:
        return "placeholder price"
    if year is None or mileage_km is None:
        return "no year or mileage"
    per_year = mileage_km / max((today or date.today()).year - year, 1)
    if not KM_PER_YEAR[0] <= per_year <= KM_PER_YEAR[1]:
        return "implausible mileage"
    headline = _plain(title)
    if re.search(_SOLD[code], headline):
        return "sold"
    if re.search(_WANTED[code], headline):
        return "wanted"
    if re.search(rf"\b(?:{_TAKEOVER[code]})\b", headline):
        return "lease"
    if price_eur < MONTHLY_PRICE_MAX_EUR and re.search(rf"\b(?:{_MONTHLY[code]})\b", headline):
        return "lease"
    if _broken(code, headline):
        return "damaged"
    if seller_type != "Profissional" and _broken(code, _plain(description)):
        return "damaged"
    return None
