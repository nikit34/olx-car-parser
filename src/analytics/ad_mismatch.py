from __future__ import annotations

import re
import unicodedata
from datetime import date

from src.analytics.text_signals import _clean

_MILEAGE_RATIO = 1.25
_MILEAGE_SAME = 1.15
_MILEAGE_MIN_GAP = 10_000
_MILEAGE_MIN_KM = 1_000
_MILEAGE_MAX_KM = 1_000_000
_MILEAGE_MAX_PER_YEAR = 60_000
_YEAR_GAP = 2
_COUNTRY = "PT"

_KM_AMOUNT = (
    r"(?<![\d.,/])(\d{2,3}[ .,']\d{3} mil\b|\d{1,3}(?:[ .,']\d{3})+|\d{4,7}|\d{1,3} ?(?:mil|k)\b)"
)
_KM_UNIT = r"(?:kms?|[qk]uilometros)\b"
_ODOMETER = re.compile(
    r"\b(?:[qk]uilometragem|[qk]uilometros|kms?)(?: (?:atual|real|total|certificad\w+))*"
    r" ?(?:[:=~-] ?~?|e de ) ?" + _KM_AMOUNT + r"(?! ?(?:€|eur))|"
    + _KM_AMOUNT + r" ?" + _KM_UNIT + r"(?! ?(?:por|/|a cada|ao) ?ano)"
)
_NOT_ODOMETER = re.compile(
    r"\b(?:garanti\w*|warranty|ate|ou|aos?|cheg\w+|dur\w+|maxim\w+|limite|contrato|manuten\w+|"
    r"proxim\w+|cada|faz\w*|fez|autonomia|litros|por|(?:mais|menos) d[eo]s?|media|vai|vao|"
    r"daqui|falta\w*|ultrapass\w+|facilmente|[ao] outr[ao]|pneus|embraiagem|distribuicao|correia|"
    r"motor(?:es)? (?:novo|trocado))\b"
    r"[^.!?]{0,25}$|/ ?$"
)

_BRANDS = {
    "alfa romeo": ("alfa romeo",), "audi": ("audi",), "bmw": ("bmw",),
    "chevrolet": ("chevrolet",), "chrysler": ("chrysler",), "citroen": ("citroen",),
    "dacia": ("dacia",), "daewoo": ("daewoo",), "daihatsu": ("daihatsu",),
    "fiat": ("fiat",), "ford": ("ford",), "honda": ("honda",), "hyundai": ("hyundai",),
    "isuzu": ("isuzu",), "iveco": ("iveco",), "jaguar": ("jaguar",), "kia": ("kia",),
    "lancia": ("lancia",), "land rover": ("land rover", "range rover"),
    "lexus": ("lexus",), "mazda": ("mazda",),
    "mercedes-benz": ("mercedes-benz", "mercedes benz", "mercedes"),
    "mitsubishi": ("mitsubishi",), "nissan": ("nissan",), "opel": ("opel",),
    "peugeot": ("peugeot",), "porsche": ("porsche",), "renault": ("renault",),
    "saab": ("saab",), "seat": ("seat",), "skoda": ("skoda",), "subaru": ("subaru",),
    "suzuki": ("suzuki",), "tesla": ("tesla",), "toyota": ("toyota",),
    "volkswagen": ("volkswagen", "vw"), "volvo": ("volvo",),
}
_BRAND_BY_NAME = {name: brand for brand, names in _BRANDS.items() for name in names}
_OPENING_BRAND = re.compile(
    r"^(?:anotacoes reportar )?"
    r"(?:\W|\b(?:vendo|vende ?-? ?se|venda|a venda|para venda|excelente|lind[oa]|bel[oa]|"
    r"fantastic[oa]|impecavel|espetacular|bo[am]|carro|carrinha|viatura|automovel|uma?|o|a|"
    r"meu|minha|este|esta|ola|bom dia|boa tarde)\b)*"
    r"(" + "|".join(sorted(map(re.escape, _BRAND_BY_NAME), key=len, reverse=True)) + r")\b"
)

_YEAR = re.compile(
    r"\b(?<!eleito carro do )(?!(?<=carro do )ano em )"
    r"(?:ano(?: (?:de )?(?:fabrico|registo|matricula|modelo|construcao))?|"
    r"(?:primeir[oa] |1[oa]? )?(?:matricula|registo))\b ?(?:[:=-] ?|de |em )?(?:de )?"
    r"(?:(?:\d{1,2}|[a-z]{3,9}) ?[/. -] ?(?:de )?)?(19[6-9]\d|20[0-4]\d)(?!\d)"
)


def _shown(value) -> str:
    text = unicodedata.normalize("NFC", _clean(value)).replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def _plain(value) -> str:
    return "".join(unicodedata.normalize("NFD", c)[0].lower()[0] for c in _shown(value))


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _readings(amount: str) -> list[int]:
    digits = re.sub(r"\D", "", amount)
    if not re.search(r"mil|k", amount):
        return [int(digits)]
    thousands = int(digits[-3:]) * 1000
    return [int(digits), thousands] if len(digits) > 3 else [thousands]


def _other_mileage(text: str, mileage: float, year: float | None) -> re.Match | None:
    years = date.today().year - year + 1 if year else _MILEAGE_MAX_KM
    believable = min(_MILEAGE_MAX_KM, _MILEAGE_MAX_PER_YEAR * max(years, 1))
    much_higher = max(mileage * _MILEAGE_RATIO, mileage + _MILEAGE_MIN_GAP)
    higher = None
    for m in _ODOMETER.finditer(text):
        kms = [km for km in _readings(m.group(1) or m.group(2))
               if _MILEAGE_MIN_KM <= km <= believable]
        if any(mileage / _MILEAGE_SAME <= km <= mileage * _MILEAGE_SAME for km in kms):
            return None
        if (higher is None and any(km >= much_higher for km in kms)
                and not _NOT_ODOMETER.search(text[max(0, m.start() - 45):m.start()])):
            higher = m
    return higher


def _names(text: str, brand: str, model: str) -> bool:
    words = [*_BRANDS.get(brand, (brand,)), *re.split(r"[\s/-]+", model)]
    return any(
        re.search(r"(?<![a-z0-9])" + re.escape(w), text)
        for w in words if len(w) > 1 or w.isdigit()
    )


def _other_brand(description: str, brand: str, model: str) -> re.Match | None:
    m = _OPENING_BRAND.match(description)
    if not m or not brand or _BRAND_BY_NAME[m.group(1)] == brand:
        return None
    return None if _names(description, brand, model) else m


def _older_year(text: str, year: float) -> re.Match | None:
    latest = max(_YEAR.finditer(text), key=lambda m: int(m.group(1)), default=None)
    return latest if latest and year - int(latest.group(1)) >= _YEAR_GAP else None


def text_mismatch(title, description, brand, model, year, mileage_km,
                  country=None) -> tuple[str, str] | None:
    if isinstance(country, str) and country.upper() != _COUNTRY:
        return None
    shown = f"{_shown(title)} . {_shown(description)}"
    text = f"{_plain(title)} . {_plain(description)}"
    found = _other_brand(_plain(description), _plain(brand), _plain(model))
    if found:
        return "car", _shown(description)[slice(*found.span(1))]
    km, made = _number(mileage_km), _number(year)
    found = _other_mileage(text, km, made) if km else None
    if found:
        return "mileage", shown[slice(*found.span())]
    found = _older_year(text, made) if made else None
    return ("year", shown[slice(*found.span())]) if found else None
