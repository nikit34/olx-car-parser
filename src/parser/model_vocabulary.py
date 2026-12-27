"""A car's name on one site, translated into the name its country is keyed by.

The model pages, the price model and the deal feed group cars by the label
AutoScout24 gives them: "320", "C 220", "Golf Variant", "Clio". Kleinanzeigen
files the same cars under "3er" and "C-Klasse", ParuVendu under "Serie 3" and
"Clio V", and stored that way they would open a second, thinner page next to
the first. ``ModelVocabulary`` holds the labels a country uses and picks the
one a site's model field and the seller's headline agree on.

A car it cannot place returns None and is not stored. A guess would put a 316
among the 340s, and a median cannot tell.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from src.parser.brand_normalize import normalize_brand

_BRAND_ALIASES = {
    "vw": "volkswagen",
    "mercedes": "mercedesbenz",
    "ds": "dsautomobiles",
    "landrover": "landrover",
    "rangerover": "landrover",
}
_BRAND_WORDS = {
    "volkswagen": ("volkswagen", "vw"),
    "mercedesbenz": ("mercedes benz", "mercedes amg", "mercedes"),
    "dsautomobiles": ("ds automobiles",),
    "landrover": ("land rover",),
    "alfaromeo": ("alfa romeo",),
}
_NO_MODEL = {
    "", "andere", "sonstige", "sonstiges", "weitere", "autre", "autres", "altro", "altri",
    "other", "others",
}
_FAMILY_ALIASES = {"m": "ml"}

_TOKEN = re.compile(r"\d+(?:\.\d+)*|[a-z]+|[#+]")
_GENERATION = r"(?:[ -]?(?:mk ?\d|[a-z]{0,2}\d{1,2}[a-z]{0,2}|[ivx]{1,5})(?![0-9a-z]))?"
_UNIT = r"(?![ -]?(?:ps|kw|km|cv|ch|hp|nm|tkm|eur|zoll|tsd|mm|ccm|cm|l|g|kwh|monate|euro)(?![a-z]))"
_DECORATION = (
    r"(?![ -](?:line|look|optik|paket|pack|packet|sport|sportpaket|umbau|design|felgen|"
    r"replica|style))"
)
_SERIES = re.compile(
    r"^(?:serie|series|serie n)[ -]?(\d)(?![0-9])|^(\d)[ -]?(?:er|series|serie)(?![a-z])")
_CLASS = re.compile(
    r"^(?:classe|klasse|class)[ -]([a-z]{1,3})(?![a-z])"
    r"|^([a-z]{1,3})[ -]?(?:klasse|classe|class)(?![a-z])")
_BARE_NUMBER = re.compile(r"(?<![0-9a-z.])(\d{2,3})(?![0-9.])" + _UNIT)
_LONG_WORD = 6


def _fold(text) -> str:
    plain = unicodedata.normalize("NFKD", str(text or "").replace("ß", "ss").replace("€", " eur "))
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch)).lower()
    plain = re.sub(r"(?<=\d),(?=\d)", ".", plain)
    plain = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", plain)
    return re.sub(r"[^0-9a-z#+.-]+", " ", plain).strip(" -")


def _brand_key(brand) -> str:
    key = re.sub(r"[^0-9a-z]+", "", _fold(brand))
    return _BRAND_ALIASES.get(key, key)


def _spellings(label: str) -> list[str]:
    parts = [p.strip() for p in str(label).split("/")]
    if len(parts) > 1 and all(re.search(r"[A-Za-z]", p) for p in parts):
        return parts
    return [str(label)]


def _umlaut(token: str, label: str) -> str:
    lowered = label.lower()
    for umlaut, plain in (("ä", "a"), ("ö", "o"), ("ü", "u")):
        if umlaut in lowered:
            token = token.replace(plain, f"{plain}e?")
    return token


@dataclass(frozen=True)
class _Label:
    name: str
    tokens: tuple[str, ...]
    regex: re.Pattern
    anchored: re.Pattern


def _pattern(tokens: tuple[str, ...], label: str, *, bmw: bool) -> str:
    amg = len(tokens) > 2 and tokens[-1] == "amg" and tokens[-2].isdigit()
    wanted = tokens[:-1] if amg else tokens
    out = r"(?<![0-9a-z])"
    if bmw and len(wanted) == 1 and wanted[0].isdigit():
        out += "m?"
    for index, token in enumerate(wanted):
        if index:
            previous = wanted[index - 1]
            gap = r"[ -]?"
            if token.isalpha() and previous.isalpha() and len(previous) > 2:
                gap = _GENERATION + r"[ -]?"
            out += gap
        out += re.escape(token) if token in "#+" else _umlaut(token, label)
    last = wanted[-1]
    if last[-1].isdigit():
        out += r"(?![0-9]|\.\d)"
        if last.isdigit() and len(last) > 1:
            out += _UNIT
    elif last.isalpha():
        out += r"(?![0-9a-z-])" if len(last) < 3 else r"(?![a-z])"
        if index:
            out += _DECORATION
    if amg:
        out += r"(?:[a-z]*[ -]?amg)?"
    return out


def _label(name: str, spelling: str, *, bmw: bool) -> _Label | None:
    tokens = tuple(_TOKEN.findall(_fold(spelling)))
    if not tokens:
        return None
    pattern = _pattern(tokens, spelling, bmw=bmw)
    return _Label(name, tokens, re.compile(pattern), re.compile("^" + pattern))


def _contains(tokens: tuple[str, ...], part: tuple[str, ...]) -> bool:
    size = len(part)
    return any(tokens[i:i + size] == part for i in range(len(tokens) - size + 1))


def _needs_electric(extra: tuple[str, ...]) -> bool:
    if "e" not in extra:
        return False
    after = extra[extra.index("e") + 1:]
    return not after or after[0] not in {"tron", "hybrid"}


def _extra(tokens: tuple[str, ...], base: tuple[str, ...]) -> tuple[str, ...]:
    left = list(tokens)
    for token in base:
        left.remove(token)
    return tuple(left)


@dataclass
class ModelVocabulary:
    brands: dict[str, str] = field(default_factory=dict)
    labels: dict[str, list[_Label]] = field(default_factory=dict)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, str]]) -> "ModelVocabulary":
        vocabulary = cls()
        seen: set[tuple[str, str]] = set()
        for brand, model in pairs:
            if not isinstance(brand, str) or not isinstance(model, str) or not model.strip():
                continue
            key = _brand_key(brand)
            if (key, model) in seen:
                continue
            seen.add((key, model))
            vocabulary.brands.setdefault(key, normalize_brand(brand))
            for spelling in _spellings(model):
                label = _label(model, spelling, bmw=key == "bmw")
                if label is not None:
                    vocabulary.labels.setdefault(key, []).append(label)
        return vocabulary

    @classmethod
    def from_state(cls, country_state: Mapping,
                   pairs: Iterable[tuple[str, str]] = ()) -> "ModelVocabulary":
        inventory = country_state.get("inventory") or {}
        found: list[tuple[str, str]] = []
        for make, entry in (country_state.get("discovered") or {}).items():
            for model in entry.get("models") or []:
                stock = inventory.get(f"{make}/{model.get('slug')}") or {}
                if stock.get("results") != 0:
                    found.append((entry.get("label") or make, model.get("label")))
        return cls.from_pairs([*found, *pairs])

    def __len__(self) -> int:
        return sum(len({label.name for label in labels}) for labels in self.labels.values())

    def resolve(self, brand, model, title: str = "", fuel: str | None = None
                ) -> tuple[str, str] | None:
        key = _brand_key(brand)
        labels = self.labels.get(key)
        if not labels:
            return None
        named = _fold(str(model or "").replace("_", " "))
        text = _fold(title)
        electric = fuel == "Eléctrico"

        found = self._series(labels, named, text, key)
        if found is None:
            base = self._base(labels, named, key)
            if base is not None:
                found = self._refine(labels, base, text, electric)
            elif named not in _NO_MODEL and named.split(" ")[0] not in _NO_MODEL:
                found = self._family(labels, named, text, electric)
            else:
                found = self._opening(labels, text, key, electric)
        return (self.brands[key], found) if found else None

    def _base(self, labels: list[_Label], named: str, key: str) -> _Label | None:
        texts = [named]
        texts += [named[len(word) + 1:] for word in (*_BRAND_WORDS.get(key, ()), key)
                  if named.startswith(word + " ")]
        if key == "dsautomobiles":
            texts += [f"ds {text}" for text in list(texts)]
        hits = [label for label in labels
                if any(label.anchored.search(text) for text in texts)]
        return max(hits, key=lambda label: len(" ".join(label.tokens)), default=None)

    def _refine(self, labels: list[_Label], base: _Label, text: str, electric: bool) -> str:
        best = (len(base.tokens), 0, base.name)
        for label in labels:
            if len(label.tokens) <= len(base.tokens) or not _contains(label.tokens, base.tokens):
                continue
            extra = _extra(label.tokens, base.tokens)
            if extra == ("m",) or (_needs_electric(extra) and not electric):
                continue
            match = label.regex.search(text)
            scattered = (all(len(token) >= _LONG_WORD for token in extra)
                         and all(re.search(rf"(?<![a-z]){token}(?![a-z])", text)
                                 for token in extra))
            if match or scattered:
                at = match.start() if match else len(text)
                best = max(best, (len(label.tokens), -at, label.name))
        return best[2]

    def _series(self, labels: list[_Label], named: str, text: str, key: str) -> str | None:
        exact = [label.name for label in labels if label.anchored.fullmatch(named)]
        if exact:
            return None
        series = _SERIES.search(named) if key == "bmw" else None
        if series:
            digit = series.group(1) or series.group(2)
            family = [label for label in labels
                      if (len(label.tokens) == 1 and re.fullmatch(rf"{digit}\d\d", label.tokens[0]))
                      or label.tokens in ((("m", digit)), ("m", f"{digit}50"))]
            return _leftmost(family, text) or ""
        klass = _CLASS.search(named)
        if not klass:
            return None
        letters = klass.group(1) or klass.group(2)
        letters = _FAMILY_ALIASES.get(letters, letters)
        family = [label for label in labels if label.tokens[0] == letters]
        if not family:
            return None
        hit = _leftmost([label for label in family if len(label.tokens) > 1], text)
        if hit:
            return hit
        numbers = {number for number in _BARE_NUMBER.findall(text)}
        named_so = {label.name for label in family
                    if len(label.tokens) > 1 and label.tokens[1] in numbers}
        if len(named_so) == 1:
            return named_so.pop()
        plain = [label.name for label in family if len(label.tokens) == 1]
        return plain[0] if plain and not named_so else ""

    def _family(self, labels: list[_Label], named: str, text: str, electric: bool) -> str | None:
        wanted = tuple(_TOKEN.findall(named))
        family = [label for label in labels if wanted and _contains(label.tokens, wanted)]
        family = [label for label in family
                  if electric or not _needs_electric(_extra(label.tokens, wanted))]
        if not family:
            return None
        if len({label.name for label in family}) == 1:
            return family[0].name
        hit = _leftmost(family, text)
        if hit:
            return hit
        words = set(_TOKEN.findall(text))
        whole = [label for label in family if set(label.tokens) <= words]
        longest = max((len(label.tokens) for label in whole), default=0)
        best = {label.name for label in whole if len(label.tokens) == longest}
        return best.pop() if len(best) == 1 else None

    def _opening(self, labels: list[_Label], text: str, key: str, electric: bool) -> str | None:
        for word in (*_BRAND_WORDS.get(key, ()), key):
            if text.startswith(word + " "):
                text = text[len(word) + 1:]
                break
        base = self._base(labels, text, key)
        return self._refine(labels, base, text, electric) if base else None


def _leftmost(labels: list[_Label], text: str) -> str | None:
    hits = []
    for label in labels:
        match = label.regex.search(text)
        if match:
            hits.append((-len(label.tokens), match.start(), label.name))
    return min(hits)[2] if hits else None
