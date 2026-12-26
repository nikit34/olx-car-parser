from __future__ import annotations

import re
from functools import partial

from src.analytics.text_signals import _clean

_AMOUNT = r"(?<![\d.,])(\d{1,3}(?:[ .]\d{3})+|\d{3,6})(?:[.,]\d{1,2})?(?!\d)"
_EURO = r"\s*(?:€|eur\w*\.?)?\s*"
_LOAN = (r"(?:cr[ée]dito|financiamento|leasing|renting|d[ií]vida|"
         r"posi[çc][ãa]o\s+contratual)")
_PRICE_WORD = r"(?:pre[çc]o|valor|pvp)"
_STATED = r"(?:anunciado|apresentado|indicado|solicitado|pedido|v[áa]lido)"


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


_AMOUNT_BEFORE = _rx(_AMOUNT + _EURO + r"[\s(\-–:]*$")
_AMOUNT_AFTER = _rx(r"^[\s:=\-–(]*(?:de\s+|desde\s+|[ée]\s+)?(?:€|eur\w*\.?)?\s*" + _AMOUNT)
_OPTIONAL = _rx(r"\b(?:possib\w*|poss[ií]ve\w*|pode\w*|aceit\w*|op[çc][ãa]o|"
                r"alternativa|ou)\b")
_NEGATED = _rx(r"\b(?:sem|n[ãa]o|nem|nenhum\w*|livres?\s+de|isent\w+\s+de)\b")

_VAT_ON_TOP = _rx(
    r"acresc\w+\s+(?:ainda\s+)?(?:o\s+|d[eo]\s+|ao\s+)?(?:valor\s+do\s+)?iva\b|"
    r"\biva\s+n[ãa]o\s+(?:est[áa]\s+)?inclu[ií]do"
)
_NET_PRICE = _rx(
    _PRICE_WORD + r"\s+(?:sem|s/)\s*iva\b(?!\s*(?:dedut|det|recuper|discrimin))|"
    + _PRICE_WORD + r"(?:\s+" + _STATED + r")?\s*(?:\+|mais)\s*iva\b"
)
_PLUS_VAT = _rx(r"(?:\+|\bmais\b)\s*(?:o\s+)?iva\b")

_LOAN_ON_TOP = _rx(
    r"(?:\+|\bmais\b|\bacresce\w*)\s*(?:o\s+)?(?:restante\s+|valor\s+d[eo]\s+)?"
    r"(?:cr[ée]dito\s+(?:associad\w*|no\s+valor|em\s+curso|restante|existente|atual|"
    r"por\s+(?:pagar|liquidar))|d[ií]vida|"
    r"(?:presta[çc][õo]es|mensalidades|parcelas)\s+de\s+\d)|"
    + _PRICE_WORD + r"\s+" + _STATED + r"\s+[ée]\s+(?:apenas\s+|s[óo]\s+)?"
    r"(?:o\s+valor\s+d[ae]\s+|o\s+d[ae]\s+|a\s+)?entrada\b"
)
_LOAN_HANDOVER = _rx(
    r"\bassum(?:e|a|ir|indo)\s+(?:[oa]s?\s+)?(?:contrato\s+d[eo]\s+|restante\s+d[oa]\s+)?"
    r"(?:" + _LOAN + r"|restante\b|presta[çc][õo]es|mensalidades|parcelas)|"
    r"\b(?:repass\w+|trespass\w+|passo|cedo|ceder)\s+(?:d[eoa]\s+|[oa]\s+)?(?:meu\s+)?"
    r"(?:contrato\s+d[eo]\s+)?" + _LOAN + r"|"
    r"\b(?:ced[êe]ncia|cess[ãa]o|transfer[êe]ncia)\s+(?:contratual\s+)?(?:d[eoa]\s+)?"
    r"(?:contrato\s+(?:d[eo]\s+)?)?" + _LOAN
)

_PAY_IN_FULL = _rx(
    r"\b(?:totalidade|liquida\w*|pronto\s+pagamento|[àa]\s+vista)\b|"
    + _PRICE_WORD + r"\s+(?:global|total)\b"
)
_LOAN_SETTLED = _rx(
    r"\b(?:liquidad|pag|amortizad|quitad)[oa]\s+(?:n[oa]|com\s+a|aquando\s+da)\s+"
    r"(?:(?:ac?to|momento|altura|dia)\s+(?:d[ea]\s+)?)?(?:venda|compra|transa[çc][ãa]o)\b"
)

_WITH_TRADE_IN = _rx(
    r"(?:\bmas\s+|\bs[óo]\s+|\bapenas\s+)?\bcom\s+(?:a\s+|sua\s+|uma\s+)?retomas?\b"
    r"(?!\s*(?:acresce|soma|mais|\+|a\s+negociar))"
)
_CONDITIONAL_PRICE = _rx(
    _PRICE_WORD + r"\s+" + _STATED + r"\s+(?:[ée]\s+)?(?:apenas\s+|s[óo]\s+)?"
    r"(?:com|para|mediante)\s+(?:a\s+|o\s+)?(?:retoma|financiamento)\b"
    r"(?!\s*(?:acresce|soma|mais|\+))"
)

_REAL = r"(?:real|verdadeir[oa]|corr?ec?t[oa]|cert[oa]|oficial)"
_LABELLED_PRICE = _rx(
    r"\b(?:pre[çc]o|valor)(?P<label>(?:\s+(?:" + _REAL + r"|final|pedido|fixo|"
    r"negoci[áa]vel|ajustado|[ée]|de\s+venda|para\s+venda(?:\s+r[áa]pida)?|"
    r"d[oa]\s+(?:carro|carrinha|viatura|ve[ií]culo)))*)"
    r"[\s:=\-–]*(?:€|eur\w*\.?)?\s*"
    r"(?:" + _AMOUNT + r"(?!\s*(?:km|kms|quil[óo]m\w*|cv)\b)|(?<!\d)(?P<mil>\d{1,3})\s*(?:mil|k)\b"
    r"(?!\s*(?:km|kms|quil[óo]m\w*)\b))"
    r"(?:\s*(?:€|eur(?:os?)?\b))?"
)
_NEW_CAR = _rx(r"\bnov[oa]s?\b")
_LISTED_PRICE_EXCUSE = _rx(
    r"\b(?:olx|stand\s?virtual|site|plataforma)\s+n[ãa]o\s+(?:me\s+)?(?:deix\w+|permit\w+)\s+"
    r"(?:(?:colocar|p[ôo]r|meter|inserir|publicar|anunciar)\s+)?"
    r"(?:por\s+mais|(?:[oa]\s+)?(?:valor|pre[çc]o)|mais\s+(?:de|do\s+que))\b|"
    r"\bn[ãa]o\s+(?:estava\s+|estou\s+|est[áa]\s+|consig\w+\s+|consegu\w+\s+|deix\w+\s+|"
    r"permit\w+\s+|d[áa]\s+para\s+)+(?:a\s+)?(?:colocar|p[ôo]r|meter|inserir|publicar|anunciar)\s+"
    r"(?:o\s+)?(?:valor|pre[çc]o)\s+" + _REAL + r"\b|"
    r"\b(?:coloquei|pus|meti)\s+(?:esse|este|o)\s+(?:valor|pre[çc]o)\s+para\s+n[ãa]o\s+pagar\b"
)
_TEXT_PRICE_RATIO = 1.5
_REDUCED_PRICE_RATIO = 4
_REAL_PRICE_RATIO = 1.1

_RENTED = _rx(r"\balug\w+")
_BATTERY = _rx(r"\bbater[ií]as?\b")


def _amount(match: re.Match | None) -> float | None:
    return float(re.sub(r"\D", "", match.group(1))) if match else None


def _is_asking(amount: float | None, price: float) -> bool:
    return amount is not None and abs(amount - price) <= price * 0.01


def _net_of_vat(text: str, price: float) -> str | None:
    for m in _NET_PRICE.finditer(text):
        net = _amount(_AMOUNT_AFTER.search(text[m.end():m.end() + 25]))
        if net is not None and not _is_asking(net, price):
            return None
    for pattern, stands_alone in ((_NET_PRICE, True), (_VAT_ON_TOP, True), (_PLUS_VAT, False)):
        for m in pattern.finditer(text):
            before = text[max(0, m.start() - 30):m.start()]
            if _NEGATED.search(before[-6:]):
                continue
            amount = _amount(_AMOUNT_BEFORE.search(before))
            if amount is None and stands_alone:
                same_sentence = re.split(r"[.!?;]\s", before)[-1]
                amounts = list(re.finditer(_AMOUNT, same_sentence))
                amount = _amount(amounts[-1]) if amounts else None
            if amount is None and stands_alone:
                amount = _amount(_AMOUNT_AFTER.search(text[m.end():m.end() + 25]))
            if _is_asking(amount, price) or (amount is None and stands_alone):
                return m.group(0)
    return None


def _asking_pays_in_full(text: str, price: float) -> bool:
    return any(
        _is_asking(_amount(amount), price)
        for m in _PAY_IN_FULL.finditer(text)
        for amount in re.finditer(_AMOUNT, text[max(0, m.start() - 25):m.end() + 40])
    )


def _loan_left(text: str, price: float) -> str | None:
    m = _LOAN_ON_TOP.search(text)
    if m:
        return m.group(0)
    if _LOAN_SETTLED.search(text) or _asking_pays_in_full(text, price):
        return None
    left = None
    for m in _LOAN_HANDOVER.finditer(text):
        before = text[max(0, m.start() - 45):m.start()]
        if _OPTIONAL.search(before):
            return None
        if not left and not _NEGATED.search(before[-12:]):
            left = m.group(0)
    return left


def _needs_trade_in(text: str, price: float) -> str | None:
    m = _CONDITIONAL_PRICE.search(text)
    if m:
        return m.group(0)
    for m in _WITH_TRADE_IN.finditer(text):
        after = _amount(_AMOUNT_AFTER.search(text[m.end():m.end() + 25]))
        if _is_asking(after, price):
            return m.group(0)
        if after is not None and after > price:
            continue
        before = text[max(0, m.start() - 30):m.start()]
        if _is_asking(_amount(_AMOUNT_BEFORE.search(before)), price):
            return m.group(0)
    return None


def _rented_battery(text: str, _price: float) -> str | None:
    rented = None
    for m in _RENTED.finditer(text):
        before = text[max(0, m.start() - 35):m.start()]
        near = before + text[m.start():m.end() + 25]
        if not _BATTERY.search(near):
            continue
        if _NEGATED.search(before):
            return None
        rented = rented or m.group(0)
    return rented


def _labelled_amount(match: re.Match) -> float:
    if match.group("mil"):
        return float(match.group("mil")) * 1000
    return _amount(re.search(_AMOUNT, match.group(0)))


def _higher_in_text(text: str, price: float, first_price: float | None = None) -> str | None:
    stated = [(m, _labelled_amount(m)) for m in _LABELLED_PRICE.finditer(text)
              if not _NEW_CAR.search(text[max(0, m.start() - 20):m.end() + 12])]
    higher = [(m, amount) for m, amount in stated if amount >= price * _REAL_PRICE_RATIO]
    excuse = _LISTED_PRICE_EXCUSE.search(text)
    if excuse:
        return higher[0][0].group(0) if higher else excuse.group(0)
    for m, _ in higher:
        if re.search(_REAL, m.group("label"), re.IGNORECASE):
            return m.group(0)
    if any(_is_asking(amount, price) for _, amount in stated):
        return None
    reduced = first_price is not None and first_price > price * 1.01
    ratio = _REDUCED_PRICE_RATIO if reduced else _TEXT_PRICE_RATIO
    for m, amount in higher:
        if amount >= price * ratio:
            return m.group(0)
    return None


def incomplete_price(title, description, price, first_price=None) -> tuple[str, str] | None:
    text = re.sub(r"\s+", " ", f"{_clean(title)} {_clean(description)}").strip()
    if not text or not price or price <= 0:
        return None
    price = float(price)
    checks = (("loan", _loan_left), ("vat", _net_of_vat),
              ("tradein", _needs_trade_in), ("battery", _rented_battery),
              ("listed", partial(_higher_in_text, first_price=first_price)))
    for kind, check in checks:
        phrase = check(text, price)
        if phrase:
            phrase = phrase.strip().lower()
            if kind == "tradein" and "financiamento" in phrase:
                kind = "financing"
            return kind, phrase
    return None


def incomplete_price_phrase(title, description, price, first_price=None) -> str | None:
    found = incomplete_price(title, description, price, first_price)
    return found[1] if found else None
