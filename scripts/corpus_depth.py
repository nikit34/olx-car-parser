#!/usr/bin/env python3
r"""Снимок глубины выборки по моделям рынка, снятый с живого хаба цен.

    python3 scripts/corpus_depth.py --locale de --snapshot
    python3 scripts/corpus_depth.py --locale de --compare
    python3 scripts/corpus_depth.py --locale de --show 20

Зачем. Волна публикации (`INTL_WAVE_MODELS`, `SEO_WAVE_MODELS`) отбирает модели
по глубине выборки, поэтому состав корпуса решает, какие страницы вообще
существуют и попадают в карту сайта. Если обход собирает рынок непропорционально,
это видно только здесь: 19.12.2026 в немецком корпусе первым по глубине шел
грузовик Mercedes-Benz Atego (371 объявление), а Volkswagen Golf только
тридцатым (156).

Хаб цен каждой локали печатает у каждой модели медиану и размер выборки, то есть
ровно то число, по которому волна и сортирует. Снимать по нему дешевле и честнее,
чем по сборочному блобу: так меряется то, что видит читатель и поисковый робот.

Прибор нужен парный. Снимок до правки обхода и снимок через несколько дней после
нее отвечают на вопрос, разгреблась ли очередь ячеек, причем по медиане и по
хвосту, а не по одной модели.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "data" / "corpus_depth"

HOST = "carsbuyer.org"
HUBS = {"pt": ("precos", "preco"), "de": ("preise", "preis"),
        "fr": ("prix", "cote"), "it": ("prezzi", "prezzo")}
UA = "carsbuyer-corpus-depth/1.0"

ROW = re.compile(
    r'href="/(?P<loc>[a-z]{2})/(?P<seg>[a-z]+)/(?P<slug>[a-z0-9\-]+)"[^>]*>'
    r'(?P<label>[^<]*)<span class="mut">[^·]*·[^·]*·(?P<n>[^<]*)</span>'
)


def hub_url(locale: str, host: str = HOST) -> str:
    if locale not in HUBS:
        raise SystemExit(f"локаль {locale!r} не описана, есть: {', '.join(sorted(HUBS))}")
    return f"https://{host}/{locale}/{HUBS[locale][0]}"


def fetch(url: str, timeout: int = 40) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        raise SystemExit(f"{url} ответил {err.code}")
    except urllib.error.URLError as err:
        raise SystemExit(f"{url} недоступен: {err}")


def parse_hub(page: str, locale: str) -> list[dict]:
    """Слаг, подпись и размер выборки каждой модели хаба, без повторов."""
    want = HUBS[locale][1]
    seen, rows = set(), []
    for m in ROW.finditer(page):
        if m.group("loc") != locale or m.group("seg") != want:
            continue
        slug = m.group("slug")
        if slug in seen:
            continue
        seen.add(slug)
        digits = re.sub(r"\D", "", html.unescape(m.group("n")))
        if not digits:
            continue
        rows.append({"slug": slug, "label": m.group("label").strip(), "n": int(digits)})
    rows.sort(key=lambda r: (-r["n"], r["slug"]))
    return rows


def quantile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    i = max(0, min(len(sorted_vals) - 1, round(q * (len(sorted_vals) - 1))))
    return sorted_vals[i]


def summarise(rows: list[dict]) -> dict:
    vals = sorted(r["n"] for r in rows)
    return {
        "models": len(rows),
        "listings": sum(vals),
        "p25": quantile(vals, 0.25),
        "median": quantile(vals, 0.5),
        "p75": quantile(vals, 0.75),
        "deepest": rows[0]["slug"] if rows else None,
        "deepest_n": rows[0]["n"] if rows else 0,
        "at_least_60": sum(1 for v in vals if v >= 60),
        "at_least_150": sum(1 for v in vals if v >= 150),
    }


def snapshot_path(locale: str, when: str) -> Path:
    return HISTORY / f"{when}-{locale}.json"


def save_snapshot(locale: str, rows: list[dict], when: str, source: str) -> Path:
    HISTORY.mkdir(parents=True, exist_ok=True)
    path = snapshot_path(locale, when)
    path.write_text(json.dumps({
        "taken_at": when,
        "locale": locale,
        "source": source,
        "summary": summarise(rows),
        "models": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_snapshots(locale: str) -> list[dict]:
    if not HISTORY.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(HISTORY.glob(f"*-{locale}.json"))]


def render_summary(snap: dict, top: int = 10) -> str:
    s = snap["summary"]
    lines = [
        f"{snap['taken_at']}  {snap['locale']}  {s['models']} моделей, {s['listings']} объявлений",
        f"    глубина: медиана {s['median']}, четверти {s['p25']} и {s['p75']}",
        f"    моделей от 60 объявлений {s['at_least_60']}, от 150 {s['at_least_150']}",
    ]
    if top:
        lines.append(f"    самые глубокие {top}:")
        for i, r in enumerate(snap["models"][:top], 1):
            lines.append(f"      {i:>3}. {r['n']:>5}  {r['slug']}")
    return "\n".join(lines)


def render_compare(old: dict, new: dict, watch: list[str] | None = None) -> str:
    before = {r["slug"]: r["n"] for r in old["models"]}
    after = {r["slug"]: r["n"] for r in new["models"]}
    lines = [render_summary(old, top=0), render_summary(new, top=0), ""]

    o, n = old["summary"], new["summary"]
    lines.append(f"медиана глубины {o['median']} -> {n['median']}, "
                 f"моделей от 60 объявлений {o['at_least_60']} -> {n['at_least_60']}")

    shared = [s for s in after if s in before]
    grew = sum(1 for s in shared if after[s] > before[s])
    fell = sum(1 for s in shared if after[s] < before[s])
    lines.append(f"из {len(shared)} общих моделей выросли {grew}, упали {fell}, "
                 f"не изменились {len(shared) - grew - fell}")

    gone = sorted(set(before) - set(after))
    fresh = sorted(set(after) - set(before))
    if gone:
        lines.append(f"ушли из корпуса ({len(gone)}): {', '.join(gone[:8])}"
                     + (" и другие" if len(gone) > 8 else ""))
    if fresh:
        lines.append(f"появились ({len(fresh)}): {', '.join(fresh[:8])}"
                     + (" и другие" if len(fresh) > 8 else ""))

    rank_before = {r["slug"]: i for i, r in enumerate(old["models"], 1)}
    rank_after = {r["slug"]: i for i, r in enumerate(new["models"], 1)}
    for slug in watch or []:
        b, a = before.get(slug), after.get(slug)
        if b is None and a is None:
            lines.append(f"    {slug}: нет ни в одном замере")
        elif b is None:
            lines.append(f"    {slug}: появился, {a} объявлений, место {rank_after[slug]}")
        elif a is None:
            lines.append(f"    {slug}: пропал, было {b}")
        else:
            lines.append(f"    {slug}: {b} -> {a} объявлений, "
                         f"место {rank_before[slug]} -> {rank_after[slug]}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locale", default="de")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--snapshot", action="store_true", help="снять и сохранить замер")
    ap.add_argument("--compare", action="store_true", help="сравнить два последних замера")
    ap.add_argument("--show", type=int, default=10, help="сколько самых глубоких моделей печатать")
    ap.add_argument("--watch", default="volkswagen-golf,volkswagen-polo,opel-corsa,skoda-octavia,audi-a3",
                    help="модели, которые печатать отдельной строкой при сравнении")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()

    watch = [s.strip() for s in args.watch.split(",") if s.strip()]

    if args.compare:
        snaps = load_snapshots(args.locale)
        if len(snaps) < 2:
            print(f"замеров для {args.locale} меньше двух, сравнивать нечего", file=sys.stderr)
            return 1
        print(render_compare(snaps[-2], snaps[-1], watch))
        return 0

    url = hub_url(args.locale, args.host)
    rows = parse_hub(fetch(url), args.locale)
    if not rows:
        print(f"на {url} не нашлось ни одной модели с размером выборки, "
              "разметка хаба могла поменяться", file=sys.stderr)
        return 1

    if args.snapshot:
        path = snapshot_path(args.locale, args.date)
        if path.exists():
            print(f"замер за {args.date} уже есть: {path}", file=sys.stderr)
            return 1
        saved = save_snapshot(args.locale, rows, args.date, url)
        print(render_summary(json.loads(saved.read_text(encoding="utf-8")), args.show))
        print(f"\nснимок: {saved}")
        return 0

    print(render_summary({"taken_at": args.date, "locale": args.locale,
                          "summary": summarise(rows), "models": rows}, args.show))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
