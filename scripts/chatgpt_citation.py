#!/usr/bin/env python3
r"""Замер того, цитирует ли ChatGPT carsbuyer на целевых вопросах.

    python3 scripts/chatgpt_citation.py --locale de --ask
    python3 scripts/chatgpt_citation.py --locale de --ingest answers.json
    python3 scripts/chatgpt_citation.py --locale de --compare

Немецкая локаль дает около трех сессий из ChatGPT в неделю, поэтому рост даже
вдвое отличим от шума месяцами. Цитирование отвечает за один прогон: двенадцать
бинарных наблюдений вместо трех сессий в неделю.

Браузерную половину делает расширение Claude in Chrome, а не этот скрипт. Так
прогон идет в уже залогиненном Chrome, без отдельного профиля и без playwright,
а разбор ответа остается здесь, где он покрыт тестами и одинаков от замера к
замеру.

Порядок прогона:

1. `--ask` печатает адреса, по одному на вопрос. Каждый открывается во временном
   чате с подставленным вопросом, дальше Enter и ждать, пока ответ дорастет.
2. На каждой странице выполнить код, который печатает `--ask`. Он возвращает
   {"id", "chars", "found"}: расширение режет длинные строки, поэтому текст ответа
   через него не протащить, и сканирование делается на странице по списку имен из
   этого же конфига. Скрипт потом проверяет, что список был тот самый.
3. `--ingest` разбирает их, считает сводку и кладет снимок в data/citation_history.

Временный чат обязателен. В обычном память аккаунта подмешивает прошлые
разговоры, и замер перестает быть сравнимым с предыдущим.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "citation_questions.yaml"
HISTORY = ROOT / "data" / "citation_history"

CHAT_URL = "https://chatgpt.com/?temporary-chat=true&q={q}"
MIN_ANSWER_CHARS = 200
THIN_SAMPLE = 60
UA = "carsbuyer-citation/1.0"


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def questions_for(cfg: dict, locale: str) -> list[dict]:
    locales = cfg.get("locales") or {}
    if locale not in locales:
        raise SystemExit(f"локаль {locale!r} не описана в {CONFIG.name}, есть: {', '.join(sorted(locales))}")
    return locales[locale]["questions"]


def rivals_for(cfg: dict, locale: str | None = None) -> list[str]:
    block = (cfg.get("locales") or {}).get(locale) or {}
    return block.get("rivals") or cfg.get("rivals") or []


def chat_url(question: str) -> str:
    return CHAT_URL.format(q=quote(question))


def classify(answer: str, match: str, rivals: list[str]) -> dict:
    """Кого ответ упомянул. Чистая функция, на ней держится сравнимость замеров."""
    text = answer or ""
    found = [r for r in rivals if re.search(re.escape(r), text, re.I)]
    return {"cited": bool(re.search(re.escape(match), text, re.I)), "rivals": found}


def scan_snippet(cfg: dict, locale: str | None = None) -> str:
    """Код для браузера. Живет здесь, чтобы не переписываться заново на каждом замере."""
    names = json.dumps([cfg["match"], *rivals_for(cfg, locale)], ensure_ascii=False)
    return (
        "const t=document.querySelector('main').innerText;"
        f"const N={names};"
        "({id:'<ID>',chars:t.length,"
        "found:N.filter(n=>t.toLowerCase().includes(n.toLowerCase()))})"
    )


def ingest(cfg: dict, locale: str, captured: list[dict]) -> list[dict]:
    """Сводит находки с вопросами. Падает, если замер вышел несравнимым."""
    questions = {q["id"]: q for q in questions_for(cfg, locale)}
    seen = {c["id"] for c in captured}
    if seen != set(questions):
        missing = sorted(set(questions) - seen)
        extra = sorted(seen - set(questions))
        raise SystemExit(
            "ответы не совпали с вопросами, замер был бы несравним.\n"
            + (f"  нет ответа: {', '.join(missing)}\n" if missing else "")
            + (f"  лишние: {', '.join(extra)}\n" if extra else "")
        )
    match, rivals = cfg["match"], rivals_for(cfg, locale)
    known = {n.lower() for n in [match, *rivals]}
    by_id = {}
    for c in captured:
        if "answer" in c:
            verdict = classify(c["answer"], match, rivals)
            chars = len(c["answer"] or "")
        else:
            found = [f for f in (c.get("found") or [])]
            unknown = [f for f in found if f.lower() not in known]
            if unknown:
                raise SystemExit(
                    f"у {c['id']} в находках есть не из конфига: {', '.join(unknown)}. "
                    "Браузер сканировал другим списком, замер несравним"
                )
            verdict = {
                "cited": any(f.lower() == match.lower() for f in found),
                "rivals": [r for r in rivals if any(f.lower() == r.lower() for f in found)],
            }
            chars = int(c.get("chars") or 0)
        if chars < MIN_ANSWER_CHARS:
            raise SystemExit(
                f"ответ на {c['id']} длиной {chars} знаков, это обрывок. "
                "Скорее всего текст сняли до того, как ответ дорос"
            )
        by_id[c["id"]] = {**questions[c["id"]], **verdict, "chars": chars}
    return [by_id[q["id"]] for q in questions_for(cfg, locale)]


def tally(results: list[dict]) -> dict:
    """Сводка: сколько процитировано всего и по типу вопроса."""
    by_kind: dict[str, list[int]] = {}
    for r in results:
        hit, total = by_kind.setdefault(r["kind"], [0, 0])
        by_kind[r["kind"]] = [hit + (1 if r["cited"] else 0), total + 1]
    return {
        "cited": sum(1 for r in results if r["cited"]),
        "total": len(results),
        "by_kind": {k: {"cited": v[0], "total": v[1]} for k, v in sorted(by_kind.items())},
    }


def snapshot_path(locale: str, when: str) -> Path:
    return HISTORY / f"{when}-{locale}.json"


def save_snapshot(locale: str, results: list[dict], when: str) -> Path:
    HISTORY.mkdir(parents=True, exist_ok=True)
    path = snapshot_path(locale, when)
    path.write_text(json.dumps({
        "taken_at": when,
        "locale": locale,
        "instrument": "chatgpt.com, временный чат, Claude in Chrome",
        "summary": tally(results),
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_snapshots(locale: str) -> list[dict]:
    if not HISTORY.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(HISTORY.glob(f"*-{locale}.json"))]


def render_summary(snap: dict) -> str:
    s = snap["summary"]
    lines = [f"{snap['taken_at']}  {snap['locale']}  процитирован в {s['cited']} из {s['total']}"]
    for kind, v in s["by_kind"].items():
        lines.append(f"    {kind:<14} {v['cited']} из {v['total']}")
    return "\n".join(lines)


def render_compare(old: dict, new: dict) -> str:
    """Что изменилось между двумя замерами, по вопросам и по типам."""
    before = {r["id"]: r["cited"] for r in old["results"]}
    lines = [render_summary(old), render_summary(new), ""]
    moved = []
    for r in new["results"]:
        was = before.get(r["id"])
        if was is None:
            moved.append(f"    + новый вопрос  {r['id']}: {'цитируют' if r['cited'] else 'нет'}")
        elif was != r["cited"]:
            moved.append(f"    {'появился' if r['cited'] else 'пропал':<9} {r['id']}")
    gone = [i for i in before if i not in {r["id"] for r in new["results"]}]
    for i in gone:
        moved.append(f"    - вопрос убран  {i}")
    lines.append("сдвиги:" if moved else "сдвигов нет, ни один вопрос не поменял исход")
    lines += moved
    if gone or any(m.startswith("    + новый") for m in moved):
        lines.append("")
        lines.append("ВНИМАНИЕ: список вопросов изменился, замеры сравнимы только частично")
    return "\n".join(lines)


def render_ask(cfg: dict, questions: list[dict], locale: str | None = None) -> str:
    lines = [
        f"{len(questions)} вопросов. Каждый открыть, нажать Enter, дождаться конца ответа",
        "и выполнить на странице этот код, подставив id вопроса:",
        "",
        f"  {scan_snippet(cfg, locale)}",
        "",
        "Собрать результаты в JSON-список и скормить скрипту через --ingest.",
        "",
    ]
    for q in questions:
        lines.append(f"{q['id']}  ({q['kind']})")
        lines.append(f"  {q['text']}")
        lines.append(f"  {chat_url(q['text'])}")
    return "\n".join(lines)


def page_url(cfg: dict, page: str) -> str:
    return f"https://{cfg.get('host') or 'carsbuyer.org'}{page}.json"


def fetch_page(url: str) -> tuple[int, dict | None]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as err:
        return err.code, None
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError):
        return 0, None


def coverage(cfg: dict, questions: list[dict], fetcher=fetch_page) -> list[dict]:
    """Есть ли под вопросом страница и на какой выборке она стоит.

    Список вопросов, собранный из тех моделей, которые мы и так публикуем,
    меряет сам себя. Эта проверка кладет покрытие рядом с замером, чтобы
    перекос было видно в данных, а не только в голове.
    """
    rows = []
    for q in questions:
        page = q.get("page")
        if not page:
            rows.append({"id": q["id"], "kind": q["kind"], "page": None,
                         "status": None, "sample": None})
            continue
        status, doc = fetcher(page_url(cfg, page))
        rows.append({"id": q["id"], "kind": q["kind"], "page": page,
                     "status": status, "sample": (doc or {}).get("sample_size")})
    return rows


def render_coverage(rows: list[dict]) -> str:
    lines = ["под какими вопросами есть страница и на чем она стоит:", ""]
    weak = 0
    for r in rows:
        if r["page"] is None:
            lines.append(f"  {r['id']:<32} {r['kind']:<13} страницы нет по замыслу")
            continue
        if r["status"] != 200:
            note = f"HTTP {r['status']}"
            weak += 1
        elif r["sample"] is None:
            note = "в ответе нет размера выборки"
            weak += 1
        elif r["sample"] < THIN_SAMPLE:
            note = f"выборка {r['sample']}, это мало"
            weak += 1
        else:
            note = f"выборка {r['sample']}"
        lines.append(f"  {r['id']:<32} {r['kind']:<13} {r['page']}  {note}")
    lines.append("")
    lines.append("все страницы на месте" if not weak else f"вопросов без опоры: {weak}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locale", default="de")
    ap.add_argument("--ask", action="store_true", help="напечатать вопросы и адреса для прогона")
    ap.add_argument("--ingest", metavar="FILE", help="разобрать собранные ответы, - читает stdin")
    ap.add_argument("--compare", action="store_true", help="сравнить два последних замера")
    ap.add_argument("--coverage", action="store_true", help="проверить, есть ли страница под каждым вопросом")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()

    cfg = load_config()

    if args.coverage:
        print(render_coverage(coverage(cfg, questions_for(cfg, args.locale))))
        return 0

    if args.compare:
        snaps = load_snapshots(args.locale)
        if len(snaps) < 2:
            print(f"замеров для {args.locale} меньше двух, сравнивать нечего", file=sys.stderr)
            return 1
        print(render_compare(snaps[-2], snaps[-1]))
        return 0

    if args.ingest:
        path = snapshot_path(args.locale, args.date)
        if path.exists():
            print(f"замер за {args.date} уже есть: {path}", file=sys.stderr)
            return 1
        raw = sys.stdin.read() if args.ingest == "-" else Path(args.ingest).read_text(encoding="utf-8")
        results = ingest(cfg, args.locale, json.loads(raw))
        saved = save_snapshot(args.locale, results, args.date)
        print(render_summary(json.loads(saved.read_text(encoding="utf-8"))))
        print(f"\nснимок: {saved}")
        return 0

    print(render_ask(cfg, questions_for(cfg, args.locale), args.locale))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
