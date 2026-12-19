#!/usr/bin/env python3
r"""Замер того, цитирует ли ChatGPT carsbuyer на целевых вопросах.

    python3 scripts/chatgpt_citation.py --locale de --login
    python3 scripts/chatgpt_citation.py --locale de
    python3 scripts/chatgpt_citation.py --locale de --compare
    python3 scripts/chatgpt_citation.py --locale de --dry-run

Немецкая локаль дает около трех сессий из ChatGPT в неделю, поэтому рост даже
вдвое отличим от шума месяцами. Цитирование отвечает за один прогон: двенадцать
бинарных наблюдений вместо трех сессий в неделю.

Спрашиваем во временном чате. В обычном память аккаунта подмешивает в ответы
прошлые разговоры и замер перестает быть сравнимым с предыдущим.

Первый запуск требует --login один раз: откроется окно, вход делает человек,
сессия остается в профиле и дальше прогон идет без него.

Зависимость playwright не в requirements.txt намеренно, она нужна только здесь
и не должна попадать в сборку Worker:

    pip install playwright && python3 -m playwright install chromium
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "citation_questions.yaml"
HISTORY = ROOT / "data" / "citation_history"
PROFILE = ROOT / "data" / "chatgpt_profile"

CHAT_URL = "https://chatgpt.com/?temporary-chat=true&q={q}"
ANSWER_TIMEOUT_SEC = 110
STABLE_POLLS = 3
POLL_SEC = 1.5


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def questions_for(cfg: dict, locale: str) -> list[dict]:
    locales = cfg.get("locales") or {}
    if locale not in locales:
        raise SystemExit(f"локаль {locale!r} не описана в {CONFIG.name}, есть: {', '.join(sorted(locales))}")
    return locales[locale]["questions"]


def classify(answer: str, match: str, rivals: list[str]) -> dict:
    """Кого ответ упомянул. Чистая функция, на ней держится сравнимость замеров."""
    text = answer or ""
    found = [r for r in rivals if re.search(re.escape(r), text, re.I)]
    return {"cited": bool(re.search(re.escape(match), text, re.I)), "rivals": found}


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
        "instrument": "chatgpt.com, временный чат",
        "summary": tally(results),
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_snapshots(locale: str) -> list[dict]:
    if not HISTORY.exists():
        return []
    out = []
    for p in sorted(HISTORY.glob(f"*-{locale}.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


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
    gone = [i for i in before if i not in {r['id'] for r in new['results']}]
    for i in gone:
        moved.append(f"    - вопрос убран  {i}")
    lines.append("сдвиги:" if moved else "сдвигов нет, ни один вопрос не поменял исход")
    lines += moved
    if gone or any(m.startswith("    + новый") for m in moved):
        lines.append("")
        lines.append("ВНИМАНИЕ: список вопросов изменился, замеры сравнимы только частично")
    return "\n".join(lines)


def _sync_playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        raise SystemExit(
            "нужен playwright, он не в requirements.txt намеренно:\n"
            "    pip install playwright && python3 -m playwright install chromium"
        ) from None
    return sync_playwright


def ask_all(questions: list[dict], cfg: dict, headed: bool) -> list[dict]:
    sync_playwright = _sync_playwright()

    match, rivals = cfg["match"], cfg.get("rivals") or []
    results = []
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(PROFILE), headless=not headed)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        for i, q in enumerate(questions, 1):
            print(f"  [{i}/{len(questions)}] {q['id']}", file=sys.stderr)
            page.goto(CHAT_URL.format(q=quote(q["text"])), wait_until="domcontentloaded")
            page.wait_for_timeout(6000)
            page.keyboard.press("Enter")
            answer = wait_for_answer(page, q["text"])
            results.append({**q, **classify(answer, match, rivals), "chars": len(answer)})
        ctx.close()
    return results


def wait_for_answer(page, asked: str) -> str:
    """Ждет, пока текст ответа перестанет расти. Иначе замер поймает половину."""
    last, stable, waited = "", 0, 0.0
    while waited < ANSWER_TIMEOUT_SEC:
        page.wait_for_timeout(int(POLL_SEC * 1000))
        waited += POLL_SEC
        now = page.evaluate("document.querySelector('main') ? document.querySelector('main').innerText : ''")
        if now == last and len(now) > len(asked) + 200:
            stable += 1
            if stable >= STABLE_POLLS:
                return now
        else:
            stable = 0
        last = now
    print(f"    ответ не стабилизировался за {ANSWER_TIMEOUT_SEC} с, беру как есть", file=sys.stderr)
    return last


def do_login() -> None:
    sync_playwright = _sync_playwright()

    PROFILE.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(PROFILE), headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto("https://chatgpt.com/", wait_until="domcontentloaded")
        print("Войди в ChatGPT в открывшемся окне и закрой его. Сессия останется в профиле.")
        try:
            page.wait_for_event("close", timeout=600_000)
        except Exception:
            pass
        ctx.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locale", default="de")
    ap.add_argument("--login", action="store_true", help="разовый вход, открывает окно")
    ap.add_argument("--compare", action="store_true", help="сравнить два последних замера")
    ap.add_argument("--dry-run", action="store_true", help="показать вопросы и не спрашивать")
    ap.add_argument("--headed", action="store_true", help="прогон с видимым окном")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()

    if args.login:
        do_login()
        return 0

    cfg = load_config()

    if args.compare:
        snaps = load_snapshots(args.locale)
        if len(snaps) < 2:
            print(f"замеров для {args.locale} меньше двух, сравнивать нечего", file=sys.stderr)
            return 1
        print(render_compare(snaps[-2], snaps[-1]))
        return 0

    questions = questions_for(cfg, args.locale)

    if args.dry_run:
        for q in questions:
            print(f"  {q['kind']:<14} {q['text']}")
        print(f"\nвсего {len(questions)}, снимок лег бы в {snapshot_path(args.locale, args.date)}")
        return 0

    path = snapshot_path(args.locale, args.date)
    if path.exists():
        print(f"замер за {args.date} уже есть: {path}", file=sys.stderr)
        return 1

    results = ask_all(questions, cfg, headed=args.headed)
    saved = save_snapshot(args.locale, results, args.date)
    print(render_summary(json.loads(saved.read_text(encoding="utf-8"))))
    print(f"\nснимок: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
