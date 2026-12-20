import base64
import datetime as dt
import json

import pytest

from scripts import monitor_digest as md


NOW = dt.datetime(2026, 9, 3, 8, 0, tzinfo=dt.timezone.utc)


def fake_fetch(responses):
    def fetch(url, headers=None, timeout=30):
        for key, value in responses.items():
            if key in url:
                return value
        return 404, b""
    return fetch


def test_site_check_flags_bad_status_and_thin_sitemap():
    fetch = fake_fetch({
        "/sitemap.xml": (200, b"<loc>a</loc><loc>b</loc>"),
        "/vender": (500, b""),
        "/relatorio-valor-venal": (503, b""),
        "carsbuyer.org": (200, b"ok"),
    })
    lines, warnings = md.check_site(fetch)
    assert "sitemap 2" in lines[0]
    assert any("sitemap" in w for w in warnings)
    assert any("/vender" in w for w in warnings)
    assert any("/relatorio-valor-venal" in w for w in warnings)


def test_site_check_is_quiet_when_healthy():
    fetch = fake_fetch({
        "/sitemap.xml": (200, b"<loc>x</loc>" * 1200),
        "carsbuyer.org": (200, b"ok"),
    })
    _, warnings = md.check_site(fetch)
    assert warnings == []


def test_release_age_warns_when_stale():
    payload = {"assets": [
        {"name": "models.json", "updated_at": "2026-09-02T20:00:00Z"},
        {"name": "hot_deals_all.json", "updated_at": "2026-09-02T22:30:00Z"},
    ]}
    fetch = fake_fetch({"releases/tags/latest-data": (200, json.dumps(payload).encode())})
    lines, warnings = md.check_release(fetch, None, NOW)
    assert "9.5 ч" in lines[0]
    assert warnings


def test_leads_summary_counts_fresh_only():
    leads = {"leads": [
        {"ts": "2026-09-03T07:30:00Z", "name": "Renault Clio", "ano": 2014, "distrito": "Braga"},
        {"ts": "2026-08-30T07:30:00Z", "name": "Opel Corsa", "ano": 2016, "distrito": "Porto"},
    ]}
    fetch = fake_fetch({"leads.json": (200, json.dumps(leads).encode())})
    lines, warnings, fresh = md.leads_summary(fetch, "u", "p", NOW)
    assert fresh == 1
    assert "всего 2" in lines[0] and "Renault Clio 2014 Braga" in lines[0]
    assert warnings == []


def test_leads_summary_without_credentials_does_not_fetch():
    lines, warnings, fresh = md.leads_summary(fake_fetch({}), None, None, NOW)
    assert fresh == 0 and warnings == [] and "нет доступа" in lines[0]


def test_leads_summary_reports_cases_by_source_without_customer_details():
    def report(ts, source=None):
        return {
            "tipo": "relatorio",
            "ts": ts,
            "pilot_source": source,
            "name": "Nome do cliente",
            "email": "cliente@example.com",
            "modelo": "Mercedes",
            "distrito": "Lisboa",
            "offer_venal": 5555.45,
            "claim_type": "danos-proprios",
        }

    leads = {"leads": [
        report("2026-09-03T07:30:00Z", "google_search"),
        report("2026-09-02T08:00:00Z", "partner"),
        report("2026-09-02T00:00:00Z", "organic"),
        report("2026-08-29T00:00:00Z", "direct"),
        report("2026-09-01T00:00:00Z"),
        report("2026-09-01T00:00:00Z", "private@example.com"),
        report("2026-08-27T07:59:59Z", "google_search"),
        report("2026-09-03T09:00:00Z", "google_search"),
        report("2026-09-03T07:30:00", "google_search"),
        {"ts": "2026-09-03T07:30:00Z", "name": "Renault Clio"},
    ]}
    fetch = fake_fetch({"leads.json": (200, json.dumps(leads).encode())})
    lines, warnings, fresh = md.leads_summary(fetch, "u", "p", NOW)
    assert fresh == 3 and not warnings
    assert "Renault Clio" in lines[0]
    assert lines[1] == (
        "Заявки на отчёт за 24 ч — 2 (google_search 1, partner 1)"
        " · за 7 дней — 6 (без метки 2, direct 1, google_search 1, organic 1, partner 1)"
    )
    for customer_detail in ("Nome do cliente", "@example.com", "Mercedes", "Lisboa", "5555.45", "danos-proprios"):
        assert customer_detail not in "\n".join(lines)


def test_leads_summary_reports_zero_before_the_first_case():
    fetch = fake_fetch({"leads.json": (200, b'{"leads": []}')})
    lines, warnings, fresh = md.leads_summary(fetch, "u", "p", NOW)
    assert not warnings and fresh == 0
    assert lines[1] == "Заявки на отчёт за 24 ч — 0 · за 7 дней — 0"


def test_watched_senders_and_forwarded_mailbox():
    assert md.is_watched("Flexicar Porto <porto@flexicar.pt>", "permikov134@yandex.ru")
    assert md.is_watched("Someone <x@example.com>", "Ola <ola@carsbuyer.org>")
    assert not md.is_watched("LinkedIn <news@linkedin.com>", "permikov134@yandex.ru")


def test_gsc_page_buckets():
    rows = [
        {"keys": ["https://carsbuyer.org/pt/preco/opel-corsa/2016"], "impressions": 100, "clicks": 3},
        {"keys": ["https://carsbuyer.org/pt/preco/opel-corsa"], "impressions": 50, "clicks": 0},
        {"keys": ["https://carsbuyer.org/pt/vender/opel-corsa"], "impressions": 20, "clicks": 1},
    ]
    total, year, vender = md.summarise_pages(rows)
    assert total["impr"] == 170 and year["impr"] == 100 and vender["clicks"] == 1
    assert round(md.ctr(year), 1) == 3.0


def test_digest_puts_warnings_first_and_stays_under_telegram_limit():
    text = md.build_digest(NOW, [["Сайт: ok"], ["x" * 5000]], ["sitemap мал"])
    assert text.startswith("⚠️")
    assert "sitemap мал" in text.splitlines()[1]
    assert len(text) <= 4000


def test_dated_reminders_only_inside_their_windows():
    assert md.dated_reminders(dt.date(2026, 9, 28)) == []
    assert md.dated_reminders(dt.date(2026, 10, 4)) == []
    assert "ответы" in md.dated_reminders(dt.date(2026, 10, 5))[0]
    assert md.dated_reminders(dt.date(2026, 10, 4)) == []
    assert md.dated_reminders(dt.date(2026, 10, 6)) == [md.REMINDERS[0][2]]
    assert "сжатия" in md.dated_reminders(dt.date(2026, 10, 7))[1]
    assert "4864" in md.dated_reminders(dt.date(2026, 10, 11))[0]
    assert md.dated_reminders(dt.date(2026, 10, 12)) == []
    assert "/comparar" in md.dated_reminders(dt.date(2026, 10, 19))[0]
    assert "заморозки" in md.dated_reminders(dt.date(2026, 10, 28))[0]
    assert "PARTILHAR" in md.dated_reminders(dt.date(2026, 10, 28))[1]
    assert "стенд" in md.dated_reminders(dt.date(2026, 10, 28))[2]
    assert ["стенд" in r for r in md.dated_reminders(dt.date(2026, 10, 29))] == [False, True]
    assert ["стенд" in r for r in md.dated_reminders(dt.date(2026, 10, 30))] == [True]
    assert md.dated_reminders(dt.date(2026, 10, 31)) == []


def test_clicks_summary_reports_yesterday_and_the_week():
    days = {"days": {"2026-09-02": {"ano": 3, "avaliar": 1}, "2026-08-20": {"ano": 9}, "2026-09-03": {"ano": 1}}}
    fetch = fake_fetch({"clicks.json": (200, json.dumps(days).encode())})
    lines, fresh = md.clicks_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert fresh == 4
    assert "вчера 4 (ano 3, avaliar 1)" in lines[0] and "за 7 дней 4" in lines[0]
    lines, fresh = md.clicks_summary(fetch, "u", "p", dt.date(2026, 9, 10))
    assert fresh == 0 and "вчера 0" in lines[0] and "за 7 дней 1" in lines[0]


def test_clicks_summary_separates_dropped_hits_from_live_ones():
    payload = {
        "days": {"2026-09-02": {"ano": 2}},
        "drops": {"2026-09-02": {"prefetch": 9, "bot": 3}, "2026-08-01": {"bot": 99}},
        "hits": [
            {"t": "2026-09-02T10:00:00Z", "drop": None, "net": "Vodafone Portugal"},
            {"t": "2026-09-02T11:00:00Z", "drop": None, "net": "Vodafone Portugal"},
            {"t": "2026-09-02T12:00:00Z", "drop": "prefetch", "net": "Google LLC"},
            {"t": "2026-07-01T12:00:00Z", "drop": None, "net": "MEO"},
        ],
    }
    fetch = fake_fetch({"clicks.json": (200, json.dumps(payload).encode())})
    lines, fresh = md.clicks_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert fresh == 2
    assert "отсеяно 12 (prefetch 9, bot 3)" in lines[0]
    assert "99" not in lines[0]
    assert lines[1] == "Откуда шли живые клики: Vodafone Portugal 2"


def test_sell_summary_counts_live_clicks_and_says_whose_cars():
    payload = {
        "days": {"2026-09-02": {"modelo": 2, "anuncio": 1}, "2026-08-10": {"modelo": 4}},
        "drops": {"2026-09-02": {"bot": 5}},
        "hits": [
            {"t": "2026-09-02T10:00:00Z", "drop": None, "m": "vw-golf", "y": 2015, "region": "Lisbon", "net": "MEO", "ua": "a"},
            {"t": "2026-09-02T10:02:00Z", "drop": None, "m": "vw-golf", "y": 2015, "region": "Lisbon", "net": "MEO", "ua": "a"},
            {"t": "2026-09-02T11:00:00Z", "drop": None, "m": None, "y": None, "region": None, "country": "PT", "net": "NOS", "ua": "b"},
            {"t": "2026-09-02T12:00:00Z", "drop": "bot", "m": "bmw-320", "y": None, "region": "Porto", "net": "Google LLC", "ua": "g"},
        ],
    }
    fetch = fake_fetch({"sell.json": (200, json.dumps(payload).encode())})
    lines, fresh = md.sell_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert fresh == 3
    assert lines[0] == "Хотят продать стенду: вчера 3 (modelo 2, anuncio 1), за 7 дней 3, всего 7; отсеяно 5 (bot 5)"
    assert lines[1] == "Живые клики за 30 дней (3): ≈2 разных браузеров; машины: vw-golf/2015 2; откуда: Lisbon 2, PT 1"


def test_sell_summary_is_one_quiet_line_before_the_first_click():
    fetch = fake_fetch({"sell.json": (200, json.dumps({"days": {}, "drops": {}, "hits": []}).encode())})
    lines, fresh = md.sell_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert fresh == 0 and lines == ["Хотят продать стенду: вчера 0, за 7 дней 0, всего 0"]
    lines, fresh = md.sell_summary(fake_fetch({}), "u", "p", dt.date(2026, 9, 3))
    assert fresh == 0 and lines == ["Хотят продать стенду: sell.json отвечает 404"]
    assert md.sell_summary(fake_fetch({}), "", "", dt.date(2026, 9, 3)) == (["Хотят продать стенду: нет доступа"], 0)


def test_gsc_failure_says_what_google_actually_answered():
    adc = json.dumps({"client_id": "c", "client_secret": "s", "refresh_token": "r"})

    def refused(url, payload, headers=None, timeout=30):
        return 400, json.dumps({
            "error": "invalid_grant",
            "error_description": "Token has been expired or revoked.",
        }).encode()

    lines, warns = md.gsc_summary(refused, adc, dt.date(2026, 9, 13))
    line = lines[0]
    assert warns, "отказ Search Console не попал в предупреждения"
    assert "invalid_grant" in line and "revoked" in line
    assert "не удалось получить токен" not in line

    def offline(url, payload, headers=None, timeout=30):
        return 0, b"<urlopen error timed out>"

    assert "сеть" in md.gsc_summary(offline, adc, dt.date(2026, 9, 13))[0][0]

    half = json.dumps({"client_id": "c", "refresh_token": "r"})
    line = md.gsc_summary(refused, half, dt.date(2026, 9, 13))[0][0]
    assert "client_secret" in line, "a half-pasted secret must name the missing field"


def test_gsc_signs_a_service_account_assertion_google_would_accept():
    crypto = pytest.importorskip("cryptography", reason="подпись JWT требует cryptography")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    adc = json.dumps({
        "type": "service_account", "client_email": "bot@proj.iam.gserviceaccount.com",
        "private_key": pem, "token_uri": "https://oauth2.googleapis.com/token",
    })

    seen = {}

    def post(url, payload, headers=None, timeout=30):
        if url.endswith("/token"):
            seen.update(payload)
            return 200, json.dumps({"access_token": "t"}).encode()
        seen["headers"] = headers or {}
        if url == md.INSPECT_API:
            return 200, json.dumps({"inspectionResult": {"indexStatusResult": {
                "coverageState": "Submitted and indexed",
                "indexingState": "INDEXING_ALLOWED"}}}).encode()
        return 200, json.dumps({"rows": []}).encode()

    lines, warns = md.gsc_summary(post, adc, dt.date(2026, 9, 13))
    assert warns == [] and "Search Console 04.09" in lines[0]
    assert seen["grant_type"] == "urn:ietf:params:oauth:grant-type:jwt-bearer"

    head, body, sig = seen["assertion"].split(".")

    def unpad(chunk):
        return json.loads(base64.urlsafe_b64decode(chunk + "=" * (-len(chunk) % 4)))

    assert unpad(head) == {"alg": "RS256", "typ": "JWT"}
    claims = unpad(body)
    assert claims["iss"] == "bot@proj.iam.gserviceaccount.com"
    assert claims["scope"] == md.GSC_SCOPE
    assert claims["exp"] - claims["iat"] == 3600
    key.public_key().verify(
        base64.urlsafe_b64decode(sig + "=" * (-len(sig) % 4)),
        f"{head}.{body}".encode(), padding.PKCS1v15(), hashes.SHA256(),
    )
    assert "x-goog-user-project" not in seen["headers"], \
        "квота-проект от ADC не должна уезжать с сервисным аккаунтом"


def test_gsc_service_account_without_a_key_says_which_field_is_missing():
    adc = json.dumps({"type": "service_account", "client_email": "bot@proj.iam.gserviceaccount.com"})

    def unused(url, payload, headers=None, timeout=30):
        raise AssertionError("до сети дойти не должно")

    lines, warns = md.gsc_summary(unused, adc, dt.date(2026, 9, 13))
    assert "private_key" in lines[0] and warns


def test_gsc_reports_a_rejected_query_separately_from_a_rejected_token():
    adc = json.dumps({"client_id": "c", "client_secret": "s", "refresh_token": "r"})

    def post(url, payload, headers=None, timeout=30):
        if url.endswith("/token"):
            return 200, json.dumps({"access_token": "t"}).encode()
        return 403, json.dumps({"error": {"status": "PERMISSION_DENIED", "message": "User does not have permission"}}).encode()

    line = md.gsc_summary(post, adc, dt.date(2026, 9, 13))[0][0]
    assert "запрос отклонён" in line and "PERMISSION_DENIED" in line


def test_ai_summary_counts_the_week_and_names_the_cited_pages():
    payload = {
        "days": {
            "2026-09-02": {"chatgpt-user": 4, "gptbot": 11},
            "2026-09-01": {"chatgpt-user": 1},
            "2026-07-01": {"chatgpt-user": 999},
        },
        "hits": [
            {"t": "2026-09-02T09:00:00Z", "agent": "chatgpt-user", "path": "/preco/citroen-c3/2018"},
            {"t": "2026-09-02T10:00:00Z", "agent": "chatgpt-user", "path": "/preco/citroen-c3/2018"},
            {"t": "2026-09-01T10:00:00Z", "agent": "chatgpt-user", "path": "/avaliar"},
            {"t": "2026-07-01T10:00:00Z", "agent": "chatgpt-user", "path": "/mercado"},
        ],
    }
    fetch = fake_fetch({"ai.json": (200, json.dumps(payload).encode())})
    lines = md.ai_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert "за 7 дней: 16" in lines[0]
    assert "chatgpt-user 5" in lines[0] and "gptbot 11" in lines[0]
    assert "999" not in lines[0]
    assert lines[1].startswith("В живых ответах (3):")
    assert "/preco/citroen-c3/2018 2" in lines[1] and "/mercado" not in lines[1]


def test_ai_summary_says_so_when_no_agent_came():
    fetch = fake_fetch({"ai.json": (200, json.dumps({"days": {}, "hits": []}).encode())})
    lines = md.ai_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert len(lines) == 1 and "ни одного захода" in lines[0]


def test_clicks_summary_stays_quiet_when_nothing_was_dropped():
    payload = {"days": {"2026-09-02": {"ano": 1}}, "drops": {}, "hits": []}
    fetch = fake_fetch({"clicks.json": (200, json.dumps(payload).encode())})
    lines, _ = md.clicks_summary(fetch, "u", "p", dt.date(2026, 9, 3))
    assert len(lines) == 1 and "отсеяно" not in lines[0]


def _cf_post(workers, googlebot, fail=None):
    def post(url, payload, headers=None, timeout=30):
        assert headers["Authorization"] == "Bearer t"
        if fail:
            return fail
        if "workersInvocationsAdaptive" in payload["query"]:
            rows = [{"sum": {"requests": n}, "dimensions": {"status": s}} for s, n in workers.items()]
            return 200, json.dumps({"data": {"viewer": {"accounts": [{"workersInvocationsAdaptive": rows}]}}}).encode()
        rows = [{"count": n, "dimensions": {"edgeResponseStatus": c}} for c, n in googlebot.items()]
        return 200, json.dumps({"data": {"viewer": {"zones": [{"httpRequestsAdaptiveGroups": rows}]}}}).encode()
    return post


def test_worker_health_quiet_day_has_no_warning():
    lines, warns = md.worker_health(_cf_post({"success": 18715, "exceededResources": 7}, {200: 60, 301: 37, 404: 1}),
                                    "t", dt.date(2026, 9, 27))
    assert lines == ["Воркер 27.09: 18722 запросов, превышений CPU 7", "• Googlebot: 98 запросов, 5xx 0, 404 1"]
    assert warns == []


def test_worker_health_warns_on_cpu_limit_and_googlebot_errors():
    lines, warns = md.worker_health(_cf_post({"success": 9000, "exceededResources": 333}, {200: 50, 503: 9}),
                                    "t", dt.date(2026, 9, 18))
    assert any("333 превышений CPU" in w for w in warns)
    assert any("9 ответов 5xx" in w for w in warns)


def test_worker_health_says_why_cloudflare_refused():
    lines, warns = md.worker_health(_cf_post({}, {}, fail=(200, json.dumps({"errors": [{"message": "not authorized"}]}).encode())),
                                    "t", dt.date(2026, 9, 27))
    assert "not authorized" in lines[0] and "not authorized" in warns[0]


def test_worker_health_without_a_token_stays_quiet():
    lines, warns = md.worker_health(None, None, dt.date(2026, 9, 27))
    assert "CF_API_TOKEN" in lines[0] and warns == []


def test_search_console_is_read_on_an_ordinary_weekday(monkeypatch, capsys):
    wednesday = dt.datetime(2026, 12, 16, 8, 0, tzinfo=dt.timezone.utc)
    assert wednesday.weekday() != 0

    asked = []
    monkeypatch.setattr(md, "check_site", lambda fetch: ([], []))
    monkeypatch.setattr(md, "check_release", lambda fetch, token, now: ([], []))
    monkeypatch.setattr(md, "worker_health", lambda post, token, day: ([], []))
    monkeypatch.setattr(md, "leads_summary", lambda *a, **k: ([], [], False))
    monkeypatch.setattr(md, "clicks_summary", lambda *a, **k: ([], False))
    monkeypatch.setattr(md, "sell_summary", lambda *a, **k: ([], False))
    monkeypatch.setattr(md, "ai_summary", lambda *a, **k: [])
    monkeypatch.setattr(md, "mail_summary", lambda *a, **k: ([], False))
    monkeypatch.setattr(md, "dated_reminders", lambda today: [])

    def spy(post, adc_json, today):
        asked.append(today)
        return ["Search Console 07.12–13.12: 4 показов, 0 кликов, CTR 0.0%"], []

    monkeypatch.setattr(md, "gsc_summary", spy)
    assert md.main(["--dry-run"], now=wednesday) == 0
    assert asked == [wednesday.date()], (
        "в будний день Search Console не запрашивали, значит замер снова ждет понедельника")
    assert "Search Console" in capsys.readouterr().out


def _panel_post(by_url):
    def post(url, payload, headers=None, timeout=30):
        target = payload.get("inspectionUrl")
        answer = by_url.get(target)
        if answer is None:
            return 503, b'{"error": {"message": "backend"}}'
        return 200, json.dumps({"inspectionResult": {"indexStatusResult": answer}}).encode()
    return post


def test_coverage_panel_counts_states_and_pages_closed_by_the_tag():
    panel = (("ядро", md.SITE_ORIGIN + "/core"), ("закрыто", md.SITE_ORIGIN + "/hidden"))
    post = _panel_post({
        md.SITE_ORIGIN + "/core": {"coverageState": "Submitted and indexed",
                                   "indexingState": "INDEXING_ALLOWED"},
        md.SITE_ORIGIN + "/hidden": {"coverageState": "Excluded by 'noindex' tag",
                                     "indexingState": "BLOCKED_BY_META_TAG"},
    })
    lines, warns = md.coverage_summary(post, {}, panel)
    assert warns == []
    assert "закрыто тегом 1" in lines[0], lines[0]
    body = "\n".join(lines[1:])
    assert "Submitted and indexed (1) — ядро /core" in body, body
    assert "Excluded by 'noindex' tag (1) — закрыто /hidden" in body, body


def test_coverage_panel_names_every_address_it_checked():
    panel = (("ядро", md.SITE_ORIGIN + "/a"), ("ядро", md.SITE_ORIGIN + "/b"),
             ("закрыто", md.SITE_ORIGIN + "/c"))
    same = {"coverageState": "Crawled - currently not indexed",
            "indexingState": "INDEXING_ALLOWED"}
    lines, warns = md.coverage_summary(
        _panel_post({url: same for _, url in panel}), {}, panel)
    assert warns == []
    body = "\n".join(lines)
    for _, url in panel:
        assert url[len(md.SITE_ORIGIN):] in body, f"{url} не назван в строке покрытия"
    assert "ядро /a, /b" in body and "закрыто /c" in body, body
    assert md.SITE_ORIGIN not in body, "в строке повторяется домен, она станет нечитаемой"


def test_coverage_panel_that_answers_for_nobody_warns_instead_of_reporting_zero():
    panel = (("ядро", md.SITE_ORIGIN + "/core"), ("закрыто", md.SITE_ORIGIN + "/hidden"))
    lines, warns = md.coverage_summary(_panel_post({}), {}, panel)
    assert warns, "вся панель молчит, а предупреждения нет"
    assert "не проверился ни один адрес" in lines[0]
    assert "закрыто тегом 0" not in " ".join(lines), (
        "молчание панели выдано за ноль закрытых страниц")


def test_coverage_panel_says_when_only_part_of_it_answered():
    panel = (("ядро", md.SITE_ORIGIN + "/core"), ("закрыто", md.SITE_ORIGIN + "/hidden"))
    post = _panel_post({md.SITE_ORIGIN + "/core": {"coverageState": "Submitted and indexed",
                                                   "indexingState": "INDEXING_ALLOWED"}})
    lines, warns = md.coverage_summary(post, {}, panel)
    assert warns, "половина панели не ответила, а предупреждения нет"
    assert any("не проверились: 1" in line for line in lines)


def test_every_panel_address_is_a_carsbuyer_page_in_a_known_zone():
    zones = {zone for zone, _ in md.COVERAGE_PANEL}
    assert zones == {"ядро", "закрыто"}, zones
    for zone, url in md.COVERAGE_PANEL:
        assert url.startswith("https://carsbuyer.org/"), url
    assert len(md.COVERAGE_PANEL) == len({url for _, url in md.COVERAGE_PANEL}), (
        "в панели есть повторы, значит замер считает один адрес дважды")
