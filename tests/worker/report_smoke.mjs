import worker from "../../flipper-club/src/index.js";

const TOKEN = "0123456789abcdef0123456789abcdef";
const BASE = `https://carsbuyer.org/relatorio/${TOKEN}`;
const OFFER = "https://carsbuyer.org/pt/relatorio-valor-venal";
const META = {
  title: "Relatório de teste",
  amount_cents: 7500,
  currency: "eur",
  payment_link: "https://buy.stripe.com/test_abc",
  payment_link_id: "plink_test_1",
  filename: "relatorio-teste.pdf",
  summary: ["linha de resumo"],
  includes: ["linha de conteúdo"],
};

let failures = 0;
function assert(cond, msg) { if (!cond) throw new Error(msg); }
async function check(name, fn) {
  try { await fn(); console.log(`  ok   ${name}`); }
  catch (err) { failures++; console.error(`  FAIL ${name}\n       ${err && err.message}`); }
}

function makeEnv(extra = {}) {
  const kv = new Map();
  const env = {
    CANONICAL_HOST: "carsbuyer.org",
    KV: {
      async get(k, type) {
        if (!kv.has(k)) return null;
        const v = kv.get(k);
        if (type === "json") return JSON.parse(v);
        if (type === "arrayBuffer") return typeof v === "string" ? new TextEncoder().encode(v).buffer : v;
        return v;
      },
      async put(k, v) { kv.set(k, v); },
      async list() { return { keys: [] }; },
      async delete(k) { kv.delete(k); },
    },
    ...extra,
  };
  kv.set(`report:${TOKEN}`, JSON.stringify(META));
  return { env, kv };
}

const get = (env, url, init) => worker.fetch(new Request(url, init), env, { waitUntil() {} });

await check("public offer preserves pilot attribution and records human visits only", async () => {
  const points = [];
  const { env } = makeEnv({ FUNNEL: { writeDataPoint(point) { points.push(point); } } });
  const headers = { "user-agent": "Mozilla/5.0", "accept-language": "pt-PT", "sec-fetch-mode": "navigate" };
  const url = `${OFFER}?utm_source=partner&utm_content=palricar`;
  const r = await get(env, url, { headers });
  const body = await r.text();
  assert(r.status === 200 && body.includes("Recebeste uma proposta de indemnização por perda total?"), "wrong offer");
  assert(body.includes('name="pilot_partner" value="palricar"'), "partner missing from form");
  assert(r.headers.get("cache-control").includes("private"), "attributed form is cacheable");
  await get(env, `${OFFER}?utm_source=google&utm_medium=cpc`, { headers: { ...headers, "sec-purpose": "prefetch" } });
  await get(env, `${OFFER}?ok=1`, { headers });
  const visits = points.filter(({ blobs }) => blobs[0] === "report_offer");
  assert(visits.length === 1 && visits[0].blobs[1] === "partner" && visits[0].blobs[4] === "palricar", "bad traffic count");
});

await check("report intake validates a localised offer and persists the allowlisted attribution", async () => {
  const points = [];
  const { env, kv } = makeEnv({ FUNNEL: { writeDataPoint(point) { points.push(point); } } });
  const form = new URLSearchParams({
    modelo: "Volkswagen Golf", ano: "2015", data: "2026-04-15", email: "pilot@example.invalid",
    consentimento: "1", finalidade: "perda-total", claim_type: "third_party", offer_venal: "7.500,50 €",
    pilot_source: "google_search", pilot_partner: "untrusted",
  });
  const r = await get(env, OFFER, { method: "POST", body: form, redirect: "manual" });
  assert(r.status === 303 && r.headers.get("location").endsWith("?ok=1"), "order not accepted");
  const leadKey = [...kv.keys()].find(key => key.startsWith("lead:relatorio:"));
  const lead = JSON.parse(kv.get(leadKey));
  assert(lead.offer_venal === 7500.50 && lead.claim_type === "third_party", "claim data not stored");
  assert(lead.pilot_source === "google_search" && lead.pilot_partner === "", "wrong stored attribution");
  assert(points.some(({ blobs }) => blobs[0] === "report_order" && blobs[1] === "google_search"), "order event not tagged");
  assert(!JSON.stringify(points).includes(form.get("email")), "analytics contains contact data");

  form.set("offer_venal", "7.500,500");
  const invalid = await get(env, OFFER, { method: "POST", body: form, redirect: "manual" });
  const body = await invalid.text();
  assert(invalid.status === 400 && body.includes('value="7.500,500"'), "invalid input not returned for correction");
  assert(body.includes('name="pilot_source" value="google_search"'), "source lost on validation error");
  assert([...kv.keys()].filter(key => key.startsWith("lead:relatorio:")).length === 1, "invalid order stored");
});

await check("unknown token is 404", async () => {
  const { env } = makeEnv();
  const r = await get(env, "https://carsbuyer.org/relatorio/ffffffffffffffffffffffffffffffff");
  assert(r.status === 404, `status ${r.status}`);
});

await check("malformed token and bare prefix are 404", async () => {
  const { env } = makeEnv();
  for (const p of ["/relatorio", "/relatorio/", "/relatorio/abc", `/relatorio/${TOKEN.toUpperCase()}`, `/relatorio/${TOKEN}/outro.pdf`]) {
    const r = await get(env, `https://carsbuyer.org${p}`);
    assert(r.status === 404, `${p} -> ${r.status}`);
  }
});

await check("unpaid page offers payment and is private", async () => {
  const { env } = makeEnv();
  const r = await get(env, BASE);
  const body = await r.text();
  assert(r.status === 200, `status ${r.status}`);
  assert(body.includes("Pagar 75,00 €"), "no pay button");
  assert(body.includes(`client_reference_id=${TOKEN}`), "pay link lacks client_reference_id");
  assert(!body.includes("Descarregar PDF"), "report leaked before payment");
  assert((r.headers.get("x-robots-tag") || "").includes("noindex"), "missing noindex header");
  assert((r.headers.get("cache-control") || "").includes("no-store"), "cacheable");
});

await check("pdf before payment redirects to the page", async () => {
  const { env, kv } = makeEnv();
  kv.set(`report:${TOKEN}:pdf`, "%PDF-1.4 secret");
  const r = await get(env, `${BASE}/relatorio.pdf`, { redirect: "manual" });
  assert(r.status === 303, `status ${r.status}`);
  assert(r.headers.get("location") === `/relatorio/${TOKEN}`, `location ${r.headers.get("location")}`);
});

await check("non-GET is 405", async () => {
  const { env } = makeEnv();
  const r = await get(env, BASE, { method: "POST", body: "x" });
  assert(r.status === 405, `status ${r.status}`);
});

await check("return without auto verification shows manual notice", async () => {
  const { env } = makeEnv();
  const r = await get(env, `${BASE}?session_id=cs_live_abc123`);
  const body = await r.text();
  assert(r.status === 200, `status ${r.status}`);
  assert(body.includes("Obrigado pelo pagamento"), "no thank-you notice");
  assert(!body.includes("Descarregar PDF"), "report leaked without confirmation");
});

await check("paid flag serves the report and the pdf", async () => {
  const { env, kv } = makeEnv();
  kv.set(`report:${TOKEN}:paid`, JSON.stringify({ via: "manual" }));
  kv.set(`report:${TOKEN}:html`, "<html><a href='x'>Descarregar PDF</a></html>");
  kv.set(`report:${TOKEN}:pdf`, "%PDF-1.4 body");
  const page = await get(env, BASE);
  assert(page.status === 200 && (await page.text()).includes("Descarregar PDF"), "report not served");
  const pdf = await get(env, `${BASE}/relatorio.pdf`);
  assert(pdf.status === 200, `pdf status ${pdf.status}`);
  assert(pdf.headers.get("content-type") === "application/pdf", "pdf content-type");
  assert((pdf.headers.get("content-disposition") || "").includes("relatorio-teste.pdf"), "pdf filename");
  assert((await pdf.text()).startsWith("%PDF"), "pdf body");
});

await check("paid without uploaded report shows preparing page", async () => {
  const { env, kv } = makeEnv();
  kv.set(`report:${TOKEN}:paid`, JSON.stringify({ via: "manual" }));
  const r = await get(env, BASE);
  assert(r.status === 200 && (await r.text()).includes("Pagamento confirmado"), "no preparing notice");
});

async function withStripe(session, fn) {
  const real = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), auth: init && init.headers && init.headers.authorization });
    return new Response(JSON.stringify(session), { status: 200, headers: { "content-type": "application/json" } });
  };
  try { return await fn(calls); } finally { globalThis.fetch = real; }
}

await check("verified Stripe session unlocks and is remembered", async () => {
  const { env, kv } = makeEnv({ STRIPE_SECRET_KEY: "rk_test_x" });
  kv.set(`report:${TOKEN}:html`, "<html>Descarregar PDF</html>");
  const session = { id: "cs_test_ok1", status: "complete", payment_status: "paid", amount_total: 7500, currency: "eur", payment_link: "plink_test_1" };
  await withStripe(session, async calls => {
    const r = await get(env, `${BASE}?session_id=cs_test_ok1`);
    assert(r.status === 200 && (await r.text()).includes("Descarregar PDF"), "not unlocked");
    assert(calls.length === 1 && calls[0].url.endsWith("/checkout/sessions/cs_test_ok1"), "wrong Stripe call");
    assert(calls[0].auth === "Bearer rk_test_x", "no auth header");
  });
  assert(kv.has(`report:${TOKEN}:paid`), "paid flag not stored");
});

await check("Stripe session for another link, amount or unpaid does not unlock", async () => {
  const bad = [
    { id: "cs_test_b1", status: "complete", payment_status: "paid", amount_total: 7500, currency: "eur", payment_link: "plink_other" },
    { id: "cs_test_b2", status: "complete", payment_status: "paid", amount_total: 100, currency: "eur", payment_link: "plink_test_1" },
    { id: "cs_test_b3", status: "open", payment_status: "unpaid", amount_total: 7500, currency: "eur", payment_link: "plink_test_1" },
  ];
  for (const session of bad) {
    const { env, kv } = makeEnv({ STRIPE_SECRET_KEY: "rk_test_x" });
    await withStripe(session, async () => {
      const r = await get(env, `${BASE}?session_id=${session.id}`);
      const body = await r.text();
      assert(!body.includes("Descarregar PDF"), `${session.id} unlocked`);
      assert(body.includes("Ainda não foi possível confirmar"), `${session.id} no pending notice`);
    });
    assert(!kv.has(`report:${TOKEN}:paid`), `${session.id} stored paid flag`);
  }
});

await check("garbage session id is not sent to Stripe", async () => {
  const { env } = makeEnv({ STRIPE_SECRET_KEY: "rk_test_x" });
  await withStripe({}, async calls => {
    await get(env, `${BASE}?session_id=../../v1/charges`);
    assert(!calls.some(c => c.url.includes("charges") || c.url.includes("..")), "called Stripe with an untrusted id");
  });
});

async function withStripeRoutes(routes, fn) {
  const real = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url) => {
    const u = String(url);
    calls.push(u);
    const hit = routes.find(([pre]) => u.includes(pre));
    return new Response(JSON.stringify(hit ? hit[1] : {}), { status: hit ? 200 : 404, headers: { "content-type": "application/json" } });
  };
  try { return await fn(calls); } finally { globalThis.fetch = real; }
}

await check("payment found by link when the buyer closed the tab before returning", async () => {
  const { env, kv } = makeEnv({ STRIPE_SECRET_KEY: "rk_test_x" });
  kv.set(`report:${TOKEN}:html`, "<html>Descarregar PDF</html>");
  const paidSession = { id: "cs_test_tab", status: "complete", payment_status: "paid", amount_total: 7500, currency: "eur", payment_link: "plink_test_1" };
  await withStripeRoutes([["/checkout/sessions?payment_link=plink_test_1&status=complete", { data: [paidSession] }]], async calls => {
    const r = await get(env, BASE);
    assert(r.status === 200 && (await r.text()).includes("Descarregar PDF"), "not unlocked by lookup");
    assert(calls.length === 1, `expected one lookup, got ${calls.length}`);
  });
  assert(JSON.parse(kv.get(`report:${TOKEN}:paid`)).session === "cs_test_tab", "paid flag not stored from lookup");
});

await check("lookup ignores sessions that are unpaid, foreign or wrong amount", async () => {
  const { env, kv } = makeEnv({ STRIPE_SECRET_KEY: "rk_test_x" });
  const bad = [
    { id: "cs_x1", status: "complete", payment_status: "unpaid", amount_total: 7500, currency: "eur", payment_link: "plink_test_1" },
    { id: "cs_x2", status: "complete", payment_status: "paid", amount_total: 7500, currency: "eur", payment_link: "plink_other" },
    { id: "cs_x3", status: "complete", payment_status: "paid", amount_total: 500, currency: "eur", payment_link: "plink_test_1" },
  ];
  await withStripeRoutes([["/checkout/sessions?payment_link=", { data: bad }]], async () => {
    const body = await (await get(env, BASE)).text();
    assert(body.includes("Pagar 75,00 €") && !body.includes("Descarregar PDF"), "unlocked by a bad session");
  });
  assert(!kv.has(`report:${TOKEN}:paid`), "stored paid flag from a bad session");
});

await check("without a Stripe key the page never calls Stripe", async () => {
  const { env } = makeEnv();
  await withStripeRoutes([], async calls => {
    await get(env, BASE);
    await get(env, `${BASE}?session_id=cs_live_abc123`);
    assert(calls.length === 0, "called Stripe without a key");
  });
});

await check("workers.dev host redirects to the canonical report URL", async () => {
  const { env } = makeEnv();
  const r = await get(env, `https://olx-car-parser.permikov134.workers.dev/relatorio/${TOKEN}`, { redirect: "manual" });
  assert(r.status === 301, `status ${r.status}`);
  assert(r.headers.get("location") === BASE, `location ${r.headers.get("location")}`);
});

if (failures) {
  console.error(`\n${failures} report check(s) failed`);
  process.exit(1);
}
console.log("\nreport routes OK");
