// Exercise the Worker's routing through worker.fetch() with a stubbed env.
//
// The bug this file exists for: unknown paths fell through to the Basic-Auth
// asset gate and answered 401. Nothing in the template tests could see that —
// it was a routing decision, and only calling fetch() reaches it.
//
// It also proves the thing that makes a 1 000-page expansion safe: every URL in
// sitemap.xml resolves to a 200, and the pages the router refuses are exactly
// the ones the sitemap never advertised.
//
// Run:  node tests/worker/route_smoke.mjs [path/to/models.json]

import { existsSync, readFileSync } from "node:fs";
import worker from "../../flipper-club/src/index.js";
import { yearPageYears, liquidityOk, liqWaveN, depreciationSlugs, comparePairs, isoWeek, isoWeekStart, missingWeeks, DUELS, isoWeekMonth, monthlyCuts, importSlugs, venderOk, publishedYearPages, carShard, yearCarsShard, waveN, setWave, waveSlugs } from "../../flipper-club/src/seo-pages.js";
import { GUIDES } from "../../flipper-club/src/guides.js";
import { googleCorePath, googleCoreSlugs, GOOGLE_CORE_SINCE } from "../../flipper-club/src/google-core.js";
import { REPORT_PATH, REPORT_UPDATED } from "../../flipper-club/src/sinistro.js";
import { VALOR_PATH } from "../../flipper-club/src/valor-venal.js";
import { fmtEur } from "../../flipper-club/src/templates.js";

const HOST = "carsbuyer.org";
const RELEASE = "https://github.com/nikit34/olx-car-parser/releases/download/latest-data/models.json";

let failures = 0;
function assert(cond, msg) { if (!cond) throw new Error(msg); }
async function check(name, fn) {
  try { await fn(); console.log(`  ok   ${name}`); }
  catch (err) { failures++; console.error(`  FAIL ${name}\n       ${err && err.message}`); }
}

const arg = process.argv[2];
const mdoc = arg ? JSON.parse(readFileSync(arg, "utf8")) : await (await fetch(RELEASE)).json();
const models = mdoc.models;
const idoc = JSON.parse(readFileSync(new URL("./fixtures/import.json", import.meta.url), "utf8"));

// ── stub env ────────────────────────────────────────────────────────────────
const kv = new Map();
const env = {
  CANONICAL_HOST: HOST,
  KV: {
    async get(k, type) {
      const v = kv.get(k);
      if (v === undefined) return null;
      return type === "json" ? JSON.parse(v) : v;
    },
    async put(k, v) { kv.set(k, v); },
    async list() { return { keys: [] }; },
    async delete(k) { kv.delete(k); },
  },
  // The asset bucket is configured single-page-application, so a miss returns
  // index.html with a 200 — modelled here, because that is precisely why the
  // router cannot "probe ASSETS and 404 on a miss".
  ASSETS: {
    async fetch(req) {
      const path = new URL(req.url).pathname;
      if (path.startsWith("/fonts/")) return new Response("woff2-bytes", { status: 200, headers: { "content-type": "font/woff2" } });
      if (path.startsWith("/files/") || path.startsWith("/data/")) return new Response("asset", { status: 200 });
      const onDisk = new URL(`../../dashboard-static${path}`, import.meta.url);
      if (existsSync(onDisk)) {
        return new Response(readFileSync(onDisk),
          { status: 200, headers: { "content-type": path.endsWith(".ico") ? "image/vnd.microsoft.icon" : "image/png" } });
      }
      return new Response("<html>spa fallback</html>", { status: 200, headers: { "content-type": "text/html" } });
    },
  },
};

// getModels/getDeals go through global fetch; serve the blob from memory and
// give the deals feed an empty-but-valid answer so the bridges are exercised.
let valuationsDoc = {};
let partsMissing = 0;
let archiveDoc = null;
let marketYearDoc = null;
const fetched = [];
const realFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
  const u = typeof input === "string" ? input : input.url;
  fetched.push(u);
  const shard = /\/yearcars_(\d{2})\.json$/.exec(u);
  if (shard) {
    const cars = Object.fromEntries(Object.entries(valuationsDoc.cars || {})
      .filter(([, r]) => r.ms && yearCarsShard(r.ms) === Number(shard[1])));
    return new Response(JSON.stringify({ v: valuationsDoc.v, cars }), { status: 200 });
  }
  const part = /\/cars_(\d{2})\.json$/.exec(u);
  if (part) {
    if (partsMissing || !valuationsDoc.cars) return new Response("not found", { status: partsMissing || 404 });
    const own = all => Object.fromEntries(Object.entries(all || {}).filter(([id]) => carShard(id) === Number(part[1])));
    const alias = own(valuationsDoc.alias);
    const bases = Object.fromEntries(Object.values(alias).map(([id]) => [id, valuationsDoc.cars[id]]));
    return new Response(JSON.stringify({ v: valuationsDoc.v, cars: { ...own(valuationsDoc.cars), ...bases }, alias }), { status: 200 });
  }
  const arc = /\/archive_(\d{2})\.json$/.exec(u);
  if (arc) {
    if (!archiveDoc) return new Response("not found", { status: 404 });
    const m = Object.fromEntries(Object.entries(archiveDoc.m)
      .filter(([slug]) => yearCarsShard(slug) === Number(arc[1])));
    return new Response(JSON.stringify({ ...archiveDoc, m }), { status: 200 });
  }
  if (/\/market_year_\d{4}\.json$/.test(u)) {
    return marketYearDoc ? new Response(JSON.stringify(marketYearDoc), { status: 200 }) : new Response("not found", { status: 404 });
  }
  if (u.includes("import.json")) return new Response(JSON.stringify(idoc), { status: 200 });
  if (u.includes("models.json")) return new Response(JSON.stringify(mdoc), { status: 200 });
  if (u.includes("hot_deals_")) return new Response(JSON.stringify({ deals: [] }), { status: 200 });
  if (u.endsWith("/valuations.json")) return new Response(JSON.stringify(valuationsDoc), { status: 200 });
  if (u.includes("valuations")) return new Response("not found", { status: 404 });
  return realFetch(input, init);
};

const get = (path, method = "GET") =>
  worker.fetch(new Request(`https://${HOST}${path}`, { method }), env);
const browser = ua => ({ "user-agent": ua, "accept-language": "pt-PT,pt;q=0.9", "sec-fetch-mode": "navigate" });
const withCf = (req, cf) => Object.defineProperty(req, "cf", { value: cf });

// ── the 401 regression ──────────────────────────────────────────────────────
await check("unknown paths are 404, not 401", async () => {
  for (const path of ["/sobre-nos", "/faq", "/blog", "/pagina-que-nao-existe", "/en", "/wp-admin", "/x/y/z"]) {
    const r = await get(path);
    assert(r.status === 404, `${path} → ${r.status} (was the Basic-Auth gate reached?)`);
    const body = await r.text();
    assert(body.includes("<!doctype html>"), `${path}: 404 is not the real page`);
    assert(body.includes("noindex,follow"), `${path}: 404 is not noindex`);
  }
});

await check("trailing slash and case 301 to the canonical spelling", async () => {
  const cases = [
    ["/pt/precos/", "/pt/precos"],
    ["/PRECO/VOLKSWAGEN-GOLF", "/pt/preco/volkswagen-golf"],
    ["/Mercado", "/pt/mercado"],
    ["/pt/avaliar//", "/pt/avaliar"],
    ["/pt/preco/volkswagen-golf/", "/pt/preco/volkswagen-golf"],
  ];
  for (const [from, to] of cases) {
    const r = await get(from);
    assert(r.status === 301, `${from} → ${r.status}, expected 301`);
    assert(new URL(r.headers.get("location")).pathname === to,
      `${from} → ${r.headers.get("location")}, expected ${to}`);
  }
  const root = await get("/");
  assert(root.status === 301, `/ → ${root.status}, expected the move to /pt`);
  assert(new URL(root.headers.get("location")).pathname === "/pt",
    `/ → ${root.headers.get("location")}, expected /pt`);
});

await check("the query string survives normalisation", async () => {
  const r = await get("/pt/mercado/?zone=norte&sort=profit");
  assert(r.status === 301, `→ ${r.status}`);
  const loc = new URL(r.headers.get("location"));
  assert(loc.pathname === "/pt/mercado" && loc.search === "?zone=norte&sort=profit",
    `lost the query: ${loc}`);
});

await check("analytics paths keep their case", async () => {
  // Streamlit's multipage nav generates /analytics/Market_Direction; lower-casing
  // it would 404 the dashboard for the only people who use it.
  const r = await get("/analytics/Market_Direction");
  assert(r.status !== 301, `analytics path was normalised (→ ${r.status})`);
  assert(r.status === 401, `expected the auth gate, got ${r.status}`);
});

await check("internal assets still require auth", async () => {
  for (const p of ["/files/app.py", "/data/dashboard/listings.parquet", "/index.html"]) {
    const r = await get(p);
    assert(r.status === 401, `${p} → ${r.status}, internal asset must stay gated`);
  }
});

await check("fonts are public and long-cached", async () => {
  const r = await get("/fonts/space-grotesk-var.woff2");
  assert(r.status === 200, `→ ${r.status}: a 401 on a preloaded font means fallback type`);
  assert(/max-age=31536000/.test(r.headers.get("cache-control") || ""), "font is not long-cached");
});

// ── the new pages ───────────────────────────────────────────────────────────
const slugs = Object.keys(models);
const deep = slugs.slice().sort((a, b) => models[b].n - models[a].n)[0];
const deepYear = yearPageYears(models[deep])[0];

await check("every address the site used to answer at the root moves to /pt in one hop", async () => {
  const depSlug = depreciationSlugs(models)[0];
  const [pa, pb] = comparePairs(models)[0];
  const moved = ["/", "/mercado", "/precos", "/avaliar", "/metodologia", "/sobre", "/isv",
    "/privacidade", "/historico", "/guias", "/vender", "/liquidez", "/depreciacao", "/comparar",
    "/sobrevalorizados", "/mercado/indice", `/preco/${deep}`, `/preco/${deep}/${deepYear}`,
    `/preco/${deep}.json`, `/depreciacao/${depSlug}`, `/comparar/${pa}-vs-${pb}`,
    `/guias/${GUIDES[0].slug}`, "/ir/historico", "/ir/vender", "/widget/preco/" + deep];
  for (const from of moved) {
    const r = await get(from);
    assert(r.status === 301, `${from} → ${r.status}, expected the move to /pt`);
    const to = new URL(r.headers.get("location"));
    assert(to.pathname === (from === "/" ? "/pt" : `/pt${from}`),
      `${from} → ${to.pathname}, expected /pt${from}`);
    const landed = await get(to.pathname + to.search);
    assert(landed.status !== 301,
      `${from} lands on ${to.pathname}, which redirects again — a chain, not a move`);
  }
  const query = await get("/preco/" + deep + "?utm_source=x");
  assert(new URL(query.headers.get("location")).search === "?utm_source=x", "the move dropped the query");
  const post = await worker.fetch(new Request(`https://${HOST}/lead`,
    { method: "POST", body: "consent=1", headers: { Origin: `https://${HOST}`, "Content-Type": "application/x-www-form-urlencoded" } }), env);
  assert(post.status === 308, `POST /lead → ${post.status}, expected the method-preserving move`);
  assert(new URL(post.headers.get("location")).pathname === "/pt/lead", "POST /lead moved elsewhere");
  for (const stranger of ["/faq", "/sobre-nos", "/preco", "/blog/x", "/en/precos"]) {
    const r = await get(stranger);
    assert(r.status === 404, `${stranger} → ${r.status}: an unknown path must 404, not redirect`);
  }
});

await check("model, year and JSON routes answer", async () => {
  for (const [path, ctype] of [
    [`/pt/preco/${deep}`, "text/html"],
    [`/pt/preco/${deep}/${deepYear}`, "text/html"],
    [`/pt/preco/${deep}.json`, "application/json"],
    [`/pt/preco/${deep}/${deepYear}.json`, "application/json"],
  ]) {
    const r = await get(path);
    assert(r.status === 200, `${path} → ${r.status}`);
    assert((r.headers.get("content-type") || "").includes(ctype), `${path}: wrong content-type`);
  }
  const j = await (await get(`/pt/preco/${deep}.json`)).json();
  assert(j.sample_size === models[deep].n, "JSON sample size disagrees with the blob");
  assert(j.collected_until, "JSON has no collection date");
});

await check("the live price page quotes the same market share as the sell-speed page", async () => {
  const slug = slugs.find(s => models[s].lq && models[s].lq.s30 != null);
  const share = Math.round(mdoc.lqm.s30 * 100);
  const price = await (await get(`/pt/preco/${slug}`)).text();
  const speed = await (await get(`/pt/liquidez/${slug}`)).text();
  assert(price.includes(`(mercado: ${share})`), `/pt/preco/${slug} does not quote the market as ${share}`);
  assert(speed.includes(`mercado: ${share}%`), `/pt/liquidez/${slug} does not quote the market as ${share}`);
});

await check("a year we hold data for but do not publish points at the model", async () => {
  const rec = models[deep];
  const published = new Set(yearPageYears(rec));
  const thin = (rec.yr || []).find(c => typeof c.y === "number" && !published.has(c.y));
  if (!thin) return;                       // this model has no thin years — fine
  const r = await get(`/pt/preco/${deep}/${thin.y}`);
  assert(r.status === 301, `thin year ${thin.y} → ${r.status}, should redirect to the model`);
  assert(new URL(r.headers.get("location")).pathname === `/pt/preco/${deep}`,
    `thin year ${thin.y} redirects to ${r.headers.get("location")}, not to its model`);
  const j = await get(`/pt/preco/${deep}/${thin.y}.json`);
  assert(j.status === 301 && new URL(j.headers.get("location")).pathname === `/pt/preco/${deep}.json`,
    "the JSON twin of a thin year does not point at the model's JSON twin");
  const never = await get(`/pt/preco/${deep}/1900`);
  assert(never.status === 404, `a year we never had data for → ${never.status}, should be 404`);
});

await check("HEAD answers whatever GET answers", async () => {
  for (const p of ["/", `/pt/preco/${deep}`, "/pt/sitemap.xml", "/robots.txt", "/pt/mercado", "/pt/precos"]) {
    const g = await get(p);
    const h = await get(p, "HEAD");
    assert(h.status === g.status, `HEAD ${p} → ${h.status}, GET → ${g.status}`);
    assert(h.headers.get("content-type") === g.headers.get("content-type"),
      `HEAD ${p} answers a different content-type than GET`);
    assert(!(await h.text()), `HEAD ${p} returned a body`);
  }
  const missing = await get("/pagina-que-nao-existe", "HEAD");
  assert(missing.status === 404, `HEAD on an unknown path → ${missing.status}`);
});

await check("plain http upgrades to https instead of answering", async () => {
  const r = await worker.fetch(new Request(`http://${HOST}/pt/preco/${deep}`), env);
  assert(r.status === 301, `http:// → ${r.status}, should redirect`);
  assert(r.headers.get("location") === `https://${HOST}/pt/preco/${deep}`,
    `http:// redirects to ${r.headers.get("location")}`);
  const viaHeader = await worker.fetch(new Request(`https://${HOST}/pt/preco/${deep}`,
    { headers: { "cf-visitor": '{"scheme":"http"}' } }), env);
  assert(viaHeader.status === 301, "a proxied http request was served instead of upgraded");
  const secure = await get(`/pt/preco/${deep}`);
  assert(secure.status === 200, "https stopped working");
});

await check("nonsense under /preco 404s instead of 500ing", async () => {
  for (const p of [`/pt/preco/nao-existe`, `/pt/preco/${deep}/abc`, `/pt/preco/${deep}/2014/extra`, `/pt/preco/%`, `/pt/preco/${deep}/9999`]) {
    const r = await get(p);
    assert(r.status === 404, `${p} → ${r.status}`);
  }
});

await check("the privacy page survives the new routing", async () => {
  // Merged with the parallel consent-banner work. It is an exact product path,
  // so it has to clear normalisation, the 404 fallthrough and the asset gate —
  // and it is what the consent banner links to, so a 401 or 404 here breaks
  // consent, not just SEO.
  const r = await get("/pt/privacidade");
  assert(r.status === 200, `/pt/privacidade → ${r.status}`);
  const body = await r.text();
  assert(body.includes("index,follow"), "/pt/privacidade is not indexable");
  assert(body.includes("fc-consent"), "consent banner CSS was lost in the merge");
  const slash = await get("/pt/privacidade/");
  assert(slash.status === 301, `/pt/privacidade/ → ${slash.status}`);
  const xml = await (await get("/pt/sitemap.xml")).text();
  assert(xml.includes(`<loc>https://${HOST}/pt/privacidade</loc>`), "/pt/privacidade missing from sitemap");
});

await check("the second-layer hubs and pages answer", async () => {
  const depSlug = depreciationSlugs(models)[0];
  const [pa, pb] = comparePairs(models)[0];
  for (const p of ["/pt/depreciacao", `/pt/depreciacao/${depSlug}`, "/pt/comparar", `/pt/comparar/${pa}-vs-${pb}`,
                   "/pt/liquidez", "/pt/sobrevalorizados", "/pt/metodologia", "/pt/sobre", "/pt/isv", "/pt/mercado/indice"]) {
    const r = await get(p);
    assert(r.status === 200, `${p} → ${r.status}`);
  }
});

await check("a liquidity page exists exactly where the curve does", async () => {
  const withLq = slugs.filter(s2 => models[s2].lq && models[s2].lq.s30 != null);
  assert(withLq.length, "fixture carries no liquidity records");
  const slug = withLq[0];
  const r = await get(`/pt/liquidez/${slug}`);
  assert(r.status === 200, `/pt/liquidez/${slug} → ${r.status}`);
  const body = await r.text();
  assert(body.includes("primeiro mês"), "liquidity page never states the 30-day share");
  assert(body.includes("ciclos de 30 dias"), "liquidity page hides the expiry caveat");
  const without = slugs.find(s2 => !(models[s2].lq && models[s2].lq.s30 != null));
  if (without) {
    assert((await get(`/pt/liquidez/${without}`)).status === 404,
      "a liquidity page exists for a model with no curve");
  }
  assert((await get("/pt/liquidez/nao-existe")).status === 404, "unknown slug is not a 404");
});

await check("the liquidity page has a JSON twin and is linked, not orphaned", async () => {
  const slug = slugs.find(s2 => models[s2].lq && models[s2].lq.s30 != null);
  const r = await get(`/pt/liquidez/${slug}.json`);
  assert(r.status === 200, `/pt/liquidez/${slug}.json → ${r.status}`);
  assert((r.headers.get("content-type") || "").includes("application/json"), "JSON twin is not served as JSON");
  const j = JSON.parse(await r.text());
  assert(j.slug === slug, "JSON twin is about another model");
  assert(j.gone_in_30d > 0 && j.gone_in_30d <= 1, "JSON twin has no 30-day share");
  assert(j.sample_ended > 0, "JSON twin has no sample size");
  assert(typeof j.caveat === "string" && j.caveat.length > 20, "JSON twin drops the caveat");

  const modelPage = await (await get(`/pt/preco/${slug}`)).text();
  assert(modelPage.includes(`/pt/liquidez/${slug}`), "model page does not link its liquidity page");
  const hub = await (await get("/pt/liquidez")).text();
  assert(hub.includes(`href="/pt/liquidez/${slug}"`), "/pt/liquidez does not link the per-model pages");
  const xml = await (await get("/pt/sitemap.xml")).text();
  assert(xml.includes(`<loc>https://${HOST}/pt/liquidez/${slug}</loc>`), "sitemap missing the liquidity page");
});

await check("the import pages exist only where both markets have the same year", async () => {
  const slugs = importSlugs(idoc);
  assert(slugs.length, "import fixture carries no models");
  const hub = await get("/pt/importar");
  assert(hub.status === 200, `/pt/importar → ${hub.status}`);
  const hubBody = await hub.text();
  assert(hubBody.includes(`href="/pt/importar/${slugs[0]}"`), "hub does not link its models");
  const days = slugs.flatMap(slug => idoc.models[slug].seen).sort();
  const [from, to] = [days[0], days[days.length - 1]];
  assert(hubBody.includes(`Recolhido: Alemanha ${from === to ? to : `de ${from} a ${to}`}, Portugal até `),
    "hub does not say when the German prices were read");
  const rule = `diferença de potência até ${Math.round(idoc.power_tol * 100)}%`;
  assert(hubBody.includes(rule), "the hub is served without the rule its numbers follow");

  const r = await get(`/pt/importar/${slugs[0]}`);
  assert(r.status === 200, `/pt/importar/${slugs[0]} → ${r.status}`);
  const body = await r.text();
  assert(body.includes("Total à porta"), "the landed-cost column is missing");
  assert(body.includes("ISV"), "the page never mentions the tax");
  assert(body.includes(rule) && body.includes("<th>Potência</th>"), "the page is served without the power it compares");
  assert((await get("/pt/importar/nao-existe")).status === 404, "unknown import slug is not a 404");

  const j = await get(`/pt/importar/${slugs[0]}.json`);
  assert(j.status === 200, "import JSON twin missing");
  const doc = JSON.parse(await j.text());
  assert(doc.slug === slugs[0], "JSON twin is about another model");
  assert(doc.years.length >= 2, "JSON twin published a model with one year");
  assert(doc.matched_on && doc.years.every(y => y.de_power_median_hp > 0), "JSON twin is served without the power it compares");
  assert(doc.fixed_costs_eur.low > 0 && doc.fixed_costs_eur.high > doc.fixed_costs_eur.low,
    "JSON twin quotes a single legalisation number");
  for (const y of doc.years) {
    assert(y.landed_low_eur === Math.round(y.de_asking_median + y.isv_median_eur + doc.fixed_costs_eur.low),
      `${y.year}: landed cost is not price + tax + fees`);
    assert(y.de_listings >= 10 && y.pt_listings >= 5, `${y.year}: a cell below its floor shipped`);
  }

  const xml = await (await get("/pt/sitemap.xml")).text();
  assert(xml.includes(`<loc>https://${HOST}/pt/importar</loc>`), "sitemap missing the import hub");
  assert(xml.includes(`<loc>https://${HOST}/pt/importar/${slugs[0]}</loc>`), "sitemap missing the import page");
});

await check("no German data means no import layer at all, not an empty page", async () => {
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const u = typeof input === "string" ? input : input.url;
    if (u.includes("import.json")) return new Response("nope", { status: 404 });
    return prevFetch(input, init);
  };
  try {
    assert((await get("/pt/importar")).status === 404, "/pt/importar answered without data behind it");
    assert((await get(`/pt/importar/${importSlugs(idoc)[0]}`)).status === 404,
      "an import page answered without data behind it");
    const xml = await (await get("/pt/sitemap.xml")).text();
    assert(!xml.includes("/pt/importar"), "sitemap advertises the import layer with no data");
  } finally { globalThis.fetch = prevFetch; }
});

await check("the depreciation curve has a JSON twin", async () => {
  const depSlug = depreciationSlugs(models)[0];
  const r = await get(`/pt/depreciacao/${depSlug}.json`);
  assert(r.status === 200, `/pt/depreciacao/${depSlug}.json → ${r.status}`);
  assert((r.headers.get("content-type") || "").includes("application/json"), "JSON twin is not served as JSON");
  const j = JSON.parse(await r.text());
  assert(j.slug === depSlug, "JSON twin is about another model");
  assert(j.annual_depreciation_rate > 0, "JSON twin has no rate");
  assert(Array.isArray(j.cost_of_one_year_of_age) && j.cost_of_one_year_of_age.length > 0,
    "JSON twin has no euro ladder");
  assert(j.rate_bend || j.rate_bend_note, "JSON twin is silent about the bend test");
  const html = await (await get(`/pt/depreciacao/${depSlug}`)).text();
  assert(html.includes(`/pt/depreciacao/${depSlug}.json`), "the page never points at its own JSON");
});

await check("generated pages outside the published set 404", async () => {
  assert((await get("/pt/depreciacao/marca-que-nao-existe")).status === 404,
    "served a depreciation page for a model we do not have");
  assert((await get("/pt/depreciacao/marca-que-nao-existe.json")).status === 404,
    "served depreciation JSON for a model we do not have");
  const notDep = slugs.find(s => !depreciationSlugs(models).includes(s));
  if (notDep) {
    const away = await get(`/pt/depreciacao/${notDep}`);
    assert(away.status === 301 && new URL(away.headers.get("location")).pathname === `/pt/preco/${notDep}`,
      `a live model with no curve answered ${away.status}, not a redirect to its model page`);
    const awayJson = await get(`/pt/depreciacao/${notDep}.json`);
    assert(awayJson.status === 301 && new URL(awayJson.headers.get("location")).pathname === `/pt/preco/${notDep}.json`,
      `the JSON of a model with no curve answered ${awayJson.status}`);
  } else {
    console.log("       every model in this blob has a curve, so the redirect stays unchecked here");
  }
  assert((await get("/pt/comparar/volkswagen-golf-vs-volkswagen-golf")).status === 404, "served a self-comparison");
  assert((await get("/pt/mercado/indice/1999-w03")).status === 404, "served an index week we never recorded");
  assert((await get("/pt/mercado/indice/lixo")).status === 404, "served a malformed index week");
  assert((await get("/pt/mercado/indice/1999-03")).status === 404, "served an index month we never recorded");
  assert((await get("/pt/mercado/indice/2026-13")).status === 404, "served a month that does not exist");
  // The ISO spelling is what a human copies out of the page text; it must land
  // on the lower-case URL rather than 404.
  const upper = await get("/pt/mercado/indice/1999-W03");
  assert(upper.status === 301 && new URL(upper.headers.get("location")).pathname === "/pt/mercado/indice/1999-w03",
    `ISO-cased week did not normalise (${upper.status})`);
});

await check("the weekly index writes exactly one snapshot per week", async () => {
  kv.clear();
  await get("/pt/mercado/indice");
  const afterFirst = [...kv.keys()].filter(k => k.startsWith("idx:week:"));
  assert(afterFirst.length === 1, `expected 1 week key, got ${afterFirst.length}`);
  const written = kv.get(afterFirst[0]);
  await get("/pt/mercado/indice");
  await get("/pt/mercado/indice");
  assert([...kv.keys()].filter(k => k.startsWith("idx:week:")).length === 1, "wrote a second key for the same week");
  assert(kv.get(afterFirst[0]) === written, "rewrote an archived week — the URL is no longer citable");
  // …and that week is now reachable at its permanent address.
  const wk = afterFirst[0].replace("idx:week:", "");
  assert((await get(`/pt/mercado/indice/${wk.toLowerCase()}`)).status === 200, "archived week is not reachable");
});

// ── sitemap ↔ router agreement ──────────────────────────────────────────────
await check("the hub links every published year page, so none sits three clicks deep", async () => {
  const hub = await (await get("/pt/precos")).text();
  const linked = new Set([...hub.matchAll(/href="(\/pt\/preco\/[^"]+\/\d{4})"/g)].map(m => m[1]));
  const expected = new Set();
  for (const [slug, rec] of Object.entries(models)) {
    for (const y of publishedYearPages(models, slug, rec, mdoc.built_at)) {
      expected.add(`/pt/preco/${encodeURIComponent(slug)}/${y}`);
    }
  }
  assert(expected.size > 0, "the fixture publishes no year page at all");
  for (const p of expected) assert(linked.has(p), `the hub does not link ${p}`);
  for (const p of linked) assert(expected.has(p), `the hub links ${p}, which is not published`);
  for (const p of [...linked].slice(0, 12)) {
    assert((await get(p)).status === 200, `the hub links ${p} but it answers otherwise`);
  }
});

await check("year pages sit two clicks from the landing and nothing in the sitemap is orphaned", async () => {
  const seen = new Map([["/pt", 0]]);
  const standLeaks = [];
  let frontier = ["/pt"];
  const skip = /\.(json|xml|txt|png|ico|woff2)$|^\/pt\/(car|lead|avaliar|ir)\b|\?/;
  while (frontier.length) {
    const next = [];
    for (const p of frontier) {
      const r = await get(p);
      if (r.status !== 200) continue;
      if (!(r.headers.get("content-type") || "").includes("text/html")) continue;
      const body = await r.text();
      if (body.includes("/pt/ir/vender")) standLeaks.push(p);
      for (const h of new Set([...body.matchAll(/href="(\/pt[^"#?]*)"/g)].map(m => m[1]))) {
        if (skip.test(h) || seen.has(h)) continue;
        seen.set(h, seen.get(p) + 1);
        next.push(h);
      }
    }
    frontier = next;
  }
  const deep = [...seen].filter(([p, d]) => d > 2 && /^\/pt\/preco\/[^/]+\/\d{4}$/.test(p));
  assert(deep.length === 0,
    `${deep.length} year pages sit deeper than two clicks, e.g. ${deep[0] && deep[0][0]}`);
  const xml = await (await get("/pt/sitemap.xml")).text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const orphans = locs.filter(p => !seen.has(p) && !skip.test(p));
  assert(orphans.length === 0, `${orphans.length} sitemap URLs are unreachable by link, e.g. ${orphans[0]}`);
  assert(standLeaks.length === 0, `the stand offer leaked onto ${standLeaks.length} crawlable pages during the SEO freeze, e.g. ${standLeaks[0]}`);
  console.log(`       (${seen.size} pages reachable, deepest ${Math.max(...seen.values())} clicks)`);
});

await check("the root sitemap is an index over the per-market files", async () => {
  const r = await get("/sitemap.xml");
  assert(r.status === 200, `/sitemap.xml → ${r.status}`);
  assert((r.headers.get("content-type") || "").includes("xml"), "the index is not served as XML");
  const xml = await r.text();
  assert(xml.includes("<sitemapindex"), "/sitemap.xml is still a flat urlset");
  assert(!xml.includes("<urlset"), "the index carries page URLs of its own");
  const children = [...xml.matchAll(/<sitemap><loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  assert(children.length === 1 && children[0] === "/pt/sitemap.xml",
    `with no locale live the index should hold Portugal alone, got ${children.join(", ")}`);
  const pt = await get("/pt/sitemap.xml");
  assert(pt.status === 200, `/pt/sitemap.xml → ${pt.status}`);
  assert((await pt.text()).includes("<urlset"), "/pt/sitemap.xml is not a urlset");
  const robots = await (await get("/robots.txt")).text();
  const lines = robots.split("\n").filter(l => l.startsWith("Sitemap:"));
  assert(lines.length === 5 && lines[0] === `Sitemap: https://${HOST}/sitemap.xml`
    && lines[1] === `Sitemap: https://${HOST}/pt/sitemap.xml`
    && lines[2] === `Sitemap: https://${HOST}/sitemap-moved.xml`
    && lines[3] === `Sitemap: https://${HOST}/sitemap-core.xml`
    && lines[4] === `Sitemap: https://${HOST}/sitemap-noindex.xml`,
    `robots should name the index, the Portuguese map, the moved-address map, the core map and the noindex map: ${lines.join(" | ")}`);
});

const googlebotMeta = html => /<meta name="googlebot" content="noindex,follow">/.test(html);
const robotsMeta = html => (html.match(/<meta name="robots" content="([^"]+)">/) || [])[1];

await check("Google sees only the core: every page outside it carries googlebot noindex, Bing keeps index", async () => {
  const xml = await (await get("/pt/sitemap.xml")).text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const core = googleCoreSlugs(models, mdoc.built_at);
  assert(core.size === 20, `core model set has ${core.size} slugs, expected 20`);
  const wrong = [];
  let hidden = 0;
  for (const path of locs) {
    const r = await get(path);
    if (r.status !== 200) continue;
    const html = await r.text();
    if (robotsMeta(html) !== "index,follow") continue;
    const expectCore = googleCorePath(path, core);
    if (googlebotMeta(html) === expectCore) wrong.push(`${path} core=${expectCore}`);
    if (!expectCore) hidden++;
  }
  assert(wrong.length === 0, `${wrong.length} pages disagree with the core rule, e.g. ${wrong.slice(0, 3).join(", ")}`);
  assert(hidden > locs.length * 0.8, `only ${hidden} of ${locs.length} sitemap pages are hidden from Google`);
  for (const p of ["/pt", "/pt/avaliar", "/pt/precos", "/pt/isv", "/pt/guias", "/pt/relatorio-valor-venal"]) {
    const html = await (await get(p)).text();
    assert(!googlebotMeta(html), `${p} is hidden from Google`);
  }
  const top = [...core][0];
  assert(!googlebotMeta(await (await get(`/pt/preco/${top}`)).text()), `core model ${top} is hidden from Google`);
  const outside = Object.keys(models).find(sl => !core.has(sl));
  assert(googlebotMeta(await (await get(`/pt/preco/${outside}`)).text()), `model ${outside} outside the core is open to Google`);
  console.log(`       (${locs.length - hidden} of ${locs.length} Portuguese sitemap pages open to Google)`);
});

await check("the core map lists only pages open to Google, all of them 200", async () => {
  const r = await get("/sitemap-core.xml");
  assert(r.status === 200, `/sitemap-core.xml → ${r.status}`);
  const xml = await r.text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  assert(locs.length > 30 && locs.length < 200, `core map holds ${locs.length} URLs`);
  assert(new Set(locs).size === locs.length, "core map repeats a URL");
  for (const p of ["/pt", "/pt/avaliar", "/pt/isv", "/pt/relatorio-valor-venal"]) {
    assert(locs.includes(p), `core map lacks ${p}`);
  }
  assert(locs.some(p => p.startsWith("/pt/guias/")), "core map lacks the guides");
  for (const path of locs) {
    const page = await get(path);
    assert(page.status === 200, `${path} → ${page.status}`);
    const html = await page.text();
    assert(!googlebotMeta(html), `${path} in the core map is hidden from Google`);
  }
});

await check("the noindex map lists every Portuguese page hidden from Google, dated the day it was hidden", async () => {
  const r = await get("/sitemap-noindex.xml");
  assert(r.status === 200, `/sitemap-noindex.xml → ${r.status}`);
  assert((r.headers.get("content-type") || "").includes("xml"), "the noindex map is not served as XML");
  const xml = await r.text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const lastmods = [...xml.matchAll(/<lastmod>([^<]+)<\/lastmod>/g)].map(m => m[1]);
  assert(lastmods.length === locs.length && lastmods.every(d => d === GOOGLE_CORE_SINCE),
    `every hidden page must carry ${GOOGLE_CORE_SINCE} as lastmod, so Google recrawls the ones unseen since then`);
  assert(new Set(locs).size === locs.length, "the noindex map repeats a URL");
  const pt = await (await get("/pt/sitemap.xml")).text();
  const all = [...pt.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const coreXml = await (await get("/sitemap-core.xml")).text();
  const core = new Set([...coreXml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname));
  assert(locs.every(p => !core.has(p)), "the noindex map lists a core page");
  const missing = all.filter(p => !core.has(p) && !locs.includes(p));
  assert(missing.length === 0, `${missing.length} hidden pages are left out, e.g. ${missing.slice(0, 3).join(", ")}`);
  assert(locs.length === all.length - core.size, `noindex ${locs.length} + core ${core.size} != Portuguese map ${all.length}`);
  const step = Math.max(1, Math.floor(locs.length / 40));
  for (let i = 0; i < locs.length; i += step) {
    const page = await get(locs[i]);
    assert(page.status === 200, `${locs[i]} → ${page.status}`);
    const html = await page.text();
    assert(googlebotMeta(html) && robotsMeta(html) === "index,follow", `${locs[i]} in the noindex map is not hidden from Google alone`);
  }
  console.log(`       (${locs.length} hidden pages in the noindex map)`);
});

await check("GOOGLE_CORE=off opens every page to Google again", async () => {
  const envOff = { ...env, GOOGLE_CORE: "off" };
  const outside = Object.keys(models).find(sl => !googleCoreSlugs(models, mdoc.built_at).has(sl));
  const html = await (await worker.fetch(new Request(`https://${HOST}/pt/preco/${outside}`), envOff)).text();
  assert(robotsMeta(html) === "index,follow" && !googlebotMeta(html), "the switch does not reopen the page");
  const map = await (await worker.fetch(new Request(`https://${HOST}/sitemap-noindex.xml`), envOff)).text();
  assert(map.includes("<urlset") && !map.includes("<loc>"), "the noindex map still lists pages with the switch off");
  await get("/pt");
});

await check("the moved-address map lists old root URLs that each 301 to a page in the Portuguese map", async () => {
  const r = await get("/sitemap-moved.xml");
  assert(r.status === 200, `/sitemap-moved.xml → ${r.status}`);
  assert((r.headers.get("content-type") || "").includes("xml"), "the moved map is not served as XML");
  const xml = await r.text();
  const old = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const lastmods = [...xml.matchAll(/<lastmod>([^<]+)<\/lastmod>/g)].map(m => m[1]);
  assert(old.length > 100, `the moved map lists only ${old.length} old URLs`);
  assert(lastmods.length === old.length && lastmods.every(d => d === "2026-09-16"),
    "every old URL must carry the move date as lastmod, so only addresses unseen since the move get recrawled");
  assert(old.every(p => !p.startsWith("/pt/") && p !== "/pt"), "the moved map lists a /pt address");
  const pt = await (await get("/pt/sitemap.xml")).text();
  const current = new Set([...pt.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname));
  assert(old.includes("/") && old.includes(`/preco/${deep}`), "the moved map dropped the landing or a model page");
  assert(old.length <= current.size, "the moved map lists more old URLs than the Portuguese map has pages");
  const sample = [old[0], old[old.length - 1], "/", `/preco/${deep}`,
    ...old.filter(x => /\/\d{4}$/.test(x)).slice(0, 5)];
  for (const p of sample) {
    const res = await get(p);
    const to = res.headers.get("location") && new URL(res.headers.get("location")).pathname;
    assert(res.status === 301 && current.has(to), `${p} → ${res.status} ${to}, not a 301 into the Portuguese map`);
  }
});

await check("sitemap lists the model-year pages", async () => {
  const xml = await (await get("/pt/sitemap.xml")).text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const expectedYears = slugs.reduce((n, s) => n + yearPageYears(models[s]).length, 0);
  const gotYears = locs.filter(p => /^\/pt\/preco\/[^/]+\/\d{4}$/.test(p)).length;
  assert(gotYears === expectedYears, `sitemap has ${gotYears} year URLs, router serves ${expectedYears}`);
  assert(locs.includes("/pt/metodologia") && locs.includes("/pt/sobre"), "trust pages missing from sitemap");
  assert(locs.filter(p => p.startsWith("/pt/comparar/")).length === comparePairs(models).length,
    "sitemap comparison count disagrees with the generator");
  assert(new Set(locs).size === locs.length, "sitemap contains duplicate URLs");
});

await check("every sitemap URL resolves to a 200", async () => {
  const xml = await (await get("/pt/sitemap.xml")).text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  // Sample rather than fetch ~1 200 pages: one of every shape, plus a spread.
  const shapes = new Map();
  for (const p of locs) {
    const shape = p.replace(/\/pt\/preco\/[^/]+\/\d{4}/, "/pt/preco/*/YYYY")
                   .replace(/\/pt\/preco\/[^/]+/, "/pt/preco/*")
                   .replace(/\/pt\/depreciacao\/[^/]+/, "/pt/depreciacao/*")
                   .replace(/\/pt\/liquidez\/[^/]+/, "/pt/liquidez/*")
                   .replace(/\/pt\/comparar\/[^/]+/, "/pt/comparar/*")
                   .replace(/\/pt\/mercado\/indice\/[^/]+/, "/pt/mercado/indice/*");
    if (!shapes.has(shape)) shapes.set(shape, []);
    if (shapes.get(shape).length < 8) shapes.get(shape).push(p);
  }
  const sample = [...shapes.values()].flat();
  for (const p of sample) {
    const r = await get(p);
    assert(r.status === 200, `sitemap advertises ${p} but the router answers ${r.status}`);
  }
  console.log(`       (sampled ${sample.length} of ${locs.length} sitemap URLs across ${shapes.size} shapes)`);
});

await check("robots and llms.txt describe the new surface", async () => {
  const robots = await (await get("/robots.txt")).text();
  assert(robots.includes("Sitemap: https://carsbuyer.org/sitemap.xml"), "sitemap line missing");
  const groups = robots.split(/\n(?=User-agent:)/).filter(g => g.startsWith("User-agent:"));
  assert(groups.length >= 8, `robots has ${groups.length} groups, expected the wildcard plus the answer engines`);
  for (const g of groups) {
    const who = g.split("\n")[0];
    for (const path of ["/analytics", "/_olx", "/geo", "/pt/lead"]) {
      assert(g.includes(`Disallow: ${path}`), `${who} is not told to skip ${path}`);
    }
    assert(g.includes("Allow: /"), `${who} lost its Allow`);
  }
  const llms = await (await get("/llms.txt")).text();
  assert(!/vaga/i.test(llms), "llms.txt promises a wave section with no wave set");
  const gatedLlms = await (await worker.fetch(new Request(`https://${HOST}/llms.txt`),
    { ...env, SEO_WAVE_MODELS: "5" })).text();
  assert(/## Publicação por vagas/.test(gatedLlms),
    "llms.txt hides the wave that decides which of its address templates resolve");
  assert(/page: null/.test(gatedLlms), "llms.txt does not say where the withheld numbers are");
  for (const needle of ["/pt/preco/{slug}/{ano}", "/pt/depreciacao/{slug}", "/pt/comparar/{slug-a}-vs-{slug-b}",
                        "/pt/preco/{slug}.json", "/pt/mercado/indice"]) {
    assert(llms.includes(needle), `llms.txt does not document ${needle}`);
  }
});

await check("with no INTL_LOCALES the Portuguese robots and llms carry nothing extra", async () => {
  const robots = await (await get("/robots.txt")).text();
  const sitemaps = robots.split("\n").filter(l => l.startsWith("Sitemap:"));
  assert(sitemaps.length === 5 && sitemaps.every(l => !/\/(de|fr|it)\//.test(l)),
    `robots advertises ${sitemaps.length} sitemaps with no locale live: ${sitemaps.join(" | ")}`);
  const llms = await (await get("/llms.txt")).text();
  assert(!/Outros mercados/.test(llms), "llms.txt announces markets that are not live");
  for (const cc of ["/de/", "/fr/", "/it/"]) {
    assert(!llms.includes(cc) && !robots.includes(cc), `${cc} leaks into the Portuguese files`);
  }
  const home = await (await get("/")).text();
  assert(!/Deutsch|Italiano|Français/.test(home), "the language switcher shows with no locale live");
});

await check("/geo is a route of its own and stays out of every cache", async () => {
  const r = await get("/geo");
  assert(r.status === 200, `/geo → ${r.status} (the asset gate or the 404 branch swallowed it)`);
  assert(r.headers.get("cache-control") === "no-store", `/geo says ${r.headers.get("cache-control")}`);
  assert(JSON.parse(await r.text()).c === null, "/geo answered with a country nothing supplied");
  assert((await get("/geo", "POST")).status === 404, "/geo answers methods it does not serve");
  const home = await (await get("/pt")).text();
  assert(!home.includes('id="fc-geo"'),
    "the Portuguese page offers a market switch with no other market live");
});

await check("the IndexNow key answers only at its own address", async () => {
  const key = "0b2d1d9109041a8e753860fe1b6efb6f";
  const keyed = { ...env, INDEXNOW_KEY: key };
  const k = p => worker.fetch(new Request(`https://${HOST}${p}`), keyed);
  const r = await k(`/${key}.txt`);
  assert(r.status === 200, `/${key}.txt → ${r.status}`);
  assert((await r.text()).trim() === key, "the key file does not carry the key itself");
  assert((await k("/0000000000000000000000000000dead.txt")).status === 404,
    "any .txt at the root passes as a key file");
  assert((await get(`/${key}.txt`)).status === 404,
    "the key file answers with no key configured");
});

await check("the deposit routes are gone and answer like any unknown path", async () => {
  for (const path of ["/claim", "/reservas", "/unlocked", "/reserve"]) {
    const r = await get(path);
    assert(r.status === 404, `${path} → ${r.status}, expected 404`);
  }
  const posted = await get("/reserve", "POST");
  assert(posted.status === 404, `POST /reserve → ${posted.status}, expected 404`);
  const wh = await worker.fetch(
    new Request(`https://${HOST}/webhook/stripe`, { method: "POST", body: "{}" }), env);
  assert(wh.status === 404, `POST /webhook/stripe → ${wh.status}, expected 404`);
  const robots = await (await get("/robots.txt")).text();
  for (const gone of ["Disallow: /claim", "Disallow: /reserve", "Disallow: /unlocked", "Disallow: /reservas"]) {
    assert(!robots.includes(gone), `robots.txt still carries "${gone}"`);
  }
  const hz = await (await get("/healthz?verbose=1")).json();
  assert(!("stripe" in hz), "healthz verbose still reports a stripe key");
});

await check("a car page links the OLX ad and no page mentions a deposit", async () => {
  const deal = {
    olx_id: "TESTCAR1", brand: models[deep].b, model: models[deep].m, title: "Carro de teste",
    price_eur: 7000, fair_median: 8500, fair_low: 7600, fair_high: 9400, discount_pct: 0.17,
    est_profit_eur: 1500, year: 2014, mileage_km: 180000, fuel_type: "Diesel", district: "Porto",
    photo_urls: [], days_on_market: 12, first_seen_at: "2026-08-01T00:00:00Z",
    seller_type: "Particular", url: "https://www.olx.pt/d/anuncio/teste",
  };
  const kv2 = new Map();
  const dealEnv = { ...env, KV: { ...env.KV,
    async get(k, type) {
      const v = kv2.get(k);
      if (v === undefined) return null;
      return type === "json" ? JSON.parse(v) : v;
    },
    async put(k, v) { kv2.set(k, v); } } };
  const prev = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const u = typeof input === "string" ? input : input.url;
    if (u.includes("hot_deals_")) return new Response(JSON.stringify({ deals: [deal] }), { status: 200 });
    return prev(input, init);
  };
  try {
    const r = await worker.fetch(new Request(`https://${HOST}/pt/car?olx_id=TESTCAR1`), dealEnv);
    assert(r.status === 200, `/pt/car with a live deal → ${r.status}`);
    const car = await r.text();
    assert(car.includes(`href="${deal.url}"`), "/pt/car does not link the seller's OLX ad");
    assert(car.includes('rel="noopener nofollow"'), "the OLX link lost rel=noopener nofollow");
    const feed = await (await worker.fetch(new Request(`https://${HOST}/pt/mercado`), dealEnv)).text();
    for (const word of [/dep[óo]sito/i, /\bStripe\b/, /\/reservas/, /\/claim/, /desbloquear/i]) {
      assert(!word.test(car), `/pt/car still says ${word}`);
      assert(!word.test(feed), `/pt/mercado still says ${word}`);
    }
  } finally {
    globalThis.fetch = prev;
  }
});

await check("an old address on any hostname reaches its /pt page in one hop", async () => {
  const starts = [
    [`https://olx-car-parser.permikov134.workers.dev/preco/${deep}`, `/pt/preco/${deep}`],
    ["https://www.carsbuyer.org/precos", "/pt/precos"],
    [`http://${HOST}/mercado/indice`, "/pt/mercado/indice"],
    [`https://www.carsbuyer.org/PRECO/${deep.toUpperCase()}/`, `/pt/preco/${deep}`],
    [`https://${HOST}/guias/`, "/pt/guias"],
  ];
  for (const [from, want] of starts) {
    const r = await worker.fetch(new Request(from), env);
    assert(r.status === 301, `${from} → ${r.status}, expected 301`);
    const to = new URL(r.headers.get("location"));
    assert(to.hostname === HOST && to.protocol === "https:",
      `${from} lands on ${to.origin}, not the canonical host`);
    assert(to.pathname === want, `${from} → ${to.pathname}, expected ${want}`);
    const landed = await worker.fetch(new Request(to.toString()), env);
    assert(landed.status === 200,
      `${from} needs a second hop: ${to.pathname} answers ${landed.status}`);
  }
  const dash = await worker.fetch(
    new Request("https://olx-car-parser.permikov134.workers.dev/analytics/Market_Direction"), env);
  assert(new URL(dash.headers.get("location")).pathname === "/analytics/Market_Direction",
    "the off-host redirect lower-cased a case-sensitive analytics path");
});

await check("the canonical-host redirect still bypasses healthz", async () => {
  const hz = await worker.fetch(new Request("https://olx-car-parser.permikov134.workers.dev/healthz"), env);
  assert(hz.status === 200, `healthz was redirected (${hz.status})`);
  const page = await worker.fetch(new Request("https://olx-car-parser.permikov134.workers.dev/pt/precos"), env);
  assert(page.status === 301, `off-host page not redirected (${page.status})`);
});

// ── facets (fuel / district) ────────────────────────────────────────────────
//
// The live blob does not carry `fx`/`dt` yet — model_pages.py emits them from
// the next data build. That is the designed order: the routes must 404 today
// and light up on their own when the data lands, with no deploy. Both halves
// are checked here, against the real blob and against an augmented copy.

await check("facet URLs 404 while the blob has no facet cells", async () => {
  if (models[deep].fx || models[deep].dt || models[deep].tx) return;   // data has landed; skip
  for (const p of [`/pt/preco/${deep}/diesel`, `/pt/preco/${deep}/porto`, "/pt/precos/porto",
                   `/pt/preco/${deep}/automatica`,
                   ...Object.values(DUELS).flatMap(d => [`/pt/${d.path}`, `/pt/${d.path}/${deep}`])]) {
    const r = await get(p);
    assert(r.status === 404, `${p} → ${r.status}, must 404 before the data exists`);
  }
  for (const p of ["/", "/pt/precos", `/pt/preco/${deep}`, "/pt/depreciacao", "/pt/metodologia"]) {
    const body = await (await get(p)).text();
    const links = Object.values(DUELS).flatMap(d =>
      [...body.matchAll(new RegExp(`href="(/pt/${d.path}[^"]*)"`, "g"))].map(m => m[1]));
    assert(links.length === 0, `${p} links ${links[0]} while no model carries the fit`);
  }
});

await check("facet pages appear when the blob carries the cells", async () => {
  const augmented = JSON.parse(JSON.stringify(mdoc));
  augmented.built_at = "2026-08-26T00:00:00Z";        // bust the corpus-stats memo
  const rec = augmented.models[deep];
  rec.fx = [
    { k: "diesel", lbl: "Diesel", n: 40, fl: 5000, fm: 7000, fh: 9000, km: 190000, y0: 2010, y1: 2018,
      vsm: [1.05, 7], vs: { gasolina: [1.2, 6] } },
    { k: "gasolina", lbl: "Gasolina", n: 18, fl: 4200, fm: 5800, fh: 7600, km: 150000, y0: 2008, y1: 2016,
      vsm: [0.9, 5], vs: { diesel: [0.833, 6] } },
  ];
  rec.tx = [
    { k: "manual", lbl: "Manual", n: 60, fl: 2800, fm: 4999, fh: 7500, km: 232000, y0: 2004, y1: 2016 },
    { k: "automatica", lbl: "Automática", n: 20, fl: 14500, fm: 21500, fh: 27000, km: 127000, y0: 2017, y1: 2024 },
  ];
  const FIT = {
    a: { n: 40, r: 0.066, km: 190000, fm: 7000 },
    b: { n: 30, r: 0.086, km: 150000, fm: 5800 },
    ci: 0.0097, t: 4.07, r2: 0.76, y0: 2006, y1: 2022,
    gap: [[6, 0.11, 0.05], [12, -0.02, 0.06]],
  };
  for (const d of Object.values(DUELS)) rec[d.key] = FIT;
  rec.dt = [{ k: "porto", lbl: "Porto", n: 22, fl: 5200, fm: 7300, fh: 9100, km: 185000 }];
  augmented.districts = {
    porto: { lbl: "Porto", n: 4200, fl: 4000, fm: 8000, fh: 14000, kmm: 175000,
             top: [[deep, 22, 7300]] },
  };

  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const u = typeof input === "string" ? input : input.url;
    if (u.includes("models.json")) return new Response(JSON.stringify(augmented), { status: 200 });
    return prevFetch(input, init);
  };
  try {
    for (const p of [`/pt/preco/${deep}/diesel`, `/pt/preco/${deep}/gasolina`, `/pt/preco/${deep}/porto`, "/pt/precos/porto",
                     `/pt/preco/${deep}/manual`, `/pt/preco/${deep}/automatica`,
                     ...Object.values(DUELS).flatMap(d => [`/pt/${d.path}`, `/pt/${d.path}/${deep}`])]) {
      const r = await get(p);
      assert(r.status === 200, `${p} → ${r.status}`);
      const body = await r.text();
      assert(body.includes('<link rel="canonical" href="https://carsbuyer.org' + p + '">'),
        `${p}: canonical is not self`);
      assert(body.includes("index,follow"), `${p}: not indexable`);
      assert(!body.replace(/<script[\s\S]*?<\/script>/g, "").includes("undefined"),
        `${p}: rendered "undefined"`);
    }
    const diesel = await (await get(`/pt/preco/${deep}/diesel`)).text();
    assert(diesel.includes(`/pt/preco/${deep}/gasolina`), "fuel facet does not link its sibling");
    assert(diesel.includes("20% mais caro") && diesel.includes("comparando ano a ano"),
      "fuel facet states no year-matched gap");
    assert(!diesel.includes("21% mais caro"), "fuel facet fell back to the raw medians");

    const auto = await (await get(`/pt/preco/${deep}/automatica`)).text();
    assert(!/% (mais caro|mais barato)/.test(auto),
      "gearbox facet claims a price gap it cannot measure year-matched");
    assert(auto.includes("inclui a diferença de anos"), "gearbox facet hides why there is no percentage");
    assert(auto.includes(`/pt/preco/${deep}/manual`), "gearbox facet does not link its sibling");

    for (const d of Object.values(DUELS)) {
      const page = await (await get(`/pt/${d.path}/${deep}`)).text();
      for (const href of [...page.matchAll(/href="(\/pt\/preco\/[^"]+)"/g)].map(m => m[1])) {
        assert((await get(href)).status === 200,
          `${d.path}/${deep} links ${href}, which does not resolve`);
      }
      assert(/6,6%/.test(page) && /8,6%/.test(page), `${d.path}: lost one of the two rates`);
      assert(page.includes("±1,0 pp"), `${d.path}: hides the interval`);
      assert(page.includes(`/pt/preco/${deep}/${d.a.facet}`), `${d.path}: does not link its facet cuts`);
      const dj = await (await get(`/pt/${d.path}/${deep}.json`)).json();
      assert(dj.distinguishable_at_95 === true && dj.holds_value_better === d.a.json,
        `${d.path}: JSON twin disagrees with the page`);
      assert(dj.measured === "asking_price", `${d.path}: JSON does not say what it measures`);
      const hub = await (await get(`/pt/${d.path}`)).text();
      assert(hub.includes(`/pt/${d.path}/${deep}`), `${d.path}: hub does not link its own page`);
    }

    for (const k of ["diesel", "manual", "porto"]) {
      const r = await get(`/pt/preco/${deep}/${k}.json`);
      assert(r.status === 200, `/pt/preco/${deep}/${k}.json → ${r.status}`);
      assert((r.headers.get("content-type") || "").includes("application/json"),
        `/pt/preco/${deep}/${k}.json still answers with the HTML page`);
      const fj = await r.json();
      assert(fj.facet && fj.facet.key === k, `${k}.json does not name its own cut`);
      assert(fj.measured === "asking_price", `${k}.json does not say what it measures`);
      assert(fj.sample_size > 0, `${k}.json lost the sample size`);
      for (const sib of fj.siblings) {
        assert((await get(new URL(sib.page).pathname)).status === 200,
          `${k}.json advertises ${sib.page} but it answers otherwise`);
      }
    }
    const facetHtml = await (await get(`/pt/preco/${deep}/diesel`)).text();
    assert(facetHtml.includes(`/pt/preco/${deep}/diesel.json`),
      "the facet page hides its own JSON twin");

    const solo = slugs.find(s2 => {
      const r = models[s2];
      for (const kind of ["fx", "tx"]) {
        const cells = r[kind] || [];
        if (cells.length === 1 && r.n && cells[0].n / r.n >= 0.85) return true;
      }
      return false;
    });
    if (solo) {
      const r = models[solo];
      const kind = (r.fx || []).length === 1 && r.fx[0].n / r.n >= 0.85 ? "fx" : "tx";
      const key = r[kind][0].k;
      const red = await get(`/pt/preco/${solo}/${key}`);
      assert(red.status === 301,
        `a retired near-duplicate facet answered ${red.status}, throwing away an indexed URL`);
      assert(new URL(red.headers.get("location")).pathname === `/pt/preco/${solo}`,
        "a retired facet does not fold into its model page");
      const xml2 = await (await get("/pt/sitemap.xml")).text();
      assert(!xml2.includes(`<loc>https://${HOST}/pt/preco/${solo}/${key}</loc>`),
        "sitemap still advertises a retired facet");
    }

    const unknown = await get(`/pt/preco/${deep}/nao-existe`);
    assert(unknown.status === 404, `unknown facet → ${unknown.status}`);
    for (const d of Object.values(DUELS)) {
      const noDuel = slugs.find(s2 => s2 !== deep && !augmented.models[s2][d.key]);
      if (!noDuel) continue;
      const r = await get(`/pt/${d.path}/${noDuel}`);
      assert(r.status === 301 && new URL(r.headers.get("location")).pathname === `/pt/preco/${noDuel}`,
        `${d.path}: a page exists for a model with no fit, or its address is not sent to the model page`);
    }
    assert((await get("/pt/precos/nao-existe")).status === 404, "served a district we have no data for");

    const xml = await (await get("/pt/sitemap.xml")).text();
    for (const want of [`/pt/preco/${deep}/diesel`, `/pt/preco/${deep}/porto`, "/pt/precos/porto",
                        `/pt/preco/${deep}/automatica`,
                        ...Object.values(DUELS).flatMap(d => [`/pt/${d.path}`, `/pt/${d.path}/${deep}`])]) {
      assert(xml.includes(`<loc>https://carsbuyer.org${want}</loc>`), `sitemap missing ${want}`);
    }

    // In the sitemap is not enough. A page nothing on the site links to is an
    // orphan: a crawler reaches it once and a reader never does.
    const modelPage = await (await get(`/pt/preco/${deep}`)).text();
    for (const want of [`/pt/preco/${deep}/diesel`, `/pt/preco/${deep}/gasolina`, `/pt/preco/${deep}/porto`,
                        `/pt/preco/${deep}/manual`, `/pt/preco/${deep}/automatica`,
                        ...Object.values(DUELS).map(d => `/pt/${d.path}/${deep}`)]) {
      assert(modelPage.includes(want), `model page does not link ${want}`);
    }
    const hub = await (await get("/pt/precos")).text();
    assert(hub.includes('href="/pt/precos/porto"'), "/pt/precos does not link the district pages");
  } finally {
    globalThis.fetch = prevFetch;
  }
});

await check("the wave ranks on the sticky count, so a daily dip at the edge does not swap models", async () => {
  const synthetic = {
    "a-edge": { n: 68, ns: 72 },
    "b-rival": { n: 70, ns: 70 },
    "c-top": { n: 120 },
  };
  try {
    setWave("2");
    const w = waveSlugs(synthetic, "2026-11-22T00:00:00Z");
    assert(w.has("c-top") && w.has("a-edge") && !w.has("b-rival"),
      `the wave followed today's raw count instead of the sticky one: ${[...w].join(", ")}`);
    const raw = waveSlugs({ "a-edge": { n: 68 }, "b-rival": { n: 70 }, "c-top": { n: 120 } }, "2026-11-22T00:00:01Z");
    assert(raw.has("b-rival") && !raw.has("a-edge"), "a blob without the sticky count no longer ranks on n");
  } finally {
    setWave("");
  }
});

// ── staged rollout ──────────────────────────────────────────────────────────
await check("a wave gates the router, the sitemap and the on-page links together", async () => {
  const wave = 5;
  const gated = { ...env, SEO_WAVE_MODELS: String(wave) };
  const g = (p) => worker.fetch(new Request(`https://${HOST}${p}`), gated);
  const inWave = slugs.slice().sort((a, b) => waveN(models[b]) - waveN(models[a])
    || (a < b ? -1 : 1)).slice(0, wave);
  const outside = slugs.find(s => !inWave.includes(s) && yearPageYears(models[s]).length);
  assert(outside, "fixture has no model outside a 5-model wave");

  // The model page itself stays live — only the second layer is staged.
  assert((await g(`/pt/preco/${outside}`)).status === 200, "wave hid a model page");
  const yr = yearPageYears(models[outside])[0];
  const outsideYear = await g(`/pt/preco/${outside}/${yr}`);
  assert(outsideYear.status === 301 && new URL(outsideYear.headers.get("location")).pathname === `/pt/preco/${outside}`,
    "a year page outside the wave is served, or its old address is not sent to the model page");
  const insideYear = yearPageYears(models[inWave[0]])[0];
  assert((await g(`/pt/preco/${inWave[0]}/${insideYear}`)).status === 200,
    "a year page inside the wave is not reachable");

  // Unreachable AND unlinked: an in-page link to a 404 is worse than no page.
  const page = await (await g(`/pt/preco/${outside}`)).text();
  assert(!page.includes(`/pt/preco/${outside}/${yr}`), "model page links a year page the wave hides");
  const gatedHub = await (await g("/pt/precos")).text();
  assert(!gatedHub.includes(`/pt/preco/${outside}/${yr}`), "the hub links a year page the wave hides");
  assert(gatedHub.includes(`/pt/preco/${inWave[0]}/${insideYear}`), "the hub dropped a year page inside the wave");

  const feed = await (await g(`/pt/preco/${outside}.json`)).json();
  const advertised = feed.by_year.filter(c => c.page);
  assert(advertised.length === 0,
    `JSON feed advertises ${advertised.length} year pages the wave hides`);
  assert(feed.by_year.some(c => c.year === yr),
    "JSON feed dropped the year cell along with its page");
  assert(feed.related.depreciation === null && feed.related.facets.length === 0,
    "JSON feed advertises related pages the wave hides");
  assert(feed.by_fuel.every(c => c.page === null) && feed.by_transmission.every(c => c.page === null),
    "JSON feed advertises facet pages the wave hides");
  const insideFeed = await (await g(`/pt/preco/${inWave[0]}.json`)).json();
  const advertisedInside = insideFeed.by_year.filter(x => x.page);
  assert(advertisedInside.length > 0,
    "the deepest model in the wave advertises no year page at all — the feed lost its link graph");
  assert(insideFeed.related.depreciation || insideFeed.related.liquidity,
    "the feed advertises no related page for the deepest model in the wave");
  assert(insideFeed.related.facets.length > 0,
    "the feed advertises no facet page for the deepest model in the wave");
  assert(insideFeed.by_fuel.some(c => c.page) || insideFeed.by_transmission.some(c => c.page),
    "the feed carries facet breakdowns but no addresses for any of them");
  for (const c of advertisedInside) {
    assert((await g(new URL(c.page).pathname)).status === 200,
      `JSON feed advertises ${c.page} but it answers otherwise`);
  }
  for (const u of [insideFeed.related.depreciation, insideFeed.related.liquidity,
                   ...insideFeed.related.facets, ...insideFeed.related.duels].filter(Boolean)) {
    assert((await g(new URL(u).pathname)).status === 200,
      `JSON feed advertises ${u} but it answers otherwise`);
  }

  const duelOutside = slugs.find(s2 => !inWave.includes(s2)
    && Object.values(DUELS).some(d => models[s2][d.key]));
  if (duelOutside) {
    const d = Object.values(DUELS).find(x => models[duelOutside][x.key]);
    const page = await (await g(`/pt/${d.path}/${duelOutside}`)).text();
    for (const href of [...page.matchAll(/href="(\/pt\/preco\/[^"]+)"/g)].map(m => m[1])) {
      assert((await g(href)).status === 200,
        `a duel page outside the wave links ${href}, which the wave hides`);
    }
  }

  const xml = await (await g("/pt/sitemap.xml")).text();
  assert(!xml.includes(`<loc>https://${HOST}/pt/preco/${outside}/${yr}</loc>`),
    "sitemap advertises a page outside the wave");
  const gatedYears = [...xml.matchAll(/<loc>[^<]*\/pt\/preco\/[^/<]+\/\d{4}<\/loc>/g)].length;
  const allYears = slugs.reduce((n, s2) => n + yearPageYears(models[s2]).length, 0);
  assert(gatedYears > 0 && gatedYears < allYears,
    `wave did not narrow the sitemap (${gatedYears} of ${allYears})`);

  // Everything the gated sitemap still advertises must resolve.
  for (const loc of [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].slice(0, 60)) {
    const path = new URL(loc[1]).pathname;
    assert((await g(path)).status === 200, `gated sitemap advertises ${path} but it answers otherwise`);
  }
});

await check("the deal feed carries its own markup, and only on the canonical view", async () => {
  const yr = yearPageYears(models[deep])[0];
  const feedDeal = {
    olx_id: "MKT1", brand: models[deep].b, model: models[deep].m, title: "Carro de teste",
    price_eur: 7000, fair_median: 8500, fair_low: 7600, fair_high: 9400, discount_pct: 0.17,
    est_profit_eur: 1500, year: yr, mileage_km: 180000, fuel_type: "Diesel",
    district: "Porto", photo_urls: [], days_on_market: 12,
    first_seen_at: "2026-08-01T00:00:00Z", seller_type: "Particular",
  };
  const feedStamp = "2026-09-01T06:39:25Z";
  const prevFetch = globalThis.fetch;
  const fresh = { ...env, KV: { ...env.KV, async get() { return null; }, async put() {} } };
  globalThis.fetch = async (input, init) => {
    const u = typeof input === "string" ? input : input.url;
    if (u.includes("hot_deals_")) {
      return new Response(JSON.stringify({ built_at: feedStamp, deals: [feedDeal] }), { status: 200 });
    }
    return prevFetch(input, init);
  };
  try {
    const page = await (await worker.fetch(new Request(`https://${HOST}/pt/mercado`), fresh)).text();
    const m = page.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/);
    assert(m, "/pt/mercado still ships no JSON-LD");
    const graph = JSON.parse(m[1])["@graph"];
    const types = graph.map(n => n["@type"]);
    for (const t of ["CollectionPage", "ItemList", "BreadcrumbList"]) {
      assert(types.includes(t), `/pt/mercado JSON-LD is missing ${t}`);
    }
    const coll = graph.find(n => n["@type"] === "CollectionPage");
    assert(coll.dateModified === feedStamp,
      `dateModified is ${coll.dateModified}, not the feed's own stamp`);
    const list = graph.find(n => n["@type"] === "ItemList");
    assert(list.numberOfItems === list.itemListElement.length, "ItemList miscounts itself");
    list.itemListElement.forEach((it, i) => {
      assert(it.position === i + 1, `ItemList position ${it.position} at index ${i}`);
    });
    assert(!coll.mainEntity,
      "CollectionPage claims a list of reference links is the page's main content");
    for (const it of list.itemListElement) {
      const path = new URL(it.url).pathname;
      assert(page.includes(`href="${path}"`), `ItemList advertises ${path}, the page never links it`);
      assert((await worker.fetch(new Request(`https://${HOST}${path}`), fresh)).status === 200,
        `ItemList advertises ${path} but it answers otherwise`);
    }
    assert(page.includes(`/pt/preco/${deep}/${yr}`), "the feed does not link the year of the car it shows");

    const zoned = await (await worker.fetch(new Request(`https://${HOST}/pt/mercado?zone=norte`), fresh)).text();
    assert(!zoned.includes("application/ld+json"),
      "a filtered view ships an ItemList the canonical URL does not serve");
  } finally {
    globalThis.fetch = prevFetch;
  }
});


await check("lastmod tells a frozen archive cut apart from a page rebuilt daily", async () => {
  const kv2 = new Map();
  const env2 = { ...env, KV: {
    async get(k, type) { const v = kv2.get(k); return v === undefined ? null : (type === "json" ? JSON.parse(v) : v); },
    async put(k, v) { kv2.set(k, v); },
    async list() { return { keys: [] }; },
    async delete(k) { kv2.delete(k); },
  } };
  const frozen = { week: "2026-W10", date: "2026-03-09", builtAt: "2026-03-09T06:00:00Z" };
  await env2.KV.put("idx:weeks", JSON.stringify([frozen]));
  const xml = await (await worker.fetch(new Request(`https://${HOST}/pt/sitemap.xml`), env2)).text();
  const row = re => (xml.match(re) || [""])[0];
  const archive = row(new RegExp(`<url><loc>https://${HOST}/pt/mercado/indice/2026-w10</loc>[^]*?</url>`));
  assert(archive.includes("<lastmod>2026-03-09</lastmod>"),
    `a permanent weekly cut claims it changed today: ${archive}`);
  const priv = row(new RegExp(`<url><loc>https://${HOST}/pt/privacidade</loc>[^]*?</url>`));
  assert(!priv.includes("<lastmod>"), `the one static page still dates itself to the build: ${priv}`);
  const model = row(new RegExp(`<url><loc>https://${HOST}/pt/preco/${deep}</loc>[^]*?</url>`));
  assert(model.includes(`<lastmod>${String(mdoc.built_at).slice(0, 10)}</lastmod>`),
    "a page rebuilt every few hours lost its build stamp");
  assert(model.includes("<changefreq>daily</changefreq>"),
    "a page rebuilt every few hours still advertises weekly");
});

await check("the liquidity layer is staged on its own knob, not the price wave", async () => {
  const priceWaved = { ...env, SEO_WAVE_MODELS: "5" };
  const outside = slugs.slice().sort((a, b) => (models[b].n || 0) - (models[a].n || 0)
    || (a < b ? -1 : 1)).slice(5).find(s2 => liquidityOk(models[s2]));
  assert(outside, "fixture has no liquidity model outside a 5-model price wave");
  const g = (p, e) => worker.fetch(new Request(`https://${HOST}${p}`), e);
  assert((await g(`/pt/liquidez/${outside}`, priceWaved)).status === 200,
    "the price wave still hides a liquidity page it does not stage");

  const liqCapped = { ...priceWaved, LIQ_WAVE_MODELS: "1" };
  const deepest = Object.entries(models)
    .filter(([, r]) => liquidityOk(r))
    .sort((a, b) => liqWaveN(b[1]) - liqWaveN(a[1]) || (a[0] < b[0] ? -1 : 1))[0][0];
  assert((await g(`/pt/liquidez/${deepest}`, liqCapped)).status === 200,
    "the liquidity wave hid its own deepest model");
  const hidden = Object.keys(models).find(s2 => s2 !== deepest && liquidityOk(models[s2]));
  if (hidden) {
    assert((await g(`/pt/liquidez/${hidden}`, liqCapped)).status === 404,
      "a liquidity page outside its own wave is still reachable");
    const xml = await (await g("/pt/sitemap.xml", liqCapped)).text();
    assert(!xml.includes(`<loc>https://${HOST}/pt/liquidez/${hidden}</loc>`),
      "sitemap advertises a liquidity page outside its own wave");
  }
});

await check("a cacheable page carries nothing that belongs to one visitor", async () => {
  const PUBLIC = ["/pt/precos", `/pt/preco/${deep}`, `/pt/preco/${deep}/${deepYear}`, "/pt/liquidez",
    "/pt/depreciacao", "/pt/comparar", "/pt/metodologia", "/pt/sobre", "/pt/isv", "/pt/privacidade",
    "/pt/sobrevalorizados", "/pt/mercado/indice"];
  const withCookie = p => worker.fetch(new Request(`https://${HOST}${p}`,
    { headers: { cookie: "fc_uid=deadbeefdeadbeefdeadbeefdeadbeef" } }), env);
  for (const p of PUBLIC) {
    const anon = await get(p);
    if (anon.status !== 200) continue;
    const cc = anon.headers.get("cache-control") || "";
    assert(/^public\b/.test(cc), `${p} is not cacheable (${cc})`);
    assert(!anon.headers.get("set-cookie"),
      `${p} sets a visitor cookie on a response a shared cache may keep`);
    const mine = await withCookie(p);
    assert((await anon.text()) === (await mine.text()),
      `${p} renders differently for a visitor with a cookie — a shared cache would leak it`);
  }
  for (const p of ["/pt", "/pt/mercado", "/pt/avaliar"]) {
    const r = await get(p);
    const cc = r.headers.get("cache-control") || "";
    assert(/private/.test(cc), `${p} carries per-visitor state but is cacheable (${cc})`);
  }
});

// ── KV must not be load-bearing for a render ────────────────────────────────
// The outage these exist for: KV refused ops, every rendered page answered
// 1101, and /healthz plus the sitemap stayed green the whole time.
const PAGES = ["/", "/pt/mercado", "/pt/precos", "/pt/privacidade", "/pt/sobre", "/pt/metodologia", "/pt/isv",
  "/pt/liquidez", "/pt/depreciacao", "/pt/comparar", "/pt/mercado/indice", "/pt/sobrevalorizados", "/pt/avaliar",
  "/pt/car?olx_id=x", `/pt/preco/${deep}`, `/pt/preco/${deep}/${deepYear}`];

await check("a KV that fails every op degrades the page, never 500s", async () => {
  const bang = op => { throw new Error(`KV ${op} failed: 429 Too Many Requests`); };
  const hostile = { ...env, KV: {
    async get() { bang("GET"); }, async put() { bang("PUT"); },
    async delete() { bang("DELETE"); }, async list() { bang("LIST"); },
  } };
  for (const p of PAGES) {
    const r = await worker.fetch(new Request(`https://${HOST}${p}`), hostile);
    assert(r.status < 500, `${p} → ${r.status} with KV refusing every op`);
  }
});

await check("rendering a page spends no KV list op", async () => {
  // One scan per render is what drained the daily list quota, and a cookie no
  // longer buys anything: a returning visitor gets the same page as a crawler.
  let lists = 0;
  const counted = { ...env, KV: { ...env.KV, async list(arg) { lists++; return env.KV.list(arg); } } };
  for (const p of PAGES) await worker.fetch(new Request(`https://${HOST}${p}`), counted);
  const r = await worker.fetch(new Request(`https://${HOST}/pt/mercado`,
    { headers: { cookie: "fc_uid=deadbeefdeadbeefdeadbeefdeadbeef" } }), counted);
  assert(r.status === 200, `returning visitor → ${r.status}`);
  assert(lists === 0, `${lists} list op(s) on a plain render`);
});

// ── weekly index: the cron, and the honesty about gaps ──────────────────────

await check("ISO week labels and their Mondays agree, including the year seam", async () => {
  const wk = (s2) => isoWeek(new Date(s2 + "T12:00:00Z"));
  assert(wk("2026-08-30") === "2026-W35", "Sunday still belongs to the week that started Monday");
  assert(wk("2026-08-31") === "2026-W36", "Monday must start a new week");
  // The week containing 1 January is the classic off-by-one; both of these are W53.
  assert(wk("2026-12-28") === "2026-W53" && wk("2027-01-03") === "2026-W53",
    "year seam mislabelled");
  // Round-trip: the Monday of a label must map back to that label.
  for (const label of ["2026-W01", "2026-W35", "2026-W53", "2027-W01"]) {
    const mon = isoWeekStart(label);
    assert(mon && mon.getUTCDay() === 1, `${label}: week start is not a Monday`);
    assert(isoWeek(mon) === label, `${label} does not round-trip (got ${isoWeek(mon)})`);
  }
});

await check("gaps are reported, never invented", async () => {
  const hist = [{ week: "2026-W35" }, { week: "2026-W38" }];
  assert(JSON.stringify(missingWeeks(hist, "2026-W39")) === JSON.stringify(["2026-W36", "2026-W37"]),
    "gap detection is wrong");
  // The current week is not a gap — it is simply not written yet.
  assert(missingWeeks([{ week: "2026-W35" }], "2026-W36").length === 0, "current week counted as a gap");
  assert(missingWeeks([], "2026-W36").length === 0, "an empty archive is not a hole");
});

await check("the cron writes one row per week and never rewrites one", async () => {
  kv.clear();
  const monday = new Date("2026-08-31T00:05:00Z");
  const wk = isoWeek(monday);

  const r1 = await worker.scheduled({ scheduledTime: monday.getTime() }, env, {});
  const keys = () => [...kv.keys()].filter(k => k.startsWith("idx:week:"));
  assert(keys().length === 1, `cron wrote ${keys().length} keys, expected 1`);
  const written = kv.get(`idx:week:${wk}`);
  assert(written, "cron did not write the current week");

  // The rest of the week must be no-ops — that is what makes a daily cron safe.
  for (let d = 1; d < 7; d++) {
    const t = new Date(monday.getTime() + d * 86400000);
    await worker.scheduled({ scheduledTime: t.getTime() }, env, {});
  }
  assert(keys().length === 1, "a later day in the same week wrote a second row");
  assert(kv.get(`idx:week:${wk}`) === written, "the archived week was rewritten");

  // The row records which path wrote it. This is the whole point: on Monday the
  // question "did the cron fire, or did a crawler happen by?" is answered by the
  // data instead of by an argument from timing.
  assert(JSON.parse(written).src === "cron", "a cron-written row is not marked as such");

  // Next Monday is a new week and must be recorded.
  const nextMon = new Date(monday.getTime() + 7 * 86400000);
  await worker.scheduled({ scheduledTime: nextMon.getTime() }, env, {});
  assert(keys().length === 2, "a new week was not recorded");
  assert(kv.get(`idx:week:${isoWeek(nextMon)}`), "next week's key is missing");
});

await check("a week the cron missed shows on the page as a gap", async () => {
  kv.clear();
  // Build the history relative to the REAL current week, because that is what
  // the handler compares against — a fixture pinned to fixed dates would stop
  // meaning anything the moment the calendar moved past it.
  const nowWk = isoWeek(new Date());
  const back = (n) => isoWeek(new Date(isoWeekStart(nowWk).getTime() - n * 7 * 86400000));
  const twoAgo = back(2), oneAgo = back(1);
  const row = (week) => ({ week, date: "2026-01-01", models: 10, listings: 100,
                           priceMed: 8000, kmMed: 170000, sellMed: 29, depMed: 0.1 });
  // twoAgo recorded, oneAgo missed, and the current week will be written on load.
  kv.set("idx:weeks", JSON.stringify([row(twoAgo)]));
  kv.set(`idx:week:${twoAgo}`, JSON.stringify(row(twoAgo)));

  const page = await (await get("/pt/mercado/indice")).text();
  assert(JSON.parse(kv.get(`idx:week:${nowWk}`)).src === "web",
    "a row written by a page request is not marked as such");
  assert(page.includes(oneAgo), `the missing week ${oneAgo} is not named on the page`);
  assert(/Faltam 1 semana no hist/.test(page), "the page does not admit the gap");
  // And the hole must not have been quietly filled with today's numbers.
  assert(!kv.has(`idx:week:${oneAgo}`), "a past week was backfilled with current data");
  // The current week, by contrast, is written on this very request.
  assert(kv.has(`idx:week:${nowWk}`), "the current week was not recorded");
});

await check("a closed month gets a permanent address, the open one does not", async () => {
  kv.clear();
  const nowWk = isoWeek(new Date());
  const at = (n) => isoWeek(new Date(isoWeekStart(nowWk).getTime() - n * 7 * 86400000));
  const hist = [];
  for (let i = 8; i >= 1; i--) {
    hist.push({ week: at(i), date: "2026-01-01", models: 10, listings: 100 + i,
                priceMed: 8000 + i, kmMed: 170000, sellMed: 29, depMed: 0.1 });
  }
  kv.set("idx:weeks", JSON.stringify(hist));
  const cuts = monthlyCuts(hist, nowWk);
  assert(cuts.length >= 1, "eight weeks back did not close a single month");

  for (const c of cuts) {
    const r = await get(`/pt/mercado/indice/${c.month}`);
    assert(r.status === 200, `/pt/mercado/indice/${c.month} → ${r.status}`);
    const body = await r.text();
    assert(body.includes(`https://${HOST}/pt/mercado/indice/${c.month}`), `${c.month}: no permanent address on the page`);
    assert(body.includes(`<link rel="canonical" href="https://${HOST}/pt/mercado/indice/${c.month}">`),
      `${c.month}: the month page is not its own canonical`);
  }
  const open = isoWeekMonth(nowWk);
  assert((await get(`/pt/mercado/indice/${open}`)).status === 404, "served the month still in progress");

  const before = kv.get("idx:weeks");
  await get(`/pt/mercado/indice/${cuts[0].month}`);
  await get("/pt/mercado/indice");
  const after = JSON.parse(kv.get("idx:weeks"));
  for (const h of JSON.parse(before)) {
    const same = after.find(x => x.week === h.week);
    assert(same && JSON.stringify(same) === JSON.stringify(h), `week ${h.week} changed under its own URL`);
  }

  const xml = await (await get("/pt/sitemap.xml")).text();
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => new URL(m[1]).pathname);
  const listed = locs.filter(p => /^\/pt\/mercado\/indice\/\d{4}-\d{2}$/.test(p)).sort();
  const expected = cuts.map(c => `/pt/mercado/indice/${c.month}`).sort();
  assert(listed.join() === expected.join(), `sitemap months ${listed.join()} vs router ${expected.join()}`);
});

await check("no data means no row, not a row of nulls", async () => {
  kv.clear();
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const u = typeof input === "string" ? input : input.url;
    if (u.includes("models.json")) return new Response("nope", { status: 500 });
    return prevFetch(input, init);
  };
  try {
    await worker.scheduled({ scheduledTime: Date.now() }, env, {});
    assert([...kv.keys()].filter(k => k.startsWith("idx:week:")).length === 0,
      "wrote a snapshot with no market data behind it");
  } finally { globalThis.fetch = prevFetch; }
});

await check("every icon the pages link to is served without the auth gate", async () => {
  const head = await (await worker.fetch(new Request(`https://${HOST}/pt`), env, {})).text();
  const linked = [...head.matchAll(/<link rel="(?:icon|apple-touch-icon)"[^>]*href="([^"]+)"/g)]
    .map(m => m[1]);
  assert(linked.length >= 2, "the pages stopped linking any icon at all");
  for (const href of linked) {
    const res = await worker.fetch(new Request(`https://${HOST}${href}`), env, {});
    assert(res.status === 200, `${href} answered ${res.status} — a linked icon must never 401 or 404`);
    const ct = res.headers.get("content-type") || "";
    assert(!ct.includes("text/html"),
      `${href} fell through to the SPA fallback and returned HTML instead of an image`);
  }
});

await check("the retired lead endpoint collects nothing and sends people to the valuation", async () => {
  const before = [...kv.keys()].filter(k => k.startsWith("lead:")).length;
  for (const method of ["POST", "GET"]) {
    const r = await worker.fetch(new Request(`https://${HOST}/pt/lead`, {
      method,
      ...(method === "POST" ? {
        headers: { "content-type": "application/x-www-form-urlencoded", origin: `https://${HOST}` },
        body: "nome_modelo=Golf&ano=2015&contacto=912345678&consent=1",
      } : {}),
    }), env);
    assert(r.status === 303, `${method} /lead → ${r.status}, expected 303 so a POST turns into a GET`);
    assert(new URL(r.headers.get("location"), `https://${HOST}`).pathname === "/pt/avaliar",
      `${method} /lead → ${r.headers.get("location")}`);
  }
  const after = [...kv.keys()].filter(k => k.startsWith("lead:")).length;
  assert(after === before, "a contact was still stored by the retired endpoint");
});
await check("seller pages resolve, the hub links them and the sitemap lists them", async () => {
  const hub = await get("/pt/vender");
  assert(hub.status === 200, `/pt/vender → ${hub.status}`);
  const hubBody = await hub.text();
  const eligible = slugs.filter(s => venderOk(models[s]));
  assert(eligible.length > 0, "no eligible seller model in the fixture");
  const s = eligible[0];
  assert(hubBody.includes(`/pt/vender/${s}`), "hub does not link an eligible model");
  const page = await get(`/pt/vender/${s}`);
  assert(page.status === 200, `/pt/vender/${s} → ${page.status}`);
  const j = await get(`/pt/vender/${s}.json`);
  assert(j.status === 200 && (j.headers.get("content-type") || "").includes("json"), "seller JSON twin is not served");
  const miss = await get("/pt/vender/modelo-que-nao-existe");
  assert(miss.status === 404, `unknown seller page → ${miss.status}`);
  const sm = await (await get("/pt/sitemap.xml")).text();
  assert(sm.includes(`/pt/vender/${s}<`) || sm.includes(`/pt/vender/${s}</loc>`), "sitemap does not list the seller page");
  assert(sm.includes(`https://${HOST}/pt/vender</loc>`), "sitemap does not list the seller hub");
});

await check("seller guides resolve and are listed in the sitemap", async () => {
  const hub = await get("/pt/guias");
  assert(hub.status === 200, `/pt/guias → ${hub.status}`);
  const first = GUIDES[0].slug;
  const page = await get(`/pt/guias/${first}`);
  assert(page.status === 200, `/pt/guias/${first} → ${page.status}`);
  const miss = await get("/pt/guias/guia-que-nao-existe");
  assert(miss.status === 404, `unknown guide → ${miss.status}`);
  const sm = await (await get("/pt/sitemap.xml")).text();
  for (const g of GUIDES) assert(sm.includes(`/pt/guias/${g.slug}</loc>`), `sitemap does not list ${g.slug}`);
});

await check("loss guides stay available and in both sitemaps during a models outage", async () => {
  const savedFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.url;
    return url === RELEASE ? new Response("", { status: 503 }) : savedFetch(input, init);
  };
  try {
    const claimGuides = GUIDES.filter(g => g.audience === "sinistro");
    const hub = await get("/pt/guias");
    assert(hub.status === 200 && (await hub.text()).includes('id="perda-total"'), "loss guides hub unavailable");
    for (const { slug } of claimGuides) {
      const path = `/pt/guias/${slug}`;
      const page = await get(path);
      assert(page.status === 200, `${path} unavailable`);
      const body = await page.text();
      assert(body.includes(`href="https://${HOST}${path}"`) && body.includes("index,follow"), "lost canonical or indexing");
      assert(body.includes(`href="/pt${REPORT_PATH}#pedido"`), "lost link to verification form");
    }
    for (const path of ["/pt/sitemap.xml", "/sitemap-core.xml"]) {
      const sm = await (await get(path)).text();
      for (const { slug } of claimGuides) {
        assert(sm.includes(`/pt/guias/${slug}</loc>`), `${path} dropped ${slug}`);
      }
      assert(sm.includes(`/pt${REPORT_PATH}</loc><lastmod>${REPORT_UPDATED}</lastmod>`), `${path} lacks the report's change date`);
    }
  } finally { globalThis.fetch = savedFetch; }
});

await check("sitemap lastmod follows the page's own change stamp when the blob carries one", async () => {
  const rec = models[deep];
  const had = rec.u;
  rec.u = "2026-01-02";
  try {
    kv.delete("cache:models");
    const sm = await (await get("/pt/sitemap.xml")).text();
    const line = sm.split("<url>").find(x => x.includes(`/pt/preco/${deep}</loc>`)) || "";
    assert(line.includes("<lastmod>2026-01-02</lastmod>"), `model page lastmod ignores rec.u: ${line.slice(0, 160)}`);
    const guide = sm.split("<url>").find(x => x.includes(`/pt/guias/${GUIDES[0].slug}</loc>`)) || "";
    assert(/<lastmod>\d{4}-\d{2}-\d{2}<\/lastmod>/.test(guide), "guide lastmod missing");
  } finally {
    if (had === undefined) delete rec.u; else rec.u = had;
  }
});

await check("the guides are linked from the pages that carry the traffic, with one owner per anchor", async () => {
  let slug = null;
  for (const s of Object.keys(models)) {
    if (!yearPageYears(models[s]).length) continue;
    if ((await get(`/pt/vender/${s}`)).status === 200) { slug = s; break; }
  }
  assert(slug, "no model has both a seller page and a year page — the fixture cannot test this");
  const year = yearPageYears(models[slug])[0];

  const pages = {
    "/pt/preco/": await (await get(`/pt/preco/${slug}`)).text(),
    "/pt/preco/{ano}": await (await get(`/pt/preco/${slug}/${year}`)).text(),
    "/pt/vender/": await (await get(`/pt/vender/${slug}`)).text(),
  };
  for (const [name, html] of Object.entries(pages)) {
    const deep = [...html.matchAll(/href="\/pt\/guias\/([a-z0-9-]+)"/g)].map(m => m[1]);
    assert(deep.length > 0, `${name} still links no guide at all, only the hub`);
    assert(deep.includes("documentos-para-vender-carro"),
      `${name} does not reach the guide that owns the sale-document queries`);
  }

  const sellerGuides = [...pages["/pt/vender/"].matchAll(/href="\/pt\/guias\/([a-z0-9-]+)"/g)].map(m => m[1]);
  assert(sellerGuides.includes("registo-de-propriedade-automovel"),
    "the seller page does not reach the registo guide, the one query family with real volume");

  const anchor = /<a href="\/pt\/guias\/([a-z0-9-]+)">[^<]*contrato de compra e venda[^<]*<\/a>/g;
  const owners = new Set();
  for (const html of Object.values(pages)) {
    for (const m of html.matchAll(anchor)) owners.add(m[1]);
  }
  assert(owners.size === 1 && owners.has("documentos-para-vender-carro"),
    `the "contrato de compra e venda" anchor points at ${[...owners].join(", ") || "nothing"} — it must name one owner`);
});

await check("a dated snapshot keeps saying the same thing after the live numbers move", async () => {
  for (const k of [...kv.keys()]) if (k.startsWith("snap:models:") || k.startsWith("idx:")) kv.delete(k);
  const slug = Object.keys(models)[0];
  const before = models[slug].fm;

  await get("/pt/mercado/indice");
  const weeks = JSON.parse(kv.get("snap:models:weeks") || "[]");
  assert(weeks.length === 1, `one week should be archived, got ${weeks.length}`);
  const token = weeks[0].toLowerCase();

  const full = await (await get(`/pt/historico/${token}.json`)).json();
  assert(full.week === weeks[0] && full.date, "the cut does not carry its own week and date");
  assert(full.models[slug].fm === before, "the archived median is not the one that was live");

  models[slug].fm = before + 12345;
  try {
    const live = await (await get(`/pt/preco/${slug}.json`)).json();
    assert(JSON.stringify(live).includes(String(before + 12345)), "the live page did not move");
    const again = await (await get(`/pt/historico/${token}.json`)).json();
    assert(again.models[slug].fm === before,
      "the archive moved with the live data — then citing it is worth nothing");
    const one = await (await get(`/pt/historico/${token}/${slug}.json`)).json();
    assert(one.slug === slug && one.fm === before && one.week === weeks[0],
      "the per-model cut disagrees with the full cut");
    assert(Array.isArray(one.yr), "the per-model cut lost its per-year cells");
  } finally { models[slug].fm = before; }

  await get("/pt/mercado/indice");
  assert(JSON.parse(kv.get("snap:models:weeks")).length === 1, "the same week was archived twice");

  for (const bad of ["/pt/historico/1999-w03.json", "/pt/historico/nonsense.json", `/pt/historico/${token}/no-such-model.json`,
                     `/pt/historico/${token}`, `/pt/historico/${token}/a/b.json`]) {
    const r = await get(bad);
    assert(r.status === 404, `${bad} → ${r.status}, expected 404`);
  }
  const hub = await get("/pt/historico");
  assert(hub.status === 200, `/pt/historico → ${hub.status}`);
  assert((await hub.text()).includes(`/pt/historico/${token}.json`), "the hub does not link the week it has");

  const head = (await get(`/pt/historico/${token}.json`)).headers.get("cache-control") || "";
  assert(head.includes("immutable"), `frozen data served as mutable: ${head}`);

  const llms = await (await get("/llms.txt")).text();
  assert(llms.includes("/pt/historico"), "llms.txt never mentions the archive an agent should cite");
  assert(/\/pt\/historico\/\{AAAA\}-w\{SS\}\/\{slug\}\.json/.test(llms), "llms.txt does not give the per-model address shape");
  const sm = await (await get("/pt/sitemap.xml")).text();
  assert(sm.includes("<loc>https://carsbuyer.org/pt/historico</loc>"), "the archive hub is not in the sitemap");
  assert(!sm.includes("/pt/historico/"), "frozen cuts must stay out of the sitemap, they are for citing not for ranking");

  const page = await (await get(`/pt/preco/${slug}`)).text();
  assert(page.includes('href="/pt/historico"'), "a page full of numbers does not point at the dated archive");
});

await check("AI fetches are counted by agent, and only a live answer leaves a sample", async () => {
  for (const k of [...kv.keys()]) if (k.startsWith("ai:hit:") || k.startsWith("aihit:")) kv.delete(k);
  const visit = (ua, path = "/pt/precos") =>
    worker.fetch(new Request(`https://${HOST}${path}`, { headers: { "user-agent": ua } }), env);

  await visit("Mozilla/5.0 (compatible; ChatGPT-User/1.0; +https://openai.com/bot)");
  await visit("Mozilla/5.0 (compatible; GPTBot/1.2; +https://openai.com/gptbot)");
  await visit("Mozilla/5.0 (compatible; PerplexityBot/1.0; +https://perplexity.ai/perplexitybot)");
  await visit("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15) Safari/605.1.15");

  const counted = [...kv.keys()].filter(k => k.startsWith("ai:hit:")).map(k => k.split(":").pop()).sort();
  assert(counted.join(",") === "chatgpt-user,gptbot,perplexitybot",
    `agents counted: ${counted.join(",") || "none"}`);

  const samples = [...kv.keys()].filter(k => k.startsWith("aihit:")).map(k => JSON.parse(kv.get(k)));
  assert(samples.length === 1, `a live answer must leave exactly one sample, got ${samples.length}`);
  assert(samples[0].agent === "chatgpt-user" && samples[0].path === "/pt/precos",
    "the sample does not say who asked for what");

  await visit("Mozilla/5.0 (compatible; Claude-User/1.0; +Claude-User@anthropic.com)");
  assert([...kv.keys()].some(k => k.endsWith(":claude-user")), "Claude-User was swallowed by the ClaudeBot rule");

  const gptKey = [...kv.keys()].find(k => k.startsWith("ai:hit:") && k.endsWith(":gptbot"));
  const gptBefore = kv.get(gptKey);
  await visit("Mozilla/5.0 (compatible; GPTBot/1.2)", "/healthz");
  assert(kv.get(gptKey) === gptBefore, "a healthz probe was counted as an AI fetch of the site");
  await visit("Mozilla/5.0 (compatible; GPTBot/1.2)", "/robots.txt");
  assert(kv.get(gptKey) === String(Number(gptBefore) + 1), "a crawler reading robots.txt was not counted");

  const guard = await worker.fetch(new Request(`https://${HOST}/analytics/ai.json`), env);
  assert(guard.status === 401, `ai.json without auth → ${guard.status}`);
});

await check("the admin counters read every key they list", async () => {
  const store = new Map([
    ["ai:hit:2026-09-20:chatgpt-user", "5"],
    ["ai:hit:2026-09-21:gptbot", "2"],
    ["click:hist:2026-09-21:ano", "4"],
    ["click:drop:2026-09-21:nav", "3"],
    ["sell:want:2026-09-21:modelo", "2"],
    ["sell:drop:2026-09-21:bot", "7"],
    ["sellhit:2026-09-21T10:00:00Z:x", JSON.stringify({ from: "modelo", m: "vw-golf", drop: null })],
  ]);
  for (let i = 0; i < 40; i++) {
    store.set(`aihit:2026-09-21T10:00:${String(i).padStart(2, "0")}Z:x`, JSON.stringify({ agent: "chatgpt-user", path: `/pt/p${i}` }));
    store.set(`histhit:2026-09-21T10:00:${String(i).padStart(2, "0")}Z:x`, JSON.stringify({ from: "ano", drop: null }));
  }
  const kvEnv = {
    ...env, ANALYTICS_USER: "u", ANALYTICS_PASS: "p",
    KV: {
      async get(k, type) { const v = store.get(k); return v === undefined ? null : (type === "json" ? JSON.parse(v) : v); },
      async put(k, v) { store.set(k, v); },
      async list({ prefix = "" } = {}) {
        return { keys: [...store.keys()].filter(k => k.startsWith(prefix)).sort().map(name => ({ name })), list_complete: true };
      },
      async delete(k) { store.delete(k); },
    },
  };
  const auth = { authorization: "Basic " + Buffer.from("u:p").toString("base64") };
  const ai = await worker.fetch(new Request(`https://${HOST}/analytics/ai.json`, { headers: auth }), kvEnv);
  assert(ai.status === 200, `ai.json with auth → ${ai.status}`);
  const aj = await ai.json();
  assert(aj.days["2026-09-20"]["chatgpt-user"] === 5 && aj.days["2026-09-21"].gptbot === 2, "ai.json lost a daily count");
  assert(aj.hits.length === 40 && aj.hits[0].path === "/pt/p39", "ai.json lost samples or their newest-first order");
  const cl = await (await worker.fetch(new Request(`https://${HOST}/analytics/clicks.json`, { headers: auth }), kvEnv)).json();
  assert(cl.days["2026-09-21"].ano === 4 && cl.drops["2026-09-21"].nav === 3, "clicks.json lost a daily count");
  assert(cl.hits.length === 40, `clicks.json returned ${cl.hits.length} samples`);
  const sj = await (await worker.fetch(new Request(`https://${HOST}/analytics/sell.json`, { headers: auth }), kvEnv)).json();
  assert(sj.days["2026-09-21"].modelo === 2 && sj.drops["2026-09-21"].bot === 7, "sell.json lost a daily count");
  assert(sj.hits.length === 1 && sj.hits[0].m === "vw-golf", "sell.json mixed in the history samples or lost its own");
  assert(!("modelo" in (cl.days["2026-09-21"] || {})), "the history counter picked up the stand clicks");
});

await check("the stand offer is a counted page that asks for nothing", async () => {
  const sellKeys = prefix => [...kv.keys()].filter(k => k.startsWith(prefix));
  const wanted = () => sellKeys("sell:want:").reduce((n, k) => n + Number(kv.get(k)), 0);
  const samples = () => sellKeys("sellhit:").map(k => JSON.parse(kv.get(k)));
  const url = `https://${HOST}/pt/ir/vender?from=modelo&m=${deep}&y=${deepYear}`;
  const wantBefore = wanted();
  const samplesBefore = sellKeys("sellhit:").length;
  const r = await worker.fetch(withCf(new Request(url, { headers: {
    ...browser("Mozilla/5.0 (iPhone)"),
    referer: `https://${HOST}/pt/avaliar?q=${encodeURIComponent("https://www.olx.pt/d/anuncio/bmw-320d-IDJx8YzAb.html")}`,
    "cf-connecting-ip": "203.0.113.7", "x-forwarded-for": "203.0.113.7",
  } }), { region: "Lisbon", country: "PT" }), env);
  assert(r.status === 303, `stand click → ${r.status}, expected a redirect away from the counter`);
  assert((r.headers.get("cache-control") || "").includes("no-store"), "the counted redirect is cacheable");
  const landing = new URL(r.headers.get("location"), `https://${HOST}`);
  assert(landing.pathname === "/pt/ir/vender" && landing.searchParams.get("ok") === "1"
    && landing.searchParams.get("m") === deep && landing.searchParams.get("y") === String(deepYear),
    `the redirect lost the car or the done flag: ${landing}`);
  const want = sellKeys("sell:want:");
  assert(want.some(k => k.endsWith(":modelo")), "a person's click was not counted under its source");
  assert(wanted() === wantBefore + 1, "one click moved the counter by more than one");
  const fresh = samples().filter(h => h.region === "Lisbon");
  assert(sellKeys("sellhit:").length === samplesBefore + 1 && fresh.length === 1, "the click left no sample");
  assert(fresh[0].m === deep && fresh[0].y === deepYear && fresh[0].drop === null, "the sample lost the car");
  assert(!JSON.stringify(fresh[0]).includes("203.0.113.7"), "the sample stores the visitor's address");
  assert(fresh[0].ref === "/pt/avaliar", `the sample keeps what the visitor pasted: ${fresh[0].ref}`);

  const shown = await worker.fetch(new Request(landing, { headers: browser("Mozilla/5.0 (iPhone)") }), env);
  assert(shown.status === 200, `stand offer page → ${shown.status}`);
  const page = await shown.text();
  assert(page.includes("Ainda não temos stands parceiros"), "the page after the click does not say there is no stand yet");
  assert(page.includes("noindex"), "the stand offer page is indexable");
  assert(!/<form|<input|<textarea/i.test(page), "the stand offer page collects something after all");
  assert(page.includes(`/pt/guias/vender-carro-a-stand`), "the stand offer page does not point to the stand guide");
  assert(page.includes(models[deep].m), "the stand offer page forgot which car it was about");
  assert(wanted() === wantBefore + 1, "showing the page after the click counted it again, so every reload is a new seller");

  const internal = await worker.fetch(new Request(`${url}&int=1`, { headers: browser("Mozilla/5.0 (Macintosh) Safari/605") }), env);
  assert(internal.status === 303 && wanted() === wantBefore + 1, "the owner's own click was counted as a seller");
  assert(sellKeys("sell:drop:").some(k => k.endsWith(":internal")), "the owner's click was dropped without a trace");

  const bot = await worker.fetch(new Request(url, { headers: { "user-agent": "Googlebot/2.1" } }), env);
  assert(bot.status === 303, `bot on the stand offer → ${bot.status}`);
  assert(wanted() === wantBefore + 1, "a crawler was counted as a seller");
  assert(sellKeys("sell:drop:").some(k => k.endsWith(":bot")), "the crawler was dropped without a trace");

  const odd = await worker.fetch(new Request(`https://${HOST}/pt/ir/vender?from=<x>&m=__proto__&y=1066`, { headers: browser("Mozilla/5.0") }), env);
  assert(odd.status === 303 && sellKeys("sell:want:").some(k => k.endsWith(":outro")), "an unknown source is not folded into outro");
  const oddHit = samples().find(h => h.from === "outro");
  assert(oddHit && oddHit.m === null && oddHit.y === null, "junk model or year made it into the sample");
  const oddPage = await worker.fetch(new Request(new URL(odd.headers.get("location"), `https://${HOST}`), { headers: browser("Mozilla/5.0") }), env);
  assert(oddPage.status === 200 && !(await oddPage.text()).includes("__proto__"), "junk from the query leaked into the page");

  assert((await get("/pt/ir/vender", "POST")).status === 404, "the counter answers a POST");
  assert((await get("/analytics/sell.json")).status === 401, "sell.json is readable without auth");
});

await check("the history link is a counted redirect to the partner url", async () => {
  const miss = await get("/pt/ir/historico?from=ano");
  assert(miss.status === 404, `redirect without a partner url → ${miss.status}`);
  env.HISTORY_REPORT_URL = "https://partner.example/pt";
  try {
    const before = [...kv.keys()].filter(k => k.startsWith("click:hist:")).length;
    const r = await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=ano`, { headers: browser("Mozilla/5.0 (iPhone)") }), env);
    assert(r.status === 302 && r.headers.get("location") === "https://partner.example/pt", `redirect → ${r.status} ${r.headers.get("location")}`);
    const keys = [...kv.keys()].filter(k => k.startsWith("click:hist:"));
    assert(keys.length === before + 1 && keys.some(k => k.endsWith(":ano")), "click was not counted under its source");
    const bot = await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=ano`, { headers: { "user-agent": "Googlebot/2.1" } }), env);
    assert(bot.status === 302, `bot redirect → ${bot.status}`);
    assert(kv.get(keys[0]) === "1", "a bot click was counted");
    const odd = await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=<script>`, { headers: browser("Mozilla/5.0") }), env);
    assert(odd.status === 302 && [...kv.keys()].some(k => k.startsWith("click:hist:") && k.endsWith(":outro")), "unknown source is not folded into outro");
    const pre = await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=ano`, {
      headers: { "user-agent": "Mozilla/5.0 (Macintosh) Safari/605", "sec-purpose": "prefetch;anonymous-client-ip" },
    }), env);
    assert(pre.status === 302, `prefetch redirect → ${pre.status}`);
    assert(kv.get(keys[0]) === "1", "a prefetch was counted as a click");
    assert([...kv.keys()].some(k => k.startsWith("click:drop:") && k.endsWith(":prefetch")), "prefetch was dropped without leaving a trace");
    const blank = await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=ano`), env);
    assert(blank.status === 302 && [...kv.keys()].some(k => k.startsWith("click:drop:") && k.endsWith(":sem-ua")), "a request with no user-agent was counted as a click");
    const samples = [...kv.keys()].filter(k => k.startsWith("histhit:"));
    assert(samples.length === 5, `every hit must leave one sample, got ${samples.length}`);
    const asBot = JSON.parse(kv.get(samples.find(k => JSON.parse(kv.get(k)).drop === "bot")));
    assert(asBot.ua.includes("Googlebot") && asBot.from === "ano", "the dropped sample does not carry what was dropped");
    const disguised = await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=ano`, {
      headers: { "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/125.0 Safari/537.36", "accept-language": "en" },
    }), env);
    assert(disguised.status === 302 && [...kv.keys()].some(k => k.startsWith("click:drop:") && k.endsWith(":nav")),
      "a browser user-agent with no navigation headers was counted as a click");
    const hosted = withCf(new Request(`https://${HOST}/pt/ir/historico?from=ano`, { headers: browser("Mozilla/5.0 (Macintosh) Safari/605") }),
      { asOrganization: "Alibaba Cloud LLC" });
    assert((await worker.fetch(hosted, env)).status === 302 && [...kv.keys()].some(k => k.startsWith("click:drop:") && k.endsWith(":dc")),
      "a click from a hosting network was counted as a person");
    const verified = withCf(new Request(`https://${HOST}/pt/ir/historico?from=ano`, { headers: browser("Mozilla/5.0 (Macintosh) Safari/605") }),
      { verifiedBotCategory: "Search Engine Crawler" });
    await worker.fetch(verified, env);
    assert(kv.get(keys[0]) === "1", "a bot verified by Cloudflare was counted as a click");
    const refOf = async (from, referer) => {
      await worker.fetch(new Request(`https://${HOST}/pt/ir/historico?from=${from}`, { headers: { ...browser("Mozilla/5.0 (Android)"), referer } }), env);
      const hit = [...kv.keys()].filter(k => k.startsWith("histhit:")).map(k => JSON.parse(kv.get(k))).find(h => h.from === from);
      return hit && hit.ref;
    };
    assert(await refOf("car", `https://${HOST}/pt/car?olx_id=IDabc123`) === "/pt/car", "a history sample keeps the listing the visitor was on");
    assert(await refOf("importar", "https://www.google.com/search?q=bmw+320d+porto") === "https://www.google.com",
      "a history sample keeps another site's full address");
    const page = await (await get(`/pt/preco/${deep}/${yearPageYears(models[deep])[0]}`)).text();
    assert(page.includes('href="/pt/ir/historico?from=ano"'), "year page history link does not go through the counter");
    assert(!page.includes("partner.example"), "partner url leaks into the page instead of the redirect");
    const admin = await get("/analytics/clicks.json");
    assert(admin.status === 401, `clicks.json without auth → ${admin.status}`);
    const robots = await (await get("/robots.txt")).text();
    assert(robots.includes("Disallow: /pt/ir/"), "robots does not block the redirect path");
  } finally { delete env.HISTORY_REPORT_URL; }
});

await check("the server funnel tells people from crawlers and says why", async () => {
  const points = [];
  env.FUNNEL = { writeDataPoint(p) { points.push(p); } };
  try {
    const year = yearPageYears(models[deep])[0];
    const iphone = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 Version/18.6 Mobile/15E148 Safari/604.1";
    const hit = async (path, headers) => {
      const before = points.length;
      const r = await worker.fetch(new Request(`https://${HOST}${path}`, { headers }), env);
      assert(r.status === 200, `${path} → ${r.status}`);
      assert(points.length === before + 1, `${path} wrote ${points.length - before} points instead of one`);
      return points[points.length - 1].blobs;
    };
    let b = await hit(`/pt/avaliar?modelo=${deep}&ano=${year}`, browser(iphone));
    assert(b[0] === "valuation" && b[3] === "/avaliar" && b[5] === "", `a person's valuation was filed as ${b[0]}/${b[5]}`);
    assert(b[4] === `model:${deep}/${year}`, `the valuation lost what was valued: ${b[4]}`);
    b = await hit(`/pt/avaliar?modelo=${deep}&ano=${year}`, { "user-agent": iphone });
    assert(b[0] === "valuation_bot" && b[5] === "lang", `a crawler with a phone user-agent was filed as ${b[0]}/${b[5]}`);
    b = await hit("/pt?utm_source=chatgpt.com", browser(iphone));
    assert(b[0] === "visit" && b[1] === "chatgpt.com" && b[5] === "", `a click from ChatGPT was filed as ${b[0]}/${b[5]}`);
    b = await hit("/pt?utm_source=chatgpt.com", browser("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; ChatGPT-User/1.0; +https://openai.com/bot"));
    assert(b[0] === "visit_bot" && b[5] === "bot", `ChatGPT fetching the page itself was filed as ${b[0]}/${b[5]}`);
  } finally { delete env.FUNNEL; }
});

await check("the year-car shard hash agrees with the Python build", async () => {
  const expected = { "volkswagen-golf": 21, "audi-a3": 31, "dacia-sandero": 2, "citroen-c1": 22,
                     "peugeot-508-sw": 5, "mercedes-benz-c-220": 20, "a": 12 };
  for (const [slug, shard] of Object.entries(expected)) {
    assert(yearCarsShard(slug) === shard, `${slug} → shard ${yearCarsShard(slug)}, the build writes it to ${shard}`);
  }
});

await check("the car shard hash agrees with the Python build", async () => {
  const expected = { "JFn0I": 26,
                     "8Q17BB": 30,
                     "as24_de:bb920d7a-1111-4222-8333-444455556666": 13,
                     "autoscout24:bb920d7a-1111-4222-8333-444455556666": 13,
                     "ka_de:3470578973": 20 };
  for (const [id, shard] of Object.entries(expected)) {
    assert(carShard(id) === shard, `${id} → shard ${carShard(id)}, the build writes it to ${shard}`);
  }
});

await check("an old address with impressions never lands on a 404 while its model exists", async () => {
  const slug = slugs.find(s => yearPageYears(models[s]).length);
  const unpublished = (models[slug].yr || []).map(c => Number(String(c.y).slice(0, 4)))
    .find(y => Number.isFinite(y) && !publishedYearPages(models, slug, models[slug], mdoc.built_at).includes(y)) || 2001;
  const hop1 = await get(`/preco/${slug}/${unpublished}`);
  assert(hop1.status === 301, `old year address → ${hop1.status}`);
  const hop2 = await get(new URL(hop1.headers.get("location")).pathname);
  assert(hop2.status === 301 && new URL(hop2.headers.get("location")).pathname === `/pt/preco/${slug}`,
    `an unpublished year of a live model → ${hop2.status} ${hop2.headers.get("location")}`);
  assert((await get(`/pt/preco/${slug}`)).status === 200, "the model page the redirects land on is not live");
  assert((await get(`/pt/preco/${slug}/1850`)).status === 404, "an impossible year is redirected instead of 404");
  assert((await get("/pt/preco/modelo-que-nao-existe/2015")).status === 404, "an unknown model's year is redirected");
  const [a, b] = slugs.slice(0, 2).sort();
  const pairs = new Set(comparePairs(models).map(([x, y]) => (x < y ? `${x}-vs-${y}` : `${y}-vs-${x}`)));
  const unpublishedPair = slugs.flatMap(x => slugs.map(y => [x, y])).find(([x, y]) => x < y && !pairs.has(`${x}-vs-${y}`));
  if (unpublishedPair) {
    const r = await get(`/pt/comparar/${unpublishedPair[0]}-vs-${unpublishedPair[1]}`);
    assert(r.status === 301 && new URL(r.headers.get("location")).pathname === "/pt/comparar",
      `an unpublished comparison of two live models → ${r.status}`);
  }
  assert(a && b, "fixture has fewer than two models");
});

await check("a year page lists the cars of that year with a verdict and a working link", async () => {
  const slug = "audi-a3", year = publishedYearPages(models, slug, models[slug], mdoc.built_at)[0];
  const cars = {
    JAaHl: { t: "Audi A3 1.6 TDI", y: year, km: 210000, fu: "Diesel", ct: "Porto", dom: 41,
             p: 6000, fl: 7000, fm: 8000, fh: 9000, ms: slug },
    "8Q0Y1p": { t: "Audi A3 2.0 TDI Sport", y: year, km: 150000, fu: "Diesel", ct: "Braga", dom: 9,
                p: 12000, fl: 8000, fm: 9000, fh: 10000, ms: slug, sv: 1 },
    JzYMq: { t: "Audi A3 Attraction", y: year, km: 180000, fu: "Diesel", ct: "Lisboa", dom: 22,
             p: 8500, fl: 8000, fm: 8600, fh: 9200, ms: slug },
    JvXvf: { t: "Audi A3 de outro ano", y: year + 1, km: 90000, fu: "Diesel", ct: "Faro", dom: 3,
             p: 5000, fl: 9000, fm: 9500, fh: 10000, ms: slug },
    JApYF: { t: "Golf de outro modelo", y: year, km: 90000, fu: "Diesel", ct: "Faro", dom: 3,
             p: 5000, fl: 9000, fm: 9500, fh: 10000, ms: "volkswagen-golf" },
    JxyRw: { t: "Audi A3 avaria de motor", y: year, km: 300000, fu: "Diesel", ct: "Beja", dom: 26,
             p: 900, fl: 7000, fm: 8000, fh: 9000, ms: slug, hb: "avaria de motor" },
    JLjLg: { t: "Audi A3 com credito", y: year, km: 120000, fu: "Diesel", ct: "Lisboa", dom: 5,
             p: 3000, fl: 7000, fm: 8000, fh: 9000, ms: slug, pc: "loan", pq: "+ crédito associado" },
    JFn0I: { t: "Audi A3 outros km", y: year, km: 36513, fu: "Diesel", ct: "Lisboa", dom: 5,
             p: 3000, fl: 7000, fm: 8100, fh: 9000, ms: slug, xc: "mileage", xq: "365 130 km" },
  };
  valuationsDoc = { v: 2, cars };
  try {
    fetched.length = 0;
    const page = await (await get(`/pt/preco/${slug}/${year}`)).text();
    assert(!fetched.some(u => u.includes("valuations.json")),
      "a year page still downloads the whole valuations blob and runs out of CPU");
    assert(fetched.some(u => u.endsWith(`/yearcars_${String(yearCarsShard(slug)).padStart(2, "0")}.json`)),
      "a year page does not read its own model's shard");
    assert(page.includes("À VENDA AGORA"), "the live-cars block is missing");
    assert(page.includes("https://www.olx.pt/d/anuncio/audi-a3-1-6-tdi-IDJAaHl.html"),
      "the OLX link is not rebuilt from the id");
    assert(page.includes("https://www.standvirtual.com/carros/anuncio/audi-a3-2-0-tdi-sport-ID8Q0Y1p.html"),
      "a StandVirtual car was linked to OLX");
    assert(page.includes("abaixo do justo") && page.includes("acima do justo") && page.includes("dentro do justo"),
      "the three verdicts do not all render");
    assert(!page.includes("Audi A3 de outro ano"), "a car from a neighbouring year leaked into the list");
    assert(!page.includes("Golf de outro modelo"), "a car from another model leaked into the list");
    assert(page.indexOf("Audi A3 1.6 TDI") < page.indexOf("Audi A3 Attraction"),
      "the list is not ordered by the gap to fair value");
    assert(/rel="noopener nofollow"/.test(page), "outbound listing links are not nofollowed");
    assert(page.includes("6 Audi A3 DE"), "the heading does not count the cars we actually have");
    assert(page.indexOf("Audi A3 avaria de motor") > page.indexOf("Audi A3 Attraction"),
      "a car that declares a breakdown is not pushed to the end");
    assert(page.includes("avaria declarada") && page.includes("justo não se aplica"),
      "a declared breakdown is still priced against the fair band");
    assert(page.includes("Um está a pedir abaixo do valor justo"),
      "a declared breakdown was counted as a bargain");
    assert(page.includes("o anúncio diz «avaria de motor»"), "the seller's own words are not quoted");
    assert(page.indexOf("Audi A3 com credito") > page.indexOf("Audi A3 Attraction")
      && page.indexOf("Audi A3 com credito") < page.indexOf("Audi A3 avaria de motor"),
      "a car with an incomplete price is still ranked as the best find");
    assert(page.includes("sem o crédito") && page.includes("«+ crédito associado»"),
      "the year page does not say what the price leaves out");
    assert(page.indexOf("Audi A3 outros km") > page.indexOf("Audi A3 Attraction"),
      "a car whose text contradicts its mileage is still ranked as the best find");
    assert(page.includes("outros km no texto") && page.includes("no texto, o anúncio diz «365 130 km»"),
      "the year page does not show the contradiction");
  } finally { valuationsDoc = {}; }
});

await check("an old valuations blob leaves the year page exactly as it was", async () => {
  const slug = "audi-a3", year = publishedYearPages(models, slug, models[slug], mdoc.built_at)[0];
  const cars = { JAaHl: { t: "Audi A3 1.6 TDI", y: year, p: 6000, fl: 7000, fm: 8000, fh: 9000, ms: slug } };
  valuationsDoc = { v: 1, cars };
  try {
    const page = await (await get(`/pt/preco/${slug}/${year}`)).text();
    assert(!page.includes("À VENDA AGORA"), "a blob without source flags still produced outbound links");
    assert(!page.includes("olx.pt/d/anuncio"), "a listing url was rebuilt from a blob that cannot name the source");
  } finally { valuationsDoc = {}; }
});

await check("the landing leads with the valuation and survives an empty deal feed", async () => {
  const r = await get("/pt");
  assert(r.status === 200, `/pt → ${r.status} with no deals in the feed`);
  const home = await r.text();
  assert(!home.includes("Serviço indisponível"), "an empty deal feed still takes the landing down");
  assert(home.includes('action="/pt/avaliar" method="get"') && home.includes('name="q"'),
    "the landing does not lead with the paste-a-link field");
  assert(home.includes("anúncios acompanhados") && home.includes("modelos com preço próprio"),
    "the hero still counts the feed instead of the corpus");
  assert(!home.includes("0 carros abaixo do preço"), "the landing advertises an empty feed");
  const hero = home.slice(home.indexOf('<section class="hero"'), home.indexOf("COMO FUNCIONA"));
  assert(hero.includes('name="q"'), "the paste field is not in the hero at all");
  const idx = hero.indexOf('name="q"'), feed = hero.indexOf('href="/pt/mercado"');
  assert(feed === -1 || idx < feed, "inside the hero the feed still comes before the valuation field");
});

await check("the report order form stores a lead and the honeypot stores nothing", async () => {
  const page = await (await worker.fetch(new Request(`https://${HOST}/pt/relatorio-valor-venal`, { headers: browser("Mozilla/5.0 Chrome/130") }), env)).text();
  assert(page.includes('name="modelo"') && page.includes("index,follow"), "the offer page lost its form or its index flag");
  const today = new Date().toLocaleDateString("sv-SE", { timeZone: "Europe/Lisbon" });
  const post = (fields) => worker.fetch(new Request(`https://${HOST}/pt/relatorio-valor-venal`, {
    method: "POST",
    headers: { ...browser("Mozilla/5.0 Chrome/130"), "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams(fields).toString(),
  }), env);
  const leads = () => [...kv.keys()].filter(k => k.startsWith("lead:relatorio:"));
  const before = leads().length;
  const bad = await post({ modelo: "Golf", ano: "2015", data: "2020-01-01", email: "x@y.pt", consentimento: "1" });
  assert(bad.status === 400 && leads().length === before, "a date before the archive starts was accepted");
  const trap = await post({ modelo: "Golf", ano: "2015", data: today, email: "x@y.pt", consentimento: "1", website: "spam" });
  assert(trap.status === 303 && leads().length === before, "the honeypot stored a lead");
  const ok = await post({ modelo: "VW Golf", ano: "2015", km: "150 000", data: today, distrito: "Porto",
    finalidade: "perda-total", email: "X@Y.pt", consentimento: "1" });
  assert(ok.status === 303 && ok.headers.get("location") === "/pt/relatorio-valor-venal?ok=1", `valid order → ${ok.status}`);
  const stored = leads().map(k => JSON.parse(kv.get(k))).find(l => l.modelo === "VW Golf");
  assert(stored && stored.km === 150000 && stored.email === "x@y.pt" && stored.distrito === "Porto", "the stored lead lost its fields");
});

await check("a Standvirtual link to a car we priced under its OLX twin still gets a verdict", async () => {
  valuationsDoc = { v: 3, cars: {
    JC0om: { t: "Renault Clio 1.5 dCi", y: 2016, km: 92000, fu: "Diesel", ct: "Porto", dom: 43,
             p: 8800, fl: 6971, fm: 9250, fh: 10347, ms: "renault-clio", ph: [[43, 8990], [5, 8800]] },
  }, alias: { "8Q17BB": ["JC0om", 8700, 1] } };
  try {
    const url = "https://www.standvirtual.com/carros/anuncio/renault-clio-1-5-dci-ID8Q17BB.html";
    const page = await (await get(`/pt/avaliar?q=${encodeURIComponent(url)}`)).text();
    assert(!page.includes("Ainda não temos este anúncio"), "the twin alias was not used");
    assert(page.includes("Renault Clio 1.5 dCi") && page.includes("9250"), "the twin's fair band is missing");
    assert(page.includes("8700"), "the Standvirtual asking price was replaced by the OLX one");
    assert(!page.includes("De €8990"), "the OLX twin's price track leaked onto the Standvirtual advert");
    fetched.length = 0;
    const miss = await (await get(`/pt/avaliar?q=${encodeURIComponent("https://www.standvirtual.com/carros/anuncio/x-ID8QNONE.html")}`)).text();
    const read = fetched.filter(u => /\/cars_|valuations/.test(u)).map(u => u.split("/").pop());
    assert(read.join() === `cars_${String(carShard("8QNONE")).padStart(2, "0")}.json`,
      `one advert reads ${read.join(", ")} instead of its own part`);
    assert(miss.includes("Ainda não temos este anúncio"), "an unknown advert no longer says so");
  } finally { valuationsDoc = {}; }
});

await check("valuation shows up to three live comparables for the same model and year", async () => {
  const slug = "renault-clio", year = 2018;
  const car = { ms: slug, y: year, fu: "Diesel", km: 100000, p: 9000, fm: 9500, fl: 8000, fh: 11000 };
  valuationsDoc = { v: 3, cars: {
    Subject: { ...car, t: "The evaluated car" },
    NearKm: { ...car, t: "Clio close in mileage", km: 99000, dom: 12, sv: 1 },
    FarKm: { ...car, t: "Clio higher mileage", km: 140000, dom: 9 },
    OldKm: { ...car, t: "Clio highest mileage", km: 270000, dom: 13 },
    Petrol: { ...car, t: "Clio petrol", fu: "Gasolina", dom: 1 },
    WrongYear: { ...car, t: "Clio wrong year", y: year + 1 },
    WrongModel: { ...car, t: "Not a Clio", ms: "audi-a3" },
    Broken: { ...car, t: "Broken Clio", hb: "avaria" },
    OtherKm: { ...car, t: "Clio other mileage", km: 100000, dom: 0, xc: "mileage", xq: "365 130 km" },
    PlusVat: { ...car, t: "Clio plus VAT", km: 100000, dom: 0, pc: "vat", pq: "acresce iva" },
    Reserved: { ...car, t: "[RESERVADO] Clio", dom: 0 },
  }, alias: { TwinId: ["Subject", 8800, 1] } };
  env.GA4_MEASUREMENT_ID = "G-TESTONLY";
  const comparableRows = page => Array.from(
    (page.match(/<section class="valuation-comparables"[\s\S]*?<\/section>/)?.[0] || "")
      .matchAll(/-ID([A-Za-z0-9]+)\.html/g), match => match[1]);
  try {
    for (const id of ["Subject", "TwinId"]) {
      const page = await (await get(`/pt/avaliar?q=${id}`)).text();
      assert(comparableRows(page).join() === "NearKm,FarKm,OldKm",
        "listing comparables should exclude the subject (including its twin) and prefer similar fuel and mileage");
      assert(page.includes('https://www.standvirtual.com/carros/anuncio/clio-close-in-mileage-IDNearKm.html'),
        "the marketplace address does not match the comparable");
      assert(page.includes('valuation_comparable_open') && page.includes('"valuation_path":"listing"'),
        "listing comparables lack their analytics");
    }
    fetched.length = 0;
    const spec = await (await get(`/pt/avaliar?modelo=${slug}&ano=${year}`)).text();
    assert(!fetched.some(u => u.includes("valuations.json")), "the model estimate fetched the whole listings feed");
    assert(comparableRows(spec).join() === "Petrol,FarKm,NearKm", "model estimates should show recent listings");
    assert(spec.includes('valuation_comparables_view') && spec.includes('"valuation_path":"model"'),
      "model comparables lack their analytics");
    const sparse = await (await get(`/pt/avaliar?modelo=${slug}&ano=${year + 1}`)).text();
    assert(comparableRows(sparse).join() === "WrongYear", "the block should show only real matches");
    valuationsDoc = { v: 3, cars: {} };
    const empty = await (await get(`/pt/avaliar?modelo=${slug}&ano=${year}`)).text();
    assert(empty.includes('Preço mediano (pedido)') && !empty.includes('valuation_comparables_view'),
      "the valuation should survive an empty listings feed without counting a block");
  } finally { valuationsDoc = {}; delete env.GA4_MEASUREMENT_ID; }
});

await check("a car is read from the whole file only until its part is published", async () => {
  valuationsDoc = { v: 3, cars: { Whole1: { t: "Carro inteiro", y: 2015, p: 9000, fm: 9500, fl: 8000, fh: 11000 } } };
  const ask = async () => {
    fetched.length = 0;
    const page = await (await get("/pt/avaliar?q=Whole1")).text();
    return { found: page.includes("Carro inteiro"), whole: fetched.some(u => u.endsWith("/valuations.json")) };
  };
  try {
    for (const [status, found, whole] of [[0, true, false], [404, true, true], [503, false, false]]) {
      partsMissing = status;
      const got = await ask();
      assert(got.found === found && got.whole === whole, `part answers ${status || 200}: ${JSON.stringify(got)}`);
    }
  } finally { partsMissing = 0; valuationsDoc = {}; }
});

await check("the dated-market tool answers what was for sale on a day", async () => {
  const slug = "audi-a3";
  assert(models[slug], `fixture lost ${slug}`);
  const base = await get(`/pt${VALOR_PATH}`);
  assert(base.status === 200, `base page → ${base.status}`);
  const page = await base.text();
  assert(page.includes('content="index,follow"') && !page.includes('name="googlebot"'),
    "the tool page must be indexable and inside the Google core");
  assert(page.includes(`<link rel="canonical" href="https://${HOST}/pt${VALOR_PATH}"`), "canonical missing");
  assert(page.includes(`<option value="${slug}"`), "the model list does not come from models.json");
  const map = await (await get("/pt/sitemap.xml")).text();
  assert(map.includes(`/pt${VALOR_PATH}</loc>`), "the tool is not in the sitemap");
  const llms = await (await get("/llms.txt")).text();
  assert(llms.includes(`/pt${VALOR_PATH}?modelo=`), "llms.txt does not explain the query URL");

  archiveDoc = {
    v: 1, d0: "2026-03-27", built_at: "2026-12-18T06:00:00Z",
    fl: ["", "Gasolina", "Diesel"], dl: ["Lisboa", "Porto"],
    m: { [slug]: {
      "2015": [
        [-30, 266, 200, 1, 90, 1, 7000],
        [0, 100, 150, 2, 110, 0, 10000, 70, 9000],
        [10, 79, 160, 2, 110, 1, 8000],
        [50, 90, 150, 2, 110, 0, 9500],
        [60, 80, null, 0, null, null, 11000],
        [80, 85, 120, 2, 140, 1, 13000, 81, 12500],
        [81, 120, 140, 2, 110, 0, 12000],
      ],
      "2014": [[0, 200, 180, 2, 110, 0, 6000]],
    } },
  };
  try {
    const q = `/pt${VALOR_PATH}?modelo=${slug}&ano=2015&data=2026-06-15`;
    const r = await get(q);
    assert(r.status === 200, `query → ${r.status}`);
    const res = await r.text();
    assert(res.includes('content="noindex,follow"'), "a query page must stay out of the index");
    assert(res.includes("<b>4 anúncios</b>"), "the day count is wrong (gone, future or duplicate cars counted)");
    assert(res.includes(`<b>${fmtEur(10000)}</b>`), "the median is wrong");
    assert(res.includes(`<b>${fmtEur(8500)}</b>`) && res.includes(`<b>${fmtEur(11500)}</b>`), "the quartiles are wrong");
    assert(res.includes(`<b>${fmtEur(9000)}</b>`), "a car should show the price it had on that day");
    for (const p of [12000, 12500, 8000, 9500]) assert(!res.includes(fmtEur(p)), `${p} should not be on the page`);
    assert(res.includes("ainda à venda"), "a car still online should say so");
    assert(res.includes(`${encodeURIComponent("2014")}`) && res.includes(`mediana ${fmtEur(6000)}`), "neighbouring years missing");
    assert(/href="\/pt\/relatorio-valor-venal\?[^"]*from=valor-venal[^"]*#pedido"/.test(res), "no prefilled report link");

    const near = await (await get(`${q}&km=150000`)).text();
    assert(near.includes("Havia só 2 anúncios"), "the mileage band is wrong");

    const diesel = await (await get(`${q}&combustivel=diesel&cv=105`)).text();
    assert(diesel.includes("<b>1 anúncio</b>") && diesel.includes(`<b>${fmtEur(9000)}</b>`),
      "the fuel and power filters should keep only the 110 cv diesel on that day");
    assert(diesel.includes("havia 4 anúncios deste modelo e ano"), "a filtered page should say how many it hid");
    assert(/href="\/pt\/relatorio-valor-venal\?[^"]*versao=Diesel%2C\+105\+cv/.test(diesel), "the filters should reach the report form");

    const none = await (await get(`/pt${VALOR_PATH}?modelo=${slug}&ano=2010&data=2026-06-15`)).text();
    assert(none.includes("Não encontrámos anúncios"), "an empty day should say so");

    const bad = await get(`/pt${VALOR_PATH}?modelo=${slug}&ano=2015&data=2025-01-01`);
    const badBody = await bad.text();
    assert(bad.status === 200 && badBody.includes('role="alert"') && badBody.includes("noindex,follow"),
      "a date before the archive should be refused on the page");

    archiveDoc = null;
    const down = await (await get(q)).text();
    assert(down.includes("O arquivo de anúncios não respondeu"), "a missing archive should not look like an empty day");
  } finally { archiveDoc = null; }

  const report = await (await get(`/pt${REPORT_PATH}?modelo=Audi%20A3&ano=2015&data=2026-06-15&km=150000&from=valor-venal`)).text();
  for (const v of ['value="Audi A3"', 'value="2015"', 'value="2026-06-15"', 'value="150000"']) {
    assert(report.includes(v), `the report form lost ${v}`);
  }
  assert(report.includes('name="pilot_source" value="tool"'), "report orders from the tool are not attributed");
});

await check("the year-in-numbers page shows the market of the year", async () => {
  const slug = "audi-a3";
  const path = "/pt/carros-usados-2026";
  marketYearDoc = {
    v: 1, year: 2026, d0: "2026-03-27", d1: "2026-12-18", built_at: "2026-12-18T23:48:00Z",
    ads: 162019, new_ads: 157368, stock: [["2026-05", 18283]],
    typical: { age: 16, km: 193000, price: 6000, under5k: 44.2 },
    bands: [["0-2500", 21.4], ["30000+", 5.0]],
    change: {
      from: "2026-05", to: "2026-12", pct: -9.2, lo: -11.9, hi: -6.7, cells: 488, ads: 3924,
      by_month: [["2026-05", 0.0], ["2026-12", -9.2]], by_band: [["0-5000", -5.0, 227], ["20000+", -9.0, 17]],
    },
    age_step: { pct: -8.2, pairs: 2730 },
    cuts: { ads: 134590, share: 35.7, median_pct: 9.2, median_eur: 700, by_days: [["1-14", 12.8, 39095], ["121+", 72.3, 4335]] },
    fuel: { all: [["Diesel", 60.1], ["Elétrico", 3.1]], young: [["Elétrico", 27.5], ["Híbrido plug-in", 14.1], ["Híbrido", 9.6], ["Gasolina", 29.6]], young_from: 2023 },
    regions: [["Ilha da Madeira", 15.0, 428], ["Beja", -3.9, 1016]],
    top: [[slug, 4261, 2350], ["no-such-model", 10, 1000]],
  };
  try {
    const r = await get(path);
    assert(r.status === 200, `page → ${r.status}`);
    const page = await r.text();
    assert(page.includes('content="index,follow"') && !page.includes('name="googlebot"'), "the page must be indexable and in the Google core");
    assert(page.includes(`<link rel="canonical" href="https://${HOST}${path}"`), "canonical missing");
    assert(page.includes("pedir 9,2% menos do que em maio de 2026"), "the like-for-like change is not stated");
    assert(page.includes("vai de -11,9% a -6,7%"), "the confidence interval is missing");
    assert(page.includes("pede em média 8,2% menos") && page.includes("cerca de 4,9%"), "the ageing share of the drop is wrong");
    assert(page.includes(`até ${fmtEur(5000)}`) && !page.includes(`mais de ${fmtEur(20000)}`), "a price band with too few models should be hidden");
    assert(page.includes("35,7%") && page.includes(fmtEur(700)) && page.includes("mais de 120 dias"), "the price cuts block is wrong");
    assert(page.includes("51,2%"), "electric and hybrid share of young cars is wrong");
    assert(page.includes("Ilha da Madeira") && page.includes("+15,0%"), "the regions table is wrong");
    assert(page.includes(`href="/pt/preco/${slug}"`) && page.includes("No Such Model") && !page.includes('href="/pt/preco/no-such-model"'),
      "top models should link only to existing model pages");
    const map = await (await get("/pt/sitemap.xml")).text();
    assert(map.includes(`${path}</loc>`), "the page is not in the sitemap");
    const llms = await (await get("/llms.txt")).text();
    assert(llms.includes(path), "llms.txt does not list the page");
    const home = await (await get("/pt")).text();
    assert(home.includes(`href="${path}"`), "the page has no internal link");

    marketYearDoc = { ...marketYearDoc, year: 2025 };
    const wrong = await (await get(path)).text();
    assert(wrong.includes("Os números estão a ser atualizados") && wrong.includes("noindex"), "a blob for another year must not be shown");
    marketYearDoc = null;
    const down = await get(path);
    const downBody = await down.text();
    assert(down.status === 200 && downBody.includes("Os números estão a ser atualizados") && downBody.includes("noindex"),
      "a missing blob should show a holding page outside the index");
  } finally { marketYearDoc = null; }
});

console.log(failures ? `\n${failures} check(s) FAILED` : "\nall route checks passed");
process.exit(failures ? 1 : 0);
