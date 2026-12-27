import { readFileSync } from "node:fs";
import worker from "../../flipper-club/src/index.js";
import { gzipSync } from "node:zlib";
import { carShard } from "../../flipper-club/src/seo-pages.js";
import { LOCALES, PLATFORMS, parseListing, setMarketSources, fmtEurL } from "../../flipper-club/src/i18n.js";

const HOST = "carsbuyer.org";
const UUID = "bb920d7a-1111-4222-8333-444455556666";
const WEEKLY = "cc920d7a-1111-4222-8333-444455556666";
const RARE = "dd920d7a-1111-4222-8333-444455556666";
const ddoc = JSON.parse(readFileSync(process.argv[2] || "tests/worker/fixtures/models_de.json", "utf8"));
delete ddoc.src;

let failures = 0;
function assert(cond, msg) { if (!cond) throw new Error(msg); }
async function check(name, fn) {
  try { await fn(); console.log(`  ok   ${name}`); }
  catch (err) { failures++; console.error(`  FAIL ${name}\n       ${err && err.message}`); }
}

const SOURCES = { de: ["as24_de", "ka_de"], fr: ["as24_fr", "pv_fr"], it: ["as24_it"] };
const NAMES = {
  de: { both: "AutoScout24 und Kleinanzeigen", any: "AutoScout24 oder Kleinanzeigen", other: "Kleinanzeigen" },
  fr: { both: "AutoScout24 et ParuVendu", any: "AutoScout24 ou ParuVendu", other: "ParuVendu" },
};
const ADVERT = {
  de: "https://www.kleinanzeigen.de/s-anzeige/vw-golf-vii/3470578973-216-3466",
  fr: "https://www.paruvendu.fr/a/voiture-occasion/renault/scenic-iv/1299029981A1KVVORESC4",
};
const KEY = { de: "ka_de:3470578973", fr: "pv_fr:1299029981" };
const COPY = { de: "ka_de:3470578974", fr: "pv_fr:1299029982" };
const PAGES = {
  de: ["/de", "/de/preise", "/de/markt", "/de/bewerten", "/de/methodik", "/de/ueber-uns", "/de/datenschutz"],
  fr: ["/fr", "/fr/prix", "/fr/marche", "/fr/estimer", "/fr/methodologie", "/fr/a-propos"],
};
const FEED = { de: "/de/markt", fr: "/fr/marche" };
const CAR = { de: "/de/auto", fr: "/fr/voiture" };
const TOOL = { de: "/de/bewerten", fr: "/fr/estimer", it: "/it/valutare" };

const RECORD = {
  t: "Volkswagen Golf 1.6 TDI", y: 2016, km: 128000, fu: "Diesel", p: 11900,
  fl: 12800, fm: 14200, fh: 15600, ct: "Gifhorn", dom: 9, ms: "volkswagen-golf",
};
const deal = code => ({
  olx_id: KEY[code], url: ADVERT[code], image_url: "https://img.example/1.jpg",
  brand: "Volkswagen", model: "Golf", year: 2016, mileage_km: 128000, fuel_type: "Diesel",
  seller_type: "Particular", district: "Bayern", price_eur: 11900, fair_median: 14200,
  fair_low: 12800, fair_high: 15600, discount_pct: 0.16, decision_score: 0.8, verdict: "BUY",
  days_on_market: 3,
});

let withSources = true;
let split = true;
const read = [];
globalThis.fetch = async input => {
  const u = typeof input === "string" ? input : input.url;
  for (const code of ["de", "fr", "it"]) {
    if (u.includes(`models_${code}.json`)) {
      return Response.json(withSources ? { ...ddoc, src: SOURCES[code] } : ddoc);
    }
    if (u.includes(`hot_deals_${code}_all.json`)) {
      return Response.json({ deals: ADVERT[code] ? [deal(code)] : [], built_at: ddoc.built_at });
    }
    if (u.includes(`valuations_${code}.json`)) {
      read.push(u);
      if (split || !u.endsWith(".gz")) return new Response("Not Found", { status: 404 });
      return new Response(gzipSync(JSON.stringify({ v: 3, cars: { [`as24_${code}:${UUID}`]: RECORD } })));
    }
    const part = new RegExp(`/cars_${code}_(\\d{2})\\.json$`).exec(u);
    if (part) {
      read.push(u);
      if (!split) return new Response("Not Found", { status: 404 });
      const own = `as24_${code}:${UUID}`;
      const cars = { [own]: RECORD, [`as24_${code}:${RARE}`]: { ...RECORD, ms: "volkswagen-no-such-model" } };
      if (code === "de") cars[`autoscout24:${WEEKLY}`] = { ...RECORD, t: undefined, p: 13100 };
      if (KEY[code]) cars[KEY[code]] = { ...RECORD, p: 12500 };
      const here = id => carShard(id) === Number(part[1]);
      const doc = { v: 3, cars: Object.fromEntries(Object.entries(cars).filter(([id]) => here(id))), alias: {} };
      if (COPY[code] && here(COPY[code])) {
        doc.alias[COPY[code]] = [own, 12100, 0];
        doc.cars[own] = RECORD;
      }
      return Response.json(doc);
    }
  }
  return Response.json({ deals: [], cars: {}, models: {} });
};

const env = {
  CANONICAL_HOST: HOST, INTL_LOCALES: "de,fr,it",
  KV: { async get() { return null; }, async put() {}, async list() { return { keys: [] }; }, async delete() {} },
  ASSETS: { async fetch() { return new Response("asset", { status: 200 }); } },
};
const page = async path => {
  const r = await worker.fetch(new Request(`https://${HOST}${path}`), env);
  assert(r.status === 200, `${path} answered ${r.status}`);
  return r.text();
};
const ask = (code, q) => page(`${TOOL[code]}?q=${encodeURIComponent(q)}`);

await check("a market read from two platforms names both on every page", async () => {
  for (const code of ["de", "fr"]) {
    for (const path of PAGES[code]) {
      setMarketSources(code, null);
      const html = await page(path);
      assert(html.includes(NAMES[code].both), `${path} does not name both platforms`);
    }
    const tool = await page(TOOL[code]);
    assert(tool.includes(NAMES[code].any), `${TOOL[code]} does not take a link from either platform`);
  }
});

await check("a market whose blob names no platforms credits AutoScout24 alone", async () => {
  withSources = false;
  try {
    for (const code of ["de", "fr"]) {
      const html = await page(PAGES[code][0]);
      assert(!html.includes(NAMES[code].other), `${code} credits a platform it has no cars from`);
      assert(html.includes("AutoScout24"), `${code} names no source`);
    }
  } finally { withSources = true; }
  const italy = await page("/it");
  assert(!/Kleinanzeigen|ParuVendu/.test(italy), "Italy credits a foreign platform");
});

await check("a pasted link is recognised by the site it comes from", async () => {
  const cases = [
    ["de", ADVERT.de, KEY.de],
    ["de", `${ADVERT.de}?utm_source=x#foto`, KEY.de],
    ["de", "m.kleinanzeigen.de/s-anzeige/vw/3470578973-216-3466", KEY.de],
    ["de", "3470578973", KEY.de],
    ["fr", ADVERT.fr, KEY.fr],
    ["fr", "1299029981", KEY.fr],
    ["de", `https://www.autoscout24.de/angebote/vw-golf-${UUID}`, `as24_de:${UUID}`],
    ["it", `https://www.autoscout24.it/annunci/vw-golf-${UUID}`, `as24_it:${UUID}`],
    ["it", UUID, `as24_it:${UUID}`],
    ["de", "https://www.kleinanzeigen.de/s-autos/volkswagen/c216", null],
    ["fr", ADVERT.de, null],
    ["it", "3470578973", "as24_it:3470578973"],
    ["de", "https://kleinanzeigen.de.example.org/s-anzeige/x/3470578973-216-3466", null],
    ["de", "", null],
    ["de", "https://", null],
  ];
  for (const [code, q, key] of cases) {
    const got = parseListing(LOCALES[code], q);
    assert((got ? got.key : null) === key, `${code} "${q}" became ${got && got.key}, expected ${key}`);
  }
});

await check("one car reads its own part of the market and never the whole file", async () => {
  for (const code of ["de", "fr", "it"]) {
    read.length = 0;
    const html = await ask(code, UUID);
    assert(html.includes(fmtEurL(LOCALES[code], 14200)), `${code}: no answer`);
    const own = `cars_${code}_${String(carShard(`as24_${code}:${UUID}`)).padStart(2, "0")}.json`;
    assert(read.map(u => u.split("/").pop()).join() === own, `${code}: read ${read.join(", ")}`);
  }
});

await check("a car is still valued from the whole file until the parts are published", async () => {
  split = false;
  try {
    for (const code of ["de", "fr", "it"]) {
      assert((await ask(code, UUID)).includes(fmtEurL(LOCALES[code], 14200)), `${code}: no answer`);
    }
  } finally { split = true; }
});

await check("the page of a car in the feed does not read the valuations", async () => {
  for (const [code, path] of [["de", "/de/auto"], ["fr", "/fr/voiture"]]) {
    read.length = 0;
    const html = await page(`${path}?olx_id=${encodeURIComponent(KEY[code])}`);
    assert(html.includes(fmtEurL(LOCALES[code], 11900)), `${code}: the car page did not open`);
    assert(!read.length, `${code}: read ${read.join(", ")}`);
  }
});

await check("a German car of the weekly crawl is found by its link and named after its model", async () => {
  const html = await ask("de", `https://www.autoscout24.de/angebote/vw-golf-${WEEKLY}`);
  assert(html.includes(fmtEurL(LOCALES.de, 13100)), "the car is not found");
  assert(/<h2[^>]*>Volkswagen Golf<\/h2>/.test(html), "the answer does not say which car it is about");
  assert(!(await ask("fr", WEEKLY)).includes(fmtEurL(LOCALES.fr, 13100)), "France answers with a German car");
});

await check("the answer links to a model page only when that page exists", async () => {
  for (const [code, model] of [["de", "/de/preis/"], ["fr", "/fr/cote/"], ["it", "/it/prezzo/"]]) {
    const known = await ask(code, UUID);
    assert(known.includes(`href="${model}volkswagen-golf"`), `${code}: no way to the model page`);
    const rare = await ask(code, RARE);
    assert(rare.includes(fmtEurL(LOCALES[code], 14200)), `${code}: the rare car is not valued`);
    assert(!rare.includes("volkswagen-no-such-model"), `${code}: a button leads to a missing page`);
  }
});

await check("a link from a classified gets its own answer and leads back to it", async () => {
  for (const code of ["de", "fr"]) {
    const html = await ask(code, ADVERT[code]);
    assert(html.includes(fmtEurL(LOCALES[code], 12500)), `${code}: the asking price is not shown`);
    assert(html.includes(`href="${ADVERT[code]}"`), `${code}: no way back to the advert`);
    assert(html.includes(PLATFORMS[KEY[code].split(":")[0]].host), `${code}: the click is filed under another site`);
  }
});

await check("a copy of an AutoScout24 car is answered with its own price", async () => {
  for (const code of ["de", "fr"]) {
    const html = await ask(code, COPY[code].split(":")[1]);
    assert(html.includes(fmtEurL(LOCALES[code], 12100)), `${code}: a copy is not found by its link`);
    assert(html.includes(fmtEurL(LOCALES[code], 14200)), `${code}: the copy has no fair price`);
  }
});

await check("the button never opens a site we do not read", async () => {
  const html = await ask("de", `https://evil.example/x-${UUID}`);
  assert(html.includes(fmtEurL(LOCALES.de, 11900)), "an id in an unknown link is not looked up");
  assert(!/href="[^"]*evil\.example/.test(html), "the page links to the pasted host");
});

await check("a deal from a classified links and credits that classified", async () => {
  for (const code of ["de", "fr"]) {
    const site = PLATFORMS[KEY[code].split(":")[0]];
    const feed = await page(FEED[code]);
    assert(feed.includes(`href="${ADVERT[code]}"`), `${FEED[code]} does not open the advert`);
    assert(feed.includes(site.host), `${FEED[code]} files the click under another site`);
    const title = /<title>([^<]*)<\/title>/.exec(feed)[1].replace(/&#39;/g, "'");
    assert(title.length <= 72, `${FEED[code]} title is ${title.length} characters`);
    const car = await page(`${CAR[code]}?olx_id=${encodeURIComponent(KEY[code])}`);
    const credit = /<p class="mono fc-prov">([^<]*)</.exec(car)[1];
    assert(credit.includes(site.name) && !credit.includes("AutoScout24"),
      `${CAR[code]} credits "${credit}"`);
  }
});

if (failures) { console.error(`\n${failures} check(s) failed`); process.exit(1); }
console.log("\nintl_sources_smoke: all checks passed");
