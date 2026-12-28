// Server-rendered HTML for the public Flipper Club flip-deal product.
//
// Visual system — "deal terminal for car flippers" (from the Claude Design
// handoff "Flipper Club.dc.html"): a calm, trustworthy light UI with a
// quant/fintech edge. Warm paper background, near-black ink, money-green as the
// signal accent (amber/red for risk grades). Type: Space Grotesk (display),
// Hanken Grotesk (UI), JetBrains Mono (all prices/metrics). Portuguese UI.
//
// Screens: Landing (/pt) → Mercado feed (/pt/mercado) → Car detail (/pt/car).

import { t, href as ihref, languageSwitcher, consentBannerL, geoBannerL, alternatePaths, navExtras } from "./i18n.js";
import { googleCoreEnabled, googleCorePath } from "./google-core.js";

const ZONE_LABEL = {
  norte: "Norte",
  centro: "Centro",
  sul: "Sul",
  all: "todas as zonas",
};
const ZONE_FULL = {
  norte: "Norte (Porto · Braga · Aveiro)",
  centro: "Centro (Coimbra · Viseu · Leiria)",
  sul: "Sul (Lisboa · Setúbal · Algarve)",
  all: "Portugal — todas as zonas",
};

let HISTORY_AFFILIATE = false;
export function setHistoryAffiliate(on) { HISTORY_AFFILIATE = !!on; }
export function historyAffiliate() { return HISTORY_AFFILIATE; }

export function escapeHtml(s) {
  if (s == null) return "";
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

// ── Number formatting (matches the design's JetBrains-Mono number style) ──────
const NB = " "; // narrow no-break space — the design's thousands separator

// Group thousands with a thin space, but only for |n| ≥ 10000 (design quirk:
// €4500 stays ungrouped, €15 499 groups). Keeps the mock's exact look.
export function fmtNum(n) {
  if (n == null) return "—";
  n = Math.round(n);
  const s = Math.abs(n).toString();
  const g = (n < 10000 && n > -10000) ? s : s.replace(/\B(?=(\d{3})+(?!\d))/g, NB);
  return (n < 0 ? "-" : "") + g;
}
export function fmtEur(n) { return n == null ? "—" : "€" + fmtNum(n); }
export function fmtKm(n) {
  if (n == null) return "—";
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, NB) + " km";
}
export function fmtPct(p) { return p == null ? "—" : Math.round(p * 100) + "%"; }
function fmtPct1(p) { return p == null ? "—" : (p * 100).toFixed(1) + "%"; }
function normForPrice(norms, price) {
  if (!Array.isArray(norms) || price == null || !Number.isFinite(price)) return null;
  return norms.find(n => price >= n.lo && (n.hi == null || price < n.hi)) || null;
}
function normAgeCell(band, ageDays) {
  if (!band || !Array.isArray(band.ag) || ageDays == null || !Number.isFinite(ageDays)) return null;
  const reached = band.ag.filter(c => ageDays >= c[0]);
  return reached.length ? reached[reached.length - 1] : null;
}

function fmtRelativeDays(iso) {
  if (!iso) return null;
  const d = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 86400000));
  return d;
}

// ── Deal → presentation model (grade, risk, gauge, formatted strings) ─────────
// Replicates the design's scoring/grade formula on real deal fields.
function riskOf(deal) {
  const sev = deal.damage_severity || 0;
  if (sev >= 2 || deal.photo_damage_flagged) return "high";
  if (sev >= 1) return "med";
  return "low";
}

const GRADE_COLORS = {
  green: { fg: "#177A47", bg: "#E4F2E9", br: "#BFE3CE" },
  amber: { fg: "#9A6B12", bg: "#F6EEDA", br: "#E8D6A8" },
  red:   { fg: "#AA4632", bg: "#F6E6E1", br: "#E6C7BD" },
};
const RISK_META = {
  low:  { label: "Risco baixo", c: GRADE_COLORS.green },
  med:  { label: "Risco médio", c: GRADE_COLORS.amber },
  high: { label: "Risco alto",  c: GRADE_COLORS.red },
};

// ── Imported-car detector (Tier-0, text-only) ────────────────────────────────
// fair_median is the price of a PT-REGISTERED car. A foreign-plate / not-yet-
// legalized import is cheaper because the Portuguese import tax (ISV) +
// legalização are still unpaid — so its "discount" and "profit" overstate the
// real margin. We have no CO₂ in the feed, so we FLAG the car and show a hedged
// cost RANGE; we never fabricate a precise euro haircut. Detection is text-only
// over title+description (accent-stripped) with a negation guard so genuinely
// Portuguese cars ("matrícula portuguesa", "nacional desde novo") stay clean.
// Validated on the live feed: 7/29 flagged, 0 false positives, Mustang
// "matrícula portuguesa" correctly cleared. See feedback_quality_over_coverage:
// flag, never fake.
function stripAccents(s) {
  return (s == null ? "" : String(s)).toLowerCase()
    .normalize("NFD").replace(/[\u0300-\u036f]/g, "");
}
// URL slug for /pt/preco/{slug}. LOCK-STEP with src/analytics/model_pages.py::slugify
// \u2014 keep byte-identical (NFD-strip \u2192 lower \u2192 non-alnum runs to '-' \u2192 trim).
export function slugify(s) {
  return stripAccents(s).replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
}

export function listingUrl(id, rec) {
  if (!id) return null;
  const slug = slugify(rec && rec.t ? rec.t : "anuncio") || "anuncio";
  const tail = `${slug}-ID${encodeURIComponent(id)}.html`;
  return (rec && rec.sv)
    ? `https://www.standvirtual.com/carros/anuncio/${tail}`
    : `https://www.olx.pt/d/anuncio/${tail}`;
}
const IMPORT_POS = /\b(importad[ao]s?|importacao|nacionaliz\w*|legaliza(?:r|cao|do|da)|por\s+legalizar|matricul(?:ar|a(?:do|da)?\s+(?:na|nos|em)\s+(?:alemanha|franca|belgica|holanda|espanha|italia|suica))|matricula\s+(?:nl|be|fr|es|it|alem\w*|estrangeira|holandesa|alema|francesa|belga)|ainda\s+(?:com|por)\s+matricula\s+estrangeira|vindo\s+d[ao]\s+estrangeiro)\b/;
// Clears cars that are NATIVELY Portuguese (never imported). Deliberately does
// NOT include "já legalizado/nacionalizado" — those are imported-but-legalized
// cars we still want to flag (as legalized), handled by IMPORT_LEGAL instead.
const IMPORT_NEG = /matricula\s+(?:portuguesa|nacional)|nacional\s+desde\s+novo|sempre\s+(?:em\s+)?portugal|documentacao\s+(?:regularizada|portuguesa)|matriculado\s+em\s+portugal|nao\s+(?:e\s+)?importad|sem\s+importacao/;
// Completion words only — bare "vou legalizar" must NOT count as already done.
const IMPORT_LEGAL = /\bja\s+(?:legalizad[oa]|nacionalizad[oa])|legalizacao\s+(?:feita|concluida|paga)|isv\s+pag/;
const IMPORT_PENDING = /por\s+legalizar|falta\s+legalizar|a\s+aguardar\s+legaliza\w*|nao\s+(?:esta|foi)\s+legalizad|legalizacao\s+(?:por\s+conta|a\s+cargo)\s+d[oa]\s+comprador|matricula\s+(?:nl|be|fr|es|it|alem\w*|estrangeira|holandesa|alema|francesa|belga)|ainda\s+(?:com|por)\s+matricula\s+estrangeira|(?:vou|vai|para)\s+legalizar/;

// The structured `origin` field (OLX/SV param, "national"|"imported") reinforces
// BOTH sides when present: an "imported" origin is a positive even if the text is
// silent; a "national" origin clears a text false-positive. The text still
// supplies the catch-all and the legalized/not-legalized nuance. LOCK-STEP with
// src/analytics/valuations.py::_import_flags.
function importInfo(deal) {
  const hay = stripAccents(deal.title) + " " + stripAccents(deal.description);
  const o = deal.origin; // "national" | "imported" | undefined (until shipped in the feed)
  const pos = o === "imported" || IMPORT_POS.test(hay);
  const neg = o === "national" || IMPORT_NEG.test(hay);
  const flag = pos && !neg;
  const legalized = flag && IMPORT_LEGAL.test(hay);
  return { flag, legalized, pending: flag && !legalized && IMPORT_PENDING.test(hay) };
}

// Qualitative legalization-cost band by price tier (no CO₂ ⇒ never a single
// number; always hedged + pointed at the Finanças table).
function isvTier(price) {
  if (price == null) return null;
  if (price < 12000) return "popular";
  if (price <= 30000) return "medio";
  return "premium";
}
const ISV_RANGE = {
  popular: "Custo de legalização (estimativa grosseira): ~€1.500–€4.000 para um carro popular/pequeno. O ISV depende do CO₂ e da idade — confirma na tabela das Finanças.",
  medio:   "Custo de legalização (estimativa grosseira): ~€4.000–€9.000 para um médio/familiar. O ISV depende do CO₂ e da idade — confirma na tabela das Finanças.",
  premium: "Custo de legalização (estimativa grosseira): pode passar de €10.000 num premium/grande cilindrada. O ISV depende do CO₂ e da idade — confirma na tabela das Finanças.",
};

export function present(deal) {
  const price = deal.price_eur;
  const fairMedian = deal.fair_median;
  const disc = deal.discount_pct;            // fraction, e.g. 0.355
  const profit = deal.est_profit_eur;
  const risk = riskOf(deal);
  const days = deal.days_on_market;

  // Bet grade — discount-driven, lightly adjusted for profit, risk, freshness.
  const discN = disc || 0;
  const profN = profit || 0;
  const riskPenalty = risk === "high" ? 14 : risk === "med" ? 6 : 0;
  const freshBonus = (days != null && days < 7) ? 4 : 0;
  const profitBonus = profN > 8000 ? 14 : profN > 4000 ? 7 : 0;
  let score = Math.round(38 + discN * 120 + profitBonus - riskPenalty + freshBonus);
  score = Math.max(42, Math.min(99, score));
  const grade = score >= 82 ? "A+" : score >= 72 ? "A" : score >= 60 ? "B" : "C";
  const gc = (grade === "A+" || grade === "A") ? GRADE_COLORS.green
    : grade === "B" ? GRADE_COLORS.amber : GRADE_COLORS.red;
  const rk = RISK_META[risk];

  // Discount bar — 45% discount = full bar.
  const barW = Math.min(100, Math.round((discN / 0.45) * 100));

  // Fair-price gauge — use the real fair range, fall back to ±band on median.
  const fairLow = deal.fair_low ?? (fairMedian != null ? Math.round(fairMedian * 0.86) : null);
  const fairHigh = deal.fair_high ?? (fairMedian != null ? Math.round(fairMedian * 1.12) : null);
  let gaugePos = 50;
  if (price != null && fairLow != null && fairHigh != null && fairHigh > fairLow) {
    gaugePos = Math.max(3, Math.min(96, Math.round((price - fairLow) / (fairHigh - fairLow) * 100)));
  }

  const photos = Array.isArray(deal.photo_urls) ? deal.photo_urls : [];
  const name = deal.title
    || [deal.brand, deal.model].filter(Boolean).join(" ")
    || "Viatura";
  const days0 = fmtRelativeDays(deal.first_seen_at);

  // Imported-car flag (text-only; never fabricates an ISV number) + km bands.
  const imp = importInfo(deal);
  const km = deal.mileage_km;
  const highKm = km != null && km >= 200000;
  const veryHighKm = km != null && km >= 280000;
  const tier = isvTier(price);
  // Display-only grade clamp: an unpriced import cost can't justify A+/A, so the
  // SHOWN grade caps at B with a dagger. The numeric score/grade that drive the
  // gauge and discount bar are left intact (no double-counting, no fabrication).
  const clampImport = imp.pending && (grade === "A+" || grade === "A");
  const gradeDisplay = clampImport ? "B" : grade;
  const gradeDisplayFull = clampImport ? "B †" : `${grade} · ${score}`;
  const gcDisplay = clampImport ? GRADE_COLORS.amber : gc;
  // Mileage is caption-only: fair_median already prices km in (see
  // project_mileage_not_the_lever) — we amber-tint the figure, never re-penalize.
  const kmStr = fmtKm(km);
  const kmSpan = veryHighKm
    ? `<span style="color:${GRADE_COLORS.amber.fg};">${kmStr}</span>`
    : escapeHtml(kmStr);
  const subHtml = `${deal.year ?? "—"} · ${kmSpan} · ${escapeHtml(deal.fuel_type || "—")}`;
  // Buyer-lens framing: euros saved vs the fair median (same magnitude as profit,
  // different verb). Falls back to the est_profit figure if median/price missing.
  const saving = (fairMedian != null && price != null)
    ? Math.round(fairMedian - price) : (profit ?? null);

  return {
    deal, name,
    make: deal.brand || "",
    sub: `${deal.year ?? "—"} · ${fmtKm(deal.mileage_km)} · ${deal.fuel_type || "—"}`,
    subHtml,
    price, fairMedian, disc, profit, risk,
    priceStr: fmtEur(price),
    fairStr: fmtEur(fairMedian),
    profitStr: profit != null ? "+" + fmtEur(profit) : "—",
    saving, savingStr: saving != null ? "+" + fmtEur(saving) : "—",
    discStr: "↓ " + fmtPct(disc),
    grade, score, gradeFull: `${grade} · ${score}`,
    gradeDisplay, gradeDisplayFull, gcDisplay,
    importFlag: imp.flag, importLegalized: imp.legalized, importPending: imp.pending,
    isvTier: tier, isvRange: tier ? ISV_RANGE[tier] : null,
    isvEur: deal.isv_eur ?? null,   // computed ISV (imports w/ CO2); else null → qualitative range
    highKm, veryHighKm,
    gc, rk,
    barW,
    fairLow, fairHigh,
    fairLowStr: fmtEur(fairLow), fairHighStr: fmtEur(fairHigh),
    gaugePos,
    photos, cover: photos[0] || "",
    zone: deal.district ? districtZone(deal.district) : null,
    zoneLabel: deal.district || deal.city || "",
    daysOnMarket: deal.days_on_market,
    daysLabel: deal.days_on_market != null ? `${deal.days_on_market}d no mercado` : "",
    sellDays: deal.sell_days ?? null,   // median days-to-sell for this brand+model
    sellN: deal.sell_n ?? null,
    sellerType: deal.seller_type || "Particular",
    sellerInitial: (deal.seller_type || "?").charAt(0).toUpperCase(),
    loc: deal.city || deal.district || "—",
    firstSeenDays: days0,
    verdict: deal.verdict || null,
    href: olxId => `/pt/car?olx_id=${encodeURIComponent(deal.olx_id)}`,
  };
}

// District → zone bucket (best-effort, for the feed zone label).
function districtZone(district) {
  const d = (district || "").toLowerCase();
  if (/porto|braga|aveiro|viana|vila real|bragan/.test(d)) return "norte";
  if (/lisboa|set[uú]bal|faro|[ée]vora|beja|santar[ée]m/.test(d)) return "sul";
  if (/coimbra|viseu|leiria|guarda|castelo branco|aveiro/.test(d)) return "centro";
  return null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Fonts are self-hosted from /fonts/ (dashboard-static/fonts/, served by a
// public Worker route that bypasses the analytics auth gate).
//
// Was: three Google-hosted families behind two cross-origin handshakes
// (fonts.googleapis.com for the CSS, then fonts.gstatic.com for each face).
// Even loaded non-blocking that is two connections and a CSS round-trip before
// the first glyph can be requested — on mobile 4G it was the largest avoidable
// piece of LCP. Now: same-origin, already-warm connection, and the face URL is
// in the HTML instead of behind a stylesheet we have to fetch first.
//
// Three families became two. JetBrains Mono existed only to give prices and
// captions a tabular-ish look; the system monospace stack (var(--mono)) does
// that with zero bytes. The two that carry the actual design — Space Grotesk
// for display, Hanken Grotesk for text — stay.
//
// Both files are the VARIABLE font (one file covers every weight we use), latin
// subset only: pt-PT lives entirely inside U+0000–U+00FF, so the latin-ext and
// vietnamese subsets Google was serving were dead weight.
const FONT_LATIN = "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,"
  + "U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD";
const FONT_FACES = `
@font-face{font-family:'Hanken Grotesk';font-style:normal;font-weight:100 900;font-display:swap;src:url(/fonts/hanken-grotesk-var.woff2) format('woff2');unicode-range:${FONT_LATIN};}
@font-face{font-family:'Space Grotesk';font-style:normal;font-weight:300 700;font-display:swap;src:url(/fonts/space-grotesk-var.woff2) format('woff2');unicode-range:${FONT_LATIN};}`;
// Preload both faces: they are same-origin and used above the fold, so the
// browser should not wait to discover them inside the inlined <style>.
const FONT_LINKS = `
<link rel="preload" href="/fonts/hanken-grotesk-var.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="/fonts/space-grotesk-var.woff2" as="font" type="font/woff2" crossorigin>`;

const CSS = `
${FONT_FACES}
:root{--mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace;}
*{box-sizing:border-box;}
html,body{margin:0;padding:0;}
body{background:#F7F6F3;color:#16181D;font-family:'Hanken Grotesk',sans-serif;-webkit-font-smoothing:antialiased;min-height:100vh;display:flex;flex-direction:column;}
main{flex:1 0 auto;}
::selection{background:#CDEAD8;}
a{color:inherit;text-decoration:none;}
img{max-width:100%;}
.mono{font-family:var(--mono);}
.fc-url{overflow-wrap:anywhere;}
.disp{font-family:'Space Grotesk',sans-serif;}
.wrap{max-width:1180px;margin:0 auto;}

/* Header */
.fc-header{position:sticky;top:0;z-index:30;background:rgba(247,246,243,0.85);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border-bottom:1px solid #E8E6E1;}
.fc-header-in{max-width:1180px;margin:0 auto;padding:13px 22px;display:flex;flex-wrap:wrap;align-items:center;gap:16px;}
.fc-brand{display:flex;align-items:center;gap:10px;cursor:pointer;flex-shrink:0;}
.fc-logo{width:30px;height:30px;border-radius:50%;background:#177A47;color:#fff;display:flex;align-items:center;justify-content:center;font-family:var(--mono);font-weight:700;font-size:15px;box-shadow:0 3px 8px rgba(23,122,71,0.32);}
.fc-word{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:18px;letter-spacing:-0.025em;white-space:nowrap;}
.fc-nav{display:flex;gap:2px;margin-left:6px;}
.fc-nav a{font-family:'Hanken Grotesk',sans-serif;font-weight:500;font-size:13px;padding:7px 12px;border-radius:9px;border:none;background:none;color:#5B606B;cursor:pointer;white-space:nowrap;}
.fc-nav a.active{font-weight:600;background:#ECEAE4;color:#16181D;}
.fc-right{margin-left:auto;display:flex;flex-wrap:wrap;justify-content:flex-end;align-items:center;gap:11px;}
.fc-dot{width:7px;height:7px;border-radius:50%;background:#177A47;flex-shrink:0;}
.fc-cta-dark{font-family:'Hanken Grotesk',sans-serif;font-weight:600;font-size:13px;padding:8px 15px;border-radius:10px;border:none;background:#16181D;color:#fff;cursor:pointer;white-space:nowrap;}

/* Buttons */
.btn-dark{font-family:'Hanken Grotesk',sans-serif;font-weight:600;border:none;background:#16181D;color:#fff;cursor:pointer;border-radius:12px;}
.btn-green{font-family:'Hanken Grotesk',sans-serif;font-weight:600;border:none;background:#177A47;color:#fff;cursor:pointer;border-radius:12px;}
.btn-green:hover{background:#13633a;}
.btn-outline{font-family:'Hanken Grotesk',sans-serif;font-weight:600;border:1px solid #E2DFD8;background:#fff;color:#16181D;cursor:pointer;border-radius:12px;}
.btn-bright{font-family:'Hanken Grotesk',sans-serif;font-weight:600;border:none;background:#23C268;color:#06301A;cursor:pointer;border-radius:12px;}

/* Landing */
.hero{max-width:1180px;margin:0 auto;padding:64px 22px 36px;}
.hero-grid{display:flex;flex-wrap:wrap;gap:48px;align-items:flex-start;}
.hero-copy{flex:1 1 460px;min-width:min(300px,100%);container-type:inline-size;}
.eyebrow{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;background:#E4F2E9;border:1px solid #BFE3CE;margin-bottom:22px;}
.eyebrow .mono{font-size:11px;font-weight:500;color:#177A47;letter-spacing:0.02em;}
.eyebrow .e-dot{width:6px;height:6px;border-radius:50%;background:#177A47;}
h1.hero-title{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:54px;line-height:1.02;letter-spacing:-0.035em;margin:0 0 18px;color:#16181D;text-wrap:balance;}
.lede{font-size:18px;line-height:1.55;color:#5B606B;margin:0 0 30px;max-width:480px;text-wrap:pretty;}
.hero-actions{display:flex;flex-wrap:wrap;gap:12px;align-items:center;}
.hero-actions .btn-dark{font-size:15px;padding:14px 24px;box-shadow:0 6px 18px -6px rgba(20,24,29,0.4);}
.note{font-family:var(--mono);font-size:13px;color:#8A8F98;}
.hero-stats{display:flex;flex-wrap:wrap;gap:32px;margin-top:42px;}
.stat-num{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:30px;letter-spacing:-0.02em;}
.stat-num.green{color:#177A47;}
.stat-cap{font-size:13px;color:#8A8F98;margin-top:2px;max-width:128px;line-height:1.3;}
.stat-div{width:1px;background:#E2DFD8;}
/* A divider left at the end of a wrapped stats row points at nothing. */
@container (max-width:520px){.stat-div{display:none;}}
.feature-wrap{flex:1 1 420px;min-width:min(300px,100%);display:flex;flex-direction:column;align-items:stretch;}
.feature-lead{font-family:var(--mono);font-size:11px;letter-spacing:0.06em;text-transform:uppercase;color:#177A47;margin:0 0 10px 2px;display:flex;align-items:center;gap:7px;}
.feature-card{width:100%;max-width:none;background:#fff;border:1px solid #E8E6E1;border-radius:20px;box-shadow:0 30px 60px -30px rgba(20,24,29,0.28);overflow:hidden;cursor:pointer;}

.section{max-width:1180px;margin:0 auto;}
.sec-label{font-family:var(--mono);font-size:12px;color:#8A8F98;letter-spacing:0.06em;margin-bottom:22px;}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px;}
.step-card{background:#fff;border:1px solid #E8E6E1;border-radius:16px;padding:22px;}
.step-n{font-family:var(--mono);font-weight:700;font-size:13px;color:#177A47;}
.step-t{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:17px;margin:12px 0 7px;letter-spacing:-0.01em;}
.step-d{font-size:14px;line-height:1.5;color:#5B606B;text-wrap:pretty;}
.cta-banner{background:#16181D;border-radius:22px;padding:44px;display:flex;flex-wrap:wrap;gap:24px;align-items:center;justify-content:space-between;}
.cta-banner h2{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:32px;letter-spacing:-0.025em;color:#fff;margin:0 0 10px;text-wrap:balance;}
.cta-banner p{font-size:16px;line-height:1.55;color:#A8ADB6;margin:0;max-width:460px;text-wrap:pretty;}
.cta-banner .btn-bright{font-size:15px;padding:14px 26px;}
.indep-note{margin-top:16px;max-width:460px;}
.indep-note>summary{cursor:pointer;font-family:var(--mono);font-size:12px;letter-spacing:0.02em;color:#7FE3AB;list-style:none;display:inline-flex;align-items:center;gap:7px;}
.indep-note>summary::-webkit-details-marker{display:none;}
.indep-note>summary::before{content:"+";font-size:15px;line-height:1;width:16px;text-align:center;}
.indep-note[open]>summary::before{content:"–";}
.indep-note>summary:hover{color:#A6F0C6;}
.indep-note p{margin-top:12px;font-size:14px;color:#9CA1AA;}

/* Striped photo placeholder (fallback when a listing has no photos) */
.striped{background:repeating-linear-gradient(135deg,#EEEBE5 0 13px,#F2EFE9 13px 26px);display:flex;align-items:center;justify-content:center;}
.striped-label{font-family:'Space Grotesk',sans-serif;font-weight:700;color:rgba(20,24,29,0.07);letter-spacing:0.05em;text-transform:uppercase;}

/* Badges */
.grade{position:absolute;top:12px;left:12px;font-family:var(--mono);font-weight:700;font-size:12px;padding:4px 10px;border-radius:8px;}
.risk{position:absolute;top:12px;right:12px;font-family:'Hanken Grotesk',sans-serif;font-weight:600;font-size:11px;padding:4px 10px;border-radius:999px;}
.photo-count{position:absolute;bottom:10px;right:12px;font-family:var(--mono);font-size:10px;color:#7A7F88;background:rgba(255,255,255,0.86);padding:3px 7px;border-radius:6px;}

/* Feed */
.feed{max-width:1180px;margin:0 auto;padding:30px 22px 70px;}
.feed-head h1{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:30px;letter-spacing:-0.03em;margin:0;}
.feed-head p{font-size:14px;color:#8A8F98;margin:5px 0 0;}
.toolbar{display:flex;flex-wrap:wrap;gap:16px;justify-content:space-between;align-items:center;margin:0 0 12px;}
/* Sticky filter bar — survives the long single-column feed scroll. */
.feed-tools{position:sticky;top:54px;z-index:20;margin:18px -22px 8px;padding:12px 22px 4px;background:rgba(247,246,243,0.92);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);border-bottom:1px solid #EFECE6;}
.feed-tools .toolbar:last-child{margin-bottom:8px;}
.to-top{position:fixed;bottom:20px;right:16px;width:44px;height:44px;border-radius:50%;background:#16181D;color:#fff;border:none;cursor:pointer;font-size:20px;line-height:1;align-items:center;justify-content:center;box-shadow:0 6px 16px rgba(20,24,29,0.28);z-index:40;display:none;}
.to-top.show{display:flex;}
.chips{display:flex;gap:6px;flex-wrap:wrap;}
.chip{font-family:'Hanken Grotesk',sans-serif;font-weight:500;font-size:13px;padding:8px 14px;border-radius:10px;border:1px solid #E2DFD8;background:#fff;color:#5B606B;cursor:pointer;white-space:nowrap;}
.chip.active{font-weight:600;border-color:#16181D;background:#16181D;color:#fff;}
.chip-count{font-family:var(--mono);font-size:11px;color:#8A8F98;margin-left:2px;}
.chip.active .chip-count{color:#B8BDC6;}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:18px;}
.tile{cursor:pointer;background:#fff;border:1px solid #E8E6E1;border-radius:18px;overflow:hidden;display:flex;flex-direction:column;transition:transform .16s ease,box-shadow .16s ease,border-color .16s ease;}
.tile:hover{transform:translateY(-4px);box-shadow:0 16px 34px -16px rgba(20,24,29,0.22);border-color:#D8D5CE;}
.tile .thumb{position:relative;height:168px;}
.thumb img{width:100%;height:100%;object-fit:cover;display:block;}
.tile .tbody{padding:16px 17px 17px;display:flex;flex-direction:column;flex:1;}
.tile-title{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:16px;letter-spacing:-0.01em;line-height:1.25;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.tile-sub{font-family:var(--mono);font-size:11.5px;color:#8A8F98;margin-top:5px;}
.price-row{display:flex;flex-wrap:wrap;align-items:flex-end;gap:9px;margin-top:15px;}
.price{font-family:var(--mono);font-weight:700;font-size:22px;letter-spacing:-0.02em;}
.fair-strike{font-family:var(--mono);font-size:12px;color:#9A9FA8;text-decoration:line-through;margin-bottom:3px;}
.profit-pill{margin-left:auto;font-family:var(--mono);font-weight:700;font-size:13px;color:#177A47;background:#E4F2E9;padding:4px 9px;border-radius:8px;white-space:nowrap;}
.bar-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;}
.bar-head .cap{font-size:11px;color:#8A8F98;}
.bar-head .val{font-family:var(--mono);font-weight:700;font-size:12px;color:#16181D;}
.bar-track{height:6px;border-radius:999px;background:#EEEBE5;overflow:hidden;}
.bar-fill{height:100%;border-radius:999px;}
.tile-foot{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;margin-top:auto;padding-top:13px;border-top:1px solid #F0EDE7;font-family:var(--mono);font-size:11px;color:#8A8F98;}
.tile-foot .sep{color:#D8D5CE;}
.tile-foot > span{white-space:nowrap;}
.tile-foot .seller{margin-left:auto;color:#16181D;font-weight:500;}

/* Detail */
.detail{max-width:1180px;margin:0 auto;padding:22px 22px 70px;}
.back{font-family:'Hanken Grotesk',sans-serif;font-size:13px;font-weight:500;color:#5B606B;background:none;border:none;cursor:pointer;padding:6px 0;margin-bottom:14px;display:inline-block;}
.detail-grid{display:grid;gap:28px;grid-template-columns:minmax(0,1fr) 360px;grid-template-areas:"gallery side" "extra side";align-items:start;}
.dg-gallery{grid-area:gallery;min-width:0;}
.dg-side{grid-area:side;position:sticky;top:78px;min-width:0;}
.dg-extra{grid-area:extra;min-width:0;}
.hero-photo{position:relative;border-radius:20px;overflow:hidden;border:1px solid #E8E6E1;height:380px;}
.thumbs{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px;margin-top:9px;}
.thumb-cell{height:62px;border-radius:11px;overflow:hidden;border:1px solid #EAE7E1;background:repeating-linear-gradient(135deg,#EEEBE5 0 9px,#F2EFE9 9px 18px);}
.thumb-cell img{width:100%;height:100%;object-fit:cover;display:block;}
.panel{background:#fff;border:1px solid #E8E6E1;border-radius:18px;padding:24px;margin-top:22px;}
.panel-title{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:16px;margin-bottom:16px;letter-spacing:-0.01em;}
.signals{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));background:#fff;border:1px solid #F0EDE7;border-radius:12px;overflow:hidden;}
.signal{background:#fff;padding:14px 15px;box-shadow:-1px 0 0 #F0EDE7,0 -1px 0 #F0EDE7;}
.signal .k{font-size:12px;color:#8A8F98;margin-bottom:6px;}
.signal .v{font-family:var(--mono);font-weight:700;font-size:16px;color:#16181D;}
.signal .v.warn{color:#9A6B12;}
.signal .v.bad{color:#AA4632;}
.desc{font-size:14.5px;line-height:1.65;color:#3A3F47;margin:0;white-space:pre-line;text-wrap:pretty;word-wrap:break-word;}

.side-card{background:#fff;border:1px solid #E8E6E1;border-radius:20px;padding:24px;box-shadow:0 18px 40px -26px rgba(20,24,29,0.2);}
.side-head{display:flex;align-items:flex-start;gap:10px;}
.side-head h1{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:23px;letter-spacing:-0.02em;line-height:1.18;margin:0;flex:1;text-wrap:balance;}
.grade-badge{flex-shrink:0;font-family:var(--mono);font-weight:700;font-size:12px;padding:5px 10px;border-radius:9px;}
.side-sub{font-family:var(--mono);font-size:12px;color:#8A8F98;margin-top:8px;}
.side-loc{font-size:12.5px;color:#8A8F98;margin-top:6px;}
.side-prices{display:flex;align-items:flex-end;gap:12px;margin-top:20px;}
.side-prices .cap{font-size:12px;color:#8A8F98;}
.side-prices .big{font-family:var(--mono);font-weight:700;font-size:32px;letter-spacing:-0.03em;line-height:1;}
.side-fair{margin-left:auto;text-align:right;flex-shrink:0;}
.side-fair .cap{white-space:nowrap;}
.side-fair .v{font-family:var(--mono);font-weight:500;font-size:18px;color:#5B606B;white-space:nowrap;}
.verdict-row{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-top:16px;padding:13px 15px;border-radius:12px;background:#E4F2E9;border:1px solid #C9E7D5;}
.verdict-tag{font-family:var(--mono);font-weight:700;font-size:13px;color:#0F5C35;background:#fff;padding:4px 9px;border-radius:7px;white-space:nowrap;}
.verdict-disc{font-family:var(--mono);font-weight:500;font-size:13px;color:#177A47;white-space:nowrap;}
.verdict-profit{margin-left:auto;font-family:var(--mono);font-weight:700;font-size:17px;color:#0F5C35;white-space:nowrap;}
.gauge-head{display:flex;justify-content:space-between;font-size:11px;color:#8A8F98;font-family:var(--mono);margin-bottom:7px;}
.gauge-track{position:relative;height:8px;border-radius:999px;background:linear-gradient(90deg,#E4F2E9,#EEEBE5);}
.gauge-pin{position:absolute;top:-3px;width:14px;height:14px;border-radius:50%;background:#177A47;border:3px solid #fff;box-shadow:0 2px 6px rgba(20,24,29,0.3);transform:translateX(-50%);}
.side-foot{text-align:center;font-size:12px;color:#9A9FA8;margin-top:12px;line-height:1.5;}
.valuation-comparables{margin-top:20px;padding-top:16px;border-top:1px solid #E8E6E1;}
.valuation-comparables h2{font-family:'Space Grotesk',sans-serif;font-size:16px;margin:0 0 4px;}
.valuation-comparables p{font-size:13px;color:#5B606B;margin:0 0 10px;}
.valuation-comparables ul{display:grid;gap:6px;list-style:none;padding:0;margin:0;}
.valuation-comparables a{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:10px;padding:10px 12px;border:1px solid #E8E6E1;border-radius:10px;background:#F9F8F5;color:#16181D;text-decoration:none;}
.valuation-comparables a:hover,.valuation-comparables a:focus-visible{background:#E4F2E9;border-color:#94BDAD;}
.valuation-comparables .name{display:block;font-size:14px;font-weight:600;overflow-wrap:anywhere;}
.valuation-comparables .meta{display:block;font-size:12px;color:#5B606B;margin-top:3px;}
.valuation-comparables .asking{font:700 13px var(--mono);color:#0F5C35;white-space:nowrap;}

.exclusive{display:flex;align-items:center;gap:9px;margin:14px 0 4px;padding:11px 13px;border-radius:11px;background:#16181D;}
.exclusive .x{font-size:12.5px;color:#D6DAE0;line-height:1.4;}
.exclusive .x b{color:#fff;font-weight:600;}

/* Seller / OLX link module */
.seller-mod{margin-top:22px;border:1px solid #C9E7D5;border-radius:16px;overflow:hidden;background:#F4FBF6;}
.seller-head{padding:16px 17px;display:flex;align-items:center;gap:11px;border-bottom:1px solid #DCEFE3;}
.seller-check{width:30px;height:30px;border-radius:50%;background:#177A47;color:#fff;display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0;}
.seller-head .t{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:15px;color:#0F5C35;}
.seller-head .d{font-size:12px;color:#3F7A5B;margin-top:2px;}
.seller-body{padding:16px 17px;}
.contact-label{font-family:var(--mono);font-size:11px;color:#8A8F98;letter-spacing:0.04em;margin-bottom:9px;}
.contact-card{display:flex;align-items:center;gap:11px;padding:12px 14px;border-radius:12px;background:#fff;border:1px solid #E2EFE7;}
.avatar{width:34px;height:34px;border-radius:50%;background:#16181D;color:#fff;display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:14px;flex-shrink:0;}
.contact-card .nm{font-weight:600;font-size:14px;}
.contact-card .meta{font-family:var(--mono);font-size:13px;color:#177A47;}
.olx-row{display:flex;gap:9px;margin-top:12px;}
.olx-btn{flex:1;font-family:'Hanken Grotesk',sans-serif;font-weight:600;font-size:14px;padding:12px;border-radius:11px;border:none;background:#177A47;color:#fff;cursor:pointer;text-align:center;display:block;}
.olx-btn:hover{background:#13633a;}
.seller-note{display:flex;align-items:center;gap:8px;margin-top:13px;font-size:12px;color:#3F7A5B;}

/* Per-model year table (SEO model pages) */
.year-tbl{width:100%;border-collapse:collapse;font-size:14px;margin-top:4px;white-space:nowrap;}
.year-tbl th,.year-tbl td{border:1px solid #E8E6E1;padding:9px 12px;text-align:right;}
.year-tbl th{font-family:'Hanken Grotesk',sans-serif;font-weight:600;font-size:12px;color:#5B606B;background:#FAFAF8;text-align:right;}
.year-tbl th:first-child,.year-tbl td:first-child{text-align:left;font-weight:600;}
.year-tbl td{font-family:var(--mono);color:#16181D;}
.year-tbl td.mut{color:#8A8F98;}
.mchips{display:flex;flex-wrap:wrap;gap:7px;align-items:flex-start;}
.mitem{display:flex;flex-direction:column;gap:5px;align-items:flex-start;max-width:100%;}
.mitem.has-years{background:#FAFAF8;border:1px solid #EFEDE8;border-radius:12px;padding:6px 7px 7px;}
.myears{display:flex;flex-wrap:wrap;gap:4px;padding:0 2px;}
.myears a{font-family:var(--mono);font-size:11px;line-height:1.7;color:#5B606B;padding:1px 5px;border:1px solid #E8E6E1;border-radius:6px;background:#fff;}
.myears a:hover{border-color:#177A47;color:#177A47;}
.mchip{display:inline-block;padding:8px 12px;border-radius:10px;border:1px solid #E2DFD8;background:#fff;font-size:13px;color:#16181D;white-space:nowrap;max-width:100%;overflow:hidden;text-overflow:ellipsis;}
.mchip .mut{color:#8A8F98;font-family:var(--mono);font-size:11.5px;}

/* Info / degraded */
.info{max-width:560px;margin:0 auto;padding:72px 22px;text-align:center;}
.info .ic{font-size:34px;margin-bottom:14px;opacity:0.55;}
.info h1{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:24px;letter-spacing:-0.02em;margin:0 0 10px;}
.info p{font-size:15px;color:#5B606B;line-height:1.55;margin:0 auto 22px;max-width:420px;text-wrap:pretty;}
.info .btn-dark{font-size:14px;padding:12px 22px;display:inline-block;}

/* Footer */
.footer{border-top:1px solid #E8E6E1;margin-top:20px;}
.footer-in{max-width:1180px;margin:0 auto;padding:22px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;}
.footer .mono{font-family:var(--mono);font-size:11px;color:#9A9FA8;}

/* Gallery (detail hero) */
.gallery{position:relative;border-radius:20px;overflow:hidden;border:1px solid #E8E6E1;height:380px;background:#16181D;}
.gallery-track{display:flex;overflow-x:auto;scroll-snap-type:x mandatory;scroll-behavior:smooth;-webkit-overflow-scrolling:touch;height:100%;scrollbar-width:none;}
.gallery-track::-webkit-scrollbar{display:none;}
.gallery-track img{flex:0 0 100%;width:100%;height:380px;object-fit:cover;scroll-snap-align:center;user-select:none;-webkit-user-drag:none;}
.gallery-nav{position:absolute;top:50%;transform:translateY(-50%);width:36px;height:36px;border-radius:50%;border:0;background:rgba(20,24,29,0.5);color:#fff;font-size:22px;line-height:1;cursor:pointer;display:flex;align-items:center;justify-content:center;padding:0;}
.gallery-nav.prev{left:10px;}
.gallery-nav.next{right:10px;}
.gallery-nav:hover{background:rgba(20,24,29,0.78);}
.gallery-counter{position:absolute;bottom:12px;left:14px;background:rgba(255,255,255,0.88);color:#7A7F88;font-family:var(--mono);font-size:11px;padding:4px 10px;border-radius:7px;pointer-events:none;}
.gallery.single .gallery-nav{display:none;}
.gallery-track img,.thumb-cell img{cursor:zoom-in;}
.zoom-hint{position:absolute;top:10px;right:12px;background:rgba(20,24,29,0.55);color:#fff;font-family:'Hanken Grotesk',sans-serif;font-size:11px;padding:4px 9px;border-radius:7px;pointer-events:none;}
/* Full-screen photo lightbox (click any photo to enlarge) */
.lightbox{position:fixed;inset:0;background:rgba(10,12,15,0.94);z-index:100;display:none;align-items:center;justify-content:center;}
.lightbox.open{display:flex;}
.lb-img{max-width:94vw;max-height:88vh;object-fit:contain;border-radius:6px;box-shadow:0 24px 70px rgba(0,0,0,0.55);}
.lb-close{position:absolute;top:16px;right:18px;width:42px;height:42px;border-radius:50%;border:0;background:rgba(255,255,255,0.14);color:#fff;font-size:24px;line-height:1;cursor:pointer;}
.lb-nav{position:absolute;top:50%;transform:translateY(-50%);width:48px;height:48px;border-radius:50%;border:0;background:rgba(255,255,255,0.14);color:#fff;font-size:28px;line-height:1;cursor:pointer;}
.lb-prev{left:14px;}
.lb-next{right:14px;}
.lb-nav:hover,.lb-close:hover{background:rgba(255,255,255,0.28);}
.gallery.single + .lightbox .lb-nav,.gallery.single + .lightbox .lb-counter{display:none;}
.lb-counter{position:absolute;bottom:18px;left:50%;transform:translateX(-50%);color:#cfd3da;font-family:var(--mono);font-size:12px;}
@media (max-width:760px){.zoom-hint{display:none;}.lb-nav{width:42px;height:42px;}}

/* Below 900px the 360px sidebar is wider than what is left for the gallery,
   so the two-column detail layout stacks earlier than the rest of the site. */
@media (max-width:899px){
  .detail-grid{grid-template-columns:1fr;grid-template-areas:"gallery" "side" "extra";}
  .dg-side{position:static;}
}
@media (max-width:760px){
  h1.hero-title{font-size:38px;}
  .hero{padding:40px 22px 28px;}
  .cta-banner{padding:30px;}
  .cta-banner h2{font-size:26px;}
  /* Compact header so logo + CTA fit 390px (was overflowing → page-wide
     horizontal scroll). Nav links drop on mobile; destinations stay reachable via
     the logo (home) and the CTA (→ mercado). */
  .fc-nav{display:none;}
  .fc-word{font-size:16px;}
  .fc-header-in{gap:10px;padding:11px 16px;}
  .fc-cta-dark{padding:7px 12px;font-size:12px;}
}
/* A half-visible cell shows a plausible wrong number, so below 760px a table
   either drops the columns that do not fit or, when short enough, stacks into
   one label/value card per row. */
@media (max-width:760px){
  .fc-tbl:not(.tbl-labelled) th:nth-child(n+4),.fc-tbl:not(.tbl-labelled) td:nth-child(n+4){display:none;}
}
@media (max-width:660px){
  .fc-tbl{font-size:12px;}
  .fc-tbl th,.fc-tbl td:first-child,.fc-tbl td.nm{white-space:normal;}
  .fc-tbl th{padding:0 7px 7px 0;}
  .fc-tbl td{padding:7px 7px 7px 0;}
  .year-tbl{font-size:12.5px;}
  .year-tbl th,.year-tbl td{padding:7px 8px;}
}
@media (max-width:600px){
  .tbl-labelled,.tbl-labelled tbody,.tbl-labelled tr,.tbl-labelled td{display:block;width:auto;}
  .tbl-labelled thead{display:none;}
  .tbl-labelled tr{border:1px solid #E8E6E1;border-radius:12px;background:#fff;padding:11px 13px;margin-bottom:8px;}
  .tbl-labelled td{border:0;padding:3px 0;display:flex;align-items:baseline;justify-content:space-between;gap:14px;white-space:nowrap;}
  .tbl-labelled td::before{content:attr(data-l);color:#8A8F98;font-size:11px;font-family:var(--mono);white-space:normal;text-align:left;}
  .tbl-labelled td:first-child{font-weight:600;font-size:13.5px;padding:0 0 7px;border-bottom:1px solid #F2EFE9;margin-bottom:6px;white-space:normal;}
  .tbl-labelled td:first-child::before{content:none;}
  .tbl-labelled tr:hover td{background:none;}
  .fc-scroll:has(.tbl-labelled){margin-inline:0;padding-inline:0;background:none;}
}
@media (max-width:480px){
  .grid{grid-template-columns:1fr;}
  .hero-stats{gap:20px;}
  /* Single-line flex rows drag the grid track past the viewport at 320px. */
  .side-card{padding:18px;}
  .side-prices,.gauge-head{flex-wrap:wrap;}
  .gauge-head{gap:6px;}
  .gauge-head span:nth-child(2){order:3;flex-basis:100%;text-align:center;}
}
/* Between 661px and the two-column hero the card would stretch to the full
   line and the 200px photo becomes a sliver; the steps grid leaves 3+1. */
@media (min-width:661px) and (max-width:1023px){
  .feature-wrap{max-width:560px;}
  .steps{grid-template-columns:repeat(2,minmax(0,1fr));}
}
/* Tablet: the full-size header needs 856px, which at 768 scrolled the page. */
@media (min-width:761px) and (max-width:1023px){
  .fc-header-in{gap:10px;padding:12px 16px;}
  .fc-word{font-size:16px;}
  .fc-nav{margin-left:0;}
  .fc-nav a{font-size:12.5px;padding:7px 8px;}
  .fc-cta-dark{font-size:12px;padding:7px 12px;}
}
@media (max-width:400px){
  .fc-tbl:not(.tbl-labelled) th:nth-child(n+3),.fc-tbl:not(.tbl-labelled) td:nth-child(n+3){display:none;}
  .mchip{font-size:11.5px;padding:7px 7px;}
  .fc-word{display:none;}
  .fc-header-in{gap:8px;padding:11px 12px;}
  .fc-cta-dark{font-size:11.5px;padding:7px 10px;}
}

.fc-consent{position:fixed;left:12px;right:12px;bottom:12px;z-index:60;display:flex;
flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;
background:#12161B;border:1px solid #2A3038;border-radius:12px;padding:12px 14px;
box-shadow:0 8px 30px rgba(0,0,0,.45);max-width:760px;margin:0 auto;}
.fc-consent[hidden]{display:none;}
body:has(.fc-consent:not([hidden])){padding-bottom:88px;}
@media (max-width:760px){body:has(.fc-consent:not([hidden])){padding-bottom:135px;}}
@media (max-width:400px){body:has(.fc-consent:not([hidden])){padding-bottom:155px;}}
.fc-consent-text{font-size:13px;color:#C9CFD6;line-height:1.45;flex:1 1 260px;}
.fc-consent-text a{color:#4FB477;}
.fc-consent-btns{display:flex;gap:8px;flex:0 0 auto;}
.fc-consent button{font:inherit;font-size:13px;padding:8px 14px;border-radius:8px;cursor:pointer;}
.fc-consent-no{background:transparent;color:#C9CFD6;border:1px solid #3A424C;}
.fc-consent-yes{background:#177A47;color:#fff;border:1px solid #177A47;}
.fc-geo{display:flex;flex-wrap:wrap;gap:10px;align-items:center;max-width:760px;margin:0 auto;
padding:10px 22px;font-size:13px;color:#5B606B;background:#FAFAF8;border-bottom:1px solid #E8E6E1;}
.fc-geo[hidden]{display:none;}
.fc-geo-text{flex:1 1 240px;line-height:1.45;}
.fc-geo-go{color:#177A47;font-weight:600;text-decoration:none;white-space:nowrap;}
.fc-geo-x{font:inherit;font-size:16px;line-height:1;padding:2px 6px;background:transparent;border:0;
color:#8A8F98;cursor:pointer;}
/* ── Second-layer SEO pages (seo-pages.js) ────────────────────────────────── */
.fc-crumbs{max-width:760px;padding:22px 22px 0;font-size:12.5px;color:#8A8F98;}
/* Provenance line: same shape on every data page — sample, freshness, measure. */
.fc-prov{font-size:11.5px;color:#9A9FA8;line-height:1.6;margin:14px 0 0;}
.fc-chart{width:100%;height:auto;display:block;margin:6px 0 4px;}
.fc-chart .c-ax{font-family:var(--mono);font-size:10px;fill:#9A9FA8;}
@media (max-width:560px){.fc-chart .c-ax{font-size:15px;}}
@media (max-width:400px){.fc-chart .c-ax{font-size:21px;}}
.fc-chart .c-grid{stroke:#E8E6E1;stroke-width:1;}
.fc-chart .c-mark{stroke:#9A6B12;stroke-width:1.4;stroke-dasharray:4 3;}
.fc-chart .c-marklab{font-family:var(--mono);font-size:10px;fill:#9A6B12;}
@media (max-width:560px){.fc-chart .c-marklab{font-size:14px;}}
@media (max-width:400px){.fc-chart .c-marklab{font-size:19px;}}
.fc-wrap{max-width:760px;padding:24px 22px 0;}
.fc-wide{max-width:1180px;padding:24px 22px 0;}
.fc-h1{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:30px;letter-spacing:-0.02em;margin:0 0 10px;line-height:1.12;}
.fc-h2{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:19px;letter-spacing:-0.01em;margin:34px 0 12px;}
.fc-h3{font-weight:700;font-size:15px;margin:22px 0 8px;}
.fc-p{font-size:15px;line-height:1.65;color:#3A3F47;margin:0 0 14px;}
.fc-p a,.fc-li a{color:#177A47;font-weight:600;}
.fc-ul{margin:0 0 14px;padding-left:20px;}
.fc-li{font-size:15px;line-height:1.65;color:#3A3F47;margin-bottom:7px;}
/* Insight list: one sentence per rule that fired, so the block is a different
   shape on every page instead of the same paragraph with numbers swapped. */
.fc-insights{list-style:none;margin:0;padding:0;}
.fc-insights li{position:relative;padding:0 0 0 20px;margin-bottom:11px;font-size:15px;line-height:1.6;color:#3A3F47;}
.fc-insights li:before{content:"";position:absolute;left:2px;top:9px;width:6px;height:6px;border-radius:50%;background:#177A47;}
.fc-stat-row{display:flex;flex-wrap:wrap;gap:22px;margin:4px 0 2px;}
.fc-stat{min-width:120px;}
.fc-stat .k{font-size:11px;color:#8A8F98;font-family:var(--mono);letter-spacing:.03em;}
.fc-stat .v{font-family:var(--mono);font-weight:700;font-size:24px;letter-spacing:-.02em;}
.fc-stat .s{font-family:var(--mono);font-size:12px;color:#5B606B;}
.fc-tbl{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:13px;}
.fc-tbl th{text-align:left;font-weight:500;color:#8A8F98;font-size:11px;letter-spacing:.04em;padding:0 10px 8px 0;border-bottom:1px solid #E8E6E1;white-space:nowrap;}
.fc-tbl td{padding:9px 10px 9px 0;border-bottom:1px solid #F0EDE7;white-space:nowrap;}
.fc-tbl td.mut{color:#8A8F98;}
.fc-tbl tr:hover td{background:#FBFAF8;}
.fc-doc{max-width:760px;margin:0 auto;padding:34px 22px 60px;}
.fc-doc h1{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:32px;letter-spacing:-0.025em;margin:0 0 14px;text-wrap:balance;}
.fc-doc h2{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:19px;letter-spacing:-0.015em;margin:26px 0 8px;}
.fc-doc p{font-size:15px;line-height:1.6;color:#3A3F47;margin:0 0 12px;text-wrap:pretty;}
.fc-doc a{color:#177A47;font-weight:600;}
.fc-doc code{font-family:var(--mono);font-size:13px;background:#EFECE6;padding:1px 5px;border-radius:5px;}
.fc-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;scrollbar-width:thin;margin-inline:-22px;padding-inline:22px;
background:linear-gradient(to right,#F7F6F3 30%,rgba(247,246,243,0)) left center,
linear-gradient(to right,rgba(247,246,243,0),#F7F6F3 70%) right center,
radial-gradient(farthest-side at 0 50%,rgba(20,24,29,.13),rgba(20,24,29,0)) left center,
radial-gradient(farthest-side at 100% 50%,rgba(20,24,29,.13),rgba(20,24,29,0)) right center;
background-repeat:no-repeat;background-size:34px 100%,34px 100%,12px 100%,12px 100%;
background-attachment:local,local,scroll,scroll;}
.fc-scroll::-webkit-scrollbar{height:6px;}
.fc-scroll::-webkit-scrollbar-thumb{background:#D8D5CE;border-radius:3px;}
.fc-scroll::-webkit-scrollbar-track{background:transparent;}
.fc-vs{display:grid;grid-template-columns:1fr 1fr;gap:14px;}
@media(max-width:620px){.fc-vs{grid-template-columns:1fr;}}
.fc-vs-card{border:1px solid #E8E6E1;border-radius:14px;background:#fff;padding:16px 18px;}
.fc-vs-card.win{border-color:#BFE3CC;background:#F6FBF8;}
.fc-win{display:inline-block;font-family:var(--mono);font-size:10.5px;font-weight:700;color:#0F5C35;background:#DCF0E4;padding:3px 7px;border-radius:6px;margin-left:6px;}
.fc-yearlinks{display:flex;flex-wrap:wrap;gap:7px;margin:2px 0 0;}
.fc-yearlinks a{font-family:var(--mono);font-size:12.5px;padding:6px 11px;border:1px solid #E8E6E1;border-radius:9px;background:#fff;color:#3A3F47;}
.fc-yearlinks a.on{background:#16181D;border-color:#16181D;color:#fff;}
.fc-yearlinks a:hover{border-color:#177A47;color:#177A47;}
.fc-form{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;margin:6px 0 16px;}
.fc-field{display:flex;flex-direction:column;gap:5px;}
.fc-field label{font-family:var(--mono);font-size:11px;color:#8A8F98;letter-spacing:.03em;}
.fc-field input,.fc-field select{font-family:var(--mono);font-size:14px;padding:10px 12px;border:1px solid #E0DDD6;border-radius:10px;background:#fff;color:#16181D;min-width:132px;}
.fc-out{border:1px solid #E8E6E1;border-radius:14px;background:#fff;padding:18px 20px;margin-top:6px;}
.fc-out .big{font-family:var(--mono);font-weight:700;font-size:30px;letter-spacing:-.02em;}
.fc-404{max-width:640px;padding:56px 22px 70px;margin:0 auto;text-align:center;}
`;

// Detail gallery and table labelling. Each guards on its own elements, so it is
// safe to ship on every page.


const PAGE_SCRIPT = `
(function(){
  document.querySelectorAll('[data-copy-letter]').forEach(function(button){
    var id=button.getAttribute('data-copy-letter');
    var letter=document.getElementById(id);
    var status=document.getElementById(id+'-status');
    if(!letter||!status){return;}
    button.parentElement.hidden=false;
    button.addEventListener('click',async function(){
      try{
        await navigator.clipboard.writeText(letter.textContent.trim());
        status.textContent='Copiado.';
      }catch(e){
        var selection=window.getSelection();
        if(!selection){status.textContent='Podes copiar o texto abaixo.';return;}
        var range=document.createRange();
        range.selectNodeContents(letter);
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent='Texto selecionado. Copia-o para a tua mensagem.';
      }
    });
  });
  // Each cell carries its column header so phones can show a label beside every
  // value. Long tables keep the scroller: stacked, they run tens of thousands
  // of pixels. Without JS every table stays a scroller.
  [].forEach.call(document.querySelectorAll('.fc-tbl,.year-tbl'),function(t){
    var hs=[].map.call(t.querySelectorAll('thead th'),function(th){return th.textContent.trim();});
    var rows=t.querySelectorAll('tbody tr');
    if(!hs.length||!rows.length||rows.length>80) return;
    [].forEach.call(rows,function(tr){
      [].forEach.call(tr.children,function(td,i){ if(hs[i]) td.setAttribute('data-l',hs[i]); });
    });
    t.classList.add('tbl-labelled');
  });
  document.querySelectorAll('.gallery').forEach(function(g){
    var track=g.querySelector('.gallery-track');
    var counter=g.querySelector('.gallery-counter');
    var total=parseInt(g.getAttribute('data-count'),10)||1;
    var badge=counter?(counter.getAttribute('data-label')||''):'';
    if(!track){return;}
    function update(){
      if(!counter||!track.clientWidth){return;}
      var idx=Math.min(total-1,Math.max(0,Math.round(track.scrollLeft/track.clientWidth)));
      counter.textContent=(idx+1)+' / '+total+(badge?' · '+badge:'');
    }
    track.addEventListener('scroll',update,{passive:true});
    g.querySelectorAll('.gallery-nav').forEach(function(btn){
      btn.addEventListener('click',function(e){
        e.stopPropagation();e.preventDefault();
        var dir=btn.classList.contains('next')?1:-1;
        track.scrollBy({left:dir*track.clientWidth,behavior:'smooth'});
      });
    });
  });
  // Feed back-to-top FAB — show after a screenful, scroll up on click.
  var toTop=document.querySelector('.to-top');
  if(toTop){
    var onScroll=function(){ if(window.scrollY>700){toTop.classList.add('show');}else{toTop.classList.remove('show');} };
    window.addEventListener('scroll',onScroll,{passive:true}); onScroll();
    toTop.addEventListener('click',function(){window.scrollTo({top:0,behavior:'smooth'});});
  }
  // Photo lightbox — click any gallery/thumb photo to view it full-screen.
  var lb=document.querySelector('.lightbox');
  if(lb){
    var lbImg=lb.querySelector('.lb-img'), lbCount=lb.querySelector('.lb-counter');
    var srcs=[].slice.call(document.querySelectorAll('.gallery-track img')).map(function(im){return im.getAttribute('src');});
    var idx=0;
    function lbShow(i){ if(!srcs.length){return;} idx=(i+srcs.length)%srcs.length; lbImg.setAttribute('src',srcs[idx]); if(lbCount){lbCount.textContent=(idx+1)+' / '+srcs.length;} }
    function lbOpen(i){ lbShow(i); lb.classList.add('open'); lb.setAttribute('aria-hidden','false'); document.body.style.overflow='hidden'; }
    function lbClose(){ lb.classList.remove('open'); lb.setAttribute('aria-hidden','true'); document.body.style.overflow=''; }
    document.querySelectorAll('.gallery-track img,.thumb-cell img').forEach(function(im){
      im.addEventListener('click',function(){ var i=srcs.indexOf(im.getAttribute('src')); lbOpen(i<0?0:i); });
    });
    lb.querySelector('.lb-close').addEventListener('click',lbClose);
    lb.querySelector('.lb-prev').addEventListener('click',function(e){e.stopPropagation();lbShow(idx-1);});
    lb.querySelector('.lb-next').addEventListener('click',function(e){e.stopPropagation();lbShow(idx+1);});
    lb.addEventListener('click',function(e){ if(e.target===lb){lbClose();} });
    document.addEventListener('keydown',function(e){ if(!lb.classList.contains('open')){return;} if(e.key==='Escape'){lbClose();}else if(e.key==='ArrowLeft'){lbShow(idx-1);}else if(e.key==='ArrowRight'){lbShow(idx+1);} });
  }
})();
`;

// Grade rubric — shown as a tooltip so the A+→C badge isn't unexplained authority.
const GRADE_RUBRIC = "Nota A+ → C: desconto vs. preço justo, ajustado ao risco (dano, fotos) e a importação por legalizar. † = limitada por custo de importação não incluído.";
function gradeBadge(p, cls) {
  const c = p.gcDisplay;
  return `<span class="${cls}" title="${GRADE_RUBRIC}" style="background:${c.bg};color:${c.fg};border:1px solid ${c.br};cursor:help;">${p.gradeDisplayFull}</span>`;
}
export function gradeChip(p) {
  const c = p.gcDisplay;
  return `<span class="grade" title="${GRADE_RUBRIC}" style="background:${c.bg};color:${c.fg};border:1px solid ${c.br};cursor:help;">${p.gradeDisplayFull}</span>`;
}
function riskChip(p) {
  return `<span class="risk" style="background:${p.rk.c.bg};color:${p.rk.c.fg};">${p.rk.label}</span>`;
}
// Amber "imported" inline tag — shown in BOTH lenses (a buyer must see it before
// clicking a fake-cheap import). Empty string when the car isn't flagged.
function importTag(p) {
  if (!p.importFlag) return "";
  const c = GRADE_COLORS.amber;
  const txt = p.importPending ? "🌍 IMPORTADO · ISV?" : "🌍 IMPORTADO";
  return `<span style="display:inline-block;font-family:var(--mono);font-weight:700;`
    + `font-size:10px;padding:3px 7px;border-radius:6px;margin-top:7px;`
    + `background:${c.bg};color:${c.fg};border:1px solid ${c.br};">${txt}</span>`;
}

// Net-of-ISV honesty line: the headline saving/margin on a not-yet-legalised
// import overstates the real margin (it ignores the ISV the banner warns about).
// Net it explicitly — with the computed € when we have it, qualitatively otherwise.
// `base` = the gross figure being netted (buyer: poupas; reseller: margin).
const PRICE_GAPS = {
  loan: { short: "falta o crédito", lbl: "sem o crédito",
          text: () => "Quem compra fica também com um crédito por pagar. Pergunta quanto falta e soma esse valor antes de comparar com o intervalo justo." },
  vat: { short: "falta o IVA", lbl: "sem IVA",
         text: price => `Ao preço pedido soma-se o IVA. A 23%, o total fica em cerca de ${fmtEur(Math.round(price * 1.23))}.` },
  tradein: { short: "só com retoma", lbl: "só com retoma",
             text: () => "Este preço só vale para quem entrega um carro em troca. Pergunta o preço sem retoma antes de comparar com o intervalo justo." },
  financing: { short: "só com financiamento", lbl: "só com financiamento",
               text: () => "Este preço só vale para quem compra com financiamento. Pergunta o preço a pronto antes de comparar com o intervalo justo." },
  battery: { short: "falta o aluguer da bateria", lbl: "bateria alugada",
             text: () => "A bateria é alugada, por isso ao preço do carro soma-se uma mensalidade. Pergunta o valor antes de comparar com o intervalo justo." },
  listed: { short: "o vendedor pede mais", lbl: "preço maior no texto", tag: "PREÇO DIFERENTE NO TEXTO",
            text: () => "O preço indicado no anúncio não é o que o vendedor pede no texto. Confirma o valor com ele antes de comparar com o intervalo justo." },
};

export function priceGap(rec) {
  if (!rec || !rec.pc) return null;
  return PRICE_GAPS[rec.pc] || {
    short: "há mais a pagar", lbl: "preço incompleto",
    text: () => "O preço pedido não é tudo o que se paga. Confirma o total com o vendedor antes de comparar com o intervalo justo.",
  };
}

const TEXT_MISMATCHES = {
  mileage: { tag: "KM DIFERENTES NO TEXTO", short: "o texto indica mais km", lbl: "outros km no texto",
             text: rec => `Na ficha do anúncio estão ${fmtKm(rec.km)}, e foi com esses que calculámos o intervalo justo. Se o texto estiver certo, o carro vale menos. Confirma os quilómetros com o vendedor.` },
  year: { tag: "ANO DIFERENTE NO TEXTO", short: "o texto indica um ano anterior", lbl: "outro ano no texto",
          text: rec => `Na ficha do anúncio está o ano ${rec.y}, e foi com esse que calculámos o intervalo justo. Se o texto estiver certo, o carro é mais antigo e vale menos. Confirma o ano no documento do carro.` },
  car: { tag: "OUTRO CARRO NO TEXTO", short: "o intervalo justo não se aplica", lbl: "outro carro no texto",
         text: () => "O texto descreve um carro diferente do que está na ficha do anúncio, por isso o intervalo justo acima não se aplica. Confirma com o vendedor que carro está à venda." },
};

export function textMismatch(rec) {
  return (rec && Object.hasOwn(TEXT_MISMATCHES, rec.xc || "") && TEXT_MISMATCHES[rec.xc]) || null;
}

function netIsvNote(p, base) {
  if (!p.importPending) return "";
  const a = GRADE_COLORS.amber, red = GRADE_COLORS.red;
  if (p.isvEur != null && base != null) {
    const real = Math.round(base - p.isvEur);
    const neg = real <= 0;
    const realStr = (neg ? "−" : "+") + fmtEur(Math.abs(real));
    return `<div style="font-size:12px;color:${neg ? red.fg : a.fg};margin-top:8px;line-height:1.5;">`
      + `Após o ISV estimado (~${fmtEur(p.isvEur)}), a margem real fica em <b>${realStr}</b>`
      + `${neg ? " — a poupança aparente desaparece com o imposto." : "."}</div>`;
  }
  return `<div style="font-size:12px;color:${a.fg};margin-top:8px;line-height:1.5;">`
    + `⚠️ É a poupança <b>antes de legalizar</b> — falta somar o ISV (vários milhares €), por isso a margem real será menor.</div>`;
}

function importFactLine(p) {
  const base = p.importLegalized
    ? "O anúncio indica legalização concluída, por isso o ISV já está pago. "
    : "Nada no anúncio indica matrícula estrangeira, por isso o imposto de importação terá sido pago por um dono anterior. ";
  return base
    + `Medimos o que estes carros fazem no mercado: fecham ao mesmo preço que um nacional do mesmo modelo e ano, e demoram um pouco mais a vender (<a href="/pt/metodologia" style="color:inherit;">como medimos</a>). `
    + "Confirma a documentação e o histórico antes de fechar.";
}

// Photo block for a tile/card — real cover photo, else striped brand placeholder.
export function thumbBlock(p, h, labelSize, eager = false) {
  if (p.cover) {
    // eager+high-priority for above-the-fold LCP images (landing featured card);
    // lazy everywhere else (grid tiles, model-page live deals).
    const load = eager ? `loading="eager" fetchpriority="high"` : `loading="lazy"`;
    return `<img ${load} src="${escapeHtml(p.cover)}" alt="${escapeHtml(p.name)}">`;
  }
  return `<div class="striped" style="position:absolute;inset:0;"><span class="striped-label" style="font-size:${labelSize}px;">${escapeHtml(p.make)}</span></div>`;
}

// ── Analytics ─────────────────────────────────────────────────────────────────

// Measurement ID приходит из wrangler.toml [vars] и ставится один раз за
// запуск изолята: значение постоянно для деплоя, поэтому модульная переменная
// безопаснее, чем протаскивать env через одиннадцать вызовов layout().
// Пусто = аналитика полностью выключена, ни одного запроса наружу.
let GA4_MEASUREMENT_ID = "";

export function setAnalyticsId(id) {
  GA4_MEASUREMENT_ID = (id || "").trim();
}

// Аудитория продукта в Португалии, то есть в ЕЭЗ, поэтому Consent Mode v2
// объявляется ДО загрузки gtag и по умолчанию запрещает и аналитическое, и
// рекламное хранилище. В этом состоянии GA4 шлёт обезличенные пинги без кук:
// измерение работает, согласия не требуется. Баннер согласия, когда он
// появится, должен звать gtag('consent','update',{...}) - трогать этот код не
// придётся.
function analyticsSnippet() {
  if (!GA4_MEASUREMENT_ID) return "";
  const id = escapeHtml(GA4_MEASUREMENT_ID);
  // Сохранённое согласие применяется сразу после default и до конца загрузки
  // gtag, поэтому у согласившегося измерение полноценное с первого хита.
  return `<script>
window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}
gtag('consent','default',{ad_storage:'denied',ad_user_data:'denied',ad_personalization:'denied',analytics_storage:'denied',wait_for_update:500});
try{if(localStorage.getItem('fc_consent')==='granted'){gtag('consent','update',{analytics_storage:'granted'});}}catch(e){}
gtag('js',new Date());
</script>
<script>(function(){
  const config = {anonymize_ip: true};
  let consent = null;
  try {
    consent = localStorage.getItem('fc_consent');
    const internal = /[?&]fc_internal=([01])(?:&|#|$)/.exec(location.search);
    if (internal) {
      if (internal[1] === '1') localStorage.setItem('fc_internal', '1');
      else localStorage.removeItem('fc_internal');
    }
    if (localStorage.getItem('fc_internal') === '1') config.traffic_type = 'internal';
  } catch (e) {}

  const entrySource = 'fc_entry_source';
  const chatgpt = 'chatgpt.com';
  const clickIds = ['gclid', 'dclid', 'gbraid', 'wbraid', 'msclkid', 'fbclid'];
  const hasCampaign = params => Array.from(params.keys()).some(key => key.startsWith('utm_') || clickIds.includes(key));
  const page = new URL(location.href);
  const taggedEntry = page.searchParams.get('utm_source') === chatgpt;
  const previous = document.referrer && new URL(document.referrer);
  const sameOriginReferrer = previous && previous.origin === page.origin;
  const taggedReferrer = sameOriginReferrer && previous.searchParams.get('utm_source') === chatgpt;
  const carriedReferrer = sameOriginReferrer && !hasCampaign(previous.searchParams)
    && previous.searchParams.get(entrySource) === chatgpt;
  let awaitingConsentForCampaign = consent === null && !hasCampaign(page.searchParams)
    && (page.searchParams.get(entrySource) === chatgpt || Boolean(taggedReferrer || carriedReferrer));
  let carryChatgpt = awaitingConsentForCampaign || (consent === null && taggedEntry);
  if (awaitingConsentForCampaign) {
    config.campaign_source = chatgpt;
    config.campaign_medium = (taggedReferrer && previous.searchParams.get('utm_medium')) || 'ai-assistant';
  }

  // До выбора передаём только название источника во внутренних переходах.
  if (carryChatgpt) {
    const carryOnLink = event => {
      const link = event.target.closest?.('a[href]');
      const originalHref = link?.getAttribute('href');
      if (!carryChatgpt || !originalHref || originalHref.startsWith('#') || link.hasAttribute('download')) return;
      const destination = new URL(link.href);
      if (destination.origin !== page.origin || hasCampaign(destination.searchParams)) return;
      destination.searchParams.set(entrySource, chatgpt);
      link.href = destination.href;
      setTimeout(() => link.setAttribute('href', originalHref), 0);
    };
    document.addEventListener('click', carryOnLink, true);
    document.addEventListener('auxclick', carryOnLink, true);
    document.addEventListener('formdata', event => {
      const form = event.target;
      if (!carryChatgpt || form.method !== 'get') return;
      const destination = new URL(form.action);
      if (destination.origin === page.origin && !hasCampaign(destination.searchParams) && !hasCampaign(event.formData)) {
        event.formData.set(entrySource, chatgpt);
      }
    }, true);
  }

  // Сохраняем исходный метод до загрузки Google-тега: очистка метки относится к тому же просмотру.
  const replaceUrl = history.replaceState.bind(history);
  const clearEntrySource = () => {
    const current = new URL(location.href);
    if (!current.searchParams.has(entrySource)) return;
    current.searchParams.delete(entrySource);
    replaceUrl(history.state, '', current.href);
  };
  if (!awaitingConsentForCampaign) clearEntrySource();

  const configureAnalytics = () => gtag('config', '${id}', config);
  // Для восстановленного источника запускаем измерение после согласия.
  window.fcUpdateAnalyticsConsent = function(value) {
    carryChatgpt = false;
    clearEntrySource();
    gtag('consent', 'update', {analytics_storage: value});
    if (value === 'granted' && awaitingConsentForCampaign) {
      awaitingConsentForCampaign = false;
      configureAnalytics();
    }
    window.dispatchEvent(new CustomEvent('fc:analytics-consent', {detail: value}));
  };
  if (!awaitingConsentForCampaign) configureAnalytics();
})();</script>
<script async src="https://www.googletagmanager.com/gtag/js?id=${id}"></script>`;
}

// Баннер согласия. Отказ такой же простой, как согласие - это требование, а не
// вежливость. Скрыт, если выбор уже сделан. Своих кук у сайта больше нет,
// поэтому речь идёт только про аналитику.
function consentBanner() {
  if (!GA4_MEASUREMENT_ID) return "";
  return `<div id="fc-consent" hidden class="fc-consent">
  <div class="fc-consent-text">Usamos estatísticas anónimas para saber que páginas ajudam.
    Sem elas o site funciona igual. <a href="/pt/privacidade">Privacidade</a></div>
  <div class="fc-consent-btns">
    <button type="button" data-consent="denied" class="fc-consent-no">Recusar</button>
    <button type="button" data-consent="granted" class="fc-consent-yes">Aceitar</button>
  </div>
</div>
<script>(function(){var box=document.getElementById('fc-consent');if(!box)return;
var saved=null;try{saved=localStorage.getItem('fc_consent');}catch(e){}
if(saved===null)box.hidden=false;
box.addEventListener('click',function(ev){var b=ev.target.closest('[data-consent]');if(!b)return;
var v=b.getAttribute('data-consent');try{localStorage.setItem('fc_consent',v);}catch(e){}
if(window.fcUpdateAnalyticsConsent)window.fcUpdateAnalyticsConsent(v);
box.hidden=true;});})();</script>`;
}

// Событие GA4. Пусто, когда аналитика выключена, поэтому вызов безопасно
// вставлять в любой шаблон. Значения прогоняются через JSON.stringify: они
// попадают внутрь <script>, где escapeHtml не защищает.
export function analyticsEvent(name, params = {}) {
  if (!GA4_MEASUREMENT_ID) return "";
  const payload = JSON.stringify(params).replace(/</g, "\\u003c");
  return `<script>if(typeof gtag==='function')gtag('event',${JSON.stringify(name)},${payload});</script>`;
}

export function priceFork({ name, slug, year = null, n, fl, fh, lq = null,
                            sellDays = null, age = null, hasVender = false }) {
  const yr = year ? ` de ${year}` : "";
  const q = s => encodeURIComponent(s);
  const sellHref = hasVender
    ? `/pt/vender/${q(slug)}#vender`
    : `/pt/avaliar?modelo=${q(slug)}${year ? `&ano=${year}` : ""}#vender`;
  const buyHref = `/pt/avaliar?modelo=${q(slug)}${year ? `&ano=${year}` : ""}`;
  const pct = x => Math.round(x * 100);
  const dec = x => (x * 100).toFixed(1).replace(".", ",");

  const band = (lq && age != null && Array.isArray(lq.ab))
    ? lq.ab.find(b => {
        const m = /^(\d+)(?:-(\d+))?(\+)?$/.exec(b.k || "");
        if (!m) return false;
        const lo = +m[1], hi = m[2] ? +m[2] : (m[3] ? Infinity : lo);
        return age >= lo && age <= hi;
      })
    : null;
  let speed = "";
  if (band && band.s30 != null)
    speed = `Entre os que têm ${escapeHtml(band.lbl.toLowerCase())}, <b>${pct(band.s30)} em cada 100</b> são retirados pelo vendedor no primeiro mês.`;
  else if (lq && lq.s30 != null)
    speed = `<b>${pct(lq.s30)} em cada 100</b> anúncios deste modelo são retirados pelo vendedor no primeiro mês${lq.md != null ? `, metade em ${lq.md} dias` : ""}.`;
  else if (sellDays != null)
    speed = `Um ${name} sai do OLX em <b>~${sellDays} dias</b>.`;

  const haggle = (lq && lq.cu != null)
    ? `<b>${pct(lq.cu)} em cada 100</b> vendedores deste modelo acabaram por baixar o preço${lq.cp != null ? `, em mediana ${dec(lq.cp)}%` : ""}.`
    : "";

  const card = (eyebrow, title, lines, href, btn, cls, ev) => `
      <div style="flex:1 1 262px;border:1px solid #E8E6E1;border-radius:16px;background:#fff;padding:17px 18px 18px;">
        <div class="mono" style="font-size:10.5px;letter-spacing:0.08em;color:#8A8F98;margin-bottom:8px;">${eyebrow}</div>
        <div style="font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:16px;color:#16181D;line-height:1.25;margin-bottom:7px;">${title}</div>
        <p style="font-size:13.5px;color:#5B606B;line-height:1.5;margin:0 0 15px;">${lines.filter(Boolean).join(" ")}</p>
        <a class="${cls}" href="${href}" style="display:inline-block;font-size:14px;padding:11px 18px;"${analyticsClick(ev, { modelo: slug, ano: year ? String(year) : "" })}>${btn}&nbsp;&nbsp;→</a>
      </div>`;

  return `
    <section class="section" style="padding:20px 22px 0;max-width:680px;margin:0 auto;">
      <div style="display:flex;flex-wrap:wrap;gap:12px;">
        ${card("VOU COMPRAR", "Tens um anúncio à vista?",
               [`Cola o link e dizemos onde cai entre os ${n} anúncios${yr}.`, haggle],
               buyHref, "Avaliar esse anúncio", "btn-dark", "fork_comprar")}
        ${card("VOU VENDER", `Tens um ${name}${yr} para vender?`,
               [`Metade pede entre ${fmtEur(fl)} e ${fmtEur(fh)}.`, speed],
               sellHref, "Ver quanto pedir", "btn-bright", "fork_vender")}
      </div>
    </section>`;
}

function analyticsCall(name, params = {}) {
  if (!GA4_MEASUREMENT_ID) return "";
  const attr = v => JSON.stringify(v).replace(/</g, "\\u003c").replace(/"/g, "&quot;");
  return `if(window.gtag)gtag('event',${attr(name)},${attr(params)})`;
}

export function analyticsClick(name, params = {}) {
  const call = analyticsCall(name, params);
  return call ? ` onclick="${call}"` : "";
}

const MONTH_ABBR_PT = ["jan", "fev", "mar", "abr", "mai", "jun",
  "jul", "ago", "set", "out", "nov", "dez"];

export function monthTag(builtAt) {
  const m = /^(\d{4})-(\d{2})/.exec(builtAt || "");
  if (!m || +m[2] < 1 || +m[2] > 12) return "";
  return `${MONTH_ABBR_PT[+m[2] - 1]}/${m[1]}`;
}

function pagePath(canonical, origin) {
  if (!canonical || !origin) return null;
  if (canonical !== origin && !canonical.startsWith(`${origin}/`)) return null;
  return canonical.slice(origin.length) || "/";
}

function alternateLinks(L, canonical, origin) {
  const path = pagePath(canonical, origin);
  if (path === null) return [];
  const alts = alternatePaths(L || "pt", path);
  if (!alts.length) return [];
  const out = alts.map(a =>
    `<link rel="alternate" hreflang="${escapeHtml(a.lang)}" href="${escapeHtml(origin + a.path)}">`);
  const fallback = alts.find(a => a.code === "pt");
  if (fallback) {
    out.push(`<link rel="alternate" hreflang="x-default" href="${escapeHtml(origin + fallback.path)}">`);
  }
  return out;
}

// ── Shell ─────────────────────────────────────────────────────────────────────
export function layout({ title, body, zone, nav, depositCount, index = false, description = null,
                 canonical = null, jsonLd = null, host = null, image = null, type = "website",
                 ogUrl: ogUrlOverride = null, altJson = null, locale = null, googleIndex = null }) {
  const L = locale || null;
  const navItem = (key, label, href) =>
    `<a href="${href}" class="${nav === key ? "active" : ""}">${label}</a>`;
  // Public valuation pages are indexable (SEO). Everything else is noindex but
  // still "follow" — ephemeral /pt/car and /avaliar-result pages link to the stable
  // /pt/preco and /pt/mercado pages, and follow keeps that link equity flowing.
  const robots = index ? "index,follow" : "noindex,follow";
  const origin = host ? `https://${host}` : null;
  const googleCore = googleIndex != null ? googleIndex : googleCorePath(pagePath(canonical, origin));
  const googlebot = index && googleCoreEnabled() && !googleCore
    ? `\n<meta name="googlebot" content="noindex,follow">` : "";

  // Open Graph + Twitter cards — the growth channel is organic sharing in
  // Facebook groups, Telegram, Reddit, WhatsApp; a link with no preview card
  // gets a fraction of the clicks. Emitted whenever we know the host (all public
  // pages thread it in). og:image falls back to the branded 1200×630 card;
  // /pt/car passes its real cover photo (raster, absolute) instead.
  // og:url must identify THIS page. Falling back to the origin root made every
  // shared /pt/car link report the homepage, so Facebook and Telegram attributed
  // the share to "/" instead of the car. Noindex pages have no canonical, hence
  // the explicit override.
  const ogUrl = ogUrlOverride || canonical || (origin ? `${origin}${L ? (L.prefix || "/") : "/pt"}` : null);
  const ogImage = image || (origin ? `${origin}/og-default.png` : null);
  const usingDefaultImage = !image; // only the default card is known 1200×630
  const social = origin ? [
    `<meta property="og:site_name" content="Carsbuyer">`,
    `<meta property="og:locale" content="${L ? escapeHtml(L.ogLocale) : "pt_PT"}">`,
    `<meta property="og:type" content="${escapeHtml(type)}">`,
    `<meta property="og:title" content="${escapeHtml(title)}">`,
    description ? `<meta property="og:description" content="${escapeHtml(description)}">` : "",
    ogUrl ? `<meta property="og:url" content="${escapeHtml(ogUrl)}">` : "",
    ogImage ? `<meta property="og:image" content="${escapeHtml(ogImage)}">` : "",
    (ogImage && usingDefaultImage) ? `<meta property="og:image:width" content="1200">` : "",
    (ogImage && usingDefaultImage) ? `<meta property="og:image:height" content="630">` : "",
    ogImage ? `<meta property="og:image:alt" content="${escapeHtml(title)}">` : "",
    `<meta name="twitter:card" content="summary_large_image">`,
    `<meta name="twitter:title" content="${escapeHtml(title)}">`,
    description ? `<meta name="twitter:description" content="${escapeHtml(description)}">` : "",
    ogImage ? `<meta name="twitter:image" content="${escapeHtml(ogImage)}">` : "",
  ] : [];

  const head = [
    description ? `<meta name="description" content="${escapeHtml(description)}">` : "",
    canonical ? `<link rel="canonical" href="${escapeHtml(canonical)}">` : "",
    ...alternateLinks(L, canonical, origin),
    ...social,
    // jsonLd is our own data (no user input); JSON.stringify already escapes it,
    // and we additionally close-tag-escape to be safe inside <script>.
    jsonLd ? `<script type="application/ld+json">${JSON.stringify(jsonLd).replace(/</g, "\\u003c")}</script>` : "",
    // Machine-readable twin of this page. An agent that finds the HTML can take
    // the numbers without parsing our markup, and the link is what tells it the
    // endpoint exists — a JSON route nobody can discover gets used by nobody.
    altJson ? `<link rel="alternate" type="application/json" href="${escapeHtml(altJson)}" title="${L ? escapeHtml(t(L, "footer.altJson")) : "Dados desta página em JSON"}">` : "",
  ].filter(Boolean).join("\n");

  // Keep the SERP title under ~60 chars: append the brand suffix only when it
  // still fits, so keyword-led titles aren't truncated by " · Flipper Club".
  const suffix = " · Carsbuyer";
  const fullTitle = (title.length + suffix.length <= 60) ? title + suffix : title;
  const switcher = languageSwitcher(L);
  const switcherLine = switcher ? `\n    ${switcher}` : "";
  const banner = L ? consentBannerL(L, Boolean(GA4_MEASUREMENT_ID)) : consentBanner();
  const geo = geoBannerL(L, pagePath(canonical, origin));
  const src = L ? L.source.name : null;
  const header = L ? `<header class="fc-header">
  <div class="fc-header-in">
    <a class="fc-brand" href="${ihref(L, "landing")}">
      <div class="fc-logo">€</div>
      <span class="fc-word">Carsbuyer</span>
    </a>
    <nav class="fc-nav">
      ${navItem("feed", t(L, "nav.mercado"), ihref(L, "mercado"))}
      ${navItem("precos", t(L, "nav.hub"), ihref(L, "hub"))}
      ${navItem("avaliar", t(L, "nav.avaliar"), ihref(L, "avaliar"))}
      ${navItem("landing", t(L, "nav.landing"), ihref(L, "landing"))}
    </nav>
    <div class="fc-right">
      <a class="fc-cta-dark" href="${ihref(L, "mercado")}">${t(L, "nav.cta")}</a>
    </div>
  </div>
</header>` : `<header class="fc-header">
  <div class="fc-header-in">
    <a class="fc-brand" href="/pt">
      <div class="fc-logo">€</div>
      <span class="fc-word">Carsbuyer</span>
    </a>
    <nav class="fc-nav">
      ${navItem("feed", "Mercado", "/pt/mercado")}
      ${navItem("precos", "Preços", "/pt/precos")}
      ${navItem("avaliar", "Avaliar", "/pt/avaliar")}
      ${navItem("landing", "Como funciona", "/pt")}
    </nav>
    <div class="fc-right">
      <a class="fc-cta-dark" href="/pt/mercado">Ver mercado</a>
    </div>
  </div>
</header>`;
  const link = (to, label) => `<a href="${ihref(L, to)}" style="color:#5B606B;">${label}</a>`;
  const extraLinks = L
    ? navExtras(L).map(e => `&nbsp;· ${link(e.routeKey, t(L, e.labelKey))}`).join("")
    : "";
  const footer = L ? `<footer class="footer">
  <div class="footer-in">
    <span class="mono">${t(L, "footer.disclaimer", { source: src })}</span>
    <span class="mono">${link("hub", t(L, "footer.hub"))}&nbsp;· ${link("avaliar", t(L, "footer.avaliar"))}&nbsp;· ${link("mercado", t(L, "footer.mercado"))}${extraLinks}</span>
    <span class="mono">${link("metodologia", t(L, "footer.metodologia"))}&nbsp;· ${link("sobre", t(L, "footer.sobre"))}&nbsp;· ${link("privacidade", t(L, "footer.privacidade"))}&nbsp;· ${escapeHtml(L.countryName)}&nbsp;${L.flag}</span>${switcherLine}
  </div>
</footer>` : `<footer class="footer">
  <div class="footer-in">
    <span class="mono">AVALIAÇÃO INDEPENDENTE&nbsp;· dados de anúncios públicos do OLX e do Standvirtual&nbsp;· estimativas indicativas, não vinculativas&nbsp;· não somos stand</span>
    <span class="mono"><a href="/pt/precos" style="color:#5B606B;">Preços por modelo</a>&nbsp;· <a href="/pt/depreciacao" style="color:#5B606B;">Desvalorização</a>&nbsp;· <a href="/pt/comparar" style="color:#5B606B;">Comparar</a>&nbsp;· <a href="/pt/liquidez" style="color:#5B606B;">Tempo de venda</a>&nbsp;· <a href="/pt/mercado/indice" style="color:#5B606B;">Índice de mercado</a>&nbsp;· <a href="/pt/avaliar" style="color:#5B606B;">Quanto vale o meu carro</a>&nbsp;· <a href="/pt/vender" style="color:#5B606B;">Vender o meu carro</a>&nbsp;· <a href="/pt/guias" style="color:#5B606B;">Guias para vender</a></span>
    <span class="mono"><a href="/pt/metodologia" style="color:#5B606B;">Metodologia</a>&nbsp;· <a href="/pt/sobre" style="color:#5B606B;">Quem somos</a>&nbsp;· <a href="/pt/isv" style="color:#5B606B;">Simulador ISV</a>&nbsp;· <a href="/pt/valor-venal" style="color:#5B606B;">Valor venal numa data</a>&nbsp;· <a href="/pt/carros-usados-2026" style="color:#5B606B;">Carros usados em 2026</a>&nbsp;· <a href="/pt/relatorio-valor-venal" style="color:#5B606B;">Relatório para perda total</a>&nbsp;· <a href="/pt/importar" style="color:#5B606B;">Importar da Alemanha</a>&nbsp;· <a href="/pt/privacidade" style="color:#5B606B;">Privacidade</a>&nbsp;· Portugal&nbsp;🇵🇹</span>${switcherLine}
  </div>
</footer>`;
  return `<!doctype html>
<html lang="${L ? escapeHtml(L.lang) : "pt-PT"}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="${robots}">${googlebot}
<meta name="theme-color" content="#177A47">
<link rel="icon" href="/favicon.ico" sizes="48x48 32x32 16x16">
<link rel="icon" type="image/png" href="/icon-96.png" sizes="96x96">
<link rel="icon" type="image/png" href="/icon-192.png" sizes="192x192">
<link rel="apple-touch-icon" href="/apple-touch-icon.png" sizes="180x180">
<title>${escapeHtml(fullTitle)}</title>
${head}
${analyticsSnippet()}
${FONT_LINKS}
<style>${CSS}</style>
</head>
<body>
${banner}
${header}
${geo}
<main>${body}</main>
${footer}
<script>${PAGE_SCRIPT}</script>
</body></html>`;
}

// ── Landing (/pt) ─────────────────────────────────────────────────────────────
export function renderLanding({ stats, featured, depositCount, host, corpus = null }) {
  const f = featured ? present(featured) : null;
  const featureCard = f ? `
    <div class="feature-wrap">
      <div class="feature-lead"><span class="e-dot" style="background:#177A47;"></span>Destaque de hoje</div>
      <a class="feature-card" href="/pt/car?olx_id=${encodeURIComponent(featured.olx_id)}">
        <div class="thumb" style="position:relative;height:200px;">
          ${thumbBlock(f, 200, 34, true)}
          ${gradeChip(f)}
          ${riskChip(f)}
        </div>
        <div style="padding:18px;">
          <div class="disp" style="font-weight:600;font-size:17px;letter-spacing:-0.01em;">${escapeHtml(f.name)}</div>
          <div class="mono" style="font-size:12px;color:#8A8F98;margin-top:4px;">${f.subHtml}</div>
          ${importTag(f)}
          <div class="price-row">
            <div><div style="font-size:11px;color:#8A8F98;">Pedido</div><div class="mono" style="font-weight:700;font-size:24px;letter-spacing:-0.02em;">${f.priceStr}</div></div>
            <div style="margin-bottom:3px;"><span class="fair-strike">${f.fairStr}</span></div>
            <span class="profit-pill" style="font-size:14px;padding:5px 10px;">${f.saving != null ? "poupas " + fmtEur(f.saving) : f.profitStr}</span>
          </div>
          <div class="btn-outline" style="width:100%;margin-top:16px;font-size:14px;padding:11px;background:#FAFAF8;text-align:center;">Ver análise completa</div>
        </div>
      </a>
    </div>` : "";

  const steps = [
    { n: "01", t: "Varremos o OLX", d: "Milhares de anúncios de carros em Portugal, recolhidos e atualizados ao longo do dia." },
    { n: "02", t: "Calculamos o preço justo", d: "Cada carro é comparado com anúncios semelhantes para estimar a mediana de mercado." },
    { n: "03", t: "Avisamos-te dos riscos", d: "Importação por legalizar (ISV em falta), indícios de dano nas fotos, e há quanto tempo o carro está parado. Cada carro leva uma nota de A+ a C." },
    { n: "04", t: "Compras com confiança", d: "Vais ao anúncio com o preço justo, o histórico de descidas e os riscos já na mão." },
  ];

  const corpusLine = (corpus && corpus.listings)
    ? ` · ${fmtNum(corpus.listings)} ANÚNCIOS AVALIADOS`
    : "";
  const body = `
    <section class="hero">
      <div class="hero-grid">
        <div class="hero-copy">
          <div class="eyebrow"><span class="e-dot"></span><span class="mono">OLX E STANDVIRTUAL · AVALIAÇÃO INDEPENDENTE${corpusLine}</span></div>
          <h1 class="hero-title">Antes de comprares, sabe quanto vale mesmo.</h1>
          <p class="lede">Cola o link de qualquer anúncio e dizemos-te o preço justo de mercado — e o que o vendedor não te conta: importação por legalizar, indícios de dano, quantas vezes já baixou o preço e há quanto tempo está à espera. Não pagues a mais.</p>
          <form action="/pt/avaliar" method="get" class="hero-actions" style="gap:10px;flex-wrap:wrap;">
            <input name="q" placeholder="Cola o link OLX ou StandVirtual" autocomplete="off" aria-label="Link do anúncio"
              style="flex:1 1 300px;min-width:210px;padding:14px 16px;border:1px solid #E2DFD8;border-radius:12px;font-family:'Hanken Grotesk',sans-serif;font-size:15px;background:#fff;color:#16181D;">
            <button type="submit" class="btn-dark" style="font-size:15px;padding:14px 24px;">Avaliar&nbsp;&nbsp;→</button>
          </form>
          <div class="note" style="margin-top:10px;">Grátis, sem registo · também funciona sem anúncio: <a href="/pt/avaliar#escolher" style="color:#177A47;font-weight:600;">escolhe o modelo e o ano</a></div>
          <div style="margin-top:24px;">
            <div class="mono" style="font-size:12px;color:#8A8F98;margin-bottom:9px;">Ou vê o que já avaliámos</div>
            <div class="chips">
              ${stats.deals ? `<a class="chip active" href="/pt/mercado">${stats.deals} abaixo do preço justo</a>` : ""}
              <a class="chip" href="/pt/precos">Preços por modelo</a>
              <a class="chip" href="/pt/vender">Vou vender o meu carro</a>
            </div>
          </div>
          <div class="hero-stats">
            <div><div class="stat-num">${corpus && corpus.listings ? fmtNum(corpus.listings) : "—"}</div><div class="stat-cap">anúncios acompanhados</div></div>
            <div class="stat-div"></div>
            <div><div class="stat-num green">${corpus && corpus.models ? fmtNum(corpus.models) : "—"}</div><div class="stat-cap">modelos com preço próprio</div></div>
            <div class="stat-div"></div>
            <div><div class="stat-num">0 €</div><div class="stat-cap">sem registo, sem comissão</div></div>
          </div>
        </div>
        ${featureCard}
      </div>
    </section>

    <section class="section" style="padding:40px 22px 30px;">
      <div class="sec-label">COMO FUNCIONA</div>
      <div class="steps">
        ${steps.map(s => `<div class="step-card"><div class="step-n">${s.n}</div><div class="step-t">${s.t}</div><div class="step-d">${escapeHtml(s.d)}</div></div>`).join("")}
      </div>
    </section>

    <section class="section" style="padding:8px 22px 0;">
      <div class="cta-banner" style="background:#fff;border:1px solid #E8E6E1;">
        <div style="flex:1 1 360px;">
          <h2 style="color:#16181D;">Vais vender o teu carro?</h2>
          <p style="color:#5B606B;">Diz-nos o modelo e o ano e fazemos-te uma avaliação independente — para saberes por quanto anunciar sem deixar dinheiro em cima da mesa.</p>
        </div>
        <a class="btn-dark" href="/pt/avaliar" style="font-size:15px;padding:14px 26px;">Avaliar o meu carro&nbsp;&nbsp;→</a>
      </div>
      <p class="note" style="margin-top:16px;">Recebeste uma proposta por perda total? <a href="/pt/valor-venal" style="color:#177A47;font-weight:600;"${analyticsClick("valor_cta", { click_source: "home", market: "pt" })}>Vê que carros iguais estavam à venda no dia do acidente</a>, <a href="/pt/guias/perda-total-contestar-valor-venal" style="color:#177A47;font-weight:600;">como contestar o valor venal</a> ou <a href="/pt/relatorio-valor-venal" style="color:#177A47;font-weight:600;"${analyticsClick("report_cta", { click_source: "home", market: "pt" })}>pede o relatório para a seguradora</a>.</p>
    </section>

    <section class="section" style="padding:24px 22px 70px;">
      <div class="cta-banner">
        <div style="flex:1 1 360px;">
          <h2>A independência é o produto.</h2>
          <p>O OLX nunca te vai dizer que o anúncio está caro, nem que aquele preço baixo é de um carro ainda por legalizar. Nós dizemos — e mostramos o que o vendedor não escreve: quantas vezes já baixou o preço e há quanto tempo o carro está à venda.</p>
          <details class="indep-note">
            <summary>Quem nos paga — e porque é que isso não mexe na avaliação</summary>
            <p>A avaliação é grátis e ninguém paga para aparecer melhor avaliado. Para quem recebeu uma proposta por perda total, oferecemos um <a href="/pt/relatorio-valor-venal">relatório pago com comparáveis à data do acidente</a>.${HISTORY_AFFILIATE ? " Também recebemos uma comissão da carVertical quando alguém compra um relatório de histórico por uma ligação nossa." : ""} Um eventual encaminhamento para stands parceiros exige o consentimento expresso do vendedor.</p>
          </details>
        </div>
        <a class="btn-bright" href="/pt/mercado">Ver os carros avaliados&nbsp;&nbsp;→</a>
      </div>
    </section>`;

  const origin = host ? `https://${host}` : "";
  const jsonLd = origin ? {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Organization",
        "@id": `${origin}/#org`,
        "name": "Carsbuyer",
        "url": `${origin}/`,
        "description": "Avaliação independente de carros usados em Portugal a partir de anúncios ativos do OLX.",
        "logo": `${origin}/og-default.png`,
      },
      {
        "@type": "WebSite",
        "@id": `${origin}/#site`,
        "name": "Carsbuyer",
        "url": `${origin}/`,
        "inLanguage": "pt-PT",
        "publisher": { "@id": `${origin}/#org` },
        "potentialAction": {
          "@type": "SearchAction",
          "target": { "@type": "EntryPoint", "urlTemplate": `${origin}/pt/avaliar?q={search_term_string}` },
          "query-input": "required name=search_term_string",
        },
      },
    ],
  } : null;
  return layout({
    title: "Avaliação grátis de carros usados em Portugal",
    description: "Avaliação independente e grátis de carros usados em Portugal a partir de anúncios do OLX: preço justo de mercado, avisos de importação/ISV e carros abaixo do preço. Não pagues a mais.",
    body, zone: "all", nav: "landing", depositCount, index: true,
    host, canonical: origin ? `${origin}/pt` : null, jsonLd,
  });
}

// ── Mercado feed (/pt/mercado) ──────────────────────────────────────────────────
// `view` is the intent lens: "comprar" (default, buyer-first) or "revender"
// (importer/flipper). It only RELABELS the same decision_score-ranked feed —
// never re-sorts or filters — so we never imply a precision the ranking lacks.
export function renderGrid({ deals, zone, sort, view, depositCount,
                             zoneCounts, host, modelLinks = [], builtAt = null,
                             yearLinks = [], contextLinks = [], districtLinks = [],
                             jsonLd = null, feedBuiltAt = null }) {
  const lens = view === "revender" ? "revender" : "comprar";
  const profitLabel = lens === "comprar" ? "💰 Maior poupança" : "💰 Maior margem";
  const tabLabel = s => s === "score" ? "🏆 Melhor aposta" : s === "profit" ? profitLabel : "🆕 Mais recentes";
  const q = extra => `/pt/mercado?zone=${extra.zone ?? zone}&sort=${extra.sort ?? sort}&view=${lens}`;
  const sortChip = s => `<a href="${q({ sort: s })}" class="chip ${sort === s ? "active" : ""}">${tabLabel(s)}</a>`;
  const zoneChip = z => {
    const labels = { all: "Todas", norte: "Norte", centro: "Centro", sul: "Sul" };
    const c = zoneCounts && typeof zoneCounts[z] === "number" ? zoneCounts[z] : null;
    const count = c != null ? ` <span class="chip-count">${c}</span>` : "";
    return `<a href="${q({ zone: z })}" class="chip ${zone === z ? "active" : ""}">${labels[z]}${count}</a>`;
  };
  const lensChip = (v, label) => `<a href="/pt/mercado?zone=${zone}&sort=${sort}&view=${v}" class="chip ${lens === v ? "active" : ""}">${label}</a>`;

  const tiles = deals.map(deal => {
    const p = present(deal);
    const href = `/pt/car?zone=${zone}&view=${lens}&olx_id=${encodeURIComponent(deal.olx_id)}`;
    const photoCount = p.photos.length ? `<span class="photo-count">FOTO 1/${p.photos.length}</span>` : "";
    // Buyer cares "how much under fair" (poupas); reseller cares raw margin
    // (which a flagged import overstates → asterisk + footnote, never a fake cut).
    const pill = lens === "comprar"
      ? `<div class="profit-pill">${p.saving != null ? "poupas " + fmtEur(p.saving) : p.profitStr}</div>`
      : `<div class="profit-pill">${p.profitStr}${p.importPending ? "*" : ""}</div>`;
    const importNote = (lens === "revender" && p.importPending)
      ? `<div style="font-size:10.5px;color:${GRADE_COLORS.amber.fg};margin-top:5px;">* antes do ISV + legalização</div>`
      : "";
    return `<a class="tile" href="${href}">
      <div class="thumb">
        ${thumbBlock(p, 168, 28)}
        ${gradeChip(p)}
        ${riskChip(p)}
        ${photoCount}
      </div>
      <div class="tbody">
        <div class="tile-title">${escapeHtml(p.name)}</div>
        <div class="tile-sub">${p.subHtml}</div>
        ${importTag(p)}
        <div class="price-row">
          <div class="price">${p.priceStr}</div>
          <div class="fair-strike">${p.fairStr}</div>
          ${pill}
        </div>
        <div style="margin-top:14px;">
          <div class="bar-head"><span class="cap">Desconto vs. justo</span><span class="val">${p.discStr}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${p.barW}%;background:${p.gc.fg};"></div></div>
          ${importNote}
        </div>
        <div class="tile-foot">
          <span>${escapeHtml(p.zoneLabel)}</span><span class="sep">·</span><span>${escapeHtml(p.daysLabel)}</span>
          <span class="seller">${escapeHtml(p.sellerType)}</span>
        </div>
      </div>
    </a>`;
  }).join("\n");

  const chipRow = (label, links) => (links && links.length
    ? `<div class="sec-label" style="margin-top:26px;">${label}</div>
      <div class="mchips">${links.slice(0, 24).map(l =>
        `<a class="mchip" href="${l.href}">${escapeHtml(l.name)}</a>`).join("")}</div>`
    : "");

  // Model links for the models in today's feed.
  //
  // Every link on this page used to point at /pt/car?olx_id=… — pages that are
  // noindex by design because the listing disappears when the car sells. So the
  // site's most-updated page passed nothing onward: a crawler saw a wall of
  // dead-end links and a banner. These chips point at the stable /pt/preco pages
  // for the models actually on offer right now, which is both a real crawl path
  // and the next question a visitor has ("is this a good price for a Golf?").
  const modelChips = (modelLinks && modelLinks.length) ? `
    <section class="section" style="padding:34px 0 0;">
      <div class="sec-label">PREÇO DE MERCADO DOS MODELOS COM NEGÓCIOS AGORA</div>
      <div class="mchips">${modelLinks.slice(0, 24).map(m =>
        `<a class="mchip" href="/pt/preco/${encodeURIComponent(m.slug)}">${escapeHtml(m.b)} ${escapeHtml(m.m)} <span class="mut">mediana ${fmtEur(m.fm)}${m.count > 1 ? ` · ${m.count} negócios` : ""}</span></a>`).join("")}</div>
      ${chipRow("O ANO EXATO DESTES CARROS", yearLinks)}
      ${chipRow("QUANTO PERDEM E QUANTO DEMORAM A VENDER", contextLinks)}
      ${chipRow("O MERCADO DOS DISTRITOS COM NEGÓCIOS AGORA", districtLinks)}
      <p style="font-size:13.5px;color:#5B606B;margin:16px 0 0;">
        <a href="/pt/precos" style="color:#177A47;font-weight:600;">Todos os modelos</a> ·
        <a href="/pt/mercado/indice" style="color:#177A47;font-weight:600;">Índice semanal do mercado</a> ·
        <a href="/pt/sobrevalorizados" style="color:#177A47;font-weight:600;">Onde se pede acima do valor justo</a>
      </p>
      ${(feedBuiltAt || builtAt) ? `<p class="mono fc-prov" data-updated="${escapeHtml(String(feedBuiltAt || builtAt).slice(0, 10))}" data-measure="live-deal-feed" data-source="OLX Portugal e Standvirtual">Anúncios ativos recolhidos até ${escapeHtml(String(feedBuiltAt || builtAt).slice(0, 10))}${builtAt && feedBuiltAt && String(builtAt).slice(0, 10) !== String(feedBuiltAt).slice(0, 10) ? `, com os preços de referência de ${escapeHtml(String(builtAt).slice(0, 10))}` : ""} · fonte: OLX Portugal e Standvirtual</p>` : ""}
    </section>` : "";

  const n = deals.length;
  const head = lens === "comprar"
    ? { h1: "Carros abaixo do preço", sub: `Portugal — ${ZONE_LABEL[zone] || zone} · ${n} ${n === 1 ? "carro" : "carros"} a valer mais do que custam` }
    : { h1: "Carros usados com margem de revenda", sub: `Portugal — ${ZONE_LABEL[zone] || zone} · ${n} ${n === 1 ? "carro" : "carros"} com margem de revenda` };

  const body = `
    <div class="feed">
      <div class="feed-head">
        <h1>${head.h1}</h1>
        <p>${head.sub}</p>
      </div>
      <div class="feed-tools">
        <div class="toolbar">
          <div class="chips">${lensChip("comprar", "🛒 Comprar")}${lensChip("revender", "📈 Revender")}</div>
          <div class="chips">${["score", "profit", "newest"].map(sortChip).join("")}</div>
        </div>
        <div class="toolbar">
          <div class="chips">${["all", "norte", "centro", "sul"].map(zoneChip).join("")}</div>
        </div>
      </div>
      <div class="grid">${tiles}</div>
      ${modelChips}
    </div>
    <button type="button" class="to-top" aria-label="Voltar ao topo">↑</button>`;
  const origin = host ? `https://${host}` : "";
  const title = lens === "comprar"
    ? "Carros usados abaixo do preço em Portugal (OLX)"
    : "Carros usados com margem de revenda (OLX Portugal)";
  const description = lens === "comprar"
    ? "Carros usados no OLX Portugal abaixo do preço justo de mercado, com desconto, lucro estimado e nota de risco de A+ a C. Avaliação independente, atualizada ao longo do dia."
    : "Carros usados no OLX Portugal com margem de revenda, comparados com o preço justo de mercado e nota de risco. Avaliação independente, atualizada ao longo do dia.";
  return layout({
    title, description, body, zone, nav: "feed", depositCount, index: true,
    // Collapse the zone×sort×view variants onto one indexable URL — the feed is
    // transient and not the SEO target, so folding the params avoids ~24 dupes.
    host, canonical: origin ? `${origin}/pt/mercado` : null, jsonLd,
  });
}

export function photoLabels(loc, name) {
  return {
    title: name,
    alt: n => t(loc, "car.ph_alt", { title: name, n }),
    badge: t(loc, "car.ph_badge"),
    prev: t(loc, "car.ph_prev"),
    next: t(loc, "car.ph_next"),
    dialog: t(loc, "car.ph_dialog"),
    close: t(loc, "car.ph_close"),
    zoom: t(loc, "car.ph_zoom"),
  };
}

export function photoGallery(photos, labels) {
  const esc = v => escapeHtml(String(v == null ? "" : v));
  const shots = photos.map((u, i) =>
    `<img ${i === 0 ? `fetchpriority="high"` : `loading="lazy"`} src="${esc(u)}" alt="${esc(labels.alt(i + 1))}">`).join("");
  return `<div class="gallery ${photos.length === 1 ? "single" : ""}" data-count="${photos.length}">
        <div class="gallery-track">${shots}</div>
        <button type="button" class="gallery-nav prev" aria-label="${esc(labels.prev)}">‹</button>
        <button type="button" class="gallery-nav next" aria-label="${esc(labels.next)}">›</button>
        <div class="gallery-counter" data-label="${esc(labels.badge)}">1 / ${photos.length} · ${esc(labels.badge)}</div>
        <div class="zoom-hint">${esc(labels.zoom)}</div>
      </div>
      <div class="lightbox" role="dialog" aria-modal="true" aria-label="${esc(labels.dialog)}" aria-hidden="true">
        <button type="button" class="lb-close" aria-label="${esc(labels.close)}">×</button>
        <button type="button" class="lb-nav lb-prev" aria-label="${esc(labels.prev)}">‹</button>
        <img class="lb-img" alt="${esc(labels.title)}">
        <button type="button" class="lb-nav lb-next" aria-label="${esc(labels.next)}">›</button>
        <div class="lb-counter"></div>
      </div>`;
}

// Thumbnail strip — up to 5 real photos (only when there's a real gallery).
export function photoThumbs(photos) {
  return photos.length > 1
    ? `<div class="thumbs">${photos.slice(0, 5).map(u => `<div class="thumb-cell"><img loading="lazy" src="${escapeHtml(u)}" alt=""></div>`).join("")}</div>`
    : "";
}

// ── Car detail (/pt/car) ────────────────────────────────────────────────────────
export function renderCarPage({ deal, zone, view, depositCount, modelHref, host, historyUrl = null }) {
  const p = present(deal);
  const lens = view === "revender" ? "revender" : "comprar";
  const photos = p.photos;
  const gallery = photos.length > 0
    ? photoGallery(photos, photoLabels("pt", p.name))
    : `<div class="hero-photo striped"><span class="striped-label" style="font-size:54px;">${escapeHtml(p.make)}</span></div>`;
  const thumbStrip = photoThumbs(photos);

  const portal = /\/\/www\.standvirtual\.com\//.test(deal.url || "") ? "Standvirtual" : "OLX";

  const sigClass = (warn, bad) => bad ? "v bad" : warn ? "v warn" : "v";
  const signals = [
    { k: "Preço pedido", v: p.priceStr },
    { k: "Justo (mediana)", v: p.fairStr },
    { k: "Desconto", v: fmtPct(p.disc) },
    { k: "Lucro estimado", v: p.profitStr },
    { k: "Severidade de dano", v: `${deal.damage_severity ?? 0} / 3`, cls: sigClass(deal.damage_severity >= 1, deal.damage_severity >= 2) },
    { k: "Dano em fotos", v: fmtPct1(deal.photo_damage_p), cls: deal.photo_damage_flagged ? "v bad" : "v" },
    { k: "Origem", v: p.importFlag ? (p.importPending ? "Importado · ISV em falta" : (p.importLegalized ? "Importado (legalizado)" : "Importado")) : "Sem indício de importação", cls: p.importPending ? "v warn" : "v" },
    { k: "Quilometragem", v: fmtKm(deal.mileage_km), cls: sigClass(p.highKm, p.veryHighKm) },
    { k: "Vendedor", v: p.sellerType },
    { k: "Dias no mercado", v: deal.days_on_market != null ? String(deal.days_on_market) : "—" },
    ...(p.sellDays != null ? [{ k: "Tempo de venda", v: `~${p.sellDays}d` }] : []),
  ];
  const sellCaption = p.sellDays != null
    ? `<div style="font-size:12px;color:#8A8F98;margin-top:10px;line-height:1.5;">Carros deste modelo vendem, em mediana, em <b style="color:#16181D;">~${p.sellDays} dias</b> no mercado (${p.sellN} vendas analisadas). Boa referência se o pensas revender — ou para saberes a que ritmo este preço atrai compradores.</div>`
    : "";
  const kmCaption = p.veryHighKm
    ? `<div style="font-size:12px;color:#8A8F98;margin-top:10px;line-height:1.5;">Quilometragem alta para a idade — o preço justo já reflete a média do mercado, mas confirma histórico de manutenção e correia/distribuição na inspeção.</div>`
    : "";

  // Imported-car banner (amber) shown above the verdict when flagged. Two
  // variants; the not-legalized one carries the hedged, price-bucketed ISV range.
  const amber = GRADE_COLORS.amber;
  const importBanner = !p.importFlag ? "" : (p.importPending ? `
            <div class="exclusive" style="background:${amber.bg};border:1px solid ${amber.br};align-items:flex-start;margin-top:16px;">
              <span style="font-size:15px;">⚠️</span>
              <span class="x" style="color:#6B4E12;">
                <b style="color:${amber.fg};">Carro importado — ainda por legalizar.</b>
                ${p.isvEur
                      ? `O preço justo (${p.fairStr}) é de um carro já registado em Portugal. Como este parece ter matrícula estrangeira / por nacionalizar, falta somar o ISV — <b>estimado em ~${fmtEur(p.isvEur)}</b>${deal.co2_g_km ? ` (com base em ${deal.co2_g_km} g/km CO₂ + idade)` : ""}. Estimativa indicativa — confirma na tabela das Finanças.`
                      : `O preço justo (${p.fairStr}) é de um carro já registado em Portugal. Este anúncio parece ter matrícula estrangeira ou estar por nacionalizar, por isso é mais barato: o ISV e a legalização ainda não estão pagos. Conta com vários milhares de euros adicionais.<br><span style="display:block;margin-top:6px;">${p.isvRange || ""}</span>`}
              </span>
            </div>` : `
            <div class="exclusive" style="background:#F4F5F7;border:1px solid #E3E5E9;align-items:flex-start;margin-top:16px;">
              <span style="font-size:15px;">🌍</span>
              <span class="x" style="color:#5B606B;">
                <b style="color:#16181D;">Carro importado${p.importLegalized ? " — já legalizado" : ""}.</b>
                ${importFactLine(p)}
              </span>
            </div>`);

  // Verdict row (uses the real BUY/WATCH verdict; falls back to grade-driven).
  const verdictBuy = (deal.verdict || "").toUpperCase() === "BUY" || (!deal.verdict && (p.grade === "A+" || p.grade === "A"));
  const verdictTag = deal.verdict
    ? (verdictBuy ? "🟢 COMPRAR" : "🟡 OBSERVAR")
    : "🟢 COMPRAR";
  // Buyer lens leads with "how much under fair" (poupas); reseller lens keeps the
  // resale margin but asterisks it when an unpriced import cost is in play.
  const verdictProfit = lens === "comprar"
    ? (p.saving != null ? "poupas " + fmtEur(p.saving) : p.profitStr)
    : `${p.profitStr}${p.importPending ? "*" : ""}`;
  const verdictFootnote = netIsvNote(p, lens === "comprar" ? p.saving : p.profit);

  const originNote = p.importFlag
    ? `<div class="seller-note"><span class="fc-dot"></span><span>${p.importPending
        ? "Carro importado ainda por legalizar — ao preço pedido falta somar o ISV."
        : "Carro importado — pede os documentos e o histórico antes de fechar."}</span></div>`
    : "";
  const module = `
      <div class="seller-mod">
        <div class="seller-head">
          <div class="seller-check">↗</div>
          <div style="flex:1;">
            <div class="t">Anúncio original no ${portal}</div>
            <div class="d">Falas direto com o vendedor — não somos stand</div>
          </div>
        </div>
        <div class="seller-body">
          <div class="contact-label">VENDEDOR</div>
          <div class="contact-card">
            <div class="avatar">${escapeHtml(p.sellerInitial)}</div>
            <div><div class="nm">${escapeHtml(p.sellerType)}</div><div class="meta">Anúncio público no ${portal}</div></div>
          </div>
          <div class="olx-row">
            <a class="olx-btn" href="${escapeHtml(deal.url || "#")}" target="_blank" rel="noopener nofollow"${analyticsClick("olx_open", { click_source: "car", olx_id: String(deal.olx_id || ""), market: "pt" })}>Abrir anúncio no ${portal}&nbsp;&nbsp;↗</a>
          </div>
          ${originNote}
        </div>
      </div>
      ${historyCheckBlock({ url: historyUrl, from: "car", price: deal.price_eur != null ? deal.price_eur : null })}
      ${host && deal.olx_id ? shareRow(p.name + ": pedido " + p.priceStr + ", justo " + p.fairStr + ". Avaliação independente:", "https://" + host + "/pt/car?olx_id=" + encodeURIComponent(deal.olx_id) + "&utm_source=share&utm_medium=social") : ""}`;

  const locBits = [p.loc, p.firstSeenDays != null ? `há ${p.firstSeenDays}d` : null, p.sellerType].filter(Boolean).join(" · ");

  const body = `
    <div class="detail">
      <a class="back" href="/pt/mercado?zone=${escapeHtml(zone)}&view=${lens}">‹&nbsp;&nbsp;Voltar ao mercado</a>
      <div class="detail-grid">
        <div class="dg-gallery">
          ${gallery}
          ${thumbStrip}
        </div>

        <div class="dg-side">
          <div class="side-card">
            <div class="side-head">
              <h1>${escapeHtml(p.name)}</h1>
              ${gradeBadge(p, "grade-badge")}
            </div>
            ${p.gradeDisplay !== p.grade ? `<div style="font-size:11.5px;color:${amber.fg};margin-top:8px;">† nota limitada: custo de importação não incluído</div>` : ""}
            <div class="side-sub">${p.subHtml}</div>
            <div class="side-loc">📍 ${escapeHtml(locBits)}</div>

            <div class="side-prices">
              <div><div class="cap">Preço pedido</div><div class="big">${p.priceStr}</div></div>
              <div class="side-fair"><div class="cap">Justo (mediana)${deal.sample_size != null ? ` · ${deal.sample_size} comp.` : ""}</div><div class="v">${p.fairStr}</div></div>
            </div>

            ${importBanner}

            <div class="verdict-row">
              <span class="verdict-tag">${verdictTag}</span>
              <span class="verdict-disc">${p.discStr}</span>
              <span class="verdict-profit">${verdictProfit}</span>
            </div>
            ${verdictFootnote}

            <div style="margin-top:16px;">
              <div class="gauge-head"><span>${p.fairLowStr}</span><span>intervalo justo de mercado</span><span>${p.fairHighStr}</span></div>
              <div class="gauge-track"><div class="gauge-pin" style="left:${p.gaugePos}%;"></div></div>
            </div>

            ${module}
          </div>
          <div class="side-foot">${deal.sample_size != null ? `Mediana de ${deal.sample_size} anúncios comparáveis (mesmo modelo) em Portugal` : `Avaliação a partir de anúncios comparáveis em Portugal`} · avaliação independente, não somos o vendedor.</div>
          ${modelHref ? `<div style="text-align:center;margin-top:10px;"><a href="${modelHref}" style="font-size:13px;color:#177A47;font-weight:600;">Ver preços de ${escapeHtml(p.make)} ${escapeHtml(deal.model || "")} por ano&nbsp;→</a></div>` : ""}
        </div>

        <div class="dg-extra">
          <div class="panel">
            <div class="panel-title">Sinais de avaliação</div>
            <div class="signals">
              ${signals.map(g => `<div class="signal"><div class="k">${g.k}</div><div class="${g.cls || "v"}">${g.v}</div></div>`).join("")}
            </div>
            ${kmCaption}
            ${sellCaption}
          </div>
          <div class="panel">
            <div class="panel-title">Descrição do vendedor</div>
            <p class="desc">${escapeHtml(deal.description ?? deal.description_excerpt ?? "Sem descrição disponível.")}</p>
          </div>
        </div>
      </div>
    </div>`;

  // noindex,follow: /pt/car backs transient 5-min-rotating listings that vanish
  // (soft-404 risk) and republish the seller's OLX description verbatim
  // (duplicate content). Ranking consolidates on the stable /pt/preco pages; the
  // page stays crawlable so link equity still flows to /pt/preco and /pt/mercado.
  // Share image is the car's own cover photo when present (absolute OLX URL).
  const ogImg = (typeof p.cover === "string" && /^https?:\/\//.test(p.cover)) ? p.cover : null;
  const desc = `${p.name}: pedido ${p.priceStr}, preço justo ${p.fairStr}${p.saving != null ? `, poupas ${fmtEur(p.saving)}` : ""}. Avaliação independente do anúncio no ${portal === "OLX" ? "OLX Portugal" : portal}.`;
  return layout({
    title: p.name, description: desc, body, zone, nav: "feed", depositCount,
    index: false, host, image: ogImg, type: ogImg ? "product" : "website",
    // Normalised: zone/view are display state, not part of the car's identity.
    ogUrl: host ? `https://${host}/pt/car?olx_id=${encodeURIComponent(deal.olx_id)}` : null,
  });
}

// ── Generic info / degraded page ──────────────────────────────────────────────
// Страница приватности. Содержание сверено с кодом: своих кук сайт не ставит,
// аккаунтов нет, из личного хранится только заявка продавца на предложения.
// Если поведение изменится, эту страницу надо править вместе с кодом.
export function renderPrivacy({ depositCount, host, contact = null }) {
  const origin = host ? `https://${host}` : "";
  const to = (contact || "").trim();
  const contactHtml = to
    ? `<a href="mailto:${escapeHtml(to)}">${escapeHtml(to)}</a>`
    : `o contacto indicado em <a href="/pt/sobre">Quem somos</a>`;
  const body = `
    <section class="fc-doc">
      <h1>Privacidade</h1>
      <p>Esta página descreve exatamente o que o Carsbuyer guarda. Está escrita a
      partir do código do site, não de um modelo genérico.</p>

      <h2>O que guardamos sempre</h2>
      <p>Nada que te identifique. O site não põe cookies próprios, não tem contas nem registo, e navegar
      aqui não deixa nenhum identificador teu do nosso lado.</p>

      <h2>Cliques que contamos</h2>
      <p>Contamos os cliques em dois botões: o do relatório de histórico e o de pedir
      proposta a um stand. De cada clique fica a hora, o botão, a página do site de onde
      vieste (sem o que escreveste nela), o país ou a região, o nome da rede e o navegador,
      e no botão do stand também o modelo e o ano do carro; nunca o endereço IP. Estes
      registos apagam-se ao fim de 30 dias, e os totais por dia ao fim de 180.</p>
      <p>Também contamos as visitas à página do relatório por origem do tráfego
      (por exemplo, pesquisa ou encaminhamento de um parceiro), sem identificadores pessoais.</p>

      <h2>O que só guardamos com o teu consentimento</h2>
      <p>Estatísticas anónimas de utilização através do Google Analytics: que páginas
      são vistas e por que caminho. Até aceitares, o Google Analytics corre sem
      cookies e sem identificadores — recolhe apenas contagens agregadas. Podes
      recusar no aviso em baixo da página, e recusar é tão simples como aceitar.</p>

      <h2>Anúncios de carros</h2>
      <p>Os anúncios mostrados são públicos e recolhidos de portais como o OLX e o
      StandVirtual. Não pertencem ao Carsbuyer e não contêm dados teus.</p>

      <h2>Só te pedimos dados se pedires um relatório</h2>
      <p>Não há registo. Avaliar um anúncio, ver preços por modelo e ler os guias funciona
      sem nos dares um único dado teu. A exceção é o formulário do
      <a href="/pt/relatorio-valor-venal">relatório de valor de mercado</a>: guarda o email,
      o nome se o indicares, os dados do carro e os dados da proposta que decidires partilhar,
      para responder ao pedido, preparar o relatório e passar a fatura-recibo. Registamos
      também a origem do pedido para medir que canais chegam a quem precisa do relatório.
      Apagamos estes dados ao fim de 180 dias.</p>

      <h2>Ligações para fora</h2>
      <p>Há ligações para os anúncios originais e para um serviço de relatórios de
      histórico de veículos. ${HISTORY_AFFILIATE ? "Se comprares um relatório de histórico por uma ligação nossa, a carVertical paga-nos uma comissão e usa os seus próprios cookies para o saber. Não ganhamos nada com as ligações para os anúncios." : "Não ganhamos nada com elas."} Não enviamos a esses sites
      nenhum dado teu — só a ligação que carregas.</p>

      <h2>Os teus direitos</h2>
      <p>Fora de um pedido de relatório não guardamos nada que te identifique. Se fizeste
      um pedido, podes pedir que apaguemos os teus dados antes dos 180 dias. Se
      aceitaste as estatísticas anónimas, podes retirar o consentimento a qualquer momento
      no aviso em baixo. Para qualquer questão, escreve para ${contactHtml}.</p>
    </section>`;
  return layout({
    title: "Privacidade",
    description: "O que o Carsbuyer guarda: nenhum cookie próprio, dados pessoais só num pedido de relatório e estatísticas anónimas só com consentimento.",
    body, zone: "all", nav: null, depositCount, index: true,
    host, canonical: origin ? `${origin}/pt/privacidade` : null,
  });
}

export function renderInfo({ zone, title, message, depositCount }) {
  const body = `
    <div class="info">
      <div class="ic">🚗</div>
      <h1>${escapeHtml(title)}</h1>
      <p>${escapeHtml(message)}</p>
      <a class="btn-dark" href="/pt/mercado">Ver mercado</a>
    </div>`;
  return layout({ title, body, zone, nav: null, depositCount });
}

// ── Avaliar (/pt/avaliar) — seller-lens teaser ───────────────────────────────
// Tier-0: no real "value MY car" tool yet (needs an inference endpoint). Ships a
// waitlist teaser whose CTA is a mailto. A real form is Tier-1.
// ── Avaliar (/pt/avaliar) — paste-a-link valuation of ANY OLX listing (Tier-2)
// rec = the valuations.json record for the looked-up olx_id (or null). query =
// the raw user input (URL or id). The verdict is derived from where the asking
// price sits in the model's fair band [fl, fh].
const AVALIAR_FAQ = [
          ["Quanto vale o meu carro usado em Portugal?",
           "Cola o link do anúncio do teu carro no OLX e devolvemos o valor justo estimado para essa viatura concreta, com os seus quilómetros, ano e versão, além do preço mediano pedido pelo mesmo modelo no mercado. Se ainda não tens anúncio, escolhe o modelo e o ano para veres a mediana do mercado."],
          ["A avaliação é grátis?",
           "Sim. A avaliação de um anúncio, os preços por modelo e os guias são gratuitos e não exigem registo. O relatório com anúncios comparáveis à data do acidente é um serviço à parte e custa 75 €."],
          ["Esta avaliação serve para vender ao meu stand ou ao seguro?",
           "É uma estimativa independente a partir de anúncios reais e serve para saber por quanto anunciar ou quanto oferecer. Não é uma avaliação oficial para efeitos de seguro, sinistro ou fiscais, e não somos stand."],
          ["De onde vêm os valores?",
           "De anúncios ativos de carros no OLX Portugal e no Standvirtual, recolhidos diariamente. Trabalhamos com preços pedidos, com a mediana e o intervalo interquartil, e com um modelo estatístico para o valor justo. O método completo está publicado na página de metodologia."],
        ];

function renderValuationComparables(cars) {
  if (!cars.length) return "";
  const rows = cars.map((car, index) => {
    const meta = [car.y, Number.isFinite(car.km) ? fmtKm(car.km) : null, car.fu, car.sv ? "Standvirtual" : "OLX"]
      .filter(Boolean).join(" · ");
    return `<li><a href="${escapeHtml(car.url)}" target="_blank" rel="noopener nofollow" data-comparable-position="${index + 1}">
      <span><span class="name">${escapeHtml(car.t)}</span><span class="meta">${escapeHtml(meta)}</span></span>
      <span class="asking">${fmtEur(car.p)} <span aria-hidden="true">↗</span></span>
    </a></li>`;
  }).join("");
  return `<section class="valuation-comparables" aria-labelledby="valuation-comparables-title" id="valuation-comparables">
    <h2 id="valuation-comparables-title">Anúncios comparáveis</h2>
    <p>Preços pedidos em anúncios ativos</p>
    <ul role="list">${rows}</ul>
  </section>`;
}

function valuationComparablesAnalytics(path, count) {
  if (!GA4_MEASUREMENT_ID || !count) return "";
  const params = JSON.stringify({ market: "pt", valuation_path: path, comparable_count: count });
  return `<script>(function(){
  const block = document.getElementById('valuation-comparables');
  if (!block || typeof gtag !== 'function') return;
  const params = ${params};
  let allowed = false, inView = false, seen = false;
  try { allowed = localStorage.getItem('fc_consent') === 'granted'; } catch (e) {}
  const recordView = () => {
    if (!allowed || seen) return;
    seen = true;
    gtag('event', 'valuation_comparables_view', params);
    observer?.disconnect();
  };
  const checkView = () => {
    if (inView && document.visibilityState === 'visible') recordView();
  };
  const observer = typeof IntersectionObserver === 'function' ? new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= 0.5;
    checkView();
  }, {threshold: 0.5}) : null;
  observer?.observe(block.querySelector('[data-comparable-position]'));
  window.addEventListener('fc:analytics-consent', event => {
    allowed = event.detail === 'granted';
    checkView();
  });
  document.addEventListener('visibilitychange', checkView);
  const recordOpen = event => {
    const link = event.target.closest('[data-comparable-position]');
    if (!link || !allowed) return;
    recordView();
    gtag('event', 'valuation_comparable_open', {
      ...params, position: Number(link.dataset.comparablePosition),
      marketplace: link.hostname === 'www.standvirtual.com' ? 'standvirtual' : 'olx'
    });
  };
  block.addEventListener('click', recordOpen);
  block.addEventListener('auxclick', event => { if (event.button === 1) recordOpen(event); });
})();</script>`;
}

export function renderAvaliar({ rec, olxId, sourceUrl, query, models, spec, comparables = [], depositCount, host, builtAt, contact, historyUrl = null, market = null, stats = null, norms = null, acc = null }) {
  const to = (contact || "").trim();
  const mailto = to
    ? `mailto:${encodeURIComponent(to)}?subject=Avaliar%20o%20meu%20carro`
      + "&body=Marca%2Fmodelo%3A%0AAno%3A%0AQuilometragem%3A%0ACombust%C3%ADvel%3A%0ALink%20do%20an%C3%BAncio%20(se%20tiver)%3A"
    : "";

  const g = GRADE_COLORS.green, amber = GRADE_COLORS.amber, rd = GRADE_COLORS.red;
  const comparableBlock = renderValuationComparables(comparables);

  let result = "";
  if (rec) {
    const price = rec.p, fl = rec.fl, fm = rec.fm, fh = rec.fh;
    const saving = (fm != null && price != null) ? fm - price : null;
    let gaugePos = 50;
    if (price != null && fl != null && fh != null && fh > fl)
      gaugePos = Math.max(3, Math.min(96, Math.round((price - fl) / (fh - fl) * 100)));
    let tag, vc, line;
    if (price != null && fh != null && price > fh) {
      tag = "🔴 ACIMA DO MERCADO"; vc = rd;
      line = saving != null ? `pagas ${fmtEur(-saving)} acima do justo` : "";
    } else if (price != null && fl != null && price < fl) {
      tag = "🟢 ABAIXO DO MERCADO"; vc = g;
      line = saving != null ? `poupas ${fmtEur(saving)} vs o justo` : "";
    } else {
      tag = "🟢 PREÇO JUSTO"; vc = g;
      line = (saving != null && saving > 0) ? `poupas ${fmtEur(saving)} vs a mediana` : "dentro do intervalo de mercado";
    }
    const gap = priceGap(rec);
    if (gap && vc !== rd) {
      tag = `⚠️ ${gap.tag || "PREÇO INCOMPLETO"}`; vc = amber;
      line = gap.short;
    }
    const odd = textMismatch(rec);
    if (odd && (vc !== rd || rec.xc === "car")) {
      tag = `⚠️ ${odd.tag}`; vc = amber;
      line = odd.short;
    }
    const isvR = ISV_RANGE[isvTier(price)] || "";
    const importBanner = !rec.imp ? "" : (rec.ip ? `
        <div class="exclusive" style="background:${amber.bg};border:1px solid ${amber.br};align-items:flex-start;margin-top:16px;">
          <span style="font-size:15px;">⚠️</span>
          <span class="x" style="color:#6B4E12;">
            <b style="color:${amber.fg};">Carro importado — ainda por legalizar.</b>
            ${` O preço justo acima é de um carro já registado em Portugal. Se a matrícula ainda for estrangeira, falta somar o ISV.<br><span style="display:block;margin-top:6px;">${isvR}</span>`}
          </span>
        </div>` : `
        <div class="exclusive" style="background:#F4F5F7;border:1px solid #E3E5E9;align-items:flex-start;margin-top:16px;">
          <span style="font-size:15px;">🌍</span>
          <span class="x" style="color:#5B606B;">
            <b style="color:#16181D;">Carro importado${rec.il ? " — já legalizado" : ""}.</b>
            ${importFactLine({ importLegalized: !!rec.il })}
          </span>
        </div>`);
    const sellLine = rec.sd != null ? `<div style="font-size:12px;color:#8A8F98;margin-top:14px;line-height:1.5;">Carros deste modelo vendem, em mediana, em <b style="color:#16181D;">~${rec.sd} dias</b> no mercado.</div>` : "";
    const track = Array.isArray(rec.ph) ? rec.ph : null;
    let cutBlock = "";
    if (track && track.length >= 2) {
      const first = track[0][1], last = track[track.length - 1][1];
      const cuts = track.length - 1;
      const drop = first > 0 ? Math.round((1 - last / first) * 100) : 0;
      const lastDays = track[track.length - 1][0];
      if (drop > 0) {
        cutBlock = `
        <div class="exclusive" style="background:${g.bg};border:1px solid ${g.br};align-items:flex-start;margin-top:16px;">
          <span style="font-size:15px;">📉</span>
          <span class="x" style="color:#1B5E3A;">
            <b style="color:${g.fg};">O vendedor já baixou o preço ${cuts === 1 ? "uma vez" : `${cuts} vezes`}.</b>
            De ${fmtEur(first)} para ${fmtEur(last)} (−${drop}%)${lastDays === 0 ? ", a última descida foi hoje" : `, a última há ${lastDays} ${lastDays === 1 ? "dia" : "dias"}`}.
            <span style="display:block;margin-top:6px;">Há margem para negociar.</span>
          </span>
        </div>`;
      }
    }
    const band = normForPrice(norms, rec.p);
    const ageCell = normAgeCell(band, rec.dc != null ? rec.dc : rec.dom);
    const normBlock = ageCell
      ? `<div style="font-size:12px;color:#8A8F98;margin-top:12px;line-height:1.5;">
           Dos carros desta faixa que chegaram aos <b style="color:#16181D;">${ageCell[0]} dias</b> com o preço intacto, <b style="color:#16181D;">${Math.round(ageCell[1] * 100)} em cada 100</b> acabaram por baixar${ageCell[2] != null ? `, com um corte mediano de <b style="color:#16181D;">${ageCell[2].toFixed(1)}%</b>` : ""}. Medido em ${fmtNum(ageCell[3])} carros do OLX seguidos do primeiro anúncio ao último.
         </div>`
      : ((band && band.cu != null)
        ? `<div style="font-size:12px;color:#8A8F98;margin-top:12px;line-height:1.5;">
             Nesta faixa de preço, <b style="color:#16181D;">${Math.round(band.cu * 100)} em cada 100</b> vendedores baixam o preço antes de o carro sair${band.cp != null ? `, com um corte mediano de <b style="color:#16181D;">${band.cp.toFixed(1)}%</b>` : ""}. Medido em ${fmtNum(band.n)} carros do OLX seguidos do primeiro anúncio ao último.
           </div>`
        : "");
    const chainBlock = (rec.dc != null && rec.na != null)
      ? `<div style="font-size:12.5px;color:#6B4E12;background:${amber.bg};border:1px solid ${amber.br};border-radius:10px;padding:10px 12px;margin-top:12px;line-height:1.5;">
           Este carro anda à venda há <b>${rec.dc} dias</b>, em <b>${rec.na} anúncios</b> — o atual é o mais recente. Quem já reanunciou uma vez costuma estar mais disponível para negociar.
         </div>`
      : "";
    let stallBlock = "";
    if (rec.dom != null) {
      const stalled = rec.sd != null && rec.dom > rec.sd * 1.5;
      const c = stalled ? amber : null;
      stallBlock = stalled
        ? `<div style="font-size:12.5px;color:#6B4E12;background:${c.bg};border:1px solid ${c.br};border-radius:10px;padding:10px 12px;margin-top:12px;line-height:1.5;">
             Anúncio online há <b>${rec.dom} dias</b> — carros deste modelo costumam vender em ~${rec.sd}. Quem está há tanto tempo à espera tende a aceitar menos.
           </div>`
        : `<div style="font-size:12px;color:#8A8F98;margin-top:12px;">Anúncio online há <b style="color:#16181D;">${rec.dom} ${rec.dom === 1 ? "dia" : "dias"}</b>.</div>`;
    }
    const quote = v => typeof v === "string" && v.trim() ? `«${escapeHtml(v.trim())}»` : "";
    const gapBlock = !gap ? "" : `
        <div class="exclusive" style="background:${amber.bg};border:1px solid ${amber.br};align-items:flex-start;margin-top:16px;">
          <span style="font-size:15px;">⚠️</span>
          <span class="x" style="color:#6B4E12;"><b style="color:${amber.fg};">${quote(rec.pq) ? `O próprio anúncio diz ${quote(rec.pq)}.` : "O preço pedido não é o total."}</b> ${gap.text(price)}</span>
        </div>`;
    const oddBlock = !odd ? "" : `
        <div class="exclusive" style="background:${amber.bg};border:1px solid ${amber.br};align-items:flex-start;margin-top:16px;">
          <span style="font-size:15px;">⚠️</span>
          <span class="x" style="color:#6B4E12;"><b style="color:${amber.fg};">${quote(rec.xq) ? `O próprio anúncio diz ${quote(rec.xq)}.` : "O texto do anúncio não bate certo com a ficha."}</b> ${odd.text(rec)}</span>
        </div>`;
    const faultBlock = rec.hb
      ? `<div class="exclusive" style="background:${rd.bg};border:1px solid ${rd.br};align-items:flex-start;margin-top:16px;">
           <span style="font-size:15px;">🛑</span>
           <span class="x" style="color:#7A1B1B;"><b style="color:${rd.fg};">O próprio anúncio diz ${quote(rec.hb)}.</b> O intervalo justo acima é de um carro em condições normais e não se aplica a esta viatura.</span>
         </div>`
      : (rec.mf
        ? `<div style="font-size:12.5px;color:#6B4E12;background:${amber.bg};border:1px solid ${amber.br};border-radius:10px;padding:10px 12px;margin-top:12px;line-height:1.5;">
             O texto do anúncio menciona ${quote(rec.mf)}. Desconta o custo da reparação antes de comparar com o intervalo justo.
           </div>`
        : "");
    const olxHref = sourceUrl || listingUrl(olxId, rec);
    // Contextual link into the model SEO page, when this model has one.
    const modelHref = (rec.ms && models && models[rec.ms]) ? `/pt/preco/${encodeURIComponent(rec.ms)}` : null;
    const sub = `${rec.y ?? "—"} · ${rec.km != null ? fmtKm(rec.km) : "—"} · ${escapeHtml(rec.fu || "—")}`;
    const hist = historyCheckBlock({ url: historyUrl, reasons: historyReasons(rec, models), price, from: "avaliar" });
    const sellHref = (rec.ms && models && models[rec.ms])
      ? `/pt/avaliar?modelo=${encodeURIComponent(rec.ms)}${rec.y ? `&ano=${encodeURIComponent(rec.y)}` : ""}#vender`
      : "/pt/avaliar#escolher";
    result = `
    <div class="detail" style="max-width:640px;margin:0 auto;padding-top:0;">
      <div class="side-card">
        <div class="side-head"><h1 style="font-size:21px;">${escapeHtml(rec.t || "Viatura")}</h1></div>
        <div class="side-sub">${sub}</div>
        ${rec.ct ? `<div class="side-loc">📍 ${escapeHtml(rec.ct)}</div>` : ""}
        <div class="side-prices">
          <div><div class="cap">Preço pedido</div><div class="big">${fmtEur(price)}</div></div>
          <div class="side-fair"><div class="cap">Justo (mediana)</div><div class="v">${fmtEur(fm)}</div></div>
        </div>
        <div class="verdict-row" style="background:${vc.bg};border-color:${vc.br};">
          <span class="verdict-tag" style="color:${vc.fg};">${tag}</span>
          <span class="verdict-profit" style="color:${vc.fg};">${line}</span>
        </div>
        ${netIsvNote({ importFlag: !!rec.imp, importPending: !!rec.ip, isvEur: rec.isv_eur ?? null, isvTier: isvTier(price) }, saving)}
        <div style="margin-top:16px;">
          <div class="gauge-head"><span>${fmtEur(fl)}</span><span>intervalo justo de mercado</span><span>${fmtEur(fh)}</span></div>
          <div class="gauge-track"><div class="gauge-pin" style="left:${gaugePos}%;"></div></div>
        </div>
        ${oddBlock}
        ${gapBlock}
        ${importBanner}
        ${comparableBlock}
        ${cutBlock}
        ${faultBlock}
        ${sellLine}
        ${stallBlock}
        ${chainBlock}
        ${normBlock}
        ${hist}
        ${olxHref ? `<a class="olx-btn" style="display:block;margin-top:18px;" href="${escapeHtml(olxHref)}" target="_blank" rel="noopener nofollow"${analyticsClick("olx_open", { click_source: "avaliar", olx_id: String(olxId || ""), market: "pt" })}>Ver anúncio original&nbsp;&nbsp;↗</a>` : ""}
        ${shareRow(`${rec.t || "Viatura"}: pedido ${fmtEur(price)}, justo ${fmtEur(fm)} (${fmtEur(fl)}–${fmtEur(fh)}). Avaliação independente:`, host ? `https://${host}/pt/avaliar?q=${encodeURIComponent(olxId || "")}&utm_source=share&utm_medium=social` : "")}
        ${modelHref ? `<a href="${modelHref}" style="display:block;text-align:center;margin-top:12px;font-size:13.5px;color:#177A47;font-weight:600;">Ver preços deste modelo por ano&nbsp;→</a>` : ""}
        <a href="${sellHref}" style="display:block;text-align:center;margin-top:10px;font-size:13.5px;color:#5B606B;">É o teu carro? Vê por quanto anunciar&nbsp;→</a>
        <a href="/pt/valor-venal${rec.ms && models && models[rec.ms] && typeof rec.y === "number" ? `?modelo=${encodeURIComponent(rec.ms)}&amp;ano=${rec.y}` : ""}" style="display:block;text-align:center;margin-top:8px;font-size:13.5px;color:#5B606B;">Perda total? Vê que carros iguais estavam à venda no dia do sinistro&nbsp;→</a>
        ${standOfferLink({ from: "anuncio", slug: (rec.ms && models && models[rec.ms]) ? rec.ms : "", year: typeof rec.y === "number" ? rec.y : null,
                           style: "display:block;text-align:center;margin-top:8px;font-size:13.5px;color:#5B606B;",
                           label: "Preferes vendê-lo a um stand? Pede uma proposta" })}
        <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;">
          <a class="btn-outline" style="flex:1 1 auto;padding:11px 14px;font-size:13.5px;text-align:center;" href="/pt/avaliar">Avaliar outro carro</a>
          <a class="btn-dark" style="flex:1 1 auto;padding:11px 14px;font-size:13.5px;text-align:center;" href="/pt/mercado">Ver carros abaixo do preço&nbsp;→</a>
        </div>
      </div>
      <div class="side-foot">Estimativa a partir de anúncios comparáveis em Portugal · avaliação independente, não somos o vendedor.</div>
    </div>`;
  }

  // Spec-based estimate (seller without a listing yet): pick the matching year
  // cell from the model record, else fall back to the model-level median.
  let specResult = "";
  if (!rec && spec && spec.rec) {
    const mr = spec.rec, SB = escapeHtml(mr.b), SM = escapeHtml(mr.m);
    const cell = spec.cell;
    const sfm = cell ? cell.fm : mr.fm, sfl = cell ? cell.fl : mr.fl, sfh = cell ? cell.fh : mr.fh;
    const yLabel = cell ? escapeHtml(String(cell.y)) : "";
    let pin = 50; if (sfh > sfl) pin = Math.max(6, Math.min(94, Math.round((sfm - sfl) / (sfh - sfl) * 100)));
    const caveat = (!cell && spec.year)
      ? `<div style="font-size:12.5px;color:#9A6B12;margin-top:10px;">Sem amostra suficiente para ${spec.year} — mostramos a mediana do modelo (todos os anos).</div>`
      : (cell && cell.w
        ? `<div style="font-size:12.5px;color:#9A6B12;margin-top:10px;">Poucos anúncios ativos deste ano: mediana dos últimos ${Math.max(1, Math.round(cell.w / 30))} meses, ativos e já fechados.</div>`
        : "");
    const sl = mr.sd != null ? `<div style="font-size:12px;color:#8A8F98;margin-top:14px;">Vende, em mediana, em ~${mr.sd} dias no OLX.</div>` : "";
    specResult = `
    <div class="detail" style="max-width:640px;margin:0 auto;padding-top:0;">
      <div class="side-card">
        <div class="side-head"><h1 style="font-size:21px;">${SB} ${SM}${cell ? ` · ${yLabel}` : ""}</h1></div>
        <div class="side-prices">
          <div><div class="cap">Preço mediano (pedido)</div><div class="big">${fmtEur(sfm)}</div></div>
          <div class="side-fair"><div class="cap">intervalo típico</div><div class="v">${fmtEur(sfl)} – ${fmtEur(sfh)}</div></div>
        </div>
        <div style="margin-top:16px;">
          <div class="gauge-head"><span>${fmtEur(sfl)}</span><span>intervalo típico (P25–P75)</span><span>${fmtEur(sfh)}</span></div>
          <div class="gauge-track"><div class="gauge-pin" style="left:${pin}%;"></div></div>
        </div>
        ${caveat}${sl}
        ${comparableBlock}
        <div style="margin-top:16px;display:flex;gap:10px;flex-wrap:wrap;">
          <a class="btn-outline" style="padding:11px 16px;font-size:14px;" href="/pt/preco/${encodeURIComponent(spec.slug)}">Ver preço por ano&nbsp;→</a>
          <a class="btn-dark" style="padding:11px 16px;font-size:14px;" href="/pt/avaliar">Tens o anúncio? Cola o link</a>
        </div>
        ${shareRow(`${mr.b} ${mr.m}${cell ? ` ${cell.y}` : ""}: mediana pedida ${fmtEur(sfm)} (${fmtEur(sfl)}–${fmtEur(sfh)}) no OLX. Avaliação independente:`, host ? `https://${host}/pt/avaliar?modelo=${encodeURIComponent(spec.slug)}${spec.year ? `&ano=${encodeURIComponent(spec.year)}` : ""}&utm_source=share&utm_medium=social` : "")}
        ${spec.vender ? `<a href="/pt/vender/${encodeURIComponent(spec.slug)}" style="display:block;text-align:center;margin-top:12px;font-size:13.5px;color:#177A47;font-weight:600;">Quanto pedir e em quantos dias vende&nbsp;→</a>` : ""}
        <a href="/pt/valor-venal?modelo=${encodeURIComponent(spec.slug)}${typeof spec.year === "number" ? `&amp;ano=${spec.year}` : ""}" style="display:block;text-align:center;margin-top:10px;font-size:13.5px;color:#5B606B;">Perda total? Vê que carros iguais estavam à venda no dia do sinistro&nbsp;→</a>
      </div>
      <div class="side-foot">Preços PEDIDOS em anúncios ativos do OLX — estimativa indicativa, não o valor da tua viatura concreta.</div>
      ${sellerHelpBlock({
        slug: spec.slug, name: `${mr.b} ${mr.m}`,
        year: spec.year || (cell && typeof cell.y === "number" ? cell.y : null),
        median: sfm, vender: !!spec.vender, standFrom: "modelo",
      })}
    </div>`;
  }

  // Spec form (model select grouped by brand + year), built from the models map.
  let specForm = "";
  if (!rec && models) {
    const byBrand = {};
    for (const [slug, r] of Object.entries(models)) (byBrand[r.b] = byBrand[r.b] || []).push([slug, r.m]);
    const brands = Object.keys(byBrand).sort((a, b) => a.localeCompare(b, "pt"));
    const opts = brands.map(b => `<optgroup label="${escapeHtml(b)}">`
      + byBrand[b].sort((a, c) => a[1].localeCompare(c[1], "pt")).map(([slug, m]) =>
          `<option value="${escapeHtml(slug)}"${spec && spec.slug === slug ? " selected" : ""}>${escapeHtml(m)}</option>`).join("")
      + `</optgroup>`).join("");
    specForm = `
    <section id="escolher" class="section" style="padding:10px 22px 0;max-width:620px;">
      <div class="side-card">
        <div class="panel-title" style="font-size:16px;margin-bottom:12px;">Não tens anúncio? Escolhe o teu carro</div>
        <form action="/pt/avaliar" method="get" style="display:flex;gap:10px;flex-wrap:wrap;">
          <select name="modelo" required style="flex:1 1 230px;min-width:180px;padding:12px;border:1px solid #E2DFD8;border-radius:11px;font-size:15px;background:#fff;color:#16181D;">
            <option value="">Modelo…</option>${opts}
          </select>
          <input type="number" name="ano" min="1990" max="2026" value="${spec && spec.year ? spec.year : ""}" placeholder="Ano"
            style="width:108px;padding:12px;border:1px solid #E2DFD8;border-radius:11px;font-size:15px;">
          <button type="submit" class="btn-dark" style="padding:12px 20px;font-size:15px;">Estimar&nbsp;→</button>
        </form>
        <div class="mono" style="font-size:11px;color:#9A9FA8;margin-top:10px;">Estimativa pela mediana de mercado do modelo/ano. Para o teu carro exato, cola o link do anúncio acima.</div>
      </div>
    </section>`;
  }

  const notice = (!rec && query) ? `
    <div class="info" style="padding:8px 22px 0;max-width:620px;">
      <p style="margin:0 auto;">Ainda não temos este anúncio na nossa base. Cobrimos a maioria dos carros ativos no OLX Portugal, mas nem todos — confirma o link, ou pede uma avaliação por email.</p>
    </div>` : "";

  const form = `
    <form action="/pt/avaliar" method="get" style="display:flex;gap:10px;flex-wrap:wrap;justify-content:center;max-width:620px;margin:0 auto;">
      <input name="q" value="${escapeHtml(query || "")}" placeholder="Cola o link OLX ou StandVirtual (ou o ID)" autocomplete="off"
        style="flex:1 1 340px;min-width:220px;padding:13px 15px;border:1px solid #E2DFD8;border-radius:12px;font-family:'Hanken Grotesk',sans-serif;font-size:15px;background:#fff;color:#16181D;">
      <button type="submit" class="btn-dark" style="font-size:15px;padding:13px 24px;">Avaliar&nbsp;&nbsp;→</button>
    </form>`;

  const body = `
    <section class="hero" style="padding-bottom:18px;">
      <div class="hero-copy" style="max-width:660px;margin:0 auto;text-align:center;">
        <div class="eyebrow" style="margin:0 auto 22px;"><span class="e-dot"></span><span class="mono">AVALIAÇÃO INDEPENDENTE · OLX PORTUGAL</span></div>
        <h1 class="hero-title" style="font-size:40px;">Quanto vale o teu carro usado?</h1>
        <p class="lede" style="margin:0 auto 26px;">Cola o link de qualquer anúncio de carro do OLX ou StandVirtual e dizemos-te o preço justo de mercado, quanto estás a poupar (ou a pagar a mais) e se é importado com ISV por pagar. Grátis, sem registo.</p>
        ${form}
        <div class="mono" style="font-size:12px;color:#8A8F98;margin-top:14px;">Estimativa indicativa · independente · não somos stand${builtAt && fmtBuilt(builtAt) ? ` · atualizado a ${fmtBuilt(builtAt).replace(/ /g, "\u00a0")}` : ""}</div>
      </div>
    </section>
    ${notice}
    ${result}
    ${specResult}
    ${!rec ? specForm : ""}
    ${(!rec && !spec && !query) ? avaliarHub({ models, market, stats, builtAt, norms, acc }) : ""}
    ${rec ? "" : `
    <section class="section" style="padding:18px 22px 70px;">
      <div class="cta-banner">
        <div style="flex:1 1 360px;">
          <h2>Vais vender o teu carro?</h2>
          <p>Escolhe o modelo e o ano acima: vês o que o mercado está a pedir por um carro como o teu, a faixa onde fica metade dos anúncios e quantos dias costuma demorar a sair${mailto ? " — e se preferires, pede uma avaliação por email" : ""}.</p>
        </div>
        ${mailto ? `<a class="btn-bright" href="${mailto}"${analyticsClick("lead_email", { click_source: "avaliar", market: "pt" })}>Pedir avaliação por email&nbsp;&nbsp;→</a>` : `<a class="btn-bright" href="#escolher">Escolher o meu carro&nbsp;&nbsp;→</a>`}
      </div>
    </section>`}`;
  const origin = host ? `https://${host}` : "";
  // Only the bare tool page is indexable; every ?q=/​?modelo=/?ano= variant is a
  // thin/transient per-listing view — noindex + canonical-to-bare consolidates
  // that unbounded (user-pasted-URL) param space onto the single sitemap URL.
  const isBare = !rec && !spec && !query;
  // Бесплатная оценка это то, ради чего человек приходит, и первый шаг воронки.
  // Событие шлём только когда оценка реально посчиталась, иначе оно означало бы
  // просто открытие формы.
  // Оценка показывается двумя путями: по ссылке на объявление (rec) и по
  // выбору модели с годом (spec). Событие должно быть на обоих - сначала оно
  // висело только на rec, а это более редкий путь.
  const shown = rec || (spec && spec.rec);
  // У объявления название лежит в t, у записи модели названия нет вовсе - только
  // марка и модель по отдельности. Взял t на обоих путях, и на пути модели
  // параметр уходил пустым.
  const valuation = shown ? analyticsEvent("valuation_result", {
    model: rec ? (rec.t || "")
                : (`${spec.rec.b || ""} ${spec.rec.m || ""}`.trim() || spec.slug || ""),
    valuation_path: rec ? "listing" : "model",
    has_listing: Boolean(olxId),
    market: "pt",
  }) : "";
  // Structured data for the site's most commercial query ("quanto vale o meu
  // carro"). This page had none at all — it is a free tool, so WebApplication
  // with a zero-price Offer is the accurate type, and the FAQ answers the three
  // objections people actually arrive with. Only on the bare page: the ?q=
  // variants are noindex, and schema on a noindex page is wasted markup.
  const jsonLd = (origin && isBare) ? {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "WebApplication",
        "name": "Avaliação de carros usados",
        "url": `${origin}/pt/avaliar`,
        "applicationCategory": "FinanceApplication",
        "operatingSystem": "Web",
        "inLanguage": "pt-PT",
        "isAccessibleForFree": true,
        "offers": { "@type": "Offer", "price": "0", "priceCurrency": "EUR" },
        "provider": { "@type": "Organization", "name": "Carsbuyer", "url": `${origin}/` },
        "description": "Cola o link de um anúncio de carro usado do OLX Portugal e recebe o preço justo estimado, o desvio face ao mercado e o aviso de importação por legalizar.",
        "featureList": [
          "Preço justo estimado para o anúncio concreto",
          "Diferença face ao preço pedido",
          "Aviso de viatura importada com ISV por pagar",
          "Preço mediano do modelo e do ano",
        ],
      },
      {
        "@type": "BreadcrumbList",
        "itemListElement": [
          { "@type": "ListItem", "position": 1, "name": "Início", "item": `${origin}/pt` },
          { "@type": "ListItem", "position": 2, "name": "Avaliar o meu carro" },
        ],
      },
      {
        "@type": "FAQPage",
        "mainEntity": avaliarFaq(norms).map(([q, a]) => ({
          "@type": "Question", "name": q,
          "acceptedAnswer": { "@type": "Answer", "text": a },
        })),
      },
    ],
  } : null;
  return layout({
    title: rec
      ? `${rec.t}: preço justo e avaliação`
      : "Quanto vale o meu carro? Avaliação grátis de carros usados",
    description: "Cola o link de qualquer anúncio OLX ou StandVirtual e sabe o preço justo do carro, quanto poupas ou pagas a mais, e se tem ISV por pagar. Avaliação independente e grátis.",
    body: body + valuation + valuationComparablesAnalytics(rec ? "listing" : "model", comparables.length),
    zone: "all", nav: "avaliar", depositCount, index: isBare, jsonLd,
    host, canonical: origin ? `${origin}/pt/avaliar` : null,
  });
}

// Freshness: ISO build stamp → PT short date ("1 jul 2026"). "" when absent.
const PT_MON = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"];
export function fmtBuilt(iso) {
  const m = (typeof iso === "string") ? iso.match(/^(\d{4})-(\d{2})-(\d{2})/) : null;
  return m ? `${+m[3]} ${PT_MON[+m[2] - 1]} ${m[1]}` : "";
}

// ── Per-model SEO valuation page (/pt/preco/{slug}) ──────────────────────────
// rec = the models.json record. liveDeals = raw hot_deals matching this model
// (below fair), already filtered by the worker. siblings = same-brand models.
// builtAt = models.json build stamp (freshness signal). rec.gl/gm/gh = the
// MODEL fair-value band, present only when it cleared the build-time guards.
export function renderModelPage({ guides = "", rec, slug, liveDeals, siblings, host, depositCount, builtAt,
                                  insights = [], yearPages = [], competitors = [],
                                  competitorKind = "price", comparisons = [],
                                  facets = [], hasDepreciation = false, duels = [],
                                  hasLiquidity = false, hasVender = false,
                                  provenanceHtml = "", altJson = null, googleIndex = null }) {
  const B = escapeHtml(rec.b), M = escapeHtml(rec.m);
  const FM = fmtEur(rec.fm), FL = fmtEur(rec.fl), FH = fmtEur(rec.fh);
  const FRESH = fmtBuilt(builtAt);
  const hasG = rec.gm != null && rec.gl != null && rec.gh != null;
  const yr0 = rec.y0, yr1 = rec.y1;
  const yrRange = (yr0 && yr1) ? `${yr0}-${yr1}` : "";
  // median pin within the IQR band
  let pin = 50;
  if (rec.fh > rec.fl) pin = Math.max(6, Math.min(94, Math.round((rec.fm - rec.fl) / (rec.fh - rec.fl) * 100)));
  const fuelChips = Array.isArray(rec.fu)
    ? rec.fu.map(([f, frac]) => `<span class="chip">${escapeHtml(f)} ${Math.round(frac * 100)}%</span>`).join("")
    : "";

  // 1. Hero verdict card
  const hero = `
    <div class="side-card" style="max-width:680px;margin:0 auto;">
      <div class="eyebrow" style="margin-bottom:14px;"><span class="e-dot"></span><span class="mono">AVALIAÇÃO INDEPENDENTE · OLX PORTUGAL</span></div>
      <h1 style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:30px;letter-spacing:-0.02em;margin:0 0 10px;line-height:1.1;">Quanto vale um ${B} ${M} usado em Portugal?</h1>
      <p class="lede" style="font-size:16px;margin:0 0 20px;">Com base em ${rec.n} anúncios ativos no OLX, um ${B} ${M} usado pede em mediana <b>${FM}</b> — não é o valor da tua viatura concreta, é o que o mercado está a pedir hoje. Estimativa independente e indicativa.</p>
      <div class="side-prices">
        <div><div class="cap">Preço mediano (pedido)</div><div class="big">${FM}</div></div>
        <div class="side-fair"><div class="cap">${rec.n} anúncios${yrRange ? " · " + yrRange : ""}</div><div class="v">${rec.kmm != null ? fmtKm(rec.kmm) + " med." : ""}</div></div>
      </div>
      <div style="margin-top:16px;">
        <div class="gauge-head"><span>${FL}</span><span>intervalo típico (50% dos anúncios)</span><span>${FH}</span></div>
        <div class="gauge-track"><div class="gauge-pin" style="left:${pin}%;"></div></div>
      </div>
      ${fuelChips ? `<div class="chips" style="margin-top:16px;">${fuelChips}</div>` : ""}
      <div class="mono" style="font-size:11.5px;color:#9A9FA8;margin-top:14px;line-height:1.5;">Preços PEDIDOS em anúncios ativos do OLX — não preço de venda fechado. Estimativa indicativa.${FRESH ? ` · Atualizado a ${FRESH}` : ""}</div>
      ${provenanceHtml}
    </div>`;

  // 1b. Model fair-value band — only when it cleared the build-time guards
  // (asking €5k–45k, agrees with the asking IQR). Absent → asking-only, as before.
  //
  // Framing: the asking MEDIAN of a whole model virtually always sits INSIDE
  // this (wide, CQR) fair band — comparing two central tendencies can't yield a
  // hard "overpaying €X vs fair value" claim (that signal is per-LISTING, on
  // /pt/mercado). So we state WHERE in the fair range the market sits, never a
  // fabricated €-overpay against the point estimate.
  let bandMsg = "";
  if (hasG) {
    const span = rec.gh - rec.gl;
    const pos = span > 0 ? (rec.fm - rec.gl) / span : 0.5;   // asking's place in [gl,gh]
    const BAND = `${fmtEur(rec.gl)} – ${fmtEur(rec.gh)}`;
    if (pos > 0.667)
      bandMsg = `<p style="font-size:14px;color:#177A47;font-weight:600;margin:14px 0 0;">O mercado pede em mediana ${FM} — no <b>terço superior</b> do intervalo justo (${BAND}). Há margem para negociar; não pagues a mais.</p>`;
    else if (pos < 0.333)
      bandMsg = `<p style="font-size:14px;color:#3A3F47;margin:14px 0 0;">O mercado pede em mediana ${FM} — no <b>terço inferior</b> do intervalo justo (${BAND}). Se muito abaixo, confirma o estado e o histórico.</p>`;
    else
      bandMsg = `<p style="font-size:14px;color:#3A3F47;margin:14px 0 0;">O preço pedido em mercado (${FM}) está <b>em linha</b> com o valor justo estimado (${BAND}).</p>`;
  }
  const gbmCard = hasG ? `
    <section class="section" style="padding:22px 22px 0;max-width:680px;">
      <div class="side-card" style="border-color:#DDEBE1;background:#F6FBF8;">
        <div class="eyebrow" style="margin-bottom:12px;"><span class="e-dot" style="background:#177A47;"></span><span class="mono">VALOR JUSTO ESTIMADO · MODELO</span></div>
        <div class="side-prices">
          <div><div class="cap">Valor justo (mediana)</div><div class="big">${fmtEur(rec.gm)}</div></div>
          <div class="side-fair"><div class="cap">intervalo estimado</div><div class="v">${fmtEur(rec.gl)} – ${fmtEur(rec.gh)}</div></div>
        </div>
        ${bandMsg}
        <div class="mono" style="font-size:11.5px;color:#9A9FA8;margin-top:12px;line-height:1.5;">Estimativa do nosso modelo para um ${B} ${M} com quilometragem e specs típicas deste modelo — não considera o estado específico da tua viatura. Para o teu carro concreto, <a href="/pt/avaliar" style="color:#177A47;font-weight:600;">avalia o anúncio</a>.</div>
      </div>
    </section>` : "";

  // 1c. What these numbers mean for THIS model.
  //
  // Generated from the model's own figures against the corpus (seo-pages.js
  // modelInsights), not written once and reused: the previous page had ~49%
  // seven-gram overlap with every other model page, which is the reason a
  // thousand-page expansion would have been partly de-indexed. A rule only
  // speaks when this model actually differs, so the block is a different length
  // and a different shape on every page.
  const insightBlock = (insights && insights.length) ? `
    <section class="section" style="padding:30px 22px 0;max-width:680px;">
      <h2 class="panel-title" style="font-size:18px;margin:0 0 12px;">O que estes números dizem sobre o ${B} ${M}</h2>
      <ul class="fc-insights">${insights.map(t => `<li>${t}</li>`).join("")}</ul>
    </section>` : "";

  // 2. Live matching listings (conversion bridge #1)
  let bridge1;
  if (liveDeals && liveDeals.length) {
    const cards = liveDeals.slice(0, 3).map(d => {
      const p = present(d);
      return `<a class="tile" href="/pt/car?olx_id=${encodeURIComponent(d.olx_id)}" style="max-width:none;">
        <div class="thumb">${thumbBlock(p, 168, 28)}${gradeChip(p)}</div>
        <div class="tbody">
          <div class="tile-title">${escapeHtml(p.name)}</div>
          <div class="tile-sub">${p.subHtml}</div>
          <div class="price-row"><div class="price">${p.priceStr}</div><div class="fair-strike">${p.fairStr}</div>${p.saving != null ? `<div class="profit-pill">poupas ${fmtEur(p.saving)}</div>` : ""}</div>
        </div></a>`;
    }).join("");
    bridge1 = `
      <section class="section" style="padding:30px 22px 0;max-width:1180px;">
        <div class="sec-label">${B} ${M} ABAIXO DO PREÇO JUSTO AGORA</div>
        <div class="grid">${cards}</div>
        <a class="btn-dark" href="/pt/mercado" style="display:inline-block;margin-top:18px;font-size:14px;padding:12px 22px;">Ver todos os ${B} ${M} no mercado&nbsp;&nbsp;→</a>
      </section>`;
  } else {
    bridge1 = `
      <section class="section" style="padding:24px 22px 0;max-width:680px;">
        <div class="info" style="padding:18px 0 0;"><p style="margin:0;">Sem ${B} ${M} abaixo do preço justo neste momento. <a href="/pt/avaliar" style="color:#177A47;font-weight:600;">Avalia o teu ${B} ${M}</a> ou <a href="/pt/mercado" style="color:#177A47;font-weight:600;">vê o mercado completo</a>.</p></div>
      </section>`;
  }

  // 3. Per-year table
  // Years that cleared the year-page floor become links: this is the crawl path
  // into the 565 model-year pages, and the one a reader wants anyway.
  const yearHref = y => `/pt/preco/${slug}/${y}`;
  const yrRows = (rec.yr || []).map(c => `<tr>
      <td>${(typeof c.y === "number" && yearPages.includes(c.y))
        ? `<a href="${yearHref(c.y)}" style="color:#177A47;font-weight:600;">${c.y}</a>`
        : escapeHtml(String(c.y))}</td>
      <td>${c.n}${c.w ? "*" : ""}</td>
      <td>${fmtEur(c.fm)}</td>
      <td class="mut">${c.gm != null ? fmtEur(c.gm) : "—"}</td>
      <td class="mut">${fmtEur(c.fl)}&nbsp;–&nbsp;${fmtEur(c.fh)}</td>
      <td class="mut">${c.km != null ? fmtKm(c.km) : "—"}</td>
    </tr>`).join("");
  const table = yrRows ? `
    <section class="section" style="padding:34px 22px 0;max-width:780px;">
      <h2 class="panel-title" style="font-size:18px;margin:0 0 12px;">Preço de um ${B} ${M} usado por ano</h2>
      <div class="fc-scroll"><table class="year-tbl">
        <thead><tr><th>Ano</th><th>Anúncios</th><th>Mediano (pedido)</th><th>Valor justo</th><th>Intervalo (P25–P75)</th><th>Km mediano</th></tr></thead>
        <tbody>${yrRows}</tbody>
      </table></div>
      ${(rec.yr || []).some(c => c.w) ? `<div class="mono" style="font-size:11.5px;color:#9A9FA8;margin-top:10px;">* anos com poucos anúncios ativos: mediana dos anúncios dos últimos 6 meses, ativos e já fechados.</div>` : ""}
      ${rec.yt ? `<div class="mono" style="font-size:11.5px;color:#9A9FA8;margin-top:10px;">Mais ${rec.yt} ano(s) com poucos anúncios para mostrar um preço fiável.</div>` : ""}
      <div style="font-size:13px;color:#5B606B;margin-top:12px;">Tens um ${B} ${M}${yrRange ? " de " + yrRange : ""}? <a href="/pt/avaliar" style="color:#177A47;font-weight:600;">Avalia o teu&nbsp;→</a></div>
    </section>` : "";

  // 3b. Fuel and district cuts of this same model.
  //
  // Without these links the facet pages are orphans: in the sitemap, reachable
  // by a crawler, and reachable by a reader only if they guess the URL. They are
  // also the natural next question on this page — "and what does the diesel one
  // go for" — so the link earns its place twice.
  const fuelFacets = (facets || []).filter(f => f.kind === "fuel");
  const gearFacets = (facets || []).filter(f => f.kind === "transmission");
  const geoFacets = (facets || []).filter(f => f.kind === "district");
  const facetRow = (label, list) => list.length ? `
      <div style="margin-bottom:16px;">
        <div class="sec-label" style="margin:0 0 9px;">${label}</div>
        <div class="fc-yearlinks">${list.map(f =>
          `<a href="/pt/preco/${encodeURIComponent(slug)}/${encodeURIComponent(f.k)}">${escapeHtml(f.lbl)} <span class="mut">${fmtEur(f.fm)}</span></a>`).join("")}</div>
      </div>` : "";
  const facetBlock = (fuelFacets.length || gearFacets.length || geoFacets.length) ? `
    <section class="section" style="padding:30px 22px 0;max-width:680px;">
      ${facetRow(`${B} ${M} POR COMBUSTÍVEL`, fuelFacets)}
      ${facetRow(`${B} ${M} POR CAIXA`, gearFacets)}
      ${facetRow(`${B} ${M} POR DISTRITO`, geoFacets)}
    </section>` : "";

  // 4. Paste-a-link CTA (bridge #2)
  const bridge2 = `
    <section class="section" style="padding:30px 22px 0;max-width:1180px;">
      <div class="cta-banner">
        <div style="flex:1 1 360px;">
          <h2>Vê o preço exato do TEU anúncio</h2>
          <p>Esta é a média do modelo. Cola o link do teu ${B} ${M} no OLX e dizemos-te o preço justo desse carro específico — quanto poupas ou pagas a mais.</p>
        </div>
        <a class="btn-bright" href="/pt/avaliar">Avaliar o meu anúncio&nbsp;&nbsp;→</a>
      </div>
    </section>`;

  // 5/6. Sell-speed + trust box
  const lqRec = (rec.lq && rec.lq.s30 != null) ? rec.lq : null;
  const sellLine = lqRec
    ? `<p style="font-size:14px;color:#3A3F47;margin:0 0 14px;"><b>${Math.round(lqRec.s30 * 100)} em cada 100</b> anúncios deste modelo são retirados pelo vendedor no primeiro mês${lqRec.md != null ? `, com uma mediana de <b>${lqRec.md} dias</b>` : ""} (${fmtNum(lqRec.n)} anúncios acompanhados).</p>`
    : rec.sd != null
      ? `<p style="font-size:14px;color:#3A3F47;margin:0 0 14px;">Carros deste modelo vendem, em mediana, em <b>~${rec.sd} dias</b> no OLX (amostra de ${rec.sn} vendas).</p>` : "";
  const trust = `
    <section class="section" style="padding:30px 22px 0;max-width:680px;">
      ${sellLine}
      <div class="exclusive" style="background:#FAFAF8;border:1px solid #EFECE6;align-items:flex-start;">
        <span style="font-size:15px;">📊</span>
        <span class="x" style="color:#5B606B;"><b style="color:#16181D;">Como lemos estes números.</b> Mediana e intervalo P25-P75 dos preços <b>pedidos</b> em ${rec.n} anúncios ativos do OLX — não preços de venda fechados, e não uma avaliação da tua viatura: quilómetros, estado, histórico e o ISV por pagar num importado mudam o valor real. <a href="/pt/metodologia" style="color:#177A47;font-weight:600;">O método, em detalhe</a> · <a href="/pt/avaliar" style="color:#177A47;font-weight:600;">avaliar o meu anúncio</a>.</span>
      </div>
    </section>`;

  // 7. Seller CTA
  const sellerCta = `
    <section class="section" style="padding:30px 22px 0;max-width:1180px;">
      <div class="cta-banner" style="background:#fff;border:1px solid #E8E6E1;">
        <div style="flex:1 1 360px;">
          <h2 style="color:#16181D;">Vais vender o teu ${B} ${M}?</h2>
          <p style="color:#5B606B;">Metade dos ${B} ${M} anunciados no OLX pede entre ${FL} e ${FH}. Sabe onde cai o teu antes de anunciar — grátis.</p>
        </div>
        <a class="btn-dark" href="/pt/avaliar" style="font-size:15px;padding:14px 26px;">Avaliar o meu carro&nbsp;&nbsp;→</a>
      </div>
    </section>`;

  const bySegment = competitorKind === "segment";
  const compChips = (competitors || []).slice(0, 6).map(c => {
    const rel = (bySegment && c.ratio > 0)
      ? (Math.abs(c.ratio - 1) < 0.025 ? "igual"
        : `${c.ratio > 1 ? "+" : "−"}${Math.round((c.ratio > 1 ? c.ratio - 1 : 1 - c.ratio) * 100)}%`)
      : fmtEur(c.fm);
    return `<a class="mchip" href="/pt/preco/${encodeURIComponent(c.slug)}">${escapeHtml(c.b)} ${escapeHtml(c.m)} <span class="mut">${rel}</span></a>`;
  }).join("");
  const cmpChips = (comparisons || []).slice(0, 4).map(c =>
    `<a class="mchip" href="/pt/comparar/${c.href}">${escapeHtml(rec.m)} <span class="mut">vs</span> ${escapeHtml(c.m)}</a>`).join("");
  const rivals = (compChips || cmpChips) ? `
    <section class="section" style="padding:34px 22px 0;max-width:1180px;">
      ${compChips ? `<div class="sec-label">${bySegment ? `ALTERNATIVAS NO MESMO SEGMENTO · PREÇO AO MESMO ANO QUE O ${B} ${M}` : "ALTERNATIVAS NA MESMA FAIXA DE PREÇO"}</div><div class="mchips">${compChips}</div>` : ""}
      ${cmpChips ? `<div class="sec-label" style="margin-top:22px;">COMPARAÇÕES DIRETAS</div><div class="mchips">${cmpChips}</div>` : ""}
    </section>` : "";

  // 7c. Depreciation, where the curve exists.
  const depLink = hasDepreciation ? `
    <section class="section" style="padding:26px 22px 0;max-width:680px;">
      <div class="exclusive" style="background:#F6FBF8;border:1px solid #DDEBE1;align-items:flex-start;">
        <span style="font-size:15px;">📉</span>
        <span class="x" style="color:#3A3F47;"><b style="color:#16181D;">Quanto perde por ano.</b> Temos histórico suficiente para traçar a curva de desvalorização do ${B} ${M} e dizer quanto custa, em euros, cada ano de matrícula. <a href="/pt/depreciacao/${slug}" style="color:#177A47;font-weight:600;">Ver a curva&nbsp;→</a></span>
      </div>
    </section>` : "";

  const fork = priceFork({
    name: `${B} ${M}`, slug, n: rec.n, fl: rec.fl, fh: rec.fh,
    lq: rec.lq || null, sellDays: rec.sd, hasVender,
  });

  const liqLink = hasLiquidity ? `
    <section class="section" style="padding:26px 22px 0;max-width:680px;">
      <div class="exclusive" style="background:#F6FBF8;border:1px solid #DDEBE1;align-items:flex-start;">
        <span style="font-size:15px;">⏱️</span>
        <span class="x" style="color:#3A3F47;"><b style="color:#16181D;">Quanto tempo demora a vender.</b> Acompanhámos anúncios de ${B} ${M} suficientes para dizer quantos saem no primeiro mês, e como isso muda com o preço a que os pões. <a href="/pt/liquidez/${slug}" style="color:#177A47;font-weight:600;">Ver o tempo de venda&nbsp;→</a></span>
      </div>
    </section>` : "";

  const DUEL_COPY = {
    fuel: { icon: "⛽", head: "Diesel ou gasolina?", what: "os dois combustíveis", which: "qual dos dois" },
    gear: { icon: "⚙️", head: "Caixa manual ou automática?", what: "as duas caixas", which: "qual das duas" },
  };
  const duelLink = (duels || []).map(d => {
    const c = DUEL_COPY[d.kind];
    if (!c) return "";
    return `
    <section class="section" style="padding:26px 22px 0;max-width:680px;">
      <div class="exclusive" style="background:#F6FBF8;border:1px solid #DDEBE1;align-items:flex-start;">
        <span style="font-size:15px;">${c.icon}</span>
        <span class="x" style="color:#3A3F47;"><b style="color:#16181D;">${c.head}</b> Neste modelo há anúncios ativos que cheguem para ajustar ${c.what} em separado, com a quilometragem igualada, e dizer ${c.which} segura melhor o preço. <a href="/pt/${d.path}/${encodeURIComponent(slug)}" style="color:#177A47;font-weight:600;">Ver a resposta&nbsp;→</a></span>
      </div>
    </section>`;
  }).join("");

  // 8. Sibling models footer
  const sibChips = (siblings || []).slice(0, 8).map(s =>
    `<a class="mchip" href="/pt/preco/${encodeURIComponent(s.slug)}">${escapeHtml(s.m)} <span class="mut">${fmtEur(s.fm)}</span></a>`).join("");
  const sib = sibChips ? `
    <section class="section" style="padding:34px 22px 70px;max-width:1180px;">
      <div class="sec-label">OUTROS MODELOS ${B.toUpperCase()}</div>
      <div class="mchips">${sibChips}</div>
      <div style="margin-top:16px;"><a href="/pt/precos" style="font-size:13px;color:#177A47;font-weight:600;">Ver todos os modelos&nbsp;→</a></div>
    </section>` : `<section class="section" style="padding:34px 22px 70px;"><a href="/pt/precos" style="font-size:13px;color:#177A47;font-weight:600;">Ver preços de todos os modelos&nbsp;→</a></section>`;

  // Visible breadcrumb — mirrors the BreadcrumbList JSON-LD and adds real
  // internal links back to /pt and /pt/precos (reinforcing the crawl spine).
  const crumb = `<nav class="section" aria-label="Breadcrumb" style="max-width:680px;padding:22px 22px 0;font-size:12.5px;color:#8A8F98;">`
    + `<a href="/pt" style="color:#8A8F98;">Início</a> › <a href="/pt/precos" style="color:#8A8F98;">Preços</a> › <span style="color:#16181D;">${B} ${M}</span></nav>`;
  const body = `${crumb}<div style="padding-top:14px;">${hero}</div>${fork}${gbmCard}${insightBlock}${bridge1}${table}${facetBlock}${duelLink}${depLink}${liqLink}${bridge2}${trust}${host ? `<section class="section" style="padding:26px 22px 0;max-width:680px;"><div class="sec-label">PARTILHAR ESTE PREÇO</div>` + shareRow(`Quanto vale um ${rec.b} ${rec.m} usado? Mediana ${FM} (${FL}–${FH}) em ${rec.n} anúncios OLX. Avaliação independente:`, `https://${host}/pt/preco/${encodeURIComponent(slug)}?utm_source=share&utm_medium=social`) + `</section>` : ""}${host ? widgetEmbed(slug, host) : ""}${rivals}${sellerCta}${sib}${guides}`;

  const canonical = `https://${host}/pt/preco/${slug}`;
  const faq = (q, a) => ({
    "@type": "Question", "name": q,
    "acceptedAnswer": { "@type": "Answer", "text": a },
  });
  const faqEntries = [
    faq(
      `Quanto vale um ${rec.b} ${rec.m} usado em Portugal?`,
      `Com base em ${rec.n} anúncios ativos no OLX, um ${rec.b} ${rec.m} usado pede em mediana ${FM}, com um intervalo típico entre ${FL} e ${FH}. É o preço pedido no mercado hoje, não o valor de uma viatura concreta. Estimativa independente e indicativa.`,
    ),
    faq(
      `O preço mediano de um ${rec.b} ${rec.m} é o preço de venda?`,
      `Não. Mostramos a mediana e o intervalo dos preços PEDIDOS em ${rec.n} anúncios ativos do OLX, não preços de venda fechados. O valor real depende de quilómetros, estado, extras, histórico e de ser importado com ISV por pagar.`,
    ),
  ];
  if (rec.fl != null && rec.fh != null) {
    faqEntries.push(faq(
      `Qual é o intervalo de preços de um ${rec.b} ${rec.m} usado?`,
      `Metade dos ${rec.b} ${rec.m} anunciados no OLX pede entre ${FL} e ${FH} (intervalo interquartil P25–P75)${yrRange ? `, para anos ${yrRange}` : ""}. Fora deste intervalo ficam os 25% mais baratos e os 25% mais caros.`,
    ));
  }
  if (lqRec) {
    faqEntries.push(faq(
      `Quanto tempo demora a vender um ${rec.b} ${rec.m} em Portugal?`,
      `${Math.round(lqRec.s30 * 100)} em cada 100 anúncios de ${rec.b} ${rec.m} são retirados pelo vendedor no primeiro mês${lqRec.md != null ? `, com uma mediana de ${lqRec.md} dias` : ""}, medido em ${lqRec.n} anúncios acompanhados até ao fim. Um anúncio que acaba no fim do prazo sem ser renovado conta como carro por vender, e retirar o anúncio também não prova a venda.`,
    ));
  } else if (rec.sd != null && rec.sn != null) {
    faqEntries.push(faq(
      `Quanto tempo demora a vender um ${rec.b} ${rec.m} em Portugal?`,
      `Um ${rec.b} ${rec.m} vende, em mediana, em cerca de ${rec.sd} dias no OLX, medido numa amostra de ${rec.sn} vendas deste modelo. Modelos que demoram mais a vender costumam exigir preço mais agressivo.`,
    ));
  }
  if (rec.kmm != null) {
    faqEntries.push(faq(
      `Qual é a quilometragem típica de um ${rec.b} ${rec.m} à venda?`,
      `A quilometragem mediana dos ${rec.b} ${rec.m} anunciados é de ${fmtKm(rec.kmm)}${yrRange ? `, para anos ${yrRange}` : ""}. Acima desse valor espera-se um preço abaixo da mediana, e vice-versa.`,
    ));
  }
  if (hasG) {
    faqEntries.push(faq(
      `O ${rec.b} ${rec.m} está caro ou barato neste momento?`,
      `O preço pedido em mercado (${FM}) compara com um valor justo estimado de ${fmtEur(rec.gm)} (intervalo ${fmtEur(rec.gl)} a ${fmtEur(rec.gh)}), calculado pelo nosso modelo para quilometragem e specs típicas deste modelo. Para uma leitura da tua viatura concreta é preciso avaliar o anúncio específico.`,
    ));
  }

  const jsonLd = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Dataset",
        // Те же условия, что и на /pt/metodologia#licenca. Строкой, а не импортом
        // из seo-pages.js: зависимость между модулями односторонняя.
        "license": `https://${host}/pt/metodologia#licenca`,
        "name": `Preços de ${rec.b} ${rec.m} usado em Portugal`,
        "description": `Resumo estatístico (mediana, P25–P75) de ${rec.n} anúncios ativos de ${rec.b} ${rec.m} no OLX Portugal e no Standvirtual, por ano.`,
        "creator": { "@type": "Organization", "name": "Carsbuyer" },
        "isAccessibleForFree": true,
        "temporalCoverage": yrRange ? `${yr0}/${yr1}` : undefined,
        "variableMeasured": hasG ? ["Preço pedido (EUR)", "Valor justo estimado (EUR)"] : "Preço pedido (EUR)",
        "dateModified": builtAt || undefined,
        "url": canonical,
        ...(altJson ? {
          "distribution": {
            "@type": "DataDownload",
            "encodingFormat": "application/json",
            "contentUrl": altJson,
          },
        } : {}),
      },
      // AggregateOffer over the asking prices, NOT a Product.
      //
      // Product/Offer would assert that we sell these cars; we don't, and
      // marking up merchandise you don't sell is what earns a manual action.
      // AggregateOffer with lowPrice/highPrice/offerCount and no seller is the
      // accurate description of what this page holds: the range of asking
      // prices across N third-party listings. itemOffered names the vehicle so
      // the offer isn't floating free of its subject.
      {
        "@type": "AggregateOffer",
        "priceCurrency": "EUR",
        "lowPrice": rec.fl, "highPrice": rec.fh, "offerCount": rec.n,
        "url": canonical,
        "itemOffered": {
          "@type": "Car",
          "name": `${rec.b} ${rec.m}`,
          "brand": { "@type": "Brand", "name": rec.b },
          "model": rec.m,
          ...(rec.kmm != null ? {
            "mileageFromOdometer": { "@type": "QuantitativeValue", "value": rec.kmm, "unitCode": "KMT" },
          } : {}),
          ...(Array.isArray(rec.fu) && rec.fu.length ? { "fuelType": rec.fu[0][0] } : {}),
        },
      },
      {
        "@type": "BreadcrumbList",
        "itemListElement": [
          { "@type": "ListItem", "position": 1, "name": "Início", "item": `https://${host}/pt` },
          { "@type": "ListItem", "position": 2, "name": "Preços", "item": `https://${host}/pt/precos` },
          { "@type": "ListItem", "position": 3, "name": `${rec.b} ${rec.m}` },
        ],
      },
      // FAQPage — the H1 is a literal question; every answer mirrors a figure
      // the page already shows (no content mismatch) and can win a FAQ rich
      // result. Generative engines cite data-backed Q&A far more readily than
      // prose, but only entries whose numbers actually exist are emitted:
      // a fabricated answer is worse than a missing one, and a model with no
      // sell-speed sample must not claim one.
      { "@type": "FAQPage", "mainEntity": faqEntries },
    ],
  };
  return layout({
    title: `${rec.b} ${rec.m} usado: preço ${FM}${monthTag(builtAt) ? ` em ${monthTag(builtAt)}` : ""} (${rec.n} anúncios)`,
    description: `${rec.b} ${rec.m} usado em Portugal: preço mediano ${FM} (intervalo ${FL}–${FH}), com base em ${rec.n} anúncios ativos no OLX. Preços por ano e avaliação independente grátis.`,
    canonical, jsonLd, body, zone: "all", nav: "precos", depositCount, index: true, host, altJson, googleIndex,
  });
}

// ── Models hub (/pt/precos) — the crawl spine: one link to every model page ──
export function renderModelsHub({ models, depositCount, builtAt, host, districts = [] }) {
  const FRESH = fmtBuilt(builtAt);
  // models = [{slug, b, m, fm, n}], pre-sorted by the worker. Group by brand.
  const byBrand = new Map();
  for (const m of models) {
    if (!byBrand.has(m.b)) byBrand.set(m.b, []);
    byBrand.get(m.b).push(m);
  }
  const brands = [...byBrand.keys()].sort((a, b) => a.localeCompare(b, "pt"));
  const groups = brands.map(b => {
    const chips = byBrand.get(b).map(m => {
      const chip = `<a class="mchip" href="/pt/preco/${encodeURIComponent(m.slug)}">${escapeHtml(m.m)} <span class="mut">· mediana ${fmtEur(m.fm)} · ${m.n}</span></a>`;
      const years = (m.ys || []).length
        ? `<div class="myears">${m.ys.map(y =>
            `<a href="/pt/preco/${encodeURIComponent(m.slug)}/${y}">${y}</a>`).join("")}</div>`
        : "";
      return `<div class="mitem${years ? " has-years" : ""}">${chip}${years}</div>`;
    }).join("");
    return `<div style="margin-bottom:22px;"><h2 class="sec-label" style="margin:0 0 10px;">${escapeHtml(b)}</h2><div class="mchips">${chips}</div></div>`;
  }).join("");

  const body = `
    <section class="hero" style="padding-bottom:18px;">
      <div class="hero-copy" style="max-width:760px;">
        <div class="eyebrow" style="margin-bottom:18px;"><span class="e-dot"></span><span class="mono">${models.length} MODELOS · OLX E STANDVIRTUAL${FRESH ? ` · ATUALIZADO A ${FRESH}` : ""}</span></div>
        <h1 class="hero-title" style="font-size:38px;">Preço de carros usados em Portugal por modelo</h1>
        <p class="lede">Avaliação independente a partir de anúncios ativos do OLX. Escolhe o modelo para ver o preço mediano e o intervalo por ano.</p>
        <div class="hero-actions">
          <a class="btn-dark" href="/pt/avaliar">Avaliar o TEU carro&nbsp;&nbsp;→</a>
          <a class="chip" href="/pt/mercado">Ver mercado</a>
        </div>
        <p style="font-size:13.5px;color:#5B606B;margin:20px 0 0;line-height:1.9;">
          Também aqui:
          <a href="/pt/depreciacao" style="color:#177A47;font-weight:600;">que modelos perdem mais valor</a> ·
          <a href="/pt/liquidez" style="color:#177A47;font-weight:600;">quanto tempo demoram a vender</a> ·
          <a href="/pt/comparar" style="color:#177A47;font-weight:600;">comparações diretas</a> ·
          <a href="/pt/sobrevalorizados" style="color:#177A47;font-weight:600;">pedido vs. valor justo</a> ·
          <a href="/pt/mercado/indice" style="color:#177A47;font-weight:600;">índice semanal</a> ·
          <a href="/pt/metodologia" style="color:#177A47;font-weight:600;">como calculamos</a>
        </p>
      </div>
    </section>
    ${districts.length ? `<section class="section" style="padding:18px 22px 0;max-width:1180px;">
      <h2 class="sec-label" style="margin:0 0 10px;">PREÇOS POR DISTRITO</h2>
      <div class="mchips">${districts.map(d =>
        `<a class="mchip" href="/pt/precos/${encodeURIComponent(d.k)}">${escapeHtml(d.lbl)} <span class="mut">· mediana ${fmtEur(d.fm)} · ${fmtNum(d.n)}</span></a>`).join("")}</div>
    </section>` : ""}
    <section class="section" style="padding:18px 22px 70px;max-width:1180px;">${groups}</section>`;
  const origin = host ? `https://${host}` : "";
  // Lightweight CollectionPage (no 465-item ItemList — the visible mchips + the
  // sitemap already give Google every /pt/preco link; a full ItemList would ~double
  // this page's HTML weight for marginal gain).
  const jsonLd = origin ? {
    "@context": "https://schema.org",
    "@type": "CollectionPage",
    "name": "Preço de carros usados em Portugal por modelo",
    "description": "Preço mediano e intervalo por ano de carros usados em Portugal, a partir de anúncios ativos do OLX.",
    "url": `${origin}/pt/precos`,
    "inLanguage": "pt-PT",
    "isPartOf": { "@id": `${origin}/#site` },
  } : null;
  return layout({
    title: "Preço de carros usados em Portugal por modelo",
    description: "Preço mediano e intervalo por ano de carros usados em Portugal, a partir de anúncios ativos do OLX. Avaliação independente e grátis por modelo.",
    canonical: origin ? `${origin}/pt/precos` : null, jsonLd,
    body, zone: "all", nav: "precos", depositCount, index: true, host,
  });
}

// ── Embeddable widget (/pt/widget/preco/{slug}) — the backlink lever ─────────
// A self-contained, iframe-friendly valuation card any site can embed:
//   <iframe src="https://HOST/pt/widget/preco/opel-corsa" width="340" height="300"
//           style="border:0" loading="lazy"></iframe>
// Own minimal HTML (no shared header/footer/cookie), noindex (the /pt/preco page is
// canonical), and a prominent link back to the full page for attribution.
export function renderModelWidget({ rec, slug, host }) {
  const B = escapeHtml(rec.b), M = escapeHtml(rec.m);
  const hasG = rec.gm != null && rec.gl != null && rec.gh != null;
  const full = `https://${escapeHtml(host)}/pt/preco/${encodeURIComponent(slug)}`;
  const fairRow = hasG ? `
    <div class="w-fair">
      <div class="w-cap">Valor justo estimado</div>
      <div class="w-fair-v">${fmtEur(rec.gm)}</div>
      <div class="w-band">${fmtEur(rec.gl)} – ${fmtEur(rec.gh)}</div>
    </div>` : "";
  const sellRow = rec.sd != null
    ? `<div class="w-sell">Vende, em mediana, em ~${rec.sd} dias no OLX</div>` : "";
  return `<!doctype html><html lang="pt"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,follow">
<link rel="canonical" href="${full}">
<title>${B} ${M}: quanto vale · Carsbuyer</title>
<style>
*{box-sizing:border-box;margin:0}
body{font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:#16181D;background:#fff;padding:14px}
.w-card{border:1px solid #E8E6E1;border-radius:14px;padding:16px 18px;max-width:360px}
.w-eyebrow{font:600 10.5px/1 ui-monospace,monospace;letter-spacing:.08em;color:#177A47;text-transform:uppercase;margin-bottom:10px}
.w-h{font-weight:700;font-size:17px;letter-spacing:-.01em;margin-bottom:12px}
.w-cap{font-size:11px;color:#8A8F98}
.w-ask{font-weight:700;font-size:26px;letter-spacing:-.02em}
.w-band{font-size:12px;color:#5B606B}
.w-fair{margin-top:12px;padding-top:12px;border-top:1px solid #EFECE6}
.w-fair-v{font-weight:700;font-size:20px;color:#177A47;letter-spacing:-.01em}
.w-sell{margin-top:12px;font-size:12.5px;color:#3A3F47}
.w-cta{display:block;margin-top:14px;text-align:center;background:#16181D;color:#fff;text-decoration:none;font-weight:600;font-size:13px;padding:11px;border-radius:9px}
.w-credit{margin-top:9px;text-align:center;font-size:11px;color:#9A9FA8}
.w-credit a{color:#177A47;text-decoration:none;font-weight:600}
.w-note{margin-top:10px;font:400 10.5px/1.5 ui-monospace,monospace;color:#9A9FA8}
</style></head>
<body>
<div class="w-card">
  <div class="w-eyebrow">● Avaliação independente</div>
  <div class="w-h">Quanto vale um ${B} ${M} usado?</div>
  <div class="w-cap">Preço mediano (pedido) · ${rec.n} anúncios OLX</div>
  <div class="w-ask">${fmtEur(rec.fm)}</div>
  <div class="w-band">intervalo ${fmtEur(rec.fl)} – ${fmtEur(rec.fh)}</div>
  ${fairRow}
  ${sellRow}
  <a class="w-cta" href="${full}" target="_blank" rel="noopener">Ver avaliação completa&nbsp;&nbsp;→</a>
  <div class="w-credit">via <a href="${full}" target="_blank" rel="noopener">Carsbuyer</a></div>
  <div class="w-note">Preços pedidos em anúncios ativos do OLX — estimativa indicativa, não vinculativa.</div>
</div>
</body></html>`;
}

export const PT_DISTRICTS = [
  "Aveiro", "Beja", "Braga", "Bragança", "Castelo Branco", "Coimbra", "Évora", "Faro",
  "Guarda", "Leiria", "Lisboa", "Portalegre", "Porto", "Santarém", "Setúbal",
  "Viana do Castelo", "Vila Real", "Viseu", "Açores", "Madeira",
];

export function sellerHelpBlock({ slug = "", name = "", year = null, median = null, vender = false, heading = null, standFrom = null }) {
  const q = slug ? `?modelo=${encodeURIComponent(slug)}${year ? `&ano=${encodeURIComponent(String(year))}` : ""}` : "";
  const href = (vender && slug) ? `/pt/vender/${encodeURIComponent(slug)}` : `/pt/avaliar${q}`;
  const cta = (vender && slug) ? "Quanto pedir e em quantos dias vende" : "Ver o que o mercado pede";
  const what = name ? ` o teu ${escapeHtml(name)}` : " o teu carro";
  return `
      <section id="vender" class="side-card" style="margin-top:16px;">
        <div class="panel-title" style="font-size:16px;margin-bottom:6px;">${heading ? escapeHtml(heading) : `Vais vender${what}?`}</div>
        <p style="font-size:14px;color:#5B606B;margin:0 0 14px;line-height:1.5;">Não compramos carros. O que temos é o que o mercado pede por um carro como o teu${median != null ? `, a começar pela mediana de ${fmtEur(median)}` : ""}: a faixa onde fica metade dos anúncios e quantos dias costuma demorar a sair. Chega para decidires por quanto anunciar.</p>
        <a class="btn-dark" href="${href}" style="display:inline-block;padding:12px 20px;font-size:15px;">${cta}&nbsp;&nbsp;→</a>
        ${standFrom ? `<p style="font-size:13.5px;color:#5B606B;margin:14px 0 0;line-height:1.5;">Não queres esperar pelo comprador? ${standOfferLink({ from: standFrom, slug, year, style: "color:#177A47;font-weight:600;", label: "Pede uma proposta a um stand" })}</p>` : ""}
      </section>`;
}

export function standOfferLink({ from, slug = "", year = null, style = "", label }) {
  const qs = new URLSearchParams({ from });
  if (slug) qs.set("m", slug);
  if (year) qs.set("y", String(year));
  const internal = "try{if(localStorage.getItem('fc_internal')==='1')this.href+='&amp;int=1'}catch(e){}";
  return `<a href="/pt/ir/vender?${escapeHtml(qs.toString())}" rel="nofollow" style="${style}" onclick="${internal}${analyticsCall("sell_intent", { click_source: from, market: "pt" })}">${escapeHtml(label)}&nbsp;→</a>`;
}

export function renderSellIntent({ slug = null, name = "", year = null, vender = false, host = null }) {
  const car = name ? `um ${escapeHtml(name)}${year ? ` de ${year}` : ""}` : "um carro como o teu";
  const priceHref = slug
    ? (vender ? `/pt/vender/${encodeURIComponent(slug)}` : `/pt/avaliar?modelo=${encodeURIComponent(slug)}${year ? `&amp;ano=${year}` : ""}`)
    : "/pt/avaliar#escolher";
  const body = `
    <section class="section" style="padding:36px 22px 70px;max-width:640px;margin:0 auto;">
      <div class="side-card">
        <h1 style="font-size:23px;margin:0 0 10px;">Ainda não temos stands parceiros</h1>
        <p style="font-size:15px;color:#16181D;line-height:1.55;margin:0 0 10px;">Obrigado por nos dizeres. Ainda não há nenhum stand a quem possamos pedir uma proposta por ti: antes de montar isto, estamos a contar quantas pessoas o querem.</p>
        <p style="font-size:14px;color:#5B606B;line-height:1.55;margin:0 0 18px;">Só registámos o clique, sem nada que te identifique: não te pedimos nem guardámos o teu nome, o telefone ou o email. Quando o serviço existir, só passaremos o teu contacto a um stand se o pedires expressamente.</p>
        <div class="panel-title" style="font-size:15px;margin-bottom:8px;">Entretanto, o que já podes fazer</div>
        <ul style="margin:0;padding-left:18px;font-size:14.5px;line-height:1.7;">
          <li><a href="${priceHref}" style="color:#177A47;font-weight:600;">Ver o que o mercado pede por ${car}</a></li>
          <li><a href="/pt/guias/vender-carro-a-stand" style="color:#177A47;font-weight:600;">Como ler a proposta de um stand</a></li>
          <li><a href="/pt/guias/burlas-e-pagamento-seguro" style="color:#177A47;font-weight:600;">Como receber o pagamento sem riscos</a></li>
        </ul>
        <a class="btn-outline" href="/pt/avaliar" style="display:inline-block;margin-top:18px;padding:11px 16px;font-size:14px;">Avaliar outro carro</a>
      </div>
    </section>`;
  return layout({
    title: "Ainda não temos stands parceiros",
    description: "Ainda não temos stands parceiros. Estamos a medir quantas pessoas querem vender o carro a um stand através do Carsbuyer.",
    body, zone: "all", nav: "avaliar", depositCount: null, host,
  });
}

export function historyCheckBlock({ url, reasons = [], price = null, title = null, from = "outro" }) {
  if (!url) return "";
  const href = `/pt/ir/historico?from=${encodeURIComponent(from)}`;
  const items = reasons.filter(Boolean).map(r => `<li style="margin:0 0 4px;">${r}</li>`).join("");
  const head = title || `Antes de pagar${price != null ? ` ${fmtEur(price)}` : ""}, verifica o histórico`;
  return `
        <div style="background:#F4F6FB;border:1px solid #D9E0F0;border-radius:12px;margin-top:16px;padding:14px 16px;">
          <div style="font-weight:600;color:#16181D;font-size:14.5px;">${escapeHtml(head)}</div>
          <p style="font-size:13.5px;color:#5B606B;margin:6px 0 0;line-height:1.5;">Quilómetros reais, sinistros, número de donos e se veio do estrangeiro: o anúncio não diz, o relatório pela matrícula ou pelo VIN diz.${items ? " Neste caso há motivos concretos:" : ""}</p>
          ${items ? `<ul style="margin:8px 0 0;padding-left:18px;font-size:13.5px;color:#16181D;line-height:1.5;">${items}</ul>` : ""}
          <a href="${href}" target="_blank" rel="nofollow noopener"${analyticsClick("history_check", { from })} class="btn-outline" style="display:inline-block;margin-top:12px;padding:10px 16px;font-size:13.5px;">Verificar o histórico do carro&nbsp;&nbsp;↗</a>
          <div class="mono" style="font-size:11px;color:#9A9FA8;margin-top:8px;line-height:1.5;">${HISTORY_AFFILIATE ? "Relatório vendido pela carVertical. Se o comprares por esta ligação, a carVertical paga-nos uma comissão e o preço para ti é o mesmo. Está aqui porque o anúncio não diz estas coisas e o relatório diz." : "Relatório vendido pela carVertical. Não recebemos comissão nem qualquer pagamento por esta ligação; está aqui porque o anúncio não diz estas coisas e o relatório diz."}</div>
        </div>`;
}

export function historyReasons(rec, models) {
  if (!rec) return [];
  const out = [];
  if (rec.imp && rec.ip) out.push("O anúncio indica matrícula estrangeira ou legalização por concluir: confirma a origem, a data de entrada em Portugal e quem paga o ISV.");
  else if (rec.imp) out.push("Carro importado: o que aconteceu antes de entrar em Portugal só aparece num relatório internacional.");
  const mr = (rec.ms && models) ? models[rec.ms] : null;
  let refKm = null, refYear = false;
  if (mr && Array.isArray(mr.yr) && typeof rec.y === "number") {
    const c = mr.yr.find(x => x.y === rec.y);
    if (c && c.km != null) { refKm = c.km; refYear = true; }
  }
  if (refKm == null && mr && mr.kmm != null) refKm = mr.kmm;
  if (refKm != null && rec.km != null && rec.km > 0 && rec.km < refKm * 0.6) {
    out.push(`Marca ${fmtKm(rec.km)}, bem abaixo do habitual para este modelo${refYear ? " e ano" : ""} (${fmtKm(refKm)}): confirma o conta-quilómetros nas inspeções anteriores.`);
  }
  const track = Array.isArray(rec.ph) ? rec.ph : null;
  if (track && track.length >= 3) out.push(`O preço já baixou ${track.length - 1} vezes: pergunta porquê antes de aceitar a descida.`);
  if (rec.dom != null && rec.sd != null && rec.dom > rec.sd * 1.5) {
    out.push(`Está à venda há ${rec.dom} dias, mais do que o normal para o modelo (~${rec.sd}): um carro que não sai costuma ter uma razão.`);
  }
  return out;
}


const AGE_BUCKETS = [[0, 2, "até 2 anos"], [3, 5, "3 a 5 anos"], [6, 9, "6 a 9 anos"], [10, 14, "10 a 14 anos"], [15, 99, "15 anos ou mais"]];

export function weightedMedian(pairs) {
  const v = pairs.filter(p => p[0] != null && isFinite(p[0]) && p[1] > 0).sort((a, b) => a[0] - b[0]);
  const total = v.reduce((s, p) => s + p[1], 0);
  if (!total) return null;
  let acc = 0;
  for (const [value, w] of v) {
    acc += w;
    if (acc >= total / 2) return value;
  }
  return v[v.length - 1][0];
}

export function ageTable(models, builtAt) {
  const refYear = parseInt((builtAt || "").slice(0, 4), 10) || new Date().getUTCFullYear();
  const rows = [];
  for (const [lo, hi, label] of AGE_BUCKETS) {
    const pairs = [];
    let n = 0, modelsIn = new Set();
    for (const [slug, r] of Object.entries(models || {})) {
      for (const c of (Array.isArray(r.yr) ? r.yr : [])) {
        if (typeof c.y !== "number" || !(c.fm > 0) || !(c.n > 0)) continue;
        const age = refYear - c.y;
        if (age < lo || age > hi) continue;
        pairs.push([c.fm, c.n]);
        n += c.n;
        modelsIn.add(slug);
      }
    }
    const med = weightedMedian(pairs);
    if (med != null && n >= 50) rows.push({ label, med, n, models: modelsIn.size });
  }
  return rows;
}

function avaliarFaq(norms) {
  const band = Array.isArray(norms)
    ? norms.find(b => b.lo === 8000) || norms[Math.floor(norms.length / 2)] : null;
  if (!band || band.cu == null) return AVALIAR_FAQ;
  const cut = band.cp != null ? `, e o corte mediano é de ${band.cp.toFixed(1).replace(".", ",")}%` : "";
  const held = normAgeCell(band, 60);
  const tail = held
    ? ` Esperar não ajuda muito: entre os que chegaram aos 60 dias sem mexer no preço, ${Math.round(held[1] * 100)} em cada 100 acabaram por ceder, quase o mesmo que aos 14 dias.`
    : "";
  return AVALIAR_FAQ.concat([[
    "Quanto se costuma baixar no preço de um carro usado?",
    `Depende da faixa de preço e menos do que diz a regra dos dez por cento. Na faixa ${band.lbl}, `
    + `${Math.round(band.cu * 100)} em cada 100 vendedores baixam o preço antes de o carro sair${cut}. `
    + `Medido em ${fmtNum(band.n)} carros do OLX Portugal e do Standvirtual seguidos do primeiro anúncio ao último.${tail}`,
  ]]);
}

function negotiationSection(norms) {
  if (!Array.isArray(norms) || !norms.length) return "";
  const pc = v => `${v.toFixed(1).replace(".", ",")}%`;
  const rows = norms.map(b => {
    const held = normAgeCell(b, 60);
    return `<tr>
      <td>${escapeHtml(b.lbl)}</td>
      <td><b>${Math.round(b.cu * 100)} em 100</b></td>
      <td>${b.cp != null ? pc(b.cp) : "—"}</td>
      <td class="mut">${held ? `${Math.round(held[1] * 100)} em 100` : "—"}</td>
      <td class="mut">${fmtNum(b.n)}</td>
    </tr>`;
  }).join("");
  const total = norms.reduce((s, b) => s + (b.n || 0), 0);
  return `
    <h2 class="fc-h2">Quanto se costuma baixar no preço</h2>
    <p class="fc-p">A regra de bolso diz "oferece menos dez por cento" e não é verdade em faixa nenhuma. Seguimos ${fmtNum(total)} carros do primeiro anúncio ao último e contámos quem acabou por baixar o preço antes de sair, e quanto. Carros caros baixam mais vezes e menos fundo; carros baratos raramente baixam, mas quando baixam é a sério.</p>
    <div class="fc-scroll"><table class="fc-tbl">
      <thead><tr>
        <th>Faixa de preço</th><th>Baixam o preço</th><th>Corte mediano</th>
        <th>Se já passou 60 dias sem baixar</th><th>Carros</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <p class="fc-p">A última coluna é a que interessa quando o anúncio já está parado há semanas: entre os carros que chegaram aos 60 dias com o preço intacto, esta é a fração que ainda acabou por ceder. Aguentar mais tempo quase não muda as probabilidades — quem ia baixar, baixa cedo (a mediana da primeira descida é ao 15.º dia).</p>`;
}

function publishedErrorSection(acc) {
  if (!Array.isArray(acc) || !acc.length) return "";
  const pc = v => `${v.toFixed(1).replace(".", ",")}%`;
  const best = acc.slice().sort((a, b) => a.err - b.err)[0];
  const worst = acc.slice().sort((a, b) => b.err - a.err)[0];
  const total = acc.reduce((s, b) => s + (b.n || 0), 0);
  return `
    <h2 class="fc-h2">Quanto erra esta avaliação</h2>
    <p class="fc-p">Um carro que saiu do OLX sem nunca mexer no preço foi-se pelo que estava escrito: aí o pedido é o preço aceite. Comparámos a nossa estimativa com esse número em ${fmtNum(total)} carros. Na faixa ${escapeHtml(best.lbl)} erramos <b>${pc(best.err)}</b> em mediana; na faixa ${escapeHtml(worst.lbl)}, <b>${pc(worst.err)}</b>${worst.bias > 5 ? ` — e aí lemos sistematicamente <b>acima</b> do mercado, em ${pc(worst.bias)}, que é a razão para não publicarmos estimativa abaixo dos 5 000 €` : ""}. <a href="/pt/metodologia">A tabela completa, faixa a faixa</a>.</p>`;
}

export function avaliarHub({ models, market, stats, builtAt, norms = null, acc = null }) {
  if (!models) return "";
  const pct = x => Math.round(x * 100);
  const rows = ageTable(models, builtAt);
  const tableN = rows.reduce((s, r) => s + r.n, 0);
  const st = stats || {};
  const mk = market || {};
  const ageRows = rows.map(r => `<tr><td>${r.label}</td><td><b>${fmtEur(r.med)}</b></td><td class="mut">${fmtNum(r.n)}</td><td class="mut">${r.models}</td></tr>`).join("");
  const top = Object.entries(models).filter(([, r]) => r.n > 0).sort((a, b) => b[1].n - a[1].n).slice(0, 12)
    .map(([slug, r]) => `<a href="/pt/preco/${encodeURIComponent(slug)}">${escapeHtml(r.b)} ${escapeHtml(r.m)}</a>`).join(" · ");
  const faq = avaliarFaq(norms).map(([q, a]) => `<details class="indep-note" style="margin:0 0 8px;"><summary>${escapeHtml(q)}</summary><p style="margin:8px 0 0;">${escapeHtml(a)}</p></details>`).join("");
  return `
    <section class="section fc-wrap" style="padding-top:34px;">
      <h2 class="fc-h2">Como se calcula o valor de um carro usado em Portugal</h2>
      <p class="fc-p">Não há tabela oficial de valores. O valor de mercado é o que os compradores estão dispostos a pagar por carros como o teu, e a melhor aproximação disponível são os anúncios: o que pedem hoje os vendedores do mesmo modelo e ano, e a que preço esses anúncios acabam por sair. É isso que medimos todos os dias${st.listings ? ` em <b>${fmtNum(st.listings)} anúncios ativos</b> de <b>${st.models} modelos</b>` : ""} no OLX Portugal.</p>
      <ul class="fc-ul">
        <li class="fc-li"><b>Comparáveis.</b> Para cada modelo e ano, a mediana pedida e o intervalo onde fica metade dos anúncios (P25–P75). É o número das <a href="/pt/precos">páginas de preços</a> e da estimativa por modelo e ano acima.</li>
        <li class="fc-li"><b>Valor justo estimado.</b> Um modelo estatístico que corrige a mediana pelos quilómetros, combustível, caixa e região do carro concreto. Só o publicamos quando passa nos nossos testes de confiança; caso contrário ficas com a mediana e dizemos porquê.</li>
        <li class="fc-li"><b>O que o anúncio não diz.</b> Quantas vezes o preço já baixou, há quantos dias está à venda, se o texto fala de avarias, se há indícios de importação com ISV por pagar. É a diferença entre saber o preço e saber quanto pagar.</li>
      </ul>

      ${ageRows ? `<h2 class="fc-h2">Quanto vale um carro usado por idade</h2>
      <p class="fc-p">Mediana dos preços pedidos por ano de matrícula em todos os modelos com página, ${fmtNum(tableN)} anúncios. É uma régua, não uma avaliação: o teu carro vale mais ou menos consoante o modelo, os quilómetros e o estado.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Idade</th><th>Mediana pedida</th><th>Anúncios</th><th>Modelos</th></tr></thead>
        <tbody>${ageRows}</tbody>
      </table></div>` : ""}
      ${st.depMed ? `<p class="fc-p">Por cada ano de idade um carro perde, em mediana, <b>${pct(st.depMed)}%</b> do valor que ainda tem, e o ritmo não abranda com os anos: a percentagem é a mesma aos 4 e aos 12, só os euros são menos. <a href="/pt/depreciacao">Desvalorização por modelo</a>.</p>` : ""}

      <h2 class="fc-h2">O que faz o preço subir ou descer</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Quilómetros.</b> ${st.kmMed ? `A mediana do mercado anda nos ${fmtKm(st.kmMed)}; ` : ""}um carro bem abaixo do habitual para a idade vale mais, e um relatório de histórico confirma que o conta-quilómetros diz a verdade.</li>
        <li class="fc-li"><b>Combustível e caixa.</b> Diesel e gasolina, manual e automática seguram o valor de forma diferente consoante o modelo: <a href="/pt/diesel-ou-gasolina">diesel ou gasolina</a>, <a href="/pt/manual-ou-automatica">manual ou automática</a>.</li>
        <li class="fc-li"><b>Importação.</b> Um carro com matrícula estrangeira vale menos o ISV que falta pagar: <a href="/pt/isv">simulador de ISV</a> e <a href="/pt/importar">quando compensa importar</a>.</li>
        <li class="fc-li"><b>Estado e histórico.</b> Sinistros, número de donos e manutenção não estão no anúncio. Um dano visível desconta mais do que custa a reparar, porque o comprador desconfia do resto.</li>
        ${st.spreadMed ? `<li class="fc-li"><b>A versão e o estado pesam tanto como o modelo.</b> Metade dos anúncios de um mesmo modelo fica numa faixa de cerca de ±${Math.round(st.spreadMed * 50)}% à volta da mediana: é a margem que os quilómetros, a versão e o estado decidem.</li>` : ""}
      </ul>

      ${mk.s30 != null ? `<h2 class="fc-h2">Vais vender? Quanto pedir e quanto tempo demora</h2>
      <p class="fc-p">No conjunto do mercado, os vendedores retiram <b>${pct(mk.s30)} em cada 100</b> anúncios no primeiro mês${mk.md != null ? `, com mediana de <b>${mk.md} dias</b>` : ""}${mk.cu != null ? `; <b>${pct(mk.cu)} em cada 100</b> baixam o preço antes de sair${mk.cp != null ? `, em mediana ${pct(mk.cp)}%` : ""}` : ""}. Começar perto da mediana do teu ano evita a descida. <a href="/pt/vender">Quanto pedir, modelo a modelo</a> · <a href="/pt/liquidez">tempo de venda por modelo</a>.</p>` : ""}

      ${negotiationSection(norms)}
      ${publishedErrorSection(acc)}

      ${top ? `<p class="fc-p"><b>Modelos mais anunciados:</b> ${top}.</p>` : ""}

      <h2 class="fc-h2">Perguntas frequentes</h2>
      ${faq}
    </section>`;
}

export function whatsappShare(text, url) {
  if (!url) return "";
  const msg = `${text} ${url}`.replace(/[\u202f\u00a0]/g, " ");
  const href = "https://wa.me/?text=" + encodeURIComponent(msg);
  return `<a href="${href}" target="_blank" rel="noopener" ${analyticsClick("share", { method: "whatsapp", content_type: "valuation" })} style="display:block;text-align:center;margin-top:12px;padding:10px 14px;border:1px solid #CFE8D8;border-radius:11px;background:#F1FAF4;color:#1B5E3A;font-weight:600;font-size:13.5px;">Partilhar no WhatsApp&nbsp;&nbsp;↗</a>`;
}

export function shareRow(text, url) {
  if (!url) return "";
  const clean = String(text + " " + url).replace(/\s+/g, " ");
  const wa = "https://wa.me/?text=" + encodeURIComponent(clean);
  const tg = "https://t.me/share/url?url=" + encodeURIComponent(url) + "&text=" + encodeURIComponent(text);
  const fb = "https://www.facebook.com/sharer/sharer.php?u=" + encodeURIComponent(url);
  const btn = "flex:1 1 0;padding:10px 6px;border:1px solid #E3E5E9;border-radius:11px;background:#fff;color:#16181D;font-weight:600;font-size:13px;text-align:center;text-decoration:none;display:block;";
  const copied = analyticsCall("share", { method: "copy", content_type: "valuation" });
  return `<div style="display:flex;gap:8px;margin-top:12px;">`
    + `<a href="${wa}" target="_blank" rel="noopener"${analyticsClick("share", { method: "whatsapp", content_type: "valuation" })} style="${btn}">WhatsApp ↗</a>`
    + `<a href="${tg}" target="_blank" rel="noopener"${analyticsClick("share", { method: "telegram", content_type: "valuation" })} style="${btn}">Telegram ↗</a>`
    + `<a href="${fb}" target="_blank" rel="noopener"${analyticsClick("share", { method: "facebook", content_type: "valuation" })} style="${btn}">Facebook ↗</a>`
    + `<button type="button" data-url="${escapeHtml(url)}" onclick="var u=this.getAttribute('data-url');if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(u);}${copied ? copied + ";" : ""}this.textContent='Copiado ✓';var b=this;setTimeout(function(){b.textContent='Copiar';},1500);" style="${btn}cursor:pointer;">Copiar</button>`
    + `</div>`;
}

export function widgetEmbed(slug, host) {
  if (!slug || !host) return "";
  const src = `https://${host}/pt/widget/preco/${encodeURIComponent(slug)}`;
  const full = `https://${host}/pt/preco/${encodeURIComponent(slug)}`;
  const snippet = `<iframe src="${src}" width="340" height="300" style="border:0" loading="lazy"></iframe>`;
  return `<section class="section" style="padding:26px 22px 0;max-width:680px;">`
    + `<div class="exclusive" style="background:#FAFAF8;border:1px solid #EFECE6;align-items:flex-start;">`
    + `<span style="font-size:15px;">🔗</span>`
    + `<span class="x" style="color:#5B606B;"><b style="color:#16181D;">Partilhar este preço noutro site.</b> Cola este código num artigo ou na página do stand: mostra a mediana e liga de volta à avaliação completa.`
    + `<code style="display:block;margin-top:10px;padding:10px 12px;background:#fff;border:1px solid #E3E5E9;border-radius:8px;font-size:12px;word-break:break-all;">${escapeHtml(snippet)}</code>`
    + `<span style="display:block;margin-top:8px;"><a href="${escapeHtml(full)}" style="color:#177A47;font-weight:600;">Ver a página completa&nbsp;→</a> · <a href="${escapeHtml(src)}" target="_blank" rel="noopener" style="color:#177A47;font-weight:600;">Pré-visualizar o widget&nbsp;↗</a></span>`
    + `</span></div></section>`;
}
