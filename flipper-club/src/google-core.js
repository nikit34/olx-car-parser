const MARKETS = new Set(["pt", "de", "fr", "it"]);
const GUIDE_SEGMENTS = new Set(["guias", "ratgeber", "guides", "guide"]);
const REGION_SEGMENTS = new Set(["regionen", "regions", "regioni"]);
const MODEL_SEGMENTS = new Set(["preco", "preis", "cote", "prezzo"]);

export const GOOGLE_CORE_SINCE = "2026-12-04";

let ENABLED = true;
export function setGoogleCore(v) {
  ENABLED = String(v == null ? "" : v).trim().toLowerCase() !== "off";
}
export function googleCoreEnabled() {
  return ENABLED;
}

let CORE_MODELS = 20;
export function setGoogleCoreModels(n) {
  const v = parseInt(n, 10);
  CORE_MODELS = Number.isFinite(v) && v >= 0 ? v : 20;
}

function rank(rec) {
  return (rec && (rec.ns || rec.n)) || 0;
}

let _key = null, _val = null;
export function googleCoreSlugs(models, builtAt) {
  if (!models) return new Set();
  const key = `${builtAt || ""}:${Object.keys(models).length}:${CORE_MODELS}`;
  if (_key === key && _val) return _val;
  _val = new Set(Object.entries(models)
    .sort((a, b) => rank(b[1]) - rank(a[1]) || (a[0] < b[0] ? -1 : 1))
    .slice(0, CORE_MODELS)
    .map(([slug]) => slug));
  _key = key;
  return _val;
}

export function googleCorePath(path, coreSlugs = null) {
  if (typeof path !== "string" || !path.startsWith("/")) return false;
  const parts = path.split("?")[0].split("/").filter(Boolean);
  if (!parts.length || !MARKETS.has(parts[0])) return false;
  const pt = parts[0] === "pt";
  const rest = parts.slice(1);
  if (rest.length <= 1) return true;
  if (rest.length !== 2) return false;
  const [seg, leaf] = rest;
  if (GUIDE_SEGMENTS.has(seg)) return true;
  if (pt && seg === "precos") return true;
  if (!pt && REGION_SEGMENTS.has(seg)) return true;
  if (pt && seg === "mercado" && leaf === "indice") return true;
  if (pt && MODEL_SEGMENTS.has(seg) && coreSlugs) {
    let slug = leaf;
    try { slug = decodeURIComponent(leaf); } catch (_) { slug = leaf; }
    return coreSlugs.has(slug);
  }
  return false;
}
