import { layout, escapeHtml, fmtEur, fmtKm, analyticsClick } from "./templates.js";
import { crumbs, breadcrumbLd } from "./seo-pages.js";
import { REPORT_PATH, REPORT_PRICE_EUR, REPORT_DATA_SINCE, fmtDate } from "./sinistro.js";

export const VALOR_PATH = "/valor-venal";
export const VALOR_UPDATED = "2026-12-18";
export const VALOR_EXAMPLE = { modelo: "volkswagen-golf", ano: 2015, data: "2026-06-15" };
export const VALOR_FUELS = [
  ["", "Todos"], ["gasolina", "Gasolina"], ["diesel", "Diesel"], ["hibrido", "Híbrido"],
  ["plug-in", "Híbrido plug-in"], ["eletrico", "Elétrico"], ["gpl", "GPL ou GNC"],
];
const MAX_EXAMPLES = 8;
const MIN_RELIABLE = 5;
const DAY_MS = 86400000;

export function dayIndex(d0, iso) {
  return Math.round((Date.parse(`${iso}T00:00:00Z`) - Date.parse(`${d0}T00:00:00Z`)) / DAY_MS);
}

export function isoFromDay(d0, day) {
  return new Date(Date.parse(`${d0}T00:00:00Z`) + day * DAY_MS).toISOString().slice(0, 10);
}

function priceAt(row, day) {
  let p = row[6];
  for (let i = 7; i + 1 < row.length; i += 2) {
    if (row[i] > day) break;
    p = row[i + 1];
  }
  return p;
}

function quantile(sorted, q) {
  if (!sorted.length) return null;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function stats(cars) {
  const p = cars.map(c => c.p).sort((a, b) => a - b);
  return { n: p.length, med: quantile(p, 0.5), p25: quantile(p, 0.25), p75: quantile(p, 0.75) };
}

function onDay(rows, day) {
  const seen = new Set();
  const out = [];
  for (const r of rows || []) {
    if (r[0] > day || r[1] < day) continue;
    if (r[2] != null) {
      const key = `${r[2]}|${r[3]}|${r[4]}|${r[5]}`;
      if (seen.has(key)) continue;
      seen.add(key);
    }
    out.push({ fs: r[0], ls: r[1], km: r[2] == null ? null : r[2] * 1000, fu: r[3], hp: r[4], di: r[5], p: priceAt(r, day) });
  }
  return out;
}

function pickExamples(cars, km) {
  if (cars.length <= MAX_EXAMPLES) return [...cars].sort((a, b) => a.p - b.p);
  let chosen;
  if (km != null) {
    chosen = [...cars].sort((a, b) =>
      (a.km == null) - (b.km == null) || Math.abs((a.km ?? 0) - km) - Math.abs((b.km ?? 0) - km)).slice(0, MAX_EXAMPLES);
  } else {
    const byPrice = [...cars].sort((a, b) => a.p - b.p);
    chosen = Array.from({ length: MAX_EXAMPLES }, (_, i) =>
      byPrice[Math.round(i * (byPrice.length - 1) / (MAX_EXAMPLES - 1))]);
  }
  return chosen.sort((a, b) => a.p - b.p);
}

export function hpBand(hp) {
  return Math.max(Math.round(hp * 0.15), 10);
}

export function marketOnDate(shard, slug, year, iso, { km = null, fuel = 0, hp = null } = {}) {
  const years = shard && shard.m && shard.m[slug];
  const d0 = (shard && shard.d0) || REPORT_DATA_SINCE;
  const day = dayIndex(d0, iso);
  const lastDay = shard && shard.built_at ? dayIndex(d0, String(shard.built_at).slice(0, 10)) : null;
  const keep = c => (!fuel || c.fu === fuel) && (!hp || (c.hp != null && Math.abs(c.hp - hp) <= hpBand(hp)));
  const pick = y => onDay(years && years[String(y)], day).filter(keep);
  const cars = pick(year);
  const all = stats(cars);
  let similar = null;
  if (km != null) {
    const band = Math.max(km * 0.25, 25000);
    const near = cars.filter(c => c.km != null && Math.abs(c.km - km) <= band);
    similar = { band, ...stats(near) };
  }
  const neighbours = [year - 1, year + 1].map(y => ({ y, ...stats(pick(y)) }));
  const unfiltered = fuel || hp ? onDay(years && years[String(year)], day).length : null;
  return {
    d0, day, lastDay, ...all, similar, neighbours, unfiltered,
    examples: pickExamples(cars, km),
    fuels: (shard && shard.fl) || [], districts: (shard && shard.dl) || [],
  };
}

export function parseValorQuery(params, today, models) {
  const raw = k => String(params.get(k) || "").trim();
  const asked = ["modelo", "ano", "data", "km", "combustivel", "cv"].some(k => raw(k) !== "");
  const submitted = raw("data") !== "";
  const q = { slug: raw("modelo").toLowerCase(), year: null, date: raw("data"), km: null, fuel: 0, hp: null, errors: [], asked, ready: false };
  if (!asked) return q;
  const year = parseInt(raw("ano"), 10);
  const maxYear = parseInt(today.slice(0, 4), 10) + 1;
  if (Number.isFinite(year) && year >= 1950 && year <= maxYear) q.year = year;
  const kmDigits = raw("km").replace(/\D/g, "");
  if (kmDigits) {
    const km = parseInt(kmDigits, 10);
    if (km > 0 && km <= 2000000) q.km = km;
  }
  const fuel = VALOR_FUELS.findIndex(([key]) => key && key === raw("combustivel").toLowerCase());
  if (fuel > 0) q.fuel = fuel;
  const hp = parseInt(raw("cv").replace(/\D/g, ""), 10);
  if (hp >= 30 && hp <= 1000) q.hp = hp;
  if (!submitted) {
    if (!models[q.slug]) q.slug = "";
    return q;
  }
  if (!q.slug || !models[q.slug]) q.errors.push("Escolhe a marca e o modelo na lista.");
  if (q.year == null) q.errors.push("Indica o ano do carro.");
  if (!/^\d{4}-\d{2}-\d{2}$/.test(q.date) || q.date < REPORT_DATA_SINCE || q.date > today) {
    q.errors.push(`A data tem de estar entre ${fmtDate(REPORT_DATA_SINCE)} e hoje.`);
  }
  q.ready = !q.errors.length;
  return q;
}

export function valorQueryHref(q) {
  const p = new URLSearchParams({ modelo: q.slug || q.modelo, ano: String(q.year || q.ano), data: q.date || q.data });
  if (q.km) p.set("km", String(q.km));
  if (q.fuel) p.set("combustivel", VALOR_FUELS[q.fuel][0]);
  if (q.hp) p.set("cv", String(q.hp));
  return `/pt${VALOR_PATH}?${p.toString()}`;
}

function versionLabel(q) {
  return [q.fuel ? VALOR_FUELS[q.fuel][1] : "", q.hp ? `${q.hp} cv` : ""].filter(Boolean).join(", ");
}

function reportHref(q, label) {
  const p = new URLSearchParams({ modelo: label, ano: String(q.year), data: q.date, from: "valor-venal" });
  if (q.km) p.set("km", String(q.km));
  const versao = versionLabel(q);
  if (versao) p.set("versao", versao);
  return `/pt${REPORT_PATH}?${p.toString()}#pedido`;
}

const INPUT = "width:100%;box-sizing:border-box;padding:11px 12px;font-size:15px;border:1px solid #C9CDD4;border-radius:8px;background:#fff;color:#14161A;";

function field(label, input, hint = "") {
  return `<label style="display:block;margin:0 0 14px;">
          <span style="display:block;font-size:13.5px;font-weight:600;margin-bottom:5px;">${label}</span>
          ${input}
          ${hint ? `<span style="display:block;font-size:12.5px;color:#5B606B;margin-top:4px;">${hint}</span>` : ""}
        </label>`;
}

function modelOptions(models, selected) {
  const byBrand = new Map();
  for (const [slug, r] of Object.entries(models)) {
    const b = String(r.b || "");
    if (!byBrand.has(b)) byBrand.set(b, []);
    byBrand.get(b).push([slug, String(r.m || slug)]);
  }
  const brands = [...byBrand.keys()].sort((a, b) => a.localeCompare(b, "pt"));
  return [`<option value="">Escolhe o modelo</option>`].concat(brands.map(b => {
    const opts = byBrand.get(b).sort((x, y) => x[1].localeCompare(y[1], "pt"))
      .map(([slug, m]) => `<option value="${escapeHtml(slug)}"${slug === selected ? " selected" : ""}>${escapeHtml(`${b} ${m}`)}</option>`).join("");
    return `<optgroup label="${escapeHtml(b)}">${opts}</optgroup>`;
  })).join("");
}

function queryForm(models, q, today) {
  const v = x => escapeHtml(x == null ? "" : String(x));
  const errorBox = q.errors.length
    ? `<div role="alert" style="background:#FDECEC;border:1px solid #E7A3A3;border-radius:8px;padding:12px 14px;margin:0 0 16px;font-size:14px;color:#7A1F1F;">${q.errors.map(escapeHtml).join("<br>")}</div>`
    : "";
  return `
      <form id="consulta" method="get" action="/pt${VALOR_PATH}" class="side-card" style="margin-top:8px;">
        ${errorBox}
        ${field("Marca e modelo", `<select name="modelo" required style="${INPUT}">${modelOptions(models, q.slug)}</select>`)}
        <div style="display:flex;gap:12px;flex-wrap:wrap;">
          <div style="flex:1 1 120px;">${field("Ano", `<input name="ano" type="number" inputmode="numeric" required min="1950" max="${parseInt(today.slice(0, 4), 10) + 1}" value="${v(q.year)}" placeholder="2015" style="${INPUT}">`)}</div>
          <div style="flex:1 1 160px;">${field("Data", `<input name="data" type="date" required min="${REPORT_DATA_SINCE}" max="${today}" value="${v(q.date)}" style="${INPUT}">`, "Por exemplo, o dia do acidente.")}</div>
          <div style="flex:1 1 120px;">${field("Quilómetros", `<input name="km" inputmode="numeric" maxlength="9" value="${v(q.km)}" placeholder="150000" style="${INPUT}">`, "Opcional.")}</div>
        </div>
        <div style="display:flex;gap:12px;flex-wrap:wrap;">
          <div style="flex:1 1 160px;">${field("Combustível", `<select name="combustivel" style="${INPUT}">${VALOR_FUELS.map(([key, label], i) =>
            `<option value="${key}"${i === q.fuel ? " selected" : ""}>${label}</option>`).join("")}</select>`, "Opcional.")}</div>
          <div style="flex:1 1 160px;">${field("Potência (cv)", `<input name="cv" inputmode="numeric" maxlength="4" value="${v(q.hp)}" placeholder="110" style="${INPUT}">`, "Opcional. Separa versões do mesmo modelo.")}</div>
        </div>
        <button type="submit" class="btn-dark" style="width:100%;padding:13px 18px;font-size:15.5px;border:0;cursor:pointer;">Ver anúncios desse dia&nbsp;&nbsp;→</button>
      </form>`;
}

function onlineSpan(res, c) {
  const from = fmtDate(isoFromDay(res.d0, c.fs));
  const still = res.lastDay != null && c.ls >= res.lastDay - 1;
  return still ? `desde ${from}, ainda à venda` : `${from} a ${fmtDate(isoFromDay(res.d0, c.ls))}`;
}

function resultBlock(q, res, label) {
  const when = fmtDate(q.date);
  const versao = versionLabel(q);
  const head = `<h2 class="fc-h2" style="margin-top:28px;">${escapeHtml(label)} de ${q.year}${versao ? ` (${escapeHtml(versao)}${q.hp ? `, mais ou menos ${hpBand(q.hp)} cv` : ""})` : ""} à venda em ${when}</h2>`;
  const wider = res.unfiltered != null && res.unfiltered > res.n
    ? `<p class="fc-p" style="font-size:13.5px;color:#5B606B;">Sem o filtro de ${q.fuel && q.hp ? "combustível e potência" : q.fuel ? "combustível" : "potência"} havia ${res.unfiltered} anúncios deste modelo e ano nesse dia. <a href="${escapeHtml(valorQueryHref({ slug: q.slug, year: q.year, date: q.date, km: q.km }))}">Ver todos</a></p>` : "";
  const report = reportHref(q, label);
  const cta = (text) => `
      <div class="side-card" style="margin-top:16px;">
        <div class="panel-title" style="font-size:17px;margin-bottom:8px;">Para juntar à reclamação</div>
        <p class="fc-p">${text}</p>
        <a href="${escapeHtml(report)}" class="btn-dark" style="display:block;text-align:center;padding:13px 18px;font-size:15.5px;margin-top:10px;"${analyticsClick("report_cta", { click_source: "valor_venal", market: "pt" })}>Pedir o relatório com estes dados&nbsp;&nbsp;→</a>
        <p style="font-size:12.5px;color:#5B606B;margin:10px 0 0;line-height:1.45;">A verificação antes de pagar é grátis. O relatório custa ${REPORT_PRICE_EUR} € com fatura-recibo.</p>
      </div>`;
  const neighbours = res.neighbours.filter(nb => nb.n > 0).map(nb =>
    `<a href="${escapeHtml(valorQueryHref({ ...q, year: nb.y }))}">${nb.y}</a>: ${nb.n} ${nb.n === 1 ? "anúncio" : "anúncios"}, mediana ${fmtEur(nb.med)}`);
  const neighbourLine = neighbours.length
    ? `<p class="fc-p">No mesmo dia, anos vizinhos: ${neighbours.join(" · ")}.</p>` : "";
  if (!res.n) {
    return head + `
      <p class="fc-p">Não encontrámos anúncios de ${escapeHtml(label)} de ${q.year}${versao ? ` (${escapeHtml(versao)})` : ""} no OLX nem no Standvirtual em ${when}.</p>
      ${wider}${neighbourLine}` + cta(`No relatório procuramos com critérios mais largos, como anos vizinhos e versões com o mesmo motor, e dizemos-te antes de pagares se há comparáveis suficientes.`);
  }
  const fuel = c => escapeHtml(res.fuels[c.fu] || "—");
  const district = c => escapeHtml(c.di == null ? "—" : (res.districts[c.di] || "—"));
  const rows = res.examples.map(c => `
          <tr><td><b>${fmtEur(c.p)}</b></td><td>${c.km == null ? "—" : fmtKm(c.km)}</td><td>${fuel(c)}</td><td>${c.hp ? `${c.hp} cv` : "—"}</td><td>${district(c)}</td><td>${onlineSpan(res, c)}</td></tr>`).join("");
  const thin = res.n < MIN_RELIABLE
    ? `<p class="fc-p" style="color:#7A4B00;">Com ${res.n} ${res.n === 1 ? "anúncio" : "anúncios"} a mediana muda muito com um só carro. Vê também os anos vizinhos.</p>` : "";
  const sim = res.similar && res.similar.n >= 3
    ? `<p class="fc-p">Com quilometragem parecida à indicada (${fmtKm(q.km)}, mais ou menos ${fmtKm(res.similar.band)}): <b>${res.similar.n} anúncios</b>, mediana <b>${fmtEur(res.similar.med)}</b>.</p>`
    : (res.similar ? `<p class="fc-p">${res.similar.n === 0 ? "Não havia anúncios" : `Havia só ${res.similar.n} ${res.similar.n === 1 ? "anúncio" : "anúncios"}`} com quilometragem parecida à indicada (${fmtKm(q.km)}) nesse dia, por isso mostramos os mais próximos.</p>` : "");
  const range = res.n >= 4
    ? ` Metade pedia entre <b>${fmtEur(res.p25)}</b> e <b>${fmtEur(res.p75)}</b>.` : "";
  return head + `
      <p class="fc-p"><b>${res.n} ${res.n === 1 ? "anúncio" : "anúncios"}</b> no OLX e no Standvirtual nesse dia, com preço pedido mediano de <b>${fmtEur(res.med)}</b>.${range}</p>
      ${sim}${thin}${wider}
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Preço pedido nesse dia</th><th>Km</th><th>Combustível</th><th>Potência</th><th>Distrito</th><th>Online</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      ${res.n > res.examples.length ? `<p class="fc-p" style="font-size:13.5px;color:#5B606B;">Mostramos ${res.examples.length} dos ${res.n} anúncios${q.km ? ", os de quilometragem mais próxima" : ", espalhados pelo intervalo de preços"}.</p>` : ""}
      ${neighbourLine}` + cta(`O relatório traz ${res.n === 1 ? "este anúncio" : `os ${res.n} anúncios`} com versão, ligação e histórico de preço, os anúncios repetidos contados uma vez, as datas de recolha antes e depois do dia pedido e um modelo de carta à seguradora com estes números.`);
}

export function renderValorVenal({ host, today, models = {}, q, res = null, missing = false }) {
  const canonical = `https://${host}/pt${VALOR_PATH}`;
  const trail = [{ name: "Início", href: "/pt" }, { name: "Valor venal numa data" }];
  const rec = q.slug ? models[q.slug] : null;
  const label = rec ? `${rec.b} ${rec.m}` : "";
  let result = "";
  if (q.ready && missing) {
    result = `<p class="fc-p" role="status" style="margin-top:20px;">O arquivo de anúncios não respondeu. Tenta de novo dentro de alguns minutos.</p>`;
  } else if (q.ready && res) {
    result = resultBlock(q, res, label);
  }
  const example = valorQueryHref(VALOR_EXAMPLE);
  const body = crumbs(trail) + `
    <section class="section fc-wrap" style="padding-top:16px;">
      <h1 class="fc-h1">Valor venal numa data: que carros iguais ao teu estavam à venda nesse dia</h1>
      <p class="fc-p">Escolhe o modelo, o ano e a data, por exemplo o dia do acidente. Mostramos quantos carros desse modelo e ano estavam anunciados no OLX e no Standvirtual nesse dia, a mediana e o intervalo dos preços pedidos e alguns dos anúncios. É grátis e não pede registo. Há dados desde ${fmtDate(REPORT_DATA_SINCE)}.</p>
      ${queryForm(models, q, today)}
      ${result}
      ${q.asked ? "" : `<p class="fc-p" style="margin-top:14px;">Exemplo: <a href="${escapeHtml(example)}">Volkswagen Golf de 2015 em 15/06/2026</a></p>`}

      <h2 class="fc-h2">Para que serve</h2>
      <p class="fc-p">Na perda total, o valor venal é o valor de substituição do carro no momento anterior ao acidente (artigo 41.º, n.º 2, do Decreto-Lei n.º 291/2007). Para o contestar, advogados e mediadores de seguros aconselham juntar anúncios de carros equivalentes. O problema é que, quando chega a proposta, os anúncios do dia do acidente já saíram dos sites. Nós guardamos todos os dias os anúncios de carros usados do OLX e do Standvirtual, por isso conseguimos mostrar o mercado de uma data passada.</p>

      <h2 class="fc-h2">Como lemos os dados</h2>
      <ul class="fc-ul">
        <li class="fc-li">Os preços são <b>pedidos</b> nos anúncios, não preços de venda. Para o valor de substituição é isto que conta, porque é o que custaria comprar um carro igual nesse dia.</li>
        <li class="fc-li">Um carro conta num dia se o anúncio estava online entre a data de publicação e a última vez que o vimos. O preço é o último que registámos até esse dia.</li>
        <li class="fc-li">Um carro anunciado no OLX e no Standvirtual conta uma vez.</li>
        <li class="fc-li">Comparamos por modelo e ano e, se indicares, por combustível e potência. Versão e equipamento ficam para o <a href="/pt${REPORT_PATH}">relatório</a>, onde cada anúncio vem com a sua ligação.</li>
        <li class="fc-li">Só Portugal e só desde ${fmtDate(REPORT_DATA_SINCE)}. Houve dias sem recolha, e nesses dias podem faltar anúncios.</li>
      </ul>

      <h2 class="fc-h2">Guias para quem teve uma perda total</h2>
      <ul class="fc-ul">
        <li class="fc-li"><a href="/pt/guias/perda-total-contestar-valor-venal">Como contestar o valor venal proposto pela seguradora</a></li>
        <li class="fc-li"><a href="/pt/guias/quando-e-perda-total">Quando há perda total: a regra dos 100% e dos 120% com contas</a></li>
        <li class="fc-li"><a href="/pt/guias/carta-seguradora-contestar-perda-total">Modelo de carta para contestar a proposta</a></li>
      </ul>
      <p class="fc-p" style="margin-top:18px;"><a href="/pt/metodologia">Metodologia</a> · <a href="/pt/sobre">Quem somos</a> · <a href="mailto:ola@carsbuyer.org">ola@carsbuyer.org</a></p>
    </section>
    <div style="height:60px;"></div>`;
  return layout({
    title: q.ready && label ? `${label} de ${q.year}: anúncios em ${fmtDate(q.date)}` : "Valor venal do carro numa data passada: anúncios desse dia",
    description: `Escolhe o modelo, o ano e a data do sinistro e vê quantos carros iguais estavam à venda no OLX e no Standvirtual nesse dia, com a mediana e o intervalo dos preços. Grátis, com dados desde ${fmtDate(REPORT_DATA_SINCE)}.`,
    canonical, body, zone: "all", nav: null, depositCount: null, index: !q.asked, host,
    jsonLd: {
      "@context": "https://schema.org",
      "@graph": [
        {
          "@type": "WebApplication", "url": canonical, "inLanguage": "pt-PT",
          "name": "Valor venal numa data: anúncios de carros usados desse dia",
          "applicationCategory": "UtilitiesApplication", "operatingSystem": "Web",
          "isAccessibleForFree": true, "areaServed": "PT",
          "offers": { "@type": "Offer", "price": "0", "priceCurrency": "EUR" },
          "provider": { "@type": "Organization", "name": "Carsbuyer", "url": `https://${host}/` },
        },
        breadcrumbLd(host, trail),
      ],
    },
  });
}
