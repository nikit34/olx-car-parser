import { layout, escapeHtml, fmtEur, fmtNum } from "./templates.js";
import { crumbs, breadcrumbLd, monthLabel } from "./seo-pages.js";
import { VALOR_PATH } from "./valor-venal.js";
import { fmtDate } from "./sinistro.js";

export const USADOS_YEAR = 2026;
export const USADOS_PATH = `/carros-usados-${USADOS_YEAR}`;
export const USADOS_UPDATED = "2026-12-19";
const MIN_BAND_CELLS = 30;

const FUEL_ORDER = ["Diesel", "Gasolina", "Elétrico", "Híbrido plug-in", "Híbrido", "GPL ou GNC"];

export function pct(v, { sign = false } = {}) {
  if (v == null || !Number.isFinite(v)) return "n/d";
  const s = Math.abs(v).toFixed(1).replace(".", ",");
  if (!sign) return `${v < 0 ? "-" : ""}${s}%`;
  return `${v > 0 ? "+" : v < 0 ? "-" : ""}${s}%`;
}

function bandLabel(key) {
  const [lo, hi] = key.split(/[-+]/).filter(Boolean).map(Number);
  if (key.endsWith("+")) return `mais de ${fmtEur(lo)}`;
  if (!lo) return `até ${fmtEur(hi)}`;
  return `${fmtEur(lo)} a ${fmtEur(hi)}`;
}

function daysLabel(key) {
  if (key.endsWith("+")) return `mais de ${key.slice(0, -1) - 1} dias`;
  const [lo, hi] = key.split("-");
  return `${lo} a ${hi} dias`;
}

function bar(v, scale, color) {
  if (v == null || !Number.isFinite(v)) return "";
  const w = Math.max(2, Math.round(Math.abs(v) * scale));
  return `<span aria-hidden="true" style="display:inline-block;height:10px;width:${w}px;background:${color};border-radius:2px;vertical-align:middle;"></span>`;
}

function modelLabel(models, slug) {
  const r = models[slug];
  if (r && r.b && r.m) return `${r.b} ${r.m}`;
  return slug.split("-").map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
}

export function usadosHeadline(doc) {
  const ch = doc.change;
  const t = doc.typical || {};
  const parts = [`${fmtNum(doc.ads)} anúncios do OLX e do Standvirtual`];
  if (t.price) parts.push(`preço pedido mediano de ${fmtEur(t.price)}`);
  if (t.age != null && t.km) parts.push(`carro típico com ${t.age} anos e ${fmtNum(t.km)} km`);
  if (doc.cuts && doc.cuts.share != null) parts.push(`${pct(doc.cuts.share)} baixaram o preço`);
  if (ch && ch.pct != null) {
    parts.push(`o mesmo modelo e ano pedia ${pct(Math.abs(ch.pct))} ${ch.pct < 0 ? "menos" : "mais"} em ${monthLabel(ch.to).replace(/ de \d{4}$/, "")} do que em ${monthLabel(ch.from).replace(/ de \d{4}$/, "")}`);
  }
  return parts.join(", ");
}

function agingVerdict(change, aging) {
  const drop = -change;
  if (drop > aging + 1) return "O que passa disso é o mercado a pedir menos pelo mesmo carro.";
  if (drop < aging - 1) return "A descida ficou abaixo do que o envelhecimento explicaria.";
  return "A descida é do tamanho do que o envelhecimento explica.";
}

function regionsVerdict(rows) {
  const main = rows.filter(([name]) => !name.startsWith("Ilha"));
  const isl = rows.filter(([name]) => name.startsWith("Ilha"));
  const parts = [];
  if (main.length) {
    const vals = main.map(r => r[1]);
    parts.push(`No continente, a diferença vai de ${pct(Math.min(...vals), { sign: true })} a ${pct(Math.max(...vals), { sign: true })}.`);
  }
  if (isl.length) {
    parts.push(`Nas ilhas: ${isl.map(([name, v]) => `${name.replace(/^Ilha d[aeo]s? /, "")} ${pct(v, { sign: true })}`).join(", ")}.`);
  }
  return parts.join(" ");
}

function changeSection(doc) {
  const ch = doc.change;
  if (!ch) return "";
  const fromL = monthLabel(ch.from);
  const toL = monthLabel(ch.to);
  const [fy, fm] = ch.from.split("-").map(Number);
  const [ty, tm] = ch.to.split("-").map(Number);
  const months = (ty - fy) * 12 + (tm - fm);
  const step = doc.age_step && doc.age_step.pct;
  const aging = step != null && step < 0 ? (1 - Math.pow(1 + step / 100, months / 12)) * 100 : null;
  const scale = 12;
  const rows = ch.by_month.map(([m, v]) => `<tr><td>${escapeHtml(monthLabel(m))}</td><td>${m === ch.from ? "base" : pct(v, { sign: true })}</td><td>${m === ch.from ? "" : bar(v, scale, v < 0 ? "#177A47" : "#B4551F")}</td></tr>`).join("");
  const bands = (ch.by_band || []).filter(b => b[2] >= MIN_BAND_CELLS && b[1] != null);
  const bandRows = bands.map(([k, v, n]) => `<tr><td>${escapeHtml(bandLabel(k))}</td><td>${pct(v, { sign: true })}</td><td class="mut">${fmtNum(n)}</td></tr>`).join("");
  const ci = ch.lo != null && ch.hi != null ? ` O intervalo de confiança de 95% vai de ${pct(ch.lo, { sign: true })} a ${pct(ch.hi, { sign: true })}.` : "";
  return `
    <section class="section fc-wrap">
      <h2 class="fc-h2">Como mudaram os preços pedidos</h2>
      <p class="fc-p">Comparamos os carros anunciados pela primeira vez em cada mês com os anunciados em ${escapeHtml(fromL)}, sempre do mesmo modelo e do mesmo ano. Assim, um mês com mais carros caros não parece um mês de subida. Em ${escapeHtml(toL)}, o mesmo modelo do mesmo ano entrava no mercado a pedir ${pct(Math.abs(ch.pct))} ${ch.pct < 0 ? "menos" : "mais"} do que em ${escapeHtml(fromL)}.${ci} A comparação usa ${fmtNum(ch.cells)} combinações de modelo e ano com pelo menos 5 anúncios novos nos dois meses.</p>
      ${aging != null ? `<p class="fc-p">Parte da mudança é o próprio envelhecimento. Entre anos seguidos do mesmo modelo, o carro um ano mais velho pede em média ${pct(Math.abs(step))} menos, o que em ${months} meses daria cerca de ${pct(aging)}. ${agingVerdict(ch.pct, aging)}</p>` : ""}
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Mês</th><th>Preço pedido face a ${escapeHtml(fromL)}</th><th></th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      ${bandRows ? `<p class="fc-p" style="margin-top:16px;">A mesma comparação por faixa de preço, conforme o preço pedido em ${escapeHtml(fromL)}.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Faixa</th><th>Mudança</th><th>Modelos e anos comparados</th></tr></thead>
        <tbody>${bandRows}</tbody></table></div>` : ""}
    </section>`;
}

function cutsSection(doc) {
  const c = doc.cuts;
  if (!c) return "";
  const rows = (c.by_days || []).map(([k, v, n]) => `<tr><td>${escapeHtml(daysLabel(k))}</td><td>${pct(v)}</td><td>${bar(v, 2, "#5B606B")}</td><td class="mut">${fmtNum(n)}</td></tr>`).join("");
  return `
    <section class="section fc-wrap">
      <h2 class="fc-h2">Quantos baixaram o preço</h2>
      <p class="fc-p">Dos ${fmtNum(c.ads)} anúncios que saíram do site durante o ano, ${pct(c.share)} baixaram o preço pelo menos uma vez antes de sair. Quem baixou, baixou em mediana ${pct(c.median_pct)}, ou seja ${fmtEur(c.median_eur)}. Quanto mais tempo o anúncio fica online, mais provável é a descida.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Tempo online</th><th>Baixaram o preço</th><th></th><th>Anúncios</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="fc-p" style="margin-top:12px;">Um anúncio que sai do site não foi necessariamente vendido. No OLX, os anúncios expiram ao fim de 30 dias se o vendedor não os renovar.</p>
    </section>`;
}

function fuelSection(doc) {
  const f = doc.fuel;
  if (!f || !f.all || !f.all.length) return "";
  const all = Object.fromEntries(f.all);
  const young = Object.fromEntries(f.young || []);
  const keys = FUEL_ORDER.filter(k => all[k] != null || young[k] != null);
  const rows = keys.map(k => `<tr><td>${escapeHtml(k)}</td><td>${pct(all[k])}</td><td>${pct(young[k])}</td></tr>`).join("");
  const elec = ["Elétrico", "Híbrido plug-in", "Híbrido"].reduce((s, k) => s + (young[k] || 0), 0);
  return `
    <section class="section fc-wrap">
      <h2 class="fc-h2">Gasóleo, gasolina e elétricos</h2>
      <p class="fc-p">No total, ${pct(all.Diesel)} dos carros usados anunciados são a gasóleo. Entre os carros de ${f.young_from} ou mais novos, ${pct(elec)} são elétricos ou híbridos.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Combustível</th><th>Todos os anúncios</th><th>Carros de ${f.young_from} ou mais novos</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
    </section>`;
}

function regionsSection(doc) {
  const r = doc.regions || [];
  if (!r.length) return "";
  const rows = r.map(([name, v, n]) => `<tr><td>${escapeHtml(name)}</td><td>${pct(v, { sign: true })}</td><td class="mut">${fmtNum(n)}</td></tr>`).join("");
  return `
    <section class="section fc-wrap">
      <h2 class="fc-h2">Onde se pede mais pelo mesmo carro</h2>
      <p class="fc-p">Para cada anúncio, comparamos o preço pedido com a mediana do país para o mesmo modelo e ano. A tabela mostra a diferença mediana por distrito e ilha. ${regionsVerdict(r)}</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Distrito ou ilha</th><th>Face à mediana do país</th><th>Anúncios</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
    </section>`;
}

function topSection(doc, models) {
  const t = doc.top || [];
  if (!t.length) return "";
  const rows = t.map(([slug, n, price], i) => {
    const label = escapeHtml(modelLabel(models, slug));
    const name = models[slug] ? `<a href="/pt/preco/${escapeHtml(slug)}">${label}</a>` : label;
    return `<tr><td class="mut">${i + 1}</td><td>${name}</td><td>${fmtNum(n)}</td><td>${fmtEur(price)}</td></tr>`;
  }).join("");
  return `
    <section class="section fc-wrap">
      <h2 class="fc-h2">Os modelos mais anunciados</h2>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th></th><th>Modelo</th><th>Anúncios</th><th>Preço pedido mediano</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
    </section>`;
}

function bandsSection(doc) {
  const b = doc.bands || [];
  if (!b.length) return "";
  const rows = b.map(([k, v]) => `<tr><td>${escapeHtml(bandLabel(k))}</td><td>${pct(v)}</td><td>${bar(v, 6, "#177A47")}</td></tr>`).join("");
  return `
    <section class="section fc-wrap">
      <h2 class="fc-h2">Quanto se pede</h2>
      <p class="fc-p">Metade dos carros foi anunciada por menos de ${fmtEur(doc.typical.price)}, e ${pct(doc.typical.under5k)} por ${fmtEur(5000)} ou menos.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Preço pedido</th><th>Anúncios</th><th></th></tr></thead>
        <tbody>${rows}</tbody></table></div>
    </section>`;
}

export function renderUsadosAno({ host, doc, models = {} }) {
  const canonical = `https://${host}/pt${USADOS_PATH}`;
  const trail = [{ name: "Início", href: "/pt" }, { name: `Carros usados em ${USADOS_YEAR}` }];
  const title = `Carros usados em ${USADOS_YEAR}: o ano em números`;
  if (!doc) {
    const body = crumbs(trail) + `
    <section class="section fc-wrap" style="padding-top:16px;padding-bottom:70px;">
      <h1 class="fc-h1">${escapeHtml(title)}</h1>
      <p class="fc-p" role="status">Os números estão a ser atualizados. Volta dentro de alguns minutos.</p>
    </section>`;
    return layout({ title, description: title, canonical, body, zone: "all", nav: "feed", index: false, host });
  }
  const t = doc.typical || {};
  const ch = doc.change;
  const young = Object.fromEntries((doc.fuel && doc.fuel.young) || []);
  const elec = ["Elétrico", "Híbrido plug-in", "Híbrido"].reduce((s, k) => s + (young[k] || 0), 0);
  const diesel = Object.fromEntries((doc.fuel && doc.fuel.all) || []).Diesel;
  const final = doc.d1 >= `${USADOS_YEAR}-12-31`;
  const period = `${fmtDate(doc.d0)} a ${fmtDate(doc.d1)}`;
  const stats = [
    ["ANÚNCIOS", fmtNum(doc.ads), `de ${period}`],
    ["PREÇO PEDIDO MEDIANO", fmtEur(t.price), `${pct(t.under5k)} até ${fmtEur(5000)}`],
    ["CARRO TÍPICO", t.age != null ? `${t.age} anos` : "n/d", t.km ? `${fmtNum(t.km)} km` : ""],
    ch ? ["MESMO MODELO E ANO", pct(ch.pct, { sign: true }), `preço pedido, ${monthLabel(ch.from).replace(/ de \d{4}$/, "")} a ${monthLabel(ch.to).replace(/ de \d{4}$/, "")}`] : null,
    doc.cuts ? ["BAIXARAM O PREÇO", pct(doc.cuts.share), `descida mediana de ${pct(doc.cuts.median_pct)}`] : null,
    elec ? [`DE ${doc.fuel.young_from} OU MAIS NOVOS`, pct(elec), `elétricos ou híbridos; no total, ${pct(diesel)} gasóleo`] : null,
  ].filter(Boolean);
  const statRow = stats.map(([k, v, s]) => `<div class="fc-stat"><div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div><div class="s">${escapeHtml(s)}</div></div>`).join("");
  const body = crumbs(trail) + `
    <section class="section fc-wrap" style="padding-top:16px;">
      <div class="eyebrow" style="margin-bottom:14px;"><span class="e-dot"></span><span class="mono">OLX E STANDVIRTUAL · ${escapeHtml(period.toUpperCase())}</span></div>
      <h1 class="fc-h1">${escapeHtml(title)}</h1>
      <p class="fc-p">Guardamos todos os dias os anúncios de carros usados do OLX e do Standvirtual. De ${escapeHtml(period)} passaram por lá ${fmtNum(doc.ads)} anúncios. Estes são os números do ano, com o método e os limites explicados no fim da página. ${final ? "O ano está fechado e estes números já não mudam." : `Os números atualizam-se todos os dias até 31 de dezembro e depois ficam fixos.`}</p>
      <div class="fc-stat-row" style="margin:20px 0 8px;">${statRow}</div>
      <p class="mono fc-prov" data-sample="${doc.ads}" data-updated="${escapeHtml(String(doc.built_at || doc.d1).slice(0, 10))}">Amostra: ${fmtNum(doc.ads)} anúncios · Período: ${escapeHtml(period)} · Medida: preço pedido nos anúncios · Fonte: OLX Portugal e Standvirtual</p>
    </section>
    ${changeSection(doc)}
    ${cutsSection(doc)}
    ${bandsSection(doc)}
    ${fuelSection(doc)}
    ${regionsSection(doc)}
    ${topSection(doc, models)}
    <section class="section fc-wrap">
      <h2 class="fc-h2">Como lemos os dados</h2>
      <ul class="fc-ul">
        <li class="fc-li">Os preços são os <b>pedidos</b> nos anúncios, não os preços de venda.</li>
        <li class="fc-li">Contamos anúncios, não carros. Um carro anunciado no OLX e no Standvirtual conta uma vez, mas um carro retirado e publicado de novo conta outra vez.</li>
        <li class="fc-li">O arquivo começa a ${escapeHtml(fmtDate(doc.d0))}, por isso o ano de ${USADOS_YEAR} começa nesse dia. A recolha ficou mais completa a partir de junho, por isso não comparamos o número de anúncios entre meses.</li>
        <li class="fc-li">A idade é ${USADOS_YEAR} menos o ano do carro. Quilómetros e combustível contam só nos anúncios que os indicam.</li>
        <li class="fc-li">A mudança de preços compara a mediana dos anúncios novos de cada mês com a de ${escapeHtml(ch ? monthLabel(ch.from) : "maio")} para o mesmo modelo e ano, com peso pelo número de anúncios. O intervalo de confiança vem de reamostrar essas combinações 2000 vezes.</li>
        <li class="fc-li">Nos distritos entram só combinações de modelo e ano com pelo menos 10 anúncios e só distritos ou ilhas com pelo menos 200.</li>
      </ul>
    </section>
    <section class="section fc-wrap" style="padding-bottom:70px;">
      <h2 class="fc-h2">Podes citar isto</h2>
      <p class="fc-p">Estes números podem ser usados com atribuição a Carsbuyer (carsbuyer.org), com a indicação de que são preços pedidos em anúncios do OLX e do Standvirtual de ${escapeHtml(period)}. Endereço permanente: <span class="mono fc-url">${escapeHtml(canonical)}</span>.</p>
      <p class="fc-p">Para ver o mercado de um dia concreto, por exemplo a data de um acidente, usa <a href="/pt${VALOR_PATH}">Valor venal numa data</a>. Também há o <a href="/pt/mercado/indice">índice semanal</a>, os <a href="/pt/precos">preços por modelo</a> e a <a href="/pt/depreciacao">desvalorização por modelo</a>.</p>
    </section>`;
  return layout({
    title,
    description: `${usadosHeadline(doc)}. Dados de ${period}.`,
    canonical, body, zone: "all", nav: "feed", index: true, host,
    jsonLd: {
      "@context": "https://schema.org",
      "@graph": [
        {
          "@type": "Dataset", "url": canonical, "inLanguage": "pt-PT",
          "name": `Mercado de carros usados em Portugal em ${USADOS_YEAR}`,
          "description": "Preços pedidos, descidas de preço, combustíveis, diferenças por distrito e modelos mais anunciados nos anúncios de carros usados do OLX e do Standvirtual.",
          "creator": { "@type": "Organization", "name": "Carsbuyer", "url": `https://${host}/` },
          "isAccessibleForFree": true,
          "license": `https://${host}/pt/metodologia#licenca`,
          "temporalCoverage": `${doc.d0}/${doc.d1}`,
          "dateModified": doc.built_at || undefined,
          "variableMeasured": ["Preço pedido mediano (EUR)", "Mudança do preço pedido para o mesmo modelo e ano", "Percentagem de anúncios com descida de preço", "Combustível", "Diferença de preço por distrito"],
        },
        breadcrumbLd(host, trail),
      ],
    },
  });
}
