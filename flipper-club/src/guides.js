import { layout, escapeHtml, fmtEur, fmtNum, sellerHelpBlock, analyticsClick } from "./templates.js";
import { crumbs, breadcrumbLd, faqLd, provenance } from "./seo-pages.js";
import { REPORT_PATH, REPORT_SAMPLE_TOKEN } from "./sinistro.js";

const UPDATED = "2026-09-04";
export const GUIDES_UPDATED = UPDATED;
const pct = x => Math.round(x * 100);

const SRC = {
  govRegisto: ["Registar veículo automóvel (gov.pt)", "https://www2.gov.pt/servicos/registar-veiculo-automovel-servico-automovel-online"],
  irnCustos: ["Custos dos serviços (IRN)", "https://irn.justica.gov.pt/Custos-dos-servicos"],
  irnImpressos: ["Impressos e modelos (IRN)", "https://irn.justica.gov.pt/Impressos-e-Modelos"],
  decoContrato: ["Contrato de compra e venda de veículo, minuta (DECO PROteste)", "https://www.deco.proteste.pt/auto/carros-eletricos/cartas-tipo/contrato-compra-venda-veiculo-automovel"],
  decoReserva: ["Reserva de propriedade: para que serve e como cancelar (DECO PROteste)", "https://www.deco.proteste.pt/auto/financiamento-automovel/dicas/reserva-propriedade-automovel-serve-cancelar"],
  atIsencao: ["Isenção de ISV por transferência de residência (Portal das Finanças)", "https://info-aduaneiro.portaldasfinancas.gov.pt/pt/informacao_aduaneira/Veiculos/isencao_res/Pages/isv-res-03.aspx"],
  govMatricula: ["Pedir atribuição de matrícula (gov.pt)", "https://www2.gov.pt/servicos/pedir-atribuicao-de-matricula-para-um-veiculo"],
  anecraIsv: ["Perguntas frequentes sobre ISV (ANECRA)", "https://www.anecra.pt/AL/PDF/faqISV.PDF"],
  atMaisValias: ["Mais-valias, perguntas frequentes (Portal das Finanças)", "https://info.portaldasfinancas.gov.pt/pt/apoio_contribuinte/questoes_frequentes/pages/faqs-00566.aspx"],
  decoSeguro: ["Cessação do seguro automóvel por venda, minuta (DECO PROteste)", "https://www.deco.proteste.pt/auto/seguro-automovel/cartas-tipo/cessacao-contrato-seguro-automovel-venda-veiculo"],
  viaVerde: ["Perguntas frequentes (Via Verde)", "https://www.viaverde.pt/particulares/apoio-ao-cliente/perguntas-frequentes/perguntas-frequentes?themeId=181&faqId=1862"],
  gnrMbway: ["Alerta da GNR sobre burlas com MB WAY em anúncios (pplware)", "https://pplware.sapo.pt/informacao/alerta-gnr-usa-mbway-atencao-as-burlas-no-olx-e-custo-justo/"],
  pspBurla: ["Alerta da PSP sobre burla na compra e venda de carros (Notícias ao Minuto)", "https://www.noticiasaominuto.com/auto/2511293/psp-alerta-para-burla-com-compra-e-venda-de-carros-saiba-do-que-se-trata"],
  decoMbway: ["MB WAY: cuidado com a nova burla (DECO PROteste)", "https://www.deco.proteste.pt/tecnologia/ciberseguranca/noticias/mb-way-cuidado-nova-burla"],
  olxAjuda: ["Anúncios de carros no OLX (Ajuda OLX)", "https://help.olx.pt/hc/pt/articles/206187279"],
  drGarantias: ["Decreto-Lei n.º 84/2021, garantia de conformidade (Diário da República)", "https://diariodarepublica.pt/dr/detalhe/decreto-lei/84-2021-172938301"],
  decoGarantia: ["Garantia de bens móveis: prazos e como acionar (DECO PROteste)", "https://www.deco.proteste.pt/familia-consumo/direitos-consumidor/dicas/garantia-bens-moveis-imoveis-prazos-como-acionar"],
  decoPerdaTotal: ["Perda total no seguro automóvel: o que é e como se calcula (DECO PROteste)", "https://www.deco.proteste.pt/auto/seguro-automovel/dicas/perda-total-seguro-automovel-que-e-como-calcular"],
  trp2024: ["Acórdão do Tribunal da Relação do Porto de 10/10/2024, processo 10599/22.5T8VNG.P1 (dgsi.pt)", "https://www.dgsi.pt/jtrp.nsf/56a6e7121657f91e80257cda00381fdf/dbbac4b348ccd6ac80258bc000509a21?OpenDocument"],
  stj2018: ["Acórdão do Supremo Tribunal de Justiça de 05/07/2018, processo 176/13.7T2AVR.P1.S1 (dgsi.pt)", "https://www.dgsi.pt/jstj.nsf/-/900D05BF0595DFFD802582C200361434"],
  trg2017: ["Acórdão do Tribunal da Relação de Guimarães de 16/02/2017, processo 183/15.5T8CBT.G1 (dgsi.pt)", "https://www.dgsi.pt/jtrg.nsf/-/1B351F677570F1A3802580ED005A228F"],
  gepsa: ["Serviços de peritagem automóvel e preços (GEPSA)", "https://gepsa.pt/en/automotive-solutions"],
  autoOnline: ["Automóvel Online (IRN)", "https://www.automovelonline.mj.pt/AutoOnlineProd/"],
  autoOnlineFaq: ["Perguntas frequentes do Automóvel Online (IRN, PDF)", "https://www.automovelonline.mj.pt/AutoOnlineProd/FrontOfficeController?action=download&tipo=faq&idioma=pt_PT&tipoDoc=PDF"],
  conservatoriaVirtual: ["Conservatória Virtual: veículos (IRN)", "https://conservatoria.justica.gov.pt/pt/veiculo"],
  justicaRegistar: ["Registar automóvel (Justiça)", "https://justica.gov.pt/Servicos/Registar-automovel"],
  imtProcEspecial: ["Registo de propriedade: procedimento especial do vendedor (IMT)", "https://www.imt-ip.pt/noticias/registo-de-propriedade-de-veiculos-procedimento-especial/"],
  imtApreensao: ["Registo de propriedade e pedidos de apreensão (IMT)", "https://www.imt-ip.pt/veiculos/registo-de-propriedade-pedidos-apreensao/"],
  decoReservaCancelar: ["Reserva de propriedade: para que serve e como cancelar (DECO PROteste)", "https://www.deco.proteste.pt/auto/financiamento-automovel/dicas/reserva-propriedade-automovel-serve-cancelar"],
  govCertidao: ["Pedir a certidão permanente do registo automóvel (gov.pt)", "https://www.gov.pt/servicos/pedir-a-certidao-permanente-do-registo-automovel"],
  govInspecoes: ["Obter relatório de resultados das inspeções técnicas (gov.pt)", "https://www.gov.pt/servicos/obter-relatorio-de-resultados-das-inspecoes-tecnicas-de-veiculo"],
  govInspecao: ["Levar o carro à inspeção (gov.pt)", "https://www.gov.pt/servicos/levar-o-carro-a-inspecao"],
  imtRecall: ["Tem um recall ativo? Regularize antes da inspeção (IMT)", "https://www.imt-ip.pt/noticias/tem-um-recall-ativo-regularize-sem-custos-antes-da-inspecao/"],
  recall: ["Plataforma RECALL (ACAP e IMT)", "https://recall.motordata.pt/"],
  fgaMatricula: ["Verificar matrícula: o carro tem seguro? (FGA)", "https://www.fga.asf.com.pt/pt/verificar-matr%c3%adcula"],
  decoCarroUsado: ["Carro usado: cuidados na compra (DECO PROteste)", "https://www.deco.proteste.pt/auto/automoveis/dicas/carro-usado-cuidados-na-compra"],
  dl291: ["Decreto-Lei n.º 291/2007, legislação consolidada, artigos 36.º a 43.º (ASF, PDF)", "https://www.asf.com.pt/documents/114053/114086/DecretoLein2912007de21deAgosto.pdf/2942a825-325d-f603-97e4-a609c29a3e98"],
  art41: ["Artigo 41.º em vigor — perda total (Diário da República)", "https://diariodarepublica.pt/dr/legislacao-consolidada/decreto-lei/2007-34563475-44933975"],
  cimpasCustos: ["Custos da mediação e da arbitragem (CIMPAS)", "https://www.cimpas.pt/pt/custos-2"],
  cimpasReg: ["Regulamento do CIMPAS (PDF)", "https://www.cimpas.pt/files/files/novo%20regulamento%2012-01-2023%20%28minimizada%29.pdf"],
};

function marketLine(mk) {
  if (!mk || mk.s30 == null) return "";
  return `No conjunto do mercado de particulares que acompanhamos, <b>${pct(mk.s30)} em cada 100</b> anúncios são retirados pelo vendedor no primeiro mês${mk.md != null ? `, com mediana de <b>${mk.md} dias</b>` : ""}${mk.cu != null ? `, e <b>${pct(mk.cu)} em cada 100</b> vendedores baixam o preço antes de o anúncio sair do ar${mk.cp != null ? `, em mediana ${pct(mk.cp)}%` : ""}` : ""}.`;
}

function slowestTable(models) {
  const rows = Object.entries(models || {})
    .filter(([, r]) => r.lq && r.lq.s90 != null && r.lq.n >= 100 && r.fm > 0)
    .sort((a, b) => a[1].lq.s90 - b[1].lq.s90)
    .slice(0, 8)
    .map(([slug, r]) => `<tr><td><a href="/pt/vender/${slug}">${escapeHtml(r.b)} ${escapeHtml(r.m)}</a></td><td><b>${pct(1 - r.lq.s90)} em cada 100</b></td><td class="mut">${r.lq.md != null ? `${r.lq.md} dias` : "—"}</td><td class="mut">${fmtEur(r.fm)}</td></tr>`)
    .join("");
  if (!rows) return "";
  return `<div class="fc-scroll"><table class="fc-tbl">
      <thead><tr><th>Modelo</th><th>Ainda à venda aos 90 dias</th><th>Mediana</th><th>Mediana pedida</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
}

function fastestTable(models) {
  const rows = Object.entries(models || {})
    .filter(([, r]) => r.lq && r.lq.s30 != null && r.lq.n >= 100 && r.fm > 0)
    .sort((a, b) => b[1].lq.s30 - a[1].lq.s30)
    .slice(0, 8)
    .map(([slug, r]) => `<tr><td><a href="/pt/vender/${slug}">${escapeHtml(r.b)} ${escapeHtml(r.m)}</a></td><td><b>${pct(r.lq.s30)} em cada 100</b></td><td class="mut">${r.lq.md != null ? `${r.lq.md} dias` : "—"}</td><td class="mut">${fmtEur(r.fm)}</td></tr>`)
    .join("");
  if (!rows) return "";
  return `<div class="fc-scroll"><table class="fc-tbl">
      <thead><tr><th>Modelo</th><th>Sai em 30 dias</th><th>Mediana</th><th>Mediana pedida</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
}

export const GUIDES = [
  {
    slug: "perda-total-contestar-valor-venal",
    audience: "sinistro",
    reportInBody: true,
    published: "2026-11-14",
    updated: "2026-12-18",
    title: "Perda total: como contestar o valor venal proposto pela seguradora",
    h1: "Perda total: como contestar o valor venal da seguradora",
    description: "Recebeste uma proposta de perda total e achas o valor baixo? Confere o valor venal e o salvado, reúne anúncios da data do acidente e vê como responder à seguradora.",
    body: () => `
      <p class="fc-p">Recebeste uma proposta de perda total e o valor parece baixo? Começa por identificar três números na carta da seguradora. Se o processo for regularizado pelo seguro obrigatório de responsabilidade civil, o valor venal corresponde ao custo de substituir o carro por um equivalente imediatamente antes do acidente. Se acionaste a tua cobertura de danos próprios, começa pelo valor seguro e pelas regras da tua apólice.</p>
      <h2 class="fc-h2">Que valor da proposta devo comparar?</h2>
      <p class="fc-p">Exemplo de uma proposta em que o proprietário fica com o carro acidentado.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Na proposta</th><th>Exemplo</th><th>O que significa</th></tr></thead>
        <tbody>
          <tr><td>Valor venal</td><td>6 000 €</td><td>Valor atribuído ao carro antes do acidente.</td></tr>
          <tr><td>Valor do salvado</td><td>1 500 €</td><td>Valor atribuído ao carro acidentado.</td></tr>
          <tr><td>Indemnização proposta</td><td>4 500 €</td><td>Resultado de deduzir 1 500 € aos 6 000 € se ficares com o salvado.</td></tr>
        </tbody>
      </table></div>
      <p class="fc-p">Usa os <b>6 000 € de valor venal</b> para comparar com os preços pedidos por carros equivalentes à data do acidente. Se discordares do preço atribuído ao salvado, identifica essa parcela à parte na resposta.</p>
      ${claimHelpBlock("perda-total-contestar-valor-venal")}
      <p class="fc-p">Se a proposta te parece baixa, podes contestá-la. Mas atenção: num acórdão de 2024, a Relação do Porto lembrou que é ao lesado que cabe provar que o valor de substituição é maior do que o indicado pela seguradora.</p>
      <h2 class="fc-h2">Como a seguradora chega ao valor</h2>
      <p class="fc-p">Normalmente a partir de tabelas de referência como a Eurotax ou a Audatex. A DECO lembra que a seguradora deve justificar e demonstrar por escrito os cálculos em que se baseia. É por aí que começa qualquer contestação.</p>
      <h2 class="fc-h2">Passos para contestar</h2>
      <ol class="fc-ul">
        <li class="fc-li"><b>Pede por escrito o cálculo e as fontes</b> do valor venal: que tabela, que versão do carro, que quilometragem, que data.</li>
        <li class="fc-li"><b>Não aceites a proposta por escrito</b> enquanto não tiveres decidido se a contestas.</li>
        <li class="fc-li"><b>Reúne anúncios de carros iguais à venda na data do acidente</b>: mesmo modelo, motor, ano e quilometragem parecida. Anúncios de hoje valem menos, porque o mercado muda e o tribunal pode desvalorizá-los.</li>
        <li class="fc-li"><b>Se o valor em causa for alto, pede uma peritagem independente.</b> A GEPSA, por exemplo, publica contra-peritagens a partir de 150 € mais IVA.</li>
        <li class="fc-li"><b>Responde à seguradora por escrito</b>, com o valor que pedes e os documentos que o sustentam. Usa o <a href="/pt/guias/carta-seguradora-contestar-perda-total#modelo-carta">modelo de carta para contestar a proposta</a>.</li>
        <li class="fc-li"><b>Sem acordo</b>, a DECO aponta a reclamação à própria seguradora e à ASF, o CIMPAS, os julgados de paz e o tribunal.</li>
      </ol>
      <h2 class="fc-h2">Os anúncios contam como prova?</h2>
      <p class="fc-p">Contam, mas com desconto. No acórdão do Supremo Tribunal de Justiça de 2018, um anúncio do Standvirtual entrou nos factos provados ao lado de uma peritagem e da tabela Eurotax, e o valor fixado foi o do anúncio. Na Relação do Porto, em 2024, o tribunal usou anúncios do Standvirtual e do Autouncle para fixar o valor, mas chamou aos preços pedidos «normalmente sobrevalorizados», e esses anúncios foram vistos um ano depois do acidente. Na Relação de Guimarães, em 2017, dois anúncios não chegaram para afastar a tabela Eurotax da seguradora sem uma peritagem.</p>
      <p class="fc-p">Daí três regras práticas: anúncios da data do sinistro e não de hoje, muitos anúncios e não dois, e uma peritagem quando a diferença justifica o custo.</p>
      <h2 class="fc-h2">Como encontrar anúncios da data do acidente</h2>
      <p class="fc-p">Alguns anúncios deixam de estar disponíveis entretanto. O Carsbuyer guarda dados do OLX e do Standvirtual desde 27/03/2026, com os preços pedidos e as datas de recolha. Em <a href="/pt/valor-venal">valor venal numa data</a> vês grátis quantos carros do teu modelo e ano estavam à venda no dia do acidente e a mediana dos preços. O <a href="/relatorio/${REPORT_SAMPLE_TOKEN}" rel="nofollow">relatório público de exemplo</a> mostra 23 Volkswagen Golf VII comparáveis anunciados a 15/10/2026. A mediana dos preços pedidos foi de 9 500 €. Podes consultar a lista de carros, as fontes, os duplicados removidos e as limitações da recolha.</p>`,
    faq: [
      ["O que é o valor venal numa perda total?", "É o valor do carro imediatamente antes do acidente, isto é, quanto custaria comprar um carro equivalente nessa data. Se ficares com o salvado, o valor dele é descontado da indemnização."],
      ["Quem tem de provar que o carro valia mais?", "O lesado. Num acórdão de 2024, a Relação do Porto lembrou que cabe ao lesado provar que o valor de substituição é maior do que o indicado pela seguradora."],
      ["Anúncios do OLX e do Standvirtual servem de prova?", "Servem como elemento de prova e aparecem em vários acórdãos, mas os tribunais descontam-nos por serem preços pedidos e, sozinhos e em pequeno número, podem não chegar contra uma tabela como a Eurotax. Ajuda que sejam da data do acidente, que sejam muitos e que venham acompanhados de uma peritagem quando o valor em causa é alto."],
      ["Quanto custa contestar?", "Pedir o cálculo à seguradora e responder por escrito não custa nada. Uma contra-peritagem independente custa, por exemplo, a partir de 150 € mais IVA na GEPSA. O relatório de anúncios da data do sinistro do Carsbuyer custa 75 € com fatura-recibo."],
    ],
    sources: ["art41", "decoPerdaTotal", "trp2024", "stj2018", "trg2017", "gepsa"],
  },
  {
    slug: "quando-e-perda-total",
    audience: "sinistro",
    updated: "2026-11-30",
    title: "Quando há perda total: a regra dos 100% e dos 120% com contas",
    h1: "Quando é que a seguradora pode declarar perda total",
    description: "Os três casos em que a lei considera um carro em perda total, a regra dos 100% e dos 120% do valor venal com exemplos de contas, e porque um valor venal mais alto pode mudar a decisão para reparação.",
    body: () => `
      <p class="fc-p">Numa perda total a seguradora deixa de pagar a reparação e paga o carro em dinheiro. O artigo 41.º do Decreto-Lei n.º 291/2007, que regula o seguro obrigatório de responsabilidade civil automóvel, diz em que casos isso acontece e como se calcula o valor a pagar.</p>
      <h2 class="fc-h2">Os três casos da lei</h2>
      <ol class="fc-ul">
        <li class="fc-li"><b>O carro desapareceu ou ficou totalmente destruído.</b></li>
        <li class="fc-li"><b>A reparação é impossível ou tecnicamente desaconselhável</b>, por terem sido gravemente afetadas as condições de segurança do carro.</li>
        <li class="fc-li"><b>A reparação somada ao valor do salvado ultrapassa 100% do valor venal</b>, se o carro tem menos de dois anos, ou <b>120%</b>, se tem mais.</li>
      </ol>
      <p class="fc-p">O terceiro caso é o mais frequente e é o único que depende de contas. Por isso vale a pena fazê-las tu também, com os números da proposta.</p>
      <h2 class="fc-h2">As contas, com um exemplo</h2>
      <p class="fc-p">Um carro com seis anos, valor venal proposto de 6 000 € e salvado avaliado em 1 500 €. Para um carro com mais de dois anos o limite é 120% de 6 000 €, ou seja 7 200 €.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Orçamento de reparação</th><th>Reparação mais salvado</th><th>Limite de 120%</th><th>Resultado</th></tr></thead>
        <tbody>
          <tr><td>5 500 €</td><td>7 000 €</td><td>7 200 €</td><td><b>Repara-se</b></td></tr>
          <tr><td>6 000 €</td><td>7 500 €</td><td>7 200 €</td><td><b>Perda total</b></td></tr>
        </tbody></table></div>
      <p class="fc-p">Repara que o salvado entra na soma. Quanto mais alto o avaliarem, mais perto fica a perda total, mesmo que a reparação custe menos do que o carro vale.</p>
      <h2 class="fc-h2">Porque o valor venal pesa duas vezes</h2>
      <p class="fc-p">O valor venal decide se há perda total e decide quanto recebes. Na segunda linha do exemplo, se mostrares que um carro igual custava 6 500 € antes do acidente, o limite passa para 7 800 €, a soma de 7 500 € fica abaixo dele e o carro volta a ser reparado. Se mesmo assim houver perda total, a indemnização sobe 500 €.</p>
      <p class="fc-p">A lei define este valor como o <b>valor de substituição no momento anterior ao acidente</b> (artigo 41.º, n.º 2), isto é, quanto custava comprar um carro equivalente nesse dia. Como o provar está no guia <a href="/pt/guias/perda-total-contestar-valor-venal">como contestar o valor venal</a>.</p>
      <h2 class="fc-h2">Quanto recebes</h2>
      <p class="fc-p">O valor venal, se entregares o salvado. O valor venal menos o valor do salvado, se ficares com ele (artigo 41.º, n.º 3). No exemplo, 6 000 €, ou 4 500 € mais o carro acidentado. O guia <a href="/pt/guias/salvado-perda-total">salvado na perda total</a> explica quando compensa cada opção.</p>
      <h2 class="fc-h2">O que a seguradora te tem de dizer</h2>
      <p class="fc-p">Quando propõe uma perda total, a seguradora é obrigada a indicar quem orçamentou a reparação e avaliou se era viável, o valor venal que considerou e a estimativa do salvado, com a identificação de quem se compromete a comprá-lo por esse valor (artigo 41.º, n.º 4). Se a proposta não traz estes elementos, pede-os por escrito antes de responder. O <a href="/pt/guias/carta-seguradora-contestar-perda-total">modelo de carta à seguradora</a> já inclui esse pedido.</p>
      <h2 class="fc-h2">Isto aplica-se ao teu caso?</h2>
      <p class="fc-p">Estas regras estão no capítulo do decreto-lei sobre a regularização dos sinistros do seguro de responsabilidade civil automóvel, ou seja, quando paga a seguradora de quem causou o acidente. Se a perda total vem da tua própria cobertura de danos próprios, contam primeiro as condições da tua apólice, em particular o valor seguro do carro, e convém lê-las antes de discutir números.</p>`,
    faq: [
      ["A partir de que idade do carro o limite passa a 120%?", "A lei distingue carros com menos e com mais de dois anos. Até aos dois anos o limite é 100% do valor venal, a partir daí é 120%."],
      ["Pode haver perda total se a reparação custar menos do que o carro vale?", "Pode, porque o valor do salvado entra na soma. Num carro com mais de dois anos basta que a reparação mais o salvado ultrapassem 120% do valor venal. Também há perda total quando a reparação é impossível ou tecnicamente desaconselhável por razões de segurança, seja qual for o custo."],
      ["Se eu provar que o carro valia mais, posso evitar a perda total?", "Pode acontecer. O limite é uma percentagem do valor venal, por isso um valor venal mais alto sobe o limite e pode deixar a reparação abaixo dele. Para isso precisas de provas do valor de substituição na data do acidente, como anúncios de carros equivalentes dessa data ou uma peritagem."],
      ["Estas regras valem para o seguro de danos próprios?", "O artigo 41.º está no capítulo que regula os sinistros do seguro obrigatório de responsabilidade civil. Num sinistro pago pela tua cobertura de danos próprios contam primeiro as condições da apólice."],
    ],
    sources: ["dl291", "decoPerdaTotal"],
  },
  {
    slug: "salvado-perda-total",
    audience: "sinistro",
    updated: "2026-11-30",
    title: "Salvado na perda total: ficar com o carro ou entregá-lo à seguradora",
    h1: "Salvado na perda total: ficar com ele ou entregá-lo",
    description: "O que é o salvado, como entra na decisão de perda total e na indemnização, quem a seguradora tem de indicar como comprador e o que muda se ficares com o carro acidentado.",
    body: () => `
      <p class="fc-p">O salvado é o que resta do carro depois do acidente. Tem valor, porque se vendem peças, chapa e às vezes o carro inteiro para reparar. Numa perda total esse valor conta duas vezes, na decisão e no pagamento.</p>
      <h2 class="fc-h2">Na decisão</h2>
      <p class="fc-p">Há perda total por custo quando a reparação somada ao valor do salvado ultrapassa 100% do valor venal, em carros com menos de dois anos, ou 120%, nos mais velhos (artigo 41.º do Decreto-Lei n.º 291/2007). Um salvado avaliado mais alto empurra a soma para cima e torna a perda total mais provável. O guia <a href="/pt/guias/quando-e-perda-total">quando há perda total</a> tem as contas com exemplos.</p>
      <h2 class="fc-h2">No pagamento</h2>
      <p class="fc-p">Se entregares o salvado, recebes o valor venal. Se ficares com ele, recebes o valor venal menos o valor do salvado (artigo 41.º, n.º 3). Num exemplo com um valor venal de 6 000 € e um salvado avaliado em 1 500 €, as contas ficam assim.</p>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Opção</th><th>Recebes</th><th>Ficas com o carro</th></tr></thead>
        <tbody>
          <tr><td>Entregas o salvado</td><td>6 000 €</td><td>Não</td></tr>
          <tr><td>Ficas com o salvado</td><td>4 500 €</td><td>Sim</td></tr>
        </tbody></table></div>
      <p class="fc-p">No papel dá o mesmo. Na prática, ficar com o salvado só compensa se conseguires mais de 1 500 € por ele, ou se o queres reparar ou aproveitar as peças.</p>
      <h2 class="fc-h2">Quem compra o salvado</h2>
      <p class="fc-p">Ao propor a perda total, a seguradora tem de te dar a estimativa do valor do salvado e identificar quem se compromete a comprá-lo por esse valor (artigo 41.º, n.º 4, alínea c). Isto protege-te de uma avaliação inflacionada. Se o salvado foi avaliado alto e isso te baixa a indemnização, há um comprador identificado que se comprometeu a pagar esse valor.</p>
      <p class="fc-p">Se for a seguradora a ficar com o salvado, o pagamento depende de lhe entregares o Documento Único Automóvel ou, nos carros com documentos antigos, o título de registo de propriedade e o livrete (artigo 43.º, n.º 4). Tem-nos à mão para não atrasares o pagamento.</p>
      <h2 class="fc-h2">Se ficares com o salvado</h2>
      <ul class="fc-ul">
        <li class="fc-li">A lei manda cancelar a matrícula de um carro em perda total, nos termos do artigo 119.º do Código da Estrada (artigo 41.º, n.º 5). Se o queres reparar e voltar a circular, confirma antes com o IMT o que é preciso.</li>
        <li class="fc-li">Se o pensas vender por tua conta, pede propostas a mais do que um comprador de salvados antes de responder à seguradora, porque é esse número que decide se ficar com ele compensa.</li>
      </ul>
      <h2 class="fc-h2">E se o valor do salvado estiver errado?</h2>
      <p class="fc-p">Contesta-o como o valor venal, por escrito e com números. Se ficares com o salvado, uma avaliação alta prejudica-te duas vezes, porque aproxima a perda total e baixa o que recebes. O <a href="/pt/guias/carta-seguradora-contestar-perda-total">modelo de carta à seguradora</a> pede os cálculos e a identificação do comprador do salvado.</p>`,
    faq: [
      ["Recebo mais se ficar com o salvado?", "Não em dinheiro. Ficando com ele, a indemnização é o valor venal menos o valor do salvado. Só compensa se o venderes por mais do que esse valor ou se quiseres reparar o carro ou aproveitar as peças."],
      ["A seguradora tem de dizer quem compra o salvado?", "Sim. Quando propõe uma perda total, tem de indicar a estimativa do valor do salvado e quem se compromete a comprá-lo por esse valor (artigo 41.º, n.º 4, do Decreto-Lei n.º 291/2007)."],
      ["Posso voltar a pôr o carro a circular depois de uma perda total?", "Na perda total a matrícula é cancelada, nos termos do artigo 119.º do Código da Estrada. Antes de decidires reparar o salvado, confirma com o IMT o que é preciso para voltar a circular."],
      ["Que documentos tenho de entregar para receber?", "Se a seguradora ficar com o salvado, o pagamento depende da entrega do Documento Único Automóvel ou, nos carros com documentos antigos, do título de registo de propriedade e do livrete."],
    ],
    sources: ["dl291", "decoPerdaTotal"],
  },
  {
    slug: "prazos-seguradora-sinistro-automovel",
    audience: "sinistro",
    updated: "2026-11-30",
    title: "Prazos da seguradora num sinistro automóvel e o que fazer quando falha",
    h1: "Prazos da seguradora num sinistro: o que a lei impõe",
    description: "Os prazos do Decreto-Lei n.º 291/2007 para o primeiro contacto, a peritagem, a resposta e o pagamento, quando se reduzem a metade, o carro de substituição numa perda total, os juros em dobro e onde reclamar.",
    body: () => `
      <p class="fc-p">Num sinistro do seguro automóvel obrigatório, a seguradora que o regulariza tem prazos fixados por lei para te contactar, fazer a peritagem, responder e pagar. Estão nos artigos 36.º a 43.º do Decreto-Lei n.º 291/2007, contam-se em dias úteis e começam quando o sinistro lhe é comunicado.</p>
      <h2 class="fc-h2">Os prazos</h2>
      <div class="fc-scroll"><table class="fc-tbl">
        <thead><tr><th>Passo</th><th>Prazo</th><th>Com declaração amigável</th></tr></thead>
        <tbody>
          <tr><td>Primeiro contacto e marcação da peritagem, a contar de quando comunicas o sinistro</td><td>2 dias úteis</td><td>2 dias úteis</td></tr>
          <tr><td>Peritagem concluída, a contar do fim do prazo do primeiro contacto</td><td>8 dias úteis</td><td>4 dias úteis</td></tr>
          <tr><td>Peritagem com desmontagem, a contar do mesmo momento</td><td>12 dias úteis</td><td>6 dias úteis</td></tr>
          <tr><td>Relatório da peritagem disponível, depois de concluída a peritagem</td><td>4 dias úteis</td><td>2 dias úteis</td></tr>
          <tr><td>Assumir ou recusar a responsabilidade, a contar do fim do prazo do primeiro contacto</td><td>30 dias úteis</td><td>15 dias úteis</td></tr>
          <tr><td>Pagamento da indemnização, depois de assumida a responsabilidade</td><td>8 dias úteis</td><td>8 dias úteis</td></tr>
        </tbody></table></div>
      <p class="fc-p">Os prazos da peritagem e da resposta duplicam em caso de condições climatéricas excecionais ou de um número excecionalmente elevado de acidentes ao mesmo tempo, e suspendem-se se a seguradora estiver a investigar uma suspeita fundamentada de fraude. Se a peritagem for feita numa oficina que não foi indicada pela seguradora, os prazos da peritagem contam a partir do dia em que a oficina está disponível e tu autorizas.</p>
      <h2 class="fc-h2">Numa perda total</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>A proposta tem de trazer números e nomes.</b> Quem orçamentou a reparação, o valor venal considerado, a estimativa do salvado e quem se compromete a comprá-lo por esse valor (artigo 41.º, n.º 4).</li>
        <li class="fc-li"><b>Carro de substituição.</b> Se o teu carro ficou imobilizado, tens direito a um carro de substituição de características semelhantes a partir do dia em que a seguradora assume a responsabilidade. Numa perda total esse direito acaba quando a seguradora põe à tua disposição o pagamento da indemnização (artigo 42.º). As despesas de transporte a mais no período em que não tiveste carro de substituição também podem ser indemnizadas.</li>
        <li class="fc-li"><b>Pagamento em 8 dias úteis</b> depois de assumir a responsabilidade. Se pagar mais tarde, a seguradora deve juros de mora no dobro da taxa legal sobre o montante em atraso (artigo 43.º, n.º 3).</li>
      </ul>
      <h2 class="fc-h2">Quando a seguradora falha</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Proposta fora de prazo.</b> São devidos juros no dobro da taxa legal sobre a indemnização fixada pelo tribunal ou sobre a proposta tardia que aceitares, a contar do fim do prazo (artigo 38.º, n.º 2).</li>
        <li class="fc-li"><b>Proposta manifestamente insuficiente.</b> Se um tribunal fixar um valor mais alto, a seguradora deve juros no dobro da taxa legal sobre a diferença, desde o fim do prazo da proposta (artigo 38.º, n.º 3). A lei chama proposta razoável à que não gera um desequilíbrio significativo em desfavor do lesado.</li>
        <li class="fc-li"><b>Recusa sem fundamento ou atrasada.</b> Quando recusa a responsabilidade, não a consegue determinar ou os danos não são quantificáveis, a seguradora deve uma resposta fundamentada em todos os pontos do teu pedido. Se atrasar, além dos juros deve 200 € por cada dia de atraso, metade para ti e metade para a ASF (artigo 40.º).</li>
      </ul>
      <p class="fc-p">Ao reclamar, pede estes juros por escrito e indica o artigo. Em caso de desacordo, quem decide é o tribunal ou o tribunal arbitral.</p>
      <h2 class="fc-h2">Onde reclamar</h2>
      <ol class="fc-ul">
        <li class="fc-li"><b>Primeiro na própria seguradora</b>, por escrito, no serviço de reclamações. O CIMPAS só aceita um litígio que já tenha sido apresentado à entidade de quem se reclama.</li>
        <li class="fc-li"><b>Na ASF</b>, a Autoridade de Supervisão de Seguros e Fundos de Pensões, que supervisiona as seguradoras.</li>
        <li class="fc-li"><b>No CIMPAS</b>, o centro de mediação e arbitragem de seguros. A reclamação começa sem custos. Se seguir para mediação e arbitragem, cada parte paga 3% do valor reclamado, com um mínimo de 70 € e um máximo de 700 €, e não é obrigatório ter advogado. O regulamento fixa 90 dias para decidir depois de o processo estar completo, prorrogáveis nos casos complexos. Para haver arbitragem, a seguradora tem de a aceitar ou ter aderido ao centro, e o CIMPAS não trata sinistros ocorridos fora de Portugal.</li>
        <li class="fc-li"><b>Julgado de paz ou tribunal</b>, quando não há acordo.</li>
      </ol>
      <p class="fc-p">Para discutir o valor, e não só os prazos, precisas de mostrar quanto valia o carro. Os passos estão no guia <a href="/pt/guias/perda-total-contestar-valor-venal">como contestar o valor venal</a>, e a carta pronta no <a href="/pt/guias/carta-seguradora-contestar-perda-total">modelo de carta à seguradora</a>.</p>`,
    faq: [
      ["Quanto tempo tem a seguradora para me dar uma resposta?", "30 dias úteis contados a partir do fim do prazo de 2 dias úteis para o primeiro contacto, ou 15 dias úteis se houve declaração amigável. Nesse prazo tem de assumir a responsabilidade com uma proposta de indemnização ou recusá-la com uma resposta fundamentada."],
      ["Tenho direito a carro de substituição numa perda total?", "Se o carro ficou imobilizado, sim, a partir do dia em que a seguradora assume a responsabilidade e até pôr à tua disposição o pagamento da indemnização (artigo 42.º do Decreto-Lei n.º 291/2007)."],
      ["O que acontece se a seguradora pagar tarde?", "A indemnização deve ser paga em 8 dias úteis depois de a seguradora assumir a responsabilidade. Depois disso deve juros de mora no dobro da taxa legal sobre o que ficou por pagar (artigo 43.º, n.º 3)."],
      ["Quanto custa reclamar no CIMPAS?", "A reclamação começa sem custos. Se o processo seguir para mediação e arbitragem, cada parte paga 3% do valor reclamado, com um mínimo de 70 € e um máximo de 700 €, e não é obrigatório ter advogado. Antes tens de ter reclamado à própria seguradora."],
    ],
    sources: ["dl291", "cimpasCustos", "cimpasReg", "decoPerdaTotal"],
  },
  {
    slug: "carta-seguradora-contestar-perda-total",
    audience: "sinistro",
    reportInBody: true,
    published: "2026-11-30",
    updated: "2026-12-12",
    title: "Carta à seguradora para contestar a perda total: modelo para copiar",
    h1: "Modelo de carta para contestar a proposta de perda total",
    description: "Modelo gratuito de carta à seguradora para recusar o valor venal proposto numa perda total, pedir os cálculos e o comprador do salvado e apresentar o valor de substituição com provas, com os artigos da lei.",
    body: () => `
      <p class="fc-p">Se não concordas com o valor proposto numa perda total, responde por escrito antes de aceitar. A carta abaixo segue o artigo 41.º do Decreto-Lei n.º 291/2007, pede à seguradora o que ela é obrigada a informar e apresenta o teu valor com provas. Substitui o que está entre parênteses retos e apaga o que não se aplica ao teu caso.</p>
      <h2 class="fc-h2">Antes de enviar</h2>
      <ul class="fc-ul">
        <li class="fc-li">Tem à mão a proposta da seguradora, o número do processo e o relatório da peritagem. A seguradora deve disponibilizar o relatório em 4 dias úteis depois de concluir a peritagem.</li>
        <li class="fc-li">Junta as provas do valor de substituição. Anúncios de carros equivalentes à venda na data do acidente pesam mais do que anúncios de hoje, e uma peritagem independente ajuda quando a diferença é grande. Os detalhes estão no guia <a href="/pt/guias/perda-total-contestar-valor-venal">como contestar o valor venal</a>.</li>
        <li class="fc-li">Envia por email e guarda a prova do envio, ou por carta registada com aviso de receção, que prova a data em que a seguradora a recebeu.</li>
      </ul>
      <details class="indep-note" style="margin:12px 0;">
        <summary>Pedir o cálculo antes de apresentar um valor alternativo</summary>
        <p>Usa este pedido curto se ainda estás a reunir os documentos ou os anúncios.</p>
        <div hidden><button class="btn-outline" type="button" data-copy-letter="pedido-valor-venal">Copiar o pedido</button> <span role="status" id="pedido-valor-venal-status"></span></div>
        <div id="pedido-valor-venal" class="side-card" style="margin-top:8px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;line-height:1.6;">Assunto: Pedido dos elementos da proposta de perda total — sinistro [número]

Exmos. Senhores,

Recebi a proposta de indemnização de [data] para a viatura [matrícula]. Para a poder analisar, peço por escrito o cálculo e as fontes do valor venal, a versão e a quilometragem consideradas, a estimativa do salvado e a identificação de quem se propõe adquiri-lo. Peço também uma cópia do relatório de peritagem.

Com os melhores cumprimentos,
[Nome]</div>
      </details>
      <h2 class="fc-h2" id="modelo-carta">Modelo de carta</h2>
      <div hidden style="margin-bottom:8px;"><button class="btn-outline" type="button" data-copy-letter="carta-perda-total">Copiar a carta</button> <span role="status" id="carta-perda-total-status"></span></div>
      <div id="carta-perda-total" class="side-card" style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;line-height:1.6;">[Nome]
[Morada]
[Email e telefone]

[Nome da seguradora]
Serviço de gestão de sinistros
[Morada ou email da seguradora]

[Local], [data]

Assunto: Processo de sinistro n.º [número], viatura [matrícula], acidente de [data do acidente]. Contestação da proposta de indemnização por perda total.

Exmos. Senhores,

Recebi a vossa proposta de [data da proposta], que considera a viatura em perda total com um valor venal de [valor] € e um salvado de [valor] €, e propõe uma indemnização de [valor] €.

Não aceito esta proposta, pelos motivos seguintes.

1. Nos termos do artigo 41.º, n.º 2, do Decreto-Lei n.º 291/2007, o valor venal corresponde ao valor de substituição da viatura no momento anterior ao acidente, isto é, ao preço de um veículo equivalente nessa data. Segundo [os anúncios de veículos equivalentes à venda na data do acidente / o relatório de mercado / a peritagem] que junto, esse valor era de [valor] €.

2. Nos termos do artigo 41.º, n.º 4, do mesmo decreto-lei, solicito que me indiquem por escrito a entidade que quantificou o valor da reparação e avaliou a sua exequibilidade, o método e as fontes usados para fixar o valor venal, incluindo a versão, o motor, a quilometragem e a data considerados, e a identificação de quem se compromete a adquirir o salvado pelo valor indicado.

3. Solicito também cópia do relatório da peritagem e dos relatórios de averiguação, nos termos do artigo 36.º, n.º 1, alínea d), do mesmo decreto-lei.

Peço que a indemnização seja revista para [valor] € [com entrega do salvado / deduzido o valor do salvado, que pretendo manter].

[Enquanto a viatura estiver imobilizada, solicito um veículo de substituição de características semelhantes, nos termos do artigo 42.º do mesmo decreto-lei.]

Aguardo a vossa resposta por escrito. Na falta de acordo, apresentarei reclamação à Autoridade de Supervisão de Seguros e Fundos de Pensões e ao CIMPAS, sem prejuízo do recurso aos tribunais.

Com os melhores cumprimentos,
[Nome]

Anexos: [lista dos documentos que juntas]</div>
      ${claimHelpBlock("carta-seguradora-contestar-perda-total")}
      <h2 class="fc-h2">Depois de enviar</h2>
      <p class="fc-p">Não assines a aceitação da proposta enquanto a contestação estiver em curso. Se a seguradora não responder ou mantiver o valor sem os elementos que pediste, os prazos que tem de cumprir e onde reclamar estão no guia <a href="/pt/guias/prazos-seguradora-sinistro-automovel">prazos da seguradora num sinistro</a>.</p>`,
    faq: [
      ["Posso enviar a contestação por email?", "Podes, desde que guardes a prova do envio. Uma carta registada com aviso de receção prova melhor a data em que a seguradora a recebeu."],
      ["Que provas devo juntar à carta?", "Anúncios de carros equivalentes à venda na data do acidente, com o mesmo modelo, motor, ano e quilometragem parecida, e uma peritagem independente quando a diferença o justifica. Os tribunais descontam os anúncios por serem preços pedidos, por isso ajuda que sejam muitos e da data certa."],
      ["Esta carta serve para o seguro de danos próprios?", "A carta cita o regime do seguro obrigatório de responsabilidade civil, que se aplica quando paga a seguradora de quem causou o acidente. Num sinistro pago pela tua cobertura de danos próprios, adapta os argumentos às condições da tua apólice."],
    ],
    sources: ["art41", "dl291", "trp2024", "stj2018", "decoPerdaTotal"],
  },
  {
    slug: "documentos-para-vender-carro",
    title: "Documentos para vender um carro usado em Portugal",
    h1: "Documentos para vender um carro usado em Portugal",
    description: "O que o vendedor particular tem de ter e entregar: DUA, inspeção em dia, IUC, requerimento de registo e o contrato de compra e venda. Lista de verificação e onde obter cada documento.",
    body: () => `
      <p class="fc-p">Vender um carro entre particulares não exige advogado nem notário. Exige ter três coisas em ordem antes de anunciar e entregar duas no dia da venda. Esta lista segue o que o IRN e o gov.pt pedem para registar a transferência de propriedade.</p>
      <h2 class="fc-h2">Antes de anunciar</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Documento Único Automóvel (DUA).</b> É o documento do carro desde 2005, e substitui o antigo par livrete mais título de registo de propriedade. Se ainda tens os documentos antigos, servem, mas a transferência vai emitir um DUA novo em nome do comprador. Confirma que o nome no DUA é o teu: se o carro ainda está registado em nome de outra pessoa, primeiro tens de regularizar isso.</li>
        <li class="fc-li"><b>Inspeção periódica (IPO) válida.</b> Carros até 4 anos estão isentos; dos 4 aos 8 anos a inspeção é de dois em dois anos; a partir dos 8, anual. Um carro com inspeção fora de prazo vende-se pior e o comprador vai usar isso na negociação.</li>
        <li class="fc-li"><b>Imposto Único de Circulação (IUC) pago.</b> O IUC segue quem está registado como proprietário. Vender com o imposto em atraso é entregar ao comprador uma dívida que continua em teu nome até o registo mudar.</li>
        <li class="fc-li"><b>Reserva de propriedade cancelada</b>, se o carro foi comprado a crédito. Enquanto o banco tiver a reserva, a venda não pode ser registada. O passo a passo está no guia <a href="/pt/guias/vender-carro-com-credito">vender um carro com crédito</a>.</li>
      </ul>
      <h2 class="fc-h2">No dia da venda</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Requerimento de Registo Automóvel</b>, assinado por ambos, ou o pedido feito online no Automóvel Online com Chave Móvel Digital. O impresso oficial está nos <a href="${SRC.irnImpressos[1]}" rel="noopener" target="_blank">impressos do IRN</a>.</li>
        <li class="fc-li"><b>Contrato de compra e venda.</b> Não é obrigatório para registar a venda, mas é a tua prova da data, do preço, dos quilómetros e do estado declarado. A DECO PROteste publica uma <a href="${SRC.decoContrato[1]}" rel="noopener" target="_blank">minuta gratuita</a>. Duas cópias, uma para cada um, com cópia do documento de identificação do comprador.</li>
        <li class="fc-li"><b>DUA, chaves, livro de revisões e faturas</b> que tenhas. Não vendem o carro, mas fecham o negócio mais depressa e com menos desconto.</li>
      </ul>
      <h2 class="fc-h2">Depois da venda</h2>
      <p class="fc-p">O registo da transferência tem de ser feito em 60 dias e é, por lei, obrigação do comprador; o vendedor também o pode fazer com a prova da venda. Enquanto o registo não muda, o carro continua em teu nome para efeitos de IUC e de multas. O guia <a href="/pt/guias/registo-de-propriedade-automovel">registo de propriedade</a> explica como te protegeres.</p>`,
    faq: [
      ["Preciso do livrete e do título de registo se já tenho o DUA?", "Não. O DUA substitui os dois documentos antigos. Quem ainda só tem livrete e título de registo pode vender com eles, e a transferência emite um DUA novo em nome do comprador."],
      ["O contrato de compra e venda é obrigatório?", "Não é exigido para registar a transferência, mas é a única prova escrita da data, do preço e do estado do carro. A DECO PROteste tem uma minuta gratuita; assinem os dois e fiquem cada um com uma cópia."],
      ["Posso vender um carro com a inspeção fora de prazo?", "Podes, mas o comprador não pode circular legalmente com ele até fazer a inspeção, e vai descontar isso no preço. Fazer a inspeção antes de anunciar costuma compensar."],
    ],
    sources: ["govRegisto", "irnImpressos", "decoContrato"],
  },
  {
    slug: "registo-de-propriedade-automovel",
    title: "Registo de propriedade automóvel: prazo, custo e quem trata",
    h1: "Registo de propriedade: quem trata, o prazo de 60 dias e quanto custa",
    description: "Como se transfere a propriedade de um carro vendido entre particulares: Automóvel Online ou conservatória, prazo de 60 dias, obrigação do comprador, custo aproximado e como o vendedor se protege.",
    body: () => `
      <p class="fc-p">A venda fica completa quando o registo automóvel passa para o nome do comprador. Até lá, o carro é teu perante o Estado: o IUC, as multas de radar e a responsabilidade por uma viatura estacionada onde não devia chegam ao nome que está no registo.</p>
      <h2 class="fc-h2">Onde e como</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Online</b>, no serviço Automóvel Online do IRN, com Chave Móvel Digital ou Cartão de Cidadão com leitor. É o caminho mais rápido e o mais barato.</li>
        <li class="fc-li"><b>Ao balcão</b>, numa Conservatória do Registo Automóvel ou Loja do Cidadão, com o Requerimento de Registo Automóvel assinado pelos dois.</li>
      </ul>
      <h2 class="fc-h2">Prazo e quem é responsável</h2>
      <p class="fc-p">Segundo o gov.pt, o pedido de registo tem de ser feito no prazo de <b>60 dias</b> após a venda e a obrigação é do <b>comprador</b>; o vendedor também pode fazê-lo, desde que tenha a prova da venda. Na prática, muitos vendedores preferem tratar do registo no próprio dia, com o comprador ao lado, precisamente para não ficarem dependentes dele.</p>
      <h2 class="fc-h2">Quanto custa</h2>
      <p class="fc-p">A taxa de registo da transferência ronda os <b>55 € online</b> e os <b>65 € ao balcão</b> dentro do prazo, e sobe para cerca de 120 € quando o pedido é feito fora dos 60 dias. Estes valores são os publicados na tabela de custos do IRN; confirma-os na <a href="${SRC.irnCustos[1]}" rel="noopener" target="_blank">página oficial</a> antes de pagar, porque mudam com o Orçamento do Estado. Quem paga é, em regra, o comprador, mas nada impede que fique acordado de outra forma no contrato.</p>
      <h2 class="fc-h2">Se o comprador não regista</h2>
      <p class="fc-p">É a situação mais comum de conflito depois da venda. Enquanto o registo não muda, as notificações de IUC e de contraordenações continuam a chegar ao vendedor. A proteção do vendedor é ter a prova da venda (contrato assinado, cópia do documento do comprador, comprovativo do pagamento) e usá-la: pedir ele próprio o registo, ou apresentar a declaração de venda junto das entidades que o notificam. Sem um papel assinado com data, o vendedor fica a discutir a data da venda sem prova.</p>
      <h2 class="fc-h2">Lista curta</h2>
      <ul class="fc-ul">
        <li class="fc-li">Contrato assinado com data, preço e quilómetros, mais cópia da identificação do comprador.</li>
        <li class="fc-li">Registo feito no próprio dia, online, com o comprador presente, sempre que possível.</li>
        <li class="fc-li">Se não for possível, guardar todas as provas e verificar ao fim de 60 dias se o registo mudou.</li>
      </ul>`,
    faq: [
      ["Quem tem de registar a venda do carro, o comprador ou o vendedor?", "A obrigação legal é do comprador, no prazo de 60 dias. O vendedor também pode pedir o registo com a prova da venda, e é o que mais o protege, porque até o registo mudar o carro continua em nome dele."],
      ["Quanto custa o registo de propriedade de um carro usado?", "Cerca de 55 € online e 65 € ao balcão dentro do prazo, subindo para cerca de 120 € fora dos 60 dias, segundo a tabela de custos do IRN. Confirma o valor atual na página oficial antes de pagar."],
      ["O que acontece se a venda não for registada?", "O vendedor continua a ser o proprietário registado: o IUC e as multas chegam-lhe a ele. Com o contrato assinado e a identificação do comprador consegue provar a data da venda e pedir ele próprio o registo."],
    ],
    sources: ["govRegisto", "irnCustos", "irnImpressos"],
  },
  {
    slug: "vender-carro-com-credito",
    title: "Vender um carro com crédito ou reserva de propriedade",
    h1: "Vender um carro com crédito: o distrate e a reserva de propriedade",
    description: "Um carro comprado a crédito costuma ter reserva de propriedade a favor do banco. O que é preciso para o vender: liquidar o crédito, obter o distrate e cancelar a reserva no registo.",
    body: () => `
      <p class="fc-p">Quando um carro é comprado com crédito, o banco fica normalmente com uma <b>reserva de propriedade</b> inscrita no registo: o carro é teu, mas não o podes vender livremente enquanto a dívida existir. A boa notícia é que o processo é conhecido e cabe em três passos.</p>
      <h2 class="fc-h2">1. Saber quanto falta pagar</h2>
      <p class="fc-p">Pede ao banco o valor de liquidação antecipada à data em que pretendes vender. É esse o número que interessa, não a soma das prestações que faltam: o crédito ao consumo permite liquidar antes do fim com uma comissão limitada por lei.</p>
      <h2 class="fc-h2">2. Liquidar e obter o distrate</h2>
      <p class="fc-p">Depois de paga a dívida, o banco emite o <b>distrate</b>, a declaração de que o crédito está liquidado e de que renuncia à reserva. Se não tens o dinheiro antes da venda, há duas formas habituais de o fazer: o comprador transfere o valor da liquidação diretamente para o banco e o resto para ti, com tudo escrito no contrato; ou faz-se o negócio num balcão do banco. Nunca entregues o carro antes de o distrate existir.</p>
      <h2 class="fc-h2">3. Cancelar a reserva e registar a venda</h2>
      <p class="fc-p">Com o distrate, pede-se a extinção da reserva no Automóvel Online ou numa conservatória; só depois é possível registar a transferência para o comprador. A DECO PROteste descreve o cancelamento na <a href="${SRC.decoReserva[1]}" rel="noopener" target="_blank">sua página sobre reserva de propriedade</a>. O cancelamento tem um custo de registo próprio, mais baixo do que a transferência; alguns bancos tratam do cancelamento a troco de uma comissão, o que fica mais caro do que fazê-lo tu.</p>
      <h2 class="fc-h2">O que dizer ao comprador</h2>
      <p class="fc-p">Diz logo no anúncio que o carro tem reserva de propriedade e que a venda inclui o distrate. Esconder isso faz perder o comprador no dia em que ele consulta o registo, e qualquer comprador informado consulta.</p>`,
    faq: [
      ["Posso vender um carro que ainda estou a pagar?", "Sim, mas a venda só pode ser registada depois de o crédito ser liquidado e a reserva de propriedade cancelada. O caminho habitual é o comprador pagar o valor de liquidação ao banco e o restante ao vendedor, com tudo escrito no contrato."],
      ["O que é o distrate?", "É a declaração do banco de que o crédito está pago e de que renuncia à reserva de propriedade. Com ela pede-se o cancelamento da reserva no registo automóvel e só depois a transferência para o comprador."],
      ["Quem paga o cancelamento da reserva?", "Normalmente o vendedor, porque é uma condição para poder vender. Feito diretamente no IRN custa menos do que através do banco."],
    ],
    sources: ["decoReserva", "govRegisto"],
  },
  {
    slug: "vender-carro-importado",
    title: "Vender um carro importado em Portugal",
    h1: "Vender um carro importado: matrícula, ISV e o prazo de 12 meses",
    description: "O que muda quando o carro veio de fora: só se vende com matrícula portuguesa, o que a legalização exige, e a regra de 12 meses para quem beneficiou da isenção de ISV por mudança de residência.",
    body: () => `
      <p class="fc-p">Um em cada cinco anúncios de particulares que acompanhamos é de um carro importado. Vendem-se todos os dias, mas com duas condições que o vendedor tem de conhecer antes de anunciar.</p>
      <h2 class="fc-h2">Só com matrícula portuguesa</h2>
      <p class="fc-p">Um comprador em Portugal precisa de um carro que possa registar em seu nome e com o qual possa circular: isso exige matrícula portuguesa. Um carro ainda com matrícula estrangeira não está legalizado, e quem o comprar terá de pagar o ISV e tratar da legalização. Por isso, ou legalizas antes de vender, ou vendes por um preço que desconte o ISV e todo o trabalho, e dizes isso no anúncio. O nosso <a href="/pt/isv">simulador de ISV</a> dá o valor para um carro concreto.</p>
      <h2 class="fc-h2">O que a legalização exige</h2>
      <ul class="fc-ul">
        <li class="fc-li">Certificado de conformidade (COC) do fabricante, ou a homologação nacional quando não existe.</li>
        <li class="fc-li">Inspeção técnica de categoria B, que emite o modelo 112.</li>
        <li class="fc-li">Declaração aduaneira de veículo (DAV) e pagamento do ISV, com prazo contado a partir da entrada do carro em Portugal; fora do prazo há coima.</li>
        <li class="fc-li">Atribuição de matrícula no IMT e registo de propriedade na conservatória; os passos oficiais estão no <a href="${SRC.govMatricula[1]}" rel="noopener" target="_blank">gov.pt</a>.</li>
      </ul>
      <h2 class="fc-h2">Se tiveste isenção de ISV por mudança de residência</h2>
      <p class="fc-p">Quem trouxe o carro ao mudar-se para Portugal pode ter beneficiado da isenção de ISV. O Portal das Finanças exige, entre outras condições, que o carro tenha sido propriedade do requerente no país de origem durante <b>pelo menos 6 meses</b> antes da mudança. E a mesma isenção traz uma contrapartida citada pela ANECRA e pelos despachantes: o carro não pode ser vendido durante <b>12 meses</b> depois da atribuição da matrícula sem devolver o imposto. Antes de anunciar um carro nessa situação, confirma a data e as condições na <a href="${SRC.atIsencao[1]}" rel="noopener" target="_blank">página da Autoridade Tributária</a>.</p>
      <h2 class="fc-h2">O que o comprador vai perguntar</h2>
      <p class="fc-p">Historial do carro no país de origem, quilómetros, sinistros, número de donos. Um relatório de histórico pela matrícula estrangeira ou pelo VIN responde a isso e evita que o desconto seja «por desconfiança». Se o carro ficou mais barato do que o mesmo modelo nacional, a página <a href="/pt/importar">importar da Alemanha</a> mostra a diferença de preços que o mercado pratica.</p>`,
    faq: [
      ["Posso vender um carro com matrícula estrangeira em Portugal?", "Na prática só a quem esteja disposto a legalizá-lo: o comprador terá de pagar o ISV e tratar da matrícula portuguesa. Ou legalizas antes de vender, ou vendes com desconto e dizes isso no anúncio."],
      ["Tive isenção de ISV por mudança de residência. Posso vender já?", "As condições da isenção incluem ter tido o carro pelo menos 6 meses no país de origem, e a venda nos 12 meses seguintes à matrícula implica, segundo a ANECRA e os despachantes, a devolução do imposto. Confirma na Autoridade Tributária antes de anunciar."],
      ["Um carro importado vale menos do que um nacional?", "Pelo que medimos, não: comparando carros da mesma marca, modelo e escalão de idade no mesmo portal, o importado fecha ao mesmo preço que o nacional — a diferença que encontrámos é indistinguível de zero. O que muda é o tempo: demora um pouco mais a encontrar comprador. A conta diferente é a de importares tu: nas nossas páginas de importação comparamos o preço pedido em Portugal com o preço alemão mais ISV e legalização."],
    ],
    sources: ["atIsencao", "govMatricula", "anecraIsv"],
  },
  {
    slug: "registo-automovel-online-passo-a-passo",
    updated: "2026-11-14",
    title: "Registo automóvel online: transferir a propriedade passo a passo",
    h1: "Registo automóvel online: como transferir a propriedade passo a passo",
    description: "Como fazer o registo de propriedade de um carro usado no Automóvel Online ou na Conservatória Virtual: o que comprador e vendedor fazem, quanto custa, prazos, o que fazer sem Cartão de Cidadão e com reserva de propriedade.",
    body: () => `
      <p class="fc-p">O registo de propriedade de um carro vendido entre particulares pode ser feito todo online, sem ir a uma conservatória. É o caminho mais barato e o mais rápido, mas exige que comprador e vendedor tenham Cartão de Cidadão com leitor e PIN. O prazo é de <b>60 dias</b> a contar da venda e quem tem de pedir e pagar o registo é o comprador.</p>
      <h2 class="fc-h2">Onde se faz</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Automóvel Online</b>, do IRN, em automovelonline.mj.pt, para a maioria das matrículas.</li>
        <li class="fc-li"><b>Conservatória Virtual</b>, do IRN, em conservatoria.justica.gov.pt, para as matrículas antigas das séries AA-00-00 a ZZ-99-99 e 00-00-AA a 99-99-KZ. Desde setembro de 2026 os pedidos online destas matrículas passaram para esta plataforma.</li>
      </ul>
      <h2 class="fc-h2">Passo a passo no Automóvel Online</h2>
      <ol class="fc-ul">
        <li class="fc-li"><b>O comprador entra no portal</b> com o Cartão de Cidadão no leitor e escolhe o pedido de registo de propriedade por compra e venda, com aprovação pelo vendedor. Indica a matrícula, a marca, o número de quadro (VIN, está no Documento Único Automóvel), a data da venda e os dados dos dois.</li>
        <li class="fc-li"><b>O vendedor recebe um email</b> e confirma os dados com o seu próprio Cartão de Cidadão. Sem esta confirmação o pedido não avança.</li>
        <li class="fc-li"><b>O comprador recebe a referência de pagamento</b> por Multibanco ou homebanking e tem 5 dias para pagar. Se não pagar, o pedido é anulado.</li>
        <li class="fc-li"><b>O registo fica feito</b>, normalmente em cerca de 2 dias úteis depois do pagamento, e o novo Documento Único Automóvel chega por correio à morada do novo proprietário.</li>
      </ol>
      <p class="fc-p">O mais seguro para os dois é fazer os passos 1 a 3 no próprio dia da venda, com os dois presentes e cada um com o seu cartão.</p>
      <h2 class="fc-h2">Quanto custa</h2>
      <p class="fc-p">Segundo o gov.pt, o registo online custa <b>55,30 €</b> dentro dos 60 dias e <b>120,30 €</b> depois disso. Corrigir um erro num pedido já submetido custa mais 10 €. Ao balcão é mais caro, entre 63,60 € e 65 € dentro do prazo conforme a fonte. Confirma o valor na tabela de custos do IRN antes de pagar.</p>
      <h2 class="fc-h2">Sem Cartão de Cidadão</h2>
      <p class="fc-p">O portal pede o certificado digital do Cartão de Cidadão, ou o certificado profissional de um advogado, solicitador ou notário. Não encontrámos nas páginas oficiais a Chave Móvel Digital como forma de entrar para registar um carro. Quem tem apenas autorização de residência faz normalmente o registo ao balcão de uma conservatória ou Loja do Cidadão, ou através de um destes profissionais.</p>
      <h2 class="fc-h2">Carro com reserva de propriedade</h2>
      <p class="fc-p">Se o carro ainda tem reserva a favor de um banco ou financeira, a reserva tem de ser extinta. É preciso a declaração do credor a confirmar que o crédito está pago. Online existe um pedido conjunto de extinção da reserva e compra e venda, mas o documento do credor só pode ser anexado por advogado, solicitador ou notário. Ao balcão, a extinção da reserva custa 32,50 € segundo a tabela do IRN.</p>
      <h2 class="fc-h2">E se o comprador não pede o registo</h2>
      <p class="fc-p">Passados os 60 dias, o vendedor pode pedir sozinho o registo em nome do comprador, pelo procedimento especial do vendedor, juntando a prova da venda. Também pode pedir a apreensão do carro ao IMT. Há mais detalhe no guia sobre o <a href="/pt/guias/registo-de-propriedade-automovel">registo de propriedade</a>.</p>`,
    faq: [
      ["Quanto custa o registo automóvel online?", "Segundo o gov.pt, 55,30 € dentro dos 60 dias após a venda e 120,30 € depois desse prazo. Corrigir um erro no pedido custa mais 10 €."],
      ["O vendedor tem de fazer alguma coisa no registo online?", "Sim. O comprador submete o pedido e o vendedor recebe um email para confirmar os dados com o seu Cartão de Cidadão. Sem essa confirmação o pedido não avança."],
      ["Quanto tempo demora o registo de propriedade online?", "Normalmente cerca de 2 dias úteis depois do pagamento. O comprador tem 5 dias para pagar a referência, senão o pedido é anulado. O novo Documento Único Automóvel chega por correio."],
      ["Posso registar o carro online com a Chave Móvel Digital?", "As páginas oficiais que consultámos indicam o Cartão de Cidadão com leitor e PIN, ou o certificado de um advogado, solicitador ou notário. Sem Cartão de Cidadão, o caminho habitual é o balcão de uma conservatória ou de uma Loja do Cidadão."],
    ],
    sources: ["govRegisto", "irnCustos", "autoOnline", "autoOnlineFaq", "conservatoriaVirtual", "imtProcEspecial", "decoReservaCancelar"],
  },
  {
    slug: "requerimento-registo-automovel",
    updated: "2026-11-14",
    title: "Requerimento de registo automóvel: como preencher e onde entregar",
    h1: "Requerimento de registo automóvel: como preencher e onde entregar",
    description: "O requerimento de registo automóvel em papel para transferir a propriedade de um carro: que quadros preenche o comprador e o vendedor, o que levar, onde entregar e quanto custa ao balcão.",
    body: () => `
      <p class="fc-p">Quando o registo não é feito online, a transferência de propriedade de um carro faz-se com o <b>Requerimento de Registo Automóvel</b>, o modelo único do IRN, que se descarrega na página de impressos do IRN ou se pede ao balcão. O prazo é o mesmo: 60 dias a contar da venda, e a obrigação de pedir o registo é do comprador.</p>
      <h2 class="fc-h2">Quem preenche o quê</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Quadro do sujeito ativo</b>: os dados do comprador, que é quem passa a ser proprietário.</li>
        <li class="fc-li"><b>Quadro do sujeito passivo</b>: os dados do vendedor.</li>
        <li class="fc-li"><b>Declaração do vendedor</b>: o vendedor indica a data em que vendeu o carro e assina. Numa venda sem contrato escrito, é esta declaração que prova a compra e venda.</li>
      </ul>
      <p class="fc-p">O formulário só exige reconhecimento de assinaturas quando alguém assina em representação de outra pessoa. Para pedidos enviados pelo correio não encontrámos uma regra clara, por isso confirma com a conservatória antes de enviar.</p>
      <h2 class="fc-h2">O que levar</h2>
      <ul class="fc-ul">
        <li class="fc-li">O requerimento preenchido e assinado.</li>
        <li class="fc-li">O Documento Único Automóvel do carro.</li>
        <li class="fc-li">O contrato ou declaração de compra e venda assinado pelos dois, se existir.</li>
        <li class="fc-li">Documento de identificação e NIF do comprador e do vendedor.</li>
        <li class="fc-li">Se houver reserva de propriedade, a declaração do credor a confirmar que o crédito está pago.</li>
      </ul>
      <h2 class="fc-h2">Onde entregar</h2>
      <p class="fc-p">Em qualquer conservatória com competência para o registo automóvel, independentemente de onde vives, numa Loja do Cidadão ou pelo correio. Para quem tem Cartão de Cidadão, o pedido online é mais barato: vê o <a href="/pt/guias/registo-automovel-online-passo-a-passo">registo automóvel online passo a passo</a>.</p>
      <h2 class="fc-h2">Quanto custa ao balcão</h2>
      <p class="fc-p">Dentro dos 60 dias, entre 63,60 € (gov.pt) e 65 € (tabela do IRN). Fora do prazo, a taxa é paga em dobro: cerca de 130 € pela tabela do IRN e 138,35 € segundo o gov.pt. O registo urgente custa mais uma taxa. Online, dentro do prazo, custa 55,30 €.</p>`,
    faq: [
      ["Onde se descarrega o requerimento de registo automóvel?", "Na página de impressos e modelos do IRN, ou pede-se ao balcão de uma conservatória ou Loja do Cidadão."],
      ["O requerimento de registo automóvel tem de ser assinado pelos dois?", "O comprador assina como requerente e o vendedor assina a declaração em que indica a data da venda. O reconhecimento de assinaturas só é exigido no formulário quando alguém assina em representação de outra pessoa."],
      ["Quanto custa entregar o requerimento ao balcão?", "Entre 63,60 € e 65 € dentro dos 60 dias, conforme a fonte, e cerca do dobro fora do prazo. Online, dentro do prazo, custa 55,30 €."],
    ],
    sources: ["irnImpressos", "irnCustos", "govRegisto", "justicaRegistar"],
  },
  {
    slug: "verificar-historico-carro-gratis",
    audience: "comprador",
    updated: "2026-11-14",
    title: "Como verificar o histórico de um carro usado, grátis e por poucos euros",
    h1: "Como verificar o histórico de um carro usado antes de comprar",
    description: "O que podes verificar de graça e por poucos euros antes de comprar um carro usado em Portugal: certidão permanente, inspeções com quilómetros, seguro, recalls e o histórico do anúncio.",
    body: () => `
      <p class="fc-p">Antes de entregar dinheiro por um carro usado, dá para confirmar muita coisa sem pagar nada ou pagando poucos euros, e quase tudo em fontes oficiais. Esta é a ordem que faz sentido.</p>
      <h2 class="fc-h2">De graça</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>A última inspeção.</b> A ficha da última inspeção periódica deve andar no carro. Pede-a ao vendedor e compara os quilómetros com os do anúncio.</li>
        <li class="fc-li"><b>Recalls por fazer.</b> Na plataforma RECALL, da ACAP com o IMT, pesquisas pela matrícula ou pelo VIN. Desde 1 de março de 2026, um recall ativo por fazer chumba o carro na inspeção.</li>
        <li class="fc-li"><b>Se tem seguro.</b> O FGA tem uma consulta por matrícula, e a ASF tem a aplicação «Tem Seguro?».</li>
        <li class="fc-li"><b>O próprio anúncio.</b> No <a href="/pt/avaliar">Carsbuyer</a> colas o link do anúncio do OLX ou do Standvirtual e vês há quanto tempo está à venda, quantas vezes baixou o preço, se o mesmo carro já foi anunciado antes e se o preço está acima ou abaixo do mercado.</li>
      </ul>
      <h2 class="fc-h2">Por 10 €: a certidão permanente do registo</h2>
      <p class="fc-p">Pedida online no IRN, sem login, mostra quem é o proprietário registado e os ónus: penhoras, hipotecas e reserva de propriedade a favor de um banco. É válida 6 meses. Se o vendedor não é o proprietário registado, ou se há uma penhora, pára aí. A versão em papel custa 17 € e é a que mostra os proprietários anteriores.</p>
      <h2 class="fc-h2">Por 27 €: as inspeções com os quilómetros</h2>
      <p class="fc-p">O IMT emite online uma certidão das inspeções técnicas: em cada inspeção periódica feita em Portugal, se o carro passou e com quantos quilómetros. Qualquer pessoa a pode pedir, não é preciso ser o dono. Quilómetros que descem de uma inspeção para a seguinte são o sinal mais claro de conta-quilómetros adulterado. Ao balcão ou pelo correio custa 30 €.</p>
      <h2 class="fc-h2">Relatórios pagos internacionais</h2>
      <p class="fc-p">Serviços como a carVertical juntam dados de vários países: acidentes declarados, quilómetros registados fora de Portugal e fotos de anúncios antigos. Valem mais para carros importados, cujo passado não aparece nas fontes portuguesas.</p>
      <h2 class="fc-h2">Resumo</h2>
      <ol class="fc-ul">
        <li class="fc-li">Anúncio e preço: grátis, no Carsbuyer.</li>
        <li class="fc-li">Recalls e seguro: grátis.</li>
        <li class="fc-li">Proprietário e penhoras: certidão permanente, 10 €.</li>
        <li class="fc-li">Quilómetros nas inspeções: certidão do IMT, 27 €.</li>
        <li class="fc-li">Passado fora de Portugal: relatório internacional, se o carro foi importado.</li>
      </ol>`,
    faq: [
      ["Como saber se um carro usado tem penhoras ou reserva de propriedade?", "Com a certidão permanente do registo automóvel, que se pede online no IRN por 10 € sem login. Mostra o proprietário registado e os ónus, como penhoras e reserva de propriedade."],
      ["Como verificar os quilómetros de um carro usado?", "O IMT emite online, por 27 €, uma certidão com o resultado e os quilómetros de cada inspeção periódica feita em Portugal. Qualquer pessoa a pode pedir. Quilómetros que descem entre inspeções indicam adulteração."],
      ["Há forma de ver o histórico de um carro de graça?", "Sim, em parte: a ficha da última inspeção, os recalls na plataforma RECALL, o seguro na consulta do FGA e o histórico do anúncio no Carsbuyer. Proprietário, penhoras e quilómetros de todas as inspeções exigem certidões pagas, de 10 € e 27 €."],
    ],
    sources: ["govCertidao", "govInspecoes", "govInspecao", "imtRecall", "recall", "fgaMatricula", "decoCarroUsado"],
  },
  {
    slug: "burlas-e-pagamento-seguro",
    title: "Burlas na venda de carros e como receber o dinheiro com segurança",
    h1: "Burlas na venda de carros e como receber o dinheiro",
    description: "As burlas mais comuns em anúncios de carros no OLX e no CustoJusto, segundo os alertas da GNR, da PSP e da DECO, e as regras simples para receber o pagamento sem risco.",
    body: () => `
      <p class="fc-p">Quase todas as burlas na venda de carros entre particulares têm o mesmo desenho: alguém que não está presente pede-te para fazeres algo com o teu telemóvel ou com o teu dinheiro antes de veres o comprador. As forças de segurança e a DECO descrevem as variantes; a defesa é uma só.</p>
      <h2 class="fc-h2">As burlas mais comuns</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>O «pagamento» por MB WAY.</b> O falso comprador diz que já pagou e que tens de «aceitar» ou «confirmar» a transferência seguindo instruções ao telefone; na verdade estás a autorizar um pagamento ou um levantamento a favor dele. A GNR e a DECO alertaram para esta burla em anúncios do OLX e do CustoJusto.</li>
        <li class="fc-li"><b>O anúncio clonado.</b> Copiam as fotos do teu carro, publicam-no mais barato noutro sítio e cobram sinais a compradores que nunca vão receber carro nenhum. O teu nome fica associado à burla. Pesquisa as tuas fotos de vez em quando e denuncia.</li>
        <li class="fc-li"><b>O comprador do estrangeiro.</b> Paga «a mais» por cheque ou transferência e pede que reenvies a diferença ao transportador. O cheque é falso e o transportador é o burlão.</li>
        <li class="fc-li"><b>O ensaio sem regresso.</b> Uma pessoa pede para experimentar o carro sozinha. Regra simples: vais sempre no carro, com o documento de identificação da pessoa fotografado antes de arrancar.</li>
      </ul>
      <h2 class="fc-h2">Como receber o dinheiro</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Transferência bancária confirmada na tua conta</b>, não numa captura de ecrã. Para valores altos, fazer a transferência num balcão, com os dois presentes, é o método mais tranquilo.</li>
        <li class="fc-li"><b>MB WAY só para valores pequenos</b> e só depois de veres o dinheiro na tua aplicação. Nunca sigas instruções de um desconhecido sobre «como usar o MB WAY».</li>
        <li class="fc-li"><b>Cheque só se for visado</b> pelo banco emissor, e mesmo assim confirma-o antes de entregar o carro.</li>
        <li class="fc-li"><b>Sinal</b> apenas por transferência, com recibo escrito que diga o que acontece se o negócio não se concretizar.</li>
      </ul>
      <p class="fc-p">E, em qualquer caso, os documentos só mudam de mãos quando o dinheiro está na tua conta. Um comprador sério não tem pressa nesse ponto.</p>`,
    faq: [
      ["Como funciona a burla do MB WAY na venda de carros?", "O falso comprador diz que já pagou e pede que confirmes a receção seguindo passos ao telefone. Esses passos autorizam um pagamento ou levantamento a favor dele. Nenhuma receção de dinheiro exige ações da tua parte: se o dinheiro chegou, aparece na tua aplicação sem fazeres nada."],
      ["Qual é a forma mais segura de receber o pagamento de um carro?", "Transferência bancária confirmada na tua conta antes de entregar documentos e chaves; para valores altos, a transferência feita ao balcão com os dois presentes. Capturas de ecrã e comprovativos enviados por mensagem não provam nada."],
      ["Devo deixar o comprador experimentar o carro sozinho?", "Não. Vai sempre no carro, fotografa o documento de identificação antes de arrancar e escolhe um percurso conhecido."],
    ],
    sources: ["gnrMbway", "pspBurla", "decoMbway"],
  },
  {
    slug: "quanto-pedir-e-quanto-tempo-demora",
    title: "Quanto pedir pelo carro e quanto tempo demora a vender",
    h1: "Quanto pedir pelo carro e quanto tempo demora a vender",
    description: "Como fixar o preço de um carro usado a partir dos anúncios reais do mesmo modelo e ano, quantos vendedores acabam por baixar o preço e em quantos dias os anúncios saem do OLX.",
    body: ({ market, models, stats }) => `
      <p class="fc-p">O preço certo não é o que o carro te custou nem o que gostavas de receber: é o que o mercado está a pedir hoje por carros como o teu, corrigido pelo teu estado e pelos teus quilómetros. Medimos isso todos os dias${stats && stats.listings ? ` em ${fmtNum(stats.listings)} anúncios ativos` : ""} e publicamos por modelo e ano.</p>
      <h2 class="fc-h2">Três números antes de escrever o preço</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>A mediana do teu modelo e ano.</b> Metade dos anúncios pede menos, metade pede mais. Está em cada página de <a href="/pt/precos">preços por modelo</a>, e a <a href="/pt/avaliar">avaliação por modelo e ano</a> dá-a para o teu caso.</li>
        <li class="fc-li"><b>O intervalo onde fica metade dos anúncios.</b> Acima do limite de cima competes com carros mais novos ou com menos quilómetros; abaixo do de baixo, o comprador desconfia antes de perguntar.</li>
        <li class="fc-li"><b>Quantos baixam o preço.</b> ${marketLine(market) || "A percentagem de anúncios com descida de preço está em cada página de modelo."} A descida mediana é a folga que faz sentido deixar entre o preço que pedes e o que aceitas.</li>
      </ul>
      <h2 class="fc-h2">Quanto tempo demora</h2>
      <p class="fc-p">Um anúncio do OLX corre em ciclos de 30 dias e muitos acabam aí sem serem renovados; esses contam como carros ainda por vender. Os modelos que saem mais depressa, entre os que acompanhamos com amostra grande:</p>
      ${fastestTable(models)}
      <p class="fc-p">A lista completa, com a percentagem que sai em 30, 60 e 90 dias por modelo, está em <a href="/pt/liquidez">tempo de venda por modelo</a>; a página do teu modelo em <a href="/pt/vender">vender</a> junta o preço a pedir, os dias e o pedido de propostas.</p>
      <h2 class="fc-h2">Há uma melhor altura do ano?</h2>
      <p class="fc-p">Ainda não temos um ano completo de dados para o afirmar com números, e não vamos inventar. O que já medimos é o que decide dentro de cada mês: o preço a que pões o carro e os quilómetros face à idade. Um carro ao preço da mediana sai no primeiro ciclo em muitos modelos; um carro acima do intervalo espera um segundo ciclo e acaba por baixar.</p>`,
    faq: [
      ["Como sei quanto pedir pelo meu carro?", "Pela mediana e pelo intervalo dos anúncios do mesmo modelo e ano, corrigidos pelos teus quilómetros e estado. A avaliação por modelo e ano dá esse número em segundos; a página do modelo mostra a evolução por ano."],
      ["Quantos vendedores baixam o preço?", mk => (mk && mk.cu != null)
        ? `No mercado de particulares que acompanhamos, ${pct(mk.cu)} em cada 100 anúncios baixam o preço antes de sair do ar${mk.cp != null ? `, em mediana ${pct(mk.cp)}% face ao primeiro preço registado` : ""}. Por modelo o valor varia e está em cada página de vender.`
        : "Depende do modelo: a percentagem de anúncios com descida de preço e a descida mediana estão em cada página de vender."],
      ["Em quantos dias se vende um carro usado em Portugal?", mk => `${(mk && mk.md != null) ? `A mediana do mercado é de ${mk.md} dias` : "A mediana do mercado passa de um mês"}, com grandes diferenças entre modelos: os pequenos citadinos populares saem em duas ou três semanas, os carros caros e os menos comuns esperam perto de dois meses.`],
    ],
    sources: [],
  },
  {
    slug: "vender-carro-a-stand",
    title: "Vender o carro a um stand ou por tua conta: o que cada opção custa",
    h1: "Vender a um stand ou por tua conta",
    description: "As três saídas para um carro usado: anúncio próprio, venda imediata a um stand e retoma. Quanto custa esperar, medido em anúncios reais, e como ler uma proposta de compra imediata.",
    body: ({ market, models }) => {
      const m = market || {};
      const wait = m.md != null ? `<b>${m.md} dias</b>` : "cerca de um mês";
      return `
      <p class="fc-p">Um carro tem três saídas, e a diferença entre elas é sempre a mesma: tempo contra dinheiro. Podes anunciá-lo tu, entregá-lo a um stand por um valor imediato, ou dá-lo em retoma na compra do seguinte. Esta página mede a primeira, diz o que a segunda te dá, e é honesta sobre o que não sabemos dela.</p>

      <h2 class="fc-h2">O que custa vender por tua conta</h2>
      <p class="fc-p">Acompanhamos os anúncios de particulares no OLX até saírem${m.n ? `, ${fmtNum(m.n)} até agora` : ""}. Metade sai em ${wait}${m.q3 != null ? `, mas um quarto ainda cá está ao fim de <b>${m.q3} dias</b>` : ""}${m.s90 != null ? `, e ao fim de três meses <b>${pct(1 - m.s90)} em cada 100</b> continuam à venda` : ""}.${m.cu != null ? ` Pelo caminho, <b>${pct(m.cu)} em cada 100</b> vendedores baixam o preço${m.cp != null ? `, em mediana ${pct(m.cp)}%` : ""}.` : ""}${m.rb != null ? ` E <b>${pct(m.rb)} em cada 100</b> dos anúncios que desapareceram voltaram como anúncio novo: não venderam à primeira.` : ""}</p>
      <p class="fc-p">Não é o mesmo para todos os carros. Estes são os modelos onde esperar custa mais — os que, ao fim de três meses, mais vezes continuam à espera de comprador:</p>
      ${slowestTable(models)}
      <p class="fc-p">Os números do teu modelo estão em <a href="/pt/vender">quanto pedir por modelo</a>, e o detalhe por preço, idade e distrito em <a href="/pt/liquidez">tempo de venda</a>.</p>

      <h2 class="fc-h2">O que um stand te dá</h2>
      <p class="fc-p">Recebes hoje, ou em dois ou três dias. Não respondes a mensagens, não marcas visitas, não deixas estranhos conduzir o teu carro e não tratas do registo com alguém que acabaste de conhecer. Para quem já comprou o carro seguinte, ou precisa do dinheiro numa data, isso vale alguma coisa — e a conta é essa: quanto vale para ti.</p>

      <h2 class="fc-h2">O que um stand te custa, e porque não to dizemos</h2>
      <p class="fc-p"><b>Não medimos o que um stand paga.</b> A proposta de compra imediata não é pública, não aparece em anúncio nenhum e o nosso acompanhamento cobre só anúncios de particulares. Podíamos escrever aqui uma percentagem plausível; não vamos, porque seria inventada. O que temos é o outro lado da conta, medido, e é com ele que se lê uma proposta: a diferença entre o que te oferecem e o que os anúncios do teu modelo pedem é o preço do tempo que poupas.</p>

      <h2 class="fc-h2">A retoma esconde o número</h2>
      <p class="fc-p">Numa retoma há dois preços — o do carro que compras e o do que entregas — e é fácil mexer num para compensar o outro. Um desconto generoso na retoma pode sair de um desconto que deixaste de ter no carro novo, e ninguém te mente para isso acontecer. Pede os dois números separados: <b>quanto custa o carro novo sem retoma</b> e <b>quanto dão pelo teu</b>. Só depois de os teres em separado é que a comparação com esta página faz sentido.</p>

      <h2 class="fc-h2">E a consignação</h2>
      <p class="fc-p">Há uma terceira via: deixar o carro num stand para ele vender em teu nome, contra uma comissão ou uma margem combinada. Ganhas a montra e a confiança de quem compra a um profissional, e continuas a esperar. Faz sentido para carros que se vendem devagar — e devagar é o que está na tabela acima.</p>

      <h2 class="fc-h2">Como ler uma proposta</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Começa pela mediana do teu modelo e ano</b>, não pelo que pagaste. Está na <a href="/pt/avaliar">avaliação por modelo e ano</a>.</li>
        <li class="fc-li"><b>Tira a cedência habitual.</b>${m.cu != null && m.cp != null ? ` No mercado, ${pct(m.cu)} em cada 100 acabam por baixar, em mediana ${pct(m.cp)}%.` : ""} É onde uma venda entre particulares costuma fechar.</li>
        <li class="fc-li"><b>Compara com a proposta.</b> A diferença é o que estás a pagar por não esperar ${wait} — e por não correr o risco de ficar dos que ainda cá estão aos três meses.</li>
        <li class="fc-li"><b>Pede a proposta por escrito</b>, com a matrícula e a data. Uma proposta que muda quando chegas ao stand não é uma proposta.</li>
      </ul>`;
    },
    faq: [
      ["Quanto paga um stand por um carro usado?", "Não medimos esse número e não o vamos inventar: a proposta de um stand não é pública e o nosso acompanhamento cobre anúncios de particulares. O que medimos é quanto custa a alternativa — os dias até vender e a cedência habitual — e é contra isso que uma proposta se lê."],
      ["Vale a pena dar o carro em retoma?", "Depende de conseguires ver o número. Numa retoma há dois preços e um pode compensar o outro, por isso pede em separado quanto custa o carro novo sem retoma e quanto dão pelo teu. Com os dois números em cima da mesa, a comparação com os anúncios do teu modelo passa a ser possível."],
      ["Quanto tempo demora vender um carro por minha conta?", "No mercado de particulares que acompanhamos, metade dos anúncios sai perto de um mês, um quarto ainda está no ar ao fim de quase dois, e uma parte continua à venda aos três meses. Por modelo o valor muda bastante e está na página de cada um."],
    ],
    sources: [],
  },
  {
    slug: "verificar-antes-de-comprar-carro-usado",
    audience: "comprador",
    title: "O que verificar antes de comprar um carro usado",
    h1: "O que verificar antes de comprar um carro usado",
    description: "O que o anúncio diz, o que esconde e o que só se vê no carro: preço face ao mercado, há quanto tempo está à venda, importação, papéis, garantia e a diferença entre comprar a um stand e a um particular.",
    body: ({ market, stats }) => {
      const m = market || {};
      return `
      <p class="fc-p">Um anúncio responde a três perguntas — modelo, ano, quilómetros — e cala-se nas outras. Esta lista separa o que dá para verificar antes de sair de casa${stats && stats.listings ? `, com o que medimos em ${fmtNum(stats.listings)} anúncios` : ""}, do que só se vê com o carro à frente.</p>

      <h2 class="fc-h2">Antes de sair de casa</h2>
      <h3 class="fc-h3">O preço, contra o mercado e não contra o vendedor</h3>
      <p class="fc-p">A pergunta não é se o preço parece bom: é onde cai entre os anúncios do mesmo modelo e ano. Cola o link em <a href="/pt/avaliar">avaliar um anúncio</a> e vês a mediana, o intervalo onde fica metade dos anúncios e onde este cai. Publicamos também <a href="/pt/metodologia">quanto a nossa própria estimativa erra</a>, por faixa de preço: abaixo dos 4 000 € lê alto e deve ser usada com desconfiança; acima dos 8 000 € acerta melhor.</p>
      <h3 class="fc-h3">Há quanto tempo está à venda, e se já baixou</h3>
      <p class="fc-p">É a informação que o anúncio nunca mostra e que muda a conversa.${m.cu != null ? ` No mercado, <b>${pct(m.cu)} em cada 100</b> vendedores acabam por baixar o preço${m.cp != null ? `, em mediana ${pct(m.cp)}%` : ""}` : ""}${m.cd != null && m.hd != null ? `, e os anúncios que baixaram estiveram <b>${m.cd} dias</b> no ar contra <b>${m.hd}</b> dos que aguentaram o preço` : ""}. Um carro parado há semanas tem margem; um carro de ontem, ao preço da mediana, não tem.${m.rb != null ? ` E <b>${pct(m.rb)} em cada 100</b> dos anúncios que desapareceram voltaram como anúncio novo — se o carro já foi recusado pelo mercado uma vez, vale perguntar porquê.` : ""}</p>
      <h3 class="fc-h3">Se é importado</h3>
      <p class="fc-p">Uma parte grande dos anúncios é de carros importados, e o rótulo assusta mais do que devia. <a href="/pt/metodologia">Medimos o que ele vale</a>: dentro do mesmo modelo, ano e quilometragem, um importado <b>fecha ao mesmo preço</b> que um nacional, só demora um pouco mais a vender. Quase todos já circulam com matrícula portuguesa e o ISV foi pago por um dono anterior. A exceção é o anúncio que <b>diz</b> que o carro ainda tem matrícula estrangeira ou legalização por concluir: aí o imposto é teu, e o <a href="/pt/isv">simulador de ISV</a> dá a ordem de grandeza.</p>
      <h3 class="fc-h3">Os quilómetros face à idade</h3>
      <p class="fc-p">Cada página de <a href="/pt/precos">preço por modelo e ano</a> traz a quilometragem mediana desse ano. Muito abaixo dela não é sorte: é um número para confirmar nas inspeções anteriores, onde a quilometragem fica registada em cada visita.</p>

      <h2 class="fc-h2">Com o carro à frente</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>Arranque a frio.</b> Combina ver o carro com o motor frio e não deixes que o liguem antes de chegares: fumo, ruídos e dificuldade em pegar desaparecem com o motor quente.</li>
        <li class="fc-li"><b>Test drive a sério.</b> Estrada e cidade, travagem forte, volante às direitas, marchas todas. Desliga o rádio.</li>
        <li class="fc-li"><b>Distribuição e embraiagem.</b> Pergunta quando foi feita a correia e pede fatura. É a reparação que apaga a diferença de preço entre dois carros iguais.</li>
        <li class="fc-li"><b>Ferrugem e alinhamento dos painéis.</b> Folgas desiguais entre portas, capô e guarda-lamas contam uma batida que o anúncio não conta.</li>
        <li class="fc-li"><b>Eletrónica e avisos no quadrante.</b> Liga tudo: vidros, climatização, sensores, luzes. Uma luz apagada à pressa volta a acender.</li>
        <li class="fc-li"><b>Uma inspeção paga por ti.</b> Uma revisão numa oficina da tua confiança, ou uma inspeção facultativa num centro, custa uma fração do que custa descobrir o problema depois.</li>
      </ul>

      <h2 class="fc-h2">Os papéis, antes de entregar dinheiro</h2>
      <ul class="fc-ul">
        <li class="fc-li"><b>O nome no DUA é o de quem vende?</b> Se não é, o carro não é dele para vender.</li>
        <li class="fc-li"><b>Reserva de propriedade cancelada?</b> Enquanto o banco a tiver, a venda não se regista. O passo a passo está em <a href="/pt/guias/vender-carro-com-credito">vender um carro com crédito</a>.</li>
        <li class="fc-li"><b>IUC pago e inspeção em dia?</b> Ambos seguem o carro e vão dar-te trabalho a ti.</li>
        <li class="fc-li"><b>Contrato e registo.</b> O que tem de ficar escrito e em que prazo está em <a href="/pt/guias/documentos-para-vender-carro">documentos</a> e em <a href="/pt/guias/registo-de-propriedade-automovel">registo de propriedade</a>.</li>
        <li class="fc-li"><b>O pagamento.</b> As burlas mais comuns e como receber em segurança estão em <a href="/pt/guias/burlas-e-pagamento-seguro">burlas e pagamento seguro</a>.</li>
      </ul>

      <h2 class="fc-h2">A um stand ou a um particular</h2>
      <p class="fc-p">A diferença não é só o preço. Quem compra a um profissional tem <b>garantia legal de conformidade</b>: o Decreto-Lei n.º 84/2021 fixa três anos para bens móveis e, num bem usado, o prazo pode ser reduzido a 18 meses <i>por acordo entre as partes</i>. Nos primeiros <b>dois anos</b>, um defeito que apareça presume-se existente à data da entrega, e é ao vendedor que cabe provar o contrário — não a ti.</p>
      <p class="fc-p">Esse regime rege os contratos <b>entre um profissional e um consumidor</b>. Numa compra a um particular não existe: o carro vai no estado em que está, e tudo o que não perguntaste antes fica para ti. É por isso que a mesma máquina custa mais numa montra — e é uma diferença que faz sentido pagar ou não, consoante o que já verificaste.</p>`;
    },
    faq: [
      ["O que devo verificar antes de comprar um carro usado?", "Antes de sair de casa: onde cai o preço face aos anúncios do mesmo modelo e ano, há quanto tempo está à venda e se já baixou, se é importado e se os quilómetros batem certo com a idade. Com o carro à frente: arranque a frio, test drive completo, correia de distribuição, ferrugem e alinhamento dos painéis. E os papéis antes do dinheiro."],
      ["Comprar um carro a um particular tem garantia?", "Não. A garantia legal de conformidade do Decreto-Lei n.º 84/2021 aplica-se aos contratos entre um profissional e um consumidor: três anos para bens móveis, redutíveis a 18 meses num bem usado por acordo entre as partes. Entre particulares o carro vende-se no estado em que está."],
      ["Um carro importado vale menos?", "Pelo que medimos, não: dentro do mesmo modelo, ano e quilometragem, um importado fecha ao mesmo preço que um nacional e apenas demora um pouco mais a vender. O ISV já costuma ter sido pago por um dono anterior; a exceção é o anúncio que diz que o carro ainda tem matrícula estrangeira."],
    ],
    sources: ["drGarantias", "decoGarantia", "govRegisto", "decoReserva"],
  },
  {
    slug: "depois-de-vender-seguro-iuc-via-verde",
    title: "Depois de vender o carro: seguro, IUC, Via Verde e a declaração de venda",
    h1: "Depois de vender: seguro, IUC, Via Verde e a prova da venda",
    description: "O que o vendedor tem de fazer nos dias a seguir à venda: avisar a seguradora, guardar a prova da venda, saber quem paga o IUC e o que fazer ao identificador da Via Verde.",
    body: () => `
      <p class="fc-p">O dinheiro entrou e o carro saiu, mas ainda há quatro coisas que ficam em teu nome até tratares delas.</p>
      <h2 class="fc-h2">Seguro</h2>
      <p class="fc-p">Avisa a seguradora por escrito com a data exata da venda: a cobertura termina no fim desse dia e a apólice deixa de ser cobrada. Se vais comprar outro carro, pergunta pela transferência da apólice para a matrícula nova, que costuma ser possível dentro de um prazo. A DECO PROteste tem uma <a href="${SRC.decoSeguro[1]}" rel="noopener" target="_blank">minuta de carta</a> para a cessação por venda.</p>
      <h2 class="fc-h2">IUC</h2>
      <p class="fc-p">O imposto segue o proprietário registado. Enquanto o registo não passar para o comprador, as notificações continuam a chegar-te. Depois de a transferência ser registada dentro dos 60 dias, o comprador passa a ser o sujeito do imposto. Se o comprador se atrasar, usa o contrato assinado para provar a data da venda.</p>
      <h2 class="fc-h2">Via Verde</h2>
      <p class="fc-p">Tira o identificador do carro antes de o entregar. Se vais ter outro carro, a Via Verde permite associar o mesmo identificador à matrícula nova sem custo, pela área de cliente; as instruções estão nas <a href="${SRC.viaVerde[1]}" rel="noopener" target="_blank">perguntas frequentes da Via Verde</a>. Se não vais ter carro, cancela o contrato do identificador para não continuares a pagar as passagens de outra pessoa.</p>
      <h2 class="fc-h2">A prova da venda</h2>
      <p class="fc-p">Guarda durante anos: o contrato assinado, a cópia da identificação do comprador, o comprovativo da transferência bancária e, se o fizeste, o comprovativo do pedido de registo. É com isso que respondes a uma multa ou a um IUC que chegue em teu nome por um carro que já não é teu.</p>
      <h2 class="fc-h2">E o IRS?</h2>
      <p class="fc-p">A venda ocasional do carro pessoal não é um rendimento tributável em IRS: a lista de mais-valias do Código do IRS não inclui automóveis, e as <a href="${SRC.atMaisValias[1]}" rel="noopener" target="_blank">perguntas frequentes do Portal das Finanças</a> sobre mais-valias não os mencionam. Quem compra e vende carros com regularidade já não é um particular a vender o seu carro, e essa atividade tem outro enquadramento.</p>`,
    faq: [
      ["Tenho de avisar a seguradora quando vendo o carro?", "Sim, por escrito e com a data da venda. A cobertura termina nesse dia e a apólice deixa de ser cobrada; se comprares outro carro, pergunta pela transferência para a matrícula nova."],
      ["Quem paga o IUC no ano da venda?", "O proprietário registado. Depois de a transferência ser registada, o comprador passa a ser responsável; até lá, as notificações chegam ao vendedor, que responde com a prova da data da venda."],
      ["Pago IRS por vender o meu carro?", "Não, quando é a venda ocasional do carro pessoal: os automóveis não estão na lista de mais-valias do Código do IRS. Comprar e vender carros com regularidade é uma atividade económica com outro enquadramento."],
    ],
    sources: ["decoSeguro", "viaVerde", "atMaisValias", "govRegisto"],
  },
];

export function guideBySlug(slug) {
  return GUIDES.find(g => g.slug === slug) || null;
}

const GUIDE_SETS = {
  vender: ["Antes de fechar negócio", [
    ["vender-carro-a-stand", "vender a um stand ou por tua conta: o que cada opção custa"],
    ["documentos-para-vender-carro", "que documentos entregar e o contrato de compra e venda"],
    ["registo-de-propriedade-automovel", "como se faz o registo automóvel, em que prazo e quem paga"],
    ["registo-automovel-online-passo-a-passo", "o registo online passo a passo, com o comprador ao lado"],
    ["burlas-e-pagamento-seguro", "receber o dinheiro sem levar uma burla"],
    ["depois-de-vender-seguro-iuc-via-verde", "o seguro, o IUC e a Via Verde depois da venda"],
  ]],
  importar: ["Se o carro veio de fora", [
    ["vender-carro-importado", "vender um carro importado: matrícula portuguesa e a regra dos 12 meses"],
    ["registo-de-propriedade-automovel", "como se faz o registo automóvel, em que prazo e quem paga"],
  ]],
  preco: ["Antes de decidir", [
    ["verificar-antes-de-comprar-carro-usado", "se vais comprar: o que verificar antes de entregar dinheiro"],
    ["quanto-pedir-e-quanto-tempo-demora", "se vais vender: quanto pedir e em quantos dias costuma sair"],
    ["vender-carro-a-stand", "vender a um stand ou por tua conta: o que cada opção custa"],
    ["documentos-para-vender-carro", "que documentos entregar e o contrato de compra e venda"],
  ]],
  comprar: ["Antes de entregar dinheiro", [
    ["verificar-antes-de-comprar-carro-usado", "o que verificar antes de comprar um carro usado"],
    ["verificar-historico-carro-gratis", "verificar o histórico do carro de graça e por poucos euros"],
    ["burlas-e-pagamento-seguro", "receber e pagar sem levar uma burla"],
    ["registo-de-propriedade-automovel", "como se faz o registo automóvel, em que prazo e quem paga"],
  ]],
};

export function guideBlock(kind) {
  const spec = GUIDE_SETS[kind];
  if (!spec) return "";
  const [heading, entries] = spec;
  const items = entries.filter(([slug]) => guideBySlug(slug));
  if (!items.length) return "";
  return `
    <section class="section fc-wrap" style="padding-top:0;">
      <h2 class="fc-h2">${escapeHtml(heading)}</h2>
      <ul class="fc-ul">${items.map(([slug, anchor]) =>
        `<li><a href="/pt/guias/${slug}">${escapeHtml(anchor)}</a></li>`).join("")}</ul>
    </section>`;
}

function buyerHelpBlock() {
  return `
    <div class="exclusive" style="background:#F4F5F7;border:1px solid #E3E5E9;align-items:flex-start;">
      <span style="font-size:15px;">🔎</span>
      <span class="x" style="color:#5B606B;"><b style="color:#16181D;">Tens um anúncio à vista?</b> Cola o link e dizemos onde cai o preço face aos anúncios do mesmo modelo e ano, e quanto costuma haver para negociar. <a href="/pt/avaliar" style="color:#177A47;font-weight:600;">Avaliar esse anúncio&nbsp;→</a></span>
    </div>`;
}

function claimHelpBlock(slug) {
  return `
    <div class="exclusive" style="background:#F4F5F7;border:1px solid #E3E5E9;align-items:flex-start;">
      <span class="x" style="color:#5B606B;">Escolhe o modelo, o ano e a data do acidente e vê quantos carros iguais estavam à venda nesse dia, com a mediana dos preços. <a href="/pt/valor-venal" style="color:#177A47;font-weight:600;"${analyticsClick("valor_cta", { click_source: slug, market: "pt" })}>Ver os anúncios desse dia, grátis&nbsp;→</a> Para juntar à reclamação há o <a href="/pt${REPORT_PATH}#pedido" style="color:#177A47;"${analyticsClick("report_cta", { click_source: slug, market: "pt" })}>relatório com todos os anúncios</a>.</span>
    </div>`;
}

function guideNav(current) {
  return GUIDES.filter(g => g.slug !== current.slug && (current.audience !== "sinistro" || g.audience === "sinistro"))
    .map(g => `<li class="fc-li"><a href="/pt/guias/${g.slug}">${escapeHtml(g.title)}</a></li>`).join("");
}

function sourcesBlock(keys) {
  const items = (keys || []).map(k => SRC[k]).filter(Boolean)
    .map(([label, url]) => `<li class="fc-li"><a href="${url}" rel="noopener" target="_blank">${escapeHtml(label)}</a></li>`).join("");
  return items ? `<h2 class="fc-h2">Fontes</h2><ul class="fc-ul">${items}</ul>` : "";
}

export function renderGuide({ guide, models, market, stats, host, depositCount, builtAt }) {
  const canonical = `https://${host}/pt/guias/${guide.slug}`;
  const buyer = guide.audience === "comprador";
  const claim = guide.audience === "sinistro";
  const faq = guide.faq.map(([q, a]) => [q, typeof a === "function" ? a(market) : a]);
  const body = crumbs([{ name: "Início", href: "/pt" }, { name: "Guias", href: "/pt/guias" }, { name: guide.title }]) + `
    <section class="section fc-wrap" style="padding-top:16px;">
      <h1 class="fc-h1">${escapeHtml(guide.h1)}</h1>
      <div class="mono" style="font-size:11.5px;color:#9A9FA8;margin:-6px 0 18px;">Atualizado a ${guide.updated || UPDATED} · ${claim ? "guia para quem teve um carro com perda total" : buyer ? "guia para quem compra a um particular" : "guia para vendedores particulares"} · não substitui aconselhamento jurídico</div>
      ${guide.body({ models, market, stats })}
      <h2 class="fc-h2">Perguntas frequentes</h2>
      ${faq.map(([q, a]) => `<details class="indep-note" style="margin:0 0 8px;"><summary>${escapeHtml(q)}</summary><p style="margin:8px 0 0;">${escapeHtml(a)}</p></details>`).join("")}
      ${sourcesBlock(guide.sources)}
    </section>
    ${guide.reportInBody ? "" : `<section class="section" style="padding:0 22px;max-width:680px;margin:0 auto;">
      ${claim ? claimHelpBlock(guide.slug) : buyer ? buyerHelpBlock() : sellerHelpBlock({ slug: "", name: "", year: null, median: null, heading: "Vais vender o teu carro?" })}
    </section>`}
    <section class="section fc-wrap" style="padding-bottom:70px;">
      <h2 class="fc-h2">${claim ? "Outros guias sobre perda total" : "Outros guias"}</h2>
      <ul class="fc-ul">${guideNav(guide)}</ul>
      <p class="fc-p"><a href="/pt/vender">Quanto pedir por modelo</a> · <a href="/pt/avaliar">Avaliar o meu carro</a> · <a href="/pt/guias">Todos os guias</a></p>
    </section>`;
  return layout({
    title: guide.title,
    description: guide.description,
    canonical, body, zone: "all", nav: "avaliar", depositCount, index: true, host,
    jsonLd: {
      "@context": "https://schema.org",
      "@graph": [
        {
          "@type": "Article", "url": canonical, "inLanguage": "pt-PT",
          "headline": guide.title, "description": guide.description,
          "datePublished": guide.published || guide.updated || UPDATED, "dateModified": guide.updated || UPDATED,
          "author": { "@type": "Organization", "name": "Carsbuyer", "url": `https://${host}/` },
          "publisher": { "@type": "Organization", "name": "Carsbuyer", "url": `https://${host}/` },
          "mainEntityOfPage": canonical,
        },
        breadcrumbLd(host, [{ name: "Início", href: "/pt" }, { name: "Guias", href: "/pt/guias" }, { name: guide.title }]),
        faqLd(faq),
      ],
    },
  });
}

export const GUIDES_HUB_UPDATED = "2026-12-12";

export function renderGuidesHub({ market, stats, host, depositCount, builtAt, claimsOnly = false }) {
  const canonical = `https://${host}/pt/guias`;
  const title = "Guias do automóvel em Portugal: compra, venda e perda total";
  const description = "Guias para comprar ou vender um carro usado e para responder a uma proposta de perda total. Documentos, valor venal, salvado e um modelo de carta à seguradora.";
  const guideItem = g => `<li class="fc-li"><a href="/pt/guias/${g.slug}"><b>${escapeHtml(g.title)}</b></a><br>${escapeHtml(g.description)}</li>`;
  const claims = GUIDES.filter(g => g.audience === "sinistro").map(guideItem).join("");
  const otherGuides = claimsOnly ? "" : GUIDES.filter(g => g.audience !== "sinistro").map(guideItem).join("");
  const body = crumbs([{ name: "Início", href: "/pt" }, { name: "Guias" }]) + `
    <section class="section fc-wrap" style="padding-top:16px;">
      <h1 class="fc-h1">${title}</h1>
      <h2 class="fc-h2" id="perda-total">Perda total e indemnização</h2>
      <p class="fc-p">Recebeste uma proposta da seguradora? Vê como conferir o valor venal, responder por escrito ou <a href="/pt${REPORT_PATH}">pedir um relatório com anúncios à data do acidente</a>.</p>
      <ul class="fc-ul">${claims}</ul>
      ${otherGuides ? `<h2 class="fc-h2">Comprar e vender um carro usado</h2>
      <ul class="fc-ul">${otherGuides}</ul>` : ""}
      ${market && market.s30 != null ? `<p class="fc-p">${marketLine(market)}</p>` : ""}
      ${stats && stats.listings ? provenance({ n: stats.listings, builtAt, measure: "Preço pedido em anúncios ativos (mediana e P25-P75); dias até sair do anúncio" }) : ""}
      <p class="fc-p" style="margin-top:18px;"><a href="/pt/vender">Quanto pedir por modelo</a> · <a href="/pt/avaliar">Avaliar o meu carro</a> · <a href="/pt/liquidez">Tempo de venda</a></p>
    </section>
    <div style="height:60px;"></div>`;
  return layout({
    title,
    description,
    canonical, body, zone: "all", nav: "avaliar", depositCount, index: true, host,
    jsonLd: {
      "@context": "https://schema.org",
      "@graph": [
        { "@type": "CollectionPage", "url": canonical, "inLanguage": "pt-PT", "name": title },
        breadcrumbLd(host, [{ name: "Início", href: "/pt" }, { name: "Guias" }]),
      ],
    },
  });
}
