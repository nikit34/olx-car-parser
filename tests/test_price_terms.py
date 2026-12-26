from unittest.mock import patch

import pandas as pd
import pytest

from src.analytics.price_terms import incomplete_price_phrase
from src.dashboard.data_loader import compute_signals

INCOMPLETE = [
    (7000, "valor de venda 7000 euros + crédito associado no valor de 5.890 euros "
           "mensalidade de 224 euros mês"),
    (7000, "Preço 9000€ Posso aceitar 7000€ mas com retoma de carro de 3000€"),
    (8500, "No valor solicitado acresce IVA à taxa legal que poderá ser deduzido"),
    (12500, "Tem 98.000 km. Ao valor indicado acresce IVA"),
    (29950, "Ao valor apresentado acresce IVA. IVA dedutível"),
    (24490, "Valor: 24.490 € Acresce IVA à taxa legal em vigor (IVA dedutível)"),
    (35000, "dedução do IVA por empresa. Valor de 35.000 mais IVA"),
    (27000, "Rede divisória Valor + IVA"),
    (29890, "29890€ + IVA = 36765€ Tesla Model S"),
    (60000, "VALOR com iva dedutivel incluído - 60000 + IVA : 73800 €"),
    (1000, "Carro está financiado e quero repassar o financiamento, faltam 57x"),
    (3000, "Vendo por 3.000€ e o comprador assume a dívida restante de 17.500€"),
    (7950, "Negociavel Valor anunciado e o valor da entrada demais parcelas negociado"),
    (15000, "CEDÊNCIA DE CREDITO. bmw 1.6 256 € mes Fica por pagar 80"),
    (12500, "anunciado especificamente para cedência de contrato de crédito"),
    (1352, "Cedência contratual de contrato de Renting - Porsche Taycan"),
    (30500, "Preço válido para financiamento na Motorpor"),
    (8500, "71.000KM. Bateria Alugada. Valor EUR 8500"),
    (7200, "Regime da bateria: Aluguer (mensalidade Renault)"),
    (7900, "Bateria própria de 40KWH. Veículo com bateria em aluguer com contrato direto "
           "com a RCI, por 99 euros/mês"),
    (19000, "Valor sem IVA: 19.000 € * IVA (23%): 4.370 €"),
    (34500, "Preço: 42.435€ com IVA incluído. Para empresas: 34.500€ + IVA"),
    (5000, "peço o valor de 5000€ e a pessoa que comprar assume o restante das prestações"),
    (2500, "Viatura com crédito, valor do anúncio para transferência do crédito, podemos "
           "negociar valor para entregar quitado"),
    (6999, "Valor: 13000€ (o olx não deixa colocar o valor real no anúncio. Mas deixo logo "
           "visível no início da descrição)"),
    (8000, "Valor real de venda do Carro - 13000€ Aceito troca por Elétrico"),
    (11000, "Valor real: 13.000€"),
    (7000, "Valor oficial: 10mil (OLX não deixa por mais)"),
    (7000, "valor dez mil e quinhentos euros ,valor de sete mil pois não estava conseguindo "
           "publicar o valor real"),
    (5000, "O valor do carro é 8.500€, coloquei esse valor para não pagar o anúncio"),
    (5000, "Preço do Carro: 29.000 € O standvirtual está a apresentar um erro"),
    (6999, "Valor : 29999,00 euros Não faço retomas"),
    (5999, "PREÇO AJUSTADO PARA VENDA RÁPIDA 12.500 !! BMW 116d nacional"),
]

COMPLETE = [
    (17500, "Com retoma acresce 1000 €"),
    (15700, "valor com retomas 17400€ / sem retomas 15700€"),
    (9500, "Valor com retoma: desde 10.000€"),
    (12000, "Aceito retoma de menor valor"),
    (40995, "33.330 € + IVA = 40.995,90 €"),
    (22755, "18.500€ + IVA= 22.755€"),
    (52900, "IVA dedutível (43.008 € + IVA)"),
    (21750, "Ao preço apresentado acresce 250€ de despesas administrativas. IVA Incluído"),
    (76500, "Ao valor anunciado acrescem despesas administrativas de 400€ + IVA"),
    (19900, "o preço é final, não deduz nem acresce IVA"),
    (13000, "Preço sem IVA dedutível, viatura de particular"),
    (18900, "despesas administrativas de 400€, acresce IVA"),
    (18900, "extensão de garantia por 500€ a que acresce IVA"),
    (14900, "garantia de 18 meses por 750€ + IVA"),
    (16900, "Possibilidade de crédito até 120 meses, com ou sem entrada"),
    (13000, "Existe crédito associado que será liquidado no momento da venda"),
    (26900, "Possibilidade de cedência de posição contratual. Ou venda direta"),
    (15500, "Aceito transferência do financiamento ou negociação direta"),
    (15900, "Liquidação total do valor em dívida; ou Cessão de crédito"),
    (7800, "Cedência de Credito: prestação 127,44. Caso prefiram pagar totalidade "
           "o montante em falta é 7870,44"),
    (8099, "todas revisões feitas na marca. Sem dívidas e manutenção em dia"),
    (9900, "Renault Zoe com bateria própria, sem aluguer"),
    (9900, "a bateria é do carro, não há aluguer"),
    (17800, "chave na mão, aviso de cedência de passagem"),
    (23370, "Preço: 23.379 € * Valor sem IVA: 19.000 € * IVA (23%): 4.370 €"),
    (25500, "25.500 € - IVA incluído Preço sem IVA: 20.731,71 € + IVA a 23%: 4.768,29 €"),
    (28600, "Preço com IVA: 28.500 € - Preço sem IVA: 23.170,73 €"),
    (25900, "PREÇO: 25.900€ (IVA incluído) - Valor sem IVA: 21.056,91€"),
    (6500, "Com baterias próprias livre de aluguer"),
    (14000, "bateria incluída na propriedade (não é aluguer/leasing de bateria, ponto "
            "importante neste modelo, onde muitas unidades têm a bateria alugada à parte)"),
    (16800, "crédito associado, com um valor em dívida de aproximadamente 15.000€, que será "
            "liquidado no ato da venda. O valor pedido é de 16.800€. O processo de "
            "amortização/transferência do financiamento será feito de forma transparente"),
    (11999, "Valor de entrada: 1.000 € - Financiamento em aberto: 11.000 €. O comprador deverá "
            "assumir as prestações restantes. Valor global aproximado: 12.000 €"),
    (14100, "POSSIBILIDADE DE REPASSE DO CRÉDITO! Uma excelente alternativa para quem pretende "
            "adquirir o veículo através da transferência do financiamento"),
    (1950, "Localização: Alfena / Valongo Preço: 2.400 € (Negociável)"),
    (19000, "Condições de Venda: Valor: 24.900€ Não tenho interesse em trocas"),
    (34800, "PREÇO: 34.800 € Valor novo: 78 000 euros"),
    (19000, "Preço em novo cerca de 47.000€"),
    (89950, "PVP 137.000€ * Versao M Competition"),
    (55000, "fatura de compra original no valor de 165.243,78 euros"),
    (26500, "seguro contra todos os riscos com valor assegurado de 39.000€"),
    (12400, "Preço fixo 72.710kms 230kms autonomia"),
    (7500, "Preço: 12.000€ Preço final: 7.500€"),
    (17800, "Apenas a preços de revenda, baixos em relação ao valor real! Avaliadas"),
    (7500, "não aceito propostas ridículas, pois sei o valor real do carro"),
]


@pytest.mark.parametrize("price,text", INCOMPLETE)
def test_flags_price_that_is_not_the_full_price(price, text):
    assert incomplete_price_phrase("Carro", text, price)


@pytest.mark.parametrize("price,text", COMPLETE)
def test_keeps_price_that_is_the_full_price(price, text):
    assert incomplete_price_phrase("Carro", text, price) is None


REDUCED_WITH_THE_OLD_TEXT = [
    (30000, 48000, "Primeiro registo em 2016 Preço: 48 000 EUR 5 lugares 5 portas"),
    (11500, 16000, "Consumo médio: 4.7L/100km Preço - 20.500/negociável"),
    (5450, 8000, "Primeiro registo em 2016 Origem nacional Preço: 8.250 EUR"),
    (4600, 6900, "5 lugares • Preço: 6900 EUR Oferecemos uma cadeira de bebé"),
    (1500, 2500, "5 lugares Preço: 2 500 € Sem problemas mecânicos"),
    (1000, 1600, "Portas: 4-5 • Preço: 1 600 € Valor negociável"),
    (950, 1500, "Origem nacional Preço: 1500 EUR Condição: Usado"),
    (300, 800, "Origem nacional Preço: 800 EUR negociáveis"),
]


@pytest.mark.parametrize("price,first_price,text", REDUCED_WITH_THE_OLD_TEXT)
def test_a_reduced_price_with_the_old_text_is_the_full_price(price, first_price, text):
    assert incomplete_price_phrase("Carro", text, price, first_price) is None


@pytest.mark.parametrize("price,first_price,text", [
    (1000, 1000, "Preço 13.750€ Para venda 525D Luxury 2014"),
    (1000, None, "Preço 13.750€ Para venda 525D Luxury 2014"),
    (1000, float("nan"), "Preço 13.750€ Para venda 525D Luxury 2014"),
    (6999, 6999, "Volante desportivo em pele Valor : 29999,00 euros"),
    (5000, 29000, "Preço do Carro: 29.000 € O standvirtual está a apresentar um erro"),
    (37, 39770, "mudança de óleo na caixa preço 37000€"),
    (7000, 8000, "Valor: 13000€ (o olx não deixa colocar o valor real)"),
    (7000, 8000, "Valor real de venda do carro - 13000€"),
])
def test_a_placeholder_price_is_flagged_whatever_the_first_price(price, first_price, text):
    assert incomplete_price_phrase("Carro", text, price, first_price)


@pytest.mark.parametrize("title,description,price", [
    (None, None, 5000),
    (float("nan"), float("nan"), 5000),
    ("Golf", "Valor + IVA", None),
    ("Golf", "Valor + IVA", 0),
])
def test_missing_text_or_price_is_not_flagged(title, description, price):
    assert incomplete_price_phrase(title, description, price) is None


def _golf(olx_id, price, description="", year=2015, mileage=150000, first_price=None):
    return {"olx_id": olx_id, "url": "", "title": "Golf 1.6 TDI", "description": description,
            "brand": "Volkswagen", "model": "Golf", "year": year, "price_eur": price,
            "first_price_eur": first_price or price, "mileage_km": mileage,
            "engine_cc": 1600, "fuel_type": "Diesel", "is_active": True}


def test_incomplete_price_never_reaches_the_deals(
    sample_history_df, generations_data, patched_gb_model,
):
    listings = pd.DataFrame([
        _golf("full-price", 7000, "Bom estado, aceito retoma"),
        _golf("plus-loan", 7000, "7000 euros + crédito associado no valor de 5.890 euros"),
        _golf("listed-low", 7000, "Valor: 13000€ (o olx não deixa colocar o valor real)"),
        _golf("reduced", 7000, "Preço: 11000 EUR 5 lugares", first_price=11000),
        _golf("placeholder", 7000, "Preço: 11000 EUR 5 lugares"),
        _golf("comp-1", 12000, mileage=160000),
        _golf("comp-2", 14000, year=2016, mileage=110000),
        _golf("comp-3", 15000, year=2017, mileage=90000),
        _golf("comp-4", 11000, year=2014, mileage=175000),
        _golf("comp-5", 10000, year=2013, mileage=190000),
    ])
    with patched_gb_model(), patch(
        "src.models.generations.load_generations", return_value=generations_data,
    ):
        signals, *_ = compute_signals(listings, sample_history_df)
    found = set(signals["olx_id"]) if not signals.empty else set()
    assert "full-price" in found
    assert "plus-loan" not in found
    assert "listed-low" not in found
    assert "reduced" in found
    assert "placeholder" not in found
