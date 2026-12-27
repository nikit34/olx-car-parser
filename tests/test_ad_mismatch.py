from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from src.analytics.ad_mismatch import text_mismatch
from src.dashboard.data_loader import compute_signals


def _kind(description, *, title="Audi A3 Sportback", brand="Audi", model="A3 Sportback",
          year=2013, km=36513):
    found = text_mismatch(title, description, brand, model, year, km)
    return found[0] if found else None


@pytest.mark.parametrize("km, text", [
    (36513, "Primeiro registo: Agosto 2013\nPotência: 150 cv\nKilometragem: 365 130 km"),
    (17654, "Lugares: 2 Cor: Vermelho Quilometragem: 176.540 km - Motor"),
    (8370, "em muito bom estado! Com apenas 83,700km! Motivo de venda"),
    (24841, "IPO em dia! Viatura conta com 248mil kms! Apenas 1 proprietário"),
    (5243, "Cor: azul Km- 52.427 Combustível - gasolina"),
    (8600, "Ano: 2013 - Quilometragem: ~ 98 600 km - Ar condicionado"),
    (190000, "Estou a vender o meu A3 de 10/2013 com 290 mil km. É um carro fiável"),
    (30000, "carro muito bom 300mil km Repro Linha"),
    (3000, "do ano 2013 tem 200mil km 1.6 gasolina"),
    (31795, "Vendo Audi A3 de 2013 Com 317 950 mil km Revisao feita"),
    (22000, "importado de 2013, com apenas 33 260km"),
    (270000, "Entre outros… [viatura conta com 457mil kms no quadrante mas levou um motor"),
])
def test_mileage_in_text_is_much_higher(km, text):
    assert _kind(text, km=km) == "mileage"


def test_mileage_in_title_counts_when_the_text_is_missing():
    assert _kind(None, title="Audi A3 300mil km", km=30000) == "mileage"


@pytest.mark.parametrize("km, text", [
    (365130, "Kilometragem: 365 130 km"),
    (150000, "Quilometragem: 160.000 km"),
    (150000, "Tem 150.000 km. Motor trocado, o antigo tinha 280.000 km"),
    (300000, "carro com 30.000 km"),
    (43000, "Garantia da representante (5 anos ou 100.000 KM) Carro impecável"),
    (48500, "Garantia para a bateria até 150.000Kms. Posso mostrar"),
    (45000, "High-voltage battery warranty: 8 years / 160,000 km"),
    (159326, "um motor destes vai para os 350mil kms sem precisar de nada"),
    (170000, "Relatos de veículos com mais de 280.000 km em perfeitas condições"),
    (32344, "pneus a meio uso, embraiagem mudada aos ~250.000 km"),
    (12000, "Próxima revisão daqui a 30.000 km"),
    (15000, "faço 20.000 km por ano"),
    (317000, "janeiro de 2013 Com 317 950 mil km Revisao feita a 5 mil km"),
    (301000, "conhecidos por ultrapassarem facilmente os 500.000 km com manutenções simples"),
    (35000, "Temos 2 unidades iguais a outra tem 135.000km"),
    (155000, "Audi E350 155 mil km ano 2013 motor v6"),
    (3140, "de 2013, com apenas 4200 km"),
    (22000, "de 2013, com apenas 28.500 km, em excelente estado"),
    (15000, "Consumo: 5,1 l/100km, 0-100 km/h em 5.6s"),
    (15000, "Preço 25000 € Km: consulte"),
    (None, "Quilometragem: 365 130 km"),
    (0, "Quilometragem: 365 130 km"),
    (float("nan"), "Quilometragem: 365 130 km"),
])
def test_mileage_that_does_not_contradict(km, text):
    assert _kind(text, km=km) is None


def test_mistyped_mileage_in_a_nearly_new_car_is_ignored():
    text = "viatura nacional 610000kms com iva dedutível"
    assert _kind(text, year=date.today().year - 3, km=61326) is None
    assert _kind(text, year=date.today().year - 20, km=61326) == "mileage"


@pytest.mark.parametrize("brand, model, text", [
    ("Kia", "Stonic", "Volkswagen WV transporter t4 1994\n194k km\nDiesel 2.4l"),
    ("Citroën", "C3", "Peugeot 308-SW – Esta carrinha oferece espaço, conforto"),
    ("Land Rover", "Range Rover Evoque", "Vende-se Peugeot 3008 1.5 BlueHDi importado"),
    ("Audi", "A3", "Vendo VW Golf 1.9 TDI"),
])
def test_text_opens_with_another_brand(brand, model, text):
    assert _kind(text, brand=brand, model=model, title=f"{brand} {model}",
                 year=2019, km=194000) == "car"


@pytest.mark.parametrize("brand, model, text", [
    ("Peugeot", "107", "Motor Toyota 1.0 nacional 4 pneus novos"),
    ("Volkswagen", "Transporter", "VW transporter de 9 lugares"),
    ("Mercedes-Benz", "E 220", "Mercedes E220 nacional"),
    ("Citroën", "C1", "Citroen C1 igual ao Peugeot 107"),
    ("Kia", "Stonic", "Volkswagen aceito como retoma. Kia Stonic impecável"),
    ("Mini", "Cabrio", "BMW fez sempre a revisão deste Mini"),
    ("Volkswagen", "Golf", "troco por carrinha Renault Kangoo"),
    ("Land Rover", "Range Rover Sport", "Jeep esta impecável tudo refeito"),
    ("Kia", "Stonic", ""),
    (None, None, "Volkswagen Golf"),
])
def test_other_brands_that_do_not_mean_another_car(brand, model, text):
    assert _kind(text, brand=brand, model=model, title="Carro", year=2015, km=150000) is None


@pytest.mark.parametrize("year, text", [
    (2023, "Detalhes do veículo:\n• Ano: Dezembro de 2017\n• Quilometragem"),
    (2015, "Vendo Polo a gasolina, ano 2012, económico"),
    (2002, "Primeiro registo:\nMaio 1998\n2 portas"),
    (2016, "Matrícula: 09/2013"),
    (2023, "Carro do ano 2021, mês de março"),
    (2003, "Vendo Audi A3, do ano 2000, com 100.000 km"),
])
def test_text_states_an_older_year(year, text):
    assert _kind(text, year=year, km=100000) == "year"


@pytest.mark.parametrize("year, text", [
    (2013, "Ano: 2013"),
    (2014, "Ano: 2013"),
    (2013, "Ano: 2016"),
    (2021, "Ano: 2018, matrícula: 03/2021"),
    (2020, "Anotações 2010 disponíveis, há 5 anos comigo"),
    (2020, "motor de 2015 cm3"),
    (2001, "melhor chassis dos anos 2000 E carro do ano em 1997"),
    (2019, "Eleito carro do ano 2016"),
    (None, "Ano: 2013"),
])
def test_year_that_does_not_contradict(year, text):
    assert _kind(text, year=year, km=100000) is None


def test_the_quote_keeps_the_seller_spelling():
    found = text_mismatch("Audi A3", "Potência: 150 cv\nQuilómetros:  365.130 km", "Audi", "A3", 2013, 36513)
    assert found == ("mileage", "Quilómetros: 365.130")
    decomposed = "Quilo\u0301metros: 365.130 km"
    assert text_mismatch("Audi A3", decomposed, "Audi", "A3", 2013, 36513) == found


@pytest.mark.parametrize("country, kind", [
    (None, "mileage"), (float("nan"), "mileage"), ("PT", "mileage"), ("DE", None), ("fr", None),
])
def test_only_portuguese_ads_are_read(country, kind):
    found = text_mismatch("Audi A3", "Zahnriemen bei 365.130 km gewechselt", "Audi", "A3",
                          2013, 36513, country)
    assert (found[0] if found else None) == kind


def _golf(olx_id, price, description="", year=2015, mileage=150000):
    return {"olx_id": olx_id, "url": "", "title": "Golf 1.6 TDI", "description": description,
            "brand": "Volkswagen", "model": "Golf", "year": year, "price_eur": price,
            "first_price_eur": price, "mileage_km": mileage, "engine_cc": 1600,
            "fuel_type": "Diesel", "is_active": True}


def test_contradicting_adverts_never_reach_the_deals(
    sample_history_df, generations_data, patched_gb_model,
):
    listings = pd.DataFrame([
        _golf("honest", 7000, "VW Golf de 2015 com 150.000 km"),
        _golf("silent", 7000),
        _golf("lost-digit", 7000, "Quilometragem: 215.000 km", mileage=21500),
        _golf("other-car", 7000, "Peugeot 308 com 150.000 km"),
        _golf("older", 7000, "Ano: 2009"),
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
    assert {"honest", "silent"} <= found
    assert not found & {"lost-digit", "other-car", "older"}
