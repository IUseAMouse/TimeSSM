"""
scripts/collect_grid.py: the parsing of the grid operators' tables, on tiny inputs that carry
the real header lines (no network). What overlaps a test benchmark is shown to be left out:
RTE's load forecasts before 2017, Energinet's prices, AEMO's regions before April 2015.
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_grid as G  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

NAN = float("nan")


def channels(item):
    return {name: (values, unit, role) for name, values, unit, role in item["channels"]}


def read(text: str, **kw):
    return pd.read_csv(io.StringIO(text), **kw)


# ---------------------------------------------------------------- shared tools
def test_rows_land_on_a_regular_axis_and_slow_values_are_held():
    when = np.array([3600, 0, 7200, 5400, 7200, G.NO_STAMP])          # 5400 is off the hourly axis
    start, grid = G.on_axis(when, {"x": [1.0, 0.0, 2.0, 9.0, NAN, 5.0]}, 3600)
    assert start == 0 and grid["x"].tolist() == [0.0, 1.0, 2.0]       # the NaN repeat does not erase
    _, wide = G.on_axis(when, {"x": [1.0, 0.0, 2.0, 9.0, NAN, 5.0]}, 3600, start=-3600, end=10800)
    assert np.isnan(wide["x"][[0, 4]]).all() and wide["x"][1:4].tolist() == [0.0, 1.0, 2.0]
    # A daily value is held over its local day: 2024-03-31 is 23 hours long in Paris.
    days = G.utc_seconds(["2024-03-30", "2024-03-31"])
    start = CC.seconds("2024-03-30 22:00")                            # 23:00 local, still the 30th
    held = G.held_over_days(days, np.array([10.0, 20.0]), start, 26, 3600, "Europe/Paris")
    assert held[0] == 10 and (held[1:24] == 20).all() and np.isnan(held[24:]).all()
    # A value stamped at the end of the three hours it covers is held over them, not beyond.
    stamps = np.array([3 * 3600, 6 * 3600, 12 * 3600])
    spread = G.held_before(stamps, np.array([1.0, 2.0, 4.0]), 0, 24, 1800, 3 * 3600)
    assert (spread[:6] == 1).all() and (spread[6:12] == 2).all() and np.isnan(spread[12:18]).all() and (spread[18:] == 4).all()


def test_scatter_gathers_files_in_any_order_and_items_are_cut_to_their_span():
    grid = G.Scatter(0, 9 * 60, 60)
    grid.add(["b", "a", "b", None], [300, 300, 360, 300], [1.0, 2.0, 3.0, 9.0])
    grid.add(["b", "b", "c"], [120, 90, 6000], [7.0, 8.0, 1.0])       # earlier rows; off the axis; outside it
    assert sorted(grid.rows) == ["a", "b"] and grid.first == {"a": 5, "b": 2}
    first, values = grid.take("b")
    assert first == 2 and values[:5].tolist()[0] == 7 and np.isnan(values[1:3]).all() and values[3:5].tolist() == [1, 3]
    assert "b" not in grid.rows
    item = G.item_of("x", 1000, 60, [("p", 2, values, "u", "target"), ("q", *grid.take("a"), "u", "past"),
                                     ("r", 0, np.full(4, NAN), "", "")])
    assert item["start"] == 1000 + 2 * 60 and [len(c[1]) for c in item["channels"]] == [5, 5, 5]
    got = channels(item)
    assert got["p"][0].tolist()[0] == 7 and got["q"][0].tolist()[3] == 2 and np.isnan(got["r"][0]).all()
    assert G.item_of("empty", 0, 60, [("p", 0, np.full(3, NAN), "", "")]) is None


# ---------------------------------------------------------------- France
# eco2mix-national-cons-def, real fields: perimetre, nature, date, heure, date_heure, consommation,
# prevision_j1, prevision_j, fioul, charbon, gaz, nucleaire, eolien, solaire, hydraulique, pompage,
# bioenergies, ech_physiques, taux_co2, ech_comm_angleterre, ..., ech_comm_allemagne_belgique (text),
# fioul_tac, ..., gaz_cogen (text), ...; two real rows (2017-01-03 00:30 and 00:15, local time):
#   France | Données définitives | 2017-01-02T23:30:00+00:00 | 73263 | 74500 | 73200 | 562 | 2038 | 7826 | ...
#   France | Données définitives | 2017-01-02T23:15:00+00:00 | null  | 75200 | 74100 | null ...
def national(stamps, **columns):
    frame = pd.DataFrame({"perimetre": "France", "nature": "Données définitives",
                          "date_heure": pd.to_datetime(stamps, utc=True).astype("datetime64[ms, UTC]")})
    for name, values in columns.items():
        frame[name] = values
    return frame


def test_french_forecasts_before_2017_are_left_out_and_the_weather_is_the_mainland_mean():
    stamps = ["2016-12-31T22:30:00Z", "2016-12-31T23:00:00Z", "2016-12-31T23:15:00Z", "2016-12-31T23:30:00Z",
              "2017-01-01T00:00:00Z", "2017-01-01T00:15:00Z", "2017-01-01T00:30:00Z", "2017-01-01T01:00:00Z"]
    frame = national(stamps, consommation=[70000, 69000, NAN, 68000, 67000, NAN, 66000, 65000],
                     prevision_j1=[70100, 69100, 68600, 68100, 67100, 66600, 66100, 65100],
                     prevision_j=[70200, 69200, 68700, 68200, 67200, 66700, 66200, 65200],
                     nucleaire=[52000.0] * 4 + [52500.0] * 4, gaz_cogen=["2620", "ND", None, "2614", "2600", None, "ND", "2590"],
                     ech_comm_allemagne_belgique=["2861", "-", None, "2861", "100", None, "200", "300"])
    realtime = national(["2017-01-01T01:00:00Z", "2017-01-01T01:30:00Z"], consommation=[1, 64000],
                        prevision_j1=[2, 64100], prevision_j=[3, 64200], eolien_terrestre=[10, 2900])
    temperature = pd.DataFrame({"date": ["2016-12-31", "2017-01-01"] * 3, "code_insee_region": [11, 11, 93, 93, 94, 94],
                                "tmoy": [2.0, 4.0, 8.0, 10.0, 50.0, 50.0], "tmin": 0.0, "tmax": [5.0, 6.0, 7.0, 8.0, 9.0, 9.5]})
    radiation = pd.DataFrame({"date": pd.to_datetime(["2017-01-01T00:00:00Z"] * 3, utc=True),
                              "code_insee_region": ["11", "93", "94"], "uv100": [4.0, 6.0, 99.0], "ssrd03h": [0.0, 1.0, 99.0]})
    (item,) = G.national_items(pd.concat([frame, realtime], ignore_index=True), temperature, radiation)
    got = channels(item)
    assert item["id"] == "FR" and item["start"] == CC.seconds("2016-12-31 22:30")
    assert got["load"][0].tolist() == [70000, 69000, 68000, 67000, 66000, 65000, 64000]     # half hours; the consolidated row wins
    assert got["load"][2] == "target" and got["nuclear"][2] == "past" and got["exchange_programme_de_be"][2] == ""
    for name in ("load_forecast_day_ahead", "load_forecast_same_day"):
        values, _, role = got[name]
        assert role == "known" and np.isnan(values[:3]).all()         # 22:30, 23:00, 23:30 UTC on the eve: 2016
    assert got["load_forecast_day_ahead"][0][3:].tolist() == [67100, 66100, 65100, 64100]
    assert np.isnan(got["gas_cogeneration"][0][[1, 4]]).all() and got["gas_cogeneration"][0][0] == 2620
    assert np.isnan(got["wind_onshore"][0][:6]).all() and got["wind_onshore"][0][6] == 2900
    # Corsica (94) is not in the mean; the day is the local one (22:30 UTC is already January 1st in Paris... at 23:30).
    assert got["temperature_mean"][0].tolist() == [5.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]
    assert got["temperature_mean"][2] == "known" and got["wind_speed_100m"][2] == "known"
    assert got["wind_speed_100m"][0][:3].tolist() == [5.0, 5.0, 5.0] and np.isnan(got["wind_speed_100m"][0][3:]).all()


def test_a_region_and_a_metropolitan_area_get_their_own_weather():
    # eco2mix-regional-cons-def: code_insee_region, libelle_region, nature, date, heure, date_heure, consommation,
    # thermique, nucleaire, eolien (text), solaire, hydraulique, pompage, bioenergies, ech_physiques, ..., column_30
    #   28 | Normandie | Données définitives | 2024-04-01 | 01:30 | 2024-03-31T23:30:00+00:00 | 2964 | 258 | 7724 | 248 | 0 | 14 ...
    stamps = pd.to_datetime(["2024-03-31T23:00:00Z", "2024-03-31T23:30:00Z", "2024-03-31T23:45:00Z"] * 2, utc=True)
    regional = pd.DataFrame({"code_insee_region": ["28"] * 3 + ["27"] * 3, "date_heure": stamps,
                             "consommation": [2964, 2900, 1, 1893, 1850, 1], "eolien": ["248", "-", "1", "135", "130", "1"],
                             "column_30": None})
    temperature = pd.DataFrame({"date": ["2024-04-01"] * 2, "code_insee_region": [28, 27], "tmoy": [9.0, 7.0], "tmin": 1.0, "tmax": 12.0})
    items = list(G.regional_items(regional, temperature, None))
    assert [it["id"] for it in items] == ["FR-27", "FR-28"]
    got = channels(items[1])
    assert got["load"][0].tolist() == [2964, 2900] and np.isnan(got["wind"][0][1]) and got["temperature_mean"][0].tolist() == [9.0, 9.0]
    # eco2mix-metropoles-tr: code_insee_epci, libelle_metropole, nature, date, heures, date_heure, consommation,
    # production (text), echanges_physiques (text)
    #   246300701 | Clermont Auvergne Métropole | Données temps réel | 2024-03-30 | 01:00 | 2024-03-30T00:00:00+00:00 | 134 | ND | 119
    quarter = pd.to_datetime(["2024-03-30T00:00:00Z", "2024-03-30T00:15:00Z"] * 2, utc=True)
    areas = pd.DataFrame({"code_insee_epci": ["246300701"] * 2 + ["999999999"] * 2, "date_heure": quarter,
                          "consommation": [134, 131, 50, 51], "production": ["ND"] * 4, "echanges_physiques": ["119", "117", "ND", "ND"]})
    by_department = pd.DataFrame({"date_obs": ["2024-03-30"] * 2, "code_insee_departement": ["63", "06"], "departement": ["Puy-de-Dôme", "x"],
                                  "tmin": 1.0, "tmax": 9.0, "tmoy": [5.5, 12.0]})
    radiation = pd.DataFrame({"date": pd.to_datetime(["2024-03-30T03:00:00Z"] * 2, utc=True), "code_insee_region": ["84", "93"],
                              "uv100": [7.5, 1.0], "ssrd03h": [0.0, 3.0]})
    known, unknown = list(G.metropole_items(areas, by_department, radiation))
    got = channels(known)
    assert known["id"] == "FR-EPCI-246300701" and got["load"][0].tolist() == [134, 131]
    assert got["temperature_mean"][0].tolist() == [5.5, 5.5] and got["wind_speed_100m"][0].tolist() == [7.5, 7.5]
    assert np.isnan(got["production"][0]).all() and got["physical_exchanges"][2] == "past"
    assert [c[0] for c in unknown["channels"]] == ["load", "production", "physical_exchanges"]       # no weather guessed


def test_a_gas_day_runs_from_six_to_six_and_operators_add_up():
    # courbe-de-charge-eldgrd-regional-grtgaz-terega, real hourly field names (not all written alike):
    hours = ["00_00_00", "01_00", "02_00", "03_00", "04_00", "05_00_00", "06_00_00", "07_00", "08_00", "09_00", "10_00",
             "11_00_00", "12_00_00", "13_00", "14_00", "15_00", "16_00", "17_00", "18_00", "19_00_00", "20_00", "21_00",
             "22_00", "23_00"]
    row = lambda date, operator, base: {"date": date, "operateur": operator, "secteur_d_activite": "GRD/ELD", "region": "Grand Est",
                                        **{h: base + int(h[:2]) for h in hours}, "statut": "Définitif", "code_region": 44}
    table = pd.DataFrame([row("2024-01-10", "NaTran", 100.0), row("2024-01-10", "Teréga", 1000.0)])
    long = G.gas_day_rows(table).sort_values("when")
    assert len(long) == 24 and long["code_region"].unique().tolist() == ["44"]
    assert long["when"].iloc[0] == CC.seconds("2024-01-10 05:00")      # 06:00 in Paris, winter
    assert long["value"].iloc[0] == 1100 + 2 * 6 and long["value"].iloc[17] == 1100 + 2 * 23
    assert long["when"].iloc[18] == CC.seconds("2024-01-10 23:00") and long["value"].iloc[18] == 1100      # 00:00 of the 11th
    with pytest.raises(ValueError, match="24 expected"):
        G.gas_day_rows(table.drop(columns=["23_00"]))
    # consommation-quotidienne-brute-regionale: date_heure, date, heure, code_insee_region, region,
    # consommation_brute_gaz_grtgaz, statut_grtgaz, ..., consommation_brute_gaz_totale, consommation_brute_electricite_rte, ...
    #   2024-03-30T00:00:00+00:00 | 2024-03-30 | 01:00 | 24 | Centre-Val de Loire | 1242.0 | Définitif | NaN | None | 1242.0 | 2158 ...
    gross = pd.DataFrame({"date_heure": pd.to_datetime(["2024-01-10T05:00:00Z", "2024-01-10T05:30:00Z", "2024-01-10T06:00:00Z"], utc=True),
                          "code_insee_region": "44", "consommation_brute_gaz_totale": [4830.0, NAN, 4900.0]})
    temperature = pd.DataFrame({"date": ["2024-01-10"], "code_insee_region": [44], "tmoy": [-1.0], "tmin": [-4.0], "tmax": [2.0]})
    regional, france = list(G.gas_items(gross, gross.assign(code_insee_region=None), table, None, temperature))
    got = channels(regional)
    assert regional["id"] == "FR-44" and regional["start"] == CC.seconds("2024-01-10 05:00") and len(got["gas"][0]) == 24
    assert got["gas"][0][:2].tolist() == [4830, 4900] and got["gas"][2] == "target"
    assert got["gas_distribution"][0][:2].tolist() == [1112, 1114] and got["gas_distribution"][2] == "past"
    assert got["temperature_min"][0][0] == -4 and france["id"] == "FR" and [c[0] for c in france["channels"]][0] == "gas"


# ---------------------------------------------------------------- Great Britain
DEMAND_2009 = """SETTLEMENT_DATE,SETTLEMENT_PERIOD,ND,TSD,ENGLAND_WALES_DEMAND,EMBEDDED_WIND_GENERATION,EMBEDDED_WIND_CAPACITY,EMBEDDED_SOLAR_GENERATION,EMBEDDED_SOLAR_CAPACITY,NON_BM_STOR,PUMP_STORAGE_PUMPING,IFA_FLOW,IFA2_FLOW,BRITNED_FLOW,MOYLE_FLOW,EAST_WEST_FLOW,NEMO_FLOW
01-JAN-2009,1,37910,38704,33939,54,1403,0,0,0,33,2002,0,0,-161,0,0
01-JAN-2009,2,38047,38964,34072,53,1403,0,0,0,157,2002,0,0,-160,0,0
"""
DEMAND_2026 = """SETTLEMENT_DATE,SETTLEMENT_PERIOD,ND,FORECAST_ACTUAL_INDICATOR,TSD,ENGLAND_WALES_DEMAND,EMBEDDED_WIND_GENERATION,EMBEDDED_WIND_CAPACITY,EMBEDDED_SOLAR_GENERATION,EMBEDDED_SOLAR_CAPACITY,NON_BM_STOR,PUMP_STORAGE_PUMPING,SCOTTISH_TRANSFER,IFA_FLOW,IFA2_FLOW,BRITNED_FLOW,MOYLE_FLOW,EAST_WEST_FLOW,NEMO_FLOW,NSL_FLOW,ELECLINK_FLOW,VIKING_FLOW,GREENLINK_FLOW
2026-03-29,1,25107,A,29668,23625,4146,6417,0,22357,0,455,2945,-1143,-610,989,-361,-527,209,677,-352,1021,-513
2026-03-29,2,25881,A,30361,24341,4188,6417,0,22357,0,455,2909,-1132,-606,1005,-361,-453,243,648,-359,994,-514
2026-03-29,46,24762,A,30225,23226,4092,6417,7,22357,0,629,2980,-1469,0,837,-361,-531,346,650,-770,990,-514
2026-03-30,1,24111,A,29092,22653,4044,6417,0,22357,0,834,3089,-1236,-431,949,-361,-531,146,413,-475,990,-513
2026-03-30,2,24000,F,29000,22000,4000,6417,0,22357,0,834,3089,-1236,-431,949,-361,-531,146,413,-475,990,-513
"""


def test_settlement_dates_are_read_the_four_ways_they_are_written():
    dates = G.settlement_dates(["2001-01-01", "01-JAN-2009", "01-Jan-23", "27/06/2024", "2026-01-01T00:00:00Z"])
    assert dates.dt.strftime("%Y-%m-%d").tolist() == ["2001-01-01", "2009-01-01", "2023-01-01", "2024-06-27", "2026-01-01"]
    with pytest.raises(ValueError, match="unknown way"):
        G.settlement_dates(["2001-01-01", "January 1st"])
    # Period 1 starts at local midnight; a spring day has 46 periods and the next day follows on.
    when = G.local_period_seconds(["2026-03-29", "2026-03-29", "2026-03-30"], [1, 46, 1], "Europe/London")
    assert when[0] == CC.seconds("2026-03-29 00:00") and when[2] - when[1] == 1800 and when[2] == CC.seconds("2026-03-29 23:00")


def test_britain_is_one_item_with_its_forecasts_its_calendar_and_what_is_measured_alongside():
    demand = read(DEMAND_2026)
    # Day Ahead Half Hourly Demand Forecast Performance: its Datetime is the local end of the period, not used.
    forecast = read("""Month,Date,Datetime,Settlement_Period,Demand_Forecast,Demand_Outturn,TRIAD_Avoidance_Estimate,TRIAD_Avoidance_Corrected_Demand_Outturn,APE,Absolute_Error,Publish_Datetime
Mar,2026-03-29,2026-03-29T00:30:00Z,1,21570,19970,0,19970,8.00000000000,1600,2026-03-28T09:45:00Z
Mar,2026-03-30,2026-03-30T00:30:00Z,1,21130,20030,0,20030,5.50000000000,1100,2026-03-29T09:45:00Z
""")
    wind = read("""Datetime_GMT,Date,Settlement_period,Capacity,Incentive_forecast,Forecast_Timestamp
2026-03-29T00:30:00,2026-03-29,2,11173,7600,2026-03-27T08:05:35
2026-03-29T00:30:00,2026-03-29,2,11173,7656,2026-03-28T08:05:35
2026-03-29T00:30:00,2026-03-29,2,11173,9999,2026-03-31T08:05:35
2026-03-29T01:00:00,2026-03-29,3,11173,8888,2026-04-02T08:05:35
""")
    holidays = read("""Local_Authority,Multiplier,Date,School_Holiday
Aberdeen,0.25,29/03/2026,1
Kent,0.75,29/03/2026,0
Total,1.0,29/03/2026,0.25
Aberdeen,0.25,30/03/2026,1
Kent,0.75,30/03/2026,1
""")
    mix = read("""DATETIME,GAS,COAL,NUCLEAR,WIND,WIND_EMB,HYDRO,IMPORTS,BIOMASS,OTHER,SOLAR,STORAGE,GENERATION,CARBON_INTENSITY,LOW_CARBON,ZERO_CARBON,RENEWABLE,FOSSIL,GAS_perc
2026-03-29T00:00:00,8367.0,15037.0,7099.0,248.0,62.0,246,2518.0,0.0,0.0,0.0,0,33577.0,524.0,7655.0,7593.0,556.0,23404.0,24.9
2026-03-29T00:30:00,8495.0,15095.0,7088.0,229.0,57.0,245,2495.0,0.0,0.0,0.0,0,33704.0,526.0,7618.0,7561.0,531.0,23590.0,25.2
""")
    embedded = pd.DataFrame({"day": pd.to_datetime(["2026-03-29"]), "period": [2], "issued": [0], "wind": [2905.0], "solar": [0.0]})
    (item,) = G.neso_items(demand, mix, forecast, wind, embedded, holidays)
    got = channels(item)
    assert item["id"] == "GB" and item["start"] == CC.seconds("2026-03-29 00:00") and len(got["load"][0]) == 47
    assert got["load"][0][[0, 1, 45, 46]].tolist() == [25107, 25881, 24762, 24111] and got["load"][2] == "target"   # the 'F' row is not an outturn
    assert got["load_forecast_day_ahead"][0][[0, 46]].tolist() == [21570, 21130] and got["load_forecast_day_ahead"][2] == "known"
    assert got["wind_forecast_day_ahead"][0][1] == 7656 and got["embedded_wind_forecast_day_ahead"][0][1] == 2905
    assert np.isnan(got["wind_forecast_day_ahead"][0][2])               # stamped after its half hour: not a forecast one had
    assert got["school_holiday_share"][0][[0, 45, 46]].tolist() == [0.25, 0.25, 1.0] and got["school_holiday_share"][2] == "known"
    assert np.isnan(got["embedded_solar"][0][:45]).all() and got["embedded_solar"][0][45] == 7       # not installed yet, then measured
    assert got["flow_ifa2"][0][45] == 0 and got["flow_ifa2"][2] == "past"                               # a zero after the link exists
    assert got["gas"][0][:2].tolist() == [8367, 8495] and got["co2_intensity"][0][1] == 526
    assert not {"wind_emb", "solar", "generation"} & set(got)
    assert G.neso_items(read(DEMAND_2009)).__next__()["start"] == CC.seconds("2009-01-01")


def test_the_day_ahead_embedded_forecast_is_the_last_issue_before_ten_on_the_eve():
    # Embedded Solar and Wind Forecast Archive, real header and a real first row:
    archive = read("""DATE_GMT,TIME_GMT,SETTLEMENT_DATE,SETTLEMENT_PERIOD,EMBEDDED_WIND_FORECAST,EMBEDDED_WIND_CAPACITY,EMBEDDED_SOLAR_FORECAST,EMBEDDED_SOLAR_CAPACITY,Forecast_Datetime
2024-01-01T00:00:00Z,00:30:00,2024-01-02T00:00:00Z,1,2880,6488,0,15907,2024-01-01T00:12:00Z
2024-01-01T00:00:00Z,00:30:00,2024-01-02T00:00:00Z,1,2905,6488,1,15907,2024-01-01T09:12:00Z
2024-01-01T00:00:00Z,00:30:00,2024-01-02T00:00:00Z,1,2944,6488,2,15907,2024-01-01T10:12:00Z
2024-01-01T00:00:00Z,00:30:00,2024-01-02T00:00:00Z,1,3000,6488,3,15907,2023-12-31T09:12:00Z
2024-01-01T00:00:00Z,01:00:00,2024-01-02T00:00:00Z,2,1111,6488,4,15907,2024-01-02T00:12:00Z
""")
    rows = G.day_ahead_embedded([archive.iloc[:2], archive.iloc[2:]])
    assert len(rows) == 1 and rows["wind"].tolist() == [2905] and rows["solar"].tolist() == [1] and rows["period"].tolist() == [1]


def test_grid_frequency_is_read_under_its_three_clocks_and_averaged_over_ten_seconds():
    # system-frequency-data, real first lines of f-2014-10.csv, f-2019-10.zip and fnew-2026-9.csv:
    #   dtm,f / 01/10/2014 01:00:00,50.008        dtm,f / 2019-10-01 01:00:00 +0100,49.996        dtm,f / 2026-09-01,50.086
    local = G.frequency_seconds(["01/10/2014 01:00:00", "26/10/2014 01:59:59", "26/10/2014 01:00:00", "26/10/2014 02:00:00", "30/03/2014 01:30:00"])
    assert local[0] == CC.seconds("2014-10-01 00:00:00")                 # summer: one hour ahead of UTC
    assert local[2] - local[1] == 1 and local[3] == CC.seconds("2014-10-26 02:00:00")      # the hour said twice, told apart by order
    assert local[4] == G.NO_STAMP                                        # an hour the clock skipped
    offset = G.frequency_seconds(["2019-10-01 01:00:00 +0100", "2019-10-27 01:30:00 +0000", "2019-10-27 01:30:00", "x"])
    assert offset[:2].tolist() == [CC.seconds("2019-10-01 00:00:00"), CC.seconds("2019-10-27 01:30:00")] and (offset[2:] == G.NO_STAMP).all()
    utc = G.frequency_seconds(["2026-09-01", "2026-09-01 00:00:01", "2026-03-29 01:30:00"])
    assert utc.tolist() == [CC.seconds("2026-09-01"), CC.seconds("2026-09-01") + 1, CC.seconds("2026-03-29 01:30:00")]
    month = read("dtm,f\n2026-09-01,50.086\n2026-09-01 00:00:01,50.078\n2026-09-01 00:00:09,50.07\n2026-09-01 00:00:10,50\n2026-09-01 00:00:35,x\n2026-09-01 00:00:41,49.9\n", dtype=str)
    when, mean = G.ten_second_means(month)
    assert (when - CC.seconds("2026-09-01")).tolist() == [0, 10, 40] and mean.tolist() == pytest.approx([50.078, 50.0, 49.9])


def test_a_generating_unit_comes_with_the_output_it_notified():
    # Elexon B1610 and PN streams, real records:
    metered = [{"dataset": "B1610", "psrType": "Generation", "bmUnit": "T_DRAXX-1", "nationalGridBmUnitId": "DRAXX-1",
                "settlementDate": "2024-06-01", "settlementPeriod": 3, "halfHourEndTime": "2024-06-01T00:30:00",
                "settlementRunType": "DF", "publishTime": None, "quantity": 12.5},
               {"dataset": "B1610", "psrType": "Generation", "bmUnit": "T_DRAXX-1", "nationalGridBmUnitId": "DRAXX-1",
                "settlementDate": "2024-06-01", "settlementPeriod": 5, "halfHourEndTime": "2024-06-01T01:30:00",
                "settlementRunType": "DF", "publishTime": None, "quantity": 0.0}]
    notified = [{"dataset": "PN", "settlementDate": "2024-06-01", "settlementPeriod": 3, "timeFrom": "2024-06-01T00:00:00Z",
                 "timeTo": "2024-06-01T00:10:00Z", "levelFrom": 0, "levelTo": 30, "nationalGridBmUnit": "DRAXX-1", "bmUnit": "T_DRAXX-1"},
                {"dataset": "PN", "settlementDate": "2024-06-01", "settlementPeriod": 3, "timeFrom": "2024-06-01T00:10:00Z",
                 "timeTo": "2024-06-01T00:30:00Z", "levelFrom": 30, "levelTo": 30, "nationalGridBmUnit": "DRAXX-1", "bmUnit": "T_DRAXX-1"},
                {"dataset": "PN", "settlementDate": "2024-06-01", "settlementPeriod": 9, "timeFrom": "2024-06-01T03:00:00Z",
                 "timeTo": "2024-06-01T03:30:00Z", "levelFrom": 99, "levelTo": 99, "nationalGridBmUnit": "DRAXX-1", "bmUnit": "T_DRAXX-1"}]
    item = G.unit_item("T_DRAXX-1", "BIOMASS", G.metered_output(metered), G.notified_output(notified))
    got = channels(item)
    assert item["id"] == "T_DRAXX-1_BIOMASS" and item["start"] == CC.seconds("2024-06-01 00:00")
    assert got["generation"][0][[0, 2]].tolist() == [12.5, 0.0] and np.isnan(got["generation"][0][1]) and got["generation"][2] == "target"
    assert got["notified_output"][0][0] == pytest.approx((15 * 10 + 30 * 20) / 30) and got["notified_output"][2] == "known"
    assert len(got["notified_output"][0]) == 3                          # the notification of 03:00 lies past the metered span
    assert G.unit_item("T_NONE", "WIND", G.metered_output([]), G.notified_output(notified)) is None
    # The sample is drawn among units that carry a generation fuel, and is the same on every run.
    units = [{"elexonBmUnit": f"T_U{i:03d}", "fuelType": "WIND" if i % 2 else None} for i in range(400)]
    units += [{"elexonBmUnit": None, "fuelType": "CCGT"}, {"elexonBmUnit": "I_IFA", "fuelType": "INTFR"}]
    first, again = G.elexon_sample(units, 50), G.elexon_sample(units[::-1], 50)
    assert first == again and len(first) == 50 and all(fuel == "WIND" for _, fuel in first) and first == sorted(first)


# ---------------------------------------------------------------- Denmark
SETTLEMENT = """﻿HourUTC;HourDK;PriceArea;CentralPowerMWh;LocalPowerMWh;CommercialPowerMWh;LocalPowerSelfConMWh;OffshoreWindLt100MW_MWh;OffshoreWindGe100MW_MWh;OnshoreWindLt50kW_MWh;OnshoreWindGe50kW_MWh;HydroPowerMWh;SolarPowerLt10kW_MWh;SolarPowerGe10Lt40kW_MWh;SolarPowerGe40kW_MWh;SolarPowerSelfConMWh;UnknownProdMWh;ExchangeNO_MWh;ExchangeSE_MWh;ExchangeGE_MWh;ExchangeNL_MWh;ExchangeGB_MWh;ExchangeGreatBelt_MWh;GrossConsumptionMWh;GridLossTransmissionMWh;GridLossInterconnectorsMWh;GridLossDistributionMWh;PowerToHeatMWh
2024-03-31 21:00:00;2024-03-31 23:00:00;DK1;409,294037;187,528425;55,625095;27,776666;5,541063;105,224193;0,176595;131,299306;2,743666;0,131895;0,024165;0,014746;0,000000;0,200312;934,988900;144,277000;856,490000;-485,292000;-239,492419;6,900000;2143,451645;41,976462;13,349700;79,547290;198,564816
2024-03-31 21:00:00;2024-03-31 23:00:00;DK2;192,045134;49,614745;211,395452;5,724612;0,206000;98,609300;0,004572;3,104702;0,000000;0,090204;0,009093;0,029221;0,000000;1,447050;;975,866992;-172,884000;;;-10,900000;1354,363077;25,904177;3,053000;62,288915;13,880627
2024-03-31 20:00:00;2024-03-31 22:00:00;DK1;400,5;180,5;50,5;27,7;5,5;100,2;0,1;130,2;2,7;0,1;0,0;0,0;0,0;0,2;900,9;140,2;850,4;-480,2;-230,4;6,9;2200,25;41,9;13,3;79,5;198,5
"""
FORECASTS = """﻿HourUTC;HourDK;PriceArea;ForecastType;ForecastDayAhead;ForecastIntraday;Forecast5Hour;Forecast1Hour;ForecastCurrent;TimestampUTC;TimestampDK
2024-03-31 21:00:00;2024-03-31 23:00:00;DK1;Offshore Wind;268,833344;370,583344;270,791656;185,125000;97,208336;2024-03-31 21:00:51;2024-03-31 23:00:51
2024-03-31 21:00:00;2024-03-31 23:00:00;DK1;Onshore Wind;198,125000;238,666672;97,958336;114,333336;122,041664;2024-03-31 20:57:45;2024-03-31 22:57:45
2024-03-31 22:00:00;2024-04-01 00:00:00;DK1;Solar;0,500000;0,000000;;;0,000000;2024-03-31 20:57:45;2024-03-31 22:57:45
"""


def test_a_danish_area_has_its_wind_and_solar_forecasts_and_no_price(tmp_path):
    (tmp_path / "s.csv").write_text(SETTLEMENT, encoding="utf-8")
    (tmp_path / "f.csv").write_text(FORECASTS, encoding="utf-8")
    settlement = G.danish_csv(tmp_path / "s.csv").assign(SpotPriceDKK=[310.5, 290.0, 300.0], DayAheadPriceEUR=41.0)
    west, east = list(G.area_items(settlement, G.danish_csv(tmp_path / "f.csv")))
    got = channels(west)
    assert (west["id"], east["id"]) == ("DK1", "DK2") and west["start"] == CC.seconds("2024-03-31 20:00")
    assert got["load"][0].tolist() == pytest.approx([2200.25, 2143.451645, NAN], nan_ok=True) and got["load"][2] == "target"
    assert got["offshore_wind_forecast_day_ahead"][0][1] == pytest.approx(268.833344) and got["offshore_wind_forecast_day_ahead"][2] == "known"
    assert got["solar_forecast_day_ahead"][0][2] == 0.5 and got["exchange_germany"][0][1] == pytest.approx(856.49)
    assert got["onshore_wind_large"][2] == "past"
    # The prices of the two areas follow two test benchmarks: no price column is ever a channel,
    # and the collector asks for no price dataset.
    for item in (west, east):
        assert not any("price" in name.lower() for name in channels(item))
    import inspect
    asked = set(re.findall(r'eds_csv\("(\w+)"', inspect.getsource(G.energinet) + inspect.getsource(G.energinet_municipalities)))
    assert asked == {"ProductionConsumptionSettlement", "Forecasts_Hour", "ConsumptionDK3619IndustryHour",
                     "ConsumptionGridAreaHour", "PrivateConsumptionHeatingHour"}
    assert np.isnan(channels(east)["exchange_norway"][0]).all() and len(channels(east)["load"][0]) == 1


def test_danish_consumption_by_industry_grid_area_and_municipality():
    industry = read("""TimeUTC;TimeDK;DK36Code;DK36Title;DK19Code;DK19Title;Consumption_MWh
2024-03-31 21:00:00;2024-03-31 23:00:00;A;Landbrug, skovbrug og fiskeri;A;Landbrug, skovbrug og fiskeri;151,224027
2024-03-31 21:00:00;2024-03-31 23:00:00;B_E;Råstofindvinding & Vandforsyning og renovation;B_E;Råstofindvinding & Vandforsyning og renovation;77,005681
2024-03-31 20:00:00;2024-03-31 22:00:00;A;Landbrug, skovbrug og fiskeri;A;Landbrug, skovbrug og fiskeri;150,5
""", sep=";", decimal=",")
    items = list(G.consumption_items(industry, "DK36Code", "Consumption_MWh", "MWh", "DK36-"))
    assert [it["id"] for it in items] == ["DK36-A", "DK36-B_E"] and items[0]["start"] == CC.seconds("2024-03-31 20:00")
    assert items[0]["channels"][0][1].tolist() == pytest.approx([150.5, 151.224027]) and items[0]["channels"][0][3] == "target"
    areas = read("""Date;HourBlock6;TimeUTC;TimeDK;PriceArea;GridArea;GridCompanyName;ConsumptionkWh
2025-03-30 00:00:00;2025.03.30 00-05;2025-03-30 03:00:00;2025-03-30 05:00:00;DK1;016;El-net Kongerslev A/S;389,480000
2024-08-26 00:00:00;2024.08.26 00-05;;;DK1;016;El-net Kongerslev A/S;11261,75
""", sep=";", decimal=",", dtype={"GridArea": str})
    (area,) = G.consumption_items(areas, "GridArea", "ConsumptionkWh", "kWh", "gridarea-")
    assert area["id"] == "gridarea-016" and area["channels"][0][1].tolist() == pytest.approx([389.48])    # the row without an hour is left
    homes = read("""TimeUTC;TimeDK;MunicipalityCode;Municipality;RegionName;HousingCategory;HeatingCategory;ConsumptionkWh
2024-03-31 21:00:00;2024-03-31 23:00:00;101;København;Region Hovedstaden;Andet;Andet;1961,493000
2024-03-31 21:00:00;2024-03-31 23:00:00;101;København;Region Hovedstaden;Parcel- og rækkehuse;Elvarme eller varmepumpe;28,000000
2024-03-31 22:00:00;2024-04-01 00:00:00;860;Hjørring;Region Nordjylland;Andet;Andet;5,5
""", sep=";", decimal=",")
    grid = G.Scatter(CC.seconds("2024-03-31 00:00"), CC.seconds("2024-04-02 00:00"), 3600)
    grid.add(*G.municipal_rows(homes))
    towns = list(G.municipal_items(grid))
    assert [t["id"] for t in towns] == ["municipality-101", "municipality-860"] and towns[0]["start"] == CC.seconds("2024-03-31 21:00")
    assert [c[0] for c in towns[0]["channels"]] == ["load_andet_andet", "load_parcel_og_raekkehuse_elvarme_eller_varmepumpe"]
    assert towns[0]["channels"][1][1].tolist() == [28.0] and towns[1]["start"] == CC.seconds("2024-03-31 22:00")


# ---------------------------------------------------------------- Brazil
def test_brazilian_clock_and_subsystems():
    # 2000-10-08 00:00 does not exist in Brasília (summer time starts); 2000-02-26 23:00 comes twice.
    when, ok = G.brazil_seconds(pd.to_datetime(["2000-10-07 23:00", "2000-10-08 01:00", "2000-02-26 23:00", "2024-01-01 00:00"]))
    assert ok.tolist() == [True, True, False, True] and when[1] - when[0] == 3600 and when[3] == CC.seconds("2024-01-01 03:00")
    # BALANCO_ENERGIA_SUBSISTEMA: id_subsistema, nom_subsistema, din_instante, val_gerhidraulica, val_gertermica,
    # val_gereolica, val_gersolar, val_carga, val_intercambio
    #   NE | NORDESTE | 2024-01-01 | 3503.617920 | 486.473999 | 2491.562988 | 1.550 | 11976.884 | -5493.679
    balance = pd.DataFrame({"id_subsistema": ["NE", "N", "NE"], "nom_subsistema": ["NORDESTE", "NORTE", "NORDESTE"],
                            "din_instante": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 02:00"]),
                            "val_gerhidraulica": ["3503.617920", "3006.385010", "3400.0"], "val_gereolica": [2491.56, 2.19, 2400.0],
                            "val_carga": [11976.884, 6539.56, 11500.0], "val_intercambio": [-5493.679, -1061.298, -5000.0]})
    north, north_east = list(G.subsystem_items(balance))
    got = channels(north_east)
    assert (north["id"], north_east["id"]) == ("BR-N", "BR-NE") and north_east["start"] == CC.seconds("2024-01-01 03:00")
    assert got["load"][0].tolist() == pytest.approx([11976.884, NAN, 11500.0], nan_ok=True) and got["load"][2] == "target"
    assert got["hydro"][0][0] == pytest.approx(3503.61792) and got["wind"][2] == "past"
    daily = lambda col, values, date="din_instante": pd.DataFrame({"id_subsistema": ["S", "S"], date: ["2024-01-01", "2024-01-02"], col: values})
    (south,) = G.subsystem_daily_items(daily("val_cargaenergiamwmed", [10472.4, 10500.0]),
                                       daily("ena_bruta_regiao_mwmed", [6210.639, 6300.0], "ena_data").assign(ena_armazenavel_regiao_mwmed=[5954.662, 6000.0]),
                                       daily("ear_verif_subsistema_mwmes", [18542.4, 18600.0], "ear_data"))
    assert [(c[0], c[3]) for c in south["channels"]] == [("load", "target"), ("inflow_energy", "past"),
                                                         ("storable_inflow_energy", "past"), ("stored_energy", "past")]


def test_a_brazilian_plant_meets_its_day_ahead_programme():
    # GERACAO_USINA-2: din_instante, id_subsistema, nom_subsistema, id_estado, nom_estado, cod_modalidadeoperacao,
    # nom_tipousina, nom_tipocombustivel, nom_usina, id_ons, ceg, val_geracao (text in the older files)
    #   2000-01-01 | N | NORTE | PA | PARA | TIPO I | HIDROELÉTRICA | Hidráulica | Tucuruí | PATU | UHE.PH.PA.002889-4.01 | 2422.50000000
    generation = pd.DataFrame({"din_instante": pd.to_datetime(["2026-11-27 00:00", "2026-11-27 01:00", "2026-11-27 00:00", "2026-11-27 00:00"]),
                               "id_ons": ["CEUCZ", "CEUCZ", None, "AMBA"], "nom_usina": ["EOL ICARAIZINHO", "EOL ICARAIZINHO", "Pqu mmam MMGD", "BALBINA"],
                               "val_geracao": ["39.53850000", "40.1705", "0.5", None]})
    # PROGRAMACAO_DIARIA: din_programacaodia, num_patamar, cod_exibicaousina, nom_usina, tip_geracao, ..., val_geracaoprogramada (text)
    #   2026-11-27 | 1 | CEUCZ | EOL ICARAIZINHO | EÓLICA | TIPO I | NE | ... | 32.00
    programme = pd.DataFrame({"din_programacaodia": pd.to_datetime(["2026-11-27"] * 4), "num_patamar": pd.array([1, 2, 3, 1], dtype="Int32"),
                              "cod_exibicaousina": ["CEUCZ  ", "CEUCZ  ", "CEUCZ  ", "ZZZZ"], "val_geracaoprogramada": ["32.00", "31.00", "30.00", "1.00"]})
    start, end = CC.seconds("2026-11-01"), CC.seconds("2026-12-01")
    made, planned = G.Scatter(start, end, 3600), G.Scatter(start, end, 3600)
    made.add(*G.plant_rows(generation))
    planned.add(*G.programme_rows(programme))
    assert sorted(made.rows) == ["CEUCZ", "PQU:PQU MMAM MMGD"]             # a plant without a reading is not listed
    items = {it["id"]: it for it in G.plant_items(made, planned)}
    got = channels(items["CEUCZ"])
    assert items["CEUCZ"]["start"] == CC.seconds("2026-11-27 03:00") and got["generation"][0].tolist() == pytest.approx([39.5385, 40.1705])
    assert got["programmed_generation"][0].tolist() == [31.5, 30.0] and got["programmed_generation"][2] == "known"
    assert [c[0] for c in items["PQU:PQU MMAM MMGD"]["channels"]] == ["generation"]


def test_a_reservoir_is_joined_to_its_energies_by_the_planning_code():
    # DADOS_HIDROLOGICOS_RES: id_subsistema, nom_subsistema, tip_reservatorio, nom_bacia, nom_ree, id_reservatorio,
    # nom_reservatorio, num_ordemcs, cod_usina, din_instante, val_nivelmontante, val_niveljusante, val_volumeutilcon,
    # val_vazaoafluente, val_vazaoturbinada, val_vazaovertida, ..., val_vazaonatural, ...
    #   NE | Nordeste | RCU | SAO FRANCISCO | NORDESTE | SFSOBR | SOBRADINHO | 180 | 169 | 2024-01-01 | 388.45 | NaN | 53.03 | 1153.00 | 1012.0 | 0.0 ...
    hydro = pd.DataFrame({"id_reservatorio": ["SFSOBR", "SFSOBR", "JEUITP"], "cod_usina": pd.array([169, 169, None], dtype="Int32"),
                          "din_instante": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-01"]),
                          "val_nivelmontante": [388.45, 388.40, 109.13], "val_vazaonatural": [1180.38, 1100.0, 53.17],
                          "val_vazaoturbinada": [1012.0, 1000.0, 129.0], "val_vazaovertida": [0.0, 0.0, 5.0]})
    # ENA_DIARIO_RESERVATORIOS: nom_reservatorio, cod_resplanejamento, ..., ena_data, ena_bruta_res_mwmed, ..., ena_armazenavel_res_mwmed
    inflow = pd.DataFrame({"cod_resplanejamento": pd.array([169, 18], dtype="Int32"), "ena_data": ["2024-01-03", "2024-01-01"],
                           "ena_bruta_res_mwmed": [641.002, 1.0], "ena_armazenavel_res_mwmed": [640.0, 1.0]})
    small, big = list(G.reservoir_items(hydro, inflow, None))
    got = channels(big)
    assert (small["id"], big["id"]) == ("JEUITP", "SFSOBR") and big["start"] == CC.seconds("2024-01-01")
    assert got["natural_inflow"][0].tolist() == pytest.approx([1180.38, NAN, 1100.0], nan_ok=True) and got["natural_inflow"][2] == "target"
    assert got["turbined_flow"][2] == "action" and got["spilled_flow"][2] == "" and got["level_upstream"][2] == "past"
    assert got["inflow_energy"][0].tolist() == pytest.approx([NAN, NAN, 641.002], nan_ok=True)
    assert "inflow_energy" not in channels(small)
    with pytest.raises(ValueError, match="joins no reservoir"):
        list(G.reservoir_items(hydro, inflow.assign(cod_resplanejamento=pd.array([1, 2], dtype="Int32")), None))


# ---------------------------------------------------------------- Australia
PRICE = '''C,SETP.WORLD,DVD_DISPATCHPRICE,AEMO,PUBLIC,2024/02/07,00:20:08,0000000410396541,,0000000410396500
I,DISPATCH,PRICE,4,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP,EEP,ROP,APCFLAG
D,DISPATCH,PRICE,4,"2015/03/31 23:55:00",1,NSW1,20150331287,0,30.00,0,30.00,0
D,DISPATCH,PRICE,4,"2015/04/01 00:00:00",1,NSW1,20150331288,0,31.00,0,31.00,0
D,DISPATCH,PRICE,4,"2015/04/01 00:05:00",1,NSW1,20150401001,0,57.98,0,57.98,0
D,DISPATCH,PRICE,4,"2015/04/01 00:05:00",1,NSW1,20150401001,1,999.00,0,999.00,0
D,DISPATCH,PRICE,4,"2015/04/01 00:15:00",1,NSW1,20150401003,0,54.42061,0,54.42061,0
C,"END OF REPORT",7
'''
DEMAND = '''C,SETP.WORLD,DVD_DISPATCHREGIONSUM,AEMO,PUBLIC,2024/02/07,00:20:12,0000000410396542,,0000000410396500
I,DISPATCH,REGIONSUM,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND,AVAILABLEGENERATION,AVAILABLELOAD,DEMANDFORECAST,DISPATCHABLEGENERATION,DISPATCHABLELOAD,NETINTERCHANGE
D,DISPATCH,REGIONSUM,5,"2015/03/31 23:55:00",1,NSW1,20150331287,0,6000.00,11000.0,206,-43,6100.0,0,100.0
D,DISPATCH,REGIONSUM,5,"2015/04/01 00:05:00",1,NSW1,20150401001,0,6574.92,11471.00097,206,-43,6721.88,0,146.96
D,DISPATCH,REGIONSUM,5,"2015/04/01 00:10:00",1,NSW1,20150401002,0,6500.00,11400.0,206,-43,6700.0,0,140.0
C,"END OF REPORT",5
'''
PREDISPATCH = '''C,SETP.WORLD,DVD_PREDISPATCHPRICE,AEMO,PUBLIC,2024/02/07,04:55:12,0000000410396650,,0000000410396500
I,PREDISPATCH,REGION_PRICES,1,PREDISPATCHSEQNO,RUNNO,REGIONID,PERIODID,INTERVENTION,RRP,EEP,RRP1,EEP1,LASTCHANGED,DATETIME
D,PREDISPATCH,REGION_PRICES,1,2015033118,1,NSW1,01,0,45.0,0,,,"2015/03/31 12:32:20","2015/03/31 13:00:00"
D,PREDISPATCH,REGION_PRICES,1,2015033118,1,NSW1,31,0,46.0,0,,,"2015/03/31 12:32:20","2015/04/01 04:00:00"
D,PREDISPATCH,REGION_PRICES,1,2015033118,1,NSW1,32,0,47.0,0,,,"2015/03/31 12:32:20","2015/04/01 04:30:00"
D,PREDISPATCH,REGION_PRICES,1,2015033118,1,NSW1,79,0,48.0,0,,,"2015/03/31 12:32:20","2015/04/02 04:00:00"
D,PREDISPATCH,REGION_PRICES,1,2015033119,1,NSW1,31,0,49.0,0,,,"2015/03/31 13:02:15","2015/04/01 04:30:00"
D,PREDISPATCH,REGION_PRICES,1,2015033018,1,NSW1,60,0,50.0,0,,,"2015/03/30 12:32:20","2015/03/31 18:30:00"
C,"END OF REPORT",8
'''
SCADA = '''C,SETP.WORLD,DVD_DISPATCH_UNIT_SCADA,AEMO,PUBLIC,2024/02/07,00:00:07,0000000410396548,,0000000410396500
I,DISPATCH,UNIT_SCADA,1,SETTLEMENTDATE,DUID,SCADAVALUE
D,DISPATCH,UNIT_SCADA,1,"2015/04/01 00:05:00",BUTLERSG,9.199999
D,DISPATCH,UNIT_SCADA,1,"2015/04/01 00:05:00",BWTR1,14.061360
D,DISPATCH,UNIT_SCADA,1,"2015/04/01 00:15:00",BWTR1,15.5
D,DISPATCH,UNIT_SCADA,1,"2015/03/31 12:00:00",BWTR1,1.0
C,"END OF REPORT",6
'''


def table(tmp_path, name: str, text: str, columns, **kw):
    path = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{name}.CSV", text)
    return list(G.mms_read([path], columns, **kw))


def test_australian_regions_start_in_april_2015_with_their_day_ahead_forecast(tmp_path):
    price = G.dispatch_rows(*table(tmp_path, "PRICE", PRICE, ["I", "SETTLEMENTDATE", "REGIONID", "INTERVENTION", "RRP"]), "SETTLEMENTDATE", ["RRP"])
    demand = G.dispatch_rows(*table(tmp_path, "DEMAND", DEMAND, ["I", "SETTLEMENTDATE", "REGIONID", "INTERVENTION", "TOTALDEMAND",
                                                              "AVAILABLEGENERATION", "NETINTERCHANGE", "SS_WIND_CLEAREDMW"]),
                             "SETTLEMENTDATE", [c for c, *_ in G.AEMO_REGION])
    # The intervals that end on or before 2015-04-01 00:00 (market time) are left out, with the
    # header and end-of-report lines and the intervention run.
    assert price["RRP"].tolist() == pytest.approx([57.98, 54.42061]) and demand["TOTALDEMAND"].tolist() == pytest.approx([6574.92, 6500.0])
    assert price["end"].iloc[0] == CC.seconds("2015-03-31 14:05")           # 00:05 at UTC+10
    (chunk,) = table(tmp_path, "PRE", PREDISPATCH, ["I", "PREDISPATCHSEQNO", "REGIONID", "INTERVENTION", "RRP", "DATETIME"], chunksize=100)
    ahead = G.day_ahead_rows(chunk, "RRP")
    # Of the run of 12:30 on March 31st: the half hours of the next trading day only (after 04:00 on April 1st).
    assert ahead["value"].tolist() == [47.0, 48.0] and ahead["end"].iloc[0] == CC.seconds("2015-03-31 18:30")
    roof = pd.DataFrame({"REGIONID": ["NSW1", "NSW1"], "end": [CC.seconds("2015-03-31 14:30")] * 2, "POWER": [5.0, 7.0], "QI": [0.6, 1.0]})
    ahead = pd.concat([ahead, pd.DataFrame({"REGIONID": ["NSW1"], "end": [CC.seconds("2015-03-31 14:30")], "value": [40.0]})])
    (item,) = G.region_items(price, demand, ahead, None, roof)
    got = channels(item)
    assert item["id"] == "NSW1" and item["start"] == CC.seconds("2015-03-31 14:00") and len(got["load"][0]) == 3
    assert got["load"][0].tolist() == pytest.approx([6574.92, 6500.0, NAN], nan_ok=True) and got["price"][0][2] == pytest.approx(54.42061)
    assert got["load"][2] == got["price"][2] == "target"
    assert got["price_forecast_day_ahead"][0].tolist() == [40.0, 40.0, 40.0] and got["price_forecast_day_ahead"][2] == "known"
    assert got["rooftop_solar"][0].tolist() == [7.0, 7.0, 7.0] and got["net_interchange"][0][0] == pytest.approx(146.96)
    assert "semi_scheduled_wind" not in got                                   # a column the months of 2015 do not have


def test_australian_units_and_the_two_ways_the_archive_names_its_files(tmp_path):
    grid = G.Scatter(G.AEMO_START, G.AEMO_START + 86400, 300)
    for frame in table(tmp_path, "SCADA", SCADA, ["I", "SETTLEMENTDATE", "DUID", "SCADAVALUE"]):
        grid.add(*G.scada_rows(frame))
    units = list(G.unit_items(grid))
    assert [u["id"] for u in units] == ["BUTLERSG", "BWTR1"] and units[1]["start"] == CC.seconds("2015-03-31 14:00")
    assert units[1]["channels"][0][1].tolist() == pytest.approx([14.06136, NAN, 15.5], nan_ok=True)     # the reading of March is left out
    links = {name: "u/" + name for name in (
        "PUBLIC_DVD_DISPATCHPRICE_201504010000.zip", "PUBLIC_DVD_PREDISPATCHPRICE_D_201504010000.zip",
        "PUBLIC_DVD_PREDISPATCHPRICE_201504010000.zip", "PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#202506010000.zip",
        "PUBLIC_ARCHIVE#DISPATCHPRICE#FILE02#202506010000.zip", "PUBLIC_ARCHIVE#PREDISPATCHPRICE#ALL#FILE01#202506010000.zip",
        "PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE01#202506010000.zip", "PUBLIC_DVD_DISPATCHPRICE_201504010000.zip.md5")}
    assert G.aemo_table(links, "DISPATCHPRICE") == ["u/PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#202506010000.zip",
                                                    "u/PUBLIC_ARCHIVE#DISPATCHPRICE#FILE02#202506010000.zip",
                                                    "u/PUBLIC_DVD_DISPATCHPRICE_201504010000.zip"]
    assert G.aemo_table(links, "PREDISPATCHPRICE") == ["u/PUBLIC_ARCHIVE#PREDISPATCHPRICE#ALL#FILE01#202506010000.zip",
                                                       "u/PUBLIC_DVD_PREDISPATCHPRICE_201504010000.zip"]
    assert len(G.aemo_table(links, "DISPATCH_UNIT_SCADA")) == 1


# ---------------------------------------------------------------- New Zealand
def test_new_zealand_points_carry_their_price_and_the_plants_that_inject_there():
    periods = ",".join(f"TP{k}" for k in range(1, 51))
    day = lambda *first: ",".join([str(v) for v in first] + [""] * (50 - len(first)))
    # Generation_MD, real header (Trading_date in the older files, Trading_Date in the recent ones):
    old = read(f"Site_Code,POC_Code,Nwk_Code,Gen_Code,Fuel_Code,Tech_Code,Trading_date,{periods}\n"
               f"ARA,ARA2201,MRPL,aratiatia,Hydro,Hydro,2024-04-06,{day(29230, 29100)}\n"
               f"HLY,HLY2201,GENE,huntly_1_4,Coal,Thrml,2024-04-06,{day(100, 200)}\n"
               f"HLY,HLY2201,GENX,huntly_1_4,Coal,Thrml,2024-04-06,{day(1, 2)}\n")
    new = read(f"Site_Code,POC_Code,Nwk_Code,Gen_Code,Fuel_Code,Tech_Code,Trading_Date,{periods}\n"
               f"ARA,ARA2201,MRPL,aratiatia,Hydro,Hydro,2024-04-07,{day(*range(1, 51))}\n")
    start = int(G.local_period_seconds(["2024-04-06"], [1], "Pacific/Auckland")[0])
    assert start == CC.seconds("2024-04-05 11:00")                         # midnight at UTC+13
    plants, prices = G.Scatter(start, start + 3 * 86400, 1800), G.Scatter(start, start + 3 * 86400, 1800)
    for frame in (new, old):                                               # files in any order
        plants.add(*G.trading_rows(frame))
    # FinalEnergyPrices, real header and rows:
    prices.add(*G.price_rows(read("""TradingDate,TradingPeriod,PointOfConnection,DollarsPerMegawattHour
2024-04-06,1,ABY0111,278.91
2024-04-06,2,ABY0111,176.35
2024-04-06,2,ARA2201,130.34
""")))
    assert sorted(plants.rows) == ["ARA2201|aratiatia|Hydro", "HLY2201|huntly_1_4|Coal"]
    items = {it["id"]: it for it in G.node_items(prices, plants)}
    assert sorted(items) == ["ABY0111", "ARA2201", "HLY2201"] and items["ABY0111"]["channels"][0][1].tolist() == pytest.approx([278.91, 176.35])
    got = channels(items["ARA2201"])
    made = got["generation_aratiatia_hydro"][0]
    assert items["ARA2201"]["start"] == start and got["price"][2] == got["generation_aratiatia_hydro"][2] == "target"
    assert made[:2].tolist() == [29230, 29100] and np.isnan(got["price"][0][0]) and got["price"][0][1] == pytest.approx(130.34)
    # April 7th 2024 has 50 trading periods (the clocks go back): they follow the 48 of the 6th without a hole.
    assert len(made) == 48 + 50 and made[48:].tolist() == list(range(1, 51))
    assert channels(items["HLY2201"])["generation_huntly_1_4_coal"][0].tolist() == [101, 202]         # two rows of one plant add up


def test_new_zealand_hydro_sites_gather_their_flows_storage_and_spill():
    assert G.hydro_name("SI_PKI_Actual_LakePukaki_Inflow_98614(2).csv") == ("SI", "PKI", "Actual_LakePukaki_Inflow")
    assert G.hydro_name("SI_TKA_Storage_LakeTekapo.csv") == ("SI", "TKA", "Storage_LakeTekapo")
    # Real headers; the rows of the source come in no order, and one storage file has a row without a date.
    flow = read("Date,Time,Flow (m³/s),QualityCode\n1932-04-13,23:59:59,271.684,320\n1932-04-11,23:59:59,50.078,320\n")
    storage = read("Date,Time,Lake level (m),Active storage (Mm³),Active contingent storage (Mm³),QualityCode\n"
                   "1932-04-12,23:59:59,529.016,1810.040,,320\n,23:59:59,,,,\n")
    spill = read("Date,Time,Spill (Mm³),QualityCode\n1932-04-12,23:59:59,10.341,200\n")
    river = read("Date,Time,Flow (m³/s),QualityCode\n1960-01-01,23:59:59,5.0,320\n")
    items = list(G.hydro_items([("flow", "SI", "TEK", "Natural_LakeTekapo_Inflow", flow), ("storage", "SI", "TKA", "Storage_LakeTekapo", storage),
                                ("spill", "SI", "TKA", "Spill_LakeTekapoGate17", spill),
                                ("flow", "NI", "NA", "Natural_MohakaRiverAtRaupunga_Flow", river)]))
    assert [it["id"] for it in items] == ["NI_Natural_MohakaRiverAtRaupunga_Flow", "SI_TEK"]
    lake = items[1]
    got = channels(lake)
    assert lake["start"] == CC.seconds("1932-04-11") and [len(v[0]) for v in got.values()] == [3] * 5
    assert got["natural_laketekapo_inflow"][0].tolist() == pytest.approx([50.078, NAN, 271.684], nan_ok=True)
    assert got["natural_laketekapo_inflow"][1:] == ("m3/s", "target") and got["storage_laketekapo_lake_level"][1:] == ("m", "past")
    assert got["storage_laketekapo_active_storage"][0][1] == pytest.approx(1810.04) and got["spill_laketekapogate17"][1:] == ("Mm3", "past")


# ---------------------------------------------------------------- the family as a whole
def test_the_runner_finds_the_grid_collectors_and_they_ask_only_the_seven_operators():
    names = {"rte_eco2mix", "neso_gb", "neso_frequency", "elexon_units", "energinet", "energinet_municipalities", "ons_subsystems", "ons_plants", "ons_reservoirs",
             "aemo_regions", "aemo_units", "emi_nodes", "emi_hydro"}
    assert names <= set(RUN.FETCHERS) and set(G.FETCHERS) == names
    for name in names:
        assert (G.FETCHERS[name].__doc__ or "").strip().splitlines()[0]
    # No ENTSO-E, ERCOT, ISO New England or GEFCom address: the hosts are those of the operators read here.
    source = (SCRIPTS / "collect_grid.py").read_text()
    hosts = set(re.findall(r'"https?://([^/"]+)', source))
    assert hosts == {"odre.opendatasoft.com", "api.neso.energy", "www.neso.energy", "data.elexon.co.uk", "bmrs.elexon.co.uk",
                     "api.energidataservice.dk", "www.energidataservice.dk", "dados.ons.org.br", "nemweb.com.au",
                     "emidatasets.blob.core.windows.net", "www.emi.ea.govt.nz"}
