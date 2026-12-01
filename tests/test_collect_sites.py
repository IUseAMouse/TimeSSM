"""
collect_sites: the parsing functions of the site collectors, on small tables that carry the
real headers of each source (no network): what becomes an item, on which axis, with which
roles, and what is left out.
"""

import io
import lzma
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_sites as S  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

csv = lambda text, **kw: pd.read_csv(io.StringIO(text), **kw)
by_name = lambda item: {c[0]: c for c in item["channels"]}


def test_rows_go_on_a_regular_axis_and_a_coarser_table_is_repeated():
    first, grid = S.on_grid([7200, 0, 3600 * 4, 7230], [[3.0, 1.0], [1.0, np.nan], [9.0, 5.0], [5.0, 3.0]], 3600)
    assert first == 0 and grid.shape == (5, 2)
    np.testing.assert_allclose(grid[:, 0], [1, np.nan, 4, np.nan, 9])           # two rows in hour 2: averaged
    np.testing.assert_allclose(grid[:, 1], [np.nan, np.nan, 2, np.nan, 5])
    hourly = np.array([[10.0], [20.0]], dtype=np.float32)                      # hours 1 and 2
    np.testing.assert_allclose(S.read_at(1800, 6, 1800, 3600, 3600, hourly)[:, 0], [np.nan, 10, 10, 20, 20, np.nan])
    assert S.seconds_of(["2024-03-01 00:00:00+00:00"]).tolist() == S.seconds_of(["2024-03-01T00:00:00Z"]).tolist() == [1709251200]
    assert S.seconds_of(pd.Series([1709251200, 1709254800])).tolist() == [1709251200, 1709254800]      # seconds stay seconds
    assert S.seconds_of(pd.Series(["01-03-2024 00:30"]), "%d-%m-%Y %H:%M").tolist() == [1709253000]
    with pytest.raises(ValueError, match="a stamp is wrong"):
        S.on_grid([0, 10**12], [1.0, 2.0], 60)


# ---------------------------------------------------------------- buildings
WEATHER_HEAD = "timestamp,site_id,airTemperature,cloudCoverage,dewTemperature,precipDepth1HR,precipDepth6HR,seaLvlPressure,windDirection,windSpeed\n"


def test_a_meter_comes_with_the_weather_of_its_site_and_the_held_sites_apart():
    hours = pd.date_range("2016-01-01", periods=30, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    readings = pd.DataFrame({"timestamp": hours, "Panther_parking_Lorriane": np.arange(30.0),
                             "Bobcat_education_Dylan": np.arange(30.0) * 2, "Bear_office_Nina": np.arange(30.0) * 3})
    rows = ["2016-01-01 00:00:00,Panther,19.4,,19.4,0.0,,,0.0,0.0", "2016-01-01 01:00:00,Panther,21.1,6.0,21.1,-1.0,,1019.4,0.0,0.0"]
    rows += [f"{h},{site},{t + k},4.0,1.0,0.5,,1010.0,90.0,2.0" for site, t in (("Panther", 20), ("Bobcat", 5), ("Bear", 12))
             for k, h in enumerate(hours[2:], 2)]
    weather = csv(WEATHER_HEAD + "\n".join(rows))
    new = list(S.bdg2_items("electricity", readings, weather, held=False))
    held = list(S.bdg2_items("electricity", readings, weather, held=True))
    assert [i["id"] for i in new] == ["electricity_Bobcat_education_Dylan"]
    assert [i["id"] for i in held] == ["electricity_Panther_parking_Lorriane", "electricity_Bear_office_Nina"]
    it = by_name(held[0])
    assert list(it) == ["electricity", "temperature", "dew_point", "cloud_cover", "precipitation", "pressure", "wind_direction", "wind_speed"]
    assert it["electricity"][3] == "target" and {c[3] for n, c in it.items() if n != "electricity"} == {"known"}
    np.testing.assert_allclose(it["electricity"][1], np.arange(30.0))
    np.testing.assert_allclose(it["temperature"][1][:3], [19.4, 21.1, 22.0])
    assert it["precipitation"][1][1] == 0.0 and np.isnan(it["cloud_cover"][1][0])      # a trace of rain; a hole
    assert held[0]["start"] == CC.seconds("2016-01-01") and by_name(new[0])["temperature"][1][5] == 10.0
    # Another kind of meter at a held site is new: only its electricity was in the base.
    assert len(list(S.bdg2_items("chilledwater", readings, weather, held=False))) == 3
    assert not list(S.bdg2_items("chilledwater", readings, weather, held=True))
    with pytest.raises(ValueError, match="no weather for site Bobcat"):
        list(S.bdg2_items("electricity", readings, weather[weather["site_id"] != "Bobcat"], held=False))


def test_a_campus_meter_carries_its_occupancy_and_calendar():
    meter = csv('"timestamp","power","current","voltage","frequency","power_factor"\n'
                + "".join(f"{1392490200 + 60 * k},{28000 + k},NA,241.0,50.3,0.93\n" for k in range(40) if k != 7))
    occupancy = csv("timestamp,occupancy_count\n1392490200.0,20.0\n1392490800.0,28.0\n1392491400.0,32.0\n")
    calendar = csv('"Date","working_day","activity"\n2014-02-15,0,"L"\n2014-02-16,1,"H"\n')
    it = by_name(S.iblend_item("acad_build_mains", meter, occupancy, calendar))
    assert len(it["power"][1]) == 40 and np.isnan(it["power"][1][7]) and it["power"][3] == "target"
    np.testing.assert_allclose(it["occupancy"][1][[0, 9, 10, 25, 39]], [20, 20, 28, 32, np.nan])
    # 1392490200 is 18:50 UTC on the 15th, 00:20 on the 16th in Delhi: the calendar is read on the local day
    assert set(it["working_day"][1]) == {1.0} and set(it["high_activity"][1]) == {1.0}
    assert it["occupancy"][3] == "past" and it["working_day"][3] == "known"
    assert "occupancy" not in by_name(S.iblend_item("transformer_1", meter, None, calendar))
    with pytest.raises(ValueError, match="calendar covers none"):
        S.iblend_item("x", meter, None, csv('"Date","working_day","activity"\n2019-01-01,0,"L"\n'))


# ---------------------------------------------------------------- photovoltaic systems
def test_the_pv_systems_held_already_are_left_out():
    listed = ["10", "1283", "2105", "2107", "9068", "7333", "7334", "9069", "34"]
    assert S.pvdaq_systems(listed) == [10, 34, 1283]
    assert not set(S.pvdaq_systems(range(1, 10000))) & {2105, 2107, 9068}


def test_pv_channels_follow_the_metrics_of_the_system():
    metrics = pd.DataFrame(
        [("ac_power__1137", "AC power", "W"), ("ac_power_metered_kw__1040", "AC power", "W"), ("inv1_ac_power_kw__1043", "AC power", "W"),
         ("dc_power__1136", "DC power", "W"), ("inv1_dc_power__1134", "DC power", "W"), ("poa_irradiance__1055", "Irradiance POA", "W/m^2"),
         ("poa_irradiance_refcell__1054", "Irradiance POA", "W/m^2"), ("module_temp__1056", "Temperature module", "C"),
         ("ambient_temp__1053", "Temperature ambient", "C"), ("wind_speed__1051", "Wind speed", "m/s"), ("inv1_temp__1046", "Temperature inverter", "C")],
        columns=["standard_name", "common_name", "units"])
    assert S.pvdaq_channels(metrics) == [
        ("ac_power__1137", "ac_power", "W", "target"), ("dc_power__1136", "dc_power", "W", "past"),
        ("poa_irradiance__1055", "poa_irradiance", "W/m^2", "known"), ("ambient_temp__1053", "ambient_temperature", "C", "known"),
        ("module_temp__1056", "module_temperature", "C", "past"), ("wind_speed__1051", "wind_speed", "m/s", "known")]
    # no system-level column: the meters and inverters, each under its own name; a counter in kWh is not a power
    several = pd.DataFrame([("ac_power_inv_14539", "AC power", "kW"), ("ac_power_meter_1865_2", "AC power", "kWh"),
                            ("ac_power_meter_1865_5", "AC power", "kW"), ("irradiance_poa_o_2208", "Irradiance POA", "mV")],
                           columns=["standard_name", "common_name", "units"])
    assert S.pvdaq_channels(several) == [("ac_power_inv_14539", "ac_power_inv_14539", "kW", "target"),
                                         ("ac_power_meter_1865_5", "ac_power_meter_1865_5", "kW", "target")]
    only_dc = pd.DataFrame([("dc_power__346", "DC power", "W"), ("poa_irradiance__345", "Irradiance POA", "W/m^2")],
                           columns=["standard_name", "common_name", "units"])
    assert [(n, r) for _, n, _, r in S.pvdaq_channels(only_dc)] == [("dc_power", "target"), ("poa_irradiance", "known")]
    assert S.pvdaq_channels(only_dc[only_dc["common_name"] != "DC power"]) == []


def test_pv_days_become_a_year_on_the_axis_of_the_system():
    day = csv("measured_on,ac_current__427,ac_power__423,ambient_temp__428,poa_irradiance__421,system_id\n"
              "2010-06-10 00:00:00,0.155,-0.1428,18.692,-8.2398,10\n"
              "2010-06-10 00:00:15,0.155,-0.1628,18.700,-8.0398,10\n"
              "2010-06-10 00:01:00,0.156,-99999.0,18.722,-7.9901,10\n"
              "2010-06-10 00:03:00,6.331,764.31,23.677,839.94,10\n"
              "2010-06-10 00:04:00,6.331,-999.0,23.677,3276.7,10\n"
              "2010-06-10 00:05:00,6.331,-7999.0,23.677,-7999.3,10\n"
              "2010-06-10 00:06:00,6.331,2.0e8,23.677,13127.0,10\n"
              "2010-06-10 00:07:00,6.331,-7988.1,23.677,500.0,10\n")
    channels = [("ac_power__423", "ac_power", "W", "target"), ("poa_irradiance__421", "poa_irradiance", "W/m^2", "known"),
                ("module_temp_1__429", "module_temperature", "C", "past")]
    when, values = S.pvdaq_day(day, [c for c, _, _, _ in channels], [u for _, _, u, _ in channels])
    assert np.isnan(values[2, 0]) and np.isnan(values[:, 2]).all()              # the missing marker; a column this day lacks
    assert np.isnan(values[4:7, :2]).all()                  # the loggers' codes, a power and an irradiance nothing reads
    assert values[7, 0] == np.float32(-7988.1)              # a production counted below zero, near the code: a reading
    assert np.isfinite(S.pvdaq_day(day.assign(ambient_temp__428=300.0), ["ambient_temp__428"], ["C"])[1]).all()     # kelvins under "C"
    when, values = when[:4], values[:4]
    assert S.pvdaq_step(np.arange(0, 3600, 15)) == 60 and S.pvdaq_step(np.arange(37, 7200, 300)) == 300
    assert S.pvdaq_step(np.arange(0, 86400, 900)) == 900 and S.pvdaq_step(np.arange(0, 86400 * 9, 7200)) is None
    item = S.pvdaq_item(10, 2010, [(when, values)], channels, 60)
    assert item["id"] == "system10_2010" and item["start"] == CC.seconds("2010-06-10")
    power = by_name(item)["ac_power"][1]
    np.testing.assert_allclose(power, [-0.1528, np.nan, np.nan, 764.31], rtol=1e-6)     # 15 s readings averaged per minute
    assert [c[3] for c in item["channels"]] == ["target", "known", "past"]


# ---------------------------------------------------------------- wind turbines
def test_the_tables_of_a_wind_farm_meet_on_one_axis_per_turbine():
    grid = csv("TimeStamp,StationId,wtc_ActPower_mean,wtc_ReactPwr_mean,wtc_ActRegSt_endvalue\n"
               "2026-01-01 00:00:00,2304510,293.34,-19.27,NotActive\n2026-01-01 00:00:00,2304511,164.04,-27.65,NotActive\n"
               "2026-01-01 00:20:00,2304510,301.5,-18.0,NotActive\n")
    turbine = csv("TimeStamp,StationId,wtc_AcWindSp_mean,wtc_ActualWindDirection_mean,wtc_GenRpm_mean\n"
                  "2026-01-01 00:10:00,2304510,13.65,318.4,1552.3\n2026-01-01 00:20:00,2304510,12.0,300.0,1500.0\n"
                  "2026-01-01 00:00:00,2304511,12.71,283.9,1552.2\n")
    channels = [c for fields in S.HOT_TABLES.values() for c in fields]
    items = list(S.turbine_items("hill_of_towie", [grid, turbine], channels, "StationId", "TimeStamp", 600,
                                 lambda station: f"T{int(station) - S.HOT_FIRST_STATION:02d}"))
    assert [i["id"] for i in items] == ["hill_of_towie_T01", "hill_of_towie_T02"]
    first = by_name(items[0])
    np.testing.assert_allclose(first["power"][1], [293.34, np.nan, 301.5], rtol=1e-6)
    np.testing.assert_allclose(first["wind_speed"][1], [np.nan, 13.65, 12.0], rtol=1e-6)
    assert first["power"][3] == "target" and first["wind_speed"][3] == first["wind_direction"][3] == first["ambient_temperature"][3] == "known"
    assert first["generator_speed"][3] == first["gear_oil_temperature"][3] == "past"
    assert np.isnan(first["ambient_temperature"][1]).all()                     # no temperature table given: left empty
    assert items[0]["start"] == CC.seconds("2026-01-01") and len(by_name(items[1])["power"][1]) == 1
    # the regulation state, the alarms and the dated retrofit are labels: no channel carries them
    assert not [n for n in first if "state" in n.lower() or "alarm" in n.lower() or "event" in n.lower()]


def test_overlapping_extracts_of_one_turbine_are_merged_once():
    head = "time_stamp;asset_id;id;train_test;status_type_id;sensor_0_avg;sensor_1_avg;wind_speed_3_avg;power_30_avg\n"
    a = csv(head + "2022-08-12 09:50:00;21;0;train;0;18.0;302.9;2.1;-0.002146\n2022-08-12 10:00:00;21;1;train;0;18.0;300.0;1.6;-0.002098\n"
            "2022-08-12 10:10:00;21;2;prediction;3;19.0;299.0;1.7;0.25\n", sep=";")
    b = csv(head + "2022-08-12 10:00:00;21;0;train;0;18.0;300.0;1.6;-0.002098\n2022-08-12 10:10:00;21;1;train;0;19.0;299.0;1.7;0.25\n"
            "2022-08-12 10:30:00;21;3;train;0;19.0;298.0;1.9;0.5\n2022-08-12 10:30:00;11;0;train;0;7.0;10.0;9.0;0.9\n", sep=";")
    items = list(S.turbine_items("care_A", [a, b], list(S.CARE_FARMS["A"]), "asset_id", "time_stamp", 600, lambda asset: int(asset)))
    assert [i["id"] for i in items] == ["care_A_11", "care_A_21"]
    cut = S.care_table(a.assign(sensor_0_avg=[18.0, -273.15, 1044.0]), S.CARE_FARMS["A"])
    assert cut["sensor_0_avg"].tolist()[0] == 18.0 and cut["sensor_0_avg"].isna().tolist() == [False, True, True]     # failed readings
    assert cut["wind_speed_3_avg"].tolist() == [2.1, 1.6, 1.7]
    it = by_name(items[1])
    np.testing.assert_allclose(it["power"][1], [-0.002146, -0.002098, 0.25, np.nan, 0.5], rtol=1e-5)
    np.testing.assert_allclose(it["wind_speed"][1], [2.1, 1.6, 1.7, np.nan, 1.9], rtol=1e-6)
    assert it["power"][3] == "target" and it["ambient_temperature"][3] == "known" and it["rotor_speed"][3] == "past"
    names = {c[1] for farm in S.CARE_FARMS.values() for c in farm}
    assert not names & {"train_test", "status_type_id", "event_label", "status", "anomaly"}
    for farm in S.CARE_FARMS.values():                                        # one target, wind and temperature known
        assert [c[3] for c in farm].count("target") == 1 and {"wind_speed", "ambient_temperature"} <= {c[1] for c in farm if c[3] == "known"}


# ---------------------------------------------------------------- wind and solar farms behind a workbook
def workbook(path: Path, strings, rows):
    """A minimal workbook as the source writes them: shared strings, one sheet, cells by reference."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    body = []
    for r, row in enumerate(rows, 1):
        cells = []
        for j, v in enumerate(row):
            if v is None:
                cells.append(f'<c r="{letters[j]}{r}" s="1"/>')
            elif isinstance(v, str):
                cells.append(f'<c r="{letters[j]}{r}" s="3" t="s"><v>{strings.index(v)}</v></c>')
            else:
                cells.append(f'<c r="{letters[j]}{r}" s="7"><v>{v!r}</v></c>')
        body.append(f'<row r="{r}" spans="1:9">{"".join(cells)}</row>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", '<?xml version="1.0"?><sst xmlns="x">' + "".join(
            f"<si><t>{s.replace('&', '&amp;')}</t></si>" for s in strings) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", '<?xml version="1.0"?><worksheet xmlns="x"><cols><col min="1" max="1"/></cols>'
                   f'<sheetData>{"".join(body)}</sheetData></worksheet>')
    return path


def test_a_farm_workbook_becomes_power_with_its_site_weather(tmp_path):
    head = ["Time(year-month-day h:m:s)", "Wind speed at height of 10 meters (m/s)", "Wind direction at height of 10 meters (˚)",
            "Wind speed - at the height of wheel hub (m/s)", "Wind speed - at the height of wheel hub  (˚)",
            "Air temperature  (°C) ", "Atmosphere (hpa)", "Relative humidity (%)", "Power (MW)"]
    serial = workbook(tmp_path / "wind.xlsx", head + ["NULL"], [head + [None], [43466, 3.5, 41.7, 3.57, 41.7, -2.0, 890.1, 40.0, 0.114],
                                                     [43466.010416666664, 3.7, 9.9, 3.71, 9.87, -2.1, 890.0, 41.0, 1.0807],
                                                     [43466.03125, 3.9, 12.0, 3.72, 11.0, "NULL", 889.9, 42.0, 1.5]])
    header, rows = S.xlsx_table(serial)
    assert header[:9] == head and rows[0][0] == 43466.0 and rows[2][5] == "NULL"
    item = S.sgcc_item("wind_farm_5", header, rows)
    it = by_name(item)
    assert item["start"] == CC.seconds("2019-01-01") and len(it["power"][1]) == 4
    np.testing.assert_allclose(it["power"][1], [0.114, 1.0807, np.nan, 1.5], rtol=1e-6)        # the quarter-hour the authors removed
    assert it["power"][2:] == ("MW", "target")
    assert it["wind_speed_at_height_of_10_meters"][2:] == ("m/s", "known")
    assert it["wind_direction_at_height_of_10_meters"][2:] == ("deg", "known")
    assert it["wind_direction_at_the_height_of_wheel_hub"][2] == "deg" and it["wind_speed_at_the_height_of_wheel_hub"][2] == "m/s"
    assert it["air_temperature"][2] == "degC" and np.isnan(it["air_temperature"][1][3])       # "NULL" is no number
    stamps = ["2019-01-01 23:30:00", "2019-01-01 24:00:00"]           # text stamps, a midnight written as hour 24,
    sun = ["Time(year-month-day h:m:s)", "Total solar irradiance (W/m2)", "Power (MW)"]
    text = workbook(tmp_path / "solar.xlsx", stamps + sun, [sun, [43466.96875, 5.0, 0.1], [stamps[0], 0, 0.0], [stamps[1], 12.5, 0.4]])
    item = S.sgcc_item("solar_station_1", *S.xlsx_table(text))         # and day numbers in the same column
    assert item["start"] == CC.seconds("2019-01-01 23:15") and by_name(item)["total_solar_irradiance"][2:] == ("W/m2", "known")
    np.testing.assert_allclose(by_name(item)["power"][1], [0.1, 0.0, np.nan, 0.4], rtol=1e-6)
    with pytest.raises(ValueError, match="no power column"):
        S.sgcc_item("x", sun[:2], [[stamps[0], 1.0]])
    assert len(S.SGCC_SITES) == 14 and S.SGCC_COMMIT in S.SGCC


# ---------------------------------------------------------------- households
def test_a_heat_pump_household_reads_the_weather_of_its_station():
    meter = csv("Household_ID;AffectsTimePoint;Group;Timestamp;kWh_received_Total;kWh_received_HeatPump;kWh_received_Other\n"
                "8790869;unknown;control;2022-05-07 00:30:00+00:00;0.5;;\n8790869;unknown;control;2022-05-07 00:45:00+00:00;0.6;;\n"
                "8790869;unknown;control;2022-05-07 01:00:00+00:00;0.7;0.4;0.3\n8790869;unknown;control;2022-05-07 02:15:00+00:00;0.8;;\n", sep=";")
    weather = csv("Weather_ID;Timestamp;Temperature_avg_hourly;DewPoint_hourly;Humidity_avg_hourly;Precipitation_total_hourly;"
                  "Pressure_BarometricHeight_avg_hourly;Pressure_SeaLevelStandardAtmosphere_avg_hourly;Pressure_SeaLevel_avg_hourly;"
                  "Sunshine_duration_hourly;WindSpeed_hourly\n"
                  "Hg;2022-05-07 00:00:00+00:00;4.8;3.4;92.1;0.0;980.3;1033.5;1035.0;0.0;0.5\n"
                  "Hg;2022-05-07 01:00:00+00:00;4.5;3.5;93.0;0.2;980.4;1033.6;1035.1;0.0;0.7\n", sep=";")
    _, step, _, w_step, drivers = S.HEAPO_RATES["heapo_15T"]
    item = S.heapo_item(8790869, meter, weather, step, w_step, drivers)
    it = by_name(item)
    assert item["id"] == "household8790869" and item["start"] == CC.seconds("2022-05-07 00:30")
    np.testing.assert_allclose(it["load"][1], [0.5, 0.6, 0.7, np.nan, np.nan, np.nan, np.nan, 0.8], rtol=1e-6)
    np.testing.assert_allclose(it["temperature"][1], [4.8, 4.8, 4.5, 4.5, 4.5, 4.5, np.nan, np.nan], rtol=1e-6)   # the hour over its quarters
    assert it["heat_pump"][1][2] == np.float32(0.4) and it["load"][3] == "target" and it["temperature"][3] == "known"
    assert "AffectsTimePoint" not in it and "Group" not in it                # the visit marker is not a channel
    daily = csv("Household_ID;Group;AffectsTimePoint;Timestamp;kWh_received_Total;kWh_received_HeatPump;kWh_received_Other;kWh_returned_Total\n"
                "8790869;control;unknown;2019-01-01 23:59:59+00:00;8.24;;;1.5\n8790869;control;unknown;2019-01-03 23:59:59+00:00;4.79;;;0.5\n", sep=";")
    days = csv("Weather_ID;Timestamp;Temperature_max_daily;Temperature_min_daily;Temperature_avg_daily;HeatingDegree_SIA_daily;"
               "HeatingDegree_US_daily;CoolingDegree_US_daily;Humidity_avg_daily;Precipitation_total_daily;Sunshine_duration_daily\n"
               "Hg;2019-01-01;5.1;3.7;4.3;15.7;14.0;0.0;85.7;0.1;0.0\nHg;2019-01-02;4.2;-4.2;1.6;18.4;16.7;0.0;77.1;1.6;0.5\n", sep=";")
    _, step, _, w_step, drivers = S.HEAPO_RATES["heapo_D"]
    it = by_name(S.heapo_item(8790869, daily, days, step, w_step, drivers))
    np.testing.assert_allclose(it["load"][1], [8.24, np.nan, 4.79], rtol=1e-6)
    np.testing.assert_allclose(it["temperature_min"][1], [3.7, -4.2, np.nan], rtol=1e-6)
    assert it["returned"][3] == "past"


def test_the_announced_price_of_an_experiment_is_known_in_advance():
    head = "ID,From,Date,Hour,Participation_Phase,Demand_kWh,Price_signal,Experiment_price_NOK_kWh,Temperature,Temperature24,Temperature48,Temperature72\n"
    rows = ["Exp_43,2020-02-11T01:00:00Z,2020-02-11,2,Phase_1,0.312,B_5,0.99,3,4.1,5.1,5.6",
            "Exp_43,2020-02-11T00:00:00Z,2020-02-11,1,Phase_1,0.560,B_5,1.00,3,4.2,5.2,5.6",
            "Exp_43,2020-02-10T22:00:00Z,2020-02-10,23,Phase_1,0.348,,NA,7.6,6.1,5,4.4",
            "Exp_43,2021-01-05T00:00:00Z,2021-01-05,1,Phase_2,0.9,,NA,-2.0,6.1,5,4.4",
            "Exp_43,2021-01-05T01:00:00Z,2021-01-05,2,Phase_2,1.1,,NA,-2.5,6.1,5,4.4",
            "Exp_286,2020-02-09T06:00:00Z,2020-02-09,7,Phase_1,1.128,,NA,5.8,6.8,5.5,5.7"]
    items = list(S.iflex_items(csv(head + "\n".join(rows))))
    assert [i["id"] for i in items] == ["Exp_286_Phase_1", "Exp_43_Phase_1", "Exp_43_Phase_2"]     # two winters, two items
    it = by_name(items[1])
    assert items[1]["start"] == CC.seconds("2020-02-10 22:00") and len(it["demand"][1]) == 4
    np.testing.assert_allclose(it["demand"][1], [0.348, np.nan, 0.560, 0.312], rtol=1e-6)      # rows in any order, a missing hour
    np.testing.assert_allclose(it["experiment_price"][1], [np.nan, np.nan, 1.00, 0.99])      # no price outside the experiment days
    np.testing.assert_allclose(it["experiment_day"][1], [0, np.nan, 1, 1])
    assert it["demand"][3] == "target" and it["experiment_price"][3] == it["experiment_day"][3] == it["temperature"][3] == "known"
    assert len(by_name(items[2])["demand"][1]) == 2


def test_an_irish_home_gives_import_and_export():
    home = csv("Read Value,Read Type,Read Date and End Time,MPRN_Anon\n"
               "0.0,Active Export Interval (kW),27-10-2024 02:00,1877\n0.542,Active Import Interval (kW),27-10-2024 02:00,1877\n"
               "1.47,Active Import Interval (kW),27-10-2024 01:30,1877\n0.53,Active Import Interval (kW),27-10-2024 01:30,1877\n"
               "0.25,Active Export Interval (kW),27-10-2024 00:30,1877\n0.9,Active Import Interval (kW),27-10-2024 00:30,1877\n")
    item = S.irish_item(home)
    it = by_name(item)
    assert item["id"] == "mprn1877" and item["start"] == CC.seconds("2024-10-27 00:30")
    np.testing.assert_allclose(it["import"][1], [0.9, np.nan, 1.0, 0.542], rtol=1e-6)         # the repeated half-hour: averaged
    np.testing.assert_allclose(it["export"][1], [0.25, np.nan, np.nan, 0.0])
    assert it["import"][2:] == ("kW", "target") and it["export"][3] == "past"


def test_spanish_profiles_are_read_from_the_packed_archive(tmp_path):
    import tarfile
    import pyarrow as pa
    text = ("timestamp,flag,ISO_year,ISO_week,weekday,hour,cons,self,gen,exp,imp,src,q1,q2,q3,q4\n"
            "2022/05/30 01:00:00,1,2022,22,1,1,15.0,,,,15.0,P5D,,,,\n2022/05/30 02:00:00,1,2022,22,1,2,16.0,,,0.5,16.0,P5D,,,,\n"
            "2022/05/30 04:00:00,1,2022,22,1,4,17.0,,,,17.0,P5D,,,,\n").encode()
    plain = io.BytesIO()
    with tarfile.open(fileobj=plain, mode="w") as tar:
        for name in ("profiles/00001.csv", "profiles/00002.csv"):
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text))
    with pa.OSFile(str(tmp_path / "profiles_part01.tar.zst"), "wb") as raw, pa.CompressedOutputStream(raw, "zstd") as packed:
        packed.write(plain.getvalue())
    files = list(S.zstd_tar(tmp_path / "profiles_part01.tar.zst"))
    assert [n for n, _ in files] == ["profiles/00001.csv", "profiles/00002.csv"] and files[0][1] == text
    item = S.goiener_item("00001", pd.read_csv(io.BytesIO(files[0][1]), usecols=["timestamp", "cons", "gen", "exp"]))
    it = by_name(item)
    assert item["start"] == CC.seconds("2022-05-30 01:00") and it["consumption"][3] == "target"
    np.testing.assert_allclose(it["consumption"][1], [15, 16, np.nan, 17])
    np.testing.assert_allclose(it["export"][1], [np.nan, 0.5, np.nan, np.nan])


def test_the_swiss_sample_is_fixed_and_only_its_meters_are_kept():
    months, pairs = S.ckw_sample()
    assert (months, pairs) == S.ckw_sample() and len(months) == S.CKW_MONTHS and len(set(pairs)) == S.CKW_SHARE
    assert S.CKW_SPAN[0] <= months[0] and months[-1] <= S.CKW_SPAN[1]
    stamp = lambda m: int(m[:4]) * 12 + int(m[4:])
    assert [stamp(b) - stamp(a) for a, b in zip(months, months[1:])] == [1] * (len(months) - 1)       # consecutive
    first = CC.seconds("2021-01-01")
    one = csv("id,timestamp,value_kwh\n0409ec9d6f212abb33ce00f5790b1b09,2021-01-01T02:00:00.000Z,0.517\n"
              "704b071c216872a67b097232b1525e7d,2021-01-01T00:15:00.000Z,0.287\n0409ec9d6f212abb33ce00f5790b1b09,2021-01-01T00:00:00.000Z,0.048\n")
    two = csv("id,timestamp,value_kwh\n0409ec9d6f212abb33ce00f5790b1b09,2021-01-01T00:30:00.000Z,0.05\n"
              "ffffec9d6f212abb33ce00f5790b1b09,2021-01-01T00:30:00.000Z,9.0\n0409ec9d6f212abb33ce00f5790b1b09,2021-03-01T00:30:00.000Z,7.0\n")
    grids = {}
    S.ckw_fill(grids, one, ("04", "aa"), first, 12)
    S.ckw_fill(grids, two, ("04", "aa"), first, 12)
    S.ckw_fill(grids, two.iloc[1:2], ("04", "aa"), first, 12)                  # a chunk with none of the sample
    assert list(grids) == ["0409ec9d6f212abb33ce00f5790b1b09"]                # the two other meters are not of the sample
    np.testing.assert_allclose(grids["0409ec9d6f212abb33ce00f5790b1b09"][:9], [0.048, np.nan, 0.05] + [np.nan] * 5 + [0.517], rtol=1e-6)


# ---------------------------------------------------------------- a trial behind a 7z archive
def seven(path: Path, data: bytes, header=None) -> Path:
    """A 7z archive of one file under one LZMA coder, written by hand as the source's is."""
    number = lambda v: bytes([v]) if v < 0x80 else bytes([0x80 | (v >> 8), v & 0xFF])
    props = bytes([3 + 9 * (0 + 5 * 2)]) + struct.pack("<I", 1 << 16)
    packed = lzma.compress(data, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA1, "dict_size": 1 << 16, "lc": 3, "lp": 0, "pb": 2}])
    head = header or (b"\x01\x04\x06" + number(0) + number(1) + b"\x09" + number(len(packed)) + b"\x00" + b"\x07\x0b" + number(1) + b"\x00"
                      + number(1) + b"\x23\x03\x01\x01" + number(5) + props + b"\x0c" + number(len(data)) + b"\x00\x00\x05\x01")
    path.write_bytes(b"7z\xbc\xaf\x27\x1c\x00\x03" + b"\x00" * 4 + struct.pack("<QQ", len(packed), len(head)) + b"\x00" * 4 + packed + head)
    return path


READINGS_HEAD = "CUSTOMER_ID,READING_DATETIME, CALENDAR_KEY, EVENT_KEY, GENERAL_SUPPLY_KWH, CONTROLLED_LOAD_KWH, GROSS_GENERATION_KWH, NET_GENERATION_KWH, OTHER_KWH\n"


def test_the_trial_readings_are_read_through_the_archive(tmp_path):
    rows = ["10006414,2013-02-26 13:00:00,233632,0,.141,0,0,0,0", "10006414,2013-02-26 13:30:00,233635,1000243,.088,.5,0,0,0",
            "10006414,2013-02-26 14:00:00,233638,1000243,.078,0,0,0,0", "10006414,2013-02-26 15:00:00,233641,0,.151,0,0,0,0",
            "10006486,2013-02-26 13:30:00,265588,1000242,0,0,0,0,0", "10006486,2013-02-26 14:00:00,265591,0,.096,0,.2,0,0"]
    data = (READINGS_HEAD + "\n".join(rows) + "\n").encode()
    with S.seven_zip(seven(tmp_path / "readings.7z", data), block=64) as stream:
        assert stream.read() == data
    events = {1000243: "DPP", 1000242: "DPR"}
    households = csv("CUSTOMER_KEY,TRIAL_CUSTOMER_TYPE,CONTROL_GROUP_FLAG,TARIFF_PRODUCT_CD,OPERATION_START_DATE,OPERATION_FINISH_DATE\n"
                     "10006414,Retail,N,EA-DPP,26-Feb-13,26-Feb-13\n10006486,Retail,N,EA-STOU,,\n8459115,Retail,N,,,\n")
    tariffs = S.sgsc_tariffs(households)
    assert tariffs == {10006414: ("EA-DPP", CC.seconds("2013-02-26"), CC.seconds("2013-02-27"))}
    with S.seven_zip(tmp_path / "readings.7z") as stream:
        items = list(S.sgsc_items(pd.read_csv(stream, chunksize=2, skipinitialspace=True), events, tariffs))   # a customer over three chunks
    assert [i["id"] for i in items] == ["customer10006414", "customer10006486"]
    it = by_name(items[0])
    np.testing.assert_allclose(it["general_supply"][1], [0.141, 0.088, 0.078, np.nan, 0.151], rtol=1e-6)
    np.testing.assert_allclose(it["peak_event_dpp"][1], [0, 1, 1, np.nan, 0])
    np.testing.assert_allclose(it["peak_event_dpr"][1], [0, 0, 0, np.nan, 0])
    np.testing.assert_allclose(it["tariff_EA-DPP"][1], [1, 1, 1, 1, 1])
    assert it["general_supply"][3] == it["controlled_load"][3] == "target" and it["gross_generation"][3] == "past"
    assert it["peak_event_dpp"][3] == it["tariff_EA-DPP"][3] == "known"
    other = by_name(items[1])
    np.testing.assert_allclose(other["peak_event_dpr"][1], [1, 0])
    assert not [n for n in other if n.startswith("tariff_")]                   # no dates of operation: no tariff channel
    back = [csv(READINGS_HEAD + rows[0]), csv(READINGS_HEAD + rows[4]), csv(READINGS_HEAD + rows[1])]
    with pytest.raises(ValueError, match="comes back"):
        list(S.sgsc_items(iter(back), events, tariffs))
    with pytest.raises(NotImplementedError, match="layout"):                 # a packed header, several files: not read, said so
        S.seven_zip(seven(tmp_path / "other.7z", data, header=b"\x17\x06\x00\x01\x09\x10\x00"))
    with pytest.raises(ValueError, match="not a 7z"):
        (tmp_path / "plain.7z").write_bytes(b"CUSTOMER_ID" * 8)
        S.seven_zip(tmp_path / "plain.7z")


def test_heat_registers_become_what_each_hour_used():
    meter = csv("customer_id,meter_id,time_rounded,energy_heat_kwh,volume_flow_m3,inlet_flow_energy_m3xC,back_flow_energy_m3xC\n"
                "2226,1,2018-01-02T23:00:00Z,3039.0,65.97,4933.7,2248.8\n2226,1,2018-01-03T00:00:00Z,3042.9,66.05,4939.8,2251.9\n"
                "2226,1,2018-01-03T01:00:00Z,3046.7,66.14,4945.6,2254.8\n2226,1,2018-01-03T02:00:00Z,12.0,0.5,10.0,5.0\n"
                "2226,1,2018-01-03T03:00:00Z,14.5,0.6,16.0,8.0\n")
    item = S.heat_item(meter)
    it = by_name(item)
    assert item["id"] == "meter1" and item["start"] == CC.seconds("2018-01-03 00:00")
    np.testing.assert_allclose(it["heat_energy"][1], [3.9, 3.8, np.nan, 2.5], rtol=1e-3)      # the meter was replaced: a hole
    assert it["heat_energy"][2:] == ("kWh", "target") and it["volume"][3] == "past"


def test_a_charging_zone_carries_its_prices_and_the_weather():
    wide = lambda rows: csv("time,102,104\n" + "\n".join(rows))
    tables = {"occupancy": wide(["2022-09-01 00:00:00,17.0,1.0", "2022-09-01 01:00:00,16.0,1.0", "2022-09-01 03:00:00,12.0,2.0"]),
              "duration": wide(["2022-09-01 00:00:00,8.83,1.58", "2022-09-01 01:00:00,8.16,1.33"]),
              "volume": wide(["2022-09-01 00:00:00,56.29,11.08", "2022-09-01 01:00:00,50.45,9.33"]),
              "e_price": wide(["2022-09-01 00:00:00,0.924,0.923", "2022-09-01 01:00:00,0.924,0.923", "2022-09-01 03:00:00,1.2,1.1"]),
              "s_price": wide(["2022-09-01 00:00:00,0.856,0.76", "2022-09-01 01:00:00,0.856,0.76", "2022-09-01 03:00:00,0.8,0.7"])}
    weather = csv("time,T,P0,P,U,nRAIN,Td\n2022/9/1 0:00,27.3,750.6,756.1,87,0,24.9\n2022/9/1 1:00,27.1,750.6,756.1,88,0.5,24.9\n"
                  "2022/9/1 2:00,26.9,750.6,756.1,89,0,24.9\n")
    items = list(S.urbanev_items(tables, weather))
    assert [i["id"] for i in items] == ["zone102", "zone104"] and items[0]["start"] == CC.seconds("2022-09-01")
    it = by_name(items[1])
    np.testing.assert_allclose(it["occupancy"][1], [1, 1, np.nan, 2])
    np.testing.assert_allclose(it["electricity_price"][1], [0.923, 0.923, np.nan, 1.1], rtol=1e-6)
    np.testing.assert_allclose(it["volume"][1], [11.08, 9.33, np.nan, np.nan], rtol=1e-6)
    np.testing.assert_allclose(it["precipitation"][1], [0, 0.5, 0, np.nan])
    assert [it[n][3] for n in ("occupancy", "duration", "volume")] == ["target"] * 3
    assert [it[n][3] for n in ("electricity_price", "service_price", "temperature", "humidity")] == ["known"] * 4
    with pytest.raises(ValueError, match="weather table covers"):
        list(S.urbanev_items(tables, weather.iloc[:1]))


def test_a_grid_point_has_forecasts_known_and_measurements_past():
    stamps = pd.date_range("2024-01-01", periods=6, freq="15min", tz="UTC")
    load = pd.DataFrame({"timestamp": stamps, "load": [790000.0, 790000.0, np.nan, 800000.0, 810000.0, 820000.0], "available_at": stamps})
    weather = lambda shift: pd.DataFrame({c: np.arange(8, dtype=np.float32) + shift for c, _, _ in S.LIANDER_WEATHER},
                                         index=pd.date_range("2024-01-01", periods=8, freq="15min", tz="UTC").rename("timestamp"))
    measured = weather(100).drop(columns="wind_speed_80m")
    price = pd.DataFrame({"timestamp": stamps, "available_at": stamps, "EPEX_NL": [0.01, 0.01, 0.01, 0.01, 13.62, 13.62]})
    item = S.liander_item("mv_feeder/OS Edam", load, weather(0), measured, price)
    it = by_name(item)
    assert item["start"] == CC.seconds("2024-01-01") and len(item["channels"]) == 1 + 11 + 1 + 10
    assert it["load"][2:] == ("W", "target") and np.isnan(it["load"][1][2])
    np.testing.assert_allclose(it["forecast_temperature"][1], np.arange(6))
    np.testing.assert_allclose(it["measured_temperature"][1], np.arange(6) + 100)
    np.testing.assert_allclose(it["day_ahead_price"][1][3:5], [0.01, 13.62])
    roles = {n: c[3] for n, c in it.items()}
    assert {r for n, r in roles.items() if n.startswith("forecast_")} == {"known"} and roles["day_ahead_price"] == "known"
    assert {r for n, r in roles.items() if n.startswith("measured_")} == {"past"}
    assert "forecast_wind_speed_80m" in it and "measured_wind_speed_80m" not in it and not [n for n in it if "profile" in n]
    with pytest.raises(ValueError, match="less than half"):
        S.liander_item("x", load, weather(0), measured, price.assign(timestamp=stamps + pd.Timedelta(days=400)))


def test_grid_points_are_paired_with_their_weather_files():
    paths = ["EPEX.parquet", "profiles.parquet", "README.md"]
    for folder in ("load_measurements", "weather_measurements", "weather_forecasts", "weather_forecasts_versioned"):
        paths += [f"{folder}/mv_feeder/OS Edam.parquet", f"{folder}/solar_park/Within 10 kilometers of Westwoud_normalized.parquet"]
    paths += ["load_measurements/transformer/RS Roodwilligen (Duiven).parquet", "weather_measurements/transformer/RS Roodwilligen (Duiven).parquet",
              "weather_forecasts/transformer/RS Roodwillingen (Duiven).parquet",             # the repository's own spelling
              "load_measurements/transformer/OS Ede.parquet", "weather_forecasts/transformer/OS Ede.parquet"]
    points = S.liander_files(paths)
    assert [p[0] for p in points] == ["mv_feeder/OS Edam", "solar_park/Within 10 kilometers of Westwoud_normalized", "transformer/RS Roodwilligen (Duiven)"]
    assert points[2][1:] == ("load_measurements/transformer/RS Roodwilligen (Duiven).parquet",
                             "weather_forecasts/transformer/RS Roodwillingen (Duiven).parquet",
                             "weather_measurements/transformer/RS Roodwilligen (Duiven).parquet")
    assert not [p for p in points if "OS Ede" in p[0] and "Edam" not in p[0]]           # no measured weather: left out, not borrowed
    assert not [f for p in points for f in p if "versioned" in f or "profiles" in f]


# ---------------------------------------------------------------- smaller sets
def test_a_drammen_building_reads_its_own_header():
    text = ("Header_line;22\nlocation;Drammen - Norway\nyear_of_construction;1989\nfloor_area;437\nnumber_of_users;60\nbuilding_category;Kdg\n"
            "notes;High ventilation loads for the past years due to radon issues.\ncentral_heating_system;0\ndhw_heat_source;HWH\nsh_heat_source;EFH\n"
            "ventilation_heat_source;EHB\nventilation_types;CAV_fxd\nnight_setback;0\nlighting_control;0\ntimestamp_format;%Y-%m-%dT%H:%M:%S%z;;;;;\n"
            "time_zone;Etc/Gmt-1;;;;;\nbuilding_id;6396;;;;;\n\n;Weather variable;Weather variable;Weather variable;Weather variable;Electricity import\n"
            ";C;W/m2;m/s;deg;Wh\n;Temperature Outdoor;Global Solar Horizontal Radiation;Wind_speed;Wind_dir;Electricity imported \n"
            "TimeStamp;Tout;SolGlob;WindSpd;WindDir;ElImp\n2018-01-01T00:00:00+0100;-3.3;0.0;1.47;60.14;17000.0\n"
            "2018-01-01T01:00:00+0100;-3.2;0.0;1.37;57.72;14000.0\n2018-01-01T03:00:00+0100;0.47;57.93;0.46;45.25;\n")
    item = S.drammen_item(text)
    it = by_name(item)
    assert item["id"] == "building6396" and item["start"] == CC.seconds("2018-01-01 00:00")     # the local clock is kept
    assert list(it) == ["Tout", "SolGlob", "WindSpd", "WindDir", "ElImp"]
    np.testing.assert_allclose(it["ElImp"][1], [17000, 14000, np.nan, np.nan])
    np.testing.assert_allclose(it["Tout"][1], [-3.3, -3.2, np.nan, 0.47], rtol=1e-6)
    assert it["ElImp"][2:] == ("Wh", "target") and it["Tout"][2:] == ("C", "known") and it["SolGlob"][3] == "known"


def test_plants_areas_and_households_of_the_smaller_sets():
    plants = csv("Time stamp;LG 1;LG 2\n30.10.2016 02:15:00;39;332.16\n30.10.2016 02:30:00;41;321.36\n30.10.2016 03:00:00;40;300\n"
                 "30.10.2016 02:15:00 b;28;344.4\n", sep=";")
    items = list(S.industry_items(plants, 2016))
    assert [i["id"] for i in items] == ["plant2016_01", "plant2016_02"] and items[0]["start"] == CC.seconds("2016-10-30 02:15")
    np.testing.assert_allclose(items[1]["channels"][0][1], [338.28, 321.36, np.nan, 300], rtol=1e-6)        # the repeated quarter-hour
    assert items[0]["channels"][0][2:] == ("kW", "target")
    area = S.dma_item("dma_a", csv(",cons\n2016-01-01 00:00:00+00:00,3185.14\n2016-01-01 01:00:00+00:00,3612.98\n"),
                      csv(",contributing_meters\n2016-01-01 00:00:00+00:00,1080\n2016-01-01 01:00:00+00:00,1081\n"))
    assert area["start"] == CC.seconds("2016-01-01") and [c[3] for c in area["channels"]] == ["target", "past"]
    np.testing.assert_allclose(area["channels"][1][1], [1080, 1081])
    demand = csv("ID,Date,Hour,Demand_kWh\n18,2020-10-01,2,0.804\n18,2020-10-01,1,0.893\n18,2020-10-01,4,0.335\n19,2020-10-01,1,2.0\n77,2020-10-01,1,5.0\n")
    prices = csv('"Price_area","Date","Hour","Price_NOK_MWh","Price_NOK_kWh"\n"NO1",2020-10-01,1,265.8,0.27\n"NO1",2020-10-01,2,245.5,0.25\n'
                 '"NO1",2020-10-01,3,234.18,0.23\n"NO3",2020-10-01,1,100.0,0.10\n')
    areas = csv("Price_area,Date,Hour,Demand_MWh,Meter_count,Demand_kWh_avg\nNO1,2020-10-01,1,837,1027309,0.81\nNO1,2020-10-01,2,733,1027309,0.71\n")
    items = list(S.crisis_items(demand, prices, {18: "NO1", 19: "NO3"}, areas))
    assert [i["id"] for i in items] == ["area_NO1", "household18", "household19"]       # household 77 has no price area: left out
    home = by_name(items[1])
    assert items[1]["start"] == CC.seconds("2020-10-01 00:00")                            # hour 1 is the first of the day
    np.testing.assert_allclose(home["demand"][1], [0.893, 0.804, np.nan, 0.335], rtol=1e-6)
    np.testing.assert_allclose(home["spot_price"][1], [0.27, 0.25, 0.23, np.nan], rtol=1e-6)
    assert home["demand"][3] == "target" and home["spot_price"][3] == "known"
    np.testing.assert_allclose(by_name(items[2])["spot_price"][1], [0.10], rtol=1e-6)
    assert [c[3] for c in items[0]["channels"]] == ["target", "past", "known"]


# ---------------------------------------------------------------- the family as a whole
def test_the_runner_finds_the_site_collectors_and_no_test_set_is_named():
    assert set(S.FETCHERS) <= set(RUN.FETCHERS) and len(S.FETCHERS) >= 15
    assert all((f.__doc__ or "").strip() for f in S.FETCHERS.values())
    source = (SCRIPTS / "collect_sites.py").read_text().lower()
    for forbidden in ("electricityloaddiagrams", "ld2011", "sdwpf", "kdd", "alabama", "solar-power-data-for-integration",
                      "renewable-energy-and-weather-conditions", "2023-solar-data-prize"):
        assert forbidden not in source
    assert set(S.PVDAQ_HELD) == {2105, 2107, 9068} and set(S.BDG2_HELD) == {"Bear", "Fox", "Panther", "Rat", "Bull", "Cockatoo", "Hog"}


def test_items_of_a_collector_are_written_with_their_roles(tmp_path):
    hours = pd.date_range("2016-01-01", periods=48, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    rng = np.random.default_rng(0)
    readings = pd.DataFrame({"timestamp": hours, "Bobcat_education_Dylan": rng.gamma(2.0, size=48), "Bobcat_office_Justine": np.zeros(48)})
    weather = csv(WEATHER_HEAD + "\n".join(f"{h},Bobcat,{5 + k % 7},4.0,{k % 5},0.0,,1010.0,90.0,2.0" for k, h in enumerate(hours)))
    entry = CC.emit_items(tmp_path, "bdg2_sites_H", S.bdg2_items("electricity", readings, weather, held=False), "H", "buildings",
                          "CC-BY-4.0", "https://zenodo.org/records/3887306")
    assert entry["n_items"] == 2 and entry["channels"] == {"dew_point": "known", "electricity": "target", "temperature": "known"}
    assert entry["dropped"]["electricity"] == 1                                # the meter that never moved
