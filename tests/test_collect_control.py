"""
collect_control: the parsers of the control family, each on a few hand-made rows that carry
the real columns of its source (header lines copied from the files).
"""

import base64
import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import collect_common as CC  # noqa: E402
import collect_control as K  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402


def csv(text: str, **how) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text.strip() + "\n"), **how)


def named(item) -> dict:
    return {c[0]: c for c in item["channels"]}


# ---------------------------------------------------------------- the grid tools
def test_rows_meet_on_a_grid_and_intervals_cover_their_steps():
    at = np.array([0, 0, 2, 5, -1])
    np.testing.assert_allclose(K.steps_mean(at, [1.0, 3.0, np.nan, 7.0, 9.0], 4), [2.0, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(K.steps_sum(at, [1.0, 3.0, np.nan, 7.0, 9.0], 4), [4.0, 0.0, 0.0, 0.0])
    two = K.steps_mean(np.array([1, 1]), np.array([[1.0, np.nan], [3.0, np.nan]]), 2)
    assert two.shape == (2, 2) and two[1, 0] == 2.0 and np.isnan(two[1, 1]) and np.isnan(two[0, 0])
    # [30, 150) covers half of minute 0, all of minute 1, half of minute 2; [170, 175) five seconds of minute 2
    np.testing.assert_allclose(K.coverage([30, 170], [150, 175], 60, 4), [0.5, 1.0, 0.5 + 5 / 60, 0.0], atol=1e-6)
    # an end without start, a start opened twice (the last one counts), a start never closed
    a, b = K.paired([10, 20, 50, 90], [5, 30, 60])
    assert a.tolist() == [20, 50] and b.tolist() == [30, 60]
    assert K.paired([], [3.0])[0].size == 0


# ---------------------------------------------------------------- Mars Express
def test_mars_express_year_becomes_one_item_with_its_plans():
    t0 = 1219363200                                          # 2008-08-22 00:00:00
    ms = lambda s: (t0 + s) * 1000
    power = csv(f"""
ut_ms,NPWD2372,NPWD2401
{ms(9) + 542},0.001821,0.00147389
{ms(41) + 537},0.0021852,0.00176867
{ms(73) + 542},0.0021852,0.00147389
{ms(190)},0.5,0.25
""")                                                         # minute 2 has no measurement
    saaf = csv(f"ut_ms,sa,sx,sy,sz\n{ms(13)},0.32,14.55,90.32,104.55\n{ms(35)},0.34,14.56,90.34,104.55")
    ltdata = csv(f"""
ut_ms,sunmars_km,earthmars_km,sunmarsearthangle_deg,solarconstantmars,eclipseduration_min,occultationduration_min
{ms(0)},241938908.363002,355756044.048925,19.5650758165222,522.263999026823,4.16666666666667,27.4
""")
    ftl = csv(f"""
utb_ms,ute_ms,type,flagcomms
{ms(0)},{ms(90)},"EARTH","FALSE"
{ms(90)},{ms(240)},"SLEW","TRUE"
""")
    evtf = csv(f"""
ut_ms,description
{ms(60)},"MAR_PENUMBRA_START"
{ms(75)},"MAR_UMBRA_START"
{ms(150)},"MAR_UMBRA_END"
{ms(100)},"OCC_MARS_START_/_RA_196.35_/_DE_-04.46_/_OMP_(113.54,064.15)_/_SZA_088"
{ms(130)},"OCC_MARS_END_/_RA_196.35_/_DE_-04.46_/_OMP_(113.54,064.15)_/_SZA_088"
{ms(20)},"OCC_MARS_200KM_START_/_RA_196.35_/_DE_-04.46_/_OMP_(114.82,064.41)_/_SZA_088"
{ms(10)},"800_KM_DESCEND"
""")
    dmop = csv(f"""
ut_ms,subsystem
{ms(11)},"ATTTF030A"
{ms(14)},"ATTTF310B"
{ms(130)},"AMMMF40A0"
{ms(131)},"MAPO.0000010705"
""")
    (item,) = K.mex_items("2008-08-22_2010-07-10", power, saaf, ltdata, ftl, evtf, dmop, 60)
    c = named(item)
    assert item["id"] == "mex_2008-08-22_2010-07-10" and item["start"] == t0 and len(c["NPWD2372"][1]) == 4
    np.testing.assert_allclose(c["NPWD2372"][1], [(0.001821 + 0.0021852) / 2, 0.0021852, np.nan, 0.5], rtol=1e-6)
    assert c["NPWD2401"][3] == "target"
    np.testing.assert_allclose(c["solar_angle_sa"][1][0], 0.33, rtol=1e-6)
    assert np.isnan(c["solar_angle_sa"][1][1]) and c["solar_angle_sa"][3] == K.MEX_ANGLE_ROLE == ""
    np.testing.assert_allclose(c["solar_constant"][1], 522.264, rtol=1e-6)        # the day's figure, held
    np.testing.assert_allclose(c["pointing_EARTH"][1], [1.0, 0.5, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(c["pointing_SLEW"][1], [0.0, 0.5, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(c["communications"][1], c["pointing_SLEW"][1])
    np.testing.assert_allclose(c["umbra"][1], [0.0, 0.75, 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(c["occultation"][1], [0.0, 1 / 3, 1 / 6, 0.0], atol=1e-6)   # not the 200 km event
    assert not c["penumbra"][1].any() and not c["below_800km"][1].any()          # never closed: no interval
    assert c["dmop_ATTT"][1].tolist() == [2, 0, 0, 0] and c["dmop_AMMM"][1].tolist() == [0, 0, 1, 0]
    assert "dmop_MAPO" not in c                                                   # an orbit mark, not a command
    assert {c[k][3] for k in ("pointing_EARTH", "umbra", "dmop_ATTT", "sun_mars_distance")} == {"known"}
    (hour,) = K.mex_items("y", power, saaf, ltdata, ftl, evtf, dmop, 3600)
    assert len(named(hour)["NPWD2372"][1]) == 1 and named(hour)["dmop_ATTT"][1].tolist() == [2]


# ---------------------------------------------------------------- ESA Anomaly Dataset
# ESA-Mission2/telecommands/telecommand_71.zip as it sits in the archive (705 bytes): a zip of
# one pickle (protocol 5) of a pandas frame, column "telecommand_71" (uint8), index "datetime".
TELECOMMAND_71 = """
UEsDBBQAAAAIAAB2fFj/YhZwQwIAAOMDAAAOAAAAdGVsZWNvbW1hbmRfNzGNU09v0zAUb7IWBmxjFLFxGNyQipCijQscQKNrhcSiBYHEjcly
EreJ6qTBcbRVYtJQ1W6VfOPBZ4FvsiufBJ7ddm0HB3JI3Re/n39/nk8r3y6WSuZRdzKahjR3gq5gTkvQhIG60aSSvjbrr/D4C5xATZVJ0hag
Hs5vj1PJREp57iQ0pW0mclAre7wbdA7G/7FdbUw6CI/9fNYC6jYp0iwOOpwRX/fozdW0SLLeGB2XTMQBqFukJbqJX7RaBrH23R5zL1kWqIrp
wN9Q9jLNV9nFDozOz+A91NwlZX0Gz/P2f+NjXm5Jgu9arj0EZTVA4ja17Bcxl3GKpCo5jwMN45Zwk6VRXFu/B3CILtxflB+yY5Y7Ps3RtJsk
ZUfkja5he/RIVaZrY1+IloK6N6cvKfBMKgRF9itEsKCb5lIUgdTt6+o6HmQ+ai4DaFg+jDUhrQFEVWW/fT7TGW0sqtxFlaNDUGuScUROMKCQ
PNsBinVVTnW0XjHU4h/8SxKyZTJOGDpSNbqak8Klvldq9WoNdUZP1N2FvI0ERNkiJOsdzxL3mnX9ZY8GHRbq1LbmaYy75llcHlafeLL/4+OH
VU+r11YczKwoK+vF1ciRWcPGeLV3riVhiLn7kRNta2ejp1Nf7cFfYNG7/4EaNdZLvL9Z3+2vnf6qXfxk/TVdPsF5wtlln8DLz/DAl2p5KgmM
+cwkUCY4unjr9IhMbyBJmKRmZjDECpUS7xbCXSMtTttmuUk57x7lJCwyHFmEJZz6DC/WeV74zh9QSwECFAAUAAAACAAAdnxY/2IWcEMCAADj
AwAADgAAAAAAAAAAAAAAgAEAAAAAdGVsZWNvbW1hbmRfNzFQSwUGAAAAAAEAAQA8AAAAbwIAAAAA
"""
# ESA-Mission2/channels.csv, as `unzip -p` prints it (Python cannot: the member is Deflate64).
ESA_M2_CHANNELS = """
Channel,Subsystem,Physical Unit,Group,Target,Categorical
channel_1,subsystem_1,physical_unit_7,7,NO,NO
channel_4,subsystem_4,,21,NO,YES
channel_9,subsystem_1,physical_unit_1,10,YES,NO
channel_47,subsystem_1,,4,NO,YES
channel_48,subsystem_1,,16,NO,NO
channel_60,subsystem_5,,15,NO,YES
channel_61,subsystem_5,physical_unit_7,17,NO,NO
"""


def test_a_pickled_frame_is_read_without_running_what_it_names():
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(TELECOMMAND_71))) as z:
        seconds, values = K.pickled_series(z.read("telecommand_71"))
    assert values.tolist() == [1, 1] and values.dtype == np.uint8
    assert [str(pd.Timestamp(s, unit="s").round("ms")) for s in seconds] == ["2003-02-20 13:51:27.280000",
                                                                            "2003-02-21 01:36:27.350000"]
    # a frame pickled today reads the same way (its labels as Python strings, as in the files:
    # pandas 3 would write them through pyarrow, which the reader refuses)
    stamps = pd.DatetimeIndex(["2000-01-01 00:06:45.177", "2000-01-01 00:21:45.177", "2000-01-01 00:36:45.180"], name="datetime")
    labels = lambda *names: pd.Index(names, dtype=object)
    frame = pd.DataFrame(np.array([[0.47349381], [0.5], [0.25]], dtype=np.float32), index=stamps, columns=labels("channel_63"))
    seconds, values = K.pickled_series(pickle.dumps(frame, protocol=5))
    np.testing.assert_allclose(seconds - K.ESA_T0, [405.177, 1305.177, 2205.18], atol=1e-6)
    np.testing.assert_allclose(values, [0.47349381, 0.5, 0.25], rtol=1e-6)
    # anything that is not a frame is refused before it runs
    with pytest.raises(pickle.UnpicklingError, match="not part of a pickled frame"):
        K.pickled_series(pickle.dumps(print))
    with pytest.raises(ValueError, match="not one column"):
        K.pickled_series(pickle.dumps(pd.DataFrame([[1.0, 2.0]], index=stamps[:1], columns=labels("a", "b"))))


def test_esa_channels_go_on_the_grid_of_their_rate_with_the_commands_executed():
    table = csv(ESA_M2_CHANNELS)
    number = table["Channel"].str.split("_").str[1].astype(int)
    assert set(number[table["Categorical"] == "YES"]) <= K.ESA_CATEGORICAL[2]
    assert not set(number[table["Categorical"] == "NO"]) & K.ESA_CATEGORICAL[2]
    assert [n in K.ESA_TARGETS[2] for n in number] == (table["Target"] == "YES").tolist()
    assert len(K.ESA_TARGETS[1]) == 58 and len(K.ESA_TARGETS[2]) == 47         # the counts of channels.csv
    assert K.rate_step(np.arange(0, 3000, 30.0)) == 60 and K.rate_step(np.arange(0, 9000, 90.0)) == 300
    assert K.rate_step(np.arange(0, 90000, 900.0)) == 900 and K.rate_step(np.arange(0, 6e6, 64800.0)) is None
    assert K.rate_step(np.array([0.0, 30.0])) is None
    year = K.ESA_CHUNK // 900
    fast = np.arange(year + 10, dtype=np.float32)
    telemetry = {"channel_9": (fast, "target"), "channel_1": (fast[:50] * 2, "past")}
    commands = {"telecommand_1": np.array([0.0, 100.0, 950.0, (year + 3) * 900.0, 1e12]),
                "telecommands_priority_2": np.array([10.0])}
    first, second = K.esa_items(2, telemetry, commands, 900)
    assert [first["id"], second["id"]] == ["mission2_part00", "mission2_part01"] and first["start"] is None
    a, b = named(first), named(second)
    assert len(a["channel_9"][1]) == year and len(b["channel_9"][1]) == 10 and a["channel_9"][3] == "target"
    assert a["channel_1"][3] == "past" and np.isnan(a["channel_1"][1][50:]).all() and np.isnan(b["channel_1"][1]).all()
    assert a["telecommand_1"][1][:3].tolist() == [2, 1, 0] and a["telecommand_1"][3] == "action"
    assert b["telecommand_1"][1].tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0] and a["telecommands_priority_2"][1][0] == 1


# ---------------------------------------------------------------- Causal Chambers
def test_chamber_measurements_become_seconds_with_the_roles_of_the_published_graph():
    # wt_changepoints_v1/load_in_seed_9.csv, its header and columns cut to those used here
    frame = csv("""
timestamp,config,counter,flag,intervention,hatch,pot_1,v_1,load_in,load_out,current_in,rpm_in,pressure_downwind,pressure_ambient,mic
21403.74833905,standard,0.0,0.0,1.0,0.0,0.0,5.0,0.01,0.0,298.625,284.48,96016.13,96017.69,202.875
21403.899886812,standard,1.0,0.0,0.0,0.0,0.0,5.0,0.01,0.0,294.625,283.63,96016.50,96017.69,219.25
21404.80,standard,2.0,0.0,1.0,0.0,0.0,-9999.0,0.50,0.0,310.0,900.0,96020.0,96017.0,300.0
21406.90,standard,3.0,0.0,0.0,0.0,0.0,5.0,0.50,0.0,311.0,1500.0,96030.0,96017.5,301.0
""")
    (item,) = K.chamber_items("wt_changepoints_v1_load_in_seed_9", frame)
    c = named(item)
    assert item["start"] is None and "counter" not in c and "flag" not in c and len(c["load_in"][1]) == 4
    np.testing.assert_allclose(c["load_in"][1], [0.01, 0.50, np.nan, 0.50], rtol=1e-6)
    np.testing.assert_allclose(c["rpm_in"][1], [(284.48 + 283.63) / 2, 900.0, np.nan, 1500.0], rtol=1e-6)
    assert np.isnan(c["v_1"][1][1]) and c["v_1"][1][0] == 5.0                    # -9999: the chamber's missing value
    assert {k: c[k][3] for k in ("load_in", "hatch", "v_1", "rpm_in", "mic", "pressure_ambient")} == {
        "load_in": "action", "hatch": "action", "v_1": "action", "rpm_in": "target", "mic": "target",
        "pressure_ambient": "past"}
    # the experiment whose actuators are drawn afresh at each measurement is not collected
    assert K.CHAMBER_SKIPPED == ("actuators_white",) and dict(K.CHAMBER_SETS["causal_chamber_light_S"])["lt_walks_v1"] == 2
    # a clock that starts again makes a second run
    again = pd.concat([frame, frame.assign(timestamp=frame["timestamp"] - 20000)])
    assert [i["id"] for i in K.chamber_items("x", again)] == ["x_run0", "x_run1"]


# ---------------------------------------------------------------- greenhouse challenge
def test_greenhouse_tables_meet_on_five_minutes_with_setpoints_as_actions():
    assert K.excel_seconds([43326.0, 43326.0034722222, 43326.0069444445]).tolist() == [
        CC.seconds("2018-08-14"), CC.seconds("2018-08-14 00:05"), CC.seconds("2018-08-14 00:10")]
    assert K.greenhouse_role("Tair") == ("degC", "target") and K.greenhouse_role("VentLee") == ("%", "action")
    assert K.greenhouse_role("Tout") == ("degC", "known") and K.greenhouse_role("EC_slab1") == ("dS/m", "past")
    for setpoint in ("co2_sp", "t_heat_vip", "HeatTemp_Vip_3", "CO2_Vip", "water_sup_intervals_sp_min"):
        assert K.greenhouse_role(setpoint) == ("", "action")
    assert K.greenhouse_role("GHtime") is None and K.greenhouse_role("%time") is None
    # first edition: AiCU/Greenhouse_climate.csv, AiCU/vip.csv (columns cut), meteo.csv
    climate = csv("""
AssimLight,BlackScr,CO2air,EnScr,GHtime,HumDef,PipeGrow,PipeLow,RHair,Tair,VentLee,Ventwind
NaN,NaN,NaN,NaN,43326,NaN,NaN,NaN,NaN,NaN,NaN,NaN
NaN,NaN,NaN,NaN,43326.0034722222,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0,0,437.999999631196,0,43326.0069444445,3.05000000234693,0,0,82.3999999932945,20.1000000067055,0,1.2
""")
    setpoints = csv("""
CO2_Vip,HeatTemp_Vip_1,HumDef_Vip,time
NaN,NaN,NaN,43326
NaN,NaN,NaN,43326.0034722222
400,10,0,43326.0069444445
""")
    weather = csv("""
time,AbsHumOut,Iglob,PARout,Pyrgeo,RadSum,Rain,Rhout,Tout,Winddir,Windsp
8/14/2018,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8/14/2018,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8/14/2018,13.3691893,0,0,-32.0000001,0,0,87.80000001,17.7,32,3.2
""")
    (item,) = K.greenhouse_items("2018_AiCU", K.greenhouse_2018_tables(climate, setpoints, weather))
    c = named(item)
    assert item["start"] == CC.seconds("2018-08-14") and len(c["Tair"][1]) == 3
    np.testing.assert_allclose(c["Tair"][1][2], 20.1)
    np.testing.assert_allclose(c["Tout"][1][2], 17.7)
    assert np.isnan(c["Tout"][1][:2]).all() and c["Tout"][3] == "known" and c["HeatTemp_Vip_1"][3] == "action"
    assert c["CO2air"][3] == "target" and c["PipeLow"][3] == "action" and c["CO2_Vip"][1][2] == 400
    with pytest.raises(ValueError, match="does not have the rows"):
        K.greenhouse_2018_tables(climate, setpoints, weather.iloc[:2])
    with pytest.raises(ValueError, match="does not have the rows"):
        K.greenhouse_2018_tables(climate, setpoints, weather.assign(time="8/15/2018"))
    # second edition: Reference/GreenhouseClimate.csv (columns cut) and Weather/Weather.csv, a row missing in one
    indoor = csv("""
%time,AssimLight,CO2air,Cum_irr,Tair,Tot_PAR,co2_dos,co2_sp,t_heat_vip,water_sup
43815.00000,   0,  472,  0.4, 20.9,    0,    NaN,  NaN, 21.0,  4.0
43815.00694,   0,  489,  0.5, 21.2,    0, 0.0004,  NaN, 21.0,  6.0
""", skipinitialspace=True)
    outdoor = csv("""
%time,AbsHumOut,Iglob,PARout,Pyrgeo,RadSum,Rain,Rhout,Tout,Winddir,Windsp
43815,6.22095442,0,0,-72,215,0,80.6,6.9,32,4.7
43815.00347,6.220954419,0,0,-73.0000002,0,0,80.59999999,6.9,32,4.7
43815.00694,6.205564502,0,0,-75.9999996,0,0,80.40000003,6.9,32,4.7
""")
    tables = [(K.excel_seconds(f.iloc[:, 0]), f.iloc[:, 1:]) for f in (indoor, outdoor)]
    (item,) = K.greenhouse_items("2019_Reference", tables)
    c = named(item)
    assert item["start"] == CC.seconds("2019-12-16") and np.isnan(c["Tair"][1][1]) and c["Tair"][1][2] == np.float32(21.2)
    assert c["Windsp"][1].tolist() == [np.float32(4.7)] * 3 and c["co2_dos"][3] == "target" and c["t_heat_vip"][3] == "action"


# ---------------------------------------------------------------- steering
def test_a_minute_of_steering_becomes_sixty_seconds():
    head = "vEgo,aEgo,steeringAngleDeg,steeringPressed,steer,steerFiltered,latActive,roll,t,latAccelSteeringAngle,latAccelDesired,latAccelLocalizer,epsFwVersion"
    row = lambda k, t: f"{26.0 + k},0.017,-0.5,{'True' if k == 3 else 'False'},{0.01 * k},0.0312,True,0.0423,{t},0.137,0.0961,0.185,b'\\xf1\\x00IK  MDPS R 1.00'"
    times = [f"{k / 10 - 5e-11:.14f}" if k else "0.0" for k in range(601)]      # 0.0, 0.09999999999990905, ... as in the files
    frame = csv("\n".join([head] + [row(k, t) for k, t in enumerate(times)]))
    (item,) = K.steering_items("GENESIS_G70_2018_00000", frame)
    c = named(item)
    assert len(c["steer"][1]) == 60 and item["start"] is None                  # the row of second 60 opens no step
    np.testing.assert_allclose(c["steer"][1][:2], [0.045, 0.145], rtol=1e-5)    # ten samples a second
    np.testing.assert_allclose(c["vEgo"][1][59], 26.0 + 594.5, rtol=1e-6)
    np.testing.assert_allclose(c["steeringPressed"][1][:2], [0.1, 0.0])
    np.testing.assert_allclose(c["latActive"][1], 1.0)
    assert [c[k][3] for k in ("steer", "steerFiltered", "latAccelDesired")] == ["action"] * 3
    assert [c[k][3] for k in ("latAccelSteeringAngle", "latAccelLocalizer", "vEgo", "roll")] == ["target", "target", "past", "past"]
    assert "epsFwVersion" not in c and "t" not in c
    # the synthetic platform of the repository is not a car and is never drawn
    assert K.steering_platforms(["data/TOYOTA_RAV4_2019.zip", "data/SYNTHETIC_V0.zip", "data/GENESIS_G70_2018.zip",
                                 "README.md"]) == ["GENESIS_G70_2018", "TOYOTA_RAV4_2019"]


# ---------------------------------------------------------------- VitalDB
def test_vital_tracks_meet_on_ten_seconds_and_settings_are_actions():
    import gzip
    for track in ("Orchestra/PPF20_RATE", "Orchestra/RFTN20_CT", "Orchestra/NEPI_RATE", "Primus/SET_FIO2",
                  "Primus/SET_TV_L", "Solar8000/VENT_SET_TV"):
        assert K.vital_role(track) == ("", "action")
    assert K.vital_role("Solar8000/HR") == ("/min", "target") and K.vital_role("Primus/MAC") == ("", "past")
    for track in ("Primus/SET_AGE", "Orchestra/PPF20_VOL", "Orchestra/PPF20_CE", "SNUADC/ECG_II", "Solar8000/NIBP_MBP",
                  "Primus/FLOW_O2"):
        assert K.vital_role(track) is None
    # the API's answer, as served: gzip of "Time,<track>" rows (the two line endings both occur)
    setting = K.vital_track(gzip.compress(b"Time,Primus/SET_FIO2\r\n5.244999885559082,100.0\r\n11.019000053405762,100.0\r\n16.69799995422363,40.0\r\n"))
    rate = K.vital_track(b"Time,Solar8000/HR\n1.818,88\n3.817,87\n5.818,88\n31.8,90\n")
    (item,) = K.vital_items(17, {"Solar8000/HR": rate, "Primus/SET_FIO2": setting, "BIS/BIS": (np.array([]), np.array([]))})
    c = named(item)
    assert item["id"] == "case17" and list(c) == ["Primus/SET_FIO2", "Solar8000/HR"] and len(c["Solar8000/HR"][1]) == 4
    np.testing.assert_allclose(c["Solar8000/HR"][1], [263 / 3, np.nan, np.nan, 90.0], rtol=1e-6)
    np.testing.assert_allclose(c["Primus/SET_FIO2"][1], [100.0, 70.0, np.nan, np.nan])
    assert c["Primus/SET_FIO2"][3] == "action" and c["Solar8000/HR"][2:] == ("/min", "target")
    assert list(K.vital_items(18, {})) == []


# ---------------------------------------------------------------- type 1 diabetes
def test_glucose_records_come_with_insulin_and_meals_as_actions():
    # HUPA0001P.csv
    hupa = csv("""
time;glucose;calories;heart_rate;steps;basal_rate;bolus_volume_delivered;carb_input
2018-06-13T18:40:00;332.0;6.359500050544739;82.32283464566929;34.0;0.0916666666666666;0.0;0.0
2018-06-13T18:45:00;326.0;7.72799998521805;83.74015748031496;0.0;0.0916666666666666;0.0;0.0
2018-06-13T18:55:00;330.0;4.749500036239624;80.5251798561151;0.0;0.0916666666666666;5.2;4.0
""", sep=";")
    (item,) = K.hupa_items("HUPA0001P", hupa)
    c = named(item)
    assert item["start"] == CC.seconds("2018-06-13 18:40") and np.isnan(c["glucose"][1][2]) and c["glucose"][1][3] == 330
    assert [c[k][3] for k in ("glucose", "basal_rate", "bolus_volume_delivered", "carb_input", "heart_rate")] == [
        "target", "action", "action", "action", "past"]
    # AZT1D "Subject 5.csv", then the other layout ("Subject 14.csv": another name for the glucose column)
    azt = csv("""
EventDateTime,DeviceMode,BolusType,Basal,CorrectionDelivered,TotalBolusInsulinDelivered,FoodDelivered,CarbSize,CGM
2023-12-12 00:04:00,,,,,,,,91
2023-12-12 00:09:00,,,0.8,,,,,88
2023-12-12 00:11:00,,Standard,0.9,0.5,2.5,2.0,30,85
2023-12-12 00:24:00,,,,,,,,80
""")
    (item,) = K.azt1d_items("Subject_5", azt)
    c = named(item)
    np.testing.assert_allclose(c["glucose"][1], [91, 86.5, np.nan, np.nan, 80])
    np.testing.assert_allclose(c["bolus"][1], [0, 2.5, np.nan, np.nan, 0])       # no row: unknown; a row and no dose: none
    np.testing.assert_allclose(c["carbohydrates"][1], [0, 30, np.nan, np.nan, 0])
    np.testing.assert_allclose(c["basal_rate"][1], [np.nan, 0.85, np.nan, np.nan, np.nan])
    assert c["bolus"][3] == c["basal_rate"][3] == c["carbohydrates"][3] == "action" and c["glucose"][3] == "target"
    other = azt.rename(columns={"CGM": "Readings (CGM / BGM)"})[
        ["EventDateTime", "Basal", "BolusType", "CarbSize", "CorrectionDelivered", "FoodDelivered",
         "Readings (CGM / BGM)", "TotalBolusInsulinDelivered", "DeviceMode"]]
    np.testing.assert_allclose(named(next(K.azt1d_items("Subject_14", other)))["glucose"][1], c["glucose"][1])
    # T1D-UOM: UoMGlucose2301.csv, UoMBolus2301.csv, UoMBasal2301.csv, UoMNutrition2301.csv (day first)
    glucose = csv("bg_ts,value\n01/10/2023 00:04,7.5\n01/10/2023 00:09,8\n01/10/2023 00:14,8.6\n01/10/2023 00:16,8.8\n01/10/2023 00:31,9")
    bolus = csv("bolus_ts,bolus_dose\n01/10/2023 00:12,2.36\n01/10/2023 00:13,0.239\n01/10/2023 00:22,0.408")
    basal = csv("basal_ts,basal_dose,insulin_kind,,\n01/10/2023 00:00,1.725,R,,\n01/10/2023 00:00,1.425,R,,\n01/10/2023 00:05,1.439,R,,\n01/10/2023 00:20,12,L,,")
    meals = csv("meal_ts,meal_type,meal_tag,carbs_g,prot_g,fat_g,fibre_g\n01/10/2023 00:10,Lunch,Huel+Peanutbutter,19,50,32,10\n"
                " 01/10/2023 00:17,Dinner,,10,,,\n01/10/2023,Snack,,40,,,\n01/10/2023 00:18,Coffee,,,,1,")   # a space, no hour, no carbohydrate
    (item,) = K.uom_items("UoM2301", glucose, bolus, basal, meals)
    c = named(item)
    assert item["start"] == CC.seconds("2023-10-01 00:00") and len(c["glucose"][1]) == 7
    np.testing.assert_allclose(c["glucose"][1], [7.5, 8, 8.6, 8.8, np.nan, np.nan, 9], rtol=1e-6)
    np.testing.assert_allclose(c["bolus"][1], [np.nan, np.nan, 2.599, 0, 0.408, np.nan, np.nan], rtol=1e-6)
    np.testing.assert_allclose(c["carbohydrates"][1], [np.nan, np.nan, 19, 10, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(c["basal_rate"][1][:3], [1.575, 1.439, np.nan], rtol=1e-6)
    assert c["basal_injection"][1][4] == 12 and c["glucose"][2:] == ("mmol/L", "target")
    assert list(named(next(K.uom_items("UoM2320", glucose, bolus, None, None)))) == ["glucose", "bolus"]


# ---------------------------------------------------------------- Petrobras 3W
def test_real_well_instances_are_merged_without_repeating_a_second():
    wells = K.w3_real(["dataset/4/WELL-00002_20131209000000.parquet", "dataset/4/WELL-00002_20131208220000.parquet",
                       "dataset/0/WELL-00001_20170201010207.parquet", "dataset/1/SIMULATED_00001.parquet",
                       "dataset/7/DRAWN_00003.parquet", "dataset/README.md", "toolkit/WELL-00001_1.parquet"])
    assert wells == {"WELL-00001": ["dataset/0/WELL-00001_20170201010207.parquet"],
                     "WELL-00002": ["dataset/4/WELL-00002_20131208220000.parquet", "dataset/4/WELL-00002_20131209000000.parquet"]}

    def instance(start, n, base):       # the columns of a 3W parquet file, cut: index "timestamp", one row a second
        index = pd.date_range(start, periods=n, freq="s", name="timestamp")
        return pd.DataFrame({"ABER-CKP": np.nan, "ESTADO-DHSV": 1.0, "P-TPT": base + np.arange(n), "QGL": 0.5,
                             "T-TPT": 118.0 + np.arange(n) / 100, "class": 4, "state": 0}, index=index)

    frames = [instance("2013-12-08 22:00:00", 10, 100.0), instance("2013-12-08 22:00:06", 10, 106.0),   # overlap of 4 s
              instance("2013-12-08 22:00:20", 3, 500.0), instance("2013-12-09 06:00:00", 5, 900.0)]    # 4 s hole; 8 h later
    first, second = K.well_items("WELL-00002", frames)
    c = named(first)
    assert first["id"] == "WELL-00002_20131208220000" and first["start"] == CC.seconds("2013-12-08 22:00:00")
    assert second["id"] == "WELL-00002_20131209060000" and len(named(second)["P-TPT"][1]) == 5
    expected = np.concatenate([100.0 + np.arange(16), [np.nan] * 4, 500.0 + np.arange(3)])
    np.testing.assert_allclose(c["P-TPT"][1], expected)
    assert "class" not in c and "state" not in c
    assert c["P-TPT"][2:] == ("Pa", "target") and c["QGL"][3] == "past"
    assert c["ABER-CKP"][3] == "" and c["ESTADO-DHSV"][3] == ""                  # openings and states: not said to be commands
    # a failed sensor (1.7e38 degC, 15,000 bar) is a hole; a flow of the same size is not judged
    broken = instance("2013-12-10 00:00:00", 4, 2.0e7).assign(**{"T-TPT": [118.0, 1.7e38, 119.0, 118.5], "QGL": 2.0e9})
    broken.iloc[2, broken.columns.get_loc("P-TPT")] = 1.5e9
    c = named(next(K.well_items("WELL-00003", [broken])))
    np.testing.assert_allclose(c["T-TPT"][1], [118.0, np.nan, 119.0, 118.5])
    np.testing.assert_allclose(c["P-TPT"][1], [2.0e7, 2.0e7 + 1, np.nan, 2.0e7 + 3])
    assert c["P-TPT"][1].dtype == np.float32 and (c["QGL"][1] == 2.0e9).all()


# ---------------------------------------------------------------- M100
def test_a_node_table_becomes_power_and_temperatures_every_quarter_of_an_hour():
    stamps = pd.to_datetime(["2020-03-09 12:00", "2020-03-09 12:15", "2020-03-09 12:45"]).tz_localize("UTC")
    frame = pd.DataFrame({"timestamp": stamps.astype("datetime64[us, UTC]"), "ambient_avg": [20.0, 21.0, 22.0],
                          "ambient_max": [25.0, 26.0, 27.0], "total_power_avg": [400.0, 800.0, 600.0],
                          "p0_core0_temp_avg": [40.0, 50.0, np.nan], "p0_core1_temp_avg": [42.0, np.nan, np.nan],
                          "p1_core0_temp_avg": [30.0, 31.0, 32.0], "fan0_0_avg": [5000.0, 5200.0, 5100.0],
                          "fan0_1_avg": [5100.0, 5200.0, 5300.0], "gpu0_core_temp_avg": [35.0, 60.0, 50.0],
                          "ps0_input_voltag_avg": [230.0, 230.0, 231.0], "value": [0.0, np.nan, 2.0]})
    assert K.m100_columns(frame.columns)["p0_core_temp"] == ["p0_core0_temp_avg", "p0_core1_temp_avg"]
    (item,) = K.node_items("rack0_node11", frame)
    c = named(item)
    assert item["start"] == CC.seconds("2020-03-09 12:00") and set(c) == {
        "total_power", "p0_core_temp", "p1_core_temp", "gpu0_core_temp", "ambient", "fan_speed"}
    np.testing.assert_allclose(c["total_power"][1], [400, 800, np.nan, 600])
    np.testing.assert_allclose(c["p0_core_temp"][1], [41, 50, np.nan, np.nan])   # the mean of the cores that report
    np.testing.assert_allclose(c["fan_speed"][1], [5050, 5200, np.nan, 5200])
    assert c["total_power"][2:] == ("W", "target") and c["ambient"][3] == "past" and c["fan_speed"][3] == "past"
    assert "action" not in {v[2] for v in K.M100_CHANNELS.values()}             # nothing in the record is a setting
    assert K.m100_racks(["10.tar", "other.tar", "2.tar", "0.tar"]) == ["0.tar", "2.tar", "10.tar"]


def test_the_runner_finds_the_collectors_of_the_family():
    assert {"mars_express", "esa_anomaly", "causal_chambers", "greenhouse_challenge", "comma_steering", "vitaldb",
            "t1d_hupa_ucm", "t1d_azt1d", "t1d_uom", "petrobras_3w", "m100_nodes"} <= set(RUN.FETCHERS)
    assert all((f.__doc__ or "").strip() for f in K.FETCHERS.values())
