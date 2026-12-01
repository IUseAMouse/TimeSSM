"""
collect_mobility: the parsing functions of the mobility collectors, on small inputs that carry
the real column names (header lines copied from the files of 2026-11-29). No network.
"""

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_mobility as M  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

DAY = 86400


def read(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), dtype=str)


def channels(item) -> dict:
    return {c[0]: c for c in item["channels"]}


def test_rows_go_on_a_grid_with_zeros_only_where_a_file_came():
    ids = np.array(["b", "a", "a", "b", "a"])
    slots = np.array([12, 10, 13, 10, 11])
    cols = {"count": [5, 1, 3, 4, 2], "mean": [50, 10, 30, 40, 20]}
    specs = (("count", "n", "target"), ("mean", "s", "past"))
    items = list(M.grid_items(ids, slots, cols, specs, 3600, origin=7, zero=("count",), covered=lambda s: s != 12))
    assert [it["id"] for it in items] == ["a", "b"] and items[0]["start"] == 7 + 10 * 3600
    a, b = channels(items[0]), channels(items[1])
    np.testing.assert_array_equal(a["count"][1], [1, 2, np.nan, 3])        # slot 12 lies in a file that did not come
    np.testing.assert_array_equal(a["mean"][1], [10, 20, np.nan, 30])      # a measurement is never filled
    np.testing.assert_array_equal(b["count"][1], [4, 0, 5])                # slot 11: no event, a true zero
    assert a["count"][2:] == ("n", "target") and b["mean"][3] == "past"


# "Year","Quarter","Month","DayofMonth","DayOfWeek","FlightDate","Reporting_Airline",...,"Origin",...,"Dest",...,
# "CRSDepTime","DepTime","DepDelay",...,"Cancelled","CancellationCode","Diverted",...,"CarrierDelay","WeatherDelay",
# "NASDelay","SecurityDelay","LateAircraftDelay",...  (110 columns; two real rows of 2026-09, cut to the columns read)
# 2026-09-10,"MCO","ATL","1640","1641",1.00,0.00,0.00,0.00,0.00,20.00,0.00,0.00
# 1987-10-01,"BUR","SJC","0855","",,1.00,0.00,,,,,
FLIGHTS = """FlightDate,Origin,Dest,CRSDepTime,DepDelay,Cancelled,Diverted,CarrierDelay,WeatherDelay,NASDelay,SecurityDelay,LateAircraftDelay
2026-09-10,MCO,ATL,1640,1.00,0.00,0.00,0.00,0.00,20.00,0.00,0.00
2026-09-10,MCO,ATL,0600,-5.00,0.00,0.00,,,,,
2026-09-10,MCO,ATL,1655,,1.00,0.00,,,,,
2026-09-10,MCO,JFK,1610,30.00,0.00,1.00,,,,,
2026-09-12,MCO,ATL,2359,16.00,0.00,0.00,0.00,7.00,19.00,0.00,0.00
"""


def test_flights_are_counted_per_day_and_per_scheduled_hour():
    frame = pd.read_csv(io.StringIO(FLIGHTS))
    day = M.flight_counts(frame, ["Origin"]).set_index("slot")
    d10 = CC.seconds("2026-09-10") // DAY
    assert day.index.tolist() == [d10, d10 + 2]
    row = day.loc[d10]
    assert (row["scheduled"], row["completed"], row["cancelled"]) == (4, 2, 1)      # one cancelled, one diverted
    assert row["departure_delay"] == pytest.approx((1 - 5 + 30) / 3)                # of the flights that left
    assert row["delay_airspace"] == 20 and day.loc[d10 + 2, "delay_weather"] == 7
    pair = M.flight_counts(frame.assign(pair=frame["Origin"] + "-" + frame["Dest"]), ["pair"])
    assert pair["pair"].tolist() == ["MCO-ATL", "MCO-ATL", "MCO-JFK"]
    hour = M.flight_counts(frame, ["Origin"], hourly=True).set_index("slot")
    assert hour.loc[d10 * 24 + 16, "scheduled"] == 3 and hour.loc[d10 * 24 + 16, "cancelled"] == 1
    assert hour.loc[d10 * 24 + 6, "departure_delay"] == -5 and (d10 + 2) * 24 + 23 in hour.index


def test_dense_series_are_cut_to_the_life_of_the_item():
    dense = np.zeros((2, 6, 2), dtype=np.float32)
    dense[0, 2:5, 0] = [3, 0, 2]
    dense[0, :, 1] = np.arange(6)
    items = list(M.dense_items(["a", "never"], dense, (("scheduled", "flights", "known"), ("x", "", "past")), DAY, 10 * DAY))
    assert [it["id"] for it in items] == ["a"] and items[0]["start"] == 12 * DAY
    np.testing.assert_array_equal(items[0]["channels"][0][1], [3, 0, 2])
    np.testing.assert_array_equal(items[0]["channels"][1][1], [2, 3, 4])


def test_meter_readings_become_hours_and_coarser_readings_leave_holes():
    h = 3600
    # a monthly reading, then hourly ones from 05:00, then quarter-hours from 08:15, then a gap
    when = np.array([0, 5 * h, 6 * h, 7 * h, 8 * h, 8 * h + 900, 8 * h + 1800, 8 * h + 2700,
                     9 * h, 9 * h + 900, 9 * h + 1800, 9 * h + 2700, 12 * h, 13 * h])
    values = np.array([7001.0, 5, 6, 7, 8, 1, 1, 1, 2, 2, 2, 2, 9, 10])
    start, hours = M.meter_hours(when[::-1], values[::-1])                 # in any order
    assert start == 0 and len(hours) == 14
    assert np.isnan(hours[0]) and np.isnan(hours[5])       # the monthly value; the first reading after a gap
    np.testing.assert_array_equal(hours[6:8], [6, 7])
    assert np.isnan(hours[8])                              # 08:00 read hourly, then three quarter-hours: not one hour
    assert hours[9] == 8                                   # four quarter-hours
    assert np.isnan(hours[10]) and np.isnan(hours[12]) and hours[13] == 10
    # {"timestamp":"2023-01-02T00:00:00","reportingGroup":"Electricity","locationName":"2183 Latokartanon peruskoulu","value":21.96,"unit":"kWh"}
    payload = (b'[{"timestamp":"2023-01-02T00:00:00","reportingGroup":"Electricity","locationName":"x","value":21.96,"unit":"kWh"},'
               b'{"timestamp":"2023-01-02T01:00:00","reportingGroup":"Electricity","locationName":"x","value":22.0,"unit":"kWh"}]')
    t, v = M.nuuka_readings(payload)
    assert t.tolist() == [CC.seconds("2023-01-02"), CC.seconds("2023-01-02 01:00")] and v.tolist() == [21.96, 22.0]
    import gzip
    assert M.nuuka_readings(gzip.compress(payload))[1].tolist() == [21.96, 22.0]


def test_a_building_has_its_meters_on_one_hourly_axis():
    h = 3600
    item = M.building_item("2183 school", {"Electricity": (np.arange(10, 14) * h, np.array([1.0, 2, 3, 4])),
                                            "Heat": (np.arange(8, 12) * h, np.array([10.0, 20, 30, 40]))})
    c = channels(item)
    assert item["start"] == 8 * h and list(c) == ["electricity", "district_heat", "water"]
    np.testing.assert_array_equal(c["district_heat"][1], [np.nan, 20, 30, 40, np.nan, np.nan])     # a first reading has no span
    np.testing.assert_array_equal(c["electricity"][1], [np.nan, np.nan, np.nan, 2, 3, 4])
    assert np.isnan(c["water"][1]).all() and c["electricity"][2:] == ("kWh", "target")
    assert M.building_item("empty", {}) is None


# "occupancydatetime","paidoccupancy","blockfacename","sideofstreet","sourceelementkey","parkingtimelimitcategory",
# "parkingspacecount","paidparkingarea","paidparkingsubarea","paidparkingrate","parkingcategory","location"
# "2024-05-28T12:20:00.000","3","WESTLAKE EAST RDWY AVE N BETWEEN HIGHLAND DR AND COMSTOCK ST","W","81509","4320","32","Westlake Ave N","South",,"Restricted Parking Zone","POINT (-122.3408672 47.63034367)"
PARKING = '''"sourceelementkey","occupancydatetime","paidoccupancy","paidparkingrate","parkingspacecount","parkingtimelimitcategory"
"81509","2024-05-01T09:00:00.000","2",,"32","4320"
"81509","2024-05-01T09:01:00.000","4",,"32","4320"
"81509","2024-05-01T09:44:00.000","1",,"32","4320"
"1001","2024-05-01T08:00:00.000","3","1.5","3","120"
'''


def test_parking_minutes_become_quarter_hours():
    items = {it["id"]: it for it in M.parking_items(read(PARKING))}
    face = channels(items["81509"])
    assert items["81509"]["start"] == CC.seconds("2024-05-01 09:00")
    np.testing.assert_array_equal(face["occupied"][1], [3, np.nan, 1])       # 09:00-09:15, nothing, 09:30-09:45
    np.testing.assert_array_equal(face["spaces"][1], [32, np.nan, 32])
    assert np.isnan(face["rate"][1]).all()                                    # the source leaves the rate empty
    assert [c[3] for c in items["81509"]["channels"]] == ["target", "known", "known", "known"]
    assert channels(items["1001"])["rate"][1].tolist() == [1.5]


INFRABEL_2014 = """DATDEP,TRAIN_NO,RELATION,TRAIN_SERV,PTCAR_NO,LINE_NO_DEP,REAL_TIME_ARR,REAL_TIME_DEP,PLANNED_TIME_ARR,PLANNED_TIME_DEP,DELAY_ARR,DELAY_DEP,RELATION_DIRECTION,PTCAR_LG_NM_NL,LINE_NO_ARR,PLANNED_DATE_ARR,PLANNED_DATE_DEP,REAL_DATE_ARR,REAL_DATE_DEP
01JAN2014,10,ICE,SNCB/NMBS,825,37,20:29:50,20:28:41,20:29:00,20:29:00,-19,-19,,HERGENRATH,37,01JAN2014,01JAN2014,01JAN2014,01JAN2014
01JAN2014,10,ICE,SNCB/NMBS,266,37,20:41:26,20:41:26,20:40:00,20:40:00,86,86,,CHENEE,3,01JAN2014,01JAN2014,01JAN2014,01JAN2014
03JAN2014,12,ICE,SNCB/NMBS,266,37,20:41:26,20:41:26,20:40:00,20:40:00,14,14,,CHENEE,3,03JAN2014,03JAN2014,03JAN2014,03JAN2014
"""
INFRABEL_2026 = """DATDEP,CIRC_TYP,TRAIN_NO,RELATION,TRAIN_SERV,OP1_COD,THOP1_COD,PTCAR_NO,PTCAR_LG_NM_NL,LINE_NO_DEP,REAL_DATE_ARR,REAL_TIME_ARR,REAL_DATE_DEP,REAL_TIME_DEP,PLANNED_DATE_ARR,PLANNED_TIME_ARR,PLANNED_TIME_DEP,PLANNED_DATE_DEP,DELAY_ARR,DELAY_DEP,RELATION_DIRECTION,LINE_NO_ARR
01SEP2026,1,5328,IC 33,SNCB/NMBS,,,477,GOUVY,42,,,01SEP2026,7:43:03,,,7:43:00,01SEP2026,,3,IC 33: LUXEMBOURG -> LIEGE-GUILLEMINS,
01SEP2026,1,5328,IC 33,SNCB/NMBS,=,=,1185,VIELSALM,42,01SEP2026,7:52:12,01SEP2026,7:52:53,01SEP2026,7:52:00,7:52:00,01SEP2026,62,53,IC 33: LUXEMBOURG -> LIEGE-GUILLEMINS,42
01SEP2026,1,5330,IC 33,SNCB/NMBS,=,=,1185,VIELSALM,42,01SEP2026,9:52:12,01SEP2026,9:52:53,01SEP2026,9:52:00,9:52:00,01SEP2026,12,53,IC 33: LUXEMBOURG -> LIEGE-GUILLEMINS,42
"""


def test_belgian_trains_are_summed_per_station_and_day_in_both_layouts():
    old = M.infrabel_days(pd.read_csv(io.StringIO(INFRABEL_2014), dtype=str, usecols=M.INFRABEL_COLUMNS))
    assert old["station"].tolist() == ["CHENEE", "CHENEE", "HERGENRATH"]
    assert old["day"].tolist() == [CC.seconds("2014-01-01") // DAY, CC.seconds("2014-01-03") // DAY, CC.seconds("2014-01-01") // DAY]
    new = M.infrabel_days(pd.read_csv(io.StringIO(INFRABEL_2026), dtype=str, usecols=M.INFRABEL_COLUMNS)).set_index("station")
    assert new.loc["VIELSALM", ["planned", "trains", "delay_sum", "delay_n"]].tolist() == [2, 2, 74, 2]
    assert new.loc["GOUVY", ["planned", "trains", "delay_n"]].tolist() == [1, 1, 0]        # a first stop has no arrival
    items = {it["id"]: it for it in M.station_days(pd.concat([old, old]), "s", cancelled=False)}
    chenee = channels(items["CHENEE"])
    assert list(chenee) == ["planned", "trains", "arrival_delay"] and items["CHENEE"]["start"] == CC.seconds("2014-01-01")
    # the same rows met in two files are added; 2 January is in no row of any station: a hole, not a day without trains
    np.testing.assert_array_equal(chenee["planned"][1], [2, np.nan, 2])
    np.testing.assert_array_equal(chenee["arrival_delay"][1], [86, np.nan, 14])
    assert chenee["planned"][3] == "known" and chenee["trains"][3] == "target" and chenee["arrival_delay"][2] == "s"


RDT_ROWS = """Service:RDT-ID,Service:Date,Service:Type,Service:Company,Service:Train number,Service:Completely cancelled,Service:Partly cancelled,Service:Maximum delay,Stop:RDT-ID,Stop:Station code,Stop:Station name,Stop:Arrival time,Stop:Arrival delay,Stop:Arrival cancelled,Stop:Departure time,Stop:Departure delay,Stop:Departure cancelled,Stop:Platform change,Stop:Planned platform,Stop:Actual platform
19291984,2026-10-01,Stoptrein,DB,20236,false,false,1441,175295125,MUNST,Münster (Westf) Hbf,,,,2026-09-30T23:08:00+02:00,1440,false,false,4,4
19291984,2026-10-01,Stoptrein,DB,20236,false,false,24,175295126,ENHF,Münster (W) Zentrum Nord,2026-09-30T23:13:00+02:00,4,false,2026-09-30T23:14:00+02:00,4,false,false,2,2
19291985,2026-10-01,Stoptrein,DB,20238,false,false,24,175295136,ENHF,Münster (W) Zentrum Nord,2026-10-02T00:13:00+02:00,8,false,2026-10-02T00:14:00+02:00,8,false,false,2,2
19291986,2026-10-01,Stoptrein,DB,20240,true,false,0,175295146,ENHF,Münster (W) Zentrum Nord,2026-10-02T01:13:00+02:00,0,true,2026-10-02T01:14:00+02:00,0,true,false,2,2
19291987,2026-10-01,Stoptrein,DB,20242,false,false,0,175295156,ENHF,Münster (W) Zentrum Nord,4202-07-02T01:13:00+02:00,0,false,4202-07-02T01:14:00+02:00,0,false,false,2,2
"""


def test_dutch_stops_are_summed_per_station_and_local_day():
    table = M.rdt_days(pd.read_csv(io.StringIO(RDT_ROWS), dtype=str, usecols=M.RDT_COLUMNS))
    sep30, oct2 = CC.seconds("2026-09-30") // DAY, CC.seconds("2026-10-02") // DAY
    assert table[["station", "day"]].values.tolist() == [["ENHF", sep30], ["ENHF", oct2], ["MUNST", sep30]]     # not the stop of the year 4202
    assert table.loc[1, ["planned", "trains", "cancelled", "delay_sum", "delay_n"]].tolist() == [2, 1, 1, 8, 1]
    enhf = channels({it["id"]: it for it in M.station_days(table, "min")}["ENHF"])
    np.testing.assert_array_equal(enhf["planned"][1], [1, np.nan, 2])          # 1 October: no row at any station
    np.testing.assert_array_equal(enhf["cancelled"][1], [0, np.nan, 1])
    np.testing.assert_array_equal(enhf["arrival_delay"][1], [4, np.nan, 8])
    assert enhf["arrival_delay"][2:] == ("min", "target") and enhf["planned"][3] == "known"


def test_finnish_arrivals_are_those_of_passenger_trains_at_commercial_stops():
    row = lambda **kw: {"type": "ARRIVAL", "cancelled": False, "scheduledTime": "2024-03-05T05:02:00.000Z",
                        "actualTime": "2024-03-05T05:02:55.000Z", "differenceInMinutes": 1, "commercialStop": True,
                        "stationShortCode": "PSL", "trainStopping": True, **kw}
    trains = [
        {"trainCategory": "Long-distance", "cancelled": False, "timeTableRows": [
            row(type="DEPARTURE", stationShortCode="HKI"), row(), row(stationShortCode="TPE", differenceInMinutes=7),
            row(stationShortCode="LPÄ", trainStopping=False, commercialStop=None)]},
        {"trainCategory": "Commuter", "cancelled": False, "timeTableRows": [row(cancelled=True, actualTime=None), row(differenceInMinutes=3)]},
        {"trainCategory": "Cargo", "cancelled": False, "timeTableRows": [row(), row(stationShortCode="TPE")]},
    ]
    table = M.digitraffic_days(trains, 19787).set_index("station")
    assert table.loc["PSL", ["planned", "trains", "cancelled", "delay_sum", "delay_n"]].tolist() == [3, 2, 1, 4, 2]
    assert table.loc["TPE", ["planned", "trains", "delay_sum"]].tolist() == [1, 1, 7] and set(table.index) == {"PSL", "TPE"}
    assert table["day"].tolist() == [19787, 19787]


# 2023: "state_cd","fsystem_cd","rural_urban","station_id","direction","lane","year","month","day","day_of_week","week_day","hours","veh_count"
#       "28","2","U","411765","5","1","2023","12","5","3","Weekday","22:00","201"
# 2015: "unnamed_column","record_type","state_cd",...,"hours","veh_count","restrictions"  ("1","3","2","1","R","000102","1","1","15","4","1","4","00:00","1","0")
# as summed over lanes by the portal:
TMAS = '''"station_id","direction","day","hours","v","lanes"
"000070","3","1","00:00","55","2"
"000070","3","1","01:00","34","2"
"000070","3","1","02:00","13","1"
"000070","7","2","23:00","9","1"
"000070","7","31","05:00","9","1"
'''


def test_road_counts_leave_out_washington_2015_and_hours_with_a_lane_missing():
    assert M.tmas_excluded(53, 2015) and M.tmas_excluded("53", "2015")
    assert not M.tmas_excluded(53, 2016) and not M.tmas_excluded(6, 2015) and M.WASHINGTON == 53
    ids, slots, values = M.tmas_hours(read(TMAS), 53, 2015, 3)
    assert len(ids) == len(slots) == len(values) == 0                      # the LOOP_SEATTLE year of that state
    ids, slots, values = M.tmas_hours(read(TMAS), 53, 2016, 3)
    assert ids.tolist() == ["53_000070_3", "53_000070_3", "53_000070_7", "53_000070_7"]
    first = CC.seconds("2016-03-01") // 3600
    assert slots.tolist() == [first, first + 1, first + 24 + 23, first + 30 * 24 + 5]
    assert values.tolist() == [55, 34, 9, 9]                               # 02:00 had one lane of two: left out
    ids, slots, values = M.tmas_hours(read(TMAS), 6, 2015, 2)
    assert len(ids) == 3                                                   # 31 February does not exist
    items = list(M.grid_items(ids, slots, {"vehicles": values}, (("vehicles", "veh/h", "target"),), 3600))
    assert [it["id"] for it in items] == ["06_000070_3", "06_000070_7"] and items[0]["start"] == CC.seconds("2015-02-01")


# "transit_timestamp","transit_mode","station_complex_id","station_complex","borough","payment_method","fare_class_category","ridership","transfers",...
# "2024-12-03T01:00:00.000","subway","336","Hoyt St (2,3)","Brooklyn","metrocard","Metrocard - Other","1.0","0.0",...
RIDERS = '''"transit_timestamp","station_complex_id","ridership","transfers"
"2023-03-01T00:00:00.000","1","27.0","0.0"
"2023-03-01T02:00:00.000","1","5.0","1.0"
"2023-04-01T00:00:00.000","1","9.0","0.0"
"2023-03-01T00:00:00.000","TRAM1","48.0","14.0"
'''


def test_ridership_is_zero_in_an_hour_without_a_row_only_in_the_months_that_came():
    covered = M._covered_months([(2023, 3), (2023, 4)], [True, True], 3600)
    one = channels({it["id"]: it for it in M.ridership_items(read(RIDERS), "station_complex_id", covered)}["1"])
    assert len(one["ridership"][1]) == 31 * 24 + 1 and one["ridership"][1][:3].tolist() == [27, 0, 5]
    assert one["transfers"][1][2] == 1 and one["ridership"][3] == "target" and one["transfers"][3] == "past"
    holes = M._covered_months([(2023, 2), (2023, 3), (2023, 4)], [True, False, True], 3600)
    lo = CC.seconds("2023-03-01") // 3600
    assert holes(np.array([lo - 1, lo, lo + 31 * 24 - 1, lo + 31 * 24])).tolist() == [True, False, False, True]
    gone = channels(next(iter(M.ridership_items(read(RIDERS), "station_complex_id", holes))))["ridership"][1]
    assert gone[0] == 27 and np.isnan(gone[1]) and gone[-1] == 9          # the rows that exist stay, the rest of March is a hole


# "plaza_id","date","hour","direction","vehicles_e_zpass","vehicles_vtoll"
# "21","2025-04-12T00:00:00.000","0","I","2602","652"
CROSSINGS = '''"plaza_id","date","hour","direction","vehicles_e_zpass","vehicles_vtoll"
"21","2024-12-25T00:00:00.000","0","I","2602","652"
"21","2024-12-25T00:00:00.000","0","O","100","10"
"21","2024-12-25T00:00:00.000","2","I","7","3"
"21","2025-01-02T00:00:00.000","1","O","1","1"
'''
# "plaza","collection_date","day_of_week","holiday","class_1",...,"total"
# "21","2005-01-01T00:00:00.000","7","1","68895",...,"70317"
CROSSING_DAYS = '''"plaza","collection_date","holiday","total"
"21","2024-12-24T00:00:00.000","0","68810"
"21","2024-12-25T00:00:00.000","1","70317"
'''


def test_crossings_carry_both_directions_and_the_holiday_flag_of_the_day():
    daily = read(CROSSING_DAYS)
    days = channels(next(iter(M.crossing_days(daily))))
    assert days["vehicles"][1].tolist() == [68810, 70317] and days["holiday"][1].tolist() == [0, 1] and days["holiday"][3] == "known"
    flags = {CC.seconds("2024-12-24") // DAY: 0.0, CC.seconds("2024-12-25") // DAY: 1.0}
    item = next(iter(M.crossing_items(read(CROSSINGS), flags)))
    c = channels(item)
    assert item["id"] == "21" and item["start"] == CC.seconds("2024-12-25")
    assert c["vehicles_in"][1][:3].tolist()[0] == 3254 and np.isnan(c["vehicles_in"][1][1]) and c["vehicles_in"][1][2] == 10
    assert c["vehicles_out"][1][0] == 110 and c["vehicles_out"][1][-1] == 2
    assert c["holiday"][1][0] == 1 and np.isnan(c["holiday"][1][-1])       # 2 January 2025 is not in the daily table
    assert [x[3] for x in item["channels"]] == ["target", "target", "known"]


def test_trips_are_counted_per_zone_and_hour_of_the_month_of_their_file():
    first = CC.seconds("2026-08-01")
    when = np.array([first + 10, first + 20, first + 3600, first - 5, first + 2 * 3600, first + 50])
    zone = np.array([83.0, 83, 112, 83, np.nan, 300])                      # one before the month, one without zone, one beyond the zones
    fare = np.array([5.8, -80.0, 45.0, 9.0, 3.0, 4.0])
    pickups, mean, zoned = M.zone_hours(when, zone, fare, first, 3)
    assert pickups.shape == (M.TLC_ZONES + 1, 3) and pickups[83].tolist() == [2, 0, 0] and pickups[112].tolist() == [0, 1, 0]
    assert mean[83, 0] == pytest.approx(5.8) and np.isnan(mean[83, 1]) and mean[112, 1] == 45      # a negative fare is a correction
    assert zoned == pytest.approx(3 / 5) and pickups.sum() == 3
    pickups, mean, _ = M.zone_hours(when, zone, None, first, 3)             # for-hire vehicles: no fare
    assert pickups[83, 0] == 2 and np.isnan(mean).all()


def test_norwegian_hours_keep_the_counts_of_a_working_counter():
    node = lambda stamp, volume, coverage: {"node": {"from": stamp, "total": {
        "volumeNumbers": None if volume is None else {"volume": volume}, "coverage": {"percentage": coverage}}}}
    answer = {"data": {"w0": {"volume": {"byHour": {"pageInfo": {"hasNextPage": False}, "edges": [
        node("2023-01-01T01:00:00+01:00", 96, 100.0), node("2023-01-01T02:00:00+01:00", 82, 58.3), node("2023-01-01T03:00:00+01:00", None, 0.0)]}}},
        "w1": {"volume": {"byHour": {"pageInfo": {"hasNextPage": False}, "edges": [node("2023-03-30T02:00:00+02:00", 72, 95.0)]}}}}}
    slots, values = M.trafikk_hours(answer)
    assert slots.tolist() == [CC.seconds("2023-01-01") // 3600, CC.seconds("2023-03-30") // 3600] and values.tolist() == [96, 72]
    answer["data"]["w1"]["volume"]["byHour"]["pageInfo"]["hasNextPage"] = True
    with pytest.raises(ValueError, match="cut by the API"):
        M.trafikk_hours(answer)
    query = M.trafikk_query("52742V2282262", pd.date_range("2023-01-01", periods=2, freq="4D"))
    assert query.count("trafficData(trafficRegistrationPointId:\"52742V2282262\")") == 2
    assert 'w1:' in query and 'from:"2023-01-05T00:00:00Z",to:"2023-01-09T00:00:00Z"' in query
    assert M.TRAFIKK_WINDOW * 24 <= 100                                     # the API serves 100 hours per window


SCATS = "NB_SCATS_SITE,QT_INTERVAL_COUNT,NB_DETECTOR," + ",".join(f"V{k:02d}" for k in range(96)) + ",NM_REGION,CT_RECORDS,QT_VOLUME_24HOUR,CT_ALARM_24HOUR\n" + "\n".join(
    f"{site},2026-10-06,{det}," + ",".join(str(v) for v in values) + ",WV1,96,809,0"
    for site, det, values in ((100, 2, [3, 5] + [1] * 94), (100, 1, [-1] * 4 + [2] * 92), (4000, 1, [9] * 96)))


def test_signal_volumes_are_kept_for_the_chosen_sites_and_negative_counts_are_holes():
    frame = pd.read_csv(io.StringIO(SCATS), usecols=["NB_SCATS_SITE", "NB_DETECTOR"] + M.SCATS_STEPS)
    day = M.scats_day(frame, {100})
    assert sorted(day) == [(100, 1), (100, 2)] and day[(100, 2)][:3].tolist() == [3, 5, 1]
    assert np.isnan(day[(100, 1)][:4]).all() and day[(100, 1)][4] == 2
    items = list(M.scats_items(day, 96, 7))
    assert len(items) == 1 and items[0]["id"] == "site100" and items[0]["start"] == 7
    assert [c[0] for c in items[0]["channels"]] == ["detector_1", "detector_2"] and items[0]["channels"][0][3] == "target"


# as aggregated by the portal from "unique_key","created_date",...,"complaint_type",...,"borough",...
EVENTS = '''"day","kind","district","n"
"2024-03-01T00:00:00.000","Abandoned Bike","BRONX","1"
"2024-03-01T00:00:00.000","Noise - Residential","BROOKLYN","30"
"2024-03-01T00:00:00.000","Noise - Residential","STATEN ISLAND","2"
"2024-03-03T00:00:00.000","Noise - Residential","BROOKLYN","40"
"2024-03-03T00:00:00.000","Noise - Residential",,"25"
'''


def test_city_events_become_one_item_per_type_with_a_channel_per_borough():
    items = list(M.event_items(read(EVENTS), min_events=20))
    assert [it["id"] for it in items] == ["Noise - Residential"]            # the rare type and the rare borough are left out
    c = channels(items[0])
    assert list(c) == ["brooklyn", "unspecified"] and items[0]["start"] == CC.seconds("2024-03-01")
    assert c["brooklyn"][1].tolist() == [30, 0, 40] and c["unspecified"][1].tolist() == [0, 0, 25]
    assert c["brooklyn"][3] == "target"
    march2 = CC.seconds("2024-03-02") // DAY
    hole = channels(next(iter(M.event_items(read(EVENTS), covered=lambda s: s != march2, min_events=20))))["brooklyn"][1]
    assert hole[0] == 30 and np.isnan(hole[1]) and hole[2] == 40
    calls = read(EVENTS).drop(columns="district")                           # the inquiries have no district
    assert [c[0] for c in next(iter(M.event_items(calls, min_events=20)))["channels"]] == ["events"]


# "ntd_id","legacy_ntd_id","agency","mode_type_of_service_status","reporter_type","uace_cd","uza_name","mode","tos","_3_mode","date","upt","voms","vrh","vrm","agency_mode_tos_date","state","fta_region"
# "00001","0001","King County","Active","Full Reporter","80389","Seattle--Tacoma, WA","DR","PT","Bus","2002-01-01T00:00:00.000","135144","574","53306","746158","00001_DR_PT_Active_Full Reporter_80389_2002-01-01","WA","10"
NTD = '''"ntd_id","mode","tos","date","upt","voms","vrh","vrm"
"00001","DR","PT","2002-01-01T00:00:00.000","135144","574","53306","746158"
"00001","DR","PT","2002-03-01T00:00:00.000","127378","574","46865","656324"
"00001","MB","DO","2002-02-01T00:00:00.000","7000000","1000","250000","3000000"
'''


def test_transit_ridership_comes_with_the_service_supplied():
    items = list(M.ntd_items(read(NTD)))
    assert [it["id"] for it in items] == ["00001_DR_PT", "00001_MB_DO"]
    assert items[0]["start"] == CC.seconds("2002-01-01") and items[1]["start"] == CC.seconds("2002-02-01")
    c = channels(items[0])
    np.testing.assert_array_equal(c["ridership"][1], [135144, np.nan, 127378])
    np.testing.assert_array_equal(c["vehicle_revenue_hours"][1], [53306, np.nan, 46865])
    assert [x[3] for x in items[0]["channels"]] == ["target", "known", "known", "known"]


# "date","week","month","year","location","rate"                 ("2004-01-07T00:00:00.000","1","1","2004","Twin Cities",)
# "date","week","month","year","location","rate_month","rate"    (one-month-ahead rates)
# "date","submission_date","week","month","year","railroad","region","loadings_plan","loadings_average"
RATES = '''"date","location","rate"
"2004-01-07T00:00:00.000","Twin Cities","310"
"2004-01-14T00:00:00.000","Twin Cities",
"2004-01-22T00:00:00.000","Twin Cities","330"
"2004-01-07T00:00:00.000","St. Louis","200"
'''
AHEAD = '''"date","location","rate_one_month_ahead"
"2004-01-07T00:00:00.000","Twin Cities","300"
"2004-01-21T00:00:00.000","Twin Cities","305"
"2004-01-23T00:00:00.000","Twin Cities","315"
'''


def test_freight_tables_meet_on_calendar_weeks():
    specs = [("rate", "", "target", "avg"), ("rate_one_month_ahead", "", "past", "avg")]
    items = {it["id"]: it for it in M.freight_items([read(RATES), read(AHEAD)], ("location",), specs)}
    twin = channels(items["Twin Cities"])
    assert items["Twin Cities"]["start"] == CC.seconds("2004-01-05")        # the Monday of the first week
    np.testing.assert_array_equal(twin["rate"][1], [310, np.nan, 330])
    np.testing.assert_array_equal(twin["rate_one_month_ahead"][1], [300, np.nan, 310])     # two quotes in one week: their mean
    assert twin["rate"][3] == "target" and twin["rate_one_month_ahead"][3] == "past"
    assert np.isnan(channels(items["St. Louis"])["rate_one_month_ahead"][1]).all()
    trucks = read('"date","district","commodity","shipments"\n"2010-01-04T00:00:00.000","Florida","Beans","5.232"\n'
                  '"2010-01-06T00:00:00.000","Florida","Beans","1.5"\n')
    item = next(iter(M.freight_items([trucks], ("district", "commodity"), [("shipments", "10,000 lb", "target", "sum")], DAY, 0)))
    assert item["id"] == "Florida | Beans" and item["start"] == CC.seconds("2010-01-04")
    np.testing.assert_allclose(item["channels"][0][1], [5.232, np.nan, 1.5])


def test_a_long_freight_table_is_asked_year_by_year(tmp_path, monkeypatch):
    asked = []

    def fake(url, path, **kw):
        asked.append((url, path.name))
        year = path.stem[-4:]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('"date","district","tenkunits"\n' + (f'"{year}-03-01T00:00:00.000","Florida","2"\n' if year != "2011" else ""))
        return path

    monkeypatch.setattr(M, "fetch", fake)
    frame = M._agt_table(tmp_path, "abcd-1234", ("district",), (("tenkunits", "shipments", "", "target", "sum"),), range(2010, 2013))
    assert [name for _, name in asked] == ["abcd-1234_2010.csv", "abcd-1234_2011.csv", "abcd-1234_2012.csv"]
    assert all(f"{y}-01-01" in url and f"{y}-12-31" in url for (url, _), y in zip(asked, (2010, 2011, 2012)))
    assert list(frame["date"].str[:4]) == ["2010", "2012"] and list(frame["shipments"]) == ["2", "2"]


def test_a_refusal_stops_and_too_many_missing_files_are_an_error(tmp_path, monkeypatch):
    import urllib.error

    def fake(url, path, **kw):
        if "gone" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        if "refused" in url:
            raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)
        return path

    monkeypatch.setattr(M, "fetch", fake)
    jobs = [(f"https://example.org/{k}", tmp_path / str(k)) for k in range(9)] + [("https://example.org/gone", tmp_path / "g")]
    assert M._fetch_all(jobs, "toy")[-1] is None and M._fetch_all(jobs, "toy")[0] == tmp_path / "0"
    with pytest.raises(RuntimeError, match="7 of 10"):
        M._fetch_all(jobs[:7] + [("https://example.org/gone", tmp_path / "g")] * 3, "toy")
    with pytest.raises(urllib.error.HTTPError):
        M._fetch_all(jobs + [("https://example.org/refused", tmp_path / "r")], "toy")
    assert M._fetch_all([("https://example.org/refused", tmp_path / "r")] + jobs[:9], "toy", absent=(403, 404))[0] is None
    assert M._fetch_all(jobs, "toy", workers=4) == M._fetch_all(jobs, "toy")
    asked = []
    monkeypatch.setattr(M, "fetch", lambda url, path, **kw: asked.append(url) or time.sleep(0.01) or fake(url, path))
    with pytest.raises(urllib.error.HTTPError):
        M._fetch_all([("https://example.org/refused", tmp_path / "r")] + jobs * 50, "toy", workers=2)
    assert len(asked) < 50                      # a refusal ends the requests (those under way finish)


def test_the_collectors_are_found_and_the_test_benchmarks_are_not_collected():
    names = {"bts_ontime", "nuuka_helsinki", "seattle_parking", "rail_punctuality", "tmas", "mta", "nyc_tlc", "trafikkdata",
             "scats_victoria", "nyc_events", "ntd_ridership", "agtransport", "agtransport_trucks"}
    assert names == set(M.FETCHERS) and names <= set(RUN.FETCHERS)
    assert all((f.__doc__ or "").strip() and "\n" not in f.__doc__.strip() for f in M.FETCHERS.values())
    source = (SCRIPTS / "collect_mobility.py").read_text().lower()
    # M_DENSE is the traffic of Madrid in 2018-2019, SZ_TAXI that of Shenzhen: neither city is collected; the
    # transportation services index (three FRED-MD columns) is not read; nor are the third-party freight tables.
    for word in ("madrid", "shenzhen", "datos.madrid", "bw6n-ddqk", "ind_pro", "dtp5-fwp8", "3rri-qd4m", "4v3x-mj86", "wsdot"):
        assert word not in source
    assert 2015 in M.TMAS_YEARS and min(M.PARKING_YEARS) >= 2018            # Seattle parking is not the freeway loops of 2015
    datasets = {table[0] for _, tables in M.AGT_TABLES.values() for table in tables} | {M.AGT_TRUCKS[0]}
    assert not datasets & {"dtp5-fwp8", "3rri-qd4m", "4v3x-mj86", "2bqa-utsv", "n3eq-jw8f", "9sfi-i9q4", "6myr-44pe", "hmfs-7m5r",
                           "6vr8-uene", "c353-2zjn", "cduw-juyb", "x88w-atzp"}
