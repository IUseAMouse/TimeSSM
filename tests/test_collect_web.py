"""
collect_web: the parsing functions of the web family, on hand-made inputs that copy the
real header lines and rows of each source (no network).
"""

import bz2
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_web as W  # noqa: E402

channel = lambda item, name: [c for c in item["channels"] if c[0] == name][0]


# ---------------------------------------------------------------- Wikipedia dumps
# Real rows of pageviews-201906-user.bz2 (the title `!` twice, one row per access method), then
# rows that must not count: a title that does not exist, another namespace, the placeholder
# title, English (left to wiki_daily_100k) and a sister project.
WIKI = b"""ar.wikipedia ! 199256 desktop 5 B1E1G1K1R1
ar.wikipedia ! 199256 mobile-web 31 A1B1C7E1H1L1O1P2Q2R5T1V5Z2[1
ar.wikipedia !! 2481200 desktop 5 K1P3R1
ar.wikipedia !! 2482800 desktop 1 P1
ar.wikipedia Google 4011 mobile-web 412 A100B100_212
ar.wikipedia Nowhere null desktop 900 A900
ar.wikipedia Special:Search 77 desktop 700 A700
ar.wikipedia - 1016169 mobile-web 700 A100C100V100W100[200]100
de.wikipedia Berlin 2552494 desktop 1000 A400^600
en.wikipedia Berlin 3354 desktop 5000 A5000
aa.wikibooks File:Admin_mop.PNG null desktop 3 A1D1Z1
"""


def test_wikipedia_rows_become_daily_views_of_the_drawn_articles(tmp_path):
    pattern = W.wiki_pattern(("ar", "de"))
    # Popular: at least 300 views through one access method; no namespace, no placeholder, no English.
    popular = W.wiki_popular([WIKI], W.wiki_pattern(("ar", "de"), digits=3), 300)
    assert popular == {b"ar.wikipedia Google", b"de.wikipedia Berlin"}
    assert "en" not in W.WIKI_EDITIONS and len(W.WIKI_MONTHS) == 16
    rows = {b"ar.wikipedia !": 0, b"ar.wikipedia !!": 1, b"ar.wikipedia Google": 2, b"de.wikipedia Berlin": 3,
            b"ar.wikipedia Absent": 4}
    views = W.wiki_views([WIKI], pattern, rows, 31)
    assert views.shape == (5, 31)
    # Two access methods of one title add up; a day that no row names is zero.
    assert views[0].sum() == 36 and views[0, 1] == 2 and views[0, 2] == 7 and views[0, 26] == 1 and views[0, 3] == 0
    assert views[1, 15] == 4 and views[1].sum() == 6                 # two page ids of one title
    assert views[2, 30] == 212 and views[3, 29] == 600 and views[4].sum() == 0
    with pytest.raises(IndexError):                                  # a 31st day in a month of 30
        W.wiki_views([WIKI], pattern, rows, 30)
    # The draw: so many per edition, the same whatever the order the titles came in.
    keys = {f"{e}.wikipedia T{i:03d}".encode() for e in ("ar", "de") for i in range(50)}
    first = W.wiki_pick(keys, 10, np.random.default_rng(3))
    again = W.wiki_pick(sorted(keys, reverse=True), 10, np.random.default_rng(3))
    assert first == again and len(first) == 20 and first == sorted(first)
    assert sum(k.startswith(b"ar.") for k in first) == 10
    assert len(W.wiki_pick({b"he.wikipedia A", b"he.wikipedia B"}, 10, np.random.default_rng(3))) == 2
    # A compressed file is read in pieces that end on a line.
    path = tmp_path / "month.bz2"
    path.write_bytes(bz2.compress(WIKI))
    pieces = list(W.whole_lines(path, size=64))
    assert b"".join(pieces) == WIKI and all(p.endswith(b"\n") for p in pieces) and len(pieces) > 3
    np.testing.assert_array_equal(W.wiki_views(pieces, pattern, rows, 31), views)


# ---------------------------------------------------------------- Chronos parquet files
def test_a_chronos_row_becomes_an_item_on_a_daily_grid(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    days = pd.to_datetime(["1926-01-01", "1926-01-02", "1926-01-04", "1926-01-05"])       # the 3rd is missing
    stamp = pa.array([list(days), list(days[:2])], type=pa.list_(pa.timestamp("ms")))
    lists = lambda a, b: pa.array([a, b], type=pa.list_(pa.float64()))
    table = pa.table({"id": ["T000000", "T000001"], "timestamp": stamp, "state": ["AL", "AL"],
                      "coop_id": pa.array([11084, 12813], type=pa.int64()),
                      "PRCP": lists([None, 0.0, 4.0, 0.0], [0.0, 1.0]), "SNOW": lists([0.0, 0.0, None, None], [None, None]),
                      "SNWD": lists([None] * 4, [None] * 2), "TMAX": lists([81.0, 81.0, 63.0, 62.0], [50.0, 47.0]),
                      "TMIN": lists([61.0, 69.0, 50.0, 36.0], [42.0, 31.0])})
    pq.write_table(table, tmp_path / "train-00000-of-00003.parquet")
    columns = tuple(c for c, _, _ in W.USHCN)
    rows = list(W.parquet_rows(tmp_path / "train-00000-of-00003.parquet", columns,
                               lambda s: f"{s['state']}_{int(s['coop_id']):06d}"))
    assert [r[0] for r in rows] == ["AL_011084", "AL_012813"] and rows[0][1][0] == CC.seconds("1926-01-01")
    items = list(W.listed_items(rows, 86400, tuple((c, n, u, "") for c, n, u in W.USHCN)))
    first = items[0]
    assert first["id"] == "AL_011084" and first["start"] == CC.seconds("1926-01-01")
    assert [c[0] for c in first["channels"]] == ["precipitation", "snowfall", "snow_depth", "temperature_max", "temperature_min"]
    tmax = channel(first, "temperature_max")
    np.testing.assert_allclose(tmax[1], [81, 81, np.nan, 63, 62])                # the missing day is a hole
    assert tmax[2] == "degF" and tmax[3] == "" and np.isnan(channel(first, "precipitation")[1][[0, 2]]).all()
    assert channel(first, "precipitation")[2] == ""                               # no unit the holder's page gave
    assert len(channel(items[1], "temperature_min")[1]) == 2
    # Stamps in any order, and a row without stamps.
    mixed = list(W.listed_items([("a", [172800, 0], {"target": [3.0, 1.0]}), ("empty", [], {"target": []})], 86400,
                                (("target", "views", "", ""),)))
    assert len(mixed) == 1 and mixed[0]["start"] == 0
    np.testing.assert_allclose(mixed[0]["channels"][0][1], [1, np.nan, 3])


# ---------------------------------------------------------------- solar plants
def solar_file(rows) -> bytes:
    return ("LocalTime,Power(MW)\r\n" + "".join(f"{t},{v}\r\n" for t, v in rows)).encode()


def test_alabama_is_left_out_and_a_plant_comes_with_its_forecasts():
    # Alabama is the `solar` test set of GIFT-Eval and fev-bench: its archive is never asked for.
    assert "al" in W.SOLAR_ARCHIVES and "al" not in W.solar_archives()
    assert set(W.solar_archives()) == set(W.SOLAR_ARCHIVES) - {"al"} and "ga" in W.solar_archives()
    assert not any(a.startswith("al") for a in W.solar_archives())
    five = [(f"01/01/06 {10 + m // 60:02d}:{m % 60:02d}", float(m // 5)) for m in range(0, 120, 5) if m != 15]
    files = {
        "Actual_38.55_-75.15_2006_UPV_49MW_5_Min.csv": solar_file(five),
        "DA_38.55_-75.15_2006_UPV_49MW_60_Min.csv": solar_file([("01/01/06 10:00", 22.4), ("01/01/06 11:00", 25.5)]),
        "HA4_38.55_-75.15_2006_UPV_49MW_60_Min.csv": solar_file([("01/01/06 10:00", 0.0), ("01/01/06 11:00", 3.0)]),
        "Actual_39.65_-75.65_2006_DPV_28MW_5_Min.csv": solar_file(five),
        "readme.txt": b"",
    }
    plain = list(W.solar_items("de", sorted(files), files.__getitem__, hourly=False))
    assert [it["id"] for it in plain] == ["de_38.55_-75.15_UPV_49MW", "de_39.65_-75.65_DPV_28MW"]
    power = plain[0]["channels"][0]
    assert plain[0]["start"] == CC.seconds("2006-01-01") and len(power[1]) == 365 * 288 and power[2:] == ("MW", "")
    assert power[1][120] == 0 and power[1][122] == 2 and np.isnan(power[1][123]) and np.isnan(power[1][0])
    # The same plant in a second archive of its state (eastern and western) is read once.
    seen = set()
    east = list(W.solar_items("mt-east", sorted(files), files.__getitem__, False, seen))
    west = list(W.solar_items("mt", sorted(files), files.__getitem__, False, seen))
    assert [it["id"] for it in east] == ["mt-east_38.55_-75.15_UPV_49MW", "mt-east_39.65_-75.65_DPV_28MW"] and west == []
    hourly = list(W.solar_items("de", [n for n in sorted(files) if "38.55" in n], files.__getitem__, hourly=True))[0]
    assert [(c[0], c[3]) for c in hourly["channels"]] == [("power", "target"), ("day_ahead_forecast", "known"),
                                                         ("four_hour_ahead_forecast", "")]
    mean = channel(hourly, "power")[1]
    assert len(mean) == 8760 and mean[10] == pytest.approx(np.mean([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]))   # the hour of 10:00
    assert mean[11] == pytest.approx(17.5) and np.isnan(mean[9])
    assert channel(hourly, "day_ahead_forecast")[1][11] == pytest.approx(25.5)
    with pytest.raises(ValueError, match="no day-ahead"):                         # the second plant has no forecast file
        list(W.solar_items("de", sorted(files), files.__getitem__, hourly=True))


def test_block_means_skip_the_holes():
    np.testing.assert_allclose(W.block_mean([1, 3, np.nan, 5, np.nan, np.nan, 7], 2), [2, 5, np.nan])


# ---------------------------------------------------------------- Azure
# Real rows of vm_cpu_readings-file-100-of-195.csv.gz (no header line; carriage returns).
AZURE = ("1321200,3VTOvbhKF3fLGXDa5XKeXMzvcBLA7pkbWwMZg/7QqXkep/ijjVfe8GXXJC0szATK,0.91706428710881993,1.8619938803279521,1.1666986956289671\r\n"
         "1321200,LTL8j7ZbCeEk8aOriHORsRa6QTpayzXltdzvhsdSeJamIus3b26GPtwKgr/aZe2D,12.529764453807291,13.739096521667438,13.324370692437592\r\n"
         "1321500,3VTOvbhKF3fLGXDa5XKeXMzvcBLA7pkbWwMZg/7QqXkep/ijjVfe8GXXJC0szATK,0.5,2.5,1.5\r\n"
         "1322100,zI4MmZ1rlyKMl7KPbV8f9jeLRilnf0Rf7egTF5VGzK4r88+adKSf5faahqQN6KJr,4.6623925570474576,51.555222553326082,11.986321444150544\r\n")


def test_azure_files_in_a_row_and_readings_on_the_grid():
    run = W.azure_run(np.random.default_rng(W.SEED))
    assert list(run) == list(W.azure_run(np.random.default_rng(W.SEED))) and len(run) == W.AZURE_RUN
    assert run[0] >= 1 and run[-1] <= W.AZURE_FILES and list(run) == list(range(run[0], run[0] + W.AZURE_RUN))
    kinds = {"timestamp": np.int64, "vm": str, "min": np.float32, "max": np.float32, "avg": np.float32}
    frame = pd.read_csv(io.StringIO(AZURE), header=None, names=list(W.AZURE_COLUMNS), dtype=kinds)
    vms = pd.Index(["3VTOvbhKF3fLGXDa5XKeXMzvcBLA7pkbWwMZg/7QqXkep/ijjVfe8GXXJC0szATK",
                    "zI4MmZ1rlyKMl7KPbV8f9jeLRilnf0Rf7egTF5VGzK4r88+adKSf5faahqQN6KJr"])
    at, step, values = W.azure_readings(frame, vms, 1321200)
    assert at.tolist() == [0, 0, 1] and step.tolist() == [0, 1, 3]                # the machine not drawn is left
    np.testing.assert_allclose(values[0], [0.917064, 1.166699, 1.861994], rtol=1e-5)   # min, avg, max
    grid = np.full((2, 4, 3), np.nan, dtype=np.float32)
    grid[at, step] = values
    items = list(W.azure_items(vms, grid))
    assert items[0]["start"] is None and [c[0] for c in items[0]["channels"]] == ["cpu_min", "cpu_avg", "cpu_max"]
    np.testing.assert_allclose(items[0]["channels"][2][1], [1.861994, 2.5, np.nan, np.nan], rtol=1e-5)
    np.testing.assert_allclose(items[1]["channels"][1][1], [np.nan, np.nan, np.nan, 11.986321], rtol=1e-5)
    with pytest.raises(ValueError, match="off the 5-minute grid"):
        W.azure_readings(frame.assign(timestamp=frame["timestamp"] + 7), vms, 1321200)
    with pytest.raises(ValueError):                                               # a reading before the run
        W.azure_readings(frame, vms, 1321500)


# ---------------------------------------------------------------- CESNET
def test_a_cesnet_file_lands_on_the_real_clock_with_its_days_off(monkeypatch):
    # The time ids are consecutive, the windows are not: one is skipped after id 2, another drifts by seconds.
    times = pd.read_csv(io.StringIO("id_time,time\n0,2023-11-16 23:33:49+01:00\n1,2023-11-16 23:43:49+01:00\n"
                                    "2,2023-11-16 23:53:49+01:00\n3,2023-11-17 00:13:52+01:00\n4,2023-11-17 00:23:52+01:00\n"))
    start, position = W.cesnet_clock(times, 600)
    assert start == CC.seconds("2023-11-16 22:33:49") and position.tolist() == [0, 1, 2, 4, 5]
    off = W.cesnet_days_off(start, 6, 600, ["2023-11-17", "2023-11-18"])           # the holiday starts at local midnight
    assert off.tolist() == [0, 0, 0, 1, 1, 1]
    text = ("id_time,n_flows,n_packets,n_bytes,n_dest_asn,n_dest_ports,n_dest_ip,tcp_udp_ratio_packets,tcp_udp_ratio_bytes,"
            "dir_ratio_packets,dir_ratio_bytes,avg_duration,avg_ttl\n"
            "1,14,96,11462,12.0,13.0,12.0,1.0,1.0,0.51,0.54,3.84,177.36\n"
            "3,14,53,6413,11.0,12.0,12.0,0.87,0.87,0.51,0.55,0.78,109.57\n"
            "9,1,1,1,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0\n")                       # an id the clock does not know
    frame = pd.read_csv(io.StringIO(text))
    assert W.cesnet_item("ip_100610", frame, position, start, off) is None        # too few rows for an item
    monkeypatch.setattr(W, "CESNET_LEAST", 2)
    item = W.cesnet_item("ip_100610", frame, position, start, off)
    assert item["id"] == "ip_100610" and item["start"] == start and len(item["channels"]) == 13
    # From the first to the last row: a covered window without a row had no traffic (0 bytes, no ratio);
    # the window the collection skipped (step 3) is a hole in every channel.
    np.testing.assert_allclose(channel(item, "n_bytes")[1], [np.nan, 11462, 0, np.nan, 6413, np.nan])
    np.testing.assert_allclose(channel(item, "avg_ttl")[1], [np.nan, 177.36, np.nan, np.nan, 109.57, np.nan], rtol=1e-6)
    calendar = channel(item, "day_off")
    assert calendar[3] == "known" and channel(item, "n_flows")[3] == ""
    np.testing.assert_allclose(calendar[1], [np.nan, 0, 0, np.nan, 1, np.nan])
    # An address with traffic on too few of its windows keeps its counts and its calendar only;
    # with traffic on hardly any, it is not an item.
    monkeypatch.setattr(W, "CESNET_DENSE", 0.9)
    sparse = W.cesnet_item("ip_100610", frame, position, start, off)
    assert [c[0] for c in sparse["channels"]] == ["n_flows", "n_packets", "n_bytes", "n_dest_asn", "n_dest_ports",
                                                  "n_dest_ip", "day_off"]
    monkeypatch.setattr(W, "CESNET_ACTIVE", 0.7)
    assert W.cesnet_item("ip_100610", frame, position, start, off) is None      # 2 rows on 3 covered windows
    with pytest.raises(ValueError, match="one step"):
        W.cesnet_clock(times.assign(time=["2023-11-16 23:33:49+01:00"] * 5), 600)


# ---------------------------------------------------------------- M-Lab
def test_mlab_folders_and_daily_records():
    folders = ["v0/EU/FR/2020/", "v0/EU/FR/2021/", "v0/EU/FR/FR-20R/", "v0/EU/FR/FR-IDF/", "v0/EU/FR/asn/"]
    assert W.mlab_split(folders, "v0/EU/FR/") == (["2020", "2021"], ["v0/EU/FR/FR-20R/", "v0/EU/FR/FR-IDF/"])
    assert W.mlab_split(["v0/AF/", "v0/EU/", "v0/asn/"], "v0/") == ([], ["v0/AF/", "v0/EU/"])
    day = lambda date, bucket, median, tests: {
        "bucket_max": 5.62, "bucket_min": bucket, "continent_code": "EU", "country_code": "FR", "date": date,
        "dl_LOG_AVG_rnd1": 40.434, "dl_LOG_AVG_rnd2": 40.323, "dl_frac_bucket": 0.041, "dl_samples_bucket": 899,
        "dl_samples_day": tests, "download_AVG": 152.919, "download_MAX": 6911.193, "download_MED": median,
        "download_MIN": 0.008, "download_Q25": 10.886, "download_Q75": 183.481, "download_minRTT_MED": 18.925,
        "ul_LOG_AVG_rnd1": 10.555, "ul_samples_day": 17858, "upload_AVG": 84.788, "upload_MED": 15.761,
        "upload_Q25": 0.869, "upload_Q75": 92.157, "upload_minRTT_MED": None, "year": 2023}
    records = [day("2023-01-03", 0, 44.0, 23000), day("2023-01-01", 0, 43.356, 22042), day("2023-01-01", 1.78, 43.356, 22042)]
    item = W.mlab_item("v0/EU/FR/", records)
    assert item["id"] == "EU/FR" and item["start"] == CC.seconds("2023-01-01") and len(item["channels"]) == 14
    median = channel(item, "download_median")
    np.testing.assert_allclose(median[1], [43.356, np.nan, 44.0], rtol=1e-6)        # one value per day, a hole on the 2nd
    assert median[2] == "Mbit/s" and channel(item, "download_min_rtt")[2] == "ms"
    np.testing.assert_allclose(channel(item, "download_tests")[1], [22042, np.nan, 23000])
    assert np.isnan(channel(item, "upload_min_rtt")[1]).all()                      # null in the record
    assert W.mlab_item("v0/AN/", []) is None and W.mlab_item("v0/EU/", records)["id"] == "EU"


# ---------------------------------------------------------------- Tor Metrics
RELAY = """# The Tor Project
#
# URL: https://metrics.torproject.org/userstats-relay-country.csv?start=2024-01-01&end=2024-03-31
#
date,country,users,lower,upper,frac
2024-01-01,,3864305,,,72
2024-01-01,??,11643,,,72
2024-01-01,na,244,92,376,72
2024-01-03,na,250,92,376,72
2024-01-01,ae,4981,2718,7445,72
"""
BRIDGE = """date,country,users,frac
2024-01-01,,127036,100
2024-01-02,na,5,100
2024-01-03,na,7,100
"""
TORPERF = """date,filesize,source,server,q1,md,q3
2024-01-01,51200,op-de8a,onion,0.98,1.66,2.8
2024-01-01,51200,op-de8a,public,0.23,0.43,0.8
2024-01-02,51200,op-de8a,public,0.25,0.45,
"""


def test_tidy_tables_become_items_per_key():
    read = lambda text: pd.read_csv(io.StringIO(text), comment="#", keep_default_na=False, na_values=[""])
    items = {it["id"]: it for it in W.tor_users(read(RELAY), read(BRIDGE))}
    assert sorted(items) == ["users:??", "users:ae", "users:all", "users:na"]       # Namibia is a country, not a hole
    namibia = items["users:na"]
    assert namibia["start"] == CC.seconds("2024-01-01")
    np.testing.assert_allclose(channel(namibia, "relay_users")[1], [244, np.nan, 250])
    np.testing.assert_allclose(channel(namibia, "bridge_users")[1], [np.nan, 5, 7])
    np.testing.assert_allclose(channel(items["users:all"], "bridge_users")[1], [127036])
    with pytest.raises(ValueError, match="both kinds"):                             # two tables that never meet
        list(W.tor_users(read(RELAY), read(BRIDGE.replace("2024", "2019"))))
    perf = list(W.long_items(read(TORPERF), ("filesize", "source", "server"), ("q1", "md", "q3"), "torperf"))
    assert [it["id"] for it in perf] == ["torperf:51200:op-de8a:onion", "torperf:51200:op-de8a:public"]
    np.testing.assert_allclose(perf[1]["channels"][2][1], [0.8, np.nan])
    whole = list(W.long_items(read("date,relays,bridges\n2024-01-02,8235,2000\n2024-01-01,8197,1991\n"), (),
                              ("relays", "bridges"), "networksize"))
    assert len(whole) == 1 and whole[0]["id"] == "networksize" and whole[0]["channels"][0][1].tolist() == [8197, 8235]
    assert {t for t, _, _ in W.TOR_TABLES}.isdisjoint(W.TOR_USERS) and len({t for t, _, _ in W.TOR_TABLES}) == len(W.TOR_TABLES)


# ---------------------------------------------------------------- Steam
def test_players_come_with_the_price_of_the_day():
    frame = pd.read_csv(io.StringIO("Time,Playercount\r\n2017-12-14 00:05,8726\r\n2017-12-14 00:10,8517\r\n"
                                    "2017-12-14 00:22,\r\n2017-12-14 00:21,8300\r\n2017-12-14 00:20,8400\r\n"
                                    "2017-12-14 01:00,9000\r\n"))
    start, players = W.steam_players(frame, 300)
    assert start == CC.seconds("2017-12-14 00:05") and len(players) == 12
    # 00:20, 00:21 and 00:22 fall in one step: the later reading stays, the empty one replaces nothing.
    np.testing.assert_allclose(players[:4], [8726, 8517, np.nan, 8300])
    assert players[11] == 9000 and np.isnan(players[4:11]).all()
    first, hourly = W.steam_hourly(start, players)
    assert first == CC.seconds("2017-12-14 00:00") and len(hourly) == 2
    np.testing.assert_allclose(hourly, [(8726 + 8517 + 8300) / 3, 9000])
    alone = W.steam_item("10", start, players, 300, role="")
    assert alone["id"] == "app_10" and [(c[0], c[3]) for c in alone["channels"]] == [("players", "")]
    # Hourly players over two days, a price history that starts on the second day.
    price = pd.read_csv(io.StringIO("Date,Initialprice,Finalprice,Discount\r\n2019-04-08,19.99,19.99,0\n2019-04-07,19.99,9.99,50\n"))
    hours = np.arange(72, dtype=np.float32)
    item = W.steam_item("10090", CC.seconds("2019-04-06"), hours, 3600, price)
    assert [(c[0], c[2], c[3]) for c in item["channels"]] == [("players", "", "target"), ("price", "USD", "known"),
                                                             ("discount", "%", "known")]
    discount, cost = channel(item, "discount")[1], channel(item, "price")[1]
    assert np.isnan(discount[:24]).all() and (discount[24:48] == 50).all() and (discount[48:] == 0).all()
    np.testing.assert_allclose(cost[[23, 24, 47, 48]], [np.nan, 9.99, 9.99, 19.99], rtol=1e-6)
    with pytest.raises(ValueError, match="meets no day"):
        W.steam_item("10090", CC.seconds("2018-01-01"), hours, 3600, price)
    assert len(W.steam_item("570", 0, hours, 3600, None)["channels"]) == 1          # a free game: players alone


# ---------------------------------------------------------------- counting what came
def test_a_fifth_of_the_files_missing_is_an_error(monkeypatch, tmp_path, capsys):
    def fake(url, path, **kw):
        if "missing" in url:
            raise IOError("HTTP Error 404")
        return path

    monkeypatch.setattr(W, "fetch", fake)
    pairs = [(f"https://example.org/{i}", tmp_path / str(i)) for i in range(5)] + [("https://example.org/missing", tmp_path / "m")]
    paths = W.fetch_all(pairs, "toy")
    assert paths[:5] == [p for _, p in pairs[:5]] and paths[5] is None and "toy: 5 of 6 files" in capsys.readouterr().out
    assert W.fetch_all(pairs, "toy", workers=3)[5] is None
    with pytest.raises(IOError, match="3 of 5"):
        W.fetch_all(pairs[:3] + [("https://example.org/missing/a", tmp_path / "a"), pairs[5]], "toy")


def test_an_empty_subset_is_an_error_and_every_collector_says_what_it_is(tmp_path):
    with pytest.raises(RuntimeError, match="no series written"):
        W.emit(tmp_path, "toy_D", [], "D", "web", "CC0-1.0", "https://example.org")
    entry = W.emit(tmp_path, "toy_D", [{"id": "a", "start": 0, "channels": [("views", np.arange(20.0), "", "")]}], "D",
                   "web", "CC0-1.0", "https://example.org")
    assert entry["n_series"] == 1 and CC.done(tmp_path, "toy_D")
    assert set(W.FETCHERS) == {"wikipedia_dumps", "wiki_daily_100k", "azure_vm_2019", "ushcn", "nrel_solar", "cesnet_more",
                               "mlab", "tor_metrics", "steam", "boom"}
    for name, collector in W.FETCHERS.items():
        first = collector.__doc__.strip().splitlines()[0]
        assert first.endswith(".") and len(first) < 120, name
    # None of the mandatory exclusions is a collector here: no Redset, Bitbrains, BizITObs, M4, M5, mixes.
    # BOOM is collected without the datasets fev-bench evaluates on (BOOM_HELD).
    source = (SCRIPTS / "collect_web.py").read_text().lower()
    for banned in ("redset", "bitbrains", "bizitobs", "tsmixup", "dominick"):
        assert banned not in source, banned


def test_boom_leaves_out_what_fev_bench_evaluates_on_its_twins_and_the_dates_of_its_test_windows():
    taxonomy = {"ds-619-T": {}, "ds-12-T": {}, "ds-3-T": {}, "ds-1975-H": {}, "ds-7-H": {}, "ds-1064-5T": {}}
    assert W.boom_names(taxonomy) == {"T": ["ds-3-T", "ds-12-T"], "H": ["ds-7-H"]}
    assert len(W.BOOM_HELD) == 15 and len(W.BOOM_TWINS) == 144 and not W.BOOM_HELD & W.BOOM_TWINS
    lo, hi = W.BOOM_TEST[0]
    # Hourly steps from five hours before a test period to five hours after it: the steps inside go, and one either side.
    start, n = lo - 5 * 3600, (hi - lo) // 3600 + 10
    assert W.boom_stretches(start, 3600, n) == [(0, 5), (n - 4, n)]
    assert W.boom_stretches(hi + 3600, 3600, 30) == [(0, 30)] and W.boom_stretches(lo, 60, 30) == []
    when = CC.seconds("2024-08-01T00:00:00")
    alone, = W.boom_items("ds-3-T", "2024-08-01T00:00:00", [1.0, 2.0, 4.0], "count")
    assert alone["id"] == "ds-3-T/0" and alone["start"] == when and len(alone["channels"]) == 1
    wide, = W.boom_items("ds-7-H", "2024-08-01T00:00:00", [[1.0, 2.0], [3.0, 5.0]], "gauge")
    assert [(name, row.tolist(), role) for name, row, _, role in wide["channels"]] == [
        ("gauge", [1.0, 2.0], ""), ("gauge", [3.0, 5.0], "")]
    stamp = str(np.datetime64(start, "s"))                               # the source writes its dates as text
    cut = list(W.boom_items("ds-7-H", stamp, np.arange(2.0 * n).reshape(2, n), "gauge"))
    assert [it["id"] for it in cut] == ["ds-7-H/0", f"ds-7-H/{n - 4}"] and cut[1]["start"] == start + (n - 4) * 3600
    assert cut[1]["channels"][1][1].tolist() == np.arange(2.0 * n).reshape(2, n)[1, n - 4:].tolist()
    with pytest.raises(ValueError, match="3 dimensions"):
        list(W.boom_items("ds-8-H", "2024-07-16", np.zeros((2, 2, 2)), "gauge"))
