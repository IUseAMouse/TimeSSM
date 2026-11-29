"""
fetch_sources_d.emit_items: a subset written from items keeps, for every stored series, its
item, channel, name, unit, role and where it starts on the item's time axis; the items come
back as multivariate groups; older identity files, without roles, still read.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

from timessm import sidecar

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
import sys  # noqa: E402

sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_first as FD  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402


def test_items_keep_their_structure(tmp_path):
    rng = np.random.default_rng(0)
    T = 200
    flow, rain = rng.gamma(2.0, size=T), rng.gamma(1.0, size=T)
    flow[:7] = np.nan                                  # the gauge starts a week late
    temp = np.full(T, 12.0)                            # constant: dropped
    items = [
        {"id": "catchment_a", "start": 1_000_000, "channels": [
            ("streamflow", flow, "mm/d", "target"), ("precipitation", rain, "mm/d", "known"),
            ("temperature", temp, "degC", "known")]},
        {"id": "catchment_empty", "start": None, "channels": [("streamflow", np.full(T, np.nan), "", "target")]},
        {"id": "catchment_b", "start": None, "channels": [
            ("streamflow", rng.gamma(2.0, size=T), "mm/d", "target"), ("precipitation", rain + 1, "mm/d", "known")]},
    ]
    entry = CC.emit_items(tmp_path, "toy_D", items, "D", "hydrology", "CC-BY-4.0", "https://example.org")
    assert entry["n_series"] == 4 and entry["n_items"] == 2
    assert entry["dropped"] == {"temperature": 1, "streamflow": 1}     # the constant one, the empty one
    assert entry["channels"] == {"precipitation": "known", "streamflow": "target"}
    side = sidecar.load(tmp_path, "toy_D")
    assert side["items"].tolist() == ["catchment_a", "catchment_b"]
    assert side["start"].tolist() == [1_000_000, sidecar.NO_DATE] and side["width"].tolist() == [3, 2]
    assert side["item"].tolist() == [0, 0, 1, 1] and side["channel"].tolist() == [0, 1, 0, 1]
    assert side["shift"].tolist() == [7, 0, 0, 0]
    assert side["role"].tolist() == ["target", "known", "target", "known"]
    assert side["unit"].tolist() == ["mm/d"] * 4
    values = np.load(tmp_path / "toy_D.values.npy")
    offsets = np.load(tmp_path / "toy_D.offsets.npy")
    np.testing.assert_allclose(values[offsets[0]:offsets[1]], flow[7:].astype(np.float32))
    # The items come back as groups of series sharing a time axis.
    assert sidecar.groups(side) == [[(0, 7), (1, 0)], [(2, 0), (3, 0)]]
    assert json.loads((tmp_path / "manifest.json").read_text())["toy_D"]["license"] == "CC-BY-4.0"
    # A selection of series keeps their roles; an identity file written before roles existed reads.
    assert sidecar.kept(side, np.array([1, 3]))["role"].tolist() == ["known", "known"]
    sidecar.save(tmp_path, "old", items=["x"], start=[0], freq=["H"], width=[1], item=[0], channel=[0], shift=[0])
    old = sidecar.load(tmp_path, "old")
    assert "role" not in old and "role" not in sidecar.kept(old, np.array([0]))


def test_retail_rows_become_hourly_items_with_their_drivers():
    import pandas as pd
    rows = []
    for store, product, days in ((0, 7, ["2024-03-28", "2024-03-29", "2024-03-31"]), (1, 7, ["2024-03-28", "2024-03-29"])):
        for k, day in enumerate(days):
            rows.append({"store_id": store, "product_id": product, "dt": day,
                         "hours_sale": [float(h + k) for h in range(24)], "hours_stock_status": [h % 2 for h in range(24)],
                         "discount": 1.0 - 0.1 * k, "holiday_flag": k % 2, "activity_flag": 0, "precpt": 2.0 * k,
                         "avg_temperature": 20.0 + k, "avg_humidity": 60.0, "avg_wind_level": 1.5})
    items = list(FD.fresh_items(pd.DataFrame(rows[::-1])))             # rows in any order
    assert [it["id"] for it in items] == ["store0_product7", "store1_product7"]
    first = dict((c[0], c) for c in items[0]["channels"])
    assert items[0]["start"] == CC.seconds("2024-03-28") and len(first["sales"][1]) == 4 * 24
    np.testing.assert_allclose(first["sales"][1][:24], np.arange(24))
    assert np.isnan(first["sales"][1][48:72]).all() and np.isnan(first["temperature"][1][48:72]).all()   # the missing day
    np.testing.assert_allclose(first["sales"][1][72:], np.arange(24) + 2)
    np.testing.assert_allclose(first["discount"][1][24:48], 0.9)
    assert first["sales"][3] == "target" and first["stock_status"][3] == "past" and first["promotion"][3] == "known"


def test_long_rows_become_items_on_a_regular_grid():
    codes = np.array([1, 0, 1, 0, 1])
    when = np.array([7200, 0, 0, 3600, 14400])                         # item 1 misses its hour 3
    values = np.arange(10, dtype=np.float32).reshape(5, 2)
    items = list(FD.quito_items(codes, ["a", "b"], when, values, 3600))
    assert [it["id"] for it in items] == ["a", "b"] and items[1]["start"] == 0
    b = items[1]["channels"][0][1]
    assert len(b) == 5 and b[0] == 4 and b[2] == 0 and b[4] == 8 and np.isnan(b[1]) and np.isnan(b[3])


def test_a_building_comes_with_the_weather_of_its_county():
    import pandas as pd
    import pytest
    # The load in Eastern time, stamped with the start of its hour; the weather in the local
    # standard time of a county `behind` hours behind, stamped with the end of its hour.
    first = pd.Timestamp("2018-01-01 00:00")
    hours = pd.date_range(first, periods=48, freq="h")                       # Eastern, start of the hour
    load = pd.DataFrame({"timestamp": hours[::-1], "11": np.arange(48.0)[::-1], "22": np.arange(48.0)[::-1] * 2})

    def weather_of(behind):                                                  # weather hour i = load hour i
        local_end = hours + pd.Timedelta(hours=1) - pd.Timedelta(hours=behind)
        return pd.DataFrame({"date_time": local_end.astype(str),
                             **{col: np.arange(48.0) + k for k, (col, _, _) in enumerate(FD.WEATHER)}})

    for behind in (0, 1, 3, 5):
        on_load, on_weather = FD.on_one_clock("comstock_amy2018", "G0100", load, weather_of(behind), behind)
        items = list(FD.building_items("comstock_amy2018", "G0100", on_load, on_weather, np.random.default_rng(0)))
        assert sorted(it["id"] for it in items) == ["comstock_amy2018_G0100_11", "comstock_amy2018_G0100_22"]
        it = [i for i in items if i["id"].endswith("_22")][0]
        names = [c[0] for c in it["channels"]]
        assert names == ["load", "temperature", "humidity", "wind_speed", "ghi"] and it["start"] == CC.seconds(first)
        np.testing.assert_allclose(it["channels"][0][1], np.arange(48.0) * 2)       # sorted in time
        np.testing.assert_allclose(it["channels"][4][1], np.arange(48.0) + 3)       # each hour with its own weather
        assert [c[3] for c in it["channels"]] == ["target", "known", "known", "known", "known"]
    # Joined stamp for stamp, a county three hours behind is given the weather of two hours later.
    _, wrong = FD.on_one_clock("comstock_amy2018", "G0100", load, weather_of(3), 1)
    np.testing.assert_allclose(wrong[FD.WEATHER[0][0]].to_numpy()[:40], np.arange(40.0) + 2)
    # Two clocks stored differently still meet (microseconds with a zone against strings)...
    zoned = load.assign(timestamp=load["timestamp"].astype("datetime64[us]").dt.tz_localize("UTC"))
    _, again = FD.on_one_clock("comstock_amy2018", "G0100", zoned, weather_of(0), 0)
    np.testing.assert_allclose(again[FD.WEATHER[3][0]].to_numpy(), np.arange(48.0) + 3)
    # ...and a weather table of another year is an error, not a building without weather.
    late = weather_of(0).assign(date_time=(hours + pd.Timedelta(days=400)).astype(str))
    with pytest.raises(ValueError, match="covers 0%"):
        FD.on_one_clock("comstock_amy2018", "G0100", load, late, 0)


def test_every_county_of_the_weather_has_a_clock_and_known_ones_are_right():
    clock = FD.county_clock()
    assert len(clock) > 3100 and set(clock.values()) == {0, 1, 2, 3, 4, 5}
    known = {"G3600610": 0,      # New York County
             "G1700310": 1,      # Cook County, Illinois
             "G1200330": 1,      # Escambia County: the Florida panhandle is on Central time
             "G4701570": 1, "G4700930": 0,     # Tennessee: Memphis on Central time, Knoxville on Eastern
             "G4801410": 2,      # El Paso County: the western tip of Texas is on Mountain time
             "G0400130": 2,      # Maricopa County, Arizona
             "G4100450": 2,      # Malheur County: Oregon's county on Mountain time
             "G0600370": 3,      # Los Angeles County
             "G1600550": 3, "G1600010": 2,     # Idaho: the north on Pacific time, Boise on Mountain
             "G0200200": 4,      # Anchorage
             "G1500030": 5}      # Honolulu
    assert {c: clock[c] for c in known} == known


def test_the_response_lag_finds_the_clock_and_a_stock_off_its_clock_is_refused():
    import pandas as pd
    import pytest
    rng = np.random.default_rng(0)
    index = pd.date_range("2018-01-01", periods=8759, freq="h")
    weather_noise = np.convolve(rng.normal(size=8759 + 24), np.ones(24) / 24, mode="valid")[:8759]
    temperature = pd.Series(15 + 10 * np.sin(2 * np.pi * (index.hour - 9) / 24) + 8 * weather_noise * 5, index=index)
    schedule = np.where((index.hour >= 8) & (index.hour < 18) & (index.day_of_week < 5), 30.0, 5.0)

    def load_after(hours):                       # a building that answers the temperature `hours` later
        return pd.Series(schedule + 2.0 * np.roll(temperature.to_numpy(), hours) + rng.normal(0, 0.5, 8759), index=index)

    assert abs(FD.response_lag(load_after(0), temperature)) < 0.3
    assert abs(FD.response_lag(load_after(1), temperature) + 1) < 0.3
    assert abs(FD.response_lag(load_after(3), temperature) + 3) < 0.3
    # A stock whose zones sit where they were measured passes and says so...
    behind = np.array([0] * 6 + [3] * 6)
    said = FD.clock_verdict("comstock_amy2018", [-0.3, -0.2, -0.25, -0.2, -0.3, -0.25] * 2, behind)
    assert "-0.25 h" in said and "apart between the West and the East" in said
    # ...one whose western zones answer three hours away from the eastern ones does not...
    with pytest.raises(ValueError, match="not converted|not on one clock"):
        FD.clock_verdict("comstock_amy2018", [-0.25] * 6 + [-3.25] * 6, behind)
    # ...nor one that is an hour off everywhere.
    with pytest.raises(ValueError, match="not on one clock"):
        FD.clock_verdict("comstock_amy2018", [0.8] * 12, behind)


def test_the_runner_finds_every_collector_and_plain_series_get_an_identity_too(tmp_path):
    assert {"freshretail", "quito", "buildings_weather"} <= set(RUN.FETCHERS)
    # What a build runs is a list kept by hand, and every name of it is a collector.
    assert {"freshretail", "quito", "buildings_weather"} <= set(RUN.validated()) <= set(RUN.FETCHERS)
    rng = np.random.default_rng(0)
    entry = CC.emit_series(tmp_path, "plain_H", [rng.normal(size=50), np.full(50, 3.0), rng.normal(size=40)],
                           "H", "test", "CC0-1.0", "https://example.org", names=["a", "flat", "c"])
    assert entry["n_series"] == 2 and entry["n_items"] == 2
    assert sidecar.load(tmp_path, "plain_H")["items"].tolist() == ["a", "c"]


def test_a_frequency_the_corpus_cannot_read_is_refused_when_the_subset_is_written(tmp_path):
    import pytest
    item = [{"id": "a", "start": None, "channels": [("x", np.arange(40.0), "", "")]}]
    with pytest.raises(ValueError, match="not recognised"):
        CC.emit_items(tmp_path, "odd", item, "fortnight", "test", "CC0-1.0", "https://example.org")
    assert CC.emit_items(tmp_path, "fine_10T", item, "10T", "test", "CC0-1.0", "https://example.org")["n_series"] == 1
