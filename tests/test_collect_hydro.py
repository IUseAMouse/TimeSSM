"""
collect_hydro: the parsing of each source, on inputs that copy real header lines and real rows
(sampled on 2026-11-29); the gauges of the Saugeen river basin, the readings flagged by their
source and the windows of the test benchmarks are left out. No network.
"""

import base64
import io
import json
import struct
import sys
import tarfile
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timessm import sidecar

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_hydro as H  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

DAY = 86400

# ---------------------------------------------------------------- Caravan
# Caravan-csv/timeseries/csv/camels/camels_05495500.csv: its header and four of its rows.
CARAVAN_HEADER = ("date,dewpoint_temperature_2m_max,dewpoint_temperature_2m_mean,dewpoint_temperature_2m_min,"
                  "potential_evaporation_sum_ERA5_LAND,potential_evaporation_sum_FAO_PENMAN_MONTEITH,"
                  "snow_depth_water_equivalent_max,snow_depth_water_equivalent_mean,snow_depth_water_equivalent_min,"
                  "streamflow,surface_net_solar_radiation_max,surface_net_solar_radiation_mean,"
                  "surface_net_solar_radiation_min,surface_net_thermal_radiation_max,surface_net_thermal_radiation_mean,"
                  "surface_net_thermal_radiation_min,surface_pressure_max,surface_pressure_mean,surface_pressure_min,"
                  "temperature_2m_max,temperature_2m_mean,temperature_2m_min,total_precipitation_sum,"
                  "u_component_of_wind_10m_max,u_component_of_wind_10m_mean,u_component_of_wind_10m_min,"
                  "v_component_of_wind_10m_max,v_component_of_wind_10m_mean,v_component_of_wind_10m_min,"
                  "volumetric_soil_water_layer_1_max,volumetric_soil_water_layer_1_mean,volumetric_soil_water_layer_1_min,"
                  "volumetric_soil_water_layer_2_max,volumetric_soil_water_layer_2_mean,volumetric_soil_water_layer_2_min,"
                  "volumetric_soil_water_layer_3_max,volumetric_soil_water_layer_3_mean,volumetric_soil_water_layer_3_min,"
                  "volumetric_soil_water_layer_4_max,volumetric_soil_water_layer_4_mean,volumetric_soil_water_layer_4_min")
CARAVAN_ROWS = """\
1980-12-30,-0.19,-2.08,-5.11,1.24,0.33,3.87,3.46,2.87,,204.01,41.31,0.0,-13.63,-38.12,-63.11,100.19,99.33,98.39,5.23,0.86,-4.4,0.0,2.92,0.01,-1.0,4.0,2.15,-1.66,0.34,0.34,0.33,0.31,0.31,0.31,0.25,0.25,0.25,0.3,0.3,0.3
1980-12-31,-0.22,-1.73,-2.43,1.69,0.58,2.89,2.66,2.38,,248.77,51.15,0.0,-12.08,-37.19,-73.42,99.33,98.82,98.34,4.1,1.3,-0.46,0.03,3.14,2.55,2.11,-0.61,-2.58,-3.41,0.34,0.34,0.34,0.31,0.31,0.31,0.25,0.25,0.25,0.3,0.3,0.3
1981-01-01,-1.43,-4.39,-10.12,2.83,0.75,2.64,2.38,2.26,0.04,216.64,42.74,0.0,-9.56,-37.52,-90.43,100.19,99.62,99.18,3.75,0.51,-2.6,0.43,4.29,3.07,1.92,-1.19,-2.67,-5.42,0.34,0.33,0.33,0.31,0.31,0.31,0.25,0.25,0.25,0.3,0.3,0.3
1981-01-02,-6.28,-8.06,-10.21,2.08,0.5,2.25,2.16,2.06,0.03,370.92,87.59,0.0,-43.04,-81.05,-116.97,100.17,99.76,99.14,2.6,-1.44,-4.51,0.0,2.53,1.51,0.13,2.81,0.63,-2.24,0.33,0.33,0.32,0.31,0.31,0.31,0.25,0.25,0.25,0.3,0.3,0.3
"""
# attributes_other_grdc.csv of the GRDC extension: its header, three of its rows and a Canadian neighbour.
GRDC_PLACES = """\
gauge_id,area,country,gauge_lat,gauge_lon,gauge_name
GRDC_1159100,786037.2386959121,South Africa,-28.7563,17.7188,"ORANGE RIVER, VIOOLSDRIF (27811003)"
GRDC_4234680,923.391358,Canada,44.6729,-81.2604,"SAUBLE RIVER, SAUBLE FALLS"
GRDC_4234700,3734.0148509964397,Canada,44.4562,-81.3271,"SAUGEEN RIVER, NEAR PORT ELGIN"
GRDC_4234701,2101.54762300856,Canada,44.1188,-81.1146,"SAUGEEN RIVER, NEAR WALKERTON"
GRDC_4234720,178.505135,Canada,44.1146,-81.0188,"CARRICK CREEK, NEAR CARLSRUHE"
"""
HYSETS_PLACES = """\
gauge_id,gauge_name,country,gauge_lat,gauge_lon,area
hysets_01013500,"Fish River near Fort Kent, Maine",United States of America,47.23739,-68.58264,2297.683154625437
hysets_02FC011,CARRICK CREEK NEAR CARLSRUHE,Canada,44.11467,-81.01881,163.0
hysets_02FC016,SAUGEEN RIVER ABOVE DURHAM,Canada,44.19075,-80.80108,329.0
"""


def test_the_gauges_of_the_saugeen_basin_are_recognised_by_number_name_or_place():
    # Water Survey of Canada numbers, as HYDAT, HYSETS and the HYSETS part of Caravan write them.
    for gauge in ("02FC002", "hysets_02FC011", "hysets_02FC016", "hysets_02FC021", "02fc001"):
        assert H.saugeen(gauge)
    # GRDC renumbers its stations: the Walkerton gauge (the test series itself) by its name,
    # a tributary by its name, an unnamed neighbour by its place.
    assert H.saugeen("GRDC_4234701", "SAUGEEN RIVER, NEAR WALKERTON", 44.1188, -81.1146)
    assert H.saugeen("GRDC_4234720", "CARRICK CREEK, NEAR CARLSRUHE", 44.1146, -81.0188)
    assert H.saugeen("GRDC_0000000", "SOME CREEK", 44.2, -81.0) and H.saugeen("x", "Teeswater River near Paisley")
    # Other basins stay: a gauge elsewhere in Ontario, the Sauble north of the basin, a US gauge
    # whose number merely contains the letters.
    assert not H.saugeen("hysets_02GA010") and not H.saugeen("hysets_01013500", "Fish River", 47.2, -68.6)
    assert not H.saugeen("GRDC_4234680", "SAUBLE RIVER, SAUBLE FALLS", 44.6729, -81.2604)
    assert not H.saugeen("camels_102FC0") and not H.saugeen("GRDC_1159100", "ORANGE RIVER", "", None)
    places = H.caravan_places(pd.read_csv(io.StringIO(GRDC_PLACES)))
    kept = [g for g, p in places.items() if H.caravan_kept("grdc", g, p)]
    assert kept == ["GRDC_1159100"]                    # the Saugeen gauges, and Canada with them (HYSETS holds it)
    hysets = H.caravan_places(pd.read_csv(io.StringIO(HYSETS_PLACES)))
    assert [g for g, p in hysets.items() if H.caravan_kept("hysets", g, p)] == ["hysets_01013500"]
    assert not H.caravan_kept("hysets", "hysets_09999999", None)      # a gauge the attributes do not describe


def test_a_basin_table_becomes_a_daily_item_from_its_first_to_its_last_flow():
    frame = pd.read_csv(io.StringIO(CARAVAN_HEADER + "\n" + CARAVAN_ROWS))
    forecast = ("precipitation_forecast_hres", "mm/d", CC.seconds("1981-01-02") // DAY, np.array([7.0, 8.0], dtype=np.float32))
    item = H.caravan_item("camels_05495500", frame, [forecast])
    assert item["id"] == "camels_05495500" and item["start"] == CC.seconds("1981-01-01")     # two days without flow before
    got = {c[0]: c for c in item["channels"]}
    assert list(got) == ["streamflow", "precipitation", "temperature", "net_solar_radiation", "potential_evaporation",
                         "precipitation_forecast_hres"]
    np.testing.assert_allclose(got["streamflow"][1], [0.04, 0.03])
    np.testing.assert_allclose(got["precipitation"][1], [0.43, 0.0])
    np.testing.assert_allclose(got["temperature"][1], [0.51, -1.44])
    np.testing.assert_allclose(got["net_solar_radiation"][1], [42.74, 87.59])
    np.testing.assert_allclose(got["potential_evaporation"][1], [0.75, 0.5])          # the FAO Penman-Monteith column
    # The forecast issued on a day for that day sits on that day; days it does not cover are holes.
    assert np.isnan(got["precipitation_forecast_hres"][1][0]) and got["precipitation_forecast_hres"][1][1] == 7.0
    assert [c[3] for c in item["channels"]] == ["target"] + ["known"] * 5 and got["streamflow"][2] == "mm/d"
    # A day missing from the table is a hole; a gauge without any flow gives nothing.
    gap = pd.concat([frame.iloc[[2]], frame.iloc[[3]].assign(date="1981-01-04")])
    flow = H.caravan_item("x", gap)["channels"][0][1]
    assert len(flow) == 4 and np.isnan(flow[1:3]).all() and np.isclose(flow[3], 0.03)
    assert H.caravan_item("x", frame.iloc[:2]) is None


def stored(raw: bytes, typesize: int) -> bytes:
    """A Blosc chunk kept as it is (flag 0x02): what c-blosc writes when compression gains nothing."""
    return struct.pack("<BBBBIII", 2, 1, 0x02 | 0x01, typesize, len(raw), len(raw), len(raw) + 16) + raw


ZARRAY = ('{"chunks": %s, "compressor": {"blocksize": 0, "clevel": 5, "cname": "lz4", "id": "blosc", "shuffle": 1}, '
          '"dtype": "%s", "fill_value": %s, "filters": null, "order": "C", "shape": %s, "zarr_format": 2}')


def forecast_zip(path: Path, basins, first_date: int, values: np.ndarray, skip_chunk=None) -> None:
    """A MultiMet archive in small: HRES/timeseries.zarr with basin, date, lead_time and one
    array [basin, date, lead] cut in chunks of two basins, as the real one is in chunks of 128."""
    root, (nb, nd, nl) = "HRES/timeseries.zarr", values.shape
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{root}/.zgroup", '{"zarr_format": 2}')
        z.writestr(f"{root}/basin/.zarray", ZARRAY % ("[2]", "<U22", "null", f"[{nb}]"))
        z.writestr(f"{root}/date/.zarray", ZARRAY % (f"[{nd + 2}]", "<i8", "null", f"[{nd}]"))
        z.writestr(f"{root}/date/.zattrs", '{"_ARRAY_DIMENSIONS": ["date"], "calendar": "proleptic_gregorian", "units": "days since 2012-01-01"}')
        z.writestr(f"{root}/lead_time/.zarray", ZARRAY % (f"[{nl}]", "<i8", "null", f"[{nl}]"))
        z.writestr(f"{root}/hres_total_precipitation/.zarray", ZARRAY % (f"[2, {nd}, {nl}]", "<f4", '"NaN"', f"[{nb}, {nd}, {nl}]"))
        names = np.array(list(basins) + [""] * (nb % 2), dtype="<U22")
        for i in range(0, len(names), 2):
            z.writestr(f"{root}/basin/{i // 2}", stored(names[i:i + 2].tobytes(), 88))
        z.writestr(f"{root}/date/0", stored(np.arange(first_date, first_date + nd + 2, dtype="<i8").tobytes(), 8))
        z.writestr(f"{root}/lead_time/0", stored(np.arange(1, nl + 1, dtype="<i8").tobytes(), 8))
        padded = np.concatenate([values, np.zeros((nb % 2, nd, nl), dtype="<f4")]).astype("<f4")
        for i in range(0, len(padded), 2):
            if i // 2 != skip_chunk:
                z.writestr(f"{root}/hres_total_precipitation/{i // 2}.0.0", stored(padded[i:i + 2].tobytes(), 4))


def test_real_blosc_chunks_of_the_forecast_archive_decode():
    # HRES.zip, HRES/timeseries.zarr/date/0 (LZ4, byte shuffle, one stream per byte of the type)
    # and lead_time/0, byte for byte.
    date = base64.b64decode(
        "AgEhCGiUAABolAAAWAIAABQAAAAgAQAA//G1tre4ubq7vL2+v8DBwsPExcbHyMnKy8zNzs/Q0dLT1NXW19jZ2tvc3d7f4OHi4+Tl5ufo6err7O3u"
        "7/Dx8vP09fb3+Pn6+/z9/v8AAQIDBAUGBwgJCgsMDQ4PEBESExQVFhcYGRobHB0eHyAhIiMkJSYnKCkqKywtLi8wMTIzNDU2Nzg5Ojs8PT4/QEFC"
        "Q0RFRkdISUpLTE1OT1BRUlNUVVZXWFlaW1xdXl9gYWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXp7fH1+f4CBgoOEhYaHiImKi4yNjo+QkZKTlJWW"
        "l5iZmpucnZ6foKGio6SlpqeoqaqrrK2ur7CxsrO0AAH//////////////3QfAAEA///////9UAAAAAAAVgAAAB8FAQA3HwYBAOwfBwEA7B8IAQDs"
        "HwkBAOwfCgEA7B8LAQDsHwwBAOwfDQEA7B8OAQDsHw8BAOwfEAEA7B8RAQDsHxIBAB0fAAEA///////9UAAAAAAAHQAAAB8AAQD/////////////"
        "//////////+GUAAAAAAAHQAAAB8AAQD///////////////////////+GUAAAAAAAHQAAAB8AAQD///////////////////////+GUAAAAAAAHQAA"
        "AB8AAQD///////////////////////+GUAAAAAAAHQAAAB8AAQD///////////////////////+GUAAAAAAAHQAAAB8AAQD/////////////////"
        "//////+GUAAAAAAA")
    days = np.frombuffer(H.blosc_decode(date), dtype="<i8")
    assert len(days) == 4749 and (days[:3196] == np.arange(1461, 4657)).all()         # 2016-01-01 .. 2024-09-30
    lead = base64.b64decode("AgEzCFAAAABQAAAAYAAAAAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAcAAAAAAAAA"
                            "CAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAA")
    assert np.frombuffer(H.blosc_decode(lead), dtype="<i8").tolist() == list(range(1, 11))
    raw = np.arange(12, dtype="<f4").tobytes()
    assert H.blosc_decode(stored(raw, 4)) == raw
    with pytest.raises(ValueError, match="only LZ4"):
        H.blosc_decode(struct.pack("<BBBBIII", 2, 1, 0x81, 4, 48, 48, 64) + raw)      # a Zstandard chunk


def test_the_lead_of_one_day_is_read_from_a_zarr_kept_in_a_zip(tmp_path):
    values = np.arange(3 * 5 * 3, dtype="<f4").reshape(3, 5, 3)
    forecast_zip(tmp_path / "a.zip", ["hysets_01013500", "hysets_02FC011", "GRDC_1159100"], 1461, values)
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        basins, first, lead1 = H.zarr_lead_one(z, "HRES/timeseries.zarr", "hres_total_precipitation")
    assert basins == ["hysets_01013500", "hysets_02FC011", "GRDC_1159100"]
    assert first == CC.seconds("2016-01-01") // DAY                                   # 1461 days after 2012-01-01
    np.testing.assert_allclose(lead1, values[:, :, 0])
    # A chunk that holds nothing but fill values is not stored: its basins have no forecast.
    forecast_zip(tmp_path / "b.zip", ["a", "b", "c"], 1461, values, skip_chunk=1)
    with zipfile.ZipFile(tmp_path / "b.zip") as z:
        lead1 = H.zarr_lead_one(z, "HRES/timeseries.zarr", "hres_total_precipitation")[2]
    assert np.isnan(lead1[2]).all() and np.isfinite(lead1[:2]).all()


def daily_table(first: str, days: int, flow_from: int = 0, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({c: rng.gamma(2.0, size=days).round(2) for c in CARAVAN_HEADER.split(",")[1:]})
    frame.loc[:flow_from - 1, "streamflow"] = np.nan
    frame.insert(0, "date", pd.date_range(first, periods=days, freq="D").strftime("%Y-%m-%d"))
    return frame[CARAVAN_HEADER.split(",")].to_csv(index=False).encode()


def test_caravan_from_its_archives_leaves_out_the_saugeen_and_joins_the_forecasts(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    (raw / "caravan" / "multimet").mkdir(parents=True)
    # The main archive, in the order of the real one: attributes, licences, then the tables.
    members = {"Caravan-csv/attributes/hysets/attributes_other_hysets.csv": HYSETS_PLACES.encode(),
               "Caravan-csv/attributes/lamah/attributes_other_lamah.csv": b"gauge_id,gauge_name,country,gauge_lat,gauge_lon,area\nlamah_1,Bangs,Austria,47.27,9.57,4647.9\n",
               "Caravan-csv/licenses/hysets/license_hysets.md": b"CC-BY-4.0",
               "Caravan-csv/timeseries/csv/hysets/hysets_02FC011.csv": daily_table("2015-12-20", 40, seed=1),
               "Caravan-csv/timeseries/csv/hysets/hysets_01013500.csv": daily_table("2015-12-20", 40, flow_from=5, seed=2),
               "Caravan-csv/timeseries/csv/hysets/hysets_02FC016.csv": daily_table("2015-12-20", 40, seed=3),
               "Caravan-csv/timeseries/csv/lamah/lamah_1.csv": daily_table("2015-12-20", 40, seed=4)}
    with tarfile.open(raw / "caravan" / "Caravan-csv.tar.gz", "w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    with zipfile.ZipFile(raw / "caravan" / "GRDC_Caravan_extension_csv.zip", "w") as z:
        for gauge in ("GRDC_4234701", "GRDC_4234680", "GRDC_1159100"):                # written before the attributes
            z.writestr(f"GRDC_Caravan_extension_csv/timeseries/csv/grdc/{gauge}.csv", daily_table("2015-12-25", 30, seed=5))
        z.writestr("GRDC_Caravan_extension_csv/attributes/grdc/attributes_other_grdc.csv", GRDC_PLACES)
        z.writestr("__MACOSX/GRDC_Caravan_extension_csv/timeseries/csv/grdc/._GRDC_1159100.csv", b"junk")
    lead = np.random.default_rng(0).gamma(1.0, size=(3, 20, 3)).astype("<f4")
    forecast_zip(raw / "caravan" / "multimet" / "HRES.zip", ["hysets_01013500", "hysets_02FC011", "GRDC_1159100"], 1461, lead)
    monkeypatch.setattr(H, "CARAVAN_ARCHIVES", (("15530022", "Caravan-csv.tar.gz", {"hysets": "CC-BY-4.0"}),
                                                ("15349031", "GRDC_Caravan_extension_csv.zip", {"grdc": "CC-BY-4.0"})))
    monkeypatch.setattr(H, "FORECASTS", (("HRES.zip", "HRES/timeseries.zarr", "hres_total_precipitation", "precipitation_forecast_hres", "mm/d"),))

    def cached(url, path, **kw):
        assert path.exists(), f"{url} would be downloaded"
        return path

    monkeypatch.setattr(H, "fetch", cached)
    H.caravan(raw, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest) == {"caravan_hysets_D", "caravan_grdc_D"}                    # lamah: another licence
    side = sidecar.load(out, "caravan_hysets_D")
    assert side["items"].tolist() == ["hysets_01013500"]                              # 02FC011 and 02FC016 left out
    assert side["start"].tolist() == [CC.seconds("2015-12-25")] and manifest["caravan_hysets_D"]["license"] == "CC-BY-4.0"
    assert side["name"].tolist() == ["streamflow", "precipitation", "temperature", "net_solar_radiation",
                                     "potential_evaporation", "precipitation_forecast_hres"]
    assert side["role"].tolist() == ["target"] + ["known"] * 5
    values, offsets = np.load(out / "caravan_hysets_D.values.npy"), np.load(out / "caravan_hysets_D.offsets.npy")
    assert side["shift"][5] == 7                                                      # 2016-01-01, a week into the item
    np.testing.assert_allclose(values[offsets[5]:offsets[6]], lead[0, :20, 0])
    grdc = sidecar.load(out, "caravan_grdc_D")
    assert grdc["items"].tolist() == ["GRDC_1159100"]                                 # Walkerton and Canada left out
    assert not any("02FC" in i or i in ("GRDC_4234701", "GRDC_4234700") for i in side["items"].tolist() + grdc["items"].tolist())
    H.caravan(raw, out)                                                               # finished subsets are left alone


# ---------------------------------------------------------------- CAMELSH
# A solid LZMA2 archive of three members with a packed header, written by a 7z library the way
# the real timeseries.7z is (one coder 0x21 per folder).
SEVEN = base64.b64decode(
    "N3q8ryccAARuTeMnsAAAAAAAAAAVAAAAAAAAAD76E4zgAGkAOl0AMJsKZySPSRlXviIj6tRTpVWb3Q8cVlhfd6tdHrioRjK0XhRz9SXHEJpzW2QbFjs1"
    "IP3x2FZ8siu9KADgAJgAZl0AAIEzB64P0gzKfUDAkNL/dKHNioPlt+HcBqM8neiLltuLTIW5pT2OqiGa30Mgg8f2sHAl11upeEg3N+HA1se5soTZwhif"
    "CNH/I+NIzWTzl2hdUapHFm5jq/LotIVss5KWwclsAAAAABcGQgEJbgAHCwEAASEhARgMgJkAAA==")


def test_a_solid_7z_archive_is_read_with_the_standard_library():
    index = H.seven_zip_index(io.BytesIO(SEVEN))
    assert len(index) == 1 and index[0]["members"] == [("Data/a.nc", 30), ("Data/b.nc", 36), ("Data/c.nc", 40)]
    got = dict(H.seven_zip_members(io.BytesIO(SEVEN)))
    assert got == {"Data/a.nc": b"alpha-" * 5, "Data/b.nc": b"beta" * 9, "Data/c.nc": bytes(range(40))}
    assert [n for n, _ in H.seven_zip_members(io.BytesIO(SEVEN), wanted={"Data/b.nc"})] == ["Data/b.nc"]
    assert list(H.seven_zip_members(io.BytesIO(SEVEN), wanted=set())) == []
    with pytest.raises(ValueError, match="not a 7z"):
        H.seven_zip_index(io.BytesIO(b"PK\x03\x04" + bytes(40)))


def test_a_camelsh_basin_runs_from_its_first_flow_to_the_end_of_2020():
    # The variables of Data/CAMELSH/timeseries/01011000.nc, hourly from 1980-01-01 00:00 UTC.
    first = CC.seconds("1980-01-01") // 3600
    end = CC.seconds("2021-01-01") // 3600
    n = end - first + 48                                               # two days into 2021
    columns = {name: np.arange(n, dtype=np.float64) + k for k, name in enumerate(
        ("Streamflow", "Rainf", "Tair", "SWdown", "PotEvap", "Qair", "PSurf", "Wind_E", "Wind_N", "LWdown", "CRainf_frac", "CAPE"))}
    columns["Streamflow"][:100] = np.nan
    columns["Streamflow"][n - 58:n - 43] = np.nan                      # the last ten hours of 2020 and five of 2021
    item = H.camelsh_item("01011000", first, columns, end)
    assert item["start"] == (first + 100) * 3600
    assert [c[0] for c in item["channels"]] == ["streamflow", "precipitation", "temperature", "shortwave_radiation", "potential_evaporation"]
    assert [c[3] for c in item["channels"]] == ["target", "known", "known", "known", "known"]
    flow = item["channels"][0][1]
    assert len(flow) == (end - first) - 100 - 10 and flow[0] == 100 and flow[-1] == end - first - 11      # nothing of 2021
    assert all(len(c[1]) == len(flow) for c in item["channels"]) and item["channels"][2][1][0] == 102
    columns["Streamflow"][:end - first] = np.nan                       # a gauge that only starts in 2021
    assert H.camelsh_item("x", first, columns, end) is None


# ---------------------------------------------------------------- FLUXNET
# AMF_CA-HPC_FLUXNET_FLUXMET_HH_2018-2018_v1.3_r1.csv: the columns read (of 155) and its first two rows.
FLUX_HEADER = ("TIMESTAMP_START,TIMESTAMP_END,NEE_VUT_REF,NEE_VUT_REF_QC,LE_F_MDS,LE_F_MDS_QC,H_F_MDS,H_F_MDS_QC,GPP_NT_VUT_REF,"
               "SW_IN_POT,SW_IN_F,SW_IN_F_QC,TA_F,TA_F_QC,VPD_F,VPD_F_QC,P_F,P_F_QC,WS_F,WS_F_QC")
FLUX_ROWS = """\
201801010000,201801010030,-9999.0,-9999,-9999.0,-9999,-9999.0,-9999,-9999.0,0.0,0.0,2,-17.4,0,0.249,0,0.4,0,1.667,0
201801010030,201801010100,-9999.0,-9999,-9999.0,-9999,-9999.0,-9999,-9999.0,0.0,0.0,2,-17.5,0,0.247,0,0.012,2,1.667,0
201801010100,201801010130,-1.25,0,12.5,0,-30.1,1,0.8,0.0,0.0,0,-17.6,1,0.245,0,0.0,0,1.7,0
201801010200,201801010230,-1.35,3,13.5,0,-31.1,0,0.9,0.0,5.0,0,-17.8,0,0.240,0,0.0,0,1.9,0
"""


def test_the_towers_come_from_the_two_open_hubs():
    ameriflux = {"values": [
        {"site_id": "US-Ha1", "publish_ameriflux_policy": "CCBY4.0", "grp_publish_fluxnet": list(range(1991, 2026))},
        {"site_id": "CA-HPC", "publish_ameriflux_policy": "CCBY4.0", "grp_publish_fluxnet": [2018]},
        {"site_id": "US-Old", "publish_ameriflux_policy": "LEGACY", "grp_publish_fluxnet": [2001, 2002]},
        {"site_id": "US-New", "publish_ameriflux_policy": "CCBY4.0", "grp_publish_fluxnet": []}]}
    tern = [("AU-Ade", "https://dap.tern.org.au/thredds/fileServer/ecosystem_process/fluxnet/2026_r1/TERN_AU-Ade_FLUXNET_2007-2009_v1.3_r1.zip")]
    sites = H.flux_sites(ameriflux, tern)
    assert [s for s, _ in sites] == ["AU-Ade", "CA-HPC", "US-Ha1"]
    assert sites[2][1] == "https://ftp.fluxdata.org/.ameriflux_downloads/FLUXNET/AMF_US-Ha1_FLUXNET_1991-2025_v1.3_r1.zip?=fluxnetshuttle"
    assert sites[1][1].endswith("AMF_CA-HPC_FLUXNET_2018-2018_v1.3_r1.zip?=fluxnetshuttle")


def test_a_tower_table_keeps_measured_values_only():
    frame = pd.read_csv(io.StringIO(FLUX_HEADER + "\n" + FLUX_ROWS))
    step, item = H.flux_item("CA-HPC", frame)
    assert step == 1800 and item["start"] == CC.seconds("2018-01-01") and item["id"] == "CA-HPC"
    got = {c[0]: c for c in item["channels"]}
    assert [c[3] for c in item["channels"]] == ["target"] * 4 + ["known"] * 6
    assert all(len(c[1]) == 5 for c in item["channels"])                              # 01:30 is missing from the file
    nee, gpp = got["net_ecosystem_exchange"][1], got["gross_primary_production"][1]
    assert np.isnan(nee[[0, 1, 3, 4]]).all() and np.isclose(nee[2], -1.25)            # -9999, a hole, a gap-filled value
    assert np.isnan(gpp[[0, 1, 3, 4]]).all() and np.isclose(gpp[2], 0.8)              # GPP follows the flag of NEE
    np.testing.assert_allclose(got["sensible_heat"][1], [np.nan, np.nan, np.nan, np.nan, -31.1])
    np.testing.assert_allclose(got["latent_heat"][1], [np.nan, np.nan, 12.5, np.nan, 13.5])
    np.testing.assert_allclose(got["potential_radiation"][1], [0, 0, 0, np.nan, 0])   # computed: no flag
    np.testing.assert_allclose(got["shortwave_in"][1], [np.nan, np.nan, 0, np.nan, 5])    # flag 2: ERA5 at the tower
    np.testing.assert_allclose(got["temperature"][1], [-17.4, -17.5, np.nan, np.nan, -17.8])
    np.testing.assert_allclose(got["precipitation"][1], [0.4, np.nan, 0, np.nan, 0])
    # An hourly tower is told by its timestamps.
    hourly = frame.assign(TIMESTAMP_START=[201801010000, 201801010100, 201801010200, 201801010300],
                          TIMESTAMP_END=[201801010100, 201801010200, 201801010300, 201801010400])
    assert H.flux_item("US-xx", hourly)[0] == 3600


def test_an_australian_tower_gives_no_temperature_or_rain_inside_the_benchmark_window():
    stamps = pd.date_range("2015-05-01 22:00", periods=8, freq="30min")
    frame = pd.DataFrame({"TIMESTAMP_START": stamps.strftime("%Y%m%d%H%M").astype("int64"),
                          "TIMESTAMP_END": (stamps + pd.Timedelta(minutes=30)).strftime("%Y%m%d%H%M").astype("int64"),
                          "TA_F": np.arange(8.0), "TA_F_QC": 0, "P_F": np.arange(8.0), "P_F_QC": 0,
                          "WS_F": np.arange(8.0), "WS_F_QC": 0, "LE_F_MDS": np.arange(8.0), "LE_F_MDS_QC": 0})
    for site, kept in (("AU-Ade", 4), ("US-Ha1", 8)):
        got = {c[0]: c[1] for c in H.flux_item(site, frame)[1]["channels"]}
        assert np.isfinite(got["temperature"]).sum() == kept and np.isfinite(got["precipitation"]).sum() == kept
        assert np.isfinite(got["wind_speed"]).sum() == 8 and np.isfinite(got["latent_heat"]).sum() == 8
    got = {c[0]: c[1] for c in H.flux_item("AU-Ade", frame)[1]["channels"]}
    assert np.isfinite(got["temperature"][:4]).all() and np.isnan(got["temperature"][4:]).all()    # from 2015-05-02 00:00
    late = frame.assign(TIMESTAMP_START=frame["TIMESTAMP_START"] + 2_00_00_00_00_00, TIMESTAMP_END=frame["TIMESTAMP_END"] + 2_00_00_00_00_00)
    assert np.isfinite({c[0]: c[1] for c in H.flux_item("AU-Ade", late)[1]["channels"]}["temperature"]).all()   # May 2017


# ---------------------------------------------------------------- NOAA CO-OPS
# Answers of the data getter for station 8557380 (January 2023), header and first rows.
TIDE_LEVEL = """\
Date Time, Water Level, Sigma, O or I (for verified), F, R, L, Quality
2023-01-01 00:00,2.801,0.01,0,0,0,0,v
2023-01-01 00:06,2.782,0.006,0,0,0,0,v
2023-01-01 00:18,2.741,0.006,0,0,0,0,v
"""
TIDE_PREDICTION = """\
Date Time, Prediction
2023-01-01 00:00,2.647
2023-01-01 00:06,2.624
2023-01-01 00:12,2.600
2023-01-01 00:18,2.575
"""
TIDE_WIND = """\
Date Time, Speed, Direction, Direction, Gust, X, R
2023-01-01 00:00,3.3,222.0,SW,5.0,0,0
2023-01-01 00:06,2.4,231.0,SW,4.2,0,0
"""
TIDE_PRESSURE = """\
Date Time, Pressure, X, N, R
2023-01-01 00:00,1009.8,0,0,0
2023-01-01 00:06,1009.5,0,0,0
"""
TIDE_NOTHING = ("Date Time, Speed, Direction, Direction, Gust, X, R \n"
                "Error: No data was found. This product may not be offered at this station at the requested time.")


def test_water_level_comes_with_the_predicted_tide_of_the_same_instants():
    when, values = H.tide_table(TIDE_LEVEL)
    assert when.tolist() == [CC.seconds("2023-01-01") // 60 + m for m in (0, 6, 18)] and np.isclose(values[1, 1], 2.782)
    assert H.tide_table(TIDE_NOTHING)[0].size == 0 and H.tide_table("")[0].size == 0
    start = CC.seconds("2023-01-01")
    item = H.tide_item("8557380", start, 5, {"water_level": [TIDE_LEVEL], "predictions": [TIDE_PREDICTION],
                                           "wind": [TIDE_WIND, TIDE_NOTHING], "air_pressure": [TIDE_PRESSURE]})
    got = {c[0]: c for c in item["channels"]}
    assert item["id"] == "coops_8557380" and item["start"] == start
    assert [(c[0], c[3]) for c in item["channels"]] == [("water_level", "target"), ("tide_prediction", "known"),
                                                       ("wind_speed", "past"), ("wind_gust", "past"), ("air_pressure", "past")]
    np.testing.assert_allclose(got["water_level"][1], [2.801, 2.782, np.nan, 2.741, np.nan])
    np.testing.assert_allclose(got["tide_prediction"][1], [2.647, 2.624, 2.600, 2.575, np.nan])
    np.testing.assert_allclose(got["wind_speed"][1][:2], [3.3, 2.4])
    np.testing.assert_allclose(got["wind_gust"][1][:2], [5.0, 4.2])                   # not the direction beside it
    np.testing.assert_allclose(got["air_pressure"][1][:2], [1009.8, 1009.5])
    # A station without an anemometer: its wind channels are empty, the item is still there.
    bare = H.tide_item("9751381", start, 5, {"water_level": [TIDE_LEVEL], "predictions": [TIDE_PREDICTION], "wind": [TIDE_NOTHING]})
    assert np.isnan(bare["channels"][2][1]).all() and np.isfinite(bare["channels"][0][1]).sum() == 3


def test_tide_stations_are_drawn_among_those_with_a_tide_and_a_weather_sensor():
    levels = {"stations": [{"id": f"{i:07d}", "tidal": i % 3 != 0, "greatlakes": i % 3 == 0} for i in range(30)][::-1]}
    weather = {"stations": [{"id": f"{i:07d}"} for i in range(0, 30, 2)]}
    picked = H.tide_stations(levels, weather, 5)
    assert len(picked) == 5 and picked == sorted(picked) and picked == H.tide_stations(levels, weather, 5)
    assert all(int(s) % 3 != 0 and int(s) % 2 == 0 for s in picked)
    assert len(H.tide_stations(levels, weather, 100)) == 10


# ---------------------------------------------------------------- CDIP
# Answers of the ERDDAP server: the two header lines (names, units) as it gives them, rows in the form of the
# real ones (the stamps of buoy 067 in 2015 for the waves, of buoy 100 in 2023 for the temperature).
CDIP_WAVES = """\
time,waveHs,waveTp,waveTa,waveDp,waveFlagPrimary
UTC,meter,second,second,degreeT,
2023-01-01T00:06:07Z,3.05,14.285714,9.817172,283.40625,1
2023-01-01T00:36:07Z,3.06,13.333333,9.781208,289.03125,1
2023-01-01T01:06:07Z,9.99,13.333333,9.9,280.0,2
2023-01-01T02:06:07Z,3.01,15.384615,10.03862,284.8125,1
"""
CDIP_SST = """\
time,sstSeaSurfaceTemperature,sstFlagPrimary
UTC,degree_C,
2023-01-01T00:28:20Z,15.4,1
2023-01-01T00:58:20Z,15.35,1
2023-01-01T03:28:20Z,15.3,1
"""


def test_a_wave_buoy_sits_on_half_hours_with_its_water_temperature():
    item = H.cdip_item("067", CDIP_WAVES, CDIP_SST)
    assert item["id"] == "cdip_067" and item["start"] == CC.seconds("2023-01-01 00:00")
    assert [(c[0], c[2], c[3]) for c in item["channels"]] == [
        ("significant_wave_height", "m", "target"), ("peak_period", "s", "target"), ("mean_period", "s", "target"),
        ("peak_direction", "deg", "target"), ("sea_surface_temperature", "degC", "past")]
    got = {c[0]: c[1] for c in item["channels"]}
    np.testing.assert_allclose(got["significant_wave_height"], [3.05, 3.06, np.nan, np.nan, 3.01])    # a flagged record, a missing one
    np.testing.assert_allclose(got["peak_direction"], [283.40625, 289.03125, np.nan, np.nan, 284.8125])
    np.testing.assert_allclose(got["sea_surface_temperature"], [15.4, 15.35, np.nan, np.nan, np.nan])   # cut to the wave record
    bare = H.cdip_item("433", CDIP_WAVES)
    assert [c[0] for c in bare["channels"]] == [c[0] for c in H.CDIP_CHANNELS]
    assert H.cdip_item("x", "time,waveHs,waveTp,waveTa,waveDp,waveFlagPrimary\nUTC,meter,second,second,degreeT,\n") is None


# ---------------------------------------------------------------- radiation networks
SURFRAD_DAY = """\
 Bondville
   40.05  -88.37  213 m version 1
 2024   1  1  1  0  0  0.000 105.13    -1.9 0     0.0 0     0.2 0    -0.3 0   307.6 0   273.460 0   273.313 0   315.9 0   272.862 0   272.797 0     0.0 0     0.0 0     0.0 0    -8.3 0    -8.3 0    -0.2 0    94.0 0     5.7 0   286.8 0   992.7 0
 2024   1  1  1  0  1  0.017 105.31    -1.9 0     0.0 0     0.2 0    -0.3 0   307.5 0   273.461 0   273.313 0   315.9 0   272.864 0   272.798 0     0.0 0     0.0 0     0.0 0    -8.5 0    -8.5 0    -0.2 0    93.9 0     5.8 0   288.7 0   992.7 0
 2024   1  1  1 11 57 11.950 104.63    -1.5 0     0.0 0     0.0 0    -0.2 0   303.0 0   273.298 0   273.244 0   313.7 0   272.705 0   272.638 0     0.0 0     0.0 0     0.0 0   -10.7 0   -10.7 0    -0.3 0    82.7 0     8.2 0   330.6 0   998.2 0
"""
BASELINE_DAY = """\
 Barrow
 71.323 -156.611   11 m
 2020   1  1  1  0  0  0.000 -9999.90 -9999.9 1 -9999.9 1 -9999.9 1 -9999.9 1 -9999.9 1 -9999.90 1 -9999.90 1 -9999.9 1 -9999.90 1 -9999.90 1 -9999.9 2 -9999.9 1 -9999.9 1 -9999.9 1 -9999.9 1   -25.4 0    77.2 0     7.0 0   358.3 0  1004.6 0
"""
SOLRAD_DAY = """\
 Albuquerque
   35.03796 -106.62211 1617 -7  version 1
 2020   1  1  1  0  0  0.000  89.35     6.9 0    -1.7 0     9.9 0     0.4 0    43.6 0     0.228     0.121     0.285     0.000
 2020   1  1  1  0  1  0.017  89.49     6.1 0    -2.0 0     9.1 0     0.3 0    43.6 0     0.343     0.000     0.285     0.028
"""


def test_a_station_day_of_radiation_is_read_by_position_and_flag():
    names = [c[0] for c in H.RADIATION_FULL]
    when, values = H.radiation_day(SURFRAD_DAY, H.RADIATION_FULL)
    minute = CC.seconds("2024-01-01") // 60
    assert when.tolist() == [minute, minute + 1, minute + 11 * 60 + 57]
    row = dict(zip(names, values[0]))
    assert np.allclose([row[n] for n in names], [-1.9, 0.2, -0.3, 105.13, -0.2, 94.0, 5.7, 992.7], atol=1e-4)
    # Barrow in the polar night: the radiometers report nothing (flag 1), the weather is there.
    when, values = H.radiation_day(BASELINE_DAY, H.RADIATION_FULL)
    row = dict(zip(names, values[0]))
    assert when.tolist() == [CC.seconds("2020-01-01") // 60]
    assert np.isnan([row["global_irradiance"], row["direct_irradiance"], row["diffuse_irradiance"], row["solar_zenith_angle"]]).all()
    # a humidity no hygrometer reads is a hole, flag 0 or not
    assert np.isfinite(row["humidity"]) and row["humidity"] <= 110
    wet = H.radiation_day(SURFRAD_DAY.replace("94.0 0", "747.0 0", 1), H.RADIATION_FULL)[1]
    assert "94.0 0" not in SURFRAD_DAY or np.isnan(wet[:, names.index("humidity")]).sum() == 1
    assert np.allclose([row["temperature"], row["humidity"], row["wind_speed"], row["pressure"]], [-25.4, 77.2, 7.0, 1004.6], atol=1e-4)
    # SOLRAD has its own columns: global, direct, diffuse, and no weather.
    when, values = H.radiation_day(SOLRAD_DAY, H.RADIATION_SOLRAD)
    assert [c[0] for c in H.RADIATION_SOLRAD] == ["global_irradiance", "direct_irradiance", "diffuse_irradiance", "solar_zenith_angle"]
    np.testing.assert_allclose(values, [[6.9, -1.7, 9.9, 89.35], [6.1, -2.0, 9.1, 89.49]], atol=1e-4)
    flagged = SOLRAD_DAY.replace("     6.1 0", "     6.1 2")
    assert np.isnan(H.radiation_day(flagged, H.RADIATION_SOLRAD)[1][1, 0])
    assert H.radiation_day(" Albuquerque\n header\n", H.RADIATION_SOLRAD)[0].size == 0
    assert [c[4] for c in H.RADIATION_FULL] == ["target"] * 3 + ["known"] + ["past"] * 4


def test_minutes_become_five_minute_means_stamped_at_the_end():
    first = 1000                                                       # a minute count; step 0 covers stamps 1001..1005
    when = np.array([1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1011, 1012, 1013, 1020])
    values = np.stack([when.astype(np.float32), np.where(when == 1003, np.nan, 1.0)], axis=1)
    grid = H.five_minutes(when, values, first, 4)
    assert grid.shape == (4, 2)
    assert np.isclose(grid[0, 0], 1003.0)                              # 1001..1005; the stamp 1000 belongs to the step before
    assert np.isclose(grid[0, 1], 1.0)                                 # four valid minutes of five
    assert np.isnan(grid[1]).all()                                     # two minutes only: fewer than three
    assert np.isclose(grid[2, 0], 1012.0) and np.isnan(grid[3]).all()  # 1020 closes step 3 alone
    # Days given in any order and over a file boundary fill the same steps.
    order = np.random.default_rng(0).permutation(len(when))
    np.testing.assert_allclose(H.five_minutes(when[order], values[order], first, 4), grid)


# ---------------------------------------------------------------- Environment Agency
EA_READINGS = """\
"measure","dateTime","date","value","completeness","quality","qcode"
"http://environment.data.gov.uk/hydrology/id/measures/052d0819-2a32-47df-9b99-c243c9c8235b-flow-i-900-m3s-qualified","2023-01-01T00:00:00","2023-01-01","6.52","","Good",""
"http://environment.data.gov.uk/hydrology/id/measures/052d0819-2a32-47df-9b99-c243c9c8235b-flow-i-900-m3s-qualified","2023-01-01T00:15:00","2023-01-01","6.53","","Good",""
"http://environment.data.gov.uk/hydrology/id/measures/052d0819-2a32-47df-9b99-c243c9c8235b-flow-i-900-m3s-qualified","2023-01-01T00:30:00","2023-01-01","1.689","","Estimated",""
"http://environment.data.gov.uk/hydrology/id/measures/052d0819-2a32-47df-9b99-c243c9c8235b-flow-i-900-m3s-qualified","2023-01-01T00:45:00","2023-01-01","1.106","","Suspect",""
"http://environment.data.gov.uk/hydrology/id/measures/052d0819-2a32-47df-9b99-c243c9c8235b-flow-i-900-m3s-qualified","2023-01-01T01:00:00","2023-01-01","","","Missing",""
"http://environment.data.gov.uk/hydrology/id/measures/052d0819-2a32-47df-9b99-c243c9c8235b-flow-i-900-m3s-qualified","2023-01-01T01:30:00","2023-01-01","6.6","","Good",""
"""


def ea_station(notation, easting, northing, *measures):
    """A station as stations.json lists it, with measures given as (parameter, period)."""
    kinds = {("flow", 900): "flow-i-900-m3s", ("flow", 86400): "flow-m-86400-m3s", ("level", 900): "level-i-900-m",
             ("rainfall", 900): "rainfall-t-900-mm", ("rainfall", 86400): "rainfall-t-86400-mm"}
    return {"@id": f"http://environment.data.gov.uk/hydrology/id/stations/{notation}", "notation": notation,
            "easting": easting, "northing": northing, "label": notation,
            "measures": [{"@id": f"http://environment.data.gov.uk/hydrology/id/measures/{notation}-{kinds[p, s]}-qualified",
                          "parameter": p, "period": s} for p, s in measures]}


def test_each_station_is_paired_with_the_nearest_rain_gauge():
    stations = [ea_station("b-flow", 400000, 300000, ("flow", 900), ("flow", 86400)),
                ea_station("a-flow", 500000, 300000, ("flow", 900), ("level", 900)),
                ea_station("far", 100000, 900000, ("flow", 900)),             # no gauge within 20 km
                ea_station("daily", 400500, 300000, ("flow", 86400)),         # no 15-minute measure
                ea_station("lost", None, 300000, ("flow", 900))]              # no place
    gauges = [ea_station("g-west", 403000, 304000, ("rainfall", 900), ("rainfall", 86400)),
              ea_station("g-east", 500000, 312000, ("rainfall", 900)),
              ea_station("g-daily", 400000, 300000, ("rainfall", 86400))]     # closer, but daily only
    pairs = H.ea_pairs(stations, gauges, "flow", 10)
    assert pairs == [("a-flow", "a-flow-flow-i-900-m3s-qualified", "g-east-rainfall-t-900-mm-qualified", 12.0),
                     ("b-flow", "b-flow-flow-i-900-m3s-qualified", "g-west-rainfall-t-900-mm-qualified", 5.0)]
    assert H.ea_pairs(stations, gauges, "level", 10) == [("a-flow", "a-flow-level-i-900-m-qualified", "g-east-rainfall-t-900-mm-qualified", 12.0)]
    assert H.ea_pairs(stations, gauges, "level", 10, skip={"a-flow"}) == []   # held by the flow subset
    assert len(H.ea_pairs(stations, gauges, "flow", 1)) == 1 and H.ea_pairs(stations, gauges, "flow", 1) == H.ea_pairs(stations[::-1], gauges[::-1], "flow", 1)
    with pytest.raises(ValueError, match="no rain gauge"):
        H.ea_pairs(stations, gauges[2:], "flow", 10)


def test_readings_flagged_suspect_or_missing_are_left_out():
    frame = pd.read_csv(io.StringIO(EA_READINGS), usecols=["dateTime", "value", "quality"], dtype={"value": str, "quality": str})
    values = H.ea_readings(frame, CC.seconds("2023-01-01"), 8)
    np.testing.assert_allclose(values, [6.52, 6.53, 1.689, np.nan, np.nan, np.nan, 6.6, np.nan])
    late = H.ea_readings(frame, CC.seconds("2023-01-01") + 1800, 2)           # a grid that starts later and ends sooner
    np.testing.assert_allclose(late, [1.689, np.nan])
    # A borehole logged every 15, 30 or 60 minutes is read on the hour.
    np.testing.assert_allclose(H.ea_readings(frame, CC.seconds("2023-01-01"), 2, step=3600), [6.52, np.nan])
    np.testing.assert_allclose(H.ea_readings(frame, CC.seconds("2023-01-01") - 3600, 3, step=3600), [np.nan, 6.52, np.nan])


# ---------------------------------------------------------------- SNOTEL, SCAN, USCRN
def awdb_block(code, depth, unit, rows, ordinal=1):
    """A block of an answer of /services/v1/data, with the fields of the real ones."""
    element = {"elementCode": code, "ordinal": ordinal, "durationName": "DAILY", "dataPrecision": 1, "storedUnitCode": unit,
               "originalUnitCode": unit, "beginDate": "2000-09-15 09:00", "endDate": "2100-01-01 00:00", "derivedData": False}
    if depth is not None:
        element["heightDepth"] = depth
    return {"stationElement": element, "values": [{"date": d, **({"value": v} if v is not None else {})} for d, v in rows]}


def test_an_awdb_station_becomes_one_item_with_its_depths():
    answer = {"stationTriplet": "1000:OR:SNTL", "data": [
        awdb_block("PRCP", None, "in", [("2000-10-01", 0.1), ("2000-10-02", 0.0), ("2000-10-04", 0.3)]),
        awdb_block("SMS", -8, "pct", [("2000-10-02", 0.1), ("2000-10-03", 0.2)]),
        awdb_block("SMS", -2, "pct", [("2000-10-02", 5.0), ("2000-10-03", None)]),
        awdb_block("SMS", -2, "pct", [("2000-10-02", 99.0)], ordinal=2),          # a second probe at the same depth
        awdb_block("WTEQ", None, "in", [("2000-09-30", 0.0), ("2000-10-01", 0.5)]),
        awdb_block("TAVG", None, "degF", [("2000-10-01", 51.1)]),
        awdb_block("BATT", None, "volt", [("2000-10-01", 12.9)])]}
    item = H.awdb_item([answer], H.AWDB_DAILY, DAY)
    assert item["id"] == "1000:OR:SNTL" and item["start"] == CC.seconds("2000-09-30")
    assert [(c[0], c[2], c[3]) for c in item["channels"]] == [
        ("snow_water_equivalent", "in", "target"), ("soil_moisture_2in", "pct", "target"), ("soil_moisture_8in", "pct", "target"),
        ("precipitation", "in", "known"), ("temperature", "degF", "known")]
    got = {c[0]: c[1] for c in item["channels"]}
    np.testing.assert_allclose(got["snow_water_equivalent"], [0.0, 0.5, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(got["precipitation"], [np.nan, 0.1, 0.0, np.nan, 0.3])
    np.testing.assert_allclose(got["soil_moisture_2in"], [np.nan, np.nan, 5.0, np.nan, np.nan])
    assert H.awdb_item([{"stationTriplet": "x", "data": []}], H.AWDB_DAILY, DAY) is None
    # Hourly answers come in slices of time, on the station's clock (here 6 hours behind UTC).
    slices = [{"stationTriplet": "2057:AL:SCAN", "data": [
        awdb_block("SMS", -2, "pct", [("2019-12-31 22:00", 32.1), ("2019-12-31 23:00", 32.2), ("2020-01-01 00:00", 32.3)]),
        awdb_block("TOBS", None, "degF", [("2019-12-31 22:00", 54.5)])]},
        {"stationTriplet": "2057:AL:SCAN", "data": [
            awdb_block("SMS", -2, "pct", [("2020-01-01 00:00", 32.3), ("2020-01-01 01:00", 32.4)]),
            awdb_block("SRADV", None, "watt/m2", [("2020-01-01 01:00", 0.0)])]}]
    item = H.awdb_item(slices, H.AWDB_HOURLY, 3600, zone=-6.0)
    assert item["start"] == CC.seconds("2020-01-01 04:00")                        # 22:00 local standard time
    assert [(c[0], c[3]) for c in item["channels"]] == [("soil_moisture_2in", "target"), ("temperature", "known"), ("solar_radiation", "known")]
    np.testing.assert_allclose(item["channels"][0][1], [32.1, 32.2, 32.3, 32.4])
    np.testing.assert_allclose(item["channels"][2][1], [np.nan, np.nan, np.nan, 0.0])


# CRNH0203-2023-AZ_Tucson_11_W.txt, rows 1 and 4000 (38 columns, no header).
USCRN_ROWS = """\
53131 20230101 0100 20221231 1800  2.623 -111.17   32.24    15.6    17.2    19.1    15.6     0.0      2 0     23 0      0 0 C    17.0 0    18.8 0    15.3 0    47 0   0.065   0.097 -99.000 -99.000 -99.000    17.3    17.2 -9999.0 -9999.0 -9999.0
53131 20230616 1600 20230616 0900  2.623 -111.17   32.24    30.7    29.5    30.8    28.3     0.0    577 0    666 0    479 0 C    34.1 0    38.0 0    30.7 0     9 0   0.028   0.050 -99.000 -99.000 -99.000    31.5    30.9 -9999.0 -9999.0 -9999.0
"""


def test_a_station_year_of_the_climate_reference_network():
    when, values = H.uscrn_year(USCRN_ROWS)
    assert when.tolist() == [CC.seconds("2023-01-01 00:00") // 3600, CC.seconds("2023-06-16 15:00") // 3600]      # the hour that ends at the stamp
    names = [c[0] for c in H.USCRN_CHANNELS]
    first, second = dict(zip(names, values[0])), dict(zip(names, values[1]))
    assert np.isclose(first["soil_moisture_5cm"], 0.065) and np.isclose(first["soil_moisture_10cm"], 0.097)
    assert np.isnan([first["soil_moisture_20cm"], first["soil_moisture_50cm"], first["soil_moisture_100cm"]]).all()   # -99: no probe
    assert np.allclose([first["precipitation"], first["temperature"], first["solar_radiation"], first["humidity"],
                        first["surface_temperature"]], [0.0, 17.2, 2.0, 47.0, 17.0], atol=1e-4)
    assert np.allclose([second["temperature"], second["solar_radiation"], second["humidity"], second["surface_temperature"]],
                       [29.5, 577.0, 9.0, 34.1], atol=1e-4)
    flagged = USCRN_ROWS.replace("    577 0", "    577 3")
    assert np.isnan(H.uscrn_year(flagged)[1][1, names.index("solar_radiation")])
    assert H.uscrn_year("")[0].size == 0
    assert [c[4] for c in H.USCRN_CHANNELS] == ["target"] * 5 + ["known"] * 3 + ["past"] * 2


# ---------------------------------------------------------------- shared
def test_missing_files_are_counted_and_a_refusal_stops(tmp_path, monkeypatch):
    def fake(url, path, **kw):
        if "gone" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        if "cut" in url:
            raise IOError("3 tries")
        if "refused" in url:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", None, None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        return path

    monkeypatch.setattr(H, "fetch", fake)
    jobs = [(f"https://example.org/{name}", tmp_path / name) for name in ("a", "gone", "b", "cut", "c", "d")]
    for workers in (1, 3):
        assert H.fetch_all(jobs, workers=workers) == ["https://example.org/gone", "https://example.org/cut"]
    with pytest.raises(urllib.error.HTTPError):
        H.fetch_all(jobs + [("https://example.org/refused", tmp_path / "r")])
    H.complete("toy", 10, ["x", "y"])                                  # a fifth missing is said, not fatal
    with pytest.raises(IOError, match="3 of 10 files missing"):
        H.complete("toy", 10, ["x", "y", "z"])
    with pytest.raises(IOError):
        H.complete("toy", 0, [])                                       # a source that lists nothing has changed


def test_the_runner_finds_the_hydro_collectors_each_with_a_one_line_summary():
    names = {"caravan", "camelsh", "fluxnet", "coops_tides", "surfrad", "solrad", "gml_baseline", "ea_hydrology",
             "snotel", "scan", "uscrn", "cdip_waves"}
    assert names <= set(RUN.FETCHERS) and names == set(H.FETCHERS)
    assert all((H.FETCHERS[n].__doc__ or "").strip() for n in names)
