"""
collect_earth: the parsers of the station archives, of the solar wind and its indices, of the
air-quality, agricultural and greenhouse-gas files, on a few lines copied from the real files;
and the exclusions that keep the test benchmarks out (Australia, Jena, London 2017-2018, Italy
2004-2005, the emission inventories, WTI and Brent).
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import collect_common as CC  # noqa: E402
import collect_earth as E  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

NAN = float("nan")


def channel(item, name):
    return next(c for c in item["channels"] if c[0] == name)


# ---------------------------------------------------------------- shared tools
def test_tables_of_one_site_meet_on_one_grid():
    wind = (np.array([1200, 0, 1800, 1800]), np.array([[3.0], [1.0], [8.0], [9.0]]))     # any order, 1800 twice
    rain = (np.array([600, 3000]), np.array([[0.5, 5.0], [0.7, 7.0]]))
    nothing = (np.zeros(0, dtype=np.int64), np.zeros((0, 1)))
    start, grid = E.on_grid([wind, rain, nothing], 600)
    assert start == 0 and grid.shape == (6, 4)
    np.testing.assert_allclose(grid[:, 0], [1, NAN, 3, 9, NAN, NAN])                    # the later row of the step stays
    np.testing.assert_allclose(grid[:, 2], [NAN, 5, NAN, NAN, NAN, 7])
    assert np.isnan(grid[:, 3]).all() and E.on_grid([nothing], 600) is None
    item = E.station_item("s", [wind, rain], [("wind", "m/s"), ("rain", "mm"), ("gauge", "")], 600)
    assert item["start"] == 0 and [c[0] for c in item["channels"]] == ["wind", "rain", "gauge"]
    assert {c[3] for c in item["channels"]} == {""} and E.station_item("s", [nothing], [("x", "")], 600) is None
    # A one-column table may come flat.
    assert E.on_grid([(np.array([0, 86400]), np.array([1.0, 2.0]))], 86400)[1].tolist() == [[1.0], [2.0]]
    # Nothing of 2026 or later: the files that grow every day give the same corpus at every rebuild.
    assert E.END == CC.seconds("2026-01-01") == CC.seconds(f"{E.END_YEAR}-01-01")
    late = (np.array([E.END - 86400, E.END, E.END + 86400]), np.array([1.0, 2.0, 3.0]))
    assert E.on_grid([late], 86400)[1].tolist() == [[1.0]] and E.on_grid([(late[0][1:], late[1][1:])], 86400) is None


def test_a_sample_does_not_depend_on_the_order_of_a_listing():
    names = [f"s{i:03d}" for i in range(200)]
    first = E.sample(names, 20)
    assert first == E.sample(names[::-1] + names[:7], 20) and first == sorted(first) and len(set(first)) == 20
    assert E.sample(names[:5], 20) == names[:5]
    assert E.runs(np.array([1, 1, 2, 2, 2, 5]), np.array([0, 1, 1, 1, 1, 1])) == [(0, 1), (1, 2), (2, 5), (5, 6)]
    assert E.runs(np.zeros(0)) == []


def test_too_many_missing_files_stop_the_collector(tmp_path, monkeypatch, capsys):
    def fake(url, path, **kw):
        if "missing" in url:
            raise IOError("404")
        path.write_bytes(b"" if "challenged" in url else b"x")
        return path
    monkeypatch.setattr(E, "fetch", fake)
    jobs = [(f"https://example.org/{i}", tmp_path / str(i)) for i in range(9)]
    got = E.fetch_all("toy", jobs + [("https://example.org/missing", tmp_path / "m")])
    assert got[:9] == [p for _, p in jobs] and got[9] is None and "toy: 9 of 10 files came" in capsys.readouterr().out
    # A host that answers a robot with an empty page (HTTP 202) has not given the file.
    assert E.fetch_all("toy", jobs + [("https://example.org/challenged", tmp_path / "c")], pause=0.001)[9] is None
    with pytest.raises(IOError, match="toy: 0 of 2 files came; first failure: https://example.org/challenged0: an empty answer"):
        E.fetch_all("toy", [(f"https://example.org/challenged{i}", tmp_path / f"c{i}") for i in range(2)])
    with pytest.raises(IOError, match="toy: 7 of 10 files came"):
        E.fetch_all("toy", jobs[:7] + [(f"https://example.org/missing{i}", tmp_path / f"m{i}") for i in range(3)])
    with pytest.raises(IOError, match="no file to ask for"):
        E.fetch_all("toy", [])


# ---------------------------------------------------------------- DWD
DWD_LISTING = """
<a href="10minutenwerte_TU_00003_19930428_19991231_hist.zip">10minutenwerte_TU_00003_19930428_19991231_hist.zip</a> 06-Mar-2026 16:00:01  657685
<a href="10minutenwerte_TU_00044_20100101_20191231_hist.zip">10minutenwerte_TU_00044_20100101_20191231_hist.zip</a> 06-Mar-2026 16:00:01 4549467
<a href="10minutenwerte_TU_02444_20100101_20191231_hist.zip">10minutenwerte_TU_02444_20100101_20191231_hist.zip</a> 06-Mar-2026 16:02:03 4701836
<a href="zehn_min_tu_Beschreibung_Stationen.txt">zehn_min_tu_Beschreibung_Stationen.txt</a>
"""
DWD_DESCRIPTION = """Stations_id von_datum bis_datum Stationshoehe geoBreite geoLaenge Stationsname Bundesland Abgabe
----------- --------- --------- ------------- --------- --------- ----------------------------------------- ---------- ------
00003 19930428 20120403            202     50.7827    6.0941 Aachen                                   Nordrhein-Westfalen                      Frei
00044 20070208 20261129             44     52.9336    8.2370 Großenkneten                             Niedersachsen                            Frei
02444 20040512 20261129            155     50.9251   11.5830 Jena (Sternwarte)                        Thüringen                                Frei
"""
DWD_PRODUCT = """STATIONS_ID;MESS_DATUM;  QN;PP_10;TT_10;TM5_10;RF_10;TD_10;eor
          3;201001010000;    3;  970.2;  -1.2;  -1.0;  97.2;  -1.6;eor
          3;201001010010;    3;  970.3;  -1.3;  -1.1;  -999;  -1.7;eor
          3;201001010030;    3;  -999;  -1.2;  -1.1;  97.3;  -1.6;eor
"""


def test_dwd_archives_are_listed_and_jena_is_left_out():
    files = E.dwd_files(DWD_LISTING)
    assert files[0] == ("00003", "19930428", "19991231", "10minutenwerte_TU_00003_19930428_19991231_hist.zip") and len(files) == 3
    names = E.dwd_names(DWD_DESCRIPTION)
    assert names["00044"].startswith("Großenkneten") and names["02444"].startswith("Jena (Sternwarte)")
    kept = [s for s, first, _, _ in files if first >= E.DWD_FROM and E.dwd_allowed(s, names.get(s, ""))]
    assert kept == ["00044"]                                                    # 00003 is too old, 02444 is Jena
    assert not E.dwd_allowed("02444", "anything") and not E.dwd_allowed("09999", "Jena-Nord                 Thüringen")
    assert not E.dwd_allowed("01234", "") and E.dwd_allowed("01234", "Jenaer Platz" + "x")     # only the city as a word
    assert E.dwd_allowed("02564", "Kiel-Holtenau                  Schleswig-Holstein")


def test_a_dwd_product_file_becomes_a_table():
    when, values = E.dwd_table(io.StringIO(DWD_PRODUCT), ["PP_10", "TT_10", "RF_10", "GS_10"])
    assert when.tolist() == [CC.seconds("2010-01-01 00:00"), CC.seconds("2010-01-01 00:10"), CC.seconds("2010-01-01 00:30")]
    np.testing.assert_allclose(values[:, 0], [970.2, 970.3, NAN], rtol=1e-6)        # -999 is a missing value
    np.testing.assert_allclose(values[:, 2], [97.2, NAN, 97.3], rtol=1e-6)
    assert np.isnan(values[:, 3]).all()                                           # a column the file does not have
    item = E.station_item("dwd_00003", [(when, values)], [("pressure", "hPa"), ("temperature", "degC"),
                                                         ("humidity", "%"), ("global_radiation", "J/cm2")], 600)
    assert len(channel(item, "temperature")[1]) == 4 and np.isnan(channel(item, "temperature")[1][2])
    assert [c[0] for _, columns in E.DWD_GROUPS for c in columns] == ["PP_10", "TT_10", "TM5_10", "RF_10", "FF_10",
                                                                    "GS_10", "DS_10", "SD_10", "RWS_10"]


# ---------------------------------------------------------------- Météo-France
MF_BASE = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/"
MF_RAIN = """NUM_POSTE;NOM_USUEL;LAT;LON;ALTI;AAAAMMJJHHMN;RR;QRR
93050001;NEUILLY-SUR-M.;48.859833;2.546333;30;202112240612;0.2;9
93050001;NEUILLY-SUR-M.;48.859833;2.546333;30;202112240630;0.2;9
93050001;NEUILLY-SUR-M.;48.859833;2.546333;30;202112240636;4.0;2
93048001;MONTREUIL;48.857500;2.459500;110;202112240606;0.0;1
93048001;MONTREUIL;48.857500;2.459500;110;202112240600;0.4;1
01014002;ARBENT;46.278167;5.669000;534;202112240600;1.2;1
"""
MF_HOURLY = """NUM_POSTE;NOM_USUEL;LAT;LON;ALTI;AAAAMMJJHH;RR1;QRR1;DRR1;QDRR1;FF;QFF;T;QT;U;QU
93050001;NEUILLY-SUR-M.;48.859833;2.546333;30;2021122116;0.0;1;;;;;1.6;1;;
93050001;NEUILLY-SUR-M.;48.859833;2.546333;30;2021122118;0.2;1;;;3.1;2;1.1;1;88;1
"""


def test_meteofrance_files_are_chosen_by_department_and_period():
    urls = [MF_BASE + "MIN/MN_01_2000-2009.csv.gz", MF_BASE + "MIN/MN_01_previous-2020-2024.csv.gz",
            MF_BASE + "MIN/MN_01_latest-2025-2026.csv.gz", MF_BASE + "MIN/MN_971_2010-2019.csv.gz",
            MF_BASE + "MIN/MN_descriptif_champs.csv", MF_BASE + "HOR/H_01_2010-2019.csv.gz"]
    periods = E.MF_SUBSETS["meteofrance_rain_6T"][2]
    files = E.mf_files(urls, "MN", periods)
    assert list(files) == ["01", "971"] and [p for p, _ in files["01"]] == ["2000-2009", "previous-2020-2024"]   # no `latest`
    hourly = E.mf_files(urls + [MF_BASE + "HOR/H_01_previous-2020-2024.csv.gz"], "H", E.MF_SUBSETS["meteofrance_H"][2])
    assert hourly == {"01": [("2010-2019", MF_BASE + "HOR/H_01_2010-2019.csv.gz")]}       # the years we hold from ISD-Lite stay out


def test_meteofrance_rows_become_one_item_per_station():
    frame = E.mf_frame(io.StringIO(MF_RAIN), "AAAAMMJJHHMN", E.MF_RAIN_CHANNELS)
    items = list(E.mf_items(frame, "AAAAMMJJHHMN", E.MF_RAIN_CHANNELS, 360))
    assert [it["id"] for it in items] == ["mf_01014002", "mf_93048001", "mf_93050001"]         # eight digits, as in the file
    assert items[1]["start"] == CC.seconds("2021-12-24 06:00") and items[1]["channels"][0][1].tolist() == pytest.approx([0.4, 0.0])
    rain = items[2]["channels"][0]
    assert rain[0] == "precipitation" and rain[2] == "mm" and rain[3] == "" and items[2]["start"] == CC.seconds("2021-12-24 06:12")
    np.testing.assert_allclose(rain[1], [0.2, NAN, NAN, 0.2, NAN], rtol=1e-6)        # 06:36 is doubtful (code 2): left out
    hourly = E.mf_frame(io.StringIO(MF_HOURLY), "AAAAMMJJHH", E.MF_HOURLY_CHANNELS)
    (item,) = E.mf_items(hourly, "AAAAMMJJHH", E.MF_HOURLY_CHANNELS, 3600)
    assert item["start"] == CC.seconds("2021-12-21 16:00") and len(item["channels"]) == len(E.MF_HOURLY_CHANNELS)
    np.testing.assert_allclose(channel(item, "temperature")[1], [1.6, NAN, 1.1], rtol=1e-6)
    assert np.isnan(channel(item, "wind_speed")[1]).all()                              # its only value was doubtful
    assert channel(item, "humidity")[1][2] == 88 and np.isnan(channel(item, "pressure")[1]).all()
    (coded,) = E.mf_items(hourly.assign(VV=np.float32(99999)), "AAAAMMJJHH", E.MF_HOURLY_CHANNELS, 3600)
    assert np.isnan(channel(coded, "visibility")[1]).all()                             # 99999: a visibility that was not read


# ---------------------------------------------------------------- MeteoSwiss, GeoSphere
CH_FILE = """station_abbr;reference_timestamp;tre200s0;tre005s0;tresurs0;xchills0;ure200s0;tde200s0;pva200s0;prestas0;pp0qnhs0;pp0qffs0;ppz850s0;ppz700s0;fkl010z1;fve010z0;fkl010z0;dkl010z0;wcc006s0;fu3010z0;fkl010z3;fu3010z1;fu3010z3;rre150z0;htoauts0;gre000z0;ods000z0;oli000z0;olo000z0;osr000z0;sre000z0;tso005s0;tso010s0;tso020s0
ABO;01.01.2010 00:00;-0.8;-3.3;-3.6;-0.8;91.7;-2;5.3;843.9;990.6;;1268.2;;1;0.4;0.5;218;0;1.4;0.9;3.6;3.2;0;3;0;;;;;0;;;
ABO;01.01.2010 00:10;-0.1;-3;-3.4;-0.1;88.7;-1.7;5.4;843.8;990.5;;1267.1;;1.2;0.4;0.6;283;0;1.4;1.2;4.3;4.3;0;3;;;;;;0;;;
"""
AT_FILE = """time,station,tl,rf,p,ffam,ffx,rr,cglo,so,sh,substation
2015-01-01T00:00+00:00,1,-6.4,91,940.8,0.4,0.7,0.0,0,0,,10200
2015-01-01T00:10+00:00,1,-6.6,91,940.7,0.5,0.8,0.0,0,0,,10200
"""


def test_meteoswiss_assets_and_files():
    asset = lambda name: {"href": "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/abo/" + name}
    names = ["ogd-smn_abo_t_historical_2000-2009.csv", "ogd-smn_abo_t_historical_2010-2019.csv",
             "ogd-smn_abo_t_historical_2020-2029.csv", "ogd-smn_abo_t_recent.csv", "ogd-smn_abo_h_historical_2010-2019.csv"]
    page = {"features": [{"id": "abo", "assets": {n: asset(n) for n in names}}, {"id": "new", "assets": {}}],
            "links": [{"rel": "self", "href": "x"}, {"rel": "next", "href": "https://data.geo.admin.ch/next"}]}
    found, more = E.ch_assets(page)
    assert more == "https://data.geo.admin.ch/next" and list(found) == ["abo"]
    assert [u.rsplit("_", 1)[1] for u in found["abo"]] == ["2010-2019.csv", "2020-2029.csv"]   # ten minutes, kept decades
    assert E.ch_assets({"features": []}) == ({}, None)
    when, values = E.ch_table(io.StringIO(CH_FILE))
    assert when.tolist() == [CC.seconds("2010-01-01 00:00"), CC.seconds("2010-01-01 00:10")]
    by = dict(zip([name for _, name, _ in E.CH_CHANNELS], values.T))
    np.testing.assert_allclose(by["temperature"], [-0.8, -0.1], rtol=1e-6)
    np.testing.assert_allclose(by["pressure"], [843.9, 843.8], rtol=1e-6)
    np.testing.assert_allclose(by["wind_gust"], [1.0, 1.2], rtol=1e-6)
    np.testing.assert_allclose(by["global_radiation"], [0.0, NAN]) and by["snow_depth"].tolist() == [3.0, 3.0]


def test_geosphere_stations_and_answers():
    meta = {"stations": [{"id": 1, "valid_from": "1983-05-01T00:00:00+00:00", "valid_to": "2100-12-31T00:00:00+00:00"},
                         {"id": 7, "valid_from": "2016-03-01T00:00:00+00:00", "valid_to": "2100-12-31T00:00:00+00:00"},
                         {"id": 9, "valid_from": "1990-01-01T00:00:00+00:00", "valid_to": "2020-06-30T00:00:00+00:00"}]}
    assert E.at_stations(meta, (2015, 2024)) == ["1"]
    when, values = E.at_table(io.StringIO(AT_FILE))
    assert when.tolist() == [CC.seconds("2015-01-01 00:00"), CC.seconds("2015-01-01 00:10")] and values.shape == (2, 8)
    np.testing.assert_allclose(values[1], [-6.6, 91, 940.7, 0.5, 0.8, 0.0, 0, 0], rtol=1e-6)
    broken = E.at_table(io.StringIO(AT_FILE.replace(",0.5,0.8,", ",2890.0,2890.0,").replace(",-6.4,", ",123.1,")))[1]
    np.testing.assert_allclose(broken, [[NAN, 91, 940.8, 0.4, 0.7, 0.0, 0, 0], [-6.6, 91, 940.7, NAN, NAN, 0.0, 0, 0]], rtol=1e-6)   # failed sensors
    # Two years of the parameters of a station stay under the million values a request may ask for.
    assert 2 * 366 * 144 * len(E.AT_CHANNELS) < 1_000_000 and 3600 / E.AT_PAUSE < 240


# ---------------------------------------------------------------- GHCN
GHCNH_LIST = """ASM00094103 -14.1167  123.5333    5.0    BROWSE ISLAND AWS                      94103 AU
ASN00066062 -33.8607  151.2050   39.0    SYDNEY (OBSERVATORY HILL)              94768 AU
AYU089564-1 -67.6000   62.8700   16.0    MAWSON                                 89564 AQ
FRM00007004  50.8667    1.5833   45.0    CAP GRIS NEZ                           07004 FR
GMN00002444  50.9251   11.5830  155.0    JENA (STERNWARTE)                            DE
USW00003017  39.8467 -104.6561 1647.1 CO DENVER INTL AP                         72565 US
"""
GHCND_LIST = """ASN00066062 -33.8607  151.2050   39.0    SYDNEY (OBSERVATORY HILL)              94768
GM000004204  50.9267   11.5842  155.0    JENA STERNWARTE
NFM00094996 -29.0420  167.9390  113.1    NORFOLK ISLAND INTL            GSN     94996
USW00003017  39.8467 -104.6561 1647.1 CO DENVER INTL AP                         72565
"""
GHCND_INVENTORY = """GM000004204  50.9267   11.5842 TMAX 1824 2026
GM000004204  50.9267   11.5842 TMIN 1824 2026
GM000004204  50.9267   11.5842 PRCP 1826 2026
ASN00066062 -33.8607  151.2050 TMAX 1859 2026
ASN00066062 -33.8607  151.2050 TMIN 1859 2026
ASN00066062 -33.8607  151.2050 PRCP 1858 2026
USW00003017  39.8467 -104.6561 TMAX 1994 2026
USW00003017  39.8467 -104.6561 TMIN 1994 2026
USW00003017  39.8467 -104.6561 PRCP 1994 2026
USC00042319  36.4622 -116.8669 TMAX 1911 2026
USC00042319  36.4622 -116.8669 TMIN 1911 2026
USC00042319  36.4622 -116.8669 PRCP 1911 2026
USC00042319  36.4622 -116.8669 SNOW 1911 2026
"""


def test_australia_and_jena_are_left_out_of_the_noaa_networks():
    hourly = E.ghcn_stations(GHCNH_LIST)
    assert hourly["GMN00002444"] == ("JENA (STERNWARTE)", "", "DE") and hourly["ASM00094103"] == ("BROWSE ISLAND AWS", "94103", "AU")
    assert [s for s in hourly if E.ghcn_allowed(s, *hourly[s])] == ["FRM00007004", "USW00003017"]
    daily = E.ghcn_stations(GHCND_LIST)
    assert daily["NFM00094996"] == ("NORFOLK ISLAND INTL", "94996", "") and daily["GM000004204"][0] == "JENA STERNWARTE"
    assert [s for s in daily if E.ghcn_allowed(s, *daily[s])] == ["USW00003017"]
    # Every form an Australian station takes: the id of the Bureau, the country, the WMO block, the number in the id.
    assert not E.ghcn_allowed("ASN00066062") and not E.ghcn_allowed("XXW00012345", country="AU")
    assert not E.ghcn_allowed("XXW00012345", wmo="95111") and not E.ghcn_allowed("NFM00094996")
    assert not E.ghcn_allowed("XXW00012345", wmo="96996") and not E.ghcn_allowed("AYM00089571")
    assert E.ghcn_allowed("USW00094728", "NEW YORK CNTRL PK TWR", "72506", "US")         # a WBAN number is not a WMO one
    assert E.ghcn_allowed("AU000005901", "WIEN", "11035")                                 # AU is Austria in these ids
    assert not E.ghcn_allowed("USC00164696", "LA JENA") and not E.ghcn_allowed("CA006127514", "SAUGEEN SHORES")
    assert E.ghcn_allowed("MXN00024130", "GRANJENAL")
    # The long daily records, then the sample: Sydney and Jena never come out of it.
    long = E.ghcnd_long(GHCND_INVENTORY, 60)
    assert long == ["ASN00066062", "GM000004204", "USC00042319"]                           # Denver starts in 1994
    assert [s for s in long if s in daily and E.ghcn_allowed(s, *daily[s])] == []


def test_listing_pages_are_followed():
    page = ("<IsTruncated>true</IsTruncated><Contents><Key>hourly/access/by-year/2015/parquet/GHCNh_ACL000BARA9_2015.parquet</Key>"
            "<Size>340401</Size></Contents><Contents><Key>hourly/access/by-year/2015/parquet/GHCNh_ACW00011647_2015.parquet</Key></Contents>")
    keys, marker = E.s3_keys(page + "<NextMarker>hourly/access/by-year/2015/parquet/GHCNh_ACW00011647_2015.parquet</NextMarker>")
    assert len(keys) == 2 and marker == keys[1]
    assert E.s3_keys(page)[1] == keys[1]                                           # no marker given: the last key
    assert E.s3_keys(page.replace("true", "false")) == (keys, None) and E.s3_keys("<ListBucketResult/>") == ([], None)


def test_ghcnh_reports_become_hours():
    rows = [  # DATE, temperature, its code, humidity, station pressure, sea pressure, wind, visibility, precipitation, sky
        ("2015-01-01T00:00:00", -8.9, "1", "67", 838.0, 1030.1, 2.6, "16.0", NAN, "02;;", None),
        ("2015-01-01T00:53:00", -11.7, "5", "58", 836.4, 1030.8, 3.1, "16.093", 0.0, None, "FEW:02;"),
        ("2015-01-01T01:20:00", -12.0, "5", "56", 836.2, NAN, 4.0, "9.656", 0.5, None, "BKN:07;"),
        ("2015-01-01T01:53:00", -14.0, "5", "55", 836.0, NAN, 5.0, "6.437", 1.3, None, "VV:09;"),
        ("2015-01-01T03:53:00", 30.0, "s", "50", NAN, NAN, 4.0, None, NAN, None, None),          # a spike: flagged
        ("2015-01-01T04:10:00", -9.0, "A", "x", NAN, NAN, NAN, None, NAN, None, None),
    ]
    frame = pd.DataFrame(rows[::-1], columns=["DATE", "temperature", "temperature_Quality_Code", "relative_humidity",
                                              "station_level_pressure", "sea_level_pressure", "wind_speed", "visibility",
                                              "precipitation", "sky_condition", "sky_cover_summation_1"])
    item = E.ghcnh_item("USW00003017", frame)
    assert item["id"] == "ghcnh_USW00003017" and item["start"] == CC.seconds("2015-01-01 00:00")
    assert [c[0] for c in item["channels"]] == ["temperature", "humidity", "pressure", "wind_speed", "precipitation",
                                               "visibility", "cloud_cover"]
    # Hours 00, 01 (the report of 00:53), 02 (01:20 and 01:53), 03 (nothing), 04 (03:53), 05 (04:10).
    np.testing.assert_allclose(channel(item, "temperature")[1], [-8.9, -11.7, -13.0, NAN, NAN, -9.0], rtol=1e-6)
    np.testing.assert_allclose(channel(item, "humidity")[1], [67, 58, 55.5, NAN, 50, NAN])
    np.testing.assert_allclose(channel(item, "precipitation")[1], [NAN, 0.0, 1.3, NAN, NAN, NAN], rtol=1e-6)   # the running total
    np.testing.assert_allclose(channel(item, "cloud_cover")[1], [2, 2, 7, NAN, NAN, NAN])       # 09, sky hidden, is no cover
    np.testing.assert_allclose(channel(item, "pressure")[1][:3], [838.0, 836.4, 836.1], rtol=1e-6)
    assert {c[3] for c in item["channels"]} == {""}
    # A station that reports no station-level pressure gives its sea-level one, under its name.
    sea = E.ghcnh_item("FRM00007004", frame.assign(station_level_pressure=NAN))
    assert "sea_level_pressure" in [c[0] for c in sea["channels"]] and channel(sea, "sea_level_pressure")[1][0] == pytest.approx(1030.1)
    # A file without one of the columns still reads.
    assert np.isnan(channel(E.ghcnh_item("X", frame.drop(columns=["visibility", "sky_condition"])), "visibility")[1]).all()
    assert np.isnan(channel(E.ghcnh_item("X", frame.assign(relative_humidity=-999.0)), "humidity")[1]).all()    # a code, not 999 % below zero
    scaled = E.ghcnh_item("X", frame.assign(station_level_pressure=1.0235e7, sea_level_pressure=np.nan, temperature=378.0))
    assert np.isnan(channel(scaled, "temperature")[1]).all() and not [c for c in scaled["channels"] if c[0] == "pressure" and np.isfinite(c[1]).any()]


def test_daily_rows_become_a_station_item():
    text = ("AE000041196,19440320,TMAX,380,,,I,\nAE000041196,19440322,TMAX,319,,,I,\nAE000041196,19440321,TMAX,999,,X,I,\n"
            "AE000041196,19440320,TMIN,191,,,I,\nAE000041196,19440320,PRCP,25,,,I,\nAE000041196,19440323,SNWD,120,,,I,\n"
            "AE000041196,19440320,TAVG,300,H,,S,\n")
    frame = pd.read_csv(io.StringIO(text), header=None, usecols=[1, 2, 3, 5], dtype={"quality": str},
                        names=["station", "date", "element", "value", "measure", "quality", "source", "hour"])
    item = E.ghcnd_item("AE000041196", frame)
    assert item["start"] == CC.seconds("1944-03-20") and [c[0] for c in item["channels"]] == ["tmax", "tmin", "precipitation",
                                                                                           "snowfall", "snow_depth"]
    np.testing.assert_allclose(channel(item, "tmax")[1], [38.0, NAN, 31.9, NAN], rtol=1e-6)     # the flagged day is a hole
    np.testing.assert_allclose(channel(item, "precipitation")[1], [2.5, NAN, NAN, NAN], rtol=1e-6)
    np.testing.assert_allclose(channel(item, "snow_depth")[1], [NAN, NAN, NAN, 120.0])
    assert np.isnan(channel(item, "snowfall")[1]).all() and channel(item, "tmin")[2] == "degC"


# ---------------------------------------------------------------- solar wind and indices
OMNI_MINUTES = """2015   1  0  0 51 51   6   1   0   2848     23  0.02 999999    5.93    5.43   -1.49    1.85   -1.91    1.41    0.04    0.20   530.9  -530.6    -9.1   -14.7   2.97  139683.  1.67 999.99   0.94   7.7  194.37  -17.38  -13.23   13.53   -0.51    0.37    34    -6    28    -2   -20    34    17  -0.23  5.7
2015   1  0  1 51 51  20   4   0   2719    102  0.05    189    6.07    5.16   -2.51    1.82   -2.89    1.12    0.22    0.82   532.4  -532.2    -9.0   -11.9   2.97  132034.  1.68  -0.60   0.87   7.6  194.37  -17.38  -13.23   13.46   -0.51    0.26    32    -5    27    -2   -20    33    18  -0.28  5.7
2015   1  0  3 99 99 999 999 999 999999 999999 99.99 999999 9999.99 9999.99 9999.99 9999.99 9999.99 9999.99 9999.99 9999.99 99999.9 99999.9 99999.9 99999.9 999.99 9999999. 99.99 999.99 999.99 999.9 9999.99 9999.99 9999.99 9999.99 9999.99 9999.99    30    -5    25    -2   -19    33    17  -0.30 99.9
"""
OMNI_HOURS = """2015   1  0 2475 51 52  56  36   6.1   6.0  17.5 333.7   5.1  -2.5   1.8  -2.9   1.1   0.6   1.2   0.8   0.8   0.4  131106.   2.8  568.   1.0  -3.6 0.050  1.81   27977.   0.7   14.   1.3   0.8 0.012  -0.62   0.81   7.8 23 104   -18   42 999999.99 99999.99 99999.99     0.15     0.06     0.04 -1   9 132.9  -0.2    -9    33  6.0
2015   1  2 2475 51 52  59  36   4.3   4.2  -3.7 326.3   3.5  -2.3  -0.3  -2.2  -0.8   0.1   0.8   0.3   0.5   0.5  110853.   2.5  579.   2.0  -2.8 0.036  1.60   12513.   0.1    3.   0.3   0.2 0.003   0.41   1.35  10.6 23 104   -20  105 999999.99 99999.99 99999.99     0.14     0.06     0.04 -1   9 132.9   0.6   -57    48  7.2
"""
GFZ_HP30 = """# PURPOSE: This file distributes the Hp30 index and ap30 index of the geomagnetic Hpo index family
# LICENSE: CC BY 4.0
#YYY MM DD hh.h hh._m        days      days_m   Hp30 ap30 D
2014 12 31 23.5 23.75 30315.97917 30315.98958  4.000   27 0
2015 01 01 00.0 00.25 30316.00000 30316.01042  1.667    6 0
2015 01 01 00.5 00.75 30316.02083 30316.03125 -1.000   -1 0
"""
GFZ_KP = """# LICENSE: CC BY 4.0, except for the sunspot numbers contained in this file, which have the CC BY-NC 4.0 license
#YYY MM DD  days  days_m  Bsr dB    Kp1    Kp2    Kp3    Kp4    Kp5    Kp6    Kp7    Kp8  ap1  ap2  ap3  ap4  ap5  ap6  ap7  ap8    Ap  SN F10.7obs F10.7adj D
1932 01 01     0     0.5 1352 10  3.333  2.667  2.333  2.667  3.333  2.667  3.333  3.333   18   12    9   12   18   12   18   18    15  22     -1.0     -1.0 2
1932 01 02     1     1.5 1352 11  3.667  3.667  3.333  3.667  3.333  4.667  3.000 -1.000   22   22   18   22   18   39   15   -1    26  43     -1.0     -1.0 2
"""
NOT_OURS = ("ae", "al", "au", "sym", "asy", "dst", "pc", "sunspot", "r", "sn", "f10")


def test_the_solar_wind_is_read_without_the_indices_of_other_holders():
    when, values = E.omni_table(io.StringIO(OMNI_MINUTES), E.OMNI_MINUTE, minutes=True)
    assert when.tolist() == [CC.seconds("2015-01-01 00:00"), CC.seconds("2015-01-01 00:01"), CC.seconds("2015-01-01 00:03")]
    names = [name for _, name, _, _ in E.OMNI_MINUTE]
    by = dict(zip(names, values.T))
    np.testing.assert_allclose(by["b_magnitude"], [5.93, 6.07, NAN], rtol=1e-6)
    np.testing.assert_allclose(by["bz_gsm"], [1.41, 1.12, NAN], rtol=1e-6)
    np.testing.assert_allclose(by["flow_speed"], [530.9, 532.4, NAN], rtol=1e-6)
    np.testing.assert_allclose(by["proton_temperature"], [139683, 132034, NAN])
    np.testing.assert_allclose(by["electric_field"], [NAN, -0.60, NAN], rtol=1e-6)        # 999.99 is its fill value
    # AE, AL, AU, SYM, ASY (words 37 to 43), PC (44) of the minute file; Kp, R, Dst, AE (38 to 41), ap, F10.7, PC, AL,
    # AU (49 to 53) of the hourly one: no kept column is one of them, and no value of theirs comes through.
    assert max(c for c, _, _, _ in E.OMNI_MINUTE) < 37 and max(c for c, _, _, _ in E.OMNI_HOUR) < 38
    assert not set(names) & set(NOT_OURS) and not {n for _, n, _, _ in E.OMNI_HOUR} & set(NOT_OURS)
    assert not np.isin(values[np.isfinite(values)], [34.0, -6.0, 28.0, -20.0, 17.0, -0.23]).any()
    hours, hourly = E.omni_table(io.StringIO(OMNI_HOURS), E.OMNI_HOUR, minutes=False)
    assert hours.tolist() == [CC.seconds("2015-01-01 00:00"), CC.seconds("2015-01-01 02:00")]
    by = dict(zip([name for _, name, _, _ in E.OMNI_HOUR], hourly.T))
    np.testing.assert_allclose([by["b_magnitude"][0], by["bx_gse"][0], by["by_gsm"][0], by["bz_gsm"][0]], [6.1, 5.1, -2.9, 1.1], rtol=1e-6)
    np.testing.assert_allclose([by["proton_temperature"][0], by["proton_density"][0], by["flow_speed"][0]], [131106, 2.8, 568], rtol=1e-6)
    np.testing.assert_allclose([by["flow_pressure"][1], by["electric_field"][1]], [1.60, 0.41], rtol=1e-6)
    assert not np.isin(hourly, [23.0, 104.0, -18.0, 42.0, 9.0, 132.9, -9.0, 33.0]).any()       # Kp, R, Dst, AE, ap, F10.7, AL, AU


def test_the_geomagnetic_indices_are_held_over_their_intervals():
    when, values = E.gfz_hpo(GFZ_HP30)
    assert when.tolist() == [CC.seconds("2014-12-31 23:30"), CC.seconds("2015-01-01 00:00"), CC.seconds("2015-01-01 00:30")]
    np.testing.assert_allclose(values, [[4.0, 27], [1.667, 6], [NAN, NAN]], rtol=1e-6)
    three, kp = E.gfz_kp(GFZ_KP)
    assert len(three) == 16 and three[1] - three[0] == 10800 and three[8] == CC.seconds("1932-01-02")
    np.testing.assert_allclose(kp[:3], [[3.333, 18], [2.667, 12], [2.333, 9]], rtol=1e-6)
    assert np.isnan(kp[15]).all() and not np.isin(kp, [43.0, 26.0, 1352.0]).any()            # neither SN nor the daily Ap
    wind_when, wind = E.omni_table(io.StringIO(OMNI_MINUTES), E.OMNI_MINUTE, minutes=True)
    item = E.omni_item("omni_2015", wind_when, wind, E.OMNI_MINUTE,
                       [("hp30", when, values[:, 0], 1800), ("ap30", when, values[:, 1], 1800)], 60)
    assert item["start"] == CC.seconds("2015-01-01") and len(item["channels"]) == len(E.OMNI_MINUTE) + 2
    assert [c[3] for c in item["channels"]] == ["past"] * len(E.OMNI_MINUTE) + ["target", "target"]
    np.testing.assert_allclose(channel(item, "hp30")[1], [1.667] * 4, rtol=1e-6)            # the half hour that holds 00:00-00:03
    assert np.isnan(channel(item, "flow_speed")[1][2:]).all()                              # 00:02 is absent, 00:03 is fill
    late = E.held(np.array([CC.seconds("2015-01-01 00:45"), CC.seconds("2015-01-01 01:10"), 0]), when, values[:, 1], 1800)
    assert np.isnan(late).all()                                                            # missing, after the file, before it
    # An index file that no longer meets the solar wind stops the collector.
    assert E.with_indices(item, ("hp30", "ap30")) is item
    lost = E.omni_item("omni_2015", wind_when, wind, E.OMNI_MINUTE, [("hp30", when + 10**7, values[:, 0], 1800)], 60)
    with pytest.raises(ValueError, match="omni_2015: the index hp30 covers 0% of the steps"):
        E.with_indices(lost, ("hp30",))
    assert E.with_indices(lost, ()) is lost                                                # before 1985 there is no Hp30


# ---------------------------------------------------------------- European air quality
def eea_rows(point, pollutant, hours, values, validity=1, rate="hour"):
    return pd.DataFrame({"Samplingpoint": point, "Pollutant": pollutant, "Start": pd.to_datetime(hours), "Value": values,
                         "Unit": "ug.m-3", "AggType": rate, "Validity": validity})


def test_sampling_points_are_gathered_by_station_where_the_name_says_it():
    station = {"LU/SPO-LU0101A_00008_100.parquet": "LU_LU0101A", "LU/SPO-LU0101A_00005_101.parquet": "LU_LU0101A",
               "DE/SPO.DE_DEBB007_NO2_dataGroup1.parquet": "DE_DEBB007", "FR/SPO-FR01001_38.parquet": "FR_FR01001",
               "IT/SPO.IT0063A_8_chemi_2000-04-16_00_00_00.parquet": "IT_IT0063A", "AT/SPO.01.0001.1557.8.1.parquet": "AT_01.0001",
               "CZ/SPO.CZ_ABRAA_NO2_40268.parquet": "CZ_ABRAA", "ES/SP_01022001_10_47.parquet": "ES_01022001",
               "IE/SPO.IE.IE0001RSample1_7.parquet": "IE_IE0001R", "NO/SPO_NO0002R_1_1569.parquet": "NO_NO0002R",
               "TR/SPO-TR010113_0001.parquet": "TR_TR010113", "AD/SPO-AD0942A-0001.parquet": "AD_AD0942A",
               "IS/SPO-STA-IS0063A_00001_100.parquet": "IS_IS0063A", "SE/SPO-FI00427_00753_100.parquet": "SE_FI00427",
               # No station in the name: the sampling point stays alone.
               "GB/GB_SamplingPoint_105.parquet": "GB_GB_SamplingPoint_105", "HR/HR_DOC_TYPE_D_SPO_1011.parquet": "HR_HR_DOC_TYPE_D_SPO_1011"}
    assert {blob: E.eea_station(blob) for blob in station} == station
    page = ("\ufeff<EnumerationResults><Blobs><Blob><Name>LU/SPO-LU0100A_00005_100.parquet</Name><Url>https://x/LU/SPO-LU0100A_00005_100.parquet</Url>"
            "<Properties><Last-Modified>Fri, 03 Jul 2026 06:48:36 GMT</Last-Modified><Etag>0x8DED8CF1B44363C</Etag><Content-Length>8645</Content-Length>"
            "<Content-Type>application/octet-stream</Content-Type></Properties></Blob><Blob><Name>LU/readme.txt</Name><Properties>"
            "<Content-Length>12</Content-Length></Properties></Blob><Blob><Name>LU/SPO-LU0101A_00007_100.parquet</Name><Properties>"
            "<Content-Length>1454421</Content-Length></Properties></Blob></Blobs><NextMarker>2!296!MDAw--</NextMarker></EnumerationResults>")
    assert E.eea_blobs(page) == ({"LU/SPO-LU0100A_00005_100.parquet": 8645, "LU/SPO-LU0101A_00007_100.parquet": 1454421}, "2!296!MDAw--")
    assert E.eea_blobs(page.replace("<NextMarker>2!296!MDAw--</NextMarker>", "<NextMarker />"))[1] is None


def test_london_2017_and_italy_2004_are_cut_from_the_air_quality_stations():
    days = np.array([CC.seconds(d) for d in ("2016-12-31 23:00", "2017-01-01 00:00", "2018-06-30 23:00", "2018-07-01 00:00",
                                             "2004-02-29 23:00", "2004-03-01 00:00", "2005-04-30 23:00", "2005-05-01 00:00")])
    assert E.eea_masked("GB", days).tolist() == [False, True, True, False, False, False, False, False]
    assert E.eea_masked("IT", days).tolist() == [False, False, False, False, False, True, True, False]
    assert not E.eea_masked("FR", days).any()
    hours = ["2016-12-31 22:00", "2016-12-31 23:00", "2017-01-01 00:00", "2017-06-01 12:00", "2018-07-01 00:00"]
    frame = eea_rows("GB/GB_SamplingPoint_105", 8, hours, [10.0, 11.0, 12.0, 13.0, 14.0])
    london = E.eea_item("GB_GB_SamplingPoint_105", frame)
    no2 = channel(london, "NO2")[1]
    assert london["start"] == CC.seconds("2016-12-31 22:00") and len(no2) == 2 + 24 * (365 + 181) + 1
    assert E.eea_item("FR_FR01001", eea_rows("FR/SPO-FR01001_8", 8, ["2026-01-01 00:00"], [9.0])) is None      # after the end
    filled = E.eea_item("FR_FR01001", eea_rows("FR/SPO-FR01001_8", 8, ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"], [9.0, 99999.0, 7.0]))
    np.testing.assert_allclose(channel(filled, "NO2")[1], [9.0, NAN, 7.0])            # 99999 flagged valid: a fill value all the same
    assert no2[:2].tolist() == [10.0, 11.0] and no2[-1] == 14.0 and np.isnan(no2[2:-1]).all()      # nothing of the window
    assert np.isfinite(channel(E.eea_item("FR_FR01001", frame), "NO2")[1]).sum() == 5
    italy = eea_rows("IT/SPO.IT0063A_8_chemi", 8, ["2004-06-01 00:00", "2004-12-01 00:00"], [40.0, 50.0])
    assert E.eea_item("IT_IT0063A", italy) is None
    assert set(E.EEA_MASKED) == {"GB", "IT"} and E.EEA.endswith("airquality-p-e1a")          # verified data only: 2013 on


def test_the_pollutants_of_a_station_share_its_hours():
    hours = ["2015-03-01 00:00", "2015-03-01 01:00", "2015-03-01 03:00"]
    frame = pd.concat([
        eea_rows("LU/SPO-LU0101A_00008_100", 8, hours, [20.0, 22.0, 24.0], validity=[1, -1, 2]),
        eea_rows("LU/SPO-LU0101A_00008_101", 8, hours[1:], [99.0, 98.0]),                 # a second analyser of NO2
        eea_rows("LU/SPO-LU0101A_00007_100", 7, hours[:1], [61.0]),
        eea_rows("LU/SPO-LU0101A_00005_100", 5, ["2015-03-01 00:00"], [30.0], rate="day"),   # daily: not on this axis
        eea_rows("LU/SPO-LU0101A_05012_100", 5012, hours[:1], [0.3]),                       # lead in PM10: not asked for
        eea_rows("LU/SPO-LU0101A_00001_100", 1, hours[:1], [-999.0]),                        # a fill value flagged valid
    ], ignore_index=True)
    item = E.eea_item("LU_LU0101A", frame)
    assert item["start"] == CC.seconds("2015-03-01") and [c[0] for c in item["channels"]] == ["SO2", "O3", "NO2"]
    np.testing.assert_allclose(channel(item, "NO2")[1], [20.0, 99.0, NAN, 24.0])           # the first point where it is valid
    np.testing.assert_allclose(channel(item, "O3")[1], [61.0, NAN, NAN, NAN])
    assert np.isnan(channel(item, "SO2")[1]).all() and channel(item, "NO2")[2:] == ("ug.m-3", "")


# ---------------------------------------------------------------- USDA NASS
NASS_HEADER = ("SOURCE_DESC\tSECTOR_DESC\tGROUP_DESC\tCOMMODITY_DESC\tCLASS_DESC\tPRODN_PRACTICE_DESC\tUTIL_PRACTICE_DESC\t"
               "STATISTICCAT_DESC\tUNIT_DESC\tSHORT_DESC\tDOMAIN_DESC\tDOMAINCAT_DESC\tAGG_LEVEL_DESC\tSTATE_ANSI\tSTATE_FIPS_CODE\t"
               "STATE_ALPHA\tSTATE_NAME\tASD_CODE\tASD_DESC\tCOUNTY_ANSI\tCOUNTY_CODE\tCOUNTY_NAME\tREGION_DESC\tZIP_5\tWATERSHED_CODE\t"
               "WATERSHED_DESC\tCONGR_DISTRICT_CODE\tCOUNTRY_CODE\tCOUNTRY_NAME\tLOCATION_DESC\tYEAR\tFREQ_DESC\tBEGIN_CODE\tEND_CODE\t"
               "REFERENCE_PERIOD_DESC\tWEEK_ENDING\tLOAD_TIME\tVALUE\tCV_%")
NASS_REAL = ("SURVEY\tCROPS\tFIELD CROPS\tSOYBEANS\tALL CLASSES\tALL PRODUCTION PRACTICES\tALL UTILIZATION PRACTICES\t"
             "CONDITION, PREVIOUS YEAR\tPCT VERY POOR\tSOYBEANS - CONDITION, PREVIOUS YEAR, MEASURED IN PCT VERY POOR\tTOTAL\t"
             "NOT SPECIFIED\tSTATE\t22\t22\tLA\tLOUISIANA\t\t\t\t\t\t\t\t00000000\t\t\t9000\tUNITED STATES\tLOUISIANA\t2018\tWEEKLY\t"
             "22\t22\tWEEK #22\t2018-06-03\t2018-06-04 16:00:02\t1\t ")


def nass_row(statistic, unit, value, week="", year="2018", rate="WEEKLY", state="IA", level="STATE", begin="00",
             period="", commodity="CORN", short=None, domain="TOTAL"):
    cells = dict.fromkeys(NASS_HEADER.split("\t"), "")
    cells.update(COMMODITY_DESC=commodity, CLASS_DESC="ALL CLASSES", PRODN_PRACTICE_DESC="ALL PRODUCTION PRACTICES",
                 UTIL_PRACTICE_DESC="GRAIN", STATISTICCAT_DESC=statistic, UNIT_DESC=unit, DOMAIN_DESC=domain,
                 SHORT_DESC=short or f"{commodity}, GRAIN - {statistic}, MEASURED IN {unit}", AGG_LEVEL_DESC=level,
                 STATE_ALPHA=state, YEAR=year, FREQ_DESC=rate, BEGIN_CODE=begin, REFERENCE_PERIOD_DESC=period,
                 WEEK_ENDING=week, VALUE=value)
    return "\t".join(cells.values())


def nass_frame(rows):
    text = "\n".join([NASS_HEADER, NASS_REAL] + rows) + "\n"
    frame = pd.read_csv(io.StringIO(text), sep="\t", usecols=list(E.NASS_COLUMNS), dtype=str, quoting=3, keep_default_na=False)
    return E.nass_kept(frame)


def test_the_bulk_files_of_the_day_are_found_on_the_page():
    page = ('<a href="/sites/default/files/datasets/qs.animals_products_20261128.txt.gz" download>qs.animals_products_20261128.txt.gz</a>'
            '<a href="/sites/default/files/datasets/qs.crops_20261128.txt.gz" download>qs.crops_20261128.txt.gz</a>')
    assert E.nass_links(page) == {"animals_products": "https://www.nass.usda.gov/sites/default/files/datasets/qs.animals_products_20261128.txt.gz",
                                  "crops": "https://www.nass.usda.gov/sites/default/files/datasets/qs.crops_20261128.txt.gz"}
    assert set(E.NASS_FILES) <= set(E.nass_links(page))


def test_weekly_progress_comes_with_what_the_report_prints_beside_it():
    frame = nass_frame([
        nass_row("PROGRESS", "PCT PLANTED", "12", "2018-04-22"), nass_row("PROGRESS", "PCT PLANTED", "45", "2018-05-06"),
        nass_row("PROGRESS, PREVIOUS YEAR", "PCT PLANTED", "30", "2018-05-06"),
        nass_row("PROGRESS, 5 YEAR AVG", "PCT PLANTED", "28", "2018-05-06"),
        nass_row("PROGRESS", "PCT HARVESTED", "(NA)", "2018-04-29"), nass_row("PROGRESS", "PCT HARVESTED", "3", "2018-05-05"),
        nass_row("PROGRESS", "PCT PLANTED", "50", "2018-05-06", state="US", level="NATIONAL"),
        nass_row("PROGRESS", "PCT PLANTED", "70", "2018-05-06", level="COUNTY"),              # below the state: not taken
        nass_row("PROGRESS", "PCT PLANTED", "71", "2018-05-06", domain="IRRIGATION STATUS"),  # a breakdown: not taken
        nass_row("CONDITION", "PCT GOOD", "61", "2018-06-03"), nass_row("YIELD", "BU / ACRE", "190", rate="ANNUAL"),
        nass_row("PROGRESS", "PCT PLANTED", "9", "2026-04-26", year="2026"),                  # the running year: not taken
    ])
    assert len(frame) == 9                                                # 8 of ours and the real row; yield, county, breakdown are gone
    items = list(E.nass_weekly_items(frame, "PROGRESS"))
    assert [it["id"] for it in items] == ["progress: CORN, ALL CLASSES, ALL PRODUCTION PRACTICES, GRAIN @ IA",
                                          "progress: CORN, ALL CLASSES, ALL PRODUCTION PRACTICES, GRAIN @ US"]
    iowa = items[0]
    assert iowa["start"] == CC.seconds("2018-04-22") and pd.Timestamp(iowa["start"], unit="s").day_name() == "Sunday"
    assert [(c[0], c[3]) for c in iowa["channels"]] == [("PCT HARVESTED", ""), ("PCT PLANTED", ""), ("PCT PLANTED, 5 YEAR AVG", "known"),
                                                        ("PCT PLANTED, PREVIOUS YEAR", "known")]
    np.testing.assert_allclose(channel(iowa, "PCT PLANTED")[1], [12, NAN, 45])
    np.testing.assert_allclose(channel(iowa, "PCT HARVESTED")[1], [NAN, NAN, 3])            # (NA) is no number; a Saturday report
    np.testing.assert_allclose(channel(iowa, "PCT PLANTED, PREVIOUS YEAR")[1], [NAN, NAN, 30])
    condition = list(E.nass_weekly_items(frame, "CONDITION"))
    assert [it["id"].split(" @ ")[1] for it in condition] == ["IA", "LA"]
    assert condition[1]["channels"][0][0] == "PCT VERY POOR, PREVIOUS YEAR" and condition[1]["channels"][0][3] == "known"


def test_prices_received_by_month_and_by_year():
    frame = nass_frame([
        nass_row("PRICE RECEIVED", "$ / BU", "3.52", rate="MONTHLY", year="2018", begin="03"),
        nass_row("PRICE RECEIVED", "$ / BU", "1,003.60", rate="MONTHLY", year="2018", begin="05"),
        nass_row("PRICE RECEIVED", "$ / BU", "(D)", rate="MONTHLY", year="2018", begin="06"),
        nass_row("PRICE RECEIVED", "$ / BU", "3.40", rate="ANNUAL", year="2017", period="MARKETING YEAR"),
        nass_row("PRICE RECEIVED", "$ / BU", "3.61", rate="ANNUAL", year="2019", period="MARKETING YEAR"),
        nass_row("PRICE RECEIVED", "$ / BU", "3.55", rate="ANNUAL", year="2019", period="YEAR"),
        nass_row("PRICE RECEIVED", "$ / BBL", "61.0", rate="MONTHLY", year="2018", begin="03", commodity="OIL",
                 short="OIL, CRUDE, WTI - PRICE RECEIVED, MEASURED IN $ / BBL"),
        nass_row("PRICE RECEIVED, PARITY", "$ / BU", "9.99", rate="MONTHLY", year="2018", begin="03"),
    ])
    (month,) = E.nass_price_items(frame, "MONTHLY")                                        # neither the parity price nor WTI
    assert month["id"] == "CORN, GRAIN - PRICE RECEIVED, MEASURED IN $ / BU @ IA" and month["start"] == CC.seconds("2018-03-01")
    np.testing.assert_allclose(month["channels"][0][1], [3.52, NAN, 1003.6, NAN], rtol=1e-6)
    assert month["channels"][0][0] == "price_received" and month["channels"][0][2:] == ("$ / BU", "")
    years = list(E.nass_price_items(frame, "ANNUAL"))
    assert [it["id"].split(", ")[-1] for it in years] == ["MARKETING YEAR @ IA", "YEAR @ IA"]
    assert years[0]["start"] == CC.seconds("2017-01-01") and np.isnan(years[0]["channels"][0][1][1])
    # A file without a price, or without a weekly report, gives no item and no error.
    weekly_only = nass_frame([nass_row("PROGRESS", "PCT PLANTED", "12", "2018-04-22")])
    assert list(E.nass_price_items(weekly_only, "MONTHLY")) == [] and list(E.nass_weekly_items(frame, "PROGRESS")) == []


# ---------------------------------------------------------------- FAOSTAT
FAO_HEADER = "Area Code,Area Code (M49),Area,Item Code,Item Code (CPC),Item,Element Code,Element,Year Code,Year,Months Code,Months,Unit,Value,Flag"
FAO_REAL = '"2","\'004","Afghanistan","221","\'01371","Almonds, in shell","5530","Producer Price (LCU/tonne)","1993","1993","7021","Annual value","LCU","46000.000000","A"'


def fao_frame(rows, header=FAO_HEADER):
    text = "\n".join([header] + [",".join(f'"{cell}"' for cell in row) for row in rows]) + "\n"
    return pd.read_csv(io.StringIO(text), dtype={c: "category" for c in ("Area", "Item Code", "Item", "Element", "Unit", "Flag")})


def test_the_emission_inventories_are_refused():
    names = ["Emissions_Totals_E_All_Data_(Normalized).zip", "Emissions_crops_E_All_Data_(Normalized).zip",
             "Emissions_Land_Use_Forests_E_All_Data_(Normalized).zip", "Environment_Emissions_intensities_E_All_Data_(Normalized).zip",
             "Climate_change_Emissions_indicators_E_All_Data_(Normalized).zip"]
    assert not any(E.fao_allowed(n) for n in names)
    assert all(E.fao_allowed(domain) for _, domain in E.FAO_DOMAINS) and E.fao_allowed("Prices_E_All_Data_(Normalized).zip")


def test_faostat_rows_become_items_of_a_country_and_a_product():
    price = lambda area, name, element, year, value, month="7021", flag="A", item="221", unit="LCU": (
        area, "'004", name, item, "'01371", "Almonds, in shell", "5530", element, year, year, month, "x", unit, value, flag)
    assert pd.read_csv(io.StringIO(FAO_HEADER + "\n" + FAO_REAL + "\n"))["Value"][0] == 46000.0
    rows = [price("2", "Afghanistan", "Producer Price (LCU/tonne)", y, v) for y, v in (("1993", "46000.0"), ("1995", "62000.0"))]
    rows += [price("2", "Afghanistan", "Producer Price (USD/tonne)", "1994", "930.5", unit="USD")]
    rows += [price("2", "Afghanistan", "Producer Price (LCU/tonne)", "1994", "50000.0", flag="I")]              # imputed
    rows += [price("5000", "World", "Producer Price (LCU/tonne)", "1993", "1.0"), price("351", "China", "Producer Price (LCU/tonne)", "1993", "2.0")]
    rows += [price("2", "Afghanistan", "Producer Price (LCU/tonne)", "2010", v, month=m) for m, v in (("7001", "10.0"), ("7003", "12.0"))]
    rows += [price("2", "Afghanistan", "Producer Price (LCU/tonne)", "2026", "99000.0")]                          # the running year
    frame = fao_frame(rows)
    (item,) = E.fao_items(frame)
    assert item["id"] == "Afghanistan | Almonds, in shell" and item["start"] == CC.seconds("1993-01-01")
    assert [(c[0], c[2], c[3]) for c in item["channels"]] == [("Producer Price (LCU/tonne)", "LCU", ""), ("Producer Price (USD/tonne)", "USD", "")]
    np.testing.assert_allclose(item["channels"][0][1], [46000, NAN, 62000])
    np.testing.assert_allclose(item["channels"][1][1], [NAN, 930.5, NAN])
    (monthly,) = E.fao_items(frame, monthly=True)
    assert monthly["start"] == CC.seconds("2010-01-01") and monthly["channels"][0][1].tolist()[::2] == [10.0, 12.0]
    # A domain without months is yearly only.
    plain = fao_frame([r[:10] + r[12:] for r in rows[:2]], FAO_HEADER.replace("Months Code,Months,", ""))
    assert len(list(E.fao_items(plain))) == 1 and list(E.fao_items(plain, monthly=True)) == []


def test_affine_copies_are_kept_once():
    rng = np.random.default_rng(0)
    x, y = rng.gamma(2.0, size=30).astype(np.float32), rng.gamma(2.0, size=30).astype(np.float32)
    late = np.concatenate([np.full(5, np.nan, dtype=np.float32), x])
    items = [{"id": "a", "start": 0, "channels": [("price", x, "LCU", ""), ("index", x / x[10] * 100, "", ""), ("usd", y, "USD", "")]},
             {"id": "b", "start": 0, "channels": [("price", 1000 * x + 3, "SLC", "")]},                # all of it a copy
             {"id": "c", "start": 0, "channels": [("price", late, "LCU", ""), ("flat", np.ones(30), "", ""), ("other", y[::-1], "USD", "")]}]
    kept = E.without_copies(iter(items))
    assert [(it["id"], [c[0] for c in it["channels"]]) for it in kept] == [("a", ["price", "usd"]), ("c", ["other"])]
    assert kept[0]["channels"][1][1] is y


# ---------------------------------------------------------------- WFP food prices
WFP_HEADER = "countryiso3,date,admin1,admin2,market,market_id,latitude,longitude,category,commodity,commodity_id,unit,priceflag,pricetype,currency,price,usdprice"
WFP_ROWS = """AFG,2002-01-15,Badakhshan,Faiz Abad,Fayzabad,266,37.12,70.58,"meat, fish and eggs","Livestock (sheep, one-year-old alive female)",275,Unit,actual,Retail,AFN,1500000,31578.95
AFG,2002-01-15,Badakhshan,Faiz Abad,Fayzabad,266,37.12,70.58,non-food,Fuel (diesel),284,L,actual,Retail,AFN,31500,663.16
AFG,2002-03-15,Badakhshan,Faiz Abad,Fayzabad,266,37.12,70.58,non-food,Fuel (diesel),284,L,actual,Retail,AFN,22105,465.37
AFG,2002-02-15,Badakhshan,Faiz Abad,Fayzabad,266,37.12,70.58,non-food,Fuel (diesel),284,L,aggregate,Retail,AFN,28684,603.87
AFG,2002-02-15,Badakhshan,Faiz Abad,Fayzabad,266,37.12,70.58,non-food,Crude oil (Brent),999,BBL,actual,Wholesale,USD,20.5,20.5
AFG,2002-02-15,Badakhshan,Faiz Abad,Fayzabad,266,37.12,70.58,non-food,Oil (WTI),998,BBL,actual,Wholesale,USD,21.5,21.5
MLI,2002-02-15,Bamako,Bamako,Bamako,1010,12.65,-8.0,cereals and tubers,Millet,65,KG,actual,Wholesale,XOF,95,0.14
"""


def test_market_prices_become_one_item_per_market_without_oil_benchmarks():
    package = {"result": {"resources": [
        {"url": "https://data.humdata.org/dataset/3157/resource/5624/download/wfp_food_prices_global_2002.csv"},
        {"url": "https://data.humdata.org/dataset/3157/resource/dbd0/download/wfp_food_prices_global_1990.csv"},
        {"url": "https://data.humdata.org/dataset/3157/resource/5021/download/wfp_food_prices_global_2026.csv"},     # still growing
        {"url": "https://data.humdata.org/dataset/3157/resource/32d1/download/wfp_markets_global.csv"}]}}
    assert [year for year, _ in E.wfp_files(package)] == [1990, 2002]
    frame = pd.read_csv(io.StringIO(WFP_HEADER + "\n" + WFP_ROWS))
    items = list(E.wfp_items(frame))
    assert [it["id"] for it in items] == ["AFG_Fayzabad_266", "MLI_Bamako_1010"]
    kabul = items[0]
    assert kabul["start"] == CC.seconds("2002-01-01") and [c[0] for c in kabul["channels"]] == [
        "Fuel (diesel) [L, Retail]", "Livestock (sheep, one-year-old alive female) [Unit, Retail]"]     # no Brent, no WTI
    np.testing.assert_allclose(kabul["channels"][0][1], [31500, NAN, 22105])                           # the aggregate is no observation
    assert kabul["channels"][0][2:] == ("AFN", "") and items[1]["start"] == CC.seconds("2002-02-01")
    assert not E.FORBIDDEN_PRICE.search("Fuel (petrol-gasoline)") and E.FORBIDDEN_PRICE.search("West Texas Intermediate")


# ---------------------------------------------------------------- NOAA GML
GML_HOURLY = """# header_lines : 6
#
# dataset_provider_license : These data were produced by NOAA and are not subject to copyright protection in the United States. NOAA waives any potential copyright and related rights in these data worldwide through the Creative Commons Zero 1.0 Universal Public Domain Dedication (CC0-1.0).
# value:_FillValue : -999.999
#
site_code year month day hour minute second datetime time_decimal midpoint_time value value_std_dev value_unc nvalue latitude longitude altitude elevation intake_height instrument qcflag
SMO 2025 3 25 0 0 0 2025-03-25T00:00:00Z 2025.227397260274 1742862600 -999.99 nan nan 0 -14.247 -170.564 42.0 42.0 0.0 PIC-051 *..
SMO 2025 4 1 19 0 0 2025-04-01T19:00:00Z 2025.2487442922375 1743535800 1885.46 0.36 0.81 3 -14.247 -170.564 42.0 42.0 0.0 PIC-051 ...
SMO 2025 4 1 20 0 0 2025-04-01T20:00:00Z 2025.2488584474886 1743539400 1885.11 0.39 0.81 10 -14.247 -170.564 42.0 42.0 0.0 PIC-051 ...
SMO 2025 4 1 22 0 0 2025-04-01T22:00:00Z 2025.2490867579908 1743546600 1990.00 0.39 0.81 10 -14.247 -170.564 42.0 42.0 0.0 PIC-051 I..
"""
GML_MONTHLY = """# number_of_header_lines: 3
# data_fields: site year month value
ALT 1985  6   350.04
ALT 1985  7   344.00
ALT 1985  9   339.15
ALT 2026  1   431.20
"""


def test_gml_files_become_observatory_and_flask_items():
    listing = ('<a href="co2_brw_surface-insitu_1_ccgg_HourlyData.txt">x</a><a href="co2_brw_surface-insitu_1_ccgg_DailyData.txt">x</a>'
               '<a href="co2_mlo_surface-insitu_1_ccgg_HourlyData.txt">x</a><a href="co2_alt_surface-flask_1_ccgg_month.txt">x</a>'
               '<a href="co2_alt_surface-flask_1_ccgg_event.txt">x</a>')
    assert E.gml_names(listing, "co2", "insitu_1_ccgg_HourlyData") == {"brw": "co2_brw_surface-insitu_1_ccgg_HourlyData.txt",
                                                                       "mlo": "co2_mlo_surface-insitu_1_ccgg_HourlyData.txt"}
    assert E.gml_names(listing, "co2", "flask_1_ccgg_month") == {"alt": "co2_alt_surface-flask_1_ccgg_month.txt"}
    when, value = E.gml_hourly(io.StringIO(GML_HOURLY))
    assert when.tolist() == [CC.seconds("2025-04-01 19:00"), CC.seconds("2025-04-01 20:00")]      # the fill and the rejected hour are out
    np.testing.assert_allclose(value, [1885.46, 1885.11], rtol=1e-6)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))
    site = E.station_item("gml_smo", [empty, (when, value)], E.GML_INSITU, 3600)
    assert [(c[0], c[2], c[3]) for c in site["channels"]] == [("co2", "umol/mol", ""), ("ch4", "nmol/mol", "")]
    assert np.isnan(site["channels"][0][1]).all() and site["channels"][1][1].tolist() == pytest.approx([1885.46, 1885.11])
    months, means = E.gml_monthly(GML_MONTHLY)
    assert months.tolist() == [1985 * 12 + 5, 1985 * 12 + 6, 1985 * 12 + 8]
    flask = E.gml_flask_item("alt", [(months, means), None, (months[:1] + 6, means[:1]), None, None, None])
    assert flask["id"] == "gml_flask_alt" and flask["start"] == CC.seconds("1985-06-01") and len(flask["channels"]) == 6
    np.testing.assert_allclose(channel(flask, "co2")[1], [350.04, 344.0, NAN, 339.15, NAN, NAN, NAN], rtol=1e-6)
    np.testing.assert_allclose(channel(flask, "co")[1][-1], 350.04, rtol=1e-6)
    assert np.isnan(channel(flask, "ch4")[1]).all() and E.gml_flask_item("zzz", [None] * 6) is None


# ---------------------------------------------------------------- the whole
def test_the_runner_finds_the_collectors_and_items_are_written_with_their_roles(tmp_path):
    names = {"dwd_10min", "meteofrance", "meteoswiss", "geosphere", "ghcn_hourly", "ghcn_daily", "omni", "eea_air", "nass",
             "faostat", "wfp_prices", "gml_gases"}
    assert names == set(E.FETCHERS) and names <= set(RUN.FETCHERS)
    assert all((f.__doc__ or "").strip().splitlines()[0].endswith(".") for f in E.FETCHERS.values())      # one whole line each
    rng = np.random.default_rng(0)
    when = CC.seconds("2015-01-01") + 60 * np.arange(120)
    wind = rng.gamma(2.0, size=(120, len(E.OMNI_MINUTE))).astype(np.float32)
    half = (CC.seconds("2015-01-01") + 1800 * np.arange(4), rng.gamma(2.0, size=4).astype(np.float32))
    item = E.omni_item("omni_2015", when, wind, E.OMNI_MINUTE, [("hp30", half[0], half[1], 1800)], 60)
    entry = CC.emit_items(tmp_path, "omni_T", [item], "T", "space weather", "CC0-1.0", "https://example.org")
    assert entry["n_series"] == len(E.OMNI_MINUTE) + 1 and entry["channels"]["hp30"] == "target"
    assert entry["channels"]["bz_gsm"] == "past" and not set(entry["channels"]) & set(NOT_OURS)
