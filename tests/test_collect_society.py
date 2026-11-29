"""
scripts/collect_society.py: the parsing functions of the society family on tiny inputs that
carry the real header lines of each source (copied from the files of 2026-11-29), and the
exclusions that keep the test benchmarks out. No network.
"""

import io
import sys
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_society as CS  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

DAY = 86400


def table(text: str, sep: str = ",", **kw) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text.strip() + "\n"), sep=sep, **kw)


def named(item):
    return {c[0]: c for c in item["channels"]}


# ---------------------------------------------------------------- shared
def test_long_rows_become_items_with_holes_and_the_last_of_two_rows():
    frame = pd.DataFrame({"site": ["b", "a", "a", "a", "b"], "step": [10, 5, 7, 7, 11],
                          "flow": [1.0, 2.0, 3.0, 4.0, 5.0], "rain": [0.0, 1.0, 1.0, 2.0, np.nan]})
    items = list(CS.panel_items(frame, "site", [("flow", "flow", "m3/s", "target"), ("rain", "rain", "mm", "known")],
                                lambda step: step * DAY))
    assert [it["id"] for it in items] == ["a", "b"] and items[0]["start"] == 5 * DAY
    flow = named(items[0])["flow"]
    np.testing.assert_allclose(flow[1], [2.0, np.nan, 4.0])           # step 6 is a hole, step 7 keeps its last row
    assert flow[2:] == ("m3/s", "target") and named(items[0])["rain"][3] == "known"
    with pytest.raises(KeyError):                                      # a missing column is an error, not an empty channel
        list(CS.panel_items(frame, "site", [("level", "level", "m", "target")], lambda step: step))


def test_weeks_months_and_quarters_start_where_the_source_dates_them():
    assert CS.day_numbers(["1970-01-05"])[0] == CS.MONDAY and CS.day_numbers(["1970-01-03"])[0] == CS.SATURDAY
    monday = CS.day_numbers(["2026-11-16"])[0]
    assert (monday - CS.MONDAY) % 7 == 0
    assert CS.week_start(CS.MONDAY)((monday - CS.MONDAY) // 7) == CC.seconds("2026-11-16")
    assert CS.month_start(2026 * 12 + 10) == CC.seconds("2026-11-01")
    assert CS.quarter_start(1961 * 4 + 1) == CC.seconds("1961-04-01")


def test_a_refusal_stops_the_collector_and_missing_files_are_counted(tmp_path, monkeypatch):
    def serve(url, path, **kw):
        if "refused" in url:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        if "absent" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        return path
    monkeypatch.setattr(CS, "fetch", serve)
    jobs = [(f"https://example.org/{k}", tmp_path / f"{k}.csv") for k in ("a", "b", "c", "d", "absent")]
    assert [p.name for p in CS.gather("toy", jobs, pause=0)] == ["a.csv", "b.csv", "c.csv", "d.csv"]   # one of five missing
    with pytest.raises(IOError, match="only 2 of the 4"):
        CS.gather("toy", jobs[2:] + [("https://example.org/absent2", tmp_path / "e.csv")], pause=0)
    with pytest.raises(IOError, match="HTTP 429"):
        CS.gather("toy", [("https://example.org/refused", tmp_path / "r.csv")] + jobs, pause=0)
    assert CS.sample_sorted(["c", "a", "b"], 5, np.random.default_rng(0)) == ["a", "b", "c"]
    names = [f"v{i}" for i in range(100)]
    drawn = CS.sample_sorted(names[::-1], 10, np.random.default_rng(7))
    assert drawn == CS.sample_sorted(names, 10, np.random.default_rng(7)) and len(set(drawn)) == 10   # not the listing order


# ---------------------------------------------------------------- Robert Koch-Institut
def test_rki_never_takes_the_ari_consultation_rate_nor_the_covid_deaths():
    assert all(CS.rki_allowed(path) for path in CS.RKI_FILES.values())
    assert not CS.rki_allowed("ARE-Konsultationsinzidenz/main/ARE-Konsultationsinzidenz.tsv")
    assert not CS.rki_allowed("COVID-19-Todesfaelle_in_Deutschland/main/COVID-19-Todesfaelle_Deutschland.csv")


def test_intensive_care_rows_become_one_item_per_district():
    frame = table("""
datum,bundesland_id,bundesland_name,landkreis_id,landkreis_name,anzahl_standorte,anzahl_meldebereiche,faelle_covid_aktuell,faelle_covid_aktuell_invasiv_beatmet,intensivbetten_frei,intensivbetten_belegt,intensivbetten_belegt_erwachsen,intensivbetten_frei_erwachsen
2020-04-24,01,Schleswig-Holstein,01001,SK Flensburg,2,2,1,1,40,38,38,40
2020-04-24,01,Schleswig-Holstein,01002,SK Kiel,3,4,4,3,93,108,108,93
2020-04-26,01,Schleswig-Holstein,01001,SK Flensburg,2,2,0,NA,41,37,37,41
""", dtype={"landkreis_id": str})
    items = list(CS.icu_items(frame, "landkreis_id", CS.ICU_DISTRICT))
    assert [it["id"] for it in items] == ["landkreis_01001", "landkreis_01002"]
    first = named(items[0])
    assert items[0]["start"] == CC.seconds("2020-04-24") and first["icu_beds_occupied"][3] == "target"
    np.testing.assert_allclose(first["icu_beds_occupied"][1], [38, np.nan, 37])        # the 25th is missing
    np.testing.assert_allclose(first["covid_patients_ventilated"][1], [1, np.nan, np.nan])
    assert first["icu_beds_free"][3] == "past"


def test_emergency_visits_have_their_syndromes_as_channels():
    frame = table("""
date	ed_type	age_group	syndrome	relative_cases	relative_cases_7day_ma	expected_value	expected_lowerbound	expected_upperbound	ed_count
2019-01-01	all	0-4	ARI	28.814	NA	24.5801671795803	20.5178221548083	28.8800285244783	8
2019-01-02	all	0-4	ARI	27.273	NA	24.5900692137752	20.5268807458087	28.8907739738326	10
2019-01-01	all	0-4	GI	3.5	NA	NA	NA	NA	7
2019-01-01	central	00+	ARI	5.0	NA	NA	NA	NA	6
""", sep="\t")
    items = list(CS.emergency_items(frame))
    assert [it["id"] for it in items] == ["all_0-4", "central_00+"]
    first = named(items[0])
    np.testing.assert_allclose(first["share_ari"][1], [28.814, 27.273])
    np.testing.assert_allclose(first["share_gi"][1], [3.5, np.nan])
    np.testing.assert_allclose(first["departments_reporting"][1], [8, 10])             # the largest count of the day
    assert first["share_ari"][3] == "target" and first["departments_reporting"][3] == "past"
    assert "relative_cases_7day_ma" not in first and "expected_value" not in first     # smoothed and modelled copies


def test_wastewater_samples_become_weekly_means_without_the_summed_types():
    frame = table("""
standort	bundesland	datum	viruslast	viruslast_normalisiert	vorhersage	obere_schranke	untere_schranke	einwohner	laborwechsel	typ	unter_bg
Aachen	NW	2024-08-05	100	80	249.9	328.6	190.1	206424	nein	Influenza A	ja
Aachen	NW	2024-08-07	300	120	249.9	328.6	190.1	206424	nein	Influenza A	ja
Aachen	NW	2024-08-08	NA	NA	250.1	314.4	198.9	206424	nein	Influenza A	NA
Aachen	NW	2024-08-19	500	400	250.3	307.0	204.1	206424	nein	Influenza A	nein
Aachen	NW	2024-08-07	600	NA	1	1	1	206424	nein	Influenza A+B	ja
Aachen	NW	2024-08-07	50	NA	1	1	1	206424	nein	RSV A/B	ja
""", sep="\t")
    items = list(CS.amelag_items(frame))
    assert [it["id"] for it in items] == ["aachen"] and items[0]["start"] == CC.seconds("2024-08-05")   # a Monday
    channels = named(items[0])
    np.testing.assert_allclose(channels["influenza_a"][1], [200, np.nan, 500])          # two samples, no sample, one
    np.testing.assert_allclose(channels["influenza_a_flow_normalised"][1], [100, np.nan, 400])
    assert set(channels) == {"influenza_a", "influenza_a_flow_normalised", "rsv_a_b"}   # A+B is the sum of A and B
    assert channels["influenza_a"][3] == "target" and channels["influenza_a_flow_normalised"][3] == "past"


def test_sari_incidence_by_age_group_on_iso_weeks():
    frame = table("""
Saison	Kalenderwoche	Altersgruppe	SARI	Hospitalisierungsinzidenz
2026/27	2026-W47	0-4	Gesamt	17.4
2026/27	2026-W45	0-4	Gesamt	15.0
2026/27	2026-W47	0-4	COVID-19	1.5
2026/27	2026-W47	80+	Gesamt	40.2
""", sep="\t")
    items = list(CS.sari_items(frame))
    assert [it["id"] for it in items] == ["age_0-4", "age_80+"]
    assert items[0]["start"] == CC.seconds("2026-11-02")                                # Monday of ISO week 45
    np.testing.assert_allclose(named(items[0])["sari_all"][1], [15.0, np.nan, 17.4])
    np.testing.assert_allclose(named(items[0])["sari_covid_19"][1], [np.nan, np.nan, 1.5])


# ---------------------------------------------------------------- Santé publique France
def test_odisse_takes_the_emergency_tables_and_refuses_the_sentinel_ones():
    assert all(CS.odisse_allowed(dataset) for dataset, _, _ in CS.ODISSE_TABLES)
    for dataset in ("ira-ville-rusmg", "ira-virologie-rusmg", "ira-sumeau",
                    "grippe-passages-aux-urgences-et-actes-sos-medecins-france",
                    "grippe-passages-urgences-et-actes-sos-medecin_reg"):
        assert not CS.odisse_allowed(dataset)


def test_odisse_pathologies_share_the_item_of_a_departement_and_age_class():
    flu = table("""
date_complet;semaine;libgeo;sursaud_cl_age_gene;taux_passages_grippe_sau;taux_hospit_grippe_sau;taux_actes_grippe_sos;reglib;dep;reg
2026-11-16;2026-S47;Ardennes;00-14 ans;251.25628141;3030.3030303;;Grand Est;08;44
2026-11-02;2026-S45;Ardennes;00-14 ans;100.5;0.0;12.0;Grand Est;08;44
2026-11-16;2026-S47;Ardennes;Tous âges;213.56113187;568.18181818;;Grand Est;08;44
""", sep=";", dtype={"dep": str})
    trauma = table("""
date_complet;semaine;dep;libgeo;sursaud_cl_age_gene;taux_passages_trauma_sau;taux_hospit_trauma_sau;taux_actes_trauma_sos;reg;reglib
2026-11-09;2026-S46;08;Ardennes;00-14 ans;30000.0;9000.0;500.0;44;Grand Est
""", sep=";", dtype={"dep": str})
    items = list(CS.odisse_items({"influenza": ("grippe", flu), "trauma": ("trauma", trauma)}))
    assert [it["id"] for it in items] == ["dep08_00-14", "dep08_all"]
    child = named(items[0])
    assert items[0]["start"] == CC.seconds("2026-11-02") and len(child) == 6
    np.testing.assert_allclose(child["influenza_emergency_visits"][1], [100.5, np.nan, 251.25628141])
    np.testing.assert_allclose(child["influenza_sos_acts"][1], [12.0, np.nan, np.nan])
    np.testing.assert_allclose(child["trauma_emergency_admissions"][1], [np.nan, 9000.0, np.nan])
    assert child["trauma_sos_acts"][2:] == ("per 100,000 acts", "target")


# ---------------------------------------------------------------- CDC
def test_hospital_admissions_are_targets_and_beds_are_measured_alongside():
    columns = ["weekendingdate", "jurisdiction"] + [c for c, *_ in CS.nhsn_channels()] + ["pctinptbedsocc", "respseason"]
    rows = [["2020-08-15T00:00:00.000", "AK"] + [float(k) for k in range(len(columns) - 4)] + [67.68, "2019-20"],
            ["2020-08-08T00:00:00.000", "AK"] + [2.0 * k for k in range(len(columns) - 4)] + [70.1, "2019-20"],
            ["2020-08-08T00:00:00.000", "Region 1"] + [1.0] * (len(columns) - 4) + [50.0, "2019-20"]]
    items = list(CS.nhsn_items(pd.DataFrame(rows, columns=columns).astype(str)))       # as read from a CSV of quoted cells
    assert [it["id"] for it in items] == ["AK", "Region_1"] and items[0]["start"] == CC.seconds("2020-08-08")   # a Saturday
    alaska = named(items[0])
    roles = {name: c[3] for name, c in alaska.items()}
    assert roles["covid_admissions"] == roles["rsv_admissions_0_4"] == roles["influenza_admissions_75_plus"] == "target"
    assert roles["inpatient_beds"] == roles["icu_beds_occupied"] == roles["covid_inpatients"] == "past"
    assert roles["hospitals_reporting"] == "past" and set(roles.values()) == {"target", "past"}
    np.testing.assert_allclose(alaska["covid_admissions"][1], [0.0, 0.0])
    np.testing.assert_allclose(alaska["covid_admissions_0_4"][1], [2.0, 1.0])           # sorted in time
    assert not any("pct" in name for name in alaska)                                    # ratios of kept columns


def test_wastewater_sites_are_weekly_and_split_at_a_change_of_method():
    frame = table("""
"site","state_territory","source","major_lab_method","sample_collect_date","pcr_target_units","pcr_target_avg_conc_lin","pcr_target_flowpop_lin","flow_rate"
"10","al","CDC_Biobot","4","2022-12-13","copies/l wastewater","522944.27539","910594499.62113","4.14"
"10","al","CDC_Biobot","4","2022-12-15","copies/l wastewater","123424.0589","478630107.56639","9.22"
"10","al","CDC_Biobot","4","2022-12-27","copies/l wastewater","304154.9726","415764639.79093","3.25"
"10","al","State_Territory","1","2022-12-13","log10 copies/l wastewater","100.0","","2.0"
""", dtype={"site": str, "major_lab_method": str})
    items = list(CS.wastewater_items(frame))
    assert [it["id"] for it in items] == ["al_10_cdc_biobot_m4", "al_10_state_territory_m1"]
    biobot = named(items[0])
    assert items[0]["start"] == CC.seconds("2022-12-12")                                # the Monday of the first week
    np.testing.assert_allclose(biobot["concentration"][1], [(522944.27539 + 123424.0589) / 2, np.nan, 304154.9726], rtol=1e-6)
    np.testing.assert_allclose(biobot["flow_rate"][1], [6.68, np.nan, 3.25], rtol=1e-6)
    assert biobot["concentration"][2:] == ("copies/l wastewater", "target") and biobot["flow_rate"][3] == "past"
    assert named(items[1])["concentration"][2] == "copies/l wastewater"                 # the linear column of a log10 unit


# ---------------------------------------------------------------- Delphi
def test_delphi_only_asks_for_its_own_cc_by_signals():
    assert CS.DELPHI_API.endswith("/epidata/covidcast/") and "ecdc" not in CS.DELPHI_API
    assert all(CS.delphi_allowed(source, signal) for source, signal in CS.DELPHI_SIGNALS)
    for source in ("jhu-csse", "usa-facts", "chng", "youtube-survey", "indicator-combination", "safegraph",
                   "google-symptoms", "hhs", "nchs-mortality"):
        assert not CS.delphi_allowed(source, "deaths_incidence_num")
        with pytest.raises(ValueError, match="not a CC BY signal"):
            CS.delphi_url(source, "deaths_incidence_num", "state", "*")
    url = CS.delphi_url("doctor-visits", "smoothed_adj_cli", "county", "01001,01003")
    assert "data_source=doctor-visits" in url and "geo_value=01001,01003" in url and "format=csv" in url
    assert CS.DELPHI_COUNTIES * 2600 < CS.DELPHI_ROW_LIMIT                              # one county answer fits the limit


def test_covidcast_signals_of_a_location_share_a_daily_axis():
    visits = table("""
geo_value,time_value,value
ak,20200201,0.13399
al,20200201,0.048417
ak,20200203,0.2
""")
    survey = table("""
geo_value,time_value,value
ak,20200202,1.5
""")
    items = list(CS.covidcast_items({"doctor_visits_adj_cli": visits, "fb_survey_cli": survey}))
    assert [it["id"] for it in items] == ["ak", "al"] and items[0]["start"] == CC.seconds("2020-02-01")
    alaska = named(items[0])
    np.testing.assert_allclose(alaska["doctor_visits_adj_cli"][1], [0.13399, np.nan, 0.2])
    np.testing.assert_allclose(alaska["fb_survey_cli"][1], [np.nan, 1.5, np.nan])
    assert alaska["fb_survey_cli"][3] == ""


# ---------------------------------------------------------------- Statistics Canada
def test_statcan_tables_leave_out_the_held_ones_and_the_benchmark_measurements():
    cube = lambda product, title, code: {"productId": product, "cubeTitleEn": title, "frequencyCode": code}
    cubes = [cube(16100047, "Manufacturers' sales, inventories, orders and inventory to sales ratios, by industry", 6),
             cube(20100008, "Retail trade sales by province and territory, inactive", 6),
             cube(25100015, "Electric power generation, monthly generation by type of electricity", 6),
             cube(33100163, "Monthly average foreign exchange rates in Canadian dollars, Bank of Canada", 6),
             cube(10100139, "Bank of Canada, money market and other interest rates", 1),
             cube(10100125, "Toronto Stock Exchange statistics", 6),
             cube(24100056, "Leading indicator, International visitors entering or returning to Canada by air", 2),
             cube(24100050, "Non-resident visitors entering Canada, by country of residence", 6),
             cube(36100230, "Tourism demand in Canada, constant prices", 9),
             cube(13100810, "Provisional weekly death counts, by selected grouped causes of death", 2),
             cube(34100011, "Investment in non-residential building construction, by type of building", 6),
             cube(18100004, "Consumer Price Index, monthly, not seasonally adjusted", 6),
             cube(36100104, "Gross domestic product, expenditure-based, Canada, quarterly", 9),
             cube(23100287, "Domestic and international Itinerant aircraft movements", 2),
             cube(10100001, "Federal public sector employment", 12)]                    # yearly
    tables = CS.statcan_tables(cubes)
    assert [p for p, _ in tables["M"]] == [18100004, 34100011] and [p for p, _ in tables["Q"]] == [36100104]
    assert [p for p, _ in tables["W"]] == [23100287] and tables["D"] == []


def test_statcan_vectors_on_the_axis_of_their_table():
    monthly = table("""
"REF_DATE","GEO","DGUID","Products and product groups","UOM","UOM_ID","SCALAR_FACTOR","SCALAR_ID","VECTOR","COORDINATE","VALUE","STATUS","SYMBOL","TERMINATED","DECIMALS"
"1914-01","Canada","2016A000011124","All-items","2002=100","17","units","0","v41690973","2.2","6.0","","","","1"
"1914-03","Canada","2016A000011124","All-items","2002=100","17","units","0","v41690973","2.2","6.2","","","","1"
"2026-10","Iqaluit, Nunavut","2011A00056204003","All-items","2002=100","17","units","0","v41713432","31.2","149.7","","","","1"
"2026-09","Iqaluit, Nunavut","2011A00056204003","All-items","2002=100","17","units","0","v41713432","31.2","149.1","","","","1"
"2026-08","Iqaluit, Nunavut","2011A00056204003","All-items","2002=100","17","units","0","v41713432","31.2","","..","","","1"
""", dtype={"REF_DATE": str})
    series = list(CS.statcan_series(monthly, "M"))
    assert [v for v, _, _ in series] == ["v41690973", "v41713432"]
    assert series[0][1] == CC.seconds("1914-01-01") and series[1][1] == CC.seconds("2026-09-01")
    np.testing.assert_allclose(series[0][2], [6.0, np.nan, 6.2])
    np.testing.assert_allclose(series[1][2], [149.1, 149.7])
    # Consumer prices and domestic product of Canada as a whole are left out, the cities are not.
    assert [v for v, _, _ in CS.statcan_series(monthly, "M", national_out=True)] == ["v41713432"]
    quarterly = monthly.assign(REF_DATE=["1961-01", "1961-07", "2026-04", "2026-01", "2025-10"])
    np.testing.assert_allclose(next(CS.statcan_series(quarterly, "Q"))[2], [6.0, np.nan, 6.2])
    weekly = table("""
"REF_DATE","GEO","DGUID","Domestic and international itinerant aircraft movements","UOM","UOM_ID","SCALAR_FACTOR","SCALAR_ID","VECTOR","COORDINATE","VALUE","STATUS","SYMBOL","TERMINATED","DECIMALS"
"2019-12-28","Canada","2016A000011124","Domestic movements","Number","223","units","0","v1150495736","1.1","32477","","","","0"
"2020-01-11","Canada","2016A000011124","Domestic movements","Number","223","units","0","v1150495736","1.1","30000","","","","0"
"2019-12-28","Canada","2016A000011124","Transborder movements","Number","223","units","0","v1150495737","1.2","7826","","","","0"
"2019-12-30","Canada","2016A000011124","Transborder movements","Number","223","units","0","v1150495737","1.2","7000","","","","0"
""", dtype={"REF_DATE": str})
    series = list(CS.statcan_series(weekly, "W"))
    assert [v for v, _, _ in series] == ["v1150495736"]                                 # the other is not seven days apart
    assert series[0][1] == CC.seconds("2019-12-28")
    np.testing.assert_allclose(series[0][2], [32477, np.nan, 30000])
    assert list(CS.statcan_series(weekly, "M")) == []                                   # a monthly table dated by the day
    assert [len(x) for _, _, x in CS.statcan_series(weekly, "D")] == [15, 3]


def test_affine_copies_are_kept_once_and_keep_their_names():
    rng = np.random.default_rng(0)
    index, other = rng.normal(size=40).cumsum() + 100, rng.normal(size=40)
    rows = [("v1", 10, index), ("v2", 20, index * 2.5 - 7), ("flat", 30, np.full(40, 3.0)), ("v3", 40, other),
            ("short", 50, index[:8]), ("v4", 60, other[::-1].copy())]
    kept = CS.distinct_named(iter(rows))
    assert [(name, start) for name, start, _ in kept] == [("v1", 10), ("v3", 40), ("v4", 60)]
    np.testing.assert_allclose(kept[1][2], other.astype(np.float32))
    assert CS.distinct_named([]) == []


# ---------------------------------------------------------------- US Census Bureau
EITS = """CATEGORIES
cat_idx,cat_code,cat_desc,cat_indent
1,44X72,"44X72: Retail Trade and Food Services",0
2,441,"441: Motor Vehicle and Parts Dealers",0

DATA TYPES
dt_idx,dt_code,dt_desc,dt_unit
1,SM,"Sales - Monthly",MLN$
2,IM,"Inventories - Monthly",MLN$
3,MPCSM,"Sales - Monthly Percent Change",PCT

ERROR TYPES
et_idx,err_code,err_desc,err_unit
1,E_SM,"CV of Sales - Monthly",PCT

GEO LEVELS
geo_idx,geo_code,geo_desc
1,US,"U.S. Total"

TIME PERIODS
per_idx,per_name
1,Jan-1992
2,Feb-1992
3,Mar-1992

NOTES
"NA = Not available."

DATA UPDATED ON
Tuesday, 17-Nov-26 09:01:25 EST

DATA
per_idx,cat_idx,dt_idx,et_idx,geo_idx,is_adj,val
1,1,1,0,1,0,142051
2,1,1,0,1,0,142498
1,2,1,0,1,0,100
3,2,1,0,1,0,300
1,2,1,0,1,1,111
1,2,2,0,1,1,50
2,2,2,0,1,1,(S)
3,2,2,0,1,1,52
1,2,3,0,1,0,0.4
1,2,0,1,1,0,0.9
"""


def test_census_indicators_without_the_headline_series():
    for program in ("RESCONST", "RESSALES", "MARTS", "MTIS", "HV", "FTD"):               # housing, retail, orders, trade
        assert CS.eits_headline(program, "STARTS", "US") and program not in CS.EITS_PROGRAMS
    assert CS.eits_headline("MRTS", "44X72", "US") and not CS.eits_headline("MRTS", "441", "US")
    assert CS.eits_headline("M3", "MDM", "US") and CS.eits_headline("M3", "NXA", "US") and not CS.eits_headline("M3", "34A", "US")
    assert CS.eits_headline("BFS", "TOTAL", "US") and not CS.eits_headline("BFS", "TOTAL", "AK")
    assert CS.eits_headline("QTAX", "QTAXCAT3", "US") and not CS.eits_headline("QTAX", "QTAXCAT3", "TX")
    rate, items = CS.eits_items("MRTS", EITS.replace("\n", "\r\n"))
    items = list(items)
    assert rate == "M" and [it["id"] for it in items] == ["MRTS_441_US"]                 # the retail total is left out
    dealers = named(items[0])
    assert items[0]["start"] == CC.seconds("1992-01-01") and set(dealers) == {"sales_monthly", "inventories_monthly"}
    np.testing.assert_allclose(dealers["sales_monthly"][1], [100, np.nan, 300])           # the unadjusted version
    np.testing.assert_allclose(dealers["inventories_monthly"][1], [50, np.nan, 52])       # adjusted, the only one; (S) is a hole
    assert dealers["sales_monthly"][2:] == ("MLN$", "")
    quarterly = EITS.replace("Jan-1992", "Q1-2000").replace("Feb-1992", "Q2-2000").replace("Mar-1992", "Q3-2000")
    rate, items = CS.eits_items("MRTS", quarterly)
    assert rate == "Q" and next(iter(items))["start"] == CC.seconds("2000-01-01")


def test_weekly_business_applications_follow_the_calendar_of_the_source():
    frame = table("""
Year,Week,State,BA_NSA,HBA_NSA,WBA_NSA,CBA_NSA,YY_BA_NSA,YY_HBA_NSA,YY_WBA_NSA,YY_CBA_NSA
2006,1,AK,90,60,50,30,,,,
2006,2,AK,90,60,40,30,,,,
2006,53,AK,130,90,70,40,,,,
2007,1,AK,140,90,70,40,35.88,20.59,-42.86,-21.43
""")
    calendar = table("""
Year,Week,Start date,End date
2006,1,1/1/2006,1/7/2006
2006,2,1/8/2006,1/14/2006
2006,53,1/15/2006,1/21/2006
2007,1,1/22/2006,1/28/2006
""")
    items = list(CS.bfs_weekly_items(frame, calendar))
    assert [it["id"] for it in items] == ["AK"] and items[0]["start"] == CC.seconds("2006-01-01")   # a Sunday
    alaska = named(items[0])
    np.testing.assert_allclose(alaska["applications"][1], [90, 90, 130, 140])             # week 53 then week 1: no gap
    assert alaska["applications"][3] == "target" and alaska["applications_corporations"][3] == "past"
    assert len(alaska) == 4                                                               # no year-on-year change
    with pytest.raises(ValueError, match="does not date"):
        list(CS.bfs_weekly_items(frame, calendar.iloc[:2]))


def test_building_permits_by_place_across_the_layouts_of_the_file():
    old = """Survey,State,6-Digit,County,MSA/,PMSA,Region,Division,Source,,Place,,1-unit,,,2-units,,,3-4 units,,,5+ units
Date,Code,ID,Code,CMSA,Code,Code,Code,Code,,Name,Bldgs,Units,Value,Bldgs,Units,Value,Bldgs,Units,Value,Bldgs,Units,Value

9001,09,000500,013,3282,3280,1,1,1,,Andover town,0,0,0,0,0,0,0,0,0,0,0,0
9001,09,001000,009,5602,1160,1,1,5,,Ansonia town,1,1,29994,0,0,0,0,0,0,0,0,0
"""
    new = """Survey,State,6-Digit,County,Census Place,FIPS Place,FIPS MCD,Pop,CSA,CBSA,Footnote,Central,Zip,Region,Division,Source,Place,,1-unit,,,2-units,,,3-4 units,,,5+ units
Date,Code,ID,Code,Code,Code,Code,  ,Code,Code,Code,City,Code,Code,Code,Code,Name,Bldgs,Units,Value,Bldgs,Units,Value,Bldgs,Units,Value,Bldgs,Units,Value

202409,09,001000,110,    ,00000 ,01080 ,3228 ,405,25540, , ,06232      ,1,1,5,Andover town,0,0,0,0,0,0,0,0,0,0,0,0
202409,09,005000,140,0010,01150 ,01220 ,18525 ,405,47930,2, ,064011855  ,1,1,5,Ansonia,1,1,150000,0,0,0,0,0,0,2,24,3000000
202409,25,441000,009,    ,00000 ,46365 ,28352 ,148,14460, , ,01845      ,1,1,3,Andover, North town,4,4,1087500,0,0,0,0,0,0,0,0,0
"""
    first, last = CS.permit_rows(old, "ne9001c.txt"), CS.permit_rows(new, "ne2409c.txt")
    assert first["place"].tolist() == ["09_000500_andover", "09_001000_ansonia"]
    # The survey renumbered its places: id 001000 was Ansonia in 1990 and is Andover in 2024.
    assert last["place"].tolist() == ["09_001000_andover", "09_005000_ansonia", "25_441000_andover_north"]
    assert first["step"].tolist() == [1990 * 12] * 2 and last["step"].tolist() == [2024 * 12 + 8] * 3
    assert last.loc[1, ["units_1", "units_5_plus", "value_1", "value_5_plus"]].tolist() == [1, 24, 150000, 3000000]
    months = [last.assign(step=2024 * 12 + k, units_1=float(k % 3), value_1=1000.0 * (k % 3)) for k in range(30)]
    items = list(CS.permit_items(pd.concat([first] + months, ignore_index=True)))
    by_id = {it["id"]: named(it) for it in items}
    assert set(by_id) == {"09_001000_andover", "09_005000_ansonia", "25_441000_andover_north"}   # 1990 alone: too few months
    assert set(by_id["09_005000_ansonia"]) == {"units_1", "value_1", "units_5_plus", "value_5_plus"}
    assert by_id["09_005000_ansonia"]["units_1"][3] == "target" and by_id["09_005000_ansonia"]["value_1"][3] == "past"
    assert set(by_id["09_001000_andover"]) == {"units_1", "value_1"}                      # never a building of 5 units


# ---------------------------------------------------------------- UK Office for National Statistics
def test_ons_series_at_their_finest_rate_without_the_headline_ones():
    rows = [["Title", "RSI:Value Seasonally Adjusted:All Retailers inc fuel:All Business Index", "CPI INDEX 00: ALL ITEMS 2015=100",
             "RSI:All retail inc fuel:All Business:VOL SA:% change on same month a year ago", "Quarterly only series",
             "Gross Domestic Product: chained volume measures: Seasonally adjusted £m", "Sterling exchange rate index"],
            ["CDID", "J5C4", "D7BT", "J5EB", "QQQQ", "ABMI", "BK67"],
            ["PreUnit", "", "", "", "", "£", ""],
            ["Unit", "Index, base year = 100", "", "%", "", "m", ""],
            ["Release Date", "20-11-2026", "20-11-2026", "20-11-2026", "20-11-2026", "20-11-2026", "20-11-2026"],
            ["Next release", "18 December 2026", "", "", "", "", ""],
            ["Important Notes", "", "", "", "", "", ""],
            ["1988", "40.0", "50", "1", "7", "9", "9"],
            ["1988 Q1", "39.0", "50", "1", "7.5", "9", "9"], ["1988 Q2", "41.0", "50", "1", "", "9", "9"],
            ["1988 Q3", "", "50", "1", "8.5", "9", "9"],
            ["1988 JAN", "38.5", "50", "1", "", "9", "9"], ["1988 FEB", "", "50", "1", "", "9", "9"],
            ["1988 MAR", "39.5", "50", "1", "", "9", "9"]]
    found = CS.ons_series(rows)
    assert [(c, s) for c, s, _ in found["M"]] == [("J5C4", CC.seconds("1988-01-01"))]
    np.testing.assert_allclose(found["M"][0][2], [38.5, np.nan, 39.5])                    # monthly: not taken again by quarter
    assert [(c, s) for c, s, _ in found["Q"]] == [("QQQQ", CC.seconds("1988-01-01"))]
    np.testing.assert_allclose(found["Q"][0][2], [7.5, np.nan, 8.5])
    assert CS.ons_left_out("D7BT", "anything") and CS.ons_left_out("XXXX", "CPI INDEX 00: ALL ITEMS 2015=100")
    assert CS.ons_left_out("XXXX", "Gross Domestic Product: Quarter on Quarter growth: CVM SA %")
    assert CS.ons_left_out("XXXX", "Overseas residents visits to the UK") and not CS.ons_left_out("J5C4", rows[0][1])
    assert not any(ident in ("OTT", "POP") for ident, _ in CS.ONS_DATASETS)               # tourism; yearly


# ---------------------------------------------------------------- CFTC
def test_commitments_of_traders_merge_their_reports_on_weeks():
    legacy = table("""
"Market and Exchange Names","As of Date in Form YYMMDD","As of Date in Form YYYY-MM-DD","CFTC Contract Market Code","CFTC Market Code in Initials","CFTC Region Code","CFTC Commodity Code","Open Interest (All)","Noncommercial Positions-Long (All)","Noncommercial Positions-Short (All)","Noncommercial Positions-Spreading (All)","Commercial Positions-Long (All)","Commercial Positions-Short (All)"," Total Reportable Positions-Long (All)","Total Reportable Positions-Short (All)","Nonreportable Positions-Long (All)","Nonreportable Positions-Short (All)"
"WHEAT-SRW - CHICAGO BOARD OF TRADE",241231,2024-12-31,001602,CBT ,00,001 ,  460417,  136258,  212722,  126005,  164227,   89594,  426490,  428321,   33927,   32096
"WHEAT-SRW - CHICAGO BOARD OF TRADE",241217,2024-12-17,001602,CBT ,00,001 ,  450000,  130000,  210000,  120000,  160000,   80000,  420000,  420000,   30000,   30000
"WHEAT-SRW - CHICAGO BOARD OF TRADE",241213,2024-12-13,001602,CBT ,00,001 ,  440000,  130000,  210000,  120000,  160000,   70000,  420000,  420000,   30000,   30000
"WHEAT - CHICAGO BOARD OF TRADE",920915,1992-09-15,001602,CBT ,00,001 ,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1
""", dtype={"CFTC Contract Market Code": str}, skipinitialspace=True, na_values=["."])
    disaggregated = table("""
"Market_and_Exchange_Names","As_of_Date_In_Form_YYMMDD","Report_Date_as_YYYY-MM-DD","CFTC_Contract_Market_Code","CFTC_Market_Code","CFTC_Region_Code","CFTC_Commodity_Code","Open_Interest_All","Prod_Merc_Positions_Long_All","Prod_Merc_Positions_Short_All","Swap_Positions_Long_All","Swap__Positions_Short_All","Swap__Positions_Spread_All","M_Money_Positions_Long_All","M_Money_Positions_Short_All","M_Money_Positions_Spread_All","Other_Rept_Positions_Long_All","Other_Rept_Positions_Short_All","Other_Rept_Positions_Spread_All"
"WHEAT-SRW - CHICAGO BOARD OF TRADE",241231,12/31/2024 12:00:00 AM,001602,CBT ,00,001 ,  460417,   72875,   58349,   68572,    8465,   22780,   80896,  171814,  106739,   55362,   40908,   .
""", dtype={"CFTC_Contract_Market_Code": str}, skipinitialspace=True, na_values=["."])
    tables = {"legacy": CS.cot_table(legacy, "legacy"), "disaggregated": CS.cot_table(disaggregated, "disaggregated")}
    assert len(tables["legacy"]) == 3                                                     # 1992-09: before the weekly reports
    items = list(CS.cot_items(tables))
    # The extra report of Friday the 13th falls in the week of Tuesday the 17th, which stays.
    assert [it["id"] for it in items] == ["market_001602"] and items[0]["start"] == CC.seconds("2024-12-17")
    wheat = named(items[0])
    np.testing.assert_allclose(wheat["open_interest"][1], [450000, np.nan, 460417])
    np.testing.assert_allclose(wheat["commercial_short"][1], [80000, np.nan, 89594])
    np.testing.assert_allclose(wheat["managed_money_short"][1], [np.nan, np.nan, 171814])
    np.testing.assert_allclose(wheat["swap_dealer_spread"][1], [np.nan, np.nan, 22780])
    assert np.isnan(wheat["other_reportable_spread"][1]).all() and "producer_spread" not in wheat
    assert len(wheat) == 8 + 11 and {c[3] for c in wheat.values()} == {""}


# ---------------------------------------------------------------- UK police recorded crime
def test_the_fewest_police_archives_that_cover_every_month():
    listed = [f"{2013 + (11 + k) // 12}-{(11 + k) % 12 + 1:02d}" for k in range(154)]      # 2013-12 ... 2026-09
    assert listed[0] == "2013-12" and listed[-1] == "2026-09"
    assert CS.police_archives(set(listed)) == ["2013-12", "2014-09", "2017-09", "2020-09", "2023-09", "2026-09"]


def test_crimes_are_counted_by_force_and_by_district_with_zeros_and_holes():
    head = "Crime ID,Month,Reported by,Falls within,Longitude,Latitude,Location,LSOA code,LSOA name,Crime type,Last outcome category,Context\n"
    city = table(head + """
5c6c,2026-09,City of London Police,City of London Police,0.163546,51.543088,On or near Shafter Road,E01000108,Barking and Dagenham 010D,Other theft,Under investigation,
c745,2026-09,City of London Police,City of London Police,0.149400,51.465362,On or near Lavernock Road,E01000355,Bexley 011C,Violence and sexual offences,Under investigation,
a111,2026-09,City of London Police,City of London Police,,,No Location,,,Other theft,Under investigation,
""", dtype=str)
    by_force, by_district = CS.crime_counts(city, "city-of-london")
    assert by_force == {("city-of-london", "2026-09", "Other theft"): 2,
                        ("city-of-london", "2026-09", "Violence and sexual offences"): 1}
    assert by_district == {("Barking and Dagenham", "2026-09", "Other theft", "city-of-london"): 1,
                           ("Bexley", "2026-09", "Violence and sexual offences", "city-of-london"): 1}
    counts = {("essex", "2011-01", "Burglary"): 5, ("essex", "2011-03", "Burglary"): 7, ("essex", "2011-03", "Drugs"): 2,
              ("kent", "2011-02", "Burglary"): 9, ("kent", "2011-05", "Burglary"): 4}
    reported = {("essex", "2011-01"), ("essex", "2011-02"), ("essex", "2011-03"), ("kent", "2011-02")}
    items = list(CS.crime_items(counts, reported))
    assert [it["id"] for it in items] == ["essex", "kent"] and items[0]["start"] == CC.seconds("2011-01-01")
    essex = named(items[0])
    np.testing.assert_allclose(essex["burglary"][1], [5, 0, 7])                            # reported in February, none recorded
    np.testing.assert_allclose(essex["drugs"][1], [np.nan, np.nan, 2])                     # the category starts in March
    assert essex["burglary"][2:] == ("crimes", "target")
    assert len(named(items[1])["burglary"][1]) == 1                                        # May was not reported by Kent
    # A district is trusted in the months its main force reported.
    districts = {("Bexley", "2011-01", "Burglary", "metropolitan"): 50, ("Bexley", "2011-02", "Burglary", "metropolitan"): 40,
                 ("Bexley", "2011-03", "Burglary", "city-of-london"): 1, ("Bexley", "2011-01", "Burglary", "city-of-london"): 2}
    counts, where = CS.district_counts(districts, {("metropolitan", "2011-01"), ("metropolitan", "2011-02"),
                                                   ("city-of-london", "2011-01"), ("city-of-london", "2011-03")})
    assert where == {("Bexley", "2011-01"), ("Bexley", "2011-02")}
    np.testing.assert_allclose(named(next(CS.crime_items(counts, where)))["burglary"][1], [52, 40])


# ---------------------------------------------------------------- OpenDengue
def test_dengue_counts_per_place_weekly_and_monthly():
    frame = table("""
"adm_0_name","adm_1_name","adm_2_name","full_name","ISO_A0","FAO_GAUL_code","RNE_iso_code","IBGE_code","calendar_start_date","calendar_end_date","Year","dengue_total","case_definition_standardised","S_res","T_res","UUID"
"AFGHANISTAN",NA,NA,"AFGHANISTAN","AFG",1011446,"AFG",NA,"2021-09-05","2021-09-11",2021,18,"Suspected","Admin0","Week","WHOEMRO-ALL-2021-Y01-05"
"AFGHANISTAN",NA,NA,"AFGHANISTAN","AFG",1011446,"AFG",NA,"2021-09-19","2021-09-25",2021,9,"Suspected","Admin0","Week","WHOEMRO-ALL-2021-Y01-05"
"BRAZIL","GOIAS","HIDROLINA","BRAZIL, GOIAS, HIDROLINA","BRA",1,"BRA",5209705,"2003-03-01","2003-03-31",2003,1,"Probable","Admin2","Month","MOH-BRA-2003"
"BRAZIL","GOIAS","HIDROLINA","BRAZIL, GOIAS, HIDROLINA","BRA",1,"BRA",5209705,"2003-05-01","2003-05-31",2003,4,"Probable","Admin2","Month","MOH-BRA-2003"
"BRAZIL","GOIAS","HIDROLINA","BRAZIL, GOIAS, HIDROLINA","BRA",1,"BRA",5209705,"2003-01-01","2003-12-31",2003,30,"Probable","Admin2","Year","MOH-BRA-2003"
""")
    weekly = list(CS.dengue_items(frame, "Week"))
    assert [it["id"] for it in weekly] == ["afghanistan"] and weekly[0]["start"] == CC.seconds("2021-09-05")   # a Sunday
    np.testing.assert_allclose(weekly[0]["channels"][0][1], [18, np.nan, 9])
    monthly = list(CS.dengue_items(frame, "Month"))
    assert [it["id"] for it in monthly] == ["brazil_goias_hidrolina"] and monthly[0]["start"] == CC.seconds("2003-03-01")
    np.testing.assert_allclose(monthly[0]["channels"][0][1], [1, np.nan, 4])               # the yearly record is not used
    assert monthly[0]["channels"][0][0] == "dengue_cases" and monthly[0]["channels"][0][3] == "target"


# ---------------------------------------------------------------- UCI Online Retail II
def workbook(sheets) -> io.BytesIO:
    """A workbook as the source writes it: shared strings, numbers and dates as plain values."""
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    strings, book = [], io.BytesIO()

    def cell(ref, value):
        if isinstance(value, str):
            if value not in strings:
                strings.append(value)
            return f'<c r="{ref}" t="s"><v>{strings.index(value)}</v></c>'
        return f'<c r="{ref}"><v>{value}</v></c>' if value is not None else f'<c r="{ref}"/>'

    with zipfile.ZipFile(book, "w") as z:
        for k, rows in enumerate(sheets, 1):
            body = "".join(f'<row r="{i}">' + "".join(cell(f"{chr(65 + j)}{i}", v) for j, v in enumerate(row)) + "</row>"
                           for i, row in enumerate(rows, 1))
            z.writestr(f"xl/worksheets/sheet{k}.xml", f"<worksheet {ns}><sheetData>{body}</sheetData></worksheet>")
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")
    book.seek(0)
    return book


def test_invoice_lines_become_daily_sales_with_the_price_paid():
    head = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    first = [head,
             [489434, 85048, "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 12, 40148.322916666664, 6.95, 13085, "United Kingdom"],
             [489434, "79323P", "PINK CHERRY LIGHTS", 12, 40148.322916666664, 6.75, 13085, "United Kingdom"],
             [489435, 85048, "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 4, 40148.5, 7.95, 13085, "United Kingdom"],
             ["C489449", 85048, "15CM CHRISTMAS GLASS BALL 20 LIGHTS", -2, 40148.6, 6.95, 16321, "Australia"],
             [489500, "POST", "POSTAGE", 1, 40148.7, 18.0, None, "France"],
             [489600, 85048, "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 10, 40150.4, 6.95, 13085, "United Kingdom"]]
    second = [head,
              [489600, 85048, "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 10, 40150.4, 6.95, 13085, "United Kingdom"],   # repeated
              [536365, "79323p", "PINK CHERRY LIGHTS", 6, 40151.35, 0.0, 17850, "United Kingdom"],                    # a sample
              [536366, 85048, "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 1, 40152.35, 5.0, 17850, "United Kingdom"]]
    sheets = list(CS.xlsx_columns(workbook([first, second]), ("StockCode", "Quantity", "InvoiceDate", "Price")))
    assert [len(s["StockCode"]) for s in sheets] == [6, 3] and sheets[0]["StockCode"][:2] == ["85048", "79323P"]
    with pytest.raises(KeyError, match="no column"):
        list(CS.xlsx_columns(workbook([first]), ("StockCode", "Discount")))
    items = list(CS.retail_items(sheets))
    assert [it["id"] for it in items] == ["product_79323P", "product_85048"]
    ball = named(items[1])
    assert items[1]["start"] == CC.seconds("2009-12-01")
    np.testing.assert_allclose(ball["units_sold"][1], [16, 0, 10, 0, 1])                   # the repeated day counted once
    np.testing.assert_allclose(ball["unit_price"][1], [(12 * 6.95 + 4 * 7.95) / 16, np.nan, 6.95, np.nan, 5.0], rtol=1e-6)
    assert ball["units_sold"][2:] == ("units", "target") and ball["unit_price"][2:] == ("GBP", "past")
    np.testing.assert_allclose(named(items[0])["units_sold"][1], [12])                     # the free sample is not a sale


# ---------------------------------------------------------------- the family as a whole
def test_the_runner_finds_the_collectors_and_each_says_what_it_is(tmp_path):
    assert set(CS.FETCHERS) <= set(RUN.FETCHERS) and len(CS.FETCHERS) >= 13
    for name, collector in CS.FETCHERS.items():
        assert (collector.__doc__ or "").strip(), name
    # Sources that must not be collected have no collector: BLS, FRED, IMF, Binance, the UK
    # coronavirus dashboard, the ECDC respiratory repository.
    source = (SCRIPTS / "collect_society.py").read_text()
    for host in ("bls.gov", "stlouisfed.org", "imf.org", "binance", "coronavirus.data.gov.uk", "ukhsa-dashboard",
                 "EU-ECDC", "CSSEGISandData"):
        assert host not in source, host
    # Items of a collector go through emit_items with their roles.
    items = CS.crime_items({("essex", f"2011-{m:02d}", "Burglary"): m for m in range(1, 13)} |
                           {("essex", f"2012-{m:02d}", "Burglary"): 2 * m for m in range(1, 13)},
                           {("essex", f"{y}-{m:02d}") for y in (2011, 2012) for m in range(1, 13)})
    entry = CC.emit_items(tmp_path, "toy_M", items, "M", "society", "OGL-3.0", "https://example.org")
    assert entry["n_series"] == 1 and entry["channels"] == {"burglary": "target"}
