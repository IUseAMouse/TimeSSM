"""
Collectors of the fourth batch, society family: public-health surveillance (Germany, France,
United States), official statistics in bulk (Canada, United Kingdom, US Census Bureau),
futures positions, recorded crime, dengue, and retail transactions with their prices.
Licences, transformations and what was left out: docs/DATA_d.md.

Kept out, by a guard in code wherever a source carries them (the benchmarks nothing may be
trained on): the ECDC ILI/ARI rates and their national inputs, COVID-19 deaths, the JHU and
USAFacts counts, the national headline series that FRED-MD and FRED-QD republish, the
Canadian and British series behind the GVAR set, tourism arrivals. Nothing is asked of the
UK coronavirus dashboard, of BEA, BLS, FRED, the IMF or Binance.
"""

import re
import time
import zipfile
from pathlib import Path

import numpy as np

from collect_common import MIN_OBS, done, emit_items, fetch, get, seconds

DAY = 86400
FRIDAY, SATURDAY, SUNDAY, MONDAY, TUESDAY = 1, 2, 3, 4, 5      # day numbers since 1970-01-01 (a Thursday)


# ---------------------------------------------------------------- shared
def polite(url: str, path: Path, pause: float = 1.0, **kw) -> Path:
    """fetch, then a second of rest for the host when the file was not in the cache."""
    if not (path.exists() and path.stat().st_size > 0):
        fetch(url, path, **kw)
        time.sleep(pause)
    return path


def complete(what: str, asked: int, came: int) -> None:
    """One line with the counts; more than a fifth of the expected files missing is an error."""
    print(f"{what}: {came} of {asked} files", flush=True)
    if came < 0.8 * asked:
        raise IOError(f"{what}: only {came} of the {asked} expected files could be had")


def day_numbers(stamps, format=None) -> np.ndarray:
    """Dates (strings or timestamps) -> whole days since 1970."""
    import pandas as pd
    when = pd.to_datetime(pd.Series(stamps).reset_index(drop=True), format=format)
    return (when.astype("datetime64[s]").astype("int64") // DAY).to_numpy()


def week_start(anchor: int):
    """Step of a weekly axis whose weeks begin on the weekday of day `anchor` -> seconds."""
    return lambda step: (int(step) * 7 + anchor) * DAY


def month_start(step: int) -> int:
    year, month = divmod(int(step), 12)
    return seconds(f"{year:04d}-{month + 1:02d}-01")


def quarter_start(step: int) -> int:
    year, quarter = divmod(int(step), 4)
    return seconds(f"{year:04d}-{3 * quarter + 1:02d}-01")


def panel_items(frame, key, channels, start_of, name=str):
    """Rows of a long table (one per item and step: the column(s) `key`, an integer column
    "step", one numeric column per channel) -> items on the regular axis of their steps, from
    the first to the last row of each item. A step without a row is a hole in every channel;
    of two rows on one step the last one stays. `channels` is [(column, name, unit, role)];
    a column the table lacks is an error, not an empty channel."""
    keys = [key] if isinstance(key, str) else list(key)
    frame = frame.sort_values(keys + ["step"], kind="stable").drop_duplicates(keys + ["step"], keep="last")
    for ident, g in frame.groupby(keys if len(keys) > 1 else keys[0], sort=True):
        at = g["step"].to_numpy(np.int64)
        first = int(at[0])
        at = at - first
        out = []
        for column, cname, unit, role in channels:
            x = np.full(int(at[-1]) + 1, np.nan, dtype=np.float32)
            x[at] = g[column].to_numpy(np.float32)
            out.append((cname, x, unit, role))
        yield {"id": name(ident), "start": start_of(first), "channels": out}


def slug(text) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


# ---------------------------------------------------------------- Robert Koch-Institut
RKI = "https://raw.githubusercontent.com/robert-koch-institut/"
# Never collected from this organisation: the ARI consultation rate (the German input of the
# ECDC ILI/ARI rates) and the COVID-19 deaths (a component of the Monash covid_deaths set).
RKI_FORBIDDEN = ("ARE-Konsultationsinzidenz", "COVID-19-Todesfaelle")
RKI_FILES = {
    "icu_archive.zip": "Intensivkapazitaeten_und_Intensivbettenbelegung_in_Deutschland/main/Archiv/"
                       "2022-09_2026-11_Lage_COVID-19.zip",
    "icu_states.csv": "Intensivkapazitaeten_und_Intensivbettenbelegung_in_Deutschland/main/"
                      "Intensivregister_Bundeslaender_Kapazitaeten.csv",
    "emergency.tsv": "Daten_der_Notaufnahmesurveillance/main/Notaufnahmesurveillance_Zeitreihen_Syndrome.tsv",
    "amelag.tsv": "Abwassersurveillance_AMELAG/main/amelag_einzelstandorte.tsv",
    "sari.tsv": "SARI-Hospitalisierungsinzidenz/main/SARI-Hospitalisierungsinzidenz.tsv",
}
ICU_DISTRICT = (("intensivbetten_belegt", "icu_beds_occupied", "beds", "target"),
                ("intensivbetten_frei", "icu_beds_free", "beds", "past"),
                ("faelle_covid_aktuell", "covid_patients", "patients", "past"),
                ("faelle_covid_aktuell_invasiv_beatmet", "covid_patients_ventilated", "patients", "past"),
                ("anzahl_meldebereiche", "units_reporting", "", "past"))
ICU_STATE = (("intensivbetten_belegt", "icu_beds_occupied", "beds", "target"),
             ("intensivbetten_frei", "icu_beds_free", "beds", "past"),
             ("intensivbetten_7_tage_notfallreserve", "icu_beds_reserve_7d", "beds", "past"),
             ("kapazitaeten_frei_invasive_beatmung_gesamt", "ventilation_places_free", "beds", "past"),
             ("anzahl_meldebereiche", "units_reporting", "", "past"),
             ("betriebssituation_regulaerer_betrieb", "units_regular", "", "past"),
             ("betriebssituation_teilweise_eingeschraenkt", "units_partly_restricted", "", "past"),
             ("betriebssituation_eingeschraenkt", "units_restricted", "", "past"),
             ("einschraenkung_personal", "units_short_of_staff", "", "past"),
             ("einschraenkung_raum", "units_short_of_room", "", "past"))
AMELAG_SUMS = ("Influenza A+B", "RSV A+B")       # the sum of two types the file also gives alone


def rki_allowed(path: str) -> bool:
    return not any(name in path for name in RKI_FORBIDDEN)


def icu_items(frame, key: str, channels):
    """Daily rows of the intensive-care register (one per district or state and day) -> one
    item per area: occupied beds as the target, the free beds, the patients and the number
    of reporting units alongside."""
    frame = frame.assign(step=day_numbers(frame["datum"], "%Y-%m-%d"))
    return panel_items(frame, key, channels, lambda step: step * DAY, name=lambda k: f"{key.split('_')[0]}_{k}")


def emergency_items(frame):
    """Daily rows of the emergency-department surveillance (type of department, age group,
    syndrome) -> one item per type and age group: the share of visits of each syndrome, and
    the number of departments counted that day."""
    frame = frame.assign(step=day_numbers(frame["date"], "%Y-%m-%d"))
    keys = ["ed_type", "age_group", "step"]
    wide = frame.pivot_table(index=keys, columns="syndrome", values="relative_cases", aggfunc="last")
    syndromes = sorted(wide.columns)
    wide["departments"] = frame.groupby(keys)["ed_count"].max()
    channels = [(s, f"share_{slug(s)}", "%", "target") for s in syndromes]
    channels.append(("departments", "departments_reporting", "", "past"))
    return panel_items(wide.reset_index(), ["ed_type", "age_group"], channels, lambda step: step * DAY,
                       name=lambda k: f"{k[0]}_{k[1]}")


def amelag_items(frame):
    """Wastewater samples of the treatment plants (two a week on average, one row per plant,
    day and virus) -> one item per plant on a weekly axis (weeks from Monday): the mean
    measured viral load of each virus over the week, raw and normalised by the flow. The
    modelled curve the file carries for every day is not kept."""
    frame = frame[~frame["typ"].isin(AMELAG_SUMS)].dropna(subset=["viruslast", "datum"])
    frame = frame.assign(step=(day_numbers(frame["datum"], "%Y-%m-%d") - MONDAY) // 7)
    wide = frame.pivot_table(index=["standort", "step"], columns="typ",
                             values=["viruslast", "viruslast_normalisiert"], aggfunc="mean")
    channels = []
    for measure, suffix, role in (("viruslast", "", "target"), ("viruslast_normalisiert", "_flow_normalised", "past")):
        for virus in sorted(set(wide[measure].columns) if measure in wide else ()):
            channels.append((f"{measure}|{virus}", slug(virus) + suffix, "gene copies/l", role))
    wide.columns = [f"{measure}|{virus}" for measure, virus in wide.columns]
    return panel_items(wide.reset_index(), "standort", channels, week_start(MONDAY), name=slug)


def sari_items(frame):
    """Weekly hospitalisation incidence of severe acute respiratory infections (ISO week, age
    group, disease) -> one item per age group, the diseases as channels."""
    monday = day_numbers(frame["Kalenderwoche"].astype(str) + "-1", "%G-W%V-%u")
    frame = frame.assign(step=(monday - MONDAY) // 7)
    wide = frame.pivot_table(index=["Altersgruppe", "step"], columns="SARI",
                             values="Hospitalisierungsinzidenz", aggfunc="last")
    channels = [(d, "sari_" + slug({"Gesamt": "all"}.get(d, d)), "per 100,000", "target") for d in sorted(wide.columns)]
    return panel_items(wide.reset_index(), "Altersgruppe", channels, week_start(MONDAY), name=lambda k: f"age_{k}")


def rki(raw: Path, out: Path) -> None:
    """Germany, RKI: intensive-care beds by district and state, emergency visits by syndrome, wastewater, SARI."""
    import pandas as pd
    subsets = ("rki_icu_district_D", "rki_icu_state_D", "rki_emergency_D", "rki_wastewater_W", "rki_sari_W")
    if all(done(out, s) for s in subsets):
        return
    paths = {}
    for name, path in RKI_FILES.items():
        if not rki_allowed(path):
            raise ValueError(f"{path}: a repository that is not collected")
        paths[name] = polite(RKI + path, raw / "rki" / name)
    origin = "https://github.com/robert-koch-institut/"
    emit = lambda subset, items, freq, repo: emit_items(out, subset, items, freq, "health", "CC-BY-4.0", origin + repo)
    icu = "Intensivkapazitaeten_und_Intensivbettenbelegung_in_Deutschland"
    if not done(out, subsets[0]):
        with zipfile.ZipFile(paths["icu_archive.zip"]) as z:
            frame = pd.read_csv(z.open("Intensivregister_Landkreise_Kapazitaeten.csv"), dtype={"landkreis_id": str})
        emit(subsets[0], icu_items(frame, "landkreis_id", ICU_DISTRICT), "D", icu)
    if not done(out, subsets[1]):
        frame = pd.read_csv(paths["icu_states.csv"], dtype={"bundesland_id": str})
        emit(subsets[1], icu_items(frame, "bundesland_id", ICU_STATE), "D", icu)
    if not done(out, subsets[2]):
        frame = pd.read_csv(paths["emergency.tsv"], sep="\t", keep_default_na=False, na_values=["NA"])
        emit(subsets[2], emergency_items(frame), "D", "Daten_der_Notaufnahmesurveillance")
    if not done(out, subsets[3]):
        frame = pd.read_csv(paths["amelag.tsv"], sep="\t")
        emit(subsets[3], amelag_items(frame), "W", "Abwassersurveillance_AMELAG")
    if not done(out, subsets[4]):
        frame = pd.read_csv(paths["sari.tsv"], sep="\t")
        emit(subsets[4], sari_items(frame), "W", "SARI-Hospitalisierungsinzidenz")


# ---------------------------------------------------------------- Santé publique France
ODISSE = "https://odisse.santepubliquefrance.fr/api/explore/v2.1/catalog/datasets/"
ODISSE_KIND = "-passages-aux-urgences-et-actes-sos-medecins-"
# (dataset, stem of its three rate columns, channel prefix): emergency visits (OSCOUR) and SOS
# Médecins acts by département, age class and week. The sentinel general-practice datasets of
# the same portal (ira-ville-rusmg and its neighbours: the French input of the ECDC ILI/ARI
# rates) do not carry ODISSE_KIND in their name and are refused by `odisse_allowed`.
ODISSE_TABLES = (
    ("allergie" + ODISSE_KIND + "dep", "allergie", "allergy"),
    ("asthme" + ODISSE_KIND + "dep", "asthme", "asthma"),
    ("bronchiolite" + ODISSE_KIND + "departement", "bronchio", "bronchiolitis"),
    ("bronchite" + ODISSE_KIND + "departement", "bronchite", "bronchitis"),
    ("covid-19" + ODISSE_KIND + "departement", "covid", "covid"),
    ("gastro-enterite-aigue" + ODISSE_KIND + "departement", "gastro", "gastroenteritis"),
    ("grippe" + ODISSE_KIND + "departement", "grippe", "influenza"),
    ("infections-respiratoires-aigues-ira" + ODISSE_KIND + "departement", "ira", "respiratory_infection"),
    ("pathologies-orl" + ODISSE_KIND + "departement", "orl", "ent"),
    ("pneumopathie" + ODISSE_KIND + "departement", "pneumopathie", "pneumonia"),
    ("traumatisme" + ODISSE_KIND + "departement", "trauma", "trauma"),
)
ODISSE_RATES = (("taux_passages_{}_sau", "{}_emergency_visits", "per 100,000 visits"),
                ("taux_hospit_{}_sau", "{}_emergency_admissions", "per 100,000 admissions"),
                ("taux_actes_{}_sos", "{}_sos_acts", "per 100,000 acts"))
ODISSE_AGES = {"Tous âges": "all", "65 ans ou plus": "65+", "0 an": "0"}


def odisse_allowed(dataset: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9-]+" + ODISSE_KIND + r"dep(artement)?", dataset)) and "rusmg" not in dataset


def odisse_items(tables):
    """{channel prefix: (column stem, table)} of the syndromic surveillance tables (one row per
    week, département and age class, three rates) -> one item per département and age class
    on a weekly axis (weeks from Monday), the pathologies as channels: rate of emergency
    visits, of admissions after a visit, of SOS Médecins acts."""
    import pandas as pd
    keys, merged, channels = ["dep", "age", "step"], None, []
    for prefix, (stem, table) in sorted(tables.items()):
        part = pd.DataFrame({"dep": table["dep"].astype(str), "age": table["sursaud_cl_age_gene"].astype(str),
                             "step": (day_numbers(table["date_complet"], "%Y-%m-%d") - MONDAY) // 7})
        for column, cname, unit in ODISSE_RATES:
            part[cname.format(prefix)] = pd.to_numeric(table[column.format(stem)], errors="coerce").to_numpy()
            channels.append((cname.format(prefix), cname.format(prefix), unit, "target"))
        part = part.drop_duplicates(keys, keep="last")
        merged = part if merged is None else merged.merge(part, on=keys, how="outer")
    age = lambda a: ODISSE_AGES.get(a, a.replace(" ans", "").replace(" ", ""))
    return panel_items(merged, ["dep", "age"], channels, week_start(MONDAY), name=lambda k: f"dep{k[0]}_{age(k[1])}")


def odisse(raw: Path, out: Path) -> None:
    """France, Odissé: weekly emergency visits, admissions and SOS Médecins acts by pathology, département and age."""
    if done(out, "odisse_urgences_sos_W"):
        return
    import pandas as pd
    tables = {}
    for dataset, stem, prefix in ODISSE_TABLES:
        if not odisse_allowed(dataset):
            raise ValueError(f"{dataset}: not an emergency and SOS Médecins table by département")
        try:
            path = polite(f"{ODISSE}{dataset}/exports/csv?delimiter=%3B", raw / "odisse" / f"{dataset}.csv")
        except Exception as e:
            print(f"odisse {dataset}: {e!r}", flush=True)
            continue
        tables[prefix] = (stem, pd.read_csv(path, sep=";", dtype={"dep": str}, encoding="utf-8-sig"))
    complete("odisse", len(ODISSE_TABLES), len(tables))
    emit_items(out, "odisse_urgences_sos_W", odisse_items(tables), "W", "health", "Licence Ouverte 2.0",
               "https://odisse.santepubliquefrance.fr")


# ---------------------------------------------------------------- CDC
CDC = "https://data.cdc.gov/resource/"
NHSN_DISEASES = (("c19", "covid"), ("flu", "influenza"), ("rsv", "rsv"))
NHSN_AGES = (("ped0to4", "0_4"), ("ped5to17", "5_17"), ("adult18to49", "18_49"), ("adult50to64", "50_64"),
             ("adult65to74", "65_74"), ("adult75plus", "75_plus"))
NHSN_BEDS = (("numinptbeds", "inpatient_beds"), ("numinptbedsocc", "inpatient_beds_occupied"),
             ("numicubeds", "icu_beds"), ("numicubedsocc", "icu_beds_occupied"),
             ("numinptbedsoccped", "inpatient_beds_occupied_children"), ("numicubedsoccped", "icu_beds_occupied_children"))
WASTEWATER_COLUMNS = ("site", "state_territory", "source", "major_lab_method", "sample_collect_date",
                      "pcr_target_units", "pcr_target_avg_conc_lin", "pcr_target_flowpop_lin", "flow_rate")


def nhsn_channels():
    """New admissions (total and by age band) as targets; beds, occupancy, patients in
    hospital and in intensive care, and the share of hospitals reporting, as covariates
    known up to now."""
    channels = []
    for code, name in NHSN_DISEASES:
        channels.append((f"totalconf{code}newadm", f"{name}_admissions", "patients", "target"))
        channels += [(f"numconf{code}newadm{age}", f"{name}_admissions_{label}", "patients", "target")
                     for age, label in NHSN_AGES]
    channels += [(column, name, "beds", "past") for column, name in NHSN_BEDS]
    for code, name in NHSN_DISEASES:
        channels.append((f"totalconf{code}hosppats", f"{name}_inpatients", "patients", "past"))
        channels.append((f"totalconf{code}icupats", f"{name}_icu_patients", "patients", "past"))
    channels.append(("numinptbedsperchosprep", "hospitals_reporting", "%", "past"))
    return channels


def nhsn_items(frame):
    """Weekly hospital respiratory data (one row per jurisdiction and week ending on a
    Saturday) -> one item per jurisdiction."""
    import pandas as pd
    channels = nhsn_channels()
    days = day_numbers(frame["weekendingdate"].astype(str).str.slice(0, 10), "%Y-%m-%d")
    table = pd.DataFrame({column: pd.to_numeric(frame[column], errors="coerce") for column, *_ in channels})
    table["jurisdiction"], table["step"] = frame["jurisdiction"].astype(str).to_numpy(), (days - SATURDAY) // 7
    return panel_items(table, "jurisdiction", channels, week_start(SATURDAY), name=lambda k: k.replace(" ", "_"))


def wastewater_items(frame):
    """SARS-CoV-2 wastewater samples (two or three a week per site) -> one item per site,
    laboratory source and laboratory method on a weekly axis (weeks from Monday): the mean
    concentration of the week (target), its load normalised by flow and population, and the
    flow. A change of method starts another item: the levels are not comparable across it."""
    import pandas as pd
    table = pd.DataFrame({"site": frame["state_territory"].astype(str) + "_" + frame["site"].astype(str) + "_"
                          + frame["source"].astype(str).map(slug) + "_m" + frame["major_lab_method"].astype(str).map(slug)})
    table["step"] = (day_numbers(frame["sample_collect_date"].astype(str).str.slice(0, 10), "%Y-%m-%d") - MONDAY) // 7
    columns = ["pcr_target_avg_conc_lin", "pcr_target_flowpop_lin", "flow_rate"]
    for column in columns:
        table[column] = pd.to_numeric(frame[column], errors="coerce").to_numpy()
    table["unit"] = frame["pcr_target_units"].astype(str).str.replace("log10 ", "").to_numpy()
    units = table.groupby("site")["unit"].first()
    weekly = table.groupby(["site", "step"], as_index=False)[columns].mean()
    for site, g in weekly.groupby("site", sort=True):
        channels = [("pcr_target_avg_conc_lin", "concentration", units[site], "target"),
                    ("pcr_target_flowpop_lin", "load_per_person", "", "past"),     # units not given in the table
                    ("flow_rate", "flow_rate", "", "past")]
        yield from panel_items(g, "site", channels, week_start(MONDAY))


def cdc_respiratory(raw: Path, out: Path) -> None:
    """US, CDC: weekly respiratory admissions with beds and occupancy by jurisdiction; wastewater SARS-CoV-2 by site."""
    import pandas as pd
    if not done(out, "cdc_nhsn_hospital_W"):
        path = polite(CDC + "ua7e-t2fy.csv?$limit=1000000", raw / "cdc" / "nhsn.csv")
        emit_items(out, "cdc_nhsn_hospital_W", nhsn_items(pd.read_csv(path, low_memory=False)), "W", "health",
                   "Public Domain U.S. Government", "https://data.cdc.gov/d/ua7e-t2fy")
    if not done(out, "cdc_wastewater_W"):
        path = polite(f"{CDC}j9g8-acpt.csv?$select={','.join(WASTEWATER_COLUMNS)}&$limit=5000000",
                      raw / "cdc" / "wastewater.csv", timeout=1800)
        frame = pd.read_csv(path, dtype={"site": str, "major_lab_method": str}, low_memory=False)
        emit_items(out, "cdc_wastewater_W", wastewater_items(frame), "W", "health",
                   "Public Domain U.S. Government", "https://data.cdc.gov/d/j9g8-acpt")


# ---------------------------------------------------------------- Delphi COVIDcast
DELPHI_API = "https://api.delphi.cmu.edu/epidata/covidcast/"
# The sources Delphi produces itself and licenses CC BY 4.0 (its licensing page, read
# 2026-11-29). Everything else of the API is refused: the republished counts of JHU CSSE and
# USAFacts (the Monash covid_deaths set), the CC BY-NC sources (chng, youtube-survey), and
# the sources under "the licence of the original source". No other endpoint is ever called.
DELPHI_CC_BY = ("fb-survey", "doctor-visits", "hospital-admissions")
DELPHI_SIGNALS = (                               # one of each raw/smoothed/weighted family
    ("doctor-visits", "smoothed_adj_cli"),
    ("hospital-admissions", "smoothed_adj_covid19_from_claims"),
    ("hospital-admissions", "smoothed_adj_flu_from_claims"),
    ("fb-survey", "smoothed_cli"), ("fb-survey", "smoothed_ili"),
    ("fb-survey", "smoothed_hh_cmnty_cli"), ("fb-survey", "smoothed_nohh_cmnty_cli"),
    ("fb-survey", "smoothed_tested_14d"), ("fb-survey", "smoothed_tested_positive_14d"),
    ("fb-survey", "smoothed_public_transit_1d"), ("fb-survey", "smoothed_worried_finances"),
    ("fb-survey", "smoothed_wearing_mask_7d"), ("fb-survey", "smoothed_covid_vaccinated"),
    ("fb-survey", "smoothed_work_outside_home_indoors_1d"), ("fb-survey", "smoothed_spent_time_indoors_1d"),
    ("fb-survey", "smoothed_restaurant_indoors_1d"), ("fb-survey", "smoothed_shop_indoors_1d"),
    ("fb-survey", "smoothed_large_event_indoors_1d"), ("fb-survey", "smoothed_anxious_7d"),
    ("fb-survey", "smoothed_depressed_7d"),
)
DELPHI_COUNTY_SIGNALS = DELPHI_SIGNALS[:7]
DELPHI_COUNTIES = 150                            # drawn among the counties of the first signal
DELPHI_PAUSE = 61.0                              # anonymous access: 60 requests an hour
DELPHI_ROW_LIMIT = 1_000_000                     # a guard: an answer that long is taken as cut (limit not verified)
DELPHI_SPAN = "20200101-20261231"


def delphi_allowed(source: str, signal: str) -> bool:
    return source in DELPHI_CC_BY


def delphi_url(source: str, signal: str, geo_type: str, places: str, times: str = DELPHI_SPAN) -> str:
    if not delphi_allowed(source, signal):
        raise ValueError(f"{source}/{signal}: not a CC BY signal produced by Delphi")
    return (f"{DELPHI_API}?data_source={source}&signal={signal}&time_type=day&geo_type={geo_type}"
            f"&time_values={times}&geo_value={places}&format=csv&fields=geo_value,time_value,value")


def covidcast_items(tables):
    """{channel name: rows (geo_value, time_value as YYYYMMDD, value)} -> one item per location
    on a daily axis, the signals as channels (all of them percentages; none is singled out as
    the target: the source gives them side by side)."""
    import pandas as pd
    keys, merged = ["geo_value", "step"], None
    for name, table in sorted(tables.items()):
        part = pd.DataFrame({"geo_value": table["geo_value"].astype(str),
                             "step": day_numbers(table["time_value"].astype(str), "%Y%m%d"),
                             name: pd.to_numeric(table["value"], errors="coerce").to_numpy()})
        part = part.drop_duplicates(keys, keep="last")
        merged = part if merged is None else merged.merge(part, on=keys, how="outer")
    return panel_items(merged, "geo_value", [(name, name, "%", "") for name in sorted(tables)], lambda step: step * DAY)


def delphi(raw: Path, out: Path) -> None:
    """US, Delphi COVIDcast (CC BY signals only): daily visits, admissions and survey indicators, states and 150 counties."""
    import pandas as pd
    name = lambda source, signal: slug(source) + "_" + signal.replace("smoothed_", "")

    def tables(geo_type: str, places: str, signals):
        jobs = {raw / "delphi" / f"{geo_type}_{source}_{signal}.csv": (source, signal) for source, signal in signals}
        got = gather(f"delphi {geo_type}", [(delphi_url(s, g, geo_type, places), p) for p, (s, g) in jobs.items()],
                     pause=DELPHI_PAUSE)
        found = {}
        for path in got:
            frame = pd.read_csv(path, dtype={"geo_value": str})
            if len(frame) >= DELPHI_ROW_LIMIT:
                raise IOError(f"{path.name}: {len(frame)} rows, probably cut at the limit of the API")
            found[name(*jobs[path])] = frame
        return found

    emit = lambda subset, found: emit_items(
        out, subset, covidcast_items(found), "D", "health", "CC-BY-4.0",
        "https://cmu-delphi.github.io/delphi-epidata/api/covidcast.html")
    if not done(out, "delphi_covidcast_state_D"):
        emit("delphi_covidcast_state_D", tables("state", "*", DELPHI_SIGNALS))
    if not done(out, "delphi_covidcast_county_D"):
        listing = gather("delphi counties", [(delphi_url(*DELPHI_SIGNALS[0], "county", "*", times="20210115"),
                                              raw / "delphi" / "counties_20210115.csv")], pause=DELPHI_PAUSE)[0]
        counties = sorted(c for c in pd.read_csv(listing, dtype={"geo_value": str})["geo_value"]
                          if not c.endswith("000"))            # xx000: the rest of a state, not a county
        chosen = sample_sorted(counties, DELPHI_COUNTIES, np.random.default_rng(20261129))
        emit("delphi_covidcast_county_D", tables("county", ",".join(chosen), DELPHI_COUNTY_SIGNALS))


def gather(what: str, jobs, pause: float = 1.0, **kw):
    """Fetch [(url, path)] in order, with a rest after each file that was not cached; the
    paths that are there at the end. A file the server does not have is counted (more than
    a fifth missing is an error); HTTP 403 or 429 stops the collector at once: the server
    refuses us, and the next run resumes from the cache."""
    import urllib.error
    got = []
    for url, path in jobs:
        try:
            got.append(polite(url, path, pause, **kw))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                raise IOError(f"{what}: HTTP {e.code} on {url}: refused, stopped there") from e
            print(f"{what}: HTTP {e.code} on {url}", flush=True)
        except (OSError, zipfile.BadZipFile) as e:
            print(f"{what}: {url}: {e!r}", flush=True)
    complete(what, len(jobs), len(got))
    return got


def sample_sorted(names, n: int, rng):
    """n of the names, drawn over their sorted list (all of them when there are fewer)."""
    names = sorted(names)
    if len(names) <= n:
        return names
    return [names[i] for i in sorted(rng.choice(len(names), n, replace=False))]


# ---------------------------------------------------------------- Statistics Canada
STATCAN = "https://www150.statcan.gc.ca/"
STATCAN_HELD = (16100047, 20100008, 25100015)                  # subset statcan_m of the first batch
STATCAN_RATES = {6: "M", 9: "Q", 2: "W", 1: "D"}               # frequency codes of the cube list
# Tables left out whole: the Canadian exchange rates, interest rates and share prices (GVAR,
# and the Canada/US rate of FRED-MD), the counts of international travellers and the tourism
# accounts (the tourism arrivals of fev-bench at a finer grain), and the weekly deaths by
# cause, COVID-19 among them (the Canadian part of the Monash covid_deaths set, counted
# another way).
STATCAN_LEFT_OUT = (r"(?i)exchange rate|interest rate|financial market statistics|stock exchange|bond yield"
                    r"|treasury bill|international (travel|visitor|tourist)|travellers|touris[mt]"
                    r"|(visitors|tourists) (entering|to canada)|non-resident (visitor|travel|tourist)"
                    r"|causes of death|excess mortality")
# Tables kept without their national rows: consumer prices and domestic product of Canada as
# a whole are GVAR variables, the provinces, cities and their detail are not.
STATCAN_NATIONAL_OUT = r"(?i)consumer price index|gross domestic product"
STATCAN_VECTORS_PER_TABLE = 5000                               # drawn per table beyond that
STATCAN_BIG = 200_000_000                                      # bytes of CSV read in two passes


def statcan_tables(cubes):
    """Cube list of the web data service -> {rate: [(product id, title)]} of the monthly,
    quarterly, weekly and daily tables, without the tables held already and the left-out ones."""
    tables = {rate: [] for rate in STATCAN_RATES.values()}
    for cube in sorted(cubes, key=lambda c: int(c["productId"])):
        rate, title = STATCAN_RATES.get(cube.get("frequencyCode")), cube.get("cubeTitleEn") or ""
        if rate and int(cube["productId"]) not in STATCAN_HELD and not re.search(STATCAN_LEFT_OUT, title):
            tables[rate].append((int(cube["productId"]), title))
    return tables


def statcan_series(frame, rate: str, national_out: bool = False):
    """Long rows of one table (REF_DATE, GEO, VECTOR, VALUE) -> (vector, start, values) for each
    vector on the regular axis of the table's rate, from its first to its last observation.
    A weekly vector whose dates are not seven days apart, or a monthly table dated by the day,
    is left out; `national_out` drops the rows of Canada as a whole."""
    import pandas as pd
    frame = frame.dropna(subset=["VALUE", "VECTOR"])
    if national_out:
        frame = frame[frame["GEO"].astype(str).str.strip() != "Canada"]
    if not len(frame):
        return
    date = frame["REF_DATE"].astype(str).str.strip()
    if rate in "MQ":
        if int(date.str.len().max()) != 7:
            return
        year, month = date.str.slice(0, 4).astype(int), date.str.slice(5, 7).astype(int)
        step = (year * 12 + month - 1 if rate == "M" else year * 4 + (month - 1) // 3).to_numpy()
    else:
        if int(date.str.len().min()) != 10:
            return
        step = day_numbers(date, "%Y-%m-%d")
    table = pd.DataFrame({"vector": frame["VECTOR"].astype(str).to_numpy(), "step": step,
                          "value": frame["VALUE"].to_numpy(np.float32)})
    table = table.sort_values(["vector", "step"], kind="stable").drop_duplicates(["vector", "step"], keep="last")
    first = {"M": month_start, "Q": quarter_start}.get(rate, lambda day: day * DAY)
    for vector, g in table.groupby("vector", sort=True):
        at = g["step"].to_numpy(np.int64)
        start, at = first(int(at[0])), at - at[0]
        if rate == "W":
            if (at % 7).any():
                continue
            at = at // 7
        x = np.full(int(at[-1]) + 1, np.nan, dtype=np.float32)
        x[at] = g["value"].to_numpy()
        yield vector, start, x


def statcan_frame(path: Path, product: int):
    """REF_DATE, GEO, VECTOR and VALUE of a table's zip. A table of more than
    STATCAN_VECTORS_PER_TABLE vectors keeps that many, drawn over their sorted names with the
    product id as the seed; a large file is read twice, the first time for its vectors."""
    import pandas as pd
    kinds = {"REF_DATE": str, "GEO": str, "VECTOR": str, "VALUE": str}
    read = lambda z, name, columns: pd.read_csv(z.open(name), usecols=columns, dtype=kinds, chunksize=4_000_000,
                                                encoding="utf-8-sig")
    rng = np.random.default_rng(product)
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv") and "MetaData" not in n)
        keep = None
        if z.getinfo(name).file_size > STATCAN_BIG:
            vectors = set()
            for chunk in read(z, name, ["VECTOR"]):
                vectors.update(chunk["VECTOR"].dropna().unique())
            if len(vectors) > STATCAN_VECTORS_PER_TABLE:
                keep = set(sample_sorted(vectors, STATCAN_VECTORS_PER_TABLE, rng))
        parts = []
        for chunk in read(z, name, list(kinds)):
            chunk = chunk.assign(VALUE=pd.to_numeric(chunk["VALUE"], errors="coerce")).dropna(subset=["VALUE", "VECTOR"])
            parts.append(chunk if keep is None else chunk[chunk["VECTOR"].isin(keep)])
    frame = pd.concat(parts, ignore_index=True)
    if keep is None:
        vectors = frame["VECTOR"].unique()
        if len(vectors) > STATCAN_VECTORS_PER_TABLE:
            frame = frame[frame["VECTOR"].isin(set(sample_sorted(vectors, STATCAN_VECTORS_PER_TABLE, rng)))]
    return frame


def distinct_named(named):
    """(name, start, values) -> the same, one per class of series equal up to an affine map
    (a rebased index, a change of unit). `fetch_sources_c.distinct` decides; it returns bare
    arrays in the order it met them, and each is given back its name by its content. The
    values must begin on an observed step: `distinct` cuts leading holes, the start would
    no longer be that of the first value."""
    import hashlib

    import fetch_sources_b as fb
    from fetch_sources_c import distinct
    mark = lambda x: hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).digest()
    marks = []

    def feed():
        for ident, start, x in named:
            cleaned = fb.clean(x)
            marks.append((ident, start, None if cleaned is None else mark(cleaned)))
            yield x

    kept = distinct(feed())
    out, k = [], 0
    for ident, start, m in marks:
        if k < len(kept) and m is not None and m == mark(kept[k]):
            out.append((ident, start, kept[k]))
            k += 1
    if k != len(kept):
        raise RuntimeError(f"distinct: {len(kept) - k} kept series found no name")
    return out


def statcan(raw: Path, out: Path) -> None:
    """Statistics Canada: every monthly, quarterly, weekly and daily table but three, one series per vector."""
    import json
    cubes = json.loads(get(STATCAN + "t1/wds/rest/getAllCubesListLite"))
    tables = statcan_tables(cubes)
    for rate, listed in tables.items():
        subset = f"statcan_bulk_{rate}"
        if done(out, subset):
            continue
        titles = {raw / "statcan" / f"{product}.zip": (product, title) for product, title in listed}
        got = gather(subset, [(f"{STATCAN}n1/tbl/csv/{product}-eng.zip", path) for path, (product, _) in titles.items()])

        def series():
            for path in got:
                product, title = titles[path]
                try:
                    frame = statcan_frame(path, product)
                    yield from statcan_series(frame, rate, bool(re.search(STATCAN_NATIONAL_OUT, title)))
                except Exception as e:                          # one table of two thousand
                    print(f"{subset} {product}: {e!r}"[:200], flush=True)

        kept = distinct_named(series())
        emit_items(out, subset, ({"id": v, "start": s, "channels": [("", x, "", "")]} for v, s, x in kept), rate,
                   "official statistics", "Statistics Canada Open Licence",
                   "https://www150.statcan.gc.ca/n1/tbl/csv/")


# ---------------------------------------------------------------- US Census Bureau
CENSUS = "https://www.census.gov/"
# Programs of the economic indicators kept, and those never taken: housing starts, permits
# and sales (RESCONST, RESSALES, HV), total business sales and inventories (MTIS), the advance
# retail report (MARTS) and the trade balance (FTD) are the national headline series that
# FRED-MD and FRED-QD republish.
EITS_PROGRAMS = ("BFS", "M3", "MRTS", "MWTS", "QFR", "QSS", "QTAX", "VIP")
EITS_FORBIDDEN = ("FTD", "HV", "MARTS", "MTIS", "RESCONST", "RESSALES")
# Inside the kept programs, the totals and topical aggregates that are FRED-MD/QD members or
# sums of them: retail and food services totals, total and durable manufacturing, capital and
# consumer goods, total wholesale, total and residential construction.
EITS_HEADLINES = {
    "MRTS": {"44X72", "44Y72", "44Z72", "44W72", "44000", "4400A", "4400C"},
    "MWTS": {"42"},
    "M3": {"MTM", "MXT", "MXD", "MTU", "MDM", "MNM", "CMS", "ITI", "CRP", "MVP", "TCG", "NDE", "NXA", "DEF",
           "COG", "CDG", "CNG", "DXT", "DXD", "ODG"},
    "VIP": {"XXXX", "00XX", "NRXX"},
    "QFR": {"MFG"},
}
EITS_SECTIONS = ("CATEGORIES", "DATA TYPES", "ERROR TYPES", "GEO LEVELS", "TIME PERIODS", "NOTES",
                 "DATA UPDATED ON", "DATA")
EITS_DERIVED = r"(?i)percent change|4 quarters ending|annual rate|spliced"
MONTHS = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
BPS = "https://www2.census.gov/econ/bps/Place/"
BPS_REGIONS = {"ne": "Northeast%20Region", "mw": "Midwest%20Region", "so": "South%20Region", "we": "West%20Region"}
BPS_COLUMNS = [f"{kind}_{size}" for kind in ("units", "value") for size in ("1", "2", "3_4", "5_plus")]
BPS_MIN_ACTIVE = MIN_OBS                                       # months with a permit, per channel


def eits_headline(program: str, category: str, geo: str) -> bool:
    """True for what is not collected: a program left out whole, a headline category of a kept
    one, the national total of the state tables."""
    if program not in EITS_PROGRAMS or category in EITS_HEADLINES.get(program, ()):
        return True
    return geo == "US" and (program == "QTAX" or (program == "BFS" and category == "TOTAL"))


def eits_sections(text: str):
    """The stacked sections of an indicator file -> {section name: rows as dictionaries}."""
    import csv
    found, name = {}, None
    for line in text.splitlines():
        if line.strip() in EITS_SECTIONS:
            name = line.strip()
            found[name] = []
        elif name and line.strip():
            found[name].append(line)
    return {name: list(csv.DictReader(lines)) for name, lines in found.items() if name not in ("NOTES", "DATA UPDATED ON")}


def eits_items(program: str, text: str):
    """One economic-indicator file -> ("M" or "Q", items): one item per category and
    geography, its data types as channels. Sampling errors, percent changes, moving sums and
    annual-rate copies are dropped; of an adjusted and an unadjusted version of a series the
    unadjusted one is kept; headline categories are left out (`eits_headline`)."""
    import pandas as pd
    s = eits_sections(text)
    code = lambda rows, idx, key: {r[idx]: r[key] for r in rows}
    cats, cat_desc = code(s["CATEGORIES"], "cat_idx", "cat_code"), code(s["CATEGORIES"], "cat_idx", "cat_desc")
    types, units = code(s["DATA TYPES"], "dt_idx", "dt_code"), code(s["DATA TYPES"], "dt_idx", "dt_unit")
    type_desc = code(s["DATA TYPES"], "dt_idx", "dt_desc")
    geos, periods = code(s["GEO LEVELS"], "geo_idx", "geo_code"), code(s["TIME PERIODS"], "per_idx", "per_name")
    rate = "Q" if next(iter(periods.values())).upper().startswith("Q") else "M"

    def step(label: str) -> int:
        head, year = label.strip().upper().split("-")
        return int(year) * 4 + int(head[1]) - 1 if rate == "Q" else int(year) * 12 + MONTHS[head]

    data = pd.DataFrame(s["DATA"])
    if "et_idx" in data:
        data = data[data["et_idx"].astype(str).str.strip() == "0"]
    data = data[data["dt_idx"].astype(str).str.strip() != "0"]
    derived = {i for i in types if re.search(EITS_DERIVED, type_desc[i])}
    derived_cats = {i for i in cats if re.search(EITS_DERIVED, cat_desc[i])}
    data = data[~data["dt_idx"].isin(derived) & ~data["cat_idx"].isin(derived_cats)]
    data = data.assign(cat=data["cat_idx"].map(cats), geo=data["geo_idx"].map(geos), kind=data["dt_idx"].map(types),
                       step=data["per_idx"].map({i: step(p) for i, p in periods.items()}),
                       adj=pd.to_numeric(data["is_adj"], errors="coerce").fillna(0).astype(int),
                       val=pd.to_numeric(data["val"], errors="coerce"))
    data = data[[not eits_headline(program, c, g) for c, g in zip(data["cat"], data["geo"])]]
    # the unadjusted version of each (category, geography, type) when there is one
    best = data.groupby(["cat", "geo", "kind"])["adj"].transform("min")
    data = data[data["adj"] == best]
    unit_of = {types[i]: units[i] for i in types}
    name_of = {types[i]: slug(type_desc[i]) for i in types}
    if len(set(name_of.values())) < len(name_of):              # two types under one description
        name_of = {code: slug(code) + "_" + name for code, name in name_of.items()}

    def items():
        for (cat, geo), g in data.groupby(["cat", "geo"], sort=True):
            wide = g.pivot_table(index="step", columns="kind", values="val", aggfunc="last").reset_index()
            wide["item"] = f"{program}_{cat}_{geo}"
            channels = [(k, name_of[k], unit_of[k], "") for k in sorted(c for c in wide.columns if c not in ("step", "item"))]
            yield from panel_items(wide, "item", channels, quarter_start if rate == "Q" else month_start)

    return rate, items()


def census_indicators(raw: Path, out: Path) -> None:
    """US Census economic indicators by industry, kind of business and state, without the headline releases."""
    subsets = {"M": "census_eits_M", "Q": "census_eits_Q"}
    if all(done(out, s) for s in subsets.values()):
        return
    paths = {raw / "census_eits" / f"{program}.zip": program for program in EITS_PROGRAMS}
    got = gather("census indicators", [(f"{CENSUS}econ_getzippedfile/?programCode={program}", path)
                                       for path, program in paths.items()])
    found = {"M": [], "Q": []}
    for path in got:
        with zipfile.ZipFile(path) as z:
            text = z.read(next(n for n in z.namelist() if n.endswith(".csv"))).decode("utf-8", "replace")
        rate, items = eits_items(paths[path], text)
        found[rate] += list(items)
    for rate, subset in subsets.items():
        if not done(out, subset):
            emit_items(out, subset, found[rate], rate, "economy", "US government work (public domain)",
                       "https://www.census.gov/econ_datasets/")


def bfs_weekly_items(frame, calendar):
    """Weekly business applications by state (Year, Week, State and four counts) with the
    table that dates each week (Sunday to Saturday) -> one item per state: all applications as
    the target, the three sub-counts alongside. The year-on-year changes are not kept."""
    import pandas as pd
    first = dict(zip(zip(calendar["Year"].astype(int), calendar["Week"].astype(int)),
                     (day_numbers(calendar["Start date"], "%m/%d/%Y") - SUNDAY) // 7))
    steps = [first.get(k) for k in zip(frame["Year"].astype(int), frame["Week"].astype(int))]
    if any(s is None for s in steps):
        raise ValueError("business formation weeks that the calendar table does not date")
    channels = [("BA_NSA", "applications", "", "target"), ("HBA_NSA", "applications_high_propensity", "", "past"),
                ("WBA_NSA", "applications_planned_wages", "", "past"), ("CBA_NSA", "applications_corporations", "", "past")]
    table = pd.DataFrame({c: pd.to_numeric(frame[c], errors="coerce") for c, *_ in channels})
    table["State"], table["step"] = frame["State"].astype(str).to_numpy(), steps
    return panel_items(table, "State", channels, week_start(SUNDAY))


def census_bfs_weekly(raw: Path, out: Path) -> None:
    """US Census: weekly business applications by state since 2006."""
    if done(out, "census_bfs_state_W"):
        return
    import pandas as pd
    base = CENSUS + "econ/bfs/csv/"
    states, calendar = gather("census bfs", [(base + "bfs_state_apps_weekly_nsa.csv", raw / "census_bfs" / "states.csv"),
                                             (base + "date_table.csv", raw / "census_bfs" / "date_table.csv")])
    emit_items(out, "census_bfs_state_W", bfs_weekly_items(pd.read_csv(states), pd.read_csv(calendar)), "W", "economy",
               "US government work (public domain)", "https://www.census.gov/econ/bfs/data/weekly.html")


def permit_rows(text: str, name: str):
    """One monthly place file of the Building Permits Survey -> a table (place, month step,
    units and value of the permits for buildings of 1, 2, 3-4 and 5 or more units). The
    identifying columns changed over the years; the first three and the last thirteen did
    not, and a comma inside a place name only lengthens the row. A place is a state, a survey
    id and a name: the ids were renumbered in the 1990s, and the same id then names another
    town."""
    import pandas as pd
    lines = [line for line in text.splitlines() if line.strip()]
    width = len(lines[1].split(","))
    year, month = int(name[2:4]), int(name[4:6])
    step = (1900 + year if year >= 70 else 2000 + year) * 12 + month - 1
    rows = []
    for line in lines[2:]:
        f = line.split(",")
        if len(f) < width or not f[0].strip().isdigit():
            continue
        plain = re.sub(r"\s+(town|city|village|borough|township|municipality)$", "",
                       ",".join(f[width - 13:len(f) - 12]).strip().lower())
        values = [float(v) if v.strip().isdigit() else np.nan for v in f[-12:]]
        rows.append((f"{f[1].strip()}_{f[2].strip()}_{slug(plain)}", step, *values[1::3], *values[2::3]))
    return pd.DataFrame(rows, columns=["place", "step"] + BPS_COLUMNS)


def permit_items(table):
    """Tables of `permit_rows` over all months -> one item per place on a monthly axis: housing
    units authorised by size of building (targets) and their construction value. A channel
    with fewer than BPS_MIN_ACTIVE months above zero is dropped, and a place left with none."""
    table = table.sort_values(["place", "step"], kind="stable").drop_duplicates(["place", "step"], keep="last")
    for place, g in table.groupby("place", sort=True):
        channels = [(c, c, "units" if c.startswith("units") else "USD", "target" if c.startswith("units") else "past")
                    for c in BPS_COLUMNS if int((g[c] > 0).sum()) >= BPS_MIN_ACTIVE]
        if channels:
            yield from panel_items(g, "place", channels, month_start)


def census_permits(raw: Path, out: Path) -> None:
    """US Census: housing units authorised by building permits and their value, by place and month since 1988."""
    if done(out, "census_permits_place_M"):
        return
    jobs = []
    for prefix, folder in BPS_REGIONS.items():
        listing = get(BPS + folder + "/").decode("utf-8", "replace")
        time.sleep(1)
        names = sorted(set(re.findall(rf'href="({prefix}\d{{4}}c\.txt)"', listing)))
        if not names:
            raise IOError(f"building permits: no monthly file listed under {folder}")
        jobs += [(f"{BPS}{folder}/{name}", raw / "census_bps" / name) for name in names]
    import pandas as pd
    tables = [permit_rows(path.read_text(encoding="latin-1"), path.name) for path in gather("building permits", jobs)]
    emit_items(out, "census_permits_place_M", permit_items(pd.concat(tables, ignore_index=True)), "M", "economy",
               "US government work (public domain)", "https://www2.census.gov/econ/bps/Place/")


# ---------------------------------------------------------------- UK Office for National Statistics
ONS = "https://www.ons.gov.uk/file?uri="
ONS_PAUSE = 20.0                # the site answered 429 to one request a second (2026-11-29)
# The time-series datasets of the site (search API, landing pages that carry a dataset id),
# each one CSV at <page>/current/<id>.csv. Not listed: OTT, overseas travel and tourism (the
# tourism arrivals of fev-bench), and `pop`, yearly.
ONS_DATASETS = (
    ("AM", "/businessindustryandtrade/changestobusiness/mergersandacquisitions/datasets/mergersandacquisitionsuk"),
    ("MQ10", "/businessindustryandtrade/internationaltrade/datasets/uktradeingoodsbyclassificationofproductbyactivity"),
    ("TOPSI", "/businessindustryandtrade/manufacturingandproductionindustry/datasets/"
              "turnoverandordersintheproductionandservicesindustriesdataset"),
    ("DRSI", "/businessindustryandtrade/retailindustry/datasets/retailsales"),
    ("DIOP", "/economy/economicoutputandproductivity/output/datasets/indexofproduction"),
    ("IOS1", "/economy/economicoutputandproductivity/output/datasets/indexofservices"),
    ("EDP1", "/economy/governmentpublicsectorandtaxes/publicsectorfinance/datasets/"
             "maastrichtsupplementarytablesedp1timeseriesdataset"),
    ("EDP", "/economy/governmentpublicsectorandtaxes/publicsectorfinance/datasets/maastrichtsupplementarytablestimeseries"),
    ("PUSF", "/economy/governmentpublicsectorandtaxes/publicsectorfinance/datasets/publicsectorfinances"),
    ("EDP2", "/economy/governmentpublicsectorandtaxes/publicspending/datasets/maastrichtsupplementarytablesedp2timeseries"),
    ("EDP3", "/economy/governmentpublicsectorandtaxes/publicspending/datasets/maastrictsupplementarytabe"),
    ("EDP4", "/economy/governmentpublicsectorandtaxes/publicspending/datasets/"
             "maastrictsupplementarytablesedp4timeseriesdataset"),
    ("BERD", "/economy/governmentpublicsectorandtaxes/researchanddevelopmentexpenditure/datasets/"
             "businessenterpriseresearchanddevelopmenttimeseriesspreadsheet"),
    ("GERD", "/economy/governmentpublicsectorandtaxes/researchanddevelopmentexpenditure/datasets/"
             "governmentexpenditureonresearchanddevelopment"),
    ("BB", "/economy/grossdomesticproductgdp/datasets/bluebook"),
    ("CXNV", "/economy/grossdomesticproductgdp/datasets/businessinvestment"),
    ("MGDP", "/economy/grossdomesticproductgdp/datasets/gdpmonthlyestimateuktimeseriesdataset"),
    ("PGDP", "/economy/grossdomesticproductgdp/datasets/preliminaryestimateofgdp"),
    ("QNA", "/economy/grossdomesticproductgdp/datasets/quarterlynationalaccounts"),
    ("PN2", "/economy/grossdomesticproductgdp/datasets/secondestimateofgdp"),
    ("UKEA", "/economy/grossdomesticproductgdp/datasets/unitedkingdomeconomicaccounts"),
    ("WGDP", "/economy/grossvalueaddedgva/datasets/grossvalueaddedindustryweightstimeseriesdataset"),
    ("MM19", "/economy/inflationandpriceindices/datasets/aerospaceandelectronicscostindices"),
    ("MM23", "/economy/inflationandpriceindices/datasets/consumerpriceindices"),
    ("MM22", "/economy/inflationandpriceindices/datasets/producerpriceindex"),
    ("PPI", "/economy/inflationandpriceindices/datasets/producerpriceindexstatisticalbulletindataset"),
    ("SPPI", "/economy/inflationandpriceindices/datasets/serviceproducerpriceindices"),
    ("MQ5", "/economy/investmentspensionsandtrusts/datasets/investmentbyinsurancecompaniespensionfundsandtrusts"),
    ("SRS", "/economy/investmentspensionsandtrusts/datasets/shareownership"),
    ("PNBP", "/economy/nationalaccounts/balanceofpayments/datasets/balanceofpayments"),
    ("PB", "/economy/nationalaccounts/balanceofpayments/datasets/pinkbook"),
    ("MRET", "/economy/nationalaccounts/balanceofpayments/datasets/tradeingoodsmretsallbopeu2013timeseriesspreadsheet"),
    ("CT", "/economy/nationalaccounts/satelliteaccounts/datasets/consumertrends"),
    ("CAPSTK", "/economy/nationalaccounts/uksectoraccounts/datasets/capitalstock"),
    ("NBS", "/economy/nationalaccounts/uksectoraccounts/datasets/nationalbalancesheet"),
    ("PROF", "/economy/nationalaccounts/uksectoraccounts/datasets/profitabilityofukcompanies"),
    ("EMP", "/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/averageweeklyearnings"),
    ("LMS", "/employmentandlabourmarket/peopleinwork/employmentandemployeetypes/datasets/labourmarketstatistics"),
    ("PRDY", "/employmentandlabourmarket/peopleinwork/labourproductivity/datasets/labourproductivity"),
    ("RPRD", "/employmentandlabourmarket/peopleinwork/labourproductivity/datasets/regionalproductivitytimeseries"),
    ("UCST", "/employmentandlabourmarket/peopleinwork/labourproductivity/datasets/unitlabourcostandunitwagecosttimeseries"),
    ("PSE", "/employmentandlabourmarket/peopleinwork/publicsectorpersonnel/datasets/publicsectoremploymenttimeseriesdataset"),
    ("UNEM", "/employmentandlabourmarket/peoplenotinwork/unemployment/datasets/claimantcountandvacanciesdataset"),
)
# Series left out by their title: the British variables of the GVAR set (domestic product,
# the all-items price indices, exchange and interest rates, share prices), tourism, and the
# restatements of another series of the same file as a growth rate.
ONS_LEFT_OUT = (r"(?i)^gross domestic product|\bgdp\b|all items|exchange rate|sterling|interest rate|bank rate|yield"
                r"|share price|ftse|overseas (visit|resident)|visits to the uk|tourism")
ONS_DERIVED = (r"(?i)%\s*change|percent(age)? change|growth|annual rate|monthly rate|year to date|on prev|on same"
               r"|revision|contribution|rolling 3m")
ONS_HEADLINES = {"ABMI", "YBHA", "IHYQ", "IHYR", "D7BT", "D7G7", "L522", "L55O", "CHAW", "CZBH"}


def ons_left_out(cdid: str, title: str) -> bool:
    return cdid.strip().upper() in ONS_HEADLINES or bool(re.search(ONS_LEFT_OUT, title) or re.search(ONS_DERIVED, title))


def ons_series(rows):
    """Rows of one time-series dataset (a column per series under the header rows Title, CDID,
    Unit..., then one row per year, quarter "1988 Q1" or month "1988 JAN") -> {"M": [...],
    "Q": [...]} of (CDID, start, values): each series at its finest rate, from its first to
    its last observation. Yearly rows are not kept; `ons_left_out` drops by title."""
    head = {row[0].strip(): row for row in rows[:12] if row and not re.match(r"\d{4}", row[0])}
    titles, cdids = head["Title"], head["CDID"]
    columns = [j for j in range(1, len(cdids)) if cdids[j].strip() and not ons_left_out(cdids[j], titles[j])]
    found, taken = {"M": [], "Q": []}, set()
    for rate, pattern, first in (("M", r"(\d{4}) ([A-Z]{3})$", month_start), ("Q", r"(\d{4}) Q([1-4])$", quarter_start)):
        dated = [(re.match(pattern, row[0].strip().upper()), row) for row in rows if row]
        dated = [(m, row) for m, row in dated if m and (rate == "Q" or m.group(2) in MONTHS)]
        if not dated:
            continue
        steps = np.array([int(m.group(1)) * (12 if rate == "M" else 4)
                          + (MONTHS[m.group(2)] if rate == "M" else int(m.group(2)) - 1) for m, _ in dated])
        for j in columns:
            if j in taken:
                continue
            cells = [row[j].strip() if j < len(row) else "" for _, row in dated]
            values = np.array([float(c) if re.fullmatch(r"-?\d+(\.\d+)?", c) else np.nan for c in cells], dtype=np.float32)
            seen = np.flatnonzero(np.isfinite(values))
            if not len(seen):
                continue
            taken.add(j)
            at = steps[seen] - steps[seen].min()
            x = np.full(int(at.max()) + 1, np.nan, dtype=np.float32)
            x[at] = values[seen]
            found[rate].append((cdids[j].strip().upper(), first(int(steps[seen].min())), x))
    return found


def uk_ons(raw: Path, out: Path) -> None:
    """UK ONS: the time-series datasets of the site, each series at its finest rate (monthly or quarterly)."""
    import csv
    subsets = {"M": "uk_ons_timeseries_M", "Q": "uk_ons_timeseries_Q"}
    if all(done(out, s) for s in subsets.values()):
        return
    jobs = [(f"{ONS}{page}/current/{ident.lower()}.csv", raw / "uk_ons" / f"{ident.lower()}.csv") for ident, page in ONS_DATASETS]
    found, seen = {"M": [], "Q": []}, set()
    for path in gather("uk ons", jobs, pause=ONS_PAUSE):
        with path.open(encoding="utf-8", errors="replace", newline="") as f:
            series = ons_series(list(csv.reader(f)))
        for rate, part in series.items():
            for cdid, start, x in part:
                if cdid not in seen:                            # a series sits in several datasets
                    seen.add(cdid)
                    found[rate].append((cdid, start, x))
    for rate, subset in subsets.items():
        if not done(out, subset):
            kept = distinct_named(found[rate])
            emit_items(out, subset, ({"id": c, "start": s, "channels": [("", x, "", "")]} for c, s, x in kept), rate,
                       "official statistics", "Open Government Licence v3.0", "https://www.ons.gov.uk/timeseriestool")


# ---------------------------------------------------------------- CFTC
CFTC = "https://www.cftc.gov/"
COT_REPORTS = {                                  # report -> (multi-year file, yearly pattern)
    "legacy": ("deacot1986_2016.zip", r"deacot(\d{4})\.zip"),
    "disaggregated": ("fut_disagg_txt_hist_2006_2016.zip", r"fut_disagg_txt_(\d{4})\.zip"),
    "financial": ("fin_fut_txt_2006_2016.zip", r"fut_fin_txt_(\d{4})\.zip"),
}
COT_COMBINED_UNTIL = 2016
COT_WEEKLY_FROM = "1992-10-01"                   # twice a month before
COT_CHANNELS = {
    "legacy": (("open_interest_all", "open_interest"),
               ("noncommercial_positions_long_all", "noncommercial_long"),
               ("noncommercial_positions_short_all", "noncommercial_short"),
               ("noncommercial_positions_spreading_all", "noncommercial_spreading"),
               ("commercial_positions_long_all", "commercial_long"),
               ("commercial_positions_short_all", "commercial_short"),
               ("nonreportable_positions_long_all", "nonreportable_long"),
               ("nonreportable_positions_short_all", "nonreportable_short")),
    "disaggregated": tuple((f"{stem}_positions_{side}_all", f"{name}_{side}")
                           for stem, name in (("prod_merc", "producer"), ("swap", "swap_dealer"),
                                              ("m_money", "managed_money"), ("other_rept", "other_reportable"))
                           for side in ("long", "short", "spread") if (stem, side) != ("prod_merc", "spread")),
    "financial": tuple((f"{stem}_positions_{side}_all", f"{name}_{side}")
                       for stem, name in (("dealer", "dealer"), ("asset_mgr", "asset_manager"),
                                          ("lev_money", "leveraged_funds"), ("other_rept", "other_financial"))
                       for side in ("long", "short", "spread")),
}


def cot_table(frame, report: str):
    """One Commitments of Traders file (its columns are named with spaces in the legacy
    report, with underscores in the others, and the date is written three ways: the YYMMDD
    column is the one read) -> rows (market code, week step, the positions of the report), from
    the first weekly report on. Positions are those of a Tuesday, of the Monday or Wednesday
    when Tuesday is a holiday, and three times of a Friday: a week runs from Friday to Thursday,
    which puts every report in its own week but the extra Friday ones."""
    import pandas as pd
    frame = frame.rename(columns={c: slug(c) for c in frame.columns})
    stamp = pd.to_numeric(frame["as_of_date_in_form_yymmdd"], errors="coerce")
    frame, stamp = frame[stamp.notna().to_numpy()], stamp.dropna().astype(int).to_numpy()
    year = stamp // 10000
    year = np.where(year >= 70, 1900 + year, 2000 + year)
    days = day_numbers((year * 10000 + stamp % 10000).astype(str), "%Y%m%d")
    table = pd.DataFrame({"market": frame["cftc_contract_market_code"].astype(str).str.strip().to_numpy(),
                          "step": (days - FRIDAY) // 7, "day": days})
    for column, name in COT_CHANNELS[report]:
        table[name] = pd.to_numeric(frame[column], errors="coerce").to_numpy()
    return table[days >= day_numbers([COT_WEEKLY_FROM])[0]]


def cot_items(tables):
    """{report: rows of `cot_table`} -> one item per futures market on a weekly axis dated by
    its Tuesdays (of two reports in one week the later one stays): open interest and the
    long, short and spreading positions of each class of traders, in the
    breakdowns the Commission publishes (the legacy one for every market; the disaggregated
    one for commodities and the financial one for the others, from 2006)."""
    keys, merged, channels = ["market", "step"], None, []
    for report in COT_REPORTS:
        if report not in tables:
            continue
        part = tables[report].sort_values("day", kind="stable").drop_duplicates(keys, keep="last").drop(columns="day")
        channels += [(name, name, "contracts", "") for _, name in COT_CHANNELS[report]]
        merged = part if merged is None else merged.merge(part, on=keys, how="outer")
    return panel_items(merged, "market", channels, week_start(TUESDAY), name=lambda k: f"market_{k}")


def cftc(raw: Path, out: Path) -> None:
    """CFTC Commitments of Traders, futures only: weekly open interest and positions by trader class since 1992-10."""
    if done(out, "cftc_cot_W"):
        return
    import pandas as pd
    listing = get(CFTC + "MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm").decode("utf-8", "replace")
    listed = set(re.findall(r"/files/dea/history/([A-Za-z0-9_]+\.zip)", listing))
    tables = {}
    for report, (combined, pattern) in COT_REPORTS.items():
        yearly = sorted(n for n in listed if (m := re.fullmatch(pattern, n)) and int(m.group(1)) > COT_COMBINED_UNTIL)
        got = gather(f"cftc {report}", [(f"{CFTC}files/dea/history/{n}", raw / "cftc" / n) for n in [combined] + yearly])
        parts = []
        for path in got:
            with zipfile.ZipFile(path) as z:
                frame = pd.read_csv(z.open(z.namelist()[0]), low_memory=False, na_values=["."], skipinitialspace=True,
                                    dtype={"CFTC Contract Market Code": str, "CFTC_Contract_Market_Code": str})
            parts.append(cot_table(frame, report))
        tables[report] = pd.concat(parts, ignore_index=True)
    emit_items(out, "cftc_cot_W", cot_items(tables), "W", "finance", "Public domain (CFTC)",
               "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm")


# ---------------------------------------------------------------- UK police recorded crime
POLICE = "https://data.police.uk/data/archive/"
POLICE_EVERY = 36                                # months held by one archive


def police_archives(listed):
    """Names of the monthly archives ("2019-12") -> the fewest that cover every month: an
    archive holds the 36 months up to its own, so the last one, every 36th before it, and the
    first one."""
    listed = sorted(listed)
    return sorted(set(listed[::-1][::POLICE_EVERY]) | {listed[0]})


def crime_counts(frame, force: str):
    """Rows of one street-level file (one crime per row) -> the counts per month and crime
    type of the force, and the counts per local authority (the name of the small area without
    its code), month and crime type, with the force that recorded them."""
    month, kind = frame["Month"].astype(str), frame["Crime type"].astype(str)
    by_force = {(force, m, k): int(n) for (m, k), n in frame.groupby([month, kind]).size().items()}
    if "LSOA name" not in frame:                               # a file older than the small-area columns
        return by_force, {}
    located = frame["LSOA name"].notna()
    district = frame.loc[located, "LSOA name"].astype(str).str.replace(r"\s\d{3}[A-Z]$", "", regex=True)
    sizes = frame[located].groupby([district, month[located], kind[located]]).size()
    return by_force, {(d, m, k, force): int(n) for (d, m, k), n in sizes.items()}


def district_counts(districts, reported):
    """{(district, month, type, force): count} and the (force, month) files read -> the counts
    per (district, month, type) over all forces, and the (district, month) to trust: those in
    which the force that records most of the district's crimes reported (a force that stops
    supplying data would otherwise read as a district without crime)."""
    totals, counts = {}, {}
    for (district, month, kind, force), n in districts.items():
        totals[(district, force)] = totals.get((district, force), 0) + n
        counts[(district, month, kind)] = counts.get((district, month, kind), 0) + n
    main = {}
    for (district, force), n in sorted(totals.items()):
        if n > main.get(district, ("", -1))[1]:
            main[district] = (force, n)
    months = {}
    for force, month in reported:
        months.setdefault(force, []).append(month)
    return counts, {(district, month) for district, (force, _) in main.items() for month in months.get(force, ())}


def crime_items(counts, reported):
    """{(area, "YYYY-MM", crime type): count} and the set of (area, "YYYY-MM") in which the
    area reported at all -> one item per area on a monthly axis, the crime types as channels.
    A type nobody recorded that month did not exist then (the categories changed over the
    years): a hole. A type the area did not record in a month it reported: zero. A month
    the area did not report: a hole, whatever was counted there."""
    month_step = lambda m: int(m[:4]) * 12 + int(m[5:7]) - 1
    kinds = sorted({k for _, _, k in counts})
    existed = {(month_step(m), k) for _, m, k in counts}
    by_area, months = {}, {}
    for (area, m, kind), n in counts.items():
        by_area.setdefault(area, {})[(month_step(m), kind)] = n
    for area, m in reported:
        months.setdefault(area, []).append(month_step(m))
    for area in sorted(months):
        steps, mine = sorted(months[area]), by_area.get(area, {})
        channels = []
        for kind in kinds:
            x = np.full(steps[-1] - steps[0] + 1, np.nan, dtype=np.float32)
            for step in steps:
                if (step, kind) in existed:
                    x[step - steps[0]] = mine.get((step, kind), 0)
            channels.append((slug(kind), x, "crimes", "target"))
        yield {"id": slug(area), "start": month_start(steps[0]), "channels": channels}


def uk_crime(raw: Path, out: Path) -> None:
    """data.police.uk: crimes recorded per month and type, by police force and by local authority, since 2010-12."""
    subsets = ("uk_crime_force_M", "uk_crime_district_M")
    if all(done(out, s) for s in subsets):
        return
    import pandas as pd
    listing = get(POLICE).decode("utf-8", "replace")
    names = police_archives(set(re.findall(r"/data/archive/(\d{4}-\d{2})\.zip", listing)))
    got = gather("uk crime", [(f"{POLICE}{n}.zip", raw / "uk_police" / f"{n}.zip") for n in names], timeout=3600)
    forces, districts, reported, read = {}, {}, set(), set()
    for path in sorted(got, reverse=True):                     # a month is read from the latest archive that has it
        with zipfile.ZipFile(path) as z:
            members = sorted(n for n in z.namelist() if n.endswith("-street.csv"))
            months = {n.rsplit("/", 1)[-1][:7] for n in members} - read
            for member in members:
                name = member.rsplit("/", 1)[-1]
                if name[:7] not in months:
                    continue
                force = name[8:-len("-street.csv")]
                frame = pd.read_csv(z.open(member), usecols=lambda c: c in ("LSOA name", "Crime type"), dtype=str)
                by_force, by_district = crime_counts(frame.assign(Month=name[:7]), force)
                forces.update(by_force)
                for key, n in by_district.items():
                    districts[key] = districts.get(key, 0) + n
                reported.add((force, name[:7]))
            read |= months
    print(f"uk crime: months {min(read)} to {max(read)}, {len({f for f, _ in reported})} forces", flush=True)
    licence, origin = "Open Government Licence v3.0", "https://data.police.uk/data/archive/"
    if not done(out, subsets[0]):
        emit_items(out, subsets[0], crime_items(forces, reported), "M", "society", licence, origin)
    if not done(out, subsets[1]):
        emit_items(out, subsets[1], crime_items(*district_counts(districts, reported)), "M", "society", licence, origin)


# ---------------------------------------------------------------- OpenDengue
OPENDENGUE = "https://raw.githubusercontent.com/OpenDengue/master-repo/main/data/releases/V1.3/Temporal_extract_V1_3.zip"


def dengue_items(frame, resolution: str):
    """Records of the temporal extract (a place, a period, a count) at one resolution ("Week"
    or "Month") -> one item per place: its dengue cases on a weekly axis (weeks from Sunday,
    as the source dates them) or a monthly one. Two records of a place on one step (a week
    cut in two at the turn of a year) are summed."""
    import pandas as pd
    frame = frame[frame["T_res"] == resolution]
    stamp = frame["calendar_start_date"].astype(str)
    if resolution == "Week":
        step, first = (day_numbers(stamp, "%Y-%m-%d") - SUNDAY) // 7, week_start(SUNDAY)
    else:
        step = (stamp.str.slice(0, 4).astype(int) * 12 + stamp.str.slice(5, 7).astype(int) - 1).to_numpy()
        first = month_start
    table = pd.DataFrame({"place": frame["full_name"].astype(str).to_numpy(), "step": step,
                          "cases": pd.to_numeric(frame["dengue_total"], errors="coerce").to_numpy()})
    table = table.dropna(subset=["cases"]).groupby(["place", "step"], as_index=False)["cases"].sum()
    return panel_items(table, "place", [("cases", "dengue_cases", "cases", "target")], first, name=slug)


def opendengue(raw: Path, out: Path) -> None:
    """OpenDengue: reported dengue cases by country, province or municipality, weekly and monthly."""
    subsets = {"Week": "opendengue_W", "Month": "opendengue_M"}
    if all(done(out, s) for s in subsets.values()):
        return
    import pandas as pd
    path = polite(OPENDENGUE, raw / "opendengue" / "Temporal_extract_V1_3.zip")
    with zipfile.ZipFile(path) as z:
        frame = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), low_memory=False,
                            usecols=["full_name", "calendar_start_date", "dengue_total", "T_res"])
    for resolution, subset in subsets.items():
        if not done(out, subset):
            emit_items(out, subset, dengue_items(frame, resolution), subset[-1], "health", "CC-BY-4.0",
                       "https://opendengue.org/data.html")


# ---------------------------------------------------------------- UCI Online Retail II
RETAIL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXCEL_EPOCH = -25569                             # day number of 1899-12-30, the zero of Excel dates


def xlsx_columns(book, wanted):
    """The columns `wanted` (named by the first row) of every sheet of a workbook, in sheet
    order, read from its XML without a spreadsheet library: {name: [cell text or None]} per
    sheet."""
    import xml.etree.ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(book) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(t.text or "" for t in si.iter(ns + "t"))
                       for si in ET.parse(z.open("xl/sharedStrings.xml")).getroot()]
        sheets = sorted((n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                        key=lambda n: int(re.search(r"\d+", n.rsplit("/", 1)[1]).group()))
        for sheet in sheets:
            header, columns = None, {name: [] for name in wanted}
            for _, row in ET.iterparse(z.open(sheet)):
                if row.tag != ns + "row":
                    continue
                cells = {}
                for c in row:
                    v = c.find(ns + "v")
                    if v is not None and v.text is not None:
                        cells[c.get("r").rstrip("0123456789")] = strings[int(v.text)] if c.get("t") == "s" else v.text
                if header is None:
                    header = {name.strip(): letter for letter, name in cells.items()}
                    missing = [name for name in wanted if name not in header]
                    if missing:
                        raise KeyError(f"{sheet}: no column {missing} among {sorted(header)}")
                else:
                    for name in wanted:
                        columns[name].append(cells.get(header[name]))
                row.clear()
            yield columns


def retail_items(sheets):
    """Invoice lines of the yearly sheets (StockCode, Quantity, InvoiceDate as an Excel day
    number, Price) -> one item per product on a daily axis: units sold (target; zero on a day
    of its span without a sale) and the mean unit price paid that day (known up to now; a hole
    on a day without a sale). The first days of the second sheet repeat the last days of the
    first: they are read once. Returns, postage, fees and samples (a negative quantity, a code
    that is not five digits and letters, a price of zero) are left out."""
    import pandas as pd
    parts, until = [], None
    for sheet in sheets:
        part = pd.DataFrame({"code": pd.Series(sheet["StockCode"], dtype="object").astype(str).str.strip().str.upper(),
                             "quantity": pd.to_numeric(pd.Series(sheet["Quantity"], dtype="object"), errors="coerce"),
                             "price": pd.to_numeric(pd.Series(sheet["Price"], dtype="object"), errors="coerce"),
                             "day": np.floor(pd.to_numeric(pd.Series(sheet["InvoiceDate"], dtype="object"), errors="coerce"))})
        part = part.dropna()
        if until is not None:
            part = part[part["day"] > until]
        if len(part):
            until = part["day"].max()
        parts.append(part)
    lines = pd.concat(parts, ignore_index=True)
    lines = lines[lines["code"].str.fullmatch(r"\d{5}[A-Z]*") & (lines["quantity"] > 0) & (lines["price"] > 0)]
    lines = lines.assign(step=lines["day"].astype(np.int64) + EXCEL_EPOCH, paid=lines["quantity"] * lines["price"])
    daily = lines.groupby(["code", "step"], as_index=False)[["quantity", "paid"]].sum()
    daily["price"] = daily["paid"] / daily["quantity"]
    channels = [("quantity", "units_sold", "units", "target"), ("price", "unit_price", "GBP", "past")]
    for item in panel_items(daily, "code", channels, lambda step: step * DAY, name=lambda k: f"product_{k}"):
        sold = item["channels"][0][1]
        sold[np.isnan(sold)] = 0.0
        yield item


def online_retail(raw: Path, out: Path) -> None:
    """UCI Online Retail II: daily units sold per product of a UK online retailer over two years, with the price paid."""
    if done(out, "uci_online_retail_D"):
        return
    import io
    path = polite(RETAIL, raw / "uci" / "online_retail_ii.zip")
    with zipfile.ZipFile(path) as z:
        book = io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(".xlsx"))))
    sheets = xlsx_columns(book, ("StockCode", "Quantity", "InvoiceDate", "Price"))
    emit_items(out, "uci_online_retail_D", retail_items(sheets), "D", "retail", "CC-BY-4.0",
               "https://archive.ics.uci.edu/dataset/502/online+retail+ii")


FETCHERS = {f.__name__: f for f in (rki, odisse, cdc_respiratory, delphi, statcan, census_indicators,
                                    census_bfs_weekly, census_permits, uk_ons, cftc, uk_crime, opendengue,
                                    online_retail)}
