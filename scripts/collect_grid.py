"""
Collectors of the fourth batch, grid operators: the load of a country, a region or a zone
with the forecast its operator published and the weather that drives it, generation by
source, generating units with their declared schedule, reservoirs with their inflows.
France (RTE éCO2mix and its ODRÉ companions), Great Britain (NESO, Elexon), Denmark
(Energinet), Brazil (ONS), Australia (AEMO), New Zealand (EMI). Licences and
transformations: docs/DATA_d.md.

Overlaps with the test benchmarks, left out here in code: the day-ahead and same-day load
forecasts of RTE before 2017 (epf_fr), every price of Energinet (epf_np, epf_de), every
AEMO regional series before April 2015 (australian_electricity_demand, held already).
Nothing here comes from ENTSO-E, ERCOT, ISO New England or GEFCom.
"""

import re
import time
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, seconds

# ---------------------------------------------------------------- shared: clocks and axes
NO_STAMP = np.iinfo(np.int64).min        # what a missing stamp becomes in seconds


def utc_seconds(col) -> np.ndarray:
    """A column of stamps (strings, naive or zoned datetimes; naive ones are UTC) -> int64
    seconds since 1970, whatever unit the frame stores; NO_STAMP where there is none."""
    import pandas as pd
    said = pd.Series(col).reset_index(drop=True)
    try:
        stamps = pd.to_datetime(said, utc=True)
    except ValueError:      # one column written several ways ("2019-12-2" among full ISO stamps): each on its own
        stamps = pd.to_datetime(said, utc=True, format="mixed", yearfirst=True)
    return stamps.dt.tz_localize(None).astype("datetime64[s]").astype("int64").to_numpy()


def local_period_seconds(dates, periods, zone: str, minutes: int = 30) -> np.ndarray:
    """Settlement periods of a local trading day -> int64 seconds (UTC) of their first
    instant. Period 1 starts at local midnight and the others follow in elapsed time, so a
    day of 46 or 50 periods (clock change) stays contiguous with its neighbours."""
    import pandas as pd
    days = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    if days.dt.tz is not None:
        days = days.dt.tz_localize(None)
    midnight = days.dt.normalize().dt.tz_localize(zone).dt.tz_convert("UTC").dt.tz_localize(None)
    base = midnight.astype("datetime64[s]").astype("int64").to_numpy()
    return base + (np.asarray(periods, dtype=np.int64) - 1) * minutes * 60


def on_axis(when: np.ndarray, columns: dict, step: int, start: int = None, end: int = None):
    """Rows stamped `when` (seconds) -> (start, {name: values [T]}) on a regular axis of
    `step` seconds from the first to the last stamp (or [start, end]); a stamp off the axis
    is dropped, a missing step is NaN, a stamp given twice keeps its last finite value."""
    when = np.asarray(when, dtype=np.int64)
    real = when != NO_STAMP
    start = int(when[real].min()) if start is None else int(start)
    end = int(when[real].max()) if end is None else int(end)
    n = (end - start) // step + 1
    at = np.where(real, (when - start) // step, -1)
    ok = real & ((when - start) % step == 0) & (at >= 0) & (at < n)
    grid = {}
    for name, values in columns.items():
        values = np.asarray(values, dtype=np.float32)
        x = np.full(n, np.nan, dtype=np.float32)
        fill = ok & np.isfinite(values)
        x[at[fill]] = values[fill]
        grid[name] = x
    return start, grid


def held_over_days(day_seconds: np.ndarray, values: np.ndarray, start: int, n: int, step: int,
                   zone: str) -> np.ndarray:
    """A daily value (stamped by the UTC seconds of its calendar date) repeated over every
    step of that local day, on the axis (start, n, step)."""
    import pandas as pd
    steps = pd.to_datetime(start + step * np.arange(n, dtype=np.int64), unit="s", utc=True)
    local_day = steps.tz_convert(zone).tz_localize(None).normalize()
    wanted = local_day.as_unit("s").asi8
    order = np.argsort(day_seconds)
    days, values = np.asarray(day_seconds)[order], np.asarray(values, dtype=np.float32)[order]
    at = np.clip(np.searchsorted(days, wanted), 0, max(len(days) - 1, 0))
    out = np.full(n, np.nan, dtype=np.float32)
    if len(days):
        found = days[at] == wanted
        out[found] = values[at[found]]
    return out


def held_before(stamps: np.ndarray, values: np.ndarray, start: int, n: int, step: int,
                span: int) -> np.ndarray:
    """A value stamped at the end of the `span` seconds it covers, repeated over the steps
    inside that span, on the axis (start, n, step). A step no value covers stays NaN."""
    order = np.argsort(stamps)
    stamps, values = np.asarray(stamps, dtype=np.int64)[order], np.asarray(values, dtype=np.float32)[order]
    ends = start + step * (np.arange(n, dtype=np.int64) + 1)          # end of each step
    at = np.clip(np.searchsorted(stamps, ends, side="left"), 0, max(len(stamps) - 1, 0))
    out = np.full(n, np.nan, dtype=np.float32)
    if len(stamps):
        found = (stamps[at] >= ends) & (stamps[at] - ends < span)
        out[found] = values[at[found]]
    return out


def numeric(frame, columns):
    """The named columns as float32 arrays ('ND', '-' and other text become NaN); a column
    the frame does not have is skipped."""
    import pandas as pd
    return {c: pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=np.float32)
            for c in columns if c in frame.columns}


def said_once(col, convert) -> np.ndarray:
    """`convert` applied to the distinct values of a column and spread back over its rows
    (millions of rows carry a few thousand stamps); a missing value gives NO_STAMP."""
    import pandas as pd
    col = pd.Series(col).reset_index(drop=True)
    if isinstance(col.dtype, pd.CategoricalDtype):
        codes, said = col.cat.codes.to_numpy(), col.cat.categories
    else:
        codes, said = pd.factorize(col.to_numpy(dtype=object))
    known = np.asarray(convert(pd.Series(said).astype(str)), dtype=np.int64)
    return np.where(codes >= 0, known[np.maximum(codes, 0)] if len(known) else NO_STAMP, NO_STAMP)


class Scatter:
    """Long rows (key, stamp, value) read file after file -> one float32 array per key on
    one regular axis from `start` to `end` (seconds). The array of a key begins at the first
    step it was given (`first[key]`, counted from `start`) and runs to the end of the axis,
    NaN where nothing was said. A stamp off the axis or outside it is dropped; a row said
    twice keeps its last finite value."""

    def __init__(self, start: int, end: int, step: int):
        self.start, self.step = int(start), int(step)
        self.n = (int(end) - self.start) // self.step + 1
        self.rows, self.first = {}, {}

    def add(self, keys, when, values) -> None:
        import pandas as pd
        when, values = np.asarray(when, dtype=np.int64), np.asarray(values, dtype=np.float32)
        at = (when - self.start) // self.step
        ok = ((when - self.start) % self.step == 0) & (at >= 0) & (at < self.n) & np.isfinite(values)
        codes, names = pd.factorize(np.asarray(keys, dtype=object)[ok])
        at, values = at[ok][codes >= 0], values[ok][codes >= 0]
        codes = codes[codes >= 0]
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(len(names) + 1))
        for k, name in enumerate(names):
            rows = order[bounds[k]:bounds[k + 1]]
            lo = int(at[rows].min())
            if name not in self.rows:
                self.rows[name], self.first[name] = np.full(self.n - lo, np.nan, dtype=np.float32), lo
            elif lo < self.first[name]:             # a file out of order: the array grows backwards
                pad = np.full(self.first[name] - lo, np.nan, dtype=np.float32)
                self.rows[name], self.first[name] = np.concatenate([pad, self.rows[name]]), lo
            self.rows[name][at[rows] - self.first[name]] = values[rows]

    def take(self, name):
        """(first step, values) of a key, which the scatter then forgets (its memory is freed
        as the items are written)."""
        return self.first.pop(name), self.rows.pop(name)


def item_of(name: str, start: int, step: int, parts):
    """An item from channels that begin at different steps of one axis: parts = [(channel,
    first step, values, unit, role)] -> the item on the steps between its first and its last
    observation, or None when nothing was observed."""
    spans = []
    for _, first, x, _, _ in parts:
        seen = np.flatnonzero(np.isfinite(x))
        if len(seen):
            spans.append((first + int(seen[0]), first + int(seen[-1]) + 1))
    if not spans:
        return None
    lo, hi = min(a for a, _ in spans), max(b for _, b in spans)
    channels = []
    for channel, first, x, unit, role in parts:
        out = np.full(hi - lo, np.nan, dtype=np.float32)
        a, b = max(first, lo), min(first + len(x), hi)
        if b > a:
            out[a - lo:b - lo] = x[a - first:b - first]
        channels.append((channel, out, unit, role))
    return {"id": name, "start": start + lo * step, "channels": channels}


def parquet(path, columns=None):
    """A Parquet file, or the columns named that it has (the files of one source do not all
    have the same)."""
    import pandas as pd
    import pyarrow.parquet as pq
    if columns is not None:
        have = set(pq.read_schema(path).names)
        columns = [c for c in columns if c in have]
    return pd.read_parquet(path, columns=columns)


def fetch_all(urls: dict, folder: Path, what: str, timeout: float = 1800) -> dict:
    """{file name: url} -> {file name: path} of the files that came, in the order of their
    names. Says how many were asked and how many came; a fifth missing is an error."""
    paths, failures = {}, []
    for name in sorted(urls):
        try:
            paths[name] = fetch(urls[name], folder / name, timeout=timeout)
        except Exception as e:
            failures.append((name, repr(e)))
    print(f"{what}: {len(paths)} of {len(urls)} files", flush=True)
    if not urls or len(failures) > 0.2 * len(urls):
        raise IOError(f"{what}: {len(failures)} of {len(urls)} files missing" + (f", first: {failures[0]}" if failures else ""))
    return paths


# ---------------------------------------------------------------- France: RTE éCO2mix, ODRÉ
ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
ODRE_ORIGIN = "https://odre.opendatasoft.com/explore/?q=eco2mix"
ETALAB = "Licence Ouverte 2.0 (Etalab)"
EPF_FR_END = seconds("2017-01-01")      # epf_fr holds RTE's forecasts of 2011-2016
# (source column, channel, unit, role). The commercial exchange programmes carry no role: the
# source does not say whether a value is the day-ahead programme or the final one.
ECO2MIX_NATIONAL = (
    ("consommation", "load", "MW", "target"),
    ("prevision_j1", "load_forecast_day_ahead", "MW", "known"),
    ("prevision_j", "load_forecast_same_day", "MW", "known"),
    ("fioul", "oil", "MW", "past"), ("charbon", "coal", "MW", "past"), ("gaz", "gas", "MW", "past"),
    ("nucleaire", "nuclear", "MW", "past"), ("eolien", "wind", "MW", "past"),
    ("eolien_terrestre", "wind_onshore", "MW", "past"), ("eolien_offshore", "wind_offshore", "MW", "past"),
    ("solaire", "solar", "MW", "past"), ("hydraulique", "hydro", "MW", "past"),
    ("pompage", "pumping", "MW", "past"), ("bioenergies", "bioenergy", "MW", "past"),
    ("ech_physiques", "physical_exchanges", "MW", "past"), ("taux_co2", "co2_intensity", "g/kWh", "past"),
    ("ech_comm_angleterre", "exchange_programme_gb", "MW", ""), ("ech_comm_espagne", "exchange_programme_es", "MW", ""),
    ("ech_comm_italie", "exchange_programme_it", "MW", ""), ("ech_comm_suisse", "exchange_programme_ch", "MW", ""),
    ("ech_comm_allemagne_belgique", "exchange_programme_de_be", "MW", ""),
    ("fioul_tac", "oil_turbines", "MW", "past"), ("fioul_cogen", "oil_cogeneration", "MW", "past"),
    ("fioul_autres", "oil_other", "MW", "past"), ("gaz_tac", "gas_turbines", "MW", "past"),
    ("gaz_cogen", "gas_cogeneration", "MW", "past"), ("gaz_ccg", "gas_combined_cycle", "MW", "past"),
    ("gaz_autres", "gas_other", "MW", "past"),
    ("hydraulique_fil_eau_eclusee", "hydro_run_of_river", "MW", "past"),
    ("hydraulique_lacs", "hydro_lakes", "MW", "past"),
    ("hydraulique_step_turbinage", "hydro_pumped_turbining", "MW", "past"),
    ("bioenergies_dechets", "bioenergy_waste", "MW", "past"),
    ("bioenergies_biomasse", "bioenergy_biomass", "MW", "past"),
    ("bioenergies_biogaz", "bioenergy_biogas", "MW", "past"),
    ("stockage_batterie", "battery_charging", "MW", "past"),
    ("destockage_batterie", "battery_discharging", "MW", "past"))
ECO2MIX_REGIONAL = (
    ("consommation", "load", "MW", "target"), ("thermique", "thermal", "MW", "past"),
    ("nucleaire", "nuclear", "MW", "past"), ("eolien", "wind", "MW", "past"),
    ("eolien_terrestre", "wind_onshore", "MW", "past"), ("eolien_offshore", "wind_offshore", "MW", "past"),
    ("solaire", "solar", "MW", "past"), ("hydraulique", "hydro", "MW", "past"),
    ("pompage", "pumping", "MW", "past"), ("bioenergies", "bioenergy", "MW", "past"),
    ("ech_physiques", "physical_exchanges", "MW", "past"),
    ("stockage_batterie", "battery_charging", "MW", "past"),
    ("destockage_batterie", "battery_discharging", "MW", "past"))
ECO2MIX_METROPOLE = (("consommation", "load", "MW", "target"), ("production", "production", "MW", "past"),
                     ("echanges_physiques", "physical_exchanges", "MW", "past"))
TEMPERATURE = (("tmoy", "temperature_mean", "degC"), ("tmin", "temperature_min", "degC"),
               ("tmax", "temperature_max", "degC"))
RADIATION = (("ssrd03h", "solar_radiation", "W/m2"), ("uv100", "wind_speed_100m", "m/s"))
# The 21 metropolitan areas of éCO2mix (EPCI code) -> (department of their main city, region):
# the temperature is the department's, the radiation and the wind are the region's.
METROPOLES = {
    "200023414": ("76", "28"), "200030195": ("06", "93"), "200040715": ("38", "84"),
    "200046977": ("69", "84"), "200054781": ("75", "11"), "200054807": ("13", "93"),
    "242100410": ("21", "27"), "242900314": ("29", "53"), "243100518": ("31", "76"),
    "243300316": ("33", "75"), "243400017": ("34", "76"), "243500139": ("35", "53"),
    "243700754": ("37", "24"), "244200770": ("42", "84"), "244400404": ("44", "52"),
    "244500468": ("45", "24"), "245400676": ("54", "44"), "245900410": ("59", "32"),
    "246300701": ("63", "84"), "246700488": ("67", "44"), "248300543": ("83", "93")}
MAINLAND = ("11", "24", "27", "28", "32", "44", "52", "53", "75", "76", "84", "93")


def eco2mix_rows(frames, step: int):
    """The consolidated table and the real-time one (which takes over where the first
    stops) as one frame with a column `when` (seconds, UTC) holding the stamps that fall on
    the `step` axis. A stamp present in both keeps the consolidated row."""
    import pandas as pd
    frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
    frame = frame.assign(when=utc_seconds(frame["date_heure"]))
    frame = frame[frame["when"] % step == 0]
    key = [c for c in ("code_insee_region", "code_insee_epci") if c in frame.columns] + ["when"]
    return frame.drop_duplicates(key, keep="first")


def weather_channels(start: int, n: int, step: int, temperature=None, radiation=None):
    """Channels of the weather a region had, on a load's axis: the daily temperatures
    (date, tmoy, tmin, tmax) held over their local day, the 3-hourly radiation and wind at
    100 m (date, ssrd03h, uv100) held over the three hours that end at their stamp. All of
    them 'known': one has forecasts of them."""
    channels = []
    if temperature is not None and len(temperature):
        days = utc_seconds(temperature["date"])
        for col, name, unit in TEMPERATURE:
            channels.append((name, held_over_days(days, numeric(temperature, [col])[col], start, n, step,
                                                  "Europe/Paris"), unit, "known"))
    if radiation is not None and len(radiation):
        stamps = utc_seconds(radiation["date"])
        for col, name, unit in RADIATION:
            channels.append((name, held_before(stamps, numeric(radiation, [col])[col], start, n, step,
                                               3 * 3600), unit, "known"))
    return channels


def regional_mean(frame, key: str, when: str, columns):
    """Unweighted mean over the mainland regions of each column, stamp by stamp."""
    kept = frame[frame[key].astype(str).str.zfill(2).isin(MAINLAND)]
    values = kept.assign(**numeric(kept, columns))
    return values.groupby(when, as_index=False)[list(columns)].mean().rename(columns={when: "date"})


def national_items(frame, temperature=None, radiation=None):
    """éCO2mix national rows -> the item of France on a half-hourly axis: the load, RTE's
    day-ahead and same-day forecasts of it (left out before 2017: they are covariates of a
    test benchmark), generation by source and exchanges, and the mean weather of the twelve
    mainland regions."""
    step = 1800
    rows = eco2mix_rows([frame], step)
    start, grid = on_axis(rows["when"].to_numpy(), numeric(rows, [c for c, *_ in ECO2MIX_NATIONAL]), step)
    n = len(next(iter(grid.values())))
    early = start + step * np.arange(n, dtype=np.int64) < EPF_FR_END
    for col in ("prevision_j1", "prevision_j"):
        if col in grid:
            grid[col][early] = np.nan
    channels = [(name, grid[col], unit, role) for col, name, unit, role in ECO2MIX_NATIONAL if col in grid]
    if temperature is not None:
        temperature = regional_mean(temperature, "code_insee_region", "date", [c for c, *_ in TEMPERATURE])
    if radiation is not None:
        radiation = regional_mean(radiation, "code_insee_region", "date", [c for c, *_ in RADIATION])
    yield {"id": "FR", "start": start, "channels": channels + weather_channels(start, n, step, temperature, radiation)}


def regional_items(frame, temperature=None, radiation=None):
    """éCO2mix regional rows -> one item per region on a half-hourly axis: the load,
    generation by source, exchanges, and the region's own weather."""
    step = 1800
    rows = eco2mix_rows([frame], step)
    for code, g in rows.groupby(rows["code_insee_region"].astype(str), sort=True):
        start, grid = on_axis(g["when"].to_numpy(), numeric(g, [c for c, *_ in ECO2MIX_REGIONAL]), step)
        n = len(grid["consommation"])
        channels = [(name, grid[col], unit, role) for col, name, unit, role in ECO2MIX_REGIONAL if col in grid]
        mine = lambda t: None if t is None else t[t["code_insee_region"].astype(str).str.zfill(2) == code]
        yield {"id": f"FR-{code}", "start": start,
               "channels": channels + weather_channels(start, n, step, mine(temperature), mine(radiation))}


def metropole_items(frame, temperature=None, radiation=None):
    """éCO2mix metropolitan rows -> one item per metropolitan area on a quarter-hourly axis:
    the load, local production and exchanges, the temperature of its department and the
    radiation and wind of its region."""
    step = 900
    rows = eco2mix_rows([frame], step)
    for code, g in rows.groupby(rows["code_insee_epci"].astype(str), sort=True):
        start, grid = on_axis(g["when"].to_numpy(), numeric(g, [c for c, *_ in ECO2MIX_METROPOLE]), step)
        n = len(grid["consommation"])
        channels = [(name, grid[col], unit, role) for col, name, unit, role in ECO2MIX_METROPOLE if col in grid]
        department, region = METROPOLES.get(code, (None, None))
        t = None if temperature is None or department is None else \
            temperature[temperature["code_insee_departement"].astype(str).str.zfill(2) == department]
        r = None if radiation is None or region is None else \
            radiation[radiation["code_insee_region"].astype(str).str.zfill(2) == region]
        if t is not None:
            t = t.rename(columns={"date_obs": "date"})
        yield {"id": f"FR-EPCI-{code}", "start": start, "channels": channels + weather_channels(start, n, step, t, r)}


def gas_day_rows(frame):
    """A table of gas days (one row per day, operator and region, 24 hourly columns named
    by their hour: '06_00', '05_00_00'...) -> long rows (code_region, when, value), summed
    over the operators of a region. A gas day runs from 06:00 to 06:00, local time: the
    columns 00 to 05 belong to the next calendar day."""
    import pandas as pd
    hours = {c: int(c[:2]) for c in frame.columns if re.fullmatch(r"\d\d_00(_00)?", c)}
    if len(hours) != 24:
        raise ValueError(f"gas table: {len(hours)} hourly columns, 24 expected")
    long = frame.melt(id_vars=["date", "code_region"], value_vars=list(hours), var_name="hour", value_name="value")
    hour = long["hour"].map(hours)
    day = pd.to_datetime(long["date"]) + pd.to_timedelta((hour < 6).astype(int), unit="D")
    local = (day + pd.to_timedelta(hour, unit="h")).dt.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="NaT")
    long = long.assign(when=local, value=pd.to_numeric(long["value"], errors="coerce")).dropna(subset=["when", "value"])
    long = long.assign(when=utc_seconds(long["when"]), code_region=long["code_region"].astype(int).astype(str).to_numpy())
    return long.groupby(["code_region", "when"], as_index=False)["value"].sum()


def gas_items(regional, national=None, distribution=None, industry=None, temperature=None):
    """Hourly gas consumption -> one item per region (and one for France): the gross
    consumption of the region, what the public distribution networks and the industrial
    sites drew from the transmission network, and the daily temperatures of the region
    (the mean of the mainland regions for France)."""
    step = 3600
    parts = {}
    for name, table in (("gas_distribution", distribution), ("gas_industry", industry)):
        if table is not None and len(table):
            parts[name] = gas_day_rows(table)
    rows = regional.assign(when=utc_seconds(regional["date_heure"]),
                           gas=numeric(regional, ["consommation_brute_gaz_totale"])["consommation_brute_gaz_totale"])
    rows = rows[np.isfinite(rows["gas"]) & (rows["when"] % step == 0)]
    for code, g in rows.groupby(rows["code_insee_region"].astype(str), sort=True):
        columns = {"gas": (g["when"].to_numpy(), g["gas"].to_numpy())}
        for name, long in parts.items():
            mine = long[long["code_region"] == code]
            if len(mine):
                columns[name] = (mine["when"].to_numpy(), mine["value"].to_numpy())
        start = min(int(w.min()) for w, _ in columns.values())
        end = max(int(w.max()) for w, _ in columns.values())
        grid = {name: on_axis(w, {name: v}, step, start, end)[1][name] for name, (w, v) in columns.items()}
        n = (end - start) // step + 1
        channels = [("gas", grid["gas"], "MW", "target")]
        channels += [(name, grid[name], "MWh/h", "past") for name in parts if name in grid]
        t = None if temperature is None else temperature[temperature["code_insee_region"].astype(str).str.zfill(2) == code]
        yield {"id": f"FR-{code}", "start": start, "channels": channels + weather_channels(start, n, step, t)}
    if national is not None and len(national):
        gas = numeric(national, ["consommation_brute_gaz_totale"])["consommation_brute_gaz_totale"]
        when = utc_seconds(national["date_heure"])
        keep = np.isfinite(gas) & (when % step == 0)
        start, grid = on_axis(when[keep], {"gas": gas[keep]}, step)
        t = None if temperature is None else regional_mean(temperature, "code_insee_region", "date", [c for c, *_ in TEMPERATURE])
        yield {"id": "FR", "start": start, "channels": [("gas", grid["gas"], "MW", "target")]
               + weather_channels(start, len(grid["gas"]), step, t)}


def odre_table(dataset: str, raw: Path, columns=None):
    """A whole ODRÉ dataset, as the Parquet export of the portal (the columns named only)."""
    return parquet(fetch(f"{ODRE}{dataset}/exports/parquet", raw / "odre" / f"{dataset}.parquet", timeout=3600), columns)


def rte_eco2mix(raw: Path, out: Path) -> None:
    """French load with RTE's forecasts, generation by source and weather: France and its 12 regions every 30 min, 21 metropolitan areas every 15 min, regional gas hourly."""
    import pandas as pd
    subsets = ("eco2mix_national_30T", "eco2mix_regional_30T", "eco2mix_metropoles_15T", "odre_gas_regional_H")
    if all(done(out, s) for s in subsets):
        return
    temperature = odre_table("temperature-quotidienne-regionale", raw)
    radiation = odre_table("rayonnement-solaire-vitesse-vent-tri-horaires-regionaux", raw)
    emit = lambda subset, items, freq: emit_items(out, subset, items, freq, "energy", ETALAB, ODRE_ORIGIN)
    both = lambda scope, columns: pd.concat([odre_table(f"eco2mix-{scope}-cons-def", raw, columns),
                                             odre_table(f"eco2mix-{scope}-tr", raw, columns)], ignore_index=True)
    if not done(out, subsets[0]):
        emit(subsets[0], national_items(both("national", ["date_heure"] + [c for c, *_ in ECO2MIX_NATIONAL]),
                                        temperature, radiation), "30T")
    if not done(out, subsets[1]):
        frame = both("regional", ["code_insee_region", "date_heure"] + [c for c, *_ in ECO2MIX_REGIONAL])
        found = frame["code_insee_region"].astype(str).nunique()
        if found < 10:
            raise ValueError(f"eco2mix regional: {found} regions, 12 expected")
        emit(subsets[1], regional_items(frame, temperature, radiation), "30T")
    if not done(out, subsets[2]):
        frame = odre_table("eco2mix-metropoles-tr", raw, ["code_insee_epci", "date_heure"] + [c for c, *_ in ECO2MIX_METROPOLE])
        codes = set(frame["code_insee_epci"].astype(str))
        print(f"eco2mix metropoles: {len(codes)} areas, {len(codes & set(METROPOLES))} with their weather", flush=True)
        if len(codes & set(METROPOLES)) < 0.8 * len(codes):
            raise ValueError(f"eco2mix metropoles: areas without a department: {sorted(codes - set(METROPOLES))}")
        emit(subsets[2], metropole_items(frame, odre_table("temperature-quotidienne-departementale", raw), radiation), "15T")
    if not done(out, subsets[3]):
        gross = ["date_heure", "code_insee_region", "consommation_brute_gaz_totale"]
        emit(subsets[3], gas_items(odre_table("consommation-quotidienne-brute-regionale", raw, gross),
                                   odre_table("consommation-quotidienne-brute", raw, gross),
                                   odre_table("courbe-de-charge-eldgrd-regional-grtgaz-terega", raw),
                                   odre_table("conso-journa-industriel-grtgazterega", raw), temperature), "H")


# ---------------------------------------------------------------- Great Britain: NESO
NESO = "https://api.neso.energy/api/3/action/"
NESO_LICENCE = "NESO Open Data Licence v1.0"
# (source column, channel, unit, role, leading zeros are 'not there yet'). The embedded
# capacities are registers of what is installed: known ahead of time.
NESO_DEMAND = (
    ("ND", "load", "MW", "target", False), ("TSD", "transmission_system_demand", "MW", "past", True),
    ("ENGLAND_WALES_DEMAND", "england_wales_demand", "MW", "past", False),
    ("EMBEDDED_WIND_GENERATION", "embedded_wind", "MW", "past", True),
    ("EMBEDDED_WIND_CAPACITY", "embedded_wind_capacity", "MW", "known", True),
    ("EMBEDDED_SOLAR_GENERATION", "embedded_solar", "MW", "past", True),
    ("EMBEDDED_SOLAR_CAPACITY", "embedded_solar_capacity", "MW", "known", True),
    ("NON_BM_STOR", "non_bm_reserve", "MW", "past", True),
    ("PUMP_STORAGE_PUMPING", "pumping", "MW", "past", False),
    ("SCOTTISH_TRANSFER", "scottish_transfer", "MW", "past", True),
    ("IFA_FLOW", "flow_ifa", "MW", "past", True), ("IFA2_FLOW", "flow_ifa2", "MW", "past", True),
    ("BRITNED_FLOW", "flow_britned", "MW", "past", True), ("MOYLE_FLOW", "flow_moyle", "MW", "past", True),
    ("EAST_WEST_FLOW", "flow_east_west", "MW", "past", True), ("NEMO_FLOW", "flow_nemo", "MW", "past", True),
    ("NSL_FLOW", "flow_nsl", "MW", "past", True), ("ELECLINK_FLOW", "flow_eleclink", "MW", "past", True),
    ("VIKING_FLOW", "flow_viking", "MW", "past", True), ("GREENLINK_FLOW", "flow_greenlink", "MW", "past", True))
# Generation by fuel; WIND_EMB and SOLAR repeat the embedded columns above, the totals and
# the shares are sums and ratios of the columns kept.
NESO_MIX = (("GAS", "gas", "MW"), ("COAL", "coal", "MW"), ("NUCLEAR", "nuclear", "MW"), ("WIND", "wind", "MW"),
            ("HYDRO", "hydro", "MW"), ("IMPORTS", "imports", "MW"), ("BIOMASS", "biomass", "MW"),
            ("OTHER", "other", "MW"), ("STORAGE", "storage", "MW"), ("CARBON_INTENSITY", "co2_intensity", "g/kWh"))
NESO_EMBEDDED_CUTOFF = 10 * 3600        # the forecast of a day is the last one issued before 10:00 UTC the day before


def settlement_dates(col):
    """Settlement dates as NESO writes them: '2001-01-01' (alone or followed by a time),
    '01-JAN-2009', '01-Jan-23' (the yearly file of 2023), dd/mm/yyyy in the holiday files.
    A date written any other way is an error."""
    import pandas as pd
    text = pd.Series(col).reset_index(drop=True).astype(str).str.strip()
    out = pd.Series(np.full(len(text), np.datetime64("NaT", "s"), dtype="datetime64[s]"))
    for pattern, form, width, title in ((r"\d{4}-\d\d-\d\d", "%Y-%m-%d", 10, False),
                                        (r"\d\d-[A-Za-z]{3}-\d{4}$", "%d-%b-%Y", 11, True),
                                        (r"\d\d-[A-Za-z]{3}-\d\d$", "%d-%b-%y", 9, True),
                                        (r"\d\d/\d\d/\d{4}", "%d/%m/%Y", 10, False)):
        match = text.str.match(pattern).to_numpy()
        if match.any():
            part = text[match].str.slice(0, width)
            parsed = pd.to_datetime(part.str.title() if title else part, format=form)
            out[match] = parsed.astype("datetime64[s]").to_numpy()
    if out.isna().any():
        raise ValueError(f"settlement date written in an unknown way: {text[out.isna().to_numpy()].iloc[0]!r}")
    return out


def after_first_nonzero(x: np.ndarray) -> np.ndarray:
    """The zeros before the first non-zero value become NaN (a link not built yet, a
    technology not installed yet); later zeros are measurements."""
    x = np.array(x, dtype=np.float32)
    live = np.flatnonzero(np.isfinite(x) & (x != 0))
    x[:live[0] if len(live) else len(x)] = np.nan
    return x


def british_periods(frame, date: str, period: str) -> np.ndarray:
    return local_period_seconds(settlement_dates(frame[date]), frame[period].to_numpy(), "Europe/London")


def day_ahead_embedded(chunks):
    """The archive of embedded wind and solar forecasts (every issue, each covering the next
    two weeks) -> one row per settlement period: the last forecast issued before 10:00 UTC
    on the day before. `chunks` yields frames of the archive."""
    import pandas as pd
    kept = []
    for chunk in chunks:
        day = settlement_dates(chunk["SETTLEMENT_DATE"])
        issued = pd.Series(utc_seconds(chunk["Forecast_Datetime"]))
        eve = day.astype("datetime64[s]").astype("int64") - 86400
        ahead = ((issued >= eve) & (issued < eve + NESO_EMBEDDED_CUTOFF)).to_numpy()
        part = pd.DataFrame({"day": day[ahead].to_numpy(), "period": chunk["SETTLEMENT_PERIOD"].to_numpy()[ahead],
                             "issued": issued[ahead].to_numpy(),
                             "wind": pd.to_numeric(chunk["EMBEDDED_WIND_FORECAST"], errors="coerce").to_numpy()[ahead],
                             "solar": pd.to_numeric(chunk["EMBEDDED_SOLAR_FORECAST"], errors="coerce").to_numpy()[ahead]})
        kept.append(part.sort_values("issued").drop_duplicates(["day", "period"], keep="last"))
    if not kept:
        return pd.DataFrame({"day": [], "period": [], "issued": [], "wind": [], "solar": []})
    return pd.concat(kept, ignore_index=True).sort_values("issued").drop_duplicates(["day", "period"], keep="last")


def holiday_share(frame):
    """School holiday tables (one row per local authority and day: its share of the pupils,
    1 when its schools are closed) -> (day, share of the pupils on holiday that day). The
    row 'Total' that the tables carry is that same sum and is left aside."""
    import pandas as pd
    frame = frame[frame["Local_Authority"].astype(str).str.strip().str.lower() != "total"]
    frame = frame.assign(day=settlement_dates(frame["Date"]).to_numpy()).drop_duplicates(["Local_Authority", "day"])
    share = pd.to_numeric(frame["Multiplier"], errors="coerce") * pd.to_numeric(frame["School_Holiday"], errors="coerce")
    return share.groupby(frame["day"]).sum().reset_index(name="share")


def issued_before(when: np.ndarray, issued, values: np.ndarray):
    """Forecast rows -> (stamps, {'x': values}) of those issued before the half hour they
    are for, in the order of their issue (the last one issued is the one kept). The wind
    archive holds a tenth of rows stamped after their target (reloaded days later): what
    they were worth beforehand cannot be told, they are left out."""
    issued = utc_seconds(issued)
    order = np.argsort(issued, kind="stable")
    order = order[(issued[order] != NO_STAMP) & (issued[order] < when[order])]
    return when[order], {"x": np.asarray(values)[order]}


def neso_items(demand, mix=None, load_forecast=None, wind_forecast=None, embedded_forecast=None, holidays=None):
    """NESO tables -> the item of Great Britain on a half-hourly axis: national demand, the
    day-ahead forecasts of demand, of metered wind and of embedded wind and solar, the share
    of pupils on school holiday, then what is measured alongside (other demand
    definitions, embedded generation, interconnector flows, generation by fuel)."""
    step = 1800
    if "FORECAST_ACTUAL_INDICATOR" in demand.columns:
        demand = demand[demand["FORECAST_ACTUAL_INDICATOR"].fillna("A").astype(str).str.upper() != "F"]
    when = british_periods(demand, "SETTLEMENT_DATE", "SETTLEMENT_PERIOD")
    start, grid = on_axis(when, numeric(demand, [c for c, *_ in NESO_DEMAND]), step)
    n = len(grid["ND"])
    end = start + (n - 1) * step
    onto = lambda w, cols: on_axis(w, cols, step, start, end)[1]
    channels = [(NESO_DEMAND[0][1], grid["ND"], "MW", "target")]
    for table, period, issue, value, name in (
            (load_forecast, "Settlement_Period", "Publish_Datetime", "Demand_Forecast", "load_forecast_day_ahead"),
            (wind_forecast, "Settlement_period", "Forecast_Timestamp", "Incentive_forecast", "wind_forecast_day_ahead")):
        if table is not None and len(table):
            x = onto(*issued_before(british_periods(table, "Date", period), table[issue], numeric(table, [value])[value]))
            channels.append((name, x["x"], "MW", "known"))
    if embedded_forecast is not None and len(embedded_forecast):
        w = local_period_seconds(embedded_forecast["day"], embedded_forecast["period"].to_numpy(), "Europe/London")
        x = onto(w, numeric(embedded_forecast, ["wind", "solar"]))
        channels += [("embedded_wind_forecast_day_ahead", x["wind"], "MW", "known"),
                     ("embedded_solar_forecast_day_ahead", x["solar"], "MW", "known")]
    if holidays is not None and len(holidays):
        share = holiday_share(holidays)
        channels.append(("school_holiday_share", held_over_days(utc_seconds(share["day"]), share["share"].to_numpy(),
                                                                start, n, step, "Europe/London"), "", "known"))
    for col, name, unit, role, late in NESO_DEMAND[1:]:
        if col in grid:
            channels.append((name, after_first_nonzero(grid[col]) if late else grid[col], unit, role))
    if mix is not None and len(mix):
        x = onto(utc_seconds(mix["DATETIME"]), numeric(mix, [c for c, *_ in NESO_MIX]))
        channels += [(name, x[col], unit, "past") for col, name, unit in NESO_MIX if col in x]
    yield {"id": "GB", "start": start, "channels": channels}


def neso_resources(package: str, pattern: str, formats=("CSV",)) -> dict:
    """{resource name: url} of the resources of a package (CSV ones unless told otherwise)
    whose name matches: resource ids change when a yearly file is added, names do not."""
    import json
    listed = json.loads(get(f"{NESO}package_show?id={package}"))["result"]["resources"]
    return {r["name"].strip(): r["url"] for r in listed
            if (r.get("format") or "").upper() in formats and re.search(pattern, r["name"])}


def neso_tables(package: str, pattern: str, raw: Path, expected: int = 1, **read) -> list:
    """The frames of the matching resources of a package, in the order of their names."""
    import pandas as pd
    found = neso_resources(package, pattern)
    if len(found) < expected:
        raise ValueError(f"NESO {package}: {len(found)} resources match {pattern!r}, at least {expected} expected")
    frames = []
    for name in sorted(found):
        path = fetch(found[name], raw / "neso" / package / (re.sub(r"[^A-Za-z0-9]+", "_", name) + ".csv"), timeout=1800)
        frames.append(pd.read_csv(path, low_memory=False, encoding="utf-8-sig", **read))
    return frames


def neso_gb(raw: Path, out: Path, embedded: bool = True) -> None:
    """Half-hourly demand of Great Britain since 2001 with NESO's day-ahead forecasts (demand, wind, embedded wind and solar), school holidays, interconnector flows and generation by fuel."""
    import pandas as pd
    if done(out, "neso_gb_30T"):
        return
    years = neso_tables("historic-demand-data", r"Historic Demand Data \d{4}", raw, expected=20, na_values=["NA"])
    demand = pd.concat(years, ignore_index=True)
    span = settlement_dates(pd.concat([y["SETTLEMENT_DATE"].iloc[:1] for y in years])).dt.year
    if len(years) < 0.8 * (span.max() - span.min() + 1):
        raise ValueError(f"NESO demand: {len(years)} yearly files for {span.min()}-{span.max()}")
    print(f"NESO demand: {len(years)} yearly files, {span.min()}-{span.max()}", flush=True)
    one = lambda package, pattern: pd.concat(neso_tables(package, pattern, raw), ignore_index=True)
    forecasts = None
    if embedded:
        archives = neso_resources("embedded-wind-and-solar-forecasts", r"Forecast Archive \d{4}")
        if not archives:
            raise ValueError("NESO embedded forecasts: no yearly archive listed")
        parts = []
        for name in sorted(archives):
            path = fetch(archives[name], raw / "neso" / "embedded" / (re.sub(r"[^A-Za-z0-9]+", "_", name) + ".csv"), timeout=3600)
            parts.append(day_ahead_embedded(pd.read_csv(path, chunksize=2_000_000, usecols=[
                "SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "EMBEDDED_WIND_FORECAST", "EMBEDDED_SOLAR_FORECAST", "Forecast_Datetime"])))
        forecasts = pd.concat(parts, ignore_index=True).sort_values("issued").drop_duplicates(["day", "period"], keep="last")
    items = neso_items(demand, one("historic-generation-mix", r"Generation Mix"),
                       one("day-ahead-half-hourly-demand-forecast-performance", r"Forecast Performance"),
                       one("day-ahead-wind-forecast", r"^Historic Day Ahead Wind Forecasts$"), forecasts,
                       pd.concat(neso_tables("school-holiday-percentages", r"School Holiday Percentages", raw), ignore_index=True))
    emit_items(out, "neso_gb_30T", items, "30T", "energy", NESO_LICENCE, "https://www.neso.energy/data-portal")


def frequency_seconds(stamps) -> np.ndarray:
    """Stamps of the frequency files -> seconds UTC (NO_STAMP where one cannot be placed).
    They are written three ways: 'dd/mm/yyyy hh:mm:ss' on the British clock, without its
    offset (2014: the hour repeated in October is told apart by the order of the rows);
    'yyyy-mm-dd hh:mm:ss +0100', the same clock with its offset (2015-2019); 'yyyy-mm-dd
    hh:mm:ss' in UTC (2020 on), where midnight is sometimes the date alone."""
    import pandas as pd
    text = pd.Series(stamps).reset_index(drop=True).astype(str).str.strip()
    out = np.full(len(text), NO_STAMP, dtype=np.int64)
    if not len(text):
        return out
    since = lambda t: t.astype("datetime64[s]").astype("int64").to_numpy()
    if re.match(r"\d\d/\d\d/\d{4} ", text.iloc[0]):
        local = pd.to_datetime(text, format="%d/%m/%Y %H:%M:%S", errors="coerce")
        try:
            zoned = local.dt.tz_localize("Europe/London", ambiguous="infer", nonexistent="NaT")
        except Exception:                           # rows out of order around the repeated hour
            zoned = local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
        ok = zoned.notna().to_numpy()
        out[ok] = since(zoned[ok].dt.tz_convert("UTC").dt.tz_localize(None))
    elif re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}$", text.iloc[0]):
        clock = pd.to_datetime(text.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S", errors="coerce")
        ahead = said_once(text.str.slice(20), lambda said: [
            (1 if o[:1] == "+" else -1) * (int(o[1:3]) * 3600 + int(o[3:5]) * 60) if re.fullmatch(r"[+-]\d{4}", o) else NO_STAMP
            for o in said])
        ok = clock.notna().to_numpy() & (ahead != NO_STAMP)
        out[ok] = since(clock[ok]) - ahead[ok]
    else:
        whole = text.where(text.str.len() != 10, text + " 00:00:00")
        clock = pd.to_datetime(whole, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        ok = clock.notna().to_numpy()
        out[ok] = since(clock[ok])
    return out


def ten_second_means(frame):
    """A month of readings (dtm, f: one a second) -> (seconds UTC of each 10 seconds that
    has readings, their mean in Hz)."""
    import pandas as pd
    when = frequency_seconds(frame["dtm"])
    values = pd.to_numeric(frame["f"], errors="coerce").to_numpy(dtype=np.float64)
    ok = (when != NO_STAMP) & np.isfinite(values)
    slots, at = np.unique(when[ok] // 10, return_inverse=True)
    return slots * 10, (np.bincount(at, weights=values[ok]) / np.maximum(np.bincount(at), 1)).astype(np.float32)


def frequency_frames(path):
    """The readings of a monthly file: a CSV, or a zip of one (some are zips named .csv)."""
    import zipfile
    import pandas as pd
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                with z.open(member) as f:
                    yield pd.read_csv(f, dtype=str)
    else:
        yield pd.read_csv(path, dtype=str)


def neso_frequency(raw: Path, out: Path) -> None:
    """Grid frequency of Great Britain since 2014: the one-second readings averaged over 10 seconds."""
    if done(out, "neso_frequency_10S"):
        return
    found = neso_resources("system-frequency-data", r"Frequency", formats=("CSV", "ZIP"))
    paths = fetch_all({url.rsplit("/", 1)[-1]: url for url in found.values()}, raw / "neso" / "frequency", "NESO frequency", 3600)
    grid = Scatter(seconds("2014-01-01"), seconds(f"{time.gmtime().tm_year + 1}-01-01"), 10)
    for path in paths.values():
        for frame in frequency_frames(path):
            when, mean = ten_second_means(frame)
            grid.add(np.full(len(when), "GB", dtype=object), when, mean)
    item = item_of("GB", grid.start, grid.step, [("frequency", *grid.take("GB"), "Hz", "target")]) if grid.rows else None
    if item is None:
        raise ValueError("NESO frequency: no reading in any file")
    emit_items(out, "neso_frequency_10S", [item], "10S", "energy", NESO_LICENCE, "https://www.neso.energy/data-portal/system-frequency-data")


# ---------------------------------------------------------------- Great Britain: Elexon
ELEXON = "https://data.elexon.co.uk/bmrs/api/v1/"
ELEXON_LICENCE = "BMRS Data Open Licence"
ELEXON_UNITS, ELEXON_FROM, ELEXON_SEED = 120, 2019, 20261129       # B1610 starts in February 2019 on this API
ELEXON_FUELS = ("BIOMASS", "CCGT", "COAL", "NPSHYD", "NUCLEAR", "OCGT", "OTHER", "PS", "WIND")


def elexon_sample(units, n: int):
    """[(BM unit id, fuel)] drawn from Elexon's reference list: the units that carry a
    generation fuel type, sorted, then a fixed draw."""
    pool = sorted({(u["elexonBmUnit"], u["fuelType"]) for u in units
                   if u.get("elexonBmUnit") and u.get("fuelType") in ELEXON_FUELS})
    rng = np.random.default_rng(ELEXON_SEED)
    return [pool[i] for i in sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))]


def metered_output(rows):
    """B1610 rows of one unit -> (seconds of each half hour's start, MWh generated in it).
    `halfHourEndTime` is UTC; a period reported by several settlement runs keeps the row
    that comes last."""
    when = utc_seconds([r["halfHourEndTime"] for r in rows]) - 1800 if rows else np.zeros(0, np.int64)
    return when, np.array([r["quantity"] for r in rows], dtype=np.float32)


def notified_output(rows):
    """Physical notification rows of one unit (segments timeFrom-timeTo with the level at
    both ends, MW) -> (seconds of each half hour's start, mean notified level over it, MW):
    the output the unit declared before the fact."""
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    t0 = utc_seconds([r["timeFrom"] for r in rows])
    t1 = utc_seconds([r["timeTo"] for r in rows])
    level = np.array([(r["levelFrom"] + r["levelTo"]) / 2 for r in rows], dtype=np.float64)
    long = np.maximum(t1 - t0, 0).astype(np.float64)
    slots, at = np.unique(t0 // 1800, return_inverse=True)
    weight = np.bincount(at, weights=long)
    mean = np.bincount(at, weights=level * long) / np.where(weight > 0, weight, np.nan)
    return slots * 1800, mean.astype(np.float32)


def unit_item(unit: str, fuel: str, metered, notified):
    """One generating unit on a half-hourly axis: its metered output, and the output it had
    notified (its own schedule, declared ahead of time)."""
    (w1, x1), (w2, x2) = metered, notified
    if not len(w1):
        return None
    start, end = int(w1.min()), int(w1.max())
    parts = [("generation", 0, on_axis(w1, {"x": x1}, 1800, start, end)[1]["x"], "MWh", "target")]
    if len(w2):
        parts.append(("notified_output", 0, on_axis(w2, {"x": x2}, 1800, start, end)[1]["x"], "MW", "known"))
    return item_of(f"{unit}_{fuel}", start, 1800, parts)


def elexon_units(raw: Path, out: Path) -> None:
    """Half-hourly metered output of 120 British generating units since 2019 (wind, gas, hydro, nuclear, biomass...), each with the output it had notified beforehand."""
    import json
    if done(out, "elexon_units_30T"):
        return
    listing = fetch(ELEXON + "reference/bmunits/all", raw / "elexon" / "bmunits.json")
    chosen = elexon_sample(json.loads(listing.read_text()), ELEXON_UNITS)
    if len(chosen) < ELEXON_UNITS:
        raise ValueError(f"Elexon: {len(chosen)} units with a generation fuel type in the reference list, {ELEXON_UNITS} wanted")
    last = time.gmtime().tm_year
    span = f"{ELEXON_FROM}-01-01", f"{last + 1}-01-01"
    missing = []

    def answer(kind: str, unit: str, url: str):
        path = raw / "elexon" / kind / f"{unit}_{ELEXON_FROM}_{last}.json"
        try:
            if not (path.exists() and path.stat().st_size > 0):
                fetch(url, path, timeout=1800)
                time.sleep(0.5)                 # one unit after the other, never in parallel
            return json.loads(path.read_text())
        except Exception as e:
            missing.append((kind, unit, repr(e)))
            return []

    items = []
    for unit, fuel in chosen:
        metered = answer("B1610", unit, f"{ELEXON}datasets/B1610/stream?settlementDateFrom={span[0]}"
                                        f"&settlementDateTo={span[1]}&bmUnit={unit}")
        notified = answer("PN", unit, f"{ELEXON}datasets/PN/stream?from={span[0]}T00:00Z&to={span[1]}T00:00Z&bmUnit={unit}")
        item = unit_item(unit, fuel, metered_output(metered), notified_output(notified))
        if item is not None:
            items.append(item)
    print(f"Elexon: {len(chosen)} units asked, {len(items)} with output, {len(missing)} answers missing", flush=True)
    if len(missing) > 0.2 * 2 * len(chosen):
        raise IOError(f"Elexon: {len(missing)} of {2 * len(chosen)} answers missing, first: {missing[0]}")
    emit_items(out, "elexon_units_30T", items, "30T", "energy", ELEXON_LICENCE, "https://bmrs.elexon.co.uk/api-documentation")


# ---------------------------------------------------------------- Denmark: Energi Data Service
EDS = "https://api.energidataservice.dk/dataset/"
EDS_LICENCE = "CC-BY-4.0"
EDS_ORIGIN = "https://www.energidataservice.dk"
MUNICIPAL_FROM = 2021                   # PrivateConsumptionHeatingHour starts on 2021-01-01
# No price column of any Energinet dataset is read: the day-ahead prices of DK1 and DK2 move
# with the Nord Pool system price and the German price of two test benchmarks (2012-2018).
ENERGINET_AREA = (
    ("GrossConsumptionMWh", "load", "MWh", "target"),
    ("CentralPowerMWh", "central_power", "MWh", "past"), ("LocalPowerMWh", "local_power", "MWh", "past"),
    ("CommercialPowerMWh", "commercial_power", "MWh", "past"),
    ("LocalPowerSelfConMWh", "local_power_self_consumption", "MWh", "past"),
    ("OffshoreWindLt100MW_MWh", "offshore_wind_small", "MWh", "past"),
    ("OffshoreWindGe100MW_MWh", "offshore_wind_large", "MWh", "past"),
    ("OnshoreWindLt50kW_MWh", "onshore_wind_small", "MWh", "past"),
    ("OnshoreWindGe50kW_MWh", "onshore_wind_large", "MWh", "past"),
    ("HydroPowerMWh", "hydro", "MWh", "past"), ("SolarPowerLt10kW_MWh", "solar_small", "MWh", "past"),
    ("SolarPowerGe10Lt40kW_MWh", "solar_medium", "MWh", "past"), ("SolarPowerGe40kW_MWh", "solar_large", "MWh", "past"),
    ("SolarPowerSelfConMWh", "solar_self_consumption", "MWh", "past"),
    ("UnknownProdMWh", "unknown_production", "MWh", "past"),
    ("ExchangeNO_MWh", "exchange_norway", "MWh", "past"), ("ExchangeSE_MWh", "exchange_sweden", "MWh", "past"),
    ("ExchangeGE_MWh", "exchange_germany", "MWh", "past"), ("ExchangeNL_MWh", "exchange_netherlands", "MWh", "past"),
    ("ExchangeGB_MWh", "exchange_great_britain", "MWh", "past"),
    ("ExchangeGreatBelt_MWh", "exchange_great_belt", "MWh", "past"),
    ("GridLossTransmissionMWh", "grid_loss_transmission", "MWh", "past"),
    ("GridLossInterconnectorsMWh", "grid_loss_interconnectors", "MWh", "past"),
    ("GridLossDistributionMWh", "grid_loss_distribution", "MWh", "past"),
    ("PowerToHeatMWh", "power_to_heat", "MWh", "past"))
ENERGINET_FORECASTS = (("Offshore Wind", "offshore_wind_forecast_day_ahead"),
                       ("Onshore Wind", "onshore_wind_forecast_day_ahead"), ("Solar", "solar_forecast_day_ahead"))


def slug(text) -> str:
    text = str(text).lower().replace("æ", "ae").replace("ø", "oe").replace("å", "aa")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def danish_csv(path, **read):
    """A CSV of the Energinet download: semicolons, decimal commas, a byte-order mark."""
    import pandas as pd
    return pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False, **read)


def area_items(settlement, forecasts=None):
    """Settlement rows of the two Danish price areas -> one item per area on an hourly axis:
    gross consumption, Energinet's day-ahead forecasts of offshore wind, onshore wind and
    solar production, then production by type, exchanges and losses."""
    step = 3600
    for area, g in settlement.groupby("PriceArea", sort=True):
        when = utc_seconds(g["HourUTC"])
        mine = None if forecasts is None else forecasts[forecasts["PriceArea"] == area]
        told = utc_seconds(mine["HourUTC"]) if mine is not None and len(mine) else when
        start, end = int(min(when.min(), told.min())), int(max(when.max(), told.max()))
        grid = on_axis(when, numeric(g, [c for c, *_ in ENERGINET_AREA]), step, start, end)[1]
        channels = [(name, grid[col], unit, role) for col, name, unit, role in ENERGINET_AREA[:1]]
        for kind, name in ENERGINET_FORECASTS if mine is not None else ():
            f = mine[mine["ForecastType"] == kind]
            if len(f):
                x = on_axis(utc_seconds(f["HourUTC"]), numeric(f, ["ForecastDayAhead"]), step, start, end)[1]
                channels.append((name, x["ForecastDayAhead"], "MW", "known"))
        channels += [(name, grid[col], unit, role) for col, name, unit, role in ENERGINET_AREA[1:] if col in grid]
        yield {"id": str(area), "start": start, "channels": channels}


def consumption_items(frame, key: str, value: str, unit: str, prefix: str):
    """Hourly consumption rows (TimeUTC, a key column, a value) -> one item per key. Rows
    without an hour (the grid-area table has some, stamped by blocks of six hours) are left."""
    frame = frame[frame["TimeUTC"].notna()]
    for code, g in frame.groupby(frame[key].astype(str), sort=True):
        start, grid = on_axis(utc_seconds(g["TimeUTC"]), numeric(g, [value]), 3600)
        yield {"id": f"{prefix}{code}", "start": start, "channels": [("load", grid[value], unit, "target")]}


def municipal_rows(frame):
    """Rows of household consumption (municipality, housing category, heating category,
    hour) -> (keys 'municipality|housing|heating', seconds, kWh)."""
    keys = (frame["MunicipalityCode"].astype(str) + "|" + frame["HousingCategory"].astype(str)
            + "|" + frame["HeatingCategory"].astype(str)).to_numpy()
    return keys, utc_seconds(frame["TimeUTC"]), numeric(frame, ["ConsumptionkWh"])["ConsumptionkWh"]


def municipal_items(grid: Scatter):
    """One item per municipality: the hourly consumption of its households, one channel per
    pair of housing and heating categories."""
    by_town = {}
    for key in sorted(grid.rows):
        by_town.setdefault(key.split("|")[0], []).append(key)
    for town in sorted(by_town, key=lambda t: (len(t), t)):
        parts = []
        for key in by_town[town]:
            _, housing, heating = key.split("|")
            parts.append((f"load_{slug(housing)}_{slug(heating)}", *grid.take(key), "kWh", "target"))
        item = item_of(f"municipality-{town}", grid.start, grid.step, parts)
        if item is not None:
            yield item


def eds_csv(dataset: str, raw: Path, year: int = None) -> Path:
    """One call of the CSV download: a whole dataset, or one calendar year of it (Danish
    time). The service allows a few calls per dataset and says, with HTTP 429, how long to
    wait before the next: that wait is observed, three times at most."""
    import urllib.error
    url, name = f"{EDS}{dataset}/download?format=csv&limit=0", dataset
    if year is not None:
        url, name = url + f"&start={year}-01-01T00:00&end={year + 1}-01-01T00:00", f"{dataset}_{year}"
    path = raw / "energinet" / f"{name}.csv"
    for attempt in range(4):
        try:
            return fetch(url, path, timeout=3600)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            said = re.search(rb"in (\d+) seconds", e.read() or b"")
            time.sleep(min(int(said.group(1)) if said else 300, 900) + 5)


def energinet(raw: Path, out: Path) -> None:
    """Danish hourly consumption: the two price areas with production by type and day-ahead wind and solar forecasts, 33 industry groups, grid areas."""
    emit = lambda subset, items: emit_items(out, subset, items, "H", "energy", EDS_LICENCE, EDS_ORIGIN)
    if not done(out, "energinet_area_H"):
        emit("energinet_area_H", area_items(danish_csv(eds_csv("ProductionConsumptionSettlement", raw)),
                                            danish_csv(eds_csv("Forecasts_Hour", raw))))
    if not done(out, "energinet_industry_H"):
        frame = danish_csv(eds_csv("ConsumptionDK3619IndustryHour", raw), usecols=["TimeUTC", "DK36Code", "Consumption_MWh"])
        emit("energinet_industry_H", consumption_items(frame, "DK36Code", "Consumption_MWh", "MWh", "DK36-"))
    if not done(out, "energinet_gridarea_H"):
        frame = danish_csv(eds_csv("ConsumptionGridAreaHour", raw), usecols=["TimeUTC", "GridArea", "ConsumptionkWh"],
                           dtype={"GridArea": str})
        emit("energinet_gridarea_H", consumption_items(frame, "GridArea", "ConsumptionkWh", "kWh", "gridarea-"))


def energinet_municipalities(raw: Path, out: Path) -> None:
    """Danish hourly consumption of the households of 98 municipalities by housing and heating (a collector of its own: the service has answered 504 for this table at every run so far)."""
    if done(out, "energinet_municipality_H"):
        return
    years = range(MUNICIPAL_FROM, time.gmtime().tm_year + 1)
    grid = Scatter(seconds(f"{years[0]}-01-01") - 7200, seconds(f"{years[-1] + 1}-01-01"), 3600)
    came = 0
    for year in years:
        try:
            path = eds_csv("PrivateConsumptionHeatingHour", raw, year)
        except Exception as e:
            print(f"energinet municipalities {year}: {e!r}", flush=True)
            continue
        for chunk in danish_csv(path, chunksize=2_000_000, usecols=[
                "TimeUTC", "MunicipalityCode", "HousingCategory", "HeatingCategory", "ConsumptionkWh"]):
            grid.add(*municipal_rows(chunk))
        came += 1
    print(f"energinet municipalities: {came} of {len(years)} yearly files", flush=True)
    if came < 0.8 * len(years):
        raise IOError(f"energinet municipalities: {came} of {len(years)} yearly files")
    emit_items(out, "energinet_municipality_H", municipal_items(grid), "H", "energy", EDS_LICENCE, EDS_ORIGIN)


# ---------------------------------------------------------------- Brazil: ONS
ONS = "https://dados.ons.org.br/api/3/action/"
ONS_LICENCE = "CC-BY"
ONS_ORIGIN = "https://dados.ons.org.br"
ONS_BALANCE = (("val_carga", "load", "MWmed", "target"), ("val_gerhidraulica", "hydro", "MWmed", "past"),
               ("val_gertermica", "thermal", "MWmed", "past"), ("val_gereolica", "wind", "MWmed", "past"),
               ("val_gersolar", "solar", "MWmed", "past"), ("val_intercambio", "interchange", "MWmed", "past"))
# The flow through the turbines is what the operator dispatches: an action. The spill and the
# flows through other structures carry no role (decided or forced, the table does not say).
ONS_HYDRO = (
    ("val_vazaonatural", "natural_inflow", "m3/s", "target"), ("val_vazaoafluente", "inflow", "m3/s", "past"),
    ("val_vazaoincremental", "incremental_inflow", "m3/s", "past"),
    ("val_vazaoincrementalbruta", "gross_incremental_inflow", "m3/s", "past"),
    ("val_vazaoartificial", "artificial_inflow", "m3/s", "past"),
    ("val_nivelmontante", "level_upstream", "m", "past"), ("val_niveljusante", "level_downstream", "m", "past"),
    ("val_volumeutilcon", "useful_volume", "%", "past"),
    ("val_vazaoturbinada", "turbined_flow", "m3/s", "action"), ("val_vazaovertida", "spilled_flow", "m3/s", ""),
    ("val_vazaooutrasestruturas", "other_structures_flow", "m3/s", ""),
    ("val_vazaotransferida", "transferred_flow", "m3/s", ""), ("val_vazaodefluente", "outflow", "m3/s", "past"),
    ("val_vazaoevaporacaoliquida", "net_evaporation", "m3/s", "past"),
    ("val_vazaousoconsuntivo", "consumptive_use", "m3/s", "past"))
ONS_ENA = (("ena_bruta_res_mwmed", "inflow_energy", "MWmed"), ("ena_armazenavel_res_mwmed", "storable_inflow_energy", "MWmed"))
ONS_EAR = (("ear_total_mwmes", "stored_energy", "MWmonth"),)


def brazil_seconds(col):
    """Stamps on the official clock of Brasília (summer time until 2019) -> (seconds UTC,
    which rows have one): the hour that the clock repeats in autumn is given once by the
    source and cannot be placed, it is left out."""
    import pandas as pd
    local = pd.to_datetime(pd.Series(col).reset_index(drop=True))
    if local.dt.tz is not None:
        local = local.dt.tz_localize(None)
    zoned = local.dt.tz_localize("America/Sao_Paulo", ambiguous="NaT", nonexistent="NaT")
    ok = zoned.notna().to_numpy()
    when = np.zeros(len(local), dtype=np.int64)
    when[ok] = zoned[ok].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64").to_numpy()
    return when, ok


def subsystem_items(balance):
    """Hourly energy balance -> one item per subsystem (and one for the interconnected
    system): its load, generation by source and its interchange."""
    for code, g in balance.groupby(balance["id_subsistema"].astype(str).str.strip(), sort=True):
        when, ok = brazil_seconds(g["din_instante"])
        columns = {c: v[ok] for c, v in numeric(g, [c for c, *_ in ONS_BALANCE]).items()}
        start, grid = on_axis(when[ok], columns, 3600)
        yield {"id": f"BR-{code}", "start": start,
               "channels": [(name, grid[col], unit, role) for col, name, unit, role in ONS_BALANCE if col in grid]}


def subsystem_daily_items(load, inflow=None, storage=None):
    """Daily tables by subsystem -> one item each: the day's load, the energy of the natural
    inflows to its reservoirs (gross and storable) and the energy stored in them."""
    code = lambda f: f["id_subsistema"].astype(str).str.strip()
    for sub, g in load.groupby(code(load), sort=True):
        tables = [(g, "din_instante", (("val_cargaenergiamwmed", "load", "MWmed", "target"),))]
        if inflow is not None:
            tables.append((inflow[code(inflow) == sub], "ena_data", (
                ("ena_bruta_regiao_mwmed", "inflow_energy", "MWmed", "past"),
                ("ena_armazenavel_regiao_mwmed", "storable_inflow_energy", "MWmed", "past"))))
        if storage is not None:
            tables.append((storage[code(storage) == sub], "ear_data", (("ear_verif_subsistema_mwmes", "stored_energy", "MWmonth", "past"),)))
        tables = [(utc_seconds(t[date]), t, cols) for t, date, cols in tables if len(t)]
        start, end = min(int(w.min()) for w, *_ in tables), max(int(w.max()) for w, *_ in tables)
        channels = []
        for when, table, cols in tables:
            grid = on_axis(when, numeric(table, [c for c, *_ in cols]), 86400, start, end)[1]
            channels += [(name, grid[col], unit, role) for col, name, unit, role in cols if col in grid]
        yield {"id": f"BR-{sub}", "start": start, "channels": channels}


def plant_rows(frame):
    """Hourly generation rows -> (plant keys, seconds UTC, MW). A plant is its ONS code; the
    groups of small plants, which have none, are named by their label."""
    import pandas as pd
    code = frame["id_ons"].astype("string").str.strip()
    label = "PQU:" + frame["nom_usina"].astype("string").str.strip().str.upper()
    keys = code.where(code.notna() & (code != ""), label).to_numpy(dtype=object)
    when, ok = brazil_seconds(frame["din_instante"])
    values = pd.to_numeric(frame["val_geracao"], errors="coerce").to_numpy(dtype=np.float32)
    return keys[ok], when[ok], values[ok]


def programme_rows(frame):
    """Rows of the daily operation programme (plant, day, half hour 1 to 48, programmed
    generation) -> (plant keys, seconds UTC of each hour, mean programmed MW over it)."""
    import pandas as pd
    day = pd.to_datetime(frame["din_programacaodia"]).dt.normalize()
    half = pd.to_numeric(frame["num_patamar"], errors="coerce").astype("float64") - 1
    hour = day + pd.to_timedelta((half // 2).fillna(0), unit="h")
    rows = pd.DataFrame({"key": frame["cod_exibicaousina"].astype("string").str.strip().to_numpy(dtype=object),
                         "hour": hour.to_numpy(), "value": pd.to_numeric(frame["val_geracaoprogramada"], errors="coerce").to_numpy()})
    rows = rows[half.notna().to_numpy()].groupby(["key", "hour"], as_index=False)["value"].mean()
    when, ok = brazil_seconds(rows["hour"])
    return rows["key"].to_numpy(dtype=object)[ok], when[ok], rows["value"].to_numpy(dtype=np.float32)[ok]


def plant_items(generation: Scatter, programme: Scatter = None):
    """One item per plant on an hourly axis: its generation and, where the daily programme
    names the same plant, the generation programmed for it the day before."""
    for key in sorted(generation.rows):
        parts = [("generation", *generation.take(key), "MWmed", "target")]
        if programme is not None and key in programme.rows:
            parts.append(("programmed_generation", *programme.take(key), "MWmed", "known"))
        item = item_of(str(key), generation.start, generation.step, parts)
        if item is not None:
            yield item


def reservoir_items(hydro, inflow=None, storage=None):
    """Daily tables by reservoir -> one item each: natural inflow, the other flows in and
    out, levels and useful volume, and, joined on the plant's planning code, the energy of
    its natural inflow and the energy it stores. Raises when a table given joins nothing."""
    joined = {"inflow": 0, "storage": 0}
    for res, g in hydro.groupby(hydro["id_reservatorio"].astype(str).str.strip(), sort=True):
        when = utc_seconds(g["din_instante"])
        start, grid = on_axis(when, numeric(g, [c for c, *_ in ONS_HYDRO]), 86400)
        end = start + (len(grid["val_vazaonatural"]) - 1) * 86400
        channels = [(name, grid[col], unit, role) for col, name, unit, role in ONS_HYDRO if col in grid]
        codes = g["cod_usina"].dropna()
        for label, table, date, cols in (("inflow", inflow, "ena_data", ONS_ENA), ("storage", storage, "ear_data", ONS_EAR)):
            if table is None or not len(codes):
                continue
            mine = table[table["cod_resplanejamento"] == int(codes.iloc[0])]
            if len(mine):
                joined[label] += 1
                x = on_axis(utc_seconds(mine[date]), numeric(mine, [c for c, *_ in cols]), 86400, start, end)[1]
                channels += [(name, x[col], unit, "past") for col, name, unit in cols if col in x]
        yield {"id": res, "start": start, "channels": channels}
    for label, table in (("inflow", inflow), ("storage", storage)):
        if table is not None and len(table) and not joined[label]:
            raise ValueError(f"ONS reservoirs: the {label} energy table joins no reservoir")


def ons_tables(package: str, raw: Path, columns=None, values=()):
    """The Parquet files of an ONS package, one frame after the other in the order of their
    names: the columns named only, those in `values` as float32 (older files store numbers
    as text)."""
    import json
    import pandas as pd
    listed = json.loads(get(f"{ONS}package_show?id={package}"))["result"]["resources"]
    urls = {r["url"].rsplit("/", 1)[-1]: r["url"] for r in listed if (r.get("format") or "").upper() == "PARQUET"}
    for path in fetch_all(urls, raw / "ons" / package, f"ONS {package}").values():
        frame = parquet(path, columns)
        for col in values:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float32")
        yield frame


def ons_subsystems(raw: Path, out: Path) -> None:
    """Brazilian subsystems: hourly load with hydro, thermal, wind and solar generation and interchange since 2000; daily load with inflow energy and stored energy."""
    import pandas as pd
    whole = lambda package: pd.concat(list(ons_tables(package, raw)), ignore_index=True)
    if not done(out, "ons_subsystem_H"):
        emit_items(out, "ons_subsystem_H", subsystem_items(whole("balanco-energia-subsistema")), "H", "energy", ONS_LICENCE, ONS_ORIGIN)
    if not done(out, "ons_subsystem_D"):
        emit_items(out, "ons_subsystem_D", subsystem_daily_items(whole("carga-energia"), whole("ena-diario-por-subsistema"),
                                                                whole("ear-diario-por-subsistema")), "D", "energy", ONS_LICENCE, ONS_ORIGIN)


def ons_plants(raw: Path, out: Path) -> None:
    """Hourly generation of every Brazilian plant since 2000 (hydro, thermal, wind, solar, nuclear), with the day-ahead operation programme of the plants it names (since October 2024)."""
    if done(out, "ons_plant_H"):
        return
    last = time.gmtime().tm_year + 1
    generation = Scatter(seconds("2000-01-01"), seconds(f"{last}-01-01"), 3600)
    programme = Scatter(seconds("2000-01-01"), seconds(f"{last}-01-01"), 3600)
    for frame in ons_tables("geracao-usina-2", raw, ["din_instante", "id_ons", "nom_usina", "val_geracao"]):
        generation.add(*plant_rows(frame))
    for frame in ons_tables("programacao_diaria", raw, ["din_programacaodia", "num_patamar", "cod_exibicaousina", "val_geracaoprogramada"]):
        programme.add(*programme_rows(frame))
    both = len(set(generation.rows) & set(programme.rows))
    print(f"ONS plants: {len(generation.rows)} with generation, {both} of them in the daily programme", flush=True)
    if programme.rows and not both:
        raise ValueError("ONS plants: the daily programme names no plant of the generation table")
    emit_items(out, "ons_plant_H", plant_items(generation, programme), "H", "energy", ONS_LICENCE, ONS_ORIGIN)


def ons_reservoirs(raw: Path, out: Path) -> None:
    """Daily state of some 170 Brazilian hydro reservoirs since 1931: natural inflow, turbined and spilled flows, level, useful volume, inflow energy and stored energy."""
    import pandas as pd
    if done(out, "ons_reservoir_D"):
        return
    def whole(package, keys, columns):
        names = [c for c, *_ in columns]
        return pd.concat(list(ons_tables(package, raw, keys + names, names)), ignore_index=True)
    emit_items(out, "ons_reservoir_D", reservoir_items(
        whole("dados-hidrologicos-res", ["id_reservatorio", "cod_usina", "din_instante"], ONS_HYDRO),
        whole("ena-diario-por-reservatorio", ["cod_resplanejamento", "ena_data"], ONS_ENA),
        whole("ear-diario-por-reservatorio", ["cod_resplanejamento", "ear_data"], ONS_EAR)), "D", "hydrology", ONS_LICENCE, ONS_ORIGIN)


# ---------------------------------------------------------------- Australia: AEMO, NEM archive
AEMO = "https://nemweb.com.au"
AEMO_ARCHIVE = "/Data_Archive/Wholesale_Electricity/MMSDM/"
AEMO_LICENCE = "AEMO Copyright Permissions (use for any purpose, with attribution)"
AEMO_FROM = (2015, 4)                   # monthly folders start in 2015; before April 2015 the
AEMO_CLOCK = 10 * 3600                  # regional demand repeats australian_electricity_demand
AEMO_START = seconds("2015-04-01") - AEMO_CLOCK     # market time is UTC+10 the whole year
AEMO_DAY_AHEAD_RUN = 18                 # the run of 12:30, the first to cover the next trading day
AEMO_REGION = (
    ("TOTALDEMAND", "load", "MW", "target"), ("AVAILABLEGENERATION", "available_generation", "MW", "past"),
    ("DISPATCHABLEGENERATION", "dispatchable_generation", "MW", "past"),
    ("NETINTERCHANGE", "net_interchange", "MW", "past"),
    ("TOTALINTERMITTENTGENERATION", "intermittent_generation", "MW", "past"),
    ("SS_SOLAR_CLEAREDMW", "semi_scheduled_solar", "MW", "past"),
    ("SS_WIND_CLEAREDMW", "semi_scheduled_wind", "MW", "past"))


def market_seconds(col) -> np.ndarray:
    """Stamps of the market clock ('2024/01/01 00:05:00', UTC+10 the whole year) -> seconds UTC."""
    import pandas as pd
    clock = lambda said: pd.to_datetime(said, format="%Y/%m/%d %H:%M:%S").astype("datetime64[s]").astype("int64") - AEMO_CLOCK
    return said_once(col, clock)


def mms_rows(frame, stamp: str):
    """The data rows of a market table (first column 'D': the others are the header and
    the end-of-report line) outside interventions, with `end`: the seconds UTC at which the
    interval of each row ends. Rows that end before April 2015 are left out."""
    import pandas as pd
    frame = frame[(frame["I"] == "D").to_numpy()]
    if "INTERVENTION" in frame.columns:
        frame = frame[pd.to_numeric(frame["INTERVENTION"], errors="coerce").to_numpy() == 0]
    frame = frame.assign(end=market_seconds(frame[stamp]))
    return frame[frame["end"] > AEMO_START]


def dispatch_rows(frame, stamp: str, values):
    """A dispatch table -> its rows in a compact frame: REGIONID, `end` (seconds UTC at
    which the interval ends) and the named columns it has, as float32."""
    import pandas as pd
    rows = mms_rows(frame, stamp)
    return pd.DataFrame({"REGIONID": rows["REGIONID"].astype(str).to_numpy(), "end": rows["end"].to_numpy(),
                         **numeric(rows, values)})


def day_ahead_rows(frame, value: str):
    """Pre-dispatch rows (every run, every half hour it looks at) -> the day-ahead forecast:
    of each run of 12:30, the first to reach the end of the next trading day, the half hours
    of that next trading day (04:30 to 04:00), 16 to 40 hours ahead. Returns a compact
    frame (REGIONID, end, value)."""
    import pandas as pd
    rows = mms_rows(frame, "DATETIME")
    run = said_once(rows["PREDISPATCHSEQNO"], lambda said: pd.to_numeric(said, errors="coerce").fillna(0).astype("int64"))
    day = said_once(pd.Series(run // 100), lambda said: pd.to_datetime(said, format="%Y%m%d", errors="coerce")
                    .astype("datetime64[s]").astype("int64"))
    keep = (run % 100 == AEMO_DAY_AHEAD_RUN) & (day != NO_STAMP) & (rows["end"].to_numpy() > day + 86400 + 4 * 3600 - AEMO_CLOCK)
    rows = rows[keep]
    return pd.DataFrame({"REGIONID": rows["REGIONID"].astype(str).to_numpy(), "end": rows["end"].to_numpy(),
                         "value": numeric(rows, [value])[value]})


def region_items(price, demand, price_forecast=None, demand_forecast=None, rooftop=None):
    """Compact dispatch frames (dispatch_rows, day_ahead_rows) -> one item per region of
    the market on a 5-minute axis: demand and price, the day-ahead pre-dispatch forecasts of
    both (half-hourly, held over their six intervals), then availability, interchange,
    intermittent generation and rooftop solar (half-hourly too)."""
    step = 300
    for region in sorted(set(demand["REGIONID"]) | set(price["REGIONID"])):
        d, p = demand[demand["REGIONID"] == region], price[price["REGIONID"] == region]
        ends = np.concatenate([d["end"].to_numpy(), p["end"].to_numpy()])
        start, end = int(ends.min()) - step, int(ends.max()) - step
        n = (end - start) // step + 1
        grid = on_axis(d["end"].to_numpy() - step, numeric(d, [c for c, *_ in AEMO_REGION]), step, start, end)[1]
        rrp = on_axis(p["end"].to_numpy() - step, numeric(p, ["RRP"]), step, start, end)[1]["RRP"]
        channels = [("load", grid["TOTALDEMAND"], "MW", "target"), ("price", rrp, "AUD/MWh", "target")]
        for name, table, unit in (("load_forecast_day_ahead", demand_forecast, "MW"),
                                  ("price_forecast_day_ahead", price_forecast, "AUD/MWh")):
            if table is not None and len(table):
                mine = table[table["REGIONID"] == region]
                channels.append((name, held_before(mine["end"].to_numpy(), mine["value"].to_numpy(), start, n, step, 1800),
                                 unit, "known"))
        channels += [(name, grid[col], unit, role) for col, name, unit, role in AEMO_REGION[1:] if col in grid]
        if rooftop is not None and len(rooftop):
            mine = rooftop[rooftop["REGIONID"] == region]
            if len(mine):                           # two estimates per half hour: the better one
                mine = mine.sort_values("QI").drop_duplicates("end", keep="last")
                channels.append(("rooftop_solar", held_before(mine["end"].to_numpy(), mine["POWER"].to_numpy(),
                                                              start, n, step, 1800), "MW", "past"))
        yield {"id": str(region), "start": start, "channels": channels}


def scada_rows(frame):
    """Unit SCADA rows -> (unit ids, seconds UTC of each 5-minute interval's start, MW)."""
    rows = mms_rows(frame, "SETTLEMENTDATE")
    return rows["DUID"].astype(str).to_numpy(dtype=object), rows["end"].to_numpy() - 300, numeric(rows, ["SCADAVALUE"])["SCADAVALUE"]


def unit_items(grid: Scatter):
    """One item per generating unit: its output every five minutes."""
    for unit in sorted(grid.rows):
        item = item_of(str(unit), grid.start, grid.step, [("generation", *grid.take(unit), "MW", "target")])
        if item is not None:
            yield item


def aemo_links(url: str) -> dict:
    """{name: url} of what a folder of the archive lists."""
    page = get(url).decode("utf-8", "replace")
    return {name: AEMO + href for href, name in re.findall(r'<A HREF="([^"]+)">([^<]+)</A>', page, flags=re.I)}


def aemo_table(links: dict, table: str) -> list:
    """The files of one table among a folder's links, under both ways the archive has named
    them (PUBLIC_DVD_TABLE_yyyymm010000.zip, then PUBLIC_ARCHIVE#TABLE#FILE01#yyyymm010000.zip,
    with #ALL for the whole pre-dispatch), in order."""
    wanted = re.compile(rf"PUBLIC_(DVD_|ARCHIVE#){table}(#ALL)?(#FILE\d+)?[_#]\d{{12}}\.zip$", flags=re.I)
    return [links[name] for name in sorted(links) if wanted.match(name)]


def aemo_months() -> list:
    """[(year, month, url of the month's folder)] the archive has from April 2015 on."""
    months, this_year = [], time.gmtime().tm_year
    for year in range(AEMO_FROM[0], this_year + 1):
        try:
            links = aemo_links(f"{AEMO}{AEMO_ARCHIVE}{year}/")
        except Exception:
            if year < this_year:                    # a past year that cannot be listed is a hole: stop
                raise
            continue                                # the folder of a year opens some weeks into it
        for name in sorted(links):
            found = re.fullmatch(rf"MMSDM_{year}_(\d\d)", name)
            if found and (year, int(found.group(1))) >= AEMO_FROM:
                months.append((year, int(found.group(1)), f"{AEMO}{AEMO_ARCHIVE}{year}/{name}/MMSDM_Historical_Data_SQLLoader/"))
    if len(months) < 12:
        raise IOError(f"AEMO archive: {len(months)} monthly folders listed")
    return months


MMS_TEXT = ("I", "REGIONID", "DUID", "SETTLEMENTDATE", "DATETIME", "INTERVAL_DATETIME", "PREDISPATCHSEQNO")


def mms_read(paths, columns, chunksize: int = None):
    """Frames of the tables zipped at `paths`, the named columns only: stamps and
    identifiers as categories, the rest as float32. The first line of a file (its 'C'
    record) is skipped, the second names the columns."""
    import zipfile
    import pandas as pd
    kinds = {c: "category" if c in MMS_TEXT else "float32" for c in columns}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                with z.open(member) as f:
                    read = pd.read_csv(f, skiprows=1, usecols=lambda c: c in kinds, dtype=kinds, chunksize=chunksize)
                    yield from ([read] if chunksize is None else read)


def aemo_fetch(urls, raw: Path, month: str) -> list:
    return [fetch(url, raw / "aemo" / month / re.sub(r"%23|#", "_", url.rsplit("/", 1)[-1]), timeout=3600) for url in urls]


def aemo_regions(raw: Path, out: Path) -> None:
    """Five regions of the Australian market every 5 minutes since April 2015: demand and price with their day-ahead pre-dispatch forecasts, availability, interchange, rooftop solar."""
    import pandas as pd
    if done(out, "aemo_region_5T"):
        return
    # folder, then columns: record type, stamp, region, intervention (rooftop has none: a
    # placeholder the files do not carry), values; the pre-dispatch tables end with their stamp
    tables = {"DISPATCHPRICE": ("DATA/", ["I", "SETTLEMENTDATE", "REGIONID", "INTERVENTION", "RRP"]),
              "DISPATCHREGIONSUM": ("DATA/", ["I", "SETTLEMENTDATE", "REGIONID", "INTERVENTION"] + [c for c, *_ in AEMO_REGION]),
              "ROOFTOP_PV_ACTUAL": ("DATA/", ["I", "INTERVAL_DATETIME", "REGIONID", "INTERVENTION", "POWER", "QI"]),
              "PREDISPATCHPRICE": ("PREDISP_ALL_DATA/", ["I", "PREDISPATCHSEQNO", "REGIONID", "INTERVENTION", "RRP", "DATETIME"]),
              "PREDISPATCHREGIONSUM": ("PREDISP_ALL_DATA/", ["I", "PREDISPATCHSEQNO", "REGIONID", "INTERVENTION", "TOTALDEMAND", "DATETIME"])}
    months = aemo_months()
    parts, came = {t: [] for t in tables}, {t: 0 for t in tables}
    for year, month, base in months:
        links = {}
        for folder in ("DATA/", "PREDISP_ALL_DATA/"):
            try:
                links[folder] = aemo_links(base + folder)
            except Exception as e:
                print(f"AEMO {year}-{month:02d} {folder}: {e!r}", flush=True)
                links[folder] = {}
        for table, (folder, columns) in tables.items():
            try:
                paths = aemo_fetch(aemo_table(links[folder], table), raw, f"{year}_{month:02d}")
                if table.startswith("PREDISPATCH"):
                    frames = [day_ahead_rows(chunk, columns[-2]) for chunk in mms_read(paths, columns, chunksize=1_000_000)]
                else:
                    frames = [dispatch_rows(frame, columns[1], columns[4:]) for frame in mms_read(paths, columns)]
            except Exception as e:
                print(f"AEMO {year}-{month:02d} {table}: {e!r}", flush=True)
                continue
            parts[table] += frames
            came[table] += bool(frames)
    print(f"AEMO regions: {len(months)} months, files found: {came}", flush=True)
    for table in ("DISPATCHPRICE", "DISPATCHREGIONSUM", "PREDISPATCHPRICE", "PREDISPATCHREGIONSUM"):
        if came[table] < 0.8 * len(months):
            raise IOError(f"AEMO {table}: {came[table]} of {len(months)} months")
    whole = {t: pd.concat(frames, ignore_index=True) if frames else None for t, frames in parts.items()}
    emit_items(out, "aemo_region_5T", region_items(whole["DISPATCHPRICE"], whole["DISPATCHREGIONSUM"], whole["PREDISPATCHPRICE"],
                                                  whole["PREDISPATCHREGIONSUM"], whole["ROOFTOP_PV_ACTUAL"]),
               "5T", "energy", AEMO_LICENCE, "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/")


def aemo_units(raw: Path, out: Path) -> None:
    """Output of every generating unit of the Australian market every 5 minutes since April 2015 (SCADA, some 500 units)."""
    if done(out, "aemo_unit_5T"):
        return
    months = aemo_months()
    (year, month, _), came = months[-1], 0
    grid = Scatter(AEMO_START, seconds(f"{year + month // 12}-{month % 12 + 1:02d}-01") - AEMO_CLOCK, 300)
    for year, month, base in months:
        try:
            paths = aemo_fetch(aemo_table(aemo_links(base + "DATA/"), "DISPATCH_UNIT_SCADA"), raw, f"{year}_{month:02d}")
            for frame in mms_read(paths, ["I", "SETTLEMENTDATE", "DUID", "SCADAVALUE"]):
                grid.add(*scada_rows(frame))
            came += bool(paths)
        except Exception as e:
            print(f"AEMO {year}-{month:02d} unit SCADA: {e!r}", flush=True)
    print(f"AEMO units: {came} of {len(months)} months, {len(grid.rows)} units", flush=True)
    if came < 0.8 * len(months):
        raise IOError(f"AEMO unit SCADA: {came} of {len(months)} months")
    emit_items(out, "aemo_unit_5T", unit_items(grid), "5T", "energy", AEMO_LICENCE,
               "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/")


# ---------------------------------------------------------------- New Zealand: EMI
EMI = "https://emidatasets.blob.core.windows.net/publicdata"
EMI_LICENCE = "CC-BY-4.0"
EMI_ORIGIN = "https://www.emi.ea.govt.nz/Wholesale/Datasets"
EMI_HYDRO = "Datasets/Environment/HydrologicalModellingDataset/"
EMI_SITES = {"TKA": "TEK", "OHA": "OHU"}       # Tekapo and Ohau: one code in the flow files, another for storage and spill


def trading_rows(frame):
    """Generation rows (one per plant, connection point, fuel and trading day, with the kWh
    of each trading period in TP1 to TP50) -> (keys 'point|plant|fuel', seconds UTC of each
    half hour, kWh), summed where a key has several rows for a day."""
    import pandas as pd
    date = next(c for c in frame.columns if c.lower() == "trading_date")
    periods = [c for c in frame.columns if re.fullmatch(r"TP\d+", c)]
    key = frame["POC_Code"].astype(str) + "|" + frame["Gen_Code"].astype(str) + "|" + frame["Fuel_Code"].astype(str)
    wide = frame[periods].apply(pd.to_numeric, errors="coerce").groupby([key.to_numpy(), frame[date].to_numpy()]).sum(min_count=1)
    long = wide.stack().reset_index()
    long.columns = ["key", "day", "period", "value"]
    when = local_period_seconds(long["day"], long["period"].str.slice(2).astype(int).to_numpy(), "Pacific/Auckland")
    return long["key"].to_numpy(dtype=object), when, long["value"].to_numpy(dtype=np.float32)


def price_rows(frame):
    """Final prices (trading day, period, connection point, $/MWh) -> (points, seconds UTC, price)."""
    when = local_period_seconds(frame["TradingDate"], frame["TradingPeriod"].to_numpy(), "Pacific/Auckland")
    return (frame["PointOfConnection"].to_numpy(dtype=object), when,
            numeric(frame, ["DollarsPerMegawattHour"])["DollarsPerMegawattHour"])


def node_items(prices: Scatter, generation: Scatter):
    """One item per connection point of the grid on a half-hourly axis: its final price and
    the output of each plant (and fuel) that injects there."""
    plants = {}
    for key in sorted(generation.rows):
        plants.setdefault(key.split("|")[0], []).append(key)
    for point in sorted(set(prices.rows) | set(plants)):
        parts = [("price", *prices.take(point), "NZD/MWh", "target")] if point in prices.rows else []
        for key in plants.get(point, []):
            _, plant, fuel = key.split("|")
            parts.append((f"generation_{slug(plant)}_{slug(fuel)}", *generation.take(key), "kWh", "target"))
        item = item_of(str(point), prices.start, prices.step, parts)
        if item is not None:
            yield item


def hydro_channels(frame, label: str, role: str):
    """A file of the hydrological dataset (Date, Time, one or more daily values named with
    their unit in brackets, QualityCode; rows in no order) -> (seconds of each day,
    [(channel, values, unit, role)]): the channel is the file's label, followed by the name
    of the column when the file has several."""
    days = utc_seconds(frame["Date"])
    columns = [c for c in frame.columns if c not in ("Date", "Time", "QualityCode")]
    channels = []
    for col in columns:
        unit = re.search(r"\(([^)]*)\)", col)
        name = label if len(columns) == 1 else f"{label}_{slug(re.sub(r'\([^)]*\)', '', col))}"
        channels.append((name, numeric(frame, [col])[col], unit.group(1).replace("³", "3") if unit else "", role))
    return days, channels


def hydro_name(name: str):
    """'SI_PKI_Actual_LakePukaki_Inflow_98614(2).csv' -> ('SI', 'PKI', 'Actual_LakePukaki_Inflow'):
    island, site and what the series is, without the number of its recorder."""
    island, site, label = re.fullmatch(r"([A-Z]{2})_([A-Z]+)_(.+)\.csv", name).groups()
    return island, site, re.sub(r"_\d+\(\d+\)$", "", label)


def hydro_items(tables):
    """[(kind, island, site, label, frame)] -> one item per hydro site on a daily axis: the
    flow series of the site (natural and actual inflows, tributary flows), the level and
    storage of its lake, its spill. A flow file without a site ('NA': a river with no
    scheme) is an item of its own."""
    sites = {}
    for kind, island, site, label, frame in tables:
        site = EMI_SITES.get(site, site)
        key = f"{island}_{site}" if site != "NA" else f"{island}_{label}"
        role = "target" if kind == "flow" else "past"
        sites.setdefault(key, []).append(hydro_channels(frame, slug(label), role))
    for key in sorted(sites):
        start = min(int(days[days != NO_STAMP].min()) for days, _ in sites[key])
        end = max(int(days.max()) for days, _ in sites[key])
        channels = []
        for days, found in sites[key]:
            for name, values, unit, role in found:
                channels.append((name, on_axis(days, {"x": values}, 86400, start, end)[1]["x"], unit, role))
        yield {"id": key, "start": start, "channels": channels}


def emi_blobs(prefix: str) -> list:
    """Names of the files under a prefix of the public container, every page, sorted."""
    import urllib.parse
    names, marker = [], None
    while True:
        url = f"{EMI}?restype=container&comp=list&prefix={urllib.parse.quote(prefix)}"
        page = get(url + (f"&marker={urllib.parse.quote(marker)}" if marker else "")).decode("utf-8", "replace")
        names += [n for n, size in re.findall(r"<Blob><Name>([^<]+)</Name>.*?<Content-Length>(\d+)</Content-Length>", page, flags=re.S)
                  if int(size) > 0]
        more = re.search(r"<NextMarker>([^<]+)</NextMarker>", page)
        if not more:
            return sorted(names)
        marker = more.group(1)


def emi_files(prefix: str, pattern: str, raw: Path, what: str) -> dict:
    import urllib.parse
    urls = {name.rsplit("/", 1)[-1]: f"{EMI}/{urllib.parse.quote(name)}" for name in emi_blobs(prefix) if re.search(pattern, name)}
    return fetch_all(urls, raw / "emi" / what, f"EMI {what}")


def emi_nodes(raw: Path, out: Path) -> None:
    """Half-hourly final price at every connection point of the New Zealand grid since 1996, with the output of the plants that inject there."""
    import pandas as pd
    if done(out, "emi_node_30T"):
        return
    prices = emi_files("Datasets/Wholesale/DispatchAndPricing/FinalEnergyPrices/ByMonth/", r"/\d{6}_FinalEnergyPrices\.csv$", raw, "prices")
    plants = emi_files("Datasets/Wholesale/Generation/Generation_MD/", r"/\d{6}_Generation_MD\.csv$", raw, "generation")
    first, last = min(min(prices), min(plants))[:6], max(max(prices), max(plants))[:6]
    start = int(local_period_seconds([f"{first[:4]}-{first[4:]}-01"], [1], "Pacific/Auckland")[0])
    end = int(local_period_seconds([f"{int(last[:4]) + int(last[4:]) // 12}-{int(last[4:]) % 12 + 1:02d}-01"], [1], "Pacific/Auckland")[0])
    price, generation = Scatter(start, end, 1800), Scatter(start, end, 1800)
    for path in prices.values():
        price.add(*price_rows(pd.read_csv(path)))
    for path in plants.values():
        generation.add(*trading_rows(pd.read_csv(path)))
    both = len({k.split("|")[0] for k in generation.rows} & set(price.rows))
    print(f"EMI: {len(price.rows)} points with a price, {len(generation.rows)} plant series, at {both} priced points", flush=True)
    emit_items(out, "emi_node_30T", node_items(price, generation), "30T", "energy", EMI_LICENCE, EMI_ORIGIN)


def emi_hydro(raw: Path, out: Path) -> None:
    """Daily inflows of New Zealand's hydro schemes since the 1930s, with the level and storage of their lakes and their spill."""
    import pandas as pd
    if done(out, "emi_hydro_D"):
        return
    wanted = {"flow": r"/2_Flows_\d+/(?:DerivedTributoryFlows/)?[A-Z]{2}_[A-Z]+_[^/]+\.csv$",
              "storage": r"/3_StorageAndSpill_\d+/3_1_Storage/[A-Z]{2}_[A-Z]+_Storage_[^/]+\.csv$",
              "spill": r"/3_StorageAndSpill_\d+/3_2_Spill/[A-Z]{2}_[A-Z]+_Spill_[^/]+\.csv$"}
    tables = []
    for kind, pattern in wanted.items():
        for name, path in emi_files(EMI_HYDRO, pattern, raw, f"hydro_{kind}").items():
            tables.append((kind, *hydro_name(name), pd.read_csv(path)))
    emit_items(out, "emi_hydro_D", hydro_items(tables), "D", "hydrology", EMI_LICENCE,
               "https://www.emi.ea.govt.nz/Environment/Datasets/HydrologicalModellingDataset")


FETCHERS = {f.__name__: f for f in (rte_eco2mix, neso_gb, neso_frequency, elexon_units, energinet, energinet_municipalities,
                                    ons_subsystems, ons_plants, ons_reservoirs, aemo_regions, aemo_units, emi_nodes, emi_hydro)}
