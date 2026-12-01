"""
Collectors of the fourth batch, sites: a meter, a plant, a turbine or a feeder with what
drives it (the weather of its site, a tariff, a calendar, a planned price), kept as items.
Buildings (BDG-2, I-BLEND), photovoltaic systems (PVDAQ), wind turbines (Hill of Towie,
CARE to Compare), wind and solar farms (Chinese State Grid), households and smart meters
(HEAPO, iFlex, GoiEner, Ireland, Smart Grid Smart City, CKW), district heating meters
(Aalborg), vehicle charging (UrbanEV), grid points (Liander 2024). Licences, exclusions and
transformations: docs/DATA_d.md.

Time stamps are kept as their source writes them (a zone is dropped, the wall clock stays):
the first step of an item is the first stamp read, be it the start or the end of its period.
"""

import io
import re
import struct
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get

ZENODO = "https://zenodo.org/api/records/{}/files/{}/content"
FIGSHARE = "https://ndownloader.figshare.com/files/{}"
OEDI = "https://oedi-data-lake.s3.amazonaws.com/"
SEED = 20261129
MAX_STEPS = 60_000_000                  # an axis longer than this is a wrong stamp, not a series


# ---------------------------------------------------------------- shared: clocks and axes
def seconds_of(column, fmt=None) -> np.ndarray:
    """Time stamps (strings or datetimes) as whole seconds since 1970 of their wall clock: a
    zone, when the source writes one, is dropped without shifting the hours. Integers are
    seconds already."""
    import pandas as pd
    t = column if isinstance(column, pd.Series) else pd.Series(column)
    if pd.api.types.is_integer_dtype(t):
        return t.to_numpy(np.int64)
    if not pd.api.types.is_datetime64_any_dtype(t):
        try:
            t = pd.to_datetime(t, format=fmt)
        except ValueError:
            if fmt is not None:
                raise
            # One column written two ways (midnight as a bare day among full stamps): each on its own.
            t = pd.to_datetime(t, format="mixed", yearfirst=True)
    if t.dt.tz is not None:
        t = t.dt.tz_localize(None)
    return t.astype("datetime64[s]").astype("int64").to_numpy()


def seconds_by_value(column, fmt=None) -> np.ndarray:
    """seconds_of through the distinct stamps: a long table repeats a few thousand of them."""
    import pandas as pd
    codes, values = pd.factorize(column)
    if (codes < 0).any():
        raise ValueError("a row without a time stamp")
    values = pd.Series(values)
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(values.cat.categories.dtype)
    return seconds_of(values, fmt)[codes]


def on_grid(when, values, step: int):
    """Rows read at `when` (seconds) -> (first step in seconds, [T, k] float32 on a regular
    axis of `step` seconds from the first to the last row). A step nothing was read at is
    NaN; several rows inside one step are averaged (a finer source, a repeated hour)."""
    when = np.asarray(when, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    values = values[:, None] if values.ndim == 1 else values
    at = when // step
    first = int(at.min())
    at = at - first
    n = int(at.max()) + 1
    if n > MAX_STEPS:
        raise ValueError(f"an axis of {n} steps of {step} s: a stamp is wrong")
    out = np.full((n, values.shape[1]), np.nan, dtype=np.float32)
    for j in range(values.shape[1]):
        ok = np.isfinite(values[:, j])
        count = np.bincount(at[ok], minlength=n)
        total = np.bincount(at[ok], weights=values[ok, j], minlength=n)
        seen = count > 0
        out[seen, j] = total[seen] / count[seen]
    return first * step, out


def read_at(first: int, n: int, step: int, other_first: int, other_step: int, other: np.ndarray):
    """A table on another axis (as coarse or coarser) read at each of the n steps of an axis:
    a coarse value is repeated over the steps it covers, NaN where the table does not reach."""
    at = (first + step * np.arange(n, dtype=np.int64) - other_first) // other_step
    ok = (at >= 0) & (at < len(other))
    out = np.full((n, other.shape[1]), np.nan, dtype=np.float32)
    out[ok] = other[at[ok]]
    return out


def numbers(frame, columns) -> np.ndarray:
    """[rows, k] float64 of the named columns, NaN for a column the frame lacks or a cell
    that is not a number."""
    import pandas as pd
    return np.stack([pd.to_numeric(frame[c], errors="coerce").to_numpy(np.float64) if c in frame
                     else np.full(len(frame), np.nan) for c in columns], axis=1)


def member(z, tail: str) -> str:
    """The one member of an archive whose name ends with `tail`."""
    found = [n for n in z.namelist() if n.endswith(tail) and "__MACOSX" not in n]
    if len(found) != 1:
        raise ValueError(f"{len(found)} members end with {tail!r}")
    return found[0]


def bucket(prefix: str, delimiter: str = ""):
    """(sub-prefixes, [(key, size)]) under a prefix of the public OEDI bucket, all pages, sorted."""
    import urllib.parse
    prefixes, keys, token = [], [], None
    while True:
        url = f"{OEDI}?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if delimiter:
            url += "&delimiter=" + urllib.parse.quote(delimiter)
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        page = get(url).decode()
        prefixes += [x for x in re.findall(r"<Prefix>([^<]+)</Prefix>", page) if x != prefix]
        keys += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", page)]
        more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", page)
        if not more:
            return sorted(prefixes), sorted(keys)
        token = more.group(1)


# ---------------------------------------------------------------- buildings with site weather
BDG2 = ZENODO.format(3887306, "buds-lab/building-data-genome-project-2-v1.0.zip")
BDG2_METERS = ("electricity", "chilledwater", "hotwater", "steam", "gas", "water", "irrigation", "solar")
BDG2_WEATHER = (("airTemperature", "temperature", "degC"), ("dewTemperature", "dew_point", "degC"),
                ("cloudCoverage", "cloud_cover", "okta"), ("precipDepth1HR", "precipitation", "mm"),
                ("seaLvlPressure", "pressure", "hPa"), ("windDirection", "wind_direction", "deg"),
                ("windSpeed", "wind_speed", "m/s"))
# Electricity meters of these sites are in the base corpus already (bdg-2 of BuildingsBench,
# the ProEnFo sets), there as targets alone: they come again here with their weather, in a
# subset of their own so that either copy can be dropped at the merge.
BDG2_HELD = ("Bear", "Fox", "Panther", "Rat", "Bull", "Cockatoo", "Hog")


def bdg2_items(meter: str, readings, weather, held: bool):
    """One table of a meter type (a `timestamp` column and one column per building, named
    <Site>_<use>_<name>) and the weather table of all sites -> one item per meter on the
    hourly axis of the table: its readings, and the weather of its site as drivers. With
    `held`, only the electricity meters of the sites the base corpus has; without, the rest.
    A trace of rain, written -1 by the weather service, is 0."""
    first, grid = on_grid(seconds_of(readings["timestamp"]), numbers(readings, readings.columns[1:]), 3600)
    names = [c for c, _, _ in BDG2_WEATHER]
    drivers = {}
    for site, rows in weather.groupby("site_id", sort=True):
        w_first, w = on_grid(seconds_of(rows["timestamp"]), numbers(rows, names), 3600)
        w = read_at(first, len(grid), 3600, w_first, 3600, w)
        rain = names.index("precipDepth1HR")
        w[w[:, rain] < 0, rain] = 0.0
        drivers[site] = w
    for j, column in enumerate(readings.columns[1:]):
        site = column.split("_")[0]
        if (meter == "electricity" and site in BDG2_HELD) != held:
            continue
        if site not in drivers or not np.isfinite(drivers[site][:, 0]).mean() > 0.5:
            raise ValueError(f"{column}: no weather for site {site}")
        yield {"id": f"{meter}_{column}", "start": first,
               "channels": [(meter, grid[:, j], "", "target")] +
                           [(name, drivers[site][:, k], unit, "known") for k, (_, name, unit) in enumerate(BDG2_WEATHER)]}


def bdg2(raw: Path, out: Path) -> None:
    """Hourly meters of the 1,636 buildings of the Building Data Genome Project 2 (19 sites,
    2016-2017: electricity, chilled and hot water, steam, gas, water, irrigation, solar), each
    with the weather of its site."""
    subsets = {"bdg2_sites_H": False, "bdg2_sites_held_H": True}
    if all(done(out, s) for s in subsets):
        return
    import zipfile
    import pandas as pd
    z = zipfile.ZipFile(fetch(BDG2, raw / "bdg2" / "building-data-genome-project-2-v1.0.zip", timeout=3600))
    tables = {m: member(z, f"data/meters/cleaned/{m}_cleaned.csv") for m in BDG2_METERS}
    small = [n for n in tables.values() if z.getinfo(n).file_size < 100_000]
    if small:                               # the Git repository itself serves 130-byte pointers
        raise IOError(f"bdg2: {small} are not data files")
    with z.open(member(z, "data/weather/weather.csv")) as f:
        weather = pd.read_csv(f)
    for subset, held in subsets.items():
        if done(out, subset):
            continue

        def items():
            for meter in ("electricity",) if held else BDG2_METERS:
                with z.open(tables[meter]) as f:
                    yield from bdg2_items(meter, pd.read_csv(f), weather, held)

        emit_items(out, subset, items(), "H", "buildings", "CC-BY-4.0", "https://zenodo.org/records/3887306")


IBLEND = {"energy": 10797959, "occupancy": 10797971, "calendar": 10797956}
# file of the energy archive -> file of the occupancy archive (Wi-Fi counts of the same building)
IBLEND_BUILDINGS = {"acad_build_mains": "ACB", "boys_hostel_mains": "BH", "boys_hostel_ups": "BH",
                    "girls_hostel_mains": "GH", "girls_hostel_ups": "GH", "lecture_build_mains": "LCB",
                    "library_build_mains": "LB", "mess_build_mains": "DB", "facilities_build_mains": "SRB",
                    "transformer_1": None, "transformer_2": None, "transformer_3": None}
IBLEND_ELECTRIC = (("power", "power", "W", "target"), ("current", "current", "A", "past"),
                   ("voltage", "voltage", "V", "past"), ("frequency", "frequency", "Hz", "past"),
                   ("power_factor", "power_factor", "", "past"))
IST = 19800                             # the campus clock is UTC+5:30 all year


def iblend_item(name: str, meter, occupancy, calendar):
    """One meter of the campus (a frame with a Unix `timestamp` and power, current, voltage,
    frequency, power factor) -> an item on a one-minute axis, with the Wi-Fi head count of
    its building (read every 10 minutes, repeated over its minutes; None for a transformer)
    and the academic calendar of the day (working day; high or low activity), both repeated
    over the minutes of the local day."""
    first, grid = on_grid(numbers(meter, ["timestamp"])[:, 0].astype(np.int64),
                          numbers(meter, [c for c, _, _, _ in IBLEND_ELECTRIC]), 60)
    n = len(grid)
    channels = [(label, grid[:, j], unit, role) for j, (_, label, unit, role) in enumerate(IBLEND_ELECTRIC)]
    if occupancy is not None:
        o_first, o = on_grid(numbers(occupancy, ["timestamp"])[:, 0].astype(np.int64),
                             numbers(occupancy, ["occupancy_count"]), 600)
        channels.append(("occupancy", read_at(first, n, 60, o_first, 600, o)[:, 0], "", "past"))
    day = np.stack([numbers(calendar, ["working_day"])[:, 0],
                    (calendar["activity"].astype(str).str.strip() == "H").to_numpy(np.float64)], axis=1)
    c_first, c = on_grid(seconds_of(calendar["Date"]), day, 86400)
    c = read_at(first + IST, n, 60, c_first, 86400, c)
    if not np.isfinite(c[:, 0]).any():
        raise ValueError(f"{name}: the calendar covers none of its days")
    channels += [("working_day", c[:, 0], "", "known"), ("high_activity", c[:, 1], "", "known")]
    return {"id": name, "start": first, "channels": channels}


def iblend(raw: Path, out: Path) -> None:
    """One-minute electricity of the buildings and transformers of a university campus in Delhi
    over 52 months, with the Wi-Fi occupancy of each building and the academic calendar."""
    if done(out, "iblend_T"):
        return
    import zipfile
    import pandas as pd
    z = {k: zipfile.ZipFile(fetch(FIGSHARE.format(i), raw / "iblend" / f"{k}.zip", timeout=3600))
         for k, i in IBLEND.items()}
    years = sorted(n for n in z["calendar"].namelist() if re.search(r"calender_year_\d{4}_\.csv$", n) and "__MACOSX" not in n)
    calendar = pd.concat([pd.read_csv(z["calendar"].open(n)) for n in years])

    def items():
        for name, building in IBLEND_BUILDINGS.items():
            with z["energy"].open(member(z["energy"], f"/{name}.csv")) as f:
                meter = pd.read_csv(f, na_values=["NA"])
            occupancy = None
            if building:
                with z["occupancy"].open(member(z["occupancy"], f"/{building}.csv")) as f:
                    occupancy = pd.read_csv(f, na_values=["NA"])
            yield iblend_item(name, meter, occupancy, calendar)

    emit_items(out, "iblend_T", items(), "T", "buildings", "CC0-1.0", "https://doi.org/10.6084/m9.figshare.6007637")


# ---------------------------------------------------------------- photovoltaic systems
PVDAQ_HELD = (2105, 2107, 9068)         # collected already (fetch_sources_b.pvdaq): never here
PVDAQ_TOO_LARGE = (7333, 7334, 9069)    # 930, 47 and 40 GB of combiner-level channels
PVDAQ_YEARS = 2                         # years drawn per system
PVDAQ_STEPS = {60: "pvdaq_fleet_T", 300: "pvdaq_fleet_5T", 900: "pvdaq_fleet_15T"}
# category of the system's own table of metrics -> (channel, role, units accepted, columns kept)
PVDAQ_METRICS = (("AC power", "ac_power", "target", ("W", "kW"), 4),
                 ("DC power", "dc_power", "past", ("W", "kW"), 1),
                 ("Irradiance POA", "poa_irradiance", "known", ("W/m^2",), 1),
                 ("Irradiance GHI", "ghi", "known", ("W/m^2",), 1),
                 ("Temperature ambient", "ambient_temperature", "known", ("C",), 1),
                 ("Temperature module", "module_temperature", "past", ("C",), 1),
                 ("Wind speed", "wind_speed", "known", ("m/s",), 1))


def pvdaq_systems(listed) -> list:
    """The systems to collect among those the bucket lists: not the three held already, not
    the three giants."""
    return sorted(set(int(s) for s in listed) - set(PVDAQ_HELD) - set(PVDAQ_TOO_LARGE))


def pvdaq_channels(metrics) -> list:
    """The table of metrics of a system (`standard_name` = column of its files, `common_name`
    = category, `units`) -> [(column, channel, unit, role)]: the AC power as target (the
    system-level column `ac_power` when there is one, else up to four meters or inverters),
    plane-of-array and horizontal irradiance, ambient temperature and wind as drivers, DC
    power and module temperature as measured alongside. A system without AC power has its DC
    power as target; one with neither gives nothing."""
    stem = lambda column: re.sub(r"__\d+$", "", column)
    found = []
    for category, channel, role, units, keep in PVDAQ_METRICS:
        rows = metrics[(metrics["common_name"] == category) & metrics["units"].isin(units)]
        rows = rows.sort_values("standard_name")
        whole = rows[rows["standard_name"].map(stem) == channel]
        rows = (whole if len(whole) else rows).head(keep)
        for column, unit in zip(rows["standard_name"], rows["units"]):
            found.append((column, channel if len(rows) == 1 else stem(column), unit, role))
    if not any(role == "target" for _, _, _, role in found):
        found = [(c, n, u, "target" if n == "dc_power" else r) for c, n, u, r in found]
    return found if any(role == "target" for _, _, _, role in found) else []


# What a channel of that unit can read. Outside: codes of the loggers (3276.7, 13,127) and failed
# readings (a DC power of 1.3e8 kW). The ranges are wide on purpose: some systems give kelvins or
# degrees Fahrenheit under the unit "C", and one counts its production below zero (a total of
# -8 to -24 kW that a tighter bound, or a test "near -7999", would take for the loggers' code).
PVDAQ_RANGE = {"C": (-60.0, 400.0), "W/m^2": (-100.0, 2000.0), "m/s": (0.0, 100.0), "kW": (-1e4, 1e4), "W": (-1e7, 1e7)}
PVDAQ_CODES = (-999.0, -7999.0)


def pvdaq_day(frame, columns, units):
    """One daily file -> (seconds [rows], values [rows, k]) of the wanted columns; the missing
    marker of the source (-99999), the codes of the loggers (PVDAQ_CODES, exactly) and a value
    outside PVDAQ_RANGE for the unit of its column are NaN."""
    values = numbers(frame, columns)
    lo, hi = np.array([PVDAQ_RANGE[u] for u in units]).T
    values[(values <= -99999) | np.isin(values, PVDAQ_CODES) | (values < lo) | (values > hi)] = np.nan
    return seconds_of(frame["measured_on"]), values


def pvdaq_step(when):
    """The axis a system is put on: the smallest of 1, 5, 15 minutes that holds its own
    sampling step (15 s readings are averaged per minute); None for a slower system."""
    gaps = np.diff(np.sort(when))
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return None
    return next((s for s in PVDAQ_STEPS if np.median(gaps) <= s * 1.1), None)


def pvdaq_item(system: int, year: int, days, channels, step: int):
    """The days of one year of a system -> one item on a regular axis."""
    first, grid = on_grid(np.concatenate([d[0] for d in days]), np.concatenate([d[1] for d in days]), step)
    return {"id": f"system{system}_{year}", "start": first,
            "channels": [(name, grid[:, j], unit, role) for j, (_, name, unit, role) in enumerate(channels)]}


def pvdaq_fleet(raw: Path, out: Path) -> None:
    """NREL PVDAQ, the systems logged at 1 to 15 minutes (about 160): AC power with
    plane-of-array irradiance, ambient and module temperature, two years drawn per system."""
    if all(done(out, s) for s in PVDAQ_STEPS.values()):
        return
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    listed = [m.group(1) for m in (re.search(r"metrics__system_(\d+)__", k) for k, _ in bucket("pvdaq/parquet/metrics/")[1]) if m]
    systems = pvdaq_systems(listed)
    if len(listed) < 100:
        raise IOError(f"pvdaq: {len(listed)} systems listed, about 160 expected")

    def cached(key):
        try:
            return fetch(OEDI + key, raw / "pvdaq_fleet" / key.split("pvdaq/", 1)[1])
        except Exception:
            return None

    plan, asked, came = [], 0, 0
    for system in systems:
        metrics = cached(f"pvdaq/parquet/metrics/metrics__system_{system}__part000.parquet")
        channels = pvdaq_channels(pd.read_parquet(metrics)) if metrics else []
        base = f"pvdaq/csv/pvdata/system_id={system}/"
        years = sorted(int(p.rstrip("/").rsplit("=", 1)[1]) for p in bucket(base, "/")[0]) if channels else []
        if not years:
            continue
        rng = np.random.default_rng([SEED, system])
        for year in sorted(rng.choice(years, min(PVDAQ_YEARS, len(years)), replace=False).tolist()):
            keys = [k for k, _ in bucket(f"{base}year={year}/")[1] if re.search(r"/day=\d+/[^/]+\.csv$", k)]
            with ThreadPoolExecutor(16) as pool:
                files = [p for p in pool.map(cached, keys) if p is not None]
            asked, came = asked + len(keys), came + len(files)
            step = None
            for path in files[:5]:
                step = step or pvdaq_step(seconds_of(pd.read_csv(path, usecols=["measured_on"])["measured_on"]))
            if step:
                plan.append((system, year, files, channels, step))
    print(f"pvdaq_fleet: {came} daily files of {asked}, {len(plan)} system-years of {len(systems)} systems", flush=True)
    if came < 0.8 * asked or not plan:
        raise IOError(f"pvdaq_fleet: {came} daily files came of {asked}")
    for step, subset in PVDAQ_STEPS.items():
        if done(out, subset):
            continue

        def items():
            for system, year, files, channels, s in plan:
                if s == step:
                    columns, units = [c for c, _, _, _ in channels], [u for _, _, u, _ in channels]
                    yield pvdaq_item(system, year, [pvdaq_day(pd.read_csv(p, low_memory=False), columns, units) for p in files],
                                     channels, step)

        emit_items(out, subset, items(), {60: "T", 300: "5T", 900: "15T"}[step], "energy", "CC-BY-4.0",
                   "https://data.openei.org/submissions/4568")


# ---------------------------------------------------------------- wind turbines
def turbine_items(farm: str, tables, channels, key: str, clock: str, step: int, label=str):
    """Tables of one wind farm (each with the turbine `key`, a `clock` and some of the wanted
    columns; the same turbine and stamp may come several times, with the same values) -> one
    item per turbine, every channel on one axis of `step` seconds. `channels` is
    [(column, name, unit, role)]; a column no table has is left empty (and dropped)."""
    columns = [c for c, _, _, _ in channels]
    turbines = sorted(set().union(*(set(t[key].unique().tolist()) for t in tables)))
    for turbine in turbines:
        grids = []
        for t in tables:
            rows = t[t[key] == turbine]
            if len(rows):
                grids.append(on_grid(seconds_by_value(rows[clock]), numbers(rows, columns), step))
        first = min(g[0] for g in grids)
        n = max((g[0] - first) // step + len(g[1]) for g in grids)
        merged = np.full((n, len(columns)), np.nan, dtype=np.float32)
        for g_first, g in grids:
            part = read_at(first, n, step, g_first, step, g)
            merged = np.where(np.isfinite(part), part, merged)
        yield {"id": f"{farm}_{label(turbine)}", "start": first,
               "channels": [(name, merged[:, j], unit, role) for j, (_, name, unit, role) in enumerate(channels)]}


HOT_YEARS = tuple(range(2016, 2027))
# The dated interventions and the alarms (tblAlarmLog, the shutdown durations, the dates of
# the blade retrofit) are not read: they are labels, not channels.
HOT_TABLES = {
    "tblSCTurGrid": (("wtc_ActPower_mean", "power", "kW", "target"), ("wtc_ReactPwr_mean", "reactive_power", "kVar", "past")),
    "tblSCTurbine": (("wtc_AcWindSp_mean", "wind_speed", "m/s", "known"),
                     ("wtc_ActualWindDirection_mean", "wind_direction", "deg", "known"),
                     ("wtc_GenRpm_mean", "generator_speed", "rpm", "past"),
                     ("wtc_MainSRpm_mean", "rotor_speed", "rpm", "past"),
                     ("wtc_PitcPosA_mean", "pitch", "deg", "past"),
                     ("wtc_NacelPos_mean", "nacelle_position", "deg", "past")),
    "tblSCTurTemp": (("wtc_AmbieTmp_mean", "ambient_temperature", "degC", "known"),
                     ("wtc_GeOilTmp_mean", "gear_oil_temperature", "degC", "past"),
                     ("wtc_HSGenTmp_mean", "gearbox_bearing_temperature", "degC", "past"),
                     ("wtc_GenBeGTm_mean", "generator_bearing_temperature", "degC", "past"),
                     ("wtc_Gen1U1Tm_mean", "generator_winding_temperature", "degC", "past"),
                     ("wtc_MainBTmp_mean", "main_bearing_temperature", "degC", "past"),
                     ("wtc_NacelTmp_mean", "nacelle_temperature", "degC", "past"),
                     ("wtc_HubTemp_mean", "hub_temperature", "degC", "past")),
}
HOT_FIRST_STATION = 2304509             # StationId = turbine number + 2304509 (README of the record)


def hill_of_towie(raw: Path, out: Path) -> None:
    """Ten-minute SCADA of the 21 turbines of the Hill of Towie wind farm (Scotland), 2016 to
    April 2026: power, with wind speed, direction and ambient temperature, rotor, generator,
    pitch and component temperatures."""
    if done(out, "hill_of_towie_10T"):
        return
    import zipfile
    import pandas as pd
    tables = {name: [] for name in HOT_TABLES}
    asked = came = 0
    for year in HOT_YEARS:
        z = zipfile.ZipFile(fetch(ZENODO.format(22662930, f"{year}.zip"), raw / "hill_of_towie" / f"{year}.zip", timeout=7200))
        for name, fields in HOT_TABLES.items():
            wanted = {"TimeStamp", "StationId"} | {c for c, _, _, _ in fields}
            months = sorted(n for n in z.namelist() if re.fullmatch(rf"(.*/)?{name}_{year}_\d\d\.csv", n))
            asked += 4 if year == 2026 else 12
            came += len(months)
            for month in months:
                with z.open(month) as f:
                    frame = pd.read_csv(f, usecols=lambda c: c in wanted, low_memory=False)
                if name == "tblSCTurGrid" and "wtc_ActPower_mean" not in frame:
                    raise IOError(f"hill_of_towie: {month} has no active power")
                values = [c for c in frame.columns if c not in ("TimeStamp", "StationId")]
                frame[values] = frame[values].apply(pd.to_numeric, errors="coerce").astype(np.float32)
                frame["TimeStamp"] = seconds_by_value(frame["TimeStamp"])     # 11 million stamps as text would not fit
                tables[name].append(frame)
    print(f"hill_of_towie: {came} monthly tables of {asked}", flush=True)
    if came < 0.8 * asked:
        raise IOError(f"hill_of_towie: {came} monthly tables of {asked}")
    channels = [field for fields in HOT_TABLES.values() for field in fields]
    items = turbine_items("hill_of_towie", [pd.concat(parts, ignore_index=True) for parts in tables.values()], channels,
                          "StationId", "TimeStamp", 600, lambda station: f"T{int(station) - HOT_FIRST_STATION:02d}")
    emit_items(out, "hill_of_towie_10T", items, "10T", "wind", "CC-BY-4.0", "https://zenodo.org/records/22662930")


# The three farms name their sensors differently (feature_description.csv of each). The event
# labels (event_info.csv, `train_test`) and the status of the turbine are not read.
CARE_FARMS = {
    "A": (("power_30_avg", "power", "", "target"), ("wind_speed_3_avg", "wind_speed", "m/s", "known"),
          ("sensor_1_avg", "wind_direction", "deg", "known"), ("sensor_0_avg", "ambient_temperature", "degC", "known"),
          ("sensor_52_avg", "rotor_speed", "rpm", "past"), ("sensor_18_avg", "generator_speed", "rpm", "past"),
          ("sensor_5_avg", "pitch", "deg", "past"), ("sensor_31_avg", "reactive_power", "", "past"),
          ("sensor_12_avg", "gear_oil_temperature", "degC", "past"),
          ("sensor_11_avg", "gearbox_bearing_temperature", "degC", "past"),
          ("sensor_13_avg", "generator_bearing_temperature", "degC", "past"),
          ("sensor_15_avg", "generator_winding_temperature", "degC", "past"),
          ("sensor_41_avg", "hydraulic_oil_temperature", "degC", "past"),
          ("sensor_43_avg", "nacelle_temperature", "degC", "past")),
    "B": (("power_62_avg", "power", "", "target"), ("wind_speed_61_avg", "wind_speed", "m/s", "known"),
          ("sensor_4_avg", "wind_direction", "deg", "known"), ("sensor_8_avg", "ambient_temperature", "degC", "known"),
          ("sensor_25_avg", "rotor_speed", "rpm", "past"), ("sensor_19_avg", "generator_speed", "rpm", "past"),
          ("sensor_10_avg", "pitch", "deg", "past"), ("reactive_power_11_avg", "reactive_power", "", "past"),
          ("sensor_39_avg", "gear_oil_temperature", "degC", "past"),
          ("sensor_34_avg", "gearbox_bearing_temperature", "degC", "past"),
          ("sensor_32_avg", "generator_bearing_temperature", "degC", "past"),
          ("sensor_51_avg", "rotor_bearing_temperature", "degC", "past"),
          ("sensor_40_avg", "transformer_temperature", "degC", "past"),
          ("sensor_22_avg", "hub_temperature", "degC", "past")),
    "C": (("power_6_avg", "power", "", "target"), ("wind_speed_236_avg", "wind_speed", "m/s", "known"),
          ("sensor_7_avg", "ambient_temperature", "degC", "known"),
          ("sensor_144_avg", "rotor_speed", "rpm", "past"), ("sensor_8_avg", "generator_speed", "rad/s", "past"),
          ("sensor_103_avg", "pitch", "deg", "past"), ("reactive_power_122_avg", "reactive_power", "", "past"),
          ("sensor_186_avg", "gear_oil_temperature", "degC", "past"),
          ("sensor_196_avg", "rotor_bearing_temperature", "degC", "past"),
          ("sensor_199_avg", "generator_winding_temperature", "degC", "past"),
          ("sensor_178_avg", "hydraulic_oil_temperature", "degC", "past"),
          ("sensor_191_avg", "transformer_temperature", "degC", "past"),
          ("sensor_65_avg", "hub_temperature", "degC", "past")),
}
CARE_DATASETS = 95
CARE_RANGE = {"degC": (-60.0, 300.0)}       # outside, a failed sensor: -273.15, 850, 1,044 and 3,076 degC


def care_table(table, channels):
    """An extract with the readings outside CARE_RANGE for the unit of their channel left out."""
    for column, _, unit, _ in channels:
        if unit in CARE_RANGE and column in table:
            table[column] = table[column].where(table[column].between(*CARE_RANGE[unit]))
    return table


def care(raw: Path, out: Path) -> None:
    """Ten-minute SCADA of 36 turbines of three wind farms (one onshore in Portugal, two
    offshore in Germany; CARE to Compare): power, wind, ambient temperature, rotor, generator
    and component temperatures, the 95 overlapping extracts merged per turbine."""
    if done(out, "care_wind_10T"):
        return
    import zipfile
    import pandas as pd
    z = zipfile.ZipFile(fetch(ZENODO.format(15846963, "CARE_To_Compare.zip"), raw / "care" / "CARE_To_Compare.zip", timeout=7200))
    read = 0

    def items():
        nonlocal read
        for farm, channels in CARE_FARMS.items():
            wanted = {"time_stamp", "asset_id"} | {c for c, _, _, _ in channels}
            tables = []
            for name in sorted(n for n in z.namelist() if re.search(rf"Wind Farm {farm}/datasets/\d+\.csv$", n)):
                with z.open(name) as f:
                    tables.append(care_table(pd.read_csv(f, sep=";", usecols=lambda c: c in wanted, low_memory=False), channels))
                if channels[0][0] not in tables[-1]:
                    raise IOError(f"care: {name} has no {channels[0][0]}")
            read += len(tables)
            yield from turbine_items(f"care_{farm}", tables, list(channels), "asset_id", "time_stamp", 600, lambda asset: int(asset))
        print(f"care: {read} extracts of {CARE_DATASETS}", flush=True)
        if read < 0.8 * CARE_DATASETS:
            raise IOError(f"care: {read} extracts of {CARE_DATASETS}")

    emit_items(out, "care_wind_10T", items(), "10T", "wind", "CC-BY-SA-4.0", "https://zenodo.org/records/15846963")


# ---------------------------------------------------------------- wind and solar farms
SGCC_COMMIT = "efe508dfe76b33fe437e2e6d3274534b50cc2f37"
SGCC = ("https://raw.githubusercontent.com/Bob05757/Renewable-energy-generation-input-feature-variables-analysis/"
        f"{SGCC_COMMIT}/data_processed/")
SGCC_SITES = [("wind_farms", f"Wind farm site {i} (Nominal capacity-{mw}MW).xlsx") for i, mw in enumerate((99, 200, 99, 66, 36, 96), 1)] + \
             [("solar_stations", f"Solar station site {i} (Nominal capacity-{mw}MW).xlsx") for i, mw in enumerate((50, 130, 30, 130, 110, 35, 30, 30), 1)]
EXCEL_EPOCH = 25569                     # the day number a spreadsheet gives to 1970-01-01


def xlsx_table(source):
    """The first sheet of a workbook -> (header, rows): cells as text or float, None when
    empty. Read from the archive itself (shared strings, then the sheet), nothing else."""
    import html
    import zipfile
    z = zipfile.ZipFile(source)
    text = lambda cell: html.unescape("".join(re.findall(r"<t[^>]*>([^<]*)</t>", cell)))
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        strings = [text(si) for si in re.findall(r"<si\s*/>|<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8"), flags=re.S)]
    sheet = z.read(sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]).decode("utf-8")
    table = []
    for row in re.findall(r"<row[^>]*>(.*?)</row>", sheet, flags=re.S):
        cells = {}
        for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, flags=re.S):
            letters = re.search(r'r="([A-Z]+)\d+"', attrs).group(1)
            at = 0
            for ch in letters:
                at = at * 26 + ord(ch) - 64
            value = re.search(r"<v>([^<]*)</v>", body or "")
            if 't="inlineStr"' in attrs:
                cells[at - 1] = text(body)
            elif value is not None:
                cells[at - 1] = strings[int(value.group(1))] if 't="s"' in attrs else \
                    value.group(1) if 't="str"' in attrs else float(value.group(1))
        table.append([cells.get(j) for j in range(max(cells) + 1)] if cells else [])
    return table[0], table[1:]


def sgcc_item(name: str, header, rows):
    """One farm's sheet (a time column, written as text or as a spreadsheet day number, then
    the power and the weather measured on site) -> an item on a 15-minute axis. A channel is
    named after its column, its unit read between the last brackets; the power is the target,
    the weather the drivers. Rows the authors removed leave holes; a midnight written as hour
    24 is the first step of the next day."""
    stamp = [r[0] for r in rows if r and r[0] is not None]
    text = np.array([isinstance(v, str) for v in stamp])              # one sheet may write its stamps both ways
    when = np.empty(len(stamp), dtype=np.int64)
    if text.any():                                                    # midnight is written 24:00:00 in places
        words = [v.strip() for v in stamp if isinstance(v, str)]
        late = np.array([" 24:" in v for v in words])
        when[text] = seconds_of([v.replace(" 24:", " 00:") for v in words]) + 86400 * late
    if not text.all():
        days = np.array([v for v in stamp if not isinstance(v, str)], dtype=np.float64)
        when[~text] = np.rint((days - EXCEL_EPOCH) * 86400)
    width = len(header)
    cell = lambda v: v if isinstance(v, float) else np.nan
    values = np.array([[cell(r[j]) if j < len(r) else np.nan for j in range(1, width)]
                       for r in rows if r and r[0] is not None], dtype=np.float64)
    first, grid = on_grid(when, values, 900)
    channels = []
    for j, title in enumerate(header[1:]):
        if not title:
            continue
        unit = re.findall(r"\(([^()]*)\)", title)
        label = re.sub(r"[^a-z0-9]+", "_", re.sub(r"\([^()]*\)", "", title).lower()).strip("_")
        if "hub" in label and unit and "m/s" not in unit[-1]:      # the hub's direction is titled "Wind speed" too
            label = label.replace("wind_speed", "wind_direction")
        role = "target" if label == "power" else "known"
        channels.append((label, grid[:, j], unit[-1].replace("˚", "deg").replace("°", "deg") if unit else "", role))
    if not any(role == "target" for _, _, _, role in channels):
        raise ValueError(f"{name}: no power column among {header}")
    return {"id": name, "start": first, "channels": channels}


def sgcc_renewables(raw: Path, out: Path) -> None:
    """Six wind farms and eight solar stations of the Chinese State Grid forecasting competition,
    every 15 minutes over 2019-2020: power with the weather measured on site (wind at several
    heights, irradiance, temperature, pressure, humidity)."""
    if done(out, "sgcc_renewables_15T"):
        return
    import urllib.parse

    def items():
        for folder, name in SGCC_SITES:
            path = fetch(SGCC + folder + "/" + urllib.parse.quote(name), raw / "sgcc" / folder / name)
            header, rows = xlsx_table(path)
            kind, number = re.match(r"(Wind farm|Solar station) site (\d+)", name).groups()
            yield sgcc_item(f"{kind.lower().replace(' ', '_')}_{number}", header, rows)

    emit_items(out, "sgcc_renewables_15T", items(), "15T", "energy", "CC0-1.0", "https://doi.org/10.6084/m9.figshare.17304221")


# ---------------------------------------------------------------- households with weather or prices
HEAPO_LOAD = (("kWh_received_Total", "load", "kWh", "target"), ("kWh_received_HeatPump", "heat_pump", "kWh", "target"),
              ("kWh_received_Other", "other", "kWh", "target"), ("kWh_returned_Total", "returned", "kWh", "past"))
HEAPO_RATES = {
    "heapo_15T": ("15min", 900, "hourly", 3600, (
        ("Temperature_avg_hourly", "temperature", "degC"), ("Humidity_avg_hourly", "humidity", "%"),
        ("Precipitation_total_hourly", "precipitation", "mm"), ("Sunshine_duration_hourly", "sunshine", "h"),
        ("WindSpeed_hourly", "wind_speed", "m/s"))),
    "heapo_D": ("daily", 86400, "daily", 86400, (
        ("Temperature_avg_daily", "temperature", "degC"), ("Temperature_max_daily", "temperature_max", "degC"),
        ("Temperature_min_daily", "temperature_min", "degC"), ("Humidity_avg_daily", "humidity", "%"),
        ("Precipitation_total_daily", "precipitation", "mm"), ("Sunshine_duration_daily", "sunshine", "h"))),
}


def heapo_item(household, meter, weather, step: int, weather_step: int, drivers):
    """The meter file of a household (`Timestamp`, energy received in total, by the heat pump
    and by the rest when metered apart, energy returned) and the table of its weather station
    -> an item: the loads, and the weather read at each step (an hourly value is repeated
    over its four quarter-hours). The marker of the on-site visit is not read."""
    first, grid = on_grid(seconds_of(meter["Timestamp"]), numbers(meter, [c for c, _, _, _ in HEAPO_LOAD]), step)
    w_first, w = on_grid(seconds_of(weather["Timestamp"]), numbers(weather, [c for c, _, _ in drivers]), weather_step)
    w = read_at(first, len(grid), step, w_first, weather_step, w)
    return {"id": f"household{household}", "start": first,
            "channels": [(name, grid[:, j], unit, role) for j, (_, name, unit, role) in enumerate(HEAPO_LOAD)] +
                        [(name, w[:, k], unit, "known") for k, (_, name, unit) in enumerate(drivers)]}


def heapo(raw: Path, out: Path) -> None:
    """Electricity of 1,408 households with a heat pump in the canton of Zurich (15 minutes and
    daily, 2018-2024), with the weather of the nearest of 8 stations."""
    if all(done(out, s) for s in HEAPO_RATES):
        return
    import zipfile
    import pandas as pd
    z = zipfile.ZipFile(fetch(ZENODO.format(15056919, "heapo_data.zip"), raw / "heapo" / "heapo_data.zip", timeout=3600))
    with z.open(member(z, "meta_data/households.csv")) as f:
        station = pd.read_csv(f, sep=";").set_index("Household_ID")["Weather_ID"].to_dict()
    for subset, (folder, step, w_folder, w_step, drivers) in HEAPO_RATES.items():
        if done(out, subset):
            continue
        weather = {}
        for name in z.namelist():
            found = re.search(rf"weather_data/{w_folder}/(\w+)\.csv$", name)
            if found:
                with z.open(name) as f:
                    weather[found.group(1)] = pd.read_csv(f, sep=";")
        files = sorted(n for n in z.namelist() if re.search(rf"smart_meter_data/{folder}/\d+\.csv$", n))
        if len(files) < 1000 or len(weather) < 8:
            raise IOError(f"heapo: {len(files)} meter files and {len(weather)} stations in {folder}")

        def items():
            joined = 0
            for name in files:
                household = int(Path(name).stem)
                if station.get(household) not in weather:
                    continue
                with z.open(name) as f:
                    item = heapo_item(household, pd.read_csv(f, sep=";"), weather[station[household]], step, w_step, drivers)
                joined += bool(np.isfinite(item["channels"][len(HEAPO_LOAD)][1]).any())
                yield item
            print(f"{subset}: {joined} households with weather of {len(files)} files", flush=True)
            if joined < 0.8 * len(files):
                raise IOError(f"{subset}: weather found for {joined} households of {len(files)}")

        emit_items(out, subset, items(), "15T" if step == 900 else "D", "energy", "CC-BY-4.0", "https://zenodo.org/records/15056919")


def iflex_items(frame):
    """Rows of the iFlex experiment (household `ID`, hour `From`, `Participation_Phase`,
    `Demand_kWh`, the price announced the day before for an experiment day
    `Experiment_price_NOK_kWh`, `Temperature`) -> one item per household and winter, hourly:
    demand, the announced price (empty outside the experiment days), a flag of those days,
    the temperature. The two winters of a household are two items, not one with a summer of
    nothing between them."""
    import pandas as pd
    home, homes = pd.factorize(frame["ID"], sort=True)
    winter, winters = pd.factorize(frame["Participation_Phase"], sort=True)
    who = home * len(winters) + winter
    when = seconds_by_value(frame["From"])
    values = numbers(frame, ["Demand_kWh", "Experiment_price_NOK_kWh", "Temperature"])
    order = np.lexsort((when, who))
    who, when, values = who[order], when[order], values[order]
    bounds = np.flatnonzero(np.diff(who)) + 1
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(who)]])):
        first, grid = on_grid(when[lo:hi], values[lo:hi], 3600)
        announced = np.where(np.isfinite(grid[:, 0]), np.isfinite(grid[:, 1]).astype(np.float32), np.nan)
        yield {"id": f"{homes[who[lo] // len(winters)]}_{winters[who[lo] % len(winters)]}", "start": first,
               "channels": [("demand", grid[:, 0], "kWh", "target"), ("experiment_price", grid[:, 1], "NOK/kWh", "known"),
                            ("experiment_day", announced, "", "known"), ("temperature", grid[:, 2], "degC", "known")]}


def iflex(raw: Path, out: Path) -> None:
    """Hourly electricity demand of some 4,400 Norwegian households over two winters of a
    dynamic-pricing experiment, with the price announced a day ahead and the temperature."""
    if done(out, "iflex_H"):
        return
    import pyarrow as pa
    import pyarrow.csv as pc
    path = fetch(ZENODO.format(8248802, "data_hourly.csv"), raw / "iflex" / "data_hourly.csv", timeout=7200)
    word = pa.dictionary(pa.int32(), pa.string())
    table = pc.read_csv(path, convert_options=pc.ConvertOptions(
        include_columns=["ID", "From", "Participation_Phase", "Demand_kWh", "Experiment_price_NOK_kWh", "Temperature"],
        column_types={"ID": word, "From": word, "Participation_Phase": word, "Demand_kWh": pa.float64(),
                      "Experiment_price_NOK_kWh": pa.float64(), "Temperature": pa.float64()},
        null_values=["", "NA"], strings_can_be_null=True))
    emit_items(out, "iflex_H", iflex_items(table.to_pandas()), "H", "energy", "CC-BY-4.0", "https://zenodo.org/records/8248802")


# ---------------------------------------------------------------- smart meters, long tables
IRISH_TYPES = (("Active Import Interval (kW)", "import", "kW", "target"), ("Active Export Interval (kW)", "export", "kW", "past"))


def irish_item(frame):
    """The file of one Irish household (`Read Value`, `Read Type`, `Read Date and End Time`
    as day-month-year, `MPRN_Anon`) -> an item every 30 minutes: power drawn from the grid,
    and power sent to it for the homes that generate. The hour repeated when clocks go back
    is averaged."""
    # Day first, written 15-09-2025 in most files, 15/09/2025 or 20-11-25 in the others.
    stamps = frame["Read Date and End Time"].str.replace("/", "-")
    stamps = stamps.str.replace(r"^(\d\d-\d\d)-(\d\d) ", r"\1-20\2 ", regex=True)
    when = seconds_by_value(stamps, "%d-%m-%Y %H:%M")
    kind = frame["Read Type"].astype(str).str.strip().to_numpy()
    reading = numbers(frame, ["Read Value"])[:, 0]
    values = np.stack([np.where(kind == label, reading, np.nan) for label, _, _, _ in IRISH_TYPES], axis=1)
    first, grid = on_grid(when, values, 1800)
    return {"id": f"mprn{int(frame['MPRN_Anon'].iloc[0])}", "start": first,
            "channels": [(name, grid[:, j], unit, role) for j, (_, name, unit, role) in enumerate(IRISH_TYPES)]}


def irish_meters(raw: Path, out: Path) -> None:
    """Half-hourly import and export of 2,990 Irish homes (the open 2023-2025 release, not the
    CER trial): some 5,100 meter-years."""
    if done(out, "irish_meters_30T"):
        return
    import zipfile
    import pandas as pd
    z = zipfile.ZipFile(fetch(FIGSHARE.format(63098560), raw / "irish_meters" / "SM Data 2.0.zip", timeout=3600))
    homes = sorted(n for n in z.namelist() if "__MACOSX" not in n and re.search(r"MPRN_\d+\.\w+$", n))
    files = [n for n in homes if n.endswith(".csv")]
    print(f"irish_meters: {len(files)} tables of {len(homes)} homes (the others are not CSV)", flush=True)
    if len(files) < 0.8 * len(homes) or len(files) < 2000:
        raise IOError(f"irish_meters: {len(files)} CSV files of {len(homes)}")

    def items():
        for name in files:
            with z.open(name) as f:
                yield irish_item(pd.read_csv(f))

    emit_items(out, "irish_meters_30T", items(), "30T", "energy", "CC-BY-4.0", "https://doi.org/10.6084/m9.figshare.31851922")


GOIENER_PARTS = 6
GOIENER_COLUMNS = (("cons", "consumption", "", "target"), ("gen", "generation", "", "past"), ("exp", "export", "", "past"))


def zstd_tar(path: Path):
    """(name, bytes) of each file of a .tar.zst, read in one pass without unpacking it."""
    import tarfile
    import pyarrow as pa

    class Stream(io.RawIOBase):
        def __init__(self, source):
            self.source = source

        def readable(self):
            return True

        def readinto(self, buffer):
            data = self.source.read(len(buffer))
            buffer[:len(data)] = data
            return len(data)

    with pa.OSFile(str(path)) as packed, pa.CompressedInputStream(packed, "zstd") as plain:
        with tarfile.open(fileobj=io.BufferedReader(Stream(plain), 1 << 20), mode="r|") as tar:
            for entry in tar:
                if entry.isfile():
                    yield entry.name, tar.extractfile(entry).read()


def goiener_item(name: str, frame):
    """One profile (`timestamp` as year/month/day hour, local time at the end of the hour;
    `cons`, `gen`, `exp`) -> an hourly item: consumption, and generation and export where
    the meter has them. The hour repeated when clocks go back is averaged, the one skipped
    in spring is a hole."""
    first, grid = on_grid(seconds_by_value(frame["timestamp"], "%Y/%m/%d %H:%M:%S"),
                          numbers(frame, [c for c, _, _, _ in GOIENER_COLUMNS]), 3600)
    return {"id": name, "start": first,
            "channels": [(label, grid[:, j], unit, role) for j, (_, label, unit, role) in enumerate(GOIENER_COLUMNS)]}


def goiener(raw: Path, out: Path) -> None:
    """Hourly electricity of the 28,900 supply points of a Spanish cooperative (GoiEner, v7.1),
    up to ten years each, in six subsets that follow the six archives of the release."""
    import pandas as pd
    for part in range(1, GOIENER_PARTS + 1):
        subset = f"goiener_{part}_H"
        if done(out, subset):
            continue
        path = fetch(ZENODO.format(22313409, f"profiles_part{part:02d}.tar.zst"),
                     raw / "goiener" / f"profiles_part{part:02d}.tar.zst", timeout=7200)

        def items():
            read = 0
            for name, data in zstd_tar(path):
                if name.endswith(".csv"):
                    read += 1
                    yield goiener_item(Path(name).stem, pd.read_csv(io.BytesIO(data), usecols=["timestamp", "cons", "gen", "exp"]))
            print(f"{subset}: {read} profiles", flush=True)
            if read < 1000:
                raise IOError(f"{subset}: {read} profiles in {path.name}, thousands expected")

        emit_items(out, subset, items(), "H", "energy", "CC-BY-4.0", "https://zenodo.org/records/22313409")


CKW = "https://axsa4prod4publicdata4sa.blob.core.windows.net/$web/ckw_opendata_smartmeter_dataset_a_{}.csv.gz"
CKW_SPAN = ("202101", "202610")         # the months the draw is made among, fixed: the index grows every month
CKW_MONTHS = 9                          # consecutive months kept (up to 3.8 GB each)
CKW_SHARE = 16                          # of the 256 two-character beginnings of a meter id


def ckw_sample():
    """(months, id beginnings) of the sample: nine consecutive months drawn among those of
    CKW_SPAN, and the meters whose anonymous id starts with one of 16 drawn pairs of
    hexadecimal digits (a sixteenth of them, the same in every month)."""
    year, month = int(CKW_SPAN[0][:4]), int(CKW_SPAN[0][4:])
    months = []
    while f"{year}{month:02d}" <= CKW_SPAN[1]:
        months.append(f"{year}{month:02d}")
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    rng = np.random.default_rng(SEED)
    start = int(rng.integers(0, len(months) - CKW_MONTHS + 1))
    pairs = sorted(f"{i:02x}" for i in rng.choice(256, CKW_SHARE, replace=False))
    return months[start:start + CKW_MONTHS], tuple(pairs)


def ckw_fill(grids: dict, frame, pairs, first: int, n: int) -> None:
    """Rows of a monthly file (`id`, `timestamp`, `value_kwh`, in any order) of the meters
    whose id starts with one of `pairs`, written into grids[id]: a quarter-hourly series of n
    steps from `first` (seconds), created empty when the meter is first seen."""
    ids = frame["id"].astype(str)
    keep = ids.str[:2].isin(pairs).to_numpy()
    if not keep.any():
        return
    ids = ids[keep]
    at = (seconds_by_value(frame["timestamp"][keep]) - first) // 900
    value = numbers(frame[keep], ["value_kwh"])[:, 0]
    inside = (at >= 0) & (at < n)
    ids, at, value = ids[inside], at[inside], value[inside]
    for meter, rows in ids.groupby(ids).indices.items():
        if meter not in grids:
            grids[meter] = np.full(n, np.nan, dtype=np.float32)
        grids[meter][at[rows]] = value[rows]


def ckw(raw: Path, out: Path) -> None:
    """Quarter-hourly electricity of a sixteenth of the smart meters of a Swiss utility (CKW,
    dataset A) over nine consecutive months: some ten thousand meters."""
    if done(out, "ckw_meters_15T"):
        return
    import pandas as pd
    months, pairs = ckw_sample()
    first = int(pd.Timestamp(f"{months[0]}01").value // 10**9) - 86400     # the files are cut on local days
    n = (len(months) * 31 + 2) * 96
    grids = {}
    for month in months:
        path = fetch(CKW.format(month), raw / "ckw" / f"dataset_a_{month}.csv.gz", timeout=14400)
        rows = 0
        for chunk in pd.read_csv(path, chunksize=2_000_000, dtype={"id": str, "timestamp": str}):
            rows += len(chunk)
            ckw_fill(grids, chunk, pairs, first, n)
        print(f"ckw {month}: {rows} rows, {len(grids)} meters kept so far", flush=True)
        if rows < 1_000_000:
            raise IOError(f"ckw: {path.name} has {rows} rows")
    items = ({"id": meter, "start": first, "channels": [("energy", grids[meter], "kWh", "target")]} for meter in sorted(grids))
    emit_items(out, "ckw_meters_15T", items, "15T", "energy", "CC-BY-4.0", "https://www.ckw.ch/landingpages/open-data")


# ---------------------------------------------------------------- a customer trial behind a 7z
SGSC = "https://data.gov.au/data/dataset/4e21dea3-9b87-4610-94c7-15a8a77907ef/resource/"
SGSC_FILES = {"readings.7z": "b71eb954-196a-4901-82fd-69b17f88521e/download/cdintervalreadingallnoquotes.csv.7z",
              "events.csv": "e45517ea-189a-4d61-b02d-bd7d85b0f156/download/sgsc-ctpeak-events.csv",
              "households.csv": "0404c872-8a83-40e6-9c04-88dfec125aee/download/sgsc-ct_customer-household-data-revised.csv"}
SGSC_LOADS = (("GENERAL_SUPPLY_KWH", "general_supply", "kWh", "target"), ("CONTROLLED_LOAD_KWH", "controlled_load", "kWh", "target"),
              ("GROSS_GENERATION_KWH", "gross_generation", "kWh", "past"), ("NET_GENERATION_KWH", "net_generation", "kWh", "past"),
              ("OTHER_KWH", "other", "kWh", "past"))
SGSC_EVENTS = ("DPP", "DPR")            # dynamic peak price, dynamic peak rebate: called a day ahead


def seven_zip(path: Path, block: int = 1 << 20):
    """A 7z archive of ONE file packed by ONE LZMA or LZMA2 coder, as a readable stream of
    its content (the standard library unpacks the stream, this reads the container). Any
    other layout (several files or folders, a filter chain, a packed header) raises."""
    import lzma

    def number(data, at):                   # the variable-length integers of the format
        lead = data[at]
        extra = next((i for i in range(8) if not lead & (0x80 >> i)), 8)
        value = int.from_bytes(data[at + 1:at + 1 + extra], "little")
        if extra < 8:
            value += (lead & ((1 << (7 - extra)) - 1)) << (8 * extra)
        return value, at + 1 + extra

    f = path.open("rb")
    start = f.read(32)
    if start[:6] != b"7z\xbc\xaf\x27\x1c":
        raise ValueError(f"{path.name}: not a 7z archive")
    offset, size = struct.unpack("<QQ", start[12:28])
    f.seek(32 + offset)
    head = f.read(size)
    try:
        if head[:3] != b"\x01\x04\x06":     # header, main streams, pack information
            raise ValueError("header")
        pack_at, at = number(head, 3)
        streams, at = number(head, at)
        if streams != 1 or head[at] != 0x09:
            raise ValueError("pack streams")
        packed, at = number(head, at + 1)
        if head[at] != 0x00:                # checksums of the packed stream: not seen, not read
            raise ValueError("pack attributes")
        if head[at + 1:at + 3] != b"\x07\x0b":
            raise ValueError("folders")
        folders, at = number(head, at + 3)
        coders, at = number(head, at + 1)
        flag = head[at]
        if folders != 1 or head[at - 2] != 0 or coders != 1 or flag & 0x10 or not flag & 0x20:
            raise ValueError("coders")
        method = head[at + 1:at + 1 + (flag & 0x0F)]
        width, at = number(head, at + 1 + (flag & 0x0F))
        props = head[at:at + width]
        if head[at + width] != 0x0C:
            raise ValueError("sizes")
        unpacked, at = number(head, at + width + 1)
        if method == b"\x03\x01\x01" and width == 5:
            d = props[0]
            chain = [{"id": lzma.FILTER_LZMA1, "lc": d % 9, "lp": (d // 9) % 5, "pb": d // 45,
                      "dict_size": max(struct.unpack("<I", props[1:5])[0], 4096)}]
        elif method == b"\x21" and width == 1:
            chain = [{"id": lzma.FILTER_LZMA2, "dict_size": (2 | (props[0] & 1)) << (props[0] // 2 + 11)}]
        else:
            raise ValueError(f"coder {method.hex()}")
    except (ValueError, IndexError) as e:
        raise NotImplementedError(f"{path.name}: a 7z layout this reader does not know ({e})")

    class Stream(io.RawIOBase):
        def __init__(self):
            self.unpack = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=chain)
            self.left_in, self.left_out, self.ready = packed, unpacked, b""
            f.seek(32 + pack_at)

        def readable(self):
            return True

        def readinto(self, buffer):
            while not self.ready and self.left_out > 0:
                if self.unpack.needs_input:
                    data = f.read(min(block, self.left_in))
                    if not data:
                        raise IOError(f"{path.name}: the packed stream ends {self.left_out} bytes early")
                    self.left_in -= len(data)
                else:
                    data = b""
                self.ready = self.unpack.decompress(data, 8 * block)[:self.left_out]
                self.left_out -= len(self.ready)
            n = min(len(buffer), len(self.ready))
            buffer[:n], self.ready = self.ready[:n], self.ready[n:]
            return n

    return io.BufferedReader(Stream(), 1 << 20)


def sgsc_tariffs(households) -> dict:
    """The household table -> {customer: (product code, first second, last second)} for the
    customers who were put on a trial tariff (`TARIFF_PRODUCT_CD`, between `OPERATION_START_DATE`
    and `OPERATION_FINISH_DATE`, written like 26-Feb-13)."""
    rows = households.dropna(subset=["TARIFF_PRODUCT_CD", "OPERATION_START_DATE", "OPERATION_FINISH_DATE"])
    lo = seconds_of(rows["OPERATION_START_DATE"], "%d-%b-%y")
    hi = seconds_of(rows["OPERATION_FINISH_DATE"], "%d-%b-%y") + 86400
    return {int(c): (str(p).strip(), int(a), int(b)) for c, p, a, b in zip(rows["CUSTOMER_KEY"], rows["TARIFF_PRODUCT_CD"], lo, hi)}


def sgsc_items(chunks, events: dict, tariffs: dict):
    """Chunks of the interval readings (`CUSTOMER_ID`, `READING_DATETIME`, `EVENT_KEY`, five
    energy columns; the rows of a customer follow one another) -> one item per customer every
    30 minutes: the energies; two flags of the peak events called for this customer (0 outside),
    one per kind; and, for a customer put on a trial tariff, a flag of the days it applied,
    named after the product code. A customer whose rows come back after another's is an error:
    the file is not grouped as it was."""
    import pandas as pd
    closed, held = set(), None

    def item(frame):
        customer = int(frame["CUSTOMER_ID"].iloc[0])
        kind = pd.to_numeric(frame["EVENT_KEY"], errors="coerce").map(events).to_numpy(dtype=object)
        flags = np.stack([(kind == e).astype(np.float64) for e in SGSC_EVENTS], axis=1)
        first, grid = on_grid(seconds_by_value(frame["READING_DATETIME"]),
                              np.concatenate([numbers(frame, [c for c, _, _, _ in SGSC_LOADS]), flags], axis=1), 1800)
        k = len(SGSC_LOADS)
        channels = [(name, grid[:, j], unit, role) for j, (_, name, unit, role) in enumerate(SGSC_LOADS)]
        channels += [(f"peak_event_{e.lower()}", np.ceil(grid[:, k + j]), "", "known") for j, e in enumerate(SGSC_EVENTS)]
        if customer in tariffs:
            code, lo, hi = tariffs[customer]
            t = first + 1800 * np.arange(len(grid), dtype=np.int64)
            channels.append((f"tariff_{code}", ((t >= lo) & (t < hi)).astype(np.float32), "", "known"))
        return {"id": f"customer{customer}", "start": first, "channels": channels}

    for chunk in chunks:
        chunk = chunk.rename(columns=str.strip)
        for customer, rows in chunk.groupby("CUSTOMER_ID", sort=False):
            if held is not None and int(held["CUSTOMER_ID"].iloc[0]) == int(customer):
                held = pd.concat([held, rows])
                continue
            if held is not None:
                closed.add(int(held["CUSTOMER_ID"].iloc[0]))
                yield item(held)
            if int(customer) in closed:
                raise ValueError(f"customer {customer} comes back after other customers")
            held = rows
    if held is not None:
        yield item(held)


def sgsc(raw: Path, out: Path) -> None:
    """Half-hourly electricity of the customers of the Smart Grid, Smart City trial (New South
    Wales, 2010-2014), with the peak events called for each of them and their trial tariff."""
    if done(out, "sgsc_30T"):
        return
    import pandas as pd
    paths = {name: fetch(SGSC + tail, raw / "sgsc" / name, timeout=14400) for name, tail in SGSC_FILES.items()}
    table = pd.read_csv(paths["events.csv"], skipinitialspace=True)
    events = {int(k): str(t).strip() for k, t in zip(table["EVENT_KEY"], table["PEAK_EVENT_TYPE"]) if str(t).strip() in SGSC_EVENTS}
    tariffs = sgsc_tariffs(pd.read_csv(paths["households.csv"], low_memory=False))
    if not events or not tariffs:
        raise IOError(f"sgsc: {len(events)} peak events and {len(tariffs)} tariffs read")
    with seven_zip(paths["readings.7z"]) as stream:
        chunks = pd.read_csv(stream, chunksize=2_000_000, skipinitialspace=True)
        emit_items(out, "sgsc_30T", sgsc_items(chunks, events, tariffs), "30T", "energy", "CC-BY-3.0-AU",
                   "https://data.gov.au/data/dataset/smart-grid-smart-city-customer-trial-data")


# ---------------------------------------------------------------- district heating meters
HEAT_COUNTERS = (("energy_heat_kwh", "heat_energy", "kWh", "target"), ("volume_flow_m3", "volume", "m3", "past"),
                 ("inlet_flow_energy_m3xC", "supply_volume_temperature", "m3.degC", "past"),
                 ("back_flow_energy_m3xC", "return_volume_temperature", "m3.degC", "past"))


def heat_item(frame):
    """The hourly file of one heat meter (`meter_id`, `time_rounded`, four registers that only
    count up: heat, water volume, volume times supply temperature, volume times return
    temperature) -> an item of what each register gained during the hour. A register that
    goes down (a meter replaced) gives a hole."""
    first, grid = on_grid(seconds_of(frame["time_rounded"]), numbers(frame, [c for c, _, _, _ in HEAT_COUNTERS]), 3600)
    gain = np.diff(grid, axis=0)
    gain[gain < 0] = np.nan
    return {"id": f"meter{int(frame['meter_id'].iloc[0])}", "start": first + 3600,
            "channels": [(name, gain[:, j], unit, role) for j, (_, name, unit, role) in enumerate(HEAT_COUNTERS)]}


def danish_heat(raw: Path, out: Path) -> None:
    """Three years of hourly heat use of 3,021 homes on the district heating of Aalborg: heat
    energy, water volume and the supply and return temperatures weighted by it."""
    if done(out, "danish_heat_H"):
        return
    import zipfile
    import pandas as pd
    name = "3_years_3021_smart_heat_meters_residential_denmark.zip"
    z = zipfile.ZipFile(fetch(ZENODO.format(6563114, name), raw / "danish_heat" / name, timeout=7200))
    files = sorted(n for n in z.namelist() if re.search(r"02_processed_final_data/\d+\.csv$", n))
    print(f"danish_heat: {len(files)} meter files of 3021", flush=True)
    if len(files) < 0.8 * 3021:
        raise IOError(f"danish_heat: {len(files)} meter files of 3021")

    def items():
        for member_name in files:
            with z.open(member_name) as f:
                yield heat_item(pd.read_csv(f))

    emit_items(out, "danish_heat_H", items(), "H", "energy", "CC-BY-4.0", "https://zenodo.org/records/6563114")


# ---------------------------------------------------------------- vehicle charging
URBANEV_COMMIT = "44f2aa0c8d89f192bce00bafb0def74a21b39c68"
URBANEV = f"https://raw.githubusercontent.com/IntelligentSystemsLab/UrbanEV/{URBANEV_COMMIT}/data/"
URBANEV_TABLES = (("occupancy", "occupancy", "", "target"), ("duration", "duration", "h", "target"),
                  ("volume", "volume", "kWh", "target"), ("e_price", "electricity_price", "CNY/kWh", "known"),
                  ("s_price", "service_price", "CNY/kWh", "known"))
URBANEV_WEATHER = (("T", "temperature", "degC"), ("U", "humidity", "%"), ("nRAIN", "precipitation", "mm"))


def urbanev_items(tables: dict, weather):
    """The wide tables of the charging zones (a `time` column and one column per zone:
    occupancy, duration, volume, electricity price, service price) and the weather of the
    city-centre station -> one hourly item per zone: what was charged, the two prices posted
    for the zone, the weather."""
    lead = tables[URBANEV_TABLES[0][0]]
    first, base = on_grid(seconds_of(lead["time"]), numbers(lead, lead.columns[1:]), 3600)
    n = len(base)
    grids = {}
    for key, table in tables.items():
        t_first, grid = on_grid(seconds_of(table["time"]), numbers(table, lead.columns[1:]), 3600)
        grids[key] = read_at(first, n, 3600, t_first, 3600, grid)
    w_first, w = on_grid(seconds_of(weather["time"], "%Y/%m/%d %H:%M"), numbers(weather, [c for c, _, _ in URBANEV_WEATHER]), 3600)
    w = read_at(first, n, 3600, w_first, 3600, w)
    if not np.isfinite(w[:, 0]).mean() > 0.5:
        raise ValueError("urbanev: the weather table covers less than half of the hours")
    for j, zone in enumerate(lead.columns[1:]):
        yield {"id": f"zone{zone}", "start": first,
               "channels": [(name, grids[key][:, j], unit, role) for key, name, unit, role in URBANEV_TABLES] +
                           [(name, w[:, k], unit, "known") for k, (_, name, unit) in enumerate(URBANEV_WEATHER)]}


def urbanev(raw: Path, out: Path) -> None:
    """Hourly occupancy, charging time and energy of the public chargers of 275 zones of
    Shenzhen over six months, with the electricity and service prices of each zone and the
    weather."""
    if done(out, "urbanev_H"):
        return
    import pandas as pd
    tables = {key: pd.read_csv(fetch(URBANEV + f"{key}.csv", raw / "urbanev" / f"{key}.csv")) for key, _, _, _ in URBANEV_TABLES}
    weather = pd.read_csv(fetch(URBANEV + "weather_central.csv", raw / "urbanev" / "weather_central.csv"))
    emit_items(out, "urbanev_H", urbanev_items(tables, weather), "H", "transport", "CC0-1.0",
               "https://github.com/IntelligentSystemsLab/UrbanEV")


# ---------------------------------------------------------------- grid points with forecasts
LIANDER = "OpenSTEF/liander2024-energy-forecasting-benchmark"
LIANDER_GROUPS = {"mv_feeder": 15, "station_installation": 15, "transformer": 15, "solar_park": 5, "wind_park": 5}
LIANDER_WEATHER = (("temperature_2m", "temperature", "degC"), ("relative_humidity_2m", "humidity", "%"),
                   ("surface_pressure", "pressure", "hPa"), ("cloud_cover", "cloud_cover", "%"),
                   ("wind_speed_10m", "wind_speed_10m", "km/h"), ("wind_speed_80m", "wind_speed_80m", "km/h"),
                   ("wind_direction_10m", "wind_direction", "deg"), ("shortwave_radiation", "shortwave_radiation", "W/m2"),
                   ("direct_radiation", "direct_radiation", "W/m2"), ("diffuse_radiation", "diffuse_radiation", "W/m2"),
                   ("direct_normal_irradiance", "direct_normal_irradiance", "W/m2"))


def liander_item(name: str, load, forecast, measured, price):
    """One grid point: its load (`timestamp`, `load` in W), the weather forecast and the weather
    measured at its place (tables indexed by time), the day-ahead price of the country
    (`timestamp`, `EPEX_NL`) -> an item every 15 minutes: load as target; forecast weather
    and price as known in advance; measured weather as known up to now. The standard
    consumption profiles of the benchmark are not read: they carry no licence."""
    first, grid = on_grid(seconds_of(load["timestamp"]), numbers(load, ["load"]), 900)
    n = len(grid)

    def aligned(table, columns):
        table = table.reset_index() if "timestamp" not in table else table
        t_first, values = on_grid(seconds_of(table["timestamp"]), numbers(table, columns), 900)
        return read_at(first, n, 900, t_first, 900, values)

    known = [w for w in LIANDER_WEATHER if w[0] in forecast]
    past = [w for w in LIANDER_WEATHER if w[0] in measured]
    f = aligned(forecast, [c for c, _, _ in known])
    m = aligned(measured, [c for c, _, _ in past])
    p = aligned(price, ["EPEX_NL"])
    if not (np.isfinite(f[:, 0]).mean() > 0.5 and np.isfinite(m[:, 0]).mean() > 0.5 and np.isfinite(p[:, 0]).mean() > 0.5):
        raise ValueError(f"{name}: forecast, measured weather or price cover less than half of the load")
    return {"id": name, "start": first,
            "channels": [("load", grid[:, 0], "W", "target")] +
                        [(f"forecast_{label}", f[:, k], unit, "known") for k, (_, label, unit) in enumerate(known)] +
                        [("day_ahead_price", p[:, 0], "EUR/MWh", "known")] +
                        [(f"measured_{label}", m[:, k], unit, "past") for k, (_, label, unit) in enumerate(past)]}


def liander_files(paths) -> list:
    """The files of the repository -> [(grid point, load file, forecast file, measurement file)]
    for the points that have all three. A point whose weather file is spelt a letter away from
    its load file (one is) is paired with it when no other point of its group could claim it."""
    import difflib
    folders = {}
    for path in paths:
        parts = path.split("/")
        if len(parts) == 3 and parts[1] in LIANDER_GROUPS and path.endswith(".parquet"):
            folders.setdefault(parts[0], set()).add((parts[1], parts[2]))
    loads = folders.get("load_measurements", set())
    found = []
    for group, name in sorted(loads):
        row = [f"{group}/{name[:-len('.parquet')]}", f"load_measurements/{group}/{name}"]
        for folder in ("weather_forecasts", "weather_measurements"):
            have = folders.get(folder, set())
            near = [name] if (group, name) in have else difflib.get_close_matches(
                name, sorted(n for g, n in have if g == group and (g, n) not in loads), 1, 0.9)
            row += [f"{folder}/{group}/{near[0]}"] if near else []
        if len(row) == 4:
            found.append(tuple(row))
    return found


def liander(raw: Path, out: Path) -> None:
    """Load of 55 points of the Dutch distribution grid in 2024 (feeders, transformers,
    substations, solar and wind parks) every 15 minutes, with weather forecasts, the day-ahead
    price and the measured weather."""
    if done(out, "liander2024_15T"):
        return
    import json
    import urllib.parse
    import pandas as pd
    tree = json.loads(get(f"https://huggingface.co/api/datasets/{LIANDER}/tree/main?recursive=true"))
    points = liander_files(x["path"] for x in tree)
    expected = sum(LIANDER_GROUPS.values())
    print(f"liander: {len(points)} grid points with load and weather, of {expected}", flush=True)
    if len(points) < 0.8 * expected:
        raise IOError(f"liander: {len(points)} grid points of {expected}")
    # collect_common.hub does not quote a path, and these names have spaces
    read = lambda path: pd.read_parquet(fetch(f"https://huggingface.co/datasets/{LIANDER}/resolve/main/{urllib.parse.quote(path)}",
                                              raw / "liander2024" / path))
    price = read("EPEX.parquet")
    items = (liander_item(name, read(load), read(forecast), read(measured), price) for name, load, forecast, measured in points)
    emit_items(out, "liander2024_15T", items, "15T", "energy", "CC-BY-4.0",
               "https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark")


# ---------------------------------------------------------------- smaller sets of the same kinds
def drammen_item(text: str):
    """One building file of the COFACTOR Drammen set: `key;value` lines, the first of which
    gives the length of the header; the last four header lines say, column by column, what
    kind of variable it is, its unit, a description and its short name; then hourly rows.
    -> an item: the weather variables as drivers, every meter of the building as target."""
    import pandas as pd
    lines = text.splitlines()
    n = int(lines[0].split(";")[1])
    about = {key: value.strip().strip(";") for key, value in (line.split(";", 1) for line in lines[1:n - 4] if ";" in line)}
    kinds, units, _, names = ([cell.strip() for cell in line.split(";")] for line in lines[n - 4:n])
    frame = pd.read_csv(io.StringIO("\n".join(lines[n:])), sep=";", header=None, names=names)
    first, grid = on_grid(seconds_of(frame[names[0]], about.get("timestamp_format")), numbers(frame, names[1:]), 3600)
    return {"id": f"building{about['building_id'].strip()}", "start": first,
            "channels": [(name, grid[:, j], unit, "known" if kind.lower().startswith("weather") else "target")
                         for j, (name, unit, kind) in enumerate(zip(names[1:], units[1:], kinds[1:]))]}


def drammen_buildings(raw: Path, out: Path) -> None:
    """Hourly electricity and heat of 45 public buildings of Drammen (Norway) over four years,
    with the outdoor temperature, solar radiation and wind."""
    if done(out, "drammen_buildings_H"):
        return
    import zipfile
    name = "Cofactor_Drammen_Buildings_45_v3.zip"
    z = zipfile.ZipFile(fetch(ZENODO.format(14752397, name), raw / "drammen" / name))
    files = sorted(n for n in z.namelist() if re.search(r"building_\d+\.txt$", n))
    if len(files) < 36:
        raise IOError(f"drammen_buildings: {len(files)} building files of 45")
    items = (drammen_item(z.read(n).decode("utf-8", errors="replace")) for n in files)
    emit_items(out, "drammen_buildings_H", items, "H", "buildings", "CC-BY-4.0", "https://zenodo.org/records/14752397")


INDUSTRY = {2016: "LoadProfile_20IPs_2016.csv", 2017: "LoadProfile_30IPs_2017.csv"}


def industry_items(frame, year: int):
    """A table of plants (`Time stamp` as day.month.year at the end of the quarter-hour, then
    one column `LG n` per plant: mean load in kW) -> one item per plant. The hour repeated
    when clocks go back carries a letter after its stamp: it is averaged with its twin."""
    stamps = frame["Time stamp"].astype(str).str.replace(r"\s*[A-Za-z]+$", "", regex=True)
    first, grid = on_grid(seconds_of(stamps, "%d.%m.%Y %H:%M:%S"), numbers(frame, frame.columns[1:]), 900)
    for j, column in enumerate(frame.columns[1:]):
        yield {"id": f"plant{year}_{int(column.split()[-1]):02d}", "start": first, "channels": [("load", grid[:, j], "kW", "target")]}


def german_industry(raw: Path, out: Path) -> None:
    """Quarter-hourly load of 50 small and mid-size industrial plants in Germany, one year each."""
    if done(out, "german_industry_15T"):
        return
    import pandas as pd

    def items():
        for year, name in INDUSTRY.items():
            path = fetch(ZENODO.format(3899018, name), raw / "german_industry" / name)
            frame = pd.read_csv(path, sep=";", skiprows=1)
            yield from industry_items(frame.loc[:, ~frame.columns.str.startswith("Unnamed")], year)

    emit_items(out, "german_industry_15T", items(), "15T", "energy", "CC-BY-4.0", "https://zenodo.org/records/3899018")


def dma_item(name: str, consumption, meters):
    """Heat delivered to one district metered area (a stamp column and `cons`, kWh per hour)
    and the number of meters that reported that hour -> an item."""
    first, grid = on_grid(seconds_of(consumption.iloc[:, 0]), numbers(consumption, ["cons"]), 3600)
    m_first, m = on_grid(seconds_of(meters.iloc[:, 0]), numbers(meters, ["contributing_meters"]), 3600)
    return {"id": name, "start": first,
            "channels": [("heat", grid[:, 0], "kWh", "target"),
                         ("contributing_meters", read_at(first, len(grid), 3600, m_first, 3600, m)[:, 0], "", "past")]}


def danish_dma(raw: Path, out: Path) -> None:
    """Hourly heat demand of three district metered areas of a Danish town (4,910 meters), 2016-2019."""
    if done(out, "danish_dma_H"):
        return
    import pandas as pd
    read = lambda name: pd.read_csv(fetch(ZENODO.format(17398331, name), raw / "danish_dma" / name))
    # weather.csv of the record is not read: an export of a commercial weather service, under no stated terms
    items = (dma_item(f"dma_{x}", read(f"dma_{x}_aggregated.csv"), read(f"dma_{x}_contributing_meters.csv")) for x in "abc")
    emit_items(out, "danish_dma_H", items, "H", "energy", "CC-BY-4.0", "https://zenodo.org/records/17398331")


def crisis_items(demand, prices, area_of: dict, areas=None):
    """Hourly demand of Norwegian households (`ID`, `Date`, `Hour` from 1 to 24, `Demand_kWh`)
    and the day-ahead price of each price area (`Price_area`, `Date`, `Hour`, `Price_NOK_kWh`)
    -> one item per household: its demand, and the price of its area, known the day before.
    `areas` (`Price_area`, `Date`, `Hour`, `Demand_MWh`, `Meter_count`), when given, adds one
    item per area: the demand of all its household meters, their number, the price."""
    clock = lambda frame: seconds_by_value(frame["Date"]) + (numbers(frame, ["Hour"])[:, 0].astype(np.int64) - 1) * 3600
    price = {}
    for area, rows in prices.groupby("Price_area", sort=True):
        price[str(area)] = on_grid(clock(rows), numbers(rows, ["Price_NOK_kWh"]), 3600)

    def spot(area, first, n):
        return read_at(first, n, 3600, price[area][0], 3600, price[area][1])[:, 0]

    for area, rows in (areas.groupby("Price_area", sort=True) if areas is not None else ()):
        first, grid = on_grid(clock(rows), numbers(rows, ["Demand_MWh", "Meter_count"]), 3600)
        if str(area) in price:
            yield {"id": f"area_{area}", "start": first,
                   "channels": [("demand", grid[:, 0], "MWh", "target"), ("meters", grid[:, 1], "", "past"),
                                ("spot_price", spot(str(area), first, len(grid)), "NOK/kWh", "known")]}
    who, when, values = demand["ID"].to_numpy(), clock(demand), numbers(demand, ["Demand_kWh"])
    order = np.lexsort((when, who))
    who, when, values = who[order], when[order], values[order]
    bounds = np.flatnonzero(np.diff(who)) + 1
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(who)]])):
        area = area_of.get(int(who[lo]))
        if area not in price:
            continue
        first, grid = on_grid(when[lo:hi], values[lo:hi], 3600)
        yield {"id": f"household{int(who[lo])}", "start": first,
               "channels": [("demand", grid[:, 0], "kWh", "target"), ("spot_price", spot(area, first, len(grid)), "NOK/kWh", "known")]}


def norway_crisis(raw: Path, out: Path) -> None:
    """Hourly electricity demand of Norwegian households through the energy crisis of 2021-2022,
    and of the five price areas, with the day-ahead price of the area."""
    if done(out, "norway_crisis_H"):
        return
    import pandas as pd
    read = lambda name, **kw: pd.read_csv(fetch(ZENODO.format(8423312, name), raw / "norway_crisis" / name, timeout=3600), **kw)
    homes = read("households.csv")
    area_of = {int(i): str(a) for i, a in zip(homes["ID"], homes["Price_area"]) if isinstance(a, str)}
    demand = read("demand.csv", dtype={"Date": "category"})
    known = len(set(demand["ID"].unique().tolist()) & set(area_of))
    print(f"norway_crisis: {known} households with a price area of {demand['ID'].nunique()}", flush=True)
    if known < 0.8 * demand["ID"].nunique():
        raise IOError(f"norway_crisis: a price area for {known} households of {demand['ID'].nunique()}")

    def items():
        priced = total = 0
        for item in crisis_items(demand, read("prices.csv"), area_of, read("demand_areas.csv")):
            total += 1
            priced += bool(np.isfinite(item["channels"][-1][1]).any())
            yield item
        print(f"norway_crisis: a price for {priced} items of {total}", flush=True)
        if priced < 0.8 * total:
            raise IOError(f"norway_crisis: the price table meets {priced} items of {total}")

    emit_items(out, "norway_crisis_H", items(), "H", "energy", "CC-BY-4.0", "https://zenodo.org/records/8423312")


FETCHERS = {f.__name__: f for f in (bdg2, pvdaq_fleet, hill_of_towie, care, heapo, iflex, danish_heat, goiener,
                                    irish_meters, sgsc, iblend, sgcc_renewables, urbanev, ckw, liander,
                                    drammen_buildings, german_industry, danish_dma, norway_crisis)}
