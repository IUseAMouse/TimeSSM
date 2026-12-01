"""
Collectors of the fourth batch, earth family: European station archives at six and ten
minutes, the NOAA hourly and daily station networks, the solar wind with the geomagnetic
indices it drives, European air quality, agricultural statistics and prices, greenhouse gases
at the baseline observatories. Licences and transformations: docs/DATA_d.md.

Left out in code, because a test benchmark holds the same measurements: Australian stations
(GHCN ids AS*, country AU, WMO blocks 94 and 95), every station of Jena, British air-quality
stations from 2017-01 to 2018-06 (those of Greater London cannot be told from the others
without the station table), Italian ones from 2004-03 to 2005-04, the FAOSTAT emission
inventories, any WTI or Brent quotation, anything named after the Saugeen.
"""

import concurrent.futures as cf
import io
import json
import re
import time
import urllib.error
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, seconds

SEED = 20261129
# Nothing observed from 2026 on is kept: several of these files grow every day, and the corpus
# must come out the same whenever it is rebuilt.
END_YEAR = 2026
END = 1767225600                         # 2026-01-01T00:00:00Z
FORBIDDEN_PLACE = re.compile(r"\b(?:jena|saugeen)\b", re.I)
FORBIDDEN_PRICE = re.compile(r"\b(?:wti|brent)\b|west texas", re.I)


# ---------------------------------------------------------------- shared tools
def sample(names, n: int, seed: int = SEED) -> list:
    """`n` of `names`, the same ones whatever order a server lists them in."""
    names = sorted(set(names))
    rng = np.random.default_rng(seed)
    return [names[i] for i in sorted(rng.choice(len(names), min(n, len(names)), replace=False))]


def text(value) -> str:
    """A label read from a table as a string, "" where the table has none."""
    return "" if value is None or value != value else str(value)


def numbers(column, dtype=np.float32) -> np.ndarray:
    """The numbers of a column of a table, text that is no number as NaN, in an array of our
    own (what pandas hands out may be a read-only view of the table)."""
    import pandas as pd
    return np.array(pd.to_numeric(column, errors="coerce"), dtype=dtype)


def truth(mask) -> np.ndarray:
    """A column of booleans as an array of our own, an unknown (None, NaN, NA) as False."""
    mask = np.asarray(mask)
    if mask.dtype == bool:
        return mask.copy()
    return np.array([m is True for m in mask.tolist()], dtype=bool)


def stamps(when) -> np.ndarray:
    """Timestamps without a zone (a pandas series or index of any resolution) -> whole seconds
    since 1970."""
    return np.asarray(when, dtype="datetime64[s]").astype(np.int64)


def runs(*keys):
    """Bounds (lo, hi) of the runs of equal keys, in arrays already sorted by them."""
    n = len(keys[0])
    if n == 0:
        return []
    change = np.zeros(n, dtype=bool)
    change[0] = True
    for k in keys:
        k = np.asarray(k)
        change[1:] |= k[1:] != k[:-1]
    lo = np.flatnonzero(change)
    return list(zip(lo.tolist(), np.append(lo[1:], n).tolist()))


def on_grid(parts, step: int):
    """Tables [(seconds [n], values [n, k]), ...] of one site -> (second of the first step,
    grid [T, sum of k]) with one row every `step` seconds from the first to the last
    observation of any table. Holes are NaN; of two rows of a table that fall in one step,
    the later in the input stays; rows from END on are left out. None when no table has a row."""
    columns = lambda v: v[:, None] if v.ndim == 1 else v
    parts = [(np.asarray(w, dtype=np.int64), columns(np.asarray(v, dtype=np.float32))) for w, v in parts]
    parts = [(w[w < END] // step, v[w < END]) for w, v in parts]
    filled = [at for at, _ in parts if len(at)]
    if not filled:
        return None
    lo, hi = min(int(at.min()) for at in filled), max(int(at.max()) for at in filled)
    grid = np.full((hi - lo + 1, sum(v.shape[1] for _, v in parts)), np.nan, dtype=np.float32)
    c = 0
    for at, v in parts:
        grid[at - lo, c:c + v.shape[1]] = v
        c += v.shape[1]
    return lo * step, grid


def station_item(ident: str, parts, channels, step: int, roles=None):
    """Tables of one site and the (name, unit) of each of their columns -> one item on a grid
    of `step` seconds; every role is "" unless `roles` names them."""
    found = on_grid(parts, step)
    if found is None:
        return None
    start, grid = found
    roles = roles or [""] * len(channels)
    return {"id": ident, "start": start,
            "channels": [(name, grid[:, j], unit, roles[j]) for j, (name, unit) in enumerate(channels)]}


def stacked(tables, width: int):
    """Tables (seconds, values [n, width]) of several files of one site -> one table."""
    tables = [t for t in tables if len(t[0])]
    if not tables:
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float32)
    return np.concatenate([w for w, _ in tables]), np.concatenate([v for _, v in tables])


def fetch_all(what: str, jobs, workers: int = 8, pause: float = 0.0) -> list:
    """Download every (url, path); the paths in the order asked, None where a file did not
    come or came empty (what a host answers when it challenges a robot). More than a fifth
    missing is an error (the source moved or changed), fewer is one printed line. With
    `pause`, one file at a time, that many seconds apart, and a refusal for too many requests
    (HTTP 429) is waited out."""
    jobs = list(jobs)
    if not jobs:
        raise IOError(f"{what}: no file to ask for (the listing of the source is empty)")
    errors = []

    def one(job):
        url, path = job
        fresh = not (path.exists() and path.stat().st_size > 0)
        for attempt in range(6):
            try:
                fetch(url, path)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 5:
                    errors.append(f"{url}: {e!r}")
                    return None
                time.sleep(600)
            except Exception as e:
                errors.append(f"{url}: {e!r}")
                return None
        if pause and fresh:
            time.sleep(pause)
        if not (path.exists() and path.stat().st_size > 0):
            errors.append(f"{url}: an empty answer")
            return None
        return path

    if pause:
        got = [one(job) for job in jobs]
    else:
        with cf.ThreadPoolExecutor(workers) as pool:
            got = list(pool.map(one, jobs))
    came = sum(p is not None for p in got)
    if came < 0.8 * len(jobs):
        errors.sort()        # the threads report in the order they fail: the message must not depend on it
        raise IOError(f"{what}: {came} of {len(jobs)} files came; first failure: {errors[0] if errors else None}")
    print(f"{what}: {came} of {len(jobs)} files came", flush=True)
    return got


def zipped(path: Path, prefix: str = ""):
    """The first member of an archive whose name starts with `prefix`, open for reading."""
    archive = zipfile.ZipFile(path)
    return archive.open(next(n for n in sorted(archive.namelist()) if Path(n).name.startswith(prefix)))


# ---------------------------------------------------------------- DWD, ten minutes
DWD = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/10_minutes/"
# folder -> (column, channel, unit); radiation is the energy received over the ten minutes.
DWD_GROUPS = (("air_temperature", (("PP_10", "pressure", "hPa"), ("TT_10", "temperature", "degC"),
                                   ("TM5_10", "temperature_5cm", "degC"), ("RF_10", "humidity", "%"))),
              ("wind", (("FF_10", "wind_speed", "m/s"),)),
              ("solar", (("GS_10", "global_radiation", "J/cm2"), ("DS_10", "diffuse_radiation", "J/cm2"),
                         ("SD_10", "sunshine", "h"))),
              ("precipitation", (("RWS_10", "precipitation", "mm"),)))
DWD_STATIONS, DWD_FROM = 160, "20100101"


def dwd_files(listing: str) -> list:
    """(station, first day, last day, file name) of the historical archives a directory
    listing names."""
    found = re.findall(r'href="(10minutenwerte_\w+?_(\d{5})_(\d{8})_(\d{8})_hist\.zip)"', listing)
    return sorted((station, first, last, name) for name, station, first, last in found)


def dwd_names(description: str) -> dict:
    """Station id -> name and Land, from a `*_Beschreibung_Stationen.txt` (two header lines,
    then id, dates, height, latitude, longitude, name, Land)."""
    names = {}
    for line in description.splitlines()[2:]:
        parts = line.split(None, 6)
        if len(parts) == 7 and parts[0].isdigit():
            names[parts[0].zfill(5)] = parts[6].strip()
    return names


def dwd_allowed(station: str, name: str) -> bool:
    """Not Jena: station 02444 "Jena (Sternwarte)" stands in the city of the jena_weather
    benchmark and measures at its cadence. A station without a name is not allowed either."""
    return bool(name) and station != "02444" and not FORBIDDEN_PLACE.search(name)


def dwd_table(handle, columns):
    """One `produkt_zehn_min_*.txt` (semicolon-separated, -999 for a missing value, a time in
    UTC since 2000) -> (seconds [n], values [n, len(columns)])."""
    import pandas as pd
    frame = pd.read_csv(handle, sep=";", skipinitialspace=True, encoding="latin-1")
    frame.columns = [c.strip() for c in frame.columns]
    when = pd.to_datetime(frame["MESS_DATUM"].astype(str).str.strip(), format="%Y%m%d%H%M", errors="coerce")
    values = np.stack([numbers(frame[c]) if c in frame else np.full(len(frame), np.nan, dtype=np.float32)
                       for c in columns], axis=1)
    values[values <= -999] = np.nan
    ok = when.notna().to_numpy()
    return stamps(when[ok]), values[ok]


def dwd_10min(raw: Path, out: Path) -> None:
    """Germany, DWD: ten-minute weather of 160 stations from 2010 on, one item a station.

    Pressure, air temperature at 2 m and at 5 cm, humidity, wind speed, global and diffuse
    radiation, sunshine duration and precipitation, at stations that measure wind, radiation
    and precipitation beside temperature; one step is ten minutes (UTC)."""
    if done(out, "dwd_10T"):
        return
    names = dwd_names(get(DWD + "air_temperature/historical/zehn_min_tu_Beschreibung_Stationen.txt").decode("latin-1"))
    listed = {group: [f for f in dwd_files(get(f"{DWD}{group}/historical/").decode()) if f[1] >= DWD_FROM]
              for group, _ in DWD_GROUPS}
    everywhere = set.intersection(*({s for s, *_ in files} for files in listed.values()))     # measured in the four folders
    chosen = sample([s for s in everywhere if dwd_allowed(s, names.get(s, ""))], DWD_STATIONS)
    wanted = set(chosen)
    jobs = [(group, f[0], f"{DWD}{group}/historical/{f[3]}", raw / "dwd_10min" / group / f[3])
            for group, _ in DWD_GROUPS for f in listed[group] if f[0] in wanted]
    paths = fetch_all("dwd_10T", [job[2:] for job in jobs])

    def items():
        for station in chosen:
            parts, channels = [], []
            for group, columns in DWD_GROUPS:
                tables = [dwd_table(zipped(path, "produkt"), [c for c, _, _ in columns])
                          for (g, s, _, _), path in zip(jobs, paths) if path and g == group and s == station]
                parts.append(stacked(tables, len(columns)))
                channels += [(name, unit) for _, name, unit in columns]
            item = station_item(f"dwd_{station}", parts, channels, 600)
            if item:
                yield item

    emit_items(out, "dwd_10T", items(), "10T", "weather", "CC-BY-4.0",
               "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/10_minutes/")


# ---------------------------------------------------------------- Météo-France
MF_API = "https://www.data.gouv.fr/api/1/datasets/"
MF_RAIN_CHANNELS = (("RR", "precipitation", "mm"),)
MF_HOURLY_CHANNELS = (("RR1", "precipitation", "mm"), ("T", "temperature", "degC"), ("U", "humidity", "%"),
                      ("FF", "wind_speed", "m/s"), ("FXI", "wind_gust", "m/s"), ("PSTAT", "pressure", "hPa"),
                      ("GLO", "global_radiation", "J/cm2"), ("INS", "sunshine", "min"), ("VV", "visibility", "m"))
# subset -> (dataset of data.gouv.fr, file prefix, periods taken, departments drawn, time column,
# channels, seconds of a step, rate). The files of the two running years (`latest-*`) are
# rewritten every day and left out; the hourly decade is the one before our ISD-Lite years.
MF_SUBSETS = {
    "meteofrance_rain_6T": ("6569ad61106d1679c93cdf77", "MN", r"2000-2009|2010-2019|previous-\d{4}-\d{4}", 30,
                            "AAAAMMJJHHMN", MF_RAIN_CHANNELS, 360, "6T"),
    "meteofrance_H": ("6569b4473bedf2e7abad3b72", "H", r"2010-2019", 40,
                      "AAAAMMJJHH", MF_HOURLY_CHANNELS, 3600, "H"),
}


def mf_files(urls, prefix: str, periods: str) -> dict:
    """Department -> [(period, url), ...] among the resource addresses of a dataset: its files
    `<prefix>_<department>_<period>.csv.gz` whose period matches `periods`."""
    files = {}
    for url in urls:
        m = re.fullmatch(rf"{prefix}_(\w+?)_({periods})\.csv\.gz", url.rsplit("/", 1)[-1])
        if m:
            files.setdefault(m.group(1), []).append((m.group(2), url))
    return {department: sorted(found) for department, found in sorted(files.items())}


def mf_frame(handle, time_column: str, channels):
    """The columns of a department file that a subset uses (semicolon-separated, each value V
    followed by its quality code QV)."""
    import pandas as pd
    values = {c for c, _, _ in channels} | {"Q" + c for c, _, _ in channels}
    return pd.read_csv(handle, sep=";", usecols=lambda c: c in values or c in ("NUM_POSTE", time_column),
                       dtype={"NUM_POSTE": "int64", time_column: "int64", **{c: "float32" for c in values}})


def mf_items(frame, time_column: str, channels, step: int):
    """Rows of one department -> one item per station (NUM_POSTE, eight digits) on a grid of
    `step` seconds. The time is YYYYMMDDHH[MN], UTC in metropolitan France; a value whose
    quality code is 2 (doubtful, being checked) is left out."""
    import pandas as pd
    code = frame[time_column].to_numpy(np.int64) * (100 if time_column.endswith("HH") else 1)
    when = pd.to_datetime(pd.DataFrame({"year": code // 10**8, "month": code // 10**6 % 100, "day": code // 10**4 % 100,
                                        "hour": code // 100 % 100, "minute": code % 100}), errors="coerce")
    values = np.full((len(frame), len(channels)), np.nan, dtype=np.float32)
    for j, (column, _, _) in enumerate(channels):
        if column in frame:
            x = numbers(frame[column])
            x[x == 99999] = np.nan               # written for a visibility that was not read
            if "Q" + column in frame:
                x[numbers(frame["Q" + column]) == 2] = np.nan
            values[:, j] = x
    ok = when.notna().to_numpy()
    when, values, station = stamps(when[ok]), values[ok], frame["NUM_POSTE"].to_numpy(np.int64)[ok]
    order = np.argsort(station, kind="stable")
    for lo, hi in runs(station[order]):
        rows = order[lo:hi]
        item = station_item(f"mf_{station[rows[0]]:08d}", [(when[rows], values[rows])],
                            [(name, unit) for _, name, unit in channels], step)
        if item:
            yield item


def meteofrance(raw: Path, out: Path) -> None:
    """France, Météo-France: six-minute precipitation and hourly weather, one item a station.

    The rain gauges of 30 departments from 2005 to 2024, and the hourly stations of 40
    departments from 2010 to 2019 (precipitation, temperature, humidity, wind and gust,
    pressure, global radiation, sunshine, visibility)."""
    import pandas as pd
    for subset, (dataset, prefix, periods, n, column, channels, step, freq) in MF_SUBSETS.items():
        if done(out, subset):
            continue
        urls = [r["url"] for r in json.loads(get(MF_API + dataset + "/"))["resources"]]
        files = mf_files(urls, prefix, periods)
        chosen = sample(files, n)
        jobs = [(url, raw / "meteofrance" / url.rsplit("/", 1)[-1]) for d in chosen for _, url in files[d]]
        paths = iter(fetch_all(subset, jobs, workers=4))

        def items():
            for department in chosen:
                frames = [mf_frame(path, column, channels) for path in [next(paths) for _ in files[department]] if path]
                if frames:
                    yield from mf_items(pd.concat(frames, ignore_index=True), column, channels, step)

        emit_items(out, subset, items(), freq, "weather", "etalab-2.0",
                   f"https://www.data.gouv.fr/api/1/datasets/{dataset}/")


# ---------------------------------------------------------------- MeteoSwiss, ten minutes
CH_ITEMS = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items?limit=100"
CH_CHANNELS = (("tre200s0", "temperature", "degC"), ("ure200s0", "humidity", "%"), ("prestas0", "pressure", "hPa"),
               ("fkl010z0", "wind_speed", "m/s"), ("fkl010z1", "wind_gust", "m/s"), ("rre150z0", "precipitation", "mm"),
               ("gre000z0", "global_radiation", "W/m2"), ("sre000z0", "sunshine", "min"),
               ("htoauts0", "snow_depth", "cm"))
CH_STATIONS, CH_DECADES = 80, ("2010-2019", "2020-2029")


def ch_assets(page: dict, decades=CH_DECADES):
    """One page of the STAC item list -> ({station: addresses of its ten-minute historical
    files of `decades`}, address of the next page or None)."""
    name = re.compile(rf"ogd-smn_\w+_t_historical_({'|'.join(decades)})\.csv")
    found = {}
    for feature in page["features"]:
        urls = sorted(a["href"] for key, a in feature["assets"].items() if name.fullmatch(key))
        if urls:
            found[feature["id"]] = urls
    more = [link["href"] for link in page.get("links", []) if link.get("rel") == "next"]
    return found, (more[0] if more else None)


def ch_table(handle, columns=tuple(c for c, _, _ in CH_CHANNELS)):
    """One `ogd-smn_<station>_t_historical_<decade>.csv` (semicolon-separated, a time written
    DD.MM.YYYY HH:MM in UTC, an empty field for a missing value) -> (seconds, values)."""
    import pandas as pd
    wanted = {"reference_timestamp", *columns}
    frame = pd.read_csv(handle, sep=";", usecols=lambda c: c in wanted, encoding="latin-1")
    when = pd.to_datetime(frame["reference_timestamp"], format="%d.%m.%Y %H:%M", errors="coerce")
    values = frame.reindex(columns=list(columns)).apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    ok = when.notna().to_numpy()
    return stamps(when[ok]), values[ok]


def meteoswiss(raw: Path, out: Path) -> None:
    """Switzerland, MeteoSwiss: ten-minute weather of 80 automatic stations from 2010 on.

    Temperature, humidity, pressure, wind speed and gust, precipitation, global radiation,
    sunshine and snow depth; one step is ten minutes (UTC)."""
    if done(out, "meteoswiss_10T"):
        return
    assets, page = {}, CH_ITEMS
    while page:
        found, page = ch_assets(json.loads(get(page)))
        assets.update(found)
    chosen = sample(assets, CH_STATIONS)
    jobs = [(station, url, raw / "meteoswiss" / url.rsplit("/", 1)[-1]) for station in chosen for url in assets[station]]
    paths = fetch_all("meteoswiss_10T", [job[1:] for job in jobs], workers=4)

    def items():
        for station in chosen:
            tables = [ch_table(path) for (s, _, _), path in zip(jobs, paths) if path and s == station]
            item = station_item(f"meteoswiss_{station}", [stacked(tables, len(CH_CHANNELS))],
                                [(name, unit) for _, name, unit in CH_CHANNELS], 600)
            if item:
                yield item

    emit_items(out, "meteoswiss_10T", items(), "10T", "weather", "CC-BY-4.0",
               "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn")


# ---------------------------------------------------------------- GeoSphere Austria, ten minutes
AT = "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-10min"
AT_CHANNELS = (("tl", "temperature", "degC"), ("rf", "humidity", "%"), ("p", "pressure", "hPa"),
               ("ffam", "wind_speed", "m/s"), ("ffx", "wind_gust", "m/s"), ("rr", "precipitation", "mm"),
               ("cglo", "global_radiation", "W/m2"), ("so", "sunshine", "s"))
# The service answers 240 requests an hour of at most a million values each: two years of
# eight parameters of one station per request, one request every 15.5 seconds.
AT_STATIONS, AT_YEARS, AT_PAUSE = 120, (2015, 2024), 15.5
AT_RANGE = {"tl": (-60, 60), "ffam": (0, 120), "ffx": (0, 120)}      # outside, a failed sensor: 123 degC, a wind of 2,890 m/s


def at_stations(metadata: dict, years=AT_YEARS) -> list:
    """Ids of the stations of the metadata answer that were open over the whole of `years`."""
    return sorted(str(s["id"]) for s in metadata["stations"]
                  if s["valid_from"][:4] < str(years[0]) and s["valid_to"][:4] > str(years[1]))


def at_table(handle, columns=tuple(c for c, _, _ in AT_CHANNELS)):
    """One CSV answer of the service (time as 2015-01-01T00:00+00:00, station, one column per
    parameter, substation) -> (seconds, values)."""
    import pandas as pd
    wanted = {"time", *columns}
    frame = pd.read_csv(handle, usecols=lambda c: c in wanted)
    when = pd.to_datetime(frame["time"], format="ISO8601", utc=True, errors="coerce").dt.tz_localize(None)
    values = frame.reindex(columns=list(columns)).apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    lo, hi = np.array([AT_RANGE.get(c, (-np.inf, np.inf)) for c in columns]).T
    values = np.where((values < lo) | (values > hi), np.nan, values)
    ok = when.notna().to_numpy()
    return stamps(when[ok]), values[ok]


def geosphere(raw: Path, out: Path) -> None:
    """Austria, GeoSphere: ten-minute weather of 120 stations, 2015 to 2024.

    Temperature, humidity, pressure, wind speed and gust, precipitation, global radiation and
    sunshine; one step is ten minutes (UTC)."""
    if done(out, "geosphere_10T"):
        return
    chosen = sample(at_stations(json.loads(get(AT + "/metadata"))), AT_STATIONS)
    parameters = ",".join(c for c, _, _ in AT_CHANNELS)
    jobs = [(station, f"{AT}?parameters={parameters}&station_ids={station}&start={year}-01-01T00:00"
                      f"&end={year + 1}-12-31T23:50&output_format=csv", raw / "geosphere" / f"{station}_{year}.csv")
            for station in chosen for year in range(AT_YEARS[0], AT_YEARS[1] + 1, 2)]
    paths = fetch_all("geosphere_10T", [job[1:] for job in jobs], pause=AT_PAUSE)

    def items():
        for station in chosen:
            tables = [at_table(path) for (s, _, _), path in zip(jobs, paths) if path and s == station]
            item = station_item(f"geosphere_{station}", [stacked(tables, len(AT_CHANNELS))],
                                [(name, unit) for _, name, unit in AT_CHANNELS], 600)
            if item:
                yield item

    emit_items(out, "geosphere_10T", items(), "10T", "weather", "CC-BY-4.0",
               "https://data.hub.geosphere.at/dataset/klima-v2-10min")


# ---------------------------------------------------------------- GHCN, hourly and daily
NCEI = "https://www.ncei.noaa.gov/"
GHCNH = NCEI + "oa/global-historical-climatology-network/"
GHCND = NCEI + "pub/data/ghcn/daily/"
# WMO numbers of the Bureau of Meteorology: blocks 94 and 95, Christmas and Cocos Islands,
# Mawson, Davis and Casey.
AUSTRALIA = re.compile(r"(9[45]\d{3}|96995|96996|89564|89571|89611)")
# Our ISD-Lite subsets hold 2020 to 2024 of the same network: the hourly sample stops before.
GHCNH_STATIONS, GHCNH_YEARS, GHCNH_MIN_YEARS = 1500, tuple(range(2010, 2020)), 8
GHCNH_STATE = (("temperature", "temperature", "degC"), ("relative_humidity", "humidity", "%"),
               ("station_level_pressure", "pressure", "hPa"), ("sea_level_pressure", "sea_level_pressure", "hPa"),
               ("wind_speed", "wind_speed", "m/s"), ("visibility", "visibility", ""))
GHCNH_SKY = (("sky_condition",) + tuple(f"sky_cover_summation_{i}" for i in range(1, 5))
             + tuple(f"sky_cover_layer_{i}" for i in range(1, 5)))
GHCNH_COLUMNS = (("DATE", "precipitation", "precipitation_Quality_Code") + GHCNH_SKY
                 + tuple(c for c, _, _ in GHCNH_STATE) + tuple(c + "_Quality_Code" for c, _, _ in GHCNH_STATE))
# What a station can report. Outside: a code (-999 for a humidity or a wind) or a wrong scale (a
# pressure of 1.02e7 hPa, a temperature of 378 degC); left out before the mean of the hour.
GHCNH_RANGE = {"temperature": (-90, 60), "relative_humidity": (0, 110), "station_level_pressure": (300, 1100),
               "sea_level_pressure": (850, 1100), "wind_speed": (0, 115), "visibility": (0, np.inf), "precipitation": (0, 400)}
GHCND_STATIONS, GHCND_SPAN = 4000, 60
GHCND_COUNTRIES = None        # a tuple of two-letter id prefixes ("US", "CA") restricts the daily sample
GHCND_ELEMENTS = (("TMAX", "tmax", "degC", 0.1), ("TMIN", "tmin", "degC", 0.1), ("PRCP", "precipitation", "mm", 0.1),
                  ("SNOW", "snowfall", "mm", 1.0), ("SNWD", "snow_depth", "mm", 1.0))


def ghcn_stations(text: str) -> dict:
    """Station id -> (name, WMO number, country) from ghcnd-stations.txt or
    ghcnh-station-list.txt: id in columns 1-11, name in 42-71, WMO number in 81-85, and in the
    hourly list a two-letter country after it."""
    return {line[:11]: (line[41:71].strip(), line[80:85].strip(), line[86:88].strip())
            for line in text.splitlines() if len(line) >= 42}


def ghcn_allowed(station: str, name: str = "", wmo: str = "", country: str = "") -> bool:
    """Not a station of the Australian Bureau of Meteorology (the temperature_rain benchmark is
    its network: ids AS*, country AU, its WMO numbers, also when the id carries them), and not
    in Jena nor named after the Saugeen."""
    australian = (station[:2] == "AS" or country == "AU" or bool(AUSTRALIA.fullmatch(wmo))
                  or (station[2:3] == "M" and bool(AUSTRALIA.fullmatch(station[-5:]))))
    return not australian and not FORBIDDEN_PLACE.search(name)


def s3_keys(page: str):
    """One page of an S3-style listing -> (keys, marker of the next page or None)."""
    keys = re.findall(r"<Key>([^<]+)</Key>", page)
    if not keys or "<IsTruncated>true</IsTruncated>" not in page:
        return keys, None
    more = re.search(r"<NextMarker>([^<]+)</NextMarker>", page)
    return keys, more.group(1) if more else keys[-1]


def ghcnh_item(station: str, frame):
    """Reports of one station (the GHCNh columns: DATE, one column per variable and its
    `_Quality_Code`) -> an hourly item. A report belongs to the hour that ends at or after it
    (a METAR of 12:53 is the observation of 13:00); temperature, humidity, pressure, wind
    speed and visibility are the mean of the reports of the hour, precipitation is the last
    amount reported in it (the reports of an hour carry its running total), cloud cover is the
    total in oktas (the first field of sky_condition, else the largest layer). Values flagged
    suspect or erroneous (codes 2, 3, 6, 7) or failed by a check (a lower-case letter) are
    left out. Pressure is the station-level one, or the sea-level one where the station
    reports no other."""
    import pandas as pd
    when = pd.to_datetime(frame["DATE"], format="ISO8601", errors="coerce")
    frame = frame[when.notna().to_numpy()]
    order = np.argsort(stamps(when[when.notna()]), kind="stable")
    frame = frame.iloc[order]
    hour = -(-stamps(when[when.notna()])[order] // 3600)

    def number(column):
        if column not in frame:
            return np.full(len(frame), np.nan)
        x = numbers(frame[column], np.float64)
        lo, hi = GHCNH_RANGE.get(column, (-np.inf, np.inf))
        x[(x < lo) | (x > hi)] = np.nan
        if column + "_Quality_Code" in frame:
            x[truth(frame[column + "_Quality_Code"].fillna("").astype(str).str.match(r"[2367a-z]"))] = np.nan
        return x

    def oktas(column, pattern):
        if column not in frame:
            return np.full(len(frame), np.nan)
        x = numbers(frame[column].fillna("").astype(str).str.extract(pattern)[0], np.float64)
        return np.where(x <= 8, x, np.nan)

    table = pd.DataFrame({c: number(c) for c, _, _ in GHCNH_STATE})
    cover = oktas("sky_condition", r"^(\d\d)")
    for prefix in ("sky_cover_summation_", "sky_cover_layer_"):
        layers = np.stack([oktas(f"{prefix}{i}", r":(\d\d)") for i in range(1, 5)])
        cover = np.where(np.isfinite(cover) | np.isnan(layers).all(axis=0), cover,
                         np.nanmax(np.where(np.isnan(layers), -1.0, layers), axis=0))
    table["cloud_cover"] = cover
    table["precipitation"] = number("precipitation")
    if not len(table):
        return None
    groups = table.groupby(hour)
    hourly = groups.mean()
    hourly["precipitation"] = groups["precipitation"].last()
    pressure = "station_level_pressure" if hourly["station_level_pressure"].notna().any() else "sea_level_pressure"
    channels = [("temperature", "temperature", "degC"), ("relative_humidity", "humidity", "%"),
                (pressure, "pressure" if pressure.startswith("station") else pressure, "hPa"),
                ("wind_speed", "wind_speed", "m/s"), ("precipitation", "precipitation", "mm"),
                ("visibility", "visibility", ""), ("cloud_cover", "cloud_cover", "okta")]
    values = hourly[[c for c, _, _ in channels]].to_numpy(np.float32)
    return station_item(f"ghcnh_{station}", [(hourly.index.to_numpy(np.int64) * 3600, values)],
                        [(name, unit) for _, name, unit in channels], 3600)


def ghcn_hourly(raw: Path, out: Path) -> None:
    """NOAA GHCN-Hourly: hourly weather of 1,500 stations of the world, 2010 to 2019.

    Temperature, humidity, pressure, wind speed, precipitation, visibility and cloud cover;
    Australia and Jena are left out, and the years are those before our ISD-Lite subsets."""
    if done(out, "ghcnh_H"):
        return
    import pandas as pd
    import pyarrow.parquet as pq
    stations = ghcn_stations(get(GHCNH + "hourly/doc/ghcnh-station-list.txt").decode("utf-8", "replace"))
    years_of = {}
    for year in GHCNH_YEARS:
        marker, prefix = "", f"hourly/access/by-year/{year}/parquet/"
        while marker is not None:
            keys, marker = s3_keys(get(f"{GHCNH}?prefix={prefix}&delimiter=/&marker={urllib.parse.quote(marker)}").decode())
            for key in keys:
                m = re.fullmatch(rf"GHCNh_(.{{11}})_{year}\.parquet", key.rsplit("/", 1)[-1])
                if m:
                    years_of.setdefault(m.group(1), []).append(year)
    pool = [s for s, years in years_of.items()
            if len(years) >= GHCNH_MIN_YEARS and s in stations and ghcn_allowed(s, *stations[s])]
    chosen = sample(pool, GHCNH_STATIONS)
    jobs = [(s, f"{GHCNH}hourly/access/by-year/{y}/parquet/GHCNh_{s}_{y}.parquet", raw / "ghcnh" / str(y) / f"{s}.parquet")
            for s in chosen for y in sorted(years_of[s])]
    paths = fetch_all("ghcnh_H", [job[1:] for job in jobs])

    def items():
        k = 0
        for station in chosen:
            frames = []
            for _ in years_of[station]:
                if paths[k]:
                    have = set(pq.read_schema(paths[k]).names)
                    frames.append(pq.read_table(paths[k], columns=[c for c in GHCNH_COLUMNS if c in have]).to_pandas())
                k += 1
            item = ghcnh_item(station, pd.concat(frames, ignore_index=True)) if frames else None
            if item:
                yield item

    emit_items(out, "ghcnh_H", items(), "H", "weather", "CC0-1.0",
               "https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly")


def ghcnd_long(inventory: str, span: int = GHCND_SPAN) -> list:
    """Stations whose maximum temperature, minimum temperature and precipitation each span
    `span` years or more, from ghcnd-inventory.txt (id, latitude, longitude, element, first
    year, last year)."""
    seen = {}
    for line in inventory.splitlines():
        p = line.split()
        if len(p) == 6 and p[3] in ("TMAX", "TMIN", "PRCP") and int(p[5]) - int(p[4]) + 1 >= span:
            seen.setdefault(p[0], set()).add(p[3])
    return sorted(s for s, elements in seen.items() if len(elements) == 3)


def ghcnd_item(station: str, frame):
    """Rows of a `by_station` file (columns date YYYYMMDD, element, value, quality) -> a daily
    item: maximum and minimum temperature (degC), precipitation, snowfall and snow depth (mm).
    A value that failed a quality check (a non-empty quality flag) is left out."""
    import pandas as pd
    frame = frame[truth(frame["quality"].isna()) | truth(frame["quality"].astype(str).str.strip() == "")]
    parts = []
    for element, _, _, scale in GHCND_ELEMENTS:
        rows = frame[frame["element"] == element]
        when = pd.to_datetime(rows["date"].astype(str), format="%Y%m%d", errors="coerce")
        ok = when.notna().to_numpy()
        parts.append((stamps(when[ok]), numbers(rows["value"])[ok] * scale))
    return station_item(f"ghcnd_{station}", parts, [(name, unit) for _, name, unit, _ in GHCND_ELEMENTS], 86400)


def ghcn_daily(raw: Path, out: Path) -> None:
    """NOAA GHCN-Daily: 4,000 daily records of sixty years or more, one item a station.

    Maximum and minimum temperature, precipitation, snowfall and snow depth; Australia and
    Jena are left out."""
    if done(out, "ghcnd_D"):
        return
    import pandas as pd
    stations = ghcn_stations(fetch(GHCND + "ghcnd-stations.txt", raw / "ghcnd" / "ghcnd-stations.txt").read_text("utf-8", "replace"))
    long = ghcnd_long(fetch(GHCND + "ghcnd-inventory.txt", raw / "ghcnd" / "ghcnd-inventory.txt").read_text())
    pool = [s for s in long if s in stations and ghcn_allowed(s, *stations[s])
            and (GHCND_COUNTRIES is None or s[:2] in GHCND_COUNTRIES)]
    chosen = sample(pool, GHCND_STATIONS)
    paths = fetch_all("ghcnd_D", [(f"{GHCND}by_station/{s}.csv.gz", raw / "ghcnd" / "by_station" / f"{s}.csv.gz")
                                  for s in chosen])

    def items():
        for station, path in zip(chosen, paths):
            if path:
                frame = pd.read_csv(path, header=None, usecols=[1, 2, 3, 5], dtype={"quality": str},
                                    names=["station", "date", "element", "value", "measure", "quality", "source", "hour"])
                item = ghcnd_item(station, frame)
                if item:
                    yield item

    emit_items(out, "ghcnd_D", items(), "D", "weather", "Public domain (NOAA NCEI, no licence named)",
               "https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily")


# ---------------------------------------------------------------- solar wind and geomagnetic indices
SPDF = "https://spdf.gsfc.nasa.gov/pub/data/omni/"
GFZ = "https://kp.gfz.de/app/files/"
# (word of the record, channel, unit, fill value) of the columns kept: the field and the plasma
# measured upstream, which are NASA's. The records also carry AE, AL, AU, SYM, ASY and Dst
# (WDC Kyoto: no commercial use), PC (DTU and AARI), the sunspot number (SILSO: CC BY-NC),
# Kp and ap (taken from GFZ instead) and F10.7: none of those words is read.
OMNI_MINUTE = ((13, "b_magnitude", "nT", 9999.99), (14, "bx_gse", "nT", 9999.99), (17, "by_gsm", "nT", 9999.99),
               (18, "bz_gsm", "nT", 9999.99), (21, "flow_speed", "km/s", 99999.9), (25, "proton_density", "cm-3", 999.99),
               (26, "proton_temperature", "K", 9999999.0), (27, "flow_pressure", "nPa", 99.99),
               (28, "electric_field", "mV/m", 999.99))
OMNI_HOUR = ((8, "b_magnitude", "nT", 999.9), (12, "bx_gse", "nT", 999.9), (15, "by_gsm", "nT", 999.9),
             (16, "bz_gsm", "nT", 999.9), (24, "flow_speed", "km/s", 9999.0), (23, "proton_density", "cm-3", 999.9),
             (22, "proton_temperature", "K", 9999999.0), (28, "flow_pressure", "nPa", 99.99),
             (35, "electric_field", "mV/m", 999.99))
OMNI_MINUTE_YEARS, OMNI_HOUR_YEARS = (1981, 2025), (1963, 2025)


def omni_table(handle, columns, minutes: bool):
    """One OMNI file (blank-separated words: year, day of year, hour, and the minute in the
    one-minute files; each column has its own fill value) -> (seconds at the start of each
    average, values of the `columns` asked for, and of no other)."""
    import pandas as pd
    clock = [0, 1, 2] + ([3] if minutes else [])
    frame = pd.read_csv(handle, sep=r"\s+", header=None, usecols=clock + [c for c, _, _, _ in columns])
    year, day, hour = (frame[c].to_numpy(np.int64) for c in (0, 1, 2))
    when = ((year - 1970).astype("datetime64[Y]").astype("datetime64[s]").astype(np.int64)
            + (day - 1) * 86400 + hour * 3600 + (frame[3].to_numpy(np.int64) * 60 if minutes else 0))
    values = np.stack([frame[c].to_numpy(np.float32) for c, _, _, _ in columns], axis=1)
    for j, (_, _, _, fill) in enumerate(columns):
        values[values[:, j] >= 0.999 * fill, j] = np.nan
    return when, values


def gfz_days(frame) -> np.ndarray:
    """Seconds at the start of the day written in the first three words (year, month, day)."""
    import pandas as pd
    return stamps(pd.to_datetime(pd.DataFrame({"year": frame[0], "month": frame[1], "day": frame[2]})))


def gfz_hpo(text: str):
    """An `Hp30_ap30` or `Hp60_ap60` file of GFZ (header lines starting with #, then year,
    month, day, start hour, ..., Hp, ap, D; -1 for a missing value) -> (seconds at the start
    of each interval, [n, 2] values of Hp and ap)."""
    import pandas as pd
    frame = pd.read_csv(io.StringIO(text), sep=r"\s+", comment="#", header=None)
    when = gfz_days(frame) + np.round(frame[3].to_numpy(np.float64) * 3600).astype(np.int64)
    values = np.array(frame[[7, 8]], dtype=np.float32)
    values[values < 0] = np.nan
    return when, values


def gfz_kp(text: str):
    """The `Kp_ap_Ap_SN_F107_since_1932` file of GFZ (one line per day: Kp1..Kp8 in words 8 to
    15, ap1..ap8 in words 16 to 23) -> (seconds at the start of each three hours, [n, 2] values
    of Kp and ap). The sunspot number of the same lines (CC BY-NC) is not read."""
    import pandas as pd
    frame = pd.read_csv(io.StringIO(text), sep=r"\s+", comment="#", header=None, usecols=range(23))
    when = (gfz_days(frame)[:, None] + np.arange(8) * 10800).reshape(-1)
    values = np.stack([frame[list(range(7, 15))].to_numpy(np.float32).reshape(-1),
                       frame[list(range(15, 23))].to_numpy(np.float32).reshape(-1)], axis=1)
    values[values < 0] = np.nan
    return when, values


def held(when, index_when, index_values, period: int) -> np.ndarray:
    """The value of an index given per interval of `period` seconds, at each time of `when`:
    the index of the interval the time falls in, NaN outside every interval."""
    order = np.argsort(index_when)
    index_when, index_values = np.asarray(index_when)[order], np.asarray(index_values, dtype=np.float32)[order]
    at = np.searchsorted(index_when, when, side="right") - 1
    inside = (at >= 0) & (np.asarray(when) - index_when[np.clip(at, 0, None)] < period)
    return np.where(inside, index_values[np.clip(at, 0, None)], np.nan).astype(np.float32)


def omni_item(ident: str, when, values, columns, indices, step: int):
    """The solar wind of one file (role "past": measured upstream of the Earth, it reaches the
    magnetosphere before the indices answer) and the geomagnetic indices held over each of
    their intervals (role "target") -> one item on a grid of `step` seconds. `indices` are
    (name, seconds, values, seconds of an interval)."""
    start, grid = on_grid([(when, values)], step)
    clock = start + np.arange(len(grid), dtype=np.int64) * step
    channels = [(name, grid[:, j], unit, "past") for j, (_, name, unit, _) in enumerate(columns)]
    channels += [(name, held(clock, w, v, period), "", "target") for name, w, v, period in indices]
    return {"id": ident, "start": start, "channels": channels}


def with_indices(item: dict, names) -> dict:
    """The item, once its indices `names` are seen to cover it: an index file whose layout
    changed would otherwise leave the solar wind without its targets, and without a word."""
    for name, x, _, _ in item["channels"]:
        if name in names and np.isfinite(x).mean() < 0.9:
            raise ValueError(f"{item['id']}: the index {name} covers {np.isfinite(x).mean():.0%} of the steps")
    return item


def omni(raw: Path, out: Path) -> None:
    """NASA OMNI solar wind with the geomagnetic indices of GFZ, by the minute and by the hour.

    Field, speed, density, temperature, pressure and electric field upstream of the Earth
    (role "past") and the indices they drive (role "target"): one minute with Hp30 and ap30
    (1981-2025, an item a year), one hour with Hp60, ap60, Kp and ap (1963-2025, one item)."""
    text = lambda name: fetch(GFZ + name, raw / "gfz" / name).read_text()
    if not done(out, "omni_T"):
        half = gfz_hpo(text("Hp30_ap30_complete_series.txt"))
        years = range(OMNI_MINUTE_YEARS[0], OMNI_MINUTE_YEARS[1] + 1)
        paths = fetch_all("omni_T", [(f"{SPDF}high_res_omni/omni_min{y}.asc", raw / "omni" / f"omni_min{y}.asc")
                                     for y in years], workers=2)

        def items():
            for year, path in zip(years, paths):
                if path:
                    when, values = omni_table(path, OMNI_MINUTE, minutes=True)
                    item = omni_item(f"omni_{year}", when, values, OMNI_MINUTE,
                                     [("hp30", half[0], half[1][:, 0], 1800), ("ap30", half[0], half[1][:, 1], 1800)], 60)
                    yield with_indices(item, ("hp30", "ap30") if year >= 1985 else ())      # Hp30 begins in 1985

        emit_items(out, "omni_T", items(), "T", "space weather", "CC0-1.0 (NASA SPDF); CC-BY-4.0 (GFZ indices)",
                   "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/")
    if not done(out, "omni_H"):
        hour, three = gfz_hpo(text("Hp60_ap60_complete_series.txt")), gfz_kp(text("Kp_ap_Ap_SN_F107_since_1932.txt"))
        years = range(OMNI_HOUR_YEARS[0], OMNI_HOUR_YEARS[1] + 1)
        paths = fetch_all("omni_H", [(f"{SPDF}low_res_omni/omni2_{y}.dat", raw / "omni" / f"omni2_{y}.dat")
                                     for y in years], workers=2)
        when, values = stacked([omni_table(path, OMNI_HOUR, minutes=False) for path in paths if path], len(OMNI_HOUR))
        indices = [("hp60", hour[0], hour[1][:, 0], 3600), ("ap60", hour[0], hour[1][:, 1], 3600),
                   ("kp", three[0], three[1][:, 0], 10800), ("ap", three[0], three[1][:, 1], 10800)]
        emit_items(out, "omni_H", [with_indices(omni_item("omni", when, values, OMNI_HOUR, indices, 3600), ("kp", "ap"))],
                   "H", "space weather",
                   "CC0-1.0 (NASA SPDF); CC-BY-4.0 (GFZ indices)", "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/")


# ---------------------------------------------------------------- European air quality
EEA = "https://eeadmz1batchservice02.blob.core.windows.net/airquality-p-e1a"
EEA_POLLUTANTS = {1: "SO2", 5: "PM10", 7: "O3", 8: "NO2", 9: "NOx", 10: "CO", 20: "C6H6", 38: "NO", 6001: "PM2.5"}
# A station is drawn among those whose files weigh 200 kB together (about two years of hourly
# values of one pollutant): the passive samplers, a few rows a year each, are most of the names.
EEA_STATIONS_PER_COUNTRY, EEA_MIN_BYTES = 100, 200_000
# Country -> months left out. The kdd_cup_2018 benchmark holds the London monitors from 2017-01
# to 2018-06, and the file names of the United Kingdom do not say where a monitor stands: the
# window is cut from every British one. The Italian device of the UCI air-quality benchmark
# ran from 2004-03 to 2005-04 beside a reference analyser of the national network.
EEA_MASKED = {"GB": ("2017-01-01", "2018-07-01"), "IT": ("2004-03-01", "2005-05-01")}
# Where the station can be read in the name of a sampling point (the reporting countries each
# write it their own way); a name none of these reads is an item of its own.
EEA_STATION = (r"SPO?[-._](?:STA-|[A-Z]{2}[._])?([A-Z]{2}[0-9A-Z]{4,7}?)(?=[-_.]|Sample)",    # SPO-LU0101A_00008_100
               r"SPO\.CZ_([0-9A-Z]{5})_",                                                # SPO.CZ_ABRAA_NO2_40268
               r"SP_(\d{8})_",                                                           # SP_01022001_10_47
               r"SPO\.(\d\d\.\w+)\.\d+\.\d+\.\d+$")                                       # SPO.01.0001.1557.8.1


def eea_blobs(page: str):
    """One page of the listing of the container -> ({blob `<country>/<sampling
    point>.parquet`: its size in bytes}, marker of the next page or None)."""
    found = re.findall(r"<Name>([^<]+\.parquet)</Name>.*?<Content-Length>(\d+)</Content-Length>", page, re.S)
    more = re.search(r"<NextMarker>([^<]+)</NextMarker>", page)
    return {name: int(size) for name, size in found}, more.group(1) if more else None


def eea_station(blob: str) -> str:
    """`<country>/<sampling point>.parquet` -> `<country>_<station>` when the name of the
    sampling point says its station, `<country>_<sampling point>` otherwise."""
    country, point = blob[:-len(".parquet")].split("/", 1)
    for pattern in EEA_STATION:
        m = re.match(pattern, point)
        if m:
            return f"{country}_{m.group(1)}"
    return f"{country}_{point}"


def eea_masked(country: str, when: np.ndarray) -> np.ndarray:
    """True at the times (seconds) of a country that a test benchmark covers."""
    if country not in EEA_MASKED:
        return np.zeros(len(when), dtype=bool)
    lo, hi = (seconds(day) for day in EEA_MASKED[country])
    return (np.asarray(when) >= lo) & (np.asarray(when) < hi)


def eea_item(ident: str, frame):
    """Rows of the sampling points of one station (columns Samplingpoint, Pollutant, Start,
    Value, Unit, AggType, Validity) -> an hourly item, one channel per pollutant among
    EEA_POLLUTANTS. Only hourly rows that are valid (Validity above 0) are kept; where two
    sampling points of a station measure one pollutant in the same hour, the first in name
    order stays. One step is an hour, at the Start the source gives."""
    import pandas as pd
    country = ident.split("_", 1)[0]
    frame = frame[truth(frame["AggType"] == "hour") & truth(frame["Validity"] > 0) & truth(frame["Pollutant"].isin(list(EEA_POLLUTANTS)))]
    when = stamps(frame["Start"])
    keep = ~eea_masked(country, when) & (when < END)
    when, frame = when[keep], frame[keep]
    if not len(frame):
        return None
    code, point = frame["Pollutant"].to_numpy(), pd.factorize(frame["Samplingpoint"], sort=True)[0]
    value, unit = numbers(frame["Value"]), frame["Unit"].to_numpy()
    value[(value <= -900) | (value >= 99999)] = np.nan       # the fill values, whatever their flag says
    order = np.lexsort((-point, code))                       # the first sampling point is written last
    lo, n = int(when.min()) // 3600, int(when.max()) // 3600 - int(when.min()) // 3600 + 1
    channels = []
    for a, b in runs(code[order]):
        rows = order[a:b]
        x = np.full(n, np.nan, dtype=np.float32)
        x[when[rows] // 3600 - lo] = value[rows]
        channels.append((EEA_POLLUTANTS[int(code[rows[0]])], x, text(unit[rows[-1]]), ""))
    return {"id": ident, "start": lo * 3600, "channels": channels}


def eea_air(raw: Path, out: Path) -> None:
    """Europe, EEA: hourly pollutants of up to 100 stations per country, 2013 on.

    SO2, NO2, NO, NOx, O3, CO, benzene, PM10 and PM2.5 of the verified data set, one item a
    station; the United Kingdom without 2017-01 to 2018-06."""
    if done(out, "eea_air_H"):
        return
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    blobs, marker = {}, ""
    while marker is not None:
        page = get(f"{EEA}?restype=container&comp=list&marker={urllib.parse.quote(marker, safe='')}")
        found, marker = eea_blobs(page.decode("utf-8-sig"))
        blobs.update(found)
    stations = {}
    for blob in sorted(blobs):
        stations.setdefault(eea_station(blob), []).append(blob)
    stations = {s: files for s, files in stations.items() if sum(blobs[b] for b in files) >= EEA_MIN_BYTES}
    chosen = []
    for country in sorted({s.split("_", 1)[0] for s in stations}):
        chosen += sample([s for s in stations if s.split("_", 1)[0] == country], EEA_STATIONS_PER_COUNTRY)
    jobs = [(f"{EEA}/{urllib.parse.quote(blob)}", raw / "eea" / blob) for s in chosen for blob in stations[s]]
    paths = iter(fetch_all("eea_air_H", jobs))
    columns = ["Samplingpoint", "Pollutant", "Start", "Value", "Unit", "AggType", "Validity"]

    def items():
        for station in chosen:
            frames = []
            for path in [next(paths) for _ in stations[station]]:
                if path:
                    table = pq.read_table(path, columns=columns)
                    table = table.set_column(3, "Value", table["Value"].cast(pa.float64()))
                    frames.append(table.to_pandas())
            item = eea_item(station, pd.concat(frames, ignore_index=True)) if frames else None
            if item:
                yield item

    emit_items(out, "eea_air_H", items(), "H", "air quality", "CC-BY-4.0",
               "https://eeadmz1-downloads-webapp.azurewebsites.net/")


# ---------------------------------------------------------------- USDA NASS Quick Stats
NASS = "https://www.nass.usda.gov"
NASS_FILES = ("crops", "animals_products")
NASS_COLUMNS = ("COMMODITY_DESC", "CLASS_DESC", "PRODN_PRACTICE_DESC", "UTIL_PRACTICE_DESC", "STATISTICCAT_DESC",
                "UNIT_DESC", "SHORT_DESC", "DOMAIN_DESC", "AGG_LEVEL_DESC", "STATE_ALPHA", "YEAR", "FREQ_DESC",
                "BEGIN_CODE", "REFERENCE_PERIOD_DESC", "WEEK_ENDING", "VALUE")
NASS_WEEKLY = r"(PROGRESS|CONDITION)(, PREVIOUS YEAR|, 5 YEAR AVG)?"
SUNDAY = 3 * 86400                       # 1970-01-04, the first Sunday after the epoch


def nass_links(page: str) -> dict:
    """Kind -> address of the bulk file `qs.<kind>_<date>.txt.gz` that the datasets page names
    today (the date in the name changes every day)."""
    return {kind: NASS + path for path, kind in re.findall(r'href="(/[^"]*/qs\.([a-z_]+)_\d{8}\.txt\.gz)"', page)}


def nass_kept(frame):
    """The rows of a Quick Stats file the subsets use: totals of a state or of the country,
    weekly crop progress and condition, monthly and annual prices received."""
    statistic, rate = frame["STATISTICCAT_DESC"], frame["FREQ_DESC"]
    weekly = truth(rate == "WEEKLY") & truth(statistic.str.fullmatch(NASS_WEEKLY))
    price = truth(statistic == "PRICE RECEIVED") & truth(rate.isin(["MONTHLY", "ANNUAL"]))
    level = truth(frame["AGG_LEVEL_DESC"].isin(["NATIONAL", "STATE"])) & truth(frame["DOMAIN_DESC"] == "TOTAL")
    return frame[level & (weekly | price) & (numbers(frame["YEAR"]) < END_YEAR)]


def nass_value(column) -> np.ndarray:
    """VALUE as numbers: thousands are separated by commas, withheld or negligible figures are
    written (D), (Z), (NA), (S)."""
    return numbers(column.astype(str).str.replace(",", "", regex=False).str.strip())


def nass_weekly_items(frame, statistic: str):
    """Weekly rows of one statistic ("PROGRESS" or "CONDITION") -> one item per crop and state:
    the stages of the crop (per cent planted, emerged, harvested...) or its condition classes
    as channels, each followed by the value of the same week a year before and by the five-year
    average that the report prints beside it (role "known": both are fixed before the week
    begins). One step is a week, ending on the Sunday nearest to WEEK_ENDING (the reports are
    dated on Sundays, a few old ones on Saturdays); the weeks out of season are holes."""
    import pandas as pd
    rows = frame[truth(frame["FREQ_DESC"] == "WEEKLY") & truth(frame["STATISTICCAT_DESC"].str.fullmatch(statistic + r"(, .*)?"))]
    day = pd.to_datetime(rows["WEEK_ENDING"], format="%Y-%m-%d", errors="coerce")
    rows, day = rows[day.notna().to_numpy()], day[day.notna()]
    week = (stamps(day) - SUNDAY + 3 * 86400) // 604800
    crop, crops = pd.factorize(rows["COMMODITY_DESC"] + ", " + rows["CLASS_DESC"] + ", " + rows["PRODN_PRACTICE_DESC"]
                               + ", " + rows["UTIL_PRACTICE_DESC"] + " @ " + rows["STATE_ALPHA"], sort=True)
    # "PCT PLANTED", then "PCT PLANTED, 5 YEAR AVG" and "PCT PLANTED, PREVIOUS YEAR"
    channel, names = pd.factorize(rows["UNIT_DESC"] + rows["STATISTICCAT_DESC"].str[len(statistic):], sort=True)
    variant = truth(rows["STATISTICCAT_DESC"] != statistic)
    value = nass_value(rows["VALUE"])
    order = np.lexsort((week, channel, crop))
    for a, b in runs(crop[order]):
        mine = order[a:b]
        lo, n = int(week[mine].min()), int(week[mine].max() - week[mine].min()) + 1
        channels = []
        for c, d in runs(channel[mine]):
            x = np.full(n, np.nan, dtype=np.float32)
            x[week[mine[c:d]] - lo] = value[mine[c:d]]
            channels.append((str(names[channel[mine[c]]]), x, "%", "known" if variant[mine[c]] else ""))
        yield {"id": f"{statistic.lower()}: {crops[crop[mine[0]]]}", "start": lo * 604800 + SUNDAY, "channels": channels}


def nass_price_items(frame, rate: str):
    """Rows of the prices received at one rate ("MONTHLY" or "ANNUAL") -> one item per data
    item (SHORT_DESC), state and reference period (calendar or marketing year), one channel.
    One step is a month (BEGIN_CODE) or a year."""
    import pandas as pd
    rows = frame[truth(frame["STATISTICCAT_DESC"] == "PRICE RECEIVED") & truth(frame["FREQ_DESC"] == rate)]
    rows = rows[np.array([not FORBIDDEN_PRICE.search(str(name)) for name in rows["SHORT_DESC"]], dtype=bool)]
    step = numbers(rows["YEAR"], np.float64)
    label = rows["SHORT_DESC"]
    if rate == "MONTHLY":
        month = numbers(rows["BEGIN_CODE"], np.float64)
        step = np.where((month >= 1) & (month <= 12), step * 12 + month - 1, np.nan)
    else:
        label = label + ", " + rows["REFERENCE_PERIOD_DESC"]
    rows, label, step = rows[np.isfinite(step)], label[np.isfinite(step)], step[np.isfinite(step)].astype(np.int64)
    key, keys = pd.factorize(label + " @ " + rows["STATE_ALPHA"], sort=True)
    value, unit = nass_value(rows["VALUE"]), rows["UNIT_DESC"].to_numpy()
    order = np.lexsort((step, key))
    for a, b in runs(key[order]):
        mine = order[a:b]
        lo = int(step[mine].min())
        x = np.full(int(step[mine].max()) - lo + 1, np.nan, dtype=np.float32)
        x[step[mine] - lo] = value[mine]
        first = f"{lo // 12}-{lo % 12 + 1:02d}-01" if rate == "MONTHLY" else f"{lo}-01-01"
        yield {"id": str(keys[key[mine[0]]]), "start": seconds(first), "channels": [("price_received", x, text(unit[mine[0]]), "")]}


def nass(raw: Path, out: Path) -> None:
    """United States, USDA NASS: weekly crop progress and condition, monthly and yearly prices.

    One item per commodity and state (or the whole country), from the bulk files of Quick
    Stats."""
    subsets = {"nass_progress_W": ("W", lambda f: nass_weekly_items(f, "PROGRESS")),
               "nass_condition_W": ("W", lambda f: nass_weekly_items(f, "CONDITION")),
               "nass_prices_M": ("M", lambda f: nass_price_items(f, "MONTHLY")),
               "nass_prices_A": ("A", lambda f: nass_price_items(f, "ANNUAL"))}
    if all(done(out, s) for s in subsets):
        return
    import pandas as pd
    links = nass_links(get(NASS + "/datasets").decode("utf-8", "replace"))
    kept = []
    for kind in NASS_FILES:
        path = fetch(links[kind], raw / "nass" / f"qs.{kind}.txt.gz", timeout=1800)
        for chunk in pd.read_csv(path, sep="\t", usecols=list(NASS_COLUMNS), dtype=str, chunksize=1_000_000,
                                 quoting=3, keep_default_na=False, encoding_errors="replace"):
            kept.append(nass_kept(chunk))
    frame = pd.concat(kept, ignore_index=True)
    if frame.empty:
        raise ValueError("nass: no weekly progress, condition or price row in the bulk files")
    for subset, (freq, items) in subsets.items():
        if not done(out, subset):
            emit_items(out, subset, items(frame), freq, "agriculture", "Public domain (USDA NASS)",
                       "https://www.nass.usda.gov/datasets")


# ---------------------------------------------------------------- FAOSTAT
FAO = "https://bulks-faostat.fao.org/production/"
FAO_DOMAINS = (("production", "Production_Crops_Livestock"), ("trade", "Trade_CropsLivestock"),
               ("prices", "Prices"), ("forestry", "Forestry"))


def fao_allowed(domain: str) -> bool:
    """Not an emission inventory (`Emissions_*`, emission intensities and indicators): the
    world CO2 emissions benchmark is made of such national inventories."""
    return not re.search("emission", domain, re.I)


def fao_items(frame, monthly: bool = False):
    """Normalized FAOSTAT rows (Area Code, Area, Item Code, Item, Element, Year, Unit, Value,
    Flag, and Months Code in the price file) -> one item per country and product, its elements
    as channels (area harvested, yield and production; import and export quantity and value;
    the producer price in each currency) on a yearly axis, or a monthly one for the monthly
    prices. Groups of countries (area codes from 5000, and 351, China with its three other
    entries) and the values FAO imputed (flag I) are left out."""
    import pandas as pd
    area = numbers(frame["Area Code"], np.float64)
    keep = (area < 5000) & (area != 351) & ~truth(frame["Flag"] == "I") & (numbers(frame["Year"], np.float64) < END_YEAR)
    if "Months Code" in frame:
        month = numbers(frame["Months Code"], np.float64)
        keep &= ((month >= 7001) & (month <= 7012)) if monthly else (month == 7021)
    elif monthly:
        return
    frame = frame[keep]
    if not len(frame):
        return
    step = pd.to_numeric(frame["Year"]).to_numpy().astype(np.int64)
    if monthly:
        step = step * 12 + pd.to_numeric(frame["Months Code"]).to_numpy().astype(np.int64) - 7001
    product = pd.factorize(frame["Item Code"].astype(str), sort=True)[0]       # as text: one order under every pandas
    key = area[keep].astype(np.int64) * (int(product.max()) + 1) + product
    element, elements = pd.factorize(frame["Element"], sort=True)
    value = numbers(frame["Value"])
    country, item, unit = frame["Area"].to_numpy(), frame["Item"].to_numpy(), frame["Unit"].to_numpy()
    order = np.lexsort((step, element, key))
    for a, b in runs(key[order]):
        mine = order[a:b]
        lo = int(step[mine].min())
        n = int(step[mine].max()) - lo + 1
        channels = []
        for c, d in runs(element[mine]):
            x = np.full(n, np.nan, dtype=np.float32)
            x[step[mine[c:d]] - lo] = value[mine[c:d]]
            channels.append((str(elements[element[mine[c]]]), x, text(unit[mine[c]]), ""))
        first = f"{lo // 12}-{lo % 12 + 1:02d}-01" if monthly else f"{lo}-01-01"
        yield {"id": f"{country[mine[0]]} | {item[mine[0]]}", "start": seconds(first), "channels": channels}


def without_copies(items) -> list:
    """The items without the channels that repeat an earlier one up to an affine map (a price
    in two units, an index that is a rebased price): `distinct` of fetch_sources_c says which
    series are the first of their kind."""
    import fetch_sources_b as fb
    from fetch_sources_c import distinct
    items = list(items)
    first = distinct([x for it in items for _, x, _, _ in it["channels"]])
    out, k = [], 0
    for it in items:
        channels = []
        for channel in it["channels"]:
            x = fb.clean(channel[1])
            if x is not None and k < len(first) and x.shape == first[k].shape and np.array_equal(x, first[k], equal_nan=True):
                channels.append(channel)
                k += 1
        if channels:
            out.append({**it, "channels": channels})
    return out


def faostat(raw: Path, out: Path) -> None:
    """FAOSTAT: yearly production, trade, forestry and producer prices (also monthly) by country.

    One item per country and product, its elements as channels, affine copies removed; the
    emission inventories are not taken."""
    import pandas as pd
    columns = {"Area Code", "Area", "Item Code", "Item", "Element", "Year", "Months Code", "Unit", "Value", "Flag"}
    for label, domain in FAO_DOMAINS:
        rates = (("A", False), ("M", True)) if label == "prices" else (("A", False),)
        if all(done(out, f"faostat_{label}_{freq}") for freq, _ in rates):
            continue
        if not fao_allowed(domain):
            raise ValueError(f"faostat: {domain} is an emission inventory")
        name = f"{domain}_E_All_Data_(Normalized)"
        path = fetch(f"{FAO}{name.replace('(', '%28').replace(')', '%29')}.zip", raw / "faostat" / f"{domain}.zip", timeout=1800)
        strings = {c: "category" for c in ("Area", "Item Code", "Item", "Element", "Unit", "Flag")}
        frame = pd.read_csv(zipped(path, name), usecols=lambda c: c in columns, dtype=strings, encoding="latin-1")
        for freq, monthly in rates:
            if not done(out, f"faostat_{label}_{freq}"):
                emit_items(out, f"faostat_{label}_{freq}", without_copies(fao_items(frame, monthly)), freq,
                           "agriculture", "CC-BY-4.0", "https://www.fao.org/faostat/en/#data")


# ---------------------------------------------------------------- WFP food prices
WFP = "https://data.humdata.org/api/3/action/package_show?id=global-wfp-food-prices"
WFP_PAUSE = 2.0                          # the host challenges clients that hurry (HTTP 202, an empty answer)


def wfp_files(package: dict) -> list:
    """(year, address) of the yearly price files, up to 2025, that the record of the dataset
    names today (the addresses change when the files are rebuilt)."""
    found = [(re.search(r"wfp_food_prices_global_(\d{4})\.csv$", r["url"]), r["url"]) for r in package["result"]["resources"]]
    return sorted((int(m.group(1)), url) for m, url in found if m and int(m.group(1)) < END_YEAR)


def wfp_items(frame):
    """Rows of the price files (columns date, market_id, market, countryiso3, commodity, unit,
    priceflag, pricetype, currency, price) -> one item per market: what was actually collected
    there (priceflag "actual": aggregates and forecasts are left out), in local currency, one
    channel per commodity, unit and price type. One step is a month (the files date each
    price on the 15th). No WTI or Brent quotation is kept."""
    import pandas as pd
    names, codes = np.unique(frame["commodity"].astype(str).to_numpy(dtype=object), return_inverse=True)
    quoted = np.array([bool(FORBIDDEN_PRICE.search(name)) for name in names], dtype=bool)[codes]
    frame = frame[truth(frame["priceflag"] == "actual") & ~quoted]
    date = frame["date"].astype(str)
    month = date.str[:4].astype(int).to_numpy() * 12 + date.str[5:7].astype(int).to_numpy() - 1
    market, markets = pd.factorize(frame["countryiso3"].astype(str) + "_" + frame["market"].astype(str)
                                   + "_" + frame["market_id"].astype(str), sort=True)
    channel, names = pd.factorize(frame["commodity"].astype(str) + " [" + frame["unit"].astype(str) + ", "
                                  + frame["pricetype"].astype(str) + "]", sort=True)
    price, currency = numbers(frame["price"]), frame["currency"].to_numpy()
    order = np.lexsort((month, channel, market))
    for a, b in runs(market[order]):
        mine = order[a:b]
        lo = int(month[mine].min())
        n = int(month[mine].max()) - lo + 1
        channels = []
        for c, d in runs(channel[mine]):
            x = np.full(n, np.nan, dtype=np.float32)
            x[month[mine[c:d]] - lo] = price[mine[c:d]]
            channels.append((str(names[channel[mine[c]]]), x, text(currency[mine[c]]), ""))
        yield {"id": str(markets[market[mine[0]]]), "start": seconds(f"{lo // 12}-{lo % 12 + 1:02d}-01"), "channels": channels}


def wfp_prices(raw: Path, out: Path) -> None:
    """World Food Programme: monthly food prices since 1990, one item a market.

    The commodities priced on a market are its channels, in local currency."""
    if done(out, "wfp_food_prices_M"):
        return
    import pandas as pd
    record = get(WFP)
    if not record.strip().startswith(b"{"):
        raise IOError(f"wfp_prices: the record of the dataset did not come ({len(record)} bytes, no JSON): "
                      "the host is challenging this client")
    files = wfp_files(json.loads(record))
    paths = fetch_all("wfp_food_prices_M", [(url, raw / "wfp" / url.rsplit("/", 1)[-1]) for _, url in files], pause=WFP_PAUSE)
    columns = ["countryiso3", "date", "market", "market_id", "commodity", "unit", "priceflag", "pricetype", "currency", "price"]
    frame = pd.concat([pd.read_csv(path, usecols=columns, dtype={"price": "float64"}) for path in paths if path],
                      ignore_index=True)
    emit_items(out, "wfp_food_prices_M", wfp_items(frame), "M", "food prices", "CC-BY-3.0-IGO",
               "https://data.humdata.org/dataset/global-wfp-food-prices")


# ---------------------------------------------------------------- NOAA GML greenhouse gases
GML = "https://gml.noaa.gov/aftp/data/trace_gases/"
GML_INSITU = (("co2", "umol/mol"), ("ch4", "nmol/mol"))
GML_FLASK = (("co2", "umol/mol"), ("ch4", "nmol/mol"), ("co", "nmol/mol"), ("n2o", "nmol/mol"),
             ("sf6", "pmol/mol"), ("h2", "nmol/mol"))


def gml_names(listing: str, gas: str, kind: str) -> dict:
    """Site -> file name, among the files `<gas>_<site>_surface-<kind>.txt` of a directory
    listing (kind: "insitu_1_ccgg_HourlyData" or "flask_1_ccgg_month")."""
    return dict(sorted((site, name) for name, site in
                       re.findall(rf'href="({gas}_([a-z0-9]+)_surface-{kind}\.txt)"', listing)))


def gml_hourly(handle):
    """One hourly in-situ file (header lines starting with #, then a line of column names:
    site_code year month day hour ... value ... qcflag) -> (seconds, mole fraction). The fill
    value (-999.99) and the hours whose flag rejects them (a first character other than ".")
    are left out."""
    import pandas as pd
    frame = pd.read_csv(handle, sep=r"\s+", comment="#", usecols=["year", "month", "day", "hour", "value", "qcflag"],
                        dtype={"qcflag": str})
    when = pd.to_datetime(frame[["year", "month", "day", "hour"]], errors="coerce")
    value = numbers(frame["value"])
    ok = when.notna().to_numpy() & (value > -900) & truth(frame["qcflag"].str.startswith("."))
    return stamps(when[ok]), value[ok]


def gml_monthly(text: str):
    """One monthly flask file (header lines starting with #, then `site year month value`) ->
    (months since year 0, mole fraction)."""
    rows = [line.split() for line in text.splitlines() if line and not line.startswith("#")]
    rows = [r for r in rows if len(r) == 4]
    month = np.array([int(r[1]) * 12 + int(r[2]) - 1 for r in rows], dtype=np.int64)
    value = np.array([float(r[3]) for r in rows], dtype=np.float32)
    ok = (value > -900) & (month < END_YEAR * 12)
    return month[ok], value[ok]


def gml_flask_item(site: str, tables, gases=GML_FLASK):
    """The monthly tables (months, values) of the gases of one site, None for a gas it does
    not sample -> one item on a monthly axis."""
    present = [t[0] for t in tables if t is not None and len(t[0])]
    if not present:
        return None
    lo, hi = min(int(m.min()) for m in present), max(int(m.max()) for m in present)
    channels = []
    for (gas, unit), table in zip(gases, tables):
        x = np.full(hi - lo + 1, np.nan, dtype=np.float32)
        if table is not None:
            x[table[0] - lo] = table[1]
        channels.append((gas, x, unit, ""))
    return {"id": f"gml_flask_{site}", "start": seconds(f"{lo // 12}-{lo % 12 + 1:02d}-01"), "channels": channels}


def gml_gases(raw: Path, out: Path) -> None:
    """NOAA GML: hourly CO2 and CH4 at the baseline observatories, monthly flask means of six gases.

    One item per observatory (hourly) and per flask-sampling site (monthly: CO2, CH4, CO, N2O,
    SF6, H2)."""
    if not done(out, "gml_insitu_H"):
        names = {gas: gml_names(get(f"{GML}{gas}/in-situ/surface/txt/").decode(), gas, "insitu_1_ccgg_HourlyData")
                 for gas, _ in GML_INSITU}
        jobs = [(gas, site, f"{GML}{gas}/in-situ/surface/txt/{name}", raw / "gml" / name)
                for gas, _ in GML_INSITU for site, name in names[gas].items()]
        paths = fetch_all("gml_insitu_H", [job[2:] for job in jobs], workers=2)

        def items():
            for site in sorted({site for _, site, _, _ in jobs}):
                parts = [stacked([gml_hourly(p) for (g, s, _, _), p in zip(jobs, paths) if p and g == gas and s == site], 1)
                         for gas, _ in GML_INSITU]
                item = station_item(f"gml_{site}", parts, GML_INSITU, 3600)
                if item:
                    yield item

        emit_items(out, "gml_insitu_H", items(), "H", "atmosphere", "CC0-1.0", "https://gml.noaa.gov/aftp/data/trace_gases/")
    if not done(out, "gml_flask_M"):
        names = {gas: gml_names(get(f"{GML}{gas}/flask/surface/txt/").decode(), gas, "flask_1_ccgg_month")
                 for gas, _ in GML_FLASK}
        jobs = [(gas, site, f"{GML}{gas}/flask/surface/txt/{name}", raw / "gml" / name)
                for gas, _ in GML_FLASK for site, name in names[gas].items()]
        came = {(g, s): p for (g, s, _, _), p in zip(jobs, fetch_all("gml_flask_M", [job[2:] for job in jobs], workers=4))}

        def items():
            for site in sorted({site for _, site, _, _ in jobs}):
                tables = [gml_monthly(came[gas, site].read_text()) if came.get((gas, site)) else None for gas, _ in GML_FLASK]
                item = gml_flask_item(site, tables)
                if item:
                    yield item

        emit_items(out, "gml_flask_M", items(), "M", "atmosphere", "CC0-1.0", "https://gml.noaa.gov/aftp/data/trace_gases/")


FETCHERS = {f.__name__: f for f in (dwd_10min, meteofrance, meteoswiss, geosphere, ghcn_hourly, ghcn_daily, omni,
                                    eea_air, nass, faostat, wfp_prices, gml_gases)}
