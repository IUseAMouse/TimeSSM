"""
Collectors of the fourth batch, mobility and cities: flights against their schedule, trains
against their timetable, road counts, transit ridership, taxi pickups, parking, city service
calls, freight, and the metered buildings of a city. Licences and transformations:
docs/DATA_d.md.

Events (flights, train stops, trips, calls) are counted on a regular grid: a slot without an
event is 0 inside the files that came and a hole outside them. Measurements (volumes, meter
readings, rates) are never filled: a slot without a reading is a hole.
"""

import calendar
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from collect_common import UA, done, emit_items, fetch, get, seconds

DAY = 86400


# ---------------------------------------------------------------- shared
def _months(first, last):
    """(year, month) from `first` to `last`, both included."""
    return [(y, m) for y in range(first[0], last[0] + 1) for m in range(1, 13) if first <= (y, m) <= last]


def _month_days(year: int, month: int):
    """(day of the first of the month, day after its last), in days since 1970."""
    lo = seconds(f"{year}-{month:02d}-01") // DAY
    return lo, lo + calendar.monthrange(year, month)[1]


def _soql(portal: str, dataset: str, **clauses) -> str:
    """A SoQL request on a Socrata portal, answered in CSV."""
    return f"{portal}/resource/{dataset}.csv?" + urllib.parse.urlencode(
        {f"${k}": v for k, v in clauses.items()}, quote_via=urllib.parse.quote)


def _fetch_all(jobs, what: str, absent=(404,), workers: int = 1, **kw):
    """[(url, path)] -> the paths, None where a file could not be had, `workers` requests at a
    time. A refusal (401, 403, 429, unless the source answers so for a file it does not have)
    stops the collector; more than a fifth of the files missing is an error; the counts are
    printed."""
    def one(job):
        try:
            return fetch(*job, **kw)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429) and e.code not in absent:
                raise
        except OSError:
            pass

    pool = ThreadPoolExecutor(workers)
    try:
        paths = list(pool.map(one, jobs))
    finally:
        pool.shutdown(cancel_futures=True)      # after a refusal, nothing more is asked
    came = sum(p is not None for p in paths)
    if (len(paths) - came) * 5 > len(paths):
        raise RuntimeError(f"{what}: {came} of {len(paths)} files came")
    print(f"{what}: {came} of {len(paths)} files", flush=True)
    return paths


def _stamp(column) -> np.ndarray:
    """ISO stamps without a zone ("2024-05-01T09:00:00.000") -> seconds since 1970 on that clock."""
    import pandas as pd
    return pd.to_datetime(column, format="ISO8601").astype("datetime64[s]").astype("int64").to_numpy()


def _number(column) -> np.ndarray:
    import pandas as pd
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64)


def grid_items(ids, slots, columns: dict, specs, step: int, origin: int = 0, zero=(), covered=None):
    """Long rows, one per (id, slot), -> items on the grid of `step` seconds counted from
    `origin`: an item runs from its first to its last row. `specs` are (name, unit, role) in
    channel order, `columns` their values. A slot without a row is a hole, except for the
    channels named in `zero` (counts of events), which are 0 there when `covered(slots)` says
    the slot lies in a file that came (always, when `covered` is None)."""
    import pandas as pd
    codes, names = pd.factorize(np.asarray(ids), sort=True)
    slots = np.asarray(slots, dtype=np.int64)
    order = np.lexsort((slots, codes))
    codes, slots = codes[order], slots[order]
    columns = {name: np.asarray(columns[name], dtype=np.float32)[order] for name, _, _ in specs}
    bounds = np.flatnonzero(np.diff(codes)) + 1
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(codes)]])):
        if hi == lo:
            continue
        at = slots[lo:hi] - slots[lo]
        n = int(at[-1]) + 1
        inside = None
        channels = []
        for name, unit, role in specs:
            grid = np.full(n, np.nan, dtype=np.float32)
            if name in zero:
                if inside is None:
                    inside = np.ones(n, bool) if covered is None else np.asarray(covered(slots[lo] + np.arange(n)))
                grid[inside] = 0.0
            grid[at] = columns[name][lo:hi]
            channels.append((name, grid, unit, role))
        yield {"id": str(names[codes[lo]]), "start": int(origin + int(slots[lo]) * step), "channels": channels}


def dense_items(ids, dense: np.ndarray, specs, step: int, origin: int):
    """dense [item, slot, channel] -> items, each cut to the slots between its first and last
    positive value of channel 0 (the count that says the item exists)."""
    for i, name in enumerate(ids):
        active = np.flatnonzero(dense[i, :, 0] > 0)
        if not len(active):
            continue
        lo, hi = int(active[0]), int(active[-1]) + 1
        yield {"id": str(name), "start": int(origin + lo * step),
               "channels": [(spec[0], dense[i, lo:hi, j], spec[1], spec[2]) for j, spec in enumerate(specs)]}


# ---------------------------------------------------------------- flights against their schedule
BTS = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{}_{}.zip"
BTS_FIRST, BTS_LAST = (1987, 10), (2026, 9)
BTS_CAUSES = (("CarrierDelay", "delay_carrier"), ("WeatherDelay", "delay_weather"), ("NASDelay", "delay_airspace"),
              ("SecurityDelay", "delay_security"), ("LateAircraftDelay", "delay_late_aircraft"))
BTS_COLUMNS = ["FlightDate", "Origin", "Dest", "CRSDepTime", "DepDelay", "Cancelled", "Diverted"] + [c for c, _ in BTS_CAUSES]
FLIGHT_SPECS = (("scheduled", "flights", "known"), ("completed", "flights", "target"), ("cancelled", "flights", "target"),
                ("departure_delay", "min", "target")) + tuple((name, "min", "past") for _, name in BTS_CAUSES)
PAIR_MIN_FLIGHTS = 50_000        # an origin-destination pair is large from this many scheduled flights, all years
HOURLY_MIN_FLIGHTS = 1_000_000   # an airport gets an hourly series from this many scheduled departures


def flight_counts(frame, by, hourly: bool = False):
    """Flights (rows of the on-time table) -> one row per (`by` columns, slot): scheduled
    departures, flights completed (neither cancelled nor diverted), cancellations, the mean
    departure delay of the flights that left (minutes, negative when early) and the delay
    minutes charged to each cause. The slot is the day of the flight (days since 1970) or,
    hourly, the hour of its scheduled departure on the airport's clock (hours since 1970)."""
    import pandas as pd
    day = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d").to_numpy().astype("datetime64[D]").astype(np.int64)
    hhmm = np.nan_to_num(_number(frame["CRSDepTime"])).astype(np.int64)
    cancelled, diverted = _number(frame["Cancelled"]) > 0, _number(frame["Diverted"]) > 0
    delay = _number(frame["DepDelay"])
    table = pd.DataFrame({**{c: frame[c].to_numpy() for c in by},
                          "slot": day * 24 + (hhmm // 100) % 24 if hourly else day,
                          "scheduled": 1.0, "completed": (~cancelled & ~diverted).astype(np.float64),
                          "cancelled": cancelled.astype(np.float64),
                          "delay_sum": np.nan_to_num(delay), "delay_n": np.isfinite(delay).astype(np.float64),
                          **{name: np.nan_to_num(_number(frame[col])) for col, name in BTS_CAUSES}})
    table = table.groupby(list(by) + ["slot"], sort=True).sum().reset_index()
    left = table.pop("delay_n")
    table["departure_delay"] = table.pop("delay_sum") / left.where(left > 0)
    return table


def _flights(path: Path):
    import zipfile
    import pandas as pd
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as f:
            return pd.read_csv(f, usecols=BTS_COLUMNS, encoding="latin-1", low_memory=False)


def bts_ontime(raw: Path, out: Path) -> None:
    """US domestic flights since 1987 against their schedule: per origin airport and per large route by day, per large airport by hour (scheduled departures, completed, cancelled, departure delay, delay minutes by cause)."""
    subsets = ("bts_ontime_airport_D", "bts_ontime_pair_D", "bts_ontime_airport_H")
    if all(done(out, s) for s in subsets):
        return
    months = _months(BTS_FIRST, BTS_LAST)
    paths = _fetch_all([(BTS.format(y, m), raw / "bts_ontime" / f"{y}_{m}.zip") for y, m in months],
                       "bts_ontime", timeout=1800)
    # First reading: how many flights each airport and each pair has over all the files.
    import pandas as pd
    airports, pairs = pd.Series(dtype=np.float64), pd.Series(dtype=np.float64)
    for path in paths:
        if path is not None:
            f = _flights(path)
            airports = airports.add(f["Origin"].value_counts(), fill_value=0)
            pairs = pairs.add((f["Origin"] + "-" + f["Dest"]).value_counts(), fill_value=0)
    airport_ids = sorted(airports.index)
    pair_ids = sorted(pairs.index[pairs >= PAIR_MIN_FLIGHTS])
    hub_ids = sorted(airports.index[airports >= HOURLY_MIN_FLIGHTS])
    day0 = _month_days(*months[0])[0]
    n_days = _month_days(*months[-1])[1] - day0
    C = len(FLIGHT_SPECS)
    by_day = np.full((len(airport_ids), n_days, C), np.nan, dtype=np.float32)
    by_pair = np.full((len(pair_ids), n_days, C), np.nan, dtype=np.float32)
    by_hour = np.full((len(hub_ids), n_days * 24, 4), np.nan, dtype=np.float32)
    names = [s[0] for s in FLIGHT_SPECS]

    def put(dense, index, keys, table, slot0, width):
        rows = keys.map(index)
        keep = rows.notna().to_numpy()
        at = (rows.to_numpy()[keep].astype(np.int64), table["slot"].to_numpy()[keep] - slot0)
        for j in range(width):
            dense[at[0], at[1], j] = table[names[j]].to_numpy()[keep]

    index = [{k: i for i, k in enumerate(ids)} for ids in (airport_ids, pair_ids, hub_ids)]
    for (y, m), path in zip(months, paths):
        if path is None:
            continue                                   # a month that did not come stays a hole
        f = _flights(path)
        lo, hi = (d - day0 for d in _month_days(y, m))
        # No flight on a day is a count of 0; the causes of delay are reported from mid-2003
        # only, and are holes, not zeros, in the files that have none.
        last = C if f[[c for c, _ in BTS_CAUSES]].notna().any().any() else 4
        for dense in (by_day, by_pair):
            dense[:, lo:hi, :3] = 0.0
            dense[:, lo:hi, 4:last] = 0.0
        by_hour[:, lo * 24:hi * 24, :3] = 0.0
        t = flight_counts(f, ["Origin"])
        put(by_day, index[0], t["Origin"], t, day0, last)
        f = f.assign(pair=f["Origin"] + "-" + f["Dest"])
        t = flight_counts(f[f["pair"].isin(index[1])], ["pair"])
        put(by_pair, index[1], t["pair"], t, day0, last)
        t = flight_counts(f[f["Origin"].isin(index[2])], ["Origin"], hourly=True)
        put(by_hour, index[2], t["Origin"], t, day0 * 24, 4)
    origin = "https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD"
    licence = "Public Domain (U.S. Government work)"
    if not done(out, subsets[0]):
        emit_items(out, subsets[0], dense_items(airport_ids, by_day, FLIGHT_SPECS, DAY, day0 * DAY), "D", "transport", licence, origin)
    if not done(out, subsets[1]):
        emit_items(out, subsets[1], dense_items(pair_ids, by_pair, FLIGHT_SPECS, DAY, day0 * DAY), "D", "transport", licence, origin)
    if not done(out, subsets[2]):
        emit_items(out, subsets[2], dense_items(hub_ids, by_hour, FLIGHT_SPECS[:4], 3600, day0 * DAY), "H", "transport", licence, origin)


# ---------------------------------------------------------------- the metered buildings of Helsinki
NUUKA = "https://helsinki-openapi.nuuka.cloud/api/v1.0/"
NUUKA_GROUPS = (("Electricity", "electricity", "kWh"), ("Heat", "district_heat", "kWh"), ("Water", "water", "m3"))
NUUKA_WINDOWS = (("2015-01-01", "2019-01-01"), ("2019-01-01", "2023-01-01"), ("2023-01-01", "2026-11-01"))
NUUKA_MIN_SHARE = 0.4            # of the listed properties, those expected to answer with hourly data (two in three do)


def meter_hours(when: np.ndarray, values: np.ndarray):
    """Readings of one meter (seconds, value), in any order -> (first hour in hours since
    1970, hourly sums). A reading stands for the time since the reading before it: it counts
    when that is an hour at most, and an hour is filled when its readings account for 3600 s
    exactly (one hourly value, four quarter-hours). A daily or monthly reading, the first
    reading after a gap and an hour read in part leave a hole."""
    order = np.argsort(when, kind="stable")
    t, v = np.asarray(when, dtype=np.int64)[order], np.asarray(values, dtype=np.float64)[order]
    first = np.concatenate([[True], np.diff(t) > 0])            # a stamp given twice counts once
    t, v = t[first], v[first]
    if not len(t):
        return 0, np.zeros(0, dtype=np.float32)
    span = np.diff(t, prepend=t[0] - 2 * 3600)
    good = (span <= 3600) & np.isfinite(v)
    at = t // 3600 - t[0] // 3600
    n = int(at[-1]) + 1
    total = np.bincount(at, weights=np.where(good, v, 0.0), minlength=n)
    seen = np.bincount(at, weights=np.where(good, span, 0), minlength=n)
    bad = np.bincount(at, weights=~good, minlength=n)
    return int(t[0] // 3600), np.where((seen == 3600) & (bad == 0), total, np.nan).astype(np.float32)


def building_item(name: str, meters: dict):
    """{group: (seconds, values)} of one building -> its item on one hourly axis: electricity,
    district heat and water, each from its own meter."""
    series = {g: meter_hours(*meters[g]) for g in meters}
    series = {g: s for g, s in series.items() if len(s[1])}
    if not series:
        return None
    lo = min(s[0] for s in series.values())
    hi = max(s[0] + len(s[1]) for s in series.values())
    channels = []
    for group, channel, unit in NUUKA_GROUPS:
        grid = np.full(hi - lo, np.nan, dtype=np.float32)
        if group in series:
            start, x = series[group]
            grid[start - lo:start - lo + len(x)] = x
        channels.append((channel, grid, unit, "target"))
    return {"id": name, "start": lo * 3600, "channels": channels}


def nuuka_readings(payload: bytes):
    """One answer of the API (JSON, gzipped or not) -> (seconds, values)."""
    import gzip
    import pandas as pd
    rows = json.loads(gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload)
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0)
    return _stamp(pd.Series([r["timestamp"] for r in rows])), np.array([r["value"] for r in rows], dtype=np.float64)


def _nuuka_window(raw: Path, name: str, group: str, a: str, b: str):
    """The hourly readings of one building and group between two dates, cached; the API
    refuses more than 100,000 readings (HTTP 400): the window is then asked in two halves.
    A building without that meter answers 404."""
    import pandas as pd
    folder = raw / "nuuka" / f"{re.sub(r'[^A-Za-z0-9]+', '_', name)[:60]}_{zlib.crc32(name.encode()):08x}"
    url = NUUKA + "EnergyData/Hourly/ListByProperty?" + urllib.parse.urlencode(
        {"Record": "LocationName", "SearchString": name, "ReportingGroup": group, "StartTime": a, "EndTime": b},
        quote_via=urllib.parse.quote)
    try:
        path = fetch(url, folder / f"{group}_{a}_{b}.json.gz", headers={**UA, "Accept-Encoding": "gzip"}, timeout=900)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        if e.code != 400 or (pd.Timestamp(b) - pd.Timestamp(a)).days < 60:
            raise
        mid = (pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2).strftime("%Y-%m-%d")
        return _nuuka_window(raw, name, group, a, mid) + _nuuka_window(raw, name, group, mid, b)
    return [nuuka_readings(path.read_bytes())]


def nuuka_helsinki(raw: Path, out: Path) -> None:
    """Hourly electricity, district heat and water of the municipal buildings of Helsinki (schools, daycares, offices), one item per building, 2015 to 2026."""
    if done(out, "nuuka_helsinki_H"):
        return
    import concurrent.futures as cf
    names = sorted({p["locationName"] for p in json.loads(get(NUUKA + "Property/List")) if p.get("locationName")})

    def building(name):
        meters = {}
        for group, _, _ in NUUKA_GROUPS:
            parts = [p for a, b in NUUKA_WINDOWS for p in _nuuka_window(raw, name, group, a, b)]
            if parts:
                meters[group] = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
        return building_item(name, meters)

    def items():
        answered = 0
        with cf.ThreadPoolExecutor(4) as pool:
            for item in pool.map(building, names):
                if item is not None:
                    answered += 1
                    yield item
        print(f"nuuka_helsinki: {answered} of {len(names)} properties have hourly readings", flush=True)
        if answered < NUUKA_MIN_SHARE * len(names):
            raise RuntimeError(f"nuuka_helsinki: {answered} of {len(names)} properties answered")

    emit_items(out, "nuuka_helsinki_H", items(), "H", "buildings", "CC-BY-4.0",
               "https://hri.fi/data/en_GB/dataset/helsingin-kaupungin-palvelukiinteistojen-energiankulutustietoja")


# ---------------------------------------------------------------- paid parking, Seattle
SEATTLE = "https://data.seattle.gov"
PARKING_YEARS = {2022: "bwk6-iycu", 2023: "3uar-q5py", 2024: "snbb-v8b9", 2025: "7c2e-uany"}
PARKING_MONTHS = tuple(range(1, 13))
PARKING_FACES = 200              # block faces drawn among those listed at noon of seven days of May, each year
PARKING_BATCH = 10               # block faces asked in one request (one month of their minutes)
PARKING_SPECS = (("occupied", "spaces", "target"), ("rate", "USD/h", "known"), ("spaces", "spaces", "known"),
                 ("time_limit", "min", "known"))
PARKING_COLUMNS = ("paidoccupancy", "paidparkingrate", "parkingspacecount", "parkingtimelimitcategory")


def parking_items(frame):
    """Minute rows of block faces (sourceelementkey, occupancydatetime, paid occupancy, rate,
    space count, time limit) -> one item per block face on a grid of 15 minutes: the mean of
    each column over the minutes of the quarter-hour. The source has rows in paid hours only:
    nights and Sundays are holes in every channel."""
    slot = _stamp(frame["occupancydatetime"]) // 900
    table = frame.assign(slot=slot, **{c: _number(frame[c]) for c in PARKING_COLUMNS})
    table = table.groupby(["sourceelementkey", "slot"], sort=True)[list(PARKING_COLUMNS)].mean().reset_index()
    columns = {spec[0]: table[c].to_numpy() for spec, c in zip(PARKING_SPECS, PARKING_COLUMNS)}
    yield from grid_items(table["sourceelementkey"].astype(str).to_numpy(), table["slot"].to_numpy(), columns,
                          PARKING_SPECS, 900)


def seattle_parking(raw: Path, out: Path) -> None:
    """Occupied paid parking spaces of 200 Seattle block faces every 15 minutes, 2022 to 2025, with the space count, the time limit and the rate of the block."""
    if done(out, "seattle_parking_15T"):
        return
    import io
    import pandas as pd
    faces = set()
    for year, dataset in sorted(PARKING_YEARS.items()):
        for day in range(10, 17):                      # seven days in a row: five of them are paid days
            page = get(_soql(SEATTLE, dataset, select="sourceelementkey",
                             where=f"occupancydatetime='{year}-05-{day}T12:00:00'", limit=50000))
            faces |= set(pd.read_csv(io.BytesIO(page), dtype=str)["sourceelementkey"].dropna())
    faces = sorted(faces, key=int)
    if len(faces) < PARKING_FACES:
        raise RuntimeError(f"seattle_parking: {len(faces)} block faces listed")
    rng = np.random.default_rng(20261129)
    chosen = [faces[i] for i in sorted(rng.choice(len(faces), PARKING_FACES, replace=False))]
    jobs = []
    for year, dataset in sorted(PARKING_YEARS.items()):
        for month in PARKING_MONTHS:
            last = calendar.monthrange(year, month)[1]
            for k in range(0, len(chosen), PARKING_BATCH):
                batch = chosen[k:k + PARKING_BATCH]
                where = (f"sourceelementkey in ({','.join(batch)}) and occupancydatetime between "
                         f"'{year}-{month:02d}-01T00:00:00' and '{year}-{month:02d}-{last}T23:59:59'")
                jobs.append((_soql(SEATTLE, dataset, select="sourceelementkey,occupancydatetime," + ",".join(PARKING_COLUMNS),
                                   where=where, order="sourceelementkey,occupancydatetime", limit=5000000),
                             raw / "seattle_parking" / f"{year}-{month:02d}_{k // PARKING_BATCH:03d}.csv"))
    paths = _fetch_all(jobs, "seattle_parking", timeout=900)
    parts = [pd.read_csv(p, dtype=str) for p in paths if p is not None]
    frame = pd.concat([p for p in parts if len(p)], ignore_index=True)
    emit_items(out, "seattle_parking_15T", parking_items(frame), "15T", "transport", "Public Domain",
               "https://data.seattle.gov/d/snbb-v8b9")


# ---------------------------------------------------------------- trains against their timetable
RAIL_SPECS = (("planned", "stops", "known"), ("trains", "stops", "target"), ("cancelled", "stops", "target"))
INFRABEL = "https://fr.ftp.opendatasoft.com/infrabel/PunctualityHistory/Data_raw_punctuality_{}{:02d}.csv"
INFRABEL_FIRST, INFRABEL_LAST = (2017, 1), (2026, 10)      # 118 files of 0.3 GB; the files of 2014 to 2016 would pass 40 GB
INFRABEL_COLUMNS = ["DATDEP", "PTCAR_NO", "PTCAR_LG_NM_NL", "REAL_TIME_ARR", "REAL_TIME_DEP", "PLANNED_TIME_ARR",
                    "PLANNED_TIME_DEP", "DELAY_ARR"]
RDT = "https://opendata.rijdendetreinen.nl/public/services/services-{}.csv.gz"
RDT_FILES = [str(y) for y in range(2019, 2026)] + [f"2026-{m:02d}" for m in range(1, 11)]
RDT_DAYS = (seconds("2019-01-01") // DAY, _month_days(2026, 10)[1])       # those of the files, and the night after the last
RDT_COLUMNS = ["Stop:Station code", "Stop:Arrival time", "Stop:Arrival delay", "Stop:Arrival cancelled",
               "Stop:Departure time", "Stop:Departure cancelled"]
DIGITRAFFIC = "https://rata.digitraffic.fi/api/v1/trains/{}"
DIGITRAFFIC_FIRST, DIGITRAFFIC_LAST = "2016-01-01", "2026-10-31"
PASSENGER = ("Commuter", "Long-distance")


def station_days(table, delay_unit: str, cancelled: bool = True):
    """Sums per (station, day): planned stops, stops made, stops cancelled, sum and count of
    the arrival delays -> one item per station on a daily grid: planned stops (the timetable,
    known in advance), trains that stopped, cancellations and the mean arrival delay. Rows of
    one station and day met in two files are added. A day without a row at a station is a
    day without a train there (0), unless no station at all has a row that day: the day is
    then missing from the files, and a hole."""
    table = table.groupby(["station", "day"], sort=True)[["planned", "trains", "cancelled", "delay_sum", "delay_n"]].sum().reset_index()
    n = table["delay_n"].to_numpy(dtype=np.float64)
    columns = {"planned": table["planned"], "trains": table["trains"], "cancelled": table["cancelled"],
               "arrival_delay": table["delay_sum"].to_numpy(dtype=np.float64) / np.where(n > 0, n, np.nan)}
    specs = (RAIL_SPECS if cancelled else RAIL_SPECS[:2]) + (("arrival_delay", delay_unit, "target"),)
    present = np.unique(table["day"].to_numpy())
    yield from grid_items(table["station"].to_numpy(), table["day"].to_numpy(), columns, specs, DAY,
                          zero=("planned", "trains", "cancelled"), covered=lambda slots: np.isin(slots, present))


def infrabel_days(frame):
    """Rows of the Infrabel punctuality files (a train at a measuring point, planned and real
    times, delays in seconds) -> sums per (measuring point, day of departure of the train). A
    cancelled train has no row in these files."""
    import pandas as pd
    codes, dates = pd.factorize(frame["DATDEP"])
    day = pd.to_datetime(pd.Series(dates).str.title(), format="%d%b%Y").to_numpy().astype("datetime64[D]").astype(np.int64)
    delay = _number(frame["DELAY_ARR"])
    name = frame["PTCAR_LG_NM_NL"].fillna("").astype(str).str.strip()
    table = pd.DataFrame({
        "station": name.where(name.ne(""), "PTCAR " + frame["PTCAR_NO"].fillna("").astype(str)).to_numpy(),
        "day": day[codes],
        "planned": (frame["PLANNED_TIME_ARR"].notna() | frame["PLANNED_TIME_DEP"].notna()).to_numpy(dtype=np.float64),
        "trains": (frame["REAL_TIME_ARR"].notna() | frame["REAL_TIME_DEP"].notna()).to_numpy(dtype=np.float64),
        "cancelled": 0.0, "delay_sum": np.nan_to_num(delay), "delay_n": np.isfinite(delay).astype(np.float64)})
    return table.groupby(["station", "day"], sort=True).sum().reset_index()


def rdt_days(frame):
    """Rows of the Rijden de Treinen archive (a service at a stop; times are those of the
    timetable, delays in minutes) -> sums per (station code, day of the planned time at the
    stop, on the Dutch clock). A stop dated outside the days of the files is a wrong date: one
    of Rotterdam, in the year 4202, ran the grid of its station to it (pandas 2 refuses the
    date, pandas 3 reads it)."""
    import pandas as pd
    when = frame["Stop:Arrival time"].fillna(frame["Stop:Departure time"])
    keep = when.notna().to_numpy()
    flag = lambda c: (frame[c].fillna("").astype(str).str.lower() == "true").to_numpy()
    off = flag("Stop:Arrival cancelled") | (frame["Stop:Arrival time"].isna().to_numpy() & flag("Stop:Departure cancelled"))
    delay = np.where(off, np.nan, _number(frame["Stop:Arrival delay"]))
    day = when[keep].str.slice(0, 10).to_numpy(dtype=str).astype("datetime64[D]").astype(np.int64)
    table = pd.DataFrame({"station": frame["Stop:Station code"].fillna("").astype(str).to_numpy()[keep], "day": day, "planned": 1.0,
                          "trains": (~off[keep]).astype(np.float64), "cancelled": off[keep].astype(np.float64),
                          "delay_sum": np.nan_to_num(delay[keep]), "delay_n": np.isfinite(delay[keep]).astype(np.float64)})
    return table[table["day"].between(*RDT_DAYS)].groupby(["station", "day"], sort=True).sum().reset_index()


def digitraffic_days(trains, day: int):
    """The trains of one departure date (Digitraffic JSON) -> sums per station of the
    commercial stops of passenger trains: arrivals planned, made, cancelled, delay minutes."""
    import pandas as pd
    sums = {}
    for train in trains:
        if train.get("trainCategory") not in PASSENGER:
            continue
        for row in train.get("timeTableRows", ()):
            if row.get("type") != "ARRIVAL" or not row.get("trainStopping") or not row.get("commercialStop"):
                continue
            s = sums.setdefault(row["stationShortCode"], [0.0, 0.0, 0.0, 0.0, 0.0])
            s[0] += 1
            if row.get("cancelled") or train.get("cancelled"):
                s[2] += 1
            elif row.get("actualTime"):
                s[1] += 1
                if row.get("differenceInMinutes") is not None:
                    s[3] += row["differenceInMinutes"]
                    s[4] += 1
    table = pd.DataFrame.from_dict(sums, orient="index", columns=["planned", "trains", "cancelled", "delay_sum", "delay_n"])
    return table.rename_axis("station").reset_index().assign(day=day)


def rail_punctuality(raw: Path, out: Path) -> None:
    """Daily planned stops, trains, cancellations and mean arrival delay per station: Belgium (Infrabel, 2017-2026), the Netherlands (Rijden de Treinen, 2019-2026), Finland (Digitraffic, 2016-2026)."""
    import gzip
    import pandas as pd
    if not done(out, "rail_be_infrabel_D"):
        months = _months(INFRABEL_FIRST, INFRABEL_LAST)
        paths = _fetch_all([(INFRABEL.format(y, m), raw / "infrabel" / f"{y}{m:02d}.csv") for y, m in months],
                           "rail_be_infrabel_D", timeout=3600)
        parts = [infrabel_days(chunk) for p in paths if p is not None
                 for chunk in pd.read_csv(p, usecols=INFRABEL_COLUMNS, dtype=str, chunksize=1_000_000)]
        emit_items(out, "rail_be_infrabel_D", station_days(pd.concat(parts, ignore_index=True), "s", cancelled=False),
                   "D", "transport", "CC0-1.0",
                   "https://opendata.infrabel.be/explore/dataset/stiptheid-gegevens-maandelijksebestanden/")
    if not done(out, "rail_nl_rdt_D"):
        paths = _fetch_all([(RDT.format(f), raw / "rijdendetreinen" / f"services-{f}.csv.gz") for f in RDT_FILES],
                           "rail_nl_rdt_D", timeout=3600)
        parts = []
        for p in paths:
            if p is not None:
                for chunk in pd.read_csv(p, usecols=RDT_COLUMNS, dtype=str, chunksize=2_000_000):
                    parts.append(rdt_days(chunk))
        emit_items(out, "rail_nl_rdt_D", station_days(pd.concat(parts, ignore_index=True), "min"), "D", "transport",
                   "CC-BY-4.0", "https://www.rijdendetreinen.nl/en/open-data/train-archive")
    if not done(out, "rail_fi_digitraffic_D"):
        days = pd.date_range(DIGITRAFFIC_FIRST, DIGITRAFFIC_LAST, freq="D")
        headers = {**UA, "Digitraffic-User": UA["User-Agent"], "Accept-Encoding": "gzip"}
        paths = _fetch_all([(DIGITRAFFIC.format(f"{d:%Y-%m-%d}"), raw / "digitraffic_rail" / f"{d:%Y}" / f"{d:%Y-%m-%d}.json.gz")
                            for d in days], "rail_fi_digitraffic_D", headers=headers)
        parts = []
        for d, p in zip(days, paths):
            if p is not None:
                body = p.read_bytes()
                parts.append(digitraffic_days(json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body),
                                              seconds(d) // DAY))
        emit_items(out, "rail_fi_digitraffic_D", station_days(pd.concat(parts, ignore_index=True), "min"), "D",
                   "transport", "CC-BY-4.0", "https://www.digitraffic.fi/en/railway-traffic/")


# ---------------------------------------------------------------- hourly road counts, United States
DOT = "https://datahub.transportation.gov"
TMAS_YEARS = {2015: "gjfe-peac", 2016: "qjsn-7dw8", 2017: "354n-8ysa", 2018: "4z2n-nkpd", 2019: "2hya-qc6x",
              2020: "ymmm-mwzp", 2021: "9fns-puia", 2022: "ytjj-yht4", 2023: "kv7k-jsg5"}
WASHINGTON = 53                  # state code; its freeway counts of 2015 are the LOOP_SEATTLE benchmark


def tmas_excluded(state: int, year: int) -> bool:
    """Washington State in 2015: the same traffic as the test benchmark LOOP_SEATTLE."""
    return int(state) == WASHINGTON and int(year) == 2015


def tmas_hours(frame, state: int, year: int, month: int):
    """One state and month of TMAS, summed over lanes on the server (station_id, direction,
    day, hours "HH:00", v = vehicles, lanes = lanes reporting) -> (ids, hour slots, vehicles).
    An hour where a station and direction reports fewer or more lanes than it usually does in
    the month is left out (a lane is missing: the sum is not the traffic)."""
    import pandas as pd
    if tmas_excluded(state, year):
        return np.zeros(0, dtype=object), np.zeros(0, np.int64), np.zeros(0)
    ids = (f"{int(state):02d}_" + frame["station_id"].fillna("").astype(str).str.strip() + "_"
           + frame["direction"].fillna("").astype(str).str.strip())
    lanes = pd.Series(_number(frame["lanes"]), index=ids.to_numpy())
    usual = lanes.groupby(level=0).agg(lambda x: x.mode().iloc[0])
    hour = _number(frame["hours"].fillna("").astype(str).str.slice(0, 2))
    day = _number(frame["day"])
    keep = (lanes.to_numpy() == usual.reindex(ids.to_numpy()).to_numpy()) & np.isfinite(hour) & np.isfinite(day)
    keep &= (day >= 1) & (day <= calendar.monthrange(year, month)[1]) & (hour >= 0) & (hour <= 23)
    slot = (_month_days(year, month)[0] + day[keep].astype(np.int64) - 1) * 24 + hour[keep].astype(np.int64)
    return ids.to_numpy()[keep], slot, _number(frame["v"])[keep]


def tmas(raw: Path, out: Path) -> None:
    """Hourly vehicle counts of the continuous counting stations of the US states (FHWA TMAS), 2015 to 2023, one item per station and direction; without Washington State in 2015."""
    if done(out, "tmas_H"):
        return
    import io
    import pandas as pd
    jobs, meta = [], []
    for year, dataset in sorted(TMAS_YEARS.items()):
        types = {c["fieldName"]: c["dataTypeName"] for c in json.loads(get(f"{DOT}/api/views/{dataset}.json"))["columns"]}
        quote = lambda col, v: f"'{v}'" if types[col] == "text" else str(v)
        listed = pd.read_csv(io.BytesIO(get(_soql(DOT, dataset, select="state_cd,month,count(*) as n",
                                                  group="state_cd,month", limit=5000))), dtype=str)
        for state_cd, month_cd in sorted(zip(listed["state_cd"], listed["month"]), key=lambda p: (float(p[0]), float(p[1]))):
            state, month = int(float(state_cd)), int(float(month_cd))
            if tmas_excluded(state, year) or not 1 <= month <= 12:
                continue
            # the table of 2015 stores every column as text: the count is cast, which costs nothing elsewhere
            url = _soql(DOT, dataset, select="station_id,direction,day,hours,sum(veh_count::number) as v,count(*) as lanes",
                        where=f"state_cd={quote('state_cd', state_cd)} and month={quote('month', month_cd)}",
                        group="station_id,direction,day,hours", order="station_id,direction,day,hours", limit=20000000)
            jobs.append((url, raw / "tmas" / str(year) / f"{state:02d}_{month:02d}.csv"))
            meta.append((state, year, month))
    paths = _fetch_all(jobs, "tmas_H", workers=4, timeout=1800)     # 5,400 answers of a quarter of a minute each

    def items():
        for state in sorted({m[0] for m in meta}):                 # one state at a time, all its years
            ids, slots, values = [], [], []
            for (s, year, month), path in zip(meta, paths):
                if s == state and path is not None:
                    a, b, c = tmas_hours(pd.read_csv(path, dtype=str), state, year, month)
                    ids.append(a), slots.append(b), values.append(c)
            if ids and sum(map(len, ids)):
                yield from grid_items(np.concatenate(ids), np.concatenate(slots), {"vehicles": np.concatenate(values)},
                                      (("vehicles", "veh/h", "target"),), 3600)

    emit_items(out, "tmas_H", items(), "H", "transport", "Public Domain (U.S. Government work)",
               "https://datahub.transportation.gov/d/kv7k-jsg5")


# ---------------------------------------------------------------- New York transit and crossings
NYS = "https://data.ny.gov"
MTA_RIDERSHIP = {
    "mta_subway_H": ("station_complex_id", (("t69i-h2me", (2017, 1), (2019, 12)), ("wujg-7c2s", (2020, 1), (2024, 12)),
                                            ("5wq4-mkjj", (2025, 1), (2026, 10)))),
    "mta_bus_H": ("bus_route", (("kv7t-n8in", (2020, 1), (2024, 12)), ("gxb3-akrn", (2025, 1), (2026, 10)))),
}
MTA_ORIGIN = {"mta_subway_H": "https://data.ny.gov/d/wujg-7c2s", "mta_bus_H": "https://data.ny.gov/d/kv7t-n8in"}
OPEN_NY = "OPEN-NY Terms of Use"


def ridership_items(frame, key: str, covered=None):
    """Hourly sums per station complex or bus route (transit_timestamp, key, ridership,
    transfers) -> one item per key on the hourly grid of the New York clock. An hour without a
    row has no rider: 0, inside the months that came."""
    yield from grid_items(frame[key].astype(str).to_numpy(), _stamp(frame["transit_timestamp"]) // 3600,
                          {"ridership": _number(frame["ridership"]), "transfers": _number(frame["transfers"])},
                          (("ridership", "riders", "target"), ("transfers", "riders", "past")), 3600,
                          zero=("ridership", "transfers"), covered=covered)


def crossing_items(hourly, holidays: dict):
    """Hourly rows of the bridges and tunnels (plaza_id, date, hour, direction I or O, E-ZPass
    and toll-by-mail vehicles) -> one item per plaza: vehicles in each direction, and the
    holiday flag of the day ({day: 0 or 1}, from the daily table), a hole on days it lacks."""
    import pandas as pd
    slot = _stamp(hourly["date"]) // 3600 + _number(hourly["hour"]).astype(np.int64)
    total = _number(hourly["vehicles_e_zpass"]) + _number(hourly["vehicles_vtoll"])
    table = pd.DataFrame({"plaza": hourly["plaza_id"].astype(str).to_numpy(), "slot": slot,
                          "direction": hourly["direction"].astype(str).str.strip().to_numpy(), "v": total})
    table = table.pivot_table(index=["plaza", "slot"], columns="direction", values="v", aggfunc="sum").reset_index()
    flag = (table["slot"] // 24).map(holidays).to_numpy(dtype=np.float64)
    columns = {"vehicles_in": table["I"] if "I" in table else np.nan * flag,
               "vehicles_out": table["O"] if "O" in table else np.nan * flag, "holiday": flag}
    yield from grid_items(table["plaza"].to_numpy(), table["slot"].to_numpy(), columns,
                          (("vehicles_in", "veh/h", "target"), ("vehicles_out", "veh/h", "target"), ("holiday", "", "known")), 3600)


def crossing_days(daily):
    """Daily rows per plaza (collection_date, holiday, total) -> one item per plaza: vehicles
    of the day and the holiday flag."""
    yield from grid_items(daily["plaza"].astype(str).to_numpy(), _stamp(daily["collection_date"]) // DAY,
                          {"vehicles": _number(daily["total"]), "holiday": _number(daily["holiday"])},
                          (("vehicles", "veh/d", "target"), ("holiday", "", "known")), DAY)


def _covered_months(months, came, step: int):
    """slots -> whether each lies in a month whose file came (slots of `step` seconds)."""
    spans = np.array([_month_days(y, m) for (y, m), ok in zip(months, came) if ok], dtype=np.int64).reshape(-1, 2) * (DAY // step)
    order = np.argsort(spans[:, 0])
    lo, hi = spans[order, 0], spans[order, 1]

    def covered(slots):
        k = np.searchsorted(lo, slots, side="right") - 1
        return (k >= 0) & (slots < hi[np.clip(k, 0, max(len(hi) - 1, 0))]) if len(lo) else np.zeros(len(slots), bool)
    return covered


def mta(raw: Path, out: Path) -> None:
    """New York MTA: hourly ridership per subway station complex (2017-2026) and per bus route (2020-2026), hourly and daily vehicles per bridge and tunnel with the holiday flag."""
    import pandas as pd
    for subset, (key, parts) in MTA_RIDERSHIP.items():
        if done(out, subset):
            continue
        jobs, months = [], []
        for dataset, first, last in parts:
            for y, m in _months(first, last):
                where = (f"transit_timestamp between '{y}-{m:02d}-01T00:00:00' and "
                         f"'{y}-{m:02d}-{calendar.monthrange(y, m)[1]}T23:59:59'")
                jobs.append((_soql(NYS, dataset, select=f"transit_timestamp,{key},sum(ridership) as ridership,sum(transfers) as transfers",
                                   where=where, group=f"transit_timestamp,{key}", order=f"transit_timestamp,{key}", limit=5000000),
                             raw / "mta" / subset / f"{y}-{m:02d}.csv"))
                months.append((y, m))
        paths = _fetch_all(jobs, subset, timeout=1800)
        frames = [pd.read_csv(p, dtype=str) for p in paths if p is not None]
        frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
        covered = _covered_months(months, [p is not None for p in paths], 3600)
        emit_items(out, subset, ridership_items(frame, key, covered), "H", "transport", OPEN_NY, MTA_ORIGIN[subset])
    if done(out, "mta_bridges_tunnels_H") and done(out, "mta_bridges_tunnels_D"):
        return
    daily = pd.read_csv(fetch(_soql(NYS, "dtj7-qync", select="plaza,collection_date,holiday,total",
                                    order="collection_date,plaza", limit=1000000),
                              raw / "mta" / "bridges_tunnels_daily.csv"), dtype=str)
    if not done(out, "mta_bridges_tunnels_D"):
        emit_items(out, "mta_bridges_tunnels_D", crossing_days(daily), "D", "transport", OPEN_NY, "https://data.ny.gov/d/dtj7-qync")
    if not done(out, "mta_bridges_tunnels_H"):
        hourly = pd.read_csv(fetch(_soql(NYS, "qzve-kjga", select="plaza_id,date,hour,direction,vehicles_e_zpass,vehicles_vtoll",
                                         order="date,plaza_id,hour,direction", limit=10000000),
                                   raw / "mta" / "bridges_tunnels_hourly.csv", timeout=1800), dtype=str)
        flags = pd.Series(_number(daily["holiday"]), index=_stamp(daily["collection_date"]) // DAY).groupby(level=0).max()
        emit_items(out, "mta_bridges_tunnels_H", crossing_items(hourly, flags.to_dict()), "H", "transport", OPEN_NY,
                   "https://data.ny.gov/d/qzve-kjga")


# ---------------------------------------------------------------- New York taxis and for-hire vehicles
TLC = "https://d37ci6vzurychx.cloudfront.net/trip-data/{}_tripdata_{}-{:02d}.parquet"
TLC_ZONES = 265
# fleet: first month, last month, pickup time column, fare column. Yellow before 2011 has no
# zones; high-volume for-hire files weigh 0.5 GB each: from 2020 on they stay under 40 GB.
TLC_FLEETS = {"yellow": ((2011, 1), (2026, 8), "tpep_pickup_datetime", "fare_amount"),
              "green": ((2014, 1), (2026, 8), "lpep_pickup_datetime", "fare_amount"),
              "fhv": ((2015, 1), (2026, 8), "pickup_datetime", None),
              "fhvhv": ((2020, 1), (2026, 8), "pickup_datetime", "base_passenger_fare")}
TLC_MIN_ZONED = 0.5              # a month where fewer trips than this share have a pickup zone is a hole


def zone_hours(when: np.ndarray, zone: np.ndarray, fare, first: int, hours: int):
    """Trips (pickup time in seconds on the New York clock, pickup zone, fare or None) ->
    (pickups [zones + 1, hours], mean fare of the trips with a positive fare, share of the
    trips of these hours that have a zone), for the `hours` hours from `first` (seconds).
    Trips stamped outside these hours (the files hold some) or without a zone are left out."""
    slot = (np.asarray(when, dtype=np.int64) - first) // 3600
    zone = np.nan_to_num(np.asarray(zone, dtype=np.float64)).astype(np.int64)
    inside = (slot >= 0) & (slot < hours)
    ok = inside & (zone >= 1) & (zone <= TLC_ZONES)
    flat = zone[ok] * hours + slot[ok]
    size = (TLC_ZONES + 1) * hours
    pickups = np.bincount(flat, minlength=size).reshape(TLC_ZONES + 1, hours).astype(np.float32)
    mean = np.full((TLC_ZONES + 1, hours), np.nan, dtype=np.float32)
    if fare is not None:
        f = np.asarray(fare, dtype=np.float64)[ok]
        paid = np.isfinite(f) & (f > 0)
        n = np.bincount(flat[paid], minlength=size)
        total = np.bincount(flat[paid], weights=f[paid], minlength=size)
        mean = (total / np.where(n > 0, n, np.nan)).reshape(TLC_ZONES + 1, hours).astype(np.float32)
    return pickups, mean, float(ok.sum()) / max(1, int(inside.sum()))


def _trips(path: Path, time_column: str, fare_column):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    actual = {n.lower(): n for n in pq.read_schema(path).names}
    wanted = [actual[time_column.lower()], actual["pulocationid"]] + ([actual[fare_column.lower()]] if fare_column else [])
    table = pq.read_table(path, columns=wanted)
    when = pc.cast(pc.cast(table.column(wanted[0]), "timestamp[s]", safe=False), "int64").to_numpy(zero_copy_only=False)
    zone = table.column(wanted[1]).to_numpy(zero_copy_only=False)
    fare = table.column(wanted[2]).to_numpy(zero_copy_only=False) if fare_column else None
    return when, zone, fare


def nyc_tlc(raw: Path, out: Path) -> None:
    """Hourly pickups per taxi zone of New York, with the mean fare: yellow taxis (2011-2026), green taxis (2014-2026), for-hire vehicles (2015-2026), high-volume for-hire services (2020-2026)."""
    for fleet, (first, last, time_column, fare_column) in TLC_FLEETS.items():
        subset = f"nyc_tlc_{fleet}_H"
        if done(out, subset):
            continue
        months = _months(first, last)
        paths = _fetch_all([(TLC.format(fleet, y, m), raw / "nyc_tlc" / f"{fleet}_{y}-{m:02d}.parquet") for y, m in months],
                           subset, absent=(403, 404), timeout=3600)
        day0 = _month_days(*months[0])[0]
        hours = (_month_days(*months[-1])[1] - day0) * 24
        dense = np.full((TLC_ZONES + 1, hours, 2), np.nan, dtype=np.float32)
        for (y, m), path in zip(months, paths):
            if path is None:
                continue
            lo, hi = ((d - day0) * 24 for d in _month_days(y, m))
            pickups, fare, zoned = zone_hours(*_trips(path, time_column, fare_column), (day0 * 24 + lo) * 3600, hi - lo)
            if zoned < TLC_MIN_ZONED:
                print(f"{subset}: {y}-{m:02d} left out, {zoned:.0%} of its trips have a pickup zone", flush=True)
                continue
            dense[:, lo:hi, 0], dense[:, lo:hi, 1] = pickups, fare
        ids = [f"{fleet}_zone{z:03d}" for z in range(TLC_ZONES + 1)]
        emit_items(out, subset, dense_items(ids[1:], dense[1:], (("pickups", "trips", "target"), ("mean_fare", "USD", "past")),
                                            3600, day0 * DAY), "H", "transport", "NYC Open Data (no restrictions on use)",
                   "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page")


# ---------------------------------------------------------------- hourly road counts, Norway
TRAFIKKDATA = "https://trafikkdata-api.atlas.vegvesen.no/"
TRAFIKK_POINTS = 500             # counting points drawn among the continuous ones that count since before 2018
TRAFIKK_FIRST, TRAFIKK_LAST = "2018-01-01", "2026-01-01"        # eight years, UTC
TRAFIKK_WINDOW, TRAFIKK_BATCH = 4, 30    # the API pages by 100 hours: windows of 4 days, 30 windows per request
TRAFIKK_MIN_COVERAGE = 95.0      # percent of the hour the counter was working, below which the count is a hole
POINTS_QUERY = ("{trafficRegistrationPoints(searchQuery:{registrationFrequency:CONTINUOUS}){id name "
                "trafficRegistrationType dataTimeSpan{firstData}}}")


def _graphql(query: str, path: Path) -> dict:
    """The answer of the Trafikkdata API to one query, cached whole or absent. The API takes
    POST only (a GET is answered 410), which collect_common does not do: the request is made
    here, with the same client name; an answer that carries errors is not kept."""
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_bytes())
    request = urllib.request.Request(TRAFIKKDATA, data=json.dumps({"query": query}).encode(),
                                     headers={**UA, "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=300) as r:
                body = r.read()
            break
        except urllib.error.HTTPError:
            raise
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    answer = json.loads(body)
    if answer.get("errors") or not answer.get("data"):
        raise IOError(f"trafikkdata: {str(answer.get('errors'))[:300]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(body)
    tmp.rename(path)
    return answer


def trafikk_query(point: str, starts) -> str:
    """One request for the hourly volumes of a point over several windows (aliases w0, w1...)."""
    import pandas as pd
    parts = []
    for k, a in enumerate(starts):
        b = pd.Timestamp(a) + pd.Timedelta(days=TRAFIKK_WINDOW)
        parts.append(f'w{k}:trafficData(trafficRegistrationPointId:"{point}"){{volume{{byHour(from:"{pd.Timestamp(a):%Y-%m-%dT%H:%M:%S}Z",'
                     f'to:"{b:%Y-%m-%dT%H:%M:%S}Z"){{edges{{node{{from total{{volumeNumbers{{volume}} coverage{{percentage}}}}}}}} '
                     f'pageInfo{{hasNextPage}}}}}}}}')
    return "{" + " ".join(parts) + "}"


def trafikk_hours(answer: dict):
    """One answer -> (hour slots in hours since 1970 UTC, vehicles): the hours the counter
    covered at 95 % or more. A window cut by the API (hasNextPage) is an error."""
    import pandas as pd
    stamps, values = [], []
    for alias, window in answer["data"].items():
        hours = window["volume"]["byHour"]
        if hours["pageInfo"]["hasNextPage"]:
            raise ValueError(f"trafikkdata: window {alias} was cut by the API")
        for edge in hours["edges"]:
            total = edge["node"]["total"]
            numbers, coverage = total.get("volumeNumbers"), total.get("coverage")
            if numbers and numbers.get("volume") is not None and coverage and coverage["percentage"] >= TRAFIKK_MIN_COVERAGE:
                stamps.append(edge["node"]["from"])
                values.append(numbers["volume"])
    if not stamps:
        return np.zeros(0, np.int64), np.zeros(0)
    when = pd.to_datetime(pd.Series(stamps), format="ISO8601", utc=True).dt.tz_localize(None)
    return when.astype("datetime64[s]").astype("int64").to_numpy() // 3600, np.asarray(values, dtype=np.float64)


def trafikkdata(raw: Path, out: Path) -> None:
    """Hourly traffic volumes of 500 continuous counting points of the Norwegian road network (vehicles and bicycles), 2018 to 2025."""
    if done(out, "trafikkdata_H"):
        return
    import pandas as pd
    points = _graphql(POINTS_QUERY, raw / "trafikkdata" / "points.json")["data"]["trafficRegistrationPoints"]
    old = sorted(p["id"] for p in points
                 if (p.get("dataTimeSpan") or {}).get("firstData") and p["dataTimeSpan"]["firstData"][:10] < TRAFIKK_FIRST)
    kind = {p["id"]: p["trafficRegistrationType"].lower() for p in points}
    if len(old) < TRAFIKK_POINTS:
        raise RuntimeError(f"trafikkdata: {len(old)} continuous points count since before {TRAFIKK_FIRST}")
    rng = np.random.default_rng(20261129)
    chosen = [old[i] for i in sorted(rng.choice(len(old), TRAFIKK_POINTS, replace=False))]
    starts = list(pd.date_range(TRAFIKK_FIRST, TRAFIKK_LAST, freq=f"{TRAFIKK_WINDOW}D", inclusive="left"))
    batches = [starts[k:k + TRAFIKK_BATCH] for k in range(0, len(starts), TRAFIKK_BATCH)]
    last = seconds(TRAFIKK_LAST) // 3600

    def items():
        asked = failed = 0
        for point in chosen:
            slots, values = [], []
            for batch in batches:
                asked += 1
                try:
                    a, b = trafikk_hours(_graphql(trafikk_query(point, batch),
                                                  raw / "trafikkdata" / point / f"{batch[0]:%Y-%m-%d}.json"))
                except urllib.error.HTTPError as e:
                    if e.code in (401, 403, 429):
                        raise
                    failed += 1
                    continue
                except OSError:
                    failed += 1
                    continue
                slots.append(a[a < last]), values.append(b[a < last])
            if slots and sum(map(len, slots)):
                yield from grid_items(np.full(sum(map(len, slots)), f"{kind[point]}_{point}"), np.concatenate(slots),
                                      {"volume": np.concatenate(values)}, (("volume", "veh/h", "target"),), 3600)
        print(f"trafikkdata_H: {asked - failed} of {asked} requests answered", flush=True)
        if failed * 5 > asked:
            raise RuntimeError(f"trafikkdata: {failed} of {asked} requests failed")

    emit_items(out, "trafikkdata_H", items(), "H", "transport", "NLOD-2.0", "https://trafikkdata.atlas.vegvesen.no/")


# ---------------------------------------------------------------- traffic signals, Victoria
SCATS_PACKAGE = "https://discover.data.vic.gov.au/api/3/action/package_show?id=traffic-signal-volume-data"
SCATS_YEARS = (2022, 2023, 2024)
SCATS_SITES = 150                # signal sites drawn among those of the first day of the first year
SCATS_STEPS = [f"V{k:02d}" for k in range(96)]


def scats_day(frame, sites):
    """One daily file (a row per site and detector: NB_SCATS_SITE, NB_DETECTOR, V00..V95, the
    vehicles of each quarter-hour) -> {(site, detector): 96 values} for the chosen sites. A
    negative value marks a quarter-hour the detector did not count: a hole."""
    frame = frame[frame["NB_SCATS_SITE"].isin(sites)]
    values = frame[SCATS_STEPS].to_numpy(dtype=np.float32)
    values[values < 0] = np.nan
    return {(int(s), int(d)): v for s, d, v in zip(frame["NB_SCATS_SITE"], frame["NB_DETECTOR"], values)}


def scats_items(series: dict, steps: int, start: int):
    """{(site, detector): values [steps]} -> one item per site, its detectors as channels."""
    for site in sorted({s for s, _ in series}):
        detectors = sorted(d for s, d in series if s == site)
        yield {"id": f"site{site}", "start": start,
               "channels": [(f"detector_{d}", series[(site, d)], "veh/15min", "target") for d in detectors]}


def scats_victoria(raw: Path, out: Path) -> None:
    """Vehicles per detector every 15 minutes at 150 traffic-signal sites of Victoria (Melbourne included), 2022 to 2024, one item per site."""
    if done(out, "scats_victoria_15T"):
        return
    import zipfile
    import pandas as pd
    resources = json.loads(get(SCATS_PACKAGE))["result"]["resources"]
    urls = {}
    for r in resources:
        found = re.fullmatch(r"Traffic Signal Volume Data (\d{4})", r["name"].strip())
        if found:
            urls[int(found.group(1))] = r["url"]
    missing = [y for y in SCATS_YEARS if y not in urls]
    if missing:
        raise RuntimeError(f"scats_victoria: no archive listed for {missing}")
    paths = [fetch(urls[y], raw / "scats_victoria" / f"{y}.zip", timeout=7200) for y in SCATS_YEARS]
    day0 = seconds(f"{SCATS_YEARS[0]}-01-01") // DAY
    n_days = seconds(f"{SCATS_YEARS[-1] + 1}-01-01") // DAY - day0
    series, sites, read = {}, None, 0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if re.search(r"VSDATA_\d{8}\.csv$", n)):
                day = seconds(pd.Timestamp(re.search(r"(\d{8})\.csv$", name).group(1))) // DAY - day0
                if not 0 <= day < n_days:
                    continue
                with z.open(name) as f:
                    frame = pd.read_csv(f, usecols=["NB_SCATS_SITE", "NB_DETECTOR"] + SCATS_STEPS)
                if sites is None:
                    listed = sorted(int(s) for s in frame["NB_SCATS_SITE"].unique())
                    rng = np.random.default_rng(20261129)
                    sites = {listed[i] for i in sorted(rng.choice(len(listed), min(SCATS_SITES, len(listed)), replace=False))}
                for key, values in scats_day(frame, sites).items():
                    if key not in series:
                        series[key] = np.full(n_days * 96, np.nan, dtype=np.float32)
                    series[key][day * 96:(day + 1) * 96] = values
                read += 1
    if read * 5 < n_days * 4:
        raise RuntimeError(f"scats_victoria: {read} of {n_days} daily files found in the archives")
    print(f"scats_victoria_15T: {read} of {n_days} daily files", flush=True)
    emit_items(out, "scats_victoria_15T", scats_items(series, n_days * 96, day0 * DAY), "15T", "transport", "CC-BY-4.0",
               "https://discover.data.vic.gov.au/dataset/traffic-signal-volume-data")


# ---------------------------------------------------------------- city service calls, New York
NYC = "https://data.cityofnewyork.us"
# subset: (parts (dataset, first month, last month), time column, type column, district column or None, channel when no district)
NYC_EVENTS = {
    "nyc_311_requests_D": ((("76ig-c548", (2010, 1), (2019, 12)), ("erm2-nwe9", (2020, 1), (2026, 10))),
                           "created_date", "complaint_type", "borough"),
    "nyc_311_inquiries_D": ((("wewp-mm3p", (2010, 1), (2026, 10)),), "date_time", "inquiry_name", None),
    "nyc_nypd_calls_D": ((("d6zx-ckhd", (2018, 1), (2025, 12)), ("n2zq-pubd", (2026, 1), (2026, 9))),
                         "create_date", "typ_desc", "boro_nm"),
    "nyc_ems_dispatch_D": ((("76xm-jjuj", (2005, 1), (2026, 9)),), "incident_datetime", "final_call_type", "borough"),
}
NYC_MIN_EVENTS = 2000            # a series (type, district) is kept from this many events over all the months


def event_items(frame, covered=None, min_events: int = NYC_MIN_EVENTS):
    """Daily counts (day, kind, district, n), as the portal aggregates them -> one item per
    kind of event, a channel per district (borough), on a daily grid from the first to the
    last event of the kind. A day without a row is a day without an event: 0, inside the
    months that came. Districts with fewer than `min_events` events are left out."""
    import pandas as pd
    clean = lambda c: frame[c].fillna("").astype(str).str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    table = pd.DataFrame({"kind": frame["kind"].fillna("").astype(str).str.strip().to_numpy(),
                          "district": clean("district").replace("", "unspecified").to_numpy() if "district" in frame else "events",
                          "day": _stamp(frame["day"]) // DAY, "n": _number(frame["n"])})
    table = table[table["kind"].ne("")].groupby(["kind", "district", "day"], sort=True)["n"].sum().reset_index()
    for kind, rows in table.groupby("kind", sort=True):
        totals = rows.groupby("district")["n"].sum()
        kept = sorted(totals.index[totals >= min_events])
        rows = rows[rows["district"].isin(kept)]
        if not len(rows):
            continue
        lo, hi = int(rows["day"].min()), int(rows["day"].max()) + 1
        inside = np.ones(hi - lo, bool) if covered is None else np.asarray(covered(np.arange(lo, hi)))
        channels = []
        for district in kept:
            grid = np.where(inside, 0.0, np.nan).astype(np.float32)
            part = rows[rows["district"] == district]
            grid[part["day"].to_numpy() - lo] = part["n"].to_numpy()
            channels.append((district, grid, "events", "target"))
        yield {"id": kind, "start": lo * DAY, "channels": channels}


def nyc_events(raw: Path, out: Path) -> None:
    """Daily counts of New York City service events by type and borough, aggregated by the portal: 311 requests (2010-2026), 311 call-centre inquiries, NYPD calls for service (2018-2026), EMS dispatches (2005-2026)."""
    import pandas as pd
    for subset, (parts, when, kind, district) in NYC_EVENTS.items():
        if done(out, subset):
            continue
        jobs, months = [], []
        for dataset, first, last in parts:
            for y, m in _months(first, last):
                where = f"{when} between '{y}-{m:02d}-01T00:00:00' and '{y}-{m:02d}-{calendar.monthrange(y, m)[1]}T23:59:59'"
                select = f"date_trunc_ymd({when}) as day,{kind} as kind" + (f",{district} as district" if district else "")
                group = "day,kind" + (",district" if district else "")
                jobs.append((_soql(NYC, dataset, select=select + ",count(*) as n", where=where, group=group, order=group,
                                   limit=5000000), raw / "nyc_events" / subset / f"{y}-{m:02d}.csv"))
                months.append((y, m))
        paths = _fetch_all(jobs, subset, timeout=1800)
        frames = [pd.read_csv(p, dtype=str) for p in paths if p is not None]
        frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
        covered = _covered_months(months, [p is not None for p in paths], DAY)
        emit_items(out, subset, event_items(frame, covered), "D", "city", "NYC Open Data (no restrictions on use)",
                   f"https://data.cityofnewyork.us/d/{parts[-1][0]}")


# ---------------------------------------------------------------- transit ridership with the service supplied
NTD_SPECS = (("ridership", "trips", "target"), ("vehicle_revenue_hours", "h", "known"),
             ("vehicle_revenue_miles", "mi", "known"), ("vehicles_in_service", "vehicles", "known"))


def ntd_items(frame):
    """Monthly rows of the National Transit Database (ntd_id, mode, tos = type of service,
    date, upt = unlinked passenger trips, vrh, vrm, voms) -> one item per agency, mode and
    type of service on a monthly grid: ridership, and the service supplied (vehicle revenue
    hours and miles, vehicles operated in maximum service), which is scheduled in advance."""
    import pandas as pd
    when = pd.to_datetime(frame["date"], format="ISO8601")
    table = pd.DataFrame({"id": (frame["ntd_id"].astype(str) + "_" + frame["mode"].astype(str) + "_" + frame["tos"].astype(str)).to_numpy(),
                          "slot": (when.dt.year * 12 + when.dt.month - 1).to_numpy(),
                          "ridership": _number(frame["upt"]), "vehicle_revenue_hours": _number(frame["vrh"]),
                          "vehicle_revenue_miles": _number(frame["vrm"]), "vehicles_in_service": _number(frame["voms"])})
    table = table.groupby(["id", "slot"], sort=True).sum(min_count=1).reset_index()
    for item in grid_items(table["id"].to_numpy(), table["slot"].to_numpy(), {s[0]: table[s[0]] for s in NTD_SPECS}, NTD_SPECS, 1):
        slot = item["start"]                           # months since year 0: the grid is not one of seconds
        item["start"] = seconds(f"{slot // 12}-{slot % 12 + 1:02d}-01")
        yield item


def ntd_ridership(raw: Path, out: Path) -> None:
    """Monthly ridership of US transit agencies since 2002, per agency, mode and type of service, with the vehicle revenue hours and miles supplied (National Transit Database)."""
    if done(out, "ntd_ridership_M"):
        return
    import pandas as pd
    path = fetch(_soql(DOT, "8bui-9xvu", select="ntd_id,mode,tos,date,upt,voms,vrh,vrm", order="ntd_id,mode,tos,date,:id",
                       limit=5000000), raw / "ntd" / "monthly_ridership.csv", timeout=1800)
    emit_items(out, "ntd_ridership_M", ntd_items(pd.read_csv(path, dtype=str)), "M", "transport",
               "Public Domain (U.S. Government work)", "https://datahub.transportation.gov/d/8bui-9xvu")


# ---------------------------------------------------------------- agricultural freight, United States
AGT = "https://agtransport.usda.gov"
WEEK = 7 * DAY
MONDAY = -3 * DAY                # 1969-12-29: weeks are counted from a Monday
# subset: (key columns, ((dataset, ((column, channel, unit, role, sum or avg), ...)), ...)). Only tables the platform
# attributes to USDA, the Surface Transportation Board or the Army Corps of Engineers: none of Drewry, PIERS, Ship &
# Bunker, Green Markets, O'Neil, nor the tariffs copied from railroad sites.
AGT_TABLES = {
    "agtransport_truck_rates_W": (("origin", "destination", "commodity"), (
        ("acar-e3r8", (("midpoint", "rate", "USD/truckload", "target", "avg"), ("availability", "availability", "", "past", "avg"))),)),
    "agtransport_grain_inspections_W": (("grain", "port"), (("sruw-w49i", (("mt", "inspected", "t", "target", "sum"),)),)),
    "agtransport_export_sales_W": (("country", "commodity"), (
        ("wnn7-29tu", (("wkexportscmy", "exports", "", "target", "sum"), ("netsalescmy", "net_sales", "", "target", "sum"),
                       ("outsalescmy", "outstanding_sales", "", "past", "sum"))),)),
    "agtransport_rail_carloads_W": (("railroad", "commodity", "type"), (("tb7q-kn5i", (("carloads", "carloads", "", "target", "sum"),)),)),
    "agtransport_barge_grain_W": (("lock", "commodity"), (("n4pw-9ygw", (("tons", "tons", "", "target", "sum"),)),)),
    "agtransport_barge_counts_W": (("lock", "direction", "type"), (("w6ip-grsn", (("barge_count", "barges", "", "target", "sum"),)),)),
    "agtransport_coal_trains_W": (("railroad", "region"), (
        ("5pbv-pd4d", (("loadings_average", "loadings", "", "target", "avg"), ("loadings_plan", "planned_loadings", "", "known", "avg"))),)),
    "agtransport_grain_car_orders_W": (("railroad", "state"), (
        ("57pa-stwn", (("filled", "filled", "cars", "target", "sum"), ("placed", "placed", "cars", "past", "sum"),
                       ("unfilledlte10days", "unfilled_10_days_or_less", "cars", "past", "sum"),
                       ("unfilledgt10days", "unfilled_over_10_days", "cars", "past", "sum"))),)),
    "agtransport_shuttle_turns_W": (("railroad", "region"), (
        ("nwye-ushu", (("average_turns", "turns", "", "target", "avg"), ("planned", "planned_turns", "", "known", "avg"))),)),
    "agtransport_vessel_loading_W": (("port",), (
        ("vh5k-mnyv", (("loaded_7_days", "loaded", "vessels", "target", "avg"), ("in_port", "in_port", "vessels", "past", "avg"),
                       ("due_10_days", "due", "vessels", "past", "avg"))),)),
    "agtransport_grain_prices_W": (("market_name", "market_type", "commodity"), (("g92w-8cn7", (("bid", "bid", "", "target", "avg"),)),)),
    "agtransport_barge_rates_W": (("location",), (
        ("deqi-uken", (("rate", "rate", "", "target", "avg"),)),
        ("svms-9yya", (("rate", "rate_one_month_ahead", "", "past", "avg"),)),
        ("uuhv-5etw", (("rate", "rate_three_months_ahead", "", "past", "avg"),)))),
}
AGT_TRUCKS = ("rfpn-7etz", 2010)     # daily from 2010 (weekly before)


def freight_items(frames, keys, specs, step: int = WEEK, origin: int = MONDAY):
    """Tables of dated rows sharing key columns (date, keys..., one column per channel) ->
    one item per key on a weekly grid (calendar weeks from Monday; a daily grid with step =
    86400, origin = 0). `specs` are (channel, unit, role, how): the rows of one key that fall
    in one step are added ("sum") or averaged ("avg"). A step without a row is a hole."""
    import pandas as pd
    table = None
    for frame in frames:
        channels = [s for s in specs if s[0] in frame.columns]
        ids = frame[keys[0]].fillna("").astype(str).str.strip()
        for key in keys[1:]:
            ids = ids + " | " + frame[key].fillna("").astype(str).str.strip()
        part = pd.DataFrame({"id": ids.to_numpy(),
                             "slot": (_stamp(frame["date"]) - origin) // step,
                             **{s[0]: _number(frame[s[0]]) for s in channels}})
        grouped = part.groupby(["id", "slot"], sort=True)
        part = pd.concat([grouped[s[0]].sum(min_count=1) if s[3] == "sum" else grouped[s[0]].mean() for s in channels], axis=1)
        table = part if table is None else table.join(part, how="outer")
    table = table.sort_index().reset_index()
    yield from grid_items(table["id"].to_numpy(), table["slot"].to_numpy(), {s[0]: table[s[0]] for s in specs},
                          [s[:3] for s in specs], step, origin)


def _agt_table(raw: Path, dataset: str, keys, columns, years=()):
    """One table of the platform, aggregated by date and key on the server, as a frame whose
    value columns carry the channel names. `years`: one request per year (the platform cuts
    an answer of some 130 MB short)."""
    import pandas as pd
    by = "date," + ",".join(keys)
    select = by + "".join(f",{how}({column}) as {column}" for column, _, _, _, how in columns)
    clauses = dict(select=select, group=by, order=by, limit=20000000)
    parts = [(f"_{y}", {"where": f"date between '{y}-01-01T00:00:00' and '{y}-12-31T23:59:59'"}) for y in years] or [("", {})]
    frames = [pd.read_csv(fetch(_soql(AGT, dataset, **clauses, **where), raw / "agtransport" / f"{dataset}{tag}.csv",
                                timeout=1800), dtype=str) for tag, where in parts]
    return pd.concat(frames, ignore_index=True).rename(columns={column: channel for column, channel, _, _, _ in columns})


def agtransport(raw: Path, out: Path) -> None:
    """Weekly US agricultural freight (USDA AgTransport): truck rates, grain inspections, export sales, rail carloads, barge movements and rates, coal and grain trains against their plan, vessel loading, grain prices."""
    for subset, (keys, tables) in AGT_TABLES.items():
        if done(out, subset):
            continue
        frames = [_agt_table(raw, dataset, keys, columns) for dataset, columns in tables]
        specs = [(channel, unit, role, how) for _, columns in tables for _, channel, unit, role, how in columns]
        if any(not len(f) for f in frames):
            raise RuntimeError(f"{subset}: an empty table came")
        emit_items(out, subset, freight_items(frames, keys, specs), "W", "freight", "Public Domain (U.S. Government work)",
                   f"https://agtransport.usda.gov/d/{tables[0][0]}")


def agtransport_trucks(raw: Path, out: Path) -> None:
    """Daily refrigerated truck shipments of fruit and vegetables per shipping district and commodity since 2010 (USDA AgTransport)."""
    if done(out, "agtransport_truck_volumes_D"):
        return
    keys, columns = ("district", "commodity"), (("tenkunits", "shipments", "10,000 lb", "target", "sum"),)
    frame = _agt_table(raw, AGT_TRUCKS[0], keys, columns, range(AGT_TRUCKS[1], time.gmtime().tm_year + 1))
    if not len(frame):
        raise RuntimeError("agtransport_truck_volumes_D: an empty table came")
    emit_items(out, "agtransport_truck_volumes_D", freight_items([frame], keys, [("shipments", "10,000 lb", "target", "sum")], DAY, 0),
               "D", "freight", "Public Domain (U.S. Government work)", "https://agtransport.usda.gov/d/rfpn-7etz")


FETCHERS = {f.__name__: f for f in (bts_ontime, nuuka_helsinki, seattle_parking, rail_punctuality, tmas, mta, nyc_tlc,
                                    trafikkdata, scats_victoria, nyc_events, ntd_ridership, agtransport, agtransport_trucks)}
