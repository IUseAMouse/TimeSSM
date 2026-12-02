"""
Collectors of the fourth batch, web family: page views of Wikipedia articles, cloud and
network telemetry, internet measurements, players of online games with their prices, and
the components of the Chronos corpus whose origin states a licence (daily climate stations,
simulated solar plants with their day-ahead forecasts). Licences and transformations:
docs/DATA_d.md.
"""

import re
import zlib
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, hub, seconds

SEED = 20261129


# ---------------------------------------------------------------- shared
def emit(out: Path, subset: str, items, freq: str, domain: str, license_: str, origin: str) -> dict:
    """emit_items, and an error when nothing was written: a source whose layout changed must
    not pass for a subset that is empty by nature."""
    entry = emit_items(out, subset, items, freq, domain, license_, origin)
    if entry is None:
        raise RuntimeError(f"{subset}: no series written")
    return entry


def fetch_all(pairs, name: str, workers: int = 1) -> list:
    """Each (url, path) fetched, None where the file could not be had. More than a fifth
    missing is an error; fewer is one line with the counts."""
    def one(pair):
        try:
            return fetch(*pair)
        except Exception as e:
            print(f"{name}: {pair[0]} missing: {e!r}", flush=True)
            return None

    pairs = list(pairs)
    if workers > 1:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(workers) as pool:
            paths = list(pool.map(one, pairs))
    else:
        paths = [one(pair) for pair in pairs]
    came = sum(p is not None for p in paths)
    if (len(paths) - came) * 5 > len(paths):
        raise IOError(f"{name}: {came} of {len(paths)} files came")
    print(f"{name}: {came} of {len(paths)} files", flush=True)
    return paths


def secs(when) -> np.ndarray:
    """Datetimes (a pandas column or index, with or without a zone) -> seconds since 1970, UTC."""
    import pandas as pd
    index = pd.DatetimeIndex(when)
    if index.tz is not None:
        index = index.tz_convert(None)
    return index.to_numpy().astype("datetime64[s]").astype(np.int64)


def block_mean(x, k: int) -> np.ndarray:
    """Means of the consecutive blocks of k steps, over the observed points of each block
    (NaN for a block with none)."""
    x = np.asarray(x, dtype=np.float32)
    x = x[: len(x) // k * k].reshape(-1, k)
    seen = np.isfinite(x)
    count = seen.sum(axis=1)
    total = np.where(seen, x, 0).sum(axis=1, dtype=np.float64)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


# ---------------------------------------------------------------- Wikipedia: daily views per article
DUMPS = "https://dumps.wikimedia.org/other/pageview_complete/monthly/"
# The sixteen smallest consecutive monthly files after the period of the Kaggle sample
# (2015-07 to 2017-09) that the corpus holds already: 39.5 GB in all.
WIKI_MONTHS = ("2020-06", "2020-07", "2020-08", "2020-09", "2020-10", "2020-11", "2020-12", "2021-01",
               "2021-02", "2021-03", "2021-04", "2021-05", "2021-06", "2021-07", "2021-08", "2021-09")
# English is left to wiki_daily_100k (100,000 English articles over 2015-2022).
WIKI_EDITIONS = ("ar", "de", "es", "fa", "fr", "he", "id", "it", "ja", "ko", "nl", "pl", "pt", "ru", "sv",
                 "tr", "uk", "vi", "zh")
WIKI_PER_EDITION, WIKI_LEAST = 10_000, 300
DAY_CODE = re.compile(rb"([A-Z\[\\\]^_])(\d+)")       # day of the month (A = 1 ... Z = 26, [ \ ] ^ _ = 27 ... 31), views


def wiki_pattern(editions=WIKI_EDITIONS, digits: int = 1):
    """The rows `<edition>.wikipedia <title> <page id> <access> <monthly views> <daily views>`
    of the editions, for monthly totals of at least `digits` digits. A row without a page id
    (`null`: a special page, a title that does not exist) does not match.

        ar.wikipedia ! 199256 mobile-web 31 A1B1C7E1H1L1O1P2Q2R5T1V5Z2[1
    """
    names = b"|".join(re.escape(e.encode()) for e in editions)
    return re.compile(rb"^((?:" + names + rb")\.wikipedia [^ \n]+) \d+ [a-z-]+ (\d{" + str(digits).encode()
                      + rb",}) ([A-Z\[\\\]^_\d]+)$", re.M)


def wiki_popular(chunks, pattern, least: int) -> set:
    """The `<edition>.wikipedia <title>` of the articles with a row of at least `least`
    views in the month (one access method alone: desktop, mobile web or mobile app). Titles
    of other namespaces (with a colon) and the placeholder title `-` are left out."""
    keep = set()
    for chunk in chunks:
        for m in pattern.finditer(chunk):
            if int(m.group(2)) >= least:
                key = m.group(1)
                title = key.split(b" ", 1)[1]
                if b":" not in title and title != b"-":
                    keep.add(key)
    return keep


def wiki_pick(keys, per_edition: int, rng) -> list:
    """`per_edition` articles drawn in each edition, editions and titles in sorted order."""
    by = {}
    for key in sorted(keys):
        by.setdefault(key.split(b" ", 1)[0], []).append(key)
    chosen = []
    for edition in sorted(by):
        pool = by[edition]
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), min(per_edition, len(pool)), replace=False))]
    return chosen


def wiki_views(chunks, pattern, rows: dict, days: int) -> np.ndarray:
    """Daily views [articles, days of the month] of the articles `rows` (key -> row), summed
    over the access methods and over the page ids a title had. A day a row does not name
    had no view: zero."""
    views = np.zeros((len(rows), days), dtype=np.float32)
    for chunk in chunks:
        for m in pattern.finditer(chunk):
            row = rows.get(m.group(1))
            if row is not None:
                for letter, count in DAY_CODE.findall(m.group(3)):
                    views[row, letter[0] - 65] += int(count)       # a day past the month's end is an error
    return views


def whole_lines(path: Path, size: int = 1 << 22):
    """The text of a .bz2 file in pieces that end on a line."""
    import bz2
    rest = b""
    with bz2.open(path, "rb") as f:
        while block := f.read(size):
            block = rest + block
            cut = block.rfind(b"\n") + 1
            rest = block[cut:]
            if cut:
                yield block[:cut]
    if rest:
        yield rest + b"\n"


def _wiki_month(job) -> np.ndarray:
    path, cache, rows, days = job
    if path is None:
        return np.full((len(rows), days), np.nan, dtype=np.float32)       # a month that could not be had: a hole
    if cache.exists():
        return np.load(cache)
    views = wiki_views(whole_lines(path), wiki_pattern(), rows, days)
    part = cache.with_name(cache.name + ".part.npy")
    np.save(part, views)
    part.rename(cache)
    return views


def wikipedia_dumps(raw: Path, out: Path) -> None:
    """Wikipedia: daily views of 10,000 articles in each of 19 editions other than English, 2020-06 to 2021-09.

    One step is a day; the views are those of people (the `user` files: crawlers are apart),
    all access methods together. Read: the sixteen monthly per-article files of WIKI_MONTHS.
    The articles are drawn among those of the first month with at least WIKI_LEAST views
    through one access method."""
    if done(out, "wikipedia_articles_D"):
        return
    import calendar
    import concurrent.futures as cf
    folder = raw / "wikimedia"
    names = [f"pageviews-{m.replace('-', '')}-user.bz2" for m in WIKI_MONTHS]
    paths = fetch_all([(f"{DUMPS}{m[:4]}/{m}/{name}", folder / name) for m, name in zip(WIKI_MONTHS, names)],
                      "wikipedia_dumps")
    if paths[0] is None:
        raise IOError("wikipedia_dumps: the month the articles are drawn from did not come")
    listed = folder / f"popular-{WIKI_MONTHS[0]}-{WIKI_LEAST}.txt"
    if not listed.exists():
        popular = wiki_popular(whole_lines(paths[0]), wiki_pattern(digits=len(str(WIKI_LEAST))), WIKI_LEAST)
        part = listed.with_suffix(".part")
        part.write_bytes(b"\n".join(sorted(popular)))
        part.rename(listed)
    keys = wiki_pick(set(listed.read_bytes().split(b"\n")) - {b""}, WIKI_PER_EDITION, np.random.default_rng(SEED))
    rows = {key: i for i, key in enumerate(keys)}
    mark = f"{zlib.crc32(b'|'.join(keys)):08x}"                  # the cache of a month belongs to one draw
    days = [calendar.monthrange(int(m[:4]), int(m[5:]))[1] for m in WIKI_MONTHS]
    jobs = [(path, folder / f"views-{m}-{mark}.npy", rows, d) for path, m, d in zip(paths, WIKI_MONTHS, days)]
    with cf.ThreadPoolExecutor(4) as pool:                      # the decompression leaves the lock
        views = np.concatenate(list(pool.map(_wiki_month, jobs)), axis=1)
    start = seconds(WIKI_MONTHS[0] + "-01")
    items = ({"id": key.decode("utf-8", "replace").replace(" ", ":", 1), "start": start,
              "channels": [("views", views[i], "", "")]} for i, key in enumerate(keys))
    emit(out, "wikipedia_articles_D", items, "D", "web", "CC0-1.0",
         "https://dumps.wikimedia.org/other/pageview_complete/readme.html")


# ---------------------------------------------------------------- Chronos corpus: series stored one per row
CHRONOS = "autogluon/chronos_datasets"
# The packaged rows carry no unit. The temperatures read as Fahrenheit (81 and 61 on a September day
# in Alabama); the units of the three others were not found on a page of the holder: left empty.
USHCN = (("PRCP", "precipitation", ""), ("SNOW", "snowfall", ""), ("SNWD", "snow_depth", ""),
         ("TMAX", "temperature_max", "degF"), ("TMIN", "temperature_min", "degF"))


def listed_items(rows, step: int, channels):
    """Rows (id, seconds [n], {column: values [n]}) -> items on a regular grid of `step`
    seconds from the first to the last stamp of each row, NaN where a step has no stamp.
    `channels` is ((column, name, unit, role), ...)."""
    for name, when, columns in rows:
        when = np.asarray(when, dtype=np.int64)
        if not len(when):
            continue
        order = np.argsort(when, kind="stable")
        first = int(when[order[0]])
        at = (when[order] - first) // step
        out = []
        for column, label, unit, role in channels:
            grid = np.full(int(at[-1]) + 1, np.nan, dtype=np.float32)
            grid[at] = np.asarray(columns[column], dtype=np.float32)[order]
            out.append((label, grid, unit, role))
        yield {"id": str(name), "start": first, "channels": out}


def parquet_rows(path: Path, columns, name):
    """The rows of a Chronos parquet file (one series per row: `timestamp` and the value
    columns are lists, the rest are scalars) as (id, seconds, {column: values}); `name`
    makes the id from the scalars of the row."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    scalars = [c for c in f.schema_arrow.names if c != "timestamp" and c not in columns]
    for batch in f.iter_batches(batch_size=64):
        flat = lambda c, i: batch.column(c)[i].values.to_numpy(zero_copy_only=False)
        for i in range(batch.num_rows):
            when = flat("timestamp", i).astype("datetime64[s]").astype(np.int64)
            yield (name({c: batch.column(c)[i].as_py() for c in scalars}), when,
                   {c: flat(c, i) for c in columns})


def wiki_daily_100k(raw: Path, out: Path) -> None:
    """Wikipedia: daily views of 100,000 English articles, 2015-07 to 2022-12 (Chronos corpus).

    One step is a day."""
    if done(out, "wiki_daily_100k_D"):
        return
    paths = [hub(CHRONOS, f"wiki_daily_100k/train-{i:05d}-of-00005.parquet", raw) for i in range(5)]
    rows = (row for path in paths
            for row in parquet_rows(path, ("target",), lambda s: f"en.wikipedia:{s['page_name']}"))
    emit(out, "wiki_daily_100k_D", listed_items(rows, 86400, (("target", "views", "", ""),)), "D", "web", "CC0-1.0",
         "https://huggingface.co/datasets/autogluon/chronos_datasets (wiki_daily_100k); "
         "https://dumps.wikimedia.org/other/pageviews/readme.html")


def ushcn(raw: Path, out: Path) -> None:
    """USHCN: daily precipitation, snow and temperatures of 1,218 US climate stations (Chronos corpus).

    One step is a day, from the 19th century for the oldest stations to 2014. A station is one
    item: precipitation, snowfall, snow depth, maximum and minimum temperature, measured
    together (no role: each can be forecast from the others)."""
    if done(out, "ushcn_D"):
        return
    paths = [hub(CHRONOS, f"ushcn_daily/train-{i:05d}-of-00003.parquet", raw) for i in range(3)]
    columns = tuple(c for c, _, _ in USHCN)
    rows = (row for path in paths
            for row in parquet_rows(path, columns, lambda s: f"{s['state']}_{int(s['coop_id']):06d}"))
    emit(out, "ushcn_D", listed_items(rows, 86400, tuple((c, n, u, "") for c, n, u in USHCN)), "D", "weather",
         "CC-BY-4.0", "https://data.ess-dive.lbl.gov/view/doi:10.3334/CDIAC/CLI.NDP019; "
         "https://huggingface.co/datasets/autogluon/chronos_datasets (ushcn_daily)")


# ---------------------------------------------------------------- simulated solar plants with their forecasts
NLR = "https://www.nlr.gov/docs/libraries/grid/"
# Every state archive of the page (<code>-pv-2006.zip), the eastern ones then the western ones.
SOLAR_ARCHIVES = ("al", "ar", "ct", "de", "fl", "ga", "il", "in", "ia", "ks", "ky", "la", "me", "md", "ma", "mi",
                  "mn", "ms", "mo", "mt-east", "ne", "nh", "nj", "nm-east", "ny", "nc", "oh", "ok", "pa", "ri",
                  "sc", "sd-east", "tn", "tx-east", "vt", "va", "wv", "wi", "az", "ca", "co", "id", "mt", "nv",
                  "nm", "or", "sd", "tx", "ut", "wa", "wy")
SOLAR_TEST = ("al",)            # Alabama: the plants of the `solar` test sets (GIFT-Eval, fev-bench)
SOLAR_MEMBER = re.compile(r"(Actual|DA|HA4)_(-?[\d.]+)_(-?[\d.]+)_2006_(UPV|DPV)_([\d.]+)MW_(?:5|60)_Min\.csv$")
SOLAR_START, SOLAR_YEAR = 1136073600, 365 * 86400               # 2006-01-01 00:00, local time of the plant
_SOLAR_CLOCKS = {}


def solar_archives() -> tuple:
    """The state archives that are read: all but those of the test sets."""
    return tuple(a for a in SOLAR_ARCHIVES if a.split("-")[0] not in SOLAR_TEST)


def solar_series(text: bytes, step: int) -> np.ndarray:
    """One file of one plant -> the year 2006 on a grid of `step` seconds, NaN where a row
    is missing.

        LocalTime,Power(MW)
        01/01/06 10:00,26.7
    """
    import hashlib
    import io
    import pandas as pd
    frame = pd.read_csv(io.BytesIO(text), dtype={"LocalTime": str})
    mark = hashlib.blake2b("\n".join(frame["LocalTime"].tolist()).encode(), digest_size=16).digest()
    if mark not in _SOLAR_CLOCKS:                               # the plants share a few time columns: parsed once each
        _SOLAR_CLOCKS[mark] = secs(pd.to_datetime(frame["LocalTime"], format="%m/%d/%y %H:%M")) - SOLAR_START
    when = _SOLAR_CLOCKS[mark]
    ok = (when >= 0) & (when < SOLAR_YEAR) & (when % step == 0)
    grid = np.full(SOLAR_YEAR // step, np.nan, dtype=np.float32)
    grid[when[ok] // step] = frame["Power(MW)"].to_numpy(np.float32)[ok]
    return grid


def solar_items(archive: str, names, read, hourly: bool, seen=None):
    """The members of one state archive -> one item per plant (`read` gives the bytes of a
    member). At 5 minutes: the power. Hourly: the mean power of each hour (the target), its
    day-ahead forecast (known in advance) and its 4-hour-ahead forecast (no role: known four
    hours ahead only). A plant without its day-ahead file is an error. A plant of `seen`
    (position, mounting and capacity read in an earlier archive) is left: Montana, New Mexico,
    South Dakota and Texas have an eastern and a western archive of the same plants, with the
    same forecasts and another draw of the 5-minute power."""
    plants = {}
    for name in names:
        m = SOLAR_MEMBER.search(name)
        if m:
            kind, lat, lon, mount, capacity = m.groups()
            plants.setdefault(f"{lat}_{lon}_{mount}_{capacity}MW", {})[kind] = name
    for key in sorted(plants):
        files, plant = plants[key], f"{archive}_{key}"
        if "Actual" not in files or (seen is not None and key in seen):
            continue
        if seen is not None:
            seen.add(key)
        power = solar_series(read(files["Actual"]), 300)
        if not hourly:
            yield {"id": plant, "start": SOLAR_START, "channels": [("power", power, "MW", "")]}
            continue
        if "DA" not in files:
            raise ValueError(f"{plant}: no day-ahead forecast beside the power")
        channels = [("power", block_mean(power, 12), "MW", "target"),
                    ("day_ahead_forecast", solar_series(read(files["DA"]), 3600), "MW", "known")]
        if "HA4" in files:
            channels.append(("four_hour_ahead_forecast", solar_series(read(files["HA4"]), 3600), "MW", ""))
        yield {"id": plant, "start": SOLAR_START, "channels": channels}


def nrel_solar(raw: Path, out: Path) -> None:
    """NREL solar plants of 2006 without Alabama: 5-minute power, and hourly power with its forecasts.

    Some 5,000 simulated photovoltaic plants of the United States (the state archives of
    solar_archives()). One step is 5 minutes (nrel_solar_5T: the power) or an hour
    (nrel_solar_H: the mean power, its day-ahead forecast, its 4-hour-ahead forecast)."""
    import zipfile
    todo = [(s, h) for s, h in (("nrel_solar_5T", False), ("nrel_solar_H", True)) if not done(out, s)]
    if not todo:
        return
    archives = solar_archives()
    paths = fetch_all([(f"{NLR}{a}-pv-2006.zip", raw / "nrel_solar" / f"{a}-pv-2006.zip") for a in archives],
                      "nrel_solar")
    for subset, hourly in todo:
        def items():
            seen = set()
            for archive, path in zip(archives, paths):
                if path is not None:
                    with zipfile.ZipFile(path) as z:
                        yield from solar_items(archive, z.namelist(), z.read, hourly, seen)

        emit(out, subset, items(), "H" if hourly else "5T", "energy",
             "NLR data notice (free use and copy, credit to DOE/NLR/Alliance)", "https://www.nlr.gov/grid/solar-power-data")


# ---------------------------------------------------------------- Azure virtual machines, 2019
AZURE = ("https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/"
         "trace_data_vm_cpu_readings_vm_cpu_readings-file-{}-of-195.csv.gz")
AZURE_COLUMNS = ("timestamp", "vm", "min", "max", "avg")        # the files have no header line
AZURE_FILES, AZURE_RUN, AZURE_VMS, AZURE_STEP = 195, 44, 20_000, 300


def azure_run(rng) -> range:
    """The numbers of the files read. The 195 files follow each other in time (3.7 hours
    each, every machine alive in them): a sample of files must be files in a row, here
    AZURE_RUN of them (37.7 GB, 6.8 days) from a drawn first one."""
    first = int(rng.integers(1, AZURE_FILES - AZURE_RUN + 2))
    return range(first, first + AZURE_RUN)


def azure_readings(frame, vms, origin: int):
    """Readings (AZURE_COLUMNS) -> for the rows of the machines `vms` (a pandas Index): the
    machine's position, the 5-minute step since `origin`, the values [rows, 3] in the order
    min, avg, max. A reading off the 5-minute grid is an error.

        1321200,3VTOvbhKF3fLGXDa5XKeXMzvcBLA7pkbWwMZg/7QqXkep/ijjVfe8GXXJC0szATK,0.917,1.861,1.166
    """
    at = vms.get_indexer(frame["vm"])
    keep = at >= 0
    when = frame["timestamp"].to_numpy(np.int64)[keep] - origin
    if (when < 0).any() or (when % AZURE_STEP).any():
        raise ValueError("azure_vm_2019: a reading before the first one or off the 5-minute grid")
    return at[keep], when // AZURE_STEP, frame[["min", "avg", "max"]].to_numpy(np.float32)[keep]


def azure_items(vms, grid: np.ndarray):
    """grid [machines, steps, 3] -> one item per machine: its minimum, average and maximum
    CPU use of each 5 minutes. The trace counts time from its own start: no date."""
    for i, vm in enumerate(vms):
        yield {"id": str(vm), "start": None, "channels": [
            (name, grid[i, :, j], "%", "") for j, name in enumerate(("cpu_min", "cpu_avg", "cpu_max"))]}


def azure_vm_2019(raw: Path, out: Path) -> None:
    """Azure 2019: CPU use (min, avg, max) of 20,000 virtual machines every 5 minutes over 6.8 days.

    One step is 5 minutes. Read: AZURE_RUN consecutive files of the 195 (azure_run), and in
    them the machines drawn among those alive in the first one."""
    if done(out, "azure_vm_2019_5T"):
        return
    import pandas as pd
    rng = np.random.default_rng(SEED)
    pairs = [(AZURE.format(i), raw / "azure_vm_2019" / f"vm_cpu_readings-file-{i}-of-195.csv.gz") for i in azure_run(rng)]
    paths = [p for p in fetch_all(pairs, "azure_vm_2019") if p is not None]
    kinds = {"timestamp": np.int64, "vm": str, "min": np.float32, "max": np.float32, "avg": np.float32}
    read = lambda path, **kw: pd.read_csv(path, header=None, names=list(AZURE_COLUMNS), dtype=kinds, **kw)
    # The machines are drawn among those of the first file read: the ones alive when the run starts.
    first = read(paths[0], usecols=["timestamp", "vm"])
    origin = int(first["timestamp"].min())
    seen = sorted(set(first["vm"]))
    vms = pd.Index([seen[i] for i in sorted(rng.choice(len(seen), min(AZURE_VMS, len(seen)), replace=False))])
    del first
    grid = np.full((len(vms), AZURE_RUN * 48, 3), np.nan, dtype=np.float32)
    steps = 0
    for path in paths:
        for frame in read(path, chunksize=2_000_000):
            at, step, values = azure_readings(frame, vms, origin)
            if not len(step):
                continue
            if step.max() >= grid.shape[1]:
                more = np.full((len(vms), int(step.max()) + 1 - grid.shape[1], 3), np.nan, dtype=np.float32)
                grid = np.concatenate([grid, more], axis=1)
            grid[at, step] = values
            steps = max(steps, int(step.max()) + 1)
    emit(out, "azure_vm_2019_5T", azure_items(vms, grid[:, :steps]), "5T", "cloud computing", "CC-BY-4.0",
         "https://github.com/Azure/AzurePublicDataset/blob/master/AzurePublicDatasetV2.md")


# ---------------------------------------------------------------- CESNET: subnets and addresses
CESNET = "https://zenodo.org/api/records/13382427/files/{}/content"
CESNET_PARTS = (("subnets", "institution_subnets.tar.gz", "subnet"), ("ip", "ip_addresses_sample.tar.gz", "ip"))
CESNET_RATES = (("agg_10_minutes", "times_10_minutes.csv", "10T", 600), ("agg_1_hour", "times_1_hour.csv", "H", 3600))
# A file is an item when it has CESNET_LEAST rows and traffic on CESNET_ACTIVE of the windows
# between its first and its last row (the median sampled address has traffic on 2% of them).
CESNET_LEAST, CESNET_ACTIVE = 100, 0.05
# Counts: zero on a window the collection covered where the item has no row (the source writes a
# row only when there was traffic: no row of the sample has zero flows). The other metrics
# (ratios, means, deviations) do not exist on such a window: NaN, and kept only for an item with
# traffic on CESNET_DENSE of its windows.
CESNET_COUNTS = ("n_flows", "n_packets", "n_bytes", "n_dest_asn", "n_dest_ports", "n_dest_ip",
                 "sum_n_dest_asn", "sum_n_dest_ports", "sum_n_dest_ip")
CESNET_DENSE = 0.5


def cesnet_clock(times, step: int):
    """The table of the time ids of one aggregation -> (seconds of the first window, the
    position of each id on a regular grid of `step` seconds). The ids are consecutive but the
    10-minute windows are not (the collection stopped a few times, and drifts by seconds):
    the position comes from the time, rounded to the step.

        id_time,time
        0,2023-10-09 02:03:49+02:00
    """
    import pandas as pd
    when = secs(pd.to_datetime(times["time"], format="ISO8601", utc=True))
    at = np.rint((when - when[0]) / step).astype(np.int64)
    if (np.diff(at) <= 0).any():
        raise ValueError("cesnet: two time ids on one step of the grid")
    position = np.full(int(times["id_time"].max()) + 1, -1, dtype=np.int64)
    position[times["id_time"].to_numpy(np.int64)] = at
    return int(when[0]), position


def cesnet_days_off(start: int, n: int, step: int, days) -> np.ndarray:
    """1 on the steps of a weekend or public holiday of the source's table (dates of the
    Czech calendar, local time), 0 elsewhere."""
    import pandas as pd
    local = pd.DatetimeIndex(pd.to_datetime(start + step * np.arange(n, dtype=np.int64), unit="s", utc=True))
    local = local.tz_convert("Europe/Prague").tz_localize(None).to_numpy().astype("datetime64[D]")
    return np.isin(local, np.asarray(list(days), dtype="datetime64[D]")).astype(np.float32)


def cesnet_item(name: str, frame, position: np.ndarray, start: int, off: np.ndarray):
    """One file of one subnet or address -> an item on the grid of `position`, from its first
    to its last row: the counts (CESNET_COUNTS; zero on a covered window without a row: no
    traffic), the other metrics when the item has traffic on at least CESNET_DENSE of its
    windows (NaN on a window without traffic), and the days off as a calendar known in
    advance. A window the collection skipped is NaN everywhere. None for a file of fewer than
    CESNET_LEAST rows or with traffic on less than CESNET_ACTIVE of its windows.

        id_time,n_flows,n_packets,n_bytes,n_dest_asn,n_dest_ports,n_dest_ip,tcp_udp_ratio_packets,...
        0,14,96,11462,12.0,13.0,12.0,1.0,1.0,0.51,0.54,3.84,177.36
    """
    ids = frame["id_time"].to_numpy(np.int64)
    known = (ids >= 0) & (ids < len(position))
    at = np.where(known, position[np.where(known, ids, 0)], -1)
    ok = at >= 0
    if int(ok.sum()) < CESNET_LEAST:
        return None
    n = int(position.max()) + 1
    lo, hi = int(at[ok].min()), int(at[ok].max()) + 1
    covered = np.zeros(n, dtype=bool)                           # the windows of the item's span that have a time id
    covered[position[(position >= lo) & (position < hi)]] = True
    share = int(ok.sum()) / int(covered.sum())
    if share < CESNET_ACTIVE:
        return None
    dense = share >= CESNET_DENSE
    channels = []
    for column in frame.columns:
        if column == "id_time" or not (dense or column in CESNET_COUNTS):
            continue
        x = np.full(n, np.nan, dtype=np.float32)
        if column in CESNET_COUNTS:
            x[covered] = 0
        x[at[ok]] = frame[column].to_numpy(np.float32)[ok]
        channels.append((column, x, "", ""))
    calendar = np.where(covered, off, np.nan).astype(np.float32)
    return {"id": name, "start": start, "channels": channels + [("day_off", calendar, "", "known")]}


def _cesnet_files(path: Path, folder: str):
    import tarfile
    import pandas as pd
    with tarfile.open(path) as t:
        for member in t:
            if member.isfile() and f"/{folder}/" in member.name and member.name.endswith(".csv"):
                yield Path(member.name).stem, pd.read_csv(t.extractfile(member))


def cesnet_more(raw: Path, out: Path) -> None:
    """CESNET-TimeSeries24: traffic of 548 subnets and 1,000 addresses, 10 minutes and hourly, with days off.

    Czech research network, 40 weeks from October 2023. One step is 10 minutes or an hour
    (the source's own aggregates). A subnet or an address is one item: flows, packets, bytes,
    destinations, ratios, durations (no role), and the weekends and holidays of the source's
    calendar (known in advance)."""
    import io
    import tarfile
    import pandas as pd
    plan = [(f"cesnet_{part}_{freq}", archive, label, folder, clock, freq, step)
            for part, archive, label in CESNET_PARTS for folder, clock, freq, step in CESNET_RATES]
    plan = [p for p in plan if not done(out, p[0])]
    if not plan:
        return
    file = lambda name: fetch(CESNET.format(name), raw / "cesnet24" / name, timeout=1800)
    days = pd.read_csv(file("weekends_and_holidays.csv"))["Date"].tolist()
    with tarfile.open(file("times.tar.gz")) as t:
        clocks = {Path(m.name).name: pd.read_csv(io.BytesIO(t.extractfile(m).read())) for m in t if m.isfile()}
    for subset, archive, label, folder, clock, freq, step in plan:
        start, position = cesnet_clock(clocks[clock], step)
        off = cesnet_days_off(start, int(position.max()) + 1, step, days)
        items = (cesnet_item(f"{label}_{name}", frame, position, start, off)
                 for name, frame in _cesnet_files(file(archive), folder))
        emit(out, subset, (it for it in items if it is not None), freq, "cloud computing", "CC-BY-4.0",
             "https://zenodo.org/records/13382427")


# ---------------------------------------------------------------- M-Lab: internet speed tests
MLAB = "https://statistics.measurementlab.net/"
MLAB_REGIONS = 300
# (field of the record, channel, unit), for the downloads then the uploads.
MLAB_FIELDS = tuple((f"{short}{field}" if field.startswith("_") else f"{way}_{field}", f"{way}_{name}", unit)
                    for way, short in (("download", "dl"), ("upload", "ul"))
                    for field, name, unit in (("MED", "median", "Mbit/s"), ("Q25", "q25", "Mbit/s"),
                                              ("Q75", "q75", "Mbit/s"), ("AVG", "mean", "Mbit/s"),
                                              ("_LOG_AVG_rnd1", "log_mean", "Mbit/s"),
                                              ("minRTT_MED", "min_rtt", "ms"), ("_samples_day", "tests", "")))


def mlab_list(prefix: str) -> list:
    """The folders directly under a prefix of the statistics bucket, all pages."""
    import urllib.parse
    found, marker = [], None
    while True:
        url = f"{MLAB}?delimiter=/&prefix={urllib.parse.quote(prefix)}"
        if marker:
            url += "&marker=" + urllib.parse.quote(marker)
        page = get(url).decode()
        found += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", page)
        more = re.search(r"<NextMarker>([^<]+)</NextMarker>", page)
        if not more:
            return found
        marker = more.group(1)


def mlab_split(folders, place: str):
    """The folders of a place -> (its years, the places inside it). `asn/` (the same
    statistics per network operator) is left aside."""
    names = [(f, f[len(place):].strip("/")) for f in sorted(folders) if f.startswith(place)]
    years = [n for _, n in names if re.fullmatch(r"\d{4}", n)]
    inside = [f for f, n in names if n != "asn" and not re.fullmatch(r"\d{4}", n)]
    return years, inside


def mlab_item(place: str, records):
    """The records of one place (one per day and histogram bucket, the statistics of the day
    repeated on each) -> one item on a daily axis from its first to its last day.

        {"bucket_max":1.778,"bucket_min":0,"continent_code":"EU","country_code":"FR","date":"2023-01-01",
         "dl_LOG_AVG_rnd1":40.434,"dl_samples_day":22042,"download_MED":43.356,"download_Q25":10.886, ...}
    """
    days = {}
    for record in records:
        days.setdefault(record["date"], record)
    if not days:
        return None
    dates = sorted(days)
    at = (np.array(dates, dtype="datetime64[D]") - np.datetime64(dates[0], "D")).astype(np.int64)
    channels = []
    for field, name, unit in MLAB_FIELDS:
        x = np.full(int(at[-1]) + 1, np.nan, dtype=np.float32)
        x[at] = [np.nan if days[d].get(field) is None else days[d][field] for d in dates]
        channels.append((name, x, unit, ""))
    return {"id": place.strip("/").split("/", 1)[-1], "start": seconds(dates[0]), "channels": channels}


def mlab(raw: Path, out: Path) -> None:
    """M-Lab: daily statistics of internet speed tests per continent, country and 300 regions, 2020 to 2024-03.

    One step is a day. A place is one item: median, quartiles and means of the download and
    upload speeds, latency, number of tests (NDT measurements)."""
    if done(out, "mlab_ndt_D"):
        return
    import json
    import urllib.parse
    places, regions = {}, []
    for continent in mlab_split(mlab_list("v0/"), "v0/")[1]:
        places[continent], countries = mlab_split(mlab_list(continent), continent)
        for country in countries:
            places[country], inside = mlab_split(mlab_list(country), country)
            regions += inside
    regions = sorted(regions)
    rng = np.random.default_rng(SEED)
    for i in sorted(rng.choice(len(regions), min(MLAB_REGIONS, len(regions)), replace=False)):
        places[regions[i]] = mlab_split(mlab_list(regions[i]), regions[i])[0]
    jobs = [(place, year) for place in sorted(places) for year in places[place]]
    paths = fetch_all([(f"{MLAB}{urllib.parse.quote(place)}{year}/histogram_daily_stats.json",
                        raw / "mlab" / place / f"{year}.json") for place, year in jobs], "mlab", workers=8)
    files = {}
    for (place, _), path in zip(jobs, paths):
        if path is not None:
            files.setdefault(place, []).append(path)
    items = (mlab_item(place, [r for path in files[place] for r in json.loads(path.read_bytes())])
             for place in sorted(files))
    emit(out, "mlab_ndt_D", (it for it in items if it is not None), "D", "web", "CC0-1.0",
         "https://github.com/m-lab/stats-pipeline")


# ---------------------------------------------------------------- Tor Metrics
TOR = "https://metrics.torproject.org/"
TOR_SPAN = "start=2007-01-01&end=2026-10-31"
TOR_USERS = ("userstats-relay-country", "userstats-bridge-country")
# (table, its key columns, its value columns): one item per combination of keys.
TOR_TABLES = (
    ("networksize", (), ("relays", "bridges")),
    ("relayflags", ("flag",), ("relays",)),
    ("versions", ("version",), ("relays",)),
    ("platforms", (), ("bsd", "linux", "macos", "other", "windows")),
    ("relays-ipv6", (), ("total", "announced", "reachable", "exiting")),
    ("bridges-ipv6", (), ("total", "announced")),
    ("bandwidth-flags", ("have_guard_flag", "have_exit_flag"), ("advbw", "bwhist")),
    ("dirbytes", (), ("dirread", "dirwrite", "dirauthread", "dirauthwrite")),
    ("advbwdist-perc", ("p",), ("all", "exits")),
    ("advbwdist-relay", ("n",), ("all", "exits")),
    ("userstats-bridge-transport", ("transport",), ("users",)),
    ("userstats-bridge-version", ("version",), ("users",)),
    ("torperf", ("filesize", "source", "server"), ("q1", "md", "q3")),
    ("torperf-failures", ("source", "server"), ("timeouts", "failures")),
    ("onionperf-buildtimes", ("source", "position"), ("q1", "md", "q3")),
    ("onionperf-latencies", ("source", "server"), ("low", "q1", "md", "q3", "high")),
    ("onionperf-throughput", ("source", "server"), ("low", "q1", "md", "q3", "high")),
    ("connbidirect", ("direction",), ("q1", "md", "q3")),
    ("hidserv-dir-onions-seen", (), ("onions",)),
    ("hidserv-rend-relayed-cells", (), ("relayed",)),
    ("hidserv-dir-v3-onions-seen", (), ("onions",)),
    ("hidserv-rend-v3-relayed-cells", (), ("relayed",)),
    ("webstats-tb", (), ("initial_downloads", "signature_downloads", "update_pings", "update_requests")),
    ("webstats-tb-platform", ("platform",), ("initial_downloads", "update_pings")),
    ("webstats-tb-locale", ("locale",), ("initial_downloads", "update_pings")),
    ("webstats-tm", (), ("initial_downloads", "update_pings")),
    ("totalcw", ("nickname",), ("totalcw",)),
)


def long_items(frame, keys, values, prefix: str):
    """A tidy table (a `date` column, key columns, value columns) -> one item per combination
    of keys, on a daily axis from its first to its last date; an empty key reads "all".

        date,country,users,lower,upper,frac
        2024-01-01,ae,4981,2718,7445,72
    """
    import pandas as pd
    day = secs(pd.to_datetime(frame["date"], format="%Y-%m-%d")) // 86400
    numbers = {v: pd.to_numeric(frame[v], errors="coerce").to_numpy(np.float32) for v in values}
    label = np.full(len(frame), prefix)
    for k in keys:
        text = np.where(frame[k].isna().to_numpy(), "all", frame[k].to_numpy(dtype=object)).astype(str)
        label = np.char.add(np.char.add(label, ":"), np.where(text == "", "all", text))
    order = np.lexsort((day, label))
    label, day = label[order], day[order]
    bounds = np.flatnonzero(label[1:] != label[:-1]) + 1
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(label)]])):
        at = day[lo:hi] - day[lo]
        channels = []
        for v in values:
            x = np.full(int(at[-1]) + 1, np.nan, dtype=np.float32)
            x[at] = numbers[v][order[lo:hi]]
            channels.append((v, x, "", ""))
        yield {"id": str(label[lo]), "start": int(day[lo]) * 86400, "channels": channels}


def tor_users(relay, bridge):
    """Estimated daily users per country, those who connect directly and those who come
    through bridges, as the two channels of the country's item."""
    direct = relay[["date", "country", "users"]].rename(columns={"users": "relay_users"})
    bridged = bridge[["date", "country", "users"]].rename(columns={"users": "bridge_users"})
    both = direct.assign(country=direct["country"].fillna("all")).merge(
        bridged.assign(country=bridged["country"].fillna("all")), on=["date", "country"], how="outer")
    if not (both["relay_users"].notna() & both["bridge_users"].notna()).any():
        raise ValueError("tor_metrics: no country and day has both kinds of users")
    yield from long_items(both, ("country",), ("relay_users", "bridge_users"), "users")


def tor_metrics(raw: Path, out: Path) -> None:
    """Tor Metrics: daily users per country and state of the network since 2007.

    One step is a day. tor_users_D: a country is one item (users connecting directly, users
    of bridges). tor_network_D: relays, bandwidth, performance, software, downloads."""
    if done(out, "tor_users_D") and done(out, "tor_network_D"):
        return
    import pandas as pd
    names = list(TOR_USERS) + [t for t, _, _ in TOR_TABLES]
    paths = dict(zip(names, fetch_all([(f"{TOR}{n}.csv?{TOR_SPAN}", raw / "tor" / f"{n}.csv") for n in names],
                                      "tor_metrics")))
    # "na" is Namibia and "NA" a locale: only the empty field is missing.
    table = lambda n: pd.read_csv(paths[n], comment="#", keep_default_na=False, na_values=[""], low_memory=False)
    origin = "https://metrics.torproject.org/stats.html"
    if not done(out, "tor_users_D"):
        if None in (paths[TOR_USERS[0]], paths[TOR_USERS[1]]):
            raise IOError("tor_metrics: a table of users did not come")
        emit(out, "tor_users_D", tor_users(table(TOR_USERS[0]), table(TOR_USERS[1])), "D", "web", "CC0-1.0", origin)
    if not done(out, "tor_network_D"):
        items = (it for name, keys, values in TOR_TABLES if paths[name] is not None
                 for it in long_items(table(name), keys, values, name))
        emit(out, "tor_network_D", items, "D", "web", "CC0-1.0", origin)


# ---------------------------------------------------------------- Steam: players and prices
STEAM = "https://data.mendeley.com/public-files/datasets/ycy3sy3vj2/files/{}/file_downloaded"
STEAM_FILES = {"PlayerCountHistoryPart1.zip": "c78f8614-23c8-4433-a3ec-7fea1353c15c",      # 5 minutes, 1,000 games
               "PlayerCountHistoryPart2.zip": "771a7ac5-5241-4187-ba33-7c88f32b09f2",      # hourly, 1,000 more
               "PriceHistory.zip": "a4e5ea6b-a464-43c9-adae-0751129eab9d"}                 # daily, the paid ones


def steam_players(frame, step: int):
    """Player counts of one game -> (seconds of the first step, counts on a regular grid of
    `step` seconds, UTC). A reading is put on the step it falls in; of two readings in one
    step the later one stays, and an empty reading replaces nothing.

        Time,Playercount
        2017-12-14 00:05,8726
    """
    import pandas as pd
    when = secs(pd.to_datetime(frame["Time"], format="%Y-%m-%d %H:%M"))
    counts = pd.to_numeric(frame["Playercount"], errors="coerce").to_numpy(np.float32)
    first = int(when.min()) // step * step
    order = np.argsort(when, kind="stable")
    order = order[np.isfinite(counts[order])]
    grid = np.full(int((when.max() - first) // step) + 1, np.nan, dtype=np.float32)
    grid[(when[order] - first) // step] = counts[order]
    return first, grid


def steam_hourly(start: int, players: np.ndarray):
    """5-minute counts -> (seconds of the first hour, mean count of each hour)."""
    lead = start % 3600 // 300
    padded = np.concatenate([np.full(lead, np.nan, dtype=np.float32), players,
                             np.full(-(lead + len(players)) % 12, np.nan, dtype=np.float32)])
    return start - lead * 300, block_mean(padded, 12)


def steam_item(app: str, start: int, players: np.ndarray, step: int, price=None, role: str = "target"):
    """One game -> an item: its players and, when it has a price history, the price and the
    discount of each day (sales are announced: known in advance) repeated over the steps of
    that UTC day. A price history that meets no step of the players is an error.

        Date,Initialprice,Finalprice,Discount
        2019-04-07,19.99,9.99,50
    """
    channels = [("players", players, "", role)]
    if price is not None and len(price):
        import pandas as pd
        day = secs(pd.to_datetime(price["Date"], format="%Y-%m-%d"))
        order = np.argsort(day, kind="stable")
        day = day[order]
        of_step = (start + step * np.arange(len(players), dtype=np.int64)) // 86400 * 86400
        at = np.minimum(np.searchsorted(day, of_step), len(day) - 1)
        hit = day[at] == of_step
        if not hit.any():
            raise ValueError(f"steam {app}: the price history meets no day of the players")
        for column, name, unit in (("Finalprice", "price", "USD"), ("Discount", "discount", "%")):
            values = pd.to_numeric(price[column], errors="coerce").to_numpy(np.float32)[order]
            channels.append((name, np.where(hit, values[at], np.nan).astype(np.float32), unit, "known"))
    return {"id": f"app_{app}", "start": start, "channels": channels}


def steam(raw: Path, out: Path) -> None:
    """Steam: concurrent players of 2,000 games, 5 minutes and hourly, with daily price and discount.

    December 2017 to August 2020. steam_players_5T: the 1,000 most played games, one step is
    5 minutes. steam_H: all 2,000, one step is an hour (the hourly mean of the 5-minute
    counts for the first 1,000), with the price and discount of the paid ones as drivers
    known in advance."""
    if done(out, "steam_players_5T") and done(out, "steam_H"):
        return
    import io
    import zipfile
    import pandas as pd
    paths = {name: fetch(STEAM.format(key), raw / "steam" / name, timeout=1800) for name, key in STEAM_FILES.items()}

    def members(name):
        with zipfile.ZipFile(paths[name]) as z:
            for member in sorted(n for n in z.namelist() if n.endswith(".csv")):
                yield Path(member).stem, pd.read_csv(io.BytesIO(z.read(member)))

    licence, origin = "CC-BY-4.0", "https://data.mendeley.com/datasets/ycy3sy3vj2/1"
    if not done(out, "steam_players_5T"):
        items = (steam_item(app, *steam_players(frame, 300), 300, role="")
                 for app, frame in members("PlayerCountHistoryPart1.zip"))
        emit(out, "steam_players_5T", items, "5T", "web", licence, origin)
    if not done(out, "steam_H"):
        prices = dict(members("PriceHistory.zip"))

        def hourly():
            for app, frame in members("PlayerCountHistoryPart1.zip"):
                yield steam_item(app, *steam_hourly(*steam_players(frame, 300)), 3600, prices.get(app))
            for app, frame in members("PlayerCountHistoryPart2.zip"):
                yield steam_item(app, *steam_players(frame, 3600), 3600, prices.get(app))

        emit(out, "steam_H", hourly(), "H", "web", licence, origin)


# ---------------------------------------------------------------- BOOM
BOOM = "Datadog/BOOM"
BOOM_STEP = {"10S": 10, "T": 60, "5T": 300, "30T": 1800, "H": 3600, "D": 86400}
# The BOOM datasets fev-bench evaluates on (its boomlet tasks): never read.
BOOM_HELD = frozenset((285, 619, 772, 963, 1062, 1209, 1225, 1230, 1282, 1487, 1631, 1676, 1855, 1975, 2187))
# Datasets with a row that moves like a row of a held one over their common dates, whatever the cadence (a
# copy, an average of it, its finer source): never read either. docs/DATA_d.md gives the measure.
BOOM_TWINS = frozenset((
    1, 10, 19, 21, 28, 90, 94, 95, 96, 97, 99, 137, 138, 140, 326, 328, 347, 372, 378, 399, 411, 493, 513,
    535, 574, 618, 620, 621, 763, 764, 767, 768, 769, 770, 773, 808, 809, 921, 967, 968, 969, 1058, 1064,
    1130, 1156, 1162, 1192, 1195, 1215, 1217, 1226, 1283, 1299, 1312, 1323, 1336, 1410, 1468, 1564, 1613,
    1619, 1620, 1621, 1622, 1629, 1677, 1678, 1679, 1718, 1719, 1720, 1721, 1722, 1724, 1731, 1733, 1749,
    1788, 1828, 1830, 1833, 1834, 1853, 1854, 1901, 1902, 1904, 1907, 1909, 1970, 1978, 1981, 2015, 2023,
    2025, 2054, 2068, 2177, 2178, 2179, 2182, 2183, 2184, 2185, 2186, 2188, 2200, 2213, 2214, 2269, 2294,
    2305, 2309, 2332, 2529, 2531, 2532, 2533, 2534, 2535, 2536, 2541, 2542, 2543, 2546, 2548, 2566, 2589,
    2590, 2592, 2595, 2596, 2636, 2654, 2665, 2762, 2777, 2796, 2800, 2802, 2803, 2804, 2805, 2806))
# The dates of fev-bench's test windows on the held datasets (seconds since 1970, 82.5 days in six
# periods): no value dated in them is kept from any dataset.
BOOM_TEST = ((1718111100, 1718183100), (1719094140, 1719166140), (1720387500, 1722115500), (1725975420, 1726047420), (1730217900, 1731945900), (1732579200, 1736035200))


def boom_names(taxonomy) -> dict:
    """Cadence -> the datasets collected (`ds-<number>-<cadence>`), by number: all but the held ones and
    their twins."""
    out = {}
    for name in sorted(taxonomy, key=lambda n: int(n.split("-")[1])):
        _, number, freq = name.split("-")
        if int(number) not in BOOM_HELD | BOOM_TWINS:
            out.setdefault(freq, []).append(name)
    return out


def boom_stretches(start: int, step: int, n: int) -> list:
    """The stretches [first, end) of an axis of n steps from `start` dated outside BOOM_TEST, a step
    either side (a value stands for the step before its date or the step after)."""
    when = start + step * np.arange(n, dtype=np.int64)
    keep = np.ones(n, bool)
    for lo, hi in BOOM_TEST:
        keep &= (when + step <= lo) | (when - step >= hi)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def boom_items(name: str, start, target, kind: str):
    """A BOOM dataset (the series of one metric query, [T] or [V, T] on one axis) -> an item per stretch
    of its dates outside BOOM_TEST, a row per series, named by the kind of metric its taxonomy gives.
    No role is declared."""
    rows = np.atleast_2d(np.asarray(target, dtype=np.float32))
    if rows.ndim != 2:
        raise ValueError(f"{name}: a target of {rows.ndim} dimensions")
    first, step = seconds(start), BOOM_STEP[name.split("-")[-1]]
    for lo, hi in boom_stretches(first, step, rows.shape[1]):
        yield {"id": f"{name}/{lo}", "start": first + lo * step,
               "channels": [(kind, row[lo:hi], "", "") for row in rows]}


def boom(raw: Path, out: Path) -> None:
    """Observability metrics of Datadog's pre-production systems (BOOM), a subset per cadence."""
    import json
    import pyarrow as pa
    taxonomy = json.loads(hub(BOOM, "dataset_taxonomy.json", raw).read_text())

    def items(names):
        for name in names:
            table = pa.ipc.open_stream(str(hub(BOOM, f"{name}/data-00000-of-00001.arrow", raw))).read_all()
            for row in table.to_pylist():
                yield from boom_items(name, row["start"], row["target"], "+".join(taxonomy[name]["type"]))

    for freq, names in boom_names(taxonomy).items():
        if not done(out, f"boom_{freq}"):
            emit(out, f"boom_{freq}", items(names), freq, "cloud computing", "Apache-2.0",
                 "https://huggingface.co/datasets/Datadog/BOOM")

FETCHERS = {f.__name__: f for f in (wikipedia_dumps, wiki_daily_100k, azure_vm_2019, ushcn, nrel_solar, cesnet_more,
                                    mlab, tor_metrics, steam, boom)}
