"""
External sources, fourth batch: sources whose series come in items with a known structure
(a site, a plant, a catchment: its target and what drives it), kept as such.

    python scripts/fetch_sources_d.py --raw /workspace/data/raw_d2 --out /workspace/data/ext_d
    python scripts/fetch_sources_d.py caravan fluxnet --raw ... --out ...

The conventions of fetch_sources_b.py (a finished subset is left alone, downloads are whole
or absent and cached under --raw, a source that fails prints FAILED and the others go on),
plus one: every subset is written with its identity file (timessm.sidecar), so that the
series of one item are found again as the variates of a multivariate item, each with its
name, its unit, and its role when the source makes it plain (what one forecasts there, what
is known in advance, what is measured alongside). Licences, origins and transformations:
docs/DATA_d.md.
"""

import argparse
import fcntl
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fetch_sources_b as fb  # noqa: E402
from timessm import sidecar  # noqa: E402

MIN_OBS = fb.MIN_OBS


def emit_items(out: Path, subset: str, items: Iterable[dict], freq: str, domain: str,
               license_: str, origin: str) -> Optional[dict]:
    """Write a subset whose series come in items.

    An item is {"id": str, "start": seconds since 1970 of its first step or None,
    "channels": [(name, values [T], unit, role), ...]}, all its channels on one regular time
    axis of T steps. Each channel is stored as a univariate series cut to its first and last
    observed point (holes stay NaN); a constant channel or one with fewer than 16
    observations is dropped; the identity file says where each stored series sits in its
    item. Roles are those of timessm.sidecar.ROLES."""
    values, lengths = [], []
    side = {k: [] for k in ("items", "start", "freq", "width", "item", "channel", "shift",
                            "name", "unit", "role")}
    for it in items:
        index = len(side["items"])
        kept = 0
        for c, (name, x, unit, role) in enumerate(it["channels"]):
            x = np.asarray(x, dtype=np.float32)
            x = np.where(np.isfinite(x), x, np.nan)
            seen = np.flatnonzero(np.isfinite(x))
            if len(seen) < MIN_OBS or np.nanstd(x) == 0:
                continue
            lo, hi = int(seen[0]), int(seen[-1]) + 1
            values.append(x[lo:hi])
            lengths.append(hi - lo)
            for key, v in (("item", index), ("channel", c), ("shift", lo), ("name", str(name)),
                           ("unit", str(unit or "")), ("role", str(role or ""))):
                side[key].append(v)
            kept += 1
        if kept:
            side["items"].append(str(it["id"]))
            side["start"].append(sidecar.NO_DATE if it.get("start") is None else int(it["start"]))
            side["freq"].append(freq)
            side["width"].append(len(it["channels"]))
        # an item with nothing kept is not listed: `index` is reused by the next one
    if not values:
        print(f"{subset}: nothing kept", flush=True)
        return None
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{subset}.values.npy", np.concatenate(values))
    np.save(out / f"{subset}.offsets.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    sidecar.save(out, subset, **side)
    roles = sorted({(n, r) for n, r in zip(side["name"], side["role"])})
    entry = {"subset": subset, "n_series": len(values), "n_obs": int(sum(lengths)), "freq": freq,
             "median_length": int(np.median(lengths)), "n_items": len(side["items"]),
             "channels": {n: r for n, r in roles} if len(roles) <= 64 else len(roles),
             "domain": domain, "license": license_, "origin": origin}
    path = out / "manifest.json"
    with (out / ".lock").open("w") as lock:        # several fetchers run at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest[subset] = entry
        path.write_text(json.dumps(manifest, indent=1))
    print(entry, flush=True)
    return entry


def done(out: Path, subset: str) -> bool:
    return (out / f"{subset}.offsets.npy").exists()


def hub(repo: str, path: str, raw: Path) -> Path:
    """A file of a public Hugging Face dataset repository, cached under raw/<repo>/."""
    target = raw / repo.replace("/", "__") / path
    if not (target.exists() and target.stat().st_size > 0):
        fb.download(f"https://huggingface.co/datasets/{repo}/resolve/main/{path}", target, timeout=1800)
    return target


def seconds(stamp) -> int:
    import pandas as pd
    return int(pd.Timestamp(stamp).value // 1_000_000_000)


# ---------------------------------------------------------------- retail with its drivers
FRESH_DAILY = (("discount", "discount", "", "known"), ("holiday_flag", "holiday", "", "known"),
               ("activity_flag", "promotion", "", "known"), ("precpt", "precipitation", "", "known"),
               ("avg_temperature", "temperature", "degC", "known"),
               ("avg_humidity", "humidity", "%", "known"), ("avg_wind_level", "wind_level", "", "known"))


def fresh_items(frame):
    """FreshRetailNet rows (one per store, product and day, with 24 hourly values) -> items of
    one store-product pair on an hourly axis: sales, the stock status of each hour, and the
    daily columns repeated over their day. A missing day leaves a hole in every channel."""
    import pandas as pd
    frame = frame.assign(day=pd.to_datetime(frame["dt"])).sort_values(["store_id", "product_id", "day"])
    for (store, product), g in frame.groupby(["store_id", "product_id"], sort=False):
        first = g["day"].iloc[0]
        at = ((g["day"] - first).dt.days.to_numpy()).astype(np.int64)
        n = int(at[-1]) + 1
        hourly = lambda col: _on_days(np.stack(g[col].to_numpy()).astype(np.float32), at, n)
        channels = [("sales", hourly("hours_sale"), "", "target"),
                    ("stock_status", hourly("hours_stock_status"), "", "past")]
        for col, name, unit, role in FRESH_DAILY:
            daily = np.repeat(g[col].to_numpy(np.float32)[:, None], 24, axis=1)
            channels.append((name, _on_days(daily, at, n), unit, role))
        yield {"id": f"store{store}_product{product}", "start": seconds(first), "channels": channels}


def _on_days(rows: np.ndarray, at: np.ndarray, n: int) -> np.ndarray:
    """rows [d, 24] of the days `at` -> one hourly series of n days, NaN on the missing days."""
    grid = np.full((n, rows.shape[1]), np.nan, dtype=np.float32)
    grid[at] = rows
    return grid.reshape(-1)


def freshretail(raw: Path, out: Path) -> None:
    """Hourly sales of 50,000 store-product pairs of a fresh-food retailer over 90 days, with
    discount, promotion and holiday flags, the day's weather and the stock status."""
    if done(out, "freshretail_H"):
        return
    import pandas as pd
    frame = pd.read_parquet(hub("Dingdong-Inc/FreshRetailNet-50K", "data/train.parquet", raw))
    emit_items(out, "freshretail_H", fresh_items(frame), "H", "retail", "CC-BY-4.0",
               "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K")


# ---------------------------------------------------------------- application traffic
def quito_items(codes: np.ndarray, names, when: np.ndarray, values: np.ndarray, step: int):
    """Long rows (item code, time in seconds, 5 values) -> items on a regular grid of `step`
    seconds, from the first to the last row of each item."""
    order = np.lexsort((when, codes))
    codes, when, values = codes[order], when[order], values[order]
    bounds = np.flatnonzero(np.diff(codes)) + 1
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(codes)]])):
        t = when[lo:hi]
        at = (t - t[0]) // step
        grid = np.full((int(at[-1]) + 1, values.shape[1]), np.nan, dtype=np.float32)
        grid[at] = values[lo:hi]
        yield {"id": str(names[codes[lo]]), "start": int(t[0]),
               "channels": [(f"ind_{j + 1}", grid[:, j], "", "") for j in range(values.shape[1])]}


def quito(raw: Path, out: Path) -> None:
    """Five anonymised traffic indicators of each of some 35,000 applications of a payment
    platform: hourly over 21 months, and every 10 minutes over 6 weeks."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    for subset, part, step in (("quito_H", "pretrain_hour", 3600), ("quito_10T", "pretrain_min", 600)):
        if done(out, subset):
            continue
        path = hub("hq-bench/quito-corpus", f"v20260315/{part}-00001-of-00001.parquet", raw)
        table = pq.read_table(path, read_dictionary=["item_id"])
        ids = table.column("item_id").combine_chunks()
        stamp = table.column("date_time")
        if not str(stamp.type).startswith("timestamp"):
            stamp = pc.strptime(stamp, format="%Y-%m-%d %H:%M:%S", unit="s")
        when = pc.cast(pc.cast(stamp, "timestamp[s]"), "int64").to_numpy()
        cols = [c for c in table.column_names if c.startswith("ind_")]
        values = np.stack([table.column(c).to_numpy().astype(np.float32) for c in cols], axis=1)
        emit_items(out, subset, quito_items(ids.indices.to_numpy(), ids.dictionary.to_pylist(), when, values, step),
                   "H" if step == 3600 else "10T", "web", "CC-BY-4.0",
                   "https://huggingface.co/datasets/hq-bench/quito-corpus")


# ---------------------------------------------------------------- buildings with their weather
OEDI = "https://oedi-data-lake.s3.amazonaws.com/"
BUILDINGS = "buildings-bench/v2.0.0/BuildingsBench/"
STOCKS = "Buildings-900K/end-use-load-profiles-for-us-building-stock/2021/"
WEATHER = (("Dry Bulb Temperature [°C]", "temperature", "degC"), ("Relative Humidity [%]", "humidity", "%"),
           ("Wind Speed [m/s]", "wind_speed", "m/s"), ("Global Horizontal Radiation [W/m2]", "ghi", "W/m2"))
PUMAS_PER_STOCK, BUILDINGS_PER_PUMA = 500, 16


def bucket_list(prefix: str):
    """(sub-prefixes, keys) directly under a prefix of the public bucket, all pages."""
    import re
    import urllib.parse
    prefixes, keys, token = [], [], None
    while True:
        url = f"{OEDI}?list-type=2&delimiter=/&prefix={urllib.parse.quote(prefix)}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        page = fb.get(url).decode()
        prefixes += [x for x in re.findall(r"<Prefix>([^<]+)</Prefix>", page) if x != prefix]
        keys += re.findall(r"<Key>([^<]+)</Key>", page)
        more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", page)
        if not more:
            return prefixes, keys
        token = more.group(1)


def building_items(stock: str, puma: str, load, weather, rng):
    """One load table of a zone (a timestamp column and one column per building) and the
    weather table of its county -> items: the load of a building and the weather it was
    simulated under, hour by hour."""
    import pandas as pd
    load = load.sort_values("timestamp").set_index("timestamp")
    weather = weather.assign(date_time=pd.to_datetime(weather["date_time"])).set_index("date_time")
    weather = weather[~weather.index.duplicated()].reindex(load.index)
    picks = sorted(rng.choice(len(load.columns), min(BUILDINGS_PER_PUMA, len(load.columns)), replace=False))
    drivers = [(name, weather[col].to_numpy(np.float32), unit, "known") for col, name, unit in WEATHER]
    for j in picks:
        column = load.columns[j]
        yield {"id": f"{stock}_{puma}_{column}", "start": seconds(load.index[0]),
               "channels": [("load", load[column].to_numpy(np.float32), "kWh", "target")] + drivers}


def buildings_weather(raw: Path, out: Path) -> None:
    """Hourly electricity load of simulated US buildings (commercial and residential stock,
    actual weather of 2018) with the temperature, humidity, wind and irradiance of their
    county: 500 zones drawn per stock, 16 buildings per zone."""
    import io
    import pandas as pd
    lookup = pd.read_csv(io.BytesIO(fb.get(OEDI + BUILDINGS + "metadata/puma_county_lookup_weather_only.csv")))
    county = dict(zip(lookup.iloc[:, 0], lookup.iloc[:, 1]))
    for stock in ("comstock_amy2018", "resstock_amy2018"):
        subset = f"buildings_weather_{stock.split('_')[0]}_H"
        if done(out, subset):
            continue
        base = f"{BUILDINGS}{STOCKS}{stock}_release_1/"
        zones = []
        for region in bucket_list(base + "timeseries_individual_buildings/")[0]:
            zones += bucket_list(region + "upgrade=0/")[0]
        zones = sorted(zones)
        rng = np.random.default_rng(20261129)
        chosen = [zones[i] for i in sorted(rng.choice(len(zones), min(PUMAS_PER_STOCK, len(zones)), replace=False))]

        def items():
            for zone in chosen:
                puma = zone.rstrip("/").rsplit("=", 1)[1]
                if puma not in county:
                    continue
                files = [k for k in bucket_list(zone)[1] if k.endswith(".parquet")]
                if not files:
                    continue
                lpath = raw / "buildings" / stock / f"{puma}.parquet"
                wpath = raw / "buildings" / stock / "weather" / f"{county[puma]}.csv"
                if not lpath.exists():
                    fb.download(OEDI + files[0], lpath)
                if not wpath.exists():
                    fb.download(f"{OEDI}{base}weather/{county[puma]}.csv", wpath)
                yield from building_items(stock, puma, pd.read_parquet(lpath), pd.read_csv(wpath), rng)

        emit_items(out, subset, items(), "H", "buildings", "CC-BY-4.0", "https://data.openei.org/submissions/5859")


FETCHERS = {f.__name__: f for f in (freshretail, quito, buildings_weather)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="*", default=list(FETCHERS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    a = ap.parse_args()
    fb.RAW, fb.OUT = a.raw, a.out
    a.raw.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.sources:
        try:
            FETCHERS[name](a.raw, a.out)
        except Exception as e:
            print(f"{name} FAILED: {e!r}", flush=True)


if __name__ == "__main__":
    main()
