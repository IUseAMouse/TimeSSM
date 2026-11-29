"""
Collectors of the fourth batch, first group: retail with its drivers, application traffic,
simulated building loads with the weather of their county. Licences and transformations:
docs/DATA_d.md.
"""

from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, hub, seconds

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
        table = pq.read_table(path)
        names, codes = np.unique(table.column("item_id").to_numpy(), return_inverse=True)
        stamp = table.column("date_time")
        if not str(stamp.type).startswith("timestamp"):
            stamp = pc.strptime(stamp, format="%Y-%m-%d %H:%M:%S", unit="s")
        when = pc.cast(pc.cast(stamp, "timestamp[s]"), "int64").to_numpy()
        cols = [c for c in table.column_names if c.startswith("ind_")]
        values = np.stack([table.column(c).to_numpy().astype(np.float32) for c in cols], axis=1)
        emit_items(out, subset, quito_items(codes, names, when, values, step),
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
        page = get(url).decode()
        prefixes += [x for x in re.findall(r"<Prefix>([^<]+)</Prefix>", page) if x != prefix]
        keys += re.findall(r"<Key>([^<]+)</Key>", page)
        more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", page)
        if not more:
            return prefixes, keys
        token = more.group(1)


# Hours by which the load's departures follow the temperature's once both are on one clock,
# median over the zones (measured on 2026-11-29: 500 zones of the commercial stock, 59 of the
# residential one). A stock that leaves this window by more than CLOCK_SLACK is not written.
RESPONSE_LAG = {"comstock_amy2018": -0.25, "resstock_amy2018": -1.0}
CLOCK_SLACK = 0.6


def county_clock() -> dict:
    """County (G, state code, 0, county code, 0) -> hours its standard time is behind Eastern
    standard time: scripts/us_county_clock.csv, written by make_county_clock.py."""
    import csv
    with open(Path(__file__).with_name("us_county_clock.csv")) as f:
        return {r["county"]: int(r["hours_behind_eastern"]) for r in csv.DictReader(f)}


def on_one_clock(stock: str, puma: str, load, weather, behind: int):
    """The load table of a zone (a timestamp column and one column per building) and the
    weather table of its county -> both on the load's clock, the load sorted in time.

    The holder keeps the loads in Eastern standard time for the whole country, each row
    stamped with the start of its hour, and the weather in the local standard time of the
    county, each row stamped with the end of its hour ("Weather timestamps are local standard
    time. Convert before joining weather to results.", README of the end-use load profiles).
    `behind` is the hours the county's standard time is behind Eastern: the weather row
    stamped s is the weather of the load row stamped s + behind - 1 hours. Joined stamp for
    stamp, a building of the Pacific coast would be given the weather of two hours later."""
    import pandas as pd
    # Both clocks as naive seconds, whatever each file stores (a Parquet timestamp, a CSV
    # string): a join across two resolutions or a stray time zone finds nothing, and the
    # weather would then be dropped as empty channels without a word.
    clock = lambda col: pd.to_datetime(col).dt.tz_localize(None).astype("datetime64[s]")
    load = load.assign(timestamp=clock(load["timestamp"])).sort_values("timestamp").set_index("timestamp")
    weather = weather.assign(date_time=clock(weather["date_time"]) + pd.Timedelta(hours=behind - 1))
    weather = weather.set_index("date_time")
    weather = weather[~weather.index.duplicated()].reindex(load.index)
    found = float(weather[WEATHER[0][0]].notna().mean())
    if found < 0.9:
        raise ValueError(f"{stock} {puma}: the weather table covers {found:.0%} of the load's hours")
    return load, weather


def response_lag(load, temperature, reach: int = 8) -> float:
    """Hours L in [-reach, reach] at which load[t] goes best with temperature[t + L], June to
    September, both hourly series on one index. Each is first taken against its own mean of
    the (month, hour, weekend) cell: what a schedule repeats is gone, what the weather did is
    left. Negative: the load follows the temperature. A parabola through the three
    correlations around the best one gives the fraction of an hour."""
    import pandas as pd
    summer = (load.index.month >= 6) & (load.index.month <= 9)
    cell = lambda v: v - v.groupby([v.index.month, v.index.hour, v.index.day_of_week >= 5]).transform("mean")
    y = cell(load[summer].astype(np.float64)).to_numpy()
    lags = np.arange(-reach, reach + 1)
    corr = []
    for lag in lags:
        x = pd.Series(temperature.reindex(load.index[summer] + pd.Timedelta(hours=int(lag))).to_numpy(np.float64),
                      index=load.index[summer])
        x = cell(x).to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        corr.append(np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 48 else np.nan)
    corr = np.array(corr)
    if not np.isfinite(corr).any():
        return float("nan")
    i = int(np.nanargmax(corr))
    peak = float(lags[i])
    if 0 < i < len(lags) - 1 and np.isfinite(corr[i - 1]) and np.isfinite(corr[i + 1]):
        a, b, c = corr[i - 1], corr[i], corr[i + 1]
        if a - 2 * b + c < 0:
            peak += float(0.5 * (a - c) / (a - 2 * b + c))
    return peak


def clock_verdict(stock: str, lags, behind) -> str:
    """One line on the clocks of a stock from the response lag of each of its zones, or an
    error: the median must sit where it was measured, and the zones three hours behind
    Eastern must not answer their weather at another lag than the Eastern ones (a conversion
    left out, or made the wrong way, shows there whatever the buildings are)."""
    lags, behind = np.asarray(lags, dtype=np.float64), np.asarray(behind)
    ok = np.isfinite(lags)
    if ok.sum() < 5:
        return f"{stock}: {int(ok.sum())} zones with a response lag, clocks not checked"
    median = float(np.median(lags[ok]))
    if abs(median - RESPONSE_LAG[stock]) > CLOCK_SLACK:
        raise ValueError(f"{stock}: the load answers the temperature at {median:+.2f} h (median of "
                         f"{int(ok.sum())} zones), {RESPONSE_LAG[stock]:+.2f} h expected: the load and "
                         "the weather are not on one clock")
    east, west = lags[ok & (behind == 0)], lags[ok & (behind >= 2)]
    said = f"{stock}: the load answers the temperature at {median:+.2f} h (median of {int(ok.sum())} zones)"
    if len(east) >= 5 and len(west) >= 5:
        gap = float(np.median(west) - np.median(east))
        if abs(gap) > CLOCK_SLACK:
            raise ValueError(f"{stock}: zones two hours or more behind Eastern answer their weather "
                             f"{gap:+.2f} h away from the Eastern ones: the time zones are not converted")
        said += f", {gap:+.2f} h apart between the West and the East"
    return said


def building_items(stock: str, puma: str, load, weather, rng):
    """The tables of a zone on one clock (on_one_clock) -> items: the load of a building and
    the weather it was simulated under, hour by hour."""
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
    lookup = pd.read_csv(io.BytesIO(get(OEDI + BUILDINGS + "metadata/puma_county_lookup_weather_only.csv")))
    county = dict(zip(lookup.iloc[:, 0], lookup.iloc[:, 1]))
    behind = county_clock()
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
            lags, hours = [], []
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
                    fetch(OEDI + files[0], lpath)
                if not wpath.exists():
                    fetch(f"{OEDI}{base}weather/{county[puma]}.csv", wpath)
                load, weather = on_one_clock(stock, puma, pd.read_parquet(lpath), pd.read_csv(wpath),
                                             behind[county[puma]])
                lags.append(response_lag(load.mean(axis=1), weather[WEATHER[0][0]]))
                hours.append(behind[county[puma]])
                yield from building_items(stock, puma, load, weather, rng)
            # Said and checked before the subset is written: an error here leaves nothing behind.
            print(f"{subset}: {len(lags)} zones of {len(chosen)} drawn", flush=True)
            if len(lags) < 0.8 * len(chosen):
                raise RuntimeError(f"{subset}: {len(chosen) - len(lags)} zones of {len(chosen)} have no "
                                   "county in the lookup or no load table")
            print(clock_verdict(stock, lags, hours), flush=True)

        emit_items(out, subset, items(), "H", "buildings", "CC-BY-4.0", "https://data.openei.org/submissions/5859")


FETCHERS = {f.__name__: f for f in (freshretail, quito, buildings_weather)}
