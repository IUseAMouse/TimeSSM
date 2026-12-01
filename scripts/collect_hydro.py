"""
Collectors of the fourth batch, water and environment: a target with its physical drivers.
Streamflow with the weather of its basin and the forecast issued for the day (Caravan, CAMELSH),
tower fluxes with radiation and weather (FLUXNET), water level with the astronomical tide
(NOAA CO-OPS), irradiance with the sun's position (SURFRAD, SOLRAD, GML baseline), river flow,
level and groundwater with the nearest rain gauge (Environment Agency), snow and soil water with
precipitation (SNOTEL, SCAN, USCRN), waves with the sea surface temperature (CDIP). Licences and
transformations: docs/DATA_d.md.

Left out of every source that could carry them: the gauges of the Saugeen river basin
(`saugeen`), which a test benchmark holds.
"""

import io
import json
import lzma
import re
import struct
import tarfile
import time
import urllib.error
import zipfile
from itertools import groupby
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, seconds

SEED = 20261129
ZENODO = "https://zenodo.org/api/records/{}/files/{}/content"


# ---------------------------------------------------------------- shared
def fetch_all(jobs, workers: int = 1, pause: float = 0.0) -> list:
    """Fetch every (url, path) into the cache; the urls that could not be had (a page that
    does not exist, a broken transfer) come back. A refusal (403, 429) stops everything."""
    from concurrent.futures import ThreadPoolExecutor

    def one(job):
        url, path = job
        if path.exists() and path.stat().st_size > 0:
            return None
        try:
            fetch(url, path)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                raise
            return url
        except OSError:
            return url
        if pause:
            time.sleep(pause)
        return None

    if workers <= 1:
        return [u for u in map(one, jobs) if u]
    with ThreadPoolExecutor(workers) as pool:
        return [u for u in pool.map(one, jobs) if u]


def complete(what: str, asked: int, missing: list) -> None:
    """One line with the counts; more than a fifth of the files missing is a failure."""
    if not asked or len(missing) > asked / 5:
        raise IOError(f"{what}: {len(missing)} of {asked} files missing, e.g. {missing[:3]}")
    print(f"{what}: {asked - len(missing)} of {asked} files", flush=True)


def on_grid(at: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """values [m] or [m, k] observed at the steps `at` -> a grid of n steps, NaN where nothing
    was observed (steps outside the grid are left out, a step given twice keeps its last value)."""
    values = np.asarray(values, dtype=np.float32)
    grid = np.full((n,) + values.shape[1:], np.nan, dtype=np.float32)
    ok = (at >= 0) & (at < n)
    grid[at[ok]] = values[ok]
    return grid


def epoch(stamps, unit: str = "s") -> np.ndarray:
    """Timestamps (a pandas column or index, naive) -> whole `unit`s since 1970."""
    return np.asarray(stamps, dtype="datetime64[ns]").astype(f"datetime64[{unit}]").astype(np.int64)


# ---------------------------------------------------------------- the Saugeen river basin
# The daily flow of the Saugeen at Walkerton (Water Survey of Canada 02FC002) is a test series.
# Every gauge of the basin is left out: by its number where the source keeps it (02FC...), by
# its name or its place where the source renumbers the stations (GRDC).
SAUGEEN_ID = re.compile(r"(?:^|[^0-9A-Za-z])02FC\d", re.I)
SAUGEEN_NAME = re.compile(r"SAUGEEN|TEESWATER|CARRICK CREEK", re.I)
SAUGEEN_BOX = (43.85, 44.60, -81.50, -80.30)      # south, north, west, east: the basin and its rim


def saugeen(gauge: str, name: str = "", lat=None, lon=None) -> bool:
    """True for a gauge of the Saugeen river basin (or too close to tell)."""
    if SAUGEEN_ID.search(str(gauge)) or SAUGEEN_NAME.search(str(name or "")):
        return True
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    south, north, west, east = SAUGEEN_BOX
    return south <= lat <= north and west <= lon <= east


# ---------------------------------------------------------------- Caravan: daily streamflow
# Record, file, and the parts kept with the licence their own licence file states (`lamah`
# keeps CC BY-SA 4.0: share-alike sources are accepted, the manifest says which they are).
# Left out: the Iceland and Czech extensions (non-commercial).
CARAVAN_ARCHIVES = (
    ("15530022", "Caravan-csv.tar.gz", {"camels": "CC-BY-4.0", "camelsaus": "CC-BY-4.0", "camelsbr": "CC-BY-4.0",
                                        "camelscl": "CC-BY-4.0", "camelsgb": "OGL-UK-3.0", "hysets": "CC-BY-4.0",
                                        "lamah": "CC-BY-SA-4.0"}),
    ("15349031", "GRDC_Caravan_extension_csv.zip", {"grdc": "CC-BY-4.0"}),
    ("14755229", "caravan_de.zip", {"camelsde": "CC-BY-4.0"}),
    ("15200118", "Caravan_extension_DK.zip", {"camelsdk": "CC-BY-4.0"}),
    ("15025258", "Caravan_extension_CH.zip", {"camelsch": "CC-BY-4.0"}),
    ("15040948", "CAMELS-ES_v110.zip", {"camelses": "CC-BY-4.0"}),
    ("15181680", "Caravan_extension_Israel_Ver4.zip", {"il": "CC-BY-4.0"}),
)
CARAVAN_COLUMNS = (("streamflow", "streamflow", "mm/d", "target"),
                   ("total_precipitation_sum", "precipitation", "mm/d", "known"),
                   ("temperature_2m_mean", "temperature", "degC", "known"),
                   ("surface_net_solar_radiation_mean", "net_solar_radiation", "W/m2", "known"),
                   ("potential_evaporation_sum_FAO_PENMAN_MONTEITH", "potential_evaporation", "mm/d", "known"))
# Countries of the GRDC extension whose gauges another part collected here already holds.
GRDC_ELSEWHERE = frozenset({"Canada", "United States of America", "Brazil", "Australia", "Germany",
                            "Switzerland", "Spain", "Denmark", "Israel", "Chile", "United Kingdom"})
# Caravan MultiMet, part 2: the archived forecasts kept, at a lead of one day.
MULTIMET = "14196772"
FORECASTS = (("HRES.zip", "HRES/timeseries.zarr", "hres_total_precipitation", "precipitation_forecast_hres", "mm/d"),
             ("HRES.zip", "HRES/timeseries.zarr", "hres_temperature_2m", "temperature_forecast_hres", "degC"),
             ("HRES.zip", "HRES/timeseries.zarr", "hres_surface_net_solar_radiation", "net_solar_radiation_forecast_hres", "W/m2"),
             ("CHIRPS_GEFS.zip", "CHIRPS_GEFS/timeseries.zarr", "chirpsgefs_precipitation", "precipitation_forecast_chirpsgefs", "mm/d"))
SERIES_MEMBER = re.compile(r"(?:^|/)timeseries/csv/([^/]+)/([^/]+)\.csv$")
PLACES_MEMBER = re.compile(r"(?:^|/)attributes/([^/]+)/attributes_other_[^/]+\.csv$")


def caravan_item(gauge: str, frame, forecasts=()):
    """One basin table of Caravan (a `date` column, one row per day, `streamflow` in mm/day and
    the basin means of ERA5-Land) -> one item on a daily axis from the first to the last day
    with a streamflow; None when the gauge has none. `forecasts` adds series given on their
    own daily axis, [(name, unit, first day since 1970, values)], cut to the item's days."""
    import pandas as pd
    day = epoch(pd.to_datetime(frame["date"], format="%Y-%m-%d"), "D")
    seen = day[np.isfinite(frame["streamflow"].to_numpy(dtype=np.float64))]
    if not len(seen):
        return None
    first, n = int(seen.min()), int(seen.max() - seen.min()) + 1
    channels = [(name, on_grid(day - first, frame[column].to_numpy(dtype=np.float32), n), unit, role)
                for column, name, unit, role in CARAVAN_COLUMNS if column in frame.columns]
    for name, unit, start, values in forecasts:
        channels.append((name, on_grid(np.arange(len(values)) + (start - first), values, n), unit, "known"))
    return {"id": gauge, "start": first * 86400, "channels": channels}


def caravan_kept(source: str, gauge: str, place) -> bool:
    """False for a gauge of the Saugeen basin, for a GRDC gauge of a country whose gauges
    another part holds (the Canadian ones among them), and for a gauge the attributes do not
    describe (nothing says where it is). `place`: (name, country, lat, lon)."""
    if place is None or saugeen(gauge, place[0], place[2], place[3]):
        return False
    return not (source == "grdc" and place[1] in GRDC_ELSEWHERE)


def caravan_places(frame) -> dict:
    """attributes_other_<part>.csv -> {gauge: (name, country, lat, lon)}."""
    return {g: (n, c, la, lo) for g, n, c, la, lo in zip(
        frame["gauge_id"], frame["gauge_name"].astype(str), frame["country"].astype(str),
        frame["gauge_lat"], frame["gauge_lon"])}


def archive_tables(path: Path):
    """(kind, part, gauge, read) for the tables of a Caravan archive: the gauge attributes of a
    part ("places", no gauge) and its daily tables ("series"). A tar is read in its own order,
    a zip with the attributes first and the names sorted; `read()` gives the member's bytes
    and is called before the next member is asked for."""
    def kind_of(name):
        if "__MACOSX" in name or name.rsplit("/", 1)[-1].startswith("._"):
            return None
        m = SERIES_MEMBER.search(name)
        if m:
            return "series", m.group(1), m.group(2)
        m = PLACES_MEMBER.search(name)
        return ("places", m.group(1), "") if m else None

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            found = [kind_of(name) + (name,) for name in z.namelist() if kind_of(name)]
            for kind, part, gauge, name in sorted(found, key=lambda t: (t[0] != "places", t[1], t[3])):
                yield kind, part, gauge, lambda name=name: z.read(name)
        return
    with tarfile.open(path, "r|*") as t:
        for member in t:
            found = kind_of(member.name) if member.isfile() else None
            if found:
                yield found + (lambda member=member: t.extractfile(member).read(),)


def blosc_decode(buf: bytes) -> bytes:
    """One Blosc-1 chunk, as Zarr v2 stores them (LZ4 blocks, byte shuffle or none) -> its bytes.
    The layout is the one of c-blosc 1.x: a 16-byte header, the start of each block, and in
    each block one LZ4 stream per byte of the type when the block is split."""
    import pyarrow as pa
    flags, typesize = buf[2], buf[3]
    nbytes, blocksize, _ = struct.unpack("<III", buf[4:16])
    if flags & 0x02:                                   # stored as it is
        return bytes(buf[16:16 + nbytes])
    if flags >> 5 != 1 or flags & 0x04:
        raise ValueError(f"Blosc chunk with flags {flags:#x}: only LZ4 with a byte shuffle is read")
    lz4 = pa.Codec("lz4_raw")
    nblocks = -(-nbytes // blocksize)
    starts = struct.unpack(f"<{nblocks}i", buf[16:16 + 4 * nblocks])
    out = np.empty(nbytes, dtype=np.uint8)
    for b in range(nblocks):
        lo, size = b * blocksize, min(blocksize, nbytes - b * blocksize)
        split = not flags & 0x10 and typesize <= 16 and blocksize // typesize >= 128 and size == blocksize
        parts = typesize if split else 1
        at, want = starts[b], size // parts
        for p in range(parts):
            n = struct.unpack("<i", buf[at:at + 4])[0]
            piece = buf[at + 4:at + 4 + n]
            if n != want:
                piece = lz4.decompress(piece, decompressed_size=want)
            out[lo + p * want:lo + (p + 1) * want] = np.frombuffer(piece, dtype=np.uint8)
            at += 4 + n
    if flags & 0x01 and typesize > 1:                  # bytes of equal rank were stored together
        for lo in range(0, nbytes, blocksize):
            n = min(blocksize, nbytes - lo) // typesize
            out[lo:lo + n * typesize] = out[lo:lo + n * typesize].reshape(typesize, n).T.reshape(-1)
    return out.tobytes()


def zarr_vector(z: zipfile.ZipFile, root: str, name: str) -> np.ndarray:
    """A one-dimensional array of a Zarr v2 group kept in a zip."""
    meta = zarr_meta(z, root, name)
    count = -(-meta["shape"][0] // meta["chunks"][0])
    parts = [np.frombuffer(blosc_decode(z.read(f"{root}/{name}/{i}")), dtype=meta["dtype"]) for i in range(count)]
    return np.concatenate(parts)[:meta["shape"][0]]


def zarr_meta(z: zipfile.ZipFile, root: str, name: str) -> dict:
    meta = json.loads(z.read(f"{root}/{name}/.zarray"))
    if meta["zarr_format"] != 2 or (meta.get("compressor") or {}).get("id") != "blosc" or meta.get("filters") \
            or meta["order"] != "C":
        raise ValueError(f"{root}/{name}: a Zarr layout this reader does not know: {meta}")
    return meta


def zarr_lead_one(z: zipfile.ZipFile, root: str, variable: str, out: np.ndarray = None):
    """The forecasts of lead one day of a Caravan MultiMet array [basin, issue date, lead]:
    (basin ids, first issue day since 1970, values [basin, date]). The lead of one day issued
    on day D covers D 00:00 to D+1 00:00 UTC: the value sits on day D. `out` receives the
    values when given (a memory map of the right shape)."""
    basins = [str(b) for b in zarr_vector(z, root, "basin")]
    dates, leads = zarr_vector(z, root, "date"), zarr_vector(z, root, "lead_time")
    units = json.loads(z.read(f"{root}/date/.zattrs"))["units"]
    origin = re.fullmatch(r"days since (\d{4}-\d{2}-\d{2})(?: 00:00:00)?", units)
    if not origin or (np.diff(dates) != 1).any() or 1 not in leads:
        raise ValueError(f"{root}: dates in '{units}', not daily without a gap, or no lead of one day")
    first = int(np.datetime64(origin.group(1), "D").astype(np.int64)) + int(dates[0])
    meta = zarr_meta(z, root, variable)
    (nb, nd, nl), (cb, cd, cl) = meta["shape"], meta["chunks"]
    if (nb, nd, nl) != (len(basins), len(dates), len(leads)) or (cd, cl) != (nd, nl):
        raise ValueError(f"{root}/{variable}: shape {meta['shape']} in chunks {meta['chunks']}")
    lead = int(np.flatnonzero(leads == 1)[0])
    values = out if out is not None else np.empty((nb, nd), dtype=np.float32)
    names = set(z.namelist())
    for i in range(-(-nb // cb)):
        rows = slice(i * cb, min((i + 1) * cb, nb))
        key = f"{root}/{variable}/{i}.0.0"
        if key not in names:                           # a chunk of fill values is not stored
            values[rows] = np.nan
            continue
        chunk = np.frombuffer(blosc_decode(z.read(key)), dtype=meta["dtype"]).reshape(cb, cd, cl)
        values[rows] = chunk[:rows.stop - rows.start, :, lead]
    return basins, first, values


def caravan_forecasts(raw: Path) -> list:
    """[(name, unit, {basin: row}, first day, values [basin, date])] for the forecasts kept;
    each array is read once from its zip and kept beside it."""
    found = []
    for file, root, variable, name, unit in FORECASTS:
        cache = raw / "caravan" / "multimet" / f"{variable}_lead1.npy"
        index = cache.with_suffix(".json")
        if not (cache.exists() and index.exists()):
            path = fetch(ZENODO.format(MULTIMET, file), raw / "caravan" / "multimet" / file, timeout=1800)
            with zipfile.ZipFile(path) as z:
                meta = zarr_meta(z, root, variable)
                part = cache.with_suffix(".part.npy")
                values = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32, shape=tuple(meta["shape"][:2]))
                basins, first, _ = zarr_lead_one(z, root, variable, values)
                values.flush()
                del values
            index.write_text(json.dumps({"basins": basins, "first": first}))
            part.rename(cache)
        meta = json.loads(index.read_text())
        found.append((name, unit, {b: i for i, b in enumerate(meta["basins"])}, meta["first"],
                      np.load(cache, mmap_mode="r")))
        print(f"caravan: {name} for {len(meta['basins'])} basins", flush=True)
    return found


def caravan(raw: Path, out: Path) -> None:
    """Daily streamflow of some 20,000 gauged basins (Caravan 1.6 and its open extensions) with basin-mean precipitation, temperature, radiation, potential evaporation and, from 2000 (CHIRPS-GEFS) or 2016 (IFS HRES), the forecast issued for the day."""
    import pandas as pd
    wanted = ["date"] + [c[0] for c in CARAVAN_COLUMNS]
    forecasts = None
    for record, file, parts in CARAVAN_ARCHIVES:
        if all(done(out, f"caravan_{part}_D") for part in parts):
            continue
        if forecasts is None:
            forecasts = caravan_forecasts(raw)
        path = fetch(ZENODO.format(record, file), raw / "caravan" / file, timeout=1800)
        places, seen = {}, set()
        tables = archive_tables(path)
        for (kind, part), group in groupby(tables, key=lambda t: t[:2]):
            if kind == "places":
                for _, _, _, read in group:
                    places[part] = caravan_places(pd.read_csv(io.BytesIO(read())))
                continue
            if part in seen:
                raise ValueError(f"{file}: the tables of {part} come in two runs")
            seen.add(part)
            subset = f"caravan_{part}_D"
            if part not in parts or done(out, subset):
                for _ in group:                        # another licence, or written before
                    pass
                continue
            if part not in places:
                raise ValueError(f"{file}: the attributes of {part} come after its tables (they name the gauges to leave out)")
            counts = {"tables": 0, "left out": 0, "without flow": 0}

            def items(group=group, part=part, counts=counts):
                for _, _, gauge, read in group:
                    counts["tables"] += 1
                    if not caravan_kept(part, gauge, places[part].get(gauge)):
                        counts["left out"] += 1
                        continue
                    frame = pd.read_csv(io.BytesIO(read()), usecols=lambda c: c in wanted)
                    extra = [(name, unit, first, values[rows[gauge]]) for name, unit, rows, first, values in forecasts
                             if gauge in rows]
                    item = caravan_item(gauge, frame, extra)
                    if item is None:
                        counts["without flow"] += 1
                        continue
                    yield item

            emit_items(out, subset, items(), "D", "hydrology", parts[part], f"https://zenodo.org/records/{record}")
            print(f"{subset}: {counts}", flush=True)
        absent = [p for p in parts if p not in seen]
        if absent:
            raise ValueError(f"{file}: no table for {absent}")


# ---------------------------------------------------------------- CAMELSH: hourly streamflow
CAMELSH = ("15066778", "timeseries.7z")
CAMELSH_BASINS = 1000                                   # of 3,166, drawn: the size rule
CAMELSH_END = "2021-01-01"                              # 2021 onwards is the USGS slice held already
# Units: none in the files. NLDAS-2 basin means, air temperature turned into Celsius by the
# authors (their paper); the unit of the streamflow is not written anywhere we read.
CAMELSH_COLUMNS = (("Streamflow", "streamflow", "", "target"), ("Rainf", "precipitation", "kg/m2", "known"),
                   ("Tair", "temperature", "degC", "known"), ("SWdown", "shortwave_radiation", "W/m2", "known"),
                   ("PotEvap", "potential_evaporation", "kg/m2", "known"))


def _number(f) -> int:
    """The variable-length integer of the 7z format."""
    first = f.read(1)[0]
    mask, value = 0x80, 0
    for i in range(8):
        if not first & mask:
            return value | ((first & (mask - 1)) << (8 * i))
        value |= f.read(1)[0] << (8 * i)
        mask >>= 1
    return value


def _bits(f, n: int) -> list:
    data = f.read((n + 7) // 8)
    return [bool(data[i // 8] & (0x80 >> (i % 8))) for i in range(n)]


def _digests(f, n: int) -> None:
    defined = [True] * n if f.read(1)[0] else _bits(f, n)
    f.read(4 * sum(defined))


def _streams(f) -> dict:
    """The StreamsInfo block of a 7z header: where the packed streams sit, how each folder is
    coded, the sizes of its members."""
    info = {"pack_pos": 0, "pack_sizes": [], "folders": []}
    kind = f.read(1)[0]
    if kind == 0x06:
        info["pack_pos"] = _number(f)
        n = _number(f)
        kind = f.read(1)[0]
        while kind != 0x00:
            if kind == 0x09:
                info["pack_sizes"] = [_number(f) for _ in range(n)]
            elif kind == 0x0A:
                _digests(f, n)
            else:
                raise ValueError(f"7z: pack property {kind:#x}")
            kind = f.read(1)[0]
        kind = f.read(1)[0]
    if kind == 0x07:
        if f.read(1)[0] != 0x0B:
            raise ValueError("7z: folders expected")
        n = _number(f)
        if f.read(1)[0]:
            raise ValueError("7z: folders kept outside the header are not read")
        for _ in range(n):
            coders = []
            for _ in range(_number(f)):
                flag = f.read(1)[0]
                codec = f.read(flag & 0x0F)
                if flag & 0x10:
                    raise ValueError("7z: coders with several streams are not read")
                coders.append((codec, f.read(_number(f)) if flag & 0x20 else b""))
            if len(coders) != 1:
                raise ValueError(f"7z: a folder with {len(coders)} coders (one LZMA or LZMA2 coder is read)")
            info["folders"].append({"codec": coders[0][0], "props": coders[0][1]})
        if f.read(1)[0] != 0x0C:
            raise ValueError("7z: unpacked sizes expected")
        for folder in info["folders"]:
            folder["size"] = _number(f)
        kind = f.read(1)[0]
        if kind == 0x0A:
            _digests(f, n)
            kind = f.read(1)[0]
        if kind != 0x00:
            raise ValueError(f"7z: coder property {kind:#x}")
        kind = f.read(1)[0]
    counts = [1] * len(info["folders"])
    sizes = [[folder["size"]] for folder in info["folders"]]
    if kind == 0x08:
        kind = f.read(1)[0]
        if kind == 0x0D:
            counts = [_number(f) for _ in info["folders"]]
            kind = f.read(1)[0]
        sizes = []
        for folder, n in zip(info["folders"], counts):
            part = [_number(f) for _ in range(n - 1)] if kind == 0x09 and n else []
            sizes.append(part + [folder["size"] - sum(part)] if n else [])
        if kind == 0x09:
            kind = f.read(1)[0]
        if kind == 0x0A:
            _digests(f, sum(counts))
            kind = f.read(1)[0]
        if kind != 0x00:
            raise ValueError(f"7z: member property {kind:#x}")
        kind = f.read(1)[0]
    if kind != 0x00:
        raise ValueError(f"7z: stream property {kind:#x}")
    info["members"] = sizes
    return info


def _decoder(folder: dict):
    codec, props = folder["codec"], folder["props"]
    if codec == b"\x21":
        bits = props[0]
        filters = [{"id": lzma.FILTER_LZMA2, "dict_size": 0xFFFFFFFF if bits == 40 else (2 | (bits & 1)) << (bits // 2 + 11)}]
    elif codec == b"\x03\x01\x01":
        d = props[0]
        filters = [{"id": lzma.FILTER_LZMA1, "lc": d % 9, "lp": (d // 9) % 5, "pb": d // 45,
                    "dict_size": struct.unpack("<I", props[1:5])[0]}]
    else:
        raise ValueError(f"7z: coder {codec.hex()} (LZMA and LZMA2 are read)")
    return lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)


def seven_zip_index(f) -> list:
    """The folders of a 7z archive, [{"start", "packed", "codec", "props", "members": [(name,
    size), ...]}], with the standard library alone. What 7-Zip writes by default for a plain
    archive is read (one LZMA or LZMA2 coder per folder, solid or not, no password); anything
    else raises."""
    f.seek(0)
    head = f.read(32)
    if head[:6] != b"7z\xbc\xaf\x27\x1c":
        raise ValueError("not a 7z archive")
    offset, size = struct.unpack("<QQ", head[12:28])
    f.seek(32 + offset)
    h = io.BytesIO(f.read(size))
    kind = h.read(1)[0]
    if kind == 0x17:                                   # the header itself is packed
        packed = _streams(h)
        f.seek(32 + packed["pack_pos"])
        folder = packed["folders"][0]
        h = io.BytesIO(_decoder(folder).decompress(f.read(packed["pack_sizes"][0]), max_length=folder["size"]))
        kind = h.read(1)[0]
    if kind != 0x01 or h.read(1)[0] != 0x04:
        raise ValueError("7z: a header that does not start with its streams")
    info = _streams(h)
    names, empty = [], None
    if h.read(1)[0] == 0x05:
        n = _number(h)
        while True:
            prop = h.read(1)[0]
            if prop == 0x00:
                break
            body = io.BytesIO(h.read(_number(h)))
            if prop == 0x0E:
                empty = _bits(body, n)
            elif prop == 0x11:
                if body.read(1)[0]:
                    raise ValueError("7z: names kept outside the header are not read")
                names = body.read().decode("utf-16-le").split("\0")[:n]
    files = iter([name for name, e in zip(names, empty or [False] * len(names)) if not e])
    if len(info["pack_sizes"]) != len(info["folders"]):
        raise ValueError("7z: folders and packed streams do not match")
    folders, start = [], 32 + info["pack_pos"]
    for folder, packed, sizes in zip(info["folders"], info["pack_sizes"], info["members"]):
        folders.append({"start": start, "packed": packed, "codec": folder["codec"], "props": folder["props"],
                        "members": [(next(files), s) for s in sizes]})
        start += packed
    return folders


def seven_zip_members(f, wanted=None, block: int = 1 << 22):
    """(name, bytes) of the members of a 7z archive in its order, each folder decoded once from
    its start to its last wanted member (`wanted`: names, None for all)."""
    for folder in seven_zip_index(f):
        keep = [wanted is None or name in wanted for name, _ in folder["members"]]
        if not any(keep):
            continue
        last = max(i for i, k in enumerate(keep) if k)
        dec, left, pos, buf = _decoder(folder), folder["packed"], folder["start"], bytearray()
        for i, (name, size) in enumerate(folder["members"][:last + 1]):
            while len(buf) < size:
                if left <= 0:
                    raise IOError(f"7z: {name} is cut short")
                f.seek(pos)
                data = f.read(min(block, left))
                pos += len(data)
                left -= len(data)
                buf += dec.decompress(data)
            if keep[i]:
                yield name, bytes(buf[:size])
            del buf[:size]


def camelsh_item(gauge: str, first_hour: int, columns: dict, end_hour: int):
    """The hourly arrays of one CAMELSH basin (`Streamflow` and the NLDAS-2 basin means, all on
    one axis that starts `first_hour` hours after 1970) -> one item from the first to the last
    hour with a streamflow before `end_hour`; None when there is none."""
    flow = np.asarray(columns["Streamflow"], dtype=np.float64)[:max(0, end_hour - first_hour)]
    seen = np.flatnonzero(np.isfinite(flow))
    if not len(seen):
        return None
    lo, hi = int(seen[0]), int(seen[-1]) + 1
    channels = [(name, np.asarray(columns[column][lo:hi], dtype=np.float32), unit, role)
                for column, name, unit, role in CAMELSH_COLUMNS if column in columns]
    return {"id": gauge, "start": (first_hour + lo) * 3600, "channels": channels}


def camelsh_table(data: bytes):
    """One NetCDF-4 file of CAMELSH -> (first hour since 1970, {variable: values})."""
    import h5py
    with h5py.File(io.BytesIO(data), "r") as f:
        hours = f["DateTime"][:]
        units = f["DateTime"].attrs["units"]
        units = units.decode() if isinstance(units, bytes) else str(units)
        origin = re.fullmatch(r"hours since (\d{4}-\d{2}-\d{2}) 00:00:00", units)
        if not origin or (np.diff(hours) != 1).any():
            raise ValueError(f"CAMELSH: time in '{units}', or not hourly without a gap")
        first = int(np.datetime64(origin.group(1), "h").astype(np.int64)) + int(hours[0])
        return first, {c[0]: f[c[0]][:] for c in CAMELSH_COLUMNS if c[0] in f}


def camelsh(raw: Path, out: Path) -> None:
    """Hourly streamflow of 1,000 US catchments (CAMELSH, drawn among 3,166) with basin-mean precipitation, temperature, short-wave radiation and potential evaporation, 1980-2020."""
    if done(out, "camelsh_H"):
        return
    path = fetch(ZENODO.format(*CAMELSH), raw / "camelsh" / CAMELSH[1], timeout=1800)
    end = int(np.datetime64(CAMELSH_END, "h").astype(np.int64))
    with path.open("rb") as f:
        names = sorted(name for folder in seven_zip_index(f) for name, _ in folder["members"] if name.endswith(".nc"))
        rng = np.random.default_rng(SEED)
        wanted = {names[i] for i in rng.choice(len(names), min(CAMELSH_BASINS, len(names)), replace=False)}
        counts = {"read": 0, "without flow": 0}

        def items():
            for name, data in seven_zip_members(f, wanted):
                gauge = name.rsplit("/", 1)[-1][:-3]
                first, columns = camelsh_table(data)
                counts["read"] += 1
                item = camelsh_item(gauge, first, columns, end)
                if item is None:
                    counts["without flow"] += 1
                    continue
                yield item

        emit_items(out, "camelsh_H", items(), "H", "hydrology", "CC-BY-4.0", "https://zenodo.org/records/15066778")
    complete("camelsh", len(wanted), ["?"] * (len(wanted) - counts["read"]))
    print(f"camelsh_H: {counts}", flush=True)


# ---------------------------------------------------------------- FLUXNET: tower fluxes
AMERIFLUX_SITES = "https://amfcdn.lbl.gov/api/v2/site_info_display/AmeriFlux"
AMERIFLUX_FILE = "https://ftp.fluxdata.org/.ameriflux_downloads/FLUXNET/AMF_{}_FLUXNET_{}-{}_v1.3_r1.zip?=fluxnetshuttle"
TERN_CATALOGUE = "https://dap.tern.org.au/thredds/fileServer/ecosystem_process/fluxnet/TERN_THREDDS_catalogue.csv"
# column, its quality column, name, unit, role. A value is kept when its quality flag is 0
# (measured): the gap-filled ones are model output (flag 1) or ERA5 brought to the tower (flag 2).
FLUX_COLUMNS = (("NEE_VUT_REF", "NEE_VUT_REF_QC", "net_ecosystem_exchange", "umolCO2/m2/s", "target"),
                ("LE_F_MDS", "LE_F_MDS_QC", "latent_heat", "W/m2", "target"),
                ("H_F_MDS", "H_F_MDS_QC", "sensible_heat", "W/m2", "target"),
                ("GPP_NT_VUT_REF", "NEE_VUT_REF_QC", "gross_primary_production", "umolCO2/m2/s", "target"),
                ("SW_IN_POT", None, "potential_radiation", "W/m2", "known"),
                ("SW_IN_F", "SW_IN_F_QC", "shortwave_in", "W/m2", "known"),
                ("TA_F", "TA_F_QC", "temperature", "degC", "known"),
                ("VPD_F", "VPD_F_QC", "vapour_pressure_deficit", "hPa", "known"),
                ("P_F", "P_F_QC", "precipitation", "mm", "known"),
                ("WS_F", "WS_F_QC", "wind_speed", "m/s", "known"))
# Australian towers: temperature and rain of the window of a test benchmark (Bureau of
# Meteorology stations, 2015-05-02 to 2017-04-26) are left out, the network fills its weather
# records from those stations.
BOM_WINDOW = ("2015-05-02", "2017-04-27")
BOM_CHANNELS = ("temperature", "precipitation")


def flux_sites(ameriflux: dict, tern_rows) -> list:
    """The towers with a FLUXNET product under CC BY 4.0, [(site, url)] sorted by site: the
    AmeriFlux list (the product spans the first to the last year published) and the TERN
    catalogue (rows of SITE_ID, PRODUCT_URL)."""
    found = {}
    for row in ameriflux["values"]:
        years = row.get("grp_publish_fluxnet") or []
        if years and row.get("publish_ameriflux_policy") == "CCBY4.0":
            found[row["site_id"]] = AMERIFLUX_FILE.format(row["site_id"], min(years), max(years))
    for site, url in tern_rows:
        found.setdefault(site, url)
    return sorted(found.items())


def flux_item(site: str, frame):
    """The half-hourly (or hourly) table of one tower (TIMESTAMP_START and TIMESTAMP_END as
    YYYYMMDDHHMM in local standard time, -9999 for nothing) -> (step in seconds, item): the
    fluxes and the weather measured at the tower, on the axis of the file."""
    import pandas as pd
    clock = lambda col: epoch(pd.to_datetime(frame[col].astype(str), format="%Y%m%d%H%M"))
    when = clock("TIMESTAMP_START")
    step = int(clock("TIMESTAMP_END")[0] - when[0])
    at, n = (when - when[0]) // step, int((when[-1] - when[0]) // step) + 1
    channels = []
    for column, quality, name, unit, role in FLUX_COLUMNS:
        if column not in frame.columns:
            continue
        x = frame[column].to_numpy(dtype=np.float64)
        bad = x <= -9999
        if quality is not None:
            bad |= frame[quality].to_numpy(dtype=np.float64) != 0 if quality in frame.columns else True
        x = on_grid(at, np.where(bad, np.nan, x), n)
        if site.startswith("AU-") and name in BOM_CHANNELS:
            lo, hi = ((seconds(d) - int(when[0])) // step for d in BOM_WINDOW)
            x[max(0, lo):max(0, hi)] = np.nan
        channels.append((name, x, unit, role))
    return step, {"id": site, "start": int(when[0]), "channels": channels}


def _flux_table(path: Path, rows=None):
    """The half-hourly table inside a FLUXNET zip (FLUXMET_HH; hourly towers use the same name)."""
    import pandas as pd
    wanted = {"TIMESTAMP_START", "TIMESTAMP_END"} | {c for col in FLUX_COLUMNS for c in col[:2] if c}
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if re.search(r"_FLUXNET_FLUXMET_(HH|HR)_.*\.csv$", n)]
        if len(names) != 1:
            raise ValueError(f"{path.name}: {len(names)} half-hourly tables")
        with z.open(names[0]) as f:
            return pd.read_csv(f, usecols=lambda c: c in wanted, nrows=rows)


def fluxnet(raw: Path, out: Path) -> None:
    """Half-hourly carbon, water and heat fluxes of some 460 towers (FLUXNET 2025-2026 products of AmeriFlux and TERN) with the radiation, temperature, vapour pressure deficit, rain and wind measured at the tower and the potential radiation; measured values only."""
    subsets = (("fluxnet_30T", 1800, "30T"), ("fluxnet_H", 3600, "H"))
    if all(done(out, s[0]) for s in subsets):
        return
    import csv
    tern = [(r["SITE_ID"], r["PRODUCT_URL"]) for r in csv.DictReader(io.StringIO(get(TERN_CATALOGUE).decode()))]
    sites = flux_sites(json.loads(get(AMERIFLUX_SITES)), tern)
    paths = {site: raw / "fluxnet" / f"{site}.zip" for site, _ in sites}
    missing = fetch_all([(url, paths[site]) for site, url in sites])
    for site, path in paths.items():
        if path.exists() and not zipfile.is_zipfile(path):      # kept aside, asked again next time
            path.rename(path.with_suffix(".zip.bad"))
            missing.append(site)
    complete("fluxnet", len(sites), missing)
    have = [site for site, _ in sites if paths[site].exists()]
    rate = {site: flux_item(site, _flux_table(paths[site], rows=2))[0] for site in have}
    for subset, step, freq in subsets:
        if done(out, subset):
            continue
        items = (flux_item(site, _flux_table(paths[site]))[1] for site in have if rate[site] == step)
        emit_items(out, subset, items, freq, "flux", "CC-BY-4.0", "https://data.fluxnet.org/")


# ---------------------------------------------------------------- NOAA CO-OPS: water level
COOPS = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?station={}&product={}&begin_date={}&end_date={}" \
        "&datum=MLLW&time_zone=gmt&units=metric&format=csv&application=corpus-builder"
COOPS_LIST = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type={}"
COOPS_STATIONS, COOPS_YEARS = 40, (2021, 2022, 2023)        # some 2 s a call, 37 calls a station-year
# product, column of its answer, name, unit, role
TIDE_CHANNELS = (("water_level", 1, "water_level", "m", "target"), ("predictions", 1, "tide_prediction", "m", "known"),
                 ("wind", 1, "wind_speed", "m/s", "past"), ("wind", 4, "wind_gust", "m/s", "past"),
                 ("air_pressure", 1, "air_pressure", "hPa", "past"))


def tide_stations(levels: dict, weather: dict, n: int) -> list:
    """n stations drawn among those with a tide (the Great Lakes have no astronomical
    prediction) and a weather sensor, from the two station lists of the metadata service."""
    met = {s["id"] for s in weather["stations"]}
    tidal = sorted(s["id"] for s in levels["stations"] if s.get("tidal") and s["id"] in met)
    rng = np.random.default_rng(SEED)
    return [tidal[i] for i in sorted(rng.choice(len(tidal), min(n, len(tidal)), replace=False))]


def tide_table(text: str):
    """One answer of the data getter (a header line, then `date time, value, ...`; a sentence
    starting with "Error" when the station has nothing) -> (minutes since 1970 [m], columns [m, k])."""
    import pandas as pd
    lines = [line for line in text.splitlines()[1:] if line[:2].isdigit()]
    if not lines:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    frame = pd.read_csv(io.StringIO("\n".join(lines)), header=None, skipinitialspace=True)
    when = epoch(pd.to_datetime(frame[0], format="%Y-%m-%d %H:%M"), "m")
    return when, frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)


def tide_item(station: str, start: int, n: int, answers: dict):
    """The answers of one station, {product: [texts]} -> one item on an axis of n steps of 6
    minutes from `start` (seconds): the water level, the astronomical tide predicted for the
    same instants, wind and pressure measured at the station."""
    tables = {product: [tide_table(t) for t in texts] for product, texts in answers.items()}
    channels = []
    for product, column, name, unit, role in TIDE_CHANNELS:
        x = np.full(n, np.nan, dtype=np.float32)
        for when, values in tables.get(product, []):
            if values.shape[1] > column:
                at = (when - start // 60) // 6
                ok = (at >= 0) & (at < n) & ((when - start // 60) % 6 == 0)
                x[at[ok]] = values[ok, column]
        channels.append((name, x, unit, role))
    return {"id": f"coops_{station}", "start": start, "channels": channels}


def coops_tides(raw: Path, out: Path) -> None:
    """Water level every 6 minutes at 40 US tide stations over 2021-2023 with the astronomical tide predicted for the same instants, and the wind and pressure measured on site."""
    if done(out, "coops_tides_6T"):
        return
    import calendar
    stations = tide_stations(json.loads(get(COOPS_LIST.format("waterlevels"))), json.loads(get(COOPS_LIST.format("met"))),
                             COOPS_STATIONS)
    jobs = {}
    for station in stations:
        for year in COOPS_YEARS:
            jobs[station, "predictions", f"{year}"] = COOPS.format(station, "predictions", f"{year}0101", f"{year}1231") + "&interval=6"
            for month in range(1, 13):
                last = calendar.monthrange(year, month)[1]
                for product in ("water_level", "wind", "air_pressure"):
                    jobs[station, product, f"{year}{month:02d}"] = COOPS.format(
                        station, product, f"{year}{month:02d}01", f"{year}{month:02d}{last}")
    paths = {key: raw / "coops" / key[0] / f"{key[1]}_{key[2]}.csv" for key in jobs}
    missing = fetch_all([(url, paths[key]) for key, url in jobs.items()], pause=0.2)
    complete("coops_tides", len(jobs), missing)
    start = seconds(f"{COOPS_YEARS[0]}-01-01")
    n = (seconds(f"{COOPS_YEARS[-1] + 1}-01-01") - start) // 360

    def items():
        for station in stations:
            answers = {}
            for (s, product, _), path in sorted(paths.items()):
                if s == station and path.exists():
                    answers.setdefault(product, []).append(path.read_text(errors="replace"))
            yield tide_item(station, start, n, answers)

    emit_items(out, "coops_tides_6T", items(), "6T", "ocean", "public domain (US Government work)",
               "https://api.tidesandcurrents.noaa.gov/api/prod/")


# ---------------------------------------------------------------- CDIP wave buoys
CDIP = "https://erddap.cdip.ucsd.edu/erddap/tabledap/"
CDIP_WAVES = CDIP + "wave_agg.csv?time,waveHs,waveTp,waveTa,waveDp,waveFlagPrimary&station_id=%22{}%22"
CDIP_SST = CDIP + "sst_agg.csv?time,sstSeaSurfaceTemperature,sstFlagPrimary&station_id=%22{}%22"
CDIP_CHANNELS = (("significant_wave_height", "m", "target"), ("peak_period", "s", "target"),
                 ("mean_period", "s", "target"), ("peak_direction", "deg", "target"))


def cdip_table(text: str):
    """An answer of the CDIP ERDDAP server (a line of names, a line of units, then rows of
    `time, values..., primary flag` with the time as 2023-01-01T00:00:00Z) -> (seconds since
    1970 [m], values [m, k]); a record whose flag is not 1 (good) is left out."""
    import pandas as pd
    if text.count("\n") < 3:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    frame = pd.read_csv(io.StringIO(text), skiprows=[1])
    frame = frame[frame.iloc[:, -1] == 1]
    when = epoch(pd.to_datetime(frame["time"], format="%Y-%m-%dT%H:%M:%SZ"))
    return when, frame.iloc[:, 1:-1].to_numpy(dtype=np.float32)


def cdip_item(station: str, waves: str, sst: str = ""):
    """The wave records of one buoy, and its sea surface temperature when it has one -> one
    item on an axis of 30 minutes (each record sits in the half hour it was taken in; the
    buoys report every 30 minutes at a minute that changes from one deployment to the next)."""
    when, values = cdip_table(waves)
    if not len(when):
        return None
    first = int(when.min()) // 1800
    n = int(when.max()) // 1800 - first + 1
    grid = on_grid(when // 1800 - first, values, n)
    channels = [(name, grid[:, k], unit, role) for k, (name, unit, role) in enumerate(CDIP_CHANNELS)]
    at, water = cdip_table(sst)
    if len(at):
        channels.append(("sea_surface_temperature", on_grid(at // 1800 - first, water[:, 0], n), "degC", "past"))
    return {"id": f"cdip_{station}", "start": first * 1800, "channels": channels}


def cdip_waves(raw: Path, out: Path) -> None:
    """Wave height, period and direction every 30 minutes at some 200 buoys of the Coastal Data Information Program (US coasts and Pacific islands), whole record, with the sea surface temperature."""
    if done(out, "cdip_waves_30T"):
        return
    listing = get(CDIP + "wave_agg.csv?station_id&distinct()").decode().split()
    stations = sorted(s for s in listing[1:] if s.isalnum())
    waves = {s: raw / "cdip" / f"waves_{s}.csv" for s in stations}
    water = {s: raw / "cdip" / f"sst_{s}.csv" for s in stations}
    complete("cdip_waves", len(stations), fetch_all([(CDIP_WAVES.format(s), waves[s]) for s in stations], pause=0.5))
    without = fetch_all([(CDIP_SST.format(s), water[s]) for s in stations], pause=0.5)   # no rows is a 404 there
    print(f"cdip_waves: {len(stations) - len(without)} of {len(stations)} buoys with a sea surface temperature", flush=True)

    def items():
        for s in stations:
            if waves[s].exists():
                item = cdip_item(s, waves[s].read_text(errors="replace"),
                                 water[s].read_text(errors="replace") if water[s].exists() else "")
                if item is not None:
                    yield item

    emit_items(out, "cdip_waves_30T", items(), "30T", "ocean", "CDIP terms: may be redistributed and used without restriction",
               "https://cdip.ucsd.edu/m/documents/data_access.html")


# ---------------------------------------------------------------- GML radiation networks
GML = "https://gml.noaa.gov/aftp/data/radiation/"
RADIATION_RANGE = {"%": (0.0, 110.0), "degC": (-95.0, 65.0)}       # outside, a failed sensor: a humidity of 747 %
RADIATION_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)   # one-minute files (three minutes before 2009)
# name, column of the value, column of its quality flag (None: none), unit, role
RADIATION_FULL = (("global_irradiance", 8, 9, "W/m2", "target"), ("direct_irradiance", 12, 13, "W/m2", "target"),
                  ("diffuse_irradiance", 14, 15, "W/m2", "target"), ("solar_zenith_angle", 7, None, "deg", "known"),
                  ("temperature", 38, 39, "degC", "past"), ("humidity", 40, 41, "%", "past"),
                  ("wind_speed", 42, 43, "m/s", "past"), ("pressure", 46, 47, "hPa", "past"))
RADIATION_SOLRAD = (("global_irradiance", 8, 9, "W/m2", "target"), ("direct_irradiance", 10, 11, "W/m2", "target"),
                    ("diffuse_irradiance", 12, 13, "W/m2", "target"), ("solar_zenith_angle", 7, None, "deg", "known"))
RADIATION = {      # subset: (directory, layout, {station code: its directory}, licence)
    "surfrad_5T": ("surfrad", RADIATION_FULL, {"bon": "Bondville_IL", "tbl": "Boulder_CO", "dra": "Desert_Rock_NV",
                                               "fpk": "Fort_Peck_MT", "gwn": "Goodwin_Creek_MS", "psu": "Penn_State_PA",
                                               "sxf": "Sioux_Falls_SD"}, "CC0-1.0"),
    "solrad_5T": ("solrad", RADIATION_SOLRAD, {s: s for s in ("abq", "bis", "hnx", "msn", "ort", "sea", "slc", "ste", "tlh")},
                  "CC0-1.0"),
    # The baseline readme has no licence line; the SURFRAD readme states CC0 for all the datasets NOAA publishes.
    "gml_baseline_5T": ("baseline", RADIATION_FULL, {s: s for s in ("alt", "bao", "ber", "brw", "kwa", "kwj", "mlo",
                                                                    "smo", "spo", "sum", "thd")},
                        "CC0-1.0 (NOAA policy as the SURFRAD readme states it)"),
}


def radiation_day(text: str, layout):
    """One station-day file (two header lines, then one line per minute: year, day of year,
    month, day, hour, minute, decimal hour, zenith angle, then value and quality flag in turn;
    -9999.9 for nothing; times are UTC, at the end of the averaged minute) -> (minutes since
    1970 [m], values [m, k]) with the channels of `layout`; a value whose flag is not 0, or
    outside RADIATION_RANGE for its unit, is NaN."""
    import pandas as pd
    body = text.split("\n", 2)[2] if text.count("\n") >= 2 else ""
    if not body.strip():
        return np.zeros(0, dtype=np.int64), np.zeros((0, len(layout)), dtype=np.float32)
    table = pd.read_csv(io.StringIO(body), sep=r"\s+", header=None).to_numpy(dtype=np.float64)
    day = (table[:, 0].astype("int64") - 1970).astype("datetime64[Y]").astype("datetime64[D]").astype(np.int64) + table[:, 1].astype(np.int64) - 1
    when = day * 1440 + table[:, 4].astype(np.int64) * 60 + table[:, 5].astype(np.int64)
    values = np.full((len(table), len(layout)), np.nan, dtype=np.float32)
    for k, (_, column, flag, unit, _) in enumerate(layout):
        if table.shape[1] > max(column, flag or 0):
            x = table[:, column]
            lo, hi = RADIATION_RANGE.get(unit, (-9990, np.inf))
            bad = (x <= -9990) | (x < lo) | (x > hi)
            if flag is not None:
                bad |= table[:, flag] != 0
            values[:, k] = np.where(bad, np.nan, x)
    return when, values


def five_minutes(when: np.ndarray, values: np.ndarray, first: int, n: int, least: int = 3) -> np.ndarray:
    """One-minute values stamped at the end of their minute -> means over steps of 5 minutes on
    a grid of n steps from the minute `first` (step s covers the stamps first+5s+1 .. first+5s+5);
    a step with fewer than `least` values is NaN."""
    at = (when - first - 1) // 5
    inside = (at >= 0) & (at < n)
    at, values = at[inside], values[inside]
    total = np.zeros((n, values.shape[1]), dtype=np.float64)
    count = np.zeros((n, values.shape[1]), dtype=np.int64)
    ok = np.isfinite(values)
    np.add.at(total, at, np.where(ok, values, 0.0))
    np.add.at(count, at, ok)
    return np.where(count >= least, total / np.maximum(count, 1), np.nan).astype(np.float32)


def _radiation(raw: Path, out: Path, subset: str) -> None:
    if done(out, subset):
        return
    directory, layout, stations, licence = RADIATION[subset]
    first = seconds(f"{RADIATION_YEARS[0]}-01-01") // 60
    n = (seconds(f"{RADIATION_YEARS[-1] + 1}-01-01") // 60 - first) // 5
    files = {}
    for code, folder in sorted(stations.items()):
        for year in RADIATION_YEARS:
            url = f"{GML}{directory}/{folder}/{year}/"
            try:
                page = get(url).decode(errors="replace")
            except urllib.error.HTTPError:             # the station did not run that year
                continue
            for name in sorted(set(re.findall(rf'href="({code}\d{{5}}\.dat)"', page))):
                files[code, name] = url + name
    paths = {key: raw / directory / key[0] / key[1] for key in files}
    missing = fetch_all([(url, paths[key]) for key, url in files.items()], workers=4)
    complete(subset, len(files), missing)

    def items():
        for code in sorted(stations):
            days = [radiation_day(path.read_text(errors="replace"), layout)
                    for (c, _), path in sorted(paths.items()) if c == code and path.exists()]
            if not days:
                continue
            grid = five_minutes(np.concatenate([d[0] for d in days]), np.concatenate([d[1] for d in days]), first, n)
            yield {"id": f"{directory}_{code}", "start": first * 60,
                   "channels": [(name, grid[:, k], unit, role) for k, (name, _, _, unit, role) in enumerate(layout)]}

    emit_items(out, subset, items(), "5T", "radiation", licence, f"{GML}{directory}/")


def surfrad(raw: Path, out: Path) -> None:
    """Global, direct and diffuse irradiance at the 7 SURFRAD stations, 2019-2024, one-minute means averaged to 5 minutes, with the solar zenith angle and the weather of the station."""
    _radiation(raw, out, "surfrad_5T")


def solrad(raw: Path, out: Path) -> None:
    """Global, direct and diffuse irradiance at the 9 SOLRAD stations, 2019-2024, one-minute means averaged to 5 minutes, with the solar zenith angle."""
    _radiation(raw, out, "solrad_5T")


def gml_baseline(raw: Path, out: Path) -> None:
    """Global, direct and diffuse irradiance at the GML baseline observatories (Barrow, Mauna Loa, Samoa, South Pole, Summit and others), 2019-2024, 5-minute means, with the solar zenith angle and the weather of the station."""
    _radiation(raw, out, "gml_baseline_5T")


# ---------------------------------------------------------------- Environment Agency, England
EA = "https://environment.data.gov.uk/hydrology/id/"
EA_YEARS = (2020, 2021, 2022, 2023)
EA_MAX_KM = 20.0
# subset: (observed property of the station list, parameter of the measure, name, unit, stations drawn,
# step in seconds). The boreholes log every 15, 30 or 60 minutes, one cadence each: they are kept hourly.
EA_SUBSETS = {"ea_flow_15T": ("waterFlow", "flow", "flow", "m3/s", 200, 900),
              "ea_level_15T": ("waterLevel", "level", "level", "m", 150, 900),
              "ea_groundwater_H": ("groundwaterLevel", "level", "groundwater_level", "mAOD", 150, 3600)}
EA_BAD = ("Missing", "Suspect")


def ea_measure(station: dict, parameter: str):
    """The 15-minute measure of `parameter` at a station of the list, None when it has none."""
    for m in station.get("measures", []):
        if m.get("parameter") == parameter and m.get("period") == 900:
            return m["@id"].rsplit("/", 1)[1]
    return None


def ea_pairs(stations: list, gauges: list, parameter: str, n: int, skip=()) -> list:
    """n stations drawn among those with a 15-minute measure of `parameter`, each with the
    nearest rain gauge that has a 15-minute measure: [(station, measure, gauge measure, km)].
    The API does not tie a gauge to a station: the pairing is the straight distance on the
    British grid (easting, northing), and a station farther than EA_MAX_KM from any gauge is
    left out. `skip`: stations another subset holds."""
    place = lambda s: (float(s["easting"]), float(s["northing"])) if all(
        isinstance(s.get(k), (int, float)) for k in ("easting", "northing")) else None
    rain = sorted((ea_measure(g, "rainfall"), place(g)) for g in gauges if ea_measure(g, "rainfall") and place(g))
    if not rain:
        raise ValueError("no rain gauge with a 15-minute measure")
    spots = np.array([p for _, p in rain])
    found = []
    for s in sorted(stations, key=lambda s: str(s.get("notation"))):
        measure, at = ea_measure(s, parameter), place(s)
        if not measure or at is None or s.get("notation") in skip:
            continue
        km = np.hypot(spots[:, 0] - at[0], spots[:, 1] - at[1]) / 1000.0
        nearest = int(np.argmin(km))
        if km[nearest] <= EA_MAX_KM:
            found.append((str(s["notation"]), measure, rain[nearest][0], round(float(km[nearest]), 2)))
    rng = np.random.default_rng(SEED)
    return [found[i] for i in sorted(rng.choice(len(found), min(n, len(found)), replace=False))]


def ea_readings(frame, start: int, n: int, step: int = 900) -> np.ndarray:
    """A readings table (dateTime, value, quality) -> its values on a grid of n steps of `step`
    seconds from `start` (seconds): the readings taken on a step are kept, those marked missing
    or suspect are left out."""
    import pandas as pd
    frame = frame[~frame["quality"].isin(EA_BAD)]
    when = epoch(pd.to_datetime(frame["dateTime"], format="%Y-%m-%dT%H:%M:%S"))
    on = (when - start) % step == 0
    return on_grid(((when - start) // step)[on], pd.to_numeric(frame["value"], errors="coerce").to_numpy(dtype=np.float32)[on], n)


def ea_hydrology(raw: Path, out: Path) -> None:
    """River flow (200 stations) and river level (150) every 15 minutes, groundwater level (150 boreholes) every hour, in England over 2020-2023, each with the rainfall of the nearest gauge."""
    if all(done(out, s) for s in EA_SUBSETS):
        return
    import pandas as pd
    listed = lambda prop: json.loads(get(f"{EA}stations.json?observedProperty={prop}&_limit=20000"))["items"]
    gauges = listed("rainfall")
    start = seconds(f"{EA_YEARS[0]}-01-01")
    quarters = (seconds(f"{EA_YEARS[-1] + 1}-01-01") - start) // 900
    with_flow = set()
    for subset, (prop, parameter, name, unit, count, step) in EA_SUBSETS.items():
        stations = listed(prop)
        if prop == "waterFlow":
            with_flow = {s.get("notation") for s in stations}
        if done(out, subset):
            continue
        pairs = ea_pairs(stations, gauges, parameter, count, skip=with_flow if prop == "waterLevel" else ())
        measures = sorted({m for _, measure, gauge, _ in pairs for m in (measure, gauge)})
        jobs = [(f"{EA}measures/{m}/readings.csv?mineq-date={y}-01-01&max-date={y + 1}-01-01&_limit=2000000",
                 raw / "ea" / f"{m}_{y}.csv") for m in measures for y in EA_YEARS]
        missing = fetch_all(jobs)
        complete(subset, len(jobs), missing)

        def series(measure, step):
            tables = [pd.read_csv(p, usecols=["dateTime", "value", "quality"], dtype={"value": str, "quality": str})
                      for p in (raw / "ea" / f"{measure}_{y}.csv" for y in EA_YEARS) if p.exists()]
            n = quarters * 900 // step
            return ea_readings(pd.concat(tables), start, n, step) if tables else np.full(n, np.nan, dtype=np.float32)

        def rain(gauge, step):                         # quarter-hour totals, summed over the step (NaN if one is missing)
            return series(gauge, 900).reshape(-1, step // 900).sum(axis=1)

        items = ({"id": station, "start": start,
                  "channels": [(name, series(measure, step), unit, "target"), ("rainfall", rain(gauge, step), "mm", "known")]}
                 for station, measure, gauge, _ in pairs)
        emit_items(out, subset, items, "15T" if step == 900 else "H", "hydrology", "OGL-UK-3.0",
                   "https://environment.data.gov.uk/hydrology/")
        print(f"{subset}: {len(pairs)} stations, median distance to the gauge "
              f"{np.median([km for *_, km in pairs]):.1f} km", flush=True)


# ---------------------------------------------------------------- SNOTEL and SCAN (USDA NRCS)
AWDB = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/"
# element: (name, role); soil moisture comes at several depths (inches below the surface)
AWDB_DAILY = {"WTEQ": ("snow_water_equivalent", "target"), "SMS": ("soil_moisture", "target"),
              "SNWD": ("snow_depth", "past"), "PRCP": ("precipitation", "known"),
              "TAVG": ("temperature", "known"), "SRADV": ("solar_radiation", "known")}
AWDB_HOURLY = {"SMS": ("soil_moisture", "target"), "PRCP": ("precipitation", "known"),
               "TOBS": ("temperature", "known"), "SRADV": ("solar_radiation", "known")}
# subset: (network, duration, step in seconds, elements, slices of time asked one by one). The
# SCAN stations keep rain and radiation at the hourly rate only; long hourly slices time out.
AWDB_SUBSETS = {"snotel_D": ("SNTL", "DAILY", 86400, AWDB_DAILY, (("1978-10-01", "2025-09-30"),)),
                "scan_H": ("SCAN", "HOURLY", 3600, AWDB_HOURLY, (("2015-01-01", "2020-01-01"), ("2020-01-01", "2025-01-01")))}


def awdb_item(answers: list, elements: dict, step: int, zone: float = 0.0):
    """The answers of the AWDB data service for one station, one per slice of time ({"stationTriplet",
    "data": [{"stationElement": {"elementCode", "heightDepth", "ordinal", "storedUnitCode"},
    "values": [{"date", "value"}]}]}) -> one item on an axis of `step` seconds; the first sensor
    of each element and depth is kept, in the units of the source (inches, degrees Fahrenheit,
    percent). The source's clock is the local standard time of the station: `zone`, its hours
    from UTC, is taken off the start."""
    series = {}
    for answer in answers:
        for block in answer.get("data", []):
            element = block["stationElement"]
            code, depth = element["elementCode"], element.get("heightDepth")
            rows = [(v["date"].replace(" ", "T"), v["value"]) for v in block.get("values", []) if v.get("value") is not None]
            if code not in elements or element.get("ordinal", 1) != 1 or not rows:
                continue
            depth = abs(int(depth)) if depth is not None else None
            one = series.setdefault((list(elements).index(code), depth or 0), {
                "name": elements[code][0] if depth is None else f"{elements[code][0]}_{depth}in",
                "role": elements[code][1], "unit": element.get("storedUnitCode", ""), "at": [], "values": []})
            one["at"].append(np.array([r[0] for r in rows], dtype="datetime64[s]").astype(np.int64) // step)
            one["values"].append(np.array([r[1] for r in rows], dtype=np.float32))
    if not series:
        return None
    first = min(int(a.min()) for s in series.values() for a in s["at"])
    n = max(int(a.max()) for s in series.values() for a in s["at"]) - first + 1
    return {"id": answers[0]["stationTriplet"], "start": first * step - int(round(zone * 3600)),
            "channels": [(s["name"], on_grid(np.concatenate(s["at"]) - first, np.concatenate(s["values"]), n), s["unit"], s["role"])
                         for _, s in sorted(series.items())]}


def _awdb(raw: Path, out: Path, subset: str) -> None:
    if done(out, subset):
        return
    network, duration, step, elements, slices = AWDB_SUBSETS[subset]
    stations = sorted(json.loads(get(f"{AWDB}stations?stationTriplets=*:*:{network}&activeOnly=true")),
                      key=lambda s: s["stationTriplet"])
    asked = ",".join(f"{e}:*" if e == "SMS" else e for e in elements)
    jobs = {(s["stationTriplet"], lo): (
        f"{AWDB}data?stationTriplets={s['stationTriplet']}&elements={asked}&duration={duration}&beginDate={lo}&endDate={hi}",
        raw / "awdb" / f"{network}_{duration}" / f"{s['stationTriplet'].replace(':', '_')}_{lo}.json")
        for s in stations for lo, hi in slices}
    missing = fetch_all(list(jobs.values()), pause=0.2)
    complete(subset, len(jobs), missing)

    def items():
        for s in stations:
            answers = [a for lo, _ in slices for path in [jobs[s["stationTriplet"], lo][1]] if path.exists()
                       for a in json.loads(path.read_text())]
            item = awdb_item(answers, elements, step, float(s.get("dataTimeZone") or 0) if step < 86400 else 0.0) if answers else None
            if item is not None:
                yield item

    emit_items(out, subset, items(), "D" if step == 86400 else "H", "snow_soil", "public domain (US Government work)",
               "https://wcc.sc.egov.usda.gov/awdbRestApi/swagger-ui/index.html")


def snotel(raw: Path, out: Path) -> None:
    """Daily snow water equivalent and soil moisture at the 900 active SNOTEL stations of the western US, whole record, with precipitation, air temperature, snow depth and solar radiation."""
    _awdb(raw, out, "snotel_D")


def scan(raw: Path, out: Path) -> None:
    """Hourly soil moisture at five depths at the 200 active SCAN stations of the US, 2015-2024, with precipitation, air temperature and solar radiation."""
    _awdb(raw, out, "scan_H")


# ---------------------------------------------------------------- US Climate Reference Network
USCRN = "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/"
USCRN_YEARS = tuple(range(2010, 2025))
# The 38 columns of hourly02/headers.txt, by position: name, value, flag (None: none), unit, role.
USCRN_CHANNELS = (("soil_moisture_5cm", 28, None, "m3/m3", "target"), ("soil_moisture_10cm", 29, None, "m3/m3", "target"),
                  ("soil_moisture_20cm", 30, None, "m3/m3", "target"), ("soil_moisture_50cm", 31, None, "m3/m3", "target"),
                  ("soil_moisture_100cm", 32, None, "m3/m3", "target"), ("precipitation", 12, None, "mm", "known"),
                  ("temperature", 9, None, "degC", "known"), ("solar_radiation", 13, 14, "W/m2", "known"),
                  ("humidity", 26, 27, "%", "past"), ("surface_temperature", 20, 21, "degC", "past"))


def uscrn_year(text: str):
    """One station-year of the hourly product (38 columns separated by spaces, no header:
    WBANNO UTC_DATE UTC_TIME LST_DATE LST_TIME CRX_VN LONGITUDE LATITUDE T_CALC T_HR_AVG ...;
    -9999 or -99 for nothing; the time is the end of the hour, UTC) -> (hours since 1970 of
    the start of each row's hour [m], values [m, k]) with the channels of USCRN_CHANNELS."""
    import pandas as pd
    if not text.strip():
        return np.zeros(0, dtype=np.int64), np.zeros((0, len(USCRN_CHANNELS)), dtype=np.float32)
    table = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, dtype=str)
    stamp = pd.to_datetime(table[1] + table[2], format="%Y%m%d%H%M")
    when = epoch(stamp, "h") - 1
    values = np.full((len(table), len(USCRN_CHANNELS)), np.nan, dtype=np.float32)
    for k, (_, column, flag, _, _) in enumerate(USCRN_CHANNELS):
        x = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=np.float64)
        bad = ~np.isfinite(x) | (x <= -99)
        if flag is not None:
            bad |= pd.to_numeric(table[flag], errors="coerce").to_numpy(dtype=np.float64) != 0
        values[:, k] = np.where(bad, np.nan, x)
    return when, values


def uscrn(raw: Path, out: Path) -> None:
    """Hourly soil moisture at five depths at some 160 stations of the US Climate Reference Network, 2010-2024, with precipitation, air temperature, solar radiation, humidity and surface temperature."""
    if done(out, "uscrn_H"):
        return
    files = {}
    for year in USCRN_YEARS:
        page = get(f"{USCRN}{year}/").decode(errors="replace")
        for name in sorted(set(re.findall(rf'href="(CRNH0203-{year}-[^"]+\.txt)"', page))):
            files[name[len(f"CRNH0203-{year}-"):-4], year] = f"{USCRN}{year}/{name}"
    paths = {key: raw / "uscrn" / f"{key[0]}_{key[1]}.txt" for key in files}
    missing = fetch_all([(url, paths[key]) for key, url in files.items()], workers=4)
    complete("uscrn", len(files), missing)
    first = seconds(f"{USCRN_YEARS[0]}-01-01") // 3600
    n = seconds(f"{USCRN_YEARS[-1] + 1}-01-01") // 3600 - first

    def items():
        for station in sorted({key[0] for key in files}):
            grid = np.full((n, len(USCRN_CHANNELS)), np.nan, dtype=np.float32)
            for year in USCRN_YEARS:
                path = paths.get((station, year))
                if path is not None and path.exists():
                    when, values = uscrn_year(path.read_text(errors="replace"))
                    ok = (when >= first) & (when < first + n)
                    grid[when[ok] - first] = values[ok]
            yield {"id": station, "start": first * 3600,
                   "channels": [(name, grid[:, k], unit, role) for k, (name, _, _, unit, role) in enumerate(USCRN_CHANNELS)]}

    emit_items(out, "uscrn_H", items(), "H", "snow_soil", "public domain (US Government work)",
               "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/")


FETCHERS = {f.__name__: f for f in (caravan, camelsh, fluxnet, coops_tides, surfrad, solrad, gml_baseline,
                                    ea_hydrology, snotel, scan, uscrn, cdip_waves)}
