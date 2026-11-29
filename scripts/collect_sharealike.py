"""
Collectors of the fourth batch, sources under a share-alike licence (ODbL 1.0, CC BY-SA 4.0),
all in this one module so that they can be dropped together: ticket validations of the
Île-de-France network, the road, multimodal and bicycle counters of Paris, the car parks and
bicycle counters of Nantes, the bicycle counters of Rennes, the vital signs of intensive-care
monitors (MIMIC-III Waveform Database, numerics only), glucose with insulin and meals
(D1NAMO), and a hardware-in-the-loop industrial control testbed (HAI). Licences and
transformations: docs/DATA_d.md.

Counts written only when positive (multimodal counts) are 0 on a slot where their site has a
row of another kind and a hole elsewhere; everything else is never filled: a slot without a
reading is a hole. Sources that grow every day are cut at a fixed day (`*_END`), so that the
corpus comes out the same on every build.
"""

import datetime
import gzip
import io
import json
import re
import unicodedata
import urllib.error
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np

from collect_common import done, emit_items, fetch, get, seconds

DAY, HOUR = 86400, 3600
NO_DAY = np.iinfo(np.int64).min             # a day, an hour or a second that could not be read
ODBL, BY_SA = "ODbL-1.0", "CC-BY-SA-4.0"
SEED = 20261129


# ---------------------------------------------------------------- shared
def _plain(payload: bytes) -> bytes:
    """Opendatasoft portals answer gzip now and then to a client that did not ask for it."""
    return gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload


def _json(url: str):
    return json.loads(_plain(get(url)))


def _bytes(path: Path) -> bytes:
    return _plain(Path(path).read_bytes())


def _decode(payload: bytes) -> str:
    """The yearly files of one source come in UTF-16, UTF-8 (with or without mark) and Windows-1252."""
    if payload[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return payload.decode("utf-16")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("cp1252", "replace")


def _ascii(text: str) -> str:
    """Upper case without accents, single spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    return " ".join("".join(ch for ch in text if not unicodedata.combining(ch)).upper().split())


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _ascii(text).lower()).strip("_")


def _query(base: str, **clauses) -> str:
    return base + "?" + urllib.parse.urlencode(clauses, quote_via=urllib.parse.quote)


def _fetch_all(jobs, what: str, **kw):
    """[(url or None, path)] -> the paths, None where a file could not be had. A refusal (401,
    403, 429) stops the collector; more than a fifth of the files missing is an error; the
    counts are printed."""
    paths = []
    for url, path in jobs:
        if url is None:
            paths.append(None)
            continue
        try:
            paths.append(fetch(url, path, **kw))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                raise
            paths.append(None)
        except OSError:
            paths.append(None)
    came = sum(p is not None for p in paths)
    if (len(paths) - came) * 5 > len(paths):
        raise RuntimeError(f"{what}: {came} of {len(paths)} files came")
    print(f"{what}: {came} of {len(paths)} files", flush=True)
    return paths


def _utc_seconds(column) -> np.ndarray:
    """ISO stamps with an offset ("2015-01-01T00:00:00+00:00") -> seconds since 1970 in UTC,
    NO_DAY where there is none. Parsed once per distinct stamp."""
    import pandas as pd
    codes, uniques = pd.factorize(np.asarray(column, dtype=object))
    when = pd.to_datetime(pd.Series(uniques, dtype=object).astype(str), format="ISO8601", utc=True, errors="coerce")
    when = when.dt.tz_localize(None)
    stamps = np.where(when.isna(), NO_DAY, when.astype("datetime64[s]").astype("int64"))
    return np.concatenate([stamps, [NO_DAY]])[codes]


def grid_channels(item, slot, channel, value, items, channels, step: int, origin: int = 0, how: str = "sum",
                  zero_inside: bool = False):
    """Long rows (item code, slot, channel code, value) -> items on the grid of `step` seconds
    counted from `origin`. `items` are the ids, `channels` the (name, unit, role) of each
    channel code. An item runs from its first to its last row and carries the channels it has
    rows of. The rows of one (item, slot, channel) are added ("sum": a missing value among
    them counts for nothing; "all": the sum is missing when one of them is) or averaged
    ("mean"). A slot without a row is a hole; with `zero_inside` it is 0 where the item has a
    row of another channel, between the first and the last row of the channel."""
    import pandas as pd
    frame = pd.DataFrame({"i": np.asarray(item), "c": np.asarray(channel), "s": np.asarray(slot),
                          "v": np.asarray(value, dtype=np.float32)})
    groups = frame.groupby(["i", "c", "s"], sort=True)["v"]
    if how == "mean":
        table = groups.mean()
    else:
        table = groups.sum(min_count=1)
        if how == "all":
            table = table.where(groups.count() == groups.size())
    i, c, s = (table.index.get_level_values(k).to_numpy().astype(np.int64) for k in range(3))
    v = table.to_numpy(dtype=np.float32)
    bounds = np.flatnonzero(np.diff(i)) + 1
    for a, b in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(i)]])):
        if b == a:
            continue
        lo = int(s[a:b].min())
        n = int(s[a:b].max()) - lo + 1
        any_row = None
        if zero_inside:
            any_row = np.zeros(n, dtype=bool)
            any_row[s[a:b] - lo] = True
        out = []
        cuts = np.flatnonzero(np.diff(c[a:b])) + 1
        for ca, cb in zip(np.concatenate([[0], cuts]) + a, np.concatenate([cuts, [b - a]]) + a):
            grid = np.full(n, np.nan, dtype=np.float32)
            at = s[ca:cb] - lo
            if zero_inside:
                inside = any_row.copy()
                inside[:at[0]] = False
                inside[at[-1] + 1:] = False
                grid[inside] = 0.0
            grid[at] = v[ca:cb]
            name, unit, role = channels[int(c[ca])]
            out.append((name, grid, unit, role))
        yield {"id": str(items[int(i[a])]), "start": int(origin + lo * step), "channels": out}


# ---------------------------------------------------------------- ticket validations, Île-de-France
IDFM = "https://data.iledefrance-mobilites.fr/api/explore/v2.1/catalog/datasets/"
# network -> (history dataset, its file field, current-year datasets, code column, reference columns)
IDFM_NETWORKS = {
    "rail": ("histo-validations-reseau-ferre", "reseau_ferre",
             "validations-reseau-ferre-nombre-validations-par-jour-{}-trimestre", "CODE_STIF_ARRET",
             ("ID_REFA_LDA", "LDA", "ID_ZDC", "IDA")),
    "surface": ("histo-validations-reseau-surface", "reseau_de_surface",
                "validations-reseau-surface-nombre-validations-par-jour-{}-trimestre", "CODE_STIF_LIGNE",
                ("ID_GROUPOFLINES", "ID_GROUPOFLIGNE", "ID_GROUPOFLIGNES", "ID_GROUPOFLINE")),
}
IDFM_YEARS = tuple(range(2015, 2026))        # the yearly archives of the two history datasets
IDFM_QUARTERS = ("1er", "2eme", "3eme", "4eme")
IDFM_END = "2026-07-01"                      # first day left out (the current-year sets reached 2026-06-30 on 2026-11-29)
IDFM_UNDEFINED = "A00000"                    # "LIGNE NON DEFINIE": every line the validators could not name
# Ticket categories as the files write them (upper case, no accent) -> channel. The names
# changed in July 2023; only the three that kept their words are joined across the change.
IDFM_TITLES = {"NAVIGO": "navigo", "FORFAIT NAVIGO": "navigo", "IMAGINE R": "imagine_r", "AMETHYSTE": "amethyste",
               "AUTRE TITRE": "autres_titres", "AUTRES TITRES": "autres_titres", "TST": "tst", "FGT": "fgt",
               "NAVIGO JOUR": "navigo_jour", "CONTRAT SOLIDARITE TRANSPORT": "contrat_solidarite_transport",
               "FORFAITS COURTS": "forfaits_courts", "NON DEFINI": "non_defini", "?": "inconnu", "": "inconnu"}
IDFM_CHANNELS = ("navigo", "imagine_r", "amethyste", "tst", "fgt", "contrat_solidarite_transport", "navigo_jour",
                 "forfaits_courts", "autres_titres", "non_defini", "inconnu")


def idfm_files(payload: dict, field: str) -> dict:
    """The records of a history dataset (one per year, the archive in a file field) -> {year: url}."""
    return {int(r["annee"]): r[field]["url"] for r in payload["results"] if r.get(field)}


def idfm_table(text: str):
    """A yearly file or an export as a table of strings, header in upper case. The fields are
    separated by tabs or semicolons and never quoted in the yearly files, and the label of a
    stop or a line may hold the separator: the columns are counted from both ends."""
    import pandas as pd
    lines = text.splitlines()
    sep = "\t" if lines[0].count("\t") >= lines[0].count(";") else ";"
    names = [h.strip().strip('"').upper() for h in lines[0].split(sep)]
    free = [k for k, n in enumerate(names) if n.startswith("LIBELLE")]
    if len(free) != 1:
        raise ValueError(f"validations: one label column expected in {names}")
    p, n = free[0], len(names)
    rows = pd.Series([line for line in lines[1:] if line.strip()], dtype=object)
    left = rows.str.split(sep, n=p, expand=True)
    right = left[p].str.rsplit(sep, n=n - 1 - p, expand=True)
    frame = pd.concat([left.iloc[:, :p], right], axis=1)
    frame.columns = names
    return frame


_XLSX_CELL = re.compile(rb'<c r="([A-Z]+)(\d+)"([^>]*)>(?:<f[^>]*>[^<]*</f>)?'
                        rb'(?:<v>([^<]*)</v>|<is>(?:<t[^>]*>([^<]*)</t>)?</is>)?')


def xlsx_table(book: bytes):
    """The first sheet of an .xlsx workbook as a table of strings, its first row as the header
    in upper case. No spreadsheet library in the environment: the XML of the sheet is read
    cell by cell (shared strings, inline strings, numbers as written)."""
    import html
    import pandas as pd
    with zipfile.ZipFile(io.BytesIO(book)) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in re.findall(rb"<si>(.*?)</si>", z.read("xl/sharedStrings.xml"), re.S):
                shared.append(html.unescape(b"".join(re.findall(rb"<t[^>]*>([^<]*)</t>", si)).decode("utf-8")))
        sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]
        letters, rows, cols, values = {}, [], [], []
        with z.open(sheet) as f:
            tail = b""
            while True:
                chunk = f.read(1 << 24)
                body = tail + chunk
                if chunk:                               # cells are cut at a row's end, never inside one
                    cut = body.rfind(b"</row>")
                    if cut < 0:
                        tail = body
                        continue
                    body, tail = body[:cut], body[cut:]
                r, c, v = [], [], []
                for col, row, attrs, number, inline in _XLSX_CELL.findall(body):
                    if col not in letters:
                        k = 0
                        for ch in col:
                            k = k * 26 + ch - 64
                        letters[col] = k - 1
                    r.append(int(row))
                    c.append(letters[col])
                    v.append(shared[int(number)] if b't="s"' in attrs
                             else html.unescape((inline or number).decode("utf-8")))
                rows.append(np.array(r, dtype=np.int64))
                cols.append(np.array(c, dtype=np.int64))
                values.append(np.array(v, dtype=object) if v else np.empty(0, dtype=object))
                if not chunk:
                    break
    rows, cols, values = np.concatenate(rows), np.concatenate(cols), np.concatenate(values)
    if not len(rows):
        raise ValueError("xlsx: no cell in the first sheet")
    table = np.full((int(rows.max()), int(cols.max()) + 1), "", dtype=object)
    table[rows - 1, cols] = values
    return pd.DataFrame(table[1:], columns=[str(h).strip().upper() for h in table[0]])


def idfm_days(column) -> np.ndarray:
    """Days as the files write them (01/07/2023, 01/01/25, 2026-01-12, a spreadsheet day
    number) -> days since 1970, NO_DAY where unreadable."""
    import pandas as pd
    codes, uniques = pd.factorize(np.asarray(column, dtype=object))
    days = np.full(len(uniques) + 1, NO_DAY, dtype=np.int64)        # the last one is for a missing value
    for k, text in enumerate(uniques):
        text = str(text).strip()
        try:
            if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", text):
                year = int(m.group(3)) + (2000 if len(m.group(3)) == 2 else 0)
                day = datetime.date(year, int(m.group(2)), int(m.group(1)))
            elif m := re.match(r"(\d{4})-(\d{2})-(\d{2})", text):
                day = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            elif re.fullmatch(r"\d{5}(\.0+)?", text):
                days[k] = int(float(text)) - 25569              # day number of a spreadsheet: 25569 is 1970-01-01
                continue
            else:
                continue
        except ValueError:
            continue
        days[k] = day.toordinal() - 719163
    return days[codes]


def _codes(column):
    """Codes as text: no surrounding blank or quote, no leading zero, no ".0" ("003", "3  " and
    "64405.0" are 3, 3 and 64405 in other years)."""
    import pandas as pd
    text = pd.Series(np.asarray(column, dtype=object)).astype(str).str.strip().str.strip('"').str.strip()
    return text.str.replace(r"\.0+$", "", regex=True).str.replace(r"^0+(?=\d)", "", regex=True)


def idfm_counts(column) -> np.ndarray:
    """Counts as the files write them ("117", "        115", "2 093" with a plain or a
    non-breaking space between the thousands) -> numbers, missing for "Moins de 5" and for an
    empty cell. Anything else is an error: a count that is not read would pass for a masked one."""
    import pandas as pd
    codes, uniques = pd.factorize(np.asarray(column, dtype=object))
    values = np.full(len(uniques) + 1, np.nan, dtype=np.float32)
    unread = []
    for k, text in enumerate(uniques):
        text = re.sub(r"\s+", "", str(text))
        if re.fullmatch(r"\d+([.,]0+)?", text):
            values[k] = float(text.replace(",", "."))
        elif text and text.upper() != "MOINSDE5":
            unread.append(str(uniques[k]))
    if unread:
        raise ValueError(f"validations: counts that are not numbers: {unread[:5]} ({len(unread)} distinct)")
    return values[codes]


def idfm_rows(frame, network: str):
    """A table of validations (idfm_table, xlsx_table) -> rows (place, ref, day, title, count):
    the stop as the validators code it (carrier_network_stop) with the reference id of the
    place beside it, or the line (its reference id); the day; the ticket category as a
    channel number; the count, missing where the file writes "Moins de 5". Rows without a
    readable day, and the lines the validators could not name, are left out."""
    import pandas as pd
    code, refs = IDFM_NETWORKS[network][3:]
    ref = [c for c in refs if c in frame.columns]
    when = [c for c in ("JOUR", "DATE") if c in frame.columns]         # "Date" in one workbook of 2025
    wanted = ["CODE_STIF_TRNS", "CODE_STIF_RES", code, "CATEGORIE_TITRE", "NB_VALD"]
    if len(ref) != 1 or len(when) != 1 or any(c not in frame.columns for c in wanted):
        raise ValueError(f"validations ({network}): columns {list(frame.columns)}")
    ref = _codes(frame[ref[0]])
    ref = ref.where(ref.str.fullmatch(r"[A-Za-z0-9]+") & (ref != "nan"), "")
    if network == "rail":
        place = _codes(frame["CODE_STIF_TRNS"]) + "_" + _codes(frame["CODE_STIF_RES"]) + "_" + _codes(frame[code])
    else:
        place = ref
    titles = pd.Series(np.asarray(frame["CATEGORIE_TITRE"], dtype=object)).fillna("").astype(str).map(_ascii)
    unknown = sorted(set(titles.unique()) - set(IDFM_TITLES))
    if unknown:
        raise ValueError(f"validations ({network}): ticket categories never seen: {unknown}")
    rows = pd.DataFrame({
        "place": place.to_numpy(dtype=object), "ref": ref.to_numpy(dtype=object), "day": idfm_days(frame[when[0]]),
        "title": titles.map(lambda t: IDFM_CHANNELS.index(IDFM_TITLES[t])).to_numpy(dtype=np.int8),
        "count": idfm_counts(frame["NB_VALD"])})
    keep = rows["day"] != NO_DAY
    if network == "surface":
        keep &= ~rows["place"].isin(["", IDFM_UNDEFINED])
    return rows[keep.to_numpy()].reset_index(drop=True)


def stop_keys(places, refs) -> list:
    """Item of each distinct (stop code, reference id) pair of the rail network. A stop code
    that goes with one reference over all the files is one item, with or without it (the
    reference is "?" or empty on some rows of the first years). A code that covers several
    places (the stops of tram T13 share theirs) gives one item per reference, and its rows
    without a reference belong to none (None)."""
    known = {}
    for place, ref in zip(places, refs):
        if ref:
            known.setdefault(place, set()).add(ref)
    keys = []
    for place, ref in zip(places, refs):
        if len(known.get(place, ())) <= 1:
            keys.append(place)
        else:
            keys.append(f"{place}_{ref}" if ref else None)
    return keys


def _quarters(days) -> set:
    """(year, quarter) of each of the days."""
    months = np.unique(np.asarray(days)).astype(np.int64).astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    return {(1970 + int(m) // 12, int(m) % 12 // 3 + 1) for m in months}


def _idfm(raw: Path, out: Path, network: str) -> None:
    import pandas as pd
    subset = f"idfm_{network}_D"
    if done(out, subset):
        return
    history, field, current = IDFM_NETWORKS[network][:3]
    files = idfm_files(_json(IDFM + history + "/records?limit=100"), field)
    yearly = _fetch_all([(files.get(y), raw / "idfm" / f"{network}_{y}.zip") for y in IDFM_YEARS],
                        f"{subset}, yearly archives", timeout=1800)
    recent = _fetch_all([(IDFM + current.format(q) + "/exports/csv", raw / "idfm" / f"{network}_current_{q}.csv")
                         for q in IDFM_QUARTERS], f"{subset}, current sets", timeout=1800)
    index, parts, covered, counts = {}, [], np.empty(0, dtype=np.int64), {"rows": 0, "masked": 0, "repeated": 0}
    end = seconds(IDFM_END) // DAY

    def add(frame):
        """The rows of a table, but for the days a table read before it holds (the current
        sets repeat quarters of the archives) and the days from IDFM_END on -> its days."""
        rows = idfm_rows(frame, network)
        again = np.isin(rows["day"], covered)
        counts["repeated"] += int(again.sum())
        rows = rows[~again & (rows["day"] < end).to_numpy()]
        if not len(rows):
            return np.empty(0, dtype=np.int64)
        codes, uniques = pd.factorize(rows["place"] + "|" + rows["ref"])
        ids = np.array([index.setdefault(u, len(index)) for u in uniques], dtype=np.int32)
        parts.append((ids[codes], rows["day"].to_numpy(dtype=np.int32), rows["title"].to_numpy(),
                      rows["count"].to_numpy()))
        counts["rows"] += len(rows)
        counts["masked"] += int(rows["count"].isna().sum())
        return np.unique(rows["day"].to_numpy())

    for path in yearly:
        if path is None:
            continue
        with zipfile.ZipFile(path) as z:
            members = sorted(n for n in z.namelist() if "_NB_" in n.upper() and not n.startswith("__MACOSX")
                             and n.lower().endswith((".csv", ".txt", ".xlsx")))
            if not members:
                raise ValueError(f"{path.name}: no table of daily validations among {z.namelist()}")
            for name in members:
                payload = z.read(name)
                table = xlsx_table(payload) if name.lower().endswith(".xlsx") else idfm_table(_decode(payload))
                covered = np.union1d(covered, add(table))
    for path in recent:
        if path is not None:
            covered = np.union1d(covered, add(idfm_table(_decode(_bytes(path)))))
    pair, day, title, count = (np.concatenate([p[k] for p in parts]) for k in range(4))
    pairs = [u.split("|") for u in index]
    keys = stop_keys(*zip(*pairs)) if network == "rail" else [p[0] for p in pairs]
    names = sorted({k for k in keys if k is not None})
    where = {k: n for n, k in enumerate(names)}
    item = np.array([-1 if k is None else where[k] for k in keys], dtype=np.int32)[pair]
    kept = item >= 0
    first = seconds(f"{IDFM_YEARS[0]}-01-01") // DAY
    expected = _quarters(np.arange(first, end))
    missing = sorted(expected - _quarters(day))
    if len(missing) * 5 > len(expected):
        raise RuntimeError(f"{subset}: quarters without a row: {missing}")
    print(f"{subset}: {counts['rows']} rows, {counts['masked']} under the publication threshold, "
          f"{counts['repeated']} of days already read, {int((~kept).sum())} without an item, "
          f"{len(expected) - len(missing)} of {len(expected)} quarters"
          + (f" (none of {missing})" if missing else ""), flush=True)
    channels = [(name, "validations", "target") for name in IDFM_CHANNELS]
    emit_items(out, subset, grid_channels(item[kept], day[kept], title[kept], count[kept], names, channels, DAY),
               "D", "transport", ODBL, f"https://data.iledefrance-mobilites.fr/explore/dataset/{history}/")


def idfm_rail(raw: Path, out: Path) -> None:
    """Daily ticket validations at each rail stop of the Île-de-France network (metro, RER, trains, trams) by ticket category, 2015 to mid-2026."""
    _idfm(raw, out, "rail")


def idfm_surface(raw: Path, out: Path) -> None:
    """Daily ticket validations on each bus and tram line of the Île-de-France surface network by ticket category, 2015 to mid-2026."""
    _idfm(raw, out, "surface")


# ---------------------------------------------------------------- Paris: permanent road counters
PARIS = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/"
ROAD = PARIS + "comptages-routiers-permanents-historique/attachments/opendata_txt_{}_zip"
ROAD_YEARS = tuple(range(2010, 2026))        # one archive of weekly files per year
ROAD_ARCS = 1500                             # arcs drawn among those of the first week of each year (about 3,700)


def _road_table(source):
    """A weekly file (iu_ac;libelle;iu_nd_amont;libelle_nd_amont;iu_nd_aval;libelle_nd_aval;
    t_1h;q;k;etat_trafic;etat_barre;dessin) -> arc, stamp in seconds, flow, occupancy."""
    import pyarrow as pa
    import pyarrow.csv as pc
    table = pc.read_csv(source, parse_options=pc.ParseOptions(delimiter=";"), convert_options=pc.ConvertOptions(
        include_columns=["iu_ac", "t_1h", "q", "k"], timestamp_parsers=["%Y-%m-%d %H:%M:%S"],
        column_types={"iu_ac": pa.string(), "t_1h": pa.timestamp("s"), "q": pa.float32(), "k": pa.float32()}))
    return (table.column("iu_ac").to_numpy(), table.column("t_1h").cast(pa.int64()).fill_null(-1).to_numpy(),
            table.column("q").to_numpy(), table.column("k").to_numpy())


def road_arcs(names) -> np.ndarray:
    """Arc identifiers as written -> integers, -1 for one that is not a number."""
    import pandas as pd
    return pd.to_numeric(pd.Series(np.asarray(names, dtype=object)), errors="coerce").fillna(-1).to_numpy(dtype=np.int64)


def road_hours(arc, stamp, chosen: np.ndarray, first: int, hours: int):
    """Rows of a weekly file -> (row of the arc in the sorted `chosen`, hour counted from
    `first`, positions of the rows kept). The files stamp an hour with its end (a year runs
    from 01:00 on 1 January to 00:00 on the next): the hour is counted from its beginning."""
    arc = road_arcs(arc)
    at = np.searchsorted(chosen, arc)
    hour = (np.asarray(stamp, dtype=np.int64) - HOUR) // HOUR - first
    keep = (at < len(chosen)) & (hour >= 0) & (hour < hours)
    keep[keep] = chosen[at[keep]] == arc[keep]
    return at[keep], hour[keep], np.flatnonzero(keep)


def road_items(chosen, dense: np.ndarray, start: int):
    """dense [arc, hour, (flow, occupancy)] -> items, each from its first to its last reading."""
    for a, arc in enumerate(chosen):
        seen = np.flatnonzero(np.isfinite(dense[a]).any(axis=1))
        if not len(seen):
            continue
        lo, hi = int(seen[0]), int(seen[-1]) + 1
        yield {"id": f"arc{int(arc)}", "start": int(start + lo * HOUR),
               "channels": [("flow", dense[a, lo:hi, 0], "veh/h", "target"),
                            ("occupancy", dense[a, lo:hi, 1], "%", "past")]}


def paris_road(raw: Path, out: Path) -> None:
    """Hourly flow and occupancy rate of 1,500 road arcs of Paris drawn among its permanent counters, 2010 to 2025."""
    subset = "paris_road_H"
    if done(out, subset):
        return
    paths = _fetch_all([(ROAD.format(y), raw / "paris_road" / f"{y}.zip") for y in ROAD_YEARS], subset, timeout=3600)

    def member(path, z, name):
        """A member of an archive, open for reading. Some years are packed with a method the
        standard library does not read (Deflate64): those go through the `unzip` tool."""
        try:
            return z.open(name)
        except NotImplementedError:
            import subprocess
            return io.BytesIO(subprocess.run(["unzip", "-p", str(path), name], check=True, capture_output=True).stdout)

    weekly = lambda z: sorted(n for n in z.namelist() if n.lower().endswith(".txt"))
    seen = set()
    for path in paths:                                  # the arcs of the first week of each year
        if path is not None:
            with zipfile.ZipFile(path) as z, member(path, z, weekly(z)[0]) as f:
                seen |= set(np.unique(road_arcs(_road_table(f)[0])).tolist())
    arcs = np.array(sorted(seen - {-1}), dtype=np.int64)
    rng = np.random.default_rng(SEED)
    chosen = np.sort(arcs[rng.choice(len(arcs), min(ROAD_ARCS, len(arcs)), replace=False)])
    first = seconds(f"{ROAD_YEARS[0]}-01-01") // HOUR
    hours = seconds(f"{ROAD_YEARS[-1] + 1}-01-01") // HOUR - first
    dense = np.full((len(chosen), hours, 2), np.nan, dtype=np.float32)
    files = 0
    for path in paths:
        if path is None:
            continue
        with zipfile.ZipFile(path) as z:
            for name in weekly(z):
                with member(path, z, name) as f:
                    arc, stamp, q, k = _road_table(f)
                at, hour, rows = road_hours(arc, stamp, chosen, first, hours)
                dense[at, hour, 0] = q[rows]
                dense[at, hour, 1] = k[rows]
                files += 1
    print(f"{subset}: {len(chosen)} arcs drawn among {len(arcs)}, {files} weekly files", flush=True)
    emit_items(out, subset, road_items(chosen, dense, first * HOUR), "H", "transport", ODBL,
               "https://opendata.paris.fr/explore/dataset/comptages-routiers-permanents-historique/")


# ---------------------------------------------------------------- Paris: bicycle counters
BIKES = PARIS + "comptage-velo-historique-donnees-compteurs/attachments"
BIKE_YEARS = tuple(range(2016, 2026))
BIKE_DEAD_HOURS = 168                        # a sensor that counts 0 for a week on end is not counting
_BIKE_STAMP = r"^(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d:\d\d)(?:\.\d+)?\s*(?:([+-])(\d\d):?(\d\d))?$"


def bike_archives(payload: dict) -> dict:
    """The attachments of the history dataset -> {year: url} of the hourly counts (their ids
    follow three patterns over the years; the archives of the counting sites are another table)."""
    found = {}
    for a in payload["attachments"]:
        m = re.fullmatch(r"(\d{4})[-_]comptage-velo-donnees-compteurs(\.csv)?\.zip", a["metas"]["title"])
        if m:
            found[int(m.group(1))] = a["metas"]["url"]
    return found


def local_hours(column, zone: str = "Europe/Paris") -> np.ndarray:
    """Stamps of the bicycle archives -> hours since 1970 in UTC, NO_DAY where there is none.
    Some years write the offset ("2018-11-29T01:00:00+01:00", "2024-01-02 19:00:00.000 +0100"),
    others the local clock alone ("2016-01-01T00:00:00"). On that clock the hour skipped in
    March is written with a count of 0 and the hour repeated in October holds two hours of
    counts: both are left out."""
    import pandas as pd
    codes, uniques = pd.factorize(np.asarray(column, dtype=object))
    parts = pd.Series(uniques, dtype=object).astype(str).str.strip().str.extract(_BIKE_STAMP)
    hours = np.full(len(uniques) + 1, NO_DAY, dtype=np.int64)
    ok = parts[0].notna().to_numpy()
    naive = pd.to_datetime(parts[0][ok] + " " + parts[1][ok], format="%Y-%m-%d %H:%M:%S")
    sign = parts[2][ok]
    offset = (sign.map({"+": 1, "-": -1}).fillna(0) * (pd.to_numeric(parts[3][ok]).fillna(0) * 3600
                                                       + pd.to_numeric(parts[4][ok]).fillna(0) * 60)).to_numpy(np.int64)
    local = naive.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
    plain = sign.isna().to_numpy()
    lost = plain & local.isna().to_numpy()
    stamp = np.where(plain, local.fillna(naive).astype("datetime64[s]").astype("int64").to_numpy(),
                     naive.astype("datetime64[s]").astype("int64").to_numpy() - offset)
    hours[np.flatnonzero(ok)] = np.where(lost, NO_DAY, stamp // HOUR)
    return hours[codes]


def bike_rows(frame):
    """Rows of a yearly archive (counter id, counter name, count, stamp; all text) -> rows
    (name, hour, count). The identifier of a counter is written three ways over the years
    and its name barely moves: the name, in lower case with single spaces, is the item. Rows
    repeated for one identifier and hour count once. The archives of 2016 and 2017 were
    rebuilt with the counters installed later in them, counting 0 all year, and a sensor
    under its former identifier goes on at 0 beside its new one: the zeros of an identifier
    that last BIKE_DEAD_HOURS hours or more are left out."""
    import pandas as pd
    frame = frame.dropna(subset=["id", "name", "stamp"]).drop_duplicates(["id", "stamp"])
    name = pd.Series(np.asarray(frame["name"], dtype=object)).astype(str).map(lambda s: " ".join(s.split()).casefold())
    rows = pd.DataFrame({"id": np.asarray(frame["id"], dtype=object), "name": name.to_numpy(dtype=object),
                         "hour": local_hours(frame["stamp"]),
                         "count": pd.to_numeric(pd.Series(np.asarray(frame["count"], dtype=object)), errors="coerce")
                         .to_numpy(dtype=np.float32)})
    rows = rows[rows["hour"] != NO_DAY].sort_values(["id", "hour"], kind="stable").reset_index(drop=True)
    zero = rows["count"] == 0
    run = ((rows["id"] != rows["id"].shift()) | (zero != zero.shift()) | (rows["hour"] != rows["hour"].shift() + 1)).cumsum()
    dead = zero & (run.groupby(run).transform("size") >= BIKE_DEAD_HOURS)
    return rows.loc[~dead, ["name", "hour", "count"]].reset_index(drop=True)


def _bike_frame(path: Path):
    """The csv of a yearly archive: separator, quoting and encoding change with the year; the
    columns read keep their place (identifier, name, site id, site name, count, stamp)."""
    import pandas as pd
    with zipfile.ZipFile(path) as z:
        name = sorted(n for n in z.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX"))[0]
        with z.open(name) as f:
            head = f.read(1 << 16)
        try:
            head.decode("utf-8")
            encoding = "utf-8-sig"
        except UnicodeDecodeError as e:
            encoding = "utf-8-sig" if e.start > len(head) - 4 else "cp1252"
        first = head.split(b"\n", 1)[0]
        with z.open(name) as f:
            return pd.read_csv(f, sep=";" if first.count(b";") > first.count(b",") else ",", usecols=[0, 1, 4, 5],
                               header=0, names=["id", "name", "count", "stamp"], dtype=str, encoding=encoding,
                               encoding_errors="replace")


def paris_bikes(raw: Path, out: Path) -> None:
    """Hourly bicycle counts of the permanent counters of Paris, 2016 to 2025."""
    import pandas as pd
    subset = "paris_bikes_H"
    if done(out, subset):
        return
    archives = bike_archives(_json(BIKES))
    paths = _fetch_all([(archives.get(y), raw / "paris_bikes" / f"{y}.zip") for y in BIKE_YEARS], subset, timeout=1800)
    rows = pd.concat([bike_rows(_bike_frame(p)) for p in paths if p is not None], ignore_index=True)
    codes, names = pd.factorize(rows["name"], sort=True)
    print(f"{subset}: {len(rows)} hourly rows, {len(names)} counters by name", flush=True)
    emit_items(out, subset, grid_channels(codes, rows["hour"], np.zeros(len(rows), dtype=np.int8), rows["count"],
                                          list(names), [("count", "bicycles", "target")], HOUR, how="all"),
               "H", "transport", ODBL, "https://opendata.paris.fr/explore/dataset/comptage-velo-historique-donnees-compteurs/")


# ---------------------------------------------------------------- Paris: multimodal counting sites
MULTIMODAL = PARIS + "comptage-multimodal-comptages/exports/parquet"
MULTIMODAL_YEARS = tuple(range(2020, 2027))
MULTIMODAL_END = "2026-11-01"                # first day left out
MODES = {"TROTTINETTES + VELOS": "scooters_and_bicycles", "TROTTINETTES": "scooters", "VELOS": "bicycles",
         "2 ROUES MOTORISEES": "motorcycles", "VEHICULES LEGERS < 3,5T": "light_vehicles",
         "VEHICULES LOURDS > 3,5T": "heavy_vehicles", "AUTOBUS ET AUTOCARS": "buses", "VAN": "vans"}


def multimodal_rows(frame):
    """Rows of the export (id_trajectoire, t, mode, nb_usagers) -> rows (site and trajectory,
    hour in UTC, channel number, users). The table holds a few hundred broken rows (a site
    number as mode, the year 1 or 2011): a row is kept when its mode is one of the eight
    and its hour lies in the years asked."""
    import pandas as pd
    names = list(MODES.values())
    mode = pd.Series(np.asarray(frame["mode"], dtype=object)).fillna("").astype(str).map(_ascii).map(MODES)
    when = pd.to_datetime(frame["t"], utc=True, errors="coerce").dt.tz_localize(None)
    lo, hi = pd.Timestamp(f"{MULTIMODAL_YEARS[0]}-01-01"), pd.Timestamp(MULTIMODAL_END)
    when = pd.Series(when.to_numpy())
    keep = (mode.notna() & when.notna() & (when >= lo) & (when < hi)).to_numpy() & frame["id_trajectoire"].notna().to_numpy()
    hour = when[keep].astype("datetime64[s]").astype("int64").to_numpy() // HOUR
    return pd.DataFrame({"site": np.asarray(frame["id_trajectoire"], dtype=object)[keep], "hour": hour,
                         "mode": mode[keep].map(names.index).to_numpy(dtype=np.int8),
                         "users": pd.to_numeric(frame["nb_usagers"], errors="coerce").to_numpy(dtype=np.float32)[keep]})


def paris_multimodal(raw: Path, out: Path) -> None:
    """Hourly counts by mode (bicycles, scooters, motorcycles, light and heavy vehicles, buses, vans) at the thermal-camera sites of Paris, per trajectory, 2020 to October 2026."""
    import pandas as pd
    subset = "paris_multimodal_H"
    if done(out, subset):
        return
    jobs = []
    for y in MULTIMODAL_YEARS:
        last = min(f"{y + 1}-01-01", MULTIMODAL_END)
        jobs.append((_query(MULTIMODAL, select="id_trajectoire,t,mode,nb_usagers",
                            where=f"t >= date'{y}-01-01' and t < date'{last}'"),
                     raw / "paris_multimodal" / f"{y}.parquet"))
    paths = _fetch_all(jobs, subset, timeout=3600)
    read = [pd.read_parquet(io.BytesIO(_bytes(p))) for p in paths if p is not None]
    rows = pd.concat([multimodal_rows(f) for f in read], ignore_index=True)
    codes, names = pd.factorize(rows["site"], sort=True)
    print(f"{subset}: {len(rows)} rows kept of {sum(len(f) for f in read)}, {len(names)} trajectories", flush=True)
    channels = [(name, "users", "target") for name in MODES.values()]
    emit_items(out, subset, grid_channels(codes, rows["hour"], rows["mode"], rows["users"], list(names), channels,
                                          HOUR, zero_inside=True),
               "H", "transport", ODBL, "https://opendata.paris.fr/explore/dataset/comptage-multimodal-comptages/")


# ---------------------------------------------------------------- Nantes: car parks, bicycle counters
NANTES = "https://data.nantesmetropole.fr/api/explore/v2.1/catalog/datasets/244400404_"
NANTES_PARKING = {
    "nantes_parking_H": ("parkings-publics-nantes-statistiques-occupation-", ("2010-2014", "2015-2019", "2020", "2023-2025")),
    "nantes_park_and_ride_H": ("parcs-relais-nantes-metropole-statistiques-occupation-", ("2019", "2020", "2023", "2025")),
}
NANTES_BIKES = "comptages-velo-nantes-metropole"
NANTES_BIKES_END = "2026-11-01"              # first day left out
NANTES_HOURS = [f"{h:02d}" for h in range(24)]


def parking_rows(frame):
    """Rows of an occupancy table (appellation, horodatage, code_type_usager,
    occupation_nb_vehicules, and idobj or equipub_id, sometimes code_parking; all text) ->
    rows (car park, hour in UTC, kind of user, vehicles inside). The car park is its object
    number, or its code where the number is missing. The kind of user is written in words
    until 2019 and as a number from 2020: both are kept as written, no table says which
    number is which word."""
    import pandas as pd
    number = next((c for c in ("idobj", "equipub_id") if c in frame.columns), None)
    park = _codes(frame[number]) if number else pd.Series([""] * len(frame))
    park = park.where(park.str.fullmatch(r"\d+"), "")
    if "code_parking" in frame.columns:
        code = pd.Series(np.asarray(frame["code_parking"], dtype=object)).fillna("").astype(str).str.strip()
        park = park.where(park != "", ("code_" + code).where(code != "", ""))
    kind = pd.Series(np.asarray(frame["code_type_usager"], dtype=object)).fillna("").astype(str).map(_slug)
    kind = kind.where(~kind.str.fullmatch(r"\d+"), "type_" + kind)
    stamp = _utc_seconds(frame["horodatage"])
    rows = pd.DataFrame({"park": park.where(stamp != NO_DAY, "").to_numpy(dtype=object), "hour": stamp // HOUR,
                         "kind": kind.to_numpy(dtype=object),
                         "vehicles": pd.to_numeric(pd.Series(np.asarray(frame["occupation_nb_vehicules"], dtype=object)),
                                                   errors="coerce").to_numpy(dtype=np.float32)})
    return rows[(rows["park"] != "") & (rows["kind"] != "")].reset_index(drop=True)


def nantes_parking(raw: Path, out: Path) -> None:
    """Hourly occupancy of the public car parks (2010 to 2025) and park-and-rides (2019 to 2025) of Nantes by kind of user."""
    import pandas as pd
    for subset, (stem, spans) in NANTES_PARKING.items():
        if done(out, subset):
            continue
        paths = _fetch_all([(NANTES + stem + span + "/exports/csv", raw / "nantes" / f"{stem}{span}.csv") for span in spans],
                           subset, timeout=3600)
        wanted = ("horodatage", "code_type_usager", "occupation_nb_vehicules", "idobj", "equipub_id", "code_parking")
        rows = pd.concat([parking_rows(pd.read_csv(io.BytesIO(_bytes(p)), sep=";", dtype=str, encoding="utf-8-sig",
                                                   usecols=lambda c: c in wanted)) for p in paths if p is not None],
                         ignore_index=True)
        parks, names = pd.factorize(rows["park"], sort=True)
        kinds, labels = pd.factorize(rows["kind"], sort=True)
        print(f"{subset}: {len(rows)} rows, {len(names)} car parks, kinds of user {list(labels)}", flush=True)
        emit_items(out, subset, grid_channels(parks, rows["hour"], kinds, rows["vehicles"], list(names),
                                              [(k, "vehicles", "target") for k in labels], HOUR, how="mean"),
                   "H", "transport", ODBL, f"https://data.nantesmetropole.fr/explore/dataset/244400404_{stem}{spans[-1]}/")


def nantes_bike_items(frame):
    """Rows of the bicycle counts (boucle_num;jour;00;...;23;total;probabilite_presence_anomalie;
    jour_de_la_semaine;boucle_libelle;dateformat;vacances_zone_b), one per loop and day, ->
    one item per loop on the hours of the local clock, 24 per day: the count, and whether the
    day lies in the school holidays of the loop's zone (known in advance). A day without a
    row is a hole in both."""
    import pandas as pd
    day = idfm_days(frame["jour"])
    frame = frame.assign(day=day)[day != NO_DAY].sort_values(["boucle_num", "day"])
    for loop, g in frame.groupby("boucle_num", sort=True):
        g = g.drop_duplicates("day")
        at = (g["day"] - g["day"].iloc[0]).to_numpy()
        counts = np.full((int(at[-1]) + 1, 24), np.nan, dtype=np.float32)
        counts[at] = g[NANTES_HOURS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        holiday = np.full((len(counts), 24), np.nan, dtype=np.float32)
        said = g["vacances_zone_b"].fillna("").astype(str).str.strip()
        holiday[at] = np.where(said == "", np.nan, (said != "Hors Vacances").astype(np.float32))[:, None]
        yield {"id": f"loop{str(loop).strip()}", "start": int(g["day"].iloc[0]) * DAY,
               "channels": [("count", counts.reshape(-1), "bicycles", "target"),
                            ("school_holiday", holiday.reshape(-1), "", "known")]}


def nantes_bikes(raw: Path, out: Path) -> None:
    """Hourly bicycle counts of the counting loops of Nantes with the school-holiday calendar, 2020 to October 2026."""
    import pandas as pd
    subset = "nantes_bikes_H"
    if done(out, subset):
        return
    path = fetch(_query(NANTES + NANTES_BIKES + "/exports/csv", where=f"jour < date'{NANTES_BIKES_END}'"),
                 raw / "nantes" / "comptages-velo.csv", timeout=1800)
    frame = pd.read_csv(io.BytesIO(_bytes(path)), sep=";", dtype=str, encoding="utf-8-sig")
    emit_items(out, subset, nantes_bike_items(frame), "H", "transport", ODBL,
               f"https://data.nantesmetropole.fr/explore/dataset/244400404_{NANTES_BIKES}/")


# ---------------------------------------------------------------- Rennes: bicycle counters
RENNES = "https://data.rennesmetropole.fr/api/explore/v2.1/catalog/datasets/eco-counter-data/exports/csv"
RENNES_END = "2026-07-01"                    # first day left out (the table stops on 2026-07-06)


def counter_rows(frame):
    """Rows of the counters of Rennes (date;isodate;counts;status;id;name;sens;counter;geo;
    `date` in UTC) -> rows (counter id, hour in UTC, count)."""
    import pandas as pd
    frame = frame.dropna(subset=["date", "id"])
    stamp = _utc_seconds(frame["date"])
    rows = pd.DataFrame({"id": _codes(frame["id"]).to_numpy(dtype=object), "hour": stamp // HOUR,
                         "count": pd.to_numeric(frame["counts"], errors="coerce").to_numpy(dtype=np.float32)})
    return rows[stamp != NO_DAY].reset_index(drop=True)


def rennes_bikes(raw: Path, out: Path) -> None:
    """Hourly bicycle counts of the permanent counters of Rennes, 2014 to June 2026."""
    import pandas as pd
    subset = "rennes_bikes_H"
    if done(out, subset):
        return
    path = fetch(_query(RENNES, where=f"date < date'{RENNES_END}'"), raw / "rennes" / "eco-counter-data.csv", timeout=1800)
    rows = counter_rows(pd.read_csv(io.BytesIO(_bytes(path)), sep=";", dtype=str, encoding="utf-8-sig"))
    codes, names = pd.factorize(rows["id"], sort=True)
    emit_items(out, subset, grid_channels(codes, rows["hour"], np.zeros(len(rows), dtype=np.int8), rows["count"],
                                          [f"counter{n}" for n in names], [("count", "bicycles", "target")], HOUR),
               "H", "transport", ODBL, "https://data.rennesmetropole.fr/explore/dataset/eco-counter-data/")


# ---------------------------------------------------------------- vital signs of intensive-care monitors
PHYSIONET = "https://physionet.org/files/mimic3wdb/1.0/"
MIMIC_RECORDS = 5000                         # records drawn among the 64,168 of RECORDS-numerics
# Signal names of the monitors (letters and digits, upper case) -> channel, unit. Beat
# statistics, ST levels, alarm states and unnamed signals are left out.
MIMIC_VITALS = {
    "HR": ("heart_rate", "bpm"), "PULSE": ("pulse", "bpm"), "RESP": ("respiration", "/min"), "SPO2": ("spo2", "%"),
    "NBPSYS": ("nbp_systolic", "mmHg"), "NBPDIAS": ("nbp_diastolic", "mmHg"), "NBPMEAN": ("nbp_mean", "mmHg"),
    "ABPSYS": ("abp_systolic", "mmHg"), "ABPDIAS": ("abp_diastolic", "mmHg"), "ABPMEAN": ("abp_mean", "mmHg"),
    "ARTSYS": ("art_systolic", "mmHg"), "ARTDIAS": ("art_diastolic", "mmHg"), "ARTMEAN": ("art_mean", "mmHg"),
    "PAPSYS": ("pap_systolic", "mmHg"), "PAPDIAS": ("pap_diastolic", "mmHg"), "PAPMEAN": ("pap_mean", "mmHg"),
    "CVP": ("cvp", "mmHg"), "ICP": ("icp", "mmHg"), "CO": ("cardiac_output", "L/min"), "ETCO2": ("etco2", ""),
    "AWRR": ("airway_respiration", ""), "TEMP": ("temperature", ""), "T1": ("temperature_1", ""),
    "TBLOOD": ("temperature_blood", ""), "BLOODT": ("temperature_blood", ""), "TESOPH": ("temperature_esophageal", ""),
    "TRECT": ("temperature_rectal", ""),
}
MIMIC_MAY_BE_ZERO = ("cvp", "icp")           # pressures that can read 0; anywhere else a 0 is a sensor that is not connected


def numerics_only(records) -> list:
    """The numerics records of an index of the waveform database, sorted: a numerics record
    is named after its recording with an "n" at the end; anything else (the waveforms and
    their segments) is left out."""
    return sorted({r.strip() for r in records if re.fullmatch(r"\d+/\d+/\d+n", r.strip())})


def wfdb_header(text: str):
    """A WFDB header -> (samples per second, samples, [(format, gain, baseline, unit, name)]).
    A signal line reads `file format gain(baseline)/unit resolution zero first checksum
    block name`; without a baseline, the zero of the converter stands for it."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    head = lines[0].split()
    count, rate, samples = int(head[1]), float(head[2].split("/")[0]), int(head[3])
    signals = []
    for line in lines[1:1 + count]:
        p = line.split(None, 8)
        m = re.fullmatch(r"([-+0-9.eE]+)(?:\((-?\d+)\))?(?:/(.*))?", p[2])
        if m is None:
            raise ValueError(f"WFDB header: gain {p[2]!r}")
        signals.append((p[1], float(m.group(1)), int(m.group(2)) if m.group(2) is not None else int(p[4]),
                        m.group(3) or "", p[8].strip() if len(p) > 8 else ""))
    if len(signals) != count:
        raise ValueError(f"WFDB header: {len(signals)} signal lines for {count} signals")
    return rate, samples, signals


def numerics_item(record: str, header: str, data: bytes):
    """A numerics record (its header and its 16-bit samples) -> one item on a grid of one
    minute, or None. The monitors wrote one value a minute or one a second: the second
    ones are averaged over each minute (the readings present). -32768 is a missing sample,
    and so is an exact 0 of a heart rate, a saturation, a respiration rate, an arterial or
    cuff pressure or a temperature (the monitors of the first years write 0, not -32768,
    while a line or a probe is not connected). Only the vital signs of MIMIC_VITALS are
    kept, under one name each."""
    rate, samples, signals = wfdb_header(header)
    per_minute = int(round(60 * rate))
    if per_minute not in (1, 60) or not signals or any(s[0] != "16" for s in signals):
        return None
    x = np.frombuffer(data, dtype="<i2")
    x = x[:len(x) // len(signals) * len(signals)].reshape(-1, len(signals))
    channels, taken = [], set()
    for j, (_, gain, baseline, _, name) in enumerate(signals):
        channel, unit = MIMIC_VITALS.get(re.sub(r"[^A-Z0-9]", "", name.upper()), (None, None))
        if channel is None or channel in taken or gain == 0:
            continue
        v = np.where(x[:, j] == -32768, np.nan, (x[:, j].astype(np.float64) - baseline) / gain)
        if channel not in MIMIC_MAY_BE_ZERO:
            v[v == 0] = np.nan
        if per_minute == 60:
            v = np.concatenate([v, np.full(-len(v) % 60, np.nan)]).reshape(-1, 60)
            seen = np.isfinite(v).sum(axis=1)
            v = np.where(seen > 0, np.nansum(v, axis=1) / np.maximum(seen, 1), np.nan)
        taken.add(channel)
        channels.append((channel, v.astype(np.float32), unit, ""))
    return {"id": record, "start": None, "channels": channels} if channels else None


def mimic3_numerics(raw: Path, out: Path) -> None:
    """Vital signs (heart rate, blood pressures, SpO2, respiration, temperature) of 5,000 intensive-care monitor recordings drawn from the MIMIC-III Waveform Database numerics, one value a minute."""
    subset = "mimic3_numerics_T"
    if done(out, subset):
        return
    index = fetch(PHYSIONET + "RECORDS-numerics", raw / "mimic3wdb" / "RECORDS-numerics")
    records = numerics_only(index.read_text().splitlines())
    if len(records) < MIMIC_RECORDS:
        raise RuntimeError(f"{subset}: {len(records)} numerics records in the index")
    rng = np.random.default_rng(SEED)
    chosen = [records[i] for i in sorted(rng.choice(len(records), MIMIC_RECORDS, replace=False))]

    def items():
        came = kept = 0
        for record in chosen:
            name = record.rsplit("/", 1)[1]
            try:
                header = fetch(PHYSIONET + record + ".hea", raw / "mimic3wdb" / (record + ".hea"))
                data = fetch(PHYSIONET + record + ".dat", raw / "mimic3wdb" / (record + ".dat"))
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 429):               # a login asked, or a refusal: stop
                    raise
                continue
            except OSError:
                continue
            text = header.read_text(encoding="latin-1")
            if not text.startswith(name + " "):
                raise ValueError(f"{record}.hea is not a WFDB header (a login page?)")
            came += 1
            item = numerics_item(name, text, data.read_bytes())
            if item is not None:
                kept += 1
                yield item
        print(f"{subset}: {came} of {len(chosen)} records came, {kept} with vital signs", flush=True)
        if came * 5 < len(chosen) * 4:
            raise RuntimeError(f"{subset}: {came} of {len(chosen)} records came")

    emit_items(out, subset, items(), "T", "health", ODBL, "https://physionet.org/content/mimic3wdb/1.0/")


# ---------------------------------------------------------------- glucose with insulin and meals
D1NAMO = "https://zenodo.org/api/records/5651217/files/diabetes_subset_pictures-glucose-food-insulin.zip/content"
D1NAMO_PEOPLE = 9


def _naive_seconds(text, fmt: str) -> np.ndarray:
    """Stamps of a local clock -> seconds on that clock, NO_DAY where unreadable."""
    import pandas as pd
    when = pd.to_datetime(pd.Series(np.asarray(text, dtype=object)).astype(str).str.strip(), format=fmt, errors="coerce")
    return np.where(when.isna(), NO_DAY, when.astype("datetime64[s]").astype("int64"))


def d1namo_item(person: str, glucose, insulin=None, food=None, step: int = 300):
    """The tables of one person -> one item on a 5-minute grid from the first to the last
    reading of the glucose sensor: glucose (the sensor's readings, mean of a step; the
    finger-prick readings are left out), fast and slow insulin (units injected, sum of a
    step) and the calories of the meals photographed (sum of a step, a meal photographed
    twice within a step counted once). Injections and meals are 0 between the first and the
    last entry of their table and holes outside; an entry without any amount is a hole."""
    import pandas as pd
    sensor = glucose[glucose["type"].astype(str).str.strip() == "cgm"]
    when = _naive_seconds(sensor["date"].astype(str) + " " + sensor["time"].astype(str), "%Y-%m-%d %H:%M:%S")
    level = pd.to_numeric(sensor["glucose"], errors="coerce").to_numpy(dtype=np.float64)
    ok = (when != NO_DAY) & np.isfinite(level)
    if not ok.any():
        return None
    when, level = when[ok], level[ok]
    first = int(when.min())
    slot = lambda t: (np.asarray(t, dtype=np.int64) - first + step // 2) // step
    n = int(slot(when).max()) + 1
    total, seen = np.bincount(slot(when), weights=level, minlength=n), np.bincount(slot(when), minlength=n)
    channels = [("glucose", np.where(seen > 0, total / np.maximum(seen, 1), np.nan), "mmol/L", "target")]

    def events(name, unit, at, amount):
        """Amounts at the slots `at` (NaN: an entry without amount) -> a channel."""
        inside = (at >= 0) & (at < n)
        if not inside.any():
            return
        grid = np.full(n, np.nan)
        grid[at.min() if at.min() >= 0 else 0:min(int(at.max()), n - 1) + 1] = 0.0
        at, amount = at[inside], amount[inside]
        np.add.at(grid, at[np.isfinite(amount)], amount[np.isfinite(amount)])
        grid[at[~np.isfinite(amount)]] = np.nan
        channels.append((name, grid, unit, "action"))

    if insulin is not None and len(insulin):
        t = _naive_seconds(insulin["date"].astype(str) + " " + insulin["time"].astype(str), "%Y-%m-%d %H:%M:%S")
        fast = pd.to_numeric(insulin["fast_insulin"], errors="coerce").to_numpy(dtype=np.float64)[t != NO_DAY]
        slow = pd.to_numeric(insulin["slow_insulin"], errors="coerce").to_numpy(dtype=np.float64)[t != NO_DAY]
        unknown = ~np.isfinite(fast) & ~np.isfinite(slow)       # an entry with neither dose
        at = slot(t[t != NO_DAY])
        events("fast_insulin", "U", at, np.where(unknown, np.nan, np.nan_to_num(fast)))
        events("slow_insulin", "U", at, np.where(unknown, np.nan, np.nan_to_num(slow)))
    if food is not None and len(food):
        t = _naive_seconds(food["datetime"], "%Y:%m:%d %H:%M:%S")
        meals = pd.DataFrame({"slot": np.where(t == NO_DAY, -1, slot(np.where(t == NO_DAY, first, t))),
                              "what": food["description"].astype(str).str.strip().to_numpy(),
                              "calories": pd.to_numeric(food["calories"], errors="coerce").to_numpy(dtype=np.float64)})
        meals = meals[(meals["slot"] >= 0) & meals["calories"].notna()].drop_duplicates()
        if len(meals):
            events("meal_calories", "kcal", meals["slot"].to_numpy(), meals["calories"].to_numpy())
    return {"id": person, "start": first, "channels": [(a, np.asarray(b, dtype=np.float32), c, d) for a, b, c, d in channels]}


def d1namo(raw: Path, out: Path) -> None:
    """D1NAMO: 9 people with type 1 diabetes over a few days, insulin injections and meal calories (action) against continuous glucose (target), every 5 minutes."""
    import pandas as pd
    subset = "d1namo_5T"
    if done(out, subset):
        return
    path = fetch(D1NAMO, raw / "d1namo" / "diabetes_subset_pictures-glucose-food-insulin.zip", timeout=3600)

    def items():
        with zipfile.ZipFile(path) as z:
            tables = {}
            for name in z.namelist():
                m = re.search(r"/(\d{3})/(glucose|insulin|food)\.csv$", name)
                if m:
                    tables.setdefault(m.group(1), {})[m.group(2)] = pd.read_csv(io.BytesIO(z.read(name)), dtype=str)
            people = sorted(p for p, t in tables.items() if "glucose" in t)
            print(f"{subset}: {len(people)} people with a glucose table of {D1NAMO_PEOPLE}", flush=True)
            if len(people) * 5 < D1NAMO_PEOPLE * 4:
                raise RuntimeError(f"{subset}: {len(people)} glucose tables in the archive")
            for person in people:
                item = d1namo_item(f"diabetes{person}", tables[person]["glucose"], tables[person].get("insulin"),
                                   tables[person].get("food"))
                if item is not None:
                    yield item

    emit_items(out, subset, items(), "5T", "health", BY_SA, "https://zenodo.org/records/5651217")


# ---------------------------------------------------------------- industrial control testbed (HAI)
HAI_GIT = "https://raw.githubusercontent.com/icsdataset/hai/master/"
HAI_LFS = "https://media.githubusercontent.com/media/icsdataset/hai/master/"     # versions 22.04 and 23.05 are LFS objects
HAI_FILES = {
    "hai-20.07": (HAI_GIT, [f"train{k}.csv.gz" for k in (1, 2)] + [f"test{k}.csv.gz" for k in (1, 2)], {}),
    "hai-21.03": (HAI_GIT, [f"train{k}.csv.gz" for k in (1, 2, 3)] + [f"test{k}.csv.gz" for k in (1, 2, 3, 4, 5)], {}),
    "hai-22.04": (HAI_LFS, [f"train{k}.csv" for k in range(1, 7)] + [f"test{k}.csv" for k in range(1, 5)], {}),
    "hai-23.05": (HAI_LFS, [f"hai-train{k}.csv" for k in range(1, 5)] + ["hai-test1.csv", "hai-test2.csv"],
                  {"hai-test1.csv": "label-test1.csv", "hai-test2.csv": "label-test2.csv"}),
}


def _points(text: str, role: str) -> dict:
    return {p.split(":")[0]: (p.split(":")[1], role) for p in text.split()}


# The data points of the technical manual of the dataset (table "HAI data points"): name -> unit, role.
# "action": the points the manual describes as a setpoint, a set-point, a setpoint command, a
# control output or a position, speed, start, open or start/stop command. "past": the points it
# describes as measured, current or running. "" for the rest (buttons, lamps, preset limits,
# trip rates, load and power demands of the simulator) and for any column the manual does not list.
HAI_POINTS = {
    **_points("P1_B2004:bar P1_B2016:bar P1_B3004:mm P1_B3005:l/h P1_B4002:degC P1_B4005:% P1_B400B:l/h P1_B4022:degC "
              "P1_FCV01D:% P1_FCV02D:% P1_FCV03D:% P1_LCV01D:% P1_PCV01D:% P1_PCV02D:% P1_PP01AD: P1_PP01BD: P1_PP02D: "
              "P1_PP04:% P1_PP04SP:degC P1_SOL01D: P1_SOL03D: P1_STSP: P2_AUTOSD:RPM P2_SCO: P3_LCP01D: P3_LCV01D: "
              "P3_LH01:% P3_LL01:%", "action"),
    **_points("P1_FCV01Z:% P1_FCV02Z:% P1_FCV03Z:% P1_FT01:mmH2O P1_FT01Z:l/h P1_FT02:mmH2O P1_FT02Z:l/h P1_FT03:mmH2O "
              "P1_FT03Z:l/h P1_LCV01Z:% P1_LIT01:mm P1_PCV01Z:% P1_PCV02Z:% P1_PIT01:bar P1_PIT02:bar P1_PP01AR: "
              "P1_PP01BR: P1_PP02R: P1_TIT01:degC P1_TIT02:degC P1_TIT03:degC P2_24VDC:V P2_SIT01:RPM P2_VIBTR01:um "
              "P2_VIBTR02:um P2_VIBTR03:um P2_VIBTR04:um P2_VT01:rad/s P3_FIT01: P3_LIT01:% P3_PIT01: P4_HT_FD:mHz "
              "P4_HT_PO:MW P4_ST_FD:Hz P4_ST_GOV: P4_ST_PO:MW P4_ST_PT01: P4_ST_TT01:", "past"),
    **_points("P1_PIT01_HH:bar P2_MANUALSD:RPM P2_RTR:RPM P2_SCST:RPM P2_VTR01:um P2_VTR02:um P2_VTR03:um P2_VTR04:um "
              "P4_HT_LD:MW P4_HT_PS:MW P4_LD:MW P4_ST_LD:MW P4_ST_PS:MW", ""),
}
# Names of version 20.07 that the manual's table gives beside the present ones (P3_LH and
# P3_LL: the table has one high and one low level set-point, under their later names).
HAI_FORMER = {"P2_SD01": "P2_AUTOSD", "P2_VYT02": "P2_VIBTR01", "P2_VXT02": "P2_VIBTR02", "P2_VYT03": "P2_VIBTR03",
              "P2_VXT03": "P2_VIBTR04", "P3_LT01": "P3_LIT01", "P3_LH": "P3_LH01", "P3_LL": "P3_LL01"}


def hai_item(name: str, frame, labels=None):
    """A file of the testbed (first column the time, one column per data point, attack labels
    last or in a table of their own) -> (item on a grid of one second, seconds under attack).
    The labels are not channels. During an attack the values sent to the operator's screens
    are partly forged: every channel is a hole on the seconds labelled as attack."""
    import pandas as pd
    when = pd.to_datetime(frame.iloc[:, 0].astype(str).str.strip(), format="%Y-%m-%d %H:%M:%S")
    when = when.astype("datetime64[s]").astype("int64").to_numpy()
    marks = [c for c in frame.columns[1:] if str(c).strip().lower().startswith("attack")]
    attack = np.zeros(len(frame), dtype=bool)
    for c in marks:
        attack |= pd.to_numeric(frame[c], errors="coerce").fillna(0).to_numpy() > 0
    if labels is not None:
        stamp = pd.to_datetime(labels.iloc[:, 0].astype(str).str.strip(), format="%Y-%m-%d %H:%M:%S")
        said = pd.Series(pd.to_numeric(labels.iloc[:, 1], errors="coerce").to_numpy(),
                         index=stamp.astype("datetime64[s]").astype("int64").to_numpy())
        said = said[~said.index.duplicated()].reindex(when)
        if said.notna().mean() < 0.99:
            raise ValueError(f"{name}: the label table covers {said.notna().mean():.0%} of the rows")
        attack |= said.fillna(0).to_numpy() > 0
    at = when - when.min()
    n = int(at.max()) + 1
    channels = []
    for c in frame.columns[1:]:
        if c in marks:
            continue
        tag = str(c).strip()
        unit, role = HAI_POINTS.get(HAI_FORMER.get(tag, tag).upper(), ("", ""))
        grid = np.full(n, np.nan, dtype=np.float32)
        grid[at] = np.where(attack, np.nan, pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=np.float32))
        channels.append((tag, grid, unit, role))
    return {"id": name, "start": int(when.min()), "channels": channels}, int(attack.sum())


def hai(raw: Path, out: Path) -> None:
    """HAI: a boiler, a turbine and a water-treatment loop driven by real controllers against a simulated power plant, every second over some 1,470 hours (four releases), setpoints and controller outputs as actions; the seconds labelled as attacks are cut."""
    import pandas as pd
    subset = "hai_S"
    if done(out, subset):
        return
    jobs = [(base + f"{version}/{file}", raw / "hai" / version / file)
            for version, (base, files, labels) in HAI_FILES.items() for file in files + sorted(labels.values())]
    paths = dict(zip([j[1] for j in jobs], _fetch_all(jobs, subset, timeout=3600)))

    def read(path):
        with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as f:
            first = f.readline()
        if first.startswith("version https://git-lfs"):
            raise ValueError(f"{path.name}: a pointer came instead of the file")
        return pd.read_csv(path, sep=";" if first.count(";") > first.count(",") else ",", low_memory=False)

    def items():
        seconds_kept = seconds_cut = 0
        for version, (_, files, labels) in HAI_FILES.items():
            for file in files:
                path = paths[raw / "hai" / version / file]
                marks = paths[raw / "hai" / version / labels[file]] if file in labels else None
                if path is None or (file in labels and marks is None):
                    continue                             # an attack file without its labels is not written
                item, cut = hai_item(f"{version}/{file.split('.')[0]}", read(path), None if marks is None else read(marks))
                seconds_kept += len(item["channels"][0][1]) - cut
                seconds_cut += cut
                yield item
        print(f"{subset}: {seconds_kept} seconds kept, {seconds_cut} seconds under attack cut", flush=True)

    emit_items(out, subset, items(), "S", "industry", BY_SA, "https://github.com/icsdataset/hai")


FETCHERS = {f.__name__: f for f in (idfm_rail, idfm_surface, paris_road, paris_bikes, paris_multimodal, nantes_parking,
                                    nantes_bikes, rennes_bikes, mimic3_numerics, d1namo, hai)}
