"""
What the collectors of the fourth batch share (scripts/collect_*.py, run by
fetch_sources_d.py): writing a subset whose series come in items, with the identity file
that keeps the structure of each item (timessm.sidecar), and fetching files whole.

    from collect_common import done, emit_items, emit_series, fetch, hub, seconds, MIN_OBS

A collector is a function f(raw: Path, out: Path): it leaves a subset that exists alone
(`done`), downloads under `raw` (cached, whole or absent), writes with `emit_items` (or
`emit_series` for series that belong to no item) and raises when its source cannot be had.
"""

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
UA = fb.UA


def emit_items(out: Path, subset: str, items: Iterable[dict], freq: str, domain: str,
               license_: str, origin: str) -> Optional[dict]:
    """Write a subset whose series come in items.

    An item is {"id": str, "start": seconds since 1970 of its first step or None,
    "channels": [(name, values [T], unit, role), ...]}, all its channels on one regular time
    axis of T steps. Each channel is stored as a univariate series cut to its first and last
    observed point (holes stay NaN); a constant channel or one with fewer than 16
    observations is dropped; the identity file says where each stored series sits in its
    item. Roles are those of timessm.sidecar.ROLES."""
    try:                                       # a frequency the corpus cannot read stops here, not
        from timessm.corpus import subset_scale    # days later when a training run loads the subset
        subset_scale(subset, freq)
    except ImportError:
        pass
    values, lengths, dropped = [], [], {}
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
                dropped[str(name)] = dropped.get(str(name), 0) + 1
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
             # Channels left out as empty, too short or constant, by name: a driver that is
             # missing from every item shows here, not in the series count.
             "dropped": dropped if len(dropped) <= 64 else sum(dropped.values()),
             "domain": domain, "license": license_, "origin": origin}
    path = out / "manifest.json"
    with (out / ".lock").open("w") as lock:        # several fetchers run at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest[subset] = entry
        path.write_text(json.dumps(manifest, indent=1))
    print(entry, flush=True)
    return entry


def emit_series(out: Path, subset: str, series: Iterable, freq: str, domain: str, license_: str,
                origin: str, names: Optional[Iterable[str]] = None) -> Optional[dict]:
    """Write a subset of series that belong to no item (each one alone on its own axis):
    emit_items with one channel per item, named by `names` when given."""
    names = iter(names) if names is not None else None
    items = ({"id": next(names) if names is not None else str(i), "start": None,
              "channels": [("", x, "", "")]} for i, x in enumerate(series))
    return emit_items(out, subset, items, freq, domain, license_, origin)


def done(out: Path, subset: str) -> bool:
    return (out / f"{subset}.offsets.npy").exists()


def hub(repo: str, path: str, raw: Path) -> Path:
    """A file of a public Hugging Face dataset repository, cached under raw/<repo>/."""
    target = raw / repo.replace("/", "__") / path
    if not (target.exists() and target.stat().st_size > 0):
        fetch(f"https://huggingface.co/datasets/{repo}/resolve/main/{path}", target, timeout=1800)
    return target


def seconds(stamp) -> int:
    import pandas as pd
    return int(pd.Timestamp(stamp).value // 1_000_000_000)




def fetch(url: str, path: Path, **kw) -> Path:
    """url -> path unless the file is there already (whole or absent: fetch_sources_b.download)."""
    if not (path.exists() and path.stat().st_size > 0):
        fb.download(url, path, **kw)
    return path


def get(url: str) -> bytes:
    """A small page or API answer, tried four times."""
    return fb.get(url)
