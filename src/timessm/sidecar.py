"""
Who each stored series is: <subset>.series.npz, written beside the values by the corpus
builders that know it.

    items    [I]  item ids: the raw record a series was cut from
    start    [I]  first step of the item, seconds since 1970 (NO_DATE when unknown)
    freq     [I]  frequency of the item, as its source writes it ("5T", "H", "W-SUN")
    width    [I]  channels of the raw item
    item     [S]  index into `items`
    channel  [S]  index of the series among the channels of its item
    shift    [S]  steps from the item's first step to the series' first stored point
    name     [S]  channel name, "" when the source gives none
    unit     [S]  unit, "" when the source gives none
    role     [S]  optional: what the channel is in its item when the source says so: "target"
                  (what one forecasts), "known" (a driver known in advance in practice: a
                  schedule, a calendar, a weather variable one has forecasts of), "past" (a
                  quantity measured alongside, known up to now), "action" (a setting somebody
                  chose); "" when the source does not say. Subsets written before the field
                  existed do not have it.

Stored point t of series s was observed (shift[s] + t) steps of freq[item[s]] after
start[item[s]]. The series of one item share its time axis: they are the variates of a
multivariate item, found here without matching values (timessm.groups does that for the
corpora built before this file existed). A corpus without the file reads as before.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

SUFFIX = ".series.npz"
NO_DATE = np.iinfo(np.int64).min
PER_ITEM = ("items", "start", "freq", "width")
PER_SERIES = ("item", "channel", "shift", "name", "unit")
OPTIONAL = ("role",)                    # per series, present only where a builder wrote it
ROLES = ("", "target", "known", "past", "action")


def path_of(root, subset: str) -> Path:
    return Path(root) / f"{subset}{SUFFIX}"


def save(root, subset: str, items: Sequence[str], start: Sequence[int], freq: Sequence[str],
         width: Sequence[int], item: Sequence[int], channel: Sequence[int],
         shift: Sequence[int], name: Optional[Sequence[str]] = None,
         unit: Optional[Sequence[str]] = None, role: Optional[Sequence[str]] = None) -> None:
    n = len(item)
    if not (len(items) == len(start) == len(freq) == len(width)) or not (
            len(channel) == len(shift) == n):
        raise ValueError(f"{subset}: sidecar columns of different lengths")
    extra = {}
    if role is not None:
        if len(role) != n or set(role) - set(ROLES):
            raise ValueError(f"{subset}: roles must be one per series, among {ROLES}")
        extra["role"] = np.asarray(role, dtype=str)
    np.savez(path_of(root, subset), **extra,
             items=np.asarray(items, dtype=str), start=np.asarray(start, dtype=np.int64),
             freq=np.asarray(freq, dtype=str), width=np.asarray(width, dtype=np.int32),
             item=np.asarray(item, dtype=np.int64), channel=np.asarray(channel, dtype=np.int32),
             shift=np.asarray(shift, dtype=np.int64),
             name=np.asarray(name if name is not None else [""] * n, dtype=str),
             unit=np.asarray(unit if unit is not None else [""] * n, dtype=str))


def load(root, subset: str) -> Optional[Dict[str, np.ndarray]]:
    """The sidecar of a subset, None when the corpus has none for it."""
    path = path_of(root, subset)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in PER_ITEM + PER_SERIES + OPTIONAL
                if k in f.files or k not in OPTIONAL}


def roles(root, subset: str) -> Optional[np.ndarray]:
    """The role of each stored series, None for a subset that declares none."""
    path = path_of(root, subset)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as f:
        return f["role"] if "role" in f.files else None


def dates(root, subset: str):
    """(start [I], freq [I], item [S], shift [S]) of a subset: when its series were observed.
    None for a subset without the file."""
    path = path_of(root, subset)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as f:
        return f["start"], f["freq"], f["item"], f["shift"]


def kept(side: Dict[str, np.ndarray], keep: np.ndarray) -> Dict[str, np.ndarray]:
    """The sidecar of the series `keep` (indices, in the order they are stored again)."""
    out = {k: side[k] for k in PER_ITEM}
    out.update({k: side[k][keep] for k in PER_SERIES + OPTIONAL if k in side})
    return out


def groups(side: Dict[str, np.ndarray], min_members: int = 2):
    """Items with at least `min_members` stored series: lists of (series index, shift)."""
    order = np.argsort(side["item"], kind="stable")
    bounds = np.flatnonzero(np.diff(side["item"][order])) + 1
    out = []
    for members in np.split(order, bounds):
        if len(members) >= min_members:
            out.append([(int(s), int(side["shift"][s])) for s in members])
    return out
