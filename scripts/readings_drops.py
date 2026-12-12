"""What an audit of readings flags, as a report on the stored subsets they were read from (a series keeps its index
in a reading), in the form merge_corpus.py --drop takes; the controls are left out.
    readings_drops.py <readings root> <out report> --reports <verified report of the audit> ...
        [--merged <corpus the readings were made from> --roots <root it was merged from> ... --dropped <report> ...]
With --merged: that corpus is a merge that already left series out (the reports of --dropped), so a series of one of
its subsets has another index in the root it comes from, the one merge_corpus.py counts in. The index is carried back
to that root, and the values of the series are compared on both sides."""
import argparse, json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("readings", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--reports", nargs="+", type=Path, required=True)
ap.add_argument("--merged", type=Path)
ap.add_argument("--roots", nargs="*", type=Path, default=[])
ap.add_argument("--dropped", nargs="*", type=Path, default=[])
a = ap.parse_args()

written = json.loads((a.readings / "manifest.json").read_text())
drop = {}
for path in a.reports:
    for r in json.loads(path.read_text()):
        if r["leaking_series"] and written[r["subset"]]["factor"]:
            drop.setdefault(written[r["subset"]]["from"], set()).update(int(i) for i in r["leaking_series"])
if a.merged:
    before = {}
    for path in a.dropped:
        for r in json.loads(path.read_text()):
            if r["leaking_series"]:
                before.setdefault(r["subset"], set()).update(int(i) for i in r["leaking_series"])
    for name, flagged in drop.items():
        root = next(r for r in a.roots if (r / f"{name}.offsets.npy").exists())
        there, here = np.load(root / f"{name}.offsets.npy"), np.load(a.merged / f"{name}.offsets.npy")
        kept = np.setdiff1d(np.arange(len(there) - 1), sorted(before.get(name, ())))
        assert len(kept) == len(here) - 1, (name, len(kept), len(here) - 1)
        x, y = np.load(root / f"{name}.values.npy", mmap_mode="r"), np.load(a.merged / f"{name}.values.npy", mmap_mode="r")
        for j in flagged:
            i = kept[j]
            assert np.array_equal(x[there[i]:there[i + 1]], y[here[j]:here[j + 1]], equal_nan=True), (name, j, i)
        drop[name] = {int(kept[j]) for j in flagged}
        print(f"{name}: {len(flagged)} series carried back to {root.name}, values equal on both sides ({len(before.get(name, ()))} were left out before)")
a.out.write_text(json.dumps([{"subset": k, "leaks": True, "leaking_series": sorted(v)} for k, v in sorted(drop.items())], indent=1))
print({k: len(v) for k, v in sorted(drop.items())})
