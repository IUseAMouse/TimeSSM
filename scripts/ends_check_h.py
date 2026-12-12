"""The half-step variants of the sources fev-bench shares with GIFT-Eval end before the first instant GIFT-Eval
scores: for each such subset of <half root>, the latest instant one of its series covers (the opening of its item,
its shift and its length, at the step of its frequency), against the first scored instant of its source
(build_fev_resampled.gift_tests) and against the same of its whole-step twin in <whole root>, which the audit by
values of corpus v16 compared with the scored ends.
    ends_check_h.py <half root> <whole root> <GIFT-Eval snapshot>      (in a checkout of TimeMamba, scripts on the path)"""
import json, sys
from pathlib import Path

import numpy as np
import build_fev_resampled as B
from timessm import sidecar

half, whole, gift = (Path(p) for p in sys.argv[1:4])


def last(root, name, freq):
    """Seconds since 1970 of the end of the latest block a series of the subset holds."""
    side, offsets = sidecar.load(root, name), np.load(root / f"{name}.offsets.npy")
    clock, n = B.step(freq)
    assert clock == "minutes"
    return int((side["start"][side["item"]] + (side["shift"] + np.diff(offsets)) * float(n) * 60).max())


twins = {name.removeprefix("fevr_").rpartition("_")[0]: (name, row["freq"])
         for name, row in json.loads((whole / "manifest.json").read_text()).items()}
late = 0
for name, row in sorted(json.loads((half / "manifest.json").read_text()).items()):
    source = name.removeprefix("fevr_").rpartition("_")[0]
    if source not in B.IN_GIFT:
        continue
    scored = int(B.gift_tests(gift, source)[1].astype(np.int64))
    end, twin = last(half, name, row["freq"]), last(whole, *twins[source])
    late += end > scored
    stamp = lambda s: str(np.datetime64(s, "s"))
    print(f"{name}: ends {stamp(end)}, first scored instant {stamp(scored)} ({(scored - end) / 3600:+.1f} h), "
          f"its twin {twins[source][0]} ends {stamp(twin)}", flush=True)
print(f"{late} subsets that end after the first scored instant of their source")
sys.exit(1 if late else 0)
