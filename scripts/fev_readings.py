"""The readings of the resampled fev-bench subsets that fall on the cadence of a task of fev-bench or of a
configuration of GIFT-Eval, written as a root audit_overlap.py compares by value with the series of the benchmarks:
for each subset fevr_* and each factor of the sampler whose step is such a cadence, the block means at every phase
(the sampler's blocks end at the last point of a window, anywhere). Controls, which the audit must flag: native
subsets linked as they are.
    fev_readings.py <resampled root> <out root> [<native root> <native subset> ...]"""
import json, os, re, sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from timessm.corpus import DECIMATION, block_mean

BENCH = {("minutes", n) for n in (1, 5, 10, 15, 30, 60, 1440, 10080)} | {("months", n) for n in (1, 3, 12)}
UNIT, MONTHS = {"T": 1, "H": 60, "D": 1440, "W": 10080}, {"M": 1}


def step(freq):
    n, unit = re.fullmatch(r"(\d+(?:\.\d+)?)([A-Z])", freq).groups()       # "7.5T": a step the family is stored at too
    return ("minutes", Fraction(n) * UNIT[unit]) if unit in UNIT else ("months", int(n) * MONTHS[unit])


root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True)
written = {}
for name, row in sorted(json.loads((root / "manifest.json").read_text()).items()):
    kind, n = step(row["freq"])
    for k in (1,) + tuple(DECIMATION):
        if (kind, n * k) not in BENCH:
            continue
        values, offsets = np.load(root / f"{name}.values.npy", mmap_mode="r"), np.load(root / f"{name}.offsets.npy")
        for phase in range(k):
            parts = []
            for i in range(len(offsets) - 1):
                x = np.asarray(values[offsets[i]:offsets[i + 1] - phase], dtype=np.float32)
                parts.append(x if k == 1 else block_mean(x, k).astype(np.float32))
            lengths = np.array([len(p) for p in parts], dtype=np.int64)
            key = f"fevq_{name.removeprefix('fevr_')}_x{k}_p{phase}"
            np.save(out / f"{key}.values.npy", np.concatenate(parts) if parts else np.empty(0, np.float32))
            np.save(out / f"{key}.offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
            written[key] = {"n_series": len(parts), "n_obs": int(lengths.sum()), "freq": f"{n * k} {kind}", "from": name, "factor": k}
        print(f"{name} x{k}: {k} phases at {n * k} {kind}", flush=True)
if len(sys.argv) > 3:
    native = Path(sys.argv[3])
    rows = json.loads((native / "manifest.json").read_text())
    for name in sys.argv[4:]:
        for kind in ("values", "offsets"):
            os.symlink(native / f"{name}.{kind}.npy", out / f"control_{name}.{kind}.npy")
        written[f"control_{name}"] = {**rows[name], "from": name, "factor": 0}
        print(f"control: {name}", flush=True)
(out / "manifest.json").write_text(json.dumps(written, indent=1))
print(f"{len(written)} subsets, {sum(v['n_obs'] for v in written.values()) / 1e6:.1f} M points")
