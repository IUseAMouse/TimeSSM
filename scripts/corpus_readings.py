"""The readings the sampler makes of the monthly and quarterly subsets of a corpus that fall on a quarter or a year,
written as a root audit_overlap.py compares by value with the series of the benchmarks: for each real subset stored
at 1 or 3 months and each factor of the sampler that lands on 3 or 12 months, the block means at every phase (the
sampler's blocks end at the last point of a window, anywhere). A series keeps its index. The subsets of the fev-bench
family (fevr_*) have their own readings (fev_readings.py); the synthetic ones are left out.
    corpus_readings.py <corpus root> <out root> [workers]
Then readings_drops.py turns what the audit flags into a report on the stored subsets, for merge_corpus.py --drop."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from build_fev_resampled import step
from timessm.corpus import DECIMATION, block_mean


def write(job):
    root, out, name, k, phase = job
    values, offsets = np.load(root / f"{name}.values.npy", mmap_mode="r"), np.load(root / f"{name}.offsets.npy")
    parts = [block_mean(np.asarray(values[offsets[i]:offsets[i + 1] - phase], dtype=np.float32), k).astype(np.float32)
             for i in range(len(offsets) - 1)]
    lengths = np.array([len(p) for p in parts], dtype=np.int64)
    key = f"read_{name}_x{k}_p{phase}"
    np.save(out / f"{key}.values.npy", np.concatenate(parts) if parts else np.empty(0, np.float32))
    np.save(out / f"{key}.offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
    return key, {"n_series": len(parts), "n_obs": int(lengths.sum()), "from": name, "factor": k}


if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True)
    jobs = []
    for name, row in sorted(json.loads((root / "manifest.json").read_text()).items()):
        try:
            clock, n = step(row["freq"])
        except Exception:
            continue
        if clock != "months" or n not in (1, 3) or name.startswith(("syn", "fevr_")):
            continue
        jobs += [(root, out, name, k, phase) for k in DECIMATION if n * k in (3, 12) for phase in range(k)]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
        written = dict(pool.map(write, jobs))
    (out / "manifest.json").write_text(json.dumps(written, indent=1))
    print(f"{len({v['from'] for v in written.values()})} subsets read, {len(written)} readings, {sum(v['n_obs'] for v in written.values()) / 1e6:.1f} M points")
