"""
Are the channels of an item on one clock? For every subset whose sidecar declares roles, the
lag at which the first target of an item goes best with each of its other channels.

    python scripts/audit_alignment.py --corpus $DATA/ext_d_stage --out alignment.json

Both series are first taken against their own mean at each phase of the day (sub-daily
subsets), so that two daily cycles do not pass for a link. The lag L in [-reach, reach] steps
is the one where target[t] and channel[t + L] correlate most in absolute value. A forecast
of the target, an astronomical prediction, a programme sit at 0; a physical driver sits at 0
or below (the target answers after it). A channel that sits above 0 on most items, or at
another lag from one item to the next, is to be read against its source: the loads of
simulated buildings were found two hours ahead of their weather this way.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from timejepa.data.frequency import parse_frequency
from timessm import sidecar

PER_DAY = {"S": 86400, "T": 1440, "H": 24}
ITEMS, POINTS = 48, 20000


def anomalies(x: np.ndarray, phase: np.ndarray, period: int) -> np.ndarray:
    """x minus its mean at each phase of the period (its mean alone without a period)."""
    if period < 2 or len(x) < 4 * period:
        return x - np.nanmean(x)
    sums = np.bincount(phase, np.nan_to_num(x), period)
    counts = np.bincount(phase, np.isfinite(x), period)
    return x - (sums / np.maximum(counts, 1))[phase]


def best_lag(target: np.ndarray, channel: np.ndarray, reach: int):
    """(lag, correlation) where target[t] and channel[t + lag] go best together, or None."""
    best = None
    for lag in range(-reach, reach + 1):
        a = target[max(0, -lag):len(target) - max(0, lag)]
        b = channel[max(0, lag):len(channel) - max(0, -lag)]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 64 or a[ok].std() == 0 or b[ok].std() == 0:
            continue
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        if best is None or abs(r) > abs(best[1]):
            best = (lag, r)
    return best


def subset_lags(root: Path, name: str, freq: str, rng) -> dict:
    """{channel name: [(lag, correlation) per sampled item]} against the first target."""
    side = sidecar.load(root, name)
    if side is None or "role" not in side or "target" not in side["role"]:
        return {}
    values = np.load(root / f"{name}.values.npy", mmap_mode="r")
    offsets = np.load(root / f"{name}.offsets.npy")
    unit, n = parse_frequency(freq)
    period = PER_DAY.get(unit, 0) // n
    reach = 24 if period else 6
    items = [m for m in sidecar.groups(side) if any(side["role"][s] == "target" for s, _ in m)]
    out = {}
    for i in rng.choice(len(items), min(ITEMS, len(items)), replace=False):
        members = items[i]
        t, t_shift = next((s, sh) for s, sh in members if side["role"][s] == "target")
        for s, shift in members:
            if s == t:
                continue
            lo = max(shift, t_shift)
            hi = min(shift + offsets[s + 1] - offsets[s], t_shift + offsets[t + 1] - offsets[t])
            lo = max(lo, hi - POINTS)
            if hi - lo < 4 * max(period, 16):
                continue
            phase = np.arange(lo, hi) % max(period, 1)
            cut = lambda j, sh: anomalies(np.asarray(values[offsets[j] + lo - sh:offsets[j] + hi - sh],
                                                     dtype=np.float64), phase, period)
            found = best_lag(cut(t, t_shift), cut(s, shift), reach)
            if found:
                out.setdefault(f"{side['name'][s]} ({side['role'][s] or 'no role'})", []).append(found)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-corr", type=float, default=0.2, help="channels printed: median |r| above")
    a = ap.parse_args()
    manifest = json.loads((a.corpus / "manifest.json").read_text())
    report = {}
    for name in sorted(manifest):
        lags = subset_lags(a.corpus, name, manifest[name]["freq"], np.random.default_rng(0))
        for channel, found in sorted(lags.items()):
            lag, r = np.array(found).T
            row = {"items": len(found), "lag_median": float(np.median(lag)),
                   "lag_q25": float(np.quantile(lag, 0.25)), "lag_q75": float(np.quantile(lag, 0.75)),
                   "at_zero": float((lag == 0).mean()), "corr_median": float(np.median(np.abs(r)))}
            report.setdefault(name, {})[channel] = row
            if row["corr_median"] >= a.min_corr:
                print(f"{name:32s} {channel:44s} {row['items']:3d} items  lag {row['lag_median']:+5.1f} "
                      f"[{row['lag_q25']:+5.1f}, {row['lag_q75']:+5.1f}]  at 0: {row['at_zero']:4.0%}  "
                      f"|r| {row['corr_median']:.2f}", flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
