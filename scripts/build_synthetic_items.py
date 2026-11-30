"""
Synthetic items: targets driven by covariates, one subset per rate, `synth_items_<freq>`.

    python scripts/build_synthetic_items.py --out /workspace/data/syn_items

The other synthetic families are series alone. An item here is a small system:

- drivers: a series of the v8 or template families (known in advance, or only up to now),
  a train of pulses (a promotion, a holiday: known), a setting held between changes (an action);
- one to four targets, each a series of its own that listens to some of the drivers through
  timessm.corpus.covariate_target (a delay, sometimes a memory, one of four responses, a gain
  of its own, or no effect at all), and that may share a hidden factor with the other targets;
- channels that answer a target after the fact (a temperature that follows a power): past.

Roles are written with the series, as for the collected sources. The delays are those the
real items of the corpus show (scripts/audit_alignment.py on the fourth batch: of the
covariates known in advance that move with their target, 62 % do so within one step and a
quarter two steps or more after it); half of the real covariates barely move with it at all,
hence the share without effect.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from timejepa.data.frequency import season_length
from timessm.corpus import covariate_target

from build_synthetic_template import sample_template
from build_synthetic_v4 import GRID
from build_synthetic_v8 import kinds, sample
from collect_common import emit_items

ITEMS = 24                      # one item per this many series of a v4 generator, at each rate
# Probability of the delay of an effect, in steps (0, 1, 2 to 6, 7 to 24), and of a memory:
# for a driver, and for a setting, which acts after a while and gradually.
LAGS, P_SMOOTH, GAIN = np.r_[0.65, 0.15, np.full(5, 0.024), np.full(18, 0.08 / 18)], 0.25, (0.75, 3.0)
SLOW, P_SLOW, GAIN_SLOW = np.r_[0.15, 0.15, np.full(5, 0.08), np.full(18, 0.3 / 18)], 0.6, (0.5, 2.0)
P_HEARD, P_NULL = 0.85, 0.15


def series(n: int, freq: str, season: float, rng) -> np.ndarray:
    if rng.random() < 0.3:
        return sample_template(n, season, freq, rng)
    options = kinds(freq)
    return sample(options[rng.integers(len(options))], n, freq, season, rng)


def driver(n: int, freq: str, season: float, rng):
    """(values, role): a series, a train of pulses, or a setting held between its changes."""
    u = rng.random()
    if u < 0.55:
        return series(n, freq, season, rng), "known" if rng.random() < 0.7 else "past"
    if u < 0.8:
        x = np.zeros(n, np.float32)
        for start in np.flatnonzero(rng.random(n) < rng.uniform(0.005, 0.05)):
            x[start:start + int(rng.integers(1, 6))] = 1.0
        return x, "known"
    changes = np.flatnonzero(rng.random(n) < rng.uniform(0.002, 0.03))
    levels = rng.normal(size=len(changes) + 1).round(1)
    return levels[np.searchsorted(changes, np.arange(n), side="right")].astype(np.float32), "action"


def item(name: str, n: int, freq: str, season: float, rng) -> dict:
    standard = lambda x: (x - x.mean()) / (x.std() or 1.0)
    n_targets = int(rng.choice(4, p=[0.6, 0.2, 0.1, 0.1])) + 1
    widest = 29 if rng.random() < 0.1 else 7
    drivers = [driver(n, freq, season, rng) for _ in range(rng.integers(n_targets == 1, widest))]
    hidden = standard(series(n, freq, season, rng)) if n_targets > 1 and rng.random() < 0.5 else None
    channels = []
    for k in range(n_targets):
        y = series(n, freq, season, rng).astype(np.float64)
        if hidden is not None:
            y = y + rng.normal() * y.std() * hidden
        heard = [(d, role == "action") for d, role in drivers if rng.random() < P_HEARD]
        for lags, smooth, gain, plan in ((LAGS, P_SMOOTH, GAIN, False), (SLOW, P_SLOW, GAIN_SLOW, True)):
            picked = [d for d, setting in heard if setting == plan]
            if picked:
                y, _ = covariate_target(rng, y, np.stack(picked), n, len(lags) - 1, P_NULL, smooth,
                                        lag_p=lags, gain=gain)
        channels.append((f"target_{k}", y, "", "target"))
        if rng.random() < 0.3:
            # At once (a quantity measured with the target) or with a memory of 1 to 8 steps.
            r = 0.0 if rng.random() < 0.5 else math.exp(-1.0 / math.exp(rng.uniform(0.0, math.log(8.0))))
            own = series(n, freq, season, rng)
            follow = lfilter([1 - r], [1, -r], standard(np.asarray(y, np.float64)))
            channels.append((f"answer_{k}", own + rng.choice([-1, 1]) * rng.uniform(0.5, 2.0)
                             * own.std() * follow, "", "past"))
    channels += [(f"driver_{j}", d, "", role) for j, (d, role) in enumerate(drivers)]
    return {"id": name, "start": None, "channels": channels}


def build(args):
    freq, out, seed = args
    length, count = GRID[freq]
    season = season_length(freq, weekly=True) or 0.0
    rng = np.random.default_rng([seed, 9])
    items = (item(f"{freq}_{i}", length, freq, season, rng) for i in range(count // ITEMS))
    return emit_items(out, f"synth_items_{freq}", items, freq, "synthetic", "",
                      "scripts/build_synthetic_items.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(build, [(f, a.out, i) for i, f in enumerate(GRID)]))
    print(f"{len(rows)} subsets, {sum(r['n_obs'] for r in rows) / 1e9:.2f} B observations")


if __name__ == "__main__":
    main()
