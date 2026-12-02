"""
Synthetic items, one subset per family and rate, `synth_<family>_<freq>`.

    python scripts/build_synthetic_items.py --out /workspace/data/syn_items [--families mixed graph]

The other synthetic families are series alone. An item here is a small system, and each
family ties its rows in a way of its own:

- items: one to four targets, each a series of its own that listens to drivers (a series known
  in advance or only up to now, a train of pulses, a setting held between changes) through
  timessm.corpus.covariate_target (a delay, sometimes a memory, one of four responses, a gain
  of its own, or no effect at all); the targets may share a hidden factor, and a channel may
  answer a target after the fact;
- mixed: rows that are mixes of a few hidden sources, each read at a delay and through a
  response of its own: rows that lead others, rows that drift together, a row that is the sum
  of others. No row is a driver by nature: any of them may be the one given in advance;
- graph: causes in a chain. A row listens to earlier rows, which listen to others (a mediator,
  a common cause), and most have next to no life of their own;
- state: a quantity that accumulates what is done to it (a heated room, a tank, a stock with
  delivery times, a queue, an object pushed between walls, a linear system with inputs). The
  setting follows a plan of its own (an action, given in advance), or a rule that watches the
  quantity (measured alongside: given in advance, it would give the quantity away);
- counts: counts whose rate is multiplied by what is known in advance: a price, a promotion
  and the dip after it, a day that comes back and is prepared for, a closure, a V-shaped
  answer to the weather, a ceiling.

Roles are written with the series, as for the collected sources. The delays of the first
three families are those the real items of the corpus show (scripts/audit_alignment.py on the
fourth batch: of the covariates known in advance that move with their target, 62 % do so
within one step and a quarter two steps or more after it); half of the real covariates barely
move with it at all, hence the share without effect.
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
RESPONSES = (lambda z: z, lambda z: np.tanh(2 * z), lambda z: np.maximum(z, 0), np.abs, np.square)


def standard(x):
    return (x - x.mean()) / (x.std() or 1.0)


def swell(x) -> np.ndarray:
    """A positive level that swells and shrinks with a series (an outlier of the series is
    held to six of its deviations)."""
    return np.exp(0.5 * np.clip(standard(x), -6, 6))


def series(n: int, freq: str, season: float, rng) -> np.ndarray:
    if rng.random() < 0.3:
        return sample_template(n, season, freq, rng)
    options = kinds(freq)
    return sample(options[rng.integers(len(options))], n, freq, season, rng)


def pulses(n: int, rng) -> np.ndarray:
    """A train of pulses of a few steps (a promotion, a holiday)."""
    x = np.zeros(n, np.float32)
    for start in np.flatnonzero(rng.random(n) < rng.uniform(0.005, 0.05)):
        x[start:start + int(rng.integers(1, 6))] = 1.0
    return x


def held(n: int, rng, lo: float = None, hi: float = None) -> np.ndarray:
    """A level held between changes that come at a rate of its own: a rounded normal draw,
    or a draw between lo and hi."""
    changes = np.flatnonzero(rng.random(n) < rng.uniform(0.002, 0.03))
    k = len(changes) + 1
    levels = rng.normal(size=k).round(1) if lo is None else rng.uniform(lo, hi, k)
    return levels[np.searchsorted(changes, np.arange(n), side="right")].astype(np.float32)


def driver(n: int, freq: str, season: float, rng):
    """(values, role): a series, a train of pulses, or a setting held between its changes."""
    u = rng.random()
    if u < 0.55:
        return series(n, freq, season, rng), "known" if rng.random() < 0.7 else "past"
    if u < 0.8:
        return pulses(n, rng), "known"
    return held(n, rng), "action"


# ---------------------------------------------------------------- items: targets that listen to drivers
def driven(n: int, freq: str, season: float, rng) -> list:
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
    return channels + [(f"driver_{j}", d, "", role) for j, (d, role) in enumerate(drivers)]


# ---------------------------------------------------------------- mixed: rows that share hidden sources
def mixed(n: int, freq: str, season: float, rng) -> list:
    sources = []
    for _ in range(rng.integers(1, 5)):
        z = standard(series(n, freq, season, rng).astype(np.float64))
        sources.append(standard(np.cumsum(z)) if rng.random() < 0.25 else z)        # a drift the rows share
    width = int(rng.integers(8, 25) if rng.random() < 0.1 else rng.integers(2, 8))
    rows = []
    for _ in range(width):
        mix = np.zeros(n)
        for k in rng.choice(len(sources), min(len(sources), int(rng.integers(1, 4))), replace=False):
            lag = int(rng.choice(len(LAGS), p=LAGS))
            heard = np.concatenate([np.full(lag, sources[k][0]), sources[k][:n - lag]])
            mix += rng.normal() * RESPONSES[rng.integers(len(RESPONSES))](heard)
        own, share = series(n, freq, season, rng).astype(np.float64), rng.uniform(0.0, 0.9)
        rows.append(own.mean() + (own.std() or 1.0) * (math.sqrt(share) * standard(own)
                                                      + math.sqrt(1 - share) * standard(mix)))
    if width > 2 and rng.random() < 0.2:
        rows.append(np.sum(rows[:int(rng.integers(2, width + 1))], axis=0))          # the total of some rows
    roles = rng.choice(["target", "known", "past"], len(rows), p=[0.6, 0.2, 0.2])
    roles[rng.integers(len(rows))] = "target"
    return [(f"row_{j}", row, "", role) for j, (row, role) in enumerate(zip(rows, roles))]


# ---------------------------------------------------------------- graph: causes in a chain
def graph(n: int, freq: str, season: float, rng) -> list:
    width = int(rng.integers(9, 21) if rng.random() < 0.1 else rng.integers(3, 9))
    nodes = [driver(n, freq, season, rng) for _ in range(rng.integers(1, width // 2 + 1))]
    roots = len(nodes)
    for j in range(roots, width):
        causes = rng.choice(len(nodes), min(len(nodes), int(rng.integers(1, 4))), replace=False)
        alone = rng.random() < 0.3              # a life of its own beside its causes, or next to none
        base = series(n, freq, season, rng).astype(np.float64) if alone else rng.normal(size=n)
        y, _ = covariate_target(rng, base, np.stack([np.asarray(nodes[c][0], np.float64) for c in causes]), n,
                                len(LAGS) - 1, 0.0, P_SMOOTH, lag_p=LAGS, gain=GAIN if alone else (3.0, 10.0))
        nodes.append((y, "target" if j == width - 1 or rng.random() < 0.7 else "past"))
    return [(f"{'root' if j < roots else 'node'}_{j}", x, "", role) for j, (x, role) in enumerate(nodes)]


# ---------------------------------------------------------------- state: quantities that accumulate
def room(n, freq, season, rng):
    """A room loses its heat to the outside and gains some from a heater, on a plan of its own
    or switched by a thermostat."""
    outside = 10 + 8 * standard(series(n, freq, season, rng))
    tau, power = math.exp(rng.uniform(math.log(3), math.log(300))), rng.uniform(10, 40)
    noise = rng.normal(0, rng.uniform(0, 0.3), n)
    want = held(n, rng, 16, 24) if rng.random() < 0.5 else None
    plan = held(n, rng, 0, 1)
    inside, heat = np.empty(n), np.empty(n)
    t, on = outside[0] + power / 2, 0.0
    for i in range(n):
        if want is not None:
            on = float(t < want[i] + (0.5 if on else -0.5))
        heat[i] = plan[i] if want is None else on
        t += (outside[i] + power * heat[i] - t) / tau + noise[i]
        inside[i] = t
    rows = [("inside", inside, "degC", "target"), ("heater", heat, "", "action" if want is None else "past"),
            ("outside", outside, "degC", "known" if rng.random() < 0.6 else "past")]
    return rows + ([] if want is None else [("setpoint", want, "degC", "known")])


def tank(n, freq, season, rng):
    """A tank filled through a valve and drained by its own weight, up to its brim; the valve
    follows a plan or holds a level."""
    inflow = rng.uniform(0.5, 2) * swell(series(n, freq, season, rng))
    drain, brim, gain = rng.uniform(0.02, 0.3), rng.uniform(10, 100), rng.uniform(0.05, 1)
    want = held(n, rng, 2, brim) if rng.random() < 0.5 else None
    plan = held(n, rng, 0, 1)
    level, valve, h = np.empty(n), np.empty(n), rng.uniform(1, 10)
    for i in range(n):
        valve[i] = plan[i] if want is None else min(1.0, max(0.0, gain * (want[i] - h)))
        h = min(brim, max(0.0, h + valve[i] * inflow[i] - drain * math.sqrt(h)))
        level[i] = h
    rows = [("level", level, "m", "target"), ("valve", valve, "", "action" if want is None else "past"),
            ("inflow", inflow, "m3/s", "past"),
            ("outflow", drain * np.sqrt(level), "m3/s", "target" if rng.random() < 0.5 else "past")]
    return rows + ([] if want is None else [("setpoint", want, "m", "known")])


def stock(n, freq, season, rng):
    """A stock sold to a demand and refilled by orders that arrive after a delay, placed on a
    plan of their own (deliveries are then known ahead) or when the stock runs low."""
    demand = rng.poisson(math.exp(rng.uniform(0, 3.5)) * swell(series(n, freq, season, rng)))
    delay, mean = int(rng.integers(1, 15)), demand.mean() + 1e-9
    low = mean * delay * rng.uniform(0.8, 2.0)
    full = low + mean * rng.uniform(2, 20)
    plan = pulses(n, rng) * rng.poisson(mean * rng.uniform(5, 30), n) if rng.random() < 0.5 else None
    sales, kept, orders, arrivals = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n + delay)
    have, coming = full, 0.0
    for i in range(n):
        have, coming = have + arrivals[i], coming - arrivals[i]
        sales[i] = min(demand[i], have)
        have -= sales[i]
        orders[i] = plan[i] if plan is not None else full - have - coming if have + coming < low else 0.0
        arrivals[i + delay] += orders[i]
        coming += orders[i]
        kept[i] = have
    return [("sales", sales, "units", "target"), ("stock", kept, "units", "target"),
            ("orders", orders, "units", "past" if plan is None else "action"),
            ("deliveries", arrivals[:n], "units", "past" if plan is None else "known")]


def queue(n, freq, season, rng):
    """A line of arrivals waiting for servers, whose number follows a plan or the length of
    the line (one more when it is long, one fewer when it is short)."""
    rate = math.exp(rng.uniform(0.5, 4))
    arrivals = rng.poisson(rate * swell(series(n, freq, season, rng)))
    each = rate / rng.uniform(1, 8)                 # served by one server in a step
    long, review = rate * rng.uniform(1, 5), int(rng.integers(1, 20))
    plan = np.round(held(n, rng, 0.5, 1.5) * rate / each) if rng.random() < 0.5 else None
    waiting, served, servers = np.empty(n), np.empty(n), np.empty(n)
    line, s = 0.0, round(rate / each)
    for i in range(n):
        if plan is not None:
            s = plan[i]
        elif i % review == 0:
            s = max(1, s + (line > long) - (line < long / 4))
        served[i] = min(line + arrivals[i], s * each)
        line += arrivals[i] - served[i]
        waiting[i], servers[i] = line, s
    return [("waiting", waiting, "", "target"), ("served", served, "", "target"), ("arrivals", arrivals, "", "past"),
            ("servers", servers, "", "past" if plan is None else "action")]


def mover(n, freq, season, rng):
    """An object pushed along one or two axes between walls: the push follows a plan of its
    own, or seeks a goal that moves."""
    rows, free = [], rng.random() < 0.5
    for axis in "xy"[:int(rng.integers(1, 3))]:
        wall, speed, drag = rng.uniform(5, 100), rng.uniform(0.05, 1.0), rng.uniform(0, 0.95)
        noise = rng.normal(0, speed * rng.uniform(0, 0.2), n)
        plan, goal = np.round(np.clip(held(n, rng), -1, 1)), held(n, rng, -wall, wall)
        where, push, at, v = np.empty(n), np.empty(n), 0.0, 0.0
        for i in range(n):
            push[i] = plan[i] if free else np.sign(goal[i] - at) * (abs(goal[i] - at) > speed)
            v = drag * v + (1 - drag) * speed * push[i]
            at = min(wall, max(-wall, at + v + noise[i]))
            where[i] = at
        rows += [(f"position_{axis}", where, "m", "target"), (f"push_{axis}", push, "", "action" if free else "past")]
        rows += [] if free else [(f"goal_{axis}", goal, "m", "known")]
    return rows


def linear(n, freq, season, rng):
    """Hidden states that decay and swing (a random matrix of spectral radius below one),
    pushed by drivers and by noise, read through a few of their combinations."""
    d = int(rng.integers(2, 7))
    a = rng.normal(size=(d, d))
    a *= (1 - math.exp(rng.uniform(math.log(0.003), math.log(0.3)))) / np.abs(np.linalg.eigvals(a)).max()
    drivers = [driver(n, freq, season, rng) for _ in range(rng.integers(1, 4))]
    reach = rng.normal(size=(d, len(drivers))) * (rng.random((d, len(drivers))) < 0.6)
    push = reach @ np.stack([standard(np.asarray(u, np.float64)) for u, _ in drivers])
    push += rng.normal(0, rng.uniform(0.05, 1), (d, n))
    x, states = np.zeros(d), np.empty((n, d))
    for i in range(n):
        x = a @ x + push[:, i]
        states[i] = x
    read = rng.normal(size=(int(rng.integers(1, 5)), d))
    return ([(f"output_{k}", states @ c, "", "target") for k, c in enumerate(read)]
            + [(f"input_{j}", u, "", role) for j, (u, role) in enumerate(drivers)])


WORLDS = (room, tank, stock, queue, mover, linear)


def state(n: int, freq: str, season: float, rng) -> list:
    return WORLDS[rng.integers(len(WORLDS))](n, freq, season, rng)


# ---------------------------------------------------------------- counts: a rate and what is known ahead
def ahead(flag: np.ndarray, lead: int) -> np.ndarray:
    """A flag and the `lead` steps before it, rising to it: what is prepared in advance."""
    out = flag.astype(np.float64)
    for k in range(1, lead + 1):
        out[:-k] = np.maximum(out[:-k], flag[k:] * (1 - k / (lead + 1)))
    return out


def counts(n: int, freq: str, season: float, rng) -> list:
    shared, feasts = [], []
    for j in range(rng.integers(0, 3)):                 # days that come back, prepared for or not
        flag, every = np.zeros(n, np.float32), int(rng.integers(max(8, n // 20), max(9, n // 3)))
        for start in range(int(rng.integers(every)), n, every):
            flag[start:start + int(rng.integers(1, 6))] = 1.0
        feasts.append(ahead(flag, int(rng.integers(1, 8)) if rng.random() < 0.5 else 0))
        shared.append((f"feast_{j}", flag, "", "known"))
    closed = pulses(n, rng) if rng.random() < 0.3 else None
    weather = standard(series(n, freq, season, rng)) if rng.random() < 0.5 else None
    channels = []
    for k in range(int(rng.choice(4, p=[0.5, 0.2, 0.15, 0.15])) + 1):
        rate = math.exp(rng.uniform(math.log(0.1), math.log(200))) * np.exp(
            rng.uniform(0.1, 0.8) * standard(series(n, freq, season, rng)))
        promotion = pulses(n, rng)
        price = (1 + 0.2 * np.tanh(held(n, rng))) * (1 - rng.uniform(0.1, 0.5) * promotion)
        r = math.exp(-1.0 / rng.uniform(1, 10))         # what a promotion takes from the steps after it
        after = lfilter([1 - r], [1, -r], np.r_[0.0, promotion[:-1]]) * (1 - promotion)
        rate = rate * price ** -rng.uniform(0.5, 4.0) * (1 - rng.uniform(0, 0.6) * after)
        for feast in feasts:
            rate = rate * (1 + rng.uniform(-0.8, 3.0) * feast)
        if weather is not None:                         # nothing near a comfort point, more on either side
            away = np.maximum(np.abs(weather - rng.normal()) - rng.uniform(0, 1), 0)
            rate = rate * (1 + rng.uniform(0, 1.5) * away ** rng.integers(1, 3))
        rate = np.minimum(rate if closed is None else rate * (1 - closed), 1e6)
        u, spread = rng.random(), rng.uniform(0.5, 5)
        y = (rng.poisson(rate) if u < 0.6 else rng.poisson(rate * rng.gamma(spread, 1 / spread, n)) if u < 0.8
             else rate * np.exp(rng.normal(0, 0.1, n)))
        if rng.random() < 0.2:                          # a ceiling: what could be sold, served, carried
            y = np.minimum(y, np.quantile(y, rng.uniform(0.8, 0.98)))
        channels += [(f"sales_{k}", y, "units", "target"), (f"price_{k}", price, "", "known")]
        channels += [(f"promotion_{k}", promotion, "", "known")] if rng.random() < 0.5 else []
    channels += shared + ([] if closed is None else [("closed", closed, "", "known")])
    return channels + ([] if weather is None else [("weather", weather, "", "known" if rng.random() < 0.6 else "past")])


# The names are those of the subsets: none may be a kind of the families of series alone
# (synth_calendar_<freq> is one of build_synthetic_v8).
FAMILIES = {"items": driven, "mixed": mixed, "graph": graph, "state": state, "counts": counts}


def build(args):
    family, freq, out, seed = args
    length, count = GRID[freq]
    season = season_length(freq, weekly=True) or 0.0
    k = list(FAMILIES).index(family)
    rng = np.random.default_rng([seed, 9] + [k] * (k > 0))
    items = ({"id": f"{freq}_{i}", "start": None, "channels": FAMILIES[family](length, freq, season, rng)}
             for i in range(count // ITEMS))
    return emit_items(out, f"synth_{family}_{freq}", items, freq, "synthetic", "",
                      "scripts/build_synthetic_items.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(family, f, a.out, i) for family in a.families for i, f in enumerate(GRID)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(build, jobs))
    print(f"{len(rows)} subsets, {sum(r['n_obs'] for r in rows) / 1e9:.2f} B observations")


if __name__ == "__main__":
    main()
