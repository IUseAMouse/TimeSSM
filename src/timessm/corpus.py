"""
Batches from corpus v4 (scripts/build_corpus_v4.py).

Each batch is drawn in a worker: rate class, real or synthetic, family, subset,
series weighted by length, forecast origin. Rate classes are drawn evenly enough
that a low-frequency series is not drowned by billions of 5-minute points.
Series shorter than the window are left padded with NaN and read through the
mask. With probability `p_decimate` a window is decimated by block means at a
random factor and its Delta scale follows.

A batch holds `groups` draws of a subset and a decimation factor, each giving
batch / groups windows. The S4D layers compute one kernel per distinct Delta
scale in a batch, so the number of groups bounds that cost.

Multivariate batches (`p_multi` > 0, a corpus with groups.npz): with probability
`p_multi` a batch holds items of V variates instead, (x [B, V, L], y [B, V, H], w [B],
roles [B, V], valid [B, V]) with B * V close to the batch size. An item is either a real
multivariate item of the corpus (its variates on one time axis, one origin, one
decimation, one sign) or, with probability `p_cov_synth`, a synthetic target built from
a real window and 1-4 covariates (see covariate_target). Roles: at least one target;
the other variates of a real item are targets, past covariates or future covariates
(their known horizon is y); synthetic covariates are future (p 0.7) or past ones. With
`p_mixed` and `p_chain`, those shares of the synthetic items are instead windows of the
corpus tied as the stored synthetic items are (mixed: mixes of hidden sources; graph: causes
in a chain), 2 to 24 rows with the roles the family gives, with `p_blend` windows tied by
blend (plain sums of series that are rows themselves), and with `p_calendar` a window
whose dates the corpus knows, beside where each of its steps stands in the day, the week and
the year (calendar), known in advance; with `p_copy`, a synthetic item has that chance that
one of its rows is another's, up to a gain and a level. With `p_dated`, that share of the
batches of real items and of built targets with their covariates give each item the calendar
of its dates as well, in rows known in advance after its own. With
`p_declared`, an item whose source says what its variates are (the `role` of its sidecar)
keeps those roles with that probability, a variate without one drawing its own as before.
With `p_synth_items`, that share of the corpus' items comes from its synthetic families
(the subsets named synth*), whatever their size beside the real ones. With `p_favored`, the
real families whose names start with `favored` (several prefixes joined by commas, with a share
for each) hold that share of the real draws, windows and
items alike, the other real families keeping their proportions. With `p_driven`, the real
families of items that declare a driver hold that share of the draws of real items outside the
favored ones.

A series its source declares known in advance or decided is never drawn as a window of its
own: one does not forecast a calendar or a setting.

With `p_exact`, that share of the rows of a batch of windows are series without noise, drawn on
the fly (exact_series): a forecast of them is right or wrong by its own precision alone. With
`p_exact_base`, that share of the built items have such a series as the base of their target: the
target is then its own law plus what its covariates do, and nothing else.

With `p_recur`, that share of the windows and of the bases of the built items carry something
that returns at a period of their own (with_returns), whatever the cadence they are read at: a
bump, a ramp, a plateau or a short pattern every P steps, P anywhere between 6 steps and half
the context.
"""

import inspect
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset

from timejepa.data.frequency import BASE_SEASON, parse_frequency, season_length

from . import sidecar
from .groups import aligned, load_groups, span
from .patched import ACTION, FUTURE_COVARIATE, PAST_COVARIATE, TARGET

# Daily subsets with a human weekly rhythm (FlowState's rule).
WEEKLY = ("favorita", "m5", "nn5", "uber", "rideshare", "vehicle_trips", "covid_mobility",
          "pedestrian", "taxi", "bitcoin", "synth", "fevr")
# Whole subsets kept out of training: model selection reads them, never GIFT-Eval.
DEV_SUBSETS = ("favorita_sales", "favorita_transactions", "fred_md", "gfc12_load", "gfc14_load",
               "gfc17_load", "kdd2022", "m5", "tourism_monthly", "tourism_quarterly",
               "tourism_yearly", "cif_2016_12", "alibaba_cluster_trace_2018", "LOS_LOOP")
# Multivariate subsets kept out of training as well when the run reads items: the
# multivariate dev (kelmarsh: power as target, wind as a future covariate).
DEV_MULTI = ("beijing_air_quality", "PEMS08", "kelmarsh_power", "kelmarsh_rpm",
             "kelmarsh_temp", "kelmarsh_wind")
# Whole sources of the fourth batch a control leaves out: items with the roles their sources
# declare (drivers known in advance, co-measured quantities, settings), one or two per domain,
# read to tell what reading an item is worth on sources never seen. The two chambers are real
# interventions. A final run trains on them too (train_subsets(dev_items=True)).
DEV_ITEMS = ("urbanev_H", "drammen_buildings_H", "sgcc_renewables_15T", "uci_online_retail_D",
             "cdc_nhsn_hospital_W", "caravan_camelsgb_D", "nantes_bikes_H", "t1d_uom_5T",
             "causal_chamber_wind_S", "causal_chamber_light_S")
DECIMATION = (2, 3, 4, 6, 8, 12)
WIDTHS = (2, 3, 4, 6, 8, 12, 16, 24, 32)    # classes of item widths, each up to its bound (same_width)
# Draw weight of each rate class.
RATE_WEIGHT = {"S": 2.5, "5T": 3.5, "15T": 4.5, "H": 5.5, "D": 3.9, "W": 2.8, "M": 2.2,
               "Q": 1.0, "A": 1.0}
# Roles a sidecar declares -> rows of an item; -1 for a series without one.
ROLE = {"target": TARGET, "past": PAST_COVARIATE, "known": FUTURE_COVARIATE, "action": ACTION}


def family(subset: str) -> str:
    name = re.sub(r"_(18|19|20)\d{2}$", "", subset)
    return re.sub(r"(_s\d+|_dec\d+)$", "", name)


def item_family(members) -> str:
    """Family of a multivariate item: its subset's, or the common prefix of its subsets
    (kelmarsh_power, kelmarsh_wind... -> kelmarsh)."""
    names = sorted({m[0].name for m in members})
    if len(names) == 1:
        return family(names[0])
    return os.path.commonprefix(names).rstrip("_") or family(names[0])


def _parsed(freq, name: str = ""):
    """(unit, n) of a declared frequency. One that is missing or not recognised is an error
    that names the subset: there is no default rate."""
    parsed = parse_frequency(freq) if freq else None
    if parsed is None or parsed[1] < 1:
        raise ValueError((f"subset {name}: " if name else "") + f"frequency {freq!r} is not "
                         "recognised (S, T or min, H, D or B, W, M, Q, A or Y, after a whole "
                         "number of them): declare it in the manifest of the corpus")
    return parsed


def rate_class(freq) -> str:
    unit, n = _parsed(freq)
    if unit == "T":
        return "5T" if n <= 5 else "15T"
    return unit


def subset_scale(name: str, freq) -> float:
    """w = 24 / season, always > 0. A subset without a recognised frequency is refused when
    the corpus is loaded: at w = 0 it would train with Delta = 0 (the S4D state frozen, every
    token at position 0) and nothing in the loss would say so; at a default rate it would
    teach the rate knob a cadence nobody declared."""
    _parsed(freq, name)
    return BASE_SEASON / season_length(freq, weekly=any(name.startswith(p) for p in WEEKLY))


class Subset:
    def __init__(self, root: Path, name: str, freq):
        self.name, self.scale = name, subset_scale(name, freq)
        self.rate = rate_class(freq)
        self.synthetic = name.startswith("synth")
        self.values = np.load(root / f"{name}.values.npy", mmap_mode="r")
        self.offsets = np.load(root / f"{name}.offsets.npy")
        self.lengths = np.diff(self.offsets)
        self.clock = None               # sidecar.dates, read by the runs that ask for calendars
        said = sidecar.roles(root, name)
        self.roles = None if said is None else np.select([said == r for r in ROLE],
                                                         list(ROLE.values()), -1)

    def series(self, i: int) -> np.ndarray:
        return self.values[self.offsets[i]:self.offsets[i + 1]]

    def when(self, i: int, steps: np.ndarray):
        """(seconds since 1970 of the stored steps `steps` of series i, seconds of one step);
        None when the source gives no date, or counts in business days."""
        if self.clock is None:
            return None
        start, freq, item, shift = self.clock
        j = item[i]
        if start[j] == sidecar.NO_DATE or str(freq[j]).lstrip("0123456789 ").lower().startswith("b"):
            return None                 # "B" reads as a day, and its steps skip the weekends
        unit, n = parse_frequency(str(freq[j])) or ("", 0)
        if not n:
            return None
        steps = steps + int(shift[i])
        if unit in MONTHS:
            first = np.datetime64(int(start[j]), "s").astype("datetime64[M]")
            return ((first + steps * (n * MONTHS[unit])).astype("datetime64[s]").astype(np.float64),
                    n * MONTHS[unit] * 30.44 * 86400)
        return start[j] + steps * float(n * SECONDS[unit]), n * SECONDS[unit]


def declared(members) -> np.ndarray:
    """The declared role of each member of an item, -1 without one."""
    return np.array([-1 if s.roles is None else s.roles[i] for s, i, _ in members])


def data_kwargs(data) -> dict:
    """The arguments of WindowBatches that the `data` block of a config sets."""
    args = inspect.signature(WindowBatches.__init__).parameters
    return {k: v for k, v in data.items() if k in args and k not in ("root", "seed", "names")}


def load_subsets(root, names: Sequence[str]) -> Dict[str, Subset]:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    return {n: Subset(root, n, manifest[n]["freq"]) for n in names if manifest[n]["n_obs"]}


def train_subsets(root, multivariate: bool = False, dev_items: bool = False) -> List[str]:
    """Every non-empty subset but the dev ones (and the multivariate dev ones for a
    multivariate run); with `dev_items`, the held-out sources of the fourth batch as well."""
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    dev = (set(DEV_SUBSETS) | (set() if dev_items else set(DEV_ITEMS))
           | (set(DEV_MULTI) if multivariate else set()))
    return sorted(n for n, r in manifest.items() if r["n_obs"] and n not in dev)


def recurring(rng, n: int, n_context: int) -> np.ndarray:
    """What returns along n steps every P steps, P ~ logU(6, n_context / 2) whole (the context
    shows two returns or more; zeros under 12 steps of context), of height 1 and either sign: a
    bump in the middle of the period (a bell of deviation logU(0.5, P / 8) steps), a ramp over the
    whole period (a sawtooth, rising or falling), a plateau held over U(0.05, 0.5) of the period,
    or a pattern of logU(2, min(48, P / 2)) points drawn one by one at its start. Half the time
    each return has a height of its own (a factor of log-deviation 0.25); else all are the same."""
    if n_context < 12:
        return np.zeros(n)
    P = int(math.exp(rng.uniform(math.log(6.0), math.log(n_context / 2))))
    at = np.arange(n) + int(rng.integers(P))
    d, kind = at % P, int(rng.integers(4))
    if kind == 0:
        shape = np.exp(-0.5 * ((d - P / 2) / math.exp(rng.uniform(math.log(0.5), math.log(P / 8)))) ** 2)
    elif kind == 1:
        shape = d / P if rng.random() < 0.5 else 1.0 - d / P
    elif kind == 2:
        shape = (d < rng.uniform(0.05, 0.5) * P).astype(np.float64)
    else:
        points = rng.normal(size=int(math.exp(rng.uniform(math.log(2.0), math.log(min(48.0, P / 2))))))
        shape = np.concatenate([points / np.abs(points).max(), np.zeros(P - len(points))])[d]
    if rng.random() < 0.5:
        shape = shape * np.exp(rng.normal(0.0, 0.25, n // P + 2))[at // P]
    return rng.choice((-1.0, 1.0)) * shape


def with_returns(rng, context: np.ndarray, target: np.ndarray):
    """A window (context, target) with what `recurring` draws added along both, at a height
    logU(0.5, 6) times the deviation of the context."""
    full = np.concatenate([context, target]).astype(np.float64)
    seen = context[np.isfinite(context)]
    sd = float(seen.std()) if seen.size and seen.std() > 0 else 1.0
    full += math.exp(rng.uniform(math.log(0.5), math.log(6.0))) * sd * recurring(rng, len(full), len(context))
    return full[:len(context)].astype(np.float32), full[len(context):].astype(np.float32)


def wander(rng, n: int, n_context: int) -> np.ndarray:
    """A weight that drifts over n steps, of mean 1 over the first n_context: the exponential
    of a path of deviation s ~ U(0.3, 1) that forgets itself over tau = n_context * 2^U(-4, 1)
    steps (between a sixteenth of the context and twice it), drawn at knots tau / 4 steps apart
    (each exp(-1/4) of the one before, plus what keeps the deviation) and read by lines between."""
    s, tau = rng.uniform(0.3, 1.0), n_context * 2.0 ** rng.uniform(-4.0, 1.0)
    knots, r = np.arange(0.0, n + tau / 4, tau / 4), math.exp(-0.25)
    u = np.empty(len(knots))
    u[0] = rng.normal(0.0, s)
    for i, e in enumerate(rng.normal(0.0, s * math.sqrt(1 - r * r), len(knots) - 1)):
        u[i + 1] = r * u[i] + e
    m = np.exp(np.interp(np.arange(n), knots, u))
    return m / m[:n_context].mean()


def covariate_target(rng, base: np.ndarray, covariates: np.ndarray, n_context: int,
                     max_lag: int, p_null: float = 0.0, p_smooth: float = 0.0,
                     parts: Optional[list] = None, lag_p: Optional[Sequence[float]] = None,
                     gain: Sequence[float] = (0.5, 2.0), kinds: int = 4, p_gate: float = 0.0,
                     p_drift: float = 0.0):
    """A target driven by covariates: y = b + sd(b) * sum_j a_j g_j(c_j delayed by l_j).

    base [T] (context then horizon), covariates [C, T] on the same axis; each c_j is
    standardized on the first `n_context` steps (missing read as 0), delayed by l_j in
    [0, max_lag] (the first value repeated), passed through g_j in {identity, tanh(2x),
    step x > 0, x * standardized base} and weighted by a_j ~ N(0, s^2), s ~ U(*gain).
    With probability `p_null` a covariate has no effect at all (a_j = 0: a column that is
    there and does nothing); with probability `p_smooth` its effect has memory, g_j being
    passed through a first-order filter of time constant tau ~ logU(1, 32) steps (a response
    that builds up and fades). Both off by default: the draws are then those of before.
    Returns (y [T], spec), spec the draws (kinds, lags, weights) for the record. A list
    given as `parts` receives the effect of each covariate, sd(b) * a_j * g_j [T] (their sum
    is y - b); the draws do not change. `lag_p` gives the probability of each delay 0, 1, ...
    in place of the even draw over [0, max_lag]. With `kinds` 6, g_j is also |x - c| or
    max(x - c, 0), c ~ N(0, 0.7^2): a target that rises on either side of a level of the
    covariate, or beyond it only (cold and heat on a load; the first four draws are unchanged).
    With probability `p_gate` a covariate of zeros and ones is a gate instead of a term of the
    sum (kind GATE, no delay): where it leaves the value it mostly has over the context, the
    target is r + m (y - r), r its rest level (0 for a base never negative over the context,
    else the lowest value there), m = 0 half the time (a closed day), else m ~ logU(0.25, 3)
    (activity cut or raised in proportion to its level: a holiday, a promotion). Off by
    default, and the draws are then those of before. With probability `p_drift` the weight of
    a covariate drifts along the item (a_j times `wander`): what ties a target to its drivers
    is then read from the end of its context rather than from the whole. Off by default."""
    def standard(x):
        ref = x[:n_context]
        mu = np.nanmean(ref) if np.isfinite(ref).any() else 0.0
        sd = np.nanstd(ref) if np.isfinite(ref).any() else 1.0
        return np.nan_to_num((x - mu) / (sd if sd > 0 else 1.0))
    b_hat = standard(base)
    sd_b = np.nanstd(base[:n_context]) if np.isfinite(base[:n_context]).any() else 1.0
    sd_b = sd_b if sd_b > 0 else 1.0
    effect = np.zeros_like(base, dtype=np.float64)
    spec = []
    scale = rng.uniform(*gain)
    gates = []
    for c in covariates:
        if p_gate > 0 and np.isin(c, (0.0, 1.0)).all() and rng.random() < p_gate:
            m = 0.0 if rng.random() < 0.5 else math.exp(rng.uniform(math.log(0.25), math.log(3.0)))
            gates.append((len(spec), c != np.round(c[:n_context].mean()), m))
            spec.append((GATE, 0, m))
            if parts is not None:
                parts.append(None)
            continue
        kind = int(rng.integers(kinds))
        lag = int(rng.integers(0, max_lag + 1) if lag_p is None else rng.choice(len(lag_p), p=lag_p))
        lag = min(lag, len(base) - 1)
        a = float(rng.normal(0.0, scale))
        z = standard(c)
        z = np.concatenate([np.full(lag, z[0]), z[:len(z) - lag]]) if lag else z
        if kind >= 4:
            z = z - rng.normal(0.0, 0.7)
        g = (z, np.tanh(2 * z), (z > 0).astype(np.float64), z * b_hat, np.abs(z),
             np.maximum(z, 0))[kind]
        if p_null > 0 and rng.random() < p_null:
            a = 0.0
        if p_smooth > 0 and rng.random() < p_smooth:
            r = math.exp(-1.0 / math.exp(rng.uniform(0.0, math.log(32.0))))
            acc, out = g[0], np.empty_like(g)
            for i in range(len(g)):
                acc = r * acc + (1 - r) * g[i]
                out[i] = acc
            g = out
        if p_drift > 0 and rng.random() < p_drift:
            g = g * wander(rng, len(g), n_context)
        effect += a * g
        spec.append((kind, lag, a))
        if parts is not None:
            parts.append((sd_b * a * g).astype(np.float64))
    y = base + sd_b * effect
    low = np.nanmin(base[:n_context]) if np.isfinite(base[:n_context]).any() else 0.0
    rest = min(float(low), 0.0)
    for j, on, m in gates:
        gated = np.where(on, rest + m * (y - rest), y)
        if parts is not None:
            parts[j] = gated - y
        y = gated
    return y.astype(np.float32), spec


SECONDS = {"S": 1, "T": 60, "H": 3600, "D": 86400, "W": 7 * 86400}     # of one step; the others
MONTHS = {"M": 1, "Q": 3, "A": 12}                                      # count in months


def calendar(seconds: np.ndarray, step: float) -> np.ndarray:
    """Where instants stand in their day, their week (0 on Monday) and their year, each from 0
    to 1: one row per cycle that holds two steps of `step` seconds or more -> [0 to 3, T]."""
    t = np.asarray(seconds, np.float64)
    year = t.astype("datetime64[s]").astype("datetime64[Y]")
    lo, hi = (y.astype("datetime64[s]").astype(np.float64) for y in (year, year + 1))
    day = t / 86400
    rows = ((day % 1, 86400), ((day + 3) % 7 / 7, 7 * 86400), ((t - lo) / (hi - lo), 365 * 86400))
    return np.array([r for r, cycle in rows if cycle >= 2 * step], np.float32).reshape(-1, len(t))


def with_calendar(c: np.ndarray, t: np.ndarray, valid: np.ndarray, when, k: int):
    """An item (context [V, c], target [V, h], valid [V], its valid rows first) and, after them,
    the calendar of its dates: 3 rows, missing beyond the cycles its rate shows, or all of them
    without a date (`when`: Subset.when of its steps, decimated by k) -> the same of V + 3 rows."""
    n, rows = int(valid.sum()), np.full((3, c.shape[1] + t.shape[1]), np.nan, np.float32)
    if when:
        said = calendar(when[0], k * when[1])
        rows[:len(said)] = said
    vals = np.insert(np.concatenate([c, t], 1), n, rows, 0)
    return vals[:, :c.shape[1]], vals[:, c.shape[1]:], np.insert(valid, n, np.isfinite(rows).any(1))


# Rows tied to one another. The stored synthetic items (scripts/build_synthetic_items.py) and
# the items built on the fly from windows of the corpus share what follows: `series` is a call
# that gives a series of n steps, a generator's there and a window here. The delays are those
# the real items of the corpus show (0, 1, 2 to 6, 7 to 24 steps); a quarter of the effects have
# a memory.
GATE = 6                # the kind of a covariate that gates its target (covariate_target)
LAGS, P_SMOOTH, GAIN = np.r_[0.65, 0.15, np.full(5, 0.024), np.full(18, 0.08 / 18)], 0.25, (0.75, 3.0)
RESPONSES = (lambda z: z, lambda z: np.tanh(2 * z), lambda z: np.maximum(z, 0), np.abs, np.square)


def moments(x: np.ndarray, n: Optional[int] = None):
    """Mean and deviation of x over its first n steps (all of them by default), where it is
    observed."""
    ref = x[:n]
    seen = np.isfinite(ref)
    ref = ref if seen.all() else ref[seen]
    return (ref.mean(), ref.std()) if len(ref) else (0.0, 0.0)


def standard(x: np.ndarray, n: Optional[int] = None) -> np.ndarray:
    """x less its mean over its deviation (moments); a step that is missing reads 0."""
    mu, sd = moments(x, n)
    z = (x - mu) / (sd or 1.0)
    return z if np.isfinite(z).all() else np.nan_to_num(z)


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


def driver(n: int, rng, series):
    """(values, role): a series, a train of pulses, or a setting held between its changes."""
    u = rng.random()
    if u < 0.55:
        return series(), "known" if rng.random() < 0.7 else "past"
    if u < 0.8:
        return pulses(n, rng), "known"
    return held(n, rng), "action"


def delayed(x: np.ndarray, lag: int) -> np.ndarray:
    """x read `lag` steps late, its first value repeated."""
    return np.concatenate([np.full(lag, x[0]), x[:len(x) - lag]])


def beside(own: np.ndarray, mix: np.ndarray, share: float, n_context: Optional[int]) -> np.ndarray:
    """A row at the level and deviation of `own`: `share` of its variance its own part, the rest
    `mix`. It is missing where its own part is."""
    mu, sd = moments(own, n_context)
    return mu + (sd or 1.0) * (math.sqrt(share) * ((own - mu) / (sd or 1.0))
                               + math.sqrt(1 - share) * standard(mix, n_context))


def mixed(n: int, rng, series, width: Optional[int] = None, n_context: Optional[int] = None) -> list:
    """Rows that are mixes of one to four hidden sources, each read at a delay and through a
    response of its own, beside a part of their own: rows that lead others, rows that drift
    together (a source in four is summed over time), a row that is the total of others. No row
    is a driver by nature. -> [(name, values [n], unit, role)], `width` rows (2 to 24 by
    default) or one more. Means and deviations are read on the first `n_context` steps."""
    sources = []
    for _ in range(rng.integers(1, 5)):
        z = standard(series().astype(np.float64), n_context)
        sources.append(standard(np.cumsum(z), n_context) if rng.random() < 0.25 else z)
    if width is None:
        width = int(rng.integers(8, 25) if rng.random() < 0.1 else rng.integers(2, 8))
    rows = []
    for _ in range(width):
        mix = np.zeros(n)
        for k in rng.choice(len(sources), min(len(sources), int(rng.integers(1, 4))), replace=False):
            heard = delayed(sources[k], min(int(rng.choice(len(LAGS), p=LAGS)), n - 1))
            mix += rng.normal() * RESPONSES[rng.integers(len(RESPONSES))](heard)
        own, share = series().astype(np.float64), rng.uniform(0.0, 0.9)
        rows.append(beside(own, mix, share, n_context))
    if width > 2 and rng.random() < 0.2:
        rows.append(np.sum(rows[:int(rng.integers(2, width + 1))], axis=0))
    roles = rng.choice(["target", "known", "past"], len(rows), p=[0.6, 0.2, 0.2])
    roles[rng.integers(len(rows))] = "target"
    return [(f"row_{j}", row, "", role) for j, (row, role) in enumerate(zip(rows, roles))]


def blend(n: int, rng, series, width: Optional[int] = None, n_context: Optional[int] = None) -> list:
    """Rows that are plain weighted sums of one to three series, the series themselves among
    the rows and most of them known in advance: what `mixed` hides is shown and no response
    bends it, so a target is read off the rows beside it as far as its own part goes (up to
    half of its variance). A source in four is summed over time: rows that drift together.
    -> as mixed, `width` rows (2 to 24 by default), the sources first."""
    if width is None:
        width = int(rng.integers(8, 25) if rng.random() < 0.1 else rng.integers(2, 8))
    rows = []
    for _ in range(rng.integers(1, min(3, width - 1) + 1)):
        x = series().astype(np.float64)
        x = np.cumsum(standard(x, n_context)) if rng.random() < 0.25 else x
        rows.append((x, "known" if rng.random() < 0.7 else "past"))
    sources = [standard(x, n_context) for x, _ in rows]
    for _ in range(width - len(sources)):
        mix = np.zeros(n)
        for k in rng.choice(len(sources), int(rng.integers(1, len(sources) + 1)), replace=False):
            mix += rng.normal() * delayed(sources[k], min(int(rng.choice(len(LAGS), p=LAGS)), n - 1))
        rows.append((beside(series().astype(np.float64), mix, rng.uniform(0.0, 0.5), n_context), "target"))
    return [(f"row_{j}", x, "", role) for j, (x, role) in enumerate(rows)]


def graph(n: int, rng, series, width: Optional[int] = None, n_context: Optional[int] = None) -> list:
    """Causes in a chain: the first rows are drivers, each of the others listens to one to
    three rows before it (a mediator, a common cause) through covariate_target, and most
    have next to no life of their own. -> as mixed, `width` rows (3 to 20 by default), the
    last one a target."""
    if width is None:
        width = int(rng.integers(9, 21) if rng.random() < 0.1 else rng.integers(3, 9))
    nodes = [driver(n, rng, series) for _ in range(rng.integers(1, width // 2 + 1))]
    roots = len(nodes)
    for j in range(roots, width):
        causes = rng.choice(len(nodes), min(len(nodes), int(rng.integers(1, 4))), replace=False)
        alone = rng.random() < 0.3
        base = series().astype(np.float64) if alone else rng.normal(size=n)
        y, _ = covariate_target(rng, base, np.stack([np.asarray(nodes[c][0], np.float64) for c in causes]),
                                n if n_context is None else n_context, len(LAGS) - 1, 0.0, P_SMOOTH,
                                lag_p=LAGS, gain=GAIN if alone else (3.0, 10.0))
        nodes.append((y, "target" if j == width - 1 or rng.random() < 0.7 else "past"))
    return [(f"{'root' if j < roots else 'node'}_{j}", x, "", role) for j, (x, role) in enumerate(nodes)]


def compensated_rates(target: np.ndarray, item: np.ndarray, share: float) -> np.ndarray:
    """Rate class probabilities of the windows drawn by rate, such that the whole stream
    follows `target` when a `share` of the draws are items whose classes follow `item`:
    (1 - share) * p + share * item = target. A class the items alone fill beyond its
    target is clipped at 0 (the stream then exceeds the target there) and p renormalized."""
    p = np.clip(np.asarray(target, float) - share * np.asarray(item, float), 0.0, None)
    return p / p.sum()


EXACT_CYCLES = (4, 7, 12, 24, 48, 52, 96, 168, 288, 336)


def exact_series(rng, steps: int, horizon: int, cycles: Sequence[int] = EXACT_CYCLES):
    """A series without noise, whose law its context shows whole (the last `horizon` steps are to be
    forecast): x[t] = level(t) + amplitude(t) * shape[t mod cycle] * week[(t // cycle) mod 7], plus a
    step of level before the horizon one time in five. The level is a line (flat three times in ten
    under a cycle); the shape of a cycle is a sum of one to three harmonics or a pattern drawn point
    by point, smoothed or not (none one time in four, or when the context does not hold three cycles:
    a line alone); the amplitude is constant, or follows the level, or its own line; one time in four,
    with room for three of them, seven cycles in a row each have their own factor (the days of a week).
    The cycle is one of `cycles`. Returns (x [steps] float32, cycle, period): x[t] - 2 x[t + period] +
    x[t + 2 period] = 0 wherever no step lies between."""
    t = np.arange(steps, dtype=np.float64)
    cycle = int(rng.choice(cycles))
    period = cycle
    if rng.random() < 0.25 or 3 * cycle > steps - horizon:
        shape = np.zeros(cycle)
    elif rng.random() < 0.5:
        phase = 2 * np.pi * np.arange(cycle) / cycle
        shape = sum(rng.normal() / k * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
                    for k in range(1, int(rng.integers(1, 4)) + 1))
    else:
        shape = rng.normal(size=cycle)
        width = int(rng.integers(1, max(2, cycle // 4)))
        shape = np.convolve(np.tile(shape, 3), np.ones(width) / width, "same")[cycle:2 * cycle]
    shape = shape / (np.abs(shape).max() or 1.0)
    season = shape[np.arange(steps) % cycle]
    if shape.any() and rng.random() < 0.25 and 21 * cycle <= steps - horizon:
        period = 7 * cycle
        season = season * rng.uniform(0.3, 1.5, size=7)[(np.arange(steps) // cycle) % 7]
    amp = math.exp(rng.normal(0.0, 1.0))
    level = rng.normal(0.0, 5.0) * amp
    if not shape.any():         # a line alone always has a slope float32 can tell from its level
        level = level + rng.choice((-1.0, 1.0)) * math.exp(rng.normal(0.5, 1.0)) * amp * (t / steps)
    elif rng.random() < 0.7:
        level = level + rng.normal(0.0, 3.0) * amp * (t / steps)
    kind = rng.random()
    if kind < 0.25 and (np.min(level) > 0 or np.max(level) < 0):
        amplitude = rng.uniform(0.05, 0.6) * np.abs(level)          # a cycle in proportion to its level
    elif kind < 0.5:
        amplitude = amp * (1 + rng.uniform(-0.8, 2.0) * t / steps)    # a cycle that grows or fades
    else:
        amplitude = amp
    x = level + amplitude * season
    if rng.random() < 0.2 and steps - horizon > 2 * period:
        x = x + rng.normal(0.0, 3.0) * amp * (t >= rng.integers(period, steps - horizon - period))
    return x.astype(np.float32), cycle, period


def block_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Means over blocks of k ending at the last point; NaN-aware, a partial block at the
    start is dropped."""
    n = len(x) // k
    seg = x[len(x) - n * k:].reshape(n, k)
    count = np.isfinite(seg).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(seg, 1) / np.where(count, count, np.nan)


class WindowBatches(IterableDataset):
    def __init__(self, root, batch_size: int, context: int, max_horizon: int = 720,
                 patch: int = 16, p_decimate: float = 0.5, p_flip: float = 0.5, seed: int = 0,
                 temperature: float = 0.3, p_synth: float = 0.5, groups: int = 12,
                 names: Sequence[str] = None, p_full: float = 0.0, p_mix: float = 0.0,
                 series_frac: float = 1.0, p_multi: float = 0.0, max_variates: int = 16,
                 p_cov_synth: float = 0.5, balance_rates: float = 0.0,
                 p_null: float = 0.0, p_smooth: float = 0.0, flip_targets_only: bool = False,
                 p_declared: float = 0.0, p_synth_items: Optional[float] = None,
                 long_contexts: Sequence[int] = (), p_long: float = 0.0, same_width: bool = False,
                 favored: str = "", p_favored: float = 0.0, p_mixed: float = 0.0,
                 p_chain: float = 0.0, p_copy: float = 0.0, p_calendar: float = 0.0,
                 p_blend: float = 0.0, real_lags: bool = False, responses: int = 4,
                 p_driven: float = 0.0, p_gate: float = 0.0, p_exact: float = 0.0,
                 p_exact_base: float = 0.0, p_dated: float = 0.0, p_drift: float = 0.0,
                 p_recur: float = 0.0):
        self.root, self.batch_size, self.context = root, batch_size, context
        self.max_horizon, self.patch = max_horizon, patch
        self.p_decimate, self.p_flip, self.seed = p_decimate, p_flip, seed
        self.temperature, self.p_synth, self.n_groups = temperature, p_synth, groups
        # Share of windows with all the history the series has (up to `context`); the
        # others draw their length log-uniformly, so long contexts are seen as at test time.
        self.p_full = p_full
        # Share of windows replaced by a convex mix of 2-3 windows of the same rate, each
        # divided by its mean absolute context value: new series from the real ones.
        self.p_mix = p_mix
        # Share of the series of each subset kept for training (a fixed draw, at least one
        # per subset); the subset weights stay those of the full corpus.
        self.series_frac = series_frac
        # Share of multivariate batches, their width cap and their share of synthetic
        # covariate items (the rest are the corpus' items).
        self.p_multi, self.max_variates, self.p_cov_synth = p_multi, max_variates, p_cov_synth
        # The corpus' items are drawn by family, not by rate class, and most are hourly or
        # finer: with balance_rates, the windows drawn by rate make up for it, so that the
        # stream as a whole keeps the class shares of RATE_WEIGHT (1.0: in full; a share in
        # between makes up for that part of the items; 0.0: off).
        self.balance_rates = float(balance_rates)
        # Synthetic covariate items: share of covariates without any effect, share of
        # effects with memory (covariate_target); and whether the sign flip spares the rows
        # that are not targets (a flag stays 0/1 under the flip).
        self.p_null, self.p_smooth = float(p_null), float(p_smooth)
        self.flip_targets_only = bool(flip_targets_only)
        self.p_declared = float(p_declared)
        # Share of the corpus' items drawn among the synthetic families (None: families of
        # both kinds are drawn together, by their span).
        self.p_synth_items = p_synth_items
        # Share of batches whose rows read exactly one of `long_contexts` steps, in series and
        # items that hold them: fewer rows for as many steps (batch_size * context // length),
        # so a long context costs what the usual batch costs in points and nothing in padding.
        self.long_contexts, self.p_long = tuple(int(c) for c in long_contexts or ()), float(p_long)
        if self.p_long > 0 and not self.long_contexts:
            raise ValueError("p_long needs long_contexts")
        # A batch of items takes its width from the widest item of its first family, and the
        # items of its other families are cut or padded to it. With same_width it takes the
        # width class (WIDTHS) of an item of its first family and holds items of that class
        # only, whatever their family: none is cut but those wider than `max_variates`.
        self.same_width = bool(same_width)
        # The real families whose names start with `favored` are raised to a share `p_favored`
        # of the real draws (single windows, and the corpus' items), among themselves as
        # before; the other real families keep their proportions. A source that the rule by
        # size leaves at a hundredth of the draws is read as much as is asked.
        # Several prefixes, joined by commas, each with its share.
        self.favored = tuple(f for f in str(favored).split(",") if f)
        self.p_favored = tuple(float(v) for v in (p_favored if hasattr(p_favored, "__iter__") else [p_favored]))
        if any(self.p_favored) and len(self.favored) != len(self.p_favored):
            raise ValueError("p_favored needs favored: one share for each prefix")
        # Shares of the synthetic items whose rows are windows of the corpus tied by mixed and
        # by graph (the others are a target and its covariates, as before), and the chance
        # that a synthetic item holds a row that is another's (the identity).
        self.p_mixed, self.p_chain, self.p_copy = float(p_mixed), float(p_chain), float(p_copy)
        # Share of the synthetic items that are a window of a series whose dates are known and
        # the calendar of those dates: nothing is built, the rows say when.
        self.p_calendar = float(p_calendar)
        # Share of the other batches of items (real ones, built targets with their covariates)
        # whose items come with that calendar too, after their own rows (with_calendar).
        self.p_dated = float(p_dated)
        # Share of the synthetic items whose rows are windows tied by blend: sums of series that
        # are rows themselves.
        self.p_blend = float(p_blend)
        if self.p_mixed + self.p_chain + self.p_calendar + self.p_blend > 1:
            raise ValueError("p_mixed, p_chain, p_calendar and p_blend are shares of the same items")
        # The covariates that act on a window (covariate_target): with real_lags their delays
        # are those the real items show (LAGS: two in three act at once) in place of an even
        # draw up to 24 steps; `responses` 6 adds the two responses around a level.
        self.real_lags, self.responses = bool(real_lags), int(responses)
        # The share of their flags that gate the target (a closed day, activity cut or raised in
        # proportion to its level); half the flags are then shown as the flag of the usual state.
        self.p_gate = float(p_gate)
        # The share of the covariates of a built item whose weight drifts along it (wander).
        self.p_drift = float(p_drift)
        # The share of the windows and of the bases of the built items that carry something that returns (with_returns).
        self.p_recur = float(p_recur)
        # Share of the rows of a batch of windows that are series without noise (exact_series).
        self.p_exact = float(p_exact)
        # Share of the built items (a target and its covariates) whose base is such a series.
        self.p_exact_base = float(p_exact_base)
        # The real families of items whose source declares a driver (a row known in advance or
        # an action) are raised to a share `p_driven` of the draws of real items outside the
        # favored families, among themselves as before.
        self.p_driven = float(p_driven)
        # A list here receives, for each synthetic covariate item drawn, its base series and
        # the effect of each covariate (scripts/graft_ceiling.py); None: nothing is kept.
        self.record = None
        self.names = (list(names) if names is not None
                      else train_subsets(root, multivariate=p_multi > 0))
        # Checked here, before any worker starts: a subset whose frequency is not recognised
        # stops the run at once, by name, instead of in the first batch of a worker.
        manifest = json.loads((Path(root) / "manifest.json").read_text())
        for n in self.names:
            if n in manifest and manifest[n]["n_obs"]:
                subset_scale(n, manifest[n]["freq"])

    def _setup(self):
        self.subsets = load_subsets(self.root, self.names)
        self.pools = {}
        for s in self.subsets.values():
            self.pools.setdefault((s.rate, s.synthetic), {}).setdefault(family(s.name), []).append(s)
        self.rates = sorted({rate for rate, _ in self.pools})
        weight = np.array([RATE_WEIGHT[r] for r in self.rates])
        self.rate_p = weight / weight.sum()
        self.groups, self.group_p = {}, {}
        for key, groups in self.pools.items():
            self.groups[key] = list(groups.values())
            obs = np.array([sum(int(s.lengths.sum()) for s in g) for g in groups.values()], float)
            self.group_p[key] = obs ** self.temperature / (obs ** self.temperature).sum()
        self.series_p = {}
        for j, s in enumerate(sorted(self.subsets.values(), key=lambda s: s.name)):
            w = s.lengths.astype(float)
            if s.roles is not None:
                drivers = np.isin(s.roles, (FUTURE_COVARIATE, ACTION))
                w = w if drivers.all() else w * ~drivers
            if self.series_frac < 1:
                keep = np.random.default_rng(j).random(len(w)) < self.series_frac
                keep[np.argmax(w * keep) if keep.any() else 0] = True
                w = w * keep
            self.series_p[s.name] = w / w.sum()
        for s in self.subsets.values() if self.p_calendar + self.p_dated > 0 else ():
            clock = sidecar.dates(self.root, s.name)
            s.clock = clock if clock is not None and (clock[0] != sidecar.NO_DATE).any() else None
        self.items = load_groups(self.root, self.subsets) if self.p_multi > 0 else []
        self.item_pools, self.item_p = {}, {}
        for it in self.items:
            start, end = span(it)
            if end - start >= 4 * self.patch:
                self.item_pools.setdefault(item_family(it), []).append(it)
        if self.item_pools:
            self.item_families = sorted(self.item_pools)
            self.item_spans = {f: np.array([span(it)[1] - span(it)[0] for it in self.item_pools[f]])
                               for f in self.item_families}
            self.width_bounds = np.array([b for b in WIDTHS if b < self.max_variates] + [self.max_variates])
            self.item_class = {f: np.searchsorted(self.width_bounds, np.minimum(
                [len(it) for it in self.item_pools[f]], self.max_variates)) for f in self.item_families}
            obs = np.array([self.item_spans[f].sum() for f in self.item_families], float)
            p = obs ** self.temperature / (obs ** self.temperature).sum()
            synth = np.array([f.startswith("synth") for f in self.item_families])
            if self.p_synth_items is not None and synth.any() and not synth.all():
                p = np.where(synth, self.p_synth_items * p / p[synth].sum(),
                             (1 - self.p_synth_items) * p / p[~synth].sum())
            favored = [(~synth & [f.startswith(prefix) for f in self.item_families], share)
                       for prefix, share in zip(self.favored, self.p_favored) if share > 0]
            real, sized = p[~synth].sum(), p
            raised = [(own, share) for own, share in favored if own.any() and sized[own].sum() < share * real]
            rest = ~synth & ~np.logical_or.reduce([own for own, _ in raised] + [np.zeros(len(p), bool)])
            if raised and rest.any():
                p = np.where(rest, (1 - sum(share for _, share in raised)) * real * sized / sized[rest].sum(), sized)
                for own, share in raised:
                    p = np.where(own, share * real * sized / sized[own].sum(), p)
            if self.p_driven > 0:
                rest = ~synth & ~np.logical_or.reduce([own for own, _ in favored] + [np.zeros(len(p), bool)])
                led = rest & [any(np.isin(declared(it), (FUTURE_COVARIATE, ACTION)).any()
                                  for it in self.item_pools[f]) for f in self.item_families]
                rest &= ~led
                mass = p[led].sum() + p[rest].sum()
                if led.any() and rest.any() and p[led].sum() < self.p_driven * mass:
                    p = np.where(led, self.p_driven * mass * p / p[led].sum(),
                                 np.where(rest, (1 - self.p_driven) * mass * p / p[rest].sum(), p))
            self.item_family_p = p
            self.item_rate_p = np.zeros(len(self.rates))
            for f, p in zip(self.item_families, self.item_family_p):
                self.item_rate_p[self.rates.index(self.item_pools[f][0][0][0].rate)] += p
            if self.balance_rates:
                self.rate_p = compensated_rates(self.rate_p, self.item_rate_p,
                                                self.balance_rates * self.p_multi
                                                * (1 - self.p_cov_synth))
        # The real families as _subset draws them, and for each favored prefix the share of those
        # draws to hand to its families for them to hold their share: [(share, families, their
        # probabilities)], None when none is raised. With e the shares handed and `now` what the
        # families hold by size, share = e + (1 - sum(e)) * now for each prefix raised.
        self.favor = None
        real = [(g, self.rate_p[i] * (1 - self.p_synth if (r, True) in self.pools else 1) * p)
                for i, r in enumerate(self.rates) if (r, False) in self.pools
                for g, p in zip(self.groups[r, False], self.group_p[r, False])]
        p = np.array([p for _, p in real])
        raised = [(own, share) for own, share in (
            (np.array([g[0].name.startswith(prefix) for g, _ in real]), share)
            for prefix, share in zip(self.favored, self.p_favored)) if own.any() and p[own].sum() < share * p.sum()]
        if raised:
            now = [p[own].sum() / p.sum() for own, _ in raised]
            left = (1 - sum(share for _, share in raised)) / (1 - sum(now))
            self.favor = [(share - left * n, [g for (g, _), o in zip(real, own) if o], p[own] / p[own].sum())
                          for (own, share), n in zip(raised, now)]

    def _subset(self, rng) -> Subset:
        rate = self.rates[rng.choice(len(self.rates), p=self.rate_p)]
        synthetic = rng.random() < self.p_synth
        key = (rate, synthetic) if (rate, synthetic) in self.pools else (rate, not synthetic)
        groups, p = self.groups[key], self.group_p[key]
        if self.favor and not key[1]:
            u = rng.random()
            for share, pool, q in self.favor:
                if u < share:
                    groups, p = pool, q
                    break
                u -= share
        group = groups[rng.choice(len(groups), p=p)]
        return group[rng.integers(len(group))]

    def _need(self, exact: int, horizon: int) -> int:
        """Steps a series must hold: two patches, or a context of `exact` steps and its horizon."""
        return max(2 * self.patch, exact and exact + horizon)

    def _draw(self, rng, need: int):
        """A subset that has a series of `need` steps, and a decimation factor that leaves
        it that long."""
        for _ in range(100 if need == 2 * self.patch else 10_000):
            s = self._subset(rng)
            if s.lengths.max() >= need:
                break
        k = 1
        if rng.random() < self.p_decimate:
            k = int(rng.choice(DECIMATION))
            if s.lengths.max() // k < need or s.scale * k > 8:
                k = 1
        return s, k

    def _window(self, rng, s: Subset, k: int, horizon: int, exact: int = 0, at: Optional[list] = None):
        """`at`, when given, receives (series, stored steps of the window's steps)."""
        need = self._need(exact, horizon)
        for _ in range(100):
            i = rng.choice(len(s.lengths), p=self.series_p[s.name]) if len(s.lengths) > 1 else 0
            n = int(s.lengths[i])
            if n // k >= need:
                break
        if exact and n // k < need:
            i = int(np.argmax(s.lengths))
            n = int(s.lengths[i])
        lo, hi, h = self._bounds(rng, n, k, horizon, exact)
        raw = np.asarray(s.series(i)[lo:hi], dtype=np.float32)
        y = raw if k == 1 else block_mean(raw, k)
        if at is not None:
            at.append((i, hi - k * np.arange(len(y), 0, -1)))
        return y[:-h], y[-h:], s.scale * k

    def _bounds(self, rng, n: int, k: int, horizon: int, exact: int = 0):
        """A window of a series of n steps decimated by k: raw slice [lo, hi) and horizon h.
        The context is `exact` steps when given (as far as the series goes), else all of
        `context` with `p_full` or a length drawn log-uniformly; the origin is uniform."""
        steps = n // k
        h = min(horizon, max(1, steps // 4)) if steps < 2 * horizon else horizon
        ctx_min = min(steps - h, self.patch)
        if exact:
            ctx = min(exact, steps - h)
        elif self.p_full > 0 and rng.random() < self.p_full:
            ctx = min(self.context, steps - h)
        else:
            ctx = int(math.exp(rng.uniform(math.log(ctx_min),
                                           math.log(max(self.context, ctx_min + 1)))))
            ctx = min(ctx, steps - h)
        origin = int(rng.integers(ctx, steps - h + 1))
        lo = max(0, n - (steps - origin + ctx) * k)
        hi = n - (steps - origin - h) * k
        return lo, hi, h

    def _mix(self, rng, s: Subset, k: int, horizon: int, c, t):
        """c, t mixed with 1-2 windows of subsets of the same rate, pool and scale, aligned on
        the forecast origin; lengths cut to the shortest. Dirichlet(1.5) weights."""
        key = (s.rate, s.synthetic)
        parts = [(c, t)]
        for _ in range(int(rng.integers(1, 3))):
            g = self.groups[key][rng.choice(len(self.groups[key]), p=self.group_p[key])]
            other = g[rng.integers(len(g))]
            if other.scale != s.scale or other.lengths.max() // k < 2 * self.patch:
                continue
            parts.append(self._window(rng, other, k, horizon)[:2])
        if len(parts) == 1:
            return c, t
        nc, nt = min(len(p[0]) for p in parts), min(len(p[1]) for p in parts)
        a = rng.dirichlet(np.full(len(parts), 1.5))
        mc, mt = np.zeros(nc, np.float32), np.zeros(nt, np.float32)
        for weight, (pc, pt) in zip(a, parts):
            scale = np.nanmean(np.abs(pc[-nc:])) if np.isfinite(pc[-nc:]).any() else 0.0
            scale = scale if np.isfinite(scale) and scale > 0 else 1.0
            mc += np.float32(weight / scale) * pc[-nc:]
            mt += np.float32(weight / scale) * pt[:nt]
        return mc, mt

    def _item(self, rng, fam: str, k: int, V: int, horizon: int, exact: int = 0, width=None,
              dated: bool = False):
        """A real item of family `fam`: up to V of its variates (padded to V), one window
        on their common span decimated by k (1 when the span or the scale does not allow
        it) -> context [V, c], target [V, h], valid [V], w, declared roles [V]. With
        `p_declared`, a cut item keeps one of its declared targets. With `exact`, an item
        whose span holds that context; with `width`, an item of that width class; with
        `dated`, the calendar of its dates after its variates (with_calendar)."""
        pool, need = self.item_pools[fam], self._need(exact, horizon)
        long = np.flatnonzero(self.item_spans[fam] >= need) if exact else None
        if width is not None:
            long = np.flatnonzero((self.item_spans[fam] >= need) & (self.item_class[fam] == width))
        for _ in range(100):
            whole = members = pool[rng.integers(len(pool)) if long is None
                                   else long[rng.integers(len(long))]]
            if len(whole) > V:
                members = [whole[j] for j in sorted(rng.choice(len(whole), V, replace=False))]
                targets = np.flatnonzero(declared(whole) == TARGET) if self.p_declared else []
                if len(targets) and TARGET not in declared(members):
                    members[0] = whole[rng.choice(targets)]
            start, end = span(members)
            if (end - start) // k >= 2 * self.patch:
                break
        scale = members[0][0].scale
        if (end - start) // k < need or scale * k > 8:
            k = 1
        lo, hi, h = self._bounds(rng, end - start, k, horizon, exact)
        vals = aligned(members, start + lo, start + hi)
        if k > 1:
            vals = np.stack([block_mean(v, k) for v in vals])
        pad = V - len(members)
        valid = np.array([True] * len(members) + [False] * pad)
        vals = np.concatenate([vals, np.full((pad, vals.shape[1]), np.nan, np.float32)])
        out = vals[:, :-h], vals[:, -h:], valid
        if dated:
            s, i, shift = members[0]
            out = with_calendar(*out, s.when(i, start + hi - shift - k * np.arange(vals.shape[1], 0, -1)), k)
        return *out, scale * k, declared(members)

    def _like(self, rng, s: Subset, k: int, n_ctx: int, h: int, exact: int = 0) -> np.ndarray:
        """A window of s on an axis of n_ctx steps of context then h of horizon, missing where
        it does not reach."""
        c, t, _ = self._window(rng, s, k, h, exact)
        full = np.full(n_ctx + h, np.nan, np.float32)
        c, t = c[-n_ctx:], t[:h]
        full[n_ctx - len(c):n_ctx] = c
        full[n_ctx:n_ctx + len(t)] = t
        return full

    def _tied_item(self, rng, s: Subset, k: int, V: int, horizon: int, exact: int, family):
        """A synthetic item of V rows: windows of s on one axis, tied by `family` (mixed, graph
        or blend) -> context [V, c], target [V, h], valid [V], roles [V]."""
        c, t, _ = self._window(rng, s, k, horizon, exact)
        n_ctx, h = len(c), len(t)
        first = [np.concatenate([c, t])]
        series = lambda: first.pop() if first else self._like(rng, s, k, n_ctx, h, n_ctx)
        rows = family(n_ctx + h, rng, series, width=V, n_context=n_ctx)[-V:]
        vals = np.stack([np.asarray(x, np.float32) for _, x, _, _ in rows])
        roles = np.array([ROLE[role] for _, _, _, role in rows])
        if TARGET not in roles:
            roles[rng.integers(V)] = TARGET
        return vals[:, :n_ctx], vals[:, n_ctx:], np.ones(V, bool), roles

    def _dated_item(self, rng, s: Subset, k: int, horizon: int, exact: int = 0):
        """A window of s beside the calendar of its dates: row 0 the window, then a row per
        cycle its rate shows (calendar); the window alone when its series has no date ->
        context [4, c], target [4, h], valid [4]."""
        at = []
        c, t, _ = self._window(rng, s, k, horizon, exact, at)
        return with_calendar(c[None], t[None], np.ones(1, bool), s.when(*at[0]), k)

    def _covariate_item(self, rng, s: Subset, k: int, V: int, horizon: int, exact: int = 0,
                        dated: bool = False):
        """A synthetic item: row 0 the target built by covariate_target from a window of s,
        rows 1.. its V - 1 covariates (windows of s or sparse pulses) on the same axis; with
        `dated`, the calendar of the dates of that window after them (with_calendar)."""
        at = [] if dated else None
        c, t, _ = self._window(rng, s, k, horizon, exact, at)
        n_ctx, h = len(c), len(t)
        base = np.concatenate([c, t])
        if self.p_exact_base > 0 and rng.random() < self.p_exact_base:
            # A base without noise, at the cycle of the subset: what its covariates do is all there is to miss.
            base = exact_series(rng, len(base), h, (max(2, round(BASE_SEASON / (s.scale * k))),))[0]
        if self.p_recur > 0 and rng.random() < self.p_recur:
            base = np.concatenate(with_returns(rng, base[:n_ctx], base[n_ctx:]))
        covs = []
        for _ in range(V - 1):
            if rng.random() < 0.6:
                full = self._like(rng, s, k, n_ctx, h, exact)
            else:
                # Promotion or holiday flags: pulses of a few steps at a low rate.
                full = np.zeros(len(base), np.float32)
                for start in np.flatnonzero(rng.random(len(base)) < rng.uniform(0.005, 0.05)):
                    full[start:start + int(rng.integers(1, 6))] = 1.0
                if self.p_gate > 0 and rng.random() < 0.5:
                    full = 1 - full
            covs.append(full)
        parts = [] if self.record is not None else None
        y, spec = covariate_target(rng, base, np.stack(covs), n_ctx, min(h, 24),
                                   self.p_null, self.p_smooth, parts,
                                   LAGS if self.real_lags else None, kinds=self.responses,
                                   p_gate=self.p_gate, p_drift=self.p_drift)
        if parts is not None:
            self.record.append({"n_context": n_ctx, "base": base, "parts": np.stack(parts),
                                "kinds": [k for k, _, _ in spec],
                                "lags": [lag for _, lag, _ in spec],
                                "pulses": [bool(np.isin(c, (0.0, 1.0)).all()) for c in covs]})
        vals = np.concatenate([y[None], np.stack(covs)])
        out = vals[:, :n_ctx], vals[:, n_ctx:], np.ones(V, bool)
        return with_calendar(*out, s.when(*at[0]), k) if dated else out

    def _multi_batch(self, rng, H: int, exact: int = 0):
        L, need = exact or self.context, self._need(exact, H)
        synth = not self.item_pools or rng.random() < self.p_cov_synth
        p = None if synth else self.item_family_p
        if exact and not synth:         # the families with an item that holds the context
            held = np.array([self.item_spans[f].max() >= need for f in self.item_families])
            synth, p = not held.any(), held * p / max((held * p).sum(), 1e-12)
        width = tie = None
        if synth and self.p_mixed + self.p_chain + self.p_calendar + self.p_blend > 0:
            shares = np.cumsum([self.p_calendar, self.p_mixed, self.p_chain, self.p_blend])
            tie = ("dated", mixed, graph, blend, None)[np.searchsorted(shares, rng.random(), side="right")]
        if tie == "dated":
            V = 4
        elif tie:
            V = min(self.max_variates, int(rng.integers(8, 25) if rng.random() < 0.1 else rng.integers(2, 9)))
        elif synth:
            V = int(rng.integers(2, 6))
        else:
            fam0 = self.item_families[rng.choice(len(self.item_families), p=p)]
            V = min(self.max_variates, max(len(it) for it in self.item_pools[fam0]))
            if self.same_width:
                # The class of an item of fam0, then the families by their share of such items:
                # every item of the batch is drawn as fam0's was, given its class.
                fits = {f: self.item_spans[f] >= need for f in self.item_families}
                width = self.item_class[fam0][rng.choice(np.flatnonzero(fits[fam0]))]
                p = p * [(fits[f] & (self.item_class[f] == width)).mean() for f in self.item_families]
                p, V = p / p.sum(), int(self.width_bounds[width])
        dated = tie is None and self.p_dated > 0 and rng.random() < self.p_dated
        rows = V + 3 * dated            # an item's own rows, then the calendar of its dates
        B = max(1, self.batch_size * self.context // L // rows)
        x = np.full((B, rows, L), np.nan, dtype=np.float32)
        y = np.full((B, rows, H), np.nan, dtype=np.float32)
        w = np.ones(B, dtype=np.float32)
        roles = np.full((B, rows), TARGET, dtype=np.int64)
        valid = np.zeros((B, rows), dtype=bool)
        for b in range(B):
            if b % max(1, B // self.n_groups) == 0:
                # A group of items per draw, as for single windows: one family (or subset)
                # and one decimation factor.
                if synth:
                    s, k = self._draw(rng, need)
                    for _ in range(50 if dated or tie == "dated" else 0):   # a subset that says when
                        if s.clock is not None:
                            break
                        s, k = self._draw(rng, need)
                else:
                    fam = fam0 if b == 0 else self.item_families[
                        rng.choice(len(self.item_families), p=p)]
                    k = int(rng.choice(DECIMATION)) if rng.random() < self.p_decimate else 1
            if tie == "dated":
                c, t, ok = self._dated_item(rng, s, k, H, exact)
                w[b] = s.scale * k
                roles[b, 1:] = FUTURE_COVARIATE
            elif tie:
                c, t, ok, roles[b] = self._tied_item(rng, s, k, V, H, exact, tie)
                w[b] = s.scale * k
            elif synth:
                c, t, ok = self._covariate_item(rng, s, k, V, H, exact, dated)
                w[b] = s.scale * k
                roles[b, 1:V] = np.where(rng.random(V - 1) < 0.7, FUTURE_COVARIATE, PAST_COVARIATE)
                roles[b, V:] = FUTURE_COVARIATE
            else:
                c, t, ok, w[b], said = self._item(rng, fam, k, V, H, exact, width, dated)
                n = len(said)
                if dated:
                    roles[b, n:] = FUTURE_COVARIATE
                r = rng.choice([TARGET, PAST_COVARIATE, FUTURE_COVARIATE], size=n,
                               p=[0.5, 0.25, 0.25])
                r[rng.integers(n)] = TARGET
                if self.p_declared and (said >= 0).any() and rng.random() < self.p_declared:
                    r = np.where(said >= 0, said, r)
                    if TARGET not in r:                 # one of its measured rows, if it has any
                        past = np.flatnonzero(r == PAST_COVARIATE)
                        r[rng.choice(past) if len(past) else rng.integers(n)] = TARGET
                roles[b, :n] = r
            if synth and tie != "dated" and self.p_copy > 0 and rng.random() < self.p_copy:
                i, j = rng.choice(V, 2, replace=False)      # row i becomes row j's
                gain = rng.choice([-1, 1]) * math.exp(rng.uniform(-1, 1))
                level = rng.normal() * (moments(c[j])[1] or 1.0)
                c, t = c.copy(), t.copy()
                c[i], t[i] = gain * c[j] + level, gain * t[j] + level
            sign = -1.0 if rng.random() < self.p_flip else 1.0
            c = c[:, -L:]
            if self.flip_targets_only:
                sign = np.where(roles[b] == TARGET, sign, 1.0).astype(np.float32)[:, None]
            x[b, :, L - c.shape[1]:] = sign * c
            y[b, :, :t.shape[1]] = sign * t
            valid[b] = ok
        if width is not None:           # no row beyond the widest item drawn
            n = int(valid.any(0).sum())
            x, y, roles, valid = x[:, :n], y[:, :n], roles[:, :n], valid[:, :n]
        return tuple(torch.from_numpy(a) for a in (x, y, w, roles, valid))

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        # `seed`: an integer, or (seed, rank) for the processes of a distributed run.
        rng = np.random.default_rng([*np.atleast_1d(self.seed), info.id if info else 0])
        self._setup()
        log_max = math.log(self.max_horizon)
        while True:
            H = int(math.exp(rng.uniform(math.log(self.patch), log_max)))
            long = self.p_long > 0 and rng.random() < self.p_long
            exact = int(rng.choice(self.long_contexts)) if long else 0
            if self.p_multi > 0 and rng.random() < self.p_multi:
                yield self._multi_batch(rng, H, exact)
                continue
            L = exact or self.context
            rows = max(1, self.batch_size * self.context // L)
            x = np.full((rows, L), np.nan, dtype=np.float32)
            y = np.full((rows, H), np.nan, dtype=np.float32)
            w = np.ones(rows, dtype=np.float32)
            s, k = None, 1
            # The exact rows of a batch share two cycles: each distinct scale costs the layers a kernel.
            cycles = rng.choice(EXACT_CYCLES, 2, replace=False) if self.p_exact > 0 else None
            for b in range(rows):
                if b % max(1, rows // self.n_groups) == 0:
                    s, k = self._draw(rng, self._need(exact, H))
                if self.p_exact > 0 and rng.random() < self.p_exact:
                    lo, hi, h = self._bounds(rng, L + H, 1, H, exact)
                    c, cycle, _ = exact_series(rng, hi - lo, h, cycles)
                    c, t, w[b] = c[:-h], c[-h:], BASE_SEASON / cycle
                else:
                    c, t, w[b] = self._window(rng, s, k, H, exact)
                if self.p_recur > 0 and rng.random() < self.p_recur:
                    c, t = with_returns(rng, c, t)
                if self.p_mix > 0 and rng.random() < self.p_mix:
                    c, t = self._mix(rng, s, k, H, c, t)
                sign = -1.0 if rng.random() < self.p_flip else 1.0
                c = c[-L:]
                x[b, L - len(c):] = sign * c
                y[b, :len(t)] = sign * t
            yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w)
