"""The inference rules of the published scores of TimeSSM-2, applied by `timessm.forecast`: what a
forecast is given and how its fan is kept within what the context of its series shows. Each rule is
named in a `rules` string; the published scores use PUBLISHED.

    start    a series that opens on a run of zeros is read from its first value on
    steps    a running total (never falls) is forecast by its steps, summed back from its last value
    counter  a counter that starts again at even spans is forecast by its own past
    floor    nothing below 0 for a series that never was
    rest     nothing below (above) the value a series rests at, its floor (cap)
    round    whole values for a series of whole values
    shut     0 where a covariate known in advance takes a value under which the target was always 0
"""

from typing import List, Optional

import numpy as np

from . import frequency as frequency_mod

LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
PUBLISHED = "floor,round,start,steps,shut,rest,counter"
REST = 0.01             # the share of its steps a series stands at its lowest (highest) value for it to rest there
COUNTER_SPANS, COUNTER_EVEN = 16, 0.1


def season_of(freq: str, seasonality: int) -> Optional[float]:
    """Steps in the cycle the rate knob is set on: the task's seasonality when it names a
    real cycle, the default cycle of the frequency otherwise; None for an unknown frequency
    (the model then runs at its native rate, w = 1)."""
    if seasonality and seasonality > 1:
        return float(seasonality)
    return frequency_mod.season_length(freq)


def at_levels(fan: np.ndarray, levels: List[float]) -> np.ndarray:
    """[h, 9] at the model's levels -> [h, len(levels)]: linear between levels, the outer
    level beyond them."""
    want = np.asarray(levels, dtype=np.float64)
    if len(want) == len(LEVELS) and np.allclose(want, LEVELS):
        return fan
    return np.stack([np.interp(want, LEVELS, row) for row in fan])


def last_value(context: np.ndarray, h: int, q: int) -> np.ndarray:
    """What a series the stack cannot read gets: its last observed value, 0 without one."""
    seen = context[np.isfinite(context)]
    return np.full((h, q), seen[-1] if seen.size else 0.0, dtype=np.float64)


def rests(seen: np.ndarray) -> tuple:
    """Whether a series (its observed values) rests at its lowest value, and at its highest: it stood
    there on REST of its steps or more, 8 at least."""
    if not seen.size or seen.min() == seen.max():
        return False, False
    need = max(8, REST * seen.size)
    return (seen == seen.min()).sum() >= need, (seen == seen.max()).sum() >= need


def in_support(fan: np.ndarray, context: np.ndarray, support: str) -> np.ndarray:
    """A fan [h, levels] kept within what the context of its series shows (`support`, the rules named):
    with "floor", nothing below 0 for a series that never was; with "round", whole values
    for a series of whole values; with "rest", nothing below the lowest value of a series
    that rests there (rests: the 0 of a series shifted and scaled, an idle level), and nothing
    above its highest value likewise (a cap)."""
    seen = context[np.isfinite(context)]
    if "floor" in support and seen.size and seen.min() >= 0:
        fan = np.maximum(fan, 0.0)
    if "rest" in support:
        low, high = rests(seen)
        fan = np.maximum(fan, seen.min()) if low else fan
        fan = np.minimum(fan, seen.max()) if high else fan
    if "round" in support and seen.size and (seen == np.round(seen)).all():
        fan = np.round(fan)
    return fan


def from_start(series: np.ndarray, support: str) -> np.ndarray:
    """With "start" in `support`, a series that opens on a run of zeros is read from its first
    value on: what stands before is given as missing (a shop not open yet, a product not
    sold yet), as a shorter series would be."""
    live = np.flatnonzero(np.isfinite(series) & (series != 0))
    if "start" not in support or not live.size or live[0] == 0:
        return series
    series = series.copy()
    series[:live[0]] = np.nan
    return series


def as_steps(series: np.ndarray, support: str):
    """With "steps" in `support`, a series that never falls and ends on a value (a running
    total) is read by its steps: (the steps, its last value); (the series, None) otherwise.
    Its fan is then that of the steps, summed level by level from that value (to_level)."""
    seen = series[np.isfinite(series)]
    if "steps" not in support or seen.size < 8 or not np.isfinite(series[-1]):
        return series, None
    moves = np.diff(seen.astype(np.float64))
    if (moves < 0).any() or not (moves > 0).any():
        return series, None
    steps = np.full_like(series, np.nan)
    steps[1:] = np.diff(series.astype(np.float64))
    return steps, float(series[-1])


def to_level(fan: np.ndarray, base: Optional[float]) -> np.ndarray:
    """The fan [h, levels] of the steps of a series as that of the series, from its last value
    `base`: each level summed over the steps, as if they missed their forecasts together."""
    return fan if base is None else base + np.cumsum(fan, axis=0)


def shut(fan: np.ndarray, target: np.ndarray, flags, support: str) -> np.ndarray:
    """With "shut" in `support`, a fan [h, levels] is 0 where a row known in advance takes a
    value under which its target was always 0: 4 steps of its history or more, the target
    being 0 on less than a tenth of the other steps (a shop said closed). `flags`: (history,
    horizon) of each such row; a row of more than 16 values is a measure, not a flag."""
    seen = np.isfinite(target)
    if "shut" not in support or not seen.any():
        return fan
    fan = fan.copy()
    for past, ahead in flags:
        values = np.unique(past[seen & np.isfinite(past)])
        for v in values if len(values) <= 16 else ():
            under = seen & (past == v)
            rest = seen & ~under
            if (under.sum() >= 4 and not target[under].any() and rest.any()
                    and (target[rest] == 0).mean() < 0.1):
                fan[ahead == v] = 0.0
    return fan


def numbers(past, future, target, single: bool, phase: int = 0):
    """A covariate column over the history and (when known) the horizon, as numbers. A
    category becomes the mean of the target over the history where it occurred (smoothed
    towards the mean of the series) when the item has one target, its code otherwise. With
    `phase` (a number of steps: the season of the task) and one target, it becomes instead how
    far the target stood, where the category occurred, from its mean one and two seasons either
    side at steps of the most frequent category (smoothed towards 0, which the most frequent
    category and one never seen read)."""
    past = np.asarray(past).ravel()
    future = None if future is None else np.asarray(future).ravel()
    if past.dtype.kind in "fiub":
        return past.astype(np.float32), None if future is None else future.astype(np.float32)
    both = past.astype(str) if future is None else np.concatenate([past, future]).astype(str)
    values = sorted(set(both))
    if single and phase:
        text, table = past.astype(str), {v: 0.0 for v in values}
        calm = (text == max(set(text), key=lambda v: (text == v).sum())) & np.isfinite(target)
        for v in set(text):
            gaps = []
            for t in np.flatnonzero((text == v) & ~calm & np.isfinite(target)):
                near = [u for u in (t + k * phase for k in (-2, -1, 1, 2)) if 0 <= u < len(text) and calm[u]]
                if near:
                    gaps.append(target[t] - target[near].mean())
            table[v] = float(np.sum(gaps)) / (1.0 + len(gaps))
    elif single:
        seen = np.isfinite(target)
        mean = float(target[seen].mean()) if seen.any() else 0.0
        table = {}
        for v in values:
            hit = (past.astype(str) == v) & seen
            table[v] = (mean + float(target[hit].sum())) / (1.0 + int(hit.sum()))
    else:
        table = {v: float(i) for i, v in enumerate(values)}
    coded = np.array([table[v] for v in both], dtype=np.float32)
    return coded[:len(past)], None if future is None else coded[len(past):]


def replayed(y, h: int) -> Optional[np.ndarray]:
    """A counter that starts again at even spans, forecast by its own past [h, Q]; None for any
    other series. A counter: over the 200 steps or more that follow its last missing value, 6
    steps in 10 within 0.4 to 1.6 of its usual climb, 8 falls or more of 1.5 climbs or more that
    bring it back within 12 climbs of its lowest value, the deviation of the last COUNTER_SPANS
    spans between its falls within COUNTER_EVEN of their mean. Each of its last COUNTER_SPANS
    gaps between falls longer than the climb under way is replayed from the last value, the
    usual climb at each step then the falls and gaps that followed it, where they cover the
    horizon: the quantiles are those of these paths."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.flatnonzero(~np.isfinite(y))[-1] + 1:] if not np.isfinite(y).all() else y
    steps = np.diff(y)
    if len(y) < 200 or (steps > 0).sum() < 50:
        return None
    climb = np.median(steps[steps > 0])
    falls = np.flatnonzero(steps < -1.5 * climb)
    first = np.r_[True, np.diff(falls) > 1]                                          # a fall of several steps is one
    if (((steps > 0.4 * climb) & (steps < 1.6 * climb)).mean() < 0.6 or falls.size < 8
            or np.median(y[falls[np.r_[first[1:], True]] + 1]) - y.min() > 12 * climb):
        return None
    spans = np.diff(falls[first])[-COUNTER_SPANS:]
    if spans.size < 2 or spans.std() > COUNTER_EVEN * spans.mean():
        return None
    gaps, since = np.diff(falls), len(y) - 2 - falls[-1]
    paths = []
    for i in range(max(0, len(gaps) - COUNTER_SPANS), len(gaps)):
        if gaps[i] <= since + 1:
            continue
        level, t, path = y[-1], since + 1, []
        while len(path) < h and i < len(gaps):
            t += 1
            if t > gaps[i]:
                level, t, i = y[falls[i + 1] + 1], 1, i + 1
            else:
                level += climb
            path.append(level)
        if len(path) == h:                                                           # the gaps that followed it cover the horizon
            paths.append(path)
    return np.quantile(np.asarray(paths), LEVELS, axis=0).T if paths else None
