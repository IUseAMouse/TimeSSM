"""The inference rules of the published scores of TimeSSM-2, applied by `timessm.forecast`: what a
forecast is given and how its fan is kept within what the context of its series shows. Each rule is
named in a `rules` string; the published scores use PUBLISHED.

    start    a series that opens on a run of zeros is read from its first value on
    steps    a running total (never falls) is forecast by its steps, summed back from its last value
    counter  a counter that starts again at even spans is forecast by its own past
    phase    a series that holds one value and leaves it at even spans shorter than its season is
             forecast by its last cycles
    floor    nothing below 0 for a series that never was
    rest     nothing below (above) the value a series rests at, its floor (cap)
    round    whole values for a series of whole values
    shut     0 where a covariate known in advance takes a value under which the target was always 0
    dates    a series that stood apart from its usual day on the same dates of the years before is
             moved there, unless a measure known in advance already tells of the date
"""

import warnings
from math import comb
from typing import List, Optional

import numpy as np

from . import frequency as frequency_mod

LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
PUBLISHED = "floor,round,start,steps,shut,rest,counter"
REST = 0.01             # the share of its steps a series stands at its lowest (highest) value for it to rest there
COUNTER_SPANS, COUNTER_EVEN = 16, 0.1
PHASE_END, PHASE_SEEN, PHASE_LAG, PHASE_SPANS = 512, 2048, 400, 16
DATE_WEEKS, DATE_YEARS, DATE_SURE, DATE_SEEN, DATE_HOLD, DATE_TOLD, DATE_CHANCE, DATE_MOVES = 5, 2, 3.0, 730, 0.5, 0.2, 0.01, 0.5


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


def span_of(y: np.ndarray) -> Optional[int]:
    """The span, in steps, at which a series (finite values, 800 or more) leaves the value it holds; None
    for any other series. The value: the most frequent of its last PHASE_END steps, on half of them or
    more. The span: the lag from 2 to PHASE_LAG - 1 where the autocorrelation of "off the value" over the
    last PHASE_SEEN steps is highest, among the lags where it reaches 0.3 and stands 0.2 above both lags
    beside it; half of the spans of those steps or more hold a step off the value, and the series holds 4
    spans or more."""
    if len(y) < 800:
        return None
    values, counts = np.unique(y[-PHASE_END:], return_counts=True)
    if counts.max() < 0.5 * PHASE_END:
        return None
    left = y[-PHASE_SEEN:] != values[counts.argmax()]
    off = left - left.mean()
    if not off.any():
        return None
    ac = np.array([(off[lag:] * off[:-lag]).mean() for lag in range(1, PHASE_LAG + 1)]) / off.var()
    mid = ac[1:-1]
    ok = (mid >= 0.3) & (mid >= ac[:-2] + 0.2) & (mid >= ac[2:] + 0.2)
    if not ok.any():
        return None
    span = int(np.where(ok, mid, -np.inf).argmax()) + 2
    spans = left[len(left) % span:].reshape(-1, span)
    return span if len(y) >= 4 * span and spans.any(1).mean() >= 0.5 else None


def in_phase(y, h: int, season: Optional[float] = None) -> Optional[np.ndarray]:
    """A series that holds one value and leaves it at even spans (span_of) shorter than its season,
    forecast by its own past [h, Q]: the quantiles of its last PHASE_SPANS spans at each phase of the
    span, read after its last missing value; None for any other series."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.flatnonzero(~np.isfinite(y))[-1] + 1:] if not np.isfinite(y).all() else y
    span = span_of(y)
    if span is None or (season and span >= season):
        return None
    k = min(len(y) // span, PHASE_SPANS)
    return np.quantile(y[len(y) - k * span:].reshape(k, span), LEVELS, axis=0).T[np.arange(h) % span]


class _Days:
    """A row on the grid of its days by slots of the day, its history then what is known of its
    horizon (date_moves)."""

    def __init__(self, cal, values, ahead=None):
        d, s, n = cal["at"]
        self.cal, self.grid, self.refs = cal, np.full((cal["days"], cal["per_day"]), np.nan), {}
        self.grid[d[:n], s[:n]] = np.asarray(values, dtype=np.float64).ravel()[:n]
        if ahead is not None:
            self.grid[d[n:], s[n:]] = np.asarray(ahead, dtype=np.float64).ravel()

    def ordinary(self, spreads: bool = True) -> np.ndarray:
        """How far each of the last DATE_SEEN days of the history stood from the usual day of its
        weekday, its reference ending the day before: in spreads (NaN where it has none), or as it
        is (0 where it has none)."""
        g, last, w = self.grid, self.cal["last"], DATE_WEEKS
        days = np.arange(max(7 * w, last - DATE_SEEN), last + 1)
        with np.errstate(all="ignore"):
            far = np.nanmean(g[days] - np.nanmedian(np.stack([g[days - 7 * j] for j in range(1, w + 1)]), 0), 1)
            if not spreads:
                return np.nan_to_num(far)
            held = np.isfinite(g)
            sums = np.stack([np.where(held, g, 0.0).sum(1), np.where(held, g * g, 0.0).sum(1), held.sum(1)], 1)
            sums = np.concatenate([np.zeros((1, 3)), np.cumsum(sums, 0)])
            s1, s2, n = (sums[days] - sums[days - 7 * w]).T
            spread = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
            ok = (n >= 0.5 * 7 * w * g.shape[1]) & (held[days].mean(1) >= 0.5) & (spread > 0)
            return np.where(ok, far / spread, np.nan)

    def weigh(self):
        """What the ordinary days of the row do: the robust deviation of how far they stand from
        their usual day, and the rate at which they stand apart without having done so a year
        before (365 or 366 days)."""
        self.far = self.ordinary()
        held = np.isfinite(self.far)
        null = self.far[held]
        self.sigma = 1.4826 * np.median(np.abs(null - np.median(null))) if len(null) >= 180 else 0.0
        self.rate = 1.0
        if self.sigma > 0:
            with np.errstate(invalid="ignore"):
                apart = np.abs(self.far) > DATE_SURE * self.sigma
            if held[366:].sum() >= 180:
                apart, held = apart[366:] & ~(apart[1:-365] | apart[:-366]), held[366:]
            self.rate = max(float(apart[held].mean()), 1.0 / held.sum())
        return self

    def reference(self, d: int, end: int):
        """Over the DATE_WEEKS weeks that end at day `end`: the usual day of the weekday of d
        (median), their standard deviation (what a day apart is told by), then their level (mean
        by slot) and their spread (standard deviation), which carry a move from a year to another,
        once a value further than DATE_SURE robust deviations from the usual day of its weekday
        is brought back to that distance: one day out of line leaves them."""
        start = end - 7 * DATE_WEEKS + 1
        if end not in self.refs:
            block = self.grid[max(start, 0):end + 1]
            self.refs[end] = None
            if start >= 0 and np.isfinite(block).mean() >= 0.5:
                with np.errstate(all="ignore"):
                    week = np.nanmedian(block.reshape(DATE_WEEKS, 7, -1), 0)
                    off = block - np.tile(week, (DATE_WEEKS, 1))
                    out = DATE_SURE * 1.4826 * np.nanmedian(np.abs(off))
                    held = block - off + np.clip(off, -out, out) if out > 0 else block
                    self.refs[end] = week, np.nanstd(block), np.nanmean(held, 0), np.nanstd(held)
        ref = self.refs[end]
        return None if ref is None else (ref[0][(d - start) % 7], *ref[1:])

    def gap(self, d: int, end: int) -> float:
        """A day beside the usual day of its weekday over the weeks that end at day `end`, as it
        is (0 where it has none)."""
        ref = self.reference(d, end)
        with np.errstate(all="ignore"):
            return 0.0 if ref is None else float(np.nan_to_num(np.nanmean(self.grid[d] - ref[0])))

    def seen(self, d: int, end: int):
        """A day beside its reference: how far from the usual day of its weekday (in standard
        deviations), its level beside its weeks (in spreads, by slot), then the usual day, the
        level, the spread and the day itself."""
        ref = self.reference(d, end)
        if ref is None or not min(ref[1], ref[3]) > 0 or np.isfinite(self.grid[d]).mean() < 0.5:
            return None
        usual, wide, level, spread = ref
        with np.errstate(all="ignore"):
            return float(np.nanmean(self.grid[d] - usual) / wide), (self.grid[d] - level) / spread, usual, level, spread, self.grid[d]

    def years(self, d: int):
        """The same date in each year before that holds it, as (seen, day, end of its reference:
        the weeks that end as far before it as the origin of the forecast is before d), then those
        where it was apart; none of these when the row does not hold the date."""
        date, lead, out = self.cal["day0"] + d, d - self.cal["last"], []
        month = date.astype("datetime64[M]")
        for k in range(1, 40):
            then = (date.astype("datetime64[Y]") - k).astype("datetime64[M]") + (month - date.astype("datetime64[Y]"))
            day = then.astype("datetime64[D]") + (date - month)
            if day.astype("datetime64[M]") != then:
                continue
            dk = int((day - self.cal["day0"]).astype(np.int64))
            if dk - lead < 7 * DATE_WEEKS:
                break
            if (a := self.seen(dk, dk - lead)) is not None:
                out.append((a, dk, dk - lead))
        apart = [y for y in out if abs(y[0][0]) > DATE_SURE * self.sigma]
        if len(apart) < DATE_YEARS or 2 * len(apart) < len(out) or len({y[0][0] > 0 for y in apart}) > 1:
            return out, []
        n, p = len(out), self.rate
        if sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(len(apart), n + 1)) > DATE_CHANCE:
            return out, []
        return out, apart


def _calendar(t_past, t_future):
    """The days and slots of the day of the stamps of a history and of its horizon; None for a
    step that does not divide a day or a history of less than a year and DATE_WEEKS + 1 weeks."""
    every = np.concatenate([np.asarray(t_past).ravel(), np.asarray(t_future).ravel()]).astype("datetime64[s]")
    n = len(every) - np.asarray(t_future).size
    step = int(np.median(np.diff(every[max(0, n - 2000):n]).astype(np.int64))) if n > 1 else 0
    if not 0 < step <= 86400 or 86400 % step:
        return None
    day = every.astype("datetime64[D]")
    d, s = (day - day[0]).astype(np.int64), (every - day).astype(np.int64) // step
    if d.max() + 1 < 365 + 7 * DATE_WEEKS + 7:
        return None
    return {"per_day": 86400 // step, "day0": day[0], "days": int(d.max()) + 1, "at": (d, s, n),
            "last": int(d[n - 1]) - int(s[n - 1] < 86400 // step - 1)}


def _tellers(row: _Days, cal, known):
    """The rows known in advance that stand off their own usual day on DATE_MOVES of the days at
    least (a measure: a flag down on most days says that a day is apart, not by how much), and the
    weights that draw from them how far the series stands from its usual day (ridge over the days,
    each row in its own deviations)."""
    rows = [_Days(cal, past, ahead) for past, ahead in known]
    ok = np.isfinite(row.far)
    if not rows or ok.sum() < 180:
        return [], None
    x = np.stack([r.ordinary(spreads=False) for r in rows], 1)
    scale = x[ok].std(0)
    keep = (scale > 0) & ((x[ok] != 0).mean(0) >= DATE_MOVES)
    if not keep.any():
        return [], None
    rows, x, scale = [r for r, k in zip(rows, keep) if k], x[:, keep] / scale[keep], scale[keep]
    return rows, np.linalg.solve(x[ok].T @ x[ok] + 1e-3 * ok.sum() * np.eye(len(rows)), x[ok].T @ row.far[ok]) / scale


def date_moves(t_past, target, t_future, median, known=()):
    """(shift [h], moved [h]) of a forecast at the dates its series holds. A series at a step of a
    day or finer, read as days by slots of the day. The reference of a day is the DATE_WEEKS weeks
    that end before the origin of the forecast (for a day of a year before: the same weeks, whole
    years earlier): the usual day of its weekday, their level and their spread (one day out of
    line leaves them: _Days.reference). A day of a year before is apart when it stood away from
    the usual day of its weekday by more than DATE_SURE robust deviations of what the ordinary
    days do. The series holds a date that was apart in
    DATE_YEARS years at least, in half of the years that hold it, always on the same side, and
    when so many years apart would come by chance DATE_CHANCE of the time at most, at the rate its
    ordinary days stand apart without having done so a year before (a series of bursts at no fixed
    date has many). The move is from the usual day to the level the date held in those years
    (median over them, relative to the level and the spread of its weeks). It is tried on each
    year that holds the date, drawn from the other years: the share of it those years bear out
    (least squares of what the date did on what the others foretold) must reach DATE_HOLD; the
    forecast is moved by that share, 1 at most, less what its median already shows of the move.
    `known`: (history, horizon) of the rows of the item known in advance, as numbers: a date is
    left alone when those that move on most days (a measure, not a flag: _tellers) foretell
    DATE_TOLD or more of what it did in the years before, by the relation the days show between
    the series and them (the model is told of it)."""
    median = np.asarray(median, dtype=np.float64).ravel()
    shift, moved = np.zeros(len(median)), np.zeros(len(median), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # the means and medians of slots never seen
        cal = _calendar(t_past, t_future)
        if cal is None:
            return shift, moved
        row = _Days(cal, target).weigh()
        if not row.sigma > 0:
            return shift, moved
        (d_all, s_all, n), told_by = cal["at"], None

        def level_of(years):
            with np.errstate(all="ignore"):
                there = np.nanmedian(np.stack([y[0][1] for y in years]), 0)
                return np.nanmean(np.stack([np.roll(there, k) for k in range(-2, 3)]), 0) if cal["per_day"] >= 48 else there

        for d in np.unique(d_all[n:]):
            ref = row.reference(d, cal["last"])
            if ref is None or not min(ref[1], ref[3]) > 0:
                continue
            usual, _, level, spread = ref
            years, apart = row.years(d)
            if not apart:
                continue
            told_by = _tellers(row, cal, known) if told_by is None else told_by
            if told_by[0]:
                did = np.array([y[0][0] for y in years])
                fore = np.array([sum(w * r.gap(dk, end) for r, w in zip(*told_by)) for _, dk, end in years])
                if np.dot(did, fore) >= DATE_TOLD * np.dot(did, did):
                    continue
            pairs = [(y[0][3] + y[0][4] * level_of(others) - y[0][2], y[0][5] - y[0][2])
                     for y in years if (others := [o for o in apart if o is not y])]
            if len(pairs) < 2:
                continue
            told, did = (np.concatenate(v) for v in zip(*pairs))
            ok = np.isfinite(told) & np.isfinite(did)
            if not ok.any() or not (told[ok] ** 2).sum() > 0:
                continue
            hold = float((told[ok] * did[ok]).sum() / (told[ok] ** 2).sum())
            if hold < DATE_HOLD:
                continue
            at = np.flatnonzero(d_all[n:] == d)
            slots = s_all[n:][at]
            move = (level + spread * level_of(apart) - usual)[slots]
            shown = median[at] - usual[slots]
            ok = np.isfinite(move) & np.isfinite(shown)
            if not ok.any() or move[ok].mean() == 0:
                continue
            done = float(np.clip(shown[ok].mean() / move[ok].mean(), 0.0, 1.0))
            shift[at], moved[at] = np.where(np.isfinite(move), min(hold, 1.0) * (1.0 - done) * move, 0.0), True
        return shift, moved


def on_dates(fan: np.ndarray, when, target, known=()) -> np.ndarray:
    """A fan [h, levels] moved at the dates its series holds (date_moves); `when`: the stamps of
    the history of the series and of its horizon. The fan itself when no date moves it."""
    shift, moved = date_moves(when[0], target, when[1], fan[:, fan.shape[1] // 2], known)
    return fan + shift[:, None] if moved.any() else fan
