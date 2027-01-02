"""Forecasts of TimeSSM-2 as its published scores were read: `forecast` gives an item (one or more
target series, the covariates of the past and those known in advance) to the model whole, at the rate
its season sets, averages the fan with that of the item negated (flip), and applies the rules of
`timessm.rules` to each target.

    import timessm
    model = timessm.from_pretrained("IUseAMouse/TimeSSM-2")
    fan = timessm.forecast(model, sales, 28, freq="D", future_covariates=[promo])   # [1, 28, 9]
"""

from typing import Optional, Sequence, Union

import numpy as np
import torch

from .frequency import delta_scale, parse_frequency
from .rules import LEVELS, PUBLISHED, as_steps, at_levels, from_start, in_phase, in_support, last_value, numbers, \
    on_dates, replayed, season_of, shut, to_level

Series = Union[np.ndarray, Sequence[float]]


def _item(target, past, future, h: int, rules: str, max_len: int):
    """One item as the model reads it: rows [V, L] (targets, covariates known in advance, covariates of
    the past), what is known of each over the horizon [V, h], the last value each target is summed back
    from when it is read by its steps (None otherwise), the number of rows of each role, and what the
    rule of the dates reads: the targets as given and the covariates known in advance, whole."""
    targets = np.atleast_2d(np.asarray(target, dtype=np.float32))
    ys, bases = zip(*(as_steps(from_start(t, rules), rules) for t in targets))
    rows, ahead = list(ys), [np.full(h, np.nan, np.float32)] * len(ys)
    n = targets.shape[1]
    for c in future or ():
        c = np.asarray(c).ravel()
        if len(c) != n + h:
            raise ValueError(f"a covariate known in advance spans the history and the horizon: {n + h} values, not {len(c)}")
        ctx, fut = numbers(c[:n], c[n:], ys[0], len(ys) == 1)
        rows.append(ctx)
        ahead.append(fut)
    for c in past or ():
        c = np.asarray(c).ravel()
        if len(c) != n:
            raise ValueError(f"a covariate of the past spans the history: {n} values, not {len(c)}")
        rows.append(numbers(c, None, ys[0], len(ys) == 1)[0])
        ahead.append(np.full(h, np.nan, np.float32))
    told = slice(len(ys), len(ys) + len(future or ()))
    return (np.stack(rows)[:, -max_len:], np.stack(ahead), bases,
            (len(ys), len(future or ()), len(past or ())), (targets, list(zip(rows[told], ahead[told]))))


def _stamps(start, freq: Optional[str], n: int, h: int):
    """The stamps of a history of n steps that opens at `start` and of its horizon, at a step of
    seconds, minutes, hours or days; None without a start or at another step."""
    unit, count = parse_frequency(freq or "") or (None, 0)
    step = {"S": 1, "T": 60, "H": 3600, "D": 86400}.get(unit, 0) * count
    if start is None or not step or step != int(step):
        return None
    every = np.datetime64(start, "s") + np.arange(n + h) * np.timedelta64(int(step), "s")
    return every[:n], every[n:]


def forecast(model, target: Union[Series, Sequence[Series]], h: int, freq: Optional[str] = None,
             season: Optional[int] = None, past_covariates=None, future_covariates=None,
             quantile_levels: Sequence[float] = tuple(LEVELS), rules: str = PUBLISHED, flip: bool = True,
             batch_rows: int = 32, start=None):
    """Quantile forecasts of TimeSSM-2 (a model of `from_pretrained`) over `h` steps.

    target            one series [L], the targets of one item [T, L], or a list of such items
    freq, season      the frequency of the series (a pandas alias: "D", "15T", "W"...) or the steps of its
                      cycle; they set the rate of the model (none: its native rate)
    past_covariates   per item, a list of series [L] known over the history only
    future_covariates per item, a list of series [L + h] known over the history and the horizon
                      (categorical values are coded by the mean of the target where they occur)
    rules             the rules of `timessm.rules` applied, comma-separated; "" for the raw fans
    flip              the fan averaged with that of the item negated
    batch_rows        the rows read at once
    start             the stamp of the first value of the history (anything numpy.datetime64 reads), or
                      one per item; with `freq`, it dates the item for the rule "dates"

    Returns, per item, an array [T, h, len(quantile_levels)] (the median at level 0.5); a list of
    them when `target` is a list of items. The defaults are the settings of the published scores.
    """
    from .conditioned import KNOWN
    from .patched import PAST_COVARIATE, TARGET
    if not hasattr(model, "forecast_items"):
        raise TypeError("forecast reads the items of TimeSSM-2; TimeSSM-10M and 2.5M are called as their README shows")
    many = isinstance(target, (list, tuple)) and len(target) and np.ndim(target[0]) >= 1
    targets = list(target) if many else [target]
    past = list(past_covariates) if many and past_covariates is not None else [past_covariates] * len(targets)
    future = list(future_covariates) if many and future_covariates is not None else [future_covariates] * len(targets)
    s = season_of(freq or "", season or 0)
    w_item = 1.0 if s is None else delta_scale(s, *model.delta_range)
    device = next(model.parameters()).device
    items = [_item(t, p, f, h, rules, model.input_length) for t, p, f in zip(targets, past, future)]
    starts = list(start) if isinstance(start, (list, tuple)) else [start] * len(items)
    by_date = "dates" in rules.split(",")
    fans = [None] * len(items)
    for shape in sorted({it[3] for it in items}):     # items of one layout of roles are read together
        group = [i for i, it in enumerate(items) if it[3] == shape]
        n_t, n_k, n_p = shape
        roles = torch.tensor([TARGET] * n_t + [KNOWN] * n_k + [PAST_COVARIATE] * n_p, device=device)
        is_target = (roles == TARGET)[None, :, None]
        size = max(1, batch_rows // len(roles))
        order = sorted(group, key=lambda i: items[i][0].shape[1])
        for j in range(0, len(order), size):
            chunk = order[j:j + size]
            width = max(items[i][0].shape[1] for i in chunk)
            x = np.full((len(chunk), len(roles), width), np.nan, dtype=np.float32)
            for b, i in enumerate(chunk):
                x[b, :, width - items[i][0].shape[1]:] = items[i][0]
            x = torch.from_numpy(x).to(device)
            fut = torch.from_numpy(np.stack([items[i][1] for i in chunk])).to(device)
            w = torch.full((len(chunk),), float(w_item), device=device)
            with torch.no_grad():
                one = model.forecast_items(x, n=h, w=w, roles=roles, future=fut)["quantiles_denorm"].double()
                if flip:
                    mirrored = model.forecast_items(torch.where(is_target, -x, x), n=h, w=w, roles=roles,
                                                    future=fut)["quantiles_denorm"]
                    one = 0.5 * (one - mirrored.double().flip(-1))
            quants = one[:, :n_t].cpu().numpy()
            for b, i in enumerate(chunk):
                fans[i] = quants[b]
    out = []
    for (rows, ahead, bases, (n_t, n_k, _), (given, known)), fan, first in zip(items, fans, starts):
        said = range(n_t, n_t + n_k)
        when = _stamps(first, freq, given.shape[1], h) if by_date else None
        per = []
        for k in range(n_t):
            one = fan[k]
            if "counter" in rules.split(",") and bases[k] is None and (played := replayed(rows[k], h)) is not None:
                one = played
            elif "phase" in rules.split(",") and bases[k] is None and (played := in_phase(rows[k], h, s)) is not None:
                one = played
            if not np.isfinite(one).all():
                one = last_value(rows[k], h, len(LEVELS))
            if when is not None and bases[k] is None:
                one = on_dates(one, when, given[k], known)
            one = to_level(in_support(one, rows[k], rules), bases[k])
            if bases[k] is None:
                one = shut(one, rows[k], [(rows[r], ahead[r]) for r in said], rules)
            per.append(at_levels(one, quantile_levels))
        out.append(np.stack(per))
    return out if many else out[0]
