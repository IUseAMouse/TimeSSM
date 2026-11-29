"""
Covariates given in advance, used without training: a regression, inside each item, of what
the trunk failed to forecast on what its covariates did that it could not foresee.

One pass of the trunk over a row gives, at every context token, its forecast of the next
patch: the context is its own backtest, thousands of out-of-sample errors for free. Run on
the target and on each covariate known over the horizon (each as a series alone):

    e_t = y_t - median forecast of y_t          the innovation of the target
    d_t = z_t - median forecast of z_t          the innovation of a covariate (z standardised
                                                on its context; a two-valued row as it is)

The regression is of e on features of d, not of y on z: what the trunk already draws from
the target's own past (a season the covariate shares, a level that persists) is out of both
sides, and the fitted effect is added to a forecast that does not contain it (partialling
out, Robinson 1988). Features of one covariate:

    d_t                         its surprise now
    ema_tau(d)_t, tau = 2, 8, 32   surprises that act with memory (first-order filters)
    d_t * z_t                   an effect whose slope depends on the level (a load against a
                                temperature: heating on one side, cooling on the other)

On the horizon d is the given value minus the trunk's plain forecast of the covariate, the
filters run on from the context. Coefficients: ridge, the penalty chosen by leaving blocks
of the context out, "no correction" among the candidates: a correction is kept only when it
cuts the left-out error by 2 % overall and in at least four of the five blocks (a fit that
helps in one stretch of the context and not in the others is chance; one item in twelve
with idle covariates passed the first condition alone). Nothing is extrapolated: features are read inside the range
they had on the context, a correction never exceeds the largest innovation seen there. The
correction is a shift of every quantile, in the units of the series.

It also goes on top of a graft (backtest_items): the errors regressed are then those the
target still makes when it reads its item, the covariates' surprises stay those of the trunk
alone, and the shift is added to the grafted forecast. What the graft has read is out of the
errors; what it has not is left for the regression.

What this is not: a causal effect (a covariate decided by looking at the target is read as
any other), a multiplicative effect, an interaction between covariates.
"""

from typing import Dict, Optional

import numpy as np
import torch

from .patched import PatchedSSM

TAUS = (2.0, 8.0, 32.0)
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
BLOCKS = 5
MARGIN = 0.02                   # the left-out error must drop by this share
MIN_BLOCKS = 4                  # and drop in at least this many of the left-out blocks
MIN_POINTS = 48                 # scored context steps under which nothing is fitted
SKIP = 2                        # first context tokens whose forecasts are not trusted


@torch.no_grad()
def backtest(model: PatchedSSM, x: torch.Tensor, w=None, n: int = 0, flip: bool = True) -> Dict[str, np.ndarray]:
    """x [R, L] raw (NaN: missing), each row a series alone -> numpy arrays:
    `fit` [R, L'] the median forecast of every context step from the tokens before it (NaN on
    the first patch and where nothing was seen yet), `x` [R, L'] the padded input, and with
    n > 0 `quantiles` [R, n, Q], the horizon forecast. `flip` averages with the mirrored
    series, as the published stack does."""
    x = model._pad(x)
    mask = torch.isfinite(x)
    p = model.patch
    R, L = x.shape
    mid = int(np.argmin(np.abs(np.asarray(model.levels) - 0.5)))
    w = 1.0 if w is None else w

    def one(sign):
        z, center, scale = model.normalize_causal(sign * x, mask, p)
        out = PatchedSSM.forward_normalized(model, z, mask, max(n, 1), w, return_context=True)
        q, qc = out
        med = torch.sinh(qc[:, :-1, :, mid].double().clamp(-15, 15)) * scale[:, :-1, None] \
            + center[:, :-1, None]
        fit = torch.cat([torch.full((R, p), float("nan"), dtype=torch.double, device=x.device),
                         med.reshape(R, -1)], dim=1)
        fan = torch.sinh(q.double().clamp(-15, 15)) * scale[:, -1:, None] + center[:, -1:, None]
        return fit, fan

    fit, fan = one(1.0)
    if flip:
        fit_m, fan_m = one(-1.0)
        fit, fan = 0.5 * (fit - fit_m), 0.5 * (fan - fan_m.flip(-1))
    seen = mask.reshape(R, L // p, p).any(-1).cumsum(1) > 0            # something seen up to token j
    ready = torch.repeat_interleave(torch.cat([seen[:, :1] & False, seen[:, :-1]], 1), p, dim=1)
    ready[:, :SKIP * p] = False
    fit = torch.where(ready, fit, torch.full_like(fit, float("nan")))
    out = {"fit": fit.cpu().numpy(), "x": x.double().cpu().numpy()}
    if n > 0:
        out["quantiles"] = fan[:, :n].cpu().numpy()
    return out


@torch.no_grad()
def backtest_items(model, x: torch.Tensor, w=None, roles=None, future=None, valid=None,
                   n: int = 1) -> Dict[str, np.ndarray]:
    """backtest() for the rows of items read whole by a conditioned model: x [B, V, L] raw,
    future [B, V, n] the values given over the horizon -> `fit` [B, V, L'], `x` [B, V, L'],
    `quantiles` [B, V, n, Q]. Only the target rows are to be used: the other rows are not
    forecast in a frame of their own."""
    B, V, _ = x.shape
    item = model.prepare_items(x, w, roles, future, valid)
    q, qc = model.read(item, n, return_context=True)
    p = model.patch
    mid = int(np.argmin(np.abs(np.asarray(model.levels) - 0.5)))
    med = torch.sinh(qc[:, :-1, :, mid].double().clamp(-15, 15)) * item.scale[:, :-1, None] \
        + item.center[:, :-1, None]
    R = B * V
    fit = torch.cat([torch.full((R, p), float("nan"), dtype=torch.double, device=x.device),
                     med.reshape(R, -1)], dim=1)
    seen = item.mask.reshape(R, -1, p).any(-1).cumsum(1) > 0
    ready = torch.repeat_interleave(torch.cat([seen[:, :1] & False, seen[:, :-1]], 1), p, dim=1)
    ready[:, :SKIP * p] = False
    fit = torch.where(ready, fit, torch.full_like(fit, float("nan")))
    fan = torch.sinh(q.double().clamp(-15, 15)) * item.std[:, None] + item.mean[:, None]
    pad = model._pad(x.reshape(R, -1)).double()
    shape = lambda t: t.reshape(B, V, *t.shape[1:]).cpu().numpy()
    return {"fit": shape(fit), "x": shape(pad), "quantiles": shape(fan[:, :n])}


def _ema(d: np.ndarray, tau: float) -> np.ndarray:
    r = float(np.exp(-1.0 / tau))
    out, acc = np.empty_like(d), 0.0
    for i, v in enumerate(d):
        acc = r * acc + (1.0 - r) * (v if np.isfinite(v) else 0.0)
        out[i] = acc
    return out


def features(z: np.ndarray, zhat: np.ndarray, n_context: int) -> np.ndarray:
    """One covariate over context then horizon: values z [T] and the trunk's forecast of them
    zhat [T] (one patch ahead on the context, its plain forecast on the horizon) -> [T, 5]."""
    ref = z[:n_context][np.isfinite(z[:n_context])]
    flag = ref.size > 0 and np.isin(ref, (0.0, 1.0)).all()
    mu, sd = (0.0, 1.0) if flag or ref.size == 0 else (ref.mean(), ref.std() or 1.0)
    zs = (z - mu) / sd
    d = zs - (zhat - mu) / sd
    d = np.where(np.isfinite(d), d, np.nan)
    cols = [d] + [_ema(d, tau) for tau in TAUS] + [d * np.nan_to_num(zs)]
    return np.stack(cols, axis=1)


def _ridge(x: np.ndarray, r: np.ndarray, penalty: float) -> np.ndarray:
    return np.linalg.solve(x.T @ x + penalty * len(x) * np.eye(x.shape[1]), x.T @ r)


def fit(feats: np.ndarray, error: np.ndarray) -> Optional[dict]:
    """feats [n, F], error [n] over the context (NaN: not scored) -> the standardisation and
    the coefficients, None when no penalty beats "no correction" on the left-out blocks."""
    ok = np.isfinite(error) & np.isfinite(feats).all(1)
    x, r = feats[ok], error[ok]
    if len(r) < MIN_POINTS:
        return None
    mean, std = x.mean(0), x.std(0)
    keep = std > 1e-9
    if not keep.any():
        return None
    z = (x[:, keep] - mean[keep]) / std[keep]
    block = (np.arange(len(r)) * BLOCKS) // len(r)                     # contiguous in time
    parts = [(z[block == b], r[block == b]) for b in range(BLOCKS)]
    gram = [zb.T @ zb for zb, _ in parts]                              # one product per block,
    cross = [zb.T @ rb for zb, rb in parts]                            # whatever the penalty
    gram_all, cross_all, eye = sum(gram), sum(cross), np.eye(z.shape[1])
    base = np.abs(r).mean()
    best, best_err = None, base * (1.0 - MARGIN)
    for penalty in PENALTIES:
        err, better = 0.0, 0
        for (zb, rb), g, c in zip(parts, gram, cross):
            beta = np.linalg.solve(gram_all - g + penalty * (len(r) - len(rb)) * eye, cross_all - c)
            left_out = np.abs(rb - zb @ beta).sum()
            err += left_out
            better += left_out < np.abs(rb).sum()
        err /= len(r)
        if err < best_err and better >= MIN_BLOCKS:
            best, best_err = penalty, err
    if best is None:
        return None
    return {"mean": mean, "std": std, "keep": keep, "beta": _ridge(z, r, best),
            "low": z.min(0), "high": z.max(0), "cap": float(np.abs(r).max()), "penalty": best,
            "gain": 1.0 - best_err / max(base, 1e-12)}


def apply(model: dict, feats: np.ndarray) -> np.ndarray:
    """The fitted effect of feature rows [h, F], inside what the context showed."""
    k = model["keep"]
    z = (np.nan_to_num(feats[:, k]) - model["mean"][k]) / model["std"][k]
    z = np.clip(z, model["low"], model["high"])
    return np.clip(z @ model["beta"], -model["cap"], model["cap"])


def correction(target: Dict[str, np.ndarray], covariates, n_context: int, horizon: int):
    """The shift [horizon] to add to the forecast of one target, or None.
    target: {"x" [L], "fit" [L]} of backtest(); covariates: a list of (z [L + horizon] the
    values over context then horizon, zhat [L + horizon] the trunk's forecast of them)."""
    if not covariates:
        return None, None
    feats = np.concatenate([features(z, zhat, n_context) for z, zhat in covariates], axis=1)
    model = fit(feats[:n_context], target["x"][:n_context] - target["fit"][:n_context])
    if model is None:
        return None, None
    return apply(model, feats[n_context:n_context + horizon]), model
