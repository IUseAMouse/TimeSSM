"""
timessm.regress: the context forecasts a row gets from the tokens before each patch, and the
regression of the target's innovations on those of its covariates given in advance.
"""

import numpy as np
import torch

from timessm import regress
from timessm.patched import PatchedSSM


def _model():
    torch.manual_seed(0)
    return PatchedSSM(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4,
                      causal=True, loops=2).eval()


def test_the_backtest_of_a_context_reads_nothing_ahead():
    model = _model()
    x = torch.randn(3, 200).cumsum(1)
    for flip in (False, True):
        a = regress.backtest(model, x, n=40, flip=flip)
        assert a["fit"].shape == a["x"].shape == (3, 208) and a["quantiles"].shape == (3, 40, 9)
        assert np.isnan(a["fit"][:, :32]).all() and np.isfinite(a["fit"][:, 32:]).all()
        later = x.clone()
        later[:, 150:] += 5.0                      # padded step 158: inside patch 9
        b = regress.backtest(model, later, n=40, flip=flip)
        np.testing.assert_allclose(a["fit"][:, 32:160], b["fit"][:, 32:160], atol=1e-6)
        assert np.abs(a["fit"][:, 160:] - b["fit"][:, 160:]).max() > 1e-3
    # The plain forecast is the model's own.
    plain = regress.backtest(model, x, n=40, flip=False)["quantiles"]
    with torch.no_grad():
        ref = model.forecast(x, n=40)["quantiles_denorm"].numpy()
    np.testing.assert_allclose(plain, ref, rtol=1e-4, atol=1e-4)


def test_the_regression_finds_an_effect_and_leaves_an_idle_covariate_alone():
    rng = np.random.default_rng(0)
    T, h = 600, 40
    z, nothing = rng.normal(size=T + h), np.zeros(T + h)
    target = {"x": 2.0 * z[:T] + 0.1 * rng.normal(size=T), "fit": np.zeros(T)}
    shift, model = regress.correction(target, [(z, nothing)], T, h)
    assert np.abs(shift - 2.0 * z[T:]).max() < 0.1 and model["gain"] > 0.9
    idle = {"x": rng.normal(size=T), "fit": np.zeros(T)}
    assert regress.correction(idle, [(z, nothing)], T, h)[0] is None
    assert regress.correction(target, [], T, h)[0] is None
    # What the trunk foresaw of the covariate carries no effect: only its surprise is read.
    season = np.sin(2 * np.pi * np.arange(T + h) / 24)
    seen = {"x": 0.1 * rng.normal(size=T), "fit": np.zeros(T)}       # the target's own forecast already has it
    assert regress.correction(seen, [(season, season)], T, h)[0] is None
    # Nothing is extrapolated: a covariate that leaves its range moves the forecast no further
    # than the largest error seen.
    far = z.copy()
    far[T:] = 50.0
    bounded, model = regress.correction(target, [(far, nothing)], T, h)
    assert np.abs(bounded).max() <= model["cap"] + 1e-9


def test_a_delayed_effect_is_read_through_the_filters():
    rng = np.random.default_rng(1)
    T, h = 1500, 60
    z = (rng.random(T + h) < 0.03).astype(float)                    # pulses
    effect = regress._ema(z, 8.0) * 5.0                             # a response that builds up and fades
    target = {"x": effect[:T] + 0.05 * rng.normal(size=T), "fit": np.zeros(T)}
    shift, model = regress.correction(target, [(z, np.zeros(T + h))], T, h)
    assert shift is not None and np.corrcoef(shift, effect[T:])[0, 1] > 0.9


def test_a_fit_that_helps_in_one_stretch_only_is_not_kept():
    rng = np.random.default_rng(2)
    T, h = 1000, 40
    z, nothing = rng.normal(size=T + h), np.zeros(T + h)
    # The covariate drives the series over the first fifth of the context, strongly, and never again.
    x = 0.3 * rng.normal(size=T)
    x[:200] += 4.0 * z[:200]
    assert regress.correction({"x": x, "fit": np.zeros(T)}, [(z, nothing)], T, h)[0] is None
    # Over the whole context it is kept.
    assert regress.correction({"x": 0.3 * rng.normal(size=T) + 4.0 * z[:T], "fit": np.zeros(T)},
                              [(z, nothing)], T, h)[0] is not None
