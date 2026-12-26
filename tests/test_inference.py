"""timessm.forecast: the raw fans are those of forecast_items, and each rule of the published scores
holds on what it returns."""

import numpy as np
import pytest
import torch

import timessm
from timessm.conditioned import ConditionedSSM
from timessm.patched import TARGET

ARGS = dict(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4, causal=True, loops=2,
            sites=(0, 1), read_qk=16, read_v=16, d_code=8)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return ConditionedSSM(**ARGS).eval()


def series(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return (10 + 3 * np.sin(np.arange(n) / 7 * 2 * np.pi) + rng.normal(0, 1, n)).astype(np.float32)


def test_raw_is_forecast_items(model):
    y = series()
    got = timessm.forecast(model, y, 12, season=7, rules="", flip=False)
    w = torch.tensor([timessm.delta_scale(7, *model.delta_range)])
    with torch.no_grad():
        ref = model.forecast_items(torch.from_numpy(y[-256:])[None, None], n=12, w=w,
                                   roles=torch.tensor([TARGET]))["quantiles_denorm"][0].double().numpy()
    assert got.shape == (1, 12, 9) and np.allclose(got, ref)


def test_flip_is_odd(model):
    y = series()
    up, down = (timessm.forecast(model, s, 12, season=7, rules="") for s in (y, -y))
    assert np.allclose(up, -down[..., ::-1])


def test_whole_values_floor_and_running_total(model):
    counts = np.random.default_rng(1).poisson(3, 300).astype(np.float32)
    fan = timessm.forecast(model, counts, 12, freq="D")
    assert (fan >= 0).all() and (fan == np.round(fan)).all()
    total = np.cumsum(counts)
    fan = timessm.forecast(model, total, 12, freq="D")
    assert (np.diff(fan[0, :, 4]) >= 0).all() and fan[0, 0, 4] >= total[-1]


def test_shut_by_a_flag_known_ahead(model):
    open_ = np.ones(300 + 12, np.float32)
    open_[6::7] = 0                                 # closed one day in seven, the horizon included
    y = series() * open_[:300]
    fan = timessm.forecast(model, y, 12, freq="D", future_covariates=[open_])
    assert (fan[0, open_[300:] == 0] == 0).all()


def test_many_items_and_levels(model):
    out = timessm.forecast(model, [series(180), series(300, 1)], 10, freq="D", quantile_levels=[0.05, 0.5, 0.95])
    assert [o.shape for o in out] == [(1, 10, 3), (1, 10, 3)]
    alone = timessm.forecast(model, series(300, 1), 10, freq="D", quantile_levels=[0.05, 0.5, 0.95])
    assert np.allclose(out[1], alone, atol=1e-5)


def test_first_timessm_is_refused():
    from timessm.model import SSMForecaster
    with pytest.raises(TypeError, match="README"):
        timessm.forecast(SSMForecaster.__new__(SSMForecaster), series(), 12)
