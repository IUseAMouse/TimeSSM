"""
The rate of a subset comes from the frequency its manifest declares. One that is missing or
not recognised never reaches a batch: w = 0 would freeze the S4D state and nothing in the loss
would say so. It is refused by the name of the subset, when the batches are built (before any
worker starts) and when the subsets are loaded.
"""

import json
import math

import numpy as np
import pytest

from timessm.corpus import RATE_WEIGHT, WindowBatches, load_subsets, rate_class, subset_scale

# The frequencies of the v11 manifests, and other steps under the minute.
KNOWN = ("H", "6H", "5T", "D", "M", "30T", "Q-DEC", "15T", "W", "W-SUN", "A-DEC", "T", "4S",
         "MS", "10T", "10S", "6S", "1S")
UNKNOWN = (None, "", "L", "us", "BH", "SM", "0.5H", "0H", "1h30min", "unknown")


@pytest.mark.parametrize("freq", KNOWN)
def test_every_frequency_of_the_corpus_has_a_rate(freq):
    w = subset_scale("x", freq)
    assert math.isfinite(w) and w > 0 and rate_class(freq) in RATE_WEIGHT


@pytest.mark.parametrize("freq", UNKNOWN)
def test_an_unknown_frequency_is_refused_by_name(freq):
    with pytest.raises(ValueError, match="subset rain_gauge: frequency .* not recognised"):
        subset_scale("rain_gauge", freq)
    with pytest.raises(ValueError, match="not recognised"):
        rate_class(freq)


def _corpus(root, freqs):
    rng = np.random.default_rng(0)
    manifest = {}
    for name, freq in freqs.items():
        rows = [rng.normal(size=400).astype(np.float32) for _ in range(3)]
        np.save(root / f"{name}.values.npy", np.concatenate(rows))
        np.save(root / f"{name}.offsets.npy", np.arange(4) * 400)
        manifest[name] = {"subset": name, "n_series": 3, "n_obs": 1200, "freq": freq}
    manifest["empty"] = {"subset": "empty", "n_series": 0, "n_obs": 0, "freq": None}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_no_batch_is_built_on_a_subset_without_a_rate(tmp_path):
    root = _corpus(tmp_path, {"load_H": "H", "wind_10S": "10S", "rain_gauge": "L"})
    with pytest.raises(ValueError, match="subset rain_gauge"):
        WindowBatches(root, 8, 256, max_horizon=64, patch=16)
    with pytest.raises(ValueError, match="subset rain_gauge"):
        load_subsets(root, ["load_H", "rain_gauge"])
    # Left out of the run, it stops nothing; an empty subset needs no frequency.
    kept = load_subsets(root, ["load_H", "wind_10S", "empty"])
    assert set(kept) == {"load_H", "wind_10S"} and all(s.scale > 0 for s in kept.values())
    data = WindowBatches(root, 8, 256, max_horizon=64, patch=16, names=["load_H", "wind_10S"])
    for _, batch in zip(range(20), data):
        assert (batch[2] > 0).all()
