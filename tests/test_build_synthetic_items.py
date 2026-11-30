"""build_synthetic_items: stored synthetic items carry their roles and their causes."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_alignment as A  # noqa: E402
import build_synthetic_items as B  # noqa: E402
from timessm import sidecar  # noqa: E402
from timessm.corpus import load_subsets  # noqa: E402


def test_items_are_written_with_roles_twice_the_same_and_targets_answer_their_drivers(tmp_path, monkeypatch):
    monkeypatch.setitem(B.GRID, "H", (1024, 24 * 40))
    first = B.build(("H", tmp_path / "a", 3))
    again = B.build(("H", tmp_path / "b", 3))
    assert first == again and first["n_items"] == 40 and first["subset"] == "synth_items_H"
    values = lambda d: np.load(tmp_path / d / "synth_items_H.values.npy")
    assert np.array_equal(values("a"), values("b")) and np.isfinite(values("a")).all()
    side = sidecar.load(tmp_path / "a", "synth_items_H")
    assert {"target", "known", "past", "action"} >= set(side["role"]) >= {"target", "known"}
    widths = np.bincount(side["item"])
    assert widths.min() >= 1 and widths.max() <= 32 + 8
    # Read by the corpus as any subset with a sidecar: roles as codes, drivers kept out of the windows.
    s = load_subsets(tmp_path / "a", ["synth_items_H"])["synth_items_H"]
    assert s.synthetic and set(np.unique(s.roles)) <= {0, 1, 2, 3}
    # A driver never follows its target: where they move together, the delay found is zero or
    # behind (a daily cycle left in both can still place a few of them a day ahead).
    lags = A.subset_lags(tmp_path / "a", "synth_items_H", "H", np.random.default_rng(0))
    strong = [lag for name, found in lags.items() if "driver" in name for lag, r in found if abs(r) > 0.5]
    assert strong and np.mean(np.array(strong) <= 0) > 0.7 and np.median(strong) <= 0
