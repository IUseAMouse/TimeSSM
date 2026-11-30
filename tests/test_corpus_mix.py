"""corpus_mix: the shares and passes a run draws from a corpus, the items by declared role."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import corpus_mix as M  # noqa: E402
import test_train_graft as G  # noqa: E402
from timessm import sidecar  # noqa: E402
from timessm.corpus import WindowBatches  # noqa: E402


def test_shares_are_the_sampler_s_and_a_pass_is_the_points_drawn_over_the_points_held(tmp_path):
    root = G._corpus(tmp_path)
    side = sidecar.load(root, "plant_H")
    sidecar.save(root, "plant_H", **{k: side[k] for k in side if k != "role"}, role=["target", "known", "action"] * 2)
    data = WindowBatches(root, 12, 256, patch=16, max_horizon=64, p_decimate=0.0, p_full=1.0, names=["hosts_H", "plant_H"],
                         p_multi=0.5, p_cov_synth=0.0, max_variates=2, p_declared=1.0)
    data._setup()
    assert M.window_points(data) == pytest.approx(256 + (64 - 16) / 1.3862943611198906)
    shares = M.window_shares(data)
    assert sum(shares.values()) == pytest.approx(1.0) and shares["hosts_H"] == pytest.approx(0.5)
    windows = M.families(data, 1000, {"plant_H": "energy"})
    assert windows["plant_H"]["domain"] == "energy" and windows["plant_H"]["points"] == 9000
    # 500 draws of a window of 290.6 points among 9000: 16 passes.
    assert windows["hosts_H"]["passes"] == pytest.approx(500 * M.window_points(data) / 9000)
    items = M.item_families(data, 1000, {"plant_H": "energy"})["plant_H"]
    assert (items["items"], items["series"], items["target"], items["known"], items["action"], items["past"]) == (2, 6, 2, 2, 2, 0)
    # Every item row is of this family, and an item of three rows is cut to two.
    assert items["share"] == 1.0 and items["passes"] == pytest.approx(1000 * M.window_points(data) / 9000)
    assert M.spread(windows)["effective"] == pytest.approx(2.0) and M.spread(windows)["points_by_passes"] == [0, 0, 0, 1]
