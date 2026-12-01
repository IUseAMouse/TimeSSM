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


def test_the_share_of_synthetic_items_is_the_one_asked_whatever_their_size(tmp_path):
    import json
    import numpy as np
    root = G._corpus(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    rng = np.random.default_rng(0)
    G._store(root, "synth_mixed_H", [rng.normal(size=300) for _ in range(4)], "H", manifest)      # 2 items x 2, short
    sidecar.save(root, "synth_mixed_H", items=["a", "b"], start=[0, 0], freq=["H", "H"], width=[2, 2],
                 item=[0, 0, 1, 1], channel=[0, 1, 0, 1], shift=[0] * 4)
    (root / "manifest.json").write_text(json.dumps(manifest))
    kw = dict(patch=16, names=["hosts_H", "plant_H", "synth_mixed_H"], p_multi=0.5, p_cov_synth=0.0, max_variates=3)
    by_span, asked = WindowBatches(root, 12, 256, **kw), WindowBatches(root, 12, 256, p_synth_items=0.4, **kw)
    by_span._setup(), asked._setup()
    assert by_span.item_families == asked.item_families == ["plant_H", "synth_mixed_H"]
    np.testing.assert_allclose(by_span.item_family_p, np.array([3000, 600]) ** 0.3 / (np.array([3000, 600]) ** 0.3).sum())
    np.testing.assert_allclose(asked.item_family_p, [0.6, 0.4])
    assert M.item_families(asked, 1000, {})["synth_mixed_H"]["share"] == pytest.approx(0.4)


def test_rows_without_an_observed_point_are_counted_on_drawn_batches(tmp_path):
    import numpy as np
    root = G._corpus(tmp_path)
    draw = lambda: M.bare_rows(WindowBatches(root, 12, 256, patch=16, max_horizon=64, names=["hosts_H", "plant_H"], seed=3,
                                             p_multi=0.5, p_cov_synth=0.0, max_variates=2), 40)
    assert all(r["bare"] == 0 and r["rows"] > 100 for r in draw().values())
    values = np.load(root / "hosts_H.values.npy")
    np.save(root / "hosts_H.values.npy", np.full_like(values, np.nan))           # a subset of holes only
    after = draw()
    assert 0.3 < after["windows"]["bare"] < 0.7 and after["windows"]["thin"] >= after["windows"]["bare"] and after["items"]["bare"] == 0

