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



def test_favored_families_hold_the_share_asked_of_the_real_draws_and_the_others_keep_their_proportions(tmp_path):
    import collections
    import json
    import numpy as np
    root = G._corpus(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    rng = np.random.default_rng(0)
    G._store(root, "boom_H", [rng.normal(size=600)], "H", manifest)
    for name, freq in (("boom_T", "T"), ("synth_mixed_H", "H")):                       # 2 items x 2 each, short
        G._store(root, name, [rng.normal(size=300) for _ in range(4)], freq, manifest)
        sidecar.save(root, name, items=["a", "b"], start=[0, 0], freq=[freq] * 2, width=[2, 2],
                     item=[0, 0, 1, 1], channel=[0, 1, 0, 1], shift=[0] * 4)
    (root / "manifest.json").write_text(json.dumps(manifest))
    kw = dict(patch=16, names=["boom_H", "boom_T", "hosts_H", "plant_H", "synth_mixed_H"], p_multi=0.5, p_cov_synth=0.0,
              max_variates=3, p_synth_items=0.4)
    by_size, asked = WindowBatches(root, 12, 256, **kw), WindowBatches(root, 12, 256, favored="boom", p_favored=0.8, **kw)
    by_size._setup(), asked._setup()
    before, after = M.window_shares(by_size), M.window_shares(asked)
    real = lambda shares: sum(v for n, v in shares.items() if not n.startswith("synth"))
    boom = lambda shares: shares["boom_H"] + shares["boom_T"]
    assert boom(before) / real(before) < 0.7 and boom(after) / real(after) == pytest.approx(0.8)
    assert sum(after.values()) == pytest.approx(1.0) and after["synth_mixed_H"] == pytest.approx(before["synth_mixed_H"])
    for a, b in (("boom_H", "boom_T"), ("hosts_H", "plant_H")):
        assert after[a] / after[b] == pytest.approx(before[a] / before[b])
    draws, rng = collections.Counter(), np.random.default_rng(1)
    for _ in range(20000):
        draws[asked._subset(rng).name] += 1
    assert all(draws[n] / 20000 == pytest.approx(p, abs=0.015) for n, p in after.items())
    # The items: 40% synthetic as asked, the rest shared between the favored family and the other.
    assert asked.item_families == ["boom_T", "plant_H", "synth_mixed_H"] and by_size.item_family_p[0] < 0.3
    np.testing.assert_allclose(asked.item_family_p, [0.8 * 0.6, 0.2 * 0.6, 0.4])
    # Nothing changes where the favored families are not, or already hold more than is asked.
    for names, p in ((["hosts_H", "plant_H"], 0.8), (kw["names"], 0.3)):
        same = WindowBatches(root, 12, 256, favored="boom", p_favored=p, **{**kw, "names": names})
        same._setup()
        assert same.favor is None and M.window_shares(same) == pytest.approx(
            before if len(names) > 2 else {"hosts_H": 0.5, "plant_H": 0.5})
    with pytest.raises(ValueError):
        WindowBatches(root, 12, 256, p_favored=0.1, **kw)
    # Several prefixes, each with its share; the families of none keep what is left.
    two = WindowBatches(root, 12, 256, favored="boom,hosts", p_favored=[0.7, 0.25], **kw)
    two._setup()
    after = M.window_shares(two)
    assert boom(after) / real(after) == pytest.approx(0.7) and after["hosts_H"] / real(after) == pytest.approx(0.25)
    assert after["plant_H"] / real(after) == pytest.approx(0.05) and after["boom_H"] / after["boom_T"] == pytest.approx(
        before["boom_H"] / before["boom_T"]) and after["synth_mixed_H"] == pytest.approx(before["synth_mixed_H"])
    draws, rng = collections.Counter(), np.random.default_rng(1)
    for _ in range(20000):
        draws[two._subset(rng).name] += 1
    assert all(draws[n] / 20000 == pytest.approx(p, abs=0.015) for n, p in after.items())
    np.testing.assert_allclose(two.item_family_p, [0.7 * 0.6, 0.3 * 0.6, 0.4])                # no item of hosts: boom alone is raised
    one = WindowBatches(root, 12, 256, favored="boom,hosts", p_favored=[0.5, 0.3], **kw)      # boom holds more by size: hosts alone is raised
    one._setup()
    after = M.window_shares(one)
    assert after["hosts_H"] / real(after) == pytest.approx(0.3) and boom(after) / after["plant_H"] == pytest.approx(
        boom(before) / before["plant_H"])
    with pytest.raises(ValueError):
        WindowBatches(root, 12, 256, favored="boom,hosts", p_favored=0.5, **kw)


def test_a_config_that_sets_the_usual_context_is_read_as_the_trainer_reads_it(tmp_path, monkeypatch):
    import json
    from omegaconf import OmegaConf
    root = G._corpus(tmp_path)
    OmegaConf.save({"model": {"seq_length": 1024, "patch": 16}, "training": {"steps": 10, "batch": 12, "max_horizon": 64},
                    "data": {"root": str(root), "context": 256, "p_decimate": 0.0, "p_full": 1.0, "p_multi": 0.5,
                             "p_cov_synth": 0.0, "max_variates": 2}}, tmp_path / "run.yaml")
    monkeypatch.setattr(sys, "argv", ["corpus_mix.py", "--config", str(tmp_path / "run.yaml"), "--out", str(tmp_path / "mix.json")])
    M.main()
    assert json.loads((tmp_path / "mix.json").read_text())["window_points"] == pytest.approx(256 + (64 - 16) / 1.3862943611198906)
