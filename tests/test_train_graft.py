"""
train_graft: on a tiny corpus (univariate hosts, one subset of three-variate items read from
its sidecar, one held-out subset), a few steps train the graft and nothing else, the log
carries the gain against the trunk alone, and a second call resumes from the checkpoint.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from timessm import sidecar  # noqa: E402
from timessm.groups import load_groups  # noqa: E402
from timessm.corpus import load_subsets  # noqa: E402
from timessm.patched import PatchedSSM  # noqa: E402

spec = importlib.util.spec_from_file_location("train_graft", ROOT / "scripts" / "train_graft.py")
TG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TG)

MODEL = dict(name="tiny_x", builder="timessm.conditioned:build_from_config", seq_length=256,
             prediction_length=64, patch=16, d_model=32, n_layers=2, d_state=4, expand=2,
             n_heads=4, attention=True, dropout=0.0, causal=True, loops=2, causal_horizon=True,
             cond=dict(sites=[0, 1], qk=16, v=16, heads=4, code=8))


def _store(root, name, rows, freq, manifest):
    rows = [np.asarray(r, np.float32) for r in rows]
    np.save(root / f"{name}.values.npy", np.concatenate(rows))
    np.save(root / f"{name}.offsets.npy", np.concatenate([[0], np.cumsum([len(r) for r in rows])]))
    manifest[name] = {"subset": name, "n_series": len(rows), "freq": freq,
                      "n_obs": int(sum(len(r) for r in rows))}


def _corpus(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "corpus"
    root.mkdir()
    t = np.arange(1500)
    wave = lambda: 10 + 3 * np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6)) + rng.normal(size=1500)
    manifest = {}
    _store(root, "hosts_H", [wave() for _ in range(6)], "H", manifest)
    _store(root, "LOS_LOOP", [wave() for _ in range(4)], "5T", manifest)           # held out
    _store(root, "plant_H", [wave() for _ in range(6)], "H", manifest)             # 2 items x 3
    sidecar.save(root, "plant_H", items=["a", "b"], start=[0, 0], freq=["H", "H"], width=[3, 3],
                 item=[0, 0, 0, 1, 1, 1], channel=[0, 1, 2, 0, 1, 2], shift=[0] * 6)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def _config(tmp_path, root, steps):
    torch.manual_seed(0)
    trunk = PatchedSSM(input_length=256, prediction_length=64, patch=16, d_model=32, n_layers=2,
                       d_state=4, n_heads=4, causal=True, loops=2, causal_horizon=True)
    torch.save({"state_dict": {f"model.{k}": v for k, v in trunk.state_dict().items()}},
               tmp_path / "trunk.ckpt")
    return OmegaConf.create({
        "model": MODEL,
        "run": {"name": "g", "out": str(tmp_path / "runs"), "seed": 0, "device": "cpu",
                "trunk": str(tmp_path / "trunk.ckpt"), "log_every": 2, "eval_every": 3,
                "dev_batches": 2, "check_at": 0, "min_gain": 0.0},
        "training": {"steps": steps, "batch": 12, "lr": 1e-2, "weight_decay": 0.0, "warmup": 1,
                     "max_horizon": 64, "ema": 0.9, "context_loss": 1.0, "context_skip": 2,
                     "schedule": "wsd", "decay": 0.2},
        "data": {"root": str(root), "workers": 0, "p_decimate": 0.0, "p_flip": 0.5,
                 "p_full": 0.5, "temperature": 0.3, "groups": 2, "max_variates": 4,
                 "p_cov_synth": 0.5, "p_null": 0.4, "p_smooth": 0.5}}), trunk


def _run(cfg, tmp_path, monkeypatch):
    path = tmp_path / "cfg.yaml"
    OmegaConf.save(cfg, path)
    monkeypatch.setattr(sys, "argv", ["train_graft.py", "--config", str(path)])
    TG.main()
    run = Path(cfg.run.out) / cfg.run.name
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    return torch.load(run / "g.ckpt", weights_only=False), rows


def test_the_sidecar_gives_the_items(tmp_path):
    root = _corpus(tmp_path)
    items = load_groups(root, load_subsets(root, ["plant_H", "hosts_H"]))
    assert len(items) == 2 and all(len(it) == 3 for it in items)
    assert [m[1] for m in items[1]] == [3, 4, 5]


def test_a_few_steps_train_the_graft_only_and_resume(tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    cfg, trunk = _config(tmp_path, root, steps=6)
    state, rows = _run(cfg, tmp_path, monkeypatch)
    assert state["step"] == 6 and set(state) >= {"cond", "cond_live", "opt", "sched"}
    assert any(v.abs().sum() > 0 for k, v in state["cond_live"].items() if k.endswith("out.weight"))
    logged = [r for r in rows if "loss" in r]
    assert len(logged) == 3 and all(np.isfinite(r["loss"]) and "batch_gain" in r for r in logged)
    dev = [r for r in rows if "dev" in r]
    assert len(dev) == 2 and {"with_item", "alone", "gain"} <= set(dev[0]["dev"])
    # The trunk the graft was trained on is the one it was given, untouched.
    model = TG.build_from_config(cfg)
    model.load_trunk(TG.trunk_weights(cfg.run.trunk))
    for k, v in trunk.state_dict().items():
        assert torch.equal(v, model.state_dict()[k])
    cfg.training.steps = 8
    state, rows = _run(cfg, tmp_path, monkeypatch)
    assert state["step"] == 8 and [r["step"] for r in rows if "loss" in r][-1] == 8


def test_the_decay_rule_of_the_config_groups_the_optimizer(tmp_path, monkeypatch):
    """Per site 7 Linear weights and the null keys, plus the role vectors and the kind map:
    all 18 tensors of two dimensions under decay by default (the rule of the first grafts),
    the 15 Linear weights alone under training.decay_rule=linear."""
    root = _corpus(tmp_path)
    cfg, _ = _config(tmp_path, root, steps=1)
    cfg.training.weight_decay = 0.02
    state, _ = _run(cfg, tmp_path, monkeypatch)
    sizes = lambda st: [(g["weight_decay"], len(g["params"])) for g in st["opt"]["param_groups"]]
    assert sizes(state) == [(0.02, 18), (0.0, 10)]
    cfg.run.name = "g_linear"
    cfg.training.decay_rule = "linear"
    path = tmp_path / "cfg.yaml"
    OmegaConf.save(cfg, path)
    monkeypatch.setattr(sys, "argv", ["train_graft.py", "--config", str(path)])
    TG.main()
    linear = torch.load(Path(cfg.run.out) / "g_linear" / "g_linear.ckpt", weights_only=False)
    assert sizes(linear) == [(0.02, 15), (0.0, 13)]


def test_a_causal_kind_trains_and_comes_back_with_its_checkpoint(tmp_path, monkeypatch):
    """model.cond.kind=causal: the same weights, a code per token; the checkpoint carries the
    setting, and a checkpoint without the key is read with the indicators of the whole context."""
    from timessm.conditioned import load_grafted
    root = _corpus(tmp_path)
    cfg, _ = _config(tmp_path, root, steps=4)
    cfg.model.cond.kind = "causal"
    state, rows = _run(cfg, tmp_path, monkeypatch)
    assert state["config"]["model"]["cond"]["kind"] == "causal"
    assert all(np.isfinite(r["loss"]) for r in rows if "loss" in r)
    assert any(v.abs().sum() > 0 for k, v in state["cond_live"].items() if k.endswith("out.weight"))
    run = Path(cfg.run.out) / cfg.run.name
    assert load_grafted(cfg.run.trunk, run / "g.ckpt").kind == "causal"
    del state["config"]["model"]["cond"]["kind"]                  # a checkpoint of before
    torch.save(state, run / "g.ckpt")
    assert load_grafted(cfg.run.trunk, run / "g.ckpt").kind == "context"


def test_wandb_is_optional_and_rows_flatten(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_graft_wb", ROOT / "scripts" / "train_graft.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    row = {"step": 5, "loss": 0.3, "out_norm": [1.0, 2.0], "dev": {"gain": 0.02}, "stopped": "text"}
    assert tg.flat(row) == {"step": 5, "loss": 0.3, "out_norm/0": 1.0, "out_norm/1": 2.0,
                            "dev/gain": 0.02}
    # No project: no W&B. A project and no key on the machine: no W&B either, and no prompt.
    assert tg.wandb_run(OmegaConf.create({"run": {"name": "r"}}), tmp_path) is None
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "absent"))
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = OmegaConf.create({"run": {"name": "r"}, "wandb": {"project": "p"}})
    assert tg.wandb_run(cfg, tmp_path) is None
    (tmp_path / "log.jsonl").write_text(json.dumps(row) + "\n")
    assert tg.replay(cfg, tmp_path) == 0
    assert not (tmp_path / "wandb_id.txt").exists()


def test_gain_by_kind_reads_the_checkpoint_of_a_run(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("graft_gain", ROOT / "scripts" / "graft_gain.py")
    monkeypatch.setitem(sys.modules, "train_graft", TG)
    GG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(GG)
    root = _corpus(tmp_path)
    cfg, _ = _config(tmp_path, root, steps=4)
    _run(cfg, tmp_path, monkeypatch)
    run = Path(cfg.run.out) / cfg.run.name
    monkeypatch.setattr(sys, "argv", ["graft_gain.py", "--run", str(run), "--batches", "2"])
    GG.main()
    out = json.loads((run / "gain_by_kind.json").read_text())
    assert out["step"] == 4 and set(GG.KINDS) <= set(out)
    for kind in GG.KINDS:
        assert set(out[kind]) == {"with_item", "alone", "gain"} and np.isfinite(out[kind]["gain"])
    # A graft with zero weights is the trunk: no gain anywhere, whatever the kind of item.
    state = torch.load(run / "g.ckpt", weights_only=False)
    for k, v in state["cond"].items():
        if k.endswith("out.weight"):
            v.zero_()
    torch.save(state, run / "g.ckpt")
    blank = GG.gains(OmegaConf.load(run / "config.yaml"), n=2)
    assert all(abs(blank[kind]["gain"]) < 1e-6 for kind in GG.KINDS)
    # The in-context regression is scored on the same batches, in the same loss: with no
    # correction made it is the trunk alone.
    reg = GG.gains(OmegaConf.load(run / "config.yaml"), n=2, regress=True)
    blank_reg = reg                                  # the checkpoint on disk has zero weights here
    assert all({"regress", "corrected", "gain_regress", "stack", "gain_stack"} <= set(reg[kind])
               for kind in GG.KINDS)
    # A held-out subset read with fixed roles: absent from this corpus, it is skipped; named, its
    # items come whole with the roles given by channel.
    assert all(reg[kind] is None for kind in GG.FIXED)
    monkeypatch.setattr(GG, "FIXED", {"plant, last row given": ("plant_H", [GG.TARGET, GG.TARGET, GG.KNOWN])})
    fixed = GG.fixed_batches(OmegaConf.load(run / "config.yaml"), TG.build_from_config(cfg), "plant_H",
                             [GG.TARGET, GG.TARGET, GG.KNOWN], 2)
    assert len(fixed) == 2 and all((b[3] == torch.tensor([GG.TARGET, GG.TARGET, GG.KNOWN])).all() for b in fixed)
    named = GG.gains(OmegaConf.load(run / "config.yaml"), n=2, regress=True)
    assert np.isfinite(named["plant, last row given"]["gain"])
    assert np.isfinite(named["plant, last row given"]["gain_regress"])
    monkeypatch.setattr(GG.RG, "correction", lambda *a, **k: (None, None))
    # On top of a graft with zero weights, the regression is the regression on the trunk.
    assert all(abs(blank_reg[kind]["stack"] - blank_reg[kind]["regress"]) < 1e-5 for kind in GG.KINDS)
    idle = GG.gains(OmegaConf.load(run / "config.yaml"), n=2, regress=True)
    assert all(abs(idle[kind]["regress"] - idle[kind]["alone"]) < 1e-5 for kind in list(GG.KINDS) + list(GG.FIXED))


def test_a_trained_trunk_is_kept_with_the_graft_and_compared_with_the_published_one(tmp_path, monkeypatch):
    from timessm.conditioned import load_grafted
    root = _corpus(tmp_path)
    cfg, trunk = _config(tmp_path, root, steps=6)
    cfg.training.trunk_lr = 1e-3
    state, rows = _run(cfg, tmp_path, monkeypatch)
    assert {"trunk", "trunk_live"} <= set(state)
    before = trunk.state_dict()
    moved = [k for k, v in state["trunk_live"].items() if not torch.equal(v.cpu(), before[k])]
    assert moved, "the trunk did not train"
    dev = [r for r in rows if "dev" in r][-1]
    assert np.isfinite(dev["dev"]["gain_published"]) and np.isfinite(dev["dev_live"]["gain_published"])
    # The model read back from the checkpoint holds the trained trunk, not the published one.
    run = Path(cfg.run.out) / cfg.run.name
    model = load_grafted(cfg.run.trunk, run / "g.ckpt")
    for k, v in state["trunk"].items():
        assert torch.equal(model.state_dict()[k], v.cpu())
    # Resumed, the run starts again from its trained trunk.
    cfg.training.steps = 8
    state2, _ = _run(cfg, tmp_path, monkeypatch)
    assert state2["step"] == 8 and "trunk" in state2
    # The gain by kind names both references.
    spec = importlib.util.spec_from_file_location("graft_gain2", ROOT / "scripts" / "graft_gain.py")
    monkeypatch.setitem(sys.modules, "train_graft", TG)
    GG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(GG)
    out = GG.gains(OmegaConf.load(run / "config.yaml"), n=2)
    assert all({"alone_published", "gain_published"} <= set(out[k]) for k in GG.KINDS)


def test_the_ceiling_takes_out_exactly_the_known_additive_effects(tmp_path, monkeypatch):
    from timessm.conditioned import KNOWN
    from timessm.corpus import covariate_target
    spec = importlib.util.spec_from_file_location("graft_ceiling", ROOT / "scripts" / "graft_ceiling.py")
    monkeypatch.setitem(sys.modules, "train_graft", TG)
    GC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(GC)
    # The parts a generator call hands back add up to y - base, and the draws do not move.
    rng = np.random.default_rng(3)
    base, covs = rng.normal(size=120).cumsum(), rng.normal(size=(3, 120))
    parts = []
    y, drawn = covariate_target(np.random.default_rng(5), base, covs, 80, 6, 0.0, 0.5, parts)
    y2, drawn2 = covariate_target(np.random.default_rng(5), base, covs, 80, 6, 0.0, 0.5)
    assert np.array_equal(y, y2) and drawn == drawn2
    np.testing.assert_allclose(np.sum(parts, 0), y.astype(np.float64) - base, atol=1e-4)
    # Only the additive effects of the rows given in advance are taken out, aligned on the origin.
    record = {"n_context": 80, "parts": np.stack(parts), "kinds": [0, 3, 2]}
    roles = np.array([0, KNOWN, KNOWN, 1])           # row 3 is known up to the origin only
    ctx, ahead = GC.known_effect(record, roles, 100, 50)
    np.testing.assert_allclose(ctx[20:], parts[0][:80])
    assert not ctx[:20].any()
    np.testing.assert_allclose(ahead[:40], parts[0][80:])
    assert not ahead[40:].any()
    # On a run: three losses per kind; where no effect is known, the oracle is the trunk alone.
    root = _corpus(tmp_path)
    cfg, _ = _config(tmp_path, root, steps=4)
    _run(cfg, tmp_path, monkeypatch)
    run = Path(cfg.run.out) / cfg.run.name
    items = []
    out = GC.ceilings(OmegaConf.load(run / "config.yaml"), n=2, items=items)
    for kind in GC.KINDS:
        assert {"alone", "oracle", "graft", "ceiling", "gain", "reached"} <= set(out[kind])
        assert all(np.isfinite(v) for v in out[kind].values())
    # One row per item, with what it is made of; the batch means are those of the gain.
    assert items and all(len(r["kinds"]) == len(r["known"]) == len(r["lags"]) == len(r["pulses"])
                         for r in items)
    assert {"alone", "oracle", "graft", "context", "horizon", "share"} <= set(items[0])
    spec2 = importlib.util.spec_from_file_location("graft_gain3", ROOT / "scripts" / "graft_gain.py")
    GG = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(GG)
    ref = GG.gains(OmegaConf.load(run / "config.yaml"), n=2)
    for kind in GC.KINDS:
        assert abs(out[kind]["alone"] - ref[kind]["alone"]) < 1e-5
        assert abs(out[kind]["graft"] - ref[kind]["with_item"]) < 1e-5
    # With the in-context regression: a fourth loss, never above the trunk alone by much
    # (it corrects only where the left-out blocks of the context say it helps).
    reg = GC.ceilings(OmegaConf.load(run / "config.yaml"), n=2, regress=True)
    for kind in GC.KINDS:
        assert np.isfinite(reg[kind]["regress"]) and abs(reg[kind]["alone"] - out[kind]["alone"]) < 1e-6
    monkeypatch.setattr(GC, "ADDITIVE", ())
    blank = GC.ceilings(OmegaConf.load(run / "config.yaml"), n=2)
    assert all(abs(blank[kind]["ceiling"]) < 1e-5 for kind in GC.KINDS)


def test_the_recall_trains_and_held_out_items_do_not_follow_the_training_batch(tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    cfg, _ = _config(tmp_path, root, steps=6)
    cfg.model.cond.recall = True
    state, rows = _run(cfg, tmp_path, monkeypatch)
    moved = [k for k, v in state["cond_live"].items() if ".recall.out.weight" in k and v.abs().sum() > 0]
    assert moved, "the recall did not train"
    assert all(len(r["recall_norm"]) == 2 for r in rows if "loss" in r)
    # Same held-out items for two training batches once run.dev_batch is set.
    model = TG.build_from_config(cfg)
    a = TG.dev_batches(OmegaConf.merge(cfg, {"run": {"dev_batch": 12}, "training": {"batch": 12}}), model, 2)
    b = TG.dev_batches(OmegaConf.merge(cfg, {"run": {"dev_batch": 12}, "training": {"batch": 6}}), model, 2)
    c = TG.dev_batches(OmegaConf.merge(cfg, {"training": {"batch": 6}}), model, 2)
    assert all(torch.equal(u[0], v[0], ) or (torch.isnan(u[0]) == torch.isnan(v[0])).all() for u, v in zip(a, b))
    assert all(torch.allclose(u[0].nan_to_num(), v[0].nan_to_num()) for u, v in zip(a, b))
    assert a[0][0].shape != c[0][0].shape or not torch.allclose(a[0][0].nan_to_num(), c[0][0].nan_to_num())
