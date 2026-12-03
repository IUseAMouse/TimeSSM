"""
train_trunk: on the tiny corpus of test_train_graft (windows, three-variate items) with the
held-out subsets added, a few steps train the whole model on windows and on items, the
checkpoint is the one the harness loads, a second call resumes, two processes share a run,
and a second phase starts from a run's weights and reads longer contexts.
"""

import csv
import importlib.util
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]

import test_train_graft as G  # noqa: E402
from timessm import from_pretrained, sidecar  # noqa: E402
from timessm.conditioned import (ACTION, FUTURE_COVARIATE, TARGET, ConditionedSSM,  # noqa: E402
                                 trunk_weights)
from timessm.corpus import DEV_SUBSETS, WindowBatches, data_kwargs  # noqa: E402

spec = importlib.util.spec_from_file_location("train_trunk", ROOT / "scripts" / "train_trunk.py")
TT = importlib.util.module_from_spec(spec)
sys.modules["train_trunk"] = TT
spec.loader.exec_module(TT)


def _corpus(tmp_path):
    root = G._corpus(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    rng = np.random.default_rng(1)
    for name in DEV_SUBSETS:
        if name not in manifest:
            G._store(root, name, [10 + rng.normal(size=400).cumsum() for _ in range(2)], "H", manifest)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def _config(tmp_path, root, steps, **trainer):
    return OmegaConf.create({
        "model": {**G.MODEL, "checkpoint": True, "cond": {**G.MODEL["cond"], "kind": "causal"}},
        "run": {"name": "t", "out": str(tmp_path / "runs"), "seed": 0, "log_every": 1,
                "eval_every": 3, "keep_every": 6, "dev_batches": 2},
        "trainer": {"accelerator": "cpu", **trainer},
        "training": {"steps": steps, "batch": 12, "lr": 1e-2, "weight_decay": 0.02, "warmup": 1,
                     "max_horizon": 64, "loss": "asinh", "ema": 0.9, "context_loss": 1.0,
                     "schedule": "wsd"},
        "data": {"root": str(root), "workers": 0, "p_decimate": 0.0, "groups": 2, "p_multi": 0.5,
                 "max_variates": 4, "p_cov_synth": 0.5, "p_null": 0.4, "flip_targets_only": True,
                 "p_declared": 0.7}})


def _run(cfg, tmp_path, monkeypatch, *overrides):
    path = tmp_path / "cfg.yaml"
    OmegaConf.save(cfg, path)
    if overrides:           # a distributed run starts its other processes from the command line
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts"),
                                                            os.environ.get("PYTHONPATH", "")])}
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_trunk.py"), "--config",
                        str(path), *overrides], check=True, timeout=300, env=env)
    else:
        monkeypatch.setattr(sys, "argv", ["train_trunk.py", "--config", str(path)])
        TT.main()
    run = Path(cfg.run.out) / cfg.run.name
    with (run / "metrics.csv").open() as f:
        return torch.load(run / "t.ckpt", weights_only=False), list(csv.DictReader(f)), run


def test_a_few_steps_train_the_whole_model_and_resume(tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    cfg = _config(tmp_path, root, steps=6)
    state, rows, run = _run(cfg, tmp_path, monkeypatch)
    assert state["global_step"] == 6 and (run / "t_6.ckpt").exists()
    seen = lambda key: [float(r[key]) for r in rows if r.get(key)]
    assert seen("train/windows") and seen("train/items") and np.isfinite(seen("train/grad")).all()
    assert len(seen("dev/all")) == 2 and len(seen("dev/LOS_LOOP")) == 2
    assert len(seen("dev_items/gain")) == 2 and len(seen("dev_effects/gain")) == 2 and not seen("dev_unseen/gain")
    # The averaged weights are what a harness loads; the last ones are kept beside them.
    model = TT._builder(cfg.model)(cfg)
    model.load_state_dict(trunk_weights(run / "t.ckpt"))
    live = state["current_model_state"]
    assert set(live) == set(state["state_dict"]) and all(k.startswith("model.") for k in live)
    moved = [k for k in live if not torch.equal(live[k], state["state_dict"][k])]
    assert any("ssm" in k for k in moved) and any("cond.read" in k for k in moved)
    # Its export is the model that reads items, with the averaged weights.
    monkeypatch.setattr(sys, "argv", ["export", "--config", str(run / "config.yaml"), "--checkpoint",
                                      str(run / "t.ckpt"), "--out", str(tmp_path / "export")])
    runpy.run_path(str(ROOT / "scripts" / "export_patched_hf.py"), run_name="__main__")
    back = from_pretrained(str(tmp_path / "export"))
    assert isinstance(back, ConditionedSSM)
    assert all(torch.equal(v, back.state_dict()[k]) for k, v in model.state_dict().items())
    cfg.training.steps = 8
    state, rows, _ = _run(cfg, tmp_path, monkeypatch)
    assert state["global_step"] == 6                # saved every 3 steps: 6 is the last multiple
    assert max(int(r["step"]) for r in rows) == 7   # steps 6 and 7 were run after the resume


def test_the_held_out_score_is_read_in_dev_root_when_one_is_named(tmp_path, monkeypatch):
    root, read = _corpus(tmp_path), []
    monkeypatch.setattr(TT, "dev_score", lambda model, where, **kw: read.append(where) or {"all": 1.0})
    cfg = _config(tmp_path, root, steps=3)
    _run(cfg, tmp_path, monkeypatch)
    cfg.data.dev_root, cfg.run.name = "/elsewhere", "u"
    path = tmp_path / "cfg.yaml"
    OmegaConf.save(cfg, path)
    monkeypatch.setattr(sys, "argv", ["train_trunk.py", "--config", str(path)])
    TT.main()
    assert read == [str(root), "/elsewhere"]


def test_two_processes_share_the_rows_and_draw_their_own_batches(tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    first = lambda seed: next(iter(WindowBatches(root, 6, 256, patch=16, seed=seed, groups=2)))[0]
    assert torch.equal(first(5).nan_to_num(), first(5).nan_to_num())
    assert not torch.equal(first(5).nan_to_num(), first((5, 1)).nan_to_num())
    # A process that draws windows leaves the read sites without a gradient while the other
    # draws items: the strategy must be told that parameters may go unused.
    state, rows, _ = _run(_config(tmp_path, root, steps=3), tmp_path, monkeypatch,
                          "trainer.devices=2", "trainer.strategy=ddp_find_unused_parameters_true")
    assert state["global_step"] == 3 and any(r.get("dev_items/gain") for r in rows)


def test_long_batches_hold_fewer_rows_of_the_whole_context(tmp_path):
    """A share of the batches reads 512 or 1,024 steps where the others read 256: as many
    points in fewer rows, no padding, windows and items alike. Off, nothing is drawn for them."""
    root = G._corpus(tmp_path)
    kw = dict(max_horizon=64, patch=16, seed=0, groups=2, p_decimate=0.0, p_multi=0.5,
              p_cov_synth=0.5, max_variates=3)
    data, seen = iter(WindowBatches(root, 24, 256, long_contexts=[512, 1024], p_long=0.5, **kw)), set()
    for _ in range(60):
        x, _, _, *item = next(data)
        L = x.shape[-1]
        seen.add((L, bool(item)))
        if L > 256:
            rows = x[item[1]] if item else x
            assert len(rows) <= 24 * 256 // L and not rows.isnan().any()
            assert item or len(rows) == 24 * 256 // L
    assert seen == {(L, items) for L in (256, 512, 1024) for items in (False, True)}
    first = lambda **more: next(iter(WindowBatches(root, 24, 256, **kw, **more)))
    assert all(torch.equal(a.nan_to_num(), b.nan_to_num())
               for a, b in zip(first(), first(long_contexts=[512])))
    with pytest.raises(ValueError):
        WindowBatches(root, 24, 256, p_long=0.5)


def test_a_second_phase_starts_from_a_run_and_reads_longer_contexts(tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    cfg = _config(tmp_path, root, steps=3)
    _, _, run = _run(cfg, tmp_path, monkeypatch)
    start, lengths, step = trunk_weights(run / "t.ckpt"), [], TT.Trunk.training_step

    def watched(self, batch, i):
        if not lengths:         # before any update: the averaged weights of the first run
            assert all(torch.equal(v, start[k]) for k, v in self.model.state_dict().items())
        lengths.append(batch[0].shape[-1])
        return step(self, batch, i)

    monkeypatch.setattr(TT.Trunk, "training_step", watched)
    cfg.run.name, cfg.run.init = "long", str(run / "t.ckpt")
    cfg.model.seq_length, cfg.data.context = 1024, 256
    cfg.data.long_contexts, cfg.data.p_long, cfg.training.steps = [512, 1024], 0.6, 6
    path = tmp_path / "long.yaml"
    OmegaConf.save(cfg, path)
    monkeypatch.setattr(sys, "argv", ["train_trunk.py", "--config", str(path)])
    TT.main()
    state = torch.load(Path(cfg.run.out) / "long" / "long.ckpt", weights_only=False)
    assert state["global_step"] == 6 and set(lengths) > {256} and max(lengths) <= 1024
    assert any(not torch.equal(v, start[k[len("model."):]]) for k, v in state["state_dict"].items())


def test_declared_roles_are_kept_and_drivers_are_not_windows(tmp_path):
    """A source that says what its channels are: the load is the target of its item, the
    tariff known ahead, the setpoint decided; neither of the two is drawn as a window."""
    root = G._corpus(tmp_path)
    side = sidecar.load(root, "plant_H")
    sidecar.save(root, "plant_H", **{k: side[k] for k in side if k != "role"},
                 role=["target", "known", "action"] * 2)
    data = WindowBatches(root, 12, 256, patch=16, seed=0, groups=2, names=["plant_H"],
                         p_multi=1.0, p_cov_synth=0.0, p_declared=1.0, max_variates=3)
    roles = next(iter(data))[3]
    assert (roles == torch.tensor([TARGET, FUTURE_COVARIATE, ACTION])).all()
    assert (data.series_p["plant_H"] > 0).tolist() == [True, False, False] * 2
    # Cut to two rows, an item keeps its target; left to chance, roles are drawn as before.
    cut = WindowBatches(root, 12, 256, patch=16, seed=0, groups=2, names=["plant_H"],
                        p_multi=1.0, p_cov_synth=0.0, p_declared=1.0, max_variates=2)
    assert all((r == TARGET).sum() == 1 for r in next(iter(cut))[3])
    free = WindowBatches(root, 12, 256, patch=16, seed=0, groups=2, names=["plant_H"],
                         p_multi=1.0, p_cov_synth=0.0, max_variates=3)
    assert ACTION not in next(iter(free))[3]
    # A source that names no target: the row forecast is its measured one, never a setting.
    sidecar.save(root, "plant_H", **{k: side[k] for k in side if k != "role"},
                 role=["past", "known", "action"] * 2)
    bare = WindowBatches(root, 12, 256, patch=16, seed=0, groups=2, names=["plant_H"],
                         p_multi=1.0, p_cov_synth=0.0, p_declared=1.0, max_variates=3)
    assert (next(iter(bare))[3] == torch.tensor([TARGET, FUTURE_COVARIATE, ACTION])).all()


def test_recomputed_layers_give_the_same_loss_and_gradients():
    cfg = OmegaConf.create({"model": G.MODEL})
    torch.manual_seed(0)
    plain = TT._builder(cfg.model)(cfg)
    cfg.model.checkpoint = True
    saved = TT._builder(cfg.model)(cfg)
    saved.load_state_dict(plain.state_dict())
    x, y = torch.randn(4, 256).cumsum(1), torch.randn(4, 32)
    levels, t = torch.tensor(plain.levels), OmegaConf.create({"loss": "asinh", "context_loss": 1.0})
    grads = []
    for model in (plain, saved):
        loss = TT.step_loss(model, x, y, torch.ones(4), levels, t, model.patch)
        loss.backward()
        grads.append((loss.item(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads[0][1], grads[1][1]))


def test_a_control_leaves_the_held_out_sources_of_the_fourth_batch_and_a_final_run_reads_them(tmp_path):
    from timessm.corpus import DEV_ITEMS, train_subsets
    root = _corpus(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest[DEV_ITEMS[0]] = manifest["plant_H"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    for multivariate in (False, True):
        names = train_subsets(root, multivariate=multivariate)
        assert "plant_H" in names and not set(names) & set(DEV_ITEMS)
    # A final run reads them too: nothing collected is left unused.
    assert DEV_ITEMS[0] in train_subsets(root, multivariate=True, dev_items=True)


def test_the_recipe_of_the_second_phase_leaves_no_setting_of_the_batches_to_a_default():
    import inspect
    cfg = OmegaConf.load(ROOT / "configs" / "patched" / "trunk_32k.yaml")
    passed = {"self", "root", "batch_size", "max_horizon", "patch", "seed", "names"}     # what the trainer gives itself
    # Settings the sampler gained after the file was agreed on: each is off by default, so the file,
    # which does not move, still says all that its run draws.
    later = {"p_mixed", "p_chain", "p_copy", "p_calendar"}
    args = inspect.signature(WindowBatches.__init__).parameters
    assert set(data_kwargs(cfg.data)) == set(args) - passed - later
    assert all(args[k].default == 0.0 for k in later)
    # Launched with the file alone: it names its run and the weights it starts from.
    assert cfg.run.name and cfg.run.init and max(cfg.data.long_contexts) == cfg.model.seq_length > cfg.data.context
    model = TT._builder(cfg.model)(cfg)
    assert sum(p.numel() for p in model.parameters()) == 9_622_576 <= cfg.model.max_params
