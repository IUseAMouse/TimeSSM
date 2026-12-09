"""
train_trunk: on the tiny corpus of test_train_graft (windows, three-variate items) with the
held-out subsets added, a few steps train the whole model on windows and on items, the
checkpoint is the one the harness loads, a second call resumes, a kept checkpoint is decayed
under another name, two processes share a run,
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
        return torch.load(run / f"{cfg.run.name}.ckpt", weights_only=False), list(csv.DictReader(f)), run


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
    # A kept checkpoint is decayed on its own, under another name: its first step runs at the rate the
    # checkpoint holds (here the end of the decay of the run of 6 steps), the next ones at the branch's.
    cfg.run.update(name="d", resume=str(run / "t_6.ckpt"))
    cfg.training.update(steps=10, decay=0.4)
    state, rows, _ = _run(cfg, tmp_path, monkeypatch)
    rate = {int(r["step"]): float(r["lr-AdamW/pg1"]) for r in rows if r.get("lr-AdamW/pg1")}
    assert state["global_step"] == 9
    assert rate == pytest.approx({6: 1e-5, **{6 + i: 1e-2 * (1 - 0.999 * i / 4) for i in (1, 2, 3)}})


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


def test_the_families_that_declare_a_driver_are_raised_among_the_real_items(tmp_path):
    root = G._corpus(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    rng = np.random.default_rng(2)
    for name in ("mill_H", "boomyard_H"):
        G._store(root, name, [10 + rng.normal(size=1500) for _ in range(6)], "H", manifest)
        sidecar.save(root, name, items=["a", "b"], start=[0, 0], freq=["H", "H"], width=[3, 3],
                     item=[0, 0, 0, 1, 1, 1], channel=[0, 1, 2, 0, 1, 2], shift=[0] * 6)
    (root / "manifest.json").write_text(json.dumps(manifest))
    side = sidecar.load(root, "plant_H")
    sidecar.save(root, "plant_H", **{k: side[k] for k in side if k != "role"},
                 role=["target", "known", "past"] * 2)

    def shares(**kw):
        data = WindowBatches(root, 12, 256, patch=16, seed=0, groups=2, p_multi=1.0, p_cov_synth=0.0,
                             names=["plant_H", "mill_H", "boomyard_H"], max_variates=3, **kw)
        data._setup()
        return dict(zip(data.item_families, data.item_family_p))

    even = shares()
    assert even["plant_H"] == pytest.approx(1 / 3)
    led = shares(p_driven=0.8)
    assert led["plant_H"] == pytest.approx(0.8) and led["mill_H"] == pytest.approx(led["boomyard_H"]) == pytest.approx(0.1)
    assert shares(p_driven=0.2) == pytest.approx(even)          # never lowered
    # The favored families keep their share: the driven ones are raised among the others.
    both = shares(p_driven=0.8, favored="boom", p_favored=0.5)
    assert both["boomyard_H"] == pytest.approx(0.5) and both["plant_H"] == pytest.approx(0.4) and both["mill_H"] == pytest.approx(0.1)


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


# Settings the sampler gained after trunk_32k.yaml was agreed on, and the value that leaves each off:
# the default, so the file, which does not move, still says all that its run draws.
# AFTER_3: those it gained after the files of the third phase were.
# AFTER_4: those it gained after the file of the fourth phase was. AFTER_5: after that of the fifth. AFTER_6:
# after that of the sixth, which sets no more than the fifth. The file of the seventh sets those of AFTER_6.
# AFTER_7: after that of the seventh. The file of the eighth sets them all but p_exact_base.
AFTER_7 = {"p_recur": 0.0}
AFTER_6 = {"p_dated": 0.0, "p_drift": 0.0, **AFTER_7}
AFTER_5 = {"p_exact_base": 0.0, **AFTER_6}
AFTER_4 = {"p_exact": 0.0, **AFTER_5}
AFTER_3 = {"p_gate": 0.0, **AFTER_4}
LATER = {"p_mixed": 0.0, "p_chain": 0.0, "p_copy": 0.0, "p_calendar": 0.0, "p_blend": 0.0,
         "real_lags": False, "responses": 4, "p_driven": 0.0, **AFTER_3}


@pytest.mark.parametrize("file, later", [("trunk_32k", LATER), ("trunk_3", AFTER_3), ("trunk_3_boom", AFTER_3),
                                         ("trunk_4", AFTER_4), ("trunk_5", AFTER_5), ("trunk_6", AFTER_5),
                                         ("trunk_7", {"p_exact_base": 0.0, **AFTER_7}),
                                         ("trunk_8", {"p_exact_base": 0.0}),
                                         ("trunk_9", {"p_exact_base": 0.0})])
def test_the_recipe_of_a_later_phase_leaves_no_setting_of_the_batches_to_a_default(file, later):
    import inspect
    cfg, name = OmegaConf.load(ROOT / "configs" / "patched" / f"{file}.yaml"), file.removesuffix("_boom")
    passed = {"self", "root", "batch_size", "max_horizon", "patch", "seed", "names"}     # what the trainer gives itself
    args = inspect.signature(WindowBatches.__init__).parameters
    assert set(data_kwargs(cfg.data)) == set(args) - passed - set(later)
    assert all(args[k].default == v for k, v in later.items())
    # Launched with the file alone: it names its run and the weights it starts from.
    assert cfg.run.name == name and cfg.run.init and max(cfg.data.long_contexts) == cfg.model.seq_length > cfg.data.context
    # Lightning refuses two checkpoint callbacks at one cadence: the last checkpoint and the kept ones.
    assert cfg.run.keep_every % cfg.run.eval_every == 0 != cfg.run.keep_every - cfg.run.eval_every
    model = TT._builder(cfg.model)(cfg)
    assert sum(p.numel() for p in model.parameters()) == 9_622_576 <= cfg.model.max_params


def test_the_two_files_of_the_third_phase_differ_by_the_share_of_boom_alone():
    one, two = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                for f in ("trunk_3", "trunk_3_boom"))
    assert (one["data"].pop("p_favored"), two["data"].pop("p_favored")) == (0.1, 0.2) and one == two


def test_the_decay_branch_of_the_third_phase_is_its_recipe_decayed_from_the_checkpoint_it_resumes():
    boom, branch = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                    for f in ("trunk_3_boom", "trunk_3_d40k"))
    took = lambda c: (c["run"].pop("name"), c["run"].pop("resume"), c["training"].pop("steps"), c["training"].pop("decay"))
    assert took(boom) == ("trunk_3", None, 200000, 0.2) and boom == {**branch, "run": boom["run"], "training": boom["training"]}
    name, resume, steps, decay = took(branch)
    assert boom == branch and name == "trunk_3_d40k" and resume == f"/workspace/runs/trunk_3/trunk_3_{steps - int(decay * steps)}.ckpt"


def test_the_fourth_phase_is_a_short_decay_from_the_end_of_the_third_with_flags_that_gate():
    third, fourth = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                     for f in ("trunk_3_boom", "trunk_4"))
    differ = {(block, k): (third[block].get(k), v) for block in fourth for k, v in fourth[block].items()
              if third[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_3", "trunk_4"), ("run", "seed"): (1, 2),
                      ("run", "init"): ("/workspace/runs/trunk_32k/trunk_32k_40000.ckpt",
                                        "/workspace/runs/trunk_3_d40k/trunk_3_d40k_40000.ckpt"),
                      ("run", "eval_every"): (5000, 2500), ("run", "keep_every"): (10000, 5000),
                      ("training", "steps"): (200000, 10000),
                      ("training", "lr"): (5e-4, 2e-4), ("training", "warmup"): (1000, 500),
                      ("training", "decay"): (0.2, 1.0), ("data", "p_gate"): (None, 0.5),
                      ("wandb", "tags"): (["v3", "trunk", "phase3"], ["v3", "trunk", "phase4"])}
    assert all(set(third[block]) <= set(fourth[block]) for block in third)
    # No plateau: past the warm-up the rate falls in a line to the last step.
    t = fourth["training"]
    rates = [TT.schedule(s, t["warmup"], t["steps"], t["schedule"], t["decay"]) for s in (499, 500, 5000, 9999)]
    assert rates[0] == 1.0 and rates == sorted(rates, reverse=True) and abs(rates[2] - 0.5) < 1e-3 and rates[3] < 2e-3


def test_the_fifth_phase_is_a_shorter_fourth_from_its_end_without_the_bfloat16_pass():
    fourth, fifth = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                     for f in ("trunk_4", "trunk_5"))
    differ = {(block, k): (fourth[block].get(k), v) for block in fifth for k, v in fifth[block].items()
              if fourth[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_4", "trunk_5"), ("run", "seed"): (2, 3),
                      ("run", "init"): ("/workspace/runs/trunk_3_d40k/trunk_3_d40k_40000.ckpt",
                                        "/workspace/runs/trunk_4/trunk_4_10000.ckpt"),
                      ("training", "steps"): (10000, 5000), ("training", "warmup"): (500, 250),
                      ("training", "precision"): (None, "float32"), ("data", "p_exact"): (None, 0.1),
                      ("wandb", "tags"): (["v3", "trunk", "phase4"], ["v3", "trunk", "phase5"])}
    assert all(set(fourth[block]) <= set(fifth[block]) for block in fourth)
    # The trainer hands the setting to the model, which is built without it.
    cfg = OmegaConf.load(ROOT / "configs" / "patched" / "trunk_5.yaml")
    assert not TT.Trunk(cfg).model.half_pass and TT._builder(cfg.model)(cfg).half_pass


def test_the_sixth_phase_is_the_fifth_without_its_exact_rows_and_with_its_loss_on_the_values():
    fifth, sixth = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                    for f in ("trunk_5", "trunk_6"))
    differ = {(block, k): (fifth[block].get(k), v) for block in sixth for k, v in sixth[block].items()
              if fifth[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_5", "trunk_6"), ("run", "seed"): (3, 4),
                      ("training", "frame"): (None, "raw"), ("data", "p_exact"): (0.1, 0.0),
                      ("wandb", "tags"): (["v3", "trunk", "phase5"], ["v3", "trunk", "phase6"])}
    assert all(set(fifth[block]) <= set(sixth[block]) for block in fifth)
    assert TT.raw_frame(OmegaConf.create(sixth).training) and not TT.raw_frame(OmegaConf.create(fifth).training)


def test_the_seventh_phase_is_the_sixth_back_in_the_asinh_frame_with_weights_that_drift():
    sixth, seventh = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                      for f in ("trunk_6", "trunk_7"))
    differ = {(block, k): (sixth[block].get(k), v) for block in seventh for k, v in seventh[block].items()
              if sixth[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_6", "trunk_7"), ("run", "seed"): (4, 5),
                      ("training", "frame"): ("raw", "asinh"),
                      ("data", "p_dated"): (None, 0.0), ("data", "p_drift"): (None, 0.5),
                      ("wandb", "tags"): (["v3", "trunk", "phase6"], ["v3", "trunk", "phase7"])}
    assert all(set(sixth[block]) <= set(seventh[block]) for block in sixth)
    # It starts where the fifth and the sixth did, in the frame of every run but the sixth.
    assert seventh["run"]["init"] == sixth["run"]["init"] and not TT.raw_frame(OmegaConf.create(seventh).training)


def test_the_eighth_phase_is_the_seventh_without_its_drift_with_windows_that_carry_what_returns():
    seventh, eighth = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                       for f in ("trunk_7", "trunk_8"))
    differ = {(block, k): (seventh[block].get(k), v) for block in eighth for k, v in eighth[block].items()
              if seventh[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_7", "trunk_8"), ("run", "seed"): (5, 6),
                      ("data", "p_drift"): (0.5, 0.0),
                      ("data", "p_recur"): (None, 0.3),
                      ("wandb", "tags"): (["v3", "trunk", "phase7"], ["v3", "trunk", "phase8"])}
    assert all(set(seventh[block]) <= set(eighth[block]) for block in seventh)


def test_the_ninth_phase_is_the_eighth_twice_as_long_from_an_average_on_the_corpus_that_holds_fev_bench_at_other_steps(tmp_path):
    eighth, ninth = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                     for f in ("trunk_8", "trunk_9"))
    differ = {(block, k): (eighth[block].get(k), v) for block in ninth for k, v in ninth[block].items()
              if eighth[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_8", "trunk_9"), ("run", "seed"): (6, 7),
                      ("run", "init"): ("/workspace/runs/trunk_4/trunk_4_10000.ckpt",
                                        "/workspace/runs/averages/trunk_8_5k_avg.ckpt"),
                      ("training", "steps"): (5000, 10000), ("training", "warmup"): (250, 500),
                      ("data", "root"): ("/workspace/data/corpus_v14", "/workspace/data/corpus_v15"),
                      ("data", "favored"): ("boom", "boom,fevr"), ("data", "p_favored"): (0.2, [0.2, 0.2]),
                      ("wandb", "tags"): (["v3", "trunk", "phase8"], ["v3", "trunk", "phase9"])}
    assert all(set(eighth[block]) == set(ninth[block]) for block in eighth)
    # The sampler reads the two families and their shares from the file as it is.
    kw = data_kwargs(OmegaConf.load(ROOT / "configs" / "patched" / "trunk_9.yaml").data)
    data = WindowBatches(G._corpus(tmp_path), 256, **{"context": 4096, **kw})
    assert (data.favored, data.p_favored) == (("boom", "fevr"), (0.2, 0.2))


def test_the_tenth_phase_is_the_ninth_from_its_final_weights_on_the_corpus_that_adds_the_sources_shared_with_gift_eval():
    ninth, tenth = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                    for f in ("trunk_9", "trunk_10"))
    differ = {(block, k): (ninth[block].get(k), v) for block in tenth for k, v in tenth[block].items()
              if ninth[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_9", "trunk_10"), ("run", "seed"): (7, 8),
                      ("run", "init"): ("/workspace/runs/averages/trunk_8_5k_avg.ckpt",
                                        "/workspace/runs/trunk_9/trunk_9_10000.ckpt"),
                      ("data", "root"): ("/workspace/data/corpus_v15", "/workspace/data/corpus_v16"),
                      ("wandb", "tags"): (["v3", "trunk", "phase9"], ["v3", "trunk", "phase10"])}
    assert all(set(ninth[block]) == set(tenth[block]) for block in ninth)
    # Corpus v16 is v15 and ten subsets of the family, nothing else (the subsets v15 lists without a series are not linked).
    v15, v16 = (json.loads((ROOT / "docs" / "corpus" / f"{v}.manifest.json").read_text()) for v in ("v15", "v16"))
    assert len(set(v16) - set(v15)) == 10 and all(k.startswith("fevr_") for k in set(v16) - set(v15))
    assert all(v16[k] == v15[k] for k in set(v15) & set(v16)) and not any(v15[k]["n_series"] for k in set(v15) - set(v16))


def test_the_precision_of_a_run_is_bfloat16_unless_its_config_says_otherwise():
    cfg = OmegaConf.load(ROOT / "configs" / "patched" / "trunk_4.yaml")
    assert TT.precision(cfg) == "bfloat16" and TT.Trunk(cfg).model.half_pass
    for name in ("tf32", "float32"):
        cfg.training.precision = name
        assert not TT.Trunk(cfg).model.half_pass
    cfg.training.precision = "float16"
    with pytest.raises(ValueError):
        TT.Trunk(cfg)


def test_exact_rows_follow_a_law_without_noise_and_leave_the_other_draws_alone(tmp_path):
    from timessm.corpus import EXACT_CYCLES, exact_series
    rng, steps, horizon = np.random.default_rng(0), 2048, 64
    kinds = set()
    for _ in range(300):
        x, cycle, period = exact_series(rng, steps, horizon)
        assert x.dtype == np.float32 and np.isfinite(x).all() and cycle in EXACT_CYCLES and period in (cycle, 7 * cycle)
        x = x.astype(np.float64)
        second = np.abs(x[:-2 * period] - 2 * x[period:-period] + x[2 * period:])
        off = np.flatnonzero(second > 1e-4 * x.std() + 8 * np.finfo(np.float32).eps * np.abs(x).max())
        # No noise: the law holds everywhere, but across a step of level, which the context shows with
        # a period of what follows it.
        assert not off.size or (off.max() - off.min() < 2 * period and off.max() + 2 < steps - horizon - period)
        assert x.std() > 1e-5 * np.abs(x).max()
        kinds.add((period > cycle, bool(off.size)))
    assert kinds == {(False, False), (True, False), (False, True), (True, True)}
    root = G._corpus(tmp_path)
    args = dict(patch=16, max_horizon=64, p_decimate=0.0, p_full=1.0, names=["hosts_H"], seed=0)
    first = lambda **kw: next(iter(WindowBatches(root, 8, 256, **args, **kw)))
    for a, b in zip(first(), first(p_exact=0.0)):
        torch.testing.assert_close(a, b, equal_nan=True, rtol=0, atol=0)
    x, y, w = first(p_exact=1.0)
    assert torch.isfinite(x).all() and torch.isfinite(y).all() and x.shape == (8, 256)
    assert {round(24 / float(v)) for v in w} <= set(EXACT_CYCLES) and len(set(w.tolist())) <= 2


def test_a_built_item_on_an_exact_base_is_its_law_plus_what_its_covariates_do(tmp_path):
    root = G._corpus(tmp_path)
    args = dict(patch=16, max_horizon=64, p_decimate=0.0, p_full=1.0, names=["hosts_H"], seed=0, p_multi=1.0,
                p_cov_synth=1.0, p_flip=0.0)
    first = lambda **kw: next(iter(WindowBatches(root, 12, 256, **args, **kw)))
    for a, b in zip(first(), first(p_exact_base=0.0)):
        torch.testing.assert_close(a, b, equal_nan=True, rtol=0, atol=0)
    # Covariates that do nothing: the target is the base, a law without noise at the cycle of the subset.
    x, y, w, roles, valid = first(p_exact_base=1.0, p_null=1.0)
    assert (w == 1).all() and (roles[:, 0] == TARGET).all()
    for b in range(len(x)):
        row = torch.cat([x[b, 0], y[b, 0]]).double().numpy()
        row = row[np.isfinite(row)]
        tol = 1e-4 * row.std() + 8 * np.finfo(np.float32).eps * np.abs(row).max()
        assert any((np.abs(row[:-2 * p] - 2 * row[p:-p] + row[2 * p:]) > tol).sum() <= 2 * p < len(row) - 2 * p
                   for p in (24, 168))
    # With covariates that act, it is not its base alone any more.
    x2 = first(p_exact_base=1.0, p_null=0.0)[0]
    assert not torch.equal(torch.nan_to_num(x2[:, 0]), torch.nan_to_num(x[:, 0]))


def test_the_held_out_items_are_the_same_whatever_a_run_builds(tmp_path):
    root = _corpus(tmp_path)
    cfg = _config(tmp_path, root, steps=1)
    model = TT._builder(cfg.model)(cfg)
    new = OmegaConf.merge(cfg, {"data": {"p_blend": 0.3, "p_chain": 0.2, "p_calendar": 0.1, "p_copy": 0.5,
                                         "real_lags": True, "responses": 6, "p_driven": 0.7, "p_gate": 0.5}})
    held = lambda c, **kw: TT.dev_batches(c, model, 3, p_cov_synth=1.0, **kw)
    same = lambda a, b: all(torch.equal(u.nan_to_num(), v.nan_to_num()) for x, y in zip(a, b) for u, v in zip(x, y))
    assert same(held(cfg, **TT.HELD), held(new, **TT.HELD))
    assert not same(held(cfg, same_width=False), held(new, same_width=False))


@pytest.mark.parametrize("frame", ("asinh", "raw"))
def test_a_run_weighs_each_group_by_its_own_loss_and_builds_its_items(tmp_path, monkeypatch, frame):
    root = _corpus(tmp_path)
    cfg = _config(tmp_path, root, steps=6)
    cfg.training.update({"relative": 0.25, "frame": frame})
    cfg.data.update({"p_blend": 0.3, "p_chain": 0.2, "p_calendar": 0.1, "p_copy": 0.5, "real_lags": True,
                     "responses": 6, "p_driven": 0.7})
    state, rows, run = _run(cfg, tmp_path, monkeypatch)
    seen = lambda key: [float(r[key]) for r in rows if r.get(key)]
    assert state["global_step"] == 6 and np.isfinite(seen("train/windows") + seen("train/items") + seen("train/grad")).all()
    assert len(seen("dev_effects/gain")) == 2 and len(seen("dev_built/gain")) == 2


def test_the_eleventh_phase_is_the_tenth_from_its_final_weights_on_the_corpus_that_adds_the_half_step_variants():
    tenth, eleventh = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                       for f in ("trunk_10", "trunk_11"))
    differ = {(block, k): (tenth[block].get(k), v) for block in eleventh for k, v in eleventh[block].items()
              if tenth[block].get(k) != v}
    assert differ == {("run", "name"): ("trunk_10", "trunk_11"), ("run", "seed"): (8, 9),
                      ("run", "init"): ("/workspace/runs/trunk_9/trunk_9_10000.ckpt",
                                        "/workspace/runs/trunk_10/trunk_10_10000.ckpt"),
                      ("data", "root"): ("/workspace/data/corpus_v16", "/workspace/data/corpus_v17"),
                      ("wandb", "tags"): (["v3", "trunk", "phase10"], ["v3", "trunk", "phase11"])}
    assert all(set(tenth[block]) == set(eleventh[block]) for block in tenth)
    # Corpus v17 is v16 and 49 subsets of the family, each the second variant of a source v16 holds, at a step
    # that is not a whole number of the finest step of its tasks (so not the step of one of them).
    v16, v17 = (json.loads((ROOT / "docs" / "corpus" / f"{v}.manifest.json").read_text()) for v in ("v16", "v17"))
    new = set(v17) - set(v16)
    assert len(new) == 49 and not set(v16) - set(v17) and all(v17[k] == v16[k] for k in v16)
    source = lambda k: k.removeprefix("fevr_").rpartition("_")[0]
    assert all(k.startswith("fevr_") for k in new) and {source(k) for k in new} <= {source(k) for k in v16 if k.startswith("fevr_")}
    assert len({source(k) for k in new}) == 49
    # The corpus reads their frequencies: a rate above zero for each, as for every other subset.
    from timessm.corpus import subset_scale
    assert all(subset_scale(k, v17[k]["freq"]) > 0 for k in v17 if v17[k]["n_obs"])


def test_the_deep_trunk_is_the_recipe_of_the_eleventh_phase_on_24_layers_from_random_weights():
    eleventh, deep = (OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "patched" / f"{f}.yaml"))
                      for f in ("trunk_11", "deep_24"))
    differ = {(block, k): (eleventh[block].get(k), v) for block in deep for k, v in deep[block].items()
              if eleventh[block].get(k) != v}
    cond = lambda n, qk, v: {"sites": list(range(n)), "qk": qk, "v": v, "heads": 8, "code": 64, "recall": False,
                             "kind": "causal"}
    assert differ == {("model", "d_model"): (224, 128), ("model", "n_layers"): (8, 24),
                      ("model", "cond"): (cond(8, 112, 224), cond(24, 56, 128)),
                      ("run", "name"): ("trunk_11", "deep_24"), ("run", "seed"): (9, 24),
                      ("run", "init"): ("/workspace/runs/trunk_10/trunk_10_10000.ckpt", None),
                      ("run", "keep_every"): (5000, 10000),
                      ("training", "steps"): (10000, 300000), ("training", "lr"): (2e-4, 5e-4),
                      ("training", "warmup"): (500, 1000), ("training", "decay"): (1.0, 0.2),
                      ("wandb", "tags"): (["v3", "trunk", "phase11"], ["v3", "trunk", "deep"])}
    assert all(set(eleventh[block]) == set(deep[block]) for block in eleventh)
    # The batches are those of the eleventh phase, setting for setting, on the same corpus.
    assert deep["data"] == eleventh["data"]
    cfg = OmegaConf.create(deep)
    assert cfg.run.keep_every % cfg.run.eval_every == 0 != cfg.run.keep_every - cfg.run.eval_every
    model = TT._builder(cfg.model)(cfg)
    assert sum(p.numel() for p in model.parameters()) == 9_935_312 <= cfg.model.max_params
    # Heads of 16, in the trunk and at its read sites: the attention kernel that does not build N x N.
    assert cfg.model.d_model // cfg.model.n_heads == 16 and len(model.cond.read) == 24
    # The rate holds from the end of the warm-up to step 240,000, then falls in a line to the last step.
    rate = lambda s: TT.schedule(s, cfg.training.warmup, cfg.training.steps, cfg.training.schedule, cfg.training.decay)
    assert rate(999) == rate(239_999) == 1.0 > rate(240_001) > rate(299_999) > 0
