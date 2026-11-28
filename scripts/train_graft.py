"""
Train the graft of a ConditionedSSM (timessm.conditioned) on a frozen published trunk.

    python scripts/train_graft.py --config configs/patched/graft.yaml run.name=graft_s1 \
        run.trunk=/workspace/models/timessm-10m/timessm_10m.ckpt

The trunk weights are loaded strictly and frozen; only the graft (`cond.*`) is trained, on
items: synthetic targets driven by covariates (many of them idle) and the corpus' own
multivariate items with random roles. The loss is the pinball of the target rows, on the
horizon and on every context token, in the frames of the trunk.

Every `log_every` steps the loss of the batch is also computed with the covariates hidden
(each target alone: the published model), and every `eval_every` steps the same is done on
fixed batches of held-out subsets: `gain` = 1 - loss with the item / loss alone is what
the graft is worth. A run whose dev gain stays under `run.min_gain` at `run.check_at`
stops: the graft is not learning to read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from timessm.conditioned import TARGET, ConditionedSSM, build_from_config
from timessm.corpus import DEV_MULTI, DEV_SUBSETS, WindowBatches, train_subsets
from timessm.patched import PatchedSSM, next_patch_targets

from train_patched import pinball, schedule


def trunk_weights(path) -> dict:
    """The weights of a published trunk: a checkpoint of train_patched.py (its averaged
    weights) or an exported directory (model.safetensors)."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file
        return load_file(str(path / "model.safetensors"))
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {k[len("model."):]: v for k, v in state.items()}


def item_losses(model: ConditionedSSM, x, y, w, roles, valid, levels, context_loss: float,
                context_skip: int = 2, alone: bool = False):
    """(loss, horizon pinball) of the target rows of a batch of items; x [B, V, L],
    y [B, V, H] raw. `alone`: every row read alone, the published model."""
    B, V, H = y.shape
    item = model.prepare_items(x, w, roles, y, valid)
    targets = ((item.roles == TARGET) & item.valid).reshape(-1, 1)
    yr = y.reshape(B * V, H)
    ymask = torch.isfinite(yr) & targets
    target = torch.asinh((torch.where(ymask, yr, torch.zeros_like(yr)).double() - item.mean)
                         / item.std).float().nan_to_num()
    lam = 0.0 if alone else context_loss
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
        if alone:
            out = PatchedSSM.forward_normalized(model, item.z, item.mask, H, item.w)
        else:
            out = model.read(item, H, return_context=lam > 0)
    q, qc = out if lam > 0 else (out, None)
    horizon = pinball(q.float(), target, ymask, levels)
    loss = horizon
    if qc is not None:
        xr = model._pad(x.reshape(B * V, -1))
        ct, cm = next_patch_targets(xr, item.mask, item.center, item.scale, model.patch,
                                    context_skip)
        loss = loss + lam * pinball(qc[:, :-1].float().flatten(1, 2), ct, cm & targets, levels)
    return loss, horizon


def batches(cfg, model, names, seed: int, **kw) -> WindowBatches:
    d, t = cfg.data, cfg.training
    args = dict(p_decimate=d.p_decimate, p_flip=d.p_flip, p_synth=0.0,
                temperature=d.temperature, groups=d.groups, seed=seed, names=names,
                p_full=d.get("p_full", 0.0), p_multi=1.0,
                max_variates=d.get("max_variates", 16), p_cov_synth=d.get("p_cov_synth", 0.5),
                p_null=d.get("p_null", 0.0), p_smooth=d.get("p_smooth", 0.0),
                flip_targets_only=True)
    args.update(kw)
    return WindowBatches(d.root, t.batch, model.input_length, max_horizon=t.max_horizon,
                         patch=model.patch, **args)


def dev_batches(cfg, model, n: int):
    """Fixed batches of the held-out subsets present in the corpus (no flip, fixed seed)."""
    manifest = json.loads((Path(cfg.data.root) / "manifest.json").read_text())
    names = sorted(s for s in set(DEV_SUBSETS) | set(DEV_MULTI)
                   if s in manifest and manifest[s]["n_obs"])
    if not names:
        return []
    out = []
    for batch in batches(cfg, model, names, seed=10_007, p_flip=0.0):
        out.append(batch)
        if len(out) >= n:
            break
    return out


@torch.no_grad()
def gain(model, held, levels, device) -> dict:
    with_item, alone = 0.0, 0.0
    for batch in held:
        x, y, w, roles, valid = (v.to(device) for v in batch)
        with_item += item_losses(model, x, y, w, roles, valid, levels, 0.0)[1].item()
        alone += item_losses(model, x, y, w, roles, valid, levels, 0.0, alone=True)[1].item()
    n = max(1, len(held))
    return {"with_item": with_item / n, "alone": alone / n,
            "gain": 1.0 - with_item / max(alone, 1e-12)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.config), OmegaConf.from_dotlist(a.overrides))
    torch.manual_seed(cfg.run.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = Path(cfg.run.out) / cfg.run.name
    run.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run / "config.yaml")
    device = torch.device(cfg.run.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    model = build_from_config(cfg)
    model.load_trunk(trunk_weights(cfg.run.trunk))
    model.freeze_trunk()
    model = model.to(device)
    params = model.graft_parameters()
    n_graft, n_all = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
    print(f"{cfg.run.name}: graft {n_graft:,} trainable of {n_all:,} parameters", flush=True)

    t = cfg.training
    decay = [p for p in params if p.dim() >= 2]
    other = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t.weight_decay},
                             {"params": other, "weight_decay": 0.0}], lr=t.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: schedule(s, t.warmup, t.steps, t.get("schedule", "wsd"), t.get("decay", 0.2)))
    ema = {k: v.detach().clone() for k, v in model.cond.state_dict().items()}
    start = 0
    ckpt = run / f"{cfg.run.name}.ckpt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.cond.load_state_dict(state["cond_live"])
        ema = state["cond"]
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["step"]
        print(f"resumed at step {start}", flush=True)

    names = train_subsets(cfg.data.root, multivariate=True)
    data = batches(cfg, model, names, seed=cfg.run.seed + start)
    loader = DataLoader(data, batch_size=None, num_workers=cfg.data.workers,
                        prefetch_factor=4 if cfg.data.workers else None,
                        pin_memory=device.type == "cuda",
                        persistent_workers=cfg.data.workers > 0)
    held = dev_batches(cfg, model, cfg.run.get("dev_batches", 16))
    levels = torch.tensor(model.levels, device=device)
    log = (run / "log.jsonl").open("a")

    def record(row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    t0, running, seen = time.time(), 0.0, 0
    model.eval()                                   # no dropout anywhere; the trunk is frozen
    for step, batch in enumerate(loader, start):
        if step >= t.steps:
            break
        x, y, w, roles, valid = (v.to(device, non_blocking=True) for v in batch)
        loss, _ = item_losses(model, x, y, w, roles, valid, levels, t.context_loss,
                              t.get("context_skip", 2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in model.cond.state_dict().items():
                ema[k].mul_(t.ema).add_(v.detach(), alpha=1 - t.ema) if v.is_floating_point() \
                    else ema[k].copy_(v)
        running += loss.item()
        seen += 1
        if (step + 1) % cfg.run.log_every == 0:
            with torch.no_grad():
                here = item_losses(model, x, y, w, roles, valid, levels, 0.0)[1].item()
                solo = item_losses(model, x, y, w, roles, valid, levels, 0.0, alone=True)[1].item()
            out = [s.out.weight.detach().norm() for s in model.cond["read"].values()]
            record({"step": step + 1, "loss": running / seen, "grad": float(grad),
                    "batch_gain": 1.0 - here / max(solo, 1e-12),
                    "out_norm": [round(float(v), 4) for v in out],
                    "s_per_step": (time.time() - t0) / seen, "lr": sched.get_last_lr()[0]})
            t0, running, seen = time.time(), 0.0, 0
        if (step + 1) % cfg.run.eval_every == 0 or step + 1 == t.steps:
            live = {k: v.detach().clone() for k, v in model.cond.state_dict().items()}
            torch.save({"cond": ema, "cond_live": live, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step + 1,
                        "config": OmegaConf.to_container(cfg, resolve=True)}, ckpt)
            row = {"step": step + 1}
            if held:
                row["dev_live"] = gain(model, held, levels, device)
                model.cond.load_state_dict(ema)
                row["dev"] = gain(model, held, levels, device)
                model.cond.load_state_dict(live)
            record(row)
            check = cfg.run.get("check_at", 0)
            if held and check and step + 1 == check and row["dev"]["gain"] < cfg.run.min_gain:
                record({"step": step + 1, "stopped": f"dev gain {row['dev']['gain']:.4f} under "
                                                     f"{cfg.run.min_gain} at step {check}"})
                break
    log.close()


if __name__ == "__main__":
    main()
