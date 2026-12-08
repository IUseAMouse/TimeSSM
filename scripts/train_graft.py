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

`training.trunk_lr` > 0 trains the trunk as well, at that rate (0, the default: frozen). This
is a measurement, not a model to publish: it says what the same reads are worth when the
layers after them may adapt. The checkpoint then carries the trunk too, and the log gives the
gain against the published trunk alone (`gain_published`) next to the gain against the moved one.

With `wandb.project` set and a W&B key on the machine, every row of the log goes to W&B as
well (one W&B run per run directory, resumed after a restart). `--replay` sends the log of
a finished or running run and trains nothing:

    python scripts/train_graft.py --config runs/graft_s1/config.yaml --replay \
        wandb.project=TimeSSM wandb.entity=<entity>
"""

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from timessm.conditioned import (TARGET, ConditionedSSM, build_from_config,
                                 trunk_weights)
from timessm.corpus import DEV_ITEMS, DEV_MULTI, WindowBatches, data_kwargs, train_subsets
from timessm.patched import PatchedSSM, next_patch_targets

from train_patched import cast, decay_groups, pinball, relative_loss, schedule

# Held-out subsets the graft is watched on: those of the corpus' dev sets whose dataset is
# not a task of fev-bench (favorita, fred_md, the GEFCom loads, kdd2022 and m5 are), so that
# the benchmark stays a test.
GRAFT_DEV = ("alibaba_cluster_trace_2018", "LOS_LOOP", "cif_2016_12") + tuple(
    n for n in DEV_MULTI if not n.startswith("kelmarsh")) + DEV_ITEMS


def item_losses(model: ConditionedSSM, x, y, w, roles, valid, levels, context_loss: float,
                context_skip: int = 2, alone: bool = False, relative: Optional[float] = None,
                raw: bool = False):
    """(loss, horizon pinball) of the target rows of a batch of items; x [B, V, L],
    y [B, V, H] raw. `alone`: every row read alone, the published model. `relative`: the loss
    weighs each item by the inverse of its own (relative_loss, that floor; `raw`: on the values
    themselves); the horizon pinball returned stays the pooled one of the asinh frame."""
    B, V, H = y.shape
    item = model.prepare_items(x, w, roles, y, valid)
    targets = ((item.roles == TARGET) & item.valid).reshape(-1, 1)
    yr = y.reshape(B * V, H)
    ymask = torch.isfinite(yr) & targets
    target = torch.asinh((torch.where(ymask, yr, torch.zeros_like(yr)).double() - item.mean)
                         / item.std).float().nan_to_num()
    lam = 0.0 if alone else context_loss
    with cast(model, x):
        if alone:
            out = PatchedSSM.forward_normalized(model, item.z, item.mask, H, item.w)
        else:
            out = model.read(item, H, return_context=lam > 0)
    q, qc = out if lam > 0 else (out, None)
    horizon = pinball(q.float(), target, ymask, levels)
    context = None
    if qc is not None:
        xr = model._pad(x.reshape(B * V, -1))
        ct, cm = next_patch_targets(xr, item.mask, item.center, item.scale, model.patch,
                                    context_skip)
        context = (qc[:, :-1].float().flatten(1, 2), ct, cm & targets)
    if relative is not None:
        return relative_loss((q.float(), target, ymask), context, lam, levels, B, relative,
                             item.scale if raw else None), horizon
    return horizon if context is None else horizon + lam * pinball(*context, levels), horizon


def batches(cfg, model, names, seed: int, **kw) -> WindowBatches:
    """Batches of items only: the windows of the config's data block are not drawn."""
    args = {**data_kwargs(cfg.data), "p_synth": 0.0, "p_multi": 1.0, "flip_targets_only": True,
            "seed": seed, "names": names, **kw}
    rows = args.pop("batch", cfg.training.batch)
    return WindowBatches(cfg.data.root, rows, max_horizon=cfg.training.max_horizon,
                         patch=model.patch, **{"context": model.input_length, **args})


def dev_rows(cfg) -> int:
    """Rows per held-out batch: `run.dev_batch`, the training batch by default. The items
    drawn depend on it: runs to be compared on the same held-out items share it."""
    return int(cfg.run.get("dev_batch", None) or cfg.training.batch)


def dev_batches(cfg, model, n: int, names=GRAFT_DEV, **kw):
    """Fixed batches of the held-out subsets present in the corpus (no flip, fixed seed);
    `kw` sets what the config's data block would (a share of synthetic covariate items)."""
    manifest = json.loads((Path(cfg.data.root) / "manifest.json").read_text())
    names = sorted(s for s in names if s in manifest and manifest[s]["n_obs"])
    if not names:
        return []
    out = []
    for batch in batches(cfg, model, names, seed=10_007, p_flip=0.0, p_declared=1.0, p_long=0.0,
                         batch=dev_rows(cfg), **kw):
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


def flat(row: dict, prefix: str = "") -> dict:
    """{"dev": {"gain": g}, "out_norm": [a, b]} -> {"dev/gain": g, "out_norm/0": a,
    "out_norm/1": b}; what is not a number is left out."""
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}/"))
        elif isinstance(v, (list, tuple)):
            out.update(flat(dict(enumerate(v)), f"{prefix}{k}/"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = v
    return out


def has_wandb_key() -> bool:
    """Whether W&B finds a key on this machine (environment or login file). Asked to W&B itself:
    its login writes the file under the name of its server, which is not the same from one
    version to the next (a run started without its logger because we looked for the old one)."""
    try:
        import wandb
        return bool(wandb.api.api_key)
    except Exception:
        return False


def wandb_id(run: Path) -> str:
    """The W&B id of a run directory, the same after a restart."""
    id_file = run / "wandb_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:12]
    id_file.write_text(run_id)
    return run_id


def wandb_run(cfg, run: Path):
    """The W&B run of a run directory, None when the config names no project or the machine
    holds no key: an unattended run must never wait for a login."""
    if not (cfg.get("wandb") and cfg.wandb.get("project")):
        return None
    if not has_wandb_key():
        print("W&B: no key on this machine (wandb login); the run is logged to log.jsonl only",
              flush=True)
        return None
    import wandb
    return wandb.init(project=cfg.wandb.project, entity=cfg.wandb.get("entity"),
                      name=cfg.run.name, id=wandb_id(run), resume="allow",
                      tags=list(cfg.wandb.get("tags", [])),
                      config=OmegaConf.to_container(cfg, resolve=True))


def replay(cfg, run: Path) -> int:
    """Send the rows of a run's log.jsonl to W&B; the number of rows sent."""
    wb = wandb_run(cfg, run)
    if wb is None:
        return 0
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines() if line]
    for row in rows:
        wb.log(flat(row), step=row["step"])
    wb.finish()
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--replay", action="store_true",
                    help="send the run's log.jsonl to W&B and train nothing")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.config), OmegaConf.from_dotlist(a.overrides))
    run = Path(cfg.run.out) / cfg.run.name
    if a.replay:
        print(f"{replay(cfg, run)} rows sent to W&B", flush=True)
        return
    torch.manual_seed(cfg.run.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    run.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run / "config.yaml")
    device = torch.device(cfg.run.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    t = cfg.training
    trunk_lr = float(t.get("trunk_lr", 0.0))
    model = build_from_config(cfg)
    model.load_trunk(trunk_weights(cfg.run.trunk))
    model.freeze_trunk()
    model = model.to(device)
    params = model.graft_parameters()
    trunk = [p for n, p in model.named_parameters() if not n.startswith("cond.")] if trunk_lr > 0 else []
    for p in trunk:
        p.requires_grad_(True)
    n_graft, n_all = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
    print(f"{cfg.run.name}: graft {n_graft:,} trainable of {n_all:,} parameters"
          + (f", trunk trained at {trunk_lr:g}" if trunk else ""), flush=True)

    def groups(ps, lr):
        return decay_groups(model, ps, t.weight_decay, t.get("decay_rule", "matrices"), lr=lr)
    opt = torch.optim.AdamW(groups(params, t.lr) + (groups(trunk, trunk_lr) if trunk else []), lr=t.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: schedule(s, t.warmup, t.steps, t.get("schedule", "wsd"), t.get("decay", 0.2)))

    def weights():
        """What the run trains: (graft, trunk or None), detached copies."""
        copy = lambda state: {k: v.detach().clone() for k, v in state.items()}
        return copy(model.cond.state_dict()), copy(model.trunk_state()) if trunk else None

    def put(cond, moved):
        model.cond.load_state_dict(cond)
        if moved is not None:
            model.load_state_dict(moved, strict=False)

    levels = torch.tensor(model.levels, device=device)
    held = dev_batches(cfg, model, cfg.run.get("dev_batches", 16))
    # The loss of the published trunk alone, before anything moves: what a trained trunk
    # is compared with.
    published = gain(model, held, levels, device)["alone"] if trunk and held else None
    ema, ema_trunk = weights()
    start = 0
    ckpt = run / f"{cfg.run.name}.ckpt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        put(state["cond_live"], state.get("trunk_live") if trunk else None)
        ema, ema_trunk = state["cond"], state.get("trunk") if trunk else None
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
    log = (run / "log.jsonl").open("a")
    wb = wandb_run(cfg, run)

    def record(row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        if wb is not None:
            wb.log(flat(row), step=row["step"])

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
        if trunk:
            torch.nn.utils.clip_grad_norm_(trunk, 1.0)      # its own budget: the graft keeps its steps
        opt.step()
        sched.step()
        with torch.no_grad():
            for mean, now in ((ema, model.cond.state_dict()),
                              (ema_trunk, model.trunk_state() if trunk else {})):
                for k, v in now.items():
                    mean[k].mul_(t.ema).add_(v.detach(), alpha=1 - t.ema) if v.is_floating_point() \
                        else mean[k].copy_(v)
        running += loss.item()
        seen += 1
        if (step + 1) % cfg.run.log_every == 0:
            with torch.no_grad():
                here = item_losses(model, x, y, w, roles, valid, levels, 0.0)[1].item()
                solo = item_losses(model, x, y, w, roles, valid, levels, 0.0, alone=True)[1].item()
            sites = list(model.cond["read"].values())
            out = [s.out.weight.detach().norm() for s in sites]
            back = [s.recall.out.weight.detach().norm() for s in sites if s.recall is not None]
            record({"step": step + 1, "loss": running / seen, "grad": float(grad),
                    "batch_gain": 1.0 - here / max(solo, 1e-12),
                    "out_norm": [round(float(v), 4) for v in out],
                    **({"recall_norm": [round(float(v), 4) for v in back]} if back else {}),
                    "s_per_step": (time.time() - t0) / seen, "lr": sched.get_last_lr()[0]})
            t0, running, seen = time.time(), 0.0, 0
        if (step + 1) % cfg.run.eval_every == 0 or step + 1 == t.steps:
            live, live_trunk = weights()
            state = {"cond": ema, "cond_live": live, "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "step": step + 1,
                     "config": OmegaConf.to_container(cfg, resolve=True)}
            if trunk:
                state.update(trunk=ema_trunk, trunk_live=live_trunk)
            torch.save(state, ckpt)
            row = {"step": step + 1}
            if held:
                row["dev_live"] = gain(model, held, levels, device)
                put(ema, ema_trunk)
                row["dev"] = gain(model, held, levels, device)
                put(live, live_trunk)
                if published is not None:
                    for key in ("dev_live", "dev"):
                        row[key]["gain_published"] = 1.0 - row[key]["with_item"] / max(published, 1e-12)
            record(row)
            check = cfg.run.get("check_at", 0)
            if held and check and step + 1 == check and row["dev"]["gain"] < cfg.run.min_gain:
                record({"step": step + 1, "stopped": f"dev gain {row['dev']['gain']:.4f} under "
                                                     f"{cfg.run.min_gain} at step {check}"})
                break
    log.close()
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
