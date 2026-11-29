"""
Where the gain of a graft comes from: the held-out gain of train_graft.py, one kind of
item at a time.

    python scripts/graft_gain.py --run runs/graft_s1 [data.root=/workspace/data/v11]

The training log gives one number, the gain over a mix of items (synthetic covariates, some
of them without effect, and the corpus' own items with roles drawn at random). Here the
same held-out subsets are read under each kind alone:

    effect, instant    synthetic covariates that all drive the target, no memory
    effect, memory     the same, the effect smoothed over the past
    no effect          synthetic covariates that are there and do nothing (ideal gain: 0)
    real items         the corpus' own multivariate items, roles drawn at random
    real, all targets  the same items with every row a target (what a benchmark task of
                       several targets and no covariate asks: each row reads the others
                       at the same token, nothing is given in advance)

A graft that reads covariates gains a lot on the first two, nothing on the third; a graft
that learned the generator and not the reading gains there and not on the real items.

The corpus' items drawn at random are mostly pairs with little to say to each other (the
processor and memory loads of a machine). Two held-out subsets with rows that do drive the
others are therefore also read with fixed roles, when the corpus has them:

    beijing, weather given   six pollutants of a station as targets; its temperature,
                             pressure, dew point, rain and wind given over the horizon
    PEMS08, sensor given     the flow at a road sensor as target; its occupancy and speed
                             given over the horizon (never known in practice: a test of
                             reading a row that says almost everything, not a use case)

`--regress` adds, on the same batches, the trunk alone plus the in-context regression of
timessm.regress on the rows given in advance (nothing trained): `regress`, `gain_regress`;
and the same regression on top of the graft, fitted on the errors the graft leaves: `stack`,
`gain_stack`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import train_graft as TG
from timessm import regress as RG
from timessm.conditioned import KNOWN, TARGET, build_from_config, trunk_weights
from train_patched import pinball

KINDS = {"effect, instant": {"p_cov_synth": 1.0, "p_null": 0.0, "p_smooth": 0.0},
         "effect, memory": {"p_cov_synth": 1.0, "p_null": 0.0, "p_smooth": 1.0},
         "no effect": {"p_cov_synth": 1.0, "p_null": 1.0, "p_smooth": 0.5},
         "real items": {"p_cov_synth": 0.0},
         "real, all targets": {"p_cov_synth": 0.0}}
ALL_TARGETS = ("real, all targets",)
# Held-out subsets read with fixed roles: (subset, role of each channel).
T_, K_ = TARGET, KNOWN
FIXED = {"beijing, weather given": ("beijing_air_quality", [T_] * 6 + [K_] * 5),
         "PEMS08, sensor given": ("PEMS08", [T_, K_, K_])}


def fixed_batches(cfg, model, subset: str, roles, n: int):
    """Held-out batches of the items of one subset, every item whole, roles by channel."""
    manifest = json.loads((Path(cfg.data.root) / "manifest.json").read_text())
    if subset not in manifest or not manifest[subset]["n_obs"]:
        return []
    cfg = OmegaConf.merge(cfg, {"data": {"p_cov_synth": 0.0, "max_variates": max(16, len(roles))}})
    out = []
    for x, y, w, _, valid in TG.batches(cfg, model, [subset], seed=10_007, p_flip=0.0,
                                         batch=TG.dev_rows(cfg)):
        if x.shape[1] != len(roles):
            raise ValueError(f"{subset}: items of {x.shape[1]} rows, {len(roles)} roles given")
        out.append((x, y, w, torch.tensor(roles).expand(x.shape[0], -1).clone(), valid))
        if len(out) >= n:
            break
    return out


@torch.no_grad()
def regress_loss(model, batch, levels, device, stacked: bool = False):
    """Horizon pinball of the target rows of a batch (the loss of TG.item_losses) when each
    is the trunk alone plus the regression on the rows of its item given in advance; and the
    share of target rows that got a correction. `stacked`: the regression goes on top of the
    graft instead (the target read with its item, its remaining errors regressed)."""
    x, y, w, roles, valid = (v.to(device) for v in batch)
    B, V, L = x.shape
    H = y.shape[2]
    item = model.prepare_items(x, w, roles, y, valid)
    rows = RG.backtest(model, x.reshape(B * V, L), w.repeat_interleave(V), n=H, flip=False)
    fit, pad, fan = (rows[k].reshape(B, V, *rows[k].shape[1:]) for k in ("fit", "x", "quantiles"))
    mid = fan.shape[-1] // 2
    role, ok = roles.cpu().numpy(), valid.cpu().numpy()
    ahead = y.double().cpu().numpy()
    read = RG.backtest_items(model, x, w, roles, y, valid, H) if stacked else {"fit": fit, "quantiles": fan}
    raw, used, asked = read["quantiles"].copy(), 0, 0
    for b in range(B):
        covs = [(np.concatenate([pad[b, v], ahead[b, v]]), np.concatenate([fit[b, v], fan[b, v, :, mid]]))
                for v in range(V) if ok[b, v] and role[b, v] == KNOWN]
        for v in range(V):
            if not (ok[b, v] and role[b, v] == TARGET):
                continue
            asked += 1
            shift, _ = RG.correction({"x": pad[b, v], "fit": read["fit"][b, v]}, covs, pad.shape[-1], H)
            if shift is not None:
                raw[b, v] += shift[:, None]
                used += 1
    targets = ((item.roles == TARGET) & item.valid).reshape(-1, 1)
    yr = y.reshape(B * V, H)
    ymask = torch.isfinite(yr) & targets
    target = torch.asinh((torch.where(ymask, yr, torch.zeros_like(yr)).double() - item.mean)
                         / item.std).float().nan_to_num()
    q = torch.asinh((torch.tensor(raw.reshape(B * V, H, -1), device=device) - item.mean[:, None])
                    / item.std[:, None]).float()
    return pinball(q, target, ymask, levels).item(), used / max(asked, 1)


def gains(cfg, weights: str = "cond", n: int = 16, regress: bool = False,
          fixed_only: bool = False) -> dict:
    """{kind: {"with_item", "alone", "gain"}} of the run's checkpoint (`cond`: averaged
    weights, `cond_live`: the last iterate)."""
    device = torch.device(cfg.run.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(cfg.run.out) / cfg.run.name
    model = build_from_config(cfg)
    model.load_trunk(trunk_weights(cfg.run.trunk))
    model.freeze_trunk()
    state = torch.load(run / f"{cfg.run.name}.ckpt", map_location="cpu", weights_only=False)
    model = model.to(device).eval()
    levels = torch.tensor(model.levels, device=device)
    held = {} if fixed_only else {kind: TG.dev_batches(OmegaConf.merge(cfg, {"data": data}), model, n)
                                  for kind, data in KINDS.items()}
    for kind in ALL_TARGETS if not fixed_only else ():       # roles: the 4th tensor, 0 is TARGET
        held[kind] = [(x, y, w, torch.zeros_like(roles), valid) for x, y, w, roles, valid in held[kind]]
    for kind, (subset, roles) in FIXED.items():
        held[kind] = fixed_batches(cfg, model, subset, roles, n)
    # A run that trained the trunk as well: its gain is also given against the published
    # trunk alone, measured here before the checkpoint is loaded.
    moved = state.get("trunk_live" if weights == "cond_live" else "trunk")
    published = {kind: TG.gain(model, b, levels, device)["alone"] for kind, b in held.items()
                 if b} if moved is not None else {}
    model.cond.load_state_dict(state[weights])
    if moved is not None:
        model.load_trunk(moved)
    out = {"step": state["step"]}
    for kind, b in held.items():
        out[kind] = TG.gain(model, b, levels, device) if b else None
        if kind in published:
            out[kind]["alone_published"] = published[kind]
            out[kind]["gain_published"] = 1.0 - out[kind]["with_item"] / max(published[kind], 1e-12)
        if regress and b and moved is None:
            got = [regress_loss(model, batch, levels, device) for batch in b]
            out[kind]["regress"] = sum(g[0] for g in got) / len(got)
            out[kind]["corrected"] = sum(g[1] for g in got) / len(got)
            out[kind]["gain_regress"] = 1.0 - out[kind]["regress"] / max(out[kind]["alone"], 1e-12)
            got = [regress_loss(model, batch, levels, device, stacked=True) for batch in b]
            out[kind]["stack"] = sum(g[0] for g in got) / len(got)
            out[kind]["gain_stack"] = 1.0 - out[kind]["stack"] / max(out[kind]["alone"], 1e-12)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="run directory of train_graft.py")
    ap.add_argument("--weights", choices=("cond", "cond_live"), default="cond")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--regress", action="store_true",
                    help="also score the trunk plus the in-context regression (timessm.regress)")
    ap.add_argument("--out", type=Path, default=None, help="JSON (default: <run>/gain_by_kind.json)")
    ap.add_argument("--fixed-only", action="store_true",
                    help="only the held-out subsets read with fixed roles")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.run / "config.yaml"), OmegaConf.from_dotlist(a.overrides))
    out = gains(cfg, a.weights, a.batches, a.regress, a.fixed_only)
    for kind in [k for k in list(KINDS) + list(FIXED) if k in out]:
        r = out[kind]
        print(f"{kind:18s} " + ("no held-out subset" if r is None else
              f"gain {100 * r['gain']:6.2f} %   with the item {r['with_item']:.4f}   alone {r['alone']:.4f}"
              + (f"   against the published trunk {100 * r['gain_published']:6.2f} %"
                 if "gain_published" in r else "")
              + (f"   regression {100 * r['gain_regress']:6.2f} % ({100 * r['corrected']:.0f} % of the "
                 f"targets corrected)   graft then regression {100 * r['gain_stack']:6.2f} %"
                 if "gain_regress" in r else "")))
    (a.out or a.run / "gain_by_kind.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
