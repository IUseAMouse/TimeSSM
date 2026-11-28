"""
What a perfect reader would gain on the synthetic covariate items, next to what a graft
gains: the ceiling the held-out gain of train_graft.py is to be read against.

    python scripts/graft_ceiling.py --run runs/graft_s1 [data.root=/workspace/data/v11]

A synthetic target is y = b + sum_j e_j, e_j the effect of covariate j (covariate_target).
Over the horizon, the effects of the covariates given in advance are known to a reader that
has worked out their coefficients; those that are a product with the base series are not
(the base is to be forecast). The oracle here is that reader: it takes the known additive
effects out of the history, lets the trunk alone forecast what is left, and adds their
true values back over the horizon. Three losses on the same held-out items, the pinball of
the target in its own frame:

    alone     the trunk alone on y                       (the reference of the gain)
    graft     the conditioned model reading the item
    oracle    the trunk alone on y - known effects, plus the known effects of the horizon

`reached` = (alone - graft) / (alone - oracle): the share of the ceiling the graft takes.
The oracle knows the coefficients exactly, a reader has to estimate them from the context:
the ceiling is a little above what can be done, never below.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import train_graft as TG
from timessm.conditioned import KNOWN, build_from_config, trunk_weights
from timessm.patched import PatchedSSM
from train_patched import pinball

KINDS = {"effect, instant": {"p_cov_synth": 1.0, "p_null": 0.0, "p_smooth": 0.0},
         "effect, memory": {"p_cov_synth": 1.0, "p_null": 0.0, "p_smooth": 1.0}}
ADDITIVE = (0, 1, 2)            # covariate_target: identity, tanh, step (3: product with the base)


def known_effect(record: dict, roles: np.ndarray, length: int, horizon: int):
    """Sum of the additive effects of the rows given in advance, as (context [length],
    right-aligned like the batch, horizon [horizon])."""
    keep = [j for j, kind in enumerate(record["kinds"])
            if kind in ADDITIVE and roles[j + 1] == KNOWN]
    n = record["n_context"]
    total = record["parts"][keep].sum(0) if keep else np.zeros(record["parts"].shape[1])
    ctx = np.zeros(length)
    past = total[:n][-length:]
    ctx[length - len(past):] = past
    ahead = np.zeros(horizon)
    ahead[:len(total) - n] = total[n:n + horizon]
    return ctx, ahead


@torch.no_grad()
def losses(model, batch, records, levels, device, grafted: bool) -> dict:
    """Sums over the items of a batch: pinball alone, with the graft, of the oracle."""
    x, y, w, roles, valid = (v.to(device) for v in batch)
    B, V, L = x.shape
    H = y.shape[2]
    effects = [known_effect(r, roles[b].cpu().numpy(), L, H) for b, r in enumerate(records)]
    e_ctx = torch.tensor(np.stack([e[0] for e in effects]), device=device)
    e_h = torch.tensor(np.stack([e[1] for e in effects]), device=device)
    target_row = x[:, :1]
    rest = (target_row.double() - e_ctx[:, None]).float()         # NaN stays NaN
    one = torch.zeros(B, 1, dtype=torch.long, device=device)
    alone = model.prepare_items(target_row, w, one)
    left = model.prepare_items(rest, w, one)
    y0 = y[:, 0]
    ymask = torch.isfinite(y0)
    target = torch.asinh((torch.where(ymask, y0, torch.zeros_like(y0)).double() - alone.mean)
                         / alone.std).float()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        q_alone = PatchedSSM.forward_normalized(model, alone.z, alone.mask, H, alone.w)
        q_left = PatchedSSM.forward_normalized(model, left.z, left.mask, H, left.w)
    raw = torch.sinh(q_left.float().clamp(-15, 15).double()) * left.std[:, None] + left.mean[:, None]
    q_oracle = torch.asinh((raw + e_h[..., None] - alone.mean[:, None]) / alone.std[:, None]).float()
    out = {"alone": pinball(q_alone.float(), target, ymask, levels).item(),
           "oracle": pinball(q_oracle, target, ymask, levels).item()}
    if grafted:
        out["graft"] = TG.item_losses(model, x, y, w, roles, valid, levels, 0.0)[1].item()
    return out


def ceilings(cfg, n: int = 16, weights: str = "cond") -> dict:
    device = torch.device(cfg.run.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(cfg.run.out) / cfg.run.name
    model = build_from_config(cfg)
    model.load_trunk(trunk_weights(cfg.run.trunk))
    ckpt = run / f"{cfg.run.name}.ckpt"
    grafted = ckpt.exists()
    if grafted:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "trunk" in state:
            raise ValueError("this run trained its trunk: its reference is not the published "
                             "trunk alone, see graft_gain.py")
        model.cond.load_state_dict(state[weights])
    model = model.to(device).eval()
    levels = torch.tensor(model.levels, device=device)
    manifest = json.loads((Path(cfg.data.root) / "manifest.json").read_text())
    names = sorted(s for s in TG.GRAFT_DEV if s in manifest and manifest[s]["n_obs"])
    out = {}
    for kind, data in KINDS.items():
        stream = TG.batches(OmegaConf.merge(cfg, {"data": data}), model, names, seed=10_007,
                            p_flip=0.0)                       # the batches of dev_batches
        stream.record = []
        total, count = {}, 0
        for batch in stream:
            records, stream.record = stream.record, []
            for k, v in losses(model, batch, records, levels, device, grafted).items():
                total[k] = total.get(k, 0.0) + v
            count += 1
            if count >= n:
                break
        row = {k: v / count for k, v in total.items()}
        row["ceiling"] = 1.0 - row["oracle"] / row["alone"]
        if grafted:
            row["gain"] = 1.0 - row["graft"] / row["alone"]
            row["reached"] = (row["alone"] - row["graft"]) / max(row["alone"] - row["oracle"], 1e-12)
        out[kind] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="run directory of train_graft.py")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.run / "config.yaml"), OmegaConf.from_dotlist(a.overrides))
    out = ceilings(cfg, a.batches)
    for kind, r in out.items():
        print(f"{kind:18s} alone {r['alone']:.4f}   oracle {r['oracle']:.4f}   ceiling {100 * r['ceiling']:6.2f} %"
              + (f"   graft {r['graft']:.4f}   gain {100 * r['gain']:6.2f} %   reached {100 * r['reached']:5.1f} %"
                 if "graft" in r else ""))
    (a.run / "ceiling.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
