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
"""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

import train_graft as TG
from timessm.conditioned import build_from_config, trunk_weights

KINDS = {"effect, instant": {"p_cov_synth": 1.0, "p_null": 0.0, "p_smooth": 0.0},
         "effect, memory": {"p_cov_synth": 1.0, "p_null": 0.0, "p_smooth": 1.0},
         "no effect": {"p_cov_synth": 1.0, "p_null": 1.0, "p_smooth": 0.5},
         "real items": {"p_cov_synth": 0.0},
         "real, all targets": {"p_cov_synth": 0.0}}
ALL_TARGETS = ("real, all targets",)


def gains(cfg, weights: str = "cond", n: int = 16) -> dict:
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
    held = {kind: TG.dev_batches(OmegaConf.merge(cfg, {"data": data}), model, n)
            for kind, data in KINDS.items()}
    for kind in ALL_TARGETS:        # roles are the 4th tensor of a batch: 0 is TARGET
        held[kind] = [(x, y, w, torch.zeros_like(roles), valid) for x, y, w, roles, valid in held[kind]]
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
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="run directory of train_graft.py")
    ap.add_argument("--weights", choices=("cond", "cond_live"), default="cond")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.run / "config.yaml"), OmegaConf.from_dotlist(a.overrides))
    out = gains(cfg, a.weights, a.batches)
    for kind in KINDS:
        r = out[kind]
        print(f"{kind:18s} " + ("no held-out subset" if r is None else
              f"gain {100 * r['gain']:6.2f} %   with the item {r['with_item']:.4f}   alone {r['alone']:.4f}"
              + (f"   against the published trunk {100 * r['gain_published']:6.2f} %"
                 if "gain_published" in r else "")))
    (a.run / "gain_by_kind.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
