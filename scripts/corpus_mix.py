"""
What a run draws from a corpus: the share of the windows and of the items that goes to each
family, how many times its points are read over the run, and the items by declared role.

    python scripts/corpus_mix.py --config configs/patched/trunk.yaml [data.root=...] --out mix.json

The shares are WindowBatches' own (rate class, real or synthetic, family by points **
temperature, subset; item family by span ** temperature), not a simulation. A pass counts a
draw at the mean length of a window (context, horizon and decimation at their means, cut to
the series): an estimate, good to tell a source read a hundred times from one read a
hundredth of a time.
"""

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from timessm.corpus import DECIMATION, WindowBatches, data_kwargs, declared, family, train_subsets
from timessm.groups import span
from timessm.patched import ACTION, FUTURE_COVARIATE, PAST_COVARIATE, TARGET

ROLES = {TARGET: "target", PAST_COVARIATE: "past", FUTURE_COVARIATE: "known", ACTION: "action"}
PASSES = (0.1, 1.0, 10.0)


def window_points(data) -> float:
    """Mean raw points of a window: context (full with p_full, else log-uniform from a patch),
    horizon (log-uniform from a patch), decimation."""
    log_mean = lambda lo, hi: (hi - lo) / math.log(hi / lo)
    context = data.p_full * data.context + (1 - data.p_full) * log_mean(data.patch, data.context)
    k = 1 - data.p_decimate + data.p_decimate * float(np.mean(DECIMATION))
    return (context + log_mean(data.patch, data.max_horizon)) * k


def window_shares(data) -> dict:
    """Subset -> share of the single windows."""
    share = collections.Counter()
    for rate, p_rate in zip(data.rates, data.rate_p):
        for synthetic, p in ((True, data.p_synth), (False, 1 - data.p_synth)):
            key = (rate, synthetic) if (rate, synthetic) in data.pools else (rate, not synthetic)
            for group, p_group in zip(data.groups[key], data.group_p[key]):
                for s in group:
                    share[s.name] += p_rate * p * p_group / len(group)
    if data.favor:
        real = sum(v for n, v in share.items() if not data.subsets[n].synthetic)
        for n in share:
            share[n] *= 1 if data.subsets[n].synthetic else 1 - sum(extra for extra, _, _ in data.favor)
        for extra, groups, p in data.favor:
            for group, p_group in zip(groups, p):
                for s in group:
                    share[s.name] += real * extra * p_group / len(group)
    return share


def families(data, rows: float, domain: dict) -> dict:
    """Family -> its points, its share of the windows and the passes of `rows` window draws."""
    reach, out = window_points(data), {}
    for name, p in window_shares(data).items():
        s = data.subsets[name]
        f = out.setdefault(family(name), {"domain": domain.get(name, ""), "synthetic": s.synthetic,
                                          "series": 0, "points": 0, "share": 0.0, "read": 0.0})
        f["series"] += len(s.lengths)
        f["points"] += int(s.lengths.sum())
        f["share"] += p
        f["read"] += rows * p * float(data.series_p[name] @ np.minimum(s.lengths, reach))
    for f in out.values():
        f["passes"] = f.pop("read") / f["points"]
    return out


def item_families(data, rows: float, domain: dict) -> dict:
    """Item family -> its items, the roles they declare, its share of the items and the
    passes of `rows` item rows (an item is cut to max_variates rows)."""
    reach, out = window_points(data), {}
    for name, p in zip(data.item_families, data.item_family_p):
        pool = data.item_pools[name]
        width = np.array([len(it) for it in pool])
        length = np.array([span(it)[1] - span(it)[0] for it in pool])
        said = [set(declared(it).tolist()) for it in pool]
        drawn = np.minimum(width, data.max_variates)
        points = sum(int(s.lengths[i]) for it in pool for s, i, _ in it)
        out[name] = {"domain": domain.get(pool[0][0][0].name, ""), "items": len(pool), "series": int(width.sum()),
                     "points": points, "share": float(p), "width": float(np.median(width)),
                     **{role: sum(code in s for s in said) for code, role in ROLES.items()},
                     "passes": rows * p / drawn.mean() * float((drawn * np.minimum(length, reach)).mean()) / points}
    return out


def spread(table: dict) -> dict:
    """Effective number of families in the draw (exp of the entropy of the shares) and the
    share of the stored points by number of passes."""
    share = np.array([f["share"] for f in table.values()])
    points = np.array([f["points"] for f in table.values()], float)
    passes = np.array([f["passes"] for f in table.values()])
    edges = np.digitize(passes, PASSES)
    return {"families": len(table), "effective": float(np.exp(-(share * np.log(share)).sum())),
            "points_by_passes": [float(points[edges == i].sum() / points.sum()) for i in range(len(PASSES) + 1)],
            "passes_quartiles": [float(q) for q in np.quantile(passes, (0.25, 0.5, 0.75))]}


def bare_rows(data, batches: int) -> dict:
    """Of the rows of `batches` drawn batches (single windows, rows of items): the share whose
    context holds no observed point, and less than a patch of them. The sampler turns no window
    down: a series of long holes is drawn by its length, holes included."""
    count = {"windows": np.zeros(3), "items": np.zeros(3)}
    for (x, _, _, *item), _ in zip(data, range(batches)):
        seen = torch.isfinite(x).sum(-1)
        seen = seen[item[1]] if item else seen
        count["items" if item else "windows"] += np.array([seen.numel(), (seen == 0).sum(), (seen < data.patch).sum()])
    return {k: {"rows": int(n), "bare": bare / n, "thin": thin / n} for k, (n, bare, thin) in count.items() if n}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=0, help="batches drawn to count the rows without an observed point")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(a.config), OmegaConf.from_dotlist(a.overrides))
    t, d = cfg.training, cfg.data
    p_multi = d.get("p_multi", 0.0)
    manifest = json.loads((Path(d.root) / "manifest.json").read_text())
    domain = {n: e.get("domain", "") for n, e in manifest.items()}
    data = WindowBatches(d.root, t.batch, max_horizon=t.max_horizon, patch=cfg.model.patch,
                         names=train_subsets(d.root, multivariate=p_multi > 0,
                                             dev_items=d.get("train_on_dev_items", False)),
                         **{"context": cfg.model.seq_length, **data_kwargs(d)})
    data._setup()
    rows = t.steps * t.batch
    report = {"window_points": window_points(data), "rows": rows,
              "windows": families(data, rows * (1 - p_multi), domain),
              "items": item_families(data, rows * p_multi * (1 - d.get("p_cov_synth", 0.5)), domain) if data.item_pools else {}}
    report["spread"] = {k: spread(report[k]) for k in ("windows", "items") if report[k]}
    if a.draws:
        report["bare_rows"] = bare_rows(data, a.draws)
        for kind, r in report["bare_rows"].items():
            print(f"{kind}: {r['rows']} rows drawn, {r['bare']:.2%} without an observed point in the context, "
                  f"{r['thin']:.2%} with less than a patch of them")
    a.out.write_text(json.dumps(report, indent=1))

    for kind in report["spread"]:
        table, s = report[kind], report["spread"][kind]
        print(f"{kind}: {s['families']} families, {s['effective']:.0f} effective; passes quartiles "
              + " / ".join(f"{q:.2g}" for q in s["passes_quartiles"]) + "; stored points read "
              + ", ".join(f"{label} passes: {p:.0%}" for label, p in zip(("< 0.1", "0.1-1", "1-10", "> 10"), s["points_by_passes"])))
        for name, f in sorted(table.items(), key=lambda kv: -kv[1]["points"])[:15]:
            print(f"   {name:36s} {f['points'] / 1e9:7.3f} B points  share {f['share']:6.2%}  passes {f['passes']:8.3g}")
    by_domain = collections.defaultdict(collections.Counter)
    for f in report["items"].values():
        row = by_domain[f["domain"] or "(earlier batches)"]
        row.update({"families": 1, "items": f["items"], "share": f["share"],
                    **{f"share_{r}": f["share"] * f[r] / f["items"] for r in ("known", "past", "action")},
                    **{r: f[r] for r in ("known", "past", "action")}})
    print("items by domain: families, items (with a known row, a past row, a setting), share of the item draws (of which known, setting)")
    for name, r in sorted(by_domain.items(), key=lambda kv: -kv[1]["share"]):
        print(f"   {name:22s} {r['families']:4d} {r['items']:8d} ({r['known']:7d} {r['past']:7d} {r['action']:6d})  "
              f"{r['share']:6.2%} ({r['share_known']:6.2%} {r['share_action']:6.2%})")
    total = collections.Counter()
    for r in by_domain.values():
        total.update(r)
    print(f"   all: {total['items']} items; item draws with a known row {total['share_known']:.1%}, "
          f"a past row {total['share_past']:.1%}, a setting {total['share_action']:.1%}")


if __name__ == "__main__":
    main()
