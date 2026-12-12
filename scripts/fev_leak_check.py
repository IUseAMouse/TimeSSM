"""Does the corpus read a fev-bench dataset at the frequency of one of its tasks? fev-bench counts a dataset as
trained on when it was seen at the frequency of the task; a resampled variant at another frequency is not.
1. By structure: every subset fevr_<source>_<step> of the root (a source may have several, at whole steps and at
   half steps), read by every factor of the sampler (1 and DECIMATION), against the steps of the tasks of its source;
   and the readings that fall on the cadence of a task of another source (those are compared by value, fev_readings.py).
2. With a config: the draws of its sampler (as dry_mix.py hooks them), each draw of a fevr subset with its factor.
    fev_leak_check.py <root> <fev_sources.csv> [<config.yaml> [batches]]"""
import collections, csv, json, re, sys
from fractions import Fraction
from pathlib import Path

from timessm.corpus import DECIMATION

UNIT, MONTHS = {"T": 1, "min": 1, "H": 60, "h": 60, "D": 1440, "W": 10080}, {"M": 1, "ME": 1, "MS": 1, "Q": 3, "QE": 3, "QS": 3, "Y": 12, "YE": 12, "A": 12}


def step(freq):
    n, unit = re.fullmatch(r"(\d+\.\d+|\d*)([A-Za-z]+)(?:-[A-Z]+)?", freq).groups()
    return ("minutes", Fraction(n or 1) * UNIT[unit]) if unit in UNIT else ("months", int(n or 1) * MONTHS[unit])


root = Path(sys.argv[1])
manifest = {k: v for k, v in json.loads((root / "manifest.json").read_text()).items() if k.startswith("fevr_")}
source = {k: k.removeprefix("fevr_").rpartition("_")[0] for k in manifest}
stored = {k: step(v["freq"]) for k, v in manifest.items()}
sources = set(source.values())
tasks = collections.defaultdict(set)                     # source -> steps of its tasks
free = []
for row in csv.DictReader(open(sys.argv[2])):
    known = [s for s in sources if row["dataset"] == s or row["dataset"].startswith(s + "_")]
    (tasks[max(known, key=len)].add(step(row["freq"])) if known else free.append(row["task"]))
every = set().union(*tasks.values())
assert set(tasks) == sources, sorted(sources ^ set(tasks))
bad, meets = [], []
for name, (kind, n) in sorted(stored.items()):
    for k in (1,) + tuple(DECIMATION):
        if (kind, n * k) in tasks[source[name]]:
            bad.append((name, k))
        elif (kind, n * k) in every:
            meets.append((name, k, n * k, kind))
print(f"{len(stored)} resampled subsets of {len(sources)} sources ({sum('.' in v['freq'] for v in manifest.values())} at a half step), "
      f"{sum(len(v) for v in tasks.values())} task steps of their sources, factors {(1,) + tuple(DECIMATION)}")
print(f"readings at the step of a task of the same source: {len(bad)} {bad}")
print(f"readings at the cadence of a task of another source ({len(meets)}): " + ", ".join(f"{n} x{k} = {s} {u}" for n, k, s, u in meets))
print(f"{len(free)} tasks whose source is not in the root: {sorted(free)}")

if len(sys.argv) > 3:
    from omegaconf import OmegaConf
    from timessm.corpus import WindowBatches, data_kwargs, train_subsets
    cfg, n = OmegaConf.load(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1500
    data = WindowBatches(root, cfg.training.batch, max_horizon=cfg.training.max_horizon, patch=cfg.model.patch, seed=int(cfg.run.seed),
                         names=train_subsets(root, multivariate=cfg.data.p_multi > 0, dev_items=cfg.data.train_on_dev_items),
                         **{"context": cfg.model.seq_length, **data_kwargs(cfg.data)})
    seen = collections.Counter()

    def hook(method, name_of):
        inner = getattr(data, method)

        def outer(rng, first, k, *a, **kw):
            seen[name_of(first), int(k)] += 1
            return inner(rng, first, k, *a, **kw)
        setattr(data, method, outer)

    for method in ("_window", "_dated_item", "_tied_item", "_covariate_item"):
        hook(method, lambda s: s.name)
    hook("_item", lambda fam: fam)
    stream = iter(data)
    for _ in range(n):
        next(stream)
    ours = {(name, k): c for (name, k), c in seen.items() if name.startswith("fevr_")}
    wrong = [(name, k) for name, k in ours if (stored[name][0], stored[name][1] * k) in tasks[source[name]]]
    factors = collections.Counter()
    for (name, k), c in ours.items():
        factors[manifest[name]["freq"], k] += c
    print(f"\n{n} batches of {sys.argv[3]}: {sum(seen.values())} draws, {sum(ours.values())} of the resampled family, "
          f"{len({name for name, _ in ours})} of its {len(manifest)} subsets drawn")
    print(f"draws read at the step of a task of their source: {len(wrong)} {wrong}")
    print("draws by stored step and factor: " + ", ".join(f"{f} x{k}: {c}" for (f, k), c in sorted(factors.items())))
    print("factors drawn outside the family: " + str(sorted({k for (name, k) in seen if not name.startswith('fevr_')})))
