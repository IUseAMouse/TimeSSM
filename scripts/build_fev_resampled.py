"""
Resampled variants of the fev-bench datasets, as subsets of a corpus.

    python scripts/build_fev_resampled.py <out root> [--tasks <file or URL>] [--before-tests] [--half]
        [--gift <GIFT-Eval snapshot>] [--only source,...] [--native] [--drop <native root> <verified report> ...]

fev-bench counts as leakage any part of a dataset at the frequency of one of its tasks, and
says that a variant resampled at another frequency is not (arXiv 2509.26468, section 4.4). The
sampler of the corpus also reads a stored series by block means of DECIMATION steps, so a
source is stored at the smallest multiple of the finest step of its tasks from which no such
factor lands on the step of one of them (stored). GIFT-Eval exempts no frequency and counts as
leakage what overlaps the windows it scores: the sources it shares with fev-bench (IN_GIFT) are
left out, unless `--gift` gives its snapshot. Each is then stored at a step that keeps off the steps
of its GIFT-Eval configs as well, and cut before the first instant one of them scores (gift_tests).
`--half` stores each source nearer its tasks instead, where the same holds of a step that is half
an odd number of their finest one (1.5 hours for an hourly task): each of its blocks is the mean
of the steps it covers, weighted by how much of each it covers.

Each item keeps its targets and its numeric covariates on one time axis, with the roles its
tasks give them; a block that misses a value is missing, since the mean of what is left of it
would be values of the source as they are. `--before-tests` keeps of each source what
precedes the first test window of its tasks. `--native` writes every source as it is, IN_GIFT
included (cut likewise under `--gift`), for the audit by values against other test sets: never a
root to train on. `--drop`
takes that root and the verified reports of audit_overlap.py on it: a series they flag at any of
the frequencies of its source is left out of the resampled variant.
"""

import argparse
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_common as cc  # noqa: E402
from timessm import sidecar  # noqa: E402
from timessm.corpus import DECIMATION, block_mean  # noqa: E402
from timessm.frequency import parse_frequency  # noqa: E402

FEV_BENCH = "https://raw.githubusercontent.com/autogluon/fev/refs/heads/main/benchmarks/fev_bench/tasks.yaml"
ORIGIN = "https://huggingface.co/datasets/autogluon/fev_datasets"
IN_GIFT = ("ETT", "LOOP_SEATTLE", "M_DENSE", "SZ_TAXI", "bizitobs_l2c", "hierarchical_sales", "hospital",
           "jena_weather", "restaurant", "solar")
GIFT_NAMES = {"ETT": ("ett1", "ett2")}          # the GIFT-Eval datasets of a source, its own name in lower case otherwise
MINUTES = {"T": 1, "H": 60, "D": 1440, "W": 10080}
MONTHS = {"M": 1, "Q": 3, "A": 12}


def source(dataset: str) -> str:
    """ETT_15T -> ETT, uk_covid_nation_1D -> uk_covid_nation, boomlet_619 -> boomlet_619."""
    return re.sub(r"_\d+[A-Za-z]+$", "", dataset)


def step(freq: str) -> tuple:
    """(clock, n): n minutes, or n months for a calendar frequency."""
    unit, n = parse_frequency(freq)
    return ("months", n * MONTHS[unit]) if unit in MONTHS else ("minutes", n * MINUTES[unit])


def stored(freqs, others=(), half: bool = False):
    """(factor, frequency) a source whose tasks are noted at `freqs` is stored at: the smallest
    multiple of their finest step from which neither itself nor a block mean of the sampler
    lands on the step of a task, nor on one of `others` (the frequencies of its GIFT-Eval
    configs). A step in minutes never lands on a calendar month. `half`: the smallest such
    multiple among the halves of odd numbers (3/2, 5/2...), None when the whole one is nearer
    or the step is in months."""
    steps = sorted(step(f) for f in freqs)
    clock, finest = steps[0]
    taken = {n for c, n in steps + [step(f) for f in others] if c == clock}
    free = lambda m: not {m * finest * k for k in (1,) + DECIMATION} & taken
    factor = next(m for m in range(2, 60) if free(m))
    if half:
        factor = None if clock == "months" else next(
            (m for m in (Fraction(i, 2) for i in range(3, 2 * factor, 2)) if free(m)), None)
        if factor is None:
            return None
    n = factor * finest
    if clock == "months":
        return factor, f"{n}M"
    name, size = next(((u, s) for u, s in (("W", 10080), ("D", 1440), ("H", 60))
                       if n >= s and (1 + half) * n % s == 0), ("T", 1))
    return factor, f"{n // size if n % size == 0 else float(n / size)}{name}"


def gift_tests(root: Path, name: str) -> tuple:
    """(frequencies, instant): the frequencies of the GIFT-Eval configs of a source, and the earliest
    instant one of them scores, a config scoring the last windows of its horizon of every series (the
    official split, timejepa.evaluation.gift)."""
    import datasets
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "TimeJEPA" / "src"))
    from timejepa.evaluation import gift

    freqs, scored = set(), []
    for config in gift.GIFT_CONFIGS:
        dataset, freq, _ = config.split("/")
        if dataset not in GIFT_NAMES.get(name, (name.lower(),)):
            continue
        rows = datasets.load_from_disk(str(root / gift.storage_path(config))).with_format("numpy")
        sizes = [np.asarray(r["target"]).shape[-1] for r in rows]
        steps = gift.num_windows(config, min(sizes)) * gift.prediction_length(config)
        clock, n = step(freq)
        scored += [np.datetime64(r["start"], "M" if clock == "months" else "m") + (size - steps) * n
                   for r, size in zip(rows, sizes)]
        freqs.add(freq)
    return freqs, min(scored).astype("datetime64[s]")


def whole_blocks(x: np.ndarray, k: int) -> np.ndarray:
    """block_mean, a block that misses a value being missing."""
    return np.where(np.isfinite(x[len(x) % k:].reshape(-1, k)).all(1), block_mean(x, k), np.nan)


def item(row: dict, stamps: str, roles: dict, factor, until=None) -> tuple:
    """(start, channels) of a row of a fev dataset: its columns of `roles` (name -> role) that
    hold numbers, each as the means of blocks of `factor` steps that end on the last step kept,
    and the second the first block opens on; `until`: the last instant kept. A factor p/q reads
    blocks of p of the steps cut in q, which weights each step by the part of it a block covers."""
    when = np.asarray(row[stamps]).astype("datetime64[s]")
    n = len(when) if until is None else int(np.searchsorted(when, np.datetime64(until, "s"), "right"))
    p, q = Fraction(factor).as_integer_ratio()
    if n * q < p:
        return None, []
    first, part = divmod(n * q % p, q)
    opens = when[first] + ((when[first + 1] - when[first]) * part // q if part else 0)
    return int(opens.astype(np.int64)), [
        (name, whole_blocks(np.repeat(np.asarray(row[name], dtype=np.float32)[:n], q), p), role)
        for name, role in roles.items() if np.asarray(row[name]).dtype.kind in "fiub"]


def flagged(root: Path, reports) -> dict:
    """{source: {(item id, column)}}: the series the verified reports of audit_overlap.py flag in
    the root written with --native."""
    out = {}
    for report in reports:
        for r in json.loads(Path(report).read_text()):
            if r["leaks"]:
                side = sidecar.load(root, r["subset"])
                out.setdefault(source(r["subset"].removeprefix("fevn_")), set()).update(
                    (str(side["items"][side["item"][i]]), str(side["name"][i])) for i in r["leaking_series"])
    return out


def items(tasks, factor, until=None, drop=()):
    """The items of the one dataset `tasks` note, each with every column one of them notes (a
    column that is the target of a task is a target) but those of `drop` (item id, column)."""
    kept = {}
    for task in tasks:
        window = next(iter(task.iter_windows()))
        roles = {c: role for role, columns in (("past", window.past_dynamic_columns),
                                               ("known", window.known_dynamic_columns),
                                               ("target", window.target_columns)) for c in columns}
        for row in task.load_full_dataset().with_format("numpy"):
            start, channels = item(row, task.timestamp_column, roles, factor, until)
            one = kept.setdefault(str(row[task.id_column]), {"start": start, "channels": {}})
            one["channels"].update({name: (x, role) for name, x, role in channels
                                    if name not in one["channels"] or role == "target"})
    return ({"id": key, "start": one["start"],
             "channels": [(n, x, "", r) for n, (x, r) in one["channels"].items() if (key, n) not in drop]}
            for key, one in kept.items())


def main():
    import fev

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--tasks", default=FEV_BENCH)
    ap.add_argument("--before-tests", action="store_true")
    ap.add_argument("--half", action="store_true", help="the nearer step of each source that has one, not its whole one")
    ap.add_argument("--gift", type=Path, help="a GIFT-Eval snapshot: the sources of IN_GIFT are built too")
    ap.add_argument("--only", default="", help="sources to build, joined by commas (all by default)")
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--drop", nargs="+", type=Path, default=[], metavar="PATH",
                    help="the root written with --native, then the verified reports of audit_overlap.py on it")
    a = ap.parse_args()
    drop = flagged(a.drop[0], a.drop[1:]) if a.drop else {}

    by_source = {}
    for task in fev.Benchmark.from_yaml(a.tasks).tasks:
        by_source.setdefault(source(task.dataset_config), []).append(task)
    for name, tasks in by_source.items():
        if (a.only and name not in a.only.split(",")) or (name in IN_GIFT and not (a.native or a.gift)):
            continue
        more, until = gift_tests(a.gift, name) if a.gift and name in IN_GIFT else (set(), None)
        until = None if until is None else until - np.timedelta64(1, "s")
        for task in tasks:
            task.load_full_dataset()               # a task knows its frequency once its data are read
        emit = lambda subset, noted, factor, freq, until=None: cc.done(a.out, subset) or cc.emit_items(
            a.out, subset, items(noted, factor, until, () if a.native else drop.get(name, ())), freq, "fev-bench",
            "see the dataset card of each source", ORIGIN)
        if a.native:
            for dataset in dict.fromkeys(t.dataset_config for t in tasks):
                noted = [t for t in tasks if t.dataset_config == dataset]
                emit(f"fevn_{dataset}", noted, 1, noted[0].freq, until)
            continue
        at = stored({t.freq for t in tasks}, more, a.half)
        if at is None:
            print(f"{name}: no nearer step", flush=True)
            continue
        factor, freq = at
        finest = min(step(t.freq) for t in tasks)
        noted = [t for t in tasks if step(t.freq) == finest]
        if len({t.dataset_config for t in noted}) > 1:
            raise ValueError(f"{name}: several datasets at its finest step")
        if a.before_tests:                         # the earliest of the first cutoffs of its tasks
            cutoff = min(max(np.asarray(r[t.timestamp_column]).ravel()[-1]
                             for r in next(iter(t.iter_windows())).get_input_data()[0].with_format("numpy")) for t in tasks)
            until = cutoff if until is None else min(until, cutoff.astype("datetime64[s]"))
        emit(f"fevr_{name}_{freq}", noted, factor, freq, until)
        if name in drop:
            print(f"fevr_{name}_{freq}: {len(drop[name])} flagged series left out: {sorted(drop[name])}", flush=True)


if __name__ == "__main__":
    main()
