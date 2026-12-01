"""
What a built corpus is, in a file small enough to keep in the repository: per subset, its
frequency, its counts and the SHA-256 of its values, of its offsets and of its identity file.

    python scripts/corpus_fingerprint.py write --corpus /workspace/data/corpus --out fingerprint.json
    python scripts/corpus_fingerprint.py compare docs/corpus/fingerprint.json fingerprint.json

The data of a corpus are rebuilt on every new machine (scripts/build_corpus.sh) and are not
kept anywhere. The fingerprint is what stays: `compare` says whether a rebuild is the corpus
a model was trained on, subset by subset, and where it is not (a live source that revised
or extended its data), by how many series and points. It exits 1 when the two differ.

The identity file is hashed array by array: the bytes of an .npz carry the time it was
written.
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SIDE = ".series.npz"


def _file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _identity(path: Path) -> str:
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as side:
        for key in sorted(side.files):
            v = side[key]
            h.update(key.encode() + str(v.dtype).encode() + str(v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def _subset(args) -> tuple:
    root, name = args
    root = Path(root)
    side = root / f"{name}{SIDE}"
    return name, {"values": _file(root / f"{name}.values.npy"),
                  "offsets": _file(root / f"{name}.offsets.npy"),
                  "identity": _identity(side) if side.exists() else None}


def fingerprint(root: Path, workers: int = 8) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    jobs = [(str(root), n) for n in sorted(manifest)]
    if workers <= 1:
        hashes = dict(map(_subset, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            hashes = dict(pool.map(_subset, jobs))
    subsets = {n: {"freq": r.get("freq"), "n_series": int(r["n_series"]), "n_obs": int(r["n_obs"]),
                   **hashes[n]} for n, r in sorted(manifest.items())}
    import pandas
    return {"subsets": subsets, "n_subsets": len(subsets),
            "n_series": sum(r["n_series"] for r in subsets.values()),
            "n_obs": sum(r["n_obs"] for r in subsets.values()),
            "written_with": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pandas.__version__}}


def compare(a: dict, b: dict) -> dict:
    """Subsets only in `a`, only in `b`, and those whose content differs (with the counts)."""
    sa, sb = a["subsets"], b["subsets"]
    keys = ("values", "offsets", "identity")
    changed = {n: {"n_series": [sa[n]["n_series"], sb[n]["n_series"]],
                   "n_obs": [sa[n]["n_obs"], sb[n]["n_obs"]],
                   "differs": [k for k in keys if sa[n].get(k) != sb[n].get(k)]}
               for n in sorted(set(sa) & set(sb)) if any(sa[n].get(k) != sb[n].get(k) for k in keys)}
    return {"missing": sorted(set(sa) - set(sb)), "new": sorted(set(sb) - set(sa)),
            "changed": changed, "identical": len(set(sa) & set(sb)) - len(changed)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--corpus", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("compare")
    c.add_argument("expected", type=Path)
    c.add_argument("built", type=Path)
    a = ap.parse_args()
    if a.command == "write":
        fp = fingerprint(a.corpus, a.workers)
        a.out.write_text(json.dumps(fp, indent=1))
        print(f"{fp['n_subsets']} subsets, {fp['n_series']:,} series, {fp['n_obs'] / 1e9:.3f} B points")
        return
    expected, built = json.loads(a.expected.read_text()), json.loads(a.built.read_text())
    d = compare(expected, built)
    print(f"{d['identical']} subsets identical, {len(d['changed'])} changed, "
          f"{len(d['missing'])} missing, {len(d['new'])} new; points {expected['n_obs']:,} -> {built['n_obs']:,}")
    for n in d["missing"]:
        print(f"  missing  {n}")
    for n in d["new"]:
        print(f"  new      {n}")
    for n, r in d["changed"].items():
        print(f"  changed  {n}: series {r['n_series'][0]:,} -> {r['n_series'][1]:,}, "
              f"points {r['n_obs'][0]:,} -> {r['n_obs'][1]:,} ({', '.join(r['differs'])})")
    sys.exit(1 if d["missing"] or d["new"] or d["changed"] else 0)


if __name__ == "__main__":
    main()
