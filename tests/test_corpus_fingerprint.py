"""
The fingerprint of a corpus tells a rebuild from the original, subset by subset, and does
not depend on when the files were written; several overlap reports add up in a merge.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FP = _load("corpus_fingerprint")
MC = _load("merge_corpus")


def _corpus(root: Path, seed: int = 0, sidecar: bool = True):
    from timessm import sidecar as sc
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, n in (("alpha", 4), ("beta", 3)):
        series = [rng.normal(size=40 + 5 * i).astype(np.float32) for i in range(n)]
        np.save(root / f"{name}.values.npy", np.concatenate(series))
        np.save(root / f"{name}.offsets.npy", np.concatenate([[0], np.cumsum([len(s) for s in series])]))
        manifest[name] = {"subset": name, "freq": "H", "n_series": n, "n_obs": sum(len(s) for s in series)}
        if sidecar and name == "alpha":
            sc.save(root, name, items=["a", "b"], start=[0, 3600], freq=["H", "H"], width=[2, 2],
                    item=[0, 0, 1, 1], channel=[0, 1, 0, 1], shift=[0, 0, 0, 0],
                    name=["x", "y", "x", "y"], unit=["", "", "", ""])
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_same_recipe_same_fingerprint_whenever_written(tmp_path):
    _corpus(tmp_path / "a")
    time.sleep(2.1)                               # an .npz stores the time with 2 s resolution
    _corpus(tmp_path / "b")
    a, b = FP.fingerprint(tmp_path / "a", workers=1), FP.fingerprint(tmp_path / "b", workers=1)
    assert a == b and a["n_subsets"] == 2 and a["n_series"] == 7
    assert a["subsets"]["alpha"]["identity"] and a["subsets"]["beta"]["identity"] is None
    d = FP.compare(a, b)
    assert d == {"missing": [], "new": [], "changed": {}, "identical": 2}


def test_a_changed_subset_is_named_with_its_counts(tmp_path):
    _corpus(tmp_path / "a")
    _corpus(tmp_path / "b")
    values = np.load(tmp_path / "b" / "beta.values.npy")
    np.save(tmp_path / "b" / "beta.values.npy", values[:-3])             # a source that lost points
    m = json.loads((tmp_path / "b" / "manifest.json").read_text())
    m["beta"]["n_obs"] -= 3
    m["gamma"] = dict(m["beta"], subset="gamma")
    for kind in ("values", "offsets"):
        np.save(tmp_path / "b" / f"gamma.{kind}.npy", np.load(tmp_path / "b" / f"beta.{kind}.npy"))
    del m["alpha"]
    (tmp_path / "b" / "manifest.json").write_text(json.dumps(m))
    d = FP.compare(FP.fingerprint(tmp_path / "a", 1), FP.fingerprint(tmp_path / "b", 1))
    assert d["missing"] == ["alpha"] and d["new"] == ["gamma"] and d["identical"] == 0
    assert d["changed"]["beta"]["differs"] == ["values"]
    assert d["changed"]["beta"]["n_obs"][0] - d["changed"]["beta"]["n_obs"][1] == 3


def test_several_overlap_reports_add_up_in_a_merge(tmp_path, monkeypatch):
    _corpus(tmp_path / "src", sidecar=False)
    r1, r2 = tmp_path / "gift.json", tmp_path / "fev.json"
    r1.write_text(json.dumps([{"subset": "alpha", "leaking_series": [0]},
                              {"subset": "beta", "leaking_series": []}]))
    r2.write_text(json.dumps([{"subset": "alpha", "leaking_series": [0, 2]},
                              {"subset": "beta", "leaking_series": [1]}]))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["merge_corpus", "--out", str(out), "--drop", str(r1),
                                      "--drop", str(r2), str(tmp_path / "src")])
    MC.main()
    m = json.loads((out / "manifest.json").read_text())
    assert m["alpha"]["n_series"] == 2 and m["alpha"]["dropped"] == 2
    assert m["beta"]["n_series"] == 2 and m["beta"]["dropped"] == 1
    kept = np.load(out / "alpha.values.npy")
    src = np.load(tmp_path / "src" / "alpha.values.npy")
    off = np.load(tmp_path / "src" / "alpha.offsets.npy")
    assert np.array_equal(kept, np.concatenate([src[off[1]:off[2]], src[off[3]:off[4]]]))
