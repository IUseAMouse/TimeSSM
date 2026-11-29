"""
External sources, fourth batch: sources whose series come in items with a known structure
(a site, a plant, a catchment: its target and what drives it), kept as such.

    python scripts/fetch_sources_d.py --raw /workspace/data/raw_d2 --out /workspace/data/ext_d
    python scripts/fetch_sources_d.py freshretail quito --raw ... --out ...
    python scripts/fetch_sources_d.py --list

The conventions of fetch_sources_b.py (a finished subset is left alone, downloads are whole
or absent and cached under --raw, a source that fails prints FAILED and the others go on),
plus one: every subset is written with its identity file (timessm.sidecar), so that the
series of one item are found again as the variates of a multivariate item, each with its
name, its unit, and its role when the source makes it plain (what one forecasts there, what
is known in advance, what is measured alongside). The collectors live in scripts/collect_*.py,
one file per family of sources, each exporting FETCHERS; their shared tools are in
collect_common.py. Licences, origins and transformations: docs/DATA_d.md.
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_sources_b as fb  # noqa: E402
from collect_common import emit_items  # noqa: E402,F401  (kept importable from here)

FETCHERS, BROKEN = {}, {}
for module in sorted(p.stem for p in Path(__file__).resolve().parent.glob("collect_*.py")):
    if module == "collect_common":
        continue
    try:
        found = importlib.import_module(module).FETCHERS
    except Exception as e:                      # one family that does not load must not hide the others
        BROKEN[module] = repr(e)
        continue
    clash = set(found) & set(FETCHERS)
    if clash:
        raise RuntimeError(f"{module}: collectors named twice: {sorted(clash)}")
    FETCHERS.update(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="*", default=list(FETCHERS))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--list", action="store_true", help="name the collectors and stop")
    a = ap.parse_args()
    for module, error in BROKEN.items():        # said on every run: a build stops on it
        print(f"{module} FAILED: does not load: {error}", flush=True)
    if a.list:
        print("\n".join(f"{name}: {(f.__doc__ or '').strip().splitlines()[0]}" for name, f in FETCHERS.items()))
        return
    if not (a.out and a.raw):
        ap.error("--out and --raw are required")
    fb.RAW, fb.OUT = a.raw, a.out
    a.raw.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.sources:
        try:
            FETCHERS[name](a.raw, a.out)
        except Exception as e:
            print(f"{name} FAILED: {e!r}", flush=True)


if __name__ == "__main__":
    main()
