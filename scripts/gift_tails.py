"""The steps GIFT-Eval scores, alone, as a reference root for audit_overlap.py: for each named dataset and each of
its frequencies, the end of every series from 8 steps before the first step one of its configs scores (a window of
the audit, 9 values, then holds one scored value at least). Never a root to train on.
    gift_tails.py <GIFT-Eval snapshot> <out root> <dataset> [<dataset> ...]"""
import sys
from pathlib import Path

import datasets
import numpy as np
from timejepa.evaluation import gift

root, out, names = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])
scored = {}
for config in gift.GIFT_CONFIGS:
    if config.split("/")[0] in names:
        path = gift.storage_path(config)
        rows = datasets.load_from_disk(str(root / path)).with_format("numpy")
        steps = gift.num_windows(config, min(np.asarray(r["target"]).shape[-1] for r in rows)) * gift.prediction_length(config)
        scored[path] = max(scored.get(path, 0), steps)
for path, steps in sorted(scored.items()):
    rows = datasets.load_from_disk(str(root / path)).with_format("numpy")
    tails = [np.atleast_2d(np.asarray(r["target"], dtype=np.float32))[:, -(steps + 8):] for r in rows]
    datasets.Dataset.from_dict({"item_id": [str(r["item_id"]) for r in rows], "target": tails}).save_to_disk(str(out / path))
    print(path, "scored steps", steps, "series", sum(len(t) for t in tails), flush=True)
