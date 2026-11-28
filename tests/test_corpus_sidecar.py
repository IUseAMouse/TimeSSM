"""
The sidecar of a converted subset says who each stored series is: its values are the raw
channel of its item from `shift` on, the item carries its start date and frequency, a
channel too short to be stored leaves no row, and a filtered merge keeps the rows of the
series it keeps.
"""

import datetime
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from timessm import sidecar  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BC = _load("build_corpus_v4")
T = 200


def _raw(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, T)).astype(np.float32)
    a[0, :7] = np.nan                         # starts late
    a[1, 20:] = np.nan                        # 20 points, kept
    a[2, 10:] = np.nan                        # 10 points: under MIN_LENGTH, not stored
    b = rng.normal(size=(1, T)).astype(np.float32)
    b[0, -5:] = np.nan
    table = pa.table({
        "item_id": ["station_a", "station_b"],
        "start": pa.array([datetime.datetime(2020, 1, 1), datetime.datetime(2021, 6, 1, 12)],
                          type=pa.timestamp("s")),
        "freq": ["H", "H"],
        "target": [a.tolist(), b.tolist()],
    })
    subset = tmp_path / "raw" / "toy"
    subset.mkdir(parents=True)
    with pa.OSFile(str(subset / "data-00000-of-00001.arrow"), "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    return subset, [a, b]


def test_sidecar_says_who_each_series_is(tmp_path):
    subset, raw = _raw(tmp_path)
    out = tmp_path / "v"
    out.mkdir()
    row = BC.convert_subset((subset, out))
    assert row["n_series"] == 3
    values, offsets = np.load(out / "toy.values.npy"), np.load(out / "toy.offsets.npy")
    side = sidecar.load(out, "toy")
    assert side["items"].tolist() == ["station_a", "station_b"]
    assert side["width"].tolist() == [3, 1] and side["freq"].tolist() == ["H", "H"]
    assert side["start"][0] == int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
    assert side["item"].tolist() == [0, 0, 1] and side["channel"].tolist() == [0, 1, 0]
    assert side["shift"].tolist() == [7, 0, 0]
    for s in range(3):
        stored = values[offsets[s]:offsets[s + 1]]
        source = raw[side["item"][s]][side["channel"][s]]
        assert np.array_equal(stored, source[side["shift"][s]:side["shift"][s] + len(stored)])
    assert sidecar.groups(side) == [[(0, 7), (1, 0)]]          # station_a: two variates stored
    assert sidecar.load(out, "absent") is None


def test_a_filtered_merge_keeps_the_rows_of_the_kept_series(tmp_path):
    MC = _load("merge_corpus")
    subset, _ = _raw(tmp_path)
    src, out = tmp_path / "v", tmp_path / "merged"
    src.mkdir()
    out.mkdir()
    BC.convert_subset((subset, src))
    MC.write_filtered(src, out, "toy", [1])
    side = sidecar.load(out, "toy")
    assert side["item"].tolist() == [0, 1] and side["channel"].tolist() == [0, 0]
    assert side["shift"].tolist() == [7, 0] and side["items"].tolist() == ["station_a", "station_b"]
    assert len(np.load(out / "toy.offsets.npy")) == 3
