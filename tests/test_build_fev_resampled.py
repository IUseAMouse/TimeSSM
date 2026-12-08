"""build_fev_resampled: the step a source is stored at, and its items, on hand-made rows (no network)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_fev_resampled as B  # noqa: E402
from timessm.corpus import DECIMATION, subset_scale  # noqa: E402


def test_a_source_is_stored_at_a_step_from_which_the_sampler_never_reads_the_step_of_a_task():
    assert B.stored({"h"}) == (2, "2H") and B.stored({"D", "W-SUN", "ME"}) == (2, "2D") and B.stored({"W-FRI"}) == (2, "2W")
    assert B.stored({"15min", "30min", "h"}) == (3, "45T") and B.stored({"5min", "15min", "h"}) == (5, "25T")
    assert B.stored({"h", "D", "W-SUN", "ME"}) == (5, "5H")            # 2, 3 and 4 hours are read at 24 by a block mean
    assert B.stored({"MS", "QE-DEC", "YE-DEC"}) == (5, "5M") and B.stored({"QS-JAN"}) == (2, "6M")
    for freqs in ({"h", "D"}, {"10min", "30min", "D"}, {"5min", "h"}, {"min"}):
        factor, _ = B.stored(freqs)
        steps = {B.step(f)[1] for f in freqs}
        assert not {factor * min(steps) * k for k in (1,) + DECIMATION} & steps
    assert [B.source(n) for n in ("ETT_15T", "uk_covid_nation_1D", "boomlet_619", "fred_md_2025", "epf_np")] == [
        "ETT", "uk_covid_nation", "boomlet_619", "fred_md_2025", "epf_np"]
    assert subset_scale("fevr_m5_2D", "2D") == 24 / 3.5                # the week, as fev-bench reads its daily tasks


def test_an_item_keeps_its_numeric_columns_as_block_means_with_the_roles_its_tasks_give():
    hours = np.arange("2020-01-01T00", "2020-01-01T07", dtype="datetime64[h]")
    row = {"id": "a", "timestamp": hours, "target": np.arange(7.0), "load": np.r_[np.nan, 1.0, np.nan, np.nan, 4.0, 6.0, 8.0],
           "kind": np.array(["x"] * 7)}
    start, channels = B.item(row, "timestamp", {"target": "target", "load": "known", "kind": "known"}, 2)
    assert start == int(hours[1].astype("datetime64[s]").astype(np.int64))            # blocks end on the last step
    assert [(n, r) for n, _, r in channels] == [("target", "target"), ("load", "known")]
    np.testing.assert_array_equal(channels[0][1], [1.5, 3.5, 5.5])
    np.testing.assert_array_equal(channels[1][1], [np.nan, np.nan, 7.0])              # a block that misses a value is missing
    start, channels = B.item(row, "timestamp", {"target": "target"}, 2, until=hours[4])
    assert start == int(hours[1].astype("datetime64[s]").astype(np.int64)) and channels[0][1].tolist() == [1.5, 3.5]
    assert B.item(row, "timestamp", {"target": "target"}, 2, until=hours[0]) == (None, [])

    class Rows(list):
        def with_format(self, _):
            return self

    def task(target, past):
        window = type("Window", (), {"target_columns": [target], "known_dynamic_columns": ["load"], "past_dynamic_columns": past})
        return type("Task", (), {"timestamp_column": "timestamp", "id_column": "id", "iter_windows": lambda self: [window],
                                 "load_full_dataset": lambda self: Rows([{k: row[k] for k in ["id", "timestamp", "load", target] + past}])})()

    row["new"] = np.arange(7.0) * 2
    (one,) = B.items([task("target", ["new"]), task("new", [])], 2)                   # two tasks of one dataset
    assert one["id"] == "a" and {n: r for n, _, _, r in one["channels"]} == {"new": "target", "load": "known", "target": "target"}
    (one,) = B.items([task("target", ["new"])], 2, drop={("a", "new"), ("b", "target")})
    assert [n for n, *_ in one["channels"]] == ["load", "target"]


def test_the_series_an_audit_of_the_native_root_flags_are_named_by_source_item_and_column(tmp_path):
    from timessm import sidecar
    sidecar.save(tmp_path, "fevn_us_consumption_1Q", items=["T1", "T7"], start=[0, 0], freq=["QE-DEC"] * 2, width=[1, 1],
                 item=[0, 1], channel=[0, 0], shift=[0, 0], name=["target"] * 2, unit=[""] * 2, role=["target"] * 2)
    sidecar.save(tmp_path, "fevn_fred_md_2025", items=["a"], start=[0], freq=["MS"], width=[3], item=[0, 0, 0],
                 channel=[0, 1, 2], shift=[0, 0, 0], name=["RPI", "HOUST", "PERMIT"], unit=[""] * 3, role=["target"] * 3)
    report = tmp_path / "report.json"
    report.write_text(json.dumps([
        {"subset": "fevn_us_consumption_1Q", "leaks": {"m4_quarterly": 1}, "leaking_series": [1], "examples": []},
        {"subset": "fevn_fred_md_2025", "leaks": {"m4_monthly": 2}, "leaking_series": [1, 2], "examples": []},
        {"subset": "fevn_m5_1D", "leaks": {}, "leaking_series": [], "examples": []}]))
    assert B.flagged(tmp_path, [report]) == {"us_consumption": {("T7", "target")},
                                              "fred_md_2025": {("a", "HOUST"), ("a", "PERMIT")}}


def test_a_source_of_gift_eval_is_cut_before_the_first_instant_one_of_its_configs_scores(tmp_path):
    import datasets

    def save(name, freq, start, sizes):
        datasets.Dataset.from_dict({"item_id": [str(i) for i in range(len(sizes))], "start": [np.datetime64(start, "s")] * len(sizes),
                                    "freq": [freq] * len(sizes), "target": [np.zeros(n, np.float32) for n in sizes]}
                                   ).save_to_disk(str(tmp_path / name))

    save("hospital", "M", "2000-01-01", [84, 96])                      # a horizon of 12 months, one window: the last year
    save("restaurant", "D", "2020-01-01", [400, 500])                  # 30 days, two windows for a tenth of 400 days
    assert B.gift_tests(tmp_path, "hospital") == ({"M"}, np.datetime64("2006-01-01T00:00:00"))
    assert B.gift_tests(tmp_path, "restaurant") == ({"D"}, np.datetime64("2020-01-01T00:00:00") + np.timedelta64(340, "D"))
    # The step stored is a multiple of the finest step of the tasks, kept off the steps of both benchmarks.
    assert B.stored({"MS"}, {"M"}) == (2, "2M") and B.stored({"D", "W-SUN"}, {"10T", "H", "D", "W"}) == (2, "2D")
    assert B.stored({"5min", "h", "D"}, {"5T", "H", "D"}) == (5, "25T") and B.stored({"h"}, {"30T", "2H"}) == (3, "3H")
