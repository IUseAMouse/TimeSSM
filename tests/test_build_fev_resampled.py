"""build_fev_resampled: the step a source is stored at, and its items, on hand-made rows (no network)."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_fev_resampled as B  # noqa: E402
from timessm.corpus import DECIMATION, block_mean, rate_class, subset_scale  # noqa: E402
from timessm.frequency import parse_frequency  # noqa: E402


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


def test_a_source_is_stored_nearer_its_tasks_at_half_an_odd_number_of_their_finest_step_where_no_reading_lands_on_one():
    half = lambda *a: B.stored(*a, half=True)
    assert half({"h"}) == (Fraction(3, 2), "1.5H") and half({"D", "W-SUN", "ME"}) == (Fraction(3, 2), "1.5D")
    assert half({"W-FRI"}) == (Fraction(3, 2), "1.5W") and half({"min"}) == (Fraction(3, 2), "1.5T")
    assert half({"15min", "30min", "h"}) == (Fraction(3, 2), "22.5T") and half({"30min"}) == (Fraction(3, 2), "45T")
    assert half({"5min", "h"}) == (Fraction(5, 2), "12.5T")            # 7.5 minutes are read at one hour by a mean of 8 blocks
    assert half({"10min", "h", "D"}, {"10T", "H", "D"}) == (Fraction(5, 2), "25T")
    assert half({"10min", "30min", "D"}) is None                       # 15 minutes are read at 30; the whole step, 20, is next
    assert half({"MS"}) is None and half({"QS-JAN", "YE-DEC"}) is None  # half a month is not a step
    for freqs, others in (({"h", "D"}, ()), ({"5min", "15min", "h"}, ()), ({"15min", "h", "D", "W-SUN"}, {"15T", "H", "D", "W"})):
        factor, freq = half(freqs, others)
        steps = {B.step(f)[1] for f in set(freqs) | set(others)}
        assert factor < B.stored(freqs, others)[0] and not {factor * min(steps) * k for k in (1,) + DECIMATION} & steps
        assert B.step(freq)[1] == factor * min(steps)                  # the frequency it is named at is the step it is stored at
    # The corpus reads such a step as it reads a whole one: the cycle of its unit, the rate class of its unit, its dates.
    assert subset_scale("fevr_epf_np_1.5H", "1.5H") == 1.5 and subset_scale("fevr_m5_1.5D", "1.5D") == 24 / (7 / 1.5)
    assert subset_scale("fevr_x_22.5T", "22.5T") == 24 / (1440 / 22.5) and rate_class("22.5T") == "15T"
    assert [rate_class(f) for f in ("1.5T", "1.5H", "1.5D", "1.5W")] == ["5T", "H", "D", "W"]
    assert parse_frequency("2H") == ("H", 2) and type(parse_frequency("2H")[1]) is int and parse_frequency("1.H") is None


def test_a_block_of_a_step_and_a_half_is_the_mean_of_the_steps_it_covers_weighted_by_the_part_it_covers(tmp_path):
    hours = np.arange("2020-01-01T00", "2020-01-01T07", dtype="datetime64[h]")
    row = {"id": "a", "timestamp": hours, "target": np.arange(7.0), "load": np.r_[1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 8.0]}
    start, channels = B.item(row, "timestamp", {"target": "target", "load": "known"}, Fraction(3, 2))
    # 7 hours hold 4 blocks of an hour and a half, which end on the last: the first opens at 1:00.
    assert start == int(hours[1].astype("datetime64[s]").astype(np.int64))
    np.testing.assert_allclose(channels[0][1], [(2 * 1 + 2) / 3, (2 + 2 * 3) / 3, (2 * 4 + 5) / 3, (5 + 2 * 6) / 3])
    np.testing.assert_allclose(channels[1][1], [np.nan, (3 + 2 * 4) / 3, (2 * 5 + 6) / 3, (6 + 2 * 8) / 3])   # hour 1 is missing
    # Two blocks are three whole steps: the sampler's mean of 2 is the mean of 3 hours, of 4 that of 6.
    np.testing.assert_allclose(block_mean(channels[0][1], 2), [2.0, 5.0])
    start, channels = B.item(row, "timestamp", {"target": "target"}, Fraction(3, 2), until=hours[5])
    assert start == int(hours[0].astype("datetime64[s]").astype(np.int64)) and len(channels[0][1]) == 4   # 6 hours, whole
    start, channels = B.item(row, "timestamp", {"target": "target"}, Fraction(3, 2), until=hours[4])
    assert start == int(hours[0].astype("datetime64[s]").astype(np.int64)) + 1800 and len(channels[0][1]) == 3   # opens at 0:30
    assert B.item(row, "timestamp", {"target": "target"}, Fraction(3, 2), until=hours[0]) == (None, [])
    # Written as a subset, it is dated by the corpus a step and a half apart.
    from collect_common import emit_items
    from timessm import sidecar
    from timessm.corpus import Subset
    start, channels = B.item({**row, "timestamp": np.arange("2020-01-01T00", "2020-01-03T00", dtype="datetime64[h]"),
                              "target": np.sin(np.arange(48.0))}, "timestamp", {"target": "target"}, Fraction(3, 2))
    emit_items(tmp_path, "fevr_a_1.5H", [{"id": "a", "start": start, "channels": [(n, x, "", r) for n, x, r in channels]}],
               "1.5H", "fev-bench", "", "")
    subset = Subset(tmp_path, "fevr_a_1.5H", "1.5H")
    subset.clock = sidecar.dates(tmp_path, "fevr_a_1.5H")
    seconds, one = subset.when(0, np.arange(3))
    assert one == 5400 and (seconds == start + 5400 * np.arange(3)).all() and len(subset.series(0)) == 32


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
