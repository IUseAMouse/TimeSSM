"""audit_alignment: the lag between the target of an item and its other channels."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_alignment as A  # noqa: E402
import collect_common as CC  # noqa: E402


def test_a_driver_sits_where_the_target_answers_it_and_two_daily_cycles_are_not_a_link(tmp_path):
    rng = np.random.default_rng(0)
    T = 24 * 120
    day = 5 * np.sin(2 * np.pi * np.arange(T) / 24)

    def item(i):
        rain = np.convolve(rng.normal(size=T + 30), np.ones(6) / 6, mode="same")[:T]
        flow = np.concatenate([np.zeros(3), rain[:-3]]) + 0.1 * rng.normal(size=T)     # answers 3 steps later
        return {"id": f"s{i}", "start": 0, "channels": [
            ("flow", flow + day, "", "target"), ("rain", rain + day, "", "known"),
            ("flow_forecast", flow + day + 0.1 * rng.normal(size=T), "", "known"),
            ("sun", 3 * day + rng.normal(size=T), "", "past")]}                        # shares the daily cycle only

    CC.emit_items(tmp_path, "basin_H", [item(i) for i in range(6)], "H", "test", "CC0-1.0", "x")
    lags = A.subset_lags(tmp_path, "basin_H", "H", np.random.default_rng(0))
    median = lambda name: np.median([lag for lag, _ in lags[name]])
    strength = lambda name: np.median([abs(r) for _, r in lags[name]])
    assert median("rain (known)") == -3 and strength("rain (known)") > 0.8
    assert median("flow_forecast (known)") == 0 and strength("flow_forecast (known)") > 0.9
    assert strength("sun (past)") < 0.2
    # A subset without declared roles has nothing to say.
    CC.emit_items(tmp_path, "plain_H", [{"id": "a", "start": 0, "channels": [
        ("x", rng.normal(size=200), "", ""), ("y", rng.normal(size=200), "", "")]}], "H", "test", "CC0-1.0", "x")
    assert A.subset_lags(tmp_path, "plain_H", "H", np.random.default_rng(0)) == {}
