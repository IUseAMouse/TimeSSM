"""build_synthetic_items: stored synthetic items carry their roles and their causes."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_alignment as A  # noqa: E402
import build_synthetic_items as B  # noqa: E402
from timessm import sidecar  # noqa: E402
from timessm.corpus import load_subsets  # noqa: E402


def test_items_are_written_with_roles_twice_the_same_and_targets_answer_their_drivers(tmp_path, monkeypatch):
    monkeypatch.setitem(B.GRID, "H", (1024, 24 * 40))
    first = B.build(("items", "H", tmp_path / "a", 3))
    again = B.build(("items", "H", tmp_path / "b", 3))
    assert first == again and first["n_items"] == 40 and first["subset"] == "synth_items_H"
    values = lambda d: np.load(tmp_path / d / "synth_items_H.values.npy")
    assert np.array_equal(values("a"), values("b")) and np.isfinite(values("a")).all()
    side = sidecar.load(tmp_path / "a", "synth_items_H")
    assert {"target", "known", "past", "action"} >= set(side["role"]) >= {"target", "known"}
    widths = np.bincount(side["item"])
    assert widths.min() >= 1 and widths.max() <= 32 + 8
    # Read by the corpus as any subset with a sidecar: roles as codes, drivers kept out of the windows.
    s = load_subsets(tmp_path / "a", ["synth_items_H"])["synth_items_H"]
    assert s.synthetic and set(np.unique(s.roles)) <= {0, 1, 2, 3}
    # A driver never follows its target: where they move together, the delay found is zero or
    # behind (a daily cycle left in both can still place a few of them a day ahead).
    lags = A.subset_lags(tmp_path / "a", "synth_items_H", "H", np.random.default_rng(0))
    strong = [lag for name, found in lags.items() if "driver" in name for lag, r in found if abs(r) > 0.5]
    assert strong and np.mean(np.array(strong) <= 0) > 0.7 and np.median(strong) <= 0


def _row(channels, name):
    return next(np.asarray(x, np.float64) for n, x, _, _ in channels if n == name)


def test_every_family_is_written_with_roles_and_twice_the_same(tmp_path, monkeypatch):
    monkeypatch.setitem(B.GRID, "H", (512, 24 * 30))
    for family in B.FAMILIES:
        first, again = B.build((family, "H", tmp_path / "a", 3)), B.build((family, "H", tmp_path / "b", 3))
        name = f"synth_{family}_H"
        assert first == again and first["subset"] == name and first["n_items"] == 30
        values = lambda d: np.load(tmp_path / d / f"{name}.values.npy")
        assert np.array_equal(values("a"), values("b")) and np.isfinite(values("a")).all()
        side = sidecar.load(tmp_path / "a", name)
        roles = [set(side["role"][side["item"] == i]) for i in range(30)]
        assert all("target" in r and r <= {"target", "known", "past", "action"} for r in roles)
        assert load_subsets(tmp_path / "a", [name])[name].synthetic
    # No family takes the name of a kind of the series alone: their subsets would be the same files.
    import build_synthetic_v4 as V4
    import build_synthetic_v8 as V8
    alone = {"template"} | {k for f in B.GRID for k in V8.kinds(f)} | {s[0].name.split("_")[1] for f in B.GRID for s in V4.specs(f)}
    assert "calendar" in alone and not alone & set(B.FAMILIES)
    # Families draw from streams of their own: the first one is the family built before the others existed.
    assert not np.array_equal(np.load(tmp_path / "a" / "synth_mixed_H.values.npy")[:512],
                              np.load(tmp_path / "a" / "synth_graph_H.values.npy")[:512])


def test_mixed_rows_move_together_and_a_node_of_a_graph_follows_its_causes():
    rng = np.random.default_rng(0)
    tied = []
    for _ in range(30):
        rows = np.stack([x for _, x, _, _ in B.mixed(1024, "H", 24.0, rng)])
        r = np.corrcoef(np.diff(rows, axis=1))
        tied.append(np.abs(r[np.triu_indices(len(rows), 1)]).max())
    assert np.median(tied) > 0.3
    # The rows of a graph that have causes are mostly explained by the rows before them.
    explained = []
    for _ in range(30):
        channels = B.graph(1024, "H", 24.0, rng)
        last = np.asarray(channels[-1][1], np.float64)
        assert channels[-1][3] == "target" and channels[0][0] == "root_0"
        others = np.stack([np.asarray(x, np.float64) for _, x, _, _ in channels[:-1]])
        explained.append(max(abs(A.best_lag(last, o, 24)[1]) for o in others if o.std() > 0))
    assert np.median(explained) > 0.3


def test_the_worlds_do_what_their_setting_says():
    rng = np.random.default_rng(1)
    seen, commands = set(), set()
    for _ in range(120):
        world = B.WORLDS[rng.integers(len(B.WORLDS))]
        channels = world(2048, "H", 24.0, rng)
        names = {n for n, _, _, _ in channels}
        roles = {n: r for n, _, _, r in channels}
        # A setting is an action when it follows a plan; under a rule that watches the quantity it is measured
        # alongside (given in advance, the thermostat's heater says where the temperature will be).
        ruled = {B.room: "setpoint" in names, B.tank: "setpoint" in names, B.mover: "goal_x" in names,
                 B.stock: roles.get("deliveries") == "past"}
        setting = {B.room: "heater", B.tank: "valve", B.mover: "push_x", B.stock: "orders", B.queue: "servers"}
        if world in ruled:
            assert roles[setting[world]] == ("past" if ruled[world] else "action")
        if world in setting:
            commands.add((world.__name__, roles[setting[world]]))
        assert all(np.isfinite(np.asarray(x, np.float64)).all() for _, x, _, _ in channels)
        seen.add(world.__name__)
        if world is B.room and "setpoint" in names:        # a thermostat holds the room near what is asked
            gap = np.abs(_row(channels, "inside") - _row(channels, "setpoint"))[200:]
            heat = _row(channels, "heater")
            if 0.05 < heat[200:].mean() < 0.95:             # a heater neither idle nor flat out can hold it
                assert np.median(gap) < 3.0
        if world is B.mover:                                # the object stays between its walls and moves where pushed
            x, push = _row(channels, "position_x"), _row(channels, "push_x")
            moved = np.diff(x)
            if roles.get("goal_x") is None and (push != 0).any():
                assert np.corrcoef(moved, push[1:])[0, 1] > 0
        if world is B.stock:                                # nothing is sold that is not there
            assert (_row(channels, "stock") >= -1e-9).all() and roles["deliveries"] in ("known", "past")
            orders, came = _row(channels, "orders"), _row(channels, "deliveries")
            assert any(np.array_equal(came[d:], orders[:-d]) for d in range(1, 15))     # what is ordered arrives, later
        if world is B.tank:
            assert (_row(channels, "level") >= 0).all() and set(np.unique(_row(channels, "valve") >= 0)) == {True}
        if world is B.queue:
            assert (_row(channels, "waiting") >= 0).all()
    assert seen == {w.__name__ for w in B.WORLDS}
    assert commands == {(w, r) for w in ("room", "tank", "stock", "queue", "mover") for r in ("action", "past")}
    # A series with one huge value does not make a demand no count can be drawn from.
    spike = np.r_[np.zeros(4000), 1.0]
    assert B.swell(spike).max() == np.exp(3.0) and np.isfinite(B.swell(np.ones(8))).all()


def test_counts_sell_nothing_when_closed_more_under_a_promotion_and_prepare_their_feasts():
    rng = np.random.default_rng(2)
    lifts = []
    for _ in range(60):
        channels = B.counts(2048, "D", 7.0, rng)
        names = [n for n, _, _, _ in channels]
        assert all(r == "known" or n.startswith("sales") or n == "weather" for n, _, _, r in channels)
        if "closed" in names:
            closed = _row(channels, "closed") > 0
            assert closed.any() and all(_row(channels, n)[closed].sum() == 0 for n in names if n.startswith("sales"))
        if "promotion_0" in names and "closed" not in names:
            on = _row(channels, "promotion_0") > 0
            if on.any():
                lifts.append(_row(channels, "sales_0")[on].mean() / max(_row(channels, "sales_0")[~on].mean(), 1e-9))
    assert np.median(lifts) > 1.1
    flag = np.zeros(20)
    flag[10] = 1
    np.testing.assert_allclose(B.ahead(flag, 3)[6:12], [0, 0.25, 0.5, 0.75, 1, 0])
