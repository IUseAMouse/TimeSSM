"""
Multivariate items: scripts/build_groups.py finds the variates of raw items back among the
stored series (dropped, ambiguous and constant ones left out), WindowBatches draws aligned
items and synthetic covariate items, the training loss reads them, and the multivariate
dev scores them.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from timessm import sidecar  # noqa: E402
from timessm.corpus import (DEV_MULTI, GATE, LAGS, WindowBatches, blend, calendar,  # noqa: E402
                            compensated_rates, covariate_target, graph,
                            load_subsets, mixed, train_subsets)
from timessm.groups import aligned, load_groups, span  # noqa: E402
from timessm.patched import FUTURE_COVARIATE, PAST_COVARIATE, TARGET, PatchedSSM  # noqa: E402

spec = importlib.util.spec_from_file_location("build_groups", ROOT / "scripts" / "build_groups.py")
BG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BG)

T = 1200


def ramp(c: int, start: int = 0) -> np.ndarray:
    """Variate c of an item: the time index plus 1000 c, so that aligned variates differ by
    a constant and a shift shows."""
    x = (np.arange(T) + 1000.0 * c + 1.0).astype(np.float32)
    x[:start] = np.nan
    return x


def store(corpus: Path, name: str, rows, freq: str, manifest: dict, dropped=0):
    rows = [np.asarray(r, np.float32) for r in rows]
    np.save(corpus / f"{name}.values.npy", np.concatenate(rows))
    np.save(corpus / f"{name}.offsets.npy", np.concatenate([[0], np.cumsum([len(r) for r in rows])]))
    manifest[name] = {"subset": name, "n_obs": int(sum(len(r) for r in rows)), "freq": freq,
                      **({"dropped": dropped} if dropped else {})}


def write_arrow(path: Path, targets):
    path.mkdir(parents=True)
    table = pa.table({"target": [t.tolist() for t in targets]})
    with pa.OSFile(str(path / "data-00000-of-00001.arrow"), "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)


def lotsa_cut(ch):
    obs = np.flatnonzero(np.isfinite(ch))
    return ch[obs[0]:obs[-1] + 1] if len(obs) >= 16 else None


@pytest.fixture
def sources(tmp_path):
    corpus, raw, caches = tmp_path / "v10", tmp_path / "raw", tmp_path / "raw_d"
    for d in (corpus, raw, caches / "isd"):
        d.mkdir(parents=True)
    manifest = {}
    # LOTSA multivariate subset: 4 items of 3 variates, variate 1 starts late; the stored
    # copy lost one series (an overlap removal) and dropped nothing else.
    items = [np.stack([ramp(c, start=40 * c) + 10000 * i for c in range(3)]) for i in range(4)]
    # A fourth variate with 10 points: the corpus builder drops it, not counted as missing.
    items = [np.concatenate([it, np.r_[np.full(T - 10, np.nan), np.arange(10.0)][None]])
             .astype(np.float32) for it in items]
    write_arrow(raw / "multi_h", items)
    rows = [lotsa_cut(ch) for it in items for ch in it[:3]]
    store(corpus, "multi_h", rows[:4] + rows[5:], "H", manifest, dropped=1)
    # A univariate LOTSA subset: skipped.
    write_arrow(raw / "uni_d", [np.arange(100, dtype=np.float32)])
    store(corpus, "uni_d", [np.arange(100, dtype=np.float32)], "D", manifest)
    # ISD caches: 3 stations x 4 channels; station 2's pressure is constant (dropped).
    grids = []
    for st in range(3):
        g = np.stack([ramp(c, start=5 * st) + 50000 * st for c in range(4)])
        if st == 2:
            g[2] = 7.0
        np.save(caches / "isd" / f"st{st}.npy", g)
        grids.append(g)
    for c, name in enumerate(BG.ISD_CHANNELS):
        kept = [lotsa_cut(g[c]) for g in grids if np.nanstd(g[c]) > 0]
        store(corpus, f"isd_{name}_H", kept, "H", manifest)
    # Wind farm: 2 turbines x 4 channels, by index; and the dev farm (kelmarsh).
    for farm in ("penmanshiel", "kelmarsh"):
        for c, ch in enumerate(BG.WIND_CHANNELS):
            store(corpus, f"{farm}_{ch}", [ramp(c) + 70000 * t for t in range(2)], "10T", manifest)
    # A duplicated series in a univariate store: ambiguous, never matched.
    (corpus / "manifest.json").write_text(json.dumps(manifest))
    return corpus, raw, caches, items, grids


def test_build_groups_finds_the_variates(sources, tmp_path):
    corpus, raw, caches, items, grids = sources
    out = tmp_path / "v10m"
    summary = BG.build(corpus, out, raw, caches)
    assert summary["sources"]["multi_h"] == {"variates": 12, "found": 11, "ambiguous": 0,
                                             "items": 4}
    assert summary["sources"]["isd"]["found"] == 11 and summary["sources"]["isd"]["items"] == 3
    assert summary["sources"]["penmanshiel"]["items"] == 2
    assert "uni_d" not in summary["sources"]
    assert (out / "multi_h.values.npy").is_symlink() and (out / "groups.npz").exists()
    subsets = load_subsets(out, json.loads((out / "manifest.json").read_text()))
    groups = load_groups(out, subsets)
    multi = [g for g in groups if g[0][0].name == "multi_h"]
    # Item 1 lost its variate 1 (the removed series): two members, shifts 0 and 80.
    assert [(s.name, shift) for s, _, shift in multi[1]] == [("multi_h", 0), ("multi_h", 80)]
    for it, raw_item in zip(multi, items):
        start, end = span(it)
        got = aligned(it, start, end)
        cs = [shift // 40 for _, _, shift in it]       # variate c starts at 40 c
        np.testing.assert_array_equal(got, raw_item[cs][:, start:end])
    # ISD: members from four subsets on one station axis.
    isd = [g for g in groups if g[0][0].name.startswith("isd")]
    assert sorted(len(g) for g in isd) == [3, 4, 4]


def test_held_out_subsets_drop_their_members(sources, tmp_path):
    corpus, raw, caches, _, _ = sources
    out = tmp_path / "v10m"
    BG.build(corpus, out, raw, caches)
    names = train_subsets(out, multivariate=True)
    assert not set(names) & set(DEV_MULTI) and "kelmarsh_power" in train_subsets(out)
    groups = load_groups(out, load_subsets(out, names))
    assert not any(m[0].name.startswith("kelmarsh") for g in groups for m in g)


def test_wrong_cut_rule_is_refused(sources, tmp_path):
    corpus, raw, caches, items, _ = sources
    manifest = json.loads((corpus / "manifest.json").read_text())
    store(corpus, "multi_h", [ch[::-1] for it in items for ch in it], "H", manifest)
    (corpus / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="cut rule"):
        BG.build(corpus, tmp_path / "bad", raw, None)


def test_ambiguous_series_match_nothing(tmp_path):
    manifest = {}
    store(tmp_path, "dup", [np.arange(50.0), np.arange(50.0), np.arange(60.0)], "H", manifest)
    index = BG.Index(tmp_path, ["dup"])
    assert index.find(np.arange(50.0, dtype=np.float32)) is None
    assert index.is_ambiguous(np.arange(50.0, dtype=np.float32))
    tail = np.full(10, np.nan)
    grid = np.stack([np.r_[np.arange(50.0), tail], np.r_[np.arange(50.0) + 7, tail],
                     np.arange(60.0)]).astype(np.float32)
    found, stats = BG.match_items([grid], index)
    assert stats == {"variates": 3, "found": 1, "ambiguous": 1, "items": 0}
    assert index.find(np.r_[np.nan, np.arange(60.0)].astype(np.float32)) == ("dup", 2, 1)


@pytest.fixture
def v10m(sources, tmp_path):
    corpus, raw, caches, _, _ = sources
    out = tmp_path / "v10m"
    BG.build(corpus, out, raw, caches)
    return out


def multi_batches(root, n=12, **kw):
    kw = {"p_decimate": 0.0, "p_flip": 0.0, "p_multi": 1.0, "p_cov_synth": 0.0, **kw}
    it = iter(WindowBatches(root, 16, 256, max_horizon=64, patch=16, groups=2, **kw))
    return [next(it) for _ in range(n)]


@pytest.mark.parametrize("kw", [{}, {"p_decimate": 1.0}, {"p_flip": 1.0}])
def test_items_are_aligned(v10m, kw):
    for x, y, w, roles, valid in multi_batches(v10m, **kw):
        B, V, L = x.shape
        assert B * V <= 16 and y.shape[:2] == (B, V) and roles.shape == valid.shape == (B, V)
        for b in range(B):
            assert (roles[b][valid[b]] == TARGET).any()
            full = torch.cat([x[b], y[b]], 1)
            rows = [r for r in range(V) if valid[b, r]]
            ref = full[rows[0]]
            for r in rows[1:]:
                d = (full[r] - ref)[torch.isfinite(full[r] - ref)]
                assert len(d) and torch.allclose(d, d[0].expand_as(d)), "variates shifted"
            if kw.get("p_flip"):
                assert torch.nan_to_num(full[rows]).max() <= 0
            if not kw:
                fx, fy = x[b, rows[0]], y[b, rows[0]]
                fx, fy = fx[torch.isfinite(fx)], fy[torch.isfinite(fy)]
                assert fy[0] == fx[-1] + 1


def test_a_batch_of_one_width_cuts_and_pads_nothing(v10m):
    # The items of the corpus are 2, 3 and 4 wide. By default a batch takes the width of its first
    # family's widest item and the others are padded to it or cut.
    assert any(not valid.all() for *_, valid in multi_batches(v10m, n=40))
    widths = set()
    for x, y, w, roles, valid in multi_batches(v10m, n=40, same_width=True):
        B, V, L = x.shape
        assert valid.all() and B == 16 // V and y.shape[:2] == roles.shape == (B, V)
        widths.add(V)
    assert widths == {2, 3, 4}
    # Wider than max_variates: the one cut left. A class of several widths is padded to its widest item drawn.
    assert {x.shape[1] for x, *_ in multi_batches(v10m, n=40, same_width=True, max_variates=3)} == {2, 3}
    data = WindowBatches(v10m, 16, 256, max_horizon=64, patch=16, p_multi=1.0, p_cov_synth=0.0, same_width=True)
    data._setup()
    data.width_bounds, data.item_class = np.array([4]), {f: np.zeros(len(pool), int) for f, pool in data.item_pools.items()}
    rng = np.random.default_rng(0)
    shapes = [data._multi_batch(rng, 32)[4] for _ in range(40)]
    assert {3, 4} <= {v.shape[1] for v in shapes} <= {2, 3, 4} and all(v.any(0).all() and v[:, 0].all() for v in shapes)
    # The families of a class are drawn by their share of its items: the stream of items is the default one.
    long = WindowBatches(v10m, 16, 256, max_horizon=64, patch=16, p_multi=1.0, p_cov_synth=0.0, same_width=True,
                         long_contexts=(512,), p_long=1.0, p_decimate=0.0)
    for x, y, w, roles, valid in (b for b, _ in zip(long, range(10))):
        assert x.shape[2] == 512 and valid.all() and torch.isfinite(x[:, 0]).all()


def test_synthetic_covariate_items(v10m):
    for x, y, w, roles, valid in multi_batches(v10m, p_cov_synth=1.0):
        assert 2 <= x.shape[1] <= 5 and valid.all()
        assert (roles[:, 0] == TARGET).all()
        assert set(roles[:, 1:].unique().tolist()) <= {PAST_COVARIATE, FUTURE_COVARIATE}


def test_windows_are_tied_on_the_fly_as_the_stored_synthetic_items_are(v10m):
    for kw, widths in (({"p_mixed": 1.0}, set(range(2, 17))), ({"p_chain": 1.0}, set(range(2, 17))),
                       ({"p_blend": 1.0}, set(range(2, 17)))):
        seen = set()
        for x, y, w, roles, valid in multi_batches(v10m, n=30, p_cov_synth=1.0, **kw):
            B, V, L = x.shape
            assert valid.all() and B == max(1, 16 // V) and (roles == TARGET).any(1).all()
            assert torch.isfinite(x[:, :, -16:]).any(-1).all()
            seen.add(V)
        assert len(seen) > 3 and seen <= widths
    # Shares of the synthetic items: the others are a target and its covariates, as before.
    shapes = [roles for *_, roles, _ in multi_batches(v10m, n=60, p_cov_synth=1.0, p_mixed=0.3, p_chain=0.3)]
    graft = np.mean([bool((r[:, 0] == TARGET).all() and (r[:, 1:] != TARGET).all()) for r in shapes])
    assert 0.2 < graft < 0.7


def test_a_copied_row_is_another_row_up_to_a_gain_and_a_level(v10m):
    def follows(u, v):
        A = np.stack([v, np.ones_like(v)], 1)
        return np.abs(A @ np.linalg.lstsq(A, u, rcond=None)[0] - u).max() <= 1e-4 * (1 + np.abs(u).max())

    def share(p_copy):
        found = []
        for x, y, w, roles, valid in multi_batches(v10m, n=10, p_cov_synth=1.0, p_copy=p_copy):
            for item in torch.cat([x, y], -1).double().numpy():
                item = item[:, np.isfinite(item).all(0)]
                found.append(any(follows(item[i], item[j]) for i in range(len(item)) for j in range(len(item))
                                 if i != j and np.ptp(item[i]) > 0))
        return np.mean(found)

    assert share(1.0) > 0.9 > 0.3 > share(0.0)          # the copy of a row that does not move tells nothing


@pytest.mark.parametrize("family", [mixed, graph, blend])
def test_tied_rows_read_nothing_of_the_horizon_and_are_missing_where_their_own_part_is(family):
    n, n_ctx = 300, 220

    def rows(seed, change):
        rng, draws = np.random.default_rng(seed), np.random.default_rng(seed + 1)
        def series():
            x = np.cumsum(draws.normal(size=n)).astype(np.float32)
            x[:int(draws.integers(0, 40))] = np.nan
            x[n_ctx:] += change
            return x
        return family(n, rng, series, width=5, n_context=n_ctx)

    for seed in range(20):
        a, b = rows(seed, 0.0), rows(seed, 50.0)
        assert [r for *_, r in a] == [r for *_, r in b] and "target" in [r for *_, r in a]
        for (_, x, _, _), (_, z, _, _) in zip(a, b):
            np.testing.assert_array_equal(np.asarray(x)[:n_ctx], np.asarray(z)[:n_ctx])
    # A row is missing where the series it is built on is, and nowhere a source alone is.
    gaps = [np.isnan(np.asarray(x, np.float64)) for seed in range(20) for _, x, _, _ in rows(seed, 0.0)]
    assert any(g.any() for g in gaps) and all(not g[40:].any() for g in gaps)
    # A series of three steps is tied as well: no delay is longer than it.
    for seed in range(40):
        short = family(3, np.random.default_rng(seed), lambda: np.arange(3, dtype=np.float32), width=4, n_context=2)
        assert all(len(x) == 3 for _, x, _, _ in short)


def test_the_targets_of_a_blend_are_read_off_the_rows_shown_beside_them():
    """The rows a blend shows, read at the delays it draws, explain most of a target; those a
    mix of hidden sources happens to show explain little of it."""
    n = 600

    def explained(family, seed):
        rng, draws = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
        rows = family(n, rng, lambda: np.cumsum(draws.normal(size=n)) + 5 * draws.normal(size=n), width=5, n_context=n)
        shown = [np.asarray(x, np.float64) for _, x, _, role in rows if role != "target"]
        A = np.stack([np.ones(n)] + [np.concatenate([np.full(lag, x[0]), x[:n - lag]])
                                     for x in shown for lag in range(len(LAGS))], 1)
        out = []
        for _, y, _, role in rows:
            if role == "target":
                y = np.asarray(y, np.float64)
                out.append(1 - np.var(y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) / np.var(y))
        return out

    read = lambda family: np.mean([r for seed in range(40) for r in explained(family, seed)])
    assert read(blend) > 0.7 > 0.45 > read(mixed)
    roles = [role for seed in range(40) for *_, role in blend(n, np.random.default_rng(seed), lambda: np.zeros(n), width=5)]
    assert 0.2 < np.mean([r == "known" for r in roles]) and "target" in roles and "past" in roles


def test_effects_at_the_delays_real_items_show_and_around_a_level(v10m):
    def drawn(**kw):
        data = WindowBatches(v10m, 16, 256, max_horizon=64, patch=16, groups=2, p_decimate=0.0, p_multi=1.0,
                             p_cov_synth=1.0, **kw)
        data.record = []
        batches = iter(data)
        for _ in range(40):
            next(batches)
        return (np.concatenate([r["lags"] for r in data.record]), np.concatenate([r["kinds"] for r in data.record]))

    lags, kinds = drawn()
    assert (lags == 0).mean() < 0.15 and kinds.max() == 3
    lags, kinds = drawn(real_lags=True, responses=6)
    assert (lags == 0).mean() > 0.5 and lags.max() <= 24 and set(kinds) == set(range(6))
    _, kinds = drawn(p_gate=0.5)
    assert 0.1 < (kinds == GATE).mean() < 0.3          # half of the flags, four covariates in ten
    # Around a level: the effect of a covariate that only rises falls then rises, or stays flat then rises.
    base, cov = np.zeros(200, np.float32) + np.sin(np.arange(200.0)).astype(np.float32), np.arange(200.0)[None]
    shapes = {}
    for seed in range(200):
        parts = []
        _, spec = covariate_target(np.random.default_rng(seed), base, cov, 200, 0, parts=parts, kinds=6)
        if spec[0][0] >= 4 and spec[0][2] != 0:
            steps = np.sign(np.round(np.diff(parts[0]) / abs(spec[0][2]), 9))
            shapes.setdefault(spec[0][0], []).append(tuple(sorted(set(np.abs(steps)))) + (len(set(steps[steps != 0])),))
    assert shapes[4] and all(s[-1] <= 2 for s in shapes[4]) and any(s[-1] == 2 for s in shapes[4])
    assert shapes[5] and all(s[-1] <= 1 for s in shapes[5]) and any(0.0 in s[:-1] and s[-1] == 1 for s in shapes[5])


def test_the_calendar_says_where_an_instant_stands_in_its_day_its_week_and_its_year():
    start = int(np.datetime64("2024-02-28T22:00:00", "s").astype(np.int64))         # a Wednesday of a leap year
    rows = calendar(start + 3600.0 * np.arange(48), 3600)
    np.testing.assert_allclose(rows[:, 0], [22 / 24, (2 + 22 / 24) / 7, (58 + 22 / 24) / 366], rtol=1e-6)
    assert np.flatnonzero(np.diff(rows[0]) < 0).tolist() == [1, 25] and (0 <= rows).all() and (rows < 1).all()
    # A cycle is given when it holds two steps or more: none of the day for a daily series, the year alone for a week.
    assert [len(calendar(start + s * np.arange(9.0), s)) for s in (43200, 86400, 7 * 86400, 91 * 86400, 365 * 86400)] == [3, 2, 1, 1, 0]


def clock_corpus(root):
    """Three hourly series that hold the hours since their item began: two of an item that began on a Monday of
    March (the second 5 hours in), one of an item without a date."""
    monday = int(np.datetime64("2024-03-04T00:00:00", "s").astype(np.int64))
    shifts, n = [0, 5, 0], 900
    values = np.concatenate([np.arange(n) + s for s in shifts]).astype(np.float32)
    np.save(root / "clock_H.values.npy", values)
    np.save(root / "clock_H.offsets.npy", np.arange(4) * n)
    (root / "manifest.json").write_text(json.dumps({"clock_H": {"freq": "H", "n_series": 3, "n_obs": 3 * n}}))
    sidecar.save(root, "clock_H", ["a", "b"], [monday, sidecar.NO_DATE], ["H", "H"], [2, 1], [0, 0, 1], [0, 1, 0], shifts)


@pytest.mark.parametrize("p_decimate", [0.0, 1.0])
def test_a_dated_window_comes_with_the_calendar_of_its_own_dates(tmp_path, p_decimate):
    clock_corpus(tmp_path)
    data = WindowBatches(tmp_path, 32, 128, max_horizon=48, patch=16, names=["clock_H"], p_multi=1.0, p_cov_synth=1.0,
                         p_calendar=1.0, p_decimate=p_decimate, p_flip=0.0, groups=4)
    dated = 0
    for (x, y, w, roles, valid), _ in zip(data, range(20)):
        assert x.shape[1] == 4 and (roles[:, 0] == TARGET).all() and (roles[:, 1:] == FUTURE_COVARIATE).all()
        for b in range(len(x)):
            row, k = torch.cat([x[b], y[b]], -1).double(), float(w[b])
            seen = torch.isfinite(row[0])
            hours = row[0, seen] - (k - 1) / 2                      # the first hour of each block
            cycles = [(hours % 24) / 24, (hours / 24 % 7) / 7][k * 3600 > 43200:]
            assert valid[b].tolist() in ([True, False, False, False], [True] * (len(cycles) + 2) + [False] * (2 - len(cycles)))
            if valid[b, 1]:
                dated += 1
                for got, want in zip(row[1:], cycles):
                    assert torch.allclose(got[seen], want, atol=1e-5)
                assert (row[1 + len(cycles), seen] > 0.17).all() and (row[1 + len(cycles), seen] < 0.29).all()     # March
    assert dated > 20
    with pytest.raises(ValueError, match="shares of the same items"):
        WindowBatches(tmp_path, 32, 128, names=["clock_H"], p_mixed=0.6, p_calendar=0.6)


@pytest.mark.parametrize("p_cov_synth", [0.0, 1.0])
def test_a_dated_batch_gives_each_item_the_calendar_of_its_dates_after_its_own_rows(tmp_path, p_cov_synth):
    clock_corpus(tmp_path)
    kw = dict(max_horizon=48, patch=16, names=["clock_H"], p_multi=1.0, p_cov_synth=p_cov_synth, p_decimate=0.5,
              p_flip=0.0, groups=4)
    data, plain = WindowBatches(tmp_path, 32, 128, p_dated=1.0, **kw), WindowBatches(tmp_path, 32, 128, **kw)
    data.record = [] if p_cov_synth else None
    dated = 0
    for (x, y, w, roles, valid), (x0, _, _, roles0, valid0), _ in zip(data, plain, range(20)):
        V = x.shape[1] - 3
        assert x0.shape[1] in range(2, 6) and (valid0.all() if p_cov_synth else x0.shape[1] == 2)
        assert len(x) == max(1, 32 * 128 // x.shape[2] // (V + 3))             # the calendar counts among the rows of a batch
        built = list(data.record) if p_cov_synth else [None] * len(x)          # the window a built target stands on
        if p_cov_synth:
            data.record.clear()
        for b, made in enumerate(built):
            row, k = torch.cat([x[b], y[b]], -1).double(), float(w[b])
            assert valid[b, :V].all() and (roles[b, V:][valid[b, V:]] == FUTURE_COVARIATE).all() and TARGET in roles[b, :V]
            hours = row[0].clone()
            if made:
                first = x.shape[2] - made["n_context"]
                hours[first:first + len(made["base"])] = torch.from_numpy(made["base"]).double()
            hours = hours - (k - 1) / 2                                         # the first hour of each block
            seen = torch.isfinite(hours)
            cycles = [(hours % 24) / 24, (hours / 24 % 7) / 7][k * 3600 > 43200:]
            if not valid[b, V]:                                                 # the series of the item without a date
                assert p_cov_synth and not valid[b, V:].any()
                continue
            dated += 1
            assert valid[b, V:].tolist() == [True] * (len(cycles) + 1) + [False] * (2 - len(cycles))
            for got, want in zip(row[V:], cycles):
                assert torch.allclose(got[seen], want[seen], atol=1e-5)
            year = row[V + len(cycles), seen]
            assert (year > 0.17).all() and (year < 0.29).all()                  # March
    assert dated > 40


def test_rates_are_compensated_for_the_items(v10m):
    """With balance_rates, a share of items of some rate classes and the windows drawn by
    rate give back the target class shares; off, the rate draw is untouched."""
    target, item = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 0.0])
    p = compensated_rates(target, item, 0.25)
    np.testing.assert_allclose(0.75 * p + 0.25 * item, target)
    # A class the items overfill is dropped from the rate draw, the others keep their ratio.
    p = compensated_rates(target, item, 0.5)
    np.testing.assert_allclose(p, [5 / 7, 0.0, 2 / 7])
    kw = dict(batch_size=16, context=256, max_horizon=64, p_multi=0.5, p_cov_synth=0.5)
    off, on = WindowBatches(v10m, **kw), WindowBatches(v10m, balance_rates=True, **kw)
    off._setup(), on._setup()
    plain = WindowBatches(v10m, 16, 256, max_horizon=64, names=off.names)
    plain._setup()
    np.testing.assert_array_equal(off.rate_p, plain.rate_p)
    assert on.item_rate_p.sum() == pytest.approx(1.0)
    stream = 0.75 * on.rate_p + 0.25 * on.item_rate_p
    kept = on.rate_p > 0
    np.testing.assert_allclose(stream[kept] / stream[kept].sum(),
                               off.rate_p[kept] / off.rate_p[kept].sum())
    assert (stream[~kept] >= off.rate_p[~kept]).all()


def test_a_flag_that_gates_closes_the_target_or_scales_what_stands_above_its_rest_level():
    base = (np.sin(np.arange(200) / 5) * 3 + 10).astype(np.float32)
    flag = (np.arange(200) % 9 == 0).astype(np.float32)
    closed = set()
    for seed in range(40):
        for shown in (flag, 1 - flag):              # the flag of the event, or of the usual state
            parts = []
            y, ((kind, lag, m),) = covariate_target(np.random.default_rng(seed), base, shown[None], 150, 24,
                                                    parts=parts, p_gate=1.0)
            assert (kind, lag) == (GATE, 0) and (m == 0 or 0.25 <= m <= 3)
            np.testing.assert_allclose(y, np.where(flag == 1, m * base, base), rtol=1e-5)
            np.testing.assert_allclose(parts[0], y - base, atol=1e-5)
            closed.add(m == 0)
    assert closed == {True, False}
    # A base that goes below zero rests at the lowest value of its context.
    low = base - 10
    y, ((_, _, m),) = covariate_target(np.random.default_rng(1), low, flag[None], 150, 24, p_gate=1.0)
    r = low[:150].min()
    np.testing.assert_allclose(y, np.where(flag == 1, r + m * (low - r), low), rtol=1e-5, atol=1e-5)
    # A covariate that is not a flag is never a gate, and a gate comes on top of the sum of the others.
    parts = []
    y, spec = covariate_target(np.random.default_rng(2), base, np.stack([np.arange(200.0), flag]), 150, 24,
                               parts=parts, p_gate=1.0)
    assert [k == GATE for k, _, _ in spec] == [False, True]
    np.testing.assert_allclose(y, np.where(flag == 1, spec[1][2] * (base + parts[0]), base + parts[0]), rtol=1e-4)
    np.testing.assert_allclose(np.sum(parts, axis=0), y - base, atol=1e-4)


def test_a_weight_that_drifts_keeps_its_mean_over_the_context_and_leaves_the_other_draws_alone():
    from timessm.corpus import wander
    base = (np.sin(np.arange(1200) / 5) * 3 + 10).astype(np.float32)
    cov = np.random.default_rng(0).normal(size=(1, 1200)).astype(np.float32)
    spreads = []
    for seed in range(30):
        m = wander(np.random.default_rng(seed), 1200, 1000)
        assert m.shape == (1200,) and (m > 0).all() and abs(m[:1000].mean() - 1) < 1e-9
        spreads.append(np.log(m[:1000]).std())
        fixed, drifting = [], []
        y0, spec0 = covariate_target(np.random.default_rng(seed), base, cov, 1000, 24, parts=fixed)
        y1, spec1 = covariate_target(np.random.default_rng(seed), base, cov, 1000, 24, parts=drifting, p_drift=1.0)
        # The kind, the delay and the weight are drawn as before; the effect is the same one under a weight that moves.
        assert spec0 == spec1
        ratio = drifting[0][np.abs(fixed[0]) > 1e-6] / fixed[0][np.abs(fixed[0]) > 1e-6]
        assert (ratio > 0).all() and ratio.std() > 0.01
        np.testing.assert_allclose(drifting[0], y1 - base, atol=1e-4)
    # From a weight that barely moves over the context to one that changes several fold along it.
    assert min(spreads) < 0.15 and max(spreads) > 0.6
    # Off, nothing more is drawn.
    a = covariate_target(np.random.default_rng(3), base, cov, 1000, 24, p_drift=0.0)[0]
    np.testing.assert_array_equal(a, covariate_target(np.random.default_rng(3), base, cov, 1000, 24)[0])


def test_what_returns_along_a_window_does_so_at_one_period_the_context_shows_three_times():
    from timessm.corpus import recurring, with_returns
    periods = []
    for seed in range(60):
        r = recurring(np.random.default_rng(seed), 1500, 1200)
        assert r.shape == (1500,) and np.isfinite(r).all() and 0 < np.abs(r).max() < 3
        # The period: the smallest shift under which what returns is itself, up to the height of each return.
        rng = np.random.default_rng(seed)
        P = int(np.exp(rng.uniform(np.log(24.0), np.log(400.0))))
        periods.append(P)
        assert 24 <= P <= 400
        half = P // 2
        assert np.corrcoef(r[:-P], r[P:])[0, 1] > 0.5 > np.corrcoef(r[:-half], r[half:])[0, 1]
    assert min(periods) < 40 and max(periods) > 250
    # Under 72 steps of context nothing returns three times: nothing is added.
    assert not recurring(np.random.default_rng(0), 100, 60).any()
    c, t = np.random.default_rng(1).normal(5.0, 2.0, 1200).astype(np.float32), np.zeros(64, np.float32)
    c[10:20] = np.nan
    c2, t2 = with_returns(np.random.default_rng(2), c, t)
    assert c2.dtype == np.float32 and np.isnan(c2[10:20]).all() and np.isfinite(c2[20:]).all()
    added = np.concatenate([c2 - c, t2 - t])
    assert 0.5 * 2.0 * 0.4 < np.nanmax(np.abs(added)) < 6 * 2.2 * 3


def test_covariate_target_is_the_stated_sum():
    base = (np.sin(np.arange(200) / 5) * 3 + 10).astype(np.float32)
    covs = np.stack([np.arange(200.0), (np.arange(200) % 7 == 0).astype(float)]).astype(np.float32)
    y, spec = covariate_target(np.random.default_rng(1), base, covs, 150, 24)
    sd_b = base[:150].std()
    b_hat = (base - base[:150].mean()) / sd_b
    effect = np.zeros(200)
    for c, (kind, lag, a) in zip(covs, spec):
        z = (c - c[:150].mean()) / c[:150].std()
        z = np.concatenate([np.full(lag, z[0]), z[:200 - lag]]) if lag else z
        effect += a * (z, np.tanh(2 * z), (z > 0).astype(float), z * b_hat)[kind]
    np.testing.assert_allclose(y, base + sd_b * effect, rtol=1e-4, atol=1e-3)


def test_multivariate_loss(v10m):
    import train_patched
    torch.manual_seed(0)
    model = PatchedSSM(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4,
                       causal=True, loops=2, variate_layers=(1,), variate_qk=16).train()
    levels = torch.tensor(model.levels)
    t = OmegaConf.create({"loss": "asinh", "context_loss": 1.0, "context_skip": 2})
    x, y, w, roles, valid = multi_batches(v10m, n=1)[0]
    roles[:, :] = TARGET
    roles[:, 1] = PAST_COVARIATE
    loss = train_patched.step_loss(model, x, y, w, levels, t, 16, None, roles, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.var_att["1"].q.weight.grad.abs().sum() > 0
    with torch.no_grad():
        y2 = y.clone()
        y2[:, 1] = y2[:, 1] * 3 + 5              # a past covariate's horizon is never read
        same = train_patched.step_loss(model, x, y2, w, levels, t, 16, None, roles, valid)
        roles[:, 1] = FUTURE_COVARIATE           # a future covariate's horizon is read
        a = train_patched.step_loss(model, x, y, w, levels, t, 16, None, roles, valid)
        b = train_patched.step_loss(model, x, y2, w, levels, t, 16, None, roles, valid)
    assert torch.equal(loss.detach(), same) and not torch.equal(a, b)


def test_dev_multi_score(sources, tmp_path):
    corpus, raw, caches, _, _ = sources
    out = tmp_path / "v10m"
    BG.build(corpus, out, raw, caches)
    import dev_eval
    torch.manual_seed(0)
    model = PatchedSSM(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4,
                       causal=True, loops=2, variate_layers=(1,), variate_qk=16).eval()
    fams = {fam: roles for fam, _, roles, _, _ in dev_eval.dev_items(str(out))}
    assert set(fams) == {"kelmarsh"}
    assert fams["kelmarsh"][0].tolist() == [TARGET, PAST_COVARIATE, PAST_COVARIATE,
                                            FUTURE_COVARIATE]
    score = dev_eval.dev_multi_score(model, str(out))
    assert set(score) == {"joint", "single"}
    assert np.isfinite(score["joint"]["all"]) and np.isfinite(score["single"]["all"])
