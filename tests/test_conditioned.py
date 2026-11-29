"""
ConditionedSSM: a frozen trunk whose target rows read the other rows of their item. Whatever
the weights of the graft: a target alone is the published forecast bit for bit, rows that
are not targets are the trunk run on them alone, rows are exchangeable, padding is never
read, a target's context outputs up to token j ignore every covariate after patch j + 1,
flags enter as they are, and the trunk loads strictly and stays frozen.
"""

import pytest
import torch
from omegaconf import OmegaConf

from timessm.conditioned import (ACTION, KNOWN, ConditionedSSM, build_from_config)
from timessm.patched import PAST_COVARIATE, TARGET, PatchedSSM

ARGS = dict(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4,
            causal=True, loops=2)
GRAFT = dict(sites=(0, 1), read_qk=16, read_v=16, d_code=8)
ROLES = torch.tensor([TARGET, PAST_COVARIATE, KNOWN])


def grafted(seed=0, **kw):
    """A graft whose weights are far from their zero start: what holds here holds trained."""
    torch.manual_seed(seed)
    model = ConditionedSSM(**(ARGS | GRAFT | kw)).eval()
    for site in model.cond["read"].values():
        torch.nn.init.normal_(site.out.weight, std=0.5)
        torch.nn.init.normal_(site.null, std=0.5)
        if site.recall is not None:
            torch.nn.init.normal_(site.recall.out.weight, std=0.5)
            torch.nn.init.normal_(site.recall.null, std=0.5)
    return model


BOTH = pytest.mark.parametrize("recall", [False, True])


def items(B=2, V=3, L=256, n=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(L).float()
    x = (20.0 + 5.0 * torch.sin(2 * torch.pi * t / 24) + torch.randn(B, V, L, generator=g)
         + 3.0 * torch.arange(V)[None, :, None])
    future = torch.randn(B, V, n, generator=g) + 20.0
    return x, future


def context_outputs(model, x, roles, future, n=32):
    item = model.prepare_items(x, None, roles, future)
    q, qc = model.read(item, n, return_context=True)
    B, V = x.shape[:2]
    return q.reshape(B, V, *q.shape[1:]), qc.reshape(B, V, *qc.shape[1:])


@BOTH
@torch.no_grad()
def test_a_target_alone_is_the_published_forecast_bit_for_bit(recall):
    model = grafted(recall=recall)
    trunk = PatchedSSM(**ARGS).eval()
    trunk.load_state_dict(model.trunk_state())
    x, _ = items()
    w = torch.tensor([0.5, 2.0])
    for kw in ({}, {"w": w}):
        published = trunk.forecast(x[:, 0], n=40, **kw)
        assert torch.equal(published["quantiles_denorm"],
                           model.forecast(x[:, 0], n=40, **kw)["quantiles_denorm"])
        alone = model.forecast_items(x[:, :1], n=40, **kw)
        for key in ("quantiles", "quantiles_denorm", "forecast_denorm"):
            assert torch.equal(published[key], alone[key][:, 0]), key


@BOTH
@torch.no_grad()
def test_the_graft_starts_as_the_published_model_and_then_reads(recall):
    x, future = items()
    fresh = ConditionedSSM(**(ARGS | GRAFT), recall=recall).eval()   # zero output weights
    each = torch.stack([fresh.forecast(x[:, v], n=40)["quantiles_denorm"] for v in range(3)], 1)
    torch.testing.assert_close(fresh.forecast_items(x, n=40)["quantiles_denorm"], each,
                               rtol=1e-4, atol=1e-4)
    model = grafted(recall=recall)
    alone = model.forecast(x[:, 0], n=40)["quantiles_denorm"]
    read = model.forecast_items(x, n=40, roles=ROLES, future=future)["quantiles_denorm"]
    assert not torch.allclose(read[:, 0], alone)               # the target reads its covariates
    other = future.clone()
    other[:, 2] += 5.0                                         # the known row's horizon matters
    assert not torch.allclose(
        read[:, 0], model.forecast_items(x, n=40, roles=ROLES, future=other)["quantiles_denorm"][:, 0])


@BOTH
@torch.no_grad()
def test_rows_that_are_not_targets_read_nothing(recall):
    model = grafted(recall=recall)
    x, future = items()
    a = model.forecast_items(x, n=40, roles=ROLES, future=future)["quantiles"]
    y = x.clone()
    y[:, 0] = y[:, 0] * 3 - 7                                  # another target, same covariates
    b = model.forecast_items(y, n=40, roles=ROLES, future=future)["quantiles"]
    torch.testing.assert_close(a[:, 1:], b[:, 1:], rtol=1e-5, atol=1e-5)
    past_alone = model.forecast(x[:, 1], n=40)["quantiles"]
    torch.testing.assert_close(a[:, 1], past_alone, rtol=1e-4, atol=1e-4)


@BOTH
@torch.no_grad()
def test_rows_are_exchangeable_and_padding_is_never_read(recall):
    model = grafted(recall=recall)
    x, future = items()
    perm = torch.tensor([2, 0, 1])
    a = model.forecast_items(x, n=40, roles=ROLES, future=future)["quantiles_denorm"]
    b = model.forecast_items(x[:, perm], n=40, roles=ROLES[perm],
                             future=future[:, perm])["quantiles_denorm"]
    torch.testing.assert_close(a[:, perm], b, rtol=1e-4, atol=1e-4)
    pad = torch.randn(2, 2, 256) * 100
    valid = torch.tensor([[True] * 3 + [False] * 2] * 2)
    roles5 = torch.cat([ROLES, torch.tensor([TARGET, KNOWN])])
    c = model.forecast_items(torch.cat([x, pad], 1), n=40, roles=roles5, valid=valid,
                             future=torch.cat([future, torch.randn(2, 2, 40)], 1))
    torch.testing.assert_close(a, c["quantiles_denorm"][:, :3], rtol=1e-4, atol=1e-4)


@BOTH
@torch.no_grad()
def test_context_outputs_ignore_what_comes_after_the_patch_they_forecast(recall):
    """Token j of a target forecasts patch j + 1: it may read a known row up to patch j + 1,
    a past covariate up to patch j, and nothing later."""
    model = grafted(recall=recall)
    x, future = items()
    _, qc = context_outputs(model, x, ROLES, future)
    late_known = x.clone()
    late_known[:, 2, 9 * 16:] += 30.0                          # known row, from patch 9 on
    _, qk = context_outputs(model, late_known, ROLES, future)
    torch.testing.assert_close(qc[:, 0, :8], qk[:, 0, :8], rtol=1e-4, atol=1e-4)
    assert not torch.allclose(qc[:, 0, 8], qk[:, 0, 8])        # token 8 reads patch 9
    late_past = x.clone()
    late_past[:, 1, 9 * 16:] += 30.0                           # past covariate, from patch 9 on
    _, qp = context_outputs(model, late_past, ROLES, future)
    torch.testing.assert_close(qc[:, 0, :9], qp[:, 0, :9], rtol=1e-4, atol=1e-4)
    assert not torch.allclose(qc[:, 0, 9], qp[:, 0, 9])
    moved = future.clone()
    moved[:, 2] += 9.0                                         # the horizon of the known row
    _, qf = context_outputs(model, x, ROLES, moved)
    torch.testing.assert_close(qc[:, 0, :-1], qf[:, 0, :-1], rtol=1e-4, atol=1e-4)


@BOTH
@torch.no_grad()
def test_only_known_and_action_rows_read_their_horizon_values(recall):
    model = grafted(recall=recall)
    x, future = items()
    base = model.forecast_items(x, n=40, roles=ROLES, future=future)["quantiles_denorm"]
    leak = future.clone()
    leak[:, 0] = 1e3                                           # a target's "future"
    leak[:, 1] = -1e3                                          # a past covariate's "future"
    again = model.forecast_items(x, n=40, roles=ROLES, future=leak)["quantiles_denorm"]
    assert torch.equal(base, again)
    acting = torch.tensor([TARGET, PAST_COVARIATE, ACTION])
    plan_a = model.forecast_items(x, n=40, roles=acting, future=future)["quantiles_denorm"]
    plan_b = model.forecast_items(x, n=40, roles=acting, future=future + 4.0)["quantiles_denorm"]
    assert not torch.allclose(plan_a[:, 0], plan_b[:, 0])


@BOTH
@torch.no_grad()
def test_flags_enter_as_they_are(recall):
    model = grafted(recall=recall)
    x, future = items()
    x[:, 2] = 0.0                                              # a flag that never fired...
    future[:, 2] = 0.0
    future[:, 2, 10:20] = 1.0                                  # ...and fires on the horizon
    item = model.prepare_items(x, None, ROLES, future)
    rows = item.z.reshape(2, 3, -1)
    assert rows[:, 2].abs().max() == 0 and item.future[0].reshape(2, 3, -1)[:, 2].max() == 1
    assert item.kind[:, 2, 0].all() and not item.kind[:, 0, 0].any()
    out = model.forecast_items(x, n=40, roles=ROLES, future=future)["quantiles_denorm"]
    assert torch.isfinite(out).all()
    x[:, 2] = 20.0                                             # a setpoint that never moved...
    future[:, 2] = 22.0                                        # ...and a plan that moves it
    item = model.prepare_items(x, None, ROLES, future)
    assert item.z.reshape(2, 3, -1)[:, 2].abs().max() == 0
    moved = item.future[0].reshape(2, 3, -1)[:, 2]
    assert 0.5 < moved.min() and moved.max() < 2               # read against a tenth of its level
    same = model.prepare_items(x, None, ROLES, future + 5.0)
    assert torch.equal(item.z, same.z)                         # the plan does not move the context


def test_the_trunk_loads_strictly_and_stays_frozen():
    trunk = PatchedSSM(**ARGS)
    model = ConditionedSSM(**(ARGS | GRAFT))
    model.load_trunk(trunk.state_dict())
    with pytest.raises(ValueError, match="do not fit"):
        model.load_trunk({k: v for k, v in list(trunk.state_dict().items())[1:]})
    model.freeze_trunk()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("cond.") for n in trainable)
    x, future = items()
    item = model.prepare_items(x, None, ROLES, future)
    model.read(item, 40).sum().backward()
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("cond."))
    assert model.cond["read"]["0"].out.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="causal"):
        ConditionedSSM(**(ARGS | GRAFT | {"causal": False}))
    with pytest.raises(ValueError, match="read sites"):
        ConditionedSSM(**(ARGS | GRAFT | {"sites": (5,)}))


def test_release_size():
    cfg = OmegaConf.create({"model": {
        "name": "timessm_10m_x", "seq_length": 4096, "prediction_length": 256, "patch": 16,
        "d_model": 352, "n_layers": 4, "d_state": 32, "expand": 2, "n_heads": 8,
        "attention": True, "dropout": 0.0, "causal": True, "loops": 2}})
    model = build_from_config(cfg)
    graft = sum(p.numel() for p in model.graft_parameters())
    assert sum(p.numel() for p in model.parameters()) - graft == 9_982_512
    assert graft == 758_464 and "cond." in model.core_prefixes


@torch.no_grad()
def test_the_recall_is_of_the_reader_s_own_past_and_of_readers_only():
    """With the recall, a horizon forecast moves with what the target did early in its
    context through the memory alone (the read weights off), a target without any row to
    read recalls nothing, and no memory is a token the reader has not seen yet."""
    model = grafted(recall=True)
    for site in model.cond["read"].values():
        site.out.weight.zero_()                                # the recall alone speaks
    x, future = items()
    with_item = model.forecast_items(x, n=40, roles=ROLES, future=future)["quantiles"][:, 0]
    alone = model.forecast(x[:, 0], n=40)["quantiles"]
    assert not torch.allclose(with_item, alone)                # a reader recalls
    lonely = torch.tensor([TARGET, TARGET, TARGET])
    valid = torch.tensor([[True, False, False]] * 2)           # nothing to read: no recall
    torch.testing.assert_close(
        model.forecast_items(x, n=40, roles=lonely, valid=valid)["quantiles"][:, 0], alone,
        rtol=1e-4, atol=1e-4)
    # Causality on the reader's own row: its context outputs up to token j ignore its patches after j.
    _, qc = context_outputs(model, x, ROLES, future)
    late = x.clone()
    late[:, 0, 9 * 16:] += 30.0                                # the target, from patch 9 on
    _, ql = context_outputs(model, late, ROLES, future)
    torch.testing.assert_close(qc[:, 0, :9], ql[:, 0, :9], rtol=1e-4, atol=1e-4)
    assert not torch.allclose(qc[:, 0, 9], ql[:, 0, 9])


def test_the_recall_adds_its_own_weights_and_nothing_else():
    plain = ConditionedSSM(**(ARGS | GRAFT))
    more = ConditionedSSM(**(ARGS | GRAFT), recall=True)
    extra = set(more.state_dict()) - set(plain.state_dict())
    assert extra and all(".recall." in k and k.startswith("cond.read.") for k in extra)
    assert set(plain.state_dict()) <= set(more.state_dict())
    more.freeze_trunk()
    x, future = items()
    item = more.prepare_items(x, None, ROLES, future)
    more.read(item, 40).sum().backward()
    # Zero output weights at the start: the gradient reaches them first, as for the read.
    assert more.cond["read"]["0"].recall.out.weight.grad.abs().sum() > 0
