import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("train_patched", ROOT / "train_patched.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
LEVELS = torch.tensor([0.1, 0.5, 0.9])


def test_naive_loss_is_zero_on_a_seasonal_series():
    x = torch.arange(96.0)[None] % 24
    y = torch.arange(96.0, 144.0)[None] % 24
    assert tp.naive_loss(x, y, torch.ones_like(y, dtype=torch.bool), torch.ones(1), LEVELS) == 0


def test_score_losses_are_scale_invariant():
    x, y = torch.randn(2, 96), torch.randn(2, 48)
    q = torch.randn(2, 48, 3).sort(-1).values
    m, c, s = torch.ones_like(y, dtype=torch.bool), torch.zeros(2, 1), torch.ones(2, 1).double()
    w = torch.ones(2)
    for kind in ("ratio", "logratio"):
        a = tp.score_loss(q, c.double(), s, y, m, x, w, LEVELS, kind)
        b = tp.score_loss(q, c.double(), 10 * s, 10 * y, m, 10 * x, w, LEVELS, kind)
        assert a == pytest.approx(b.item(), rel=1e-3) and torch.isfinite(a)


def test_the_relative_loss_weighs_each_group_by_the_inverse_of_its_own():
    torch.manual_seed(0)
    q = (torch.randn(4, 8, 3) * torch.tensor([1.0, 1.0, 30.0, 30.0])[:, None, None]).requires_grad_()
    y, mask = torch.zeros(4, 8), torch.ones(4, 8, dtype=torch.bool)
    each = lambda groups: tp.group_pinball(q, y, mask, LEVELS, groups)[0]
    # Without a floor it is the harmonic mean of the groups' losses, and its gradient that of the
    # mean of their logs: a group thirty times further off pulls as much as the others.
    loss = tp.relative_loss((q, y, mask), None, 0.0, LEVELS, 4, 0.0)
    assert loss.item() == pytest.approx(4 / (1 / each(4)).sum().item(), rel=1e-5)
    grad, = torch.autograd.grad(loss, q, retain_graph=True)
    logs, = torch.autograd.grad(each(4).log().sum(), q, retain_graph=True)
    torch.testing.assert_close(grad, logs / (1 / each(4)).sum().detach(), rtol=1e-4, atol=1e-8)
    pulls = (grad * q.detach()).flatten(1).sum(1)
    torch.testing.assert_close(pulls, pulls[:1].expand(4), rtol=1e-4, atol=0)
    # Rows of one group are pooled over their points; the context counts `lam` times.
    pooled = tp.relative_loss((q, y, mask), None, 0.0, LEVELS, 1, 0.0)
    assert pooled.item() == pytest.approx(tp.pinball(q, y, mask, LEVELS).item(), rel=1e-5)
    both = tp.relative_loss((q, y, mask), (q, y, mask), 0.5, LEVELS, 1, 0.0)
    assert both.item() == pytest.approx(1.5 * pooled.item(), rel=1e-5)
    # The floor: a group nearly without error weighs no more than the inverse of a quarter of the
    # median; a group without a point weighs nothing.
    q = torch.tensor([1.0, 1.0, 1e-6, 5.0])[:, None, None].expand(4, 8, 3)
    mask = torch.ones(4, 8, dtype=torch.bool)
    mask[3] = False
    one, tiny = tp.group_pinball(q, y, mask, LEVELS, 4)[0][[0, 2]].tolist()
    got = tp.relative_loss((q, y, mask), None, 0.0, LEVELS, 4, 0.25).item()
    assert got == pytest.approx((1 + 1 + tiny / (0.25 * one)) / (1 / one + 1 / one + 1 / (0.25 * one)), rel=1e-5)
    assert tp.relative_loss((q, y, torch.zeros_like(mask)), None, 0.0, LEVELS, 4, 0.25) == 0


def test_schedule_is_continuous_and_ends_low():
    assert tp.schedule(0, 10, 100) == pytest.approx(0.1)
    assert tp.schedule(99, 10, 100) < 0.01


def _names(model, groups):
    name = {id(p): n for n, p in model.named_parameters()}
    return [[name[id(p)] for p in g["params"]] for g in groups]


def test_decay_rule_matrices_is_the_rule_of_the_published_runs():
    """The default: every tensor of two dimensions or more, in the order of the model, the
    spectral parameters of the S4D layers, the embeddings and the null keys among them."""
    from timessm.conditioned import ConditionedSSM
    torch.manual_seed(0)
    model = ConditionedSSM(input_length=64, patch=16, d_model=16, n_layers=1, d_state=4,
                           n_heads=2, causal=True, sites=(0,), read_qk=8, read_v=8, d_code=4)
    params = list(model.parameters())
    groups = tp.decay_groups(model, model.parameters(), 0.02)
    assert [g["weight_decay"] for g in groups] == [0.02, 0.0]
    for group, then in zip(groups, ([p for p in params if p.dim() >= 2],
                                    [p for p in params if p.dim() < 2])):
        assert len(group["params"]) == len(then)
        assert all(a is b for a, b in zip(group["params"], then))
    decayed, spared = _names(model, groups)
    assert {"ssm.0.ssm.log_a_re", "ssm.0.ssm.a_im", "ssm.0.ssm.B_re", "ssm.0.ssm.B_im",
            "ssm.0.ssm.C_re", "ssm.0.ssm.C_im", "cond.role.weight", "cond.read.0.null",
            "embed.weight", "cond.read.0.out.weight"} <= set(decayed)
    assert {"ssm.0.ssm.log_dt", "ssm.0.ssm.D", "future_token", "final_norm.weight",
            "embed.bias"} <= set(spared)
    # A part of the model with a rate of its own, as train_graft groups it.
    graft = tp.decay_groups(model, model.graft_parameters(), 0.02, lr=1e-3)
    assert all(g["lr"] == 1e-3 for g in graft)
    assert all(n.startswith("cond.") for names in _names(model, graft) for n in names)
    assert sum(len(g["params"]) for g in graft) == len(model.graft_parameters())


def test_decay_rule_linear_spares_everything_but_layer_weights():
    from timessm.conditioned import ConditionedSSM
    from timessm.patched import PatchedSSM
    model = ConditionedSSM(input_length=64, patch=16, d_model=16, n_layers=1, d_state=4,
                           n_heads=2, causal=True, sites=(0,), read_qk=8, read_v=8, d_code=4)
    decayed, spared = _names(model, tp.decay_groups(model, model.parameters(), 0.02, "linear"))
    assert decayed == [
        "embed.weight", "embed_mix.1.weight", "ssm.0.in_proj.weight", "ssm.0.out_proj.weight",
        "att.0.qkv.weight", "att.0.out.weight", "att.0.ff.0.weight", "att.0.ff.2.weight",
        "head.0.weight", "head.2.weight", "cond.read.0.q.weight", "cond.read.0.k.weight",
        "cond.read.0.v.weight", "cond.read.0.cq.weight", "cond.read.0.ck.weight",
        "cond.read.0.cv.weight", "cond.read.0.out.weight", "cond.kind.weight"]
    assert sorted(decayed + spared) == sorted(n for n, _ in model.named_parameters())
    assert {"ssm.0.ssm.log_a_re", "ssm.0.ssm.a_im", "ssm.0.ssm.B_re", "ssm.0.ssm.B_im",
            "ssm.0.ssm.C_re", "ssm.0.ssm.C_im", "ssm.0.ssm.log_dt", "ssm.0.ssm.D",
            "future_token", "cond.role.weight", "cond.read.0.null", "ssm.0.norm.weight",
            "final_norm.bias", "head.2.bias"} <= set(spared)
    # The other mixers and the multivariate model: role vectors spared, convolutions decayed.
    other = PatchedSSM(input_length=64, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=2,
                       causal=True, mixers=("delta", "selective"), variate_layers=(0,))
    decayed, spared = _names(other, tp.decay_groups(other, other.parameters(), 0.02, "linear"))
    assert "ssm.0.conv.weight" in decayed and "var_att.0.q.weight" in decayed
    assert {"role_embed.weight", "ssm.1.a_log", "ssm.1.dt_bias"} <= set(spared)
    assert all(n.endswith(".weight") for n in decayed)
    with pytest.raises(ValueError, match="decay_rule"):
        tp.decay_groups(model, model.parameters(), 0.02, "none")


def test_s4d_decay_gives_the_spectral_tensors_a_group_of_their_own():
    """training.s4d_decay: the [H, N] tensors of the S4D layers leave the two groups for a
    third with its own weight decay; nothing else moves, and without it the groups are the
    two of the rule."""
    from timessm.patched import PatchedSSM
    torch.manual_seed(0)
    model = PatchedSSM(input_length=64, patch=16, d_model=16, n_layers=2, d_state=4, n_heads=2,
                       causal=True)
    two = tp.decay_groups(model, model.parameters(), 0.02)
    three = tp.decay_groups(model, model.parameters(), 0.02, s4d=0.2)
    assert [g["weight_decay"] for g in three] == [0.02, 0.0, 0.2]
    spectral = {f"ssm.{i}.ssm.{p}" for i in range(2)
                for p in ("log_a_re", "a_im", "B_re", "B_im", "C_re", "C_im")}
    decayed, spared, own = _names(model, three)
    assert set(own) == spectral
    before, after = _names(model, two)
    assert decayed == [n for n in before if n not in spectral] and spared == after
    assert sum(len(g["params"]) for g in three) == len(list(model.parameters()))
    zero = tp.decay_groups(model, model.parameters(), 0.02, s4d=0.0)
    assert [g["weight_decay"] for g in zero] == [0.02, 0.0, 0.0]
