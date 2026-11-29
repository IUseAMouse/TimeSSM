"""
A published TimeSSM, frozen, that reads the other rows of an item: covariates known up to
the forecast origin, covariates known over the horizon, actions, other targets.

Every row of an item goes through the trunk as a univariate series. Before chosen layers
of the trunk (the read sites, the same weights in every pass), each TARGET row reads the
other rows of its item at the same token:

    q = W_q LN(h_reader) + U_q c_reader         k = W_k LN(h_source) + U_k c_source
    message = softmax over the sources and a null key of <q, k>, applied to
              v = W_v LN(h_source) + U_v c_source        (the null key has value 0)
    h_reader += W_o message                              (W_o: no bias)

c is the code of a row: its role and what kind of quantity it is. Rows that are not targets
read nothing: their states are those of the published model run on them alone.

What holds for any weights of the graft, trained or not:
  * a target alone in its item has no source, the null key returns 0 and W_o has no bias:
    its forecast is the published model's, bit for bit; `forecast()` never enters a site;
  * a row never reads itself, a padding row is never read, the rows of an item are
    exchangeable;
  * a covariate never depends on a target.

Read rights (reader: a target; source: another row of the item; j a token index):
  * another target, a covariate known up to the origin: token j, on the context and on the
    horizon (there, the source's own forecast state);
  * a covariate known over the horizon, an action: token j + 1 on the context (the patch the
    reader's token j forecasts, so the next-patch loss trains the read on every context
    token), token j on the horizon (the known values of the patch being forecast).

With `recall`, a site also looks back in time, on the reader's own row. The read above gives
token j what its covariates say about the patch it forecasts; using it takes knowing what
this target did the other times its covariates said something alike, and the trunk, frozen,
never learnt to look for that. Each context token p is a memory: under the key of what was
read there (and of the reader's state), what the reader had become one token later,

    q_j = A_q m_j + B_q LN(h_j)        k_p = A_k m_p + B_k LN(h_p)        u_p = C LN(h_{p+1})
    recall_j = softmax over p and a null key of <q_j, k_p>, applied to u_p    (null: 0)
    h_j += W_r recall_j                                                  (W_r: no bias)

m the message of the read at that token, p + 1 <= j on the context (what token j has seen
of its own row), every context token for a token of the horizon. A regression in context,
by resemblance: nothing is assumed linear. Only rows that read at least one row recall.

Rows that are not targets are normalised for reading, not for forecasting. They keep the
causal frame of the trunk (each token in the mean and spread of what precedes it, the
horizon in the frame of the last context token), with two exceptions: a row whose context
holds only 0 and 1 (a flag) is read in the frame of a flag, and a row constant so far is
read against a tenth of its level instead of against no spread at all (asinh of a first
pulse over an all-zero past would otherwise enter at 12).

In the frame of a flag a value enters as it is while it stays within [-1, 1] (0 and 1, the
fraction a block mean leaves of them, a three-way switch), and as 1 + asinh(|v| - 1) with
its sign beyond: the same slope at the joint, a logarithm after. A context cannot tell a
flag that never fired from a quantity that stayed at 0 (rain, irradiance at night), and the
plan is not asked: the first still fires as 1, the second enters bounded like every other
value given to the trunk (800 as 8.4, not as 800). The rule is applied value by value: no
value of a plan changes how another one is read.

With its role, a row carries four indicators of what it has shown: two-valued (only 0 and
1), integer-valued, non-negative, constant. A row at 0 so far is two-valued and constant:
one value of {0, 1} and nothing else yet, flag or not. `kind` says over what they are taken:
  * "context" (the default, as the first grafts were trained): the whole context, the same
    indicators on every token, and the frame of a flag for the whole row or not at all. A
    context token then knows something of the rest of its context (that no negative value
    comes, that a row stays a flag): the next-patch loss of the context tokens is trained
    with that knowledge; a token of the horizon knows nothing it should not;
  * "causal": token by token, what has been observed up to the end of that token, the
    indicators and the frame of a flag alike (a row leaves the frame of a flag at the token
    that brings its first other value); the horizon keeps those of the last context token,
    which are those of "context". The outputs of a context token then ignore everything
    after the patch it forecasts.

No frame and no indicator depends on the values given for the horizon: the encoding of a
context does not move with the plan it is asked about.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .patched import (FUTURE_COVARIATE, PAST_COVARIATE, QUANTILES_21, TARGET, PatchedSSM,
                      Scale)

KNOWN = FUTURE_COVARIATE            # known over the horizon as well
ACTION = 3                          # decided: read like a known row, trained on independent plans
N_ROLES = 4
N_KIND = 4                          # two-valued, integer-valued, non-negative, constant


def flag_frame(v: torch.Tensor) -> torch.Tensor:
    """The frame of a flag: v as it is on [-1, 1], 1 + asinh(|v| - 1) with its sign beyond."""
    a = v.abs()
    return torch.where(a > 1, torch.sign(v) * (1 + torch.asinh(a - 1)), v)


class Recall(nn.Module):
    """What a reader had become, one token later, the other times its read (and its own
    state) looked like now: an attention over its own context tokens."""

    def __init__(self, d_model: int, d_msg: int, d_qk: int = 64, d_v: int = 176,
                 n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.qm = nn.Linear(d_msg, d_qk, bias=False)
        self.qx = nn.Linear(d_model, d_qk)
        self.km = nn.Linear(d_msg, d_qk, bias=False)
        self.kx = nn.Linear(d_model, d_qk)
        self.v = nn.Linear(d_model, d_v)
        self.null = nn.Parameter(torch.zeros(n_heads, d_qk // n_heads))
        self.out = nn.Linear(d_v, d_model, bias=False)
        nn.init.zeros_(self.out.weight)        # the graft starts as the published model

    def forward(self, x: torch.Tensor, msg: torch.Tensor, seen: torch.Tensor,
                n_past: int) -> torch.Tensor:
        """x [R, N, D] the readers' normed states, msg [R, N, M] what they read, seen
        [R, n_past] their observed context tokens -> what to add to their states [R, N, D]."""
        R, N, _ = x.shape
        P = n_past - 1                                         # memories: tokens 0 .. n_past - 2
        if P < 1:
            return x.new_zeros(R, N, self.out.out_features)
        H = self.n_heads
        heads = lambda t: t.reshape(R, t.shape[1], H, -1).transpose(1, 2)      # [R, H, T, .]
        q = heads(self.qm(msg) + self.qx(x))
        k = heads(self.km(msg[:, :P]) + self.kx(x[:, :P]))
        u = heads(self.v(x[:, 1:n_past]))                      # the state one token later
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [R, H, N, P]
        pos = torch.arange(N, device=x.device)[:, None]
        mem = torch.arange(P, device=x.device)[None]
        visible = mem + 1 <= pos                               # token j has seen its token p + 1
        mask = visible[None, None] & (seen[:, :-1] & seen[:, 1:])[:, None, None]
        scores = scores.masked_fill(~mask, float("-inf"))
        null = (q * self.null[None, :, None]).sum(-1, keepdim=True) * scale
        attn = torch.softmax(torch.cat([scores, null], dim=-1), dim=-1)[..., :P]
        return self.out(torch.matmul(attn, u).transpose(1, 2).reshape(R, N, -1))


class ReadSite(nn.Module):
    """One read of the other rows of an item, at one depth of the trunk."""

    def __init__(self, d_model: int, d_qk: int = 64, d_v: int = 176, n_heads: int = 4,
                 d_code: int = 64, recall: bool = False):
        super().__init__()
        if d_qk % n_heads or d_v % n_heads:
            raise ValueError(f"d_qk {d_qk} and d_v {d_v} must divide by {n_heads} heads")
        self.n_heads = n_heads
        self.norm = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_qk)
        self.k = nn.Linear(d_model, d_qk)
        self.v = nn.Linear(d_model, d_v)
        self.cq = nn.Linear(d_code, d_qk, bias=False)
        self.ck = nn.Linear(d_code, d_qk, bias=False)
        self.cv = nn.Linear(d_code, d_v, bias=False)
        self.null = nn.Parameter(torch.zeros(n_heads, d_qk // n_heads))
        self.out = nn.Linear(d_v, d_model, bias=False)
        nn.init.zeros_(self.out.weight)        # the graft starts as the published model
        self.recall = Recall(d_model, d_v, d_qk, d_v, n_heads) if recall else None

    def forward(self, h: torch.Tensor, code: torch.Tensor, allowed: torch.Tensor,
                lead: torch.Tensor, token_ok: torch.Tensor, n_past: int) -> torch.Tensor:
        """h [B, V, N, D]; code [B, V, C], or [B, V, N, C] when each token has its own;
        allowed [B, V, V] (reader, source); lead [B, V]: sources read one token ahead on the
        context (their code with them); token_ok [B, V, N]: tokens a source may be read at.
        Returns h with the messages added to the readers."""
        B, V, N, _ = h.shape
        H = self.n_heads
        x = self.norm(h)
        tokens = (lambda c: c) if code.dim() == 4 else (lambda c: c[:, :, None])
        q = self.q(x) + tokens(self.cq(code))
        k = self.k(x) + tokens(self.ck(code))
        v = self.v(x) + tokens(self.cv(code))
        pos = torch.arange(N, device=h.device)
        ahead = torch.where(pos < n_past, pos + 1, pos).clamp(max=N - 1)
        led = lead[:, :, None, None]
        k = torch.where(led, k[:, :, ahead], k)
        v = torch.where(led, v[:, :, ahead], v)
        ok = torch.where(lead[:, :, None], token_ok[:, :, ahead] & (ahead != pos)[None, None]
                         | token_ok[:, :, ahead] & (pos >= n_past)[None, None], token_ok)
        heads = lambda t: t.reshape(B, V, N, H, -1).permute(0, 2, 3, 1, 4)     # [B, N, H, V, .]
        q, k, v = heads(q), heads(k), heads(v)
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.einsum("bnhrd,bnhsd->bnhrs", q, k) * scale
        mask = allowed[:, None, None] & ok.permute(0, 2, 1)[:, :, None, None, :]
        scores = scores.masked_fill(~mask, float("-inf"))
        null = torch.einsum("bnhrd,hd->bnhr", q, self.null)[..., None] * scale
        attn = torch.softmax(torch.cat([scores, null], dim=-1), dim=-1)[..., :V]
        msg = torch.einsum("bnhrs,bnhsd->bnhrd", attn, v)
        msg = msg.permute(0, 3, 1, 2, 4).reshape(B, V, N, -1)
        out = h + self.out(msg)
        readers = allowed.any(-1).reshape(-1)                  # rows that read at least one row
        if self.recall is not None and bool(readers.any()):
            rows = readers.nonzero().squeeze(1)
            flat = lambda t: t.reshape(B * V, *t.shape[2:])[rows]
            back = self.recall(flat(x), flat(msg), flat(token_ok[:, :, :n_past]), n_past)
            out = out.reshape(B * V, N, -1).index_add(0, rows, back.to(out.dtype))
            out = out.reshape(B, V, N, -1)
        return out


@dataclass
class Item:
    """The rows of a batch of items, as the blocks read them (R = B * V rows)."""
    n_items: int
    n_rows: int                         # V
    z: torch.Tensor                     # [R, L] inputs of the trunk
    mask: torch.Tensor                  # [R, L] observed
    mean: torch.Tensor                  # [R, 1] frame of the forecast
    std: torch.Tensor
    center: torch.Tensor                # [R, n_tokens] causal frame of each context token
    scale: torch.Tensor
    w: Scale
    roles: torch.Tensor                 # [B, V]
    valid: torch.Tensor                 # [B, V]
    kind: torch.Tensor                  # [B, V, N_KIND]; [B, V, n_tokens, N_KIND] token by token
    future: Optional[tuple]             # (values, mask) [R, n] in the frame of each row


class ConditionedSSM(PatchedSSM):
    def __init__(self, *args, sites: Sequence[int] = (0, 1, 2, 3), read_qk: int = 64,
                 read_v: int = 176, read_heads: int = 4, d_code: int = 64,
                 recall: bool = False, kind: str = "context", **kw):
        super().__init__(*args, **kw)
        if not self.causal:
            raise ValueError("the graft reads a causal trunk")
        if kind not in ("context", "causal"):
            raise ValueError(f"kind is 'context' or 'causal', not {kind!r}")
        # Over what a row is said to be a flag, integer-valued...: its whole context, or for
        # each token what has been observed up to it (see the module docstring).
        self.kind = kind
        if self.variate_layers or self.halt or len(self.patches) > 1:
            raise ValueError("the graft does not combine with variate_layers, halting or "
                             "several patch sizes")
        bad = [i for i in sites if not 0 <= int(i) < len(self.ssm)]
        if bad:
            raise ValueError(f"read sites {bad} not in 0..{len(self.ssm) - 1}")
        d = self.final_norm.normalized_shape[0]
        self.sites = tuple(sorted({int(i) for i in sites}))
        self.cond = nn.ModuleDict({
            "read": nn.ModuleDict({str(i): ReadSite(d, read_qk, read_v, read_heads, d_code,
                                                    recall) for i in self.sites}),
            "role": nn.Embedding(N_ROLES, d_code),
            "kind": nn.Linear(N_KIND, d_code, bias=False),
        })
        self.core_prefixes = tuple(self.core_prefixes) + ("cond.",)

    # ------------------------------------------------------------------ the two halves
    def trunk_state(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("cond.")}

    def load_trunk(self, state: Dict[str, torch.Tensor]) -> None:
        """The published weights, strictly: every trunk key, nothing else."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("cond.")]
        if missing or unexpected:
            raise ValueError(f"trunk weights do not fit: missing {missing[:5]}, "
                             f"unexpected {list(unexpected)[:5]}")

    def freeze_trunk(self) -> None:
        for name, p in self.named_parameters():
            p.requires_grad_(name.startswith("cond."))

    def graft_parameters(self):
        return [p for name, p in self.named_parameters() if name.startswith("cond.")]

    # ------------------------------------------------------------------ rows
    def prepare_items(self, context: torch.Tensor, w: Optional[Scale] = None,
                      roles: Optional[torch.Tensor] = None,
                      future: Optional[torch.Tensor] = None,
                      valid: Optional[torch.Tensor] = None) -> Item:
        """context [B, V, L] raw (NaN = missing); roles [B, V] or [V] (default: targets);
        future [B, V, n] raw, read on the KNOWN and ACTION rows only; valid [B, V] (default:
        rows with an observed point)."""
        B, V, L = context.shape
        dev = context.device
        x = self._pad(context.reshape(B * V, L))
        mask = torch.isfinite(x)
        z, center, scale = self.normalize_causal(x, mask, self.patch)
        mean, std = center[:, -1:], scale[:, -1:]
        roles = (torch.zeros(B, V, dtype=torch.long, device=dev) if roles is None
                 else torch.as_tensor(roles, device=dev).long().expand(B, V))
        valid = mask.reshape(B, V, -1).any(-1) if valid is None else valid.to(dev).bool()
        role = roles.reshape(-1)
        ahead = (role == KNOWN) | (role == ACTION)
        x0 = torch.where(mask, x, torch.zeros_like(x)).double()
        fut = None
        if future is not None:
            f = future.reshape(B * V, -1)
            fm = torch.isfinite(f) & ahead[:, None]
            f0 = torch.where(fm, f, torch.zeros_like(f)).double()
        else:
            fm = torch.zeros(B * V, 0, dtype=torch.bool, device=dev)
            f0 = torch.zeros(B * V, 0, dtype=torch.double, device=dev)
        # What kind of quantity a row is, from what has been observed up to the end of each
        # token [R, n_tokens]: at the last token, from its whole context.
        p = self.patch
        tokens = lambda t: t.reshape(B * V, -1, p)
        so_far = lambda ok: (~tokens(ok).all(-1)).cumsum(1) == 0
        inf = torch.full_like(x0, float("inf"))
        lo = tokens(torch.where(mask, x.double(), inf)).amin(-1).cummin(1).values
        hi = tokens(torch.where(mask, x.double(), -inf)).amax(-1).cummax(1).values
        two = so_far((x0 == 0) | (x0 == 1) | ~mask)
        kind = torch.stack([two, so_far(x0 == x0.round()), lo >= 0, hi <= lo], dim=-1).float()
        cov = role != TARGET
        flag = cov & two[:, -1]                                  # a flag over its whole context
        if self.kind == "causal":
            kind = kind.reshape(B, V, -1, N_KIND)
            on = (cov[:, None] & two).repeat_interleave(p, dim=1)    # steps still in its frame
        else:
            kind = kind[:, -1].reshape(B, V, N_KIND)
            on = flag[:, None]
        # Frames for reading (targets keep the trunk's, untouched).
        flat = scale < 1e-3 * center.abs() + 1e-9                # no spread so far
        floor = torch.where(center.abs() > 0, 0.1 * center.abs(), torch.ones_like(center))
        scale_r = torch.where(flat, floor, scale)
        zr = torch.asinh((tokens(x0) - center[..., None]) / scale_r[..., None])
        zr = (zr.reshape(B * V, -1) * mask).float()
        z = torch.where(cov[:, None] & ~on, zr, z)
        z = torch.where(on, x0.float(), z)                       # only 0 and 1 there: as they are
        if future is not None:
            fz = torch.asinh((f0 - center[:, -1:]) / scale_r[:, -1:])
            fz = torch.where(flag[:, None], flag_frame(f0), fz)  # never raw beyond [-1, 1]
            fut = (fz.float() * fm, fm)
        w = 1.0 if w is None else w
        if isinstance(w, torch.Tensor) and w.dim() > 0:
            w = w.reshape(B).repeat_interleave(V)
        return Item(B, V, z, mask, mean, std, center, scale, w, roles, valid, kind, fut)

    def read(self, item: Item, n: int, return_context: bool = False,
             passes: Optional[int] = None):
        """Quantiles of every row in its asinh frame, [R, n, Q] (and the next-patch
        quantiles of the context tokens with `return_context`); the rows that are not
        targets get the forecast of the trunk alone."""
        B, V = item.n_items, item.n_rows
        p = self.patch
        n_past, n_future = item.z.shape[1] // p, -(-n // p)
        N = n_past + n_future
        roles, valid = item.roles, item.valid
        dev = item.z.device
        eye = torch.eye(V, dtype=torch.bool, device=dev)
        allowed = ((roles == TARGET) & valid)[:, :, None] & valid[:, None, :] & ~eye[None]
        hook = None
        if bool(allowed.any()) and self.sites:
            code, kind = self.cond["role"](roles), item.kind
            if kind.dim() == 4:            # a code per token: the horizon keeps the last one
                last = kind[:, :, -1:].expand(-1, -1, n_future, -1)
                code, kind = code[:, :, None], torch.cat([kind, last], dim=2)
            code = code + self.cond["kind"](kind)
            lead = (roles == KNOWN) | (roles == ACTION)
            seen = item.mask.reshape(B, V, n_past, p).any(-1)
            if item.future is not None:
                fm = item.future[1]
                pad = n_future * p - fm.shape[1]
                given = torch.nn.functional.pad(fm, (0, pad)).reshape(B, V, n_future, p).any(-1)
            else:
                given = torch.zeros(B, V, n_future, dtype=torch.bool, device=dev)
            # On the horizon a known row is read where it is given; the other rows hold
            # their own forecast state there.
            ahead_ok = torch.where(lead[:, :, None], given, torch.ones_like(given))
            token_ok = torch.cat([seen, ahead_ok], dim=2)
            sites = self.cond["read"]

            def hook(i, h):
                if str(i) not in sites:
                    return h
                out = sites[str(i)](h.reshape(B, V, N, -1), code, allowed, lead, token_ok,
                                    n_past)
                return out.reshape(B * V, N, -1)

        return self.forward_normalized(item.z, item.mask, n, item.w, future=item.future,
                                       return_context=return_context, passes=passes,
                                       before_layer=hook)

    def forecast_items(self, context: torch.Tensor, n: Optional[int] = None,
                       w: Optional[Scale] = None, roles: Optional[torch.Tensor] = None,
                       future: Optional[torch.Tensor] = None,
                       valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """context [B, V, L] raw -> the forecast dict of forecast(), every tensor
        [B, V, n, ...]. Only the target rows are forecasts of the conditioned model."""
        n = int(n or self.prediction_length)
        B, V, _ = context.shape
        item = self.prepare_items(context, w, roles, future, valid)
        out = self._output(self.read(item, n), item.mean, item.std)
        return {k: v.reshape(B, V, *v.shape[1:]) if isinstance(v, torch.Tensor) else v
                for k, v in out.items()}

    # The harness calls forecast_multivariate(x, n=, w=): every row a target.
    forecast_multivariate = forecast_items


def trunk_weights(path) -> Dict[str, torch.Tensor]:
    """The weights of a published trunk: a checkpoint of train_patched.py (its averaged
    weights) or an exported directory (model.safetensors)."""
    from pathlib import Path
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file
        return load_file(str(path / "model.safetensors"))
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {k[len("model."):]: v for k, v in state.items()}


def load_grafted(trunk, graft, live: bool = False) -> "ConditionedSSM":
    """A published trunk and a graft checkpoint of train_graft.py -> the conditioned model
    (the averaged weights of the graft, its last ones with `live`). A checkpoint of a run
    that trained the trunk as well (training.trunk_lr) carries its own trunk, which replaces
    the published one: that model is no longer the published model on a series alone."""
    from omegaconf import OmegaConf
    state = torch.load(graft, map_location="cpu", weights_only=False)
    model = build_from_config(OmegaConf.create(state["config"]))
    model.load_trunk(trunk_weights(trunk))
    model.cond.load_state_dict(state["cond_live" if live else "cond"])
    if "trunk" in state:
        model.load_trunk(state["trunk_live" if live else "trunk"])
    return model.eval()


def build_from_config(cfg) -> ConditionedSSM:
    """Config -> model: the keys of timessm.patched.build_from_config plus model.cond
    (sites, qk, v, heads, code, recall, kind: "context" by default, or "causal")."""
    m = cfg.model
    c = m.get("cond", None) or {}
    return ConditionedSSM(
        input_length=m.seq_length, prediction_length=m.prediction_length, patch=m.patch,
        d_model=m.d_model, n_layers=m.n_layers, d_state=m.d_state, expand=m.expand,
        n_heads=m.n_heads, attention=m.attention, dropout=m.dropout,
        robust_norm=m.get("robust_norm", False), stats=m.get("stats", False),
        causal=m.get("causal", False), loops=m.get("loops", 1), mixers=m.get("mixers", None),
        head_levels=QUANTILES_21 if m.get("head_quantiles", 9) == 21 else None,
        causal_horizon=m.get("causal_horizon", False), name=m.name,
        sites=tuple(c.get("sites", (0, 1, 2, 3))), read_qk=c.get("qk", 64),
        read_v=c.get("v", 176), read_heads=c.get("heads", 4), d_code=c.get("code", 64),
        recall=bool(c.get("recall", False)), kind=c.get("kind", "context"))
