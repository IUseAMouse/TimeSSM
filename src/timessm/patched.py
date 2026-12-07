"""
PatchedSSM: TimeSSM on patches, S4D blocks alternating with self-attention.

    x [B, L] (NaN = missing) -> mean/std of the observed points, then asinh
    -> tokens of `patch` steps (values and observed mask) -> [context ; future]
    -> blocks -> one patch of quantiles per token.

The rate knob survives patching. `w` scales Delta in the S4D blocks and the
positions of the rotary embedding, so one reference cycle spans the same model
time at any sampling rate. A missing token is read as zeros plus a mask, never
imputed.

Multivariate (`variate_layers`): an item of V variates is V rows of the batch, each
normalized on its own, read by the same blocks; after the time attention of the listed
layers, a variate attention mixes the V rows at each token position (no feed-forward,
no position across variates). A token j only summarizes its row up to the end of patch j,
so the model stays causal. A learned role vector marks each row as target, past
covariate or future covariate; the horizon tokens of a future covariate carry its known
values instead of the future token.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .block import GatedSSMBlock
from .components.quantile_head import monotone_fan
from .delta import DeltaBlock
from .selective import SelectiveSSMBlock

Scale = Union[float, torch.Tensor]
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# 21 levels: the 9 above, the midpoints between them and 0.01, 0.05, 0.95, 0.99.
QUANTILES_21 = (0.01, 0.05) + tuple(round(0.05 * i, 2) for i in range(2, 19)) + (0.95, 0.99)
N_STATS = 5
# Row roles of an item; ACTION is read by timessm.conditioned only.
TARGET, PAST_COVARIATE, FUTURE_COVARIATE, ACTION = 0, 1, 2, 3


def rotate(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """x [B, heads, N, dh], pos [B, N] (real-valued)."""
    angle = pos[:, None, :, None] * inv_freq
    cos, sin = angle.cos(), angle.sin()
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, expand: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, expand * d_model), nn.GELU(),
                                nn.Linear(expand * d_model, d_model))
        self.dropout = dropout
        inv_freq = 1000.0 ** (-torch.arange(0, self.d_head // 2).float() / (self.d_head // 2))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor,
                allowed: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`allowed` [B, N, N] (query, key) replaces the key mask `valid` [B, N] when given."""
        B, N, D = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, N, 3, self.n_heads, self.d_head) \
            .permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rotate(q, pos, self.inv_freq), rotate(k, pos, self.inv_freq)
        drop = self.dropout if self.training else 0.0
        mask = valid[:, None, None, :] if allowed is None else allowed[:, None]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop)
        x = x + self.out(o.transpose(1, 2).reshape(B, N, D))
        return x + self.ff(self.ff_norm(x))


class VariateAttention(nn.Module):
    """Attention across the variates of an item at each token position. No feed-forward and
    no position: permuting the variates permutes the outputs. Queries and keys live in
    `d_qk` dimensions (the similarity between variates in reduced rank), values in d."""

    def __init__(self, d_model: int, n_heads: int, d_qk: Optional[int] = None):
        super().__init__()
        d_qk = int(d_qk or d_model)
        if d_qk % n_heads or d_model % n_heads:
            raise ValueError(f"d_qk {d_qk} and d_model {d_model} must divide by {n_heads} heads")
        self.n_heads = n_heads
        self.norm = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_qk)
        self.k = nn.Linear(d_model, d_qk)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """h [B, V, N, D], valid [B, V]: a padding variate is never read, every variate
        reads itself."""
        B, V, N, D = h.shape
        x = self.norm(h).transpose(1, 2)                                    # [B, N, V, D]
        heads = lambda t: t.reshape(B, N, V, self.n_heads, -1).transpose(2, 3)
        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))      # [B, N, H, V, .]
        eye = torch.eye(V, dtype=torch.bool, device=h.device)
        mask = (valid[:, None, :] | eye[None])[:, None, None]               # [B, 1, 1, V, V]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return h + self.out(o.transpose(2, 3).reshape(B, N, V, D).transpose(1, 2))


@dataclass
class VariateLayout:
    """Rows b * V .. b * V + V - 1 of a flattened batch are the V variates of item b.
    valid [B, V] bool (False: padding), roles [B, V] long (TARGET, PAST_COVARIATE,
    FUTURE_COVARIATE)."""
    n_variates: int
    valid: torch.Tensor
    roles: torch.Tensor

    @staticmethod
    def univariate(rows: int, device) -> "VariateLayout":
        return VariateLayout(1, torch.ones(rows, 1, dtype=torch.bool, device=device),
                             torch.zeros(rows, 1, dtype=torch.long, device=device))


class PatchedSSM(nn.Module):
    rate_knob = "delta"
    handles_nan = True
    exact_ends = False      # set by a trainer (training.exact_ends): see _exact
    half_pass = True        # a trainer's passes run under a bfloat16 autocast on a card (training.precision)
    core_prefixes = ("ssm.", "att.", "embed", "head.", "future_token", "final_norm.")

    def __init__(
        self,
        input_length: int = 4096,
        prediction_length: int = 256,
        patch: int = 16,
        d_model: int = 256,
        n_layers: int = 3,
        d_state: int = 32,
        expand: int = 2,
        n_heads: int = 8,
        attention: bool = True,
        dropout: float = 0.0,
        quantile_levels: Sequence[float] = QUANTILES,
        head_levels: Optional[Sequence[float]] = None,
        delta_range: Sequence[float] = (1.0 / 64.0, 8.0),
        robust_norm: bool = False,
        stats: bool = False,
        patches: Optional[Sequence[int]] = None,
        causal: bool = False,
        loops: int = 1,
        mixers: Optional[Sequence[str]] = None,
        halt: bool = False,
        halt_window: int = 16,
        variate_layers: Sequence[int] = (),
        variate_qk: Optional[int] = None,
        causal_horizon: bool = False,
        checkpoint: bool = False,
        name: str = "timessm_patched",
    ):
        super().__init__()
        self.name = name
        # Recompute each layer in the backward pass instead of keeping its activations.
        self.checkpoint = bool(checkpoint)
        # The block stack is run `loops` times with the same weights: depth without parameters.
        # With `halt` (causal models), the number of passes is chosen per series at forecast
        # time from the in-context next-patch loss (see _halted).
        self.loops = int(loops)
        self.halt, self.halt_window = bool(halt), int(halt_window)
        self.input_length, self.prediction_length = int(input_length), int(prediction_length)
        self.patch = int(patch)
        # Patch sizes the model can read, `patch` among them. A context is cut to
        # `max_tokens` tokens whatever the size, so a size trades resolution for history.
        self.patches = tuple(sorted({self.patch, *(int(q) for q in (patches or ()))}))
        self.max_tokens = self.input_length // self.patch
        self.input_length = self.max_tokens * self.patches[-1]
        self.robust_norm = bool(robust_norm)
        # Causal: a context token sees only the tokens up to itself, in a frame normalized
        # by the statistics of the steps up to its end, and forecasts the next patch.
        self.causal = bool(causal)
        # A horizon token reads the whole horizon by default (as trained). `causal_horizon`
        # stops it at its own position: the forecast of a step then ignores what is asked or
        # given after it (the length of the horizon, a plan of actions).
        self.causal_horizon = bool(causal_horizon)
        if self.causal_horizon and not self.causal:
            raise ValueError("causal_horizon needs causal=True")
        if self.causal and self.robust_norm:
            raise ValueError("the causal frame uses running mean and std, not median and MAD")
        self.delta_range = tuple(float(x) for x in delta_range)
        self.expects_frequency = True
        self.predictor = SimpleNamespace(w_film=None)
        # The harness sees raw steps: the model pads to whole patches itself.
        self.patching = SimpleNamespace(patch_size=1, stride=1)
        # The head learns `head_levels`; forecast returns `quantile_levels`, a subset of them.
        self.quantile_levels = tuple(quantile_levels)
        self.levels = tuple(head_levels or quantile_levels)
        missing = [q for q in self.quantile_levels if q not in self.levels]
        if missing or list(self.levels) != sorted(self.levels) \
                or self.levels[len(self.levels) // 2] != 0.5:
            raise ValueError("head_levels: sorted, median in the middle, holding "
                             f"quantile_levels (missing {missing})")
        self.out_index = [self.levels.index(q) for q in self.quantile_levels]
        self.embed = nn.Linear(2 * patch, d_model)
        self.embed_mix = nn.Sequential(nn.GELU(), nn.Linear(d_model, d_model))
        self.future_token = nn.Parameter(torch.randn(d_model) * 0.02)
        # Token mixer of each layer before its attention: "ssm" (S4D), "selective"
        # (selective SSM, input-dependent step and matrices) or "delta" (delta rule).
        self.mixers = tuple(mixers or ("ssm",) * n_layers)
        if len(self.mixers) != n_layers or set(self.mixers) - {"ssm", "selective", "delta"}:
            raise ValueError(f"mixers must list 'ssm', 'selective' or 'delta' for each of "
                             f"{n_layers} layers")

        def mixer(kind):
            if kind == "ssm":
                return GatedSSMBlock(d_model, d_state=d_state, expand=expand, dropout=dropout,
                                     dt_min=1e-3 * patch, dt_max=1e-1 * patch)
            if kind == "selective":
                return SelectiveSSMBlock(d_model, d_state=d_state, expand=expand,
                                         dropout=dropout, dt_min=1e-3 * patch,
                                         dt_max=1e-1 * patch)
            return DeltaBlock(d_model, n_heads=max(1, n_heads // 2), dropout=dropout)

        self.ssm = nn.ModuleList([mixer(kind) for kind in self.mixers])
        for block in self.ssm:
            if isinstance(block, GatedSSMBlock):
                block.ssm.batched_kernels = True
        self.att = nn.ModuleList([
            AttentionBlock(d_model, n_heads, dropout=dropout) if attention else nn.Identity()
            for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(),
                                  nn.Linear(2 * d_model, patch * len(self.levels)))
        self.stats = None
        if stats:
            # Added to every token; the last layer starts at zero, so the model starts as
            # the one without statistics.
            self.stats = nn.Sequential(nn.Linear(N_STATS, d_model), nn.GELU(),
                                       nn.Linear(d_model, d_model))
            nn.init.zeros_(self.stats[-1].weight)
            nn.init.zeros_(self.stats[-1].bias)
            self.core_prefixes = self.core_prefixes + ("stats.",)
        # One embedding and one last head layer per extra size; `patch` keeps embed/head.
        extra = [q for q in self.patches if q != self.patch]
        self.embed_size = nn.ModuleDict({str(q): nn.Linear(2 * q, d_model) for q in extra})
        self.head_size = nn.ModuleDict({str(q): nn.Linear(2 * d_model, q * len(self.levels))
                                        for q in extra})
        if extra:
            self.core_prefixes = self.core_prefixes + ("embed_size.", "head_size.")
        # Multivariate: a variate attention after the time attention of each listed layer,
        # and the role vectors. Off (no module, same state dict) when the list is empty.
        self.variate_layers = tuple(sorted({int(i) for i in variate_layers}))
        self.var_att = nn.ModuleDict({str(i): VariateAttention(d_model, n_heads, variate_qk)
                                      for i in self.variate_layers})
        self.role_embed = None
        if self.variate_layers:
            if not set(self.variate_layers) <= set(range(n_layers)):
                raise ValueError(f"variate_layers {self.variate_layers} not in 0..{n_layers - 1}")
            if self.halt or extra:
                raise ValueError("variate layers: one patch size and no halting (the pass and "
                                 "the size would be chosen per row, not per item)")
            self.role_embed = nn.Embedding(3, d_model)
            self.core_prefixes = self.core_prefixes + ("var_att.", "role_embed.")

    def _fan(self, raw: torch.Tensor) -> torch.Tensor:
        """Sorted quantiles: the median plus cumulated positive widths on each side."""
        return monotone_fan(raw, len(self.levels) // 2)

    def context_stats(self, x: torch.Tensor, mask: torch.Tensor, center: torch.Tensor,
                      scale: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """What the normalization removes, unchanged by a change of units: share of exact
        zeros and of missing points, asinh(center / scale), last normalized value, log of
        the observed length. [B, N_STATS]."""
        count = mask.sum(1, keepdim=True).clamp_min(1)
        zeros = ((x == 0) & mask).sum(1, keepdim=True) / count
        missing = 1 - mask.float().mean(1, keepdim=True)
        level = torch.asinh(center / scale)
        last = z[:, -1:]
        length = torch.log(count.float()) / math.log(self.input_length)
        return torch.cat([zeros.float(), missing, level.float(), last.float(), length], dim=1)

    def choose_patch(self, mask: torch.Tensor) -> torch.Tensor:
        """Per item, the smallest size whose `max_tokens` tokens cover the observed history."""
        L = mask.shape[1]
        first = torch.where(mask.any(1), mask.float().argmax(1), torch.full_like(mask[:, 0], L,
                                                                              dtype=torch.long))
        span = L - first
        sizes = torch.tensor(self.patches, device=mask.device)
        fits = span[:, None] <= self.max_tokens * sizes[None]
        return torch.where(fits.any(1), sizes[fits.float().argmax(1)], sizes[-1])

    def forward_normalized(self, x: torch.Tensor, mask: torch.Tensor, n: int,
                           w: Scale = 1.0, stats: Optional[torch.Tensor] = None,
                           patch: Optional[int] = None, return_context: bool = False,
                           passes: Optional[int] = None, every_pass: bool = False,
                           layout: Optional[VariateLayout] = None,
                           future: Optional[tuple] = None,
                           before_layer=None):
        """x, mask [B, L], L a multiple of the patch -> quantiles [B, n, Q], asinh frame.
        `stats` [B, N_STATS] from context_stats, required when the model was built with them.
        A token spans `patch` steps: Delta and the rotary positions scale with patch / self.patch,
        the same knob as w. `return_context` (causal models) also returns the next-patch
        quantiles of every context token, [B, n_past, patch, Q], token j forecasting patch j + 1
        in the frame of token j. `passes` overrides the number of passes over the stack,
        `every_pass` returns the list of the outputs after each pass.
        Multivariate models: `layout` says which rows form an item (default: every row its own
        item, a target); `future` = (values, mask) [B, n], the known horizon of the future
        covariate rows in the frame of their last context token, mask False elsewhere.
        `before_layer(i, h) -> h` is called on the tokens [B, N, D] before layer i of every
        pass (timessm.conditioned reads the other rows of an item there)."""
        B, L = x.shape
        p = int(patch or self.patch)
        n_past, n_future = L // p, -(-n // p)
        values = (x * mask).reshape(B, n_past, p)
        observed = mask.reshape(B, n_past, p)
        embed = self.embed if p == self.patch else self.embed_size[str(p)]
        h = self._exact(embed, torch.cat([values, observed], dim=-1))
        h = h + self.embed_mix(h)
        fut = self.future_token.expand(B, n_future, -1)
        if future is not None:
            fv, fm = future
            fm = fm.to(h.dtype)
            fv = torch.where(fm > 0, fv.to(h.dtype), torch.zeros_like(fm))
            fv, fm = (F.pad(t, (0, n_future * p - t.shape[1])).reshape(B, n_future, p)
                      for t in (fv, fm))
            ef = self._exact(embed, torch.cat([fv, fm], dim=-1))
            fut = torch.where(fm.any(-1, keepdim=True), ef + self.embed_mix(ef), fut)
        h = torch.cat([h, fut], dim=1)
        if self.role_embed is not None:
            layout = layout or VariateLayout.univariate(B, x.device)
            h = h + self.role_embed(layout.roles.reshape(-1))[:, None]
        if self.stats is not None:
            # Computed over the whole context: in a causal model only the future tokens get it.
            add = self.stats(stats.to(h.dtype))[:, None]
            if self.causal:
                add = add * (torch.arange(h.shape[1], device=h.device) >= n_past)[None, :, None]
            h = h + add
        N = n_past + n_future
        valid = torch.cat([observed.any(-1), torch.ones(B, n_future, dtype=torch.bool,
                                                        device=x.device)], dim=1)
        allowed = None
        if self.causal:
            i = torch.arange(N, device=x.device)
            sees = i[None, :] <= i[:, None]                              # (query, key)
            if not self.causal_horizon:
                sees = sees | (i[:, None] >= n_past)       # the horizon reads the whole horizon
            allowed = (sees[None] & valid[:, None, :]) | torch.eye(N, dtype=torch.bool,
                                                                   device=x.device)[None]
        if p != self.patch:
            w = w * (p / self.patch)
        scale = torch.as_tensor(w, dtype=h.dtype, device=h.device).reshape(-1, 1)
        pos = torch.arange(N, device=h.device, dtype=h.dtype)[None] * scale
        def layer(i, h):
            if before_layer is not None:
                h = before_layer(i, h)
            h = self.ssm[i](h, delta_scale=w)
            if isinstance(self.att[i], AttentionBlock):
                h = self.att[i](h, pos, valid, allowed)
            if str(i) in self.var_att:
                V = layout.n_variates
                h = self.var_att[str(i)](h.reshape(-1, V, N, h.shape[-1]), layout.valid)
                h = h.reshape(B, N, -1)
            return h

        save = self.checkpoint and torch.is_grad_enabled()
        k_max = int(passes or self.loops)
        outs = []
        for k in range(k_max):
            for i in range(len(self.ssm)):
                h = checkpoint(layer, i, h, use_reentrant=False) if save else layer(i, h)
            if every_pass or k == k_max - 1:
                outs.append(self._read(h, n, n_past, n_future, p, return_context))
        return outs if every_pass else outs[0]

    def _exact(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """`module(x)`, in float32 under a bfloat16 autocast when `exact_ends` is set. A bfloat16
        number moves by steps of 0.8 % of itself: the values read and the quantiles written
        then cannot tell two neighbours of a smooth series apart. The tokens between the two
        ends stay float32 as well (a float32 stream plus the bfloat16 output of each block)."""
        if not self.exact_ends:
            return module(x)
        with torch.autocast(x.device.type, enabled=False):
            return module(x.float())

    def _read(self, h, n: int, n_past: int, n_future: int, p: int, return_context: bool):
        B = h.shape[0]
        h = self.final_norm(h if return_context else h[:, n_past:])
        if p == self.patch:
            raw = self._exact(self.head, h)
        else:
            raw = self._exact(self.head_size[str(p)], self._exact(self.head[:-1], h))
        future = self._fan(raw[:, -n_future:].reshape(B, n_future * p, -1)[:, :n])
        if return_context:
            return future, self._fan(raw[:, :n_past].reshape(B, n_past, p, -1))
        return future

    def _halted(self, z, mask, n, w, stats, p: int, x, center, scale) -> torch.Tensor:
        """Every pass forecasts; each item keeps the pass whose next-patch forecasts of its
        last `halt_window` context tokens score the lowest pinball. Ties go to fewer passes,
        an item with nothing observed in the window gets every pass."""
        outs = self.forward_normalized(z, mask, n, w, stats, p, return_context=True,
                                       every_pass=True)
        target, tmask = next_patch_targets(x, mask, center, scale, p, 0)
        tmask[:, :-self.halt_window * p] = False
        levels = torch.tensor(self.levels, device=z.device)
        e = (target[..., None] - torch.stack([c[:, :-1].float().flatten(1, 2) for _, c in outs]))
        e = e * tmask[..., None]
        loss = torch.maximum(levels * e, (levels - 1) * e).sum((2, 3))
        best = torch.where(tmask.any(1), loss.argmin(0), len(outs) - 1)
        return torch.stack([f for f, _ in outs])[best, torch.arange(len(best), device=z.device)]

    def normalize(self, x: torch.Tensor, mask: torch.Tensor):
        """x [B, L] with NaN, mask [B, L] -> (asinh frame, center [B, 1], scale [B, 1])."""
        x0 = torch.where(mask, x, torch.zeros_like(x)).double()
        count = mask.sum(1, keepdim=True).clamp_min(1)
        mean = x0.sum(1, keepdim=True) / count
        var = (mask * (x0 - mean) ** 2).sum(1, keepdim=True) / count
        center, scale = mean, var.sqrt()
        if self.robust_norm:
            nan = torch.where(mask, x, torch.full_like(x, float("nan"))).double()
            center = nan.nanquantile(0.5, dim=1, keepdim=True).nan_to_num()
            mad = (nan - center).abs().nanquantile(0.5, dim=1, keepdim=True).nan_to_num()
            scale = torch.where(mad > 0, 1.4826 * mad, scale)
        scale = scale + 1e-5 + 1e-6 * center.abs()
        return (torch.asinh((x0 - center) / scale) * mask).float(), center, scale

    def normalize_causal(self, x: torch.Tensor, mask: torch.Tensor, patch: int):
        """x, mask [B, L], L a multiple of `patch` -> (asinh frame [B, L], center and scale
        per token [B, n_tokens]). Token j and its steps use the mean and std of the observed
        steps up to the end of token j; at the last token they are those of `normalize`."""
        B, L = x.shape
        x0 = torch.where(mask, x, torch.zeros_like(x)).double().reshape(B, L // patch, patch)
        m = mask.double().reshape(B, L // patch, patch)
        count = m.sum(-1).cumsum(1).clamp_min(1)
        mean = x0.sum(-1).cumsum(1) / count
        # Sum of squared deviations, accumulated with the shift of each token: E[x^2] - mean^2
        # loses everything to cancellation when the level dwarfs the spread.
        shift = mean[:, -1:]
        sq = ((x0 - shift[..., None]) ** 2 * m).sum(-1).cumsum(1) / count
        var = (sq - (mean - shift) ** 2).clamp_min(0)
        center, scale = mean, var.sqrt()
        scale = scale + 1e-5 + 1e-6 * center.abs()
        z = torch.asinh((x0 - center[..., None]) / scale[..., None]) * m
        return z.reshape(B, L).float(), center, scale

    def _pad(self, x: torch.Tensor, patch: Optional[int] = None) -> torch.Tensor:
        p = int(patch or self.patch)
        x = x[:, -self.max_tokens * p:]
        pad = -x.shape[1] % p
        return F.pad(x, (pad, 0), value=float("nan"))

    def _forecast_by_size(self, context, n, w, sizes) -> Dict[str, torch.Tensor]:
        """Items of one batch read at different patch sizes: one pass per size."""
        out = None
        for p in sorted(set(sizes.tolist())):
            idx = torch.nonzero(sizes == p).squeeze(1)
            wp = w[idx] if isinstance(w, torch.Tensor) and w.dim() > 0 else w
            part = self.forecast(context[idx], n, wp, patch=int(p))
            if out is None:
                out = {k: (torch.empty((len(context),) + v.shape[1:], dtype=v.dtype,
                                       device=v.device) if isinstance(v, torch.Tensor) else v)
                       for k, v in part.items()}
            for k, v in part.items():
                if isinstance(v, torch.Tensor):
                    out[k][idx] = v
        return out

    def forecast(self, context: torch.Tensor, n: Optional[int] = None, w: Optional[Scale] = None,
                 patch: Optional[int] = None, **_) -> Dict[str, torch.Tensor]:
        """context [B, L] or [B, L, 1], raw scale. `patch` forces a size, by default each item
        gets the one `choose_patch` picks."""
        n = int(n or self.prediction_length)
        context = context.squeeze(-1) if context.dim() == 3 else context
        w = 1.0 if w is None else w
        if patch is None and len(self.patches) > 1:
            sizes = self.choose_patch(torch.isfinite(context[:, -self.input_length:]))
            if len(set(sizes.tolist())) > 1:
                return self._forecast_by_size(context, n, w, sizes)
            patch = int(sizes[0])
        x = self._pad(context, patch)
        mask = torch.isfinite(x)
        if self.causal:
            z, center, scale = self.normalize_causal(x, mask, int(patch or self.patch))
            mean, std = center[:, -1:], scale[:, -1:]
        else:
            z, mean, std = self.normalize(x, mask)
        stats = self.context_stats(x, mask, mean, std, z) if self.stats is not None else None
        if self.halt and self.causal and self.loops > 1:
            q = self._halted(z, mask, n, w, stats, int(patch or self.patch), x, center, scale)
        else:
            q = self.forward_normalized(z, mask, n, w, stats, patch)
        return self._output(q, mean, std)

    def _output(self, q, mean, std) -> Dict[str, torch.Tensor]:
        """Quantiles in the asinh frame [R, n, Q_head] -> the forecast dict, raw units."""
        if len(self.levels) != len(self.quantile_levels):
            q = q[..., self.out_index]
        raw = (torch.sinh(q.clamp(-15.0, 15.0).double()) * std[:, None] + mean[:, None]).float()
        mid = len(self.quantile_levels) // 2
        return {"quantiles": q, "quantiles_denorm": raw, "quantile_levels": self.quantile_levels,
                "forecast": q[..., mid], "forecast_denorm": raw[..., mid]}

    def prepare_variates(self, context: torch.Tensor, w: Optional[Scale] = None,
                         roles: Optional[torch.Tensor] = None,
                         future: Optional[torch.Tensor] = None,
                         valid: Optional[torch.Tensor] = None):
        """context [B, V, L] raw (NaN = missing) -> the rows the blocks read, shared by
        forecast_multivariate and training: (x [B*V, L'], mask, z, center, scale, mean, std,
        w per row, layout, future (values, mask) in each row's frame or None).
        roles [B, V] or [V] (default: all targets); future [B, V, n] raw, read on the
        FUTURE_COVARIATE rows only; valid [B, V] (default: rows with an observed point)."""
        if not self.variate_layers:
            raise ValueError("a multivariate input needs a model built with variate_layers")
        B, V, L = context.shape
        x = self._pad(context.reshape(B * V, L))
        mask = torch.isfinite(x)
        if self.causal:
            z, center, scale = self.normalize_causal(x, mask, self.patch)
            mean, std = center[:, -1:], scale[:, -1:]
        else:
            z, center, scale = self.normalize(x, mask)
            mean, std = center, scale
        dev = context.device
        roles = (torch.zeros(B, V, dtype=torch.long, device=dev) if roles is None
                 else torch.as_tensor(roles, device=dev).long().expand(B, V))
        valid = mask.reshape(B, V, -1).any(-1) if valid is None else valid.to(dev).bool()
        layout = VariateLayout(V, valid, roles)
        w = 1.0 if w is None else w
        if isinstance(w, torch.Tensor) and w.dim() > 0:
            w = w.reshape(B).repeat_interleave(V)
        fut = None
        if future is not None:
            f = future.reshape(B * V, -1)
            fm = torch.isfinite(f) & (roles.reshape(-1) == FUTURE_COVARIATE)[:, None]
            fz = torch.asinh((torch.where(fm, f, torch.zeros_like(f)).double() - mean) / std)
            fut = (fz.float() * fm, fm)
        return x, mask, z, center, scale, mean, std, w, layout, fut

    def forecast_multivariate(self, context: torch.Tensor, n: Optional[int] = None,
                              w: Optional[Scale] = None, roles: Optional[torch.Tensor] = None,
                              future: Optional[torch.Tensor] = None,
                              valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """context [B, V, L] raw -> the forecast dict of forecast(), every tensor [B, V, n, ...].
        One w per item (all its variates share the rate); roles, future and valid as in
        prepare_variates. A one-variate target item gives what forecast() gives."""
        n = int(n or self.prediction_length)
        B, V, _ = context.shape
        x, mask, z, _, _, mean, std, w, layout, fut = self.prepare_variates(
            context, w, roles, future, valid)
        stats = self.context_stats(x, mask, mean, std, z) if self.stats is not None else None
        q = self.forward_normalized(z, mask, n, w, stats, layout=layout, future=fut)
        out = self._output(q, mean, std)
        return {k: v.reshape(B, V, *v.shape[1:]) if isinstance(v, torch.Tensor) else v
                for k, v in out.items()}

    def forward(self, context: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        return self.forecast(context, **kwargs)


def next_patch_targets(x, mask, center, scale, patch: int, skip: int):
    """Patch j + 1 in the frame of token j, for j < n - 1: targets and mask [B, (n-1) * patch].
    Tokens before `skip`, or with nothing observed up to them, are not scored."""
    B, L = x.shape
    n = L // patch
    nxt = torch.where(mask, x, torch.zeros_like(x)).double().reshape(B, n, patch)[:, 1:]
    c, s = center[:, :-1, None], scale[:, :-1, None]
    target = torch.asinh((nxt - c) / s).float()
    seen = mask.reshape(B, n, patch).any(-1).cumsum(1)[:, :-1] > 0
    keep = seen & (torch.arange(n - 1, device=x.device) >= skip)[None]
    m = mask.reshape(B, n, patch)[:, 1:] & keep[..., None]
    return target.nan_to_num().flatten(1), m.flatten(1)


def model_kwargs(m) -> dict:
    """The `model` block of a config -> the arguments of PatchedSSM."""
    return dict(input_length=m.seq_length, prediction_length=m.prediction_length,
                patch=m.patch, d_model=m.d_model, n_layers=m.n_layers, d_state=m.d_state,
                expand=m.expand, n_heads=m.n_heads, attention=m.attention,
                dropout=m.dropout, robust_norm=m.get("robust_norm", False),
                stats=m.get("stats", False), patches=m.get("patches", None),
                causal=m.get("causal", False), loops=m.get("loops", 1),
                mixers=m.get("mixers", None), halt=m.get("halt", False),
                halt_window=m.get("halt_window", 16),
                head_levels=QUANTILES_21 if m.get("head_quantiles", 9) == 21 else None,
                variate_layers=tuple(m.get("variate_layers", None) or ()),
                variate_qk=m.get("variate_qk", None),
                causal_horizon=m.get("causal_horizon", False),
                checkpoint=m.get("checkpoint", False), name=m.name)


def build_from_config(cfg) -> PatchedSSM:
    """Config -> model; read by the training scripts and, through `model.builder`, by the
    evaluation harness."""
    return PatchedSSM(**model_kwargs(cfg.model))
