# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Optional trunk numerics. All switches are off by default.

- "lean": the same blocks in the same order with less memory a token. The frame-wise
  steps (patch embedding, frame blocks, per-frame global blocks) run over chunks of
  views, a global block forms q, k and v over chunks of tokens, writes the attention
  over q (dense: HEAD_CHUNK heads at a time) and runs its projection
  and MLP over chunks, and only the last layer's special tokens are kept for the camera
  head. No numerics change beyond the GEMMs' own blocking. VGGT-Omega
  (vggt_omega.VGGTOmega.run): the dense head's cached layers are projected as they pass
  and wait on the host, and the matcher's tap and the depth come back on the host. Pi4
  (pi4.Pi4.run): the encoder, the decoder's frame and readout blocks and the heads by
  chunks of views, its global block as above.
- "offload" (with "lean", for a 32 GB card): the lean forward's residual stream
  waits in pinned host memory and passes the card by chunks; a global block keeps k
  and v on the card, q on the host, and attends HEAD_CHUNK heads at a time. Bit-equal to
  "lean" (the same ops on the same chunks).
- "asap3r": the global blocks over more than DENSE_TOKENS tokens attend by
  ASAP-3R's "improved" method (dmap.matcher.asap3r, MIT, vendored): per head, k-means
  clusters of the queries; per cluster a water-filled PPS sample of the patch keys,
  Horvitz-Thompson weighted with a ratio correction; every view's special tokens exact.
  The budget is ASAP3R_BUDGET of the tokens, at
  least ASAP3R_MIN_KEYS keys. Seed ASAP3R_SEED plus the global layer. Planned
  ASAP3R_HEADS heads at a time, the output over q.
- "asap3r_light": the same attention on fewer keys, for LoopMap. Only each view's camera
  token stays exact, the registers are sampled with the patches, and the budget is
  LIGHT_BUDGET of the tokens, at least LIGHT_MIN_KEYS keys.
A block that carries `trunk_fused` (LoopMap's, set by its backend) runs its frame step
and the per-token steps of its global block (norms, q/k norm and head split, residuals,
MLP) by upstream's fused Triton kernels in bfloat16. The global attention stays the one
the switches name.
"""

from __future__ import annotations

import functools
import types

import torch
import torch.nn.functional as F

OPTIONS = ("lean", "offload", "asap3r", "asap3r_light")
SAMPLERS = ("asap3r", "asap3r_light")
DENSE_TOKENS = 53_248  # global attention over more tokens samples
HEAD_CHUNK = 4
ASAP3R_BUDGET = 0.01  # sampled keys a query, a share of the tokens
ASAP3R_MIN_KEYS = 2_560  # at least this many
ASAP3R_SEED = 31  # global layer l plans with seed ASAP3R_SEED + l (ASAP-3R's)
ASAP3R_HEADS = 4  # heads an "asap3r" plan (bounds the plan's and the output's memory)
LIGHT_BUDGET = 0.0025  # "asap3r_light"
LIGHT_MIN_KEYS = 640
LIGHT_EXACT = 1  # its exact tokens a view: the camera token


def check(numerics) -> tuple[str, ...]:
    """The switches as a sorted tuple; an unknown one is refused by name."""
    if isinstance(numerics, str):
        numerics = [s.strip() for s in numerics.split(",") if s.strip()]
    out = tuple(sorted(set(numerics or ())))
    bad = [s for s in out if s not in OPTIONS]
    if bad:
        raise ValueError(f"trunk numerics {bad}: not among {OPTIONS}")
    if "offload" in out and "lean" not in out:
        raise ValueError("trunk numerics 'offload': the lean forward's, add 'lean'")
    if len(set(out) & set(SAMPLERS)) > 1:
        raise ValueError(f"trunk numerics {out}: one of {SAMPLERS}")
    return out


def sampler(numerics) -> str | None:
    """The sampled global attention among the switches, or None."""
    return next((s for s in check(numerics) if s in SAMPLERS), None)


def exact_tokens(method: str, P: int) -> int:
    """The leading tokens a view, of its P special ones, that `method` keeps exact."""
    return min(P, LIGHT_EXACT) if method == "asap3r_light" else P


def stock_qkv(attn, qkv: torch.Tensor, rope=None):
    """Upstream SelfAttention.compute_attention's own q, k, v (its ops, its order)."""
    B, N, _ = qkv.shape
    C = attn.qkv.in_features
    qkv = qkv.reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
    q, k, v = torch.unbind(qkv, 2)
    q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
    if attn.use_qk_norm:
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    if rope is not None:
        q, k = attn.apply_rope(q, k, rope)
    return q, k, v


def _lean_hooks(attn, qkv_fn, sampled=None, attend=None, lean=None):
    """The bound attention's two steps as the lean forward (lean_global) reads them:
    trunk_qkv, its q, k and v, and trunk_lean(L, device) -> (into, keys, dtype) over L
    tokens: the same attention written over q (sampled where it applies, else attend
    or dense SDPA), the positions where k and v go (the sampled attention's key order,
    None: token order) and their storage dtype (None: their own), from lean(L,
    device) -> (keys, dtype) (None: (None, None))."""

    def trunk_lean(L, device):
        keys, dtype = (None, None) if lean is None else lean(L, device)

        def into(q, k, v):
            kw = {} if keys is None else {"ordered": True}
            if sampled is not None and sampled(q, k, v, out=q, **kw) is not None:
                return q
            return attend_into(q, k, v, attend)

        return into, keys, dtype

    attn.trunk_qkv = qkv_fn
    attn.trunk_lean = trunk_lean


def _bind(attn, qkv_fn, sampled=None, attend=None, lean=None):
    """Bind compute_attention on this upstream SelfAttention instance (upstream stays
    unpatched): q, k, v by qkv_fn, then the sampled attention where it applies, else
    dense SDPA; the same for the lean forward
    (_lean_hooks)."""

    def core(q, k, v):
        x = None
        if sampled is not None:
            x = sampled(q, k, v)
        if x is None:
            x = (attend or F.scaled_dot_product_attention)(q, k, v)
        return x

    def compute_attention(self, qkv, attn_bias=None, rope=None):
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features
        q, k, v = qkv_fn(self, qkv, rope)
        return core(q, k, v).transpose(1, 2).reshape([B, N, C])

    attn.compute_attention = types.MethodType(compute_attention, attn)
    _lean_hooks(attn, qkv_fn, sampled, attend, lean)


def attend_into(q, k, v, attend=None):
    """Attention (default dense SDPA) of q, k, v [1, H, L, D] written over q,
    HEAD_CHUNK heads at a time (the heads are independent): the output takes no memory
    of its own (the lean forward's)."""
    fn = attend or F.scaled_dot_product_attention
    for h in range(0, q.shape[1], HEAD_CHUNK):
        e = h + HEAD_CHUNK
        q[:, h:e] = fn(q[:, h:e].to(k.device), k[:, h:e], v[:, h:e])
    return q


@functools.lru_cache(maxsize=4)  # a few layouts: each holds two [L] int64 tensors
def key_order(L: int, T: int, P: int, device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The keys of "asap3r" over L tokens of T a view: the patch keys (sampled) first,
    then every view's P special tokens (exact). The order, each token's position in it
    and the count of patch keys."""
    ids = torch.arange(L, device=device)
    special = ids % T < P
    order = torch.cat([ids[~special], ids[special]])
    pos = torch.empty_like(order)
    pos[order] = ids
    return order, pos, L - (L // T) * P


def asap3r_attention(
    q, k, v, T, P, layer, *, method="asap3r", out=None, fraction=None, grid=None, **kw
):
    """ASAP-3R's global attention (module docstring) of q, k, v [1, H, L, D] over views
    of T tokens, P special -> [1, H, L, D] (into out, q itself allowed), or None (dense)
    at most DENSE_TOKENS tokens. kw ordered: k and v in key_order's order. fraction: the
    budget's share of the tokens (None: the method's)."""
    _, H, L, _ = q.shape
    if method not in SAMPLERS:
        raise ValueError(f"asap3r_attention: method {method!r} is not ASAP-3R's")
    if L <= DENSE_TOKENS or L % T:
        return None
    light = method == "asap3r_light"
    budget = LIGHT_BUDGET if light else ASAP3R_BUDGET
    least = LIGHT_MIN_KEYS if light else ASAP3R_MIN_KEYS
    P = exact_tokens(method, P)
    f = budget if fraction is None else float(fraction)
    res = torch.empty_like(q) if out is None else out
    bf = torch.bfloat16
    from dmap.matcher.asap3r import improved_kernels as ik

    order, _, n = key_order(L, T, P, q.device)
    if not kw.get("ordered"):
        k, v = k[:, :, order], v[:, :, order]
    pct = ik.PERCENT * min(1.0, max(f * L, least) / n)
    gen = torch.Generator(device=k.device).manual_seed(ASAP3R_SEED + int(layer))
    for h in range(0, H, ASAP3R_HEADS):
        e = min(H, h + ASAP3R_HEADS)
        qh, kh, vh = (t[0, h:e].to(k.device, bf).contiguous() for t in (q, k, v))
        own = res.device != k.device  # "offload": q waits on the host, qh is a copy
        dst = qh if own else (res[0, h:e] if res.dtype == bf else None)
        o = ik.attend(qh, kh, vh, ik.make_plan(qh, kh, vh, pct, n, gen), n, L, out=dst)
        if own:
            res[0, h:e] = qh
        elif dst is None:
            res[0, h:e] = o.transpose(0, 1)
        del qh, kh, vh, o
    return res


def lean_attention(method, L, T, P, layer, device, fraction=None, grid=None):
    """Use sampled attention above DENSE_TOKENS if requested, else dense SDPA.
    Return the attention function, key positions and storage dtype for lean_global.
    """
    method = sampler(method)
    if method is None or L <= DENSE_TOKENS or L % T:
        return attend_into, None, None
    keys = key_order(L, T, exact_tokens(method, P), device)[1]

    def into(q, k, v):
        kw = {"fraction": fraction, "grid": grid, "ordered": True}
        return asap3r_attention(q, k, v, T, P, layer, method=method, out=q, **kw)

    return into, keys, torch.bfloat16


def _scales(blk):
    """A block's residual scales (ls1, ls2): VGGT-Omega's LayerScale, Pi4's
    residual_scales."""
    if hasattr(blk, "ls1"):
        return blk.ls1, blk.ls2
    rs = blk.residual_scales
    return tuple((lambda y, i=i: y if rs is None else y * rs[i]) for i in (0, 1))


def frame_step(blk, x: torch.Tensor, a: int, b: int, rope) -> None:
    """One frame block over views a:b of the stream x [N, T, C], in place: upstream's
    block, or its fused kernels (`trunk_fused`)."""
    fused = getattr(blk, "trunk_fused", None)
    xs = x[a:b].to(blk.norm1.weight.device)
    if fused is None:
        x[a:b] = blk(xs, rope)
        return
    fused.run_dense_block_inplace(blk, xs, rope, torch.bfloat16)
    if xs.device != x.device:
        x[a:b] = xs


def _fused_global(fused, blk, x, chunk, into, keys):
    """`lean_global` with upstream LoopMap's fused steps (`fused`, its module) around
    the attention `into`, q, k and v in bfloat16. "offload": each chunk's q goes to the
    host and its k and v to their places on the card."""
    attn, bf, dev = blk.attn, torch.bfloat16, blk.norm1.weight.device
    L, C = x.shape
    H = attn.num_heads
    D, host = C // H, x.device != dev
    q = torch.empty((1, H, L, D), dtype=bf, device=x.device, pin_memory=host)
    k, v = (torch.empty((1, H, L, D), dtype=bf, device=dev) for _ in range(2))
    if keys is not None:
        keys = keys.to(dev).contiguous()
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        rows = fused.layer_norm_to_bf16(x[s:e].to(dev), blk.norm1, bf)
        rows = fused.linear_bf16(rows, attn.qkv)
        if host:
            part = [k.new_empty(1, H, e - s, D) for _ in range(3)]
            fused.normalize_heads(rows, attn, part, (0, (e - s) * D, D))
            at = slice(s, e) if keys is None else keys[s:e]
            q[:, :, s:e], k[:, :, at], v[:, :, at] = part
            del part
        else:
            strides = (0, L * D, D)
            fused.normalize_heads(
                rows, attn, (q, k, v), strides, key_position=keys, first_row=s
            )
        del rows
    o = into(q, k, v)
    del q, k, v
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        xs = x[s:e].to(dev)
        y = o[:, :, s:e].to(dev, bf).transpose(1, 2).reshape(e - s, C)
        fused.finish_block_inplace(blk, xs, y, bf)
        if host:
            x[s:e] = xs


def lean_global(
    blk, x: torch.Tensor, chunk: int, gates=None, into=None, keys=None, dtype=None
):
    """One global SelfAttentionBlock (eval; or Pi4's Block) over the tokens x
    [L, C], in place: upstream's ops (norm1, qkv, the bound or stock q, k, v and
    attention, proj, ls1, norm2, mlp, ls2) with every per-token step over chunks of
    tokens, so q, k, v and the attention's output (written over q) are the only
    temporaries of length L. gates (attn, mlp, out) [3C]: a looped adaptor's step
    (LoopedAdaptor._gated). into, keys, dtype: the attention written over q, the key
    positions and the storage dtype of q, k and v (lean_attention's; into None: the
    block's binding, trunk_lean, else dense SDPA). x on the host ("offload"): its
    chunks pass the card, q waits on the host."""
    attn = blk.attn
    qkv_fn = getattr(attn, "trunk_qkv", None) or (
        _pi4_qkv if hasattr(attn, "heads") else stock_qkv
    )
    (ls1, ls2), dev = _scales(blk), blk.norm1.weight.device
    L, C = x.shape
    if into is None:
        lean = getattr(attn, "trunk_lean", None)
        into, keys, dtype = (
            (attend_into, None, None) if lean is None else lean(L, x.device)
        )
    fused = getattr(blk, "trunk_fused", None)
    if fused is not None and gates is None:
        return _fused_global(fused, blk, x, chunk, into, keys)
    q = k = v = None
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        qs, ks, vs = qkv_fn(attn, attn.qkv(blk.norm1(x[None, s:e].to(dev))), None)
        if q is None:
            H, D, odt = qs.shape[1], qs.shape[3], qs.dtype
            q = (
                torch.empty((1, H, L, D), dtype=dtype or odt, pin_memory=True)
                if x.device != dev  # "offload": q waits on the host, never on the card
                else qs.new_empty(1, H, L, D, dtype=dtype or odt)
            )
            k, v = (t.new_empty(1, H, L, D, dtype=dtype or t.dtype) for t in (ks, vs))
        q[:, :, s:e] = qs
        at = slice(s, e) if keys is None else keys[s:e]
        k[:, :, at], v[:, :, at] = ks.to(k.dtype), vs.to(v.dtype)
        del qs, ks, vs
    o = into(q, k, v)
    del q, k, v
    a, m, g = (None,) * 3 if gates is None else gates.chunk(3, dim=-1)
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        # the attention's output in the dtype of q, k, v (ASAP-3R's is bfloat16)
        y = attn.proj(o[:, :, s:e].to(dev, odt).transpose(1, 2).reshape(1, e - s, C))
        if gates is None:
            xa = x[None, s:e].to(dev) + ls1(y)
            x[s:e] = (xa + ls2(blk.mlp(blk.norm2(xa))))[0]
        else:
            xa = x[None, s:e].to(dev) + a * ls1(y)
            x[s:e] = (g * (xa + m * ls2(blk.mlp(blk.norm2(xa)))))[0]


# --------------------------------------------------------------------------- apply


class State:
    """What the bound attentions read at each forward: the tokens a view, and the
    sampled attention's budget share (None: ASAP3R_BUDGET)."""

    tokens_per_view: int | None = None
    sample_fraction: float | None = None
    grid: tuple[int, int] | None = None
    calls: int = 0  # Pi4's global block calls in this forward: its layer


def check_fraction(fraction, numerics) -> float | None:
    """A trunk's `sample_fraction`: None, or a share in (0, 1] beside a sampler."""
    if fraction is None:
        return None
    if sampler(numerics) is None:
        raise ValueError(
            f"sample_fraction {fraction}: the sampled attention's budget, it needs "
            f"one of {SAMPLERS}"
        )
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"sample_fraction {fraction}: a share in (0, 1]")
    return float(fraction)


def _bind_asap3r(attn, method, state: State, n_special: int, layer, bind):
    """bind(attn, sampled, lean) with ASAP-3R's `method` at global layer `layer` (an
    int, or a callable that gives it at each call); the lean forward stores q, k and v
    in bfloat16 where the sampler runs, else in their own dtypes (_lean_hooks)."""

    def sampled(q, k, v, out=None, ordered=False):
        T = state.tokens_per_view
        if T is None:
            raise RuntimeError(f"{method}: the forward did not set its tokens")
        kw = {"fraction": state.sample_fraction, "grid": state.grid, "ordered": ordered}
        i = layer() if callable(layer) else layer
        return asap3r_attention(q, k, v, T, n_special, i, method=method, out=out, **kw)

    def lean(L, device):
        T = state.tokens_per_view
        if L <= DENSE_TOKENS or L % T:  # dense: q, k and v in their own dtypes
            return None, None
        keys = key_order(L, T, exact_tokens(method, n_special), device)[1]
        return keys, torch.bfloat16

    bind(attn, sampled, lean)


def apply_vggt_omega(aggregator, numerics, state: State) -> dict:
    """The switches on VGGT-Omega's Aggregator (its DINOv3 encoder, frame blocks and
    inter-frame blocks), in place; what was changed, by count."""
    numerics = check(numerics)
    done = {}
    attend = None
    qkv_fn = stock_qkv
    bound = set()
    method = sampler(numerics)
    if method is not None:
        n_special = int(aggregator.patch_token_start)
        for i, kind in enumerate(aggregator.inter_frame_attention_types):
            if kind != "global":
                continue
            attn = aggregator.inter_frame_blocks[i].attn
            # ASAP-3R's layer: the global blocks' own count
            _bind_asap3r(
                attn,
                method,
                state,
                n_special,
                len(bound),
                lambda a, s, lean: _bind(a, qkv_fn, s, attend, lean),
            )
            bound.add(id(attn))
        done[f"{method}_blocks"] = len(bound)
    return done


def _pi4_qkv(attn, qkv: torch.Tensor, rotary=None):
    """Pi4's Attention q, k, v (no grid positions) by its ops and its order: the head
    split, LayerNorm of q and k cast to v's dtype, rotary in float32 over the last
    len(sin) tokens."""
    B, N, _ = qkv.shape
    H = attn.heads
    q, k, v = qkv.reshape(B, N, 3, H, -1).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = attn.q_norm(q).to(v.dtype), attn.k_norm(k).to(v.dtype)
    if rotary is not None:
        sin, cos = rotary
        P = N - sin.shape[0]

        def rot(x):
            s = x[:, :, P:].float()
            a, b = s.chunk(2, dim=-1)
            s = s * cos + torch.cat((-b, a), dim=-1) * sin
            return torch.cat((x[:, :, :P], s.to(x.dtype)), dim=2)

        q, k = rot(q), rot(k)
    return q, k, v


def _bind_pi4(attn, sampled=None, lean=None):
    """Keep upstream grid positions and bind global attention on this instance."""
    upstream = type(attn).forward

    def qkv_fn(self, qkv, rotary=None):
        return _pi4_qkv(self, qkv, rotary)

    def forward(self, features, positions=None, rotary=None):
        if positions is not None:
            return upstream(self, features, positions, rotary)
        B, N, C = features.shape
        q, k, v = qkv_fn(self, self.qkv(features), rotary)
        x = sampled(q, k, v) if sampled is not None else None
        if x is None:
            x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))

    attn.forward = types.MethodType(forward, attn)
    _lean_hooks(attn, qkv_fn, sampled, lean=lean)


def apply_pi4(model, numerics, state: State, n_special: int) -> dict:
    """Bind sampled attention to the global decoder block when requested."""
    numerics = check(numerics)
    done = {}
    g = model.geometry_decoder.global_block.attn
    method = sampler(numerics)
    if method is not None:
        # ASAP-3R on Pi4's one global block, run once a decoder iteration:
        # its layer is the iteration, the call's count in this forward (state.calls)
        n_iter = len(model.geometry_decoder.frame_gates.encoding)

        def layer():
            i, state.calls = state.calls, state.calls + 1
            return i % n_iter

        _bind_asap3r(
            g,
            method,
            state,
            n_special,
            layer,
            _bind_pi4,
        )
        done[f"{method}_blocks"] = 1
    return done
