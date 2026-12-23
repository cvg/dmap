# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The dense matcher: a looped adaptor over a frozen trunk's tokens, three heads and the
per-edge decode.

    trunk tokens of one forward (TrunkTokens: the stream entering the tap block,
    special tokens first)
      -> LoopedAdaptor (the trunk's own blocks, K steps, interval-gated)
      -> the tap [N, T, S*C], special tokens dropped
      -> mv_proj -> per-view covisibility features
         FineDescHead -> fine descriptors (`up`x the patch grid)
      -> per edge: local_slots.decode_slotted -> Matches("logit") on the fine grid
         (LocalHiResHead's finer local field per group of 8 views, in device slots)

The weights are one file converted from a training checkpoint: its state dict
and its `meta`, which names the trunk the adaptor was trained on (a matcher means
nothing on another trunk's tokens), the loop count, the layout's scopes and every head
dimension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from dmap.pipeline.frontend import Matches, TrunkTokens

from .adaptor import LoopedAdaptor
from .heads import FineDescHead, LocalHiResHead, OverlapHead
from .local_slots import decode_slotted
from .weights import check_file

FORMAT = "dmap.matcher/1"


@dataclass(frozen=True)
class ViewCache:
    """What the decode reads of one forward's views: the overlap readout's q / k / U per
    patch cell, the fine descriptors `fine` [N, Hf, Wf, D] and the patch grid (Hp, Wp).
    The local field is computed by the decode, per group of views (`local_field`)."""

    q: torch.Tensor
    k: torch.Tensor
    U: torch.Tensor
    fine: torch.Tensor
    grid: tuple[int, int]


class DenseMatcher(nn.Module):
    """The matcher of a checkpoint's `meta` on a trunk's layout (module docstring)."""

    supports_slot_budget = True
    LOCAL_GROUP = 8  # views per LocalHiResHead call (its peak memory)
    LEAN_VIEWS = 64  # views a chunk of _lean_view_caches' frame steps and heads
    LEAN_TOKENS = 1 << 16  # tokens a chunk of its global steps' per-token steps

    def __init__(self, layout, meta: dict):
        super().__init__()
        fine, local, ov = meta["fine"], meta["local"], meta["overlap"]
        tap_dim = meta["dim"] * (len(meta["layout"]) if _tap(meta) == "steps" else 1)
        make = LoopedAdaptor if layout.adaptor is None else layout.adaptor
        self.adaptor = make(layout, meta["dim"], meta["k"])
        self.mv_proj = nn.Sequential(
            nn.LayerNorm(tap_dim), nn.Linear(tap_dim, ov["in_dim"])
        )
        self.overlap = OverlapHead(
            ov["in_dim"], ov["slot_dim"], ov["ov_val_dim"], ov["hidden"]
        )
        self.fine = FineDescHead(
            tap_dim, fine["up"], fine["dim"], fine["ctx"], fine["hidden"]
        )
        self.local = LocalHiResHead(
            fine["dim"], local["dim"], local["up"], local["hidden"]
        )
        self.radius = int(local["radius"])
        self.register_buffer("fine_local_log_scale", torch.zeros(()))

    def local_scale(self) -> float:
        return float(torch.exp(self.fine_local_log_scale.clamp(0.0, math.log(1000.0))))

    @torch.inference_mode()
    def view_caches(self, tokens: TrunkTokens) -> ViewCache:
        """The tokens of ONE forward over N views -> their caches (bf16 autocast for the
        adaptor, as trained); a lean forward's (numerics "lean") by
        _lean_view_caches."""
        if "lean" in tokens.numerics:
            return self._lean_view_caches(tokens)
        N, (Hp, Wp), sp = tokens.n_views, tokens.grid, tokens.n_special
        if N == 0:
            raise RuntimeError("view_caches requires at least one view")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xm = self.adaptor(tokens.tokens, tokens.pos)
            xm = xm[:, sp:, :].reshape(1, N, Hp, Wp, -1)
            fmv = self.mv_proj(xm)
        fine = self.fine(xm)  # [1, N, Hf, Wf, D]
        q, k, U = self.overlap.project_views(fmv.float())
        del xm, fmv  # both readouts have been consumed by the descriptor heads
        return ViewCache(q=q[0], k=k[0], U=U[0], fine=fine[0], grid=(Hp, Wp))

    def local_field(self, fine: torch.Tensor) -> torch.Tensor:
        """The fine descriptors [n, Hf, Wf, D] of one group of views (at most
        LOCAL_GROUP) -> their local field [n, up*Hf, up*Wf, Dl] (fp32, one head
        call)."""
        return self.local(fine[None])[0].float()

    def local_shape(self, Hf: int, Wf: int) -> tuple[int, int, int]:
        """A view's local field (H, W, Dl) on the fine grid Hf x Wf (local_field's)."""
        return self.local.up * Hf, self.local.up * Wf, self.local.dim

    def local_peak_bytes(self, n: int, Hf: int, Wf: int) -> int:
        """The bytes a local_field call of n views holds at its peak."""
        return self.local.peak_bytes(n, Hf, Wf)

    def _lean_view_caches(self, tokens: TrunkTokens) -> ViewCache:
        """view_caches over a large view set, the tokens of a forward under
        numerics "lean" (`TrunkTokens.numerics`), maybe on the host: the adaptor's
        loop step by step (its `lean_steps`), its frame steps and the heads over chunks
        of LEAN_VIEWS views, its global steps by numerics.lean_global (the trunk's
        sampler and fraction above DENSE_TOKENS, layer 1000 + loop step, else dense),
        the tapped step outputs on the host. view_caches' ops but for the GEMMs'
        blocking (bit-equal up to LEAN_VIEWS views of at most LEAN_TOKENS tokens).
        Numerics "offload": the stream waits in pinned host memory."""
        from .backends import numerics as nm

        numerics, ad = tokens.numerics, self.adaptor
        if getattr(ad, "lean_steps", None) is None:
            raise ValueError(f"lean view caches: {type(ad).__name__} has no lean_steps")
        N, (Hp, Wp), sp = tokens.n_views, tokens.grid, tokens.n_special
        dev = self.fine_local_log_scale.device
        if "offload" in numerics:
            x = torch.empty(tokens.tokens.shape, pin_memory=True)
            x.copy_(tokens.tokens)
        else:
            x = tokens.tokens.to(dev, torch.float32, copy=True)
        T, C = x.shape[1:]
        spans = [(a, min(N, a + self.LEAN_VIEWS)) for a in range(0, N, self.LEAN_VIEWS)]
        outs, method, xs = [], nm.sampler(numerics), None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, scope, step, tapped in ad.lean_steps(N, tokens.pos, dev, x.dtype):
                if scope == "frame":
                    for a, b in spans:
                        xs = x[a:b].to(dev)
                        x[a:b] = step(xs, a, b)
                else:
                    att = nm.lean_attention(
                        method,
                        N * T,
                        T,
                        sp,
                        1000 + i,
                        dev,
                        tokens.sample_fraction,
                        (Hp, Wp),
                    )
                    nm.lean_global(
                        step[0], x.view(N * T, C), self.LEAN_TOKENS, step[1], *att
                    )
                if tapped:
                    outs.append(x.to("cpu", copy=True))
        del xs  # a view of the stream on the device (the last frame step's chunk)
        q = kk = U = fine = None
        for a, b in spans:
            xm = torch.cat([o[a:b].to(dev) for o in outs] + [x[a:b].to(dev)], dim=-1)
            xm = xm[:, sp:, :].reshape(1, b - a, Hp, Wp, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fmv = self.mv_proj(xm)
            f = self.fine(xm)[0]
            qq, kq, uu = (t[0] for t in self.overlap.project_views(fmv.float()))
            if q is None:
                q, kk, U, fine = (
                    t.new_empty((N, *t.shape[1:])) for t in (qq, kq, uu, f)
                )
            q[a:b], kk[a:b], U[a:b], fine[a:b] = qq, kq, uu, f
            del xm, fmv, f, qq, kq, uu
        del x, outs
        return ViewCache(q=q, k=kk, U=U, fine=fine, grid=(Hp, Wp))

    @torch.inference_mode()
    def decode(
        self,
        cache: ViewCache,
        edges: torch.Tensor,
        *,
        chunk: int = 4,
        out=None,
        slot_budget=None,
    ) -> Matches:
        """edges [E, 2] (source, target) as positions in the cache's views ->
        Matches("logit") on the fine grid (local_slots.decode_slotted). `out`: the
        (warp [E, Hf, Wf, 2], logit [E, Hf, Wf, 1]) fp32 tensors to write, on any
        device (pinned host memory, say): the same bits. `slot_budget` caps the
        device bytes for local fields, with room for at least one pair."""
        w, c, _ = decode_slotted(
            self, cache, edges, chunk, out=out, slot_budget=slot_budget
        )
        return Matches(w, c, "logit")


#: the adaptor's tap: "steps", every step's output concatenated (the looped adaptor's);
#: "last", the last step's output (a trunk's own loop, `AdaptorLayout.adaptor`)
TAPS = ("steps", "last")


def _tap(meta: dict) -> str:
    """The checkpoint's tap; a file converted before the key existed taps every step."""
    tap = meta["tap"] if "tap" in meta else "steps"
    if tap not in TAPS:
        raise ValueError(f"matcher tap {tap!r}: one of {TAPS}")
    return tap


def _check_meta(meta: dict, trunk, layout) -> None:
    if meta["trunk"] != trunk.name:
        raise ValueError(
            f"matcher trained on trunk {meta['trunk']!r}, not {trunk.name!r}: its "
            "adaptor and heads read that trunk's tokens"
        )
    if (layout.adaptor is None) != (_tap(meta) == "steps"):
        raise ValueError(
            f"matcher tap {_tap(meta)!r} on trunk {trunk.name!r}'s layout "
            f"({'its own' if layout.adaptor is not None else 'the looped'} adaptor): "
            "the looped adaptor taps every step, a trunk's own loop its last"
        )
    scopes = [s for s, _, _ in layout.steps]
    if meta["dim"] != trunk.dim or meta["layout"] != scopes:
        raise ValueError(
            f"matcher layout {meta['layout']} x {meta['dim']} != trunk {trunk.name!r} "
            f"{scopes} x {trunk.dim}"
        )
    fine, local = meta["fine"], meta["local"]
    d = fine["dim"]
    if d < 16 or d & (d - 1) or local["up"] % 2 != 1 or local["radius"] < 1:
        raise ValueError(
            f"matcher heads {fine} / {local}: the decode needs a fine dim that is a "
            "power of two >= 16, an odd local up factor and a window radius >= 1"
        )


def load_matcher(
    weights: str | Path, trunk, *, device: str = "cuda", verify: bool = False
) -> DenseMatcher:
    """The matcher of a converted checkpoint for `trunk` (a `Trunk`: its name, dim and
    layout), on `device`. `verify`: check the file's sha256 against the weights registry
    (dmap.matcher.weights)."""
    path = Path(weights)
    check_file(path, sha256=verify)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError(
            f"{path}: not a converted matcher ({FORMAT}); use one of the matcher "
            "weights files listed in THIRD_PARTY.md"
        )
    meta, layout = ck["meta"], trunk.layout()
    _check_meta(meta, trunk, layout)
    m = DenseMatcher(layout, meta)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.to(device).eval()
