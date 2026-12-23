# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The looped adaptor: a trunk's own blocks applied K times over its frozen tokens,
every step interval-gated.

The trunk says which blocks and in which scope (`AdaptorLayout`: VGGT-Omega's is its
frame block then its global block, built by its own block class); the loop, the gates,
the prelude and the tap are the same for every trunk. A step runs the block's attention
and MLP branches scaled per channel by its gate (`_gated`), with the gates a function of
the step's interval [t_i, t_i+1] on linspace(0, 1, K): branch scale = raw / K, stream
scale = 1 + raw / K. A linear prelude (zero-initialised in training) maps the frozen
stream once before the loop. The tap is every step's output at the last iteration,
concatenated over channels in step order ([frame | global] = 2C for VGGT-Omega).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from dmap.pipeline.frontend import AdaptorLayout


class IntervalGate(nn.Module):
    """MLP(sinusoid(t_now), sinusoid(t_next)) -> `num_gates` x `dim` raw gates
    (attention branch, MLP branch, stream)."""

    def __init__(self, dim: int, hidden_dim: int = 64, num_gates: int = 3):
        super().__init__()
        half = hidden_dim // 2
        self.register_buffer(
            "freqs",
            torch.exp(-math.log(10000.0) * torch.arange(half).float() / half),
            persistent=False,
        )
        self.proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_gates * dim),
        )

    def _sinusoidal(self, val):
        args = val.unsqueeze(-1) * self.freqs
        return torch.cat([args.cos(), args.sin()], dim=-1)

    def raw(self, t_pair):
        with torch.autocast(device_type=t_pair.device.type, enabled=False):
            emb = torch.cat(
                [
                    self._sinusoidal(t_pair[:, 0].float()),
                    self._sinusoidal(t_pair[:, 1].float()),
                ],
                dim=-1,
            )
            return self.proj(emb.to(self.proj[0].weight.dtype)).float()


class LoopedAdaptor(nn.Module):
    """The layout's steps applied `k` times (module docstring). `dim`: the trunk's token
    width C."""

    def __init__(self, layout: AdaptorLayout, dim: int, k: int):
        super().__init__()
        self.k = int(k)
        self.scopes = tuple(scope for scope, _, _ in layout.steps)
        self.takes_pos = tuple(bool(t) for _, _, t in layout.steps)
        self.attend = layout.attend
        self.blocks = nn.ModuleList([block for _, block, _ in layout.steps])
        self.gates = nn.ModuleList([IntervalGate(dim) for _ in layout.steps])
        self.prelude = nn.Linear(dim, dim)

    def _gates(self, raw):
        d = 1.0 / float(self.k)
        a, m, o = raw.chunk(3, dim=-1)
        return torch.cat([d * (0.0 + a), d * (0.0 + m), 1.0 + d * o], dim=-1)

    def _gated(self, blk, x, s, pos):
        s_attn, s_mlp, s_out = s.unsqueeze(1).chunk(3, dim=-1)
        x = x + s_attn * blk.ls1(self.attend(blk, blk.norm1(x), pos))
        x = x + s_mlp * blk.ls2(blk.mlp(blk.norm2(x)))
        return s_out * x

    def lean_steps(self, n: int, pos, device, dtype):
        """forward's loop step by step, for DenseMatcher's lean path over `n` views:
        (loop step, scope, step, tapped) in order. A frame step's
        `step(x, a, b)` is views a:b's output, a global step's the (block, gains) of
        numerics.lean_global; `tapped`: the output joins the tap (every step of the
        last loop but the last, the stream's own)."""
        if any(t for s, t in zip(self.scopes, self.takes_pos) if s == "global"):
            raise ValueError("lean_steps: a global step with RoPE")
        pos = None if pos is None else tuple(p.to(device) for p in pos)
        yield -1, "frame", lambda x, a, b: x + self.prelude(x), False
        k, ts = self.k, torch.linspace(0.0, 1.0, self.k).tolist()
        for i in range(k):
            tp = [[ts[i], ts[i + 1] if i + 1 < k else 1.0]]
            tp = torch.tensor(tp, device=device, dtype=torch.float32)
            for s, (scope, blk) in enumerate(zip(self.scopes, self.blocks)):
                g = self._gates(self.gates[s].raw(tp)).to(dtype)
                p = pos if self.takes_pos[s] else None
                step = (
                    (
                        lambda x, a, b, blk=blk, g=g, p=p: self._gated(
                            blk, x, g.expand(b - a, -1), p
                        )
                    )
                    if scope == "frame"
                    else (blk, g[0])
                )
                yield i, scope, step, i == k - 1 and s < len(self.blocks) - 1

    def forward(self, x: torch.Tensor, pos) -> torch.Tensor:
        """x [N, T, C]: the tokens of one forward over N views -> the tap [N, T, S * C]
        of the S steps."""
        N, T, C = x.shape
        k = self.k
        ts = torch.linspace(0.0, 1.0, k).tolist()
        tokens, outs = x + self.prelude(x), [None] * len(self.blocks)
        for i in range(k):
            tp = torch.tensor(
                [[ts[i], ts[i + 1] if i + 1 < k else 1.0]],
                device=x.device,
                dtype=torch.float32,
            )
            # a frame step sees each view as a sequence [N, T, C], a global step the
            # whole view set [1, N * T, C]
            lead = [N if scope == "frame" else 1 for scope in self.scopes]
            gates = [
                self._gates(g.raw(tp)).expand(n, -1).to(x.dtype)
                for g, n in zip(self.gates, lead)
            ]
            for s, blk in enumerate(self.blocks):
                tokens = self._gated(
                    blk,
                    tokens.view(lead[s], -1, C),
                    gates[s],
                    pos if self.takes_pos[s] else None,
                )
                outs[s] = tokens.view(N, T, C)
        return torch.cat(outs, dim=-1)
