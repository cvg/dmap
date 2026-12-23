# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The matcher's heads on the adaptor's tap: fine descriptors at stride patch/4, a 3x
finer local field, and the per-cell covisibility (overlap) logit of an edge. Every
dimension comes from the checkpoint (`DenseMatcher`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FineDescHead(nn.Module):
    """The tap [.., Hp, Wp, tap_dim] -> unit `dim`-d descriptors on the `up`x finer
    grid."""

    def __init__(self, tap_dim: int, up: int, dim: int, ctx: int, hidden: int):
        super().__init__()
        self.up, self.dim = up, dim
        self.ctx = nn.Conv2d(tap_dim, ctx, 3, padding=1, padding_mode="replicate")
        self.fc1 = nn.Conv2d(tap_dim + ctx, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, dim * up**2, 1)
        self.base = nn.Conv2d(tap_dim, dim, 1)

    def forward(self, tap: torch.Tensor) -> torch.Tensor:
        B, N, Hp, Wp, C = tap.shape
        with torch.autocast("cuda", enabled=False):
            x = tap.float().reshape(B * N, Hp, Wp, C).permute(0, 3, 1, 2)
            c = F.gelu(self.ctx(x))
            h = F.gelu(self.fc1(torch.cat([x, c], 1)))
            y = F.pixel_shuffle(self.fc2(h), self.up)
            y = y + F.interpolate(
                self.base(x), scale_factor=self.up, mode="bilinear", align_corners=False
            )
            y = F.normalize(y, dim=1)
        return (
            y.permute(0, 2, 3, 1)
            .reshape(B, N, Hp * self.up, Wp * self.up, self.dim)
            .contiguous()
        )


class LocalHiResHead(nn.Module):
    """Fine descriptors -> unit `dim`-d descriptors on an `up`x finer local field
    (bilinear up, then a residual conv)."""

    #: what a convolution holds beside its input and output on CUDA (cuDNN 9, measured
    #: on an RTX 5090; neither is in a trace of the forward's storages): a copy of each,
    #: and a workspace (at most 1.5 MiB measured)
    CONV_COPIES, CONV_WORKSPACE = 1, 4 * 2**20

    def __init__(self, f4_dim: int, dim: int, up: int, hidden: int):
        super().__init__()
        self.up, self.dim = up, dim
        self.fuse1 = nn.Conv2d(f4_dim, hidden, 3, padding=1, padding_mode="replicate")
        self.fuse2 = nn.Conv2d(hidden, dim, 3, padding=1, padding_mode="replicate")
        self.base = nn.Conv2d(f4_dim, dim, 1)

    def forward(self, fine: torch.Tensor) -> torch.Tensor:
        B, N, H4, W4, D = fine.shape
        H, W = self.up * H4, self.up * W4
        with torch.autocast("cuda", enabled=False):
            x = F.interpolate(
                fine.float().reshape(B * N, H4, W4, D).permute(0, 3, 1, 2),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
            y = self.base(x) + self.fuse2(F.gelu(self.fuse1(x)))
            y = F.normalize(y, dim=1)
        return y.permute(0, 2, 3, 1).reshape(B, N, H, W, self.dim).contiguous()

    def peak_bytes(self, n: int, H4: int, W4: int) -> int:
        """The fp32 bytes a forward of n views holds at its peak: the upsampled input
        and the base branch throughout, and fuse1's padded input and output, or gelu's
        input and output, or gelu's output with fuse2's padded input and output, or the
        sum and its normalized copy; a convolution's CONV_COPIES and CONV_WORKSPACE."""
        H, W, i, d = self.up * H4, self.up * W4, self.fuse1.in_channels, self.dim
        h, a, p = self.fuse1.out_channels, 4 * n * H * W, 4 * n * (H + 2) * (W + 2)
        c = 1 + self.CONV_COPIES
        conv = max(
            c * (i * p + h * a), h * a + c * (h * p + d * a), (c - 1) * (i + d) * a
        )
        return (i + d) * a + max(conv + self.CONV_WORKSPACE, 2 * h * a, 2 * d * a)


class OverlapHead(nn.Module):
    """The covisibility logit per source cell of an edge: an MLP on statistics of
    softmax(q_i k_j^T) of the `ov` readout and on the target values it attends to.

    q and k share one projection of the features and differ by the query temperature."""

    def __init__(self, in_dim: int, slot_dim: int, ov_val_dim: int, hidden: int):
        super().__init__()
        self.slot_dim = slot_dim
        self.proj = nn.Linear(in_dim, slot_dim)
        # the query temperature is sqrt(dim) * exp(log_scale), formed on the device at
        # use, as in training (a CPU exp can differ from the CUDA one in the last bit)
        self.register_buffer("log_scale", torch.zeros(()))
        self.ov_val = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, ov_val_dim))
        self.ov_mlp = nn.Sequential(
            nn.Linear(4 + ov_val_dim + 2, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def project_views(self, f: torch.Tensor):
        """f [B, N, Hp, Wp, C] -> (q, k) [B, N, M, slot_dim] of the `ov` readout, U [B,
        N, M, ov_val_dim]."""
        B, N, Hp, Wp, C = f.shape
        x = f.reshape(B, N, Hp * Wp, C)
        k = F.normalize(self.proj(x), dim=-1)
        q = k * ((float(self.slot_dim) ** 0.5) * self.log_scale.exp())
        U = F.normalize(self.ov_val(x), dim=-1)
        return q, k, U

    def forward(self, qi, kj, Ui, Uj, Hp: int, Wp: int) -> torch.Tensor:
        """qi, kj [E, M, slot_dim]; Ui, Uj [E, M, ov_val_dim] -> logit [E, Hp, Wp,
        1]."""
        M = Hp * Wp
        logM = float(torch.log(torch.tensor(float(M))))
        s_ = qi @ kj.transpose(1, 2)  # [E, M, M]
        sm = torch.softmax(s_, dim=2)
        t2 = s_.topk(2, dim=2).values
        ent = (torch.logsumexp(s_, dim=2) - (sm * s_).sum(2)) / logM
        stats = torch.stack(
            [t2[..., 0], t2[..., 0] - t2[..., 1], sm.max(2).values * M, ent], -1
        )
        v = sm @ Uj
        feats = torch.cat(
            [
                stats,
                v,
                v.norm(dim=-1, keepdim=True),
                (Ui * F.normalize(v, dim=-1)).sum(-1, keepdim=True),
            ],
            -1,
        )
        return self.ov_mlp(feats).reshape(-1, Hp, Wp, 1)
