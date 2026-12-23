# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Local correlation on Triton (forward only): the refiner's `(2r+1)^2` correlations of
each source feature with the target features sampled bilinearly around its warp.

Tensor contract (that of RoMa's CUDA `local_corr`): im_A (B, HW, C), im_B (B, H, W, C),
warp (B, HW, K, 2) sample positions; out (B, HW, K). With `normalized_coords` the
positions are in [-1, 1] and are converted to pixels first.

The kernel is two passes. The K samples of one source pixel are a regular `P x P`
integer grid (P = 2r+1) sharing one fractional offset, so their bilinear taps span one
`(P+1)^2` window: pass 1 contracts each window pixel with the source feature over C once
(about 3x fewer contractions than 4 taps x K samples), pass 2 combines those scalars
bilinearly. Pass 1 reads only sample 0 (the window's corner) of each source pixel: a
warp whose samples are NOT such a grid gives wrong results. The refiner builds the
samples as the warp plus an integer window, so the grid holds by construction.

Tuning was measured on captured smooth-flow warps (ETH3D), where each window's taps
share a few cache lines; random warps rank kernel designs differently, so benchmark this
op on captured tensors only.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _p1f(
    im_A,
    im_Bf,
    warp,
    cw,
    BHW,
    HW,
    HHW,
    H,
    W,
    C,
    K,
    sA_m,
    sA_c,
    sBf_p,
    sBf_c,
    sW_m,
    sW_k,
    sW_d,
    sCW_m,
    sCW_p,
    WS: tl.constexpr,
    WS2: tl.constexpr,
    WS2P: tl.constexpr,
    BLOCK_M: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = m < BHW
    bb = m // HW
    x = tl.load(warp + m * sW_m + 0 * sW_d, mask=mm, other=0.0) - 0.5
    y = tl.load(warp + m * sW_m + 1 * sW_d, mask=mm, other=0.0) - 0.5
    x0 = tl.floor(x).to(tl.int32)
    y0 = tl.floor(y).to(tl.int32)
    pg = tl.arange(0, WS2P)
    pm = pg < WS2  # WS2 padded to a power of two, masked
    gy = y0[:, None] + (pg // WS)[None, :]
    gx = x0[:, None] + (pg % WS)[None, :]
    inb = mm[:, None] & pm[None, :] & (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)
    base = bb[:, None] * HHW + gy * W + gx
    cv = tl.arange(0, VEC)
    acc = tl.zeros((BLOCK_M, WS2P), dtype=tl.float32)
    for c0 in range(0, C, VEC):
        cc = c0 + cv
        cmask = cc < C
        av = tl.load(
            im_A + m[:, None] * sA_m + cc[None, :] * sA_c,
            mask=mm[:, None] & cmask[None, :],
            other=0.0,
        )[:, None, :]
        v = tl.load(
            im_Bf + base[:, :, None] * sBf_p + (cc * sBf_c)[None, None, :],
            mask=inb[:, :, None] & cmask[None, None, :],
            other=0.0,
        )
        acc += tl.sum(av * v, axis=2)
    tl.store(
        cw + m[:, None] * sCW_m + pg[None, :] * sCW_p,
        acc,
        mask=mm[:, None] & pm[None, :],
    )


@triton.jit
def _p2f(
    warp,
    cw,
    out,
    BHW,
    K,
    sW_m,
    sW_k,
    sW_d,
    sCW_m,
    sCW_p,
    sO_m,
    sO_k,
    WS: tl.constexpr,
    P: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = m < BHW
    x = tl.load(warp + m * sW_m + 0 * sW_d, mask=mm, other=0.0) - 0.5
    y = tl.load(warp + m * sW_m + 1 * sW_d, mask=mm, other=0.0) - 0.5
    xf = x - tl.floor(x)
    yf = y - tl.floor(y)
    w00 = (1 - yf) * (1 - xf)
    w01 = (1 - yf) * xf
    w10 = yf * (1 - xf)
    w11 = yf * xf
    k = tl.arange(0, BLOCK_K)
    km = k < K
    base = (k // P) * WS + (k % P)
    full = mm[:, None] & km[None, :]
    cwb = cw + m[:, None] * sCW_m
    c00 = tl.load(cwb + base[None, :] * sCW_p, mask=full, other=0.0)
    c01 = tl.load(cwb + (base + 1)[None, :] * sCW_p, mask=full, other=0.0)
    c10 = tl.load(cwb + (base + WS)[None, :] * sCW_p, mask=full, other=0.0)
    c11 = tl.load(cwb + (base + WS + 1)[None, :] * sCW_p, mask=full, other=0.0)
    o = (
        w00[:, None] * c00
        + w01[:, None] * c01
        + w10[:, None] * c10
        + w11[:, None] * c11
    )
    tl.store(out + m[:, None] * sO_m + k[None, :] * sO_k, o, mask=full)


def corr_forward(
    im_A: torch.Tensor, im_B: torch.Tensor, warp: torch.Tensor
) -> torch.Tensor:
    """im_A (B, HW, C), im_B (B, H, W, C), warp (B, HW, K, 2) pixel positions, K a
    square -> (B, HW, K) float32."""
    B, HW, C = im_A.shape
    _, H, W, _ = im_B.shape
    K = warp.shape[2]
    P = round(K**0.5)
    if P * P != K:
        raise ValueError(
            f"corr_forward: K = {K} samples is not a (2r+1)^2 window (the two-pass "
            "kernel needs one)"
        )
    out = torch.empty((B, HW, K), device=im_A.device, dtype=torch.float32)
    WS = P + 1
    BHW = B * HW
    WS2 = WS * WS
    WS2P = triton.next_power_of_2(WS2)
    Af = im_A.reshape(BHW, C)
    Bf = im_B.reshape(B * H * W, C)
    Wf = warp.reshape(BHW, K, 2)
    of = out.reshape(BHW, K)
    cw = torch.empty((BHW, WS2), device=im_A.device, dtype=torch.float32)
    # pinned per channel count from a sweep over 6 ETH3D scenes (an autotune overfits to
    # its first input)
    BM1, VEC, nw1 = (8, 8, 2) if C >= 128 else (16, 8, 4)
    _p1f[((BHW + BM1 - 1) // BM1,)](
        Af,
        Bf,
        Wf,
        cw,
        BHW,
        HW,
        H * W,
        H,
        W,
        C,
        K,
        Af.stride(0),
        Af.stride(1),
        Bf.stride(0),
        Bf.stride(1),
        Wf.stride(0),
        Wf.stride(1),
        Wf.stride(2),
        cw.stride(0),
        cw.stride(1),
        WS=WS,
        WS2=WS2,
        WS2P=WS2P,
        BLOCK_M=BM1,
        VEC=VEC,
        num_warps=nw1,
        num_stages=1,
    )
    _p2f[((BHW + 16 - 1) // 16,)](
        Wf,
        cw,
        of,
        BHW,
        K,
        Wf.stride(0),
        Wf.stride(1),
        Wf.stride(2),
        cw.stride(0),
        cw.stride(1),
        of.stride(0),
        of.stride(1),
        WS=WS,
        P=P,
        BLOCK_M=16,
        BLOCK_K=triton.next_power_of_2(K),
        num_warps=4,
        num_stages=1,
    )
    return out


def local_corr(
    im_A: torch.Tensor,
    im_B: torch.Tensor,
    warp: torch.Tensor,
    normalized_coords: bool = False,
) -> torch.Tensor:
    """The bilinear local correlation (module docstring); `normalized_coords`: warp in
    [-1, 1], else in pixels."""
    if normalized_coords:
        H, W = im_B.shape[-3:-1]
        warp = torch.stack(
            (W * (warp[..., 0] + 1) / 2, H * (warp[..., 1] + 1) / 2), dim=-1
        )
    return corr_forward(im_A.contiguous(), im_B.contiguous(), warp.contiguous())
