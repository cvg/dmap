# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The refiner's depthwise KxK convolution with its bias and ReLU, one op on Triton.

`dmatch::depthwise_conv_relu(x, weight, bias)`: x [N, C, H, W] bf16, weight
[C, 1, K, K], bias [C] -> relu(conv(x) + bias) as [N, C, H, W] NHWC-strided, stride 1,
zero padding K // 2. The taps accumulate in fp32 in a fixed order (row, then column),
the bias is added and the ReLU applied before one rounding to x's dtype (cuDNN's conv
and a separate bias and ReLU pass round twice). On CUDA the op runs the Triton kernel
below, on the CPU the reference (a torch depthwise conv in fp32). As a custom op it is
one node that torch.compile keeps inside the refiners' graphs and their CUDA graphs.

The launch configurations are pinned from an autotune on an RTX 5090 at the refiner's
six ETH3D high-res maps (two map sizes per width). No autotune runs at run time: in a
CUDA graph tree's warm-up it would benchmark inside the graph's private memory pool.

A 5x5 kernel in bf16 on a card with a pinned row configuration (`_ROWS`) runs
`_dw_relu_rows`: a program walks its column strip's input rows once and adds each row
into the five pending output rows, each output row getting its taps in the same order
from the same zero start, so the same bits. On sm_100 and later (the RTX 5090 is sm_120)
a tap is one `fma.rn.f32.bf16` (`fma_bf16`), the same fused multiply-add without the
conversions to fp32. Other dtypes run `_dw_relu`.
The weight's taps are read at its strides: a channel stride of 1 (`DepthwiseConvReLU`
stores the weight so on CUDA) gives vector loads.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _dw_relu(
    x, w, b, y, H, W, sw0, sw2, sw3,
    C: tl.constexpr, K: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr, BC: tl.constexpr,
):  # fmt: skip
    pw = tl.program_id(0)
    ph = tl.program_id(1)
    pbc = tl.program_id(2)
    NC: tl.constexpr = (C + BC - 1) // BC
    n = pbc // NC
    cs = (pbc % NC) * BC + tl.arange(0, BC)
    hs = ph * BH + tl.arange(0, BH)
    ws = pw * BW + tl.arange(0, BW)
    cm = cs < C
    ci = cs[None, None, :]
    base = n.to(tl.int64) * H * W * C
    R: tl.constexpr = K // 2
    inner = (
        (ph * BH >= R)
        & (ph * BH + BH + R <= H)
        & (pw * BW >= R)
        & (pw * BW + BW + R <= W)
    )
    FULLC: tl.constexpr = C % BC == 0
    acc = tl.zeros((BH, BW, BC), dtype=tl.float32)
    # the rows of the window in a loop (five loads in flight, not 25), unmasked loads on
    # tiles whose window lies inside the map; both branches add the same taps in order
    if FULLC and inner:
        for dy in range(K):
            hh = hs + (dy - R)
            for dx in tl.static_range(K):
                ww = ws + (dx - R)
                off = (hh[:, None, None] * W + ww[None, :, None]) * C + ci
                v = tl.load(x + base + off).to(tl.float32)
                wt = tl.load(w + cs * sw0 + dy * sw2 + dx * sw3).to(tl.float32)
                acc += v * wt[None, None, :]
    else:
        for dy in range(K):
            hh = hs + (dy - R)
            hm = (hh >= 0) & (hh < H)
            for dx in tl.static_range(K):
                ww = ws + (dx - R)
                wm = (ww >= 0) & (ww < W)
                m = hm[:, None, None] & wm[None, :, None] & cm[None, None, :]
                off = (hh[:, None, None] * W + ww[None, :, None]) * C + ci
                v = tl.load(x + base + off, mask=m, other=0.0).to(tl.float32)
                wt = tl.load(w + cs * sw0 + dy * sw2 + dx * sw3, mask=cm, other=0.0)
                acc += v * wt.to(tl.float32)[None, None, :]
    acc += tl.load(b + cs, mask=cm, other=0.0).to(tl.float32)[None, None, :]
    acc = tl.maximum(acc, 0.0)
    om = (hs < H)[:, None, None] & (ws < W)[None, :, None] & cm[None, None, :]
    ooff = (hs[:, None, None] * W + ws[None, :, None]) * C + ci
    tl.store(y + base + ooff, acc.to(y.dtype.element_ty), mask=om)


@triton.jit
def fma_bf16(v, w, acc, MX: tl.constexpr):
    """acc + v * w for a bf16 [M, N] tile v, a bf16 [N] row w (each row of v times w)
    and an fp32 acc: the product of the exact fp32 values in one fused multiply-add.
    MX: one `fma.rn.f32.bf16` (SASS FHFMA.BF16, sm_100 and later), the same bits
    without the two conversions."""
    if MX:
        r = tl.inline_asm_elementwise(
            "fma.rn.f32.bf16 $0, $1, $2, $3;", "=f,h,h,f",
            [v, tl.broadcast_to(w[None, :], v.shape), acc],
            dtype=tl.float32, is_pure=True, pack=1,
        )  # fmt: skip
    else:
        r = acc + v.to(tl.float32) * w.to(tl.float32)[None, :]
    return r


@triton.jit
def load_taps(w, cs, cm, s0, s2, s3):
    """The 25 taps of a 5x5 weight at channels cs, tap (dy, dx) at w + cs * s0 + dy * s2
    + dx * s3, each a [len(cs)] row: loaded once a program, kept in registers."""
    t = ()
    for i in tl.static_range(25):
        wq = w + cs * s0 + (i // 5) * s2 + (i % 5) * s3
        t = t + (tl.load(wq, mask=cm, other=0.0),)
    return t


@triton.jit
def load_row(x, base, r, ws, cs, cm, H, W, C: tl.constexpr):
    """Input row r at columns ws - 2 .. ws + 2 (five [len(ws), len(cs)] tiles), zero
    outside the map."""
    v = ()
    for dx in tl.static_range(5):
        ww = ws + (dx - 2)
        m = ((r >= 0) & (r < H) & (ww >= 0) & (ww < W))[:, None] & cm[None, :]
        xq = x + base + (r * W + ww)[:, None] * C + cs[None, :]
        v = v + (tl.load(xq, mask=m, other=0.0),)
    return v


@triton.jit
def add_row(v, t, a, MX: tl.constexpr):
    """Input row v (`load_row`) into the five pending output rows a: a[dy] holds the
    output row dy rows above the one v centers, so it takes v at the taps of row dy,
    column by column. An output row enters at a[0] from zero and leaves a[4] with its
    25 taps in the order of `_dw_relu` (row, then column), so with its bits."""
    a0, a1, a2, a3, a4 = a
    for dx in tl.static_range(5):
        a0 = fma_bf16(v[dx], t[dx], a0, MX)
        a1 = fma_bf16(v[dx], t[5 + dx], a1, MX)
        a2 = fma_bf16(v[dx], t[10 + dx], a2, MX)
        a3 = fma_bf16(v[dx], t[15 + dx], a3, MX)
        a4 = fma_bf16(v[dx], t[20 + dx], a4, MX)
    return a0, a1, a2, a3, a4


@triton.jit
def _dw_relu_rows(
    x, w, b, y, H, W, sw0, sw2, sw3,
    C: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr, BC: tl.constexpr,
    MX: tl.constexpr,
):  # fmt: skip
    # a program: BH output rows of a BW-wide column strip, BC channels, a 5x5 kernel.
    # It reads each input row once (the next one loaded while this one is added).
    pbc = tl.program_id(2)
    NC: tl.constexpr = (C + BC - 1) // BC
    n = pbc // NC
    cs = (pbc % NC) * BC + tl.arange(0, BC)
    cm = (cs < C) | (C % BC == 0)  # no channel mask on full tiles: vector loads
    ws = tl.program_id(0) * BW + tl.arange(0, BW)
    base = n.to(tl.int64) * H * W * C
    h0 = tl.program_id(1) * BH
    t = load_taps(w, cs, cm, sw0, sw2, sw3)
    bias = tl.load(b + cs, mask=cm, other=0.0).to(tl.float32)[None, :]
    z = tl.zeros((BW, BC), dtype=tl.float32)
    a = (z, z, z, z, z)
    v = load_row(x, base, h0 - 2, ws, cs, cm, H, W, C)
    for r in range(h0 - 2, h0 + BH + 2):
        nv = load_row(x, base, r + 1, ws, cs, cm, H, W, C)
        a = add_row(v, t, a, MX)
        o = r - 2
        if (o >= h0) & (o < H):
            out = tl.maximum(a[4] + bias, 0.0).to(y.dtype.element_ty)
            om = (ws < W)[:, None] & cm[None, :]
            tl.store(y + base + (o * W + ws)[:, None] * C + cs[None, :], out, mask=om)
        a = (z, a[0], a[1], a[2], a[3])
        v = nv


@functools.cache
def _cap(index: int) -> tuple:
    return torch.cuda.get_device_capability(index)


def card(x: torch.Tensor) -> int:
    """The major compute capability of x's card (9 the H100, 12 the RTX 5090)."""
    return _cap(x.device.index)[0]


def _check(x, weight, bias):
    """Refuses what the op would compute wrongly: an even K, another C."""
    C, K = x.shape[1], weight.shape[-1]
    if K % 2 == 0 or weight.shape != (C, 1, K, K) or bias.shape != (C,):
        raise ValueError(f"depthwise_conv_relu: {weight.shape} {bias.shape} {x.shape}")


#: (C, map of at least 2**24 values) -> (BH, BW, BC, num_warps): the autotune's picks
_CONFIGS = {
    (512, False): (4, 16, 64, 4),
    (512, True): (4, 8, 128, 4),
    (128, False): (4, 16, 64, 4),
    (128, True): (2, 16, 128, 4),
    (32, False): (8, 16, 32, 4),
    (32, True): (4, 32, 32, 4),
}

#: (card's major compute capability, C) -> (BH, BW, BC, num_warps) of `_dw_relu_rows`
#: at K = 5, measured on the refiner's maps (ncu and CUDA graph timings)
_ROWS = {
    (9, 512): (16, 8, 64, 4),
    (12, 512): (16, 16, 64, 4),
}


@torch.library.custom_op("dmatch::depthwise_conv_relu", mutates_args=())
def depthwise_conv_relu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """relu(depthwise conv(x) + bias) by the Triton kernel (module docstring)."""
    _check(x, weight, bias)
    x = x.contiguous(memory_format=torch.channels_last)
    N, C, H, W = x.shape
    K = weight.shape[-1]
    y = torch.empty_like(x)
    bf16 = x.dtype == weight.dtype == torch.bfloat16  # `fma_bf16` reads bf16 bits
    rows = _ROWS.get((card(x), C)) if K == 5 and bf16 else None
    bh, bw, bc, nw = rows or _CONFIGS.get((C, H * W * C >= 2**24), (4, 16, 64, 4))
    grid = (triton.cdiv(W, bw), triton.cdiv(H, bh), N * triton.cdiv(C, bc))
    args = (
        x,
        weight,
        bias.contiguous(),
        y,
        H,
        W,
        *(weight.stride(i) for i in (0, 2, 3)),
    )
    if rows:
        mx = card(x) >= 10
        _dw_relu_rows[grid](
            *args, C=C, BH=bh, BW=bw, BC=bc, MX=mx, num_warps=nw, num_stages=1
        )
    else:
        _dw_relu[grid](*args, C=C, K=K, BH=bh, BW=bw, BC=bc, num_warps=nw, num_stages=3)
    return y


@depthwise_conv_relu.register_kernel("cpu")
def _(x, weight, bias):
    """The reference: a torch depthwise conv in fp32, the ReLU before one rounding."""
    _check(x, weight, bias)
    K = weight.shape[-1]
    y = F.conv2d(
        x.float(), weight.float(), bias.float(), padding=K // 2, groups=x.shape[1]
    )
    return F.relu(y).to(x.dtype).contiguous(memory_format=torch.channels_last)


@depthwise_conv_relu.register_fake
def _(x, weight, bias):
    _check(x, weight, bias)
    return torch.empty_like(x, memory_format=torch.channels_last)


class DepthwiseConvReLU(nn.Module):
    """A depthwise nn.Conv2d (stride 1, padding K // 2, a bias) and the ReLU after it,
    run as `dmatch::depthwise_conv_relu`, on CUDA in bf16 (what the refiner blocks'
    autocast gives the conv), elsewhere in x's dtype. Keeps the conv's weight and bias
    under their names, on a card with a row configuration (`_ROWS`) in bf16 and the
    weight tap-major (channel stride 1, seen in the conv's shape): the layout the row
    kernel loads as vectors."""

    @staticmethod
    def accepts(conv: nn.Module) -> bool:
        """Whether the op computes the conv (the conditions below)."""
        if type(conv) is not nn.Conv2d:
            return False
        K = conv.kernel_size[0]
        return (
            conv.groups == conv.in_channels == conv.out_channels
            and K % 2 == 1
            and conv.kernel_size == (K, K)
            and conv.padding == (K // 2, K // 2)
            and conv.padding_mode == "zeros"
            and conv.stride == conv.dilation == (1, 1)
            and conv.bias is not None
        )

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        if not self.accepts(conv):
            raise ValueError(f"DepthwiseConvReLU: {conv} is not a depthwise conv")
        w, b = conv.weight, conv.bias
        if w.is_cuda and w.shape[-1] == 5 and (card(w), w.shape[0]) in _ROWS:
            with torch.no_grad():
                wt = w.to(torch.bfloat16).permute(2, 3, 1, 0).contiguous()
                w = nn.Parameter(wt.permute(3, 2, 0, 1), False)
                b = nn.Parameter(b.to(torch.bfloat16), False)
        self.weight, self.bias = w, b

    def forward(self, x):
        dt = torch.bfloat16 if x.is_cuda else x.dtype
        x = x.to(dt).contiguous(memory_format=torch.channels_last)
        return depthwise_conv_relu(x, self.weight.to(dt), self.bias.to(dt))
