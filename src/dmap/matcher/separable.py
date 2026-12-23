# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The refiner's block as one op on Triton: the depthwise KxK convolution with its bias
and ReLU, then the 1x1 convolution with its bias.

`dmatch::depthwise_separable(x, wd, bd, wp, bp, fp32_out)`: x [N, C, H, W] bf16, wd
[K * K, C] the depthwise taps tap-major, bd [C], wp [C, C] the 1x1 weight transposed
(input channels first), bp [C] -> conv1x1(relu(conv(x) + bd)) + bp as [N, C, H, W]
NHWC-strided, stride 1, zero padding K // 2. The depthwise part is
`dmatch::depthwise_conv_relu`'s math (the taps in fp32, row then column, the bias and
the ReLU before one rounding to bf16), and it never leaves the chip: chunk by chunk of
input channels it is the bf16 operand of a tensor-core product accumulated in fp32.
The 1x1 bias is added in fp32 before one rounding to bf16, as Inductor's 1x1 conv
template does after the depthwise op. `fp32_out` stores that bf16 value as fp32
(exact), for a block whose consumer converts its output to fp32 at once: no separate
conversion kernel follows the op. On CUDA the op runs the Triton kernel below, on the
CPU the reference (torch convolutions in fp32).

The launch configurations are pinned from an autotune on an RTX 5090 at the refiner's
ETH3D high-res maps, for 32 and 128 channels only: at 512 channels the 1x1 conv alone
keeps the tensor cores busy and the fused kernel is slower than the two kernels.

A 5x5 kernel on a card with a pinned row configuration (`ROWS`) runs `_dw_pw_rows`, the
depthwise part as `depthwise._dw_relu_rows` computes it (the taps' weights in registers,
each input row read once, the same bits as `_dw_pw`), every output row then one 1x1
product over all channels, its bias added in `_dw_pw`'s rounding (`_pw`).
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .depthwise import DepthwiseConvReLU, add_row, card, fma_bf16, load_row, load_taps


@triton.jit
def _dw_pw(
    x, wd, bd, wp, bp, z, H, W,
    C: tl.constexpr, K: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, SDY: tl.constexpr, MX: tl.constexpr,
):  # fmt: skip
    # a program: a BH x BW tile of pixels of one image, BN output channels
    ps = tl.program_id(0)
    ntw = tl.cdiv(W, BW)
    th, tw = ps // ntw, ps % ntw
    BM: tl.constexpr = BH * BW
    p = tl.arange(0, BM)
    hs = th * BH + p // BW
    ws = tw * BW + p % BW
    base = tl.program_id(2).to(tl.int64) * H * W * C
    R: tl.constexpr = K // 2
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = (th * BH >= R) & (th * BH + BH + R <= H)
    inner = inner & (tw * BW >= R) & (tw * BW + BW + R <= W)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        ks = k0 + tl.arange(0, BK)
        d = tl.zeros((BM, BK), dtype=tl.float32)
        # the depthwise op's tap order (row, then column); unmasked loads on tiles whose
        # window lies inside the map
        if inner:
            if SDY:  # the taps unrolled: the pipeliner can prefetch the 1x1 weight
                for dy in tl.static_range(K):
                    hh = hs + (dy - R)
                    for dx in tl.static_range(K):
                        off = (hh * W + ws + (dx - R)) * C
                        v = tl.load(x + base + off[:, None] + ks[None, :])
                        wt = tl.load(wd + (dy * K + dx) * C + ks)
                        d = fma_bf16(v, wt, d, MX)
            else:
                for dy in range(K):
                    hh = hs + (dy - R)
                    for dx in tl.static_range(K):
                        off = (hh * W + ws + (dx - R)) * C
                        v = tl.load(x + base + off[:, None] + ks[None, :])
                        wt = tl.load(wd + (dy * K + dx) * C + ks)
                        d = fma_bf16(v, wt, d, MX)
        else:
            for dy in range(K):
                hh = hs + (dy - R)
                hm = (hh >= 0) & (hh < H)
                for dx in tl.static_range(K):
                    ww = ws + (dx - R)
                    m = hm & (ww >= 0) & (ww < W)
                    off = (hh * W + ww) * C
                    v = tl.load(
                        x + base + off[:, None] + ks[None, :],
                        mask=m[:, None],
                        other=0.0,
                    )
                    wt = tl.load(wd + (dy * K + dx) * C + ks)
                    d = fma_bf16(v, wt, d, MX)
        d += tl.load(bd + ks).to(tl.float32)[None, :]
        a = tl.maximum(d, 0.0).to(tl.bfloat16)
        acc = tl.dot(a, tl.load(wp + ks[:, None] * C + ns[None, :]), acc)
    acc += tl.load(bp + ns).to(tl.float32)[None, :]
    pm = (hs < H) & (ws < W)
    off = (hs * W + ws) * C
    zv = acc.to(tl.bfloat16).to(z.dtype.element_ty)
    tl.store(z + base + off[:, None] + ns[None, :], zv, mask=pm[:, None])


@triton.jit
def _pw(a, wp, bp):
    """The 1x1 conv of a [M, C] bf16 tile a with its fp32 bias bp in `_dw_pw`'s
    rounding: at 32 channels Triton folds `_dw_pw`'s one-chunk loop (BK = C) and the
    bias add into one product that starts from the bias, at 128 channels it adds the
    bias after the product. Here the start, or an add Triton cannot fold (inline
    PTX)."""
    C: tl.constexpr = a.shape[1]
    bias = tl.broadcast_to(bp[None, :], (a.shape[0], C))
    if C <= 32:
        acc = tl.dot(a, wp, bias)
    else:
        acc = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [tl.dot(a, wp), bias],
            dtype=tl.float32, is_pure=True, pack=1,
        )  # fmt: skip
    return acc


@triton.jit
def _dw_pw_rows(
    x, wd, bd, wp, bp, z, H, W,
    C: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr, MX: tl.constexpr,
    CV: tl.constexpr,
):  # fmt: skip
    # a program: BH output rows of a BW-wide column strip, all channels, a 5x5 kernel
    ps = tl.program_id(0)
    ntw = tl.cdiv(W, BW)
    th, tw = ps // ntw, ps % ntw
    ws = tw * BW + tl.arange(0, BW)
    cs = tl.arange(0, C)
    if CV > 0:  # CV channels a vector: fewer channels a thread, fewer taps in registers
        cs = tl.max_contiguous(cs, CV)
    cm = (cs < C) | True  # all channels: no mask
    base = tl.program_id(1).to(tl.int64) * H * W * C
    h0 = th * BH
    t = load_taps(wd, cs, cm, 1, 5 * C, C)
    wpm = tl.load(wp + cs[:, None] * C + cs[None, :])
    bdv = tl.load(bd + cs).to(tl.float32)[None, :]
    bpv = tl.load(bp + cs).to(tl.float32)
    z0 = tl.zeros((BW, C), dtype=tl.float32)
    a = (z0, z0, z0, z0, z0)
    v = load_row(x, base, h0 - 2, ws, cs, cm, H, W, C)
    for r in range(h0 - 2, h0 + BH + 2):
        nv = load_row(x, base, r + 1, ws, cs, cm, H, W, C)
        a = add_row(v, t, a, MX)
        o = r - 2
        if (o >= h0) & (o < H):
            d = tl.maximum(a[4] + bdv, 0.0).to(tl.bfloat16)
            zv = _pw(d, wpm, bpv).to(tl.bfloat16).to(z.dtype.element_ty)
            zq = z + base + (o * W + ws)[:, None] * C + cs[None, :]
            tl.store(zq, zv, mask=(ws < W)[:, None])
        a = (z0, a[0], a[1], a[2], a[3])
        v = nv


#: (C, map of at least 2**24 values) -> (BH, BW, BN, BK, num_warps, num_stages, SDY):
#: the autotune's picks; the channels the op runs on CUDA
CONFIGS = {
    (32, False): (4, 32, 32, 32, 4, 2, 1),
    (32, True): (4, 32, 32, 32, 4, 2, 1),
    (128, False): (4, 16, 128, 64, 4, 2, 0),
    (128, True): (4, 16, 128, 64, 4, 2, 1),
}

#: (card's major compute capability, C, map of at least 2**24 values) -> (BH, BW,
#: num_warps[, CV]) of `_dw_pw_rows` at K = 5, measured on the refiner's maps (ncu and
#: CUDA graph timings); the larger 32-channel map runs `_dw_pw` faster
ROWS = {
    (9, 32, False): (32, 16, 4),
    (9, 128, False): (16, 16, 8, 4),
    (9, 128, True): (32, 16, 8, 4),
    (12, 32, False): (32, 16, 2),
    (12, 128, False): (32, 16, 8),
    (12, 128, True): (32, 16, 8),
}


def _check(x, wd, bd, wp, bp):
    """Refuses what the op would compute wrongly: an even K, other channels."""
    C = x.shape[1] if x.dim() == 4 else -1
    K = math.isqrt(wd.shape[0]) if wd.dim() == 2 else 0
    if (
        K % 2 == 0
        or wd.shape != (K * K, C)
        or bd.shape != (C,)
        or bp.shape != (C,)
        or wp.shape != (C, C)
    ):
        shapes = [tuple(t.shape) for t in (x, wd, bd, wp, bp)]
        raise ValueError(f"depthwise_separable: shapes {shapes}")


def _out(x, fp32_out):
    dt = torch.float32 if fp32_out else x.dtype
    return torch.empty_like(x, dtype=dt, memory_format=torch.channels_last)


@torch.library.custom_op("dmatch::depthwise_separable", mutates_args=())
def depthwise_separable(
    x: torch.Tensor,
    wd: torch.Tensor,
    bd: torch.Tensor,
    wp: torch.Tensor,
    bp: torch.Tensor,
    fp32_out: bool,
) -> torch.Tensor:
    """conv1x1(relu(depthwise conv(x) + bd)) + bp by the Triton kernel (module
    docstring)."""
    _check(x, wd, bd, wp, bp)
    N, C, H, W = x.shape
    cfg = CONFIGS.get((C, H * W * C >= 2**24))
    if cfg is None or {t.dtype for t in (x, wd, bd, wp, bp)} != {torch.bfloat16}:
        widths = sorted({c for c, _ in CONFIGS})
        raise ValueError(
            f"depthwise_separable: bf16 at {widths} channels on CUDA, not {x.dtype} "
            f"at {C}"
        )
    x = x.contiguous(memory_format=torch.channels_last)
    z = _out(x, fp32_out)
    wd, bd, wp, bp = (t.contiguous() for t in (wd, bd, wp, bp))
    mx = card(x) >= 10  # a tap one `fma.rn.f32.bf16` (`depthwise.fma_bf16`)
    rows = ROWS.get((card(x), C, H * W * C >= 2**24)) if wd.shape[0] == 25 else None
    if rows:
        bh, bw, nw, cv = (*rows, 0)[:4]
        grid = (triton.cdiv(W, bw) * triton.cdiv(H, bh), N)
        _dw_pw_rows[grid](
            x, wd, bd, wp, bp, z, H, W, C=C, BH=bh, BW=bw, MX=mx, CV=cv,
            num_warps=nw, num_stages=1,
        )  # fmt: skip
        return z
    bh, bw, bn, bk, nw, ns, sdy = cfg
    grid = (triton.cdiv(W, bw) * triton.cdiv(H, bh), C // bn, N)
    _dw_pw[grid](
        x, wd, bd, wp, bp, z, H, W, C=C, K=math.isqrt(wd.shape[0]),
        BH=bh, BW=bw, BN=bn, BK=bk, SDY=sdy, MX=mx, num_warps=nw, num_stages=ns,
    )  # fmt: skip
    return z


@depthwise_separable.register_kernel("cpu")
def _(x, wd, bd, wp, bp, fp32_out):
    """The reference: torch convolutions in fp32, a rounding to x's dtype after the
    ReLU and after the 1x1 bias, as the kernel rounds."""
    _check(x, wd, bd, wp, bp)
    C, K = x.shape[1], math.isqrt(wd.shape[0])
    w = wd.float().t().reshape(C, 1, K, K)
    d = F.relu(F.conv2d(x.float(), w, bd.float(), padding=K // 2, groups=C))
    w = wp.float().t().reshape(C, C, 1, 1)
    z = F.conv2d(d.to(x.dtype).float(), w, bp.float()).to(x.dtype)
    return z.to(_out(x, fp32_out).dtype).contiguous(memory_format=torch.channels_last)


@depthwise_separable.register_fake
def _(x, wd, bd, wp, bp, fp32_out):
    _check(x, wd, bd, wp, bp)
    return _out(x, fp32_out)


class DepthwiseSeparable(nn.Module):
    """A refiner block (a depthwise nn.Conv2d, its BatchNorm, a ReLU, then a 1x1
    nn.Conv2d, run in that order) as `dmatch::depthwise_separable`, the BatchNorm folded
    into the depthwise conv (eval statistics). On CUDA in bf16 (what the block's
    autocast gives the convs), elsewhere in x's dtype. `fp32_out`: the output is fp32
    (on CUDA the bf16 values). Keeps the convs under their names, their weights stored
    as the op reads them and, on CUDA, in bf16 only: no fp32 copy stays on the card."""

    @staticmethod
    def accepts(blk: nn.Module) -> bool:
        """Whether the op computes the block: the depthwise conv `DepthwiseConvReLU`
        accepts, a BatchNorm, a ReLU, a 1x1 conv with a bias from and to the same
        channels, and channels the launch configurations cover."""
        dw, pw = blk.conv_depthwise, blk.conv_pointwise
        if not DepthwiseConvReLU.accepts(dw) or type(pw) is not nn.Conv2d:
            return False
        return (
            type(blk.norm) is nn.BatchNorm2d
            and type(blk.relu) is nn.ReLU
            and pw.in_channels == pw.out_channels == dw.out_channels
            and pw.kernel_size == pw.stride == pw.dilation == (1, 1)
            and pw.padding == (0, 0)
            and pw.groups == 1
            and pw.bias is not None
            and (dw.out_channels, False) in CONFIGS
        )

    def __init__(self, blk: nn.Module, fp32_out: bool = False):
        super().__init__()
        if not self.accepts(blk):
            raise ValueError(f"DepthwiseSeparable: the op cannot compute {blk}")
        dw = fuse_conv_bn_eval(blk.conv_depthwise, blk.norm)
        pw = copy.deepcopy(blk.conv_pointwise)
        dt = torch.bfloat16 if dw.weight.is_cuda else dw.weight.dtype
        with torch.no_grad():
            for conv in (dw, pw):
                # the weight in the op's layout (_view), seen in the conv's shape
                w = self._view(conv).to(dt).contiguous()
                conv.weight = nn.Parameter(w.t().view(conv.weight.shape), False)
                conv.bias = nn.Parameter(conv.bias.to(dt), False)
        self.conv_depthwise, self.conv_pointwise, self.fp32_out = dw, pw, fp32_out

    @staticmethod
    def _view(conv):
        """The conv's weight as the op reads it: [K * K or C_in, C_out]."""
        return conv.weight.reshape(conv.out_channels, -1).t()

    def forward(self, x):
        dw, pw = self.conv_depthwise, self.conv_pointwise
        dt = torch.bfloat16 if x.is_cuda else x.dtype
        w = (self._view(dw), dw.bias, self._view(pw), pw.bias)
        x = x.to(dt).contiguous(memory_format=torch.channels_last)
        return depthwise_separable(x, *(t.to(dt) for t in w), self.fp32_out)
