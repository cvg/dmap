# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The Jacobi-scaled dense system's largest entry, Frobenius norm and product, from two
reads of A with no n x n temporary: chol32ir's guard (`linear_solve.backward_error`)
on a GPU.

For A (n, n) fp64 and D = diag(2^-k) (k int32, from A's diagonal), A~ = D A D is formed
in registers entry by entry, (A_ij 2^-k_i) 2^-k_j, the rounding of the guard's two
ldexp passes, and never stored. The first read finds max |A~_ij| (`amax`), whose
power-of-two exponent ea the guard takes as `_unit` does; the second forms W = A~ 2^-ea
(the third ldexp's rounding: one multiply by 2^-ea) before squaring it and multiplying
xs (`norm_and_product`), so the guard's terms are the n x n form's, at its scale. One
program per BM rows reads its rows of A, BN columns at a time, into [BM, BN]
accumulators, each reduced once after the column loop: a fixed order and no atomics,
so a configuration's launch gives the same bits every run (the deterministic mode's
contract). Torch reduces the rows'.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pow2(e):
    """2^e exactly, for int32 e in [-1022, 1023]: its fp64 bit pattern."""
    return ((e + 1023).to(tl.int64) << 52).to(tl.float64, bitcast=True)


@triton.jit
def _scaled(pa, k, si, rm, c0, n, BN: tl.constexpr):
    """A~_ij = (A_ij 2^-k_i) 2^-k_j at the BN columns j from c0 of the program's rows i
    (pa: their pointers, si = 2^-k_i, rm: their mask), and the columns' mask."""
    cols = c0 + tl.arange(0, BN)
    cm = cols < n
    a = tl.load(pa + cols[None, :], mask=rm[:, None] & cm[None, :], other=0.0)
    return a * si[:, None] * _pow2(-tl.load(k + cols, mask=cm, other=0))[None, :], cm


@triton.jit(do_not_specialize=["lda", "n"])
def _amax_kernel(A, lda, k, m, n, BM: tl.constexpr, BN: tl.constexpr):
    """m_i = max_j |A~_ij| for the BM rows i of this program (A's rows lda apart, its
    columns adjacent)."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = rows < n
    si = _pow2(-tl.load(k + rows, mask=rm, other=0))
    pa = A + rows.to(tl.int64)[:, None] * lda
    acc = tl.zeros([BM, BN], tl.float64)
    for c0 in range(0, n, BN):
        w, _ = _scaled(pa, k, si, rm, c0, n, BN)
        acc = tl.maximum(acc, tl.abs(w))
    tl.store(m + rows, tl.max(acc, 1), mask=rm)


@triton.jit(do_not_specialize=["lda", "n"])
def _rows_kernel(A, lda, k, ea, xs, sq, ax, n, BM: tl.constexpr, BN: tl.constexpr):
    """sq_i = sum_j W_ij^2 and ax_i = sum_j W_ij xs_j for the BM rows i of this
    program, W_ij = A~_ij 2^-ea (ea: a pointer to it)."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = rows < n
    si = _pow2(-tl.load(k + rows, mask=rm, other=0))
    sa = _pow2(2 - tl.load(ea)) * 0.25  # 2^-ea exactly, ea in [-1021, 1024] (`_unit`'s)
    pa = A + rows.to(tl.int64)[:, None] * lda
    acc_sq = tl.zeros([BM, BN], tl.float64)
    acc_ax = tl.zeros([BM, BN], tl.float64)
    for c0 in range(0, n, BN):
        w, cm = _scaled(pa, k, si, rm, c0, n, BN)
        w = w * sa
        acc_sq += w * w
        acc_ax += w * tl.load(xs + c0 + tl.arange(0, BN), mask=cm, other=0.0)[None, :]
    tl.store(sq + rows, tl.sum(acc_sq, 1), mask=rm)
    tl.store(ax + rows, tl.sum(acc_ax, 1), mask=rm)


#: the launch: rows per program, columns per step, warps, stages; the 1-D form's best
#: worst case over n = 1024, 6000, 10050 (a 4090; the 2-D form was 4-6 % slower)
LAUNCH = {"BM": 16, "BN": 64, "num_warps": 4, "num_stages": 2}


def register_guard(register):
    """The two reductions of the fp32 factor's fp64 guard."""
    f, i = torch.float64, torch.int32
    register(_amax_kernel, (f, 0, i, f, 0), **LAUNCH)
    register(_rows_kernel, (f, 0, i, i, f, f, f, 0), **LAUNCH)


def takes(A: torch.Tensor, xs: torch.Tensor) -> bool:
    """Whether `amax` and `norm_and_product` take the system: CUDA fp64, A's columns
    adjacent, xs contiguous."""
    return (
        A.is_cuda
        and A.dtype == xs.dtype == torch.float64
        and A.stride(1) == 1
        and xs.is_contiguous()
    )


def amax(A: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """max_ij |A~_ij|, A~ = D A D, D = diag(2^-k): a 0-dim fp64 device value."""
    n = A.shape[0]
    m = torch.empty(n, dtype=torch.float64, device=A.device)
    _amax_kernel[(triton.cdiv(n, LAUNCH["BM"]),)](A, A.stride(0), k, m, n, **LAUNCH)
    return m.max()


def norm_and_product(A: torch.Tensor, k: torch.Tensor, ea: torch.Tensor, xs) -> tuple:
    """(|W|_F, W xs), W = A~ 2^-ea (ea: a 0-dim int32 device value): a 0-dim and an
    (n,) fp64 device value."""
    n = A.shape[0]
    sq = torch.empty(n, dtype=torch.float64, device=A.device)
    ax = torch.empty_like(sq)
    grid = (triton.cdiv(n, LAUNCH["BM"]),)
    _rows_kernel[grid](A, A.stride(0), k, ea, xs, sq, ax, n, **LAUNCH)
    return sq.sum().sqrt(), ax
