# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The per-edge decode: a coarse warp and a certainty logit from the per-view caches, on
two Triton kernels that read the views by index (no per-edge copies).

Per edge (i, j): the certainty is the overlap head's logit per patch cell,
nearest-upsampled to the fine grid (`overlap_logits`); the warp is the arg-max of the
fine descriptors' dot product (`nn_argmax_both_idx`, over all target cells, one pass
for both directions of a pair), refined by a soft-argmax in a (2R+1)^2 window of the
`up`x finer local field around it (`window_softmax_idx`). The decode works in cells
and normalised coordinates (`cell_to_norm`), so it does not depend on the trunk's patch
size. The tests compare it with a gathered reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def cell_to_norm(c: torch.Tensor, n: int) -> torch.Tensor:
    """Cell coordinate (centres at integers) on an n-cell axis -> [-1, 1]
    (align_corners=False)."""
    return (c + 0.5) / n * 2.0 - 1.0


def overlap_logits(
    overlap, q, k, U, grid, fine_hw, edges, chunk: int, out=None
) -> torch.Tensor:
    """The certainty of `edges` [E, 2] (positions in the views of q, k, U): the overlap
    head's logit per patch cell, `chunk` edges per head call in the edges' order (its
    batched GEMM rounds by batch size), nearest-upsampled to the fine grid `fine_hw` ->
    [E, Hf, Wf, 1], in `out` when given (any device: each call's rows copied out)."""
    (Hp, Wp), (Hf, Wf) = grid, fine_hw
    e = edges.to(q.device, torch.long)
    cert = q.new_empty((len(e), Hf, Wf, 1), dtype=torch.float32) if out is None else out
    if cert.dtype != torch.float32:
        raise ValueError(f"overlap_logits out=: {cert.dtype}, not fp32")
    for s in range(0, len(e), chunk):
        ii, jj = e[s : s + chunk, 0], e[s : s + chunk, 1]
        logit = overlap(
            q.index_select(0, ii),
            k.index_select(0, jj),
            U.index_select(0, ii),
            U.index_select(0, jj),
            Hp,
            Wp,
        )
        cert[s : s + len(ii)] = F.interpolate(
            logit.permute(0, 3, 1, 2), scale_factor=Hf // Hp, mode="nearest"
        ).permute(0, 2, 3, 1)
    return cert


@triton.jit
def _nn_both_idx_kernel(
    Q,
    QV,
    KV,
    IDX,
    CIDX,
    Mq,
    Mk,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    COLS: tl.constexpr,
):
    # Per edge e, the arg-max over the key view's rows of each query row's dot product
    # (fp16 in, fp32 accumulation, the first maximum wins), the views read by index:
    # Q [S, M, D] fp16, QV/KV [E] view indices. COLS: also the column arg-max of the
    # same tiles, merged across the row blocks with one 64-bit atomic max on
    # (order-preserving float bits << 32) | (2^32 - 1 - row), so the larger value wins
    # and among equal values the smaller row (the first maximum)
    pm = tl.program_id(0)
    e = tl.program_id(1)
    offs_m = pm * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    qbase = tl.load(QV + e).to(tl.int64) * Mq * D
    kbase = tl.load(KV + e).to(tl.int64) * Mk * D
    q = tl.load(
        Q + qbase + offs_m[:, None] * D + offs_d[None, :],
        mask=offs_m[:, None] < Mq,
        other=0.0,
    )
    best = tl.full([BM], float("-inf"), tl.float32)
    bidx = tl.zeros([BM], dtype=tl.int32)
    for n0 in range(0, Mk, BN):
        offs_n = n0 + tl.arange(0, BN)
        k = tl.load(
            Q + kbase + offs_n[:, None] * D + offs_d[None, :],
            mask=offs_n[:, None] < Mk,
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k))
        s = tl.where(offs_n[None, :] < Mk, s, float("-inf"))
        tmax = tl.max(s, 1)
        targ = tl.argmax(s, 1).to(tl.int32) + n0
        upd = tmax > best
        bidx = tl.where(upd, targ, bidx)
        best = tl.where(upd, tmax, best)
        if COLS:
            sc = tl.where(offs_m[:, None] < Mq, s, float("-inf"))
            cmax = tl.max(sc, 0)
            carg = tl.argmax(sc, 0).to(tl.int64) + pm * BM
            bits = cmax.to(tl.int32, bitcast=True)
            key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).to(tl.int64)
            packed = key * 4294967296 + (4294967295 - carg)
            tl.atomic_max(CIDX + e.to(tl.int64) * Mk + offs_n, packed, mask=offs_n < Mk)
    tl.store(IDX + e.to(tl.int64) * Mq + offs_m, bidx, mask=offs_m < Mq)


@torch.no_grad()
def nn_argmax_both_idx(
    f16: torch.Tensor, ii: torch.Tensor, jj: torch.Tensor, cols: bool = True
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """f16 [S, M, D] fp16 contiguous (the views' fine descriptors), ii/jj [E] indices
    into it -> (row [E, M], col [E, M]): row[e] the arg-max over f16[jj[e]] of each row
    of f16[ii[e]], col[e] the reverse, from one pass (the kernel's comment). `cols`
    False: row only, and None. D: a power of two >= 16 (the `tl.dot` tile)."""
    M, D = f16.shape[1:]
    if not f16.is_contiguous() or f16.dtype != torch.float16 or D < 16 or D & (D - 1):
        raise ValueError(
            f"nn_argmax_both_idx: f16 {tuple(f16.shape)} {f16.dtype}: want contiguous "
            "fp16, D a power of two >= 16"
        )
    E, dev = int(ii.shape[0]), f16.device
    qv = ii.to(dev, torch.int32).contiguous()
    kv = jj.to(dev, torch.int32).contiguous()
    idx = torch.empty(E, M, dtype=torch.int32, device=dev)
    cpk = torch.full(
        (E, M if cols else 1),
        torch.iinfo(torch.int64).min,
        dtype=torch.int64,
        device=dev,
    )
    _nn_both_idx_kernel[(triton.cdiv(M, 128), E)](
        f16,
        qv,
        kv,
        idx,
        cpk,
        M,
        M,
        D=D,
        BM=128,
        BN=64,
        COLS=cols,
        num_warps=4,
        num_stages=3,
    )
    return idx.long(), 4294967295 - (cpk & 4294967295) if cols else None


@triton.jit
def _window_softmax_idx_fwd(
    l_ptr,
    qv_ptr,
    kv_ptr,
    cy_ptr,
    cx_ptr,
    out_ptr,
    n_q,
    H,
    W,
    Wq,
    up,
    hq,
    scale,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    # Per query y*Wq+x of view qv[b] (its local field's cell (up*y+hq, up*x+hq)), the
    # soft-argmax (x, y) of its scaled dot products over the (2R+1)^2 window of view
    # kv[b]'s field around (cy, cx), both by index into l_ptr [S, H, W, D] fp32; an
    # out-of-image window cell scores -1e4
    pid = tl.program_id(0)
    b = tl.program_id(1)
    offs_q = pid * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mq = offs_q < n_q
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    HWD = H.to(tl.int64) * W * D
    qbase = l_ptr + tl.load(qv_ptr + b).to(tl.int64) * HWD
    qcell = (up * (offs_q // Wq) + hq) * W + up * (offs_q % Wq) + hq
    q = tl.load(
        qbase + qcell.to(tl.int64)[:, None] * D + offs_d[None, :],
        mask=mq[:, None] & md[None, :],
        other=0.0,
    ).to(tl.float32)
    cy = tl.load(cy_ptr + b * n_q + offs_q, mask=mq, other=0)
    cx = tl.load(cx_ptr + b * n_q + offs_q, mask=mq, other=0)
    kbase = l_ptr + tl.load(kv_ptr + b).to(tl.int64) * HWD
    m_i = tl.full([BLOCK_Q], -3.0e38, tl.float32)
    l_i = tl.zeros([BLOCK_Q], tl.float32)
    ax = tl.zeros([BLOCK_Q], tl.float32)
    ay = tl.zeros([BLOCK_Q], tl.float32)
    for dy in range(-R, R + 1):
        y = cy + dy
        vy = (y >= 0) & (y < H)
        yc = tl.minimum(tl.maximum(y, 0), H - 1)
        for dx in range(-R, R + 1):
            x = cx + dx
            valid = vy & (x >= 0) & (x < W) & mq
            xc = tl.minimum(tl.maximum(x, 0), W - 1)
            kk = tl.load(
                kbase + (yc * W + xc)[:, None] * D + offs_d[None, :],
                mask=valid[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            z = tl.sum(q * kk, axis=1) * scale
            z = tl.where(valid, z, -1.0e4)
            m_new = tl.maximum(m_i, z)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(z - m_new)
            l_i = l_i * alpha + p
            ax = ax * alpha + p * dx
            ay = ay * alpha + p * dy
            m_i = m_new
    ex = cx.to(tl.float32) + ax / l_i
    ey = cy.to(tl.float32) + ay / l_i
    tl.store(out_ptr + (b * n_q + offs_q) * 2 + 0, ex, mask=mq)
    tl.store(out_ptr + (b * n_q + offs_q) * 2 + 1, ey, mask=mq)


def window_softmax_idx(
    local, qv, kv, Hq: int, Wq: int, cy, cx, R: int, scale: float
) -> torch.Tensor:
    """local [S, H, W, D] fp32 contiguous, qv/kv [B] indices into it, cy/cx [B, Hq*Wq]
    window centres (cells) -> [B, Hq*Wq, 2]: the soft-argmax of the queries
    local[qv][:, h::up, h::up] (up = H // Hq, h = (up - 1) // 2) in the windows of
    local[kv] (the kernel's comment), in cells."""
    H, W, D = local.shape[1:]
    if not local.is_contiguous() or local.dtype != torch.float32:
        raise ValueError("window_softmax_idx: want a contiguous fp32 local field")
    up = H // Hq
    B, n_q = int(qv.shape[0]), Hq * Wq
    out = torch.empty(B, n_q, 2, device=local.device, dtype=torch.float32)
    _window_softmax_idx_fwd[(triton.cdiv(n_q, 64), B)](
        local,
        qv.to(local.device, torch.int32).contiguous(),
        kv.to(local.device, torch.int32).contiguous(),
        cy.to(torch.int32).contiguous(),
        cx.to(torch.int32).contiguous(),
        out,
        n_q,
        H,
        W,
        Wq,
        up,
        (up - 1) // 2,
        float(scale),
        D=D,
        BLOCK_D=triton.next_power_of_2(D),
        R=int(R),
        BLOCK_Q=64,
        num_warps=4,
    )
    return out


def decode_pairs_idx(
    fine16,
    local,
    slots: torch.Tensor,
    radius: int,
    scale: float,
    chunk: int,
    both: bool = True,
) -> tuple:
    """The warps of the pairs whose views are the rows `slots` [P, 2] of fine16 [S, Hf,
    Wf, D] fp16 and local [S, Hk, Wk, Dl] fp32: `chunk` pairs per NN pass, each
    direction refined by its window soft-argmax -> (warp_ij, warp_ji) [P, Hf, Wf, 2] in
    normalised target coordinates. `both` False: (i -> j) only, and None."""
    Hf, Wf = fine16.shape[1], fine16.shape[2]
    up = local.shape[1] // Hf
    h = (up - 1) // 2
    Hk, Wk = local.shape[1], local.shape[2]
    dev = fine16.device
    f16 = fine16.reshape(fine16.shape[0], Hf * Wf, -1)
    P = int(slots.shape[0])
    w_ij = torch.empty(P, Hf, Wf, 2, device=dev)
    w_ji = torch.empty(P, Hf, Wf, 2, device=dev) if both else None
    slots = slots.to(dev, torch.long)

    def warp_of(xy):
        return torch.stack(
            [cell_to_norm(xy[..., 0], Wk), cell_to_norm(xy[..., 1], Hk)], -1
        ).reshape(-1, Hf, Wf, 2)

    for s in range(0, P, chunk):
        si, sj = slots[s : s + chunk, 0], slots[s : s + chunk, 1]
        row, col = nn_argmax_both_idx(f16, si, sj, cols=both)
        dirs = ((row, si, sj, w_ij), (col, sj, si, w_ji))
        for idx, a_, b_, out in dirs[: 2 if both else 1]:
            cy = up * (idx // Wf) + h
            cx = up * (idx % Wf) + h
            xy = window_softmax_idx(local, a_, b_, Hf, Wf, cy, cx, radius, scale)
            out[s : s + len(si)] = warp_of(xy)
    return w_ij, w_ji
