# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The fused projective depth caster: hand-written Triton kernels that cast every pixel
of a source view onto the depth maps of its candidate views (frozen pinhole cameras),
for the dense pipeline's fusion stage (`dmap.depth.fusion`).

    look      project c + r d into view j: bilinear depth and validity, nearest depth
              and precision (grid_sample's index and weight formulas, zero padding,
              align_corners False) and the depth-edge test
    cast      look, then `iters` fixed-point ray / depth-map intersection steps and the
              converge test; per pair the gain, the source-unit residual, the sigma
              gate, the support / violation / occlusion counts, the disagreement, the
              nearest supporter and a top-4 of the most certain estimates; per pixel
              the one-sided vote and the weighted median (`fuse`)
    rescue    per (pixel, hypothesis) the support and violation counts over the views,
              the argmax in torch (`rescue`)
    cand      per (coarse pixel, view) the first-look hit, counted per (i, j) with
              integer atomics (`candidate_views`)

The arithmetic follows the reference engine op by op: IEEE div and sqrt, libdevice log,
exp, rint and rsqrt, no FMA contraction (`enable_fp_fusion=False`) except the explicit
`tl.fma` where the reference's own kernels contract. The ray directions are cuBLAS
products, taken at IEEE precision through `fp32_matmul`, so no process-wide
TF32 setting reaches them. Depth maps live on an (H, W) grid whose cell centre c maps to
camera pixel (c + 0.5) * w / W, depth is camera z, sigma is relative (log depth) and
inf means unconstrained.

Cameras are pinhole (K, R, t cam_from_world, size (w, h)), or carry a `Lens` beyond K:
its lift replaces `_rays`'s (the ray of a grid cell, on the host) and its record, read
by `_lens` beside `_cams`'s 18 scalars, `_look`'s projection (the pixel of a world
point), selected by the constexpr `LENS` (`LENS_PINHOLE` compiles the pinhole's
arithmetic alone). A shutter model would enter the same way.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from dsolve.precision import fp32_matmul


#: the kernels' fp32 contract: no FMA contraction beyond the explicit `tl.fma`
FP = dict(enable_fp_fusion=False)
BLOCK, NUM_WARPS, RESCUE_BLOCK = 128, 4, 256
#: torch divides by a host scalar as a * (1 / b) with 1 / b in fp32: s / sqrt(2) is
#: s * this
INV_SQRT2 = float(np.float32(1.0) / np.float32(math.sqrt(2.0)))
#: the casters' lens kinds (`LENS`): the pinhole (K alone, no `Lens`) and the
#: perspective family's distortion (`Lens`)
LENS_PINHOLE, LENS_PERSPECTIVE = 0, 1
#: a lens record's float32 values a view: the distortion's four, then the reach
LENS_WIDTH = 5


@dataclass(frozen=True)
class Lens:
    """The cameras' lens beyond K, for the casters: `kind` (`LENS_PERSPECTIVE`: OPENCV's
    radial k1, k2 and tangential p1, p2 on the normalised point x = X / Z, the focal
    lengths and principal point K's), per view the record `values` (n, `LENS_WIDTH`)
    float32 (k1, k2, p1, p2, reach: a point projects only where x^2 + y^2 < reach),
    `lift(i, u, v) -> (x, y, valid)` the z = 1 rays of view i's pixels (float64
    tensors), and `domain` (n, H, W) bool the cells whose pixel lifts: every caster
    reads a cell outside it as no depth."""

    kind: int
    values: torch.Tensor
    lift: Callable
    domain: torch.Tensor | None  # None after masking the input depths

    def __post_init__(self):
        if self.kind != LENS_PERSPECTIVE:
            raise ValueError(
                f"Lens.kind={self.kind}: the casters project a lens of kind "
                f"LENS_PERSPECTIVE ({LENS_PERSPECTIVE}) only, the pinhole as no Lens "
                "(lens=None, K alone)"
            )


@dataclass(frozen=True)
class CastConfig:
    """The caster's settings. Defaults: the dense chain's fusion (source-unit residuals,
    the sigma gate clamp(3 sqrt(s_own^2 + s_hit^2 + 0.002^2), 0.05, 0.25), four
    fixed-point steps, the four most certain estimates)."""

    assoc: float = 0.05  # same-surface |log ratio|: fixed gate, overlap
    iters: int = 4  # fixed-point steps of the ray / depth-map intersection
    converge: float = 1e-3  # the intersection closes to this log ratio
    k_best: int = 4  # most certain estimates kept per pixel, own included
    fine_ratio: float = 2.0  # one-sided vote: sigma <= fine_ratio * sigma_min
    sigma_floor: float = 5e-4  # added in quadrature to every voting sigma
    min_cos: float = 0.2  # d z_j / d d_i below this: the ray grazes view j, dropped
    edge_tol: float = 0.02  # depth-discontinuity guard on a read
    min_overlap: float = 0.01  # candidate view: fraction of supported coarse pixels
    overlap_stride: int = 16
    min_depth: float = 0.05
    max_depth: float = 200.0
    disagree_cap: float = 0.2  # hits within this log ratio enter the disagreement
    gate_k: float = 3.0  # 0: the fixed `assoc` gate
    gate_min: float = 0.05
    gate_max: float = 0.25
    cal_a: float = 1.0  # sigma model s^2 = cal_a^2 s^2 + cal_b^2 of the gate
    cal_b: float = 0.002
    source_units: bool = True  # residual on the source ray: log(d_j / z_j) / gain

    def __post_init__(self):
        if self.k_best != 4:
            raise ValueError(
                f"CastConfig.k_best={self.k_best}: the caster keeps exactly 4 most "
                "certain estimates; set k_best=4"
            )


@triton.jit
def _look(
    d, cx_w, cy_w, cz_w, rx, ry, rz, R00, R01, R02, R10, R11, R12, R20, R21, R22,
    t0, t1, t2, fx, fy, ccx, ccy, w, h, map_base, mean_ptr, prec_ptr, Hm, Wm, lane,
    min_depth, edge_tol, k1, k2, p1, p2, reach, LENS: tl.constexpr,
):  # fmt: skip
    """(zs, dj, sj, good) of the point c + r d read in view j at mip level 0."""
    xw = cx_w + rx * d
    yw = cy_w + ry * d
    zw = cz_w + rz * d
    # the reference's batched 3x3 product rounds every product: no FMA here
    X = ((R00 * xw + R01 * yw) + R02 * zw) + t0
    Y = ((R10 * xw + R11 * yw) + R12 * zw) + t1
    Z = ((R20 * xw + R21 * yw) + R22 * zw) + t2
    front = Z > min_depth
    zs = tl.where(front, Z, 1.0)
    if LENS == 0:
        u = tl.div_rn(fx * X, zs) + ccx
        v = tl.div_rn(fy * Y, zs) + ccy
        inb = front & (u > 0) & (u < w) & (v > 0) & (v < h)
    else:
        # the perspective distortion of the normalised point (`dsolve.cameras.opencv`),
        # within the lens's reach (no point past a fold lands on a pixel)
        xn = tl.div_rn(X, zs)
        yn = tl.div_rn(Y, zs)
        x2 = xn * xn
        y2 = yn * yn
        xy = xn * yn
        r2 = x2 + y2
        radial = k1 * r2 + k2 * (r2 * r2)
        du = xn * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2)
        dv = yn * radial + 2.0 * p2 * xy + p1 * (r2 + 2.0 * y2)
        u = fx * (xn + du) + ccx
        v = fy * (yn + dv) + ccy
        inb = front & (r2 < reach) & (u > 0) & (u < w) & (v > 0) & (v < h)
    gx = tl.div_rn(u, w) * 2.0 - 1.0
    gy = tl.div_rn(v, h) * 2.0 - 1.0
    Wf = Wm.to(tl.float32)
    Hf = Hm.to(tl.float32)
    ix = tl.fma(gx + 1.0, Wf, -1.0) * 0.5
    iy = tl.fma(gy + 1.0, Hf, -1.0) * 0.5
    # out-of-image coordinates only feed masked-out lanes: clamp so the int cast is
    # defined
    ix = tl.minimum(tl.maximum(ix, -4.0), Wf + 4.0)
    iy = tl.minimum(tl.maximum(iy, -4.0), Hf + 4.0)
    fx0 = tl.floor(ix)
    fy0 = tl.floor(iy)
    x0 = fx0.to(tl.int32)
    y0 = fy0.to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    fx1 = x1.to(tl.float32)
    fy1 = y1.to(tl.float32)
    nw = (fx1 - ix) * (fy1 - iy)
    ne = (ix - fx0) * (fy1 - iy)
    sw = (fx1 - ix) * (iy - fy0)
    se = (ix - fx0) * (iy - fy0)
    in_x0 = (x0 >= 0) & (x0 < Wm)
    in_x1 = (x1 >= 0) & (x1 < Wm)
    in_y0 = (y0 >= 0) & (y0 < Hm)
    in_y1 = (y1 >= 0) & (y1 < Hm)
    m_nw = lane & in_x0 & in_y0
    m_ne = lane & in_x1 & in_y0
    m_sw = lane & in_x0 & in_y1
    m_se = lane & in_x1 & in_y1
    a_nw = tl.load(mean_ptr + map_base + y0 * Wm + x0, mask=m_nw, other=0.0)
    a_ne = tl.load(mean_ptr + map_base + y0 * Wm + x1, mask=m_ne, other=0.0)
    a_sw = tl.load(mean_ptr + map_base + y1 * Wm + x0, mask=m_sw, other=0.0)
    a_se = tl.load(mean_ptr + map_base + y1 * Wm + x1, mask=m_se, other=0.0)
    v_nw = tl.where(a_nw > 0, 1.0, 0.0)
    v_ne = tl.where(a_ne > 0, 1.0, 0.0)
    v_sw = tl.where(a_sw > 0, 1.0, 0.0)
    v_se = tl.where(a_se > 0, 1.0, 0.0)
    db = tl.where(m_nw, a_nw * nw, 0.0)
    db = tl.where(m_ne, tl.fma(a_ne, ne, db), db)
    db = tl.where(m_sw, tl.fma(a_sw, sw, db), db)
    db = tl.where(m_se, tl.fma(a_se, se, db), db)
    vb = tl.where(m_nw, v_nw * nw, 0.0)
    vb = tl.where(m_ne, tl.fma(v_ne, ne, vb), vb)
    vb = tl.where(m_sw, tl.fma(v_sw, sw, vb), vb)
    vb = tl.where(m_se, tl.fma(v_se, se, vb), vb)
    xn = libdevice.rint(ix).to(tl.int32)
    yn = libdevice.rint(iy).to(tl.int32)
    m_n = lane & (xn >= 0) & (xn < Wm) & (yn >= 0) & (yn < Hm)
    dn = tl.load(mean_ptr + map_base + yn * Wm + xn, mask=m_n, other=0.0)
    pr = tl.load(prec_ptr + map_base + yn * Wm + xn, mask=m_n, other=0.0)
    ratio = tl.div_rn(tl.maximum(db, 1e-6), tl.maximum(dn, 1e-6))
    edge = tl.abs(libdevice.log(ratio)) < edge_tol
    ok = (dn > min_depth) & edge
    g = inb & (vb > 0.999) & ok
    dj = tl.where(g, db, 0.0)
    sj = tl.where(g & (pr > 0), libdevice.rsqrt(tl.maximum(pr, 1e-12)), float("inf"))
    return zs, dj, sj, g


@triton.jit
def _lens(lens_ptr, j, LENS: tl.constexpr):
    """View j's lens record beyond K (k1, k2, p1, p2, reach); the pinhole reads
    none."""
    if LENS == 0:
        k1 = 0.0
        k2 = 0.0
        p1 = 0.0
        p2 = 0.0
        reach = 0.0
    else:
        lb = lens_ptr + j * 5
        k1 = tl.load(lb + 0)
        k2 = tl.load(lb + 1)
        p1 = tl.load(lb + 2)
        p2 = tl.load(lb + 3)
        reach = tl.load(lb + 4)
    return k1, k2, p1, p2, reach


@triton.jit
def _camera(cam_ptr, j):
    """View j's 18 camera scalars: R row-major, t, fx, fy, cx, cy, w, h."""
    cb = cam_ptr + j * 18
    return (
        tl.load(cb + 0), tl.load(cb + 1), tl.load(cb + 2), tl.load(cb + 3),
        tl.load(cb + 4), tl.load(cb + 5), tl.load(cb + 6), tl.load(cb + 7),
        tl.load(cb + 8), tl.load(cb + 9), tl.load(cb + 10), tl.load(cb + 11),
        tl.load(cb + 12), tl.load(cb + 13), tl.load(cb + 14), tl.load(cb + 15),
        tl.load(cb + 16), tl.load(cb + 17),
    )  # fmt: skip


@triton.jit
def _cast_kernel(
    rays_ptr, d0_ptr, s0_ptr, J_ptr, nJ, cam_ptr, lens_ptr, mean_ptr, prec_ptr, Hm, Wm,
    P,
    cx_w, cy_w, cz_w,
    o_depth, o_sigma, o_ns, o_nv, o_no, o_nsi, o_zn, o_sb, o_dis,
    min_depth, max_depth, min_cos, edge_tol, converge, gate_k, gate_min, gate_max,
    assoc, cal_a2, cal_b2, disagree_cap, fine_ratio, floor2, inv_sqrt2,
    ITERS: tl.constexpr, SOURCE_UNITS: tl.constexpr, SIGMA_GATE: tl.constexpr,
    LENS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    lane = offs < P
    rx = tl.load(rays_ptr + offs * 3 + 0, mask=lane, other=0.0)
    ry = tl.load(rays_ptr + offs * 3 + 1, mask=lane, other=0.0)
    rz = tl.load(rays_ptr + offs * 3 + 2, mask=lane, other=1.0)
    d0 = tl.load(d0_ptr + offs, mask=lane, other=1.0)
    s0 = tl.load(s0_ptr + offs, mask=lane, other=float("inf"))
    INF = float("inf")
    ns = tl.zeros([BLOCK], dtype=tl.int32)
    nv = tl.zeros([BLOCK], dtype=tl.int32)
    no = tl.zeros([BLOCK], dtype=tl.int32)
    nsi = tl.zeros([BLOCK], dtype=tl.int32)
    zn = tl.full([BLOCK], INF, tl.float32)
    sb = tl.full([BLOCK], INF, tl.float32)
    dsum = tl.zeros([BLOCK], dtype=tl.float32)
    dcnt = tl.zeros([BLOCK], dtype=tl.float32)
    # the top-4 most certain estimates (sigma bs, log depth be), slot 0 the own one
    bs0 = s0
    be0 = libdevice.log(d0)
    bs1 = tl.full([BLOCK], INF, tl.float32)
    bs2 = tl.full([BLOCK], INF, tl.float32)
    bs3 = tl.full([BLOCK], INF, tl.float32)
    be1 = tl.zeros([BLOCK], dtype=tl.float32)
    be2 = tl.zeros([BLOCK], dtype=tl.float32)
    be3 = tl.zeros([BLOCK], dtype=tl.float32)
    for jj in range(nJ):
        j = tl.load(J_ptr + jj)
        (R00, R01, R02, R10, R11, R12, R20, R21, R22,
         t0, t1, t2, fx, fy, ccx, ccy, w, h) = _camera(cam_ptr, j)  # fmt: skip
        lk1, lk2, lp1, lp2, reach = _lens(lens_ptr, j, LENS)
        map_base = j.to(tl.int64) * Hm * Wm
        dz = tl.fma(rz, R22, tl.fma(ry, R21, rx * R20))
        facing = dz > min_cos
        dzc = tl.maximum(dz, min_cos)
        d = d0
        zs, dj, sj, good = _look(
            d, cx_w, cy_w, cz_w, rx, ry, rz, R00, R01, R02, R10, R11, R12, R20, R21,
            R22, t0, t1, t2, fx, fy, ccx, ccy, w, h, map_base, mean_ptr, prec_ptr, Hm,
            Wm, lane, min_depth, edge_tol, lk1, lk2, lp1, lp2, reach, LENS,
        )  # fmt: skip
        seen = good & facing
        first = tl.where(seen, libdevice.log(tl.div_rn(tl.maximum(dj, 1e-6), zs)), 0.0)
        ok = seen
        for _it in tl.static_range(ITERS):
            step = tl.maximum(d + tl.div_rn(dj - zs, dzc), min_depth)
            d = tl.where(ok, tl.minimum(step, max_depth), d)
            zs, dj, sj, good = _look(
                d, cx_w, cy_w, cz_w, rx, ry, rz, R00, R01, R02, R10, R11, R12, R20,
                R21, R22, t0, t1, t2, fx, fy, ccx, ccy, w, h, map_base, mean_ptr,
                prec_ptr, Hm, Wm, lane, min_depth, edge_tol, lk1, lk2, lp1, lp2, reach,
                LENS,
            )  # fmt: skip
            ok = ok & good
        lr = tl.where(ok, libdevice.log(tl.div_rn(tl.maximum(dj, 1e-6), zs)), 0.0)
        ok = ok & (tl.abs(lr) < converge)
        s_ray = tl.div_rn(sj * zs, dzc * tl.maximum(d, min_depth))
        if SOURCE_UNITS:
            gain = tl.div_rn(dz * d0, tl.maximum(zs, min_depth))
            first = tl.div_rn(first, tl.maximum(gain, 0.05))
        fin_ray = s_ray < INF
        if SIGMA_GATE:
            s_pair2 = cal_a2 * (s0 * s0 + s_ray * s_ray) + cal_b2
            gate = tl.minimum(
                tl.maximum(gate_k * tl.sqrt_rn(s_pair2), gate_min), gate_max
            )
            gate = tl.where(fin_ray, gate, gate_min)
        else:
            gate = tl.zeros([BLOCK], dtype=tl.float32) + assoc
        sup = seen & (tl.abs(first) < gate)
        ns += sup.to(tl.int32)
        nsi += (sup & ok & fin_ray).to(tl.int32)
        viol = seen & (first >= gate)
        nv += viol.to(tl.int32)
        no += (seen & (first <= -gate)).to(tl.int32)
        near = seen & (tl.abs(first) < disagree_cap)
        dsum += tl.abs(first) * near.to(tl.float32)
        dcnt += near.to(tl.float32)
        use = sup & ok
        zn = tl.minimum(zn, tl.where(use, zs, INF))
        s_c = tl.where(use & fin_ray & (s_ray > 0), s_ray, INF)
        sb = tl.minimum(sb, s_c)
        # replace the FIRST slot holding the largest sigma when this estimate is finer
        e = libdevice.log(tl.maximum(d, 1e-6))
        mx = tl.maximum(tl.maximum(bs0, bs1), tl.maximum(bs2, bs3))
        rep = s_c < mx
        k0 = rep & (bs0 == mx)
        k1 = rep & ~k0 & (bs1 == mx)
        k2 = rep & ~k0 & ~k1 & (bs2 == mx)
        k3 = rep & ~k0 & ~k1 & ~k2
        bs0 = tl.where(k0, s_c, bs0)
        be0 = tl.where(k0, e, be0)
        bs1 = tl.where(k1, s_c, bs1)
        be1 = tl.where(k1, e, be1)
        bs2 = tl.where(k2, s_c, bs2)
        be2 = tl.where(k2, e, be2)
        bs3 = tl.where(k3, s_c, bs3)
        be3 = tl.where(k3, e, be3)
    tl.store(o_ns + offs, ns.to(tl.int16), mask=lane)
    tl.store(o_nv + offs, nv.to(tl.int16), mask=lane)
    tl.store(o_no + offs, no.to(tl.int16), mask=lane)
    tl.store(o_nsi + offs, nsi.to(tl.int16), mask=lane)
    tl.store(o_zn + offs, zn, mask=lane)
    tl.store(o_sb + offs, sb, mask=lane)
    dis = tl.where(dcnt > 0, tl.div_rn(dsum, tl.maximum(dcnt, 1.0)), float("nan"))
    tl.store(o_dis + offs, dis, mask=lane)
    # the one-sided vote: estimates within fine_ratio of the finest, weight
    # 1 / (sigma^2 + floor^2)
    s_min = tl.minimum(tl.minimum(bs0, bs1), tl.minimum(bs2, bs3))
    thr = fine_ratio * s_min
    one = tl.full([BLOCK], 1.0, tl.float32)
    w0 = tl.where((bs0 < INF) & (bs0 <= thr), tl.div_rn(one, bs0 * bs0 + floor2), 0.0)
    w1 = tl.where((bs1 < INF) & (bs1 <= thr), tl.div_rn(one, bs1 * bs1 + floor2), 0.0)
    w2 = tl.where((bs2 < INF) & (bs2 <= thr), tl.div_rn(one, bs2 * bs2 + floor2), 0.0)
    w3 = tl.where((bs3 < INF) & (bs3 <= thr), tl.div_rn(one, bs3 * bs3 + floor2), 0.0)
    sumw = (w0 + w1) + (w2 + w3)
    has = sumw > 0
    # weighted median of 4 (keys: e where w > 0 else inf), a sorting network on
    # (key, weight); the first key whose cumulative weight reaches half the total
    k0_ = tl.where(w0 > 0, be0, INF)
    k1_ = tl.where(w1 > 0, be1, INF)
    k2_ = tl.where(w2 > 0, be2, INF)
    k3_ = tl.where(w3 > 0, be3, INF)
    sw_ = k1_ < k0_
    a0 = tl.where(sw_, k1_, k0_)
    a1 = tl.where(sw_, k0_, k1_)
    u0 = tl.where(sw_, w1, w0)
    u1 = tl.where(sw_, w0, w1)
    sw_ = k3_ < k2_
    a2 = tl.where(sw_, k3_, k2_)
    a3 = tl.where(sw_, k2_, k3_)
    u2 = tl.where(sw_, w3, w2)
    u3 = tl.where(sw_, w2, w3)
    sw_ = a2 < a0
    b0 = tl.where(sw_, a2, a0)
    b2 = tl.where(sw_, a0, a2)
    v0 = tl.where(sw_, u2, u0)
    v2 = tl.where(sw_, u0, u2)
    sw_ = a3 < a1
    b1 = tl.where(sw_, a3, a1)
    b3 = tl.where(sw_, a1, a3)
    v1 = tl.where(sw_, u3, u1)
    v3 = tl.where(sw_, u1, u3)
    sw_ = b2 < b1
    c1 = tl.where(sw_, b2, b1)
    c2 = tl.where(sw_, b1, b2)
    q1 = tl.where(sw_, v2, v1)
    q2 = tl.where(sw_, v1, v2)
    cw0 = v0
    cw1 = v0 + q1
    cw2 = cw1 + q2
    cw3 = cw1 + (q2 + v3)
    half = 0.5 * cw3
    med = tl.where(
        cw0 >= half, b0, tl.where(cw1 >= half, c1, tl.where(cw2 >= half, c2, b3))
    )
    fused = tl.where(has, med, libdevice.log(d0))
    rs = libdevice.rsqrt(tl.maximum(sumw, 1e-30))
    s_f = tl.where(has, tl.maximum(rs, s_min * inv_sqrt2), s0)
    tl.store(o_depth + offs, libdevice.exp(fused), mask=lane)
    tl.store(o_sigma + offs, s_f, mask=lane)


@triton.jit
def _rescue_kernel(
    rays_ptr, di_ptr, steps_ptr, J_ptr, nJ, cam_ptr, lens_ptr, mean_ptr, prec_ptr, Hm,
    Wm, P, cx_w, cy_w, cz_w, o_nsup, o_score, min_depth, max_depth, min_cos, edge_tol,
    tol, NH: tl.constexpr, SOURCE_UNITS: tl.constexpr, LENS: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    e = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    lane = e < P * NH
    op = e // NH
    oh = e - op * NH
    rx = tl.load(rays_ptr + op * 3 + 0, mask=lane, other=0.0)
    ry = tl.load(rays_ptr + op * 3 + 1, mask=lane, other=0.0)
    rz = tl.load(rays_ptr + op * 3 + 2, mask=lane, other=1.0)
    di = tl.load(di_ptr + op, mask=lane, other=1.0)
    st = tl.load(steps_ptr + oh, mask=lane, other=1.0)
    hyp = tl.minimum(tl.maximum(di * st, min_depth), max_depth)
    nsup = tl.zeros([BLOCK], dtype=tl.float32)
    nvio = tl.zeros([BLOCK], dtype=tl.float32)
    for jj in range(nJ):
        j = tl.load(J_ptr + jj)
        (R00, R01, R02, R10, R11, R12, R20, R21, R22,
         t0, t1, t2, fx, fy, ccx, ccy, w, h) = _camera(cam_ptr, j)  # fmt: skip
        k1, k2, p1, p2, reach = _lens(lens_ptr, j, LENS)
        map_base = j.to(tl.int64) * Hm * Wm
        dz = tl.fma(rz, R22, tl.fma(ry, R21, rx * R20))
        zs, dj, sj, good = _look(
            hyp, cx_w, cy_w, cz_w, rx, ry, rz, R00, R01, R02, R10, R11, R12, R20, R21,
            R22, t0, t1, t2, fx, fy, ccx, ccy, w, h, map_base, mean_ptr, prec_ptr, Hm,
            Wm, lane, min_depth, edge_tol, k1, k2, p1, p2, reach, LENS,
        )  # fmt: skip
        good = good & (dz > min_cos) & (sj < float("inf"))
        lr = tl.where(good, libdevice.log(tl.div_rn(tl.maximum(dj, 1e-6), zs)), 0.0)
        if SOURCE_UNITS:
            gain = tl.maximum(tl.div_rn(dz * hyp, tl.maximum(zs, min_depth)), 0.05)
            lr = tl.div_rn(lr, gain)
        nsup += (good & (tl.abs(lr) < tol)).to(tl.float32)
        nvio += (good & (lr >= tol)).to(tl.float32)
    tl.store(o_nsup + e, nsup, mask=lane)
    tl.store(o_score + e, nsup - nvio, mask=lane)


@triton.jit
def _cand_kernel(
    rays_ptr, d_ptr, J_ptr, cam_ptr, lens_ptr, mean_ptr, prec_ptr, Hm, Wm, P, cx_w,
    cy_w, cz_w, o_cnt, row, min_depth, min_cos, edge_tol, assoc, LENS: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    jj = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    lane = offs < P
    rx = tl.load(rays_ptr + offs * 3 + 0, mask=lane, other=0.0)
    ry = tl.load(rays_ptr + offs * 3 + 1, mask=lane, other=0.0)
    rz = tl.load(rays_ptr + offs * 3 + 2, mask=lane, other=1.0)
    d = tl.load(d_ptr + offs, mask=lane, other=1.0)
    j = tl.load(J_ptr + jj)
    (R00, R01, R02, R10, R11, R12, R20, R21, R22,
     t0, t1, t2, fx, fy, ccx, ccy, w, h) = _camera(cam_ptr, j)  # fmt: skip
    k1, k2, p1, p2, reach = _lens(lens_ptr, j, LENS)
    map_base = j.to(tl.int64) * Hm * Wm
    dz = tl.fma(rz, R22, tl.fma(ry, R21, rx * R20))
    zs, dj, sj, good = _look(
        d, cx_w, cy_w, cz_w, rx, ry, rz, R00, R01, R02, R10, R11, R12, R20, R21, R22,
        t0, t1, t2, fx, fy, ccx, ccy, w, h, map_base, mean_ptr, prec_ptr, Hm, Wm, lane,
        min_depth, edge_tol, k1, k2, p1, p2, reach, LENS,
    )  # fmt: skip
    seen = good & (dz > min_cos) & lane
    first = tl.where(seen, libdevice.log(tl.div_rn(tl.maximum(dj, 1e-6), zs)), 0.0)
    hit = seen & (tl.abs(first) < assoc)
    tl.atomic_add(o_cnt + row + j, tl.sum(hit.to(tl.int32), axis=0))


# ------------------------------------------------------------------------------- host
def cameras(R, t, K, size, device) -> tuple[torch.Tensor, ...]:
    """The fp32 device camera arrays the caster reads (numpy or torch in)."""

    def one(x):
        if torch.is_tensor(x):
            return x.to(device, torch.float32)
        return torch.from_numpy(np.ascontiguousarray(x)).to(device, torch.float32)

    return one(R), one(t), one(K), one(size)


def _cams(R, t, K, size):
    """(n, 18) fp32: R row-major, t, fx, fy, cx, cy, w, h."""
    parts = [R.reshape(-1, 9), t, K[:, 0, 0:1], K[:, 1, 1:2], K[:, 0, 2:3]]
    return torch.cat([*parts, K[:, 1, 2:3], size[:, 0:1], size[:, 1:2]], 1).contiguous()


def _maps(src, sigma, cfg, step):
    # Targets already cast one at a time. Build the two immutable source
    # planes in pieces so every target shares them, in global view order.
    if step is None or step >= len(src):
        return _planes(src, sigma, cfg)
    mean, prec = (
        torch.empty_like(src, memory_format=torch.contiguous_format) for _ in range(2)
    )
    for i in range(0, len(src), step):
        sl = slice(i, i + step)
        mean[sl], prec[sl] = _planes(src[sl], None if sigma is None else sigma[sl], cfg)
    return mean, prec


def _planes(src, sigma, cfg: CastConfig):
    """The level-0 read maps: mean = depth where valid else 0, prec = 1 / sigma^2 where
    valid and sigma finite > 0."""
    valid = torch.isfinite(src) & (src > cfg.min_depth) & (src < cfg.max_depth)
    zero = torch.zeros_like(src)
    mean = torch.where(valid, src, zero).contiguous()
    if sigma is None:  # overlap never weights a vote
        return mean, zero.contiguous()
    informative = valid & torch.isfinite(sigma) & (sigma > 0)
    prec = torch.where(informative, 1.0 / sigma.clamp_min(1e-6) ** 2, zero)
    return mean, prec.contiguous()


def _rays(R, t, K, size, i, gx, gy, H, W, lens=None):
    """World directions with unit camera z of view i's grid cells (gx, gy), and its
    camera centre: K's lift, or the lens's (float64 pixels, rounded to float32 rays;
    the caller casts only cells of its domain)."""
    if lens is None:
        u = (gx.float() + 0.5) * size[i, 0] / W
        v = (gy.float() + 0.5) * size[i, 1] / H
        x, y = (u - K[i, 0, 2]) / K[i, 0, 0], (v - K[i, 1, 2]) / K[i, 1, 1]
    else:
        u = (gx.double() + 0.5) * size[i, 0].double() / W
        v = (gy.double() + 0.5) * size[i, 1].double() / H
        x, y, _ = lens.lift(i, u, v)
        x, y = x.float(), y.float()
    rc = torch.stack([x, y, torch.ones_like(x)], -1)
    # an ambient autocast would lower the operands before the IEEE setting applies
    with torch.autocast(rc.device.type, enabled=False), fp32_matmul(tf32=False):
        return (rc @ R[i]).contiguous(), -(R[i].T @ t[i])


def runs_on(device: torch.device) -> bool:
    """Whether the kernels launch on `device`: a CUDA device, whatever Triton's
    interpreter setting (its CPU runs need test-only libdevice shims)."""
    return device.type == "cuda"


def _on_maps_device(fn):
    """Triton launches on the current CUDA device and its stream: run `fn` with the
    depth maps' device current."""

    @functools.wraps(fn)
    def on_maps_device(R, t, K, size, depth, *args, **kw):
        if depth.device.type != "cuda":
            return fn(R, t, K, size, depth, *args, **kw)
        with torch.cuda.device(depth.device):
            return fn(R, t, K, size, depth, *args, **kw)

    return on_maps_device


def _in_domain(depth, lens):
    """`depth` with every cell outside the lens's domain at 0 (no depth)."""
    if lens is None or lens.domain is None:
        return depth
    return torch.where(lens.domain, depth, torch.zeros_like(depth))


def _lens_args(lens, cams) -> tuple:
    """The kernels' lens pointer and `LENS`: the pinhole passes `cams` (never read)."""
    return (cams, LENS_PINHOLE) if lens is None else (lens.values, lens.kind)


def _centre(c) -> tuple[float, float, float]:
    return float(c[0]), float(c[1]), float(c[2])


def _geometry(cfg: CastConfig) -> tuple[float, float, float]:
    return cfg.min_depth, cfg.min_cos, cfg.edge_tol


def _candidates(overlap, i, cfg: CastConfig):
    J = torch.nonzero(overlap[i] > cfg.min_overlap)[:, 0]
    return J[J != i]


@_on_maps_device
@torch.no_grad()
def candidate_views(
    R, t, K, size, depth, cfg: CastConfig, lens=None, step=None
) -> torch.Tensor:
    """(n, n) fraction of view i's stride-sampled valid pixels that a first look finds
    on the same surface (|log ratio| < assoc) in view j."""
    n, H, W = depth.shape
    dev = depth.device
    s = cfg.overlap_stride
    depth = _in_domain(depth, lens)
    mean, prec = _maps(depth, None, cfg, step)
    cams = _cams(R, t, K, size)
    lens_ptr, kind = _lens_args(lens, cams)
    ys, xs = torch.meshgrid(
        torch.arange(min(s // 2, H), H, s, device=dev),
        torch.arange(min(s // 2, W), W, s, device=dev),
        indexing="ij",
    )
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    cnt = torch.zeros(n, n, dtype=torch.int32, device=dev)
    npx = torch.zeros(n, dtype=torch.float32, device=dev)
    for i in range(n):
        d = depth[i, ys, xs]
        m = torch.isfinite(d) & (d > cfg.min_depth) & (d < cfg.max_depth)
        P = int(m.sum())
        if P == 0:
            continue
        rays, c = _rays(R, t, K, size, i, xs[m], ys[m], H, W, lens)
        J = torch.tensor([j for j in range(n) if j != i], device=dev, dtype=torch.int32)
        _cand_kernel[(triton.cdiv(P, BLOCK), len(J))](
            rays, d[m].contiguous(), J, cams, lens_ptr, mean, prec, H, W, P,
            *_centre(c), cnt, i * n, *_geometry(cfg), cfg.assoc, LENS=kind, BLOCK=BLOCK,
            num_warps=NUM_WARPS, **FP,
        )  # fmt: skip
        npx[i] = P
    # torch's mean: sum * (1 / N) in fp32
    inv = torch.where(npx > 0, 1.0 / npx.clamp_min(1), torch.zeros_like(npx))
    return cnt.float() * inv[:, None]


#: the per-pixel outputs of `fuse` beside the fused depth: (name, dtype, fill); the
#: fused sigma (fill: the input sigma) is the output "sigma"
CAST_OUTPUTS = (
    ("n_support", torch.int16, 0),
    ("n_violation", torch.int16, 0),
    ("n_occluded", torch.int16, 0),
    ("n_support_inf", torch.int16, 0),
    ("z_near", torch.float32, float("inf")),
    ("s_best", torch.float32, float("inf")),
    ("disagree", torch.float32, float("nan")),
)


@_on_maps_device
@torch.no_grad()
def fuse(
    R, t, K, size, depth, sigma, cfg: CastConfig, *, source_depth=None, overlap=None,
    outputs: tuple[str, ...] = ("sigma", *(name for name, _, _ in CAST_OUTPUTS)),
    lens: Lens | None = None, step=None,
) -> dict[str, torch.Tensor]:  # fmt: skip
    """Cast every valid pixel of `depth` (sigma `sigma`) onto the read maps of
    `source_depth` (default `depth`) in its candidate views (`overlap`, default
    `candidate_views` of the source maps) and fuse it: per pixel the fused depth, and
    the `outputs`: the fused sigma ("sigma") and those of `CAST_OUTPUTS` (counts,
    nearest supporter); pixels not cast keep their depth and sigma with zero counts
    (a cell outside the `lens`'s domain its depth 0)."""
    if set(outputs) - {"sigma", *(name for name, _, _ in CAST_OUTPUTS)}:
        raise ValueError(
            f"fuse outputs {outputs}: name sigma or outputs of CAST_OUTPUTS"
        )
    n, H, W = depth.shape
    dev = depth.device
    depth = _in_domain(depth, lens)
    src = depth if source_depth is None else _in_domain(source_depth, lens)
    if overlap is None:
        overlap = candidate_views(R, t, K, size, src, cfg, lens, step)
    mean, prec = _maps(src, sigma, cfg, step)
    cams = _cams(R, t, K, size)
    lens_ptr, kind = _lens_args(lens, cams)
    # scatter destinations: contiguous whatever the inputs' strides
    keep = torch.contiguous_format
    out = dict(depth=depth.clone(memory_format=keep), overlap=overlap)
    if "sigma" in outputs:
        out["sigma"] = sigma.clone(memory_format=keep)
    for name, dtype, fill in CAST_OUTPUTS:
        if name in outputs:
            out[name] = torch.full((n, H, W), fill, dtype=dtype, device=dev)
    gy, gx = torch.meshgrid(
        torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"
    )
    gx, gy = gx.reshape(-1), gy.reshape(-1)
    for i in range(n):
        d_own = depth[i].reshape(-1)
        m = torch.isfinite(d_own) & (d_own > cfg.min_depth) & (d_own < cfg.max_depth)
        J = _candidates(overlap, i, cfg)
        if not m.any() or len(J) == 0:
            continue
        idx = torch.nonzero(m)[:, 0]
        d0 = d_own[idx].contiguous()
        s0 = sigma[i].reshape(-1)[idx].contiguous()
        rays, c = _rays(R, t, K, size, i, gx[idx], gy[idx], H, W, lens)
        P = len(idx)
        buf = {
            name: torch.empty(P, dtype=dtype, device=dev)
            for name, dtype, _ in (("depth", torch.float32, 0), *CAST_OUTPUTS)
        }
        buf["sigma"] = torch.empty(P, dtype=torch.float32, device=dev)
        _cast_kernel[(triton.cdiv(P, BLOCK),)](
            rays, d0, s0, J.to(torch.int32).contiguous(), len(J), cams, lens_ptr, mean,
            prec, H, W, P, *_centre(c), buf["depth"], buf["sigma"], buf["n_support"],
            buf["n_violation"], buf["n_occluded"], buf["n_support_inf"], buf["z_near"],
            buf["s_best"], buf["disagree"], cfg.min_depth, cfg.max_depth, cfg.min_cos,
            cfg.edge_tol, cfg.converge, cfg.gate_k, cfg.gate_min, cfg.gate_max,
            cfg.assoc, cfg.cal_a**2, cfg.cal_b**2, cfg.disagree_cap, cfg.fine_ratio,
            cfg.sigma_floor**2, INV_SQRT2, ITERS=cfg.iters,
            SOURCE_UNITS=cfg.source_units, SIGMA_GATE=cfg.gate_k > 0, LENS=kind,
            BLOCK=BLOCK, num_warps=NUM_WARPS, **FP,
        )  # fmt: skip
        out["depth"][i].view(-1)[idx] = buf["depth"]
        for name in outputs:
            out[name][i].view(-1)[idx] = buf[name]
    return out


@_on_maps_device
@torch.no_grad()
def rescue(
    R, t, K, size, depth, mask, overlap, cfg: CastConfig, *, n_hyp: int = 96,
    span: float = 4.0, min_views: int = 2, tol: float = 0.02, sigma=None,
    lens: Lens | None = None, step=None,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Ray line search for the `mask` pixels: n_hyp log-spaced depths in
    [d / span, d * span], each counted for support and violation over the candidate
    views; a pixel whose best score (support - violation) is positive with at least
    `min_views` supports takes that depth. Reads count only informative hits (`sigma`
    finite; every hit when `sigma` is None). -> (start depths, found)."""
    n, H, W = depth.shape
    dev = depth.device
    depth = _in_domain(depth, lens)
    flat = dataclasses.replace(cfg, iters=0)
    read_sigma = torch.zeros_like(depth) + 1e-3 if sigma is None else sigma
    mean, prec = _maps(depth, read_sigma, flat, step)
    cams = _cams(R, t, K, size)
    lens_ptr, kind = _lens_args(lens, cams)
    gy, gx = torch.meshgrid(
        torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"
    )
    gx, gy = gx.reshape(-1), gy.reshape(-1)
    steps = torch.linspace(
        -math.log(span), math.log(span), n_hyp, dtype=torch.float32, device=dev
    ).exp()
    steps = steps.contiguous()
    keep = torch.contiguous_format
    start = depth.clone(memory_format=keep)
    found = torch.zeros_like(mask, memory_format=keep)
    for i in range(n):
        d_i = depth[i].reshape(-1)
        valid = torch.isfinite(d_i) & (d_i > cfg.min_depth) & (d_i < cfg.max_depth)
        idx = torch.nonzero(mask[i].reshape(-1) & valid)[:, 0]
        J = _candidates(overlap, i, cfg)
        if len(idx) == 0 or len(J) == 0:
            continue
        rays, c = _rays(R, t, K, size, i, gx[idx], gy[idx], H, W, lens)
        P = len(idx)
        nsup = torch.empty(P, n_hyp, dtype=torch.float32, device=dev)
        score = torch.empty(P, n_hyp, dtype=torch.float32, device=dev)
        _rescue_kernel[(triton.cdiv(P * n_hyp, RESCUE_BLOCK),)](
            rays, d_i[idx].contiguous(), steps, J.to(torch.int32).contiguous(), len(J),
            cams, lens_ptr, mean, prec, H, W, P, *_centre(c), nsup, score,
            cfg.min_depth, cfg.max_depth, cfg.min_cos, cfg.edge_tol, tol, NH=n_hyp,
            SOURCE_UNITS=cfg.source_units, LENS=kind, BLOCK=RESCUE_BLOCK,
            num_warps=NUM_WARPS, **FP,
        )  # fmt: skip
        best = score.argmax(1, keepdim=True)
        ok = (nsup.gather(1, best)[:, 0] >= min_views) & (
            score.gather(1, best)[:, 0] > 0
        )
        del nsup, score
        # Only the winning depth is read. Keep two scores per hypothesis
        # without also expanding and clamping every candidate depth.
        hyp = (d_i[idx] * steps[best[:, 0]]).clamp(cfg.min_depth, cfg.max_depth)
        start[i].view(-1)[idx[ok]] = hyp[ok]
        found[i].view(-1)[idx[ok]] = True
    return start, found
