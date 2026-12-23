# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Per-view prior log-scale estimation on device with an exact numpy median guard
band."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .bank import (
    DeviceBank,
    PriorBank,
    _as_numpy,
    _refuse,
    _to_device,
    pieces,
    view_step,
    working_dtype,
)
from .calibrate import device_scalar

AUTO_SIGMA, MIN_PX = 0.01, 100


@dataclass(frozen=True)
class PriorScaleResult:
    """Updated prior bank with per-view log scales and per-view eligibility
    diagnostics."""

    prior: PriorBank
    log_scale: tuple[float, ...]
    scene_log_scale: float
    n_precise: tuple[int, ...]
    fallback_mask: tuple[bool, ...]
    fallback_views: int
    names: tuple[str, ...]


@torch.no_grad()
def prior_scale_masks(
    depths: torch.Tensor,
    sigma_pct: torch.Tensor,
    prior: PriorBank,
    device: torch.device,
    *,
    auto_sigma: float = AUTO_SIGMA,
    min_px: int = MIN_PX,
    precision: str = "float32",
    views=slice(None),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-view pixel eligibility mask `M`, fallback flags, and float32
    `dhat`, `conf`."""
    ls = _as_numpy(prior.log_scale)
    if tuple(sigma_pct.shape) != tuple(depths.shape) or tuple(
        prior.dhat.shape
    ) != tuple(depths.shape):
        raise _refuse(
            "prior_scale.masks",
            str(tuple(sigma_pct.shape)),
            "shape mismatch with depths",
            "align sigma_pct and prior",
        )
    if not (ls.size > 0 and bool(np.isfinite(ls).all()) and float(np.ptp(ls)) < 1e-6):
        raise _refuse(
            "prior_scale.masks",
            repr(ls.tolist()),
            "incoming prior log_scale is not a finite scene-shared value",
            "pass finite scene-shared log_scale",
        )
    d_dt = (
        prior.dhat.dtype if torch.is_tensor(prior.dhat) else np.dtype(prior.dhat.dtype)
    )
    c_dt = (
        prior.conf.dtype if torch.is_tensor(prior.conf) else np.dtype(prior.conf.dtype)
    )
    if d_dt not in (torch.float32, np.float32) or c_dt not in (
        torch.float32,
        np.float32,
    ):
        raise _refuse(
            "prior_scale.masks",
            f"({d_dt}, {c_dt})",
            "dhat and conf must be float32",
            "cast prior arrays to float32",
        )
    dhat, conf = prior.dhat[views], prior.conf[views]
    depths, sigma_pct = depths[views], sigma_pct[views]
    dhat, conf = (
        _to_device(dhat, device, torch.float32),
        _to_device(conf, device, torch.float32),
    )
    dtype = working_dtype(precision)
    d64 = depths.to(dtype)
    valid0 = torch.isfinite(d64) & (d64 > 1e-4)
    del d64
    pvm = torch.isfinite(dhat) & (dhat > 1e-4) & torch.isfinite(conf) & (conf > 0)
    sig = sigma_pct.to(dtype) / device_scalar(100.0, dtype, device)
    con = valid0 & pvm & torch.isfinite(sig) & (sig < auto_sigma)
    del sig
    fb = con.sum((1, 2)) < min_px
    return torch.where(fb[:, None, None], valid0 & pvm, con), fb, dhat, conf


@torch.no_grad()
def estimate_prior_scales(
    bank: DeviceBank,
    sigma_pct: torch.Tensor,
    *,
    auto_sigma: float = AUTO_SIGMA,
    min_px: int = MIN_PX,
    precision: str = "float32",
    views_per_piece=None,
) -> PriorScaleResult:
    """Estimate per-view median(log d - log dhat) on device, bitwise equal to
    numpy's median. The returned prior depth and confidence are on the
    bank device for a whole pass. In pieces they stay on their original
    device (CPU for a host bank) until the blender requests them."""
    dev = bank.device
    step = view_step(dev, bank.depths.shape, 96, views_per_piece=views_per_piece)
    parts = pieces(len(bank.depths), step)
    ls = _as_numpy(bank.prior.log_scale)
    rows = []
    for sl in parts:
        M, fb, dhat, conf = prior_scale_masks(
            bank.depths,
            sigma_pct,
            bank.prior,
            dev,
            auto_sigma=auto_sigma,
            min_px=min_px,
            precision=precision,
            views=sl,
        )
        rows.append(
            _scales(bank.depths[sl], M, fb, dhat, precision, min_px, sl.start, ls[0])
        )
        del M, fb
        if len(parts) > 1:
            del dhat, conf
    prior_scale, npx, fb_h = map(np.concatenate, zip(*rows))
    if len(parts) > 1:
        dhat, conf = map(torch.as_tensor, (bank.prior.dhat, bank.prior.conf))
    prior_out = PriorBank(
        dhat, conf, prior_scale.astype(ls.dtype), bank.prior.lam, bank.prior.mode
    )
    return PriorScaleResult(
        prior_out,
        tuple(float(x) for x in prior_scale),
        float(ls[0]),
        tuple(int(x) for x in npx),
        tuple(bool(x) for x in fb_h),
        int(fb_h.sum()),
        tuple(Path(nm).name for nm in bank.image_names),
    )


def _scales(depths, M, fb, dhat, precision, min_px, start, scene):
    dev, dtype = depths.device, working_dtype(precision)
    V, npx_t = M.shape[0], M.sum((1, 2))
    npx = npx_t.cpu().numpy()
    # A view that hosted no pair has no depth to scale. It retains the
    # incoming scale and contributes no pixel to the blend.
    empty = (depths == 0).flatten(1).all(1).cpu().numpy()
    bad = (start + np.flatnonzero((npx < min_px) & ~empty)).tolist()
    if bad:
        raise _refuse(
            "prior_scale.estimate_prior_scales",
            f"views={bad}",
            f"fewer than {min_px} valid pixels",
            "check depths, prior and conf",
        )
    if empty.all():
        return np.full(V, scene), npx, fb.cpu().numpy()
    dsel, hsel = depths[M], dhat[M]
    a, b = torch.log(dsel.to(dtype)), torch.log(hsel.to(dtype))
    g = a - b
    guard = 2.0 ** (-48 if precision == "float64" else -20)
    eps = (a.abs() + b.abs() + g.abs()) * guard + 1e-300
    del a, b
    view = torch.repeat_interleave(torch.arange(V, device=dev), npx_t)
    o1 = torch.argsort(g)
    o2 = torch.argsort(view[o1], stable=True)
    gs = g[o1[o2]]
    del o1, o2
    offs_t = torch.cumsum(npx_t, 0) - npx_t
    k_lo, k_hi = (npx_t - 1) // 2, npx_t // 2
    # Empty rows have no ranks. Their gathered values are never read.
    t_lo, t_hi = (gs[(offs_t + k).clamp(0, len(gs) - 1)] for k in (k_lo, k_hi))
    del gs
    E = torch.zeros(V, dtype=dtype, device=dev).scatter_reduce(
        0, view, eps, "amax", include_self=True
    )
    below, above = (g + eps) < (t_lo - E)[view], (g - eps) > (t_hi + E)[view]
    nL = torch.zeros(V, dtype=torch.int64, device=dev).index_add_(0, view, below.long())
    band = ~(below | above)
    bv, bd, bh = (
        view[band].cpu().numpy(),
        dsel[band].cpu().numpy(),
        hsel[band].cpu().numpy(),
    )
    nL_h, k_lo_h, k_hi_h, fb_h = (
        nL.cpu().numpy(),
        k_lo.cpu().numpy(),
        k_hi.cpu().numpy(),
        fb.cpu().numpy(),
    )
    del g, eps, view, below, above, band, dsel, hsel
    e = np.log(bd.astype(precision)) - np.log(bh.astype(precision))
    bo = np.concatenate([[0], np.cumsum(np.bincount(bv, minlength=V))])
    prior_scale = np.zeros(V, dtype=np.float64)
    for v in range(V):
        if empty[v]:
            prior_scale[v] = scene
            continue
        ev = np.sort(e[bo[v] : bo[v + 1]])
        lo, hi = int(k_lo_h[v] - nL_h[v]), int(k_hi_h[v] - nL_h[v])
        if not (0 <= lo <= hi < len(ev)):
            raise _refuse(
                "prior_scale.estimate_prior_scales",
                f"view={v + start} band=({lo},{hi},{len(ev)})",
                "guard band missed median rank",
                "inspect log inputs",
            )
        prior_scale[v] = float(ev[lo]) if lo == hi else float((ev[lo] + ev[hi]) / 2)
    return prior_scale, npx, fb_h


@dataclass(frozen=True)
class PerViewPriorScaler:
    """Default per-view prior log-scale stage."""

    auto_sigma: float = AUTO_SIGMA
    min_px: int = MIN_PX
    precision: str = "float32"
    views_per_piece: int | None = None

    def __post_init__(self):
        working_dtype(self.precision)

    def __call__(self, bank: DeviceBank, sigma_pct: torch.Tensor) -> PriorScaleResult:
        return estimate_prior_scales(
            bank,
            sigma_pct,
            auto_sigma=self.auto_sigma,
            min_px=self.min_px,
            precision=self.precision,
            views_per_piece=self.views_per_piece,
        )
