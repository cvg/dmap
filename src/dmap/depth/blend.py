# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Value-prior log-depth blend (step A) with Cauchy IRLS and diagonal Jacobi-PCG."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dsolve import Refusal, Refused

from .bank import (
    DeviceBank,
    PriorBank,
    _refuse,
    _shape,
    _to_device,
    check_views,
    pieces,
    view_step,
)
from .lens import ViewCameras

#: fewest pixels under the precision gate (`BlendConfig.auto_sigma`) a view needs for
#: its own value spread; with no such view the blend refuses (`blend.value_spread`)
MIN_PRECISE_PX = 100
#: a depth (frozen or prior) at or below this is no depth, and the floor of its log
MIN_DEPTH = 1e-4


def cauchy_w(r2: torch.Tensor, c: float) -> torch.Tensor:
    """Cauchy IRLS weight rho'(r^2) = 1 / (1 + r^2 / c)."""
    return 1.0 / (1.0 + r2 / c)


class _DiagOperator:
    """Diagonal linear operator A x = diag * x with Jacobi preconditioner."""

    def __init__(self, diag: torch.Tensor):
        self.diag = diag
        jac = diag.clone()
        self.jac_inv = torch.where(
            jac > 0, 1.0 / jac.clamp_min(1e-30), torch.zeros_like(jac)
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.diag * x


def _pcg(
    op: _DiagOperator, b: torch.Tensor, iters: int, tol: float, minimum=0
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Batched preconditioned CG (one independent system per leading view index)."""
    x, r = torch.zeros_like(b), b.clone()
    z = op.jac_inv * r
    p = z.clone()
    rz = (r * z).flatten(1).sum(1)
    b0 = b.flatten(1).norm(dim=1).clamp_min(1e-30)
    it = 0
    for it in range(1, iters + 1):
        Ap = op(p)
        pAp = (p * Ap).flatten(1).sum(1)
        alpha = torch.where(pAp > 0, rz / pAp.clamp_min(1e-30), torch.zeros_like(rz))
        x += alpha[:, None, None] * p
        r -= alpha[:, None, None] * Ap
        rel = r.flatten(1).norm(dim=1) / b0
        if it >= minimum and bool((rel < tol).all()):
            break
        z = op.jac_inv * r
        rz_new = (r * z).flatten(1).sum(1)
        beta = torch.where(rz > 0, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
        p = z + beta[:, None, None] * p
        rz = rz_new
    return x, r.flatten(1).norm(dim=1) / b0, it


@dataclass(frozen=True)
class BlendConfig:
    """Settings of the value-prior log-depth blend (zero gradient-pair weight)."""

    auto_sigma: float = 0.01
    auto_mult: float = 1.0
    gamma_c: float = 0.3
    ridge: float = 1e-4
    outers: int = 5
    cg_iters: int = 400
    cg_tol: float = 1e-6


def _blend_inputs(
    bank: DeviceBank, sigma_pct: torch.Tensor, prior: PriorBank
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The blend's float32 arrays on the bank's device: the frozen depth, the relative
    sigma (`sigma_pct` / 100), the prior depth and its confidence. Refused where the
    sigma map or the prior has another shape than the depths."""
    dev = bank.device
    depth = bank.depths.to(dev, torch.float32)
    if tuple(sigma_pct.shape) != tuple(depth.shape) or tuple(prior.dhat.shape) != tuple(
        depth.shape
    ):
        raise _refuse(
            "blend.blend_depth",
            str(tuple(sigma_pct.shape)),
            "shape mismatch with depths",
            "align sigma_pct and prior",
        )
    sigma = sigma_pct.to(dev, torch.float32) / 100.0
    dhat, conf = (
        _to_device(prior.dhat, dev, torch.float32),
        _to_device(prior.conf, dev, torch.float32),
    )
    return depth, sigma, dhat, conf


def _blend_masks(
    depth: torch.Tensor,
    sigma: torch.Tensor,
    dhat: torch.Tensor,
    conf: torch.Tensor,
    auto_sigma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The blend's pixel sets on `_blend_inputs`: `valid0` a frozen depth, `pv` a prior
    (a depth and a positive confidence), and the precise pixels, both with a finite
    sigma under `auto_sigma`: a view's value spread is measured on these, and
    `blend.value_spread` refuses where no view has `MIN_PRECISE_PX` of them."""
    valid0 = torch.isfinite(depth) & (depth > MIN_DEPTH)
    pv = torch.isfinite(dhat) & (dhat > MIN_DEPTH) & torch.isfinite(conf) & (conf > 0)
    return valid0, pv, valid0 & pv & torch.isfinite(sigma) & (sigma < auto_sigma)


@torch.no_grad()
def precise_px(
    bank: DeviceBank,
    sigma_pct: torch.Tensor,
    prior: PriorBank,
    *,
    config: BlendConfig,
) -> torch.Tensor:
    """Per view, the pixels `blend_depth(bank, sigma_pct, prior, config=config)` counts
    as precise for its refusal (its own `_blend_inputs` and `_blend_masks`). The config
    has no default: the caller names the one it blends with."""
    depth, sigma, dhat, conf = _blend_inputs(bank, sigma_pct, prior)
    precise = _blend_masks(depth, sigma, dhat, conf, config.auto_sigma)[2]
    return precise.flatten(1).sum(1)


def views_with_precise_px(
    bank: DeviceBank,
    sigma_pct: torch.Tensor,
    prior: PriorBank,
    *,
    config: BlendConfig,
) -> int:
    """Views with at least `MIN_PRECISE_PX` precise pixels (`precise_px`): zero means
    `blend_depth` on the same arguments refuses with `blend.value_spread`."""
    npx = precise_px(bank, sigma_pct, prior, config=config)
    return int((npx >= MIN_PRECISE_PX).sum())


@dataclass(frozen=True)
class BlendResult:
    """Blended depths and the view state + calibrated sigma map consumed by fusion
    (step B); `camera` the views' `ViewCameras` beyond K, or None (`FrozenBank`)."""

    depths: torch.Tensor
    sigma_pct: torch.Tensor
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    image_size: np.ndarray
    image_names: tuple[str, ...]
    sigma_c: tuple[float, ...]
    lam_c: tuple[float, ...]
    n_views_pooled: int
    log: tuple[dict[str, float | int], ...]
    camera: ViewCameras | None = None

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Refuse maps of another shape than (V, H, W) with one sigma map and V views'
        cameras; fusion calls it again on the tensors' current shapes."""
        c, ds = [], _shape(self.depths)
        if len(ds) != 3:
            c.append(Refusal("data", "BlendResult.depths", str(ds),
                             "expected (V, H, W)",
                             "pass the blended depth maps"))  # fmt: skip
        else:
            if _shape(self.sigma_pct) != ds:
                c.append(Refusal(
                    "data", "BlendResult.sigma_pct", str(_shape(self.sigma_pct)),
                    f"sigma map shape differs from the depths {ds}",
                    "pass the calibrated sigma map of the blended views",
                ))  # fmt: skip
            check_views(
                c, "BlendResult", ds[0], self.R, self.t, self.K, self.image_size,
                self.image_names, self.camera,
            )  # fmt: skip
        if c:
            raise Refused(c)


def _terms(depth, sigma, dhat, conf, log_scale, lam, config):
    valid0, pv, con = _blend_masks(depth, sigma, dhat, conf, config.auto_sigma)
    x0 = torch.where(valid0, depth.clamp_min(MIN_DEPTH).log(), torch.zeros_like(depth))
    D = torch.where(
        valid0 & torch.isfinite(sigma) & (sigma > 0),
        1.0 / sigma.clamp_min(1e-6).square(),
        torch.zeros_like(sigma),
    )
    z = torch.where(
        pv,
        dhat.clamp_min(MIN_DEPTH).log() + log_scale[:, None, None],
        torch.zeros_like(dhat),
    )
    wc0, c_val, r0 = (
        torch.where(pv & valid0, lam * conf, torch.zeros_like(conf)),
        config.gamma_c**2,
        x0 - z,
    )
    g_data = -(wc0 * cauchy_w(r0.square(), c_val) * r0)
    return x0, D, z, g_data, pv & valid0, con, r0


@torch.no_grad()
def blend_depth(
    bank: DeviceBank,
    sigma_pct: torch.Tensor,
    prior: PriorBank,
    *,
    config: BlendConfig = BlendConfig(),
    views_per_piece=None,
) -> BlendResult:
    """Blend frozen BA depth with the per-view aligned value prior via Cauchy IRLS."""
    dev = bank.device
    depth, sigma, dhat, conf = _blend_inputs(bank, sigma_pct, prior)
    N = len(depth)
    # Keep the current iterate and the replay's candidate updates until
    # all rows agree on the stopping iteration.
    step = view_step(dev, depth.shape, 80, fixed=8, views_per_piece=views_per_piece)
    parts = pieces(N, step)
    scales = _to_device(prior.log_scale, dev, torch.float32)

    def terms(sl):
        return _terms(
            depth[sl],
            sigma[sl],
            dhat[sl],
            conf[sl],
            scales[sl],
            float(prior.lam),
            config,
        )

    sc = torch.full((N,), float("nan"), dtype=torch.float32, device=dev)
    current = torch.empty_like(depth)
    for sl in parts:
        data = terms(sl)
        current[sl] = data[0]
        con, r0 = data[-2:]
        for i in range(len(r0)):
            ri = r0[i][con[i]]
            if ri.numel() >= MIN_PRECISE_PX:
                sc[sl.start + i] = 1.4826 * (ri - ri.median()).abs().median()
        del con, r0
        if len(parts) > 1:
            del data
    n_pooled = int(torch.isnan(sc).sum())
    if n_pooled >= N:
        raise _refuse(
            "blend.value_spread",
            f"pooled={n_pooled}/{N}",
            f"no view has >={MIN_PRECISE_PX} precise pixels",
            "check sigma_pct and prior",
        )
    sc = torch.where(torch.isnan(sc), sc.nanmedian(), sc)
    lam_c_view = config.auto_mult / sc.square()

    def solve(sl, minimum):
        x0, D, z, g_data, both, _, _ = data if len(parts) == 1 else terms(sl)
        wc = torch.where(
            both, conf[sl] * lam_c_view[sl, None, None], torch.zeros_like(conf[sl])
        )
        x, c_val = current[sl], config.gamma_c**2
        rc = x - z
        w_val = wc * cauchy_w(rc.square(), c_val)
        diag = D + config.ridge + w_val
        rhs = -(g_data + D * (x - x0) + config.ridge * (x - x0) + w_val * rc)
        return _pcg(_DiagOperator(diag), rhs, config.cg_iters, config.cg_tol, minimum)

    log = []
    for outer in range(config.outers):
        # All rows advance together. Find the last piece to stop and replay
        # from the same x. If a residual rises again, advance the common
        # lower bound until every piece agrees (at latest at the cap).
        it = 0 if len(parts) == 1 else max(solve(sl, 0)[2] for sl in parts)
        while True:
            rows = [solve(sl, it) for sl in parts]
            if len(parts) == 1 or all(row[2] == it for row in rows):
                break
            it = max(row[2] for row in rows)
            del rows
        it = rows[0][2]
        rel = torch.cat([row[1] for row in rows])
        for sl, row in zip(parts, rows):
            current[sl] += row[0]
        del row, rows
        log.append(
            {
                "outer": outer,
                "cg_iters": it,
                "cg_rel_max": float(rel.max()),
                "cg_rel_median": float(rel.median()),
            }
        )
    for sl in parts:
        d = depth[sl]
        current[sl] = torch.where(
            torch.isfinite(d) & (d > MIN_DEPTH), current[sl].exp(), d
        )
    return BlendResult(
        current,
        sigma_pct,
        bank.R,
        bank.t,
        bank.K,
        bank.image_size,
        bank.image_names,
        tuple(float(v) for v in sc.cpu().numpy()),
        tuple(float(v) for v in lam_c_view.cpu().numpy()),
        n_pooled,
        tuple(log),
        bank.camera,
    )


@dataclass(frozen=True)
class DepthBlender:
    """Default value-prior blend stage (step A)."""

    config: BlendConfig = BlendConfig()
    views_per_piece: int | None = None

    def __call__(
        self, bank: DeviceBank, sigma_pct: torch.Tensor, prior: PriorBank
    ) -> BlendResult:
        return blend_depth(
            bank,
            sigma_pct,
            prior,
            config=self.config,
            views_per_piece=self.views_per_piece,
        )

    def precise_views(
        self, bank: DeviceBank, sigma_pct: torch.Tensor, prior: PriorBank
    ) -> int:
        """`views_with_precise_px` under this stage's config: zero means `self(bank,
        sigma_pct, prior)` refuses with `blend.value_spread`."""
        return views_with_precise_px(bank, sigma_pct, prior, config=self.config)
