# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The enhanced unified camera model with one focal length, SIMPLE_EUCM (f, cx, cy,
alpha, beta)."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import ge, gt, land, maximum, sqrt
from .base import CameraModel, _rdepth


@dataclass(frozen=True)
class EnhancedUnifiedModel(CameraModel):
    """The enhanced unified camera model (EUCM; Khomutenko, Garcia, Martinet 2016 --
    Basalt's / Kalibr's `eucm`): the unified model with the unit sphere generalised to
    an ellipsoid (beta) --
        d = sqrt(beta (X^2 + Y^2) + Z^2),   den = alpha d + (1 - alpha) Z
        u = f X / den + cx,   v = f Y / den + cy        in front iff den > eps
    (one focal f: COLMAP's EUCM with fx = fy, as SIMPLE_PINHOLE is PINHOLE; alpha = 0 is
    a pinhole for any beta; beta = 1 is the unified model: SIMPLE_EUCM(f, alpha, 1) ==
    MEI(f / (1 - alpha), xi = alpha / (1 - alpha))). Its unprojection is CLOSED FORM
    (Basalt's ExtendedUnifiedCamera::unproject), with m = ((u - cx) / f, (v - cy) / f),
    r2 = |m|^2:
        mz = (1 - beta alpha^2 r2) / (alpha sqrt(1 - (2 alpha - 1) beta r2) + 1
             - alpha),   the z = 1 ray (m / mz, 1)
    valid while 1 - (2 alpha - 1) beta r2 >= 0 and mz > 0 (a field of view below 180 deg
    for z = 1 rays; the point variable stays the inverse z-depth). The front predicate
    is the unified model's (den > eps); Basalt's stricter one for alpha > 0.5 (Z > -w d)
    only matters beyond 90 deg off the axis. Its pinhole start is (alpha, beta) = (0, 1)
    (alpha = 0 projects as a pinhole for every beta; beta = 1 keeps alpha observable);
    beta > 0 is its domain (a negative alpha, a pincushion lens, is a valid warm
    start)."""

    bounds = {"beta": (0.0, None)}
    family = "enhanced_unified"

    @property
    def pinhole_start(self) -> tuple:
        return (0.0, 1.0)

    def project(self, X, theta, eps):
        p = self.split(theta)
        a, b = p["alpha"], p["beta"]
        d = sqrt(b * (X[0] * X[0] + X[1] * X[1]) + X[2] * X[2])
        den = a * d + (1.0 - a) * X[2]
        iz = _rdepth(den, eps)
        return [p["f"] * X[0] * iz + p["cx"], p["f"] * X[1] * iz + p["cy"]], gt(
            den, 0.0 if eps is None else eps
        )

    def _unproject(self, uv, theta, newton):
        """The domain: q = 1 - (2 alpha - 1) beta r2 >= 0 and mz > 0 (outside it the
        root reads max(q, 0): a guard)."""
        p = self.split(theta)
        mx, my = (uv[0] - p["cx"]) / p["f"], (uv[1] - p["cy"]) / p["f"]
        r2 = mx * mx + my * my
        a, b = p["alpha"], p["beta"]
        num = 1.0 - b * (a * a) * r2
        q = 1.0 - (2.0 * a - 1.0) * b * r2
        mz = num / (a * sqrt(maximum(q, 0.0)) + (1.0 - a))
        s = 1.0 / mz
        return [mx * s, my * s, 1.0], lambda: land(ge(q, 0.0), gt(mz, 0.0))


SIMPLE_EUCM = EnhancedUnifiedModel("SIMPLE_EUCM", ("f", "cx", "cy", "alpha", "beta"))
