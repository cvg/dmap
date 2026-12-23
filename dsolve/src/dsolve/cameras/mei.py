# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The unified camera model MEI (f, cx, cy, xi)."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import ge, gt, land, maximum, sqrt
from .base import CameraModel, _rdepth


@dataclass(frozen=True)
class UnifiedModel(CameraModel):
    """The unified camera model (Geyer-Daniilidis / Mei; ViPE's `MEI`): a point projects
    through the unit sphere, shifted by xi along the axis, onto the image plane --
        u = f X / (Z + xi |X|) + cx,   v = f Y / (Z + xi |X|) + cy
        in front iff Z + xi |X| > eps
    (one focal f; xi = 0 is a pinhole). Its unprojection is CLOSED FORM (no Newton, no
    implicit-function rule), with m = ((u - cx) / f, (v - cy) / f), r2 = |m|^2:
        k = (xi + sqrt(1 + (1 - xi^2) r2)) / (1 + r2),
        the z = 1 ray (k m / (k - xi), 1)
    valid while 1 + (1 - xi^2) r2 >= 0 and k > xi (in front: a field of view below
    180 deg for z = 1 rays; alpha stays the inverse z-depth)."""

    family = "unified"

    def project(self, X, theta, eps):
        p = self.split(theta)
        n = sqrt(X[0] * X[0] + X[1] * X[1] + X[2] * X[2])
        den = X[2] + p["xi"] * n
        iz = _rdepth(den, eps)
        return [p["f"] * X[0] * iz + p["cx"], p["f"] * X[1] * iz + p["cy"]], gt(
            den, 0.0 if eps is None else eps
        )

    def _unproject(self, uv, theta, newton):
        """The domain: q = 1 + (1 - xi^2) r2 >= 0 and k > xi (outside it the root reads
        max(q, 0): a guard)."""
        p = self.split(theta)
        mx, my = (uv[0] - p["cx"]) / p["f"], (uv[1] - p["cy"]) / p["f"]
        r2 = mx * mx + my * my
        xi = p["xi"]
        q = 1.0 + (1.0 - xi * xi) * r2
        k = (xi + sqrt(maximum(q, 0.0))) / (1.0 + r2)
        s = k / (k - xi)
        return [mx * s, my * s, 1.0], lambda: land(ge(q, 0.0), gt(k, xi))


MEI = UnifiedModel("MEI", ("f", "cx", "cy", "xi"))
