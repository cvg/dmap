# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP OPENCV (fx, fy, cx, cy, k1, k2, p1, p2)."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import gt, land
from .base import CameraModel, _converged, _rdepth, implicit_move_ray


@dataclass(frozen=True)
class OpenCVModel(CameraModel):
    """COLMAP OPENCV (fx, fy, cx, cy, k1, k2, p1, p2): radial k1 r^2 + k2 r^4 and
    tangential p1, p2 on the normalised point (`colmap/sensor/models.h`,
    OpenCVCameraModel::Distortion). The unprojection has no closed form: NEWTON 2-D
    Newton steps on the forward distortion (its analytic, symmetric 2 x 2 Jacobian) from
    x = m; the moved host ray is the generic implicit one (`implicit_move_ray`)."""

    unprojection = "newton"
    NEWTON = 20
    REFRESH_NEWTON = 20
    move_ray = implicit_move_ray

    def project(self, X, theta, eps):
        p = self.split(theta)
        iz = _rdepth(X[2], eps)
        u, v = X[0] * iz, X[1] * iz
        u2, uv, v2 = u * u, u * v, v * v
        r2 = u2 + v2
        radial = p["k1"] * r2 + p["k2"] * (r2 * r2)
        du = u * radial + 2.0 * p["p1"] * uv + p["p2"] * (r2 + 2.0 * u2)
        dv = v * radial + 2.0 * p["p2"] * uv + p["p1"] * (r2 + 2.0 * v2)
        return [p["fx"] * (u + du) + p["cx"], p["fy"] * (v + dv) + p["cy"]], gt(
            X[2], 0.0 if eps is None else eps
        )

    def _unproject(self, uv, theta, newton):
        """The domain: the Newton solution reproduces the pixel (`base.NEWTON_TOL`)
        where the forward distortion is locally invertible and orientation-preserving
        (its Jacobian's diagonal and determinant positive)."""
        p = self.split(theta)
        xd, yd = (uv[0] - p["cx"]) / p["fx"], (uv[1] - p["cy"]) / p["fy"]
        k1, k2, p1, p2 = p["k1"], p["k2"], p["p1"], p["p2"]
        x, y = xd, yd
        for _ in range(newton):
            r2 = x * x + y * y
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            g = 2.0 * k1 + 4.0 * k2 * r2  # d rad / d(r^2) * 2
            fx = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd
            fy = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd
            a = rad + g * x * x + 2.0 * p1 * y + 6.0 * p2 * x
            b = g * x * y + 2.0 * p1 * x + 2.0 * p2 * y
            d = rad + g * y * y + 6.0 * p1 * y + 2.0 * p2 * x
            det = a * d - b * b  # the Jacobian is symmetric (b = c)
            x, y = x - (d * fx - b * fy) / det, y - (a * fy - b * fx) / det

        def domain():
            r2 = x * x + y * y
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            g = 2.0 * k1 + 4.0 * k2 * r2
            ex = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd
            ey = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd
            a = rad + g * x * x + 2.0 * p1 * y + 6.0 * p2 * x
            b = g * x * y + 2.0 * p1 * x + 2.0 * p2 * y
            d = rad + g * y * y + 6.0 * p1 * y + 2.0 * p2 * x
            return land(
                _converged(ex * ex + ey * ey, xd * xd + yd * yd),
                land(gt(a, 0.0), gt(a * d - b * b, 0.0)),
            )

        return [x, y, 1.0], domain


OPENCV = OpenCVModel("OPENCV", ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"))
