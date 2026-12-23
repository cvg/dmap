# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP RADIAL (f, cx, cy, k1, k2) and the radial family's math (SIMPLE_RADIAL is the
k2 = 0 member)."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import gt, land, undistort
from .base import CameraModel, _converged, _rdepth


@dataclass(frozen=True)
class RadialModel(CameraModel):
    """COLMAP SIMPLE_RADIAL (f, cx, cy, k1) / RADIAL (f, cx, cy, k1, k2): x_d = D(x) x,
    D = 1 + k1 |x|^2 + k2 |x|^4, on the normalised point x = X_xy / X_z. The
    unprojection is iterative, so the moved host ray is the implicit `undistort` (value:
    the data ray; derivative: the implicit-function rule), checked against central
    differences of the exact moved ray.
    `unproject` is the explicit inverse (`undistort_explicit`: the inverse polynomial,
    then NEWTON Newton steps; fp64 convergence), valid where the solution reproduces the
    pixel (`base.NEWTON_TOL`) and D(r) r is increasing there (1 + 3 k1 r^2 + 5 k2 r^4 >
    0: the root unique). The reprojection's host ray takes a fixed REFRESH_NEWTON = 2
    steps after the polynomial, not the converged inverse: the two rays differ under
    strong distortion, so the count is a numerical contract."""

    unprojection = "implicit"
    NEWTON = 10
    REFRESH_NEWTON = 2

    def _k(self, p):
        return p["k1"], (p["k2"] if "k2" in p else 0.0)

    def project(self, X, theta, eps):
        p = self.split(theta)
        iz = _rdepth(X[2], eps)
        x, y = X[0] * iz, X[1] * iz
        k1, k2 = self._k(p)
        r2 = x * x + y * y
        d = 1.0 + k1 * r2 + k2 * (r2 * r2)
        return [p["f"] * (d * x) + p["cx"], p["f"] * (d * y) + p["cy"]], gt(
            X[2], 0.0 if eps is None else eps
        )

    def distort(self, u, theta):
        p = self.split(theta)
        k1, k2 = self._k(p)
        r2 = u[0] * u[0] + u[1] * u[1]
        d = 1.0 + k1 * r2 + k2 * (r2 * r2)
        return [d * u[0], d * u[1]]

    def _unproject(self, uv, theta, newton):
        p = self.split(theta)
        k1, k2 = self._k(p)
        px, py = (uv[0] - p["cx"]) / p["f"], (uv[1] - p["cy"]) / p["f"]
        ux, uy = undistort_explicit(px, py, k1, k2, newton)

        def domain():
            r2 = ux * ux + uy * uy
            d = 1.0 + k1 * r2 + k2 * (r2 * r2)
            ex, ey = ux * d - px, uy * d - py
            return land(
                _converged(ex * ex + ey * ey, px * px + py * py),
                radial_increasing(r2, k1, k2),
            )

        return [ux, uy, 1.0], domain

    def move_ray(self, ray, theta, theta1):
        p, p1 = self.split(theta), self.split(theta1)
        # the pixel the ray projects to at theta, normalised
        dx = self.distort(ray, theta)
        px = [p["f"] * dx[0] + p["cx"], p["f"] * dx[1] + p["cy"]]
        pn = [(px[0] - p1["cx"]) / p1["f"], (px[1] - p1["cy"]) / p1["f"]]
        k1, k2 = self._k(p1)
        u = undistort(pn, k1, k2, [ray[0], ray[1]])
        return [u[0], u[1], 1.0]


def radial_increasing(r2, k1, k2):
    """Positive radial derivative; a connected-domain test only when k2 is zero."""
    return gt(1.0 + 3.0 * k1 * r2 + 5.0 * k2 * (r2 * r2), 0.0)


def radial_inverse_coeffs(k1, k2):
    """Drap-Lefevre inverse coefficients b1..b4, Fuss-Catalan b5 and b6."""
    k1sq = k1 * k1
    k1cb = k1sq * k1
    k1q = k1sq * k1sq
    return (
        -k1,
        3.0 * k1sq - k2,
        8.0 * k1 * k2 - 12.0 * k1cb,
        55.0 * k1q - 55.0 * k1sq * k2 + 5.0 * k2 * k2,
        -273.0 * k1q * k1,
        1428.0 * k1cb * k1cb,
    )


def undistort_explicit(px, py, k1, k2, n_newton: int) -> list:
    """The undistorted normalised point of (px, py): the inverse polynomial, then Newton
    (closed-form 2x2)."""
    b1, b2, b3, b4, b5, b6 = radial_inverse_coeffs(k1, k2)
    r2 = px * px + py * py
    poly = 1.0 + r2 * (b1 + r2 * (b2 + r2 * (b3 + r2 * (b4 + r2 * (b5 + r2 * b6)))))
    ux, uy = px * poly, py * poly
    for _ in range(n_newton):
        ru2 = ux * ux + uy * uy
        radial = ru2 * (k1 + ru2 * k2)
        d_radial = 2.0 * k1 + 4.0 * k2 * ru2
        gx = ux * (1.0 + radial) - px
        gy = uy * (1.0 + radial) - py
        a = 1.0 + radial + ux * ux * d_radial
        b = 1.0 + radial + uy * uy * d_radial
        c = ux * uy * d_radial
        det = a * b - c * c
        ux, uy = ux - (b * gx - c * gy) / det, uy - (a * gy - c * gx) / det
    return [ux, uy]


RADIAL = RadialModel("RADIAL", ("f", "cx", "cy", "k1", "k2"))
