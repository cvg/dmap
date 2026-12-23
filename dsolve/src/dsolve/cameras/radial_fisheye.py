# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP RADIAL_FISHEYE (f, cx, cy, k1, k2): Kannala-Brandt with two coefficients."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import atan, cos, gt, land, le, lor, sin, sqrt, where
from .base import DBL_EPSILON_SQ, CameraModel, _converged, _rdepth, implicit_move_ray


@dataclass(frozen=True)
class RadialFisheyeModel(CameraModel):
    """COLMAP RADIAL_FISHEYE (f, cx, cy, k1, k2): the equidistant Kannala-Brandt model
    with two coefficients -- theta = atan(r) of the normalised point, theta_d = theta (1
    + k1 theta^2 + k2 theta^4), the point scaled by theta_d / r (identity below r =
    DBL_EPSILON; `RadialFisheyeCameraModel::Distortion`) -- OPENCV_FISHEYE at fx = fy,
    k3 = k4 = 0 (one focal). k = 0 is the equidistant fisheye, NOT a pinhole: the
    pinhole is tan(theta) = theta (1 + theta^2 / 3 + 2 theta^4 / 15 + ...), so (k1, k2)
    = (1/3, 2/15) is its fifth- order Taylor start (PINHOLE_START).
    Projection closed form; the unprojection solves theta_d(theta) = |m| by NEWTON
    unrolled Newton steps from the fixed-point guess theta_d / (1 + k1 theta_d^2 + k2
    theta_d^4), then r = tan(theta): worst |theta - theta*| 5.1e-10 rad at 7 steps,
    8.9e-16 at 8, over every monotone lens (theta_d' >= 0.3) of k1 in [-0.2, 0.5] x k2
    in [-0.1, 0.2], theta <= 1.2 rad; the z = 1 ray needs theta < 90 deg. The moved host
    ray is the generic implicit one (`implicit_move_ray`: from the projection alone)."""

    NEWTON = 8
    REFRESH_NEWTON = 8
    PINHOLE_START = (1.0 / 3.0, 2.0 / 15.0)
    unprojection = "newton"
    family = "fisheye"
    move_ray = implicit_move_ray

    @property
    def pinhole_start(self) -> tuple:
        return self.PINHOLE_START

    def _thd(self, p, th):
        t2 = th * th
        return th * (1.0 + p["k1"] * t2 + p["k2"] * (t2 * t2))

    def project(self, X, theta, eps):
        p = self.split(theta)
        iz = _rdepth(X[2], eps)
        u, v = X[0] * iz, X[1] * iz
        r2 = u * u + v * v
        small = le(r2, DBL_EPSILON_SQ)
        r = sqrt(where(small, 1.0, r2))
        sc = where(small, 1.0, self._thd(p, atan(r)) / r)
        return [p["f"] * (u * sc) + p["cx"], p["f"] * (v * sc) + p["cy"]], gt(
            X[2], 0.0 if eps is None else eps
        )

    def _unproject(self, uv, theta, newton):
        """The domain: the Newton root reproduces |m| (`base.NEWTON_TOL`), theta < 90
        deg (cos > 0: a z = 1 ray), theta_d increasing there (the root unique)."""
        p = self.split(theta)
        mx, my = (uv[0] - p["cx"]) / p["f"], (uv[1] - p["cy"]) / p["f"]
        rd2 = mx * mx + my * my
        small = le(rd2, DBL_EPSILON_SQ)
        rd = sqrt(where(small, 1.0, rd2))
        k1, k2 = p["k1"], p["k2"]
        t2 = rd * rd
        th = rd / (1.0 + k1 * t2 + k2 * (t2 * t2))
        for _ in range(newton):
            t2 = th * th
            th = th - (th * (1.0 + k1 * t2 + k2 * (t2 * t2)) - rd) / (
                1.0 + 3.0 * k1 * t2 + 5.0 * k2 * (t2 * t2)
            )
        s = where(small, 1.0, (sin(th) / cos(th)) / rd)

        def domain():
            t2 = th * th
            slope = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * (t2 * t2)
            e = self._thd(p, th) - rd
            return lor(
                small,
                land(
                    _converged(e * e, rd * rd), land(gt(cos(th), 0.0), gt(slope, 0.0))
                ),
            )

        return [mx * s, my * s, 1.0], domain


RADIAL_FISHEYE = RadialFisheyeModel("RADIAL_FISHEYE", ("f", "cx", "cy", "k1", "k2"))
