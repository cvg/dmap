# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP OPENCV_FISHEYE (fx, fy, cx, cy, k1, k2, k3, k4)."""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import atan, cos, gt, land, le, lor, sin, sqrt, where
from .base import DBL_EPSILON_SQ, _converged, _rdepth
from .opencv import OpenCVModel


@dataclass(frozen=True)
class OpenCVFisheyeModel(OpenCVModel):
    """COLMAP OPENCV_FISHEYE (fx, fy, cx, cy, k1, k2, k3, k4): the equidistant model,
    theta = atan(r) with theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4
    theta^8), scaled onto the normalised point (`OpenCVFisheyeCameraModel::Distortion`;
    identity below r = DBL_EPSILON). The unprojection solves theta_d(theta) = |m| by
    NEWTON Newton steps from the fixed-point guess theta_d / (1 + k1 theta_d^2 + ...),
    then r = tan(theta) (the z = 1 ray needs theta < 90 deg); the moved host ray is the
    generic implicit one."""

    move_ray = OpenCVModel.move_ray
    # 1e-16 to theta ~70 deg for every lens of the tests' range (8: 1.4e-9 there)
    NEWTON = 10
    REFRESH_NEWTON = 10
    # the pinhole's Taylor start: tan(theta) = theta (1 + theta^2 / 3 + 2 theta^4 / 15 +
    # 17 theta^6 / 315 + ...)
    PINHOLE_START = (1.0 / 3.0, 2.0 / 15.0, 17.0 / 315.0, 62.0 / 2835.0)
    family = "fisheye"

    @property
    def pinhole_start(self) -> tuple:
        return self.PINHOLE_START

    def _thd(self, p, th):
        t2 = th * th
        t4 = t2 * t2
        return th * (
            1.0
            + p["k1"] * t2
            + p["k2"] * t4
            + p["k3"] * (t4 * t2)
            + p["k4"] * (t4 * t4)
        )

    def project(self, X, theta, eps):
        p = self.split(theta)
        iz = _rdepth(X[2], eps)
        u, v = X[0] * iz, X[1] * iz
        r2 = u * u + v * v
        small = le(r2, DBL_EPSILON_SQ)
        r = sqrt(where(small, 1.0, r2))
        sc = where(small, 1.0, self._thd(p, atan(r)) / r)
        return [p["fx"] * (u * sc) + p["cx"], p["fy"] * (v * sc) + p["cy"]], gt(
            X[2], 0.0 if eps is None else eps
        )

    def _unproject(self, uv, theta, newton):
        """The domain: the Newton root reproduces |m| (`base.NEWTON_TOL`), theta < 90
        deg (cos > 0: a z = 1 ray), theta_d increasing there (the root unique)."""
        p = self.split(theta)
        mx, my = (uv[0] - p["cx"]) / p["fx"], (uv[1] - p["cy"]) / p["fy"]
        rd2 = mx * mx + my * my
        small = le(rd2, DBL_EPSILON_SQ)
        rd = sqrt(where(small, 1.0, rd2))
        k1, k2, k3, k4 = p["k1"], p["k2"], p["k3"], p["k4"]
        t2 = rd * rd
        t4 = t2 * t2
        th = rd / (1.0 + k1 * t2 + k2 * t4 + k3 * (t4 * t2) + k4 * (t4 * t4))
        for _ in range(newton):
            t2 = th * th
            t4 = t2 * t2
            th = th - (self._thd(p, th) - rd) / (
                1.0
                + 3.0 * k1 * t2
                + 5.0 * k2 * t4
                + 7.0 * k3 * (t4 * t2)
                + 9.0 * k4 * (t4 * t4)
            )
        s = where(small, 1.0, (sin(th) / cos(th)) / rd)

        def domain():
            t2 = th * th
            t4 = t2 * t2
            slope = (
                1.0
                + 3.0 * k1 * t2
                + 5.0 * k2 * t4
                + 7.0 * k3 * (t4 * t2)
                + 9.0 * k4 * (t4 * t4)
            )
            e = self._thd(p, th) - rd
            return lor(
                small,
                land(
                    _converged(e * e, rd * rd), land(gt(cos(th), 0.0), gt(slope, 0.0))
                ),
            )

        return [mx * s, my * s, 1.0], domain


OPENCV_FISHEYE = OpenCVFisheyeModel(
    "OPENCV_FISHEYE", ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4")
)
