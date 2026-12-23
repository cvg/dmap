# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The observed depth of a Point3 track (an RGB-D or predicted depth map sampled at the
observation): r = log z - log d - l, z the point's depth in its camera (the
reprojection's camera-frame point in the role `pose`), d the observed depth (datum
`depth`), l the image's log depth scale (role `depth_scale`, a LogScale family; held
for a metric depth). Valid where z > 0 and d > 0; an invalid row costs its loss's
`invalid` rule. Per-row losses: a family per loss, the rows' weights its `weight`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from dsolve.errors import refuse_setting
from dsolve.expr import gt, land, log, where
from dsolve.geometry.landmarks import Point3
from dsolve.geometry.manifolds import LogScale

from .base import ANY_SE3, Datum, Objective, Residual, Role
from .reprojection import camera_point

DEPTH = Datum("depth")
INV_RADIUS = Datum("inv_radius")


@dataclass(frozen=True)
class DepthObservation(Objective):
    """The observed log depth of a Point3 (module docstring); build it with
    `depth_observation()`."""

    radius: bool = field(default=False, kw_only=True)

    name: ClassVar[str] = "depth_observation"
    roles: ClassVar[tuple] = (Role("pose", ANY_SE3), Role("depth_scale", LogScale()))
    landmarks: ClassVar[tuple] = (Point3,)
    unit: ClassVar[None] = None

    def __post_init__(self):
        if not isinstance(self.radius, bool):
            raise refuse_setting(
                "DepthObservation.radius",
                repr(self.radius),
                "True or False",
                "pass True or False",
            )

    @property
    def data(self) -> tuple:
        return (DEPTH, INV_RADIUS) if self.radius else (DEPTH,)

    def residual(self, x) -> Residual:
        return self.at_point(x, *x.landmark())

    def at_point(self, x, point, tangent) -> Residual:
        """The same depth row for a moving or data-held world point."""
        z = camera_point(x, point, tangent)[2]
        (d,) = x.data("depth", 1)
        lv = x.perturbed("depth_scale")[0]
        ok = land(gt(z, 0.0), gt(d, 0.0))
        r = log(where(ok, z, 1.0)) - log(where(ok, d, 1.0)) - lv
        if self.radius:
            r = r * x.data("inv_radius", 1)[0]
        return Residual((r,), ok, 1.0)


def depth_observation(*, radius: bool = False) -> DepthObservation:
    """The depth observation (module docstring) on Tracks over Point3; refs pose (SE3),
    depth_scale (LogScale, by image); data depth (n,); its loss's `invalid` rule set.
    With `radius`, supply positive inv_radius = 1/a and weight w*a**2 under a
    unit-radius loss: this represents per-row radii exactly for trivial, Huber, soft-L1
    and Cauchy losses."""
    return DepthObservation(radius=radius)


__all__ = ["DepthObservation", "depth_observation"]
