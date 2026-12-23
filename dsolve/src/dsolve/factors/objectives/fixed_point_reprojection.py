# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The reprojection of a constant world point: the point is a datum per observation, not
a variable. It is the Point3 reprojection with the point held where it is -- the same
projection, validity and loss (`Reprojection.project_point`): X_c = R_wc^T (X - t_wc) or
R_cw X + t_cw by the pose's convention, then the camera's projection; `validity` "image"
z > front_eps and uv in [0, W] x [0, H], "front" z > front_eps (COLMAP's), "none" every
observation valid.

On `NoLandmark(n)`: nothing is eliminated, each observation adds to the pose and camera
rows only. A point seen by many observations is repeated in their data
(`point[obs_point]`). This is how a caller holds points: a landmark family is
eliminated, never held (`Problem.validate`), so the constant points leave
the landmark family and their observations come here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .base import Datum, Objective, Residual, optional
from .reprojection import TRACK_ROLES, Reprojection

POINT = Datum("point", (3,))


@dataclass(frozen=True)
class FixedPointReprojection(Objective):
    """`front_eps`, `validity`, `forward_domain`: `Reprojection`'s on a Point3;
    build it with `fixed_point_reprojection()`."""

    front_eps: float = 1e-4
    validity: str = "image"
    forward_domain: bool = optional(kw_only=True, omit_default=True)

    name: ClassVar[str] = "fixed_point_reprojection"
    roles: ClassVar[tuple] = TRACK_ROLES
    unit: ClassVar[str] = "pixels"

    def __post_init__(self):
        self.projection()  # Reprojection checks the settings

    @property
    def data(self) -> tuple:
        return (POINT, *self.projection().data)

    def projection(self) -> Reprojection:
        """The Point3 reprojection this one holds the point of."""
        return Reprojection(
            front_eps=self.front_eps,
            validity=self.validity,
            forward_domain=self.forward_domain,
        )

    def check(self, where: str, refs: dict, incidence, out) -> None:
        super().check(where, refs, incidence, out)
        self.projection().check(where, refs, incidence, out)

    def residual(self, x) -> Residual:
        return self.projection().project_point(x, x.data("point", 3), None)


def fixed_point_reprojection(
    *,
    front_eps: float = 1e-4,
    validity: str = "image",
    forward_domain: bool = False,
) -> FixedPointReprojection:
    """The reprojection of constant world points (module docstring) on `NoLandmark(n)`;
    refs pose (SE3, either convention) and camera (Camera); data point (n, 3) world
    points, uv (n, 2) original-image pixels; its loss scale is in Pixels."""
    return FixedPointReprojection(front_eps, validity, forward_domain=forward_domain)


__all__ = ["FixedPointReprojection", "fixed_point_reprojection"]
