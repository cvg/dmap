# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The principal-point prior: r = (cx, cy) - target per camera row, in original-image
pixels, with `target` (n, 2) as data (typically the cameras' initial principal points).
With TrivialLoss and weight lam its cost is 1/2 lam |c - c0|^2 and it enters the merit
like every other term, so the trust region's decision sees what a step that moves the
principal point costs. The pull is quadratic from the target: no dead zone, no hinge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from dsolve.cameras.camera import Camera

from .base import Datum, Objective, Residual, Role


@dataclass(frozen=True)
class PrincipalPointPrior(Objective):
    """A camera's principal point against a target, in original-image pixels (module
    docstring); build it with `principal_point_prior()`."""

    name: ClassVar[str] = "principal_point_prior"
    roles: ClassVar[tuple] = (Role("camera", Camera),)
    data: ClassVar[tuple] = (Datum("target", (2,)),)
    unit: ClassVar[str] = "pixels"

    def residual(self, x) -> Residual:
        vt, p = x.vartype("camera"), x.perturbed("camera")
        t = x.data("target", 2)
        return Residual(
            (p[vt.storage.index("cx")] - t[0], p[vt.storage.index("cy")] - t[1])
        )


def principal_point_prior() -> PrincipalPointPrior:
    """The principal-point prior (module docstring) on `NoLandmark(C)`; ref camera
    (Camera, cam[obs.row]); data target (C, 2): the initial principal points."""
    return PrincipalPointPrior()


__all__ = ["PrincipalPointPrior", "principal_point_prior"]
