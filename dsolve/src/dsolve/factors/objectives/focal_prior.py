# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A log focal prior on a camera, independent of any landmark."""

from dataclasses import dataclass
from typing import ClassVar

from dsolve.cameras import Camera
from dsolve.expr import log

from .base import Datum, Objective, Residual, Role


@dataclass(frozen=True)
class FocalPrior(Objective):
    """r = (log(mean focal) - log_focal) / sigma; mean focal is f or (fx+fy)/2."""

    name: ClassVar[str] = "focal_prior"
    roles: ClassVar[tuple] = (Role("camera", Camera),)
    data: ClassVar[tuple] = (Datum("log_focal"), Datum("sigma"))
    unit: ClassVar[None] = None

    def residual(self, x) -> Residual:
        p, names = x.perturbed("camera"), x.vartype("camera").storage
        f = (
            p[names.index("f")]
            if "f" in names
            else (p[names.index("fx")] + p[names.index("fy")]) * 0.5
        )
        return Residual(((log(f) - x.data("log_focal", 1)[0]) / x.data("sigma", 1)[0],))


def focal_prior() -> FocalPrior:
    """On NoLandmark: ref camera; data log_focal (log measured focal), sigma > 0."""
    return FocalPrior()


__all__ = ["FocalPrior", "focal_prior"]
