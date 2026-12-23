# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Depth observations of held world points on NoLandmark rows."""

from dataclasses import dataclass
from typing import ClassVar

from .depth_observation import DepthObservation
from .fixed_point_reprojection import POINT


@dataclass(frozen=True)
class FixedPointDepthObservation(DepthObservation):
    """DepthObservation with a datum point (n, 3), with no landmark tangent."""

    name: ClassVar[str] = "fixed_point_depth_observation"
    landmarks: ClassVar[tuple] = ()

    @property
    def data(self) -> tuple:
        return (POINT, *super().data)

    def residual(self, x):
        return self.at_point(x, x.data("point", 3), None)


def fixed_point_depth_observation(*, radius: bool = False):
    """The depth row on NoLandmark: refs pose, depth_scale; data point, depth,
    inv_radius with radius (DepthObservation's contract)."""
    return FixedPointDepthObservation(radius=radius)


__all__ = ["FixedPointDepthObservation", "fixed_point_depth_observation"]
