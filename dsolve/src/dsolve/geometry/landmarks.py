# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Landmark coordinates, independent of observations and solvers."""

from __future__ import annotations

from dataclasses import dataclass, field

from dsolve.errors import refuse_setting

from .manifolds import InvDepth, LogInvDepth, R, VarType


@dataclass(frozen=True)
class AnchoredDepth:
    """Inverse depth along the host pixel's z = 1 ray, in an additive or logarithmic
    chart."""

    chart: VarType

    def __post_init__(self):
        if self.chart not in (InvDepth(), LogInvDepth()):
            raise refuse_setting(
                "AnchoredDepth.chart",
                repr(self.chart),
                "InvDepth() or LogInvDepth()",
                "set InvDepth() or LogInvDepth()",
            )


@dataclass(frozen=True)
class Point3:
    """A three-dimensional Euclidean landmark."""

    chart: VarType = field(default_factory=lambda: R(3))

    def __post_init__(self):
        if self.chart != R(3):
            raise refuse_setting("Point3.chart", repr(self.chart), "R(3)", "set R(3)")
