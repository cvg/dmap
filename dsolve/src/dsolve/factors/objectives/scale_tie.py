# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The log-scale tie: r = s_a - s_b between two log-scales. Over every pair a < b of V
scales with weight lam / V, 1/2 sum mag r^2 = 1/2 lam sum_i (s_i - mean s)^2: the spread
of the per-image log-scales is penalised and their common value stays free (the Hessian
lam (I - 11'/V) has rank V - 1). The weight lam / V is the family's weight, not a factor
inside the residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from dsolve.geometry.manifolds import LogScale

from .base import Objective, Residual, Role


@dataclass(frozen=True)
class ScaleTie(Objective):
    """The difference of two log-scales (module docstring); build it with
    `scale_tie()`."""

    name: ClassVar[str] = "scale_tie"
    roles: ClassVar[tuple] = (Role("a", LogScale()), Role("b", LogScale()))

    def residual(self, x) -> Residual:
        a, b = (x.perturbed(r)[0] for r in ("a", "b"))
        return Residual((a - b,))


def scale_tie() -> ScaleTie:
    """The log-scale tie (module docstring) on `NoLandmark(P)`; refs a, b (LogScale,
    e.g. scale[obs.row.map(ia)])."""
    return ScaleTie()


__all__ = ["ScaleTie", "scale_tie"]
