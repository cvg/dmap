# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP SIMPLE_RADIAL (f, cx, cy, k1): the radial family at k2 = 0
(`radial.RadialModel`)."""

from __future__ import annotations

from .base import _rdepth
from .radial import RadialModel, radial_increasing


class SimpleRadialModel(RadialModel):
    """The principal branch connected to the optical axis: 1 + 3 k1 r^2 > 0.

    Nonnegative k1 imposes no additional restriction on finite projections.
    RADIAL with k2 needs its own connected-domain test and does not inherit this.
    """

    def forward_domain(self, X, theta, eps):
        p = self.split(theta)
        iz = _rdepth(X[2], eps)
        x, y = X[0] * iz, X[1] * iz
        return radial_increasing(x * x + y * y, p["k1"], 0.0)


SIMPLE_RADIAL = SimpleRadialModel("SIMPLE_RADIAL", ("f", "cx", "cy", "k1"))
