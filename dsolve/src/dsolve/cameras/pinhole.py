# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP PINHOLE (fx, fy, cx, cy)."""

from __future__ import annotations

from .base import CameraModel


class PinholeModel(CameraModel):
    """A pinhole has no forward-branch restriction beyond cheirality."""

    def forward_domain(self, X, theta, eps):
        return True


PINHOLE = PinholeModel("PINHOLE", ("fx", "fy", "cx", "cy"))
