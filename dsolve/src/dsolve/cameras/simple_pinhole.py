# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP SIMPLE_PINHOLE (f, cx, cy)."""

from __future__ import annotations

from .pinhole import PinholeModel

SIMPLE_PINHOLE = PinholeModel("SIMPLE_PINHOLE", ("f", "cx", "cy"))
