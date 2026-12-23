# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Backend-neutral declarations of qualified, immutable launch geometry.

The accepted geometry options are declared independently of their values. A backend's
`Toolchain.geometry` translates a declaration to its own keyword vocabulary
(`backend.qualified_options`, `backend.fixed_options`).
"""

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class FixedLaunch:
    """Fixed warp geometry, without architecture tuning or overrides."""

    num_warps: int
    takes: ClassVar[tuple[str, ...]] = ("num_warps",)

    @property
    def options(self):
        return {"num_warps": self.num_warps}
