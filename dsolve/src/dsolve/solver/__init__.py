# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres' trust-region and Levenberg-Marquardt solver policy.

`TrustRegion` holds the solver options, with Ceres' Solver::Options names and defaults.
The policy itself (the step decision, the radius update, the summary table) is in
`dsolve.solver.trust_region`.
"""

from __future__ import annotations

from .options import TrustRegion

__all__ = ["TrustRegion"]
