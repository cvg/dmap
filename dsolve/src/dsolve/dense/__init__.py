# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Dense bundle adjustment from matches in original-image pixels."""

from dsolve.expr.observations import normalized_pixels, store_values

from ._inputs import Inputs, validate_match_shapes
from ._matches import ObservationContract
from ._options import GNC, Options, Prior, trust_region
from ._problem import problem, view_weight


def solve(inputs, options=None, *, device="cuda", donate=False, statistics=False):
    """Solve a single scene, returning an owned solution."""
    import dsolve

    return dsolve.solve(
        problem(inputs, options), device=device, donate=donate, statistics=statistics
    )


__all__ = [
    "ObservationContract",
    "store_values",
    "normalized_pixels",
    "Inputs",
    "Options",
    "Prior",
    "GNC",
    "trust_region",
    "problem",
    "solve",
    "view_weight",
    "validate_match_shapes",
]
