# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Release limits shared by the reference and generated solvers."""

from dsolve import Refusal, Refused, ir
from dsolve.ir.analysis.normal import chain


def check(problem):
    """Inspect declared reads before any device or kernel work."""
    unsupported = []
    # A star reads its landmark directly or through the join's projection.
    if any(
        isinstance(a.field, ir.Landmark) and a.path.maps and not a.path.maps[-1].of
        for factor in problem.of(ir.Factor)
        for a in factor.inputs
    ):
        unsupported.append("tracks")
    if any(len(chain(d @ d.space)) > 1 for d in problem.of(ir.Derived)):
        unsupported.append("rigs")
    if unsupported:
        raise Refused(
            Refusal(
                "not_built",
                "dsolve.compile",
                feature,
                f"this release does not support {feature}",
                "use dense stars with independent view poses",
            )
            for feature in unsupported
        )
