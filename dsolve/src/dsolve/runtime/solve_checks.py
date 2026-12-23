# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Solve requests checked against the compiled problem."""

from dsolve.errors import Collector
from dsolve.problem.bindtime import COMPILED_SOLVER
from dsolve.solver import TrustRegion


def check_solver(solver, tr: TrustRegion, phases, out: Collector) -> None:
    """A solve's `TrustRegion` against the compiled one `tr` (`COMPILED_SOLVER`, its
    iterations the table's rows and, with the problem's `phases`, theirs)."""
    if not isinstance(solver, TrustRegion):
        out.add(
            "setting",
            "solve solver",
            repr(solver),
            "a solve's solver is a TrustRegion",
            "pass TrustRegion(...)",
        )
        return
    for name in COMPILED_SOLVER:
        if getattr(solver, name) != getattr(tr, name):
            out.add(
                "setting",
                f"solve solver.{name}",
                repr(getattr(solver, name)),
                f"the problem was compiled with {getattr(tr, name)!r}",
                f"compile the problem again with this {name}",
            )
    n, most = solver.max_num_iterations, tr.max_num_iterations
    if n > most or (phases and n != most):
        out.add(
            "setting",
            "solve solver.max_num_iterations",
            repr(n),
            f"the problem's phases run {most} iterations"
            if phases
            else f"the problem was compiled for at most {most} iterations",
            "compile the problem again with this max_num_iterations",
        )


def check_statistics(lms, out: Collector) -> None:
    """The statistics are a scalar depth landmark's, in log depth
    (`solution.STATISTICS`): `lms` (name, landmark (its chart `type`)) of every
    landmark of the problem, a name each (the plan site's rule too, `prepared`)."""
    if not lms:
        out.add(
            "not_built",
            "solve statistics",
            "a problem without landmarks",
            "the statistics are per landmark",
            "solve without statistics",
        )
    for name, f in lms:
        if f.type.kind not in ("InvDepth", "LogInvDepth"):
            out.add(
                "not_built",
                f"solve statistics of {name!r}",
                f"a {f.type.kind} landmark",
                "the statistics are a scalar depth's, in log depth",
                "solve without statistics",
            )
