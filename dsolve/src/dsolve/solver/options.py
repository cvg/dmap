# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres Solver::Options defaults, plus landmark damping, projected line-search
selection and the trust region's scope.

Option names and defaults follow Ceres Solver 2.2.0 (include/ceres/solver.h).
Dense recipes must explicitly override max_num_iterations=20 and function_tolerance=0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

from dsolve.errors import refuse_setting

from .lm import MIN_LM_DIAGONAL, MAX_LM_DIAGONAL
from .trust_region import PARAMS

SCOPES = ("global", "landmark")
#: each field's binding time (`dsolve.problem.bindtime`): data, kernel in the generated
#: text or a captured graph (the damping, the Armijo constant), structure in the plan
#: (the search's host steps, the route, the iteration count); `solve`: a solve may set
#: it (`Scene.solve(solver=)`; the iterations up to the compiled count)
_DATA, _KERNEL, _STRUCTURE = ({"bind": t} for t in ("data", "kernel", "structure"))
_DATA = _DATA | {"solve": True}


@dataclass(frozen=True)
class TrustRegion:
    """Ceres' Solver::Options (module docstring). On the generated fp32 kernels the step
    near convergence is bounded below by the gradient's fp32 floor through S^-1, so
    `parameter_tolerance` (and `function_tolerance`) stops can come later than on the
    CPU (fp64). `scope`: "global", one trust region over the whole problem (Ceres');
    "landmark", the same policy run once per landmark, each with its own state, so a
    solve's result does not depend on how its landmarks are batched -- for a problem
    whose landmarks are independent (`Problem.validate`)."""

    max_num_iterations: int = field(default=50, metadata=_STRUCTURE | {"solve": True})
    function_tolerance: float = field(default=1e-6, metadata=_DATA)
    gradient_tolerance: float = field(default=1e-10, metadata=_DATA)
    parameter_tolerance: float = field(default=1e-8, metadata=_DATA)
    initial_trust_region_radius: float = field(default=1e4, metadata=_DATA)
    max_trust_region_radius: float = field(default=1e16, metadata=_DATA)
    min_trust_region_radius: float = field(default=1e-32, metadata=_DATA)
    min_relative_decrease: float = field(default=1e-3, metadata=_DATA)
    min_lm_diagonal: float = field(default=MIN_LM_DIAGONAL, metadata=_KERNEL)
    max_lm_diagonal: float = field(default=MAX_LM_DIAGONAL, metadata=_KERNEL)
    max_num_consecutive_invalid_steps: int = field(default=5, metadata=_DATA)
    jacobi_scaling: bool = field(default=True, metadata=_KERNEL)
    landmark_damping: float = field(default=0.0, metadata=_KERNEL)
    # Dense solves disable Ceres' bounded-problem line search.
    use_projected_line_search: bool = field(default=False, metadata=_STRUCTURE)
    line_search_sufficient_function_decrease: float = field(
        default=1e-4, metadata=_KERNEL
    )
    max_line_search_step_contraction: float = field(default=1e-3, metadata=_DATA)
    min_line_search_step_contraction: float = field(default=0.6, metadata=_DATA)
    max_num_line_search_step_size_iterations: int = field(default=20, metadata=_DATA)
    min_line_search_step_size: float = field(default=1e-9, metadata=_DATA)
    scope: str = field(default="global", metadata=_STRUCTURE)

    def __post_init__(self):
        integers = (
            "max_num_iterations",
            "max_num_consecutive_invalid_steps",
            "max_num_line_search_step_size_iterations",
        )
        switches = ("jacobi_scaling", "use_projected_line_search")
        nonnegative = (
            "function_tolerance",
            "gradient_tolerance",
            "parameter_tolerance",
            "landmark_damping",
            "min_relative_decrease",
        )

        def refused(name, value, domain):
            return refuse_setting(
                f"TrustRegion.{name}", repr(value), domain, f"set {domain}"
            )

        for f in fields(self):
            name, value = f.name, getattr(self, f.name)
            if name == "scope":
                if not isinstance(value, str) or value not in SCOPES:
                    raise refused(name, value, f"one of {SCOPES}")
            elif name in switches:
                if not isinstance(value, bool):
                    raise refused(name, value, "True or False")
            elif name in integers:
                lo = 0 if name == "max_num_iterations" else 1
                if isinstance(value, bool) or not isinstance(value, int) or value < lo:
                    raise refused(name, value, f"an integer >= {lo}")
            else:
                bound = ">= 0" if name in nonnegative else "> 0"
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise refused(name, value, f"a finite number {bound}")
                try:
                    number = float(value)
                except OverflowError:
                    raise refused(name, value, f"a finite number {bound}") from None
                if not math.isfinite(number) or (
                    number < 0 if name in nonnegative else number <= 0
                ):
                    raise refused(name, value, f"a finite number {bound}")
        lo, hi = self.min_trust_region_radius, self.max_trust_region_radius
        if not lo <= self.initial_trust_region_radius <= hi:
            raise refuse_setting(
                "TrustRegion.initial_trust_region_radius",
                repr(self.initial_trust_region_radius),
                "outside [min_trust_region_radius, max_trust_region_radius] = "
                f"[{lo!r}, {hi!r}]",
                "set min_trust_region_radius <= initial <= max_trust_region_radius",
            )
        if self.min_lm_diagonal > self.max_lm_diagonal:
            raise refuse_setting(
                "TrustRegion.max_lm_diagonal",
                repr(self.max_lm_diagonal),
                f"below min_lm_diagonal = {self.min_lm_diagonal!r}",
                "set it >= min_lm_diagonal",
            )
        if not self.min_relative_decrease < 1:
            raise refuse_setting(
                "TrustRegion.min_relative_decrease",
                repr(self.min_relative_decrease),
                "a number in [0, 1)",
                "set it in [0, 1)",
            )
        if not self.line_search_sufficient_function_decrease < 1:
            raise refuse_setting(
                "TrustRegion.line_search_sufficient_function_decrease",
                repr(self.line_search_sufficient_function_decrease),
                "a number in (0, 1)",
                "set it in (0, 1)",
            )
        if (
            not self.max_line_search_step_contraction
            < self.min_line_search_step_contraction
            < 1
        ):
            raise refuse_setting(
                "TrustRegion.max_line_search_step_contraction",
                f"{self.max_line_search_step_contraction!r} with "
                "min_line_search_step_contraction="
                f"{self.min_line_search_step_contraction!r}",
                "the contraction bounds out of order",
                "set 0 < max_line_search_step_contraction < "
                "min_line_search_step_contraction < 1",
            )

    def parameters(self) -> dict:
        """The options consumed by decide; third preserves Ceres' floating division."""
        return {n: 1.0 / 3.0 if n == "third" else getattr(self, n) for n in PARAMS}
