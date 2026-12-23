# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""`Solution`: the solved values, a Ceres-style `Summary` (per phase and overall) and
the provenance.

Costs are Ceres' units everywhere: cost = 1/2 sum(weight * rho(|r|^2)). A Solution owns
its arrays: it never aliases a scene's buffers, so a later solve or `close` cannot
change it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

from dsolve.solver.trust_region import INVALID_CAUSES


@dataclass(frozen=True)
class IterationSummary:
    """One row of Ceres' IterationSummary (iteration 0 is the initial point: valid and
    successful, no step)."""

    iteration: int
    cost: float
    cost_change: float
    gradient_max_norm: float
    step_norm: float
    relative_decrease: float
    trust_region_radius: float
    step_is_valid: bool
    step_is_successful: bool
    invalid_cause: str = ""
    iteration_time_s: float = math.nan


@dataclass
class Summary:
    """Ceres' Solver::Summary, the fields this solver produces. `termination`: which
    test ended the solve (max_iterations, gradient_tolerance,
    max_consecutive_invalid_steps, parameter_tolerance, function_tolerance, min_radius);
    `termination_type`: Ceres' CONVERGENCE / NO_CONVERGENCE / FAILURE.
    `num_line_search_contractions` counts searches accepting a contracted step,
    not individual trial evaluations; `num_line_search_failures` counts searches
    that found no acceptable contraction and kept the full step. Both are zero without
    search, and count only this solve (or this phase in a phase Summary). `ran_on`:
    the executor of the solve and its device."""

    initial_cost: float
    final_cost: float
    iterations: list
    termination: str
    termination_type: str
    num_successful_steps: int
    num_unsuccessful_steps: int
    num_invalid_steps: int
    message: str = ""
    total_time_s: float = math.nan
    num_line_search_contractions: int = 0
    num_line_search_failures: int = 0
    ran_on: str = ""

    @classmethod
    def from_solver(
        cls,
        s: dict,
        *,
        first_iteration: int = 0,
        total_time_s: float = math.nan,
        line_search: dict | None = None,
    ) -> "Summary":
        """From `dsolve.solver.trust_region.summary(state, rows)` (its "table": named
        columns over the recorded rows, row 0 first). The step counts are Ceres': row 0
        is a successful step (its IterationZero), each later row a successful or an
        unsuccessful one (rejected or invalid); a phase's Summary counts its own row
        0."""
        tab = s["table"]
        n = len(tab["cost"])
        times = tab["time_s"] if "time_s" in tab else [math.nan] * n
        durations = [times[k] - times[k - 1] if k else times[k] for k in range(n)]
        rows = [
            IterationSummary(
                first_iteration + k,
                tab["cost"][k],
                tab["cost_change"][k],
                tab["gradient_max_norm"][k],
                tab["step_norm"][k],
                tab["relative_decrease"][k],
                tab["trust_region_radius"][k],
                bool(tab["step_is_valid"][k]),
                bool(tab["step_is_successful"][k]),
                INVALID_CAUSES[int(tab["invalid_cause"][k])],
                durations[k],
            )
            for k in range(n)
        ]
        committed = rows[0].cost
        for r in rows[1:]:
            if r.step_is_successful:
                committed = r.cost
        accepted = sum(1 for r in rows[1:] if r.step_is_successful)
        return cls(
            rows[0].cost,
            committed,
            rows,
            s["termination"],
            s["termination_type"],
            s.get("num_successful_steps", 1 + accepted),
            s.get("num_unsuccessful_steps", len(rows) - 1 - accepted),
            int(s["invalid_total"]),
            f"{s['termination']} after {len(rows) - 1} iterations",
            total_time_s,
            line_search["contracted"] if line_search is not None else 0,
            line_search["failed"] if line_search is not None else 0,
        )

    def brief_report(self) -> str:
        """One line: the executor (`ran_on`), the termination, the iteration
        count and the initial and final costs."""
        on = f" on {self.ran_on}" if self.ran_on else ""
        return (
            f"Ceres-style trust region{on}: {self.termination_type} "
            f"({self.termination}), "
            "iterations "
            f"{len(self.iterations) - 1}, initial cost {self.initial_cost:.6e}, final "
            f"cost {self.final_cost:.6e}"
        )

    def full_report(self) -> str:
        """The brief report, then one line per iteration: cost, cost change, gradient
        and step norms, the trust-region ratio and radius, and whether the step was
        accepted."""
        head = (
            "iter      cost            cost_change   |gradient|    |step|        "
            "tr_ratio      tr_radius     ok"
        )
        lines = [self.brief_report(), head]
        for r in self.iterations:
            lines.append(
                f"{r.iteration:4d}  {r.cost:.8e}  {r.cost_change: .6e}  "
                f"{r.gradient_max_norm:.6e}  "
                f"{r.step_norm:.6e}  {r.relative_decrease: .6e}  "
                f"{r.trust_region_radius:.6e}  "
                f"{
                    'yes'
                    if r.step_is_successful
                    else ('invalid' if not r.step_is_valid else 'no')
                }"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class Provenance:
    """What produced a Solution: the problem's signature and structural fingerprint
    (its settings' digest and its plan's, `bindtime.digests`), the schedule as it ran
    (as data), the device's architecture, the deterministic flag, the package version
    and the solve's `TrustRegion` (as data; the signature holds the problem's, which the
    solve may have replaced); `loss_values` holds the resolved Runtime names for each
    phase run on the plan."""

    signature: str
    fingerprint: str
    schedule: dict
    arch: str
    deterministic: bool
    version: str
    solver: dict
    loss_values: tuple[dict, ...] = ()


#: The landmarks' statistics a solve returns when asked (`statistics=True`): per scalar
#: landmark family, each (N,) in the family's row order, at the final accepted state
#: (the committed values; a last rejected step's candidate is not read). Two curvature
#: conventions, both in log depth (H_log = alpha^2 H_alpha on an InvDepth chart; a
#: LogInvDepth chart's tangent is log alpha) and conditional on every other variable
#: held: curvatures, not a covariance. The observations: the factor families on the
#: landmark with edges (a hosts-only family, the landmark's own prior, is not one); one
#: counts where valid with a positive weight (its certainty times its terms, e.g. 1 /
#: views_per_host).
STATISTICS = {
    "log_depth_information": "the objective's curvature: the undamped landmark block "
    "the solver eliminates (every "
    "factor family on the landmark, with its weights and the loss's rho', the prior "
    "included)",
    "data_log_depth_information": "the data's: sum over the observations of weight "
    "|dr/dlog alpha|^2, the loss's rho' "
    "not applied (up to the weight's terms)",
    "irls_weighted_ssr": (
        "sum over the observations of weight rho'(s) s, s = |r|^2 (the IRLS residual "
        "sum)"
    ),
    "irls_weight_sum": "sum over the observations of weight rho'(s)",
    "weight_sum": "sum over the observations of the weight (the confidence sum)",
    "count": "the observations counted (int64)",
}


@dataclass
class Solution:
    """`values`: per family (variables and landmarks) the solved rows in the family's
    storage order, owned tensors; `summary`: the whole solve; `phases`: one Summary per
    phase; `provenance`; `statistics`: {landmark family: {`STATISTICS` name: (N,) owned
    tensor}} when the solve was asked for them, else None."""

    values: dict
    summary: Summary
    phases: list = field(default_factory=list)
    provenance: Provenance | None = None
    statistics: dict | None = None

    def __getitem__(self, family: str):
        """`solution[name]` is `solution.values[name]`: a family's solved rows."""
        return self.values[family]

    @property
    def inverse_depth(self):
        """Dense bundle adjustment's landmarks, `solution["depth"]`: 1 / depth."""
        return self.values["depth"]


@dataclass(frozen=True)
class Residuals:
    """One factor family's residuals at given values (`Prepared.residuals`), per
    observation in its incidence order (a query of `rows`: those rows, in that order),
    tensors on the device the values are placed on, floats fp64 unless the query names a
    dtype: `r` (n, R) the residual rows as evaluated (a non-finite entry kept, never
    zeroed); `valid` (n,) bool, the objective's flag; `weight` (n,) the family's weight
    terms times the objective's (<= 0 contributes nothing); `rho1` (n,) the loss's
    rho'(s) at s = |r|^2 where valid with a positive weight, else 0 (weight rho1: the
    solver's IRLS weight); `landmark` (n,) int64 each observation's landmark row, None
    for a family without landmarks; `cost` (n,) the row's share of the merit, 1/2 weight
    rho(s) where the weight is positive (an invalid row's: its loss's invalid charge),
    else 0; `finite` (n,) bool, every entry of the row's r finite; `observation` (n,)
    int64 each row's observation id. A field a query did not ask is None."""

    r: object
    valid: object
    weight: object
    rho1: object
    landmark: object = None
    cost: object = None
    finite: object = None
    observation: object = None

    def select(self, fields: tuple, rows=None, dtype=None) -> Residuals:
        """These residuals as a query of `fields` asks them: the rows `rows` (None:
        every one) and floats at `dtype` (None: as they are)."""
        got = {}
        for k in fields:
            finite = k == "finite" and self.r is not None
            v = self.r if finite else getattr(self, k)
            v = v if rows is None or v is None else v[rows]
            cast = dtype is not None and v is not None and v.is_floating_point()
            v = v.to(dtype) if cast else v
            got[k] = v.isfinite().all(1) if finite else v
        return Residuals(**dict.fromkeys(RESIDUAL_FIELDS) | got)


#: the fields of a `Residuals`, in order: what `Prepared.residuals(fields=)` names
RESIDUAL_FIELDS = tuple(f.name for f in fields(Residuals))


__all__ = [
    "RESIDUAL_FIELDS",
    "Residuals",
    "STATISTICS",
    "Solution",
    "Summary",
    "IterationSummary",
    "Provenance",
]
