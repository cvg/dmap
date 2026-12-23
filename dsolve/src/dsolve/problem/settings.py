# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The problem's result-moving settings beyond its factors: the gauge, the phases and
the trust region.

`TrustRegion` is `dsolve.solver.TrustRegion` (Ceres' Solver::Options names, plus
`landmark_damping`, `use_projected_line_search` and `scope`), re-exported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dsolve.errors import refuse_setting
from dsolve.solver import TrustRegion

GAUGES = ("first_frame", "first_frame_scale", "none")


@dataclass(frozen=True)
class Gauge:
    """Which degrees of freedom are held to fix the gauge of `family` (an SE3 family):
    - "first_frame": row 0 is held whole;
    - "first_frame_scale": row 0 is held whole, plus the one translation component (in
      its own camera frame) of the row whose camera centre lies farthest from row 0's in
      the initial geometry, along the axis where that offset is largest -- this fixes
      the scale;
    - "none": nothing is held (another factor fixes the gauge, or the problem is left
      gauge-free)."""

    kind: str = field(metadata={"bind": "data"})
    family: str | None = None

    def __post_init__(self):
        if self.kind not in GAUGES:
            raise refuse_setting(
                "Gauge.kind",
                repr(self.kind),
                f"one of {GAUGES}",
                f"set one of {GAUGES}",
            )
        if self.kind != "none" and not self.family:
            raise refuse_setting(
                "Gauge.family",
                repr(self.family),
                f"Gauge({self.kind!r}) holds an SE3 family",
                "name the SE3 family it holds",
            )


@dataclass(frozen=True)
class Phase:
    """A run of `iterations` trust-region iterations. By default a later phase
    carries the counters over: it relinearizes and takes a fresh Jacobi scaling, and
    where it frees a component the previous phase held, the radius is widened to >= 1
    with v = 2, while the iteration, accepted-step and consecutive-invalid counts carry
    over from the previous phase (so they move decisions: a carried accepted count arms
    the parameter tolerance on the phase's first step, a carried invalid count can end
    the solve on one more invalid step). A stop (a tolerance, the invalid count) ends
    its phase only; the next phase starts. A phase of 0 iterations is skipped: its holds
    never apply, and "the previous phase" is the one run before it. `hold`: per family,
    the tangent components held during this phase (a camera's free parameter names, e.g.
    {"camera": ("cx", "cy")}). The phases' iterations sum to
    `TrustRegion.max_num_iterations`. With restart=True the phase chooses the gauge
    again at the committed rows and starts a fresh trust region and stopping counts.
    The report keeps counting across phases."""

    iterations: int = field(metadata={"bind": "data"})
    hold: tuple = field(default=(), metadata={"bind": "data"})
    values: tuple = field(default=(), metadata={"bind": "data", "omit_default": True})
    restart: bool = field(
        default=False, metadata={"bind": "data", "omit_default": True}
    )

    def __post_init__(self):
        if (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, int)
            or self.iterations < 0
        ):
            raise refuse_setting(
                "Phase.iterations",
                repr(self.iterations),
                "an integer >= 0",
                "set an integer >= 0",
            )
        object.__setattr__(self, "values", tuple(dict(self.values).items()))
        hold = self.hold.items() if isinstance(self.hold, dict) else self.hold
        norm = []
        for fam, names in hold:
            names = (names,) if isinstance(names, str) else tuple(names)
            if not isinstance(fam, str) or not all(isinstance(n, str) for n in names):
                raise refuse_setting(
                    "Phase.hold",
                    f"{fam!r}: {names!r}",
                    "{family name: (component names, ...)}",
                    "name the family and its components by strings",
                )
            norm.append((fam, names))
        object.__setattr__(self, "hold", tuple(sorted(norm)))

    def held(self, family: str) -> tuple:
        return dict(self.hold).get(family, ())


__all__ = ["Gauge", "Phase", "TrustRegion", "GAUGES"]
