# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The frozen-pose depth solve of a dense scene (`frozen_depths`): every pose, camera
and prior scale held, the depths solved alone, and the landmarks' statistics at the
solution, in the terms of the dense fusion that follows."""

from __future__ import annotations

from dataclasses import dataclass

import dsolve
import numpy as np
from dsolve import dense

from .inputs import DenseInputs
from .presets import DensePreset, frozen_preset
from .problem import DenseSolver


@dataclass(frozen=True)
class FrozenDepths:
    """Per landmark of the inputs, in their order: `depth` (float32), `information` the
    log-depth information (the solver's undamped curvature, the prior included,
    float32), `irls_ssr` the sum over the landmark's observations of certainty rho'(s) s
    (s the squared pixel residual, float32), `count` the observations valid with a
    positive weight (int64); `solution` the solve's."""

    depth: np.ndarray
    information: np.ndarray
    irls_ssr: np.ndarray
    count: np.ndarray
    solution: dsolve.Solution


def frozen_depths(
    d: DenseInputs, preset: DensePreset | str | None = None, *, device="cuda"
) -> FrozenDepths:
    """The depths of `d` with everything else held (`preset` None: `frozen_preset` of
    `d`'s camera model). Each call compiles the preset's class, which `solve_depths`
    with one solver does once for several scenes."""
    p = frozen_preset(d.camera_model) if preset is None else preset
    return solve_depths(DenseSolver(p, device=device), d)


def solve_depths(solver: DenseSolver, d: DenseInputs) -> FrozenDepths:
    """`frozen_depths` with a solver that serves several scenes, its preset one that
    holds the cameras."""
    p = solver.preset
    if not p.hold_poses_and_cameras:
        raise ValueError(
            f"frozen_depths: preset {p.name} frees the poses or the cameras, and the "
            "statistics are conditional on every variable but the depths held"
        )
    result = solver.solve(d)
    solution = result.solution
    stats = solution.statistics["depth"]
    # The solve weighs each observation by its certainty times the problem's other
    # weight terms (`per_view_norm`: 1 / the edges of its host view), one product per
    # landmark (`dense.view_weight`): the sum divided by it is weighted by the
    # certainty alone.
    ssr = _host(stats["irls_weighted_ssr"]).astype(np.float64)
    ssr = ssr / dense.view_weight(result.problem)
    return FrozenDepths(
        (1.0 / _host(solution["depth"]).reshape(-1)).astype(np.float32),
        _host(stats["log_depth_information"]).astype(np.float32),
        ssr.astype(np.float32),
        _host(stats["count"]).astype(np.int64),
        solution,
    )


def _host(t) -> np.ndarray:
    return t.detach().cpu().numpy()
