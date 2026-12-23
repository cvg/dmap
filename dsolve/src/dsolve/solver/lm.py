# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres' LM damping (levenberg_marquardt_strategy.cc), with a fixed Jacobi scale per
solve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# Ceres' Solver::Options diagonal bounds.
MIN_LM_DIAGONAL = 1e-6
MAX_LM_DIAGONAL = 1e32
# A scalar landmark uses 1 / (h + SCALAR_REG) in Schur, model and back-substitution.
SCALAR_REG = 1e-12


@dataclass(frozen=True)
class DampingOps:
    """The operations the damping takes (`jacobi_scale`, `damping`), over floats,
    tensors or expressions. The trust region's value language `trust_region.Ops` extends
    it: its `HOST` and `torch_ops()` serve here too."""

    sqrt: Callable
    maximum: Callable
    minimum: Callable


def jacobi_scale(h0, ops: DampingOps):
    """s = 1 + sqrt(h0): the parameter's Jacobi scale from the Solve's first
    linearization."""
    return 1.0 + ops.sqrt(h0)


def diagonal_bounds(s, min_lm_diagonal, max_lm_diagonal) -> tuple:
    """(lo, hi) = (min_lm_diagonal s s, max_lm_diagonal s s): the damped diagonal's
    bounds (left to right: (m s) s)."""
    return min_lm_diagonal * s * s, max_lm_diagonal * s * s


def damping(diag, lo, hi, inv_radius, ops: DampingOps):
    """D = min(max(diag, lo), hi) / radius (`inv_radius` = 1 / radius)."""
    return ops.minimum(ops.maximum(diag, lo), hi) * inv_radius
