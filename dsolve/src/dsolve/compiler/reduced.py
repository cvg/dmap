# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres' damping of the reduced system and of an eliminated landmark's block: with
Jacobi scaling D = min(max(hd, lo), hi) mu, (lo, hi) = (min_lm_diagonal,
max_lm_diagonal) s^2, s = 1 + sqrt(h0) where h0 is the direct diagonal of the phase's
first linearization (s = 1 without jacobi_scaling), mu = 1 / radius. A landmark adds
landmark_damping x its diagonal."""

from __future__ import annotations

import torch

from ..solver import lm

TORCH_LM = lm.DampingOps(sqrt=torch.sqrt, maximum=torch.maximum, minimum=torch.minimum)


def damping(
    diag: torch.Tensor, h0: torch.Tensor, mu, tr, *, landmark: bool = False
) -> torch.Tensor:
    """Ceres' Jacobi-scaled LM damping of `diag` (module docstring): `h0` the phase's
    Jacobi diagonal, `mu` = 1 / radius (a number or a device tensor broadcasting against
    `diag`), `tr` the problem's `TrustRegion`; `landmark`: a landmark's, which adds
    tr.landmark_damping x diag."""
    s = lm.jacobi_scale(h0, TORCH_LM) if tr.jacobi_scaling else torch.ones_like(diag)
    lo, hi = lm.diagonal_bounds(s, tr.min_lm_diagonal, tr.max_lm_diagonal)
    D = lm.damping(diag, lo, hi, mu, TORCH_LM)
    if landmark and tr.landmark_damping:
        D = D + tr.landmark_damping * diag
    return D
