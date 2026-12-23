# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Objectives (reprojection, depth, priors) and robust losses. A factor returns
residual, valid flag and weight; the compiler applies the loss once, for both the
linearization and the merit. A custom objective needs only this package: `Objective`,
`Role`, `Datum` and `Residual` (`objectives.base`, the contract)."""

from __future__ import annotations

from .loss import (
    Loss,
    Pixels,
    CauchyLoss,
    CappedCauchyLoss,
    HuberLoss,
    SoftLOneLoss,
    ArctanLoss,
    TrivialLoss,
    DeadZoneHuberLoss,
)
from .objectives import (
    Datum,
    Objective,
    Residual,
    Role,
    fixed_point_reprojection,
    log_depth_prior,
    pose_prior,
    principal_point_prior,
    reprojection,
    scale_tie,
)
from .objectives.depth_prior import MIN as DEPTH_PRIOR_MIN

__all__ = [
    "Loss",
    "Pixels",
    "CauchyLoss",
    "CappedCauchyLoss",
    "HuberLoss",
    "SoftLOneLoss",
    "ArctanLoss",
    "TrivialLoss",
    "DeadZoneHuberLoss",
    "Objective",
    "Residual",
    "Datum",
    "Role",
    "log_depth_prior",
    "reprojection",
    "pose_prior",
    "principal_point_prior",
    "scale_tie",
    "fixed_point_reprojection",
    "DEPTH_PRIOR_MIN",
]
