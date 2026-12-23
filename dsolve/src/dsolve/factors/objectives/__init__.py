# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Objectives: what a factor family measures, written against `dsolve.expr` (`base` holds
the contract)."""

from __future__ import annotations

from .base import Datum, Inputs, Objective, Residual, Role
from .depth_observation import DepthObservation, depth_observation
from .depth_prior import LogDepthPrior, log_depth_prior
from .fixed_point_reprojection import FixedPointReprojection, fixed_point_reprojection
from .fixed_point_depth_observation import (
    FixedPointDepthObservation,
    fixed_point_depth_observation,
)
from .focal_prior import FocalPrior, focal_prior
from .reprojection import Reprojection, reprojection

# the NoLandmark priors (d = 0)
from .pose_prior import PosePrior, pose_prior
from .principal_point_prior import PrincipalPointPrior, principal_point_prior
from .scale_tie import ScaleTie, scale_tie

__all__ = [
    "Datum",
    "Inputs",
    "Objective",
    "Residual",
    "Role",
    "LogDepthPrior",
    "log_depth_prior",
    "Reprojection",
    "reprojection",
]
__all__ += ["DepthObservation", "depth_observation"]
__all__ += [
    "PosePrior",
    "pose_prior",
    "PrincipalPointPrior",
    "principal_point_prior",
    "ScaleTie",
    "scale_tie",
]
__all__ += ["FixedPointReprojection", "fixed_point_reprojection"]
__all__ += ["FixedPointDepthObservation", "fixed_point_depth_observation"]
__all__ += ["FocalPrior", "focal_prior"]
