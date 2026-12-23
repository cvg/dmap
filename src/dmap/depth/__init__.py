# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Dense post-BA stages: sigma calibration, per-view prior scaling, depth blending and
projective depth fusion, and the frozen-pose entry that solves their bank from frozen
cameras, matches and a feed-forward depth (`frozen`)."""

from __future__ import annotations

from .bank import DeviceBank, FrozenBank, PriorBank, load_frozen_bank, upload_bank
from .blend import BlendConfig, BlendResult, DepthBlender, blend_depth
from .calibrate import (
    CalPairs,
    CalParams,
    CalResult,
    SigmaCalibrator,
    compute_sigma_map,
    exact_sum,
    fit_calibration,
    k_and_shrink,
    sample_pairs,
)
from .frozen import (
    FLOAT64_STAGES,
    LIBRARY_STAGES,
    FrontEndSource,
    FrozenSolve,
    MatchSource,
    dense_from_bank,
    run_frozen_dense,
    solve_frozen,
    write_dense,
)
from .fusion import DepthFuser, FusionConfig, FusionResult, fuse_depth
from .prior_scale import (
    PerViewPriorScaler,
    PriorScaleResult,
    estimate_prior_scales,
    prior_scale_masks,
)
from .stage import (
    Blender,
    Calibrator,
    DensePrecision,
    DensePrepResult,
    Fuser,
    PriorScaler,
    run_dense_prep,
)

__all__ = [
    "FLOAT64_STAGES",
    "LIBRARY_STAGES",
    "BlendConfig",
    "BlendResult",
    "Blender",
    "CalPairs",
    "CalParams",
    "CalResult",
    "Calibrator",
    "DensePrecision",
    "DensePrepResult",
    "DepthBlender",
    "DepthFuser",
    "DeviceBank",
    "FrontEndSource",
    "FrozenBank",
    "FrozenSolve",
    "Fuser",
    "FusionConfig",
    "FusionResult",
    "MatchSource",
    "PerViewPriorScaler",
    "PriorBank",
    "PriorScaleResult",
    "PriorScaler",
    "SigmaCalibrator",
    "blend_depth",
    "compute_sigma_map",
    "dense_from_bank",
    "estimate_prior_scales",
    "exact_sum",
    "fit_calibration",
    "fuse_depth",
    "k_and_shrink",
    "load_frozen_bank",
    "prior_scale_masks",
    "run_dense_prep",
    "run_frozen_dense",
    "sample_pairs",
    "solve_frozen",
    "upload_bank",
    "write_dense",
]
