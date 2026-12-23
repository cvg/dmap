# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""`Problem` (WHAT is solved): variables, landmarks, incidence, objectives, losses,
gauge, phases, trust region and the signature that names every setting able to move a
result."""

from __future__ import annotations

from .derived import DerivedFamily, Images
from .family import (
    Bounds,
    CameraRows,
    LandmarkFamily,
    Ref,
    VariableFamily,
    lower,
    upper,
)
from .incidence import Index, NoLandmark, PerObservation, Rows, Star, Tracks
from .problem import Problem
from .settings import GAUGES, Gauge, Phase, TrustRegion

__all__ = [
    "Bounds",
    "CameraRows",
    "DerivedFamily",
    "Images",
    "LandmarkFamily",
    "Ref",
    "VariableFamily",
    "lower",
    "upper",
    "Index",
    "NoLandmark",
    "PerObservation",
    "Star",
    "Tracks",
    "Problem",
    "Rows",
    "GAUGES",
    "Gauge",
    "Phase",
    "TrustRegion",
]
