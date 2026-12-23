# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""COLMAP camera models and their free intrinsic parameters.

`Camera(model, free)` is the variable type of a camera family: a `CameraModel`
(parameters, projection, unprojection) and the parameters a solve refines. A factor
projects through the model object its family's type holds, so a model defined outside
dsolve needs no registration. `MODELS` names the built-in models by their COLMAP name: the
string spelling `Camera("RADIAL")` and the file formats read them through it. Two are
not COLMAP's: `SIMPLE_EUCM` is COLMAP's EUCM with one focal length f where COLMAP's has
fx and fy (COLMAP's six-parameter EUCM is not a dsolve model), and `MEI` is SIMPLE_EUCM
with beta = 1: MEI(f, cx, cy, xi) = SIMPLE_EUCM(f (1 - a), cx, cy, a, 1), a = xi / (1 +
xi).
"""

from __future__ import annotations

from . import (
    mei,
    opencv,
    opencv_fisheye,
    pinhole,
    radial,
    radial_fisheye,
    simple_eucm,
    simple_pinhole,
    simple_radial,
)
from .base import CameraModel, implicit_move_ray

#: every built-in model by its name: COLMAP's, except MEI and SIMPLE_EUCM (not COLMAP
#: models)
MODELS = {
    m.name: m
    for m in (
        mei.MEI,
        opencv.OPENCV,
        opencv_fisheye.OPENCV_FISHEYE,
        pinhole.PINHOLE,
        radial.RADIAL,
        radial_fisheye.RADIAL_FISHEYE,
        simple_eucm.SIMPLE_EUCM,
        simple_pinhole.SIMPLE_PINHOLE,
        simple_radial.SIMPLE_RADIAL,
    )
}

from .camera import Camera, CameraManifold, free_params

__all__ = ["Camera", "CameraModel", "MODELS"]
