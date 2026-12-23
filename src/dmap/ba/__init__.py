# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Dense bundle adjustment from feed-forward depth and dense matches: inputs, presets,
the rolling-shutter search.

`adjust(inputs, preset=options)` solves one scene and `DenseSolver(preset)` several. The
inputs come from `load_dense_inputs(path)`, for a bundle directory
`bundle_inputs(read_bundle(path), preset)`, or for a front end's output in memory
`front_end_inputs(FrontEndOutput(...), preset, device=...)`.
"""

# the quaternion converters of COLMAP's (w, x, y, z) order are the solver's
from dsolve.geometry import quat_wxyz_from_rotation as quaternion_from_rotation
from dsolve.geometry import rotation_from_quat_wxyz as rotation_from_quaternion

from .bundle import (
    BUNDLE_VERSION,
    Bundle,
    FrontEndOutput,
    bundle_inputs,
    convert_camera,
    front_end_inputs,
    front_end_rows,
    load_cameras,
    read_bundle,
    read_front_end_output,
    sha256_file,
)
from .colmap import read_cameras_txt, read_image_cameras, read_sparse_model
from .frozen import FrozenDepths, frozen_depths, solve_depths
from .gnc import GNC, gnc_preset, warm_start
from .inputs import (
    DenseInputs,
    build_dense_inputs,
    load_dense_inputs,
    match_names,
    save_dense_inputs,
)
from .observations import ObservationContract, observation_contract
from .presets import (
    PRESETS,
    DensePreset,
    frozen_depth_options,
    frozen_preset,
    options,
    preset,
    two_phases,
)
from .problem import DenseResult, DenseSolver, adjust, dense_ba

__all__ = [  # noqa: RUF022 - public API uses sorted() across constants and types
    "BUNDLE_VERSION",
    "Bundle",
    "DenseInputs",
    "DensePreset",
    "DenseResult",
    "DenseSolver",
    "FrontEndOutput",
    "FrozenDepths",
    "GNC",
    "ObservationContract",
    "PRESETS",
    "adjust",
    "build_dense_inputs",
    "bundle_inputs",
    "convert_camera",
    "dense_ba",
    "front_end_inputs",
    "front_end_rows",
    "frozen_depth_options",
    "frozen_depths",
    "frozen_preset",
    "gnc_preset",
    "load_cameras",
    "load_dense_inputs",
    "match_names",
    "observation_contract",
    "options",
    "preset",
    "quaternion_from_rotation",
    "read_bundle",
    "read_cameras_txt",
    "read_front_end_output",
    "read_image_cameras",
    "read_sparse_model",
    "rotation_from_quaternion",
    "save_dense_inputs",
    "sha256_file",
    "solve_depths",
    "two_phases",
    "warm_start",
]
