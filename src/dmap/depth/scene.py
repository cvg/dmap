# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A scene's matches (the finest refiner matches, or the dense BA's grid) and solved
cameras to depth maps and a cloud."""

import numpy as np

from dmap.ba import DenseSolver, FrontEndOutput, frozen_preset
from dmap.pipeline.solve import SolvedCameras
from .frozen import FrontEndSource, run_frozen_dense, write_dense
from .fusion import DepthFuser, FusionConfig


#: the frozen-pose depth solvers of this process, by camera model and device: the
#: scenes after the first fuse on the class the first compiled (`solve_frozen`)
FROZEN: dict = {}


def frozen_solver(model: str, device="cuda") -> DenseSolver:
    """The process's frozen-pose depth solver of cameras of `model` on `device`, the
    one `solve_frozen` would make for the scene (`frozen_preset`)."""
    key = (model, str(device))
    if key not in FROZEN:
        FROZEN[key] = DenseSolver(frozen_preset(model), device=device)
    return FROZEN[key]


def _spread(poses):
    centres = poses[:, 9:]
    spread = np.linalg.norm(centres - centres.mean(axis=0))
    if spread == 0:
        raise ValueError("depth scale requires at least two distinct camera centres")
    return spread


def run_dense_scene(
    output: FrontEndOutput,
    solved: SolvedCameras,
    out,
    *,
    colors=None,
    device="cuda",
    views_per_solve=2,
    visibility=False,
):
    """Fuse full matches in the solved frame and return (fusion, files). The solved
    cameras are matched to the front end's images by name (`front_end_inputs`)."""
    scale = _spread(solved.world_from_cam) / _spread(solved.initial)
    source = FrontEndSource(output, device=device, solved=solved, scale=scale)
    fs, result = run_frozen_dense(
        source,
        np.random.default_rng(0),
        solver=frozen_solver(solved.camera_model, device),
        device=device,
        views_per_solve=views_per_solve,
        fuser=DepthFuser(FusionConfig(visibility=visibility), time_stages=True),
        time_stages=True,
    )
    files = write_dense(out, fs.bank, result, colors, fs.solves)
    return result.fusion, files
