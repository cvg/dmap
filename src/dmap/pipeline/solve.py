# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A scene's output files:

poses.npz       names, world_from_cam (V, 12) fp64 of the solution,
                world_from_cam_init (V, 12) of the init model
metrics.json    the scores (`score.score_scene`) and the solve: termination,
                iterations, initial and final cost, the readout time tau and its
                candidates (rolling-shutter presets)
timings.json    the stage times in seconds
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dsolve import CameraRows
from dsolve.cameras import MODELS

from dmap.ba import (
    DenseInputs,
    DensePreset,
    DenseResult,
    frozen_preset,
    load_cameras,
    match_names,
    read_sparse_model,
)

ESTIMATED = "estimated"
GROUND_TRUTH = "ground_truth"


def pose_rows(d: DenseInputs, res: DenseResult) -> tuple[np.ndarray, np.ndarray]:
    """(init, solution) world_from_cam rows (V, 12) fp64, in `d.names` order."""
    poses = res.solution["pose"].detach().double().cpu().numpy()
    return d.world_from_cam, poses.reshape(-1, 12)


def ordered_model(names, path):
    """Read a sparse model and index its poses in the requested image order."""
    model = read_sparse_model(path)
    order = match_names(names, model.names, str(path))
    if np.any(order < 0):
        raise ValueError(f"{path}: missing cameras")
    return model, order


@dataclass(frozen=True)
class SolvedCameras:
    """Every image's initial and final pose and the final intrinsics in pixels."""

    names: tuple
    initial: np.ndarray
    world_from_cam: np.ndarray
    camera_model: str
    cameras: CameraRows
    camera_of_view: np.ndarray

    @classmethod
    def from_result(cls, d: DenseInputs, res: DenseResult):
        """Keep the solved intrinsics in the input model and camera order."""
        params = res.solution["camera"].detach().double().cpu().numpy()
        cams = CameraRows(params.reshape(d.cameras.params.shape), d.cameras.image_size)
        return cls(d.names, *pose_rows(d, res), d.camera_model, cams, d.camera_of_view)

    @classmethod
    def from_colmap(cls, output, path, preset: DensePreset | None = None):
        """Match images by name and hold the cameras in the preset's model."""
        target = (preset or frozen_preset()).camera_model
        model, order = ordered_model(output.names, path)
        for lens in model.camera_models:
            if lens != target and (
                lens not in MODELS or MODELS[lens].dist or MODELS[target].dist
            ):
                raise ValueError(f"gt_poses cannot hold {lens} as {target}")
        cams = CameraRows(
            load_cameras(path, model, target), model.camera_size.astype(float)
        )
        init, indices = ordered_model(output.names, output.sparse_dir)
        initial, final = init.world_from_cam()[indices], model.world_from_cam()[order]
        return cls(
            output.names, initial, final, target, cams, model.camera_of_view[order]
        )


def solve_info(res: DenseResult) -> dict:
    """The solve's summary as metrics.json records it."""
    s = res.solution.summary
    return {
        "termination": s.termination,
        "iterations": len(s.iterations) - 1,
        "initial_cost": float(s.iterations[0].cost),
        "final_cost": float(s.final_cost),
        "tau": res.tau,
        "candidates": [[float(t), float(c)] for t, c in res.candidates],
    }


def write_result(
    out: Path,
    names,
    init: np.ndarray,
    rows: np.ndarray,
    res: DenseResult,
    timings: dict,
    *,
    registered=slice(None),
) -> Path:
    """poses.npz (`names`, the solution's world_from_cam `rows` and the `init`'s),
    metrics.json (`solve_info`) and timings.json of one scene into `out`."""
    return write_rows(
        out, names, init, rows, solve_info(res), timings, registered=registered
    )


def write_rows(out, names, init, rows, metrics, timings, *, registered=slice(None)):
    """`write_result`'s files with `metrics` as metrics.json, for a scene whose cameras
    are held rather than solved too. `registered`: the views poses.npz keeps."""
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "poses.npz",
        names=np.array(names)[registered],
        world_from_cam=rows[registered],
        world_from_cam_init=init[registered],
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "timings.json").write_text(json.dumps(timings, indent=1))
    return out


def add_metrics(out: Path, metrics: dict) -> None:
    """`metrics` (the scores) into the scene's metrics.json, beside the solve's."""
    m = out / "metrics.json"
    m.write_text(json.dumps({**metrics, **json.loads(m.read_text())}, indent=1))
