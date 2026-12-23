# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""One dense objective for pixel inputs and the existing recipe."""

from dataclasses import replace
from functools import partial

import numpy as np

import dsolve
from dsolve.cameras import MODELS
from dsolve.cameras.camera import resolve
from dsolve.compiler.generator.members import Formal
from dsolve.errors import refuse_setting
from dsolve.factors import log_depth_prior
from dsolve.geometry import SE3, AnchoredDepth, InvDepth, LogInvDepth, LogScale
from dsolve.problem import CameraRows, Star
from dsolve.problem.incidence import ComputedRows, PerObservation

from ._inputs import Inputs
from ._options import CAMERA, POSE, Options

INV_DEPTH_LOWER = 1e-6


def problem(inputs: Inputs, options: Options | None = None) -> dsolve.Problem:
    """Declare dense bundle adjustment, borrowing both observation arrays."""
    options = Options() if options is None else options
    _pose_gauge(options.gauge, "dense.problem")
    return _declare(inputs, dsolve.Problem("dense_ba"), None, inputs.match_uv, options)


def _pose_gauge(gauge, where):
    """Check the gauge when every view has its own pose."""
    if gauge.family == "frame":
        raise refuse_setting(
            where,
            "frame without a rig",
            "the views have poses",
            f"set Gauge(family={POSE!r})",
        )
    return gauge


def _held_views(mask, n):
    """The pose rows `Options.hold_views` holds, checked against the scene's views."""
    if mask is None:
        return None
    if len(mask) != n:
        raise refuse_setting(
            "dense.Options.hold_views",
            f"a mask of {len(mask)} views",
            f"the scene has {n} views",
            "give one entry per view",
        )
    return np.array(mask, dtype=bool)


def _check_inverse(model, rows):
    """Sample each user camera in image coordinates, without reading observations:
    at its first values, and with each parameter moved a little, because a wrong
    inverse agrees with the right one where the distortion starts at zero."""
    if model.name in MODELS:
        return

    def refuse(why, change):
        raise refuse_setting("dense.problem", model.name, why, change)

    fractions = np.array([[0.25, 0.3], [0.4, 0.75], [0.7, 0.45], [0.8, 0.8]])
    uv = (rows.image_size[:, None, :] * fractions).T
    start = np.asarray(rows.params, np.float64).T
    moved = [start]
    for i in range(len(start)):
        moved.append(start.copy())
        moved[-1][i] += 1e-3 * np.maximum(1.0, np.abs(start[i]))
    for theta in moved:
        with np.errstate(all="ignore"):
            lifted = model.unproject(uv, theta)
            try:
                (x, y, z), valid = lifted
                if callable(valid):
                    raise TypeError("the predicate is a function")
                unit = np.isclose(np.asarray(z, np.float64), 1.0)
                valid = np.asarray(valid, bool) & np.ones(uv.shape[1:], bool)
            except (TypeError, ValueError):
                why = "unproject returned something else than a ray and a predicate"
                refuse(why, "return ([x, y, 1.0], valid), valid an expression or True")
            if np.any(valid & ~unit):
                refuse("unproject returned a ray with z != 1", "divide it by its z")
            pixel, front = model.project([x, y, z], theta, None)
            same = np.isclose(pixel[0], uv[0], rtol=0, atol=0.01)
            same &= np.isclose(pixel[1], uv[1], rtol=0, atol=0.01)
        if np.any(valid & ~(same & front)):
            why = "project(unproject(pixel)) misses a valid pixel"
            refuse(why, "check unproject, its domain and the parameter order")


def _declare(d, pb, pose, uv, p):
    """Add the dense objective with direct or derived poses and target pixels."""
    if resolve(d.camera_model) != p.camera.camera_model:
        raise refuse_setting(
            "dense.problem",
            f"camera_model {d.camera_model!r}",
            f"the camera model is {p.camera.camera_model.name!r}",
            "give the camera model of the input rows",
        )
    every = p.hold_poses_and_cameras
    held = (lambda n: np.ones(n, dtype=bool)) if every else (lambda n: None)
    if pose is None:
        V = len(d.world_from_cam)
        views = held(V) if every else _held_views(p.hold_views, V)
        pose = pb.variables(
            POSE, SE3("world_from_cam"), init=d.world_from_cam, constant=views
        )
    cam = pb.variables(
        CAMERA, p.camera, init=d.cameras, constant=held(len(d.cameras.params))
    )
    _check_inverse(p.camera.camera_model, d.cameras)
    prior = p.depth_prior
    if prior is not None:
        if d.depth_ff is None or d.depth_conf is None:
            raise refuse_setting(
                "dense.Inputs",
                "no depth_ff or depth_conf",
                "the depth prior reads both",
                "give depth_ff and depth_conf, or set Options(depth_prior=None)",
            )
        V = len(d.world_from_cam)
        scale0 = np.zeros(V) if d.log_scale0 is None else d.log_scale0
        constant = None if prior.free_scale else np.ones(V, dtype=bool)
        scale = pb.variables("log_scale", LogScale(), init=scale0, constant=constant)
    depth = pb.landmarks(
        "depth",
        AnchoredDepth(LogInvDepth() if p.log_inverse_depth else InvDepth()),
        init=1.0 / d.depth0,
        host=d.host_of_pixel,
        pixel=d.pixel_xy,
        bounds=dsolve.lower(INV_DEPTH_LOWER),
        ordered=True,  # grouped by host in view order
    )
    obs = Star(depth, edges=d.edges)
    pb.add(
        "reproj",
        p.reprojection,
        obs,
        refs={
            "host": pose[obs.host],
            "target": pose[obs.target],
            "host_camera": cam[obs.host.map(d.camera_of_view)],
            "target_camera": cam[obs.target.map(d.camera_of_view)],
        },
        data={"uv": uv},
        weight=(d.certainty, 1.0 / obs.views_per_host)
        if p.per_view_norm
        else d.certainty,
        loss=p.loss,
    )
    if prior is not None:
        one = obs.hosts_only()
        pb.add(
            "depth_prior",
            log_depth_prior(),
            one,
            refs={"scale": scale[one.host]},
            data={"target": d.depth_ff},
            weight=prior.weight * d.depth_conf,
            loss=prior.loss,
        )
    pb.solver = p.solver
    pb.gauge = p.gauge
    pb.phases = p.phases
    kind = str(d.certainty.dtype).removeprefix("torch.")
    formula = replace(uv, rows=None) if isinstance(uv, ComputedRows) else None
    at = (
        kind,
        pb.observation_contract,
        p,
        formula,
    )
    pb._members = Formal(MEMBERS, partial(_formal, *at))
    return pb


def view_weight(problem, factor="reproj"):
    """Per landmark, the product of `factor`'s per-observation weight terms (the
    host's 1 / views_per_host under `per_view_norm`, else 1), as the solve weights
    its observations. A statistic summed over a landmark's observations, divided by
    it, is the sum before it."""
    f = problem.factors[factor]
    w = np.ones(f.incidence.landmark.count)
    for term in f.weight:  # (each resolved per landmark: no observation expanded)
        if isinstance(term, PerObservation):
            w = w * term.per_landmark()
    return w


#: the class's members in the order `_formal` makes them: camera, counts, index
MEMBERS = tuple(
    f"{c} {n} {w}"
    for c in ("shared", "general")
    for n in ("equal", "unequal")
    for w in ("32", "64")
)


def _formal(certainty, contract, p, formula, declared):
    """The class's members (`compiler.generator.members`), each with its formal
    scene. One camera row or two (the views by halves), two targets a host or one
    host of one, both index widths. Six views of 16 pixels on a 4 x 4 grid, each
    matched in its next two. The formal solve uses the declared trust region
    and enters each phase for one iteration, leaving the rest to the last."""
    from dsolve.compiler.generator.members import INDEX64, Member

    ph, cap = declared.phases, declared.solver.max_num_iterations
    if cap < len(ph):
        raise refuse_setting(
            "solver.max_num_iterations",
            str(cap),
            f"one iteration is needed in each of {len(ph)} declared phases",
            f"set the iteration budget to at least {len(ph)} and adjust the phase caps",
        )
    phases = tuple(
        replace(f, iterations=1 if i + 1 < len(ph) else cap - i)
        for i, f in enumerate(ph)
    )
    V, g, names = 6, 4, iter(MEMBERS)
    if p.hold_views is not None:  # (a row mask, its entries supplied at bind)
        p = replace(p, hold_views=(True,) + (False,) * (V - 1))
    rc = np.array([(r, c) for r in range(g) for c in range(g)], np.int64)
    host, poses = np.repeat(np.arange(V), len(rc)), np.zeros((V, 12))
    poses[:, [0, 4, 8]], poses[:, 9] = 1.0, 0.1 * np.arange(V)
    model = p.camera.camera_model
    if model.name in MODELS:
        size = np.array([640.0, 480.0])
        focal = (500.0,) * len(model.focal)
        params = (*focal, *(size / 2), *model.pinhole_start)
    else:  # A user model need not have a pinhole start or COLMAP parameters.
        cam = declared.families[CAMERA]
        params, size = cam.init[0], cam.image_size[0]
    for camera, rows in (("shared", 1), ("general", 2)):
        for counts in ("equal", "unequal"):
            edges = sorted((i, (i + k) % V) for i in range(V) for k in (1, 2))
            edges = np.array(edges[counts == "unequal" :], np.int64)  # ((0, 1) gone)
            O = int(np.bincount(edges[:, 0], minlength=V)[host].sum())
            d = Inputs(
                world_from_cam=poses,
                camera_model=model,
                cameras=CameraRows(
                    np.tile(params, (rows, 1)), np.tile(size, (rows, 1))
                ),
                camera_of_view=np.arange(V) * rows // V,
                log_scale0=np.zeros(V),
                host_of_pixel=host,
                pixel_xy=(np.tile(rc[:, ::-1], (V, 1)) + 0.5) * (size / g),
                depth0=np.full(len(host), 2.0),
                depth_ff=np.full(len(host), 2.0),
                depth_conf=np.ones(len(host)),
                edges=edges,
                match_uv=np.tile(size / 2, (O, 1)),
                certainty=np.ones(O, certainty),
            )
            uv = (
                d.match_uv
                if formula is None
                else replace(formula, rows=np.zeros((O, 2), formula.stored_dtype))
            )
            base = dsolve.Problem("dense_ba", observation_contract=contract)
            pb = _declare(d, base, None, uv, p)
            pb.phases = phases
            pb.solver = declared.solver
            for general in ({}, INDEX64):
                one = {"camera": 1} if camera == "shared" else None  # (`select`)
                yield Member(next(names), dict(general), one), pb
