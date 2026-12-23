# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Reprojection of an anchored depth: the host pixel's ray at inverse depth alpha,
carried from the host camera to the target camera, against the matched pixel `uv`.

The dense star's factor:
- the source ray is the host camera's unprojection of the host pixel at the current
  camera (an iterative one after the model's `REFRESH_NEWTON` steps: the dense refresh's
  ray), moved to first order by the camera's step through `CameraModel.move_ray` (the
  pixel held; exact derivative at zero);
- valid_point = 1 / alpha > min_depth (the source depth's validity at the current
  alpha); where it fails alpha is 0 in the transfer (masked before any product);
- X = target_from_host applied to (ray, alpha) homogeneously, after right perturbations
  of both world_from_cam poses (`SE3Right.transfer`, with its chain-rule cuts);
- uv, front = the target camera's projection with the cheirality epsilon `front_eps`
  (z > eps; `validity` "none": plain 1 / z, as on a Point3);
- valid = front and uv in the closed pixel extent [0, W] x [0, H] and valid_point
  (`validity` "image"; "front" drops the extent, "none" keeps only valid_point).
The weight certainty / V and the Cauchy loss are NOT here: they are the family's weight
and loss.

On a Point3 landmark (Tracks: a COLMAP / BAL track) the roles are the observation's
`pose` (SE3 in either convention) and `camera`: X_c = R_wc^T (X - t_wc) (world_from_cam,
right perturbation) or X_c = R_cw X + t_cw (cam_from_world, COLMAP's tangent, the lever
R_cw X a cut), then the camera's projection. `validity` "none" is BAL's / Ceres'
objective: plain 1 / z, every observation valid; "front" is COLMAP's: z > front_eps, an
invalid observation's residual zeroed by its loss (invalid="zero"); "image" adds uv in
[0, W] x [0, H]. A rig's image is its own pose: `Problem.images` derives it from the
frame and sensor rows, and the objective reads it as any pose.
"""

from __future__ import annotations

import math
from numbers import Real
from dataclasses import dataclass, field
from typing import ClassVar

from dsolve.cameras.camera import Camera
from dsolve.errors import refuse_setting
from dsolve.expr import cut, gt, land, where
from dsolve.geometry.landmarks import AnchoredDepth, Point3
from dsolve.geometry.manifolds import (
    SE3_ROTATION,
    SE3_TRANSLATION,
    Euclidean,
    SE3Left,
    SE3Right,
)
from dsolve.geometry.prims import add_v, in_image, matvec, relative_pose, sub_v

from .base import ANY_SE3, Datum, Objective, Residual, Role, optional

VALIDITY = ("image", "front", "none")
ROLES = (
    Role("host", ANY_SE3),
    Role("target", ANY_SE3),
    Role("host_camera", Camera),
    Role("target_camera", Camera),
)
TRACK_ROLES = (Role("pose", ANY_SE3), Role("camera", Camera))
UV = Datum("uv", (2,), units="pixels")


@dataclass(frozen=True)
class Reprojection(Objective):
    """`min_depth`: the smallest valid source depth 1 / alpha; `front_eps`: the
    cheirality epsilon of the target projection (z > eps, homogeneous: on alpha * X);
    `validity`: which observations are invalid -- "image" one projecting behind the
    target or off its image, "front" one behind it (COLMAP's rule), "none" none.
    `forward_domain`: additionally require the camera's declared forward branch;
    default False preserves unrestricted projection. Unsupported models refuse True.
    The loss's invalid policy applies to observations outside the domain too."""

    min_depth: float = 1e-3
    front_eps: float = 1e-4
    validity: str = field(default="image", metadata={"bind": "both"})
    forward_domain: bool = optional(kw_only=True, omit_default=True)

    name: ClassVar[str] = "reprojection"
    landmarks: ClassVar[tuple] = (AnchoredDepth, Point3)
    unit: ClassVar[str] = "pixels"
    data: ClassVar[tuple] = (UV,)
    fp32_data: ClassVar[bool] = True  # (pixels: fp32 resolves their differences)

    def __post_init__(self):
        if not isinstance(self.forward_domain, bool):
            raise refuse_setting(
                "Reprojection.forward_domain",
                repr(self.forward_domain),
                "a boolean camera-domain policy",
                "pass True or False",
            )
        for name in ("min_depth", "front_eps"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise refuse_setting(
                    f"Reprojection.{name}",
                    repr(value),
                    "a finite number > 0",
                    "pass a finite number > 0",
                )
        if self.validity not in VALIDITY:
            raise refuse_setting(
                "Reprojection.validity",
                repr(self.validity),
                f"one of {VALIDITY}",
                f"pass one of {VALIDITY}",
            )

    def roles_for(self, landmark) -> tuple:
        return TRACK_ROLES if isinstance(landmark, Point3) else ROLES

    def check_types(self, at, types: dict, landmark, out) -> None:
        if landmark is None or isinstance(landmark, Point3):  # or a constant point
            return
        for role in ("host", "target"):
            vt = types[role]
            if not isinstance(vt.ops, SE3Right):
                out.add(
                    "not_built",
                    at(role),
                    f"SE3<{vt.convention}> poses",
                    "the anchored-depth reprojection is written for world_from_cam "
                    "rows with right perturbations",
                    "declare the pose family as SE3('world_from_cam')",
                )

    def check(self, where: str, refs: dict, incidence, out) -> None:
        super().check(where, refs, incidence, out)
        # or a constant point
        if incidence.landmark is None or isinstance(incidence.landmark.kind, Point3):
            cam = refs["camera"].family
            if self.validity == "image" and cam.image_size is None:
                out.add(
                    "camera",
                    f"{where} ref 'camera'",
                    f"family {cam.name!r} without image sizes",
                    "the visibility test needs the image's extent",
                    "pass init=CameraRows(params, image_size) to Problem.variables, or "
                    "validity='front'",
                )
            return
        for role, base in (
            ("host", "host"),
            ("host_camera", "host"),
            ("target", "target"),
            ("target_camera", "target"),
        ):
            if refs[role].index.base != base:
                out.add(
                    "role",
                    f"{where} ref {role!r}",
                    f"an index on {refs[role].index.base!r}",
                    f"the {role} is the observation's {base} view",
                    f"index it with obs.{base} (or obs.{base}.map(table))",
                )
        cam = refs["target_camera"].family
        if self.validity == "image" and cam.image_size is None:
            out.add(
                "camera",
                f"{where} ref 'target_camera'",
                f"family {cam.name!r} without image sizes",
                "the visibility test needs the target image's extent",
                "pass init=CameraRows(params, image_size) to Problem.variables, or "
                "validity='front'",
            )

    def residual(self, x) -> Residual:
        if isinstance(x.landmark_kind, Point3):
            return self.project_point(x, *x.landmark())
        lm_val, lm_tan = x.landmark()
        alpha = lm_val[0]
        chart = x.landmark_kind.chart
        ch, ct = x.vartype("host_camera"), x.vartype("target_camera")
        mh, mt = ch.camera_model, ct.camera_model
        R, t = relative_pose(x.value("host"), x.value("target"))
        th_h, th_t = x.value("host_camera"), x.value("target_camera")
        d_ch, d_ct = x.tangent("host_camera"), x.tangent("target_camera")
        ox, oy = x.data("uv", 2)
        ray = mh.ray(x.anchor_pixel(), th_h, mh.REFRESH_NEWTON)
        th_t1 = ct.perturb(th_t, d_ct)
        ray1 = (
            mh.move_ray(ray, th_h, ch.perturb(th_h, d_ch)) if d_ch is not None else ray
        )
        a1 = chart.perturb([alpha], lm_tan)[0]
        valid_point = gt(1.0 / alpha, self.min_depth)
        ae = where(valid_point, a1, 0.0)
        X = SE3Right.transfer(R, t, ray1, ae, x.tangent("host"), x.tangent("target"))
        uv, front = mt.project(
            X, th_t1, None if self.validity == "none" else self.front_eps
        )
        res = (uv[0] - ox, uv[1] - oy)
        if self.validity == "image":
            W, H = x.image_size("target_camera")
            valid = land(land(front, in_image(uv, W, H)), valid_point)
        else:
            valid = (
                land(front, valid_point) if self.validity == "front" else valid_point
            )
        if self.forward_domain:
            valid = land(
                valid,
                mt.forward_domain(
                    X, th_t1, None if self.validity == "none" else self.front_eps
                ),
            )
        return Residual(res, valid, 1.0)

    def project_point(self, x, X, dX) -> Residual:
        """The Point3 residual of the world point X in the observation's `pose` and
        `camera` (module docstring); dX: X's tangent symbols, None where X does not move
        (`fixed_point_reprojection`'s constant point)."""
        Y, ct = camera_point(x, X, dX), x.vartype("camera")
        theta = x.perturbed("camera")
        Y = cut(Y)
        uv, front = ct.camera_model.project(
            Y, theta, None if self.validity == "none" else self.front_eps
        )
        ox, oy = x.data("uv", 2)
        if self.validity == "image":
            valid = land(front, in_image(uv, *x.image_size("camera")))
        else:
            valid = front if self.validity == "front" else True
        if self.forward_domain:
            valid = land(
                valid,
                ct.camera_model.forward_domain(
                    Y, theta, None if self.validity == "none" else self.front_eps
                ),
            )
        return Residual((uv[0] - ox, uv[1] - oy), valid, 1.0)


def camera_point(x, X, dX) -> list:
    """The world point X (tangent symbols dX, None: X does not move) in its camera's
    frame, the role `pose`'s X_c (module docstring)."""
    pose = x.vartype("pose")
    T, d = x.value("pose"), x.tangent("pose")
    Rv, t = T[SE3_ROTATION], T[SE3_TRANSLATION]
    Rm = [Rv[3 * i : 3 * i + 3] for i in range(3)]
    if isinstance(pose.ops, SE3Right):
        Rt = [[Rm[j][i] for j in range(3)] for i in range(3)]
        Y = cut(matvec(Rt, sub_v(X, t)))
        Y = Euclidean.mapped(Y, Rt, dX) if dX is not None else Y
        Y = SE3Right.to_frame(Y, d) if d is not None else Y
    else:
        W = cut(matvec(Rm, X))
        W = Euclidean.mapped(W, Rm, dX) if dX is not None else W
        Y = add_v(W, t)
        Y = SE3Left.to_frame(Y, d, W) if d is not None else Y
    return Y


def reprojection(
    *,
    min_depth: float = 1e-3,
    front_eps: float = 1e-4,
    validity: str = "image",
    forward_domain: bool = False,
) -> Reprojection:
    """The reprojection objective (module docstring); refs host, target (SE3
    world_from_cam), host_camera, target_camera (Camera) on an anchored depth,
    pose (SE3) and camera on a Point3; data uv (n_obs, 2) in original-image pixels; its
    loss scale is in Pixels."""
    return Reprojection(min_depth, front_eps, validity, forward_domain=forward_domain)


__all__ = ["Reprojection", "reprojection", "relative_pose"]
