# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The relative-pose prior of an edge (i, j) of world_from_cam poses: a measured
relative rotation and translation DIRECTION (no scale). With R_ij = R_j' R_i and t_ij =
R_j' (t_i - t_j) (`relative_pose`, host i, target j):
    r = [sqrt(w_r) Log(R_p' R_ij) ; sqrt(w_t) (t_ij / max(|t_ij|, 1e-9) - d_p)]
Data per edge: `rotation` R_p (3, 3), `direction` d_p (3,) (unit), `weight` (w_r, w_t).
Every observation is valid; the loss is the family's: a Cauchy of width loss_deg degrees
on the rotation is CauchyLoss(a = sqrt(w_r) radians(loss_deg)). A solve keeps one loss:
there is no graduated non-convexity schedule of the width.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from dsolve.expr import maximum, sqrt
from dsolve.geometry.manifolds import SE3Right, so3_log
from dsolve.geometry.prims import matmul, relative_pose

from .base import ANY_SE3, Datum, Objective, Residual, Role

MIN_NORM = 1e-9  # the relative translation's smallest norm


@dataclass(frozen=True)
class PosePrior(Objective):
    """A measured relative rotation and translation direction between two world_from_cam
    poses (module docstring); build it with `pose_prior()`."""

    name: ClassVar[str] = "pose_prior"
    roles: ClassVar[tuple] = (Role("i", ANY_SE3), Role("j", ANY_SE3))
    data: ClassVar[tuple] = (
        Datum("rotation", (3, 3)),
        Datum("direction", (3,)),
        Datum("weight", (2,)),
    )

    def check_types(self, at, types: dict, landmark, out) -> None:
        for role in ("i", "j"):
            vt = types[role]
            if not isinstance(vt.ops, SE3Right):
                out.add(
                    "not_built",
                    at(role),
                    f"SE3<{vt.convention}> poses",
                    "the relative-pose prior is written for world_from_cam rows with "
                    "right perturbations",
                    "declare the pose family as SE3('world_from_cam')",
                )

    def residual(self, x) -> Residual:
        Ti, Tj = (x.perturbed(r) for r in ("i", "j"))
        R, t = relative_pose(Ti, Tj)
        Rp = x.data("rotation", 9)
        rot = so3_log(matmul([[Rp[3 * b + a] for b in range(3)] for a in range(3)], R))
        n = maximum(sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]), MIN_NORM)
        d = x.data("direction", 3)
        wr, wt = (sqrt(w) for w in x.data("weight", 2))
        return Residual(
            tuple(wr * e for e in rot) + tuple(wt * (t[k] / n - d[k]) for k in range(3))
        )


def pose_prior() -> PosePrior:
    """The relative-pose prior (module docstring) on `NoLandmark(E)`; refs i, j (SE3
    world_from_cam, e.g. pose[obs.row.map(ii)]); data rotation (E, 3, 3), direction (E,
    3), weight (E, 2)."""
    return PosePrior()


__all__ = ["PosePrior", "pose_prior"]
