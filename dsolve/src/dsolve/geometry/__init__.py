# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Manifold charts and landmark descriptions: the variable types a Problem declares.

`SE3`, `R`, `InvDepth`, `LogInvDepth`, `LogScale` and `Scale` are variable types
(`VarType`, one of your own: its `ops` a `Manifold`); `AnchoredDepth` and `Point3` are
landmark types. `so3_exp`, `so3_log` take `dsolve.expr` nodes or numbers (3 x 3 helpers:
`dsolve.geometry.prims`). The charts' operations: `dsolve.geometry.manifolds`; SE3 rows
from and to matrices and pycolmap `Rigid3d`s, and projected to rotations, in
`dsolve.geometry.poses`; unit quaternions in both component orders in
`dsolve.geometry.quaternion`.
"""

from __future__ import annotations

from .landmarks import AnchoredDepth, Point3
from .manifolds import (
    SE3,
    SE3_CONVENTIONS,
    InvDepth,
    LogInvDepth,
    LogScale,
    Manifold,
    R,
    Scale,
    VarType,
    so3_exp,
    so3_log,
)
from .poses import (
    matrix_from_se3_rows,
    project_se3_rows,
    rigid3d_from_se3_rows,
    se3_rows_from_matrix,
    se3_rows_from_rigid3d,
)
from .quaternion import (
    quat_wxyz_from_rotation,
    rotation_from_quat_wxyz,
    rotation_from_quat_xyzw,
)

__all__ = [
    "VarType",
    "Manifold",
    "so3_exp",
    "so3_log",
    "SE3",
    "SE3_CONVENTIONS",
    "R",
    "InvDepth",
    "LogInvDepth",
    "LogScale",
    "Scale",
    "AnchoredDepth",
    "Point3",
    "se3_rows_from_matrix",
    "matrix_from_se3_rows",
    "se3_rows_from_rigid3d",
    "rigid3d_from_se3_rows",
    "project_se3_rows",
    "rotation_from_quat_wxyz",
    "rotation_from_quat_xyzw",
    "quat_wxyz_from_rotation",
]

from dsolve.geometry.manifolds import SE3_ROTATION, SE3_TRANSLATION
__all__ += ['SE3_ROTATION', 'SE3_TRANSLATION']
