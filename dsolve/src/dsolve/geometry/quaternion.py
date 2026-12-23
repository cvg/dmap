# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Unit quaternions and rotation matrices in fp64, in the two component orders the data
uses: (w, x, y, z), COLMAP's files and Eigen's constructor, and (x, y, z, w), pycolmap's
`Rotation3d.quat` and the TUM ground truth. A quaternion is normalized before it is
read, as COLMAP's adjuster does; the sign of an extracted quaternion is the trace-based
extraction's.
"""

from __future__ import annotations

import numpy as np


def rotation_from_quat_wxyz(q) -> np.ndarray:
    """The rotations (..., 3, 3) of quaternions (..., 4) (w, x, y, z), normalized first
    (Eigen's toRotationMatrix)."""
    w, x, y, z = np.moveaxis(_unit(q), -1, 0)
    return _rotation(w, x, y, z)


def rotation_from_quat_xyzw(q) -> np.ndarray:
    """The rotations (..., 3, 3) of quaternions (..., 4) (x, y, z, w), normalized
    first."""
    x, y, z, w = np.moveaxis(_unit(q), -1, 0)
    return _rotation(w, x, y, z)


def quat_wxyz_from_rotation(R) -> np.ndarray:
    """The quaternion (4,) (w, x, y, z) of a rotation (3, 3), by the trace-based
    extraction (COLMAP's text order)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = (
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (
            (R[2, 1] - R[1, 2]) / s,
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
        )
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (
            (R[0, 2] - R[2, 0]) / s,
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
        )
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (
            (R[1, 0] - R[0, 1]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
        )
    return np.array([w, x, y, z])


def _unit(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rotation(w, x, y, z) -> np.ndarray:
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            np.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1
            ),
            np.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


__all__ = [
    "quat_wxyz_from_rotation",
    "rotation_from_quat_wxyz",
    "rotation_from_quat_xyzw",
]
