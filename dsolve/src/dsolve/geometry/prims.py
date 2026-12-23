# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Small vector operations, the relative pose of two world_from_cam rows and the closed
COLMAP pixel extent."""

from __future__ import annotations

from dsolve.expr import ge, land, le

#: an SE3 row's named fields (slices of its storage, `manifolds.SE3_STORAGE`): the
#: rotation R, row-major, and the translation t (boundable)
SE3_ROTATION, SE3_TRANSLATION = slice(0, 9), slice(9, 12)


def matvec(M, v):
    return [M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2] for i in range(3)]


def matmul(A, B):
    return [
        [A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3)]
        for i in range(3)
    ]


def hat(w):
    z = 0.0 * w[0]
    return [[z, -w[2], w[1]], [w[2], z, -w[0]], [-w[1], w[0], z]]


def add_v(a, b):
    return [x + y for x, y in zip(a, b)]


def sub_v(a, b):
    return [x - y for x, y in zip(a, b)]


def scale_v(s, v):
    return [s * x for x in v]


def relative_pose(xh: list, xt: list) -> tuple:
    """(R, t) of target_from_host = inv(T_target) T_host from two world_from_cam rows [R
    row-major (9), t (3)]: R = R_t^T R_h, t = R_t^T (t_h - t_t)."""
    Rh = [[xh[3 * i + j] for j in range(3)] for i in range(3)]
    Rt = [[xt[3 * i + j] for j in range(3)] for i in range(3)]
    R = [
        [
            Rt[0][i] * Rh[0][j] + Rt[1][i] * Rh[1][j] + Rt[2][i] * Rh[2][j]
            for j in range(3)
        ]
        for i in range(3)
    ]
    dt = [a - b for a, b in zip(xh[SE3_TRANSLATION], xt[SE3_TRANSLATION])]
    t = [Rt[0][i] * dt[0] + Rt[1][i] * dt[1] + Rt[2][i] * dt[2] for i in range(3)]
    return R, t


# dsolve's pixel coordinates put the image's top-left CORNER at (0, 0): pixel (i, j)
# covers [i, i + 1] x [j, j + 1] and its centre is (i + 0.5, j + 0.5) (COLMAP's
# convention). The matches arrive in it (a warp in align_corners=False normalised
# coordinates, cell centres at (2 i + 1) / W - 1, becomes the pixel (w + 1) / 2 * W),
# the source pixels are the cells' centres (i + 0.5), and the cameras' principal points
# are COLMAP's. The image is therefore the pixel extent [0, W] x [0, H]: the domain of
# the visibility test.
def in_image(uv, W, H):
    """0 <= u <= W and 0 <= v <= H: the projection lies on the image (the pixel extent,
    the corner convention above)."""
    return land(land(ge(uv[0], 0.0), le(uv[0], W)), land(ge(uv[1], 0.0), le(uv[1], H)))
