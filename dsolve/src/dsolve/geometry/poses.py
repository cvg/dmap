# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""SE3 rows (R row-major (9), then t (3)) from and to 3x4 / 4x4 matrices and pycolmap
`Rigid3d`s, in fp64, and projected to rotations (`project_se3_rows`).

The rows keep the transform's direction: a COLMAP `cam_from_world` is an
`SE3("cam_from_world")` row. A 3x4 `[R | t]`'s own `reshape(12)` is not a row: it
interleaves t into R (and is refused, R not being a rotation).
"""

from __future__ import annotations

import numpy as np

# an SE3 row's R is a rotation to within ROTATION_TOL (max |R R^T - I|, det R > 0): an
# fp32 rotation is off by ~1e-7, a mislaid row (a flattened 3x4 [R | t], a 4x4's first
# 12 entries) by O(0.1) and more
ROTATION_TOL = 1e-3

# a row a derived family reads (`problem.derived`) is a rotation as given: its defect
# |R^T R - I|_2 (the spectral norm, max |s^2 - 1| over R's singular values s: R R^T's
# too, and unchanged by a rotation on either side, so a solve's retractions move it by
# their rounding alone) at most SOURCE_INPUT_TOL in the problem's rows (validate,
# compile) and SOURCE_TOL in a solve's (its initial rows -- a solution's among them --
# and the problem's as they are then). The composed Jacobian cancels R^T R = I: its
# error relative to a finite difference grows as ~0.5 x the defect, 1e-10 at 1.8e-10 to
# 2e-10. Measured: a
# solve of 6 to 8 iterations grows the defect by at most 4e-15 (ten chained warm starts
# from defects 0, 9.9e-12 and 9.9e-11, on the CPU), so rows the problem accepts
# warm-start thousands of chained solves. An entrywise bound is no such headroom: a
# rotation moves it up to the spectral norm (I + 4.9e-11 x ones: 9.8e-11 entrywise,
# 2.94e-10 spectral)
SOURCE_TOL = 1e-10
SOURCE_INPUT_TOL = 1e-11


def source_defect(R: np.ndarray) -> np.ndarray:
    """|R^T R - I|_2 of each (3, 3) R of `R` (..., 3, 3), fp64."""
    E = np.swapaxes(R, -1, -2) @ R - np.eye(3)
    return np.abs(np.linalg.eigvalsh(0.5 * (E + np.swapaxes(E, -1, -2)))).max(-1)


def certified(rows, tol: float, source: bool):
    """Which SE3 rows of the tensor `rows` (n, 12) pass, decided where they live
    (bool (n,)): R R^T - I within `tol` less a margin, entrywise or (`source`) in the
    Frobenius norm (not below the spectral), det R > 1/2 and (`source`) the row finite.
    The margin, 32 eps s (s: R's largest squared row norm), bounds the rounding of
    either evaluation (three products a sum, u = eps / 2): an entry of R R^T, rows'
    dots, is off by at most 3u s, one of R^T R, columns', by 3u ||R||_2^2 <= 9u s
    (||R||_2^2 <= ||R||_F^2 <= 3s). The entrywise rules' roundings differ by 3 eps s at
    most. The source rule's argument is one-sided: the exact Frobenius norm (R^T R -
    I's too) is not below the exact spectral one, and the roundings of this norm and of
    the host's spectral one add up to about 18 eps s. det R > 1/2 holds by far more
    than its rounding. So a certified row passes the host rule, which judges the
    rest."""
    x = rows.detach().double().reshape(-1, 12)
    R = x[:, :9].reshape(-1, 3, 3)
    E = (R[:, :, None, :] * R[:, None, :, :]).sum(-1)  # (elementwise: no library)
    margin = 32 * np.finfo(np.float64).eps * E.diagonal(dim1=1, dim2=2).amax(1)
    E.diagonal(dim1=1, dim2=2).sub_(1.0)
    a, b, c, d, e, f, g, h, i = R.reshape(-1, 9).unbind(1)
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    off = E.square().sum((1, 2)).sqrt() if source else E.abs().amax((1, 2))
    return (off <= tol - margin) & (det > 0.5) & (x.isfinite().all(1) | (not source))


def check_rotations(where: str, rows, out, of=None) -> None:
    """Refused into the collector `out` (`data`, the first bad row named): SE3 rows
    `rows` (n, 12), host numbers, whose R is not a rotation to ROTATION_TOL. `of`:
    `rows` are those (indices) of (count) rows, the others certified (`certified`)."""
    Rm = np.asarray(rows, dtype=np.float64)[:, :9].reshape(-1, 3, 3)
    at, n = of or (range(len(Rm)), len(Rm))
    with np.errstate(invalid="ignore"):  # a NaN / inf row: refused below
        err, det = (
            np.abs(Rm @ Rm.transpose(0, 2, 1) - np.eye(3)).max(axis=(1, 2)),
            np.linalg.det(Rm),
        )
    bad = np.flatnonzero(~(err <= ROTATION_TOL) | ~(det > 0.0))
    if bad.size:
        k = int(bad[0])
        out.add(
            "data",
            where,
            f"{bad.size} of {n} rows, row {at[k]}: max |R R^T - I| = {err[k]:.3g}, "
            f"det R = {det[k]:.3g}",
            "an SE3 row is R row-major (9), then t (3), R a rotation (to "
            f"{ROTATION_TOL:g})",
            "build the rows with dsolve.geometry.se3_rows_from_matrix or "
            "se3_rows_from_rigid3d (a 3x4 [R | t]'s reshape(12) interleaves t into R)",
        )


def check_source_rotations(
    where: str, rows, out, tol: float = SOURCE_TOL, of=None
) -> None:
    """Refused into the collector `out` (`data`, the first bad row named): an SE3 row
    of `rows` (n, 12), host numbers, that a derived family reads and is not finite, or
    whose R is not a rotation to `tol` (`source_defect`; the problem's rows
    SOURCE_INPUT_TOL, a solve's SOURCE_TOL) with det R > 0. Nothing is projected: a
    caller with fp32 or slightly-off rotations projects them (`project_se3_rows`).
    `of`: as `check_rotations`'s."""
    x = np.asarray(rows, dtype=np.float64).reshape(-1, 12)
    at, n = of or (range(len(x)), len(x))
    finite = np.isfinite(x).all(axis=1)
    Rm = np.where(finite[:, None], x[:, :9], 0.0).reshape(-1, 3, 3)
    err, det = source_defect(Rm), np.linalg.det(Rm)
    bad = np.flatnonzero(~finite | ~(err <= tol) | ~(det > 0.0))
    if bad.size:
        k = int(bad[0])
        out.add(
            "data",
            where,
            f"{bad.size} of {n} rows, row {at[k]}: "
            + (
                f"|R^T R - I|_2 = {err[k]:.3g}, det R = {det[k]:.3g}"
                if finite[k]
                else "a nonfinite entry"
            ),
            "a row a derived family reads is finite and its R a rotation as given (to "
            f"{tol:g}, |R^T R - I|_2): the engine projects none",
            "project the rows with dsolve.geometry.project_se3_rows",
        )


def se3_rows_from_matrix(M) -> np.ndarray:
    """The SE3 rows (..., 12) of rigid transforms (..., 3, 4) `[R | t]` or (..., 4, 4)
    (bottom row [0, 0, 0, 1])."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape[-2:] == (4, 4) and np.array_equal(
        M[..., 3, :], np.broadcast_to([0.0, 0.0, 0.0, 1.0], M.shape[:-1])
    ):
        M = M[..., :3, :]
    if M.shape[-2:] != (3, 4):
        raise ValueError(
            f"se3_rows_from_matrix: shape {M.shape}, want (..., 3, 4) [R | t] or (..., "
            "4, 4) with the bottom row [0, 0, 0, 1]"
        )
    return np.concatenate([M[..., :3].reshape(M.shape[:-2] + (9,)), M[..., 3]], -1)


def matrix_from_se3_rows(rows) -> np.ndarray:
    """The (..., 3, 4) `[R | t]` of SE3 rows (..., 12): the inverse of
    `se3_rows_from_matrix`."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape[-1:] != (12,):
        raise ValueError(f"matrix_from_se3_rows: shape {rows.shape}, want (..., 12)")
    return np.concatenate(
        [rows[..., :9].reshape(rows.shape[:-1] + (3, 3)), rows[..., 9:, None]], -1
    )


def project_se3_rows(rows) -> tuple[np.ndarray, float]:
    """(rows, change): SE3 rows (..., 12) with each R replaced by the rotation nearest
    it in the Frobenius norm, U diag(1, 1, det(U V^T)) V^T of R = U S V^T (the polar
    factor), t as given; and the largest change of an entry. For rotations that are
    rotations only to fp32 or to a few ulps more than rounding: a derived family's
    source rows (`Problem.images`) are refused unless they are rotations as given,
    and the engine projects none. The change says how far a row moved; a reflection
    or a singular R moves far. ValueError: a nonfinite row."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape[-1:] != (12,):
        raise ValueError(f"project_se3_rows: shape {rows.shape}, want (..., 12)")
    if not np.isfinite(rows).all():
        raise ValueError("project_se3_rows: a nonfinite row")
    U, _, Vt = np.linalg.svd(rows[..., :9].reshape(rows.shape[:-1] + (3, 3)))
    U[..., :, 2] *= np.sign(np.linalg.det(U @ Vt))[..., None]
    out = rows.copy()
    out[..., :9] = (U @ Vt).reshape(rows.shape[:-1] + (9,))
    return out, float(np.abs(out - rows).max(initial=0.0))


def se3_rows_from_rigid3d(T) -> np.ndarray:
    """The SE3 row (12,) of a pycolmap `Rigid3d`, or the rows (n, 12) of a sequence of
    them."""
    if hasattr(T, "matrix"):
        return se3_rows_from_matrix(T.matrix())
    return se3_rows_from_matrix(np.reshape([t.matrix() for t in T], (-1, 3, 4)))


def rigid3d_from_se3_rows(rows):
    """The pycolmap `Rigid3d` of an SE3 row (12,), or a list of them of rows (n, 12):
    the inverse of `se3_rows_from_rigid3d`."""
    import pycolmap

    M = matrix_from_se3_rows(rows)
    return pycolmap.Rigid3d(M) if M.ndim == 2 else [pycolmap.Rigid3d(m) for m in M]
