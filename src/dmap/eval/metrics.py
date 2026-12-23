# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Pose metrics in fp64 NumPy. Each convention keeps its own pairs and angles.

The pairs, error and AUC of each convention:
  Ordered      every ORDERED pair i != j of the scene's images (names sorted), the
               relative pose inv(T_j inv(T_i)) of the cam_from_world T through the 4x4
               inverse, error = max(rotation angle of R_gt R_pred^T, angle between the
               translation DIRECTIONS taken sign-agnostic), an unregistered image's
               pairs inf; the per-scene AUC, then the mean over scenes.
  Unordered    natsort order, the pairs i < j, dR = R_b
               R_a^T and dt = t_b - dR t_a on cam_from_world, error = max(rotation angle
               of dR_pred^T dR_gt, the UNFOLDED (signed) angle between the
               translations), a missing image's pairs inf; mean over bags.
  Pose AUC     these use the trapezoidal recall-vs-error AUC (`pose_auc_trapz`), not the
               histogram-cumsum variant.
  Video ATE    the camera centres interpolated linearly
               onto every raw timestamp (extrapolated at the ends), associated to the
               ground truth within 0.08 s, Sim(3)-aligned (Umeyama with scale), the RMSE
               of the centre error.
  Pose deltas  `pose_deltas`: the gauge-free difference of two pose sets.

Outside COLMAP the angle uses atan2(|sin|, cos) in fp64. With arccos, a rotation's
orthonormality defect d (an fp32 pose around 2e-7) gives a spurious angle ~sqrt(2 d)
(0.01-0.03 deg), a visible share of a 1-degree AUC threshold; atan2 reads the
antisymmetric part and is exact to ~1e-14.
Poses are cam_from_world 4x4 (COLMAP); `cam_from_world` converts dmap's world_from_cam
SE3 rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dsolve.geometry import SE3_ROTATION, SE3_TRANSLATION, rotation_from_quat_wxyz

# degrees: the pose AUC thresholds
AUC_THRESHOLDS = (1, 3, 5, 10, 20)
ATE_MAX_DIFF = 0.08  # s: the timestamp association tolerance


def read_images_txt(path: Path, *, inverse=False) -> dict:
    """{image name: cam_from_world 4x4} of a COLMAP images.txt (two lines per image, the
    second possibly empty); an image line without exactly 10 fields or a name listed
    twice is refused (ValueError). With `inverse`, return COLMAP's world_from_cam
    matrices for inverse pose evaluation. Otherwise the rotations are the dense BA
    reader's, `dsolve.geometry.rotation_from_quat_wxyz`."""
    with open(path) as f:
        lines = [(k, ln) for k, ln in enumerate(f, 1) if not ln.startswith("#")]
    poses = {}
    for k, hdr in lines[::2]:
        if hdr.strip():
            parts = hdr.split()
            if len(parts) != 10:
                raise ValueError(
                    f"{path}:{k}: an image line of {len(parts)} fields, not 10 "
                    "(COLMAP's text model splits names on whitespace): "
                    f"{hdr.strip()!r}"
                )
            T = np.eye(4)
            q = np.array(parts[1:5], float)
            t = np.array(parts[5:8], float)
            if inverse:
                # Preserve COLMAP's rounding when inverting the quaternion
                # before converting it to a matrix.
                import pycolmap

                r = pycolmap.Rotation3d(np.roll(q, -1))
                T[:3] = pycolmap.Rigid3d(r, t).inverse().matrix()
            else:
                T[:3, :3] = rotation_from_quat_wxyz(q)
                T[:3, 3] = t
            if parts[9] in poses:
                raise ValueError(f"{path}: image {parts[9]!r} is listed twice")
            poses[parts[9]] = T
    return poses


def cam_from_world(world_from_cam) -> np.ndarray:
    """(N, 4, 4) fp64 cam_from_world from dmap's SE3("world_from_cam") rows (N, 12) [R
    row-major, t]."""
    T = np.asarray(world_from_cam, dtype=np.float64).reshape(-1, 12)
    R, t = T[:, SE3_ROTATION].reshape(-1, 3, 3), T[:, SE3_TRANSLATION]
    out = np.tile(np.eye(4), (len(T), 1, 1))
    out[:, :3, :3] = R.transpose(0, 2, 1)
    out[:, :3, 3] = -np.einsum("nji,nj->ni", R, t)
    return out


def centers(cam_from_world) -> np.ndarray:
    """(N, 3) camera centres -R^T t of cam_from_world poses."""
    T = np.asarray(cam_from_world, dtype=np.float64)
    return -np.einsum("nji,nj->ni", T[:, :3, :3], T[:, :3, 3])


# ------------------------------------------------------------------------------- angles
def rotation_angle_deg(R) -> np.ndarray:
    """Angle (degrees) of rotation matrices (..., 3, 3): atan2(|sin|, cos), sin from the
    antisymmetric part."""
    R = np.asarray(R, dtype=np.float64)
    s = 0.5 * np.linalg.norm(
        np.stack(
            [
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
            ],
            -1,
        ),
        axis=-1,
    )
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0)
    return np.degrees(np.arctan2(s, c))


def vector_angle_deg(a, b, *, signed: bool = True) -> np.ndarray:
    """Angle (degrees) between vectors (..., 3): atan2(|a x b|, a . b); `signed` False
    folds it into [0, 90] (the angle between directions, |a . b|). A zero vector's angle
    is 90 degrees: a missing direction scores as orthogonal, never as a match."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    s = np.linalg.norm(np.cross(a, b), axis=-1)
    c = (a * b).sum(-1)
    ang = np.degrees(np.arctan2(s, c if signed else np.abs(c)))
    zero = (np.linalg.norm(a, axis=-1) == 0) | (np.linalg.norm(b, axis=-1) == 0)
    return np.where(zero, 90.0, ang)


# ----------------------------------------------------------------------------- pose AUC
def pose_auc_trapz(
    errors, thresholds=AUC_THRESHOLDS, *, shared_rank=False, decimals=None
) -> list:
    """The trapezoidal AUC of recall vs error up to each threshold, normalised by it
    (inf errors count as misses). Use shared_rank to give ties the last rank
    and round to float32, or decimals to round the area."""
    if any(t <= 0 for t in thresholds):
        raise ValueError(f"pose_auc_trapz: thresholds {thresholds} must be > 0")
    errors = np.asarray(errors, dtype=np.float64)
    if errors.size == 0:
        return [0.0 for _ in thresholds]
    errors = np.sort(errors)
    recall = np.arange(len(errors) + 1) / len(errors)
    points = np.r_[0.0, errors]
    out = []
    for t in thresholds:
        last = np.searchsorted(points, t, side="right" if shared_rank else "left")
        x = np.r_[points[:last], t]
        if shared_rank:
            y = np.searchsorted(errors, x, side="right") / len(errors)
        else:
            y = np.r_[recall[:last], recall[last - 1]]
        area = np.trapezoid(y, x) / t
        if decimals is not None:
            area = np.round(area, decimals)
        out.append(np.float32(area) if shared_rank else float(area))
    return out


def _registered(n: int, registered) -> np.ndarray:
    return (
        np.ones(n, bool) if registered is None else np.asarray(registered, dtype=bool)
    )


def pair_errors(
    gt_cam_from_world,
    pred_cam_from_world,
    registered=None,
    *,
    ordered: bool,
    signed_translation: bool,
) -> tuple:
    """Errors for ordered or unordered pairs, with signed or folded translation."""
    measure = _ordered_pair_errors if ordered else _unordered_pair_errors
    return measure(
        gt_cam_from_world, pred_cam_from_world, registered, signed=signed_translation
    )


def _ordered_pair_errors(
    gt_cam_from_world, pred_cam_from_world, registered=None, *, signed=False
) -> tuple:
    """(rotation, translation) errors (degrees) of every ordered pair i != j, row-major
    over (i, j), of poses given in the scene's sorted-name order; pairs with an
    unregistered image (`registered` False; its pred row is ignored) are inf."""
    G = np.asarray(gt_cam_from_world, dtype=np.float64)
    ok = _registered(len(G), registered)
    P = np.where(
        ok[:, None, None], np.asarray(pred_cam_from_world, dtype=np.float64), np.eye(4)
    )

    # inv(T_j @ inv(T_i)) over the (i, j) grid, through the 4x4 inverse (the protocol's)
    def rel(T):
        M = np.linalg.inv(np.einsum("jab,ibc->ijac", T, np.linalg.inv(T)))
        return M[..., :3, :3], M[..., :3, 3]

    (Rg, tg), (Rp, tp) = rel(G), rel(P)
    rot = rotation_angle_deg(np.einsum("ijab,ijcb->ijac", Rg, Rp))
    tls = vector_angle_deg(tg, tp, signed=signed)
    both = ok[:, None] & ok[None, :]
    off = ~np.eye(len(G), dtype=bool)
    return np.where(both, rot, np.inf)[off], np.where(both, tls, np.inf)[off]


def _unordered_pair_errors(
    gt_cam_from_world, pred_cam_from_world, registered=None, *, signed=True
) -> tuple:
    """(rotation, translation) errors (degrees) of the pairs i < j
    (itertools.combinations order) of poses given in the bag's natsort order; pairs with
    a missing image are inf. Fold the translation angle (`signed=False`)."""
    G = np.asarray(gt_cam_from_world, dtype=np.float64)
    P = np.asarray(pred_cam_from_world, dtype=np.float64)
    ok = _registered(len(G), registered)
    i, j = np.triu_indices(len(G), 1)

    def rel(T):
        dR = np.einsum("nab,ncb->nac", T[j, :3, :3], T[i, :3, :3])
        return dR, T[j, :3, 3] - np.einsum("nab,nb->na", dR, T[i, :3, 3])

    (Rg, tg), (Rp, tp) = rel(G), rel(np.where(ok[:, None, None], P, np.eye(4)))
    rot = rotation_angle_deg(np.einsum("nba,nbc->nac", Rp, Rg))  # dR_pred^T dR_gt
    tls = vector_angle_deg(tp, tg, signed=signed)
    both = ok[i] & ok[j]
    return np.where(both, rot, np.inf), np.where(both, tls, np.inf)


def pose_auc_unit_bins(errors, threshold: int = 30) -> float:
    """The AUC up to `threshold` degrees: the mean, over the unit
    bins [k, k + 1) for k < threshold, of the recall at each bin's upper edge (inf
    errors count as misses)."""
    errors = np.asarray(errors, dtype=np.float64)
    if errors.size == 0:
        return 0.0
    hist, _ = np.histogram(errors, bins=np.arange(threshold + 1.0))
    return float(np.cumsum(hist).mean() / errors.size)


def pose_auc(rot, tls, thresholds=AUC_THRESHOLDS) -> dict:
    """{threshold: AUC in [0, 1]} of the pair errors max(rotation, translation)."""
    return dict(zip(thresholds, pose_auc_trapz(np.maximum(rot, tls), thresholds)))


# ---------------------------------------------------------------------------------- ATE
def umeyama_sim3(x, y) -> tuple:
    """y_from_x = (scale, rotation, translation) with y ~ scale rotation x + translation
    for x, y (n, 3) (evo umeyama_alignment(with_scale=True), in pycolmap Sim3d's
    order)."""
    x, y = np.asarray(x, dtype=np.float64).T, np.asarray(y, dtype=np.float64).T
    m, n = x.shape
    mx, my = x.mean(axis=1), y.mean(axis=1)
    var_x = np.linalg.norm(x - mx[:, None]) ** 2 / n
    cov = (y - my[:, None]) @ (x - mx[:, None]).T / n
    u, d, v = np.linalg.svd(cov)
    if np.count_nonzero(d > np.finfo(d.dtype).eps) < m - 1:
        raise ValueError("umeyama_sim3: degenerate point sets (rank < 2)")
    S = np.eye(m)
    if np.linalg.det(u) * np.linalg.det(v) < 0.0:
        S[m - 1, m - 1] = -1
    R = u @ S @ v
    s = float(np.trace(np.diag(d) @ S) / var_x)
    return s, R, my - s * (R @ mx)


def associate(t_est, t_ref, max_diff: float = ATE_MAX_DIFF) -> tuple:
    """(i_est, i_ref): evo associate_trajectories -- each stamp of the SHORTER list
    matched to the nearest stamp of the longer one, kept within `max_diff`."""
    t_est, t_ref = (
        np.asarray(t_est, dtype=np.float64),
        np.asarray(t_ref, dtype=np.float64),
    )
    est_short = len(t_ref) > len(t_est)
    short, long_ = (t_est, t_ref) if est_short else (t_ref, t_est)
    j = np.concatenate(
        [
            # the first nearest
            np.abs(long_[None, :] - short[k : k + 1024, None]).argmin(1)
            for k in range(0, len(short), 1024)
        ]
        or [np.zeros(0, np.int64)]
    )
    keep = np.flatnonzero(np.abs(long_[j] - short) <= max_diff)
    return (keep, j[keep]) if est_short else (j[keep], keep)


def interpolate_centers(c, stamps, t_raw) -> np.ndarray:
    """The centres (n, 3) at `stamps` (increasing) linearly interpolated onto `t_raw`,
    extrapolated linearly from the end segments."""
    c, stamps, t_raw = (np.asarray(a, dtype=np.float64) for a in (c, stamps, t_raw))
    if len(stamps) < 2 or not np.all(np.diff(stamps) > 0):
        raise ValueError("interpolate_centers: at least two strictly increasing stamps")
    out = np.stack([np.interp(t_raw, stamps, c[:, k]) for k in range(3)], 1)
    lo, hi = t_raw < stamps[0], t_raw > stamps[-1]
    out[lo] = (
        c[0]
        + (c[1] - c[0]) / (stamps[1] - stamps[0]) * (t_raw[lo] - stamps[0])[:, None]
    )
    out[hi] = (
        c[-1]
        + (c[-1] - c[-2])
        / (stamps[-1] - stamps[-2])
        * (t_raw[hi] - stamps[-1])[:, None]
    )
    return out


def ate_rmse(
    cam_from_world,
    stamps,
    gt_stamps,
    gt_xyz,
    raw_stamps=None,
    max_diff: float = ATE_MAX_DIFF,
) -> tuple:
    """(RMSE of the Sim(3)-aligned centre error, in the ground truth's unit; the number
    of scored stamps). With `raw_stamps` the centres are first interpolated onto
    them."""
    c, st = centers(cam_from_world), np.asarray(stamps, dtype=np.float64)
    if raw_stamps is not None:
        st = np.sort(np.asarray(raw_stamps, dtype=np.float64))
        c = interpolate_centers(c, stamps, st)
    ie, ir = associate(st, gt_stamps, max_diff)
    x, y = c[ie], np.asarray(gt_xyz, dtype=np.float64)[ir]
    s, R, t = umeyama_sim3(x, y)
    err = np.linalg.norm(y - (s * (R @ x.T)).T - t, axis=1)
    return float(np.sqrt(np.mean(err**2))), len(ie)


# -------------------------------------------------------------------------- pose deltas
def pose_deltas(
    ref_cam_from_world, cam_from_world, max_pairs: int = 20000, seed: int = 0
) -> dict:
    """The gauge-free difference of two pose sets of the same images over pairs i < j (a
    fixed random subset beyond `max_pairs`): the relative rotations' angle and the
    relative translation directions' angle (degrees), and the camera-centre error after
    a Sim(3) alignment relative to the reference centres' spread."""
    ref, cur = (
        np.asarray(ref_cam_from_world, dtype=np.float64),
        np.asarray(cam_from_world, dtype=np.float64),
    )
    i, j = np.triu_indices(len(cur), 1)
    if len(i) > max_pairs:
        k = np.random.default_rng(seed).choice(len(i), max_pairs, replace=False)
        i, j = i[k], j[k]

    def rel(T):
        Rij = np.einsum("nab,ncb->nac", T[j, :3, :3], T[i, :3, :3])
        return Rij, T[j, :3, 3] - np.einsum("nab,nb->na", Rij, T[i, :3, 3])

    (Rr, tr), (Rc, tc) = rel(ref), rel(cur)
    rot = rotation_angle_deg(np.einsum("nab,ncb->nac", Rc, Rr))
    ok = (np.linalg.norm(tr, axis=1) > 1e-12) & (np.linalg.norm(tc, axis=1) > 1e-12)
    tdir = vector_angle_deg(tr[ok], tc[ok])
    out = {
        "relrot_deg_max": float(rot.max()),
        "relrot_deg_med": float(np.median(rot)),
        "reltdir_deg_max": float(tdir.max()) if tdir.size else 0.0,
        "reltdir_deg_med": float(np.median(tdir)) if tdir.size else 0.0,
    }
    cr, c = centers(ref), centers(cur)
    spread = float(np.sqrt(((cr - cr.mean(0)) ** 2).sum(1).mean()))
    s, R, t = (
        umeyama_sim3(c, cr)
        if (len(cr) >= 3 and spread > 0)
        else (1.0, np.eye(3), np.zeros(3))
    )
    dc = np.linalg.norm((s * (R @ c.T)).T + t - cr, axis=1) / max(spread, 1e-12)
    out.update(
        {
            "center_rel_max": float(dc.max()),
            "center_rel_med": float(np.median(dc)),
            "sim3_scale": float(s),
        }
    )
    return out


__all__ = [
    "ATE_MAX_DIFF",
    "AUC_THRESHOLDS",
    "associate",
    "ate_rmse",
    "cam_from_world",
    "centers",
    "interpolate_centers",
    "pair_errors",
    "pose_auc",
    "pose_auc_trapz",
    "pose_deltas",
    "rotation_angle_deg",
    "umeyama_sim3",
    "vector_angle_deg",
]
