# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The two video benchmarks. Every 4th raw frame is an input.

TUM RGB-D fr1 (9 sequences) writes two data roots under `root`:
    pool_s4/   the raw distorted 640x480 frames (preset tum: K predicted,
               [f, cx, cy, k1] refined)
    pool_s4u/  the frames rectified by OpenCV (preset tum_cal: the rectified
               ground-truth K frozen)
ETH3D-SLAM (8 sequences) writes one, pool_s4/ (its frames ship undistorted).

Per sequence a data root holds
    <seq>/images/<timestamp>.png    the input frames, sorted(rgb)[::4], the original
                                    names
    <seq>/colmap_gtK/               the ground-truth poses (cam_from_world) and K as a
                                    COLMAP text model
    <seq>/intrins/<stem>.txt        the 3x3 ground-truth K per image (the calibrated
                                    preset reads it)
    <seq>/groundtruth.txt           the 100 Hz mocap trajectory (the ATE's reference)
    <seq>/rgb_timestamps.txt        every raw rgb timestamp (the ATE interpolates onto
                                    all of them)
    <seq>/assoc.json
"""

from __future__ import annotations

import json
import logging
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from dmap.pipeline.init import write_text_model
from dmap.ba import rotation_from_quaternion

log = logging.getLogger(__name__)

TUM_URL = (
    "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_{seq}.tgz"
)
ETH3D_SLAM_URL = "https://www.eth3d.net/data/slam/datasets/{seq}_mono.zip"
TUM_SEQUENCES = [
    "360",
    "desk",
    "desk2",
    "floor",
    "plant",
    "room",
    "rpy",
    "teddy",
    "xyz",
]
ETH3D_SLAM_SEQUENCES = [
    "cables_1",
    "camera_shake_1",
    "einstein_1",
    "plant_1",
    "plant_2",
    "sofa_1",
    "table_3",
    "table_7",
]
STRIDE = 4
#: TUM fr1's factory calibration (the one every baseline on this benchmark uses)
FR1_K = np.array(
    [[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]], dtype=np.float64
)
FR1_DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633], dtype=np.float64)


def download(url: str, dst: Path) -> Path:
    """`url` to `dst` (kept: a second call reuses it)."""
    if dst.is_file():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log.info("download %s", url)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.rename(dst)
    return dst


def read_groundtruth(text: str) -> tuple:
    """`t tx ty tz qx qy qz qw` (camera-to-world) -> (t, p [N, 3], q_xyzw [N, 4])."""
    a = np.asarray(
        [
            [float(x) for x in ln.split()]
            for ln in text.splitlines()
            if ln.strip() and not ln.startswith("#")
        ],
        dtype=np.float64,
    )
    if a.ndim != 2 or a.shape[1] != 8:
        raise ValueError(f"groundtruth: expected 8 columns, got {a.shape}")
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def nearest_gt(stamps: np.ndarray, gt_t: np.ndarray) -> tuple:
    """(index of the nearest ground-truth stamp, its distance) per stamp."""
    idx = np.clip(np.searchsorted(gt_t, stamps), 1, len(gt_t) - 1)
    take_left = np.abs(stamps - gt_t[idx - 1]) < np.abs(stamps - gt_t[idx])
    g = np.where(take_left, idx - 1, idx)
    return g, np.abs(stamps - gt_t[g])


def write_pool_sequence(
    out: Path,
    frames: list,
    K: np.ndarray,
    gt_text: str,
    all_stamps: list,
    scored=None,
    verbatim: dict | None = None,
) -> dict:
    """frames: [(name, BGR image)] in time order; `verbatim[name]`: the file's bytes,
    written instead of an encoding; `scored[k]` False: an input frame without a
    ground-truth row."""
    import cv2

    gt_t, gt_p, gt_q = read_groundtruth(gt_text)
    stamps = np.array([float(Path(n).stem) for n, _ in frames])
    g_idx, dt = nearest_gt(stamps, gt_t)
    scored = scored if scored is not None else [True] * len(frames)
    # cleared, never merged: the image dir IS the view list
    for sub in ("images", "colmap_gtK", "intrins"):
        if (out / sub).is_dir():
            shutil.rmtree(out / sub)
        (out / sub).mkdir(parents=True)
    h, w = frames[0][1].shape[:2]
    names, cam_from_world, assoc = [], [], {}
    for k, (name, im) in enumerate(frames):
        if im.shape[:2] != (h, w):
            raise ValueError(f"{out.name}/{name}: {im.shape[:2]} != {(h, w)}")
        if verbatim is not None:
            (out / "images" / name).write_bytes(verbatim[name])
        else:
            cv2.imwrite(str(out / "images" / name), im)
        np.savetxt(out / "intrins" / f"{Path(name).stem}.txt", K, fmt="%.9f")
        if not scored[k]:
            assoc[name] = {"rgb_t": float(Path(name).stem), "gt_covered": False}
            continue
        g = int(g_idx[k])
        T = np.eye(4)
        T[:3, :3] = rotation_from_quaternion(np.roll(gt_q[g], 1)).T
        T[:3, 3] = -T[:3, :3] @ gt_p[g]
        names.append(name)
        cam_from_world.append(T)
        assoc[name] = {
            "rgb_t": float(Path(name).stem),
            "gt_t": float(gt_t[g]),
            "dt": float(dt[k]),
            "gt_covered": True,
        }
    ids = list(range(1, len(names) + 1))
    write_text_model(
        out / "colmap_gtK",
        names,
        np.asarray(cam_from_world),
        [(c, w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]) for c in ids],
        ids,
    )
    (out / "assoc.json").write_text(json.dumps(assoc, indent=1))
    (out / "groundtruth.txt").write_text(gt_text)
    (out / "rgb_timestamps.txt").write_text("\n".join(all_stamps) + "\n")
    if len(list((out / "images").iterdir())) != len(frames):
        raise RuntimeError(
            f"{out}: wrote {len(frames)} frames, the directory holds another count"
        )
    return {
        "seq": out.name,
        "n_rgb": len(all_stamps),
        "n_views": len(frames),
        "n_scored": len(names),
        "size": [w, h],
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
    }


def prep_tum(root: Path, sequences=None, *, keep_raw: bool = False) -> None:
    """TUM fr1 into `root`/pool_s4 and `root`/pool_s4u. The rectification: the largest
    all-valid rectangle (alpha=0), the border cropped."""
    import cv2

    w, h = 640, 480
    new_k, (rx, ry, rw, rh) = cv2.getOptimalNewCameraMatrix(
        FR1_K, FR1_DIST, (w, h), alpha=0
    )
    map1, map2 = cv2.initUndistortRectifyMap(
        FR1_K, FR1_DIST, None, new_k, (w, h), cv2.CV_16SC2
    )
    k_rect = new_k.copy()
    k_rect[0, 2] -= rx
    k_rect[1, 2] -= ry
    reports = {"pool_s4": [], "pool_s4u": []}
    for seq in sequences or TUM_SEQUENCES:
        tgz = download(
            TUM_URL.format(seq=seq),
            root / "archives" / f"rgbd_dataset_freiburg1_{seq}.tgz",
        )
        base = f"rgbd_dataset_freiburg1_{seq}"
        with tarfile.open(tgz, "r|gz") as tf:  # pass 1: names only
            rgb = sorted(
                m.name
                for m in tf
                if m.name.startswith(f"{base}/rgb/") and m.name.endswith(".png")
            )
        sel = set(rgb[::STRIDE])
        data, gt_text = {}, None
        # pass 2: the selected frames + the ground truth
        with tarfile.open(tgz, "r|gz") as tf:
            for m in tf:
                if m.name in sel:
                    data[m.name] = tf.extractfile(m).read()
                elif m.name == f"{base}/groundtruth.txt":
                    gt_text = tf.extractfile(m).read().decode()
        if gt_text is None or len(data) != len(sel):
            raise RuntimeError(f"{tgz}: incomplete archive")
        stamps = [Path(n).stem for n in rgb]
        raw = [(Path(n).name, data[n]) for n in sorted(sel)]
        dec = [
            (nm, cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR))
            for nm, b in raw
        ]
        # the raw root: the PNG bytes copied verbatim; the K written is the factory
        # pinhole without its distortion
        reports["pool_s4"].append(
            write_pool_sequence(
                root / "pool_s4" / seq, dec, FR1_K, gt_text, stamps, verbatim=dict(raw)
            )
        )
        und = [
            (
                nm,
                cv2.remap(im, map1, map2, cv2.INTER_LINEAR)[ry : ry + rh, rx : rx + rw],
            )
            for nm, im in dec
        ]
        reports["pool_s4u"].append(
            write_pool_sequence(root / "pool_s4u" / seq, und, k_rect, gt_text, stamps)
        )
        log.info(
            "tum %s: %d rgb -> %d views; rectified %dx%d",
            seq,
            len(rgb),
            len(raw),
            rw,
            rh,
        )
        if not keep_raw:
            tgz.unlink()
    for pool, rep in reports.items():
        (root / pool / "prep_report.json").write_text(json.dumps(rep, indent=1))


def prep_eth3d_slam(root: Path, sequences=None, *, keep_raw: bool = False) -> None:
    """ETH3D-SLAM into `root`/pool_s4; a frame without a ground-truth sample within 9 ms
    is an input without a ground-truth row."""
    import cv2

    rep = []
    for seq in sequences or ETH3D_SLAM_SEQUENCES:
        z = download(
            ETH3D_SLAM_URL.format(seq=seq), root / "archives" / f"{seq}_mono.zip"
        )
        with zipfile.ZipFile(z) as zf:
            rgb = sorted(
                n
                for n in zf.namelist()
                if n.startswith(f"{seq}/rgb/") and n.endswith(".png")
            )
            f = zf.read(f"{seq}/calibration.txt").decode().split()
            if len(f) != 4:
                raise ValueError(f"{seq}: calibration.txt must hold `fx fy cx cy`")
            fx, fy, cx, cy = (float(v) for v in f)
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            gt_text = zf.read(f"{seq}/groundtruth.txt").decode()
            sel = rgb[::STRIDE]  # every 4th frame, with ground truth or not
            frames = [
                (
                    Path(n).name,
                    cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR),
                )
                for n in sel
            ]
        dt = nearest_gt(
            np.array([float(Path(n).stem) for n in sel]), read_groundtruth(gt_text)[0]
        )[1]
        r = write_pool_sequence(
            root / "pool_s4" / seq,
            frames,
            K,
            gt_text,
            [Path(n).stem for n in rgb],
            scored=list(dt <= 0.009),
        )
        rep.append(r)
        log.info(
            "eth3d_slam %s: %d rgb -> %d views (%d with ground truth)",
            seq,
            len(rgb),
            r["n_views"],
            r["n_scored"],
        )
        if not keep_raw:
            z.unlink()
    (root / "pool_s4" / "prep_report.json").write_text(json.dumps(rep, indent=1))
