# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Read a COLMAP sparse model's cameras and registered images (binary or text): the
poses and intrinsics a dense BA starts from. Points3D are not read: the dense recipe
initialises depth from the feed-forward depth maps."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsolve.geometry import rotation_from_quat_wxyz

# COLMAP's model ids and parameter counts (colmap/sensor/models.h)
MODEL_IDS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
N_PARAMS = dict(MODEL_IDS.values())


@dataclass(frozen=True)
class SparseModel:
    """A sparse model's registered images in image-id order and the cameras they use in
    camera-id order."""

    names: tuple  # (V,) image names
    image_ids: np.ndarray  # (V,) int64
    cam_from_world_q: np.ndarray  # (V, 4) float64 quaternion (w, x, y, z), as stored
    cam_from_world_t: np.ndarray  # (V, 3) float64
    camera_ids: np.ndarray  # (C,) int64
    camera_models: tuple  # (C,) COLMAP model names
    camera_params: tuple  # (C,) float64 parameter vectors in COLMAP order
    camera_size: np.ndarray  # (C, 2) int64 (width, height)
    camera_of_view: np.ndarray  # (V,) int64 rows of the camera arrays

    def world_from_cam(self) -> np.ndarray:
        """(V, 12) float64 [R row-major (9), t (3)] of world_from_cam: the inverse of
        COLMAP's cam_from_world."""
        R = rotation_from_quat_wxyz(self.cam_from_world_q)
        Rt = np.swapaxes(R, -1, -2)
        t = -np.einsum("vij,vj->vi", Rt, self.cam_from_world_t)
        return np.concatenate([Rt.reshape(-1, 9), t], axis=1)


def read_sparse_model(path: Path) -> SparseModel:
    """The model in `path` (cameras.bin + images.bin, else cameras.txt + images.txt)."""
    path = Path(path)
    if (path / "cameras.bin").is_file() and (path / "images.bin").is_file():
        cams, imgs = (
            _read_cameras_bin(path / "cameras.bin"),
            _read_images_bin(path / "images.bin"),
        )
    elif (path / "cameras.txt").is_file() and (path / "images.txt").is_file():
        cams, imgs = (
            read_cameras_txt(path / "cameras.txt"),
            _read_images_txt(path / "images.txt"),
        )
    else:
        raise FileNotFoundError(
            f"{path}: no COLMAP sparse model "
            "(cameras.bin + images.bin or cameras.txt + images.txt)"
        )
    if not imgs:
        raise ValueError(f"{path}: the sparse model has no images")
    imgs = sorted(imgs, key=lambda r: r[0])
    used = sorted({r[3] for r in imgs})
    missing = [c for c in used if c not in cams]
    if missing:
        raise ValueError(
            f"{path}: images reference cameras {missing[:5]} that cameras.* does not "
            "define"
        )
    row = {c: k for k, c in enumerate(used)}
    return SparseModel(
        names=tuple(r[4] for r in imgs),
        image_ids=np.array([r[0] for r in imgs], dtype=np.int64),
        cam_from_world_q=np.array([r[1] for r in imgs], dtype=np.float64),
        cam_from_world_t=np.array([r[2] for r in imgs], dtype=np.float64),
        camera_ids=np.array(used, dtype=np.int64),
        camera_models=tuple(cams[c][0] for c in used),
        camera_params=tuple(np.asarray(cams[c][3], dtype=np.float64) for c in used),
        camera_size=np.array([[cams[c][1], cams[c][2]] for c in used], dtype=np.int64),
        camera_of_view=np.array([row[r[3]] for r in imgs], dtype=np.int64),
    )


def read_image_cameras(path: Path) -> list:
    """[(image name, camera id)] of the model in `path`, every image in image id order,
    from images.bin, else images.txt, alone: the cameras file is not opened, so its
    lens model and values do not matter. A repeated name is kept as a second row."""
    path = Path(path)
    if (path / "images.bin").is_file():
        imgs = _read_images_bin(path / "images.bin")
    elif (path / "images.txt").is_file():
        imgs = _read_images_txt(path / "images.txt")
    else:
        raise FileNotFoundError(f"{path}: no COLMAP images.bin or images.txt")
    if not imgs:
        raise ValueError(f"{path}: the sparse model has no images")
    return [(r[4], r[3]) for r in sorted(imgs, key=lambda r: r[0])]


def _read_cameras_bin(p: Path) -> dict:
    out = {}
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            if mid not in MODEL_IDS:
                raise ValueError(
                    f"{p}: camera {cid} has an unknown COLMAP model id {mid}"
                )
            model, k = MODEL_IDS[mid]
            out[cid] = (model, int(w), int(h), struct.unpack(f"<{k}d", f.read(8 * k)))
    return out


def _read_images_bin(p: Path) -> list:
    out = []
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                if not c:
                    raise ValueError(f"{p}: truncated image name")
                name += c
            (npts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npts, 1)  # (x, y, point3D_id) per keypoint: not used
            out.append((iid, (qw, qx, qy, qz), (tx, ty, tz), cid, name.decode()))
    return out


def _data_lines(p: Path):
    with open(p, "r") as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.strip() and not line.lstrip().startswith("#"):
            yield line


def read_cameras_txt(p: Path) -> dict:
    """Map each camera id to its model, width, height and parameters."""
    out = {}
    for line in _data_lines(p):
        e = line.split()
        model = e[1] if len(e) > 1 else None
        if model not in N_PARAMS or len(e) != 4 + N_PARAMS[model] or int(e[0]) in out:
            raise ValueError(f"{p}: bad camera line {line!r}")
        out[int(e[0])] = (model, int(e[2]), int(e[3]), tuple(float(x) for x in e[4:]))
    return out


def _read_images_txt(p: Path) -> list:
    out = []
    with open(p, "r") as f:
        lines = [ln for ln in f.read().splitlines() if not ln.lstrip().startswith("#")]
    k = 0
    while k < len(lines):
        if not lines[k].strip():  # trailing blank lines
            k += 1
            continue
        e = lines[k].split(maxsplit=9)
        if len(e) != 10:
            raise ValueError(f"{p}: bad image line {lines[k]!r}")
        out.append(
            (
                int(e[0]),
                tuple(float(x) for x in e[1:5]),
                tuple(float(x) for x in e[5:8]),
                int(e[8]),
                e[9],
            )
        )
        k += 2  # the next line holds the keypoints
    return out
