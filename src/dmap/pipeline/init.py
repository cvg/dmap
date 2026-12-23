# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The initial geometry as the dense BA reads it: a COLMAP sparse model on disk, the
depth maps as float16, and the per-view angular velocities of the rolling-shutter
presets.

The binary model preserves the original COLMAP text rounding (quaternion and
translation at %.9f, intrinsics at %.6f), and the depth is held as float16: the BA's
initial values carry exactly these roundings.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from dmap.ba import (
    match_names,
    quaternion_from_rotation,
    read_image_cameras,
)

from .frontend import InitGeometry
from .presets import PipelinePreset

_CAMERAS_HEAD = (
    "# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, "
    "HEIGHT, PARAMS[]\n"
)
#: the default camera table of a scene (`read_camera_table`), beside `intrins/`
CAMERA_TABLE = "camera_of_image.txt"
#: written beside the init model: each camera's own image sizes (`camera_sizes`)
CAMERA_SIZES = "camera_sizes.json"
_POINTS_HEAD = (
    "# 3D point list with one line of data per point:\n"
    "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
)


def write_images_txt(
    f, names, cam_from_world: np.ndarray, cam_ids, *, precision: str = "float64"
) -> None:
    """COLMAP images.txt: per image its `cam_from_world` (4x4), camera id and name, no
    2D points; a name holding whitespace is refused (ValueError) before any write."""
    if precision not in ("float64", "float32"):
        raise ValueError(f"invalid image pose precision: {precision!r}")
    names = list(names)
    for name in names:
        if any(c.isspace() for c in name):
            raise ValueError(
                f"write_images_txt: image {name!r}: COLMAP's text model splits names "
                "on whitespace; rename the file or folder"
            )
    f.write("# Image list with two lines of data per image:\n")
    f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
    f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
    for i, (name, T, cam_id) in enumerate(zip(names, cam_from_world, cam_ids)):
        R, t = T[:3, :3], T[:3, 3]
        q = quaternion_from_rotation(R)
        if precision == "float32":
            q, t = np.asarray(q, dtype=np.float32), t.astype(np.float32)
        qw, qx, qy, qz = q
        f.write(
            f"{i + 1} {qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {t[0]:.9f} {t[1]:.9f} "
            f"{t[2]:.9f} {cam_id} {name}\n\n"
        )


def write_text_model(
    out: Path,
    names,
    cam_from_world: np.ndarray,
    cameras: list,
    cam_ids,
    *,
    points: bool = True,
) -> Path:
    """A COLMAP text model in `out`: `cameras` = [(camera id, width, height, fx, fy, cx,
    cy)] as PINHOLE cameras, the images bound to `cam_ids`; `points`: also an empty
    points3D.txt."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cameras.txt").open("w") as f:
        f.write(_CAMERAS_HEAD)
        for cid, w, h, fx, fy, cx, cy in cameras:
            f.write(f"{cid} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")
    with (out / "images.txt").open("w") as f:
        write_images_txt(f, names, cam_from_world, cam_ids)
    if points:
        (out / "points3D.txt").write_text(_POINTS_HEAD)
    return out


LENSES = ("PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE")


def _table_rows(path: Path, default=None):
    """[(image name, camera label)] of the camera table `path`, as written: a model's
    rows in image id order, a repeated name kept (`read_camera_table`)."""
    path = Path(path)
    if path.is_dir():
        try:
            return [(n, int(c)) for n, c in read_image_cameras(path)], {}, {}, 0
        except FileNotFoundError as error:
            raise ValueError(
                f"camera_table: {path} holds no COLMAP model (images.bin or "
                "images.txt), name a model folder or a camera_of_image.txt"
            ) from error
    if not path.is_file():
        raise ValueError(
            f"camera_table: no {path}, name a camera_of_image.txt or a COLMAP model "
            "folder"
        )
    rows, models, lines, k = [], {}, {}, 0
    explicit = False
    for k, line in enumerate(path.read_text().splitlines(), 1):
        row = line.split()
        if not row or row[0].startswith("#"):
            continue
        if len(row) != 2 and not (default and len(row) == 3):
            raise ValueError(
                f"{path}:{k}: want '<image name> <camera label>', got {line!r}"
            )
        name, label = row[:2]
        if name in lines:
            raise ValueError(f"{path}:{k}: {row[0]!r} listed twice")
        lines[name] = k
        if default:
            explicit |= len(row) == 3
            model = row[2] if len(row) == 3 else default
            if model not in LENSES:
                raise ValueError(f"{path}:{k}: unknown model {model} for {label}")
            first = models.setdefault(label, model)
            if first != model:
                raise ValueError(f"{path}:{k}: camera {label} has {first} and {model}")
        rows.append((name, label))
    return rows, models if explicit else {}, lines, k


def read_camera_table(path: Path) -> dict:
    """{image name: camera label} of a camera table: a file of one line per image,
    `<image name> <camera label>` (blank and `#` lines skipped), or a COLMAP model
    folder, whose image names and camera ids it takes from images.bin or images.txt
    (`read_image_cameras`). The cameras file is not read. A malformed or repeated row
    is refused, and so is a model that holds one image name twice."""
    rows, _, _, _ = _table_rows(path)
    table = dict(rows)
    if len(table) < len(rows):
        twice = [n for n, k in Counter(n for n, _ in rows).items() if k > 1]
        raise ValueError(f"camera_table: {path} holds {twice[0]!r} twice")
    return table


def table_labels(names, path: Path) -> list:
    """One camera label per name from the camera table `path` (`read_camera_table`):
    a name takes the entry of the same full name, else of the same basename when that
    is unique (`match_names`, over every row of a model, so a name it holds twice is
    refused). A name without an entry is refused by name."""
    return labels_and_models(names, path)[0]


def labels_and_models(names, path, default=None):
    """Labels in photo order and optional per-label models for reconstruct."""
    table, models, lines, end = _table_rows(path, default)
    folders = {n: i for i, (n, _) in enumerate(table) if n.endswith("/")}
    if folders:
        exact = {n: i for i, (n, _) in enumerate(table)}
        found = [exact.get(n, -1) for n in names]
        for folder in sorted(folders, key=len, reverse=True):
            matches = [i for i, n in enumerate(names) if n.startswith(folder)]
            if not matches:
                raise ValueError(f"{path}:{lines[folder]}: {folder} matches no photo")
            for i in matches:
                if found[i] < 0:
                    found[i] = folders[folder]
    else:
        found = match_names(names, [n for n, _ in table], f"camera_table {path}")
    missing = [n for n, row in zip(names, found) if row < 0]
    if missing:
        more = f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""
        raise ValueError(
            f"camera_table: {missing[0]!r}{more} has no camera in {path}, list every "
            f"image of the run (end of table, line {end + 1})"
        )
    labels = [table[row][1] for row in found]
    return labels, {key: models[key] for key in set(labels) if key in models}


def camera_labels(names, p: PipelinePreset, scene_dir: Path | None = None):
    """One camera label per name, validated before any image read: by the name
    (`p.camera_pattern`), by the scene's table (`p.camera_table`, a path relative
    to the scene, `table_labels`), or by `p.camera_by` (`labels_by`, "exif" reads
    each photo's header). None: no grouping, one shared camera (or one per image)."""
    if p.camera_by != "shared":
        if scene_dir is None:
            raise ValueError(f"camera_by {p.camera_by}: the scene directory is needed")
        return labels_by(names, p.camera_by, Path(scene_dir) / p.image_subdir)
    if p.camera_table:
        if scene_dir is None:
            raise ValueError("camera_table: the scene directory is needed")
        return table_labels(names, Path(scene_dir) / p.camera_table)
    if p.camera_pattern is None:
        return None
    pattern = re.compile(p.camera_pattern)
    if "camera" not in pattern.groupindex:
        raise ValueError("camera_pattern needs a named 'camera' capture")
    matches = [pattern.match(name) for name in names]
    for name, match in zip(names, matches):
        if match is None or not match.group("camera"):
            raise ValueError(f"camera_pattern: {name!r} has no nonempty camera label")
    return [match.group("camera") for match in matches]


def labels_by(names, by: str, image_dir: Path | None = None) -> list:
    """One camera label per name: "folder:<the name's folder>" ("." for the image
    directory itself) or, with `by` "exif", the photo's `exif_camera` where it has
    one and its folder's label where not."""
    folders = [f"folder:{PurePosixPath(n).parent}" for n in names]
    if by == "folder":
        return folders
    return [exif_camera(Path(image_dir) / n) or f for n, f in zip(names, folders)]


def exif_camera(path: Path) -> str | None:
    """The photo's EXIF camera, "exif:<make>|<model>|<focal mm>|<w>x<h>" (the stored
    size, before EXIF orientation), from its header alone; None for a photo without
    an EXIF camera model."""
    from PIL import Image

    with Image.open(path) as im:
        e = im.getexif()
        make, model = (str(e.get(t, "")).strip(" \x00") for t in (0x010F, 0x0110))
        focal = e.get_ifd(0x8769).get(0x920A)
        w, h = im.size
    if not model:
        return None
    return (
        f"exif:{make}|{model}|{'-' if focal is None else f'{float(focal):g}'}|{w}x{h}"
    )


def check_aspect(names, photo_wh, wh0) -> None:
    """Refuse, by name, a photo whose aspect ratio is not the run's: every photo is
    resized to the one trunk canvas, made from `wh0`, and a size is converted to the
    run's pixels by one scale. `photo_wh`: each photo's own (width, height), EXIF
    orientation applied. Called by every code that reads or converts the sizes
    (`scene_images` before any decode, `initial_intrinsics`, `camera_sizes`)."""
    W0, H0 = wh0
    for name, (w, h) in zip(names, photo_wh, strict=True):
        if w * H0 != h * W0:
            raise ValueError(
                f"photo {name!r} is {w}x{h} (aspect {w / h:.6f}), the run's canvas "
                f"is {W0}x{H0} (aspect {W0 / H0:.6f}): one run keeps one aspect "
                "ratio, select the photos of one aspect ratio"
            )


def label_ids(labels) -> tuple:
    """(camera id per view, {label: id}): ids 1.. in sorted label order."""
    ids_of_label = {label: i + 1 for i, label in enumerate(sorted(set(labels)))}
    return [ids_of_label[label] for label in labels], ids_of_label


def pinhole_cameras(K: np.ndarray, size_wh, *, per_image: bool, labels=None) -> tuple:
    """COLMAP PINHOLE rows and image camera ids: per image, one shared median, or with
    `labels` one camera per label (ids in sorted label order), each the median over its
    own views only."""
    if labels is not None and (per_image or len(labels) != len(K)):
        raise ValueError("camera labels need one label per view and shared intrinsics")
    if labels is None:
        labels = range(len(K)) if per_image else [None] * len(K)
    ids, by_label = label_ids(labels)
    params = np.asarray(K)[:, (0, 1, 0, 1), (0, 1, 2, 2)]
    cams = []
    for cid in by_label.values():
        use = np.equal(ids, cid)
        w, h = np.median(np.asarray(size_wh)[use], axis=0)
        cams.append((cid, int(w), int(h), *np.median(params[use], axis=0)))
    return cams, ids


def write_sparse(
    out: Path,
    names,
    cam_from_world: np.ndarray,
    K: np.ndarray,
    size_wh,
    *,
    per_image: bool,
    labels=None,
) -> Path:
    """COLMAP init: per-image K or one shared median K and size (id 1), binary.
    `labels`: one camera per label, each its own views' median (`pinhole_cameras`)."""
    cams, ids = pinhole_cameras(K, size_wh, per_image=per_image, labels=labels)
    import pycolmap as pc

    model = pc.Reconstruction()
    for cid, w, h, *params in cams:
        rounded = [float(f"{x:.6f}") for x in params]
        cam = pc.Camera(
            camera_id=cid, model="PINHOLE", width=w, height=h, params=rounded
        )
        model.add_camera_with_trivial_rig(cam)
    for i, (name, T, cid) in enumerate(zip(names, cam_from_world, ids), 1):
        q = quaternion_from_rotation(T[:3, :3])
        rotation = pc.Rotation3d(np.array([float(f"{x:.9f}") for x in np.roll(q, -1)]))
        pose = pc.Rigid3d(rotation, np.array([float(f"{x:.9f}") for x in T[:3, 3]]))
        image = pc.Image(image_id=i, camera_id=cid, name=name)
        model.add_image_with_trivial_frame(image, pose)
    out.mkdir(parents=True, exist_ok=True)
    model.write_binary(str(out))
    return out


def square_pixels(K: np.ndarray) -> np.ndarray:
    """fx = fy = sqrt(fx fy) per view: a predicted fy / fx comes from the anisotropic
    resize, not from the optics."""
    K = K.copy()
    g = np.sqrt(K[:, 0, 0] * K[:, 1, 1])
    K[:, 0, 0] = g
    K[:, 1, 1] = g
    return K


def initial_intrinsics(
    K, names, wh0, in_hw, p: PipelinePreset, scene_dir: Path, photo_wh=None, labels=None
):
    """Intrinsics before sharing. Rescale the prediction or measured K to each
    photo's original pixels (wh0=None), or the preset's common frame wh0."""
    if photo_wh is not None and wh0 is not None:
        check_aspect(names, photo_wh, wh0)
    sizes = photo_wh if wh0 is None else wh0
    scale = np.ones((len(K), 3))
    if p.intrinsics == "predicted":
        scale[:, :2] = np.asarray(sizes) / in_hw[::-1]
        return square_pixels(K * scale[:, :, None])
    paths = [scene_dir / "intrins" / Path(n).with_suffix(".txt") for n in names]
    K_write = np.stack([np.loadtxt(path).reshape(3, 3) for path in paths])
    if photo_wh is not None:
        scale[:, :2] = np.asarray(sizes) / photo_wh
        K_write *= scale[:, :, None]
    if labels is not None:
        for label in sorted(set(labels)):
            views = [v for v, x in enumerate(labels) if x == label]
            for v in views[1:]:
                if float(np.abs(K_write[v] - K_write[views[0]]).max()) > 1e-6:
                    raise ValueError(
                        f"{scene_dir.name}: camera {label!r}: the given K of "
                        f"{names[v]!r} differs from {names[views[0]]!r}'s (in the "
                        "run's pixels); a camera has one K"
                    )
    elif p.intrinsics == "gt" and float(np.abs(K_write - K_write[0]).max()) > 1e-6:
        raise ValueError(
            f"{scene_dir.name}: the ground-truth K differs between images; preset "
            f"{p.name} wants one camera"
        )
    return K_write


def camera_sizes(names, photo_wh, wh0, labels, *, per_image=False) -> dict:
    """Report the photos contributing to each camera in a preset's common frame."""
    check_aspect(names, photo_wh, wh0)
    if per_image:
        ids, by_label = (
            range(1, len(names) + 1),
            dict(zip(names, range(1, len(names) + 1))),
        )
    else:
        ids, by_label = label_ids(labels if labels is not None else [None] * len(names))
    cameras = []
    for label, cid in by_label.items():
        sizes = Counter(tuple(s) for s, i in zip(photo_wh, ids) if i == cid)
        rows = [
            dict(own_wh=list(s), scale=wh0[0] / s[0], photos=n)
            for s, n in sorted(sizes.items())
        ]
        cameras.append(dict(id=cid, label=label, photos=sizes.total(), sizes=rows))
    return dict(run_wh=list(wh0), cameras=cameras)


def write_init(
    geo: InitGeometry,
    names,
    wh0,
    in_hw,
    sparse: Path,
    p: PipelinePreset,
    scene_dir: Path,
    photo_wh=None,
    *,
    labels=None,
) -> np.ndarray:
    """Write the initial geometry, returning K before the per-camera medians.
    A preset without own_pixels passes wh0, the run's pixels, and reports any change
    of scale (camera_sizes.json). A preset with own_pixels and user collections
    (explicit labels) pass wh0=None: each camera in its own images' pixels."""
    if labels is None:
        labels = camera_labels(names, p, scene_dir)
    sizes = photo_wh if wh0 is None else [wh0] * len(names)
    per_image = p.intrinsics == "gt_perimage"
    K = geo.K.double().cpu().numpy()
    K = initial_intrinsics(K, names, wh0, in_hw, p, scene_dir, photo_wh, labels)
    poses = np.linalg.inv(geo.world_from_cam.double().cpu().numpy())
    write_sparse(sparse, names, poses, K, sizes, per_image=per_image, labels=labels)
    if p.write_dist_fit:
        rows = {str(n): [0.0, 0.0] for n in names}
        (sparse / "dist_fit.json").write_text(json.dumps(rows))
    own = sizes if photo_wh is None else photo_wh
    if wh0 and (labels is not None or any(tuple(s) != wh0 for s in own)):
        info = camera_sizes(names, own, wh0, labels, per_image=per_image)
        (sparse / CAMERA_SIZES).write_text(json.dumps(info, indent=1))
    return K


def rs_omega(world_from_cam: np.ndarray, names) -> tuple:
    """(image names, omega (N, 3) float64): the camera-frame angular velocity
    (rad/s) per view, in timestamp order, by central differences of the init's
    camera-to-world rotations over the frame timestamps (the image stems), for the BA's
    rolling-shutter model."""
    from scipy.spatial.transform import Rotation

    st = np.array([float(os.path.basename(str(n)).rsplit(".", 1)[0]) for n in names])
    o = np.argsort(st, kind="stable")
    if len(st) < 2 or not np.all(np.diff(st[o]) > 0):
        raise ValueError(
            "the rolling-shutter angular velocity needs >= 2 distinct timestamps (the "
            "image stems)"
        )
    Rwc = Rotation.from_matrix(np.asarray(world_from_cam, dtype=np.float64)[o, :3, :3])
    n = len(st)
    lo = np.r_[0, np.arange(n - 2), n - 2]
    hi = np.r_[1, np.arange(2, n), n - 1]
    om = (Rwc[lo].inv() * Rwc[hi]).as_rotvec() / (st[o][hi] - st[o][lo])[:, None]
    return tuple(str(names[i]) for i in o), om
