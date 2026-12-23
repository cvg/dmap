# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""ETH3D high-res multi-view (the 25 scenes with public poses) as the `eth3d` preset's
data root.

Per scene `<scene>_dslr_jpg.7z` (the distorted DSLR JPGs and their THIN_PRISM_FISHEYE
calibration) is downloaded to `<root>/raw/`, extracted (py7zr when installed, else the
`7z` binary) and undistorted to ONE shared PINHOLE camera per scene, the principal point
at the image centre, no black border, the median source size, JPEG quality 95:

    <root>/eth3d_undistorted_uniform/<scene>/images/dslr_images_uniform/*.JPG
    <root>/eth3d_undistorted_uniform/<scene>/dslr_calibration_uniform/{cameras,images,points3D}.txt
        (ground truth)
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .video import download

log = logging.getLogger(__name__)

URL = "https://www.eth3d.net/data/{scene}_dslr_jpg.7z"
TRAIN_SCENES = [
    "courtyard",
    "delivery_area",
    "electro",
    "facade",
    "kicker",
    "meadow",
    "office",
    "pipes",
    "playground",
    "relief",
    "relief_2",
    "terrace",
    "terrains",
]
TEST_SCENES = [
    "botanical_garden",
    "boulders",
    "bridge",
    "door",
    "exhibition_hall",
    "lecture_room",
    "living_room",
    "lounge",
    "observatory",
    "old_computer",
    "statue",
    "terrace_2",
]
ALL_SCENES = TRAIN_SCENES + TEST_SCENES


def extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import py7zr
    except ImportError:
        py7zr = None
    if py7zr is not None:
        with py7zr.SevenZipFile(archive, "r") as z:
            z.extractall(out_dir)
    elif shutil.which("7z"):
        subprocess.run(
            ["7z", "x", "-y", f"-o{out_dir}", str(archive)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    else:
        raise RuntimeError(
            "install py7zr (pip) or p7zip (the `7z` binary) to extract the ETH3D "
            "archives"
        )


def _sides(W: int, H: int, n: int) -> dict:
    """n samples per image side, COLMAP pixel convention (centres at +0.5)."""
    ts = np.linspace(0.0, 1.0, n, endpoint=False)
    zero, one = np.zeros_like(ts), np.ones_like(ts)
    return {
        "top": np.stack([ts * W, zero], 1) + 0.5,
        "bot": np.stack([ts * W, one * H], 1) + 0.5,
        "left": np.stack([zero, ts * H], 1) + 0.5,
        "right": np.stack([one * W, ts * H], 1) + 0.5,
    }


def scene_target(cameras, n_boundary: int = 1024):
    """The PINHOLE camera (principal point at the centre, the first camera's aspect, the
    median width) whose image rectangle every source camera's valid field of view
    contains: per camera the border's rays on the z = 1 plane about its principal axis
    bound the centred rectangle (right side's min x, left side's max x, ...)."""
    import pycolmap

    cams = list(cameras)
    aspect = cams[0].width / cams[0].height
    hx = hy = np.inf
    for cam in cams:
        pp = np.asarray(
            cam.cam_from_img(
                np.array([[cam.principal_point_x, cam.principal_point_y]])
            ),
            dtype=np.float64,
        )[0]
        rays = {}
        for side, pts in _sides(cam.width, cam.height, n_boundary).items():
            r = np.asarray(cam.cam_from_img(pts), dtype=np.float64)
            r = r[np.isfinite(r).all(axis=1)]
            if r.size == 0:
                raise RuntimeError(
                    f"no valid rays on the {side} side of camera {cam.camera_id}"
                )
            rays[side] = r - pp[None]
        right, left = (
            float(np.min(rays["right"][:, 0])),
            float(np.max(rays["left"][:, 0])),
        )
        bot, top = float(np.min(rays["bot"][:, 1])), float(np.max(rays["top"][:, 1]))
        if not (left < 0 < right and top < 0 < bot):
            raise RuntimeError(
                f"camera {cam.camera_id}: the principal axis is outside the image's "
                "mapped boundary"
            )
        hx, hy = min(hx, right, -left), min(hy, bot, -top)
    hx = min(hx, hy * aspect)
    W = round(float(np.median([c.width for c in cams])))
    H = round(W / aspect)
    f = (W / 2.0) / hx
    return pycolmap.Camera(
        model="PINHOLE", width=W, height=H, params=[f, f, W / 2.0, H / 2.0]
    )


def build_remap(src, tgt) -> tuple:
    """cv2.remap maps (Ht, Wt) float32 from the distorted `src` camera into the pinhole
    `tgt` (OpenCV pixel grid + 0.5 -> tgt rays -> src pixels - 0.5)."""
    u, v = np.meshgrid(np.arange(tgt.width), np.arange(tgt.height))
    rays = tgt.cam_from_img(
        np.stack([u.ravel(), v.ravel()], 1).astype(np.float64) + 0.5
    )
    pts = (
        src.img_from_cam(
            np.concatenate([rays, np.ones((len(rays), 1), dtype=rays.dtype)], 1)
        )
        - 0.5
    )
    return (
        pts[:, 0].reshape(tgt.height, tgt.width).astype(np.float32),
        pts[:, 1].reshape(tgt.height, tgt.width).astype(np.float32),
    )


def write_uniform_model(src_recon, tgt, prefix: str, out_dir: Path) -> None:
    """The ground truth with one shared PINHOLE camera `tgt`, the images renamed under
    `prefix`, the poses kept; the 2D observations dropped (the warp moved them), the 3D
    points kept without tracks."""
    import pycolmap

    out = pycolmap.Reconstruction()
    out.add_camera_with_trivial_rig(
        pycolmap.Camera(
            camera_id=1,
            model="PINHOLE",
            width=tgt.width,
            height=tgt.height,
            params=list(tgt.params),
        )
    )
    for img_id, img in src_recon.images.items():
        out.add_image_with_trivial_frame(
            pycolmap.Image(
                name=f"{prefix}/{Path(img.name).name}", camera_id=1, image_id=img_id
            ),
            img.cam_from_world(),
        )
    for pid, pt in src_recon.points3D.items():
        q = pycolmap.Point3D()
        q.xyz, q.color = pt.xyz, pt.color
        out.add_point3D_with_id(pid, q)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(str(out_dir))


def undistort_scene(raw: Path, scene: str, out_root: Path, quality: int = 95) -> int:
    """One extracted scene of `raw` into `out_root`/<scene> (images already there are
    kept). -> the image count."""
    import cv2
    import pycolmap

    recon = pycolmap.Reconstruction(str(raw / scene / "dslr_calibration_jpg"))
    src_dir = raw / scene / "images" / "dslr_images"
    tgt = scene_target(recon.cameras.values())
    out_imgs = out_root / scene / "images" / "dslr_images_uniform"
    out_imgs.mkdir(parents=True, exist_ok=True)
    write_uniform_model(
        recon, tgt, "dslr_images_uniform", out_root / scene / "dslr_calibration_uniform"
    )
    maps, n = {}, 0
    for img in recon.images.values():
        name = Path(img.name).name
        cam = recon.cameras[img.camera_id]
        if (out_imgs / name).exists():
            n += 1
            continue
        if img.camera_id not in maps:
            maps[img.camera_id] = mx, my = build_remap(cam, tgt)
            cx, cy = (
                mx[[0, 0, -1, -1], [0, -1, 0, -1]] + 0.5,
                my[[0, 0, -1, -1], [0, -1, 0, -1]] + 0.5,
            )
            if not (
                (cx >= -1) & (cx <= cam.width + 1) & (cy >= -1) & (cy <= cam.height + 1)
            ).all():
                raise RuntimeError(
                    f"{scene}: the target's corners leave source camera {img.camera_id}"
                )
        mx, my = maps[img.camera_id]
        bgr = cv2.imread(str(src_dir / name), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"cannot read {src_dir / name}")
        if (cam.width, cam.height) != (bgr.shape[1], bgr.shape[0]):
            raise RuntimeError(
                f"{src_dir / name}: image {bgr.shape[:2]}, camera ({cam.height}, "
                f"{cam.width})"
            )
        out = cv2.remap(
            bgr,
            mx,
            my,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        bad = 1.0 - float(
            (
                (mx >= 0) & (mx <= cam.width - 1) & (my >= 0) & (my <= cam.height - 1)
            ).mean()
        )
        if bad > 1e-4:
            log.warning(
                "%s: %.4f %% of the pixels fall outside the source image",
                name,
                100 * bad,
            )
        cv2.imwrite(str(out_imgs / name), out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        n += 1
    log.info(
        "%s: W=%d H=%d f=%.2f, %d images",
        scene,
        tgt.width,
        tgt.height,
        tgt.params[0],
        n,
    )
    return n


def prep_eth3d(root: Path, scenes=None, *, keep_raw: bool = False) -> None:
    """Download, extract and undistort `scenes` (default all 25) into
    `root`/eth3d_undistorted_uniform."""
    raw, out = root / "raw", root / "eth3d_undistorted_uniform"
    for scene in scenes or ALL_SCENES:
        arc = download(
            URL.format(scene=scene), raw / "archives" / f"{scene}_dslr_jpg.7z"
        )
        if not (raw / scene / "dslr_calibration_jpg").is_dir():
            extract(arc, raw)
        undistort_scene(raw, scene, out)
        if not keep_raw:
            arc.unlink()
            shutil.rmtree(raw / scene)
