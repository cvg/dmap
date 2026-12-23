# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Exact quarter turns between the matching canvas and EXIF-oriented photos."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from dsolve.cameras import MODELS

TURNS = ("auto", "left", "right", "off")


@dataclass(frozen=True)
class PhotoFrame:
    """Sizes in matching order. A positive turn is counterclockwise, like rot90."""

    sizes: dict[str, tuple[int, int]]
    turned: tuple[str, ...]
    turn: int

    def rotation(self, name):
        return self.turn if name in self.turned else 0

    def details(self):
        first = next(iter(self.sizes))
        w0, h0 = self.sizes[first]
        resized = [n for n, (w, h) in self.sizes.items() if w * h0 != h * w0]
        return dict(
            first=first,
            canvas_wh=(w0, h0),
            turned=self.turned,
            degrees_ccw=90 * self.turn,
            stretched=resized,
            note=(
                "Check for sideways photos even at the same aspect ratio. "
                "Correct their EXIF orientation before matching."
            ),
        )


def photo_frame(sizes, turn="auto"):
    """Turn the minority to match the majority. In a tie follow the first rectangle."""
    if turn not in TURNS:
        raise ValueError(f"Choose camera.turn from {TURNS}")
    signs = [int(w > h) - int(w < h) for w, h in sizes.values()]
    vote = sum(signs)
    majority = int(np.sign(vote)) or next((s for s in signs if s), 0)
    k = {"auto": majority, "left": 1, "right": -1, "off": 0}[turn]
    turned = tuple(n for n, s in zip(sizes, signs) if k and s * majority < 0)
    canvas = {n: wh[::-1] if n in turned else wh for n, wh in sizes.items()}
    return PhotoFrame(canvas, turned, k if turned else 0)


def _turn_xy(x, y, w, h, k):
    """COLMAP locates the first pixel centre at (0.5, 0.5)."""
    return (y, w - x) if k > 0 else (h - y, x)


def turn_cameras(poses, cameras, model, camera_ids, views, k):
    """Rotate image axes by k quarter turns, keeping camera centres fixed."""
    if not k:
        return poses, cameras
    # In image axes (y down), a left turn sends (x,y) to (y,W-x).
    pose = poses.copy()
    R = pose[:, :9].reshape(-1, 3, 3)
    R[views, :, :2] = R[views, :, :2] @ np.array([[0, -k], [k, 0]])
    params, size = cameras.params.copy(), cameras.image_size.copy()
    ids = np.unique(camera_ids[views])
    names = MODELS[model].params
    if "fx" in names:
        params[ids, :2] = params[ids, :2][:, ::-1]
    ix, iy = names.index("cx"), names.index("cy")
    x, y = params[ids, ix], params[ids, iy]
    w, h = size[ids].T
    params[ids, ix], params[ids, iy] = _turn_xy(x, y, w, h, k)
    if "p1" in names:  # the tangential distortion vector is (p2,p1)
        a, b = names.index("p1"), names.index("p2")
        params[ids, a], params[ids, b] = -k * params[ids, b], k * params[ids, a]
    size[ids] = size[ids, ::-1]
    return pose, replace(cameras, params=params, image_size=size)


def original_pixels(d, frame):
    """Return BA inputs in photo coordinates. Pixel indices keep match-grid order."""
    if not frame.turned:
        return d
    views = np.array([n in frame.turned for n in d.names])
    poses, cameras = turn_cameras(
        d.world_from_cam,
        d.cameras,
        d.camera_model,
        d.camera_of_view,
        views,
        -frame.turn,
    )
    device = torch.as_tensor(d.pixel_xy).device
    mask = torch.as_tensor(views, device=device)
    size = torch.as_tensor(d.image_size(), device=device)

    def restore(xy, view):
        # Limit temporary coordinates and image sizes even if every view turns.
        step = 1 << 20
        for points, ids in zip(torch.as_tensor(xy).split(step), view.split(step)):
            take = mask[ids]
            x, y = points[take].T
            w, h = size[ids[take]].T
            points[take] = torch.stack(_turn_xy(x, y, w, h, -frame.turn), 1)
        return xy

    return replace(
        d,
        pixel_rc=d._stored_rc,
        world_from_cam=poses,
        cameras=cameras,
        pixel_xy=restore(d.pixel_xy, torch.as_tensor(d.host_of_pixel, device=device)),
        match_uv=restore(d.match_uv, d.observation_target(device, dtype=np.int32)),
    )
