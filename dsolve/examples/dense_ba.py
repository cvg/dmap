# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Dense bundle adjustment from arrays of cameras, depth maps and matches.

python examples/dense_ba.py                  # CPU, double precision
python examples/dense_ba.py --device cuda    # generated kernels
"""

import argparse

import numpy as np
from dsolve import CameraRows, dense

FOCAL, WIDTH, HEIGHT = 500.0, 640.0, 480.0


def make_scene(views=6, rows=9, cols=12, seed=0):
    """A made-up scene: its inputs with a wrong start, its true centres and depths."""
    rng = np.random.default_rng(seed)
    v = np.arange(views)
    centre = np.stack([0.3 * v, 0.2 * np.sin(v), 0.1 * np.cos(v) - 0.1], 1)
    c, s, o, i = np.cos(0.05 * v), np.sin(0.05 * v), 0.0 * v, 0.0 * v + 1.0
    rotation = np.stack([c, o, -s, o, i, o, s, o, c], 1).reshape(-1, 3, 3)

    # The same pixel grid in every view, at the centres of its cells.
    cell = np.stack(np.meshgrid(np.arange(cols), np.arange(rows)), -1) + 0.5
    pixel = (cell * [WIDTH / cols, HEIGHT / rows]).reshape(-1, 2)
    n, middle = len(pixel), np.array([WIDTH / 2, HEIGHT / 2])
    depth = 4.0 + np.sin(pixel.sum(1) / 90.0 + v[:, None])  # (V, n)

    # Match each view into the views up to two steps away. Edges sorted by host.
    edges = np.array([(a, b) for a in v for b in v if 0 < abs(a - b) <= 2])
    ray = np.c_[(pixel - middle) / FOCAL, np.ones(n)]
    world = (ray * depth[..., None]) @ rotation.transpose(0, 2, 1) + centre[:, None]
    local = (world[edges[:, 0]] - centre[edges[:, 1], None]) @ rotation[edges[:, 1]]
    match = FOCAL * local[..., :2] / local[..., 2:] + middle  # (E, n, 2)
    match += rng.normal(0.0, 0.3, match.shape)
    inside = ((match > 2.0) & (match < [WIDTH - 2, HEIGHT - 2])).all(-1)  # (E, n)

    start = np.c_[rotation.reshape(views, 9), centre]
    start[1:, 9:] += rng.normal(0.0, 0.03, (views - 1, 3))
    predicted = depth * np.exp(rng.normal(0.0, 0.1, (views, 1)))  # wrong scale
    # One map per edge and one depth map per view, as a matcher and a depth network give
    # them. from_maps puts the rows into the solver's order.
    inputs = dense.Inputs.from_maps(
        world_from_cam=start,
        camera_model="PINHOLE",
        cameras=CameraRows(
            params=np.array([[480.0, 480.0, *middle]]),  # fx, fy, cx, cy
            image_size=np.array([[WIDTH, HEIGHT]]),
        ),
        camera_of_view=np.zeros(views, np.int64),  # all views share camera 0
        edges=edges,
        match_uv=match.reshape(len(edges), rows, cols, 2),  # (E, H, W, 2) pixels
        certainty=inside.reshape(len(edges), rows, cols).astype(np.float64),
        pixel_xy=pixel.reshape(rows, cols, 2),  # the grid's pixels in every view
        depth0=predicted.reshape(views, rows, cols),
        depth_ff=predicted.reshape(views, rows, cols),
        depth_conf=np.full((views, rows, cols), 0.1),
    )
    return inputs, centre, depth.ravel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    inputs, true_centre, true_depth = make_scene()
    solution = dense.solve(inputs, device=parser.parse_args().device)
    print(solution.summary.brief_report())
    centre = solution["pose"][:, 9:].cpu().numpy()
    depth = 1.0 / solution.inverse_depth.cpu().numpy()
    # Matches do not fix the overall scale of a scene, so compare up to one.
    scale = np.linalg.norm(true_centre) / np.linalg.norm(centre)
    print(f"focal length {solution['camera'][0, 0].item():.2f}, true {FOCAL}")
    print(f"largest centre error {np.abs(scale * centre - true_centre).max():.4f}")
    print(f"median depth error {np.median(np.abs(scale * depth - true_depth)):.4f}")
