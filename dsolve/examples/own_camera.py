# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""An own camera model: a lens with one distortion parameter, solved with the poses.

python examples/own_camera.py [--device cuda]
"""

import argparse
from dataclasses import replace

import numpy as np
from dense_ba import FOCAL, HEIGHT, WIDTH, make_scene
from dsolve import Camera, CameraRows, cameras, dense, expr


class DivisionModel(cameras.CameraModel):
    """undistorted = distorted / (1 + k |distorted|^2), in units of the focal length."""

    def project(self, X, theta, eps):
        """Camera-frame point to pixel, and whether the pixel is valid."""
        f, cx, cy, k = theta
        front = expr.gt(X[2], 0.0 if eps is None else eps)
        z = expr.where(front, X[2], 1.0)
        x, y = X[0] / z, X[1] / z
        root = 1.0 - 4.0 * k * (x * x + y * y)
        valid = expr.land(front, expr.gt(root, 1e-6))
        d = 2.0 / (1.0 + expr.sqrt(expr.where(valid, root, 1.0)))
        return [f * d * x + cx, f * d * y + cy], valid

    def unproject(self, uv, theta):
        """Pixel to the ray (x, y, 1), and whether the pixel is valid."""
        f, cx, cy, k = theta
        x, y = (uv[0] - cx) / f, (uv[1] - cy) / f
        u = 1.0 + k * (x * x + y * y)
        valid = expr.gt(u, 1e-6)
        u = expr.where(valid, u, 1.0)
        return [x / u, y / u, 1.0], valid


DIVISION = DivisionModel("DIVISION", ("f", "cx", "cy", "k"))


def distort(inputs, theta):
    """The pinhole scene seen through the lens: each pixel where this camera puts it."""

    def bend(uv):
        x, y = ((uv - [WIDTH / 2, HEIGHT / 2]) / FOCAL).T
        return np.stack(DIVISION.project([x, y, 1.0 + 0.0 * x], theta, None)[0], 1)

    return replace(
        inputs, pixel_xy=bend(inputs.pixel_xy), match_uv=bend(inputs.match_uv)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    true = (FOCAL, WIDTH / 2, HEIGHT / 2, -0.2)
    inputs = distort(make_scene()[0], true)

    # Check the two formulas against each other before solving with them.
    ray, _ = DIVISION.unproject(inputs.pixel_xy.T, true)
    back, _ = DIVISION.project(ray, true, None)
    print("largest round trip error", np.abs(np.stack(back, 1) - inputs.pixel_xy).max())

    start = CameraRows(np.array([[480.0, *true[1:3], 0.0]]), inputs.cameras.image_size)
    inputs = replace(inputs, camera_model=DIVISION, cameras=start)
    options = dense.Options(camera=Camera(DIVISION, free=("f", "k")))
    solution = dense.solve(inputs, options, device=parser.parse_args().device)
    print(solution.summary.brief_report())
    f, _, _, k = solution["camera"][0].tolist()
    print(f"f {f:.2f}, true {FOCAL}. k {k:.4f}, true {true[3]}")
