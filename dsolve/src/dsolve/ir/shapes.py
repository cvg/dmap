# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Sugar: functions that write the IR's declarations for common problem shapes. They
hold no state of their own, so a problem written with them and the same declarations
written by hand, in the same order, are one IR (one structural key).
"""

from __future__ import annotations

from dsolve.geometry import SE3
from dsolve.geometry.transforms import Compose, between, source

from .nodes import as_path


def star(pb, views, lanes, owner, *, edges=None, label: str = "") -> tuple:
    """The dense star over `views`: the edges (each a host and a target view, the
    (E, 2) table `edges`), and the observations, every (edge, lane) whose edge's host is
    the lane's host (`owner`, lanes -> views). Returns (edges, host, target, obs)."""
    e = pb.space(f"{label}edges")
    host, target = (
        pb.map(e, views, table=None if edges is None else edges[:, i], label=label + k)
        for i, k in enumerate(("host", "target"))
    )
    return e, host, target, pb.join(e, lanes, on=(host, owner), label=f"{label}obs")


def tracks(pb, points, images, *, point=None, image=None, label: str = "") -> tuple:
    """Observations of `points` in `images`: each one's point and image (tables
    `point`, `image`). Returns (obs, point, image)."""
    o = pb.space(f"{label}obs")
    pt = pb.map(o, points, table=point, label=f"{label}point")
    return o, pt, pb.map(o, images, table=image, label=f"{label}image")


def images(
    pb, space, frames, sensors=None, *, frame=None, sensor=None, pose="world_from_cam"
):
    """Each row of `space`'s pose (`pose` convention): its frame's row (`frames` read
    along `frame`, None: `space` is the frames' space), after its sensor's (`sensors`
    along `sensor`) when the images are a rig's."""
    inputs = {"frame": frames @ as_path(space if frame is None else frame)}
    if sensors is None:
        expression = between(
            source("frame", frames.type, "cam", "world"), "world", "cam"
        )
    else:
        inputs["sensor"] = sensors @ as_path(sensor)
        expression = Compose(
            between(source("frame", frames.type, "rig", "world"), "world", "rig"),
            between(source("sensor", sensors.type, "cam", "rig"), "rig", "cam"),
        )
    if pose == "cam_from_world":
        expression = between(expression, "cam", "world")
    return pb.derived(space, SE3(pose), expression, inputs)
