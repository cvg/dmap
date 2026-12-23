# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The borrowed arrays of a dense star."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dsolve.cameras import CameraModel
from dsolve.cameras.camera import resolve
from dsolve.problem import CameraRows, Rows, arrays as A


def validate_match_shapes(warp, certainty, grid_hw, edge_count):
    """A matcher's (E, H, W, 2) target pixels and (E, H, W) certainty of `edge_count`
    edges on the (H, W) grid `grid_hw`: a ValueError naming the shapes it wants."""
    h, w = grid_hw
    want = (edge_count, h, w, 2), (edge_count, h, w)
    got = tuple(warp.shape), tuple(certainty.shape)
    if got != want:
        first = got[0] == (edge_count, 2, h, w)
        hint = " (channels first: move the axis of size 2 last)" if first else ""
        raise ValueError(
            f"warp {got[0]} / certainty {got[1]}: want {want[0]} / {want[1]}{hint}"
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class Inputs:
    """Original-image pixels. Rows run by landmark, then by outgoing edge
    (`from_maps` puts a matcher's maps in this order). Supply finite matches and
    finite nonnegative certainty. Only shape and dtype are read from either
    observation array. The depth prior's arrays may be left out without a prior
    (`log_scale0` then starts at 0).
    """

    # (V, 12) float64 rotation (row-major, 9) and camera centre (3)
    world_from_cam: np.ndarray
    camera_model: str | CameraModel  # shared by all cameras
    # float64 params (C, P) in model order and image_size (C, 2) in pixels (w, h)
    cameras: CameraRows
    camera_of_view: np.ndarray  # (V,) int64
    # (V,) float64: the depth prior's initial per-view log-scale (None: zeros)
    log_scale0: np.ndarray | None = None
    host_of_pixel: np.ndarray  # (L,) int64, nondecreasing
    pixel_xy: np.ndarray  # (L, 2) float64 host (x, y) in original-image pixels
    depth0: np.ndarray  # (L,) float64 initial depth (> 0)
    # (L,) float64 the depth prior's target (the feed-forward depth)
    depth_ff: np.ndarray | None = None
    # (L,) float64 >= 0, confidence multiplied by Prior.weight
    depth_conf: np.ndarray | None = None
    edges: np.ndarray  # (E, 2) int64 (host, target), sorted by host
    # (O, 2) float64 target (x, y) in original-image pixels. None: by source at load
    match_uv: np.ndarray | None = None
    certainty: np.ndarray | None = (
        None  # (O,) float32 or float64. None: float32 by source
    )

    landmark_fields = ("pixel_xy", "depth0", "depth_ff", "depth_conf")
    device_fields = landmark_fields + ("match_uv", "certainty")

    def __post_init__(self):
        for k, row in (("match_uv", (2,)), ("certainty", ())):  # (loaded by source)
            if getattr(self, k) is None:
                dtype = "float64" if row else "float32"
                object.__setattr__(self, k, Rows(row, dtype))
        validate_topology(self, "dense.Inputs")
        if len(np.unique(self.edges, axis=0)) != len(self.edges):
            raise ValueError("duplicate directed edges")
        validate_observations(self, "dense.Inputs", "match_uv", np.float64)

    @staticmethod
    def _host_runs(hosts, counts):
        """Immutable host IDs for consecutive runs of landmarks."""
        return A.frozen(hosts, lengths=counts)

    @classmethod
    def from_maps(
        cls,
        *,
        edges,
        match_uv,
        certainty,
        pixel_xy,
        depth0,
        depth_ff=None,
        depth_conf=None,
        **views,
    ):
        """The inputs of a matcher's maps, rows in the solver's order: `match_uv`
        (E, H, W, 2) target pixels and `certainty` (E, H, W) of each edge (host,
        target) in any order, `pixel_xy` (H, W, 2) the host pixel of each cell, and
        `depth0`, `depth_ff`, `depth_conf` (V, H, W) maps. Every cell of a view with an
        edge is a landmark. `views` are the other fields (poses and cameras)."""
        edges = np.asarray(edges, np.int64)
        grid_hw = tuple(pixel_xy.shape[:2])
        if edges.ndim != 2 or edges.shape[1:] != (2,) or pixel_xy.shape[2:] != (2,):
            what = f"edges {tuple(edges.shape)} / pixel_xy {tuple(pixel_xy.shape)}"
            raise ValueError(f"{what}: want (E, 2) / (H, W, 2)")
        validate_match_shapes(match_uv, certainty, grid_hw, len(edges))
        for name, maps in (
            ("depth0", depth0),
            ("depth_ff", depth_ff),
            ("depth_conf", depth_conf),
        ):
            if maps is not None and (
                len(maps.shape) != 3 or tuple(maps.shape[1:]) != grid_hw
            ):
                raise ValueError(f"{name} {tuple(maps.shape)}: want (V, *{grid_hw})")
        order = np.argsort(edges[:, 0], kind="stable")
        hosts, first, n = np.unique(
            edges[order, 0], return_index=True, return_counts=True
        )
        grid = np.asarray(pixel_xy, np.float64).reshape(-1, 2)
        cells = np.arange(len(grid))[:, None]  # each cell's matches run by edge
        rows = [
            (order[f : f + k] * len(grid) + cells).ravel() for f, k in zip(first, n)
        ]
        rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)

        def landmarks(maps):
            if maps is None or torch.is_tensor(maps):
                return None if maps is None else maps[hosts].reshape(-1)
            return np.asarray(maps, np.float64)[hosts].reshape(-1)

        return cls(
            edges=edges[order],
            host_of_pixel=np.repeat(hosts, len(grid)),
            pixel_xy=np.tile(grid, (len(hosts), 1)),
            depth0=landmarks(depth0),
            depth_ff=landmarks(depth_ff),
            depth_conf=landmarks(depth_conf),
            match_uv=match_uv.reshape(-1, 2)[rows],
            certainty=certainty.reshape(-1)[rows],
            **views,
        )

    @property
    def n_views(self):
        return _rows(self.world_from_cam, "world_from_cam")

    def pixels_per_view(self) -> np.ndarray:
        """(V,) int64 landmarks hosted by each view (the hosts' runs in `host_of_pixel`,
        grouped in view order)."""
        return np.diff(
            np.searchsorted(self.host_of_pixel, np.arange(self.n_views + 1))
        ).astype(np.int64)

    def edges_per_view(self) -> np.ndarray:
        """(V,) int64 edges each view hosts."""
        return np.bincount(self.edges[:, 0], minlength=self.n_views).astype(np.int64)


def validate_topology(rows, where):
    """Also used before the pipeline has received the observation rows."""
    V = rows.n_views
    E = _rows(rows.edges, "edges")
    L = _rows(rows.host_of_pixel, "host_of_pixel")
    try:
        P = len(resolve(rows.camera_model).params)
    except ValueError as error:
        raise ValueError(
            f"{where}.camera_model {rows.camera_model!r}: {error}"
        ) from error
    if not isinstance(rows.cameras, CameraRows):
        raise TypeError(f"{where}.cameras: a CameraRows(params, image_size)")
    C = _rows(rows.cameras.params, "camera_params")
    arrays = {
        "world_from_cam": rows.world_from_cam,
        "camera_params": rows.cameras.params,
        "camera_image_size": rows.cameras.image_size,
        "camera_of_view": rows.camera_of_view,
        "log_scale0": rows.log_scale0,
        "host_of_pixel": rows.host_of_pixel,
        "pixel_xy": rows.pixel_xy,
        "depth0": rows.depth0,
        "depth_ff": rows.depth_ff,
        "depth_conf": rows.depth_conf,
        "edges": rows.edges,
    }
    want = {
        "world_from_cam": ((V, 12), np.float64),
        "camera_params": ((C, P), np.float64),
        "camera_image_size": ((C, 2), np.float64),
        "camera_of_view": ((V,), np.int64),
        "log_scale0": ((V,), np.float64),
        "host_of_pixel": ((L,), np.int64),
        "pixel_xy": ((L, 2), np.float64),
        "depth0": ((L,), np.float64),
        "depth_ff": ((L,), np.float64),
        "depth_conf": ((L,), np.float64),
        "edges": ((E, 2), np.int64),
    }
    bad = [
        f"{k} {getattr(a, 'shape', None)} {getattr(a, 'dtype', type(a))} (want {s} "
        f"{np.dtype(t)})"
        for k, (s, t) in want.items()
        for a in (arrays[k],)
        if not (a is None and k in OPTIONAL)
        and not _is(a, s, (t,), k in Inputs.landmark_fields)
    ]
    if bad:
        raise ValueError(f"{where}: " + "; ".join(bad))
    if E and (
        rows.edges.min() < 0
        or rows.edges.max() >= V
        or (rows.edges[:, 0] == rows.edges[:, 1]).any()
    ):
        raise ValueError(f"{where}.edges: view index out of range or a self-edge")
    if E and (np.diff(rows.edges[:, 0]) < 0).any():
        raise ValueError(f"{where}.edges: not sorted by host")
    if L and (np.diff(A.runs(rows.host_of_pixel)[1]) < 0).any():
        raise ValueError(f"{where}.host_of_pixel: not grouped by host in view order")
    if L and (rows.host_of_pixel[0] < 0 or rows.host_of_pixel[-1] >= V):
        raise ValueError(f"{where}.host_of_pixel: view index out of range")
    n_e, n_l = rows.edges_per_view(), rows.pixels_per_view()
    if L and (n_e[n_l > 0] == 0).any():
        raise ValueError(f"{where}.host_of_pixel: a landmark's host has no edge")
    if V and (rows.camera_of_view.min() < 0 or rows.camera_of_view.max() >= C):
        raise ValueError(f"{where}.camera_of_view: camera index out of range")
    # Topology alone has no observations. Check every tensor already present
    # before any value reduction, including a complete input's coordinates.
    values = (getattr(rows, k) for k in rows.device_fields)
    if len({a.device for a in values if torch.is_tensor(a)}) > 1:
        raise ValueError(
            f"{where}: tensors on more than one device in {rows.device_fields}"
        )
    conf = (
        torch.zeros(()) if rows.depth_conf is None else torch.as_tensor(rows.depth_conf)
    )
    if not (bool((torch.as_tensor(rows.depth0) > 0).all()) and bool((conf >= 0).all())):
        raise ValueError(
            f"{where}: depth0 must be > 0 and depth_conf >= 0 at every landmark"
        )


#: the depth prior's arrays, which a problem without the prior leaves out
OPTIONAL = ("log_scale0", "depth_ff", "depth_conf")


def validate_observations(rows, where, field, dtype):
    """Check layout without reading any observation."""
    O = int(rows.edges_per_view() @ rows.pixels_per_view())
    for k, a, s, t in (
        (field, getattr(rows, field), (O, 2), (dtype,)),
        ("certainty", rows.certainty, (O,), (np.float32, np.float64)),
    ):
        if not isinstance(a, Rows) and not _is(a, s, t, True):
            raise ValueError(
                f"{where}.{k} {getattr(a, 'shape', None)} "
                f"{getattr(a, 'dtype', None)}: want {s} "
                + " or ".join(np.dtype(x).name for x in t)
            )


def _rows(a, name):
    if not getattr(a, "shape", ()):
        raise ValueError(f"{name} needs an array of rows")
    return a.shape[0]


def _is(a, shape: tuple, dtypes: tuple, tensor: bool) -> bool:
    """`a` is a numpy array of `shape` and one of `dtypes`, or (`tensor`) a torch tensor
    of `shape` and one of them."""
    if isinstance(a, np.ndarray):
        return a.shape == shape and a.dtype in dtypes
    return (
        tensor
        and torch.is_tensor(a)
        and tuple(a.shape) == shape
        and a.dtype in {getattr(torch, np.dtype(t).name) for t in dtypes}
    )
