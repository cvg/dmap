# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""`DenseInputs`: everything a dense bundle adjustment reads, in original-image pixels.

They are `dsolve.dense.Inputs` with the images' names, the match grid and, for a video
read out row by row, the angular velocities. The structure (the edges, the landmarks'
hosts and the per-view rows) is NumPy on the host. Complete grids can supply
their cells on demand. Landmark and observation floats are NumPy arrays or tensors
(`build_dense_inputs(device=...)`: the same fp64 operations, the same values bit for
bit). Every derived pixel is formed in fp64 from the stored fp32 values, so the solver
rounds once. The certainty is the matcher's fp32 value after the floors, finite and >=
+0.

The layout:
  landmarks   one per valid grid cell (depth > 0) of every view that hosts at least one
              edge, grouped by host in view order, row-major within a host:
              `host_of_pixel`, `pixel_rc` (grid row, col), `pixel_xy` (the cell's centre
              in the host image), `depth0`, `depth_ff` / `depth_conf` (the depth prior's
              target and weight).
  edges       (host, target), sorted by host (stable: a gate's order within a host is
              kept).
  observations  landmark-major: landmark l observes every target of its host's edges, in
                the order `edges` lists them; its rows of `match_uv` (the matched pixel
                in the target image) and `certainty` are [observation_offsets()[l],
                observation_offsets()[l + 1]).

`build_dense_inputs` forms them from the matches and the feed-forward depth on the match
grid (`depth_on_grid`). `RollingShutterWarp` moves the pixels to one readout time.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch
from dsolve.errors import refuse_setting
from dsolve import CameraRows, dense
from dsolve.cameras import MODELS

from dsolve.dense import normalized_pixels, store_values

from .observations import ObservationContract

CONF_CAP = 5.0  # the depth prior's confidence cap after median normalisation
F64 = torch.float64
CHUNK = 1 << 22  # the input build's observations at a time (whole landmarks)
# the least matches converted to pixels at a time (same bits at any): a step takes one
# edge's store cells when more. About 50 MiB of temporaries at any scene size, and few
# Python steps (6,058 at 2^15 took 3.6 s of a 1,024-photo pose build on a GH200)
PIXEL_CHUNK = 1 << 20
BATCH = 1 << 20  # match cells per upload, or one larger host
VIEWS = 64  # the depth maps resampled at a time
_FULL_GRID = object()


def _pixel_chunk(H: int, W: int) -> int:
    """The matches converted to pixels a step on an (H, W) store: one edge's cells,
    at least `PIXEL_CHUNK` (a pose store's 104 x 156 and a dense store's 832 x 1248
    take the chunk, a larger store one edge)."""
    return max(PIXEL_CHUNK, H * W)


@dataclass(frozen=True, eq=False, kw_only=True)
class DenseInputs(dense.Inputs):
    """One scene's inputs (the layout: module docstring). Built by `build_dense_inputs`
    (or `bundle_inputs` from a bundle directory), saved and loaded by
    `save_dense_inputs` / `load_dense_inputs`. Construction checks every array's shape
    and dtype, the edges' order and range and the landmarks' grouping by host."""

    names: tuple  # (V,) image names
    grid_hw: tuple  # (H, W) of the match / depth grid
    pixel_rc: np.ndarray | torch.Tensor  # (L, 2) int64 grid (row, col)
    # (V, 3) float64 rad/s body angular velocity (NaN: unknown), or None
    rs_omega: np.ndarray | None = None

    @property
    def _stored_rc(self):
        return vars(self).get("pixel_rc", _FULL_GRID)

    def __getattr__(self, name):
        # Only a complete grid omits this field. Keep the first explicit read so
        # subsequent readers (including store_rows) see any edits to the array.
        if name != "pixel_rc":
            raise AttributeError(name)
        return vars(self).setdefault(name, self._grid_rows())

    @staticmethod
    def frozen_bytes_per_cell(edges):
        """Budget for one frozen solve at the busiest host's degree. Allow
        640 B per landmark for the grids, landmark state and solve scratch,
        64 per observation for the store, uv, certainty and solver copies."""
        degree = np.bincount(
            np.asarray(edges, dtype=np.int64).reshape(-1, 2)[:, 0]
        ).max(initial=0)
        return 640 + 64 * int(degree)

    def _grid_rows(self):
        grid = _grid(*self.grid_hw, "cpu").numpy()
        return np.tile(grid, (len(self.host_of_pixel) // len(grid), 1))

    def __post_init__(self):
        super().__post_init__()
        V, L = len(self.world_from_cam), len(self.host_of_pixel)
        if len(self.names) != V:
            raise ValueError(f"DenseInputs: {len(self.names)} names of {V} views")
        for name, a, shape, dtype in (
            ("pixel_rc", self.pixel_rc, (L, 2), np.int64),
            ("rs_omega", self.rs_omega, (V, 3), np.float64),
        ):
            if name == "pixel_rc" and a is _FULL_GRID:
                object.__delattr__(self, name)
                continue
            if name == "rs_omega" and a is None:
                continue
            if name == "pixel_rc" and torch.is_tensor(a):
                dtype = torch.int64
            if a.shape != shape or a.dtype != dtype:
                raise ValueError(
                    f"DenseInputs.{name} {a.shape} {a.dtype}: want {shape} {dtype}"
                )
        _check_orientation(
            "DenseInputs.cameras.image_size", self.cameras.image_size, self.grid_hw
        )

    def observation_offsets(self) -> np.ndarray:
        """(L + 1,) int64: landmark l's observations are rows [off[l], off[l + 1]) of
        `match_uv` / `certainty`."""
        return np.concatenate(
            [[0], np.cumsum(self.edges_per_view()[self.host_of_pixel])]
        ).astype(np.int64)

    def observation_target(self, device=None, dtype=np.int64):
        """(O,) `dtype` (int64, or int32) the target view of every observation row: a
        host's edges' targets once per landmark it hosts (numpy; on `device`, a torch
        tensor built there)."""
        n_e, n_l = self.edges_per_view(), self.pixels_per_view()
        e_off, o_off = np.cumsum(n_e) - n_e, np.cumsum(n_e * n_l) - n_e * n_l
        tgt, O = np.ascontiguousarray(self.edges[:, 1]), int(n_e @ n_l)
        if device is None:
            out, tgt = np.empty(O, dtype=dtype), tgt.astype(dtype)
        else:
            td = getattr(torch, np.dtype(dtype).name)
            out, tgt = (
                torch.empty(O, dtype=td, device=device),
                torch.as_tensor(tgt, dtype=td, device=device),
            )
        for v in np.flatnonzero(n_l).tolist():  # one broadcast fill per host view
            e0, ne, o0, nl = int(e_off[v]), int(n_e[v]), int(o_off[v]), int(n_l[v])
            out[o0 : o0 + ne * nl].reshape(nl, ne)[:] = tgt[e0 : e0 + ne]
        return out

    def image_size(self) -> np.ndarray:
        """(V, 2) float64 (width, height) of every view."""
        return self.cameras.image_size[self.camera_of_view]


def _check_orientation(where: str, wh, hw) -> None:
    """Sizes `wh` (n, 2) are (width, height), a grid `hw` (H, W): a ValueError when
    every non-square size's orientation contradicts a non-square grid's, (w - h)(W - H)
    < 0: an (H, W)-ordered size (portrait and landscape mixed pass)."""
    wh = np.asarray(wh, dtype=np.float64).reshape(-1, 2)
    s = (wh[:, 0] - wh[:, 1]) * (float(hw[1]) - float(hw[0]))
    if (s < 0).any() and not (s > 0).any():
        raise ValueError(
            f"{where} {wh[s < 0][0].tolist()} on the (H, W) grid "
            f"{tuple(int(x) for x in hw)}: every "
            "orientation contradicts the grid's; a size is (width, height), COLMAP's "
            "order"
        )


# ---------------------------------------------------------------------------- the build
@torch.no_grad()
def build_dense_inputs(
    *,
    names,
    world_from_cam,
    camera_model: str,
    cameras: CameraRows,
    camera_of_view,
    edges,
    warp,
    certainty,
    depth,
    depth_conf,
    codec_floor: float | None,
    min_certainty: float,
    depth_start: int | None = None,
    edge_filter: set | None = None,
    rs_omega: np.ndarray | None = None,
    device=None,
    store_contract: ObservationContract | None = None,
    observations: bool = True,
) -> DenseInputs:
    """The dense problem's inputs from the matcher's grids and the feed-forward depth.

    edges (E, 2) store order (source, target); warp (E, H, W, 2) target coordinates
    normalised to [-1, 1] on the source grid; certainty (E, H, W) in [0, 1] (arrays,
    memory maps or tensors); depth / depth_conf (V, H, W) the feed-forward depth and
    confidence already on the grid (`depth_on_grid`). With `depth_start` these are
    consecutive views starting at that index. codec_floor: a certainty below it
    zeroes the cell's certainty and warp (None: off); min_certainty: a certainty not
    above it becomes +0; store_contract: the floors the matches have already passed,
    which must be these two, and are then not applied again. A match the build reads
    that is not finite, or a certainty it reads that is not finite or above 1, is
    refused by name with their count (`refuse_setting`). edge_filter: the
    {(source, target)} kept (None: every edge). device: where the landmarks' and the
    observations' float arrays are formed and held (torch tensors there); None: NumPy
    (formed on the CPU). observations=False: no observation rows (match_uv and
    certainty None), the store neither read nor moved; `store_rows` forms them a
    source view at a time, from the store where it lies."""
    asked = ObservationContract(codec_floor, min_certainty)
    if store_contract not in (None, asked):
        raise ValueError(f"the matches were stored under {store_contract}, not {asked}")
    names = tuple(str(n) for n in names)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    V, E = len(names), len(edges)
    H, W = map(int, depth.shape[1:3])  # (the match grid: the depth maps')
    px = _pixel_chunk(H, W)
    start = 0 if depth_start is None else depth_start
    count = V if depth_start is None else len(depth)
    if start < 0 or start + count > V:
        raise ValueError("depth block outside the camera table")
    dense.validate_match_shapes(warp, certainty, (H, W), E)
    for name, a, shape in (
        ("depth", depth, (count, H, W)),
        ("depth_conf", depth_conf, (count, H, W)),
    ):
        if tuple(a.shape) != shape:
            raise ValueError(f"{name} {tuple(a.shape)}: want {shape}")
    if E and (
        edges.min() < 0 or edges.max() >= V or (edges[:, 0] == edges[:, 1]).any()
    ):
        raise ValueError("edges: view index out of range or a self-edge")
    camera_of_view = np.asarray(camera_of_view, dtype=np.int64)
    cameras = CameraRows(
        np.asarray(cameras.params, dtype=np.float64),
        np.asarray(cameras.image_size, np.float64),
    )
    rows = _kept(edges, edge_filter)
    kept = edges[rows]
    dev = torch.device("cpu" if device is None else device)
    n = np.bincount(kept[:, 0], minlength=V)  # the kept edges per view
    index = torch.int32 if E * H * W < 2**31 else torch.int64  # (store cells)

    def on(a, dtype=None, memory_format=torch.preserve_format):
        t = a if torch.is_tensor(a) else torch.from_numpy(np.asarray(a))
        return t.to(device=dev, dtype=dtype, memory_format=memory_format)

    depth = on(depth, F64)
    conf = normalised_confidence(on(depth_conf, F64), depth)
    # the landmarks: the valid cells (depth > 0) of every host, hosts in view order,
    # row-major; the observations landmark-major. Formed a batch of hosts at a time
    # (consecutive hosts of at most CHUNK observations, or one host in runs of whole
    # landmarks), into the outputs: the build's transients are a run's, not the store's
    hosts = np.unique(kept[:, 0])
    if len(hosts) and (hosts[0] < start or hosts[-1] >= start + count):
        raise ValueError("source outside the depth block")
    valid = depth[on(hosts - start)] > 0
    per_host = valid.sum((1, 2)).cpu().numpy()
    obs = per_host * n[hosts]  # each host's observations
    L, O = int(per_host.sum()), int(obs.sum())
    size = on(cameras.image_size[camera_of_view])  # (V, 2) (width, height)
    grid = on(np.array([W, H], np.float64))
    # each view's kept edges and first kept edge (a row of `kept`), each kept edge's
    # store row and its target's (width, height) as a (2, E) operand (CUDA gathers
    # (V, 2) fp64 rows ten times slower)
    n_d, first_d, hosts_d = on(n).to(index), on(np.cumsum(n) - n).to(index), on(hosts)
    rows_d = on(rows).to(index)
    wh_e = size.T.contiguous().index_select(1, on(kept[:, 1]))
    complete = L and np.all(per_host == H * W)
    rc = None if complete else torch.empty((L, 2), dtype=torch.int64, device="cpu")
    mesh = None
    pixel_xy = torch.empty((L, 2), dtype=F64, device=dev)
    formed = O if observations else 0  # (the rows formed here)
    uv = torch.empty((formed, 2), dtype=F64, device=dev)
    d_l, d_c = (torch.empty(L, dtype=F64, device=dev) for _ in range(2))
    cert = torch.empty(formed, dtype=torch.float32, device=dev)
    dw = dq = None
    # the matches it reads that are not finite, the certainties it reads not finite or
    # above 1: counted on the build's device, refused after the last batch
    bad = torch.zeros(2, dtype=torch.int64, device=dev)
    l0, o0, k1 = 0, 0, 0
    while k1 < len(hosts):
        k0, k1, m = k1, k1 + 1, int(obs[k1])  # the batch hosts[k0:k1], m observations
        while k1 < len(hosts) and m + obs[k1] <= CHUNK:
            k1, m = k1 + 1, m + int(obs[k1])
        l1 = l0 + int(per_host[k0:k1].sum())
        if not observations and L and np.all(per_host[k0:k1] == H * W):
            if mesh is None:
                mesh = _grid(H, W, dev)
                centres = _centres(mesh[:, 1], mesh[:, 0], grid)
            h = hosts_d[k0:k1]
            if rc is not None:
                rc[l0:l1].view(-1, H * W, 2).copy_(mesh.cpu())
            pixel_xy[l0:l1].view(-1, H * W, 2).copy_(centres * size[h, None])
            d_l[l0:l1] = depth[h - start].reshape(-1)
            d_c[l0:l1] = conf[h - start].reshape(-1)
            l0 = l1
            continue
        kk, r, c = torch.nonzero(valid[k0:k1], as_tuple=True)
        h = hosts_d[k0:k1][kk]
        if rc is not None:
            rc[l0:l1].copy_(torch.stack([r, c], -1))
        pixel_xy[l0:l1] = _centres(c, r, grid) * size[h]
        block = h - start
        d_l[l0:l1], d_c[l0:l1] = depth[block, r, c], conf[block, r, c]
        ne, cells, nv = n_d[h], (r * W + c).to(index), int(n[hosts[k0]])
        # runs of whole landmarks: the batch at once, a host over CHUNK in parts
        step = max(1, l1 - l0 if m <= CHUNK else CHUNK // nv)
        for a in range(0, l1 - l0 if observations else 0, step):
            e = ne[a : a + step]
            o1 = o0 + (m if m <= CHUNK else len(e) * nv)
            lm = torch.repeat_interleave(e, output_size=o1 - o0)  # their landmark
            # each observation's kept edge and store cell: landmark l of host v observes
            # v's kept edges first[v] .. first[v] + n[v] - 1 in order
            edge = (first_d[h[a : a + step]] - (torch.cumsum(e, 0) - e)).to(index)
            edge = edge.index_select(0, lm)
            edge += torch.arange(o1 - o0, dtype=index, device=dev)
            cell = rows_d.index_select(0, edge).mul_(H * W)
            cell += cells[a : a + step].index_select(0, lm)
            if dw is None:  # the store, moved once, contiguous
                dw = on(warp, memory_format=torch.contiguous_format).reshape(-1, 2)
                dq = on(certainty, memory_format=torch.contiguous_format).reshape(-1)
            for b in range(0, len(cell), px):
                at = cell[b : b + px]
                u = dw.index_select(0, at).to(torch.float32)
                q = dq.index_select(0, at).to(torch.float32)[:, None]
                bad[0] += (~torch.isfinite(u)).any(1).sum()
                bad[1] += (~(torch.isfinite(q) & (q <= 1))).sum()
                if store_contract is None:
                    u, q = store_values(u, q, codec_floor, min_certainty, False)
                target = wh_e.index_select(1, edge[b : b + px]).T
                uv[o0 + b : o0 + b + len(at)] = normalized_pixels(u, target)
                cert[o0 + b : o0 + b + len(at)] = q[:, 0]
            o0 = o1
            del e, lm, edge, cell, at, u, q, target
        l0 = l1
        del kk, r, c, h, ne, cells
    _refuse_read(*bad.tolist(), O)
    # only the final arrays survive: the scratch goes before the depth's second copy
    del depth, conf, valid, size, grid, n_d, first_d, hosts_d, rows_d, wh_e, dw, dq
    out = (lambda t: t.cpu().numpy()) if device is None else (lambda t: t)
    return DenseInputs(
        names=names,
        world_from_cam=np.asarray(world_from_cam, dtype=np.float64).reshape(V, 12),
        camera_model=camera_model,
        cameras=cameras,
        camera_of_view=camera_of_view,
        # the prior's target is the initial depth: every view's log-scale starts at 0
        log_scale0=np.zeros(V),
        grid_hw=(H, W),
        host_of_pixel=(
            np.repeat(hosts, per_host)
            if observations
            else DenseInputs._host_runs(hosts, per_host)
        ),
        pixel_rc=_FULL_GRID if complete else rc.numpy(),
        pixel_xy=out(pixel_xy),
        depth0=out(d_l),
        depth_ff=out(d_l.clone()),
        depth_conf=out(d_c),
        edges=kept,
        match_uv=out(uv) if observations else None,
        certainty=out(cert) if observations else None,
        rs_omega=None if rs_omega is None else np.asarray(rs_omega, dtype=np.float64),
    )


def _grid(h, w, device):
    y, x = torch.arange(h, device=device), torch.arange(w, device=device)
    return torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).reshape(-1, 2)


def _centres(c, r, grid):
    # Divide by a tensor. CUDA divides by a host scalar using its reciprocal.
    return (torch.stack([c, r], -1).to(F64) + 0.5) / grid


def _refuse_read(n_warp: int, n_cert: int, O: int) -> None:
    """The build's refusal of the matches it read (`O`): `n_warp` not finite,
    `n_cert` certainties not finite or above 1."""
    if n_warp:
        raise refuse_setting(
            "build_dense_inputs.warp",
            f"{n_warp} of the {O} matches the build reads not finite",
            "a finite target coordinate for every match the build reads",
            "repair the matches (the matcher's warp)",
        )
    if n_cert:
        raise refuse_setting(
            "build_dense_inputs.certainty",
            f"{n_cert} of the {O} certainties the build reads outside its range",
            "a finite certainty of at most 1 (one at or below the floor becomes +0)",
            "repair the matches' certainty",
        )


def _kept(edges, edge_filter) -> np.ndarray:
    """The store rows of the kept edges (`edge_filter`'s, None: every edge), by
    source, stable: the gate's ranking within a source survives."""
    rows = np.argsort(edges[:, 0], kind="stable")
    if edge_filter is not None:
        rows = rows[[(int(edges[r, 0]), int(edges[r, 1])) in edge_filter for r in rows]]
    return rows


def store_rows(
    d: DenseInputs,
    warp,
    certainty,
    edges,
    *,
    codec_floor: float | None,
    min_certainty: float,
    edge_filter: set | None = None,
    store_contract: ObservationContract | None = None,
    device="cuda",
):
    """The observation rows of `d`, `build_dense_inputs(..., observations=False)` of
    this match store (`build_dense_inputs`'s arguments of the same names), formed on
    `device` a source view at a time from the store where it lies (arrays, memory maps
    or tensors): an iterator of (view, match_uv (k, 2) fp64, certainty (k,) fp32) in
    view order, k the view's kept edges times its landmarks (views with none left
    out), each bit for bit the build's rows of that view. Neighboring full grids
    can share one bounded upload. Invalid matches and certainties are refused as
    in the build, after the last view."""
    asked = ObservationContract(codec_floor, min_certainty)
    if store_contract not in (None, asked):
        raise ValueError(f"the matches were stored under {store_contract}, not {asked}")
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    dense.validate_match_shapes(warp, certainty, d.grid_hw, len(edges))
    rows = _kept(edges, edge_filter)
    if not np.array_equal(edges[rows], d.edges):
        raise ValueError("store_rows: the store's kept edges are not d's")
    dev = torch.device(device)
    n, per = d.edges_per_view(), d.pixels_per_view()
    first, lm = np.cumsum(n) - n, np.cumsum(per) - per
    # each kept edge's target (width, height), as the build's (V, 2) fp64 rows
    size = np.asarray(d.cameras.image_size, np.float64)[np.asarray(d.camera_of_view)]
    size = torch.from_numpy(size[d.edges[:, 1]]).to(dev)

    # The iterator outlives the declaration. Keep only the grid it reads.
    (h, w), cells_rc = d.grid_hw, d._stored_rc

    def batches():
        bad, O = torch.zeros(2, dtype=torch.int64, device=dev), 0
        rc = cells_rc
        if isinstance(rc, np.ndarray) and min(rc.strides) < 0:
            rc = rc.copy()
        if rc is not _FULL_GRID:
            rc = torch.as_tensor(rc)
        full = rc is _FULL_GRID or (
            len(rc)
            and np.all(per[per > 0] == h * w)
            and torch.equal(
                rc.reshape(-1, h * w, 2),
                _grid(h, w, rc.device).expand(len(rc) // (h * w), -1, -1),
            )
        )
        upload = _Upload(dev)
        v = 0
        while v < len(per):
            ne, nl = int(n[v]), int(per[v])
            if not nl:
                v += 1
                continue
            end = v + 1
            limit = min(len(per), v + BATCH // (nl * ne))
            while full and end < limit and per[end] == nl and n[end] == ne:
                end += 1
            count = (end - v) * ne
            e0, l0 = int(first[v]), int(lm[v])
            edges = slice(e0, e0 + count)
            at = _selection(rows[edges])
            cells = None if full else rc[l0 : l0 + nl].to(dev)

            def read(x):
                t = upload(torch.as_tensor(x[at]))
                if cells is not None:
                    t = t[:, cells[:, 0], cells[:, 1]]
                return t.reshape(count, nl, -1).float()

            u, q = read(warp), read(certainty)
            bad[0] += (~torch.isfinite(u)).any(-1).sum()
            bad[1] += (~(torch.isfinite(q) & (q <= 1))).sum()
            if store_contract is None:
                u, q = store_values(u, q, codec_floor, min_certainty, False)
            O += count * nl
            uv = normalized_pixels(u, size[edges, None])
            u = uv.reshape(end - v, ne, nl, 2).transpose(1, 2)
            q = q.reshape(end - v, ne, nl).transpose(1, 2)
            yield range(v, end), u, q
            del uv, u, q
            v = end
        _refuse_read(*bad.tolist(), O)

    return StoreRows(batches())


class StoreRows:
    """One pass through strided (view, landmark, edge) blocks. Ordinary iteration
    flattens each view in logical order. A source loader can take the blocks."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.by_view = (
            (v, u.reshape(-1, 2), c.reshape(-1))
            for hosts, uv, q in blocks
            for v, u, c in zip(hosts, uv, q, strict=True)
        )

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.by_view)

    def close(self):
        self.by_view.close()
        self.blocks.close()


# ------------------------------------------------------------------------ serialisation
_ARRAYS = (
    "world_from_cam",
    "camera_of_view",
    "log_scale0",
    "host_of_pixel",
    "pixel_rc",
    "pixel_xy",
    "depth0",
    "depth_ff",
    "depth_conf",
    "edges",
    "match_uv",
    "certainty",
)
FORMAT = "dmap.DenseInputs/1"
#: the observation arrays a source loads (`dense.Inputs` given None): their row shape
#: and dtype, which a file holds as an absent array
DEFERRED = {
    "match_uv": ((2,), np.dtype(np.float64)),
    "certainty": ((), np.dtype(np.float32)),
}


def _model(model):
    """The `CameraModel` `model` is, or names (a built-in model's name)."""
    return MODELS[model] if isinstance(model, str) else model


def save_dense_inputs(d: DenseInputs, path) -> None:
    """`d` as one uncompressed .npz (every array as stored, a tensor copied to NumPy;
    `load_dense_inputs` reads it back bit for bit, pickle off). An array left out
    (None) and an observation array a source loads are written as absent, by name, and
    the camera model by its built-in name. Refused by name before anything is written:
    a `CameraModel` that is not built in, and a value that is not an array."""
    model = _model(d.camera_model)
    if MODELS.get(model.name) != model:
        raise refuse_setting(
            "save_dense_inputs camera_model",
            repr(model.name),
            "the file names a built-in model",
            f"use one of {sorted(MODELS)}, or keep the inputs in memory",
        )
    arrays, absent = {}, []
    for k in _ARRAYS:
        if k == "pixel_rc" and d._stored_rc is _FULL_GRID:
            arrays[k] = d._grid_rows()
            continue
        a = getattr(d, k)
        if torch.is_tensor(a):
            a = a.cpu().numpy()
        if isinstance(a, np.ndarray) and a.dtype != object:
            arrays[k] = a
        elif a is None or _deferred(k, a):
            absent.append(k)
        else:
            raise refuse_setting(
                f"save_dense_inputs DenseInputs.{k}",
                type(a).__name__,
                "the file holds arrays, None, and the observation rows a source "
                "loads at their default dtypes",
                "give an array, or keep the inputs in memory",
            )
    if d.rs_omega is not None:
        arrays["rs_omega"] = d.rs_omega
    np.savez(
        path,
        format=np.array(FORMAT),
        names=np.array(d.names),
        camera_model=np.array(model.name),
        camera_params=d.cameras.params,
        camera_image_size=d.cameras.image_size,
        grid_hw=np.array(d.grid_hw, dtype=np.int64),
        absent=np.array(json.dumps(absent)),
        **arrays,
    )


def _deferred(k: str, a) -> bool:
    """Whether `a` is the observation rows a source loads that `dense.Inputs` makes of
    None for `k` (`DEFERRED`)."""
    if k not in DEFERRED or not hasattr(a, "shape") or not hasattr(a, "dtype"):
        return False
    try:
        kind = np.dtype(str(a.dtype).removeprefix("torch."))
    except TypeError:
        return False
    return (tuple(a.shape), kind) == DEFERRED[k]


def load_dense_inputs(path) -> DenseInputs:
    """The `DenseInputs` that `save_dense_inputs` wrote to `path`, bit for bit, as NumPy
    arrays, an absent one None (a ValueError for a file of another format)."""
    z = np.load(path)
    if str(z["format"]) != FORMAT:
        raise ValueError(f"{path}: format {str(z['format'])!r}, want {FORMAT!r}")
    absent = set(json.loads(str(z["absent"]))) if "absent" in z else set()
    return DenseInputs(
        names=tuple(str(n) for n in z["names"]),
        camera_model=str(z["camera_model"]),
        cameras=CameraRows(z["camera_params"], z["camera_image_size"]),
        grid_hw=tuple(int(x) for x in z["grid_hw"]),
        rs_omega=z["rs_omega"] if "rs_omega" in z else None,
        **{k: None if k in absent else z[k] for k in _ARRAYS},
    )


# --------------------------------------------------------------- the feed-forward depth
def depth_on_grid(
    names,
    maps,
    conf,
    map_names,
    image_size_wh,
    crop_ltwh,
    hw,
    device=None,
    *,
    views=slice(None),
    scene=None,
) -> tuple:
    """(depth, conf) (len(names[views]), H, W) torch fp64 on `device` (None: the CPU),
    on the match grid `hw`, from the feed-forward maps (N, Hd, Wd) matched to the
    scene's `names` by `match_names` (the full name, else a unique basename: the
    match is over every name, so a clash is refused whatever the block). Only the
    block `views` of consecutive names (`view_block`) is resampled. Each map covers
    its image's crop (left, top, width, height) of `image_size_wh`; bilinear
    resampling at the grid cells' centres (`_taps`). Invalid cells (non-finite or
    <= 0) take the image's median valid depth (the lower median); their confidence is
    0, as is a non-finite or non-positive confidence. A view without a map takes the
    median of the scene's map medians, confidence 0. `scene` (`scene_depth`): the
    match and that median as one solve computed them from these maps; None: computed
    here, from the maps as they are now."""
    h, w = (int(x) for x in hw)
    dev = torch.device("cpu" if device is None else device)
    if scene is None:
        rows = match_names(names, map_names, "depth_on_grid: the maps' names")
    elif len(scene.rows) != len(names):
        raise ValueError(
            f"depth_on_grid: a scene of {len(scene.rows)} views, not {len(names)}"
        )
    else:
        rows = scene.rows
    block = view_block(views, len(names))
    of = rows[block]
    depth = torch.empty((len(of), h, w), dtype=F64, device=dev)
    cout = torch.zeros_like(depth)
    medians = []
    for batch, sample in _resampled(of, maps, image_size_wh, crop_ltwh, hw, dev):
        z, cz = sample(maps), sample(conf)
        ok = torch.isfinite(z) & (z > 0)
        median, some = lower_medians(z, ok)
        fill = ~ok & some[:, None, None]
        depth[batch] = torch.where(fill, median[:, None, None], z)
        medians.append(median[some].cpu().numpy())
        cout[batch] = torch.where(ok & torch.isfinite(cz) & (cz > 0), cz, 0.0)
    missing = np.flatnonzero(of < 0)
    if missing.size:
        if scene is not None:
            fill = scene.missing
        elif len(of) == len(names):
            fill = _median_of(medians)
        else:
            fill = _missing_depth(rows, maps, image_size_wh, crop_ltwh, hw, dev)
        depth[missing] = fill
    return depth, cout


def view_block(views: slice, n: int) -> slice:
    """`views`, a slice of `n` views, as slice(start, stop) with 0 <= start <= stop
    <= n. Refused (ValueError) with a step other than 1: a depth block is consecutive
    views."""
    start, stop, step = views.indices(n)
    if step != 1:
        raise ValueError(f"depth views {views}: a block of consecutive views (step 1)")
    return slice(start, max(start, stop))


@dataclass(frozen=True)
class SceneDepth:
    """The scene-wide part of `depth_on_grid` for one solve: each name's map row
    (`match_names`, -1 for none) and the depth of a view without a map (None when
    every view has one). It holds what the maps were when `scene_depth` read them."""

    rows: np.ndarray
    missing: float | None


def scene_depth(
    names, maps, map_names, image_size_wh, crop_ltwh, hw, device=None
) -> SceneDepth:
    """The names matched to the maps once (`match_names`) and, when a name has no
    map, the depth `depth_on_grid` gives it: the median of the scene's maps' medians
    on the grid (each the lower median of its valid cells), 1.0 without one, computed
    in bounded batches over the whole scene, so every block of views takes the same."""
    rows = match_names(names, map_names, "depth_on_grid: the maps' names")
    if (rows >= 0).all():
        return SceneDepth(rows, None)
    dev = torch.device("cpu" if device is None else device)
    return SceneDepth(
        rows, _missing_depth(rows, maps, image_size_wh, crop_ltwh, hw, dev)
    )


def _missing_depth(rows, maps, image_size_wh, crop_ltwh, hw, dev) -> float:
    """The median of the maps' medians of the views of `rows` with a map."""
    medians = []
    for _, sample in _resampled(rows, maps, image_size_wh, crop_ltwh, hw, dev):
        z = sample(maps)
        median, some = lower_medians(z, torch.isfinite(z) & (z > 0))
        medians.append(median[some].cpu().numpy())
    return _median_of(medians)


def _median_of(medians: list) -> float:
    """The median of the maps' medians (arrays), 1.0 without one."""
    of_all = np.concatenate([np.zeros(0), *medians])
    return float(np.median(of_all)) if of_all.size else 1.0


def _selection(rows):
    if np.all(np.diff(rows) == 1):
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return rows


class _Upload:
    """Overlap CPU packing with CUDA work. Two pairs of pinned buffers, each
    recycled only after its copy completes. Larger inputs transfer as given."""

    def __init__(self, device):
        self.device = device
        self.slots = [None] * 4

    def __call__(self, x):
        if self.device.type != "cuda" or not x.is_cpu or x.nbytes > 16 << 20:
            return x.to(self.device)
        slot = self.slots.pop(0)
        if slot is not None:
            buf, done = slot
            done.synchronize()
        if slot is None or buf.dtype != x.dtype or buf.numel() < x.numel():
            buf = torch.empty(x.numel(), dtype=x.dtype, pin_memory=True)
            done = torch.cuda.Event()
        host = buf[: x.numel()].view(x.shape).copy_(x.detach())
        result = host.to(self.device, non_blocking=True)
        done.record(torch.cuda.current_stream(self.device))
        self.slots.append((buf, done))
        return result


def _resampled(of, maps, image_size_wh, crop_ltwh, hw, dev):
    """For each bounded batch (`VIEWS`) of the views with a map (`of` >= 0, their
    rows of the maps): (the views' positions in `of`, sample), sample(m) the batch's
    maps of m (N, Hd, Wd) resampled bilinearly on the grid `hw`, fp64 on `dev`."""
    _check_orientation("depth_on_grid: image_size_wh", image_size_wh, hw)
    _check_orientation(
        "depth_on_grid: a crop's (width, height)",
        np.asarray(crop_ltwh)[:, 2:],
        maps.shape[1:],
    )
    h, w = (int(x) for x in hw)
    Hd, Wd = (int(x) for x in maps.shape[1:])
    have = np.flatnonzero(of >= 0)
    upload = _Upload(dev)
    # a bounded batch of maps: no full-resolution map survives its batch
    for first in range(0, len(have), VIEWS):
        batch = have[first : first + VIEWS]
        k = of[batch]
        wh = np.asarray(image_size_wh, np.int64)[k]
        crop = np.asarray(crop_ltwh, np.int64)[k]
        whole = (
            (crop[:, 0] == 0)
            & (crop[:, 1] == 0)
            & (crop[:, 2] == wh[:, 0])
            & (crop[:, 3] == wh[:, 1])
        )[:, None]
        x0, x1, fx = (
            torch.as_tensor(a, device=dev)[:, None, :]
            for a in _taps(w, Wd, wh[:, 0], crop[:, 0], crop[:, 2], whole)
        )
        y0, y1, fy = (
            torch.as_tensor(a, device=dev)[:, :, None]
            for a in _taps(h, Hd, wh[:, 1], crop[:, 1], crop[:, 3], whole)
        )
        v = torch.arange(len(k), device=dev)[:, None, None]

        def sample(m):
            reverse = isinstance(m, np.ndarray) and min(m.strides) < 0
            m = torch.as_tensor(m[k if reverse else _selection(k)])
            ry, rx = Hd // h, Wd // w
            if (
                dev.type == "cuda"
                and m.is_cpu
                and whole.all()
                and min(ry, rx) >= 2
                and Hd == ry * h
                and Wd == rx * w
            ):
                # Whole integer downsampling. Pack only the two taps on each
                # axis and keep the original fractions and interpolation order.
                m = m[:, (ry - 1) // 2 :, (rx - 1) // 2 :]
                taps = upload(m.unfold(1, 2, ry).unfold(2, 2, rx))
                a, b, c, d = taps.flatten(3).unbind(3)
            else:
                m = m.to(dev)
                a, b, c, d = m[v, y0, x0], m[v, y0, x1], m[v, y1, x0], m[v, y1, x1]
            top = _lerp(a.double(), b.double(), fx)
            bottom = _lerp(c.double(), d.double(), fx)
            return _lerp(top, bottom, fy)

        yield batch, sample


def _lerp(a, b, f):
    """(1 - f) a + f b, a tap of weight exactly 0 left out (0 * NaN is NaN)."""
    return torch.where(f == 1, 0.0, (1 - f) * a) + torch.where(f == 0, 0.0, f * b)


def match_names(names, table, what: str) -> np.ndarray:
    """(len(names),) int64: the row of `table` (image names) that each of `names`
    matches, -1 for none. A name matches the entry of the same full name; without one,
    the entry of the same basename when exactly one entry and no other name has that
    basename. Refused (ValueError, naming the clash) when a full name is in the table
    twice or a basename match is ambiguous: `left/a.png` and `right/a.png` never share
    `a.png`'s data."""
    names, table = [str(n) for n in names], [str(t) for t in table]
    full, base = {}, {}
    for k, t in enumerate(table):
        full.setdefault(t, []).append(k)
        base.setdefault(os.path.basename(t), []).append(k)
    named = Counter(os.path.basename(n) for n in names)
    of, clash = [], []
    for n in names:
        b = os.path.basename(n)
        rows = full[n] if n in full else base.get(b, [])
        if len(rows) > 1 or (n not in full and rows and named[b] > 1):
            clash.append(
                f"{n!r} -> {[table[k] for k in rows]}"
                + (
                    ""
                    if len(rows) > 1
                    else f" (basename {b!r}, which {named[b]} names have)"
                )
            )
        of.append(rows[0] if len(rows) == 1 else -1)
    if clash:
        raise ValueError(
            f"{what}: ambiguous name match: {'; '.join(clash)}; key the table by the "
            "full image names"
        )
    return np.array(of, dtype=np.int64)


def _taps(n: int, nd: int, size, left, crop, whole) -> tuple:
    """Per view (rows), the bilinear taps (i0, i1, frac) of n grid cells on a map axis
    of nd pixels (align_corners=False, edge-clamped). A view whose map covers its whole
    image (`whole`): torch's interpolate, the source coordinate max((g + 0.5) * nd / n -
    0.5, 0) (exact at an integer ratio: a cell lands on a map pixel, weight 1, and an
    invalid neighbour, NaN too, never leaks into it: `depth_on_grid` leaves a tap of
    weight 0 out); else the cell's image pixel p = (g + 0.5) / n * size - 0.5 is placed
    in the crop as (p - left) / crop * nd - 0.5 (torch's grid_sample, border
    padding)."""
    g = np.arange(n, dtype=np.float64)[None, :]
    size, left, crop = (
        np.asarray(a, dtype=np.int64)[:, None] for a in (size, left, crop)
    )
    # the branch a view does not take may divide by 0
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(
            whole,
            (g + 0.5) * (nd / n) - 0.5,
            ((g + 0.5) / n * size - 0.5 - left) / crop * nd - 0.5,
        )
    x = np.clip(x, 0, nd - 1)
    i0 = np.floor(x).astype(np.int64)
    return i0, np.minimum(i0 + 1, nd - 1), x - i0


def lower_medians(x: torch.Tensor, ok: torch.Tensor) -> tuple:
    """(median, has) per row of x (n, ...): the element of rank (m - 1) // 2 of the
    row's m cells where `ok`, sorted (torch.median's lower median; 1.0 for a row without
    one), and whether the row has one."""
    m = ok.reshape(len(x), -1).sum(1)
    if bool(ok.all()):
        return x.reshape(len(x), -1).median(1).values, m > 0
    s = torch.sort(torch.where(ok, x, torch.inf).reshape(len(x), -1), 1).values
    med = s.gather(1, ((m - 1).clamp(min=0) // 2)[:, None])[:, 0]
    return torch.where(m > 0, med, 1.0), m > 0


def normalised_confidence(conf: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Each view's positive finite confidence divided by its lower median, clamped
    to [0, CONF_CAP], zero where confidence or depth is invalid."""
    ok = torch.isfinite(conf) & (conf > 0)
    med = lower_medians(conf, ok)[0].clamp(min=1e-6)[:, None, None]
    cn = torch.clamp(conf / med, 0.0, CONF_CAP)
    return torch.where(ok & torch.isfinite(depth) & (depth > 0), cn, 0.0)


# ---------------------------------------------------------------------- rolling shutter
def omega_table(names, omega_names, omega) -> np.ndarray:
    """(V, 3) float64 angular velocity per view, matched by `match_names` (the full
    name, else a unique basename); NaN rows for views the table lacks."""
    of = match_names(names, omega_names, "omega_table: the angular velocities' names")
    out = np.full((len(of), 3), np.nan)
    have = of >= 0
    out[have] = np.asarray(omega, dtype=np.float64).reshape(-1, 3)[of[have]]
    return out


def rolling_shutter_warp(p, fx, fy, cx, cy, height, omega, tau: float):
    """Pixels p (N, 2) of a rolling-shutter image moved to the mid-row exposure: the row
    y was exposed at (y / height - 1/2) tau, the camera rotating at omega (N, 3) (body
    frame) meanwhile, so the bearing K^-1 p rotates by exp([omega]x dt) (Rodrigues on
    the bearing) and projects back with the pinhole part of the camera. Translation
    during the readout is ignored. torch fp64 tensors on one device, in and out."""
    b = torch.stack([(p[:, 0] - cx) / fx, (p[:, 1] - cy) / fy, torch.ones_like(fx)], -1)
    dt = (p[:, 1] / height - 0.5) * tau
    r = omega * dt[:, None]
    th = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    k = r / torch.clamp(th, min=1e-300)
    cos, sin = torch.cos(th), torch.sin(th)
    bm = (
        b * cos
        + torch.linalg.cross(k, b, dim=-1) * sin
        + k * (k * b).sum(-1, keepdim=True) * (1 - cos)
    )
    return torch.stack(
        [fx * bm[:, 0] / bm[:, 2] + cx, fy * bm[:, 1] / bm[:, 2] + cy], -1
    )


def pinhole_part(model, params: np.ndarray) -> np.ndarray:
    """(C, 4) (fx, fy, cx, cy) of the cameras' parameter rows, read in the parameter
    order of `model` (a built-in model's name, or a `CameraModel`: the same columns).
    A model without a focal length and a principal point is refused by name: the
    readout correction projects with these alone."""
    m = _model(model)
    names = tuple(m.params)
    want = [k if k in names else "f" for k in ("fx", "fy")] + ["cx", "cy"]
    if missing := [k for k in dict.fromkeys(want) if k not in names]:
        raise refuse_setting(
            "rolling shutter camera model",
            repr(m.name),
            f"its parameters {names} lack {', '.join(missing)}: the readout "
            "correction projects with a focal length (f, or fx and fy) and cx, cy",
            "use such a model, or a preset without a readout time",
        )
    return np.stack([params[:, names.index(k)] for k in want], -1)


def with_rolling_shutter(d: DenseInputs, tau: float) -> DenseInputs:
    """The inputs of readout time `tau` (s): every source pixel (`pixel_xy`) and matched
    pixel (`match_uv`) moved by `rolling_shutter_warp` with its own image's camera,
    height and angular velocity, the raw row its own. tau = 0 is the identity (the
    inputs themselves). On the host (`RollingShutterWarp` on the CPU)."""
    if float(tau) == 0.0:
        return d
    px, uv = RollingShutterWarp(d, "cpu")(tau)
    return replace(d, pixel_rc=d._stored_rc, pixel_xy=px.numpy(), match_uv=uv.numpy())


class RollingShutterWarp:
    """`with_rolling_shutter`'s two arrays for any readout time on `device` (torch), the
    inputs uploaded once: the source pixels and the matched pixels, each with its own
    view, and per view the camera's pinhole part, the image height and the angular
    velocity. `warp(tau)` -> (pixel_xy, match_uv), at tau = 0 the inputs themselves.
    Formed in fp64 CHUNK points at a time, the matched pixels stored in `uv_dtype` (the
    dtype the solver places them at, `Scene.placed_dtype`: a wider candidate is rounded
    there once anyway)."""

    CHUNK = 1 << 20

    def __init__(self, d: DenseInputs, device, uv_dtype=F64):
        if d.rs_omega is None:
            raise ValueError(
                "rolling shutter: the inputs carry no angular velocities (rs_omega)"
            )
        used = np.unique(d.edges.reshape(-1))
        gap = [d.names[v] for v in used if not np.isfinite(d.rs_omega[v]).all()]
        if gap:
            raise KeyError(
                f"rolling shutter: no angular velocity for image {gap[0]} ({len(gap)} "
                "views)"
            )

        def up(a, dtype=F64):  # numpy, or a tensor already on a device
            a = a if torch.is_tensor(a) else np.ascontiguousarray(a)
            return torch.as_tensor(a, dtype=dtype, device=device)

        # per view: fx, fy, cx, cy, height, omega (3)
        pinhole = pinhole_part(d.camera_model, d.cameras.params)[d.camera_of_view]
        self.view = up(np.concatenate([pinhole, d.image_size()[:, 1:2], d.rs_omega], 1))
        self.pixels = (
            (up(d.pixel_xy), up(d.host_of_pixel, torch.int64), F64),
            (up(d.match_uv), d.observation_target(device, np.int32), uv_dtype),
        )

    def __call__(self, tau: float) -> tuple:
        if float(tau) == 0.0:
            return tuple(p for p, _, _ in self.pixels)
        return tuple(self._moved(*p, tau) for p in self.pixels)

    def _moved(self, pixels, view, dtype, tau):
        out = torch.empty((len(view), 2), dtype=dtype, device=pixels.device)
        for i in range(0, len(view), self.CHUNK):
            c = self.view.index_select(0, view[i : i + self.CHUNK])
            p = pixels[i : i + self.CHUNK]
            out[i : i + self.CHUNK] = rolling_shutter_warp(
                p, *c[:, :5].unbind(1), c[:, 5:], tau
            )
        return out
