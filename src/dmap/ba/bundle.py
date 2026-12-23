# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A dense-BA bundle on disk, or its content in memory (`FrontEndOutput`) ->
`DenseInputs`.

A bundle freezes one scene's front-end output, so a BA replays without the feed-forward
model or the matcher:
    bundle.json                 scene, names, the match grid (store_hw), the floors
                                the matches passed (store_contract) or, without
                                them, codec_floor, sha256 of the arrays
    edges.npy / warp.npy / cert.npy     the matches: int64 (E, 2) (source, target), f32
                                        (E, H, W, 2) target coordinates normalised to
                                        [-1, 1], f32 (E, H, W) certainty
    depth.npz                   the feed-forward depth + confidence (float16 (N, Hd,
                                Wd)), names, image_size_wh, crop_ltwh
    init/<scene>/sparse/0/      the initial COLMAP model (+ dist_fit.json: per-image
                                distortion values of a PINHOLE model)
    gates/<scene>.npz           the view graph: the kept (i, j) edges
    rs_omega.npz                per-image angular velocity (names, omega (N, 3) rad/s)
                                for the rolling-shutter presets

`read_front_end_output` loads a bundle as a `FrontEndOutput`; a front end builds one
from its outputs, its grids on a device, without the round trip through the files.
`front_end_inputs` forms the `DenseInputs` of either: `bundle_inputs(b, p)` is
`front_end_inputs(read_front_end_output(b), p)`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsolve import CameraRows
from dsolve.cameras import MODELS

from .colmap import read_sparse_model
from .inputs import (
    DenseInputs,
    build_dense_inputs,
    depth_on_grid,
    match_names,
    omega_table,
    scene_depth,
    store_rows,
    view_block,
)
from .observations import ObservationContract
from .presets import DensePreset
from .presets import preset as named_preset

#: the bundle format `dmap.pipeline.bundle` writes (bundle.json's "version");
#: `read_bundle` also reads version 1
BUNDLE_VERSION = 2


@dataclass(frozen=True)
class Bundle:
    """A bundle directory (`dir`) and its bundle.json (`meta`); `read_bundle` makes
    one."""

    dir: Path
    meta: dict

    @property
    def scene(self) -> str:
        return self.meta["scene"]

    @property
    def names(self) -> tuple:
        return tuple(self.meta["names"])

    @property
    def sparse_dir(self) -> Path:
        return self.dir / "init" / self.scene / "sparse" / "0"

    @property
    def gate_file(self) -> Path:
        return self.dir / "gates" / f"{self.scene}.npz"

    @property
    def omega_file(self) -> Path | None:
        p = self.dir / "rs_omega.npz"
        return p if p.is_file() else None

    def verify(self) -> None:
        """sha256 of the array files against bundle.json (a truncated copy or a
        rewritten bundle fails here)."""
        for f, want in self.meta["sha256"].items():
            if (got := sha256_file(self.dir / f)) != want:
                raise ValueError(
                    f"{self.dir / f}: sha256 {got[:12]} != recorded {want[:12]}"
                )


def sha256_file(path) -> str:
    """The sha256 of the file at `path`."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read_bundle(path) -> Bundle:
    """The bundle in directory `path` (a ValueError when its bundle.json has a version
    this reader does not read: it reads 1 and `BUNDLE_VERSION`). Reading checks no
    array: `Bundle.verify()` checks their sha256."""
    path = Path(path)
    meta = json.loads((path / "bundle.json").read_text())
    if meta.get("version") not in (1, BUNDLE_VERSION):
        raise ValueError(
            f"{path}: bundle version {meta.get('version')} (this reader: "
            f"{BUNDLE_VERSION})"
        )
    return Bundle(path, meta)


@dataclass(frozen=True)
class FrontEndOutput:
    """A bundle's content in memory: one scene's matches, the init depth maps and the
    init model's directory. The matches and the maps are NumPy arrays, memory maps or
    torch tensors on any device (`front_end_inputs` moves each to its device); the
    edges, the gate and the rest are on the host."""

    names: tuple  # (V,) image names, the init model's image order
    store_hw: tuple  # (H, W) the match grid
    # (E, 2) int64 (source, target), any order: the build sorts by source, stably
    edges: Any
    warp: Any  # (E, H, W, 2) target coordinates normalised to [-1, 1]
    # (E, H, W) probability in [0, 1]; the build applies floors without a contract
    certainty: Any
    # (N, Hd, Wd) the feed-forward depth maps (float16 in a bundle) and their confidence
    depth: Any
    depth_conf: Any
    # (N,) the maps' image names; image_size_wh (N, 2), crop_ltwh (N, 4):
    # `depth_on_grid`
    map_names: tuple
    image_size_wh: Any
    crop_ltwh: Any
    sparse_dir: Path  # the init COLMAP model (+ dist_fit.json: `load_cameras`)
    gate: tuple | None  # (i, j) the view graph's edges (None: no view graph)
    # (names, omega (N, 3) float64 rad/s) for the rolling-shutter presets, or None
    rs_omega: tuple | None
    # the store's rule: a certainty below it zeroes the cell (None: off)
    codec_floor: float | None
    # None: raw probabilities. Otherwise the floors they have already passed.
    store_contract: ObservationContract | None = None

    def floor(self) -> float | None:
        """The codec floor of the matches: the one they passed (`store_contract`), or
        the one their raw probabilities take. A `codec_floor` that is not the
        contract's is refused."""
        if self.store_contract is None:
            return self.codec_floor
        if self.codec_floor not in (None, self.store_contract.codec_floor):
            raise ValueError(
                f"FrontEndOutput.codec_floor {self.codec_floor}: the matches passed "
                f"{self.store_contract}, whose codec floor is "
                f"{self.store_contract.codec_floor}"
            )
        return self.store_contract.codec_floor

    def scene_depth(self, device=None):
        """The scene-wide part of the depth input, from the maps as they are now
        (`inputs.scene_depth`): the names matched to the maps and the depth of a
        view without one, for the batches of one solve."""
        return scene_depth(
            self.names,
            self.depth,
            list(self.map_names),
            self.image_size_wh,
            self.crop_ltwh,
            self.store_hw,
            device,
        )


def read_front_end_output(bundle: Bundle) -> FrontEndOutput:
    """The bundle's content as a `FrontEndOutput`: the matches memory-mapped, the gate
    and the angular velocities loaded when the bundle has them."""
    root, gate, omega = bundle.dir, None, None
    if bundle.gate_file.is_file():
        z = np.load(bundle.gate_file)
        gate = (z["i"], z["j"])
    if bundle.omega_file is not None:
        z = np.load(bundle.omega_file)
        omega = (tuple(str(n) for n in z["names"]), z["omega"])
    contract = bundle.meta.get("store_contract")
    if contract is not None:
        contract = ObservationContract(
            contract["codec_floor"], contract["min_certainty"]
        )
    z = np.load(root / "depth.npz")
    return FrontEndOutput(
        names=bundle.names,
        store_hw=tuple(int(x) for x in bundle.meta["store_hw"]),
        edges=np.load(root / "edges.npy"),
        warp=np.load(root / "warp.npy", mmap_mode="c"),
        certainty=np.load(root / "cert.npy", mmap_mode="c"),
        depth=z["depth"],
        depth_conf=z["depth_conf"],
        map_names=tuple(str(n) for n in z["names"]),
        image_size_wh=z["image_size_wh"],
        crop_ltwh=z["crop_ltwh"],
        sparse_dir=bundle.sparse_dir,
        gate=gate,
        rs_omega=omega,
        codec_floor=bundle.meta["codec_floor"],
        store_contract=contract,
    )


def front_end_inputs(
    output: FrontEndOutput,
    preset: DensePreset | str,
    *,
    gate: bool = True,
    solved=None,
    depth_views=slice(None),
    scale=1.0,
    device=None,
    scene=None,
    observations=True,
) -> DenseInputs:
    """The front-end output's `DenseInputs` for `preset` (a `DensePreset` or its name):
    every camera as the preset's `camera_model` (`convert_camera`: the same camera or
    refused, except a pinhole as a fisheye model, which starts at the pinhole's Taylor
    approximation), the matches' certainty floored at its `min_certainty`. `gate`: keep
    only the view graph's edges; `device`: where the landmarks' and the observations'
    float arrays are formed and held (torch tensors there; None: NumPy).
    Solved cameras already use the preset's model and bypass conversion. Their view
    rows (poses, camera of each view) are taken by image name (`_rows_by_name`).
    Solved views beyond the output's are not used here, but a caller's `scale` may
    count them: `run_dense_scene` estimates it from the whole solved table.
    Only `depth_views`, consecutive views (`view_block`), are resampled and multiplied
    by `scale`; a view without a map takes the median of the scene's map medians.
    `scene` (`FrontEndOutput.scene_depth`): the names' match and that median as one
    solve read them, shared by its batches (None: computed for this call).
    `observations=False`: without the observation rows, which `front_end_rows`
    forms a view at a time (`DenseSolver.solve`'s `rows`)."""
    c = output
    p = named_preset(preset) if isinstance(preset, str) else preset
    if solved is None:
        model = read_sparse_model(c.sparse_dir)
        if model.names != c.names:
            raise ValueError(f"{c.sparse_dir}: sparse model and image order differ")
        params = load_cameras(c.sparse_dir, model, p.camera_model)
        cams = CameraRows(params, model.camera_size.astype(np.float64))
        poses, indices = model.world_from_cam(), model.camera_of_view
    else:
        if solved.camera_model != p.camera_model:
            raise ValueError(
                f"solved cameras use {solved.camera_model}, preset {p.name!r} uses "
                f"{p.camera_model}. Pass frozen_preset(solved.camera_model)"
            )
        order = _rows_by_name(solved.names, c.names)
        cams, poses, indices = (
            solved.cameras,
            solved.world_from_cam[order],
            solved.camera_of_view[order],
        )
    block = view_block(depth_views, len(c.names))
    depth, conf = depth_on_grid(
        c.names,
        c.depth,
        c.depth_conf,
        list(c.map_names),
        c.image_size_wh,
        c.crop_ltwh,
        c.store_hw,
        device=device,
        views=block,
        scene=scene,
    )
    edge_filter, omega = _edge_filter(c, gate), None
    if c.rs_omega is not None:
        omega = omega_table(c.names, list(c.rs_omega[0]), c.rs_omega[1])
    return build_dense_inputs(
        names=c.names,
        world_from_cam=poses,
        camera_model=p.camera_model,
        cameras=cams,
        camera_of_view=indices,
        edges=c.edges,
        warp=c.warp,
        certainty=c.certainty,
        depth=depth.mul_(scale),
        depth_start=block.start,
        depth_conf=conf,
        codec_floor=c.floor(),
        min_certainty=p.min_certainty,
        edge_filter=edge_filter,
        rs_omega=omega,
        device=device,
        store_contract=c.store_contract,
        observations=observations,
    )


def front_end_rows(
    output: FrontEndOutput,
    d: DenseInputs,
    preset: DensePreset | str,
    *,
    gate=True,
    device,
):
    """`store_rows` of the front-end output's match store, read where it lies: the
    observation rows of `d`, its `front_end_inputs(..., observations=False)` (the
    same `preset` and `gate`), formed on `device` a source view at a time."""
    c, p = output, named_preset(preset) if isinstance(preset, str) else preset
    return store_rows(
        d,
        c.warp,
        c.certainty,
        c.edges,
        codec_floor=c.floor(),
        min_certainty=p.min_certainty,
        edge_filter=_edge_filter(c, gate),
        store_contract=c.store_contract,
        device=device,
    )


def _edge_filter(c: FrontEndOutput, gate: bool) -> set | None:
    """The view graph's {(source, target)} edges of `c` (`gate`), else None."""
    if not gate:
        return None
    if c.gate is None:
        raise ValueError(
            f"{c.sparse_dir}: the front-end output has no view graph; pass "
            "gate=False to keep every edge"
        )
    return set(zip((int(i) for i in c.gate[0]), (int(j) for j in c.gate[1])))


def _rows_by_name(table, names) -> np.ndarray:
    """(len(names),) int64: the row of `table` (a solved camera table's image names)
    that holds each of `names`, by the full name. Refused (ValueError) when a name is
    missing from the table or given twice in either."""
    table, names = [str(n) for n in table], [str(n) for n in names]
    twice = sorted(
        {n for n, k in Counter(table).items() if k > 1}
        | {n for n, k in Counter(names).items() if k > 1}
    )
    if twice:
        raise ValueError(f"solved cameras: image names given twice: {twice}")
    row = {n: k for k, n in enumerate(table)}
    missing = [n for n in names if n not in row]
    if missing:
        raise ValueError(f"solved cameras: no row for {missing}")
    return np.array([row[n] for n in names], dtype=np.int64)


def bundle_inputs(
    bundle: Bundle, preset: DensePreset | str, *, gate: bool = True, device=None
) -> DenseInputs:
    """`front_end_inputs` of the bundle's content."""
    return front_end_inputs(
        read_front_end_output(bundle), preset, gate=gate, device=device
    )


def load_cameras(sparse_dir: Path, model, camera_model: str) -> np.ndarray:
    """(C, P) the sparse model's cameras as `camera_model`. A pinhole on disk with a
    `dist_fit.json` sidecar ({image name: [values]}) takes the sidecar's values of the
    first view of each camera as the model's distortion parameters, in order (the
    sidecar has no names: the preset's model gives them). The view's entry:
    `match_names` (its full name, else a unique basename; an ambiguous match is
    refused)."""
    side = Path(sparse_dir) / "dist_fit.json"
    first, entry = {}, {}
    if side.is_file():

        def unique(pairs):
            values = {}
            for key, value in pairs:
                if key in values:
                    raise ValueError(f"{side}: duplicate key {key!r}")
                values[key] = value
            return values

        sidecar = json.loads(side.read_text(), object_pairs_hook=unique)
        first = {
            c: model.names[int(np.flatnonzero(model.camera_of_view == c)[0])]
            for c, src in enumerate(model.camera_models)
            if src in ("PINHOLE", "SIMPLE_PINHOLE")
        }
        keys = list(sidecar)
        matched = dict(zip(model.names, match_names(model.names, keys, str(side))))
        entry = {
            c: sidecar[keys[matched[name]]] if matched[name] >= 0 else None
            for c, name in first.items()
        }
    rows = []
    for c, (src, p) in enumerate(zip(model.camera_models, model.camera_params)):
        extra = None
        if c in entry:
            if entry[c] is None:
                raise KeyError(
                    f"{side}: no entry for {first[c]} (camera "
                    f"{int(model.camera_ids[c])})"
                )
            extra = [float(x) for x in entry[c]]
        rows.append(convert_camera(src, p, camera_model, extra))
    return np.stack(rows)


def convert_camera(src: str, params, dst: str, extra=None) -> np.ndarray:
    """The parameters of a `src` camera as a `dst` camera: the same camera (the same
    pixel for every point), or refused -- a single focal from fx != fy, a nonzero
    distortion parameter `dst` has no slot for, distortion of another lens family
    (`CameraModel.family`). Named distortion (a COLMAP model on disk) moves by name
    within its family, a slot `src` lacks at 0; `extra` (a sidecar's unnamed values, for
    a pinhole on disk) fills `dst`'s distortion in order, its values beyond `dst`'s
    slots 0. One conversion is approximate, not refused: a pinhole without `extra`
    starts `dst` at `dst.pinhole_start`, the pinhole itself for a model that contains it
    (the perspective and unified models) but the pinhole's Taylor start for a fisheye
    model (a point 45 degrees off the axis moves by 6.6 px as RADIAL_FISHEYE, 0.4 px as
    OPENCV_FISHEYE, at f = 500); a solve refines it only where the preset frees those
    parameters."""
    s, d = MODELS[src], MODELS[dst]
    if len(params) != len(s.params):
        raise ValueError(
            f"{src} camera: {len(params)} parameters, want {len(s.params)} {s.params}"
        )
    v = dict(zip(s.params, (float(x) for x in params)))
    fx, fy = (v["f"], v["f"]) if "f" in v else (v["fx"], v["fy"])
    out = {"cx": v["cx"], "cy": v["cy"]}
    if "f" in d.params:
        if fx != fy:
            raise ValueError(
                f"{src} camera with fx {fx!r} != fy {fy!r}: not a {dst} camera (one "
                "focal)"
            )
        out["f"] = fx
    else:
        out["fx"], out["fy"] = fx, fy
    dist = list(d.dist)
    named = {p: v[p] for p in s.dist}
    if extra is not None:
        if named:
            raise ValueError(f"a {src} camera with a distortion sidecar")
        if any(x != 0.0 for x in extra[len(dist) :]):
            raise ValueError(
                f"distortion sidecar {extra}: {dst} has {len(dist)} distortion slots "
                f"{tuple(dist)}"
            )
        named = dict(zip(dist, extra))
    elif s.dist and s.family != d.family:
        raise ValueError(
            f"{src} camera: its distortion {s.dist} is a {s.family} lens's, {dst} a "
            f"{d.family} one's "
            f"(one name, another meaning): use a {s.family} model, or refit the lens "
            f"as a {dst} camera"
        )
    lost = [p for p, x in named.items() if p not in dist and x != 0.0]
    if lost:
        raise ValueError(f"{src} camera: {dst} has no parameter for {lost}")
    fill = dict(zip(dist, d.pinhole_start)) if not s.dist else dict.fromkeys(dist, 0.0)
    for p in dist:
        out[p] = named[p] if p in named else fill[p]
    return np.array([out[p] for p in d.params], dtype=np.float64)
