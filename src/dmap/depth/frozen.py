# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The frozen-pose dense entry: frozen cameras, a match store and a feed-forward depth
in, the frozen depth solve (`dense_ba.solve_depths`, the frozen preset of the inputs'
camera model), its statistics as the `FrozenBank`, then calibration, scaling, blending
and fusion (`run_dense_prep`), and outputs: depth and sigma, fused depth
and a coloured fused point cloud (`write_dense`). A camera model with distortion rides
in the bank beside its K (`lens.ViewCameras`), and every stage lifts and projects
through it on the original photos' pixels.

The solve runs a batch of source views at a time (`views_per_solve`, the caller's: None
is every view at once). With every pose held and one trust region per landmark no
landmark reads another view's, so the split is at source-view boundaries only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
import torch

from dmap.ba import (
    DenseInputs,
    DensePreset,
    DenseSolver,
    FrontEndOutput,
    front_end_inputs,
    frozen_preset,
    solve_depths,
)
from dmap.ba import preset as named_preset
from dsolve import Refusal, Refused

from dmap.pipeline.solve import SolvedCameras
from .bank import FrozenBank, PriorBank, pieces, view_step
from .calibrate import SigmaCalibrator
from .kernels import CastConfig, cameras, fuse
from .lens import ViewCameras, has_distortion, pinhole_part
from .prior_scale import PerViewPriorScaler
from .stage import DensePrepResult, run_dense_prep

#: the entry's default stages (`dense_from_bank`): every precision site of
#: `run_dense_prep` in float64 (the bank, pairs, depth storage, fit and map,
#: prior scaling)
FLOAT64_STAGES = {
    "bank_precision": "float64",
    "calibrator": SigmaCalibrator(
        pair_precision="float64",
        depth_storage="float64",
        fit_precision="float64",
        map_precision="float64",
    ),
    "prior_scaler": PerViewPriorScaler(precision="float64"),
}
#: `run_dense_prep`'s own defaults (float32), reached by passing them explicitly
LIBRARY_STAGES = {
    "bank_precision": "float32",
    "calibrator": SigmaCalibrator(),
    "prior_scaler": PerViewPriorScaler(),
}


@runtime_checkable
class MatchSource(Protocol):
    """One scene's frozen cameras, matches and feed-forward depth: the dense problem's
    inputs (`DenseInputs`, every view's camera, the landmarks of `hosts` alone). A
    source may also offer `for_solve()`, the source of one solve, which computes once
    what its batches share: `solve_frozen` reads every batch through it."""

    names: tuple

    def inputs(self, hosts: np.ndarray) -> DenseInputs: ...


@dataclass(frozen=True)
class FrontEndSource:
    """Keep every outgoing edge of each host and scale its initial depth by `scale`.

    Initial cameras default to the frozen preset. Solved cameras default to
    `frozen_preset(solved.camera_model)` and require a matching model when a
    preset is supplied. A default preset reads a store at the certainty floor the
    store passed (its `store_contract`). A supplied preset must ask that floor, or the
    build refuses the store.
    """

    output: FrontEndOutput
    preset: DensePreset | str | None = None
    device: str | None = None
    solved: SolvedCameras | None = None
    scale: float = 1.0

    @property
    def names(self) -> tuple:
        return tuple(self.output.names)

    def for_solve(self) -> _OneSolve:
        """This source for one solve: the names matched to the maps and the depth of
        a view without one computed once, from the maps as they are now, and shared
        by the solve's batches (`FrontEndOutput.scene_depth`). A later solve reads
        the maps again."""
        return _OneSolve(self, self.output.scene_depth(self.device))

    def inputs(self, hosts: np.ndarray, scene=None) -> DenseInputs:
        """The inputs of `hosts`. `scene`: the scene-wide depth part of one solve
        (`for_solve`), None: computed for this read."""
        edges = np.asarray(self.output.edges, dtype=np.int64).reshape(-1, 2)
        rows = np.flatnonzero(np.isin(edges[:, 0], hosts))
        c = self.output
        part = replace(
            c,
            edges=edges[rows],
            warp=c.warp[rows],
            certainty=c.certainty[rows],
            gate=None,
        )
        preset = self.preset
        if preset is None:
            preset = named_preset("frozen")
            if self.solved is not None:
                preset = frozen_preset(self.solved.camera_model)
            if c.store_contract is not None:  # the default reads a store at its floor
                preset = replace(preset, min_certainty=c.store_contract.min_certainty)
        return front_end_inputs(
            part,
            preset,
            gate=False,
            device=self.device,
            solved=self.solved,
            scale=self.scale,
            depth_views=slice(int(hosts.min()), int(hosts.max()) + 1),
            scene=scene,
        )


@dataclass(frozen=True)
class _OneSolve:
    """A `FrontEndSource` for one solve: its batches share `scene`."""

    source: FrontEndSource
    scene: object  # dense_ba.inputs.SceneDepth

    @property
    def names(self) -> tuple:
        return self.source.names

    def inputs(self, hosts: np.ndarray) -> DenseInputs:
        return self.source.inputs(hosts, scene=self.scene)


@dataclass(frozen=True)
class FrozenSolve:
    """The bank of `solve_frozen` and one record per batch (hosts, landmarks,
    observations, solved, wall seconds, peak bytes since the last reset)."""

    bank: FrozenBank
    solves: tuple


def _host(a) -> np.ndarray:
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


class _Views(NamedTuple):
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    image_size: np.ndarray
    camera: ViewCameras | None


def _cameras(poses, model, params, size) -> _Views:
    """One camera per view. Convert world-from-camera poses to camera-from-world."""
    wfc = _host(poses).reshape(-1, 12)
    R = wfc[:, :9].reshape(-1, 3, 3).transpose(0, 2, 1)
    t = -np.einsum("vij,vj->vi", R, wfc[:, 9:])
    K = pinhole_part(model, params)
    camera = ViewCameras(model, params) if has_distortion(model) else None
    return _Views(R, t, K, size, camera)


def write_fused_cloud(path, depths, colors, poses, model, params, size):
    """Projectively fuse solved z-depth grids. Keep only supported points.

    Joint BA has no calibrated sigma map. Use equal votes and the caster's fixed
    association gate. All inputs are in the same view order and grid orientation.
    """
    views = _cameras(poses, model, params, size)
    device = depths.device
    lens = None
    if views.camera is not None:
        lens = views.camera.caster_lens(size, depths.shape[1:], device)
    n, h, w = depths.shape
    step = view_step(device, depths.shape, 24, fixed=24, extra=12 * n * n + 160 * h * w)
    result = fuse(
        *cameras(views.R, views.t, views.K, size, device),
        depths,
        torch.ones_like(depths),
        CastConfig(gate_k=0),
        outputs=("n_support",),
        step=step,
        lens=lens,
    )
    supported = result["depth"].masked_fill_(result["n_support"] == 0, 0)
    return _write_ply(path, views, supported, None, colors)


def solve_frozen(
    source: MatchSource,
    *,
    solver: DenseSolver | None = None,
    views_per_solve: int | None = None,
    device="cuda",
) -> FrozenSolve:
    """The frozen depth solve of `source` (`solve_depths`) by `solver`, which compiles
    once and serves every batch and any later scene (None: a solver on `device` of the
    frozen preset of the inputs' camera model, `frozen_preset`), its views in
    consecutive batches of `views_per_solve` hosts, gathered into the (V, H, W) bank:
    depths, H (the log-depth information), B (the IRLS residual sum), n (the counted
    observations, uint8), the cameras (with distortion, the model beside K) and the
    prior (`depth_ff`, `depth_conf` and `log_scale0` of the inputs; lam: the preset's
    prior weight). A grid cell that is no landmark keeps depth 0, H, B and n 0, prior
    depth 1 and confidence 0, and so does a cell outside its camera's unprojection
    domain. A batch without a landmark is not solved: its views keep none, its record
    says `solved` False. A source with `for_solve` is read through it, once a call."""
    if (begin := getattr(source, "for_solve", None)) is not None:
        source = begin()
    names = tuple(source.names)
    V = len(names)
    step = V if views_per_solve is None else int(views_per_solve)
    if step < 1:
        raise Refused(
            [
                Refusal(
                    "setting",
                    "solve_frozen views_per_solve",
                    repr(views_per_solve),
                    "at least one view a solve",
                    "pass a positive count or None",
                )
            ]
        )
    if isinstance(source, _OneSolve):
        c = source.source.output
        cost = DenseInputs.frozen_bytes_per_cell(c.edges)
        dev = device if solver is None else solver.device
        step = view_step(dev, (min(step, V), *c.store_hw), cost)
    grids, frame, solves = None, None, []
    for first in range(0, V, step):
        hosts = np.arange(first, min(V, first + step))
        d = source.inputs(hosts)
        if tuple(d.names) != names:
            raise Refused(
                [
                    Refusal(
                        "setting",
                        "solve_frozen inputs",
                        "names",
                        "the source's names in its order",
                        "return every view's camera from MatchSource.inputs",
                    )
                ]
            )
        if grids is None:
            if solver is None:
                solver = DenseSolver(frozen_preset(d.camera_model), device=device)
            shape = (V, *d.grid_hw)
            grids = [np.zeros(shape, np.float32) for _ in range(3)]
            grids += [np.zeros(shape, np.uint8), np.ones(shape, np.float32)]
            grids += [np.zeros(shape, np.float32)]
            ids = _host(d.camera_of_view)
            views = _cameras(
                d.world_from_cam,
                d.camera_model,
                _host(d.cameras.params)[ids],
                _host(d.cameras.image_size)[ids],
            )
            frame = (*views, _host(d.log_scale0))
        rec = {"hosts": [int(hosts[0]), int(hosts[-1]) + 1]}
        rec |= {"landmarks": len(d.host_of_pixel), "observations": len(d.certainty)}
        if not rec["landmarks"]:
            solves.append(rec | {"solved": False, "wall_s": 0.0, "peak_bytes": 0})
            continue
        t0 = time.perf_counter()
        fd = solve_depths(solver, d)
        wall = time.perf_counter() - t0
        if fd.count.size and int(fd.count.max()) > 255:
            raise Refused(
                [
                    Refusal(
                        "setting",
                        "solve_frozen",
                        f"{int(fd.count.max())} observations of a landmark",
                        "the bank counts at most 255 a pixel",
                        "match fewer targets a view",
                    )
                ]
            )
        rc = _host(d.pixel_rc)
        at = (_host(d.host_of_pixel), rc[:, 0], rc[:, 1])
        values = (fd.depth, fd.information, fd.irls_ssr, fd.count, d.depth_ff)
        for grid, value in zip(grids, (*values, d.depth_conf)):
            grid[at] = _host(value)
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        solves.append(rec | {"solved": True, "wall_s": wall, "peak_bytes": int(peak)})
        del d, fd
    camera = frame[4]
    if camera is not None:  # a cell outside the domain is no landmark
        out = ~camera.domain(shape[1:], frame[3]).numpy()
        for grid, empty in zip(grids, (0, 0, 0, 0, 1, 0)):
            grid[out] = empty
    depth, H, B, n, dhat, conf = grids
    lam = solver.preset.depth_prior.weight
    prior = PriorBank(dhat, conf, frame[5].astype(np.float64), float(lam))
    bank = FrozenBank(depth, H, B, n, *frame[:4], names, prior, camera)
    return FrozenSolve(bank, tuple(solves))


def write_dense(out, bank: FrozenBank, res: DensePrepResult, colors=None, solves=None):
    """Write `res` of `bank` under `out` as one set: frozen.npz (depth, H, B, n, names),
    dense.npz (the calibrated sigma in percent, the blended depth), fused.npz (depth,
    sigma_pct, n_support, n_violation when visibility is enabled), cameras.json,
    points.ply (one point per fused pixel of finite
    depth and sigma: x, y, z, red, green, blue (`colors` (V, H, W, 3) uint8 on the grid,
    else 128) and the relative sigma), frozen_solves.json (`solves`) when given, and
    entry.json (precision, timings, calibration: its parameters, the anchor and both
    b_med values among them; `run` an id of this write, `files` each other file's
    sha256). The set is written into a fresh directory beside `out` and takes `out`'s
    place only whole: a failure leaves `out` as it was, an earlier set there is
    replaced whole (none of its files stays). Refused, deleting nothing, when `out`
    holds a file no entry wrote. Returns {file: path}."""
    out = Path(out)
    _refuse_foreign(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    aside = tmp.with_name(tmp.name + ".old")
    try:
        tmp.chmod(0o755)
        names = _write_set(tmp, bank, res, colors, solves)
        _refuse_foreign(out)
        if out.exists():
            os.replace(out, aside)
        os.replace(tmp, out)
    except BaseException:
        if aside.exists() and not out.exists():
            os.replace(aside, out)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(aside, ignore_errors=True)
    return {k: out / k for k in names}


def _write_set(d: Path, bank: FrozenBank, res: DensePrepResult, colors, solves) -> list:
    """`write_dense`'s files into directory `d`, entry.json last; their names.
    cameras.json: R, t, K and image_size per view, and with distortion the model and
    its rows (`camera_model`, `camera_params`)."""
    fu = res.fusion
    np.savez(
        d / "frozen.npz",
        depth=_host(bank.depths),
        H=_host(bank.H),
        B=_host(bank.B),
        n=_host(bank.n),
        names=np.asarray(bank.image_names),
    )
    np.savez(
        d / "dense.npz",
        sigma_pct=_host(res.calibration.sigma_pct),
        blend_depth=_host(res.blend.depths),
    )
    np.savez(
        d / "fused.npz",
        depth=_host(fu.depths),
        sigma_pct=_host(fu.sigma_pct),
        n_support=_host(fu.n_support),
        **(
            {"n_violation": _host(fu.n_violation)} if fu.n_violation is not None else {}
        ),
    )
    cams = {"names": list(bank.image_names), "convention": "camera_from_world"}
    cams["grid_hw"] = list(fu.depths.shape[1:])
    cams["pixel_xy"] = "((col + 0.5) * width / grid_w, (row + 0.5) * height / grid_h)"
    for k in ("R", "t", "K", "image_size"):
        cams[k] = _host(getattr(bank, k)).tolist()
    if bank.camera is not None:  # (K its pinhole part)
        cams["camera_model"] = bank.camera.model
        cams["camera_params"] = bank.camera.params.tolist()
    (d / "cameras.json").write_text(json.dumps(cams))
    if solves is not None:
        (d / "frozen_solves.json").write_text(json.dumps(list(solves)))
    _write_ply(d / "points.ply", bank, fu.depths, fu.sigma, colors)
    names = sorted(q.name for q in d.iterdir())
    with ThreadPoolExecutor(min(8, len(names))) as pool:  # hashing frees the GIL
        sha = dict(zip(names, pool.map(lambda k: _sha256(d / k), names)))
    cal = res.calibration
    cal = {
        "params": repr(cal.params),
        "k_map": cal.k_map,
        "finite_pct": cal.finite_pct,
        "anchor": cal.anchor,
        "b_med_all": cal.b_med_all,
        "b_med_observed": cal.b_med_observed,
    }
    entry = dict(res.provenance, timings=dict(res.timings), calibration=cal)
    if fu.n_violation is not None:
        entry["timings"]["visibility_s"] = fu.timings["visibility_s"]
    entry |= {"run": uuid.uuid4().hex, "files": sha}
    (d / "entry.json").write_text(json.dumps(entry, default=str))
    return [*names, "entry.json"]


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _refuse_foreign(out: Path) -> None:
    """Refuse an `out` that holds a file no entry wrote: one that is not an entry's
    entry.json (it has `run`) or listed in its `files`."""
    if not out.exists():
        return
    names = [out.name] if not out.is_dir() else sorted(q.name for q in out.iterdir())
    try:
        entry = json.loads((out / "entry.json").read_text())
    except (OSError, ValueError):
        entry = None
    if out.is_dir() and isinstance(entry, dict) and "run" in entry:
        ours = {"entry.json", *entry.get("files", ())}
        names = [k for k in names if k not in ours]
    if names:
        raise Refused(
            [
                Refusal(
                    "setting",
                    "dense entry out",
                    f"{out} holds {', '.join(names)}",
                    "an output directory holds only what an entry wrote",
                    "pass a new or empty directory, or move those files away",
                )
            ]
        )


#: points.ply's vertex: the world point, its colour and its fused relative sigma
PLY = np.dtype(
    [(k, "<f4") for k in "xyz"]
    + [(k, "u1") for k in ("red", "green", "blue")]
    + [("sigma", "<f4")]
)


def _write_ply(
    path: Path,
    bank: FrozenBank | _Views,
    depths,
    sigma,
    colors,
    *,
    views_per_piece=None,
) -> int:
    """Back-project each view's fused pixels (grid cell centres in the camera's image
    pixels, camera-z depth along K's ray, or the camera model's: a cell outside its
    unprojection domain is no point) to world points, view by view."""
    V, Hg, Wg = depths.shape
    keep = torch.empty_like(depths, dtype=torch.bool)
    vertex = PLY if sigma is not None else np.dtype(PLY.descr[:-1])
    dev = depths.device
    # Pixel indices, double rays and world coordinates live for one
    # view regardless of how many fit in the packed vertex buffer.
    step = view_step(
        dev,
        depths.shape,
        vertex.itemsize,
        extra=144 * Hg * Wg,
        views_per_piece=views_per_piece,
    )
    # Both isfinite and the boolean sum can allocate wide temporaries.
    parts = pieces(V, step)
    for sl in parts:
        z = depths[sl]
        keep[sl] = torch.isfinite(z) & (z > 0)
        if sigma is not None:
            keep[sl] &= torch.isfinite(sigma[sl])
    cam = bank.camera
    if cam is not None:
        keep &= cam.domain((Hg, Wg), _host(bank.image_size), dev)
    count = int(sum(keep[sl].sum() for sl in parts))
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    head += [
        f"property {'float' if vertex[k].kind == 'f' else 'uchar'} {k}"
        for k in vertex.names
    ] + ["end_header"]
    R, t, K, size = (
        torch.as_tensor(
            np.array(_host(getattr(bank, k)), order="C", copy=True),
            dtype=torch.float64,
            device=dev,
        )
        for k in ("R", "t", "K", "image_size")
    )
    # Whole views in file order. Never collect the vertices of several
    # pieces on either side of the copy.
    rows = min(count, step * Hg * Wg)
    body = torch.empty((rows, vertex.itemsize), dtype=torch.uint8, device=dev)
    Path(path).write_bytes(("\n".join(head) + "\n").encode())
    at = 0
    for v in range(V):
        r, c = torch.nonzero(keep[v], as_tuple=True)
        n = len(r)
        z = depths[v][r, c].double()
        u, w = c.double() + 0.5, r.double() + 0.5
        if cam is None:
            x = (u * size[v, 0] / Wg - K[v, 0, 2]) / K[v, 0, 0] * z
            y = (w * size[v, 1] / Hg - K[v, 1, 2]) / K[v, 1, 1] * z
        else:
            pu = (u * size[v, 0] / Wg).cpu()
            pv = (w * size[v, 1] / Hg).cpu()
            rx, ry, _ = cam.lift(v, pu, pv)
            x, y = rx.to(dev) * z, ry.to(dev) * z
        world = (torch.stack([x, y, z], 1) - t[v]) @ R[v]
        row = body[at : at + n]
        row[:, :12] = world.float().view(torch.uint8).view(n, 12)
        if colors is None:
            row[:, 12:15] = 128
        else:
            rgb = torch.from_numpy(np.ascontiguousarray(colors[v])).to(dev)
            row[:, 12:15] = rgb[r, c]
        if sigma is not None:
            row[:, 15:19] = sigma[v][r, c].float().view(torch.uint8).view(n, 4)
        at += n
        if (v + 1) % step == 0 or v + 1 == V:
            with open(path, "ab") as f:
                f.write(memoryview(body[:at].cpu().numpy()))
            at = 0
    return count


def dense_from_bank(
    bank: FrozenBank,
    rng: np.random.Generator,
    *,
    out=None,
    colors=None,
    device="cuda",
    **stages,
) -> DensePrepResult:
    """`run_dense_prep(bank, rng, **stages)`, written
    under `out` (`write_dense`) when given. `stages`: its stage and precision options
    over `FLOAT64_STAGES`; the float32 defaults are `LIBRARY_STAGES`."""
    if out is not None:
        _refuse_foreign(Path(out))
    res = run_dense_prep(bank, rng, device=device, **(FLOAT64_STAGES | stages))
    if out is not None:
        write_dense(out, bank, res, colors)
    return res


def run_frozen_dense(
    source: MatchSource,
    rng: np.random.Generator,
    *,
    out=None,
    colors=None,
    solver: DenseSolver | None = None,
    views_per_solve: int | None = None,
    device="cuda",
    **stages,
) -> tuple:
    """The entry: `solve_frozen(source)` then `dense_from_bank` of its bank (`stages`:
    `run_dense_prep`'s options over `FLOAT64_STAGES`). Returns (`FrozenSolve`,
    `DensePrepResult`); `out`: the files of `write_dense`, the solves' records
    (frozen_solves.json) among them."""
    if out is not None:
        _refuse_foreign(Path(out))
    fs = solve_frozen(
        source,
        solver=solver,
        views_per_solve=views_per_solve,
        device=device,
    )
    res = dense_from_bank(fs.bank, rng, device=device, **stages)
    if out is not None:
        write_dense(out, fs.bank, res, colors, fs.solves)
    return fs, res
