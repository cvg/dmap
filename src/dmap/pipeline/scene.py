# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""One scene from its images to its poses.

`run_scene` is the whole path: the front end (`run_front_end`) loads the images, runs
the trunk for the initial cameras and depth, selects the view graph, decodes its edges
into coarse matches and refines them. The dense bundle adjustment solves the result,
which is scored against the ground truth and written to `<out>/<scene>/`.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import traceback
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from dsolve.compiler.buffers import admit_host as solver_admit_host
from dsolve.errors import refuse_setting
from dmap.ba import (
    DenseSolver,
    FrontEndOutput,
    front_end_inputs,
    gnc_preset,
    observation_contract,
    warm_start,
)
from dsolve import Refused

from .bundle import replace_dir, write_bundle
from .chunks import ChunkGeometryMerge, core_indices, plan_chunks
from .edges import (
    CycleFilter,
    EdgeRule,
    Edges,
    ExhaustiveRule,
    SavedGraphRule,
    certain_cells,
    keep_matched,
    select_edges,
    with_reverses,
)
from .frontend import (
    DEFAULT_MATCHER,
    DEFAULT_REFINER,
    InitGeometry,
    Matcher,
    Matches,
    Refiner,
    SharedForward,
    resolve,
)
from .image_source import SceneImages, image_resources, refiner_canvas, scene_images
from .init import rs_omega, write_init
from .large_scene import (
    MATCH_BYTES,
    cache_plan_bytes,
    decode_room,
    device_free_bytes,
    feature_cache_budget,
    host_maps,
    inputs_by_view,
    keep_rows,
    refine_room,
    stream_adjustment,
)
from .orientation import PhotoFrame
from .presets import DECODE_CHUNK, PipelinePreset
from .solve import (
    ESTIMATED,
    GROUND_TRUTH,
    SolvedCameras,
    add_metrics,
    solve_info,
    write_rows,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrontEnd:
    """The three models of a run: a trunk whose one forward gives tokens and init, the
    matcher, the refiner."""

    trunk: SharedForward
    matcher: Matcher
    refiner: Refiner


@dataclass(frozen=True)
class FrontEndRecord:
    """What a run reports of a scene's front end: its view graph and its stage times in
    seconds."""

    edges: Edges
    timings: dict[str, float]
    dense: FrontEndOutput | None = None
    colors: list[np.ndarray] | None = None


def fit_photos(p, trunk, sizes, explicit, device, progress=print, *, outputs=None):
    """Estimate one forward before loading weights. Count patches at the actual
    input aspect ratio. One GiB of margin for fragmentation and CUDA workspaces.
    The default slope includes the resident refiner features. Lean holds the
    residual stream and QKV, offload keeps K and V and the decode caches."""
    if p.video or not sizes or not hasattr(trunk, "dim"):
        return p
    gib = 1 << 30
    free = device_free_bytes(device)

    def workload(n, wh):
        hw, canvas = refiner_canvas(p, trunk, *reversed(wh))
        forwards = [(math.prod(hw), trunk)]
        if hasattr(trunk, "init_input_hw"):  # its init is a second, larger forward
            init = resolve(trunk.canvas_trunk)
            forwards.append((math.prod(trunk.init_input_hw(*reversed(wh))), init))
        stream = max(area // t.patch**2 * t.dim for area, t in forwards)
        return n * stream, n * sum(area for area, _ in forwards), n, canvas

    stream, pixels, n, canvas = max(workload(*size) for size in sizes)
    margin = gib
    # Roughly 2 GiB of weights plus activations of the lean global blocks.
    lean = 2 * gib + 14 * stream + margin
    switches = p.trunk_numerics
    if "lean" in switches and explicit is None and lean > free:
        switches += ("offload",)
        p = replace(p, trunk_numerics=switches)
    if switches or explicit is not None:
        why = (
            "explicit compute.memory"
            if explicit is not None
            else f"lean needs about {lean / gib:.1f} GiB, {free / gib:.1f} GiB free"
        )
        progress(f"Trunk {','.join(switches) or 'default'} ({why})")
    cells = n * math.prod(canvas) // p.canvas_stride**2
    every = isinstance(p.edges, ExhaustiveRule)
    degree = n - 1 if every else min(n - 1, getattr(p.edges, "k", 16))
    # Pi4 with resident refiner features, 50 to 300 photos at 156 x 104:
    # 6.1 to 21.5 GiB, about 4100 bytes per grid cell plus 3 GiB.
    features = 3 * gib + 4100 * cells + margin if p.feature_cache_gib is None else 0
    if "lean" in switches:
        need = 2 * gib + 6 * stream + margin if "offload" in switches else lean
        # A solved observation also needs its camera system and landmark data.
        need = max(need, 2 * gib + 24 * cells * degree + margin, features)
        # Host images, depth and confidence, tap and two pinned streams, or
        # matches and the BA input rows when they outlive the trunk.
        host = pixels * 20 + cells * p.canvas_stride**2 * 3
        host += max(
            stream * (12 if "offload" in switches else 4),
            _full_match_bytes((2 * cells, degree), True) + cells * degree * 20,
        )
    else:
        need = features  # no estimate for this trunk beside a feature cache
        host = 2 * gib + 320 * cells  # decoded images and sparse output
    if need > free:
        hint = (
            "Try --set compute.memory=lean or " if p.feature_cache_gib is None else ""
        )
        if outputs:
            hint = ""
            if not set(switches) & {"asap3r", "asap3r_light"}:
                hint = "Try --set compute.attention=sampled or "
            elif "offload" not in switches:
                hint = "Try --set compute.memory=offload or "
        action = "reduce --max-images" if outputs else "use fewer photos"
        message = (
            f"{n} photos need about {need / gib:.1f} GiB GPU, "
            f"{free / gib:.1f} GiB free. {hint}{action}"
        )
        if not outputs and p.feature_cache_gib is None:  # custom graphs may fit
            progress(message)
        else:
            raise ValueError(message)
    if outputs or "lean" in switches:
        admit_host("photo reconstruction", host, views=n)
    if outputs:
        out, copies = outputs
        # Depth and at most one packed RGB point per cell, plus sparse tracks.
        disk = copies * (19 * cells + n * 512 * (64 + 32 * (degree + 1)))
        if disk > shutil.disk_usage(out).free:
            raise ValueError(
                f"{n} photos may need {disk / gib:.1f} GiB on disk. "
                "Free space or reduce --max-images"
            )
    return p


def load_front_end(
    p: PipelinePreset,
    trunk_weights: Path,
    matcher_weights: Path,
    refiner_weights: Path,
    *,
    refiner_compile: str | None,
    device: str = "cuda",
    trunk: str | None = None,
    matcher: str = DEFAULT_MATCHER,
    refiner: str = DEFAULT_REFINER,
    held: dict | None = None,
) -> FrontEnd:
    """The front end named `trunk` / `matcher` / `refiner` ("package.module:attribute"
    loaders, `frontend.resolve`) built from their weights for preset `p`;
    `refiner_compile`: the refiner's torch.compile mode (None: eager). `held`: the
    loaded models of one trunk by what selects each (its loader, weights, device and
    the options it is built with), this front end's taken from it and the ones it
    loads added: another trunk's are let go first (None: load all three)."""
    p = p.for_run()
    trunk = trunk or p.trunk
    loader = resolve(trunk)
    if p.video and not getattr(loader, "video", True):
        raise refuse_setting(
            f"trunk {trunk}",
            f"video preset {p.name!r}",
            "this trunk runs on photo collections only (its video use is not measured)",
            "use a photo preset, or another trunk for video",
        )
    if p.video and getattr(loader, "single_forward", False) and not p.edges.needs_init:
        raise refuse_setting(
            f"trunk {trunk}",
            f"video chunks for {p.name!r}",
            "this trunk needs one forward over the whole video",
            "use a leverage graph and omit --graph-dir",
        )
    switch = {"g2f": p.g2f} if getattr(loader, "frame_attention_switch", False) else {}
    numerics = {
        "numerics": tuple(p.trunk_numerics) or None,
        "sample_fraction": p.trunk_sample_fraction,
    }
    numerics = {k: v for k, v in numerics.items() if v is not None}
    if numerics and "numerics" not in inspect.signature(loader).parameters:
        raise refuse_setting(
            f"trunk {trunk}",
            f"trunk_numerics {p.trunk_numerics}",
            "this trunk has no numerics switches",
            "use exact attention and default memory, or the LoopMap, Pi4 or "
            "VGGT-Omega trunk",
        )
    switch |= numerics
    dev = str(torch.device(device))
    selected = ("trunk", trunk, str(trunk_weights), dev, tuple(switch.items()))
    if held is not None and selected not in held:
        held.clear()  # (another trunk's: one trunk's models at a time)

    def kept(key, load):
        if held is None:
            return load()
        if key not in held:
            held[key] = load()
        return held[key]

    t = kept(selected, lambda: loader(Path(trunk_weights), device=device, **switch))
    if not isinstance(t, SharedForward):
        if held is not None:
            held.clear()
        raise TypeError(
            f"trunk {trunk!r}: the pipeline needs one forward giving tokens and init "
            "(SharedForward)"
        )
    m = kept(
        ("matcher", matcher, str(matcher_weights), selected),
        lambda: resolve(matcher)(Path(matcher_weights), t, device=device),
    )
    extra = refiner_options(p)
    options = tuple(p.refiner_strides), p.anchor, refiner_compile, *extra
    r = kept(
        ("refiner", refiner, str(refiner_weights), dev, options),
        lambda: resolve(refiner)(
            Path(refiner_weights),
            strides=p.refiner_strides,
            anchor=p.anchor,
            compile_mode=refiner_compile,
            device=device,
            **extra,
        ),
    )
    return FrontEnd(t, m, r)


def refiner_options(p: PipelinePreset) -> dict:
    """The refiner loader's options `p` turns on, by name (`project_views`,
    `greedy_order`): none with default memory, which any `RefinerLoader` serves."""
    on = {
        "project_views": p.refine_project_views,
        "greedy_order": p.refine_greedy_order,
    }
    return {k: True for k, v in on.items() if v}


def second_solver(p: PipelinePreset, device: str) -> DenseSolver | None:
    """The optional GNC solve, reusable across scenes of the same preset."""
    # Reconstruction already includes the pilot and continuation in one solve.
    if p.ba.phases and {"cap", "scale"} <= dict(p.ba.phases[0].values).keys():
        return None
    return DenseSolver(gnc_preset(p.ba), device=device) if p.loss == "gnc" else None


def run_scene(
    fe: FrontEnd,
    solver: DenseSolver,
    p: PipelinePreset,
    data_root: Path,
    scene: str,
    out: Path,
    *,
    graph_dir: Path | None = None,
    bundle: Path | None = None,
    scorer=None,
    dense: bool = False,
    gt_poses: bool = False,
    visibility: bool = False,
    store_grid: bool = False,
    images: Future[SceneImages] | None = None,
    device: str = "cuda",
    then: DenseSolver | None = None,
) -> dict:
    """Scene `scene` of `data_root` from its images to `<out>/<scene>/`: the front end,
    the dense BA of its output (`solver`, of the preset `p.ba`), the scores against the
    ground truth (optional `scorer`). `then`: a solve from the first solution at its
    readout time (`--set ba.loss=gnc`: `gnc_preset`), reusable across scenes. Without it
    a GNC preset builds its second solver for this call. With `dense`, also fuse depths
    on the finest matches the refiner computed for the poses (the HR canvas at its
    finest stride, no further refinement), up to two hosts a frozen solve,
    optionally applying `visibility`. `store_grid`: fuse
    on the dense BA's match grid instead, every view in one frozen solve when
    space allows (faster, a sparser cloud). To hold the reference cameras, set
    `gt_poses=True, scorer=None`. `graph_dir`, `images`: `run_front_end`'s. `bundle`:
    also write the front end's output there (`bundle.write_bundle`), untimed.
    -> {"scene", "metrics", "score", "timings"}.

    The directory holds the init model (init/sparse/0), the view graph (edges.npz, a
    graph file, and edges.json) and `solve.write_result`'s files. It is built in the
    hidden `.<scene>.partial` beside it, scored there and moved into place once
    complete, so a failed scene, a failed score included, leaves its previous output as
    it was. A scene without ground truth is kept with "not_scored" in its metrics, and a
    run without a scorer skips evaluation.
    The pinned host blocks of a dense scene's full matches, and those of matches held in
    host memory (`large_scene`), go back to the system when
    it ends, a failed one's included (the failed frames' locals cleared first)."""
    if (gt_poses or visibility or store_grid) and not dense:
        raise ValueError(
            "held cameras, visibility and the store grid require dense reconstruction"
        )
    if gt_poses and scorer is not None:
        raise ValueError("gt_poses holds the reference cameras. Set scorer=None")
    if dense and torch.device(device).type != "cuda":
        raise ValueError("dense reconstruction needs CUDA")
    cuda = torch.device(device).type == "cuda"
    # this call's full matches, or a large scene's, go to pinned memory
    pins = cuda and (dense and not store_grid or p.feature_cache_gib is not None)
    try:
        return _run_scene(
            fe,
            solver,
            p,
            data_root,
            scene,
            out,
            graph_dir=graph_dir,
            bundle=bundle,
            scorer=scorer,
            dense=dense,
            gt_poses=gt_poses,
            visibility=visibility,
            store_grid=store_grid,
            images=images,
            device=device,
            then=then,
        )
    except BaseException as failed:
        if pins:  # the failed frames' locals, the matches among them, go first
            traceback.clear_frames(failed.__traceback__)
            with contextlib.suppress(RuntimeError):  # copies still reading them
                torch.cuda.synchronize(device)
        raise
    finally:
        if pins:  # this scene's pinned blocks back to the system, on every exit
            _free_host()


def _run_scene(
    fe: FrontEnd,
    solver: DenseSolver,
    p: PipelinePreset,
    data_root: Path,
    scene: str,
    out: Path,
    *,
    graph_dir: Path | None = None,
    bundle: Path | None = None,
    scorer=None,
    dense: bool = False,
    gt_poses: bool = False,
    visibility: bool = False,
    store_grid: bool = False,
    images: Future[SceneImages] | None = None,
    device: str = "cuda",
    then: DenseSolver | None = None,
) -> dict:
    """`run_scene` after its checks: the pinned blocks are the caller's to give back."""
    p = p.for_run()
    if then is None and not gt_poses:
        then = second_solver(p, device)
    start = time.perf_counter()
    dest = Path(out) / scene
    part = dest.with_name(f".{dest.name}.partial")
    if part.exists():
        shutil.rmtree(part)

    if dense:
        torch.cuda.reset_peak_memory_stats(device)
    output, record = run_front_end(
        fe,
        p,
        data_root,
        scene,
        part / "init",
        graph_dir=graph_dir,
        images=images,
        dense=dense,
        store_grid=store_grid,
        device=device,
    )
    if dense:
        record.timings["frontend_peak_bytes"] = torch.cuda.max_memory_allocated(device)
    untimed = record.timings["prep_s"]
    if bundle is not None:
        if output.depth.dtype != torch.float16:
            raise ValueError("initial depth exceeds float16 range, omit --bundles")
        writing = time.perf_counter()
        write_bundle(Path(bundle), output, scene, preset=p.name)
        untimed += time.perf_counter() - writing

    scene_dir = Path(data_root) / scene
    solving = _sync(device)
    if gt_poses:
        cameras = SolvedCameras.from_colmap(output, scene_dir / p.calib_subdir, p.ba)
        del output
        info = {}
        timings = {
            **record.timings,
            "ba_s": 0.0,
            "wall_minus_prep_s": solving - start - untimed,
        }
    else:
        on_cpu = torch.device(device).type == "cpu"
        if not (on_cpu or p.ba.rolling_shutter) and (
            not output.warp.is_cuda
            or (
                then is not None
                and p.feature_cache_gib is not None
                and stream_adjustment(output, device)
            )
        ):
            if output.warp.is_cuda:
                # The matches can fit during refinement but leave too little
                # room for two solves. Stream both from a single host copy.
                admit_host(
                    "matches",
                    output.warp.nbytes + output.certainty.nbytes,
                    views=len(output.names),
                )
                output = replace(
                    output, warp=output.warp.cpu(), certainty=output.certainty.cpu()
                )
            move = "offload" in p.trunk_numerics and stream_adjustment(output, device)
            with _idle_trunk(fe, move, device):
                _free(device)
                d, rows = inputs_by_view(output, p.ba, device)
                if then is not None or record.dense is not None:
                    output = host_maps(output)
                    if record.dense is not None:
                        grid = replace(
                            record.dense,
                            depth=output.depth,
                            depth_conf=output.depth_conf,
                        )
                        record = replace(record, dense=grid)
                        del grid
                if then is None:
                    del output
                result = solver.solve(d, rows=rows)
                if then is not None:
                    # Keep the original poses in d for world_from_cam_init,
                    # just as when the matches stay on the device.
                    warm, rows = inputs_by_view(output, p.ba, device, result)
                    del output
                    result = then.solve(warm, rows=rows)
                    del warm
        else:
            d = front_end_inputs(output, p.ba, device=None if on_cpu else device)
            del output  # the matches, before the solve
            _free(device)
            result = solver.solve(d, donate=then is None)
            if then is not None:
                result = then.solve(warm_start(d, result), donate=True, tau=result.tau)
        cameras = SolvedCameras.from_result(d, result)
        timings = stage_times(record.timings, start, solving, untimed)
        info = solve_info(result)
        del d, result

    if dense:
        from dmap.depth.scene import run_dense_scene

        info["pose_source"] = GROUND_TRUTH if gt_poses else ESTIMATED
        info["calib_subdir"] = str(p.calib_subdir)
        start = _sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        run_dense_scene(
            record.dense,
            cameras,
            part / "dense",
            colors=record.colors,
            device=device,
            views_per_solve=None if store_grid else 2,
            visibility=visibility,
        )
        record = replace(record, dense=None)  # the full matches, before the outputs
        timings["dense_s"] = _sync(device) - start
        timings["dense_peak_bytes"] = torch.cuda.max_memory_allocated(device)
        timings["wall_minus_prep_s"] += timings["dense_s"]
    poses, init = cameras.world_from_cam, cameras.initial
    write_rows(part, cameras.names, init, poses, info, timings)
    _write_edges(part, cameras.names, record.edges)
    metrics, evaluation = {}, None
    if scorer is not None:
        try:
            evaluation = scorer(p, scene_dir, cameras.names, poses, init)
            metrics = evaluation.metrics
        except FileNotFoundError as missing:
            metrics = {"not_scored": f"no ground truth {missing.filename}"}
        add_metrics(part, metrics)
    replace_dir(part, dest)
    return {
        "scene": scene,
        "score": evaluation,
        "metrics": {**metrics, **info},
        "timings": timings,
    }


@contextlib.contextmanager
def _idle_trunk(fe, move, device):
    """Lend the idle trunk's memory to a large streamed solve under offload.
    Restore its weights for the next scene, including after a refusal."""
    if not move or not isinstance(fe.trunk, torch.nn.Module):
        yield
        return
    trunk = fe.trunk
    size = sum(t.nbytes for t in (*trunk.parameters(), *trunk.buffers()))
    try:
        solver_admit_host("idle trunk weights", size)
    except Refused as error:
        log.warning("leaving the trunk on the device: %s", error)
        yield
        return
    log.info("moving %.2f GiB of trunk weights to the host for BA", size / 2**30)
    try:
        trunk.cpu()
        yield
    finally:
        trunk.to(device)


def stage_times(matching, start, solving, untimed):
    """Through the solved poses, excluding setup and optional bundle export."""
    end = time.perf_counter()
    return {
        **matching,
        "ba_s": end - solving,
        "wall_minus_prep_s": end - start - untimed,
    }


@image_resources
def run_front_end(
    fe: FrontEnd,
    p: PipelinePreset,
    data_root: Path,
    scene: str,
    init_dir: Path,
    *,
    graph_dir: Path | None = None,
    images: Future[SceneImages] | None = None,
    frame: PhotoFrame | None = None,
    select=None,
    device: str = "cuda",
    image_resources,
    dense: bool = False,
    store_grid: bool = False,
) -> tuple[FrontEndOutput, FrontEndRecord]:
    """Scene `scene` of `data_root` through the front end, the init model written to
    `<init_dir>/sparse/0`. `graph_dir`: take the view graph from
    `<graph_dir>/<scene>.npz`, overriding the preset's rule. `images`: the scene's
    `scene_images`, loaded ahead. For a user collection `frame` gives the selected
    names and matching orientations. After refinement `select` returns a view mask
    and a camera label per retained view, before median intrinsics and BA. `dense`:
    the record also carries the dense chain's matches (`FrontEndRecord.dense`: the
    finest HR matches the refiner computed, copied as it goes into pinned host memory,
    or with `store_grid` the output itself) and the HR photos' colours on their grid.

    The edges with few matches go as the rule says (`keep_matched`): counted on the
    refined matches that pass the preset's `cycle_filter`, or without one on the coarse
    ones, before refinement.

    The stage times: prep_s waits for the images' sizes and the first decodes,
    trunk_decode_s runs the trunk, the view graph (edges_s) and the coarse decode,
    image_wait_s of it waits for images, refine_s refines, match_s covers them all."""
    if dense and p.hr_scale is None:
        raise ValueError("dense requires HR refinement")
    if dense and select is not None:
        raise ValueError("dense reconstruction keeps every view: pass no select")
    gate = p.cycle_filter
    if gate is not None and dense and not store_grid:
        raise refuse_setting(
            f"preset {p.name}",
            "cycle_filter with dense reconstruction on the full matches",
            "the cycle filter reads the dense BA's match grid",
            "pass store_grid=True or set matching.cycle_filter_px=null",
        )
    if graph_dir is not None:  # the graph replaces the preset's rule
        p = replace(p, edges=SavedGraphRule(Path(graph_dir)))
    waiting = time.perf_counter()
    photos = (
        scene_images(fe.trunk, p, data_root, scene, device=device, frame=frame)
        if images is None
        else images.result()
    )
    image_resources.callback(photos.source.close)
    matching = _sync(device)

    rule = p.edges
    n = len(photos.names)
    if p.video and not rule.one_forward(n, video=True, trunk_chunk=p.trunk_chunk):
        geo, edges, coarse = match_video(
            fe, p, photos, scene, rule, device, reverses=gate is not None
        )
        _free(device)
    else:
        geo, edges, coarse = match_photos(
            fe,
            photos,
            scene,
            rule,
            device,
            video=p.video,
            reverses=gate is not None,
            host_room=_caches_features(fe, p),
            slot_budget=_video_cache_bytes(p),
        )
    if gate is None and rule.min_matches > 0:
        matched = certain_cells(coarse, rule.min_certainty)
        edges, keep = keep_matched(rule, edges, n, matched)
        coarse = keep_rows(coarse, np.flatnonzero(keep))
    decoded = _sync(device)
    log.info(
        "%s: %d images %s, trunk input %s, refiner canvas %s, match grid %s, "
        "%d of %d edges (%s)",
        scene,
        len(photos.names),
        photos.run_wh,
        photos.trunk_hw,
        photos.canvas_hw,
        photos.store_hw,
        edges.kept,
        edges.candidates,
        edges.rule,
    )

    refining = _sync(device)
    contract = observation_contract(p.ba)
    pairs, reverse = edges.as_array(), None
    if gate is not None:
        pairs, reverse = with_reverses(edges.i, edges.j)
    room = None
    if _caches_features(fe, p):
        shape = (len(pairs), *photos.store_hw)
        coarse, room = refine_room(coarse, shape, device, _feature_cache_bytes(p))
    fine, full = refine_matches(
        fe,
        p,
        photos,
        pairs,
        coarse,
        # the gate reads the refined matches as they are, the floors come after it
        contract.transform() if gate is None else None,
        device,
        dense and not store_grid,
        room,
        Path(init_dir).parent,
    )
    del room
    if gate is not None:
        reference = tuple(d * p.canvas_stride for d in photos.store_hw)
        wh = tuple(int(d) for d in reference[::-1])
        store = contract.transform()
        fine, edges = filter_matches(
            gate, rule, n, fine, edges, reverse, wh, store, device
        )
    del coarse
    _free(device)
    end = _sync(device)
    edges_s = edges.wall_s

    names, photo_wh = photos.names, photos.photo_wh
    labels = None
    if select is not None:
        keep, labels = select(geo.K, edges.as_array(), fine.certainty)
        if not keep.all():
            names = [n for n, k in zip(names, keep) if k]
            photo_wh = [s for s, k in zip(photo_wh, keep) if k]
            arrays = geo.world_from_cam, geo.K, geo.depth, geo.depth_conf
            geo = InitGeometry(*(x[keep] for x in arrays))
            take = keep[edges.i] & keep[edges.j]
            ids = keep.cumsum() - 1
            edges = Edges(ids[edges.i[take]], ids[edges.j[take]], edges.rule)
            with torch.inference_mode():
                fine = keep_rows(fine, np.flatnonzero(take))
    sparse = Path(init_dir) / "sparse" / "0"
    scene_dir = Path(data_root) / scene
    in_hw = photos.init_hw or photos.trunk_hw
    wh0 = photos.run_wh if labels is None and not p.own_pixels else None
    write_init(geo, names, wh0, in_hw, sparse, p, scene_dir, photo_wh, labels=labels)
    omega = None
    if p.rolling_shutter:
        poses = geo.world_from_cam.double().cpu().numpy()
        omega = rs_omega(poses, names)

    wh = np.array([wh0] * len(names) if wh0 else photo_wh)
    output = FrontEndOutput(
        names=tuple(names),
        store_hw=photos.store_hw,
        edges=edges.as_array().astype(np.int64),
        warp=fine.warp,
        certainty=fine.certainty[..., 0],
        depth=_stored_depth(geo.depth),
        depth_conf=geo.depth_conf.half(),
        map_names=tuple(names),
        image_size_wh=wh,
        crop_ltwh=np.concatenate([np.zeros_like(wh), wh], 1),
        sparse_dir=sparse,
        gate=(edges.i, edges.j),
        rs_omega=omega,
        codec_floor=contract.codec_floor,
        store_contract=contract,
    )
    timings = {
        "prep_s": matching - waiting,
        "image_wait_s": sum(photos.source.wait_s),
        "edges_s": edges_s,
        "trunk_decode_s": decoded - matching,
        "refine_s": end - refining,
        "match_s": end - matching,
    }
    if select is not None:
        timings["pairs"] = len(pairs)
    if not dense:
        return output, FrontEndRecord(edges, timings)
    # the dense chain's matches: the finest refiner matches, or the dense BA's own grid
    grid = output
    if full is not None:
        grid = replace(
            output,
            store_hw=tuple(full.warp.shape[1:3]),
            warp=full.warp,
            certainty=full.certainty[..., 0],
            store_contract=None,
        )
    colors = [photos.hr_canvas[n] for n in photos.names]
    if grid.store_hw != photos.hr_hw:
        import cv2

        wh = grid.store_hw[::-1]
        colors = [cv2.resize(c, wh, interpolation=cv2.INTER_AREA) for c in colors]
    return output, FrontEndRecord(edges, timings, grid, colors)


def match_photos(
    fe: FrontEnd,
    photos: SceneImages,
    scene: str,
    rule: EdgeRule,
    device: str,
    *,
    video: bool = False,
    reverses: bool = False,
    host_room: bool = False,
    slot_budget: int | None = None,
) -> tuple[InitGeometry, Edges, Matches]:
    """A photo collection, or a video whose rule reads the init: one trunk forward over
    every image gives the init and the tokens, `rule` the edges, and the matcher decodes
    them into coarse matches. `reverses`: then those of the reverse edges the graph
    lacks (`with_reverses`). `host_room`: the matches in pinned host memory where the
    device cannot take them (`decode_room`). The images of a trunk that reads them
    there (`Trunk.host_images`) stay on the host. `slot_budget`: cap the matcher's
    local view cache where it supports a byte budget."""
    n, start, batches = len(photos.names), 0, {}
    on_host = getattr(fe.trunk, "host_images", False)
    if on_host:
        need = fe.trunk.host_bytes(n, photos.init_hw or photos.trunk_hw)
        admit_host("the trunk's lean forward", need, views=n)
    for names in photos.source.chunks:
        images, init = photos.take(names, "cpu" if on_host else device)
        for key, batch in {"images": images, **init}.items():
            if key not in batches:
                batches[key] = batch.new_empty((n, *batch.shape[1:]))
            batches[key][start : start + len(names)] = batch
        start += len(names)
    del images, init, batch
    tokens, geo = fe.trunk.run(batches.pop("images"), **batches)
    del batches
    edges = select_edges(rule, scene, photos.names, geo, video=video, device=device)
    pairs = with_reverses(edges.i, edges.j)[0] if reverses else edges.as_array()
    cache = fe.matcher.view_caches(tokens)
    del tokens
    if host_room and on_host:
        _free_host()  # pinned streams and queries before the match store
    room = decode_room(fe.matcher, cache, len(pairs), device) if host_room else None
    options = {} if room is None else {"out": room}
    if slot_budget is not None and getattr(fe.matcher, "supports_slot_budget", False):
        options["slot_budget"] = slot_budget
    coarse = fe.matcher.decode(
        cache, torch.from_numpy(pairs).long(), chunk=DECODE_CHUNK, **options
    )
    return geo, edges, coarse


def match_video(
    fe: FrontEnd,
    p: PipelinePreset,
    photos: SceneImages,
    scene: str,
    rule: EdgeRule,
    device: str,
    *,
    reverses: bool = False,
) -> tuple[InitGeometry, Edges, Matches]:
    """A video: the trunk over chunks of `p.trunk_chunk` images (the keyframe core and a
    block of neighbours, `chunks.plan_chunks`), each edge decoded in the smallest chunk
    that holds both its views, the chunks' geometries (computed on the CPU) merged into
    chunk 0's gauge. `reverses`: the graph must hold each edge's reverse."""
    n = len(photos.names)
    if getattr(fe.trunk, "single_forward", False):
        raise ValueError(
            f"{type(fe.trunk).__name__} cannot run in video chunks, use overlap pairs"
        )
    edges = select_edges(rule, scene, photos.names, None, video=True)
    core = core_indices(n, p.trunk_core)
    if edges.core is not None and edges.core.tolist() != core:
        raise ValueError("the view graph's keyframes are not the trunk's chunk core")
    pairs = edges.as_array()
    if reverses and len(with_reverses(edges.i, edges.j)[0]) > len(pairs):
        raise refuse_setting(
            f"preset {p.name}",
            f"cycle_filter on the edges of {edges.rule!r}",
            "a video in trunk chunks decodes the graph's own edges, and this one lacks "
            "some edge's reverse the gate reads",
            "use a graph with both directions of every pair, or "
            "--set matching.cycle_filter_px=null",
        )
    chunks, owner, blocks = plan_chunks(n, pairs, p.trunk_chunk, core, p.trunk_overlap)
    merge = ChunkGeometryMerge(chunks, n, blocks)
    warp = certainty = None
    for k, chunk in enumerate(chunks):
        images, init = photos.take([photos.names[v] for v in chunk], device)
        tokens, geo = fe.trunk.run(images, geometry_device="cpu", **init)
        del images, init
        _free(device)
        rows = np.flatnonzero(np.asarray(owner) == k)
        if len(rows):
            # a view's position in the chunk, which is sorted
            local = torch.from_numpy(np.searchsorted(chunk, pairs[rows]))
            coarse = fe.matcher.decode(
                fe.matcher.view_caches(tokens), local, chunk=DECODE_CHUNK
            )
            if warp is None:
                warp = coarse.warp.new_empty((len(pairs), *coarse.warp.shape[1:]))
                certainty = coarse.certainty.new_empty(
                    (len(pairs), *coarse.certainty.shape[1:])
                )
            warp[rows], certainty[rows] = coarse.warp, coarse.certainty
            del coarse
        merge.add(k, geo)
        del tokens, geo
        _free(device)
    geo, scales = merge.finish()
    log.info(
        "%d trunk chunks %s, Sim(3) scales %s",
        len(chunks),
        [len(c) for c in chunks],
        [round(s, 4) for s in scales],
    )
    return geo, edges, Matches(warp, certainty, "logit")


def admit_host(name: str, nbytes: int, *, views: int) -> None:
    """The solver's host admission, refused in views: how many fit at this density."""
    try:
        solver_admit_host(name, nbytes)
    except Refused as refused:
        if not hasattr(refused, "available"):  # the host accounting is unreadable
            raise
        fit = refused.available * views // nbytes
        raise refuse_setting(
            name,
            f"{views} views ({nbytes / 2**30:.3f} GiB)",
            f"about {fit} views fit at this edge density",
            "use fewer views or fewer edges per view",
        ) from None


def refine_matches(
    fe: FrontEnd,
    p: PipelinePreset,
    photos: SceneImages,
    pairs: np.ndarray,
    coarse: Matches,
    store_transform,
    device: str,
    full_matches: bool,
    room=None,
    scratch=None,
) -> tuple[Matches, Matches | None]:
    """The coarse matches of the edges `pairs` [E, 2] refined on the canvas, and on the
    larger HR canvas where the preset has one, into the probabilities the BA weighs.
    `store_transform` applies the preset's certainty floors as each batch is stored
    (None: the matches as refined). `full_matches`: also keep the
    finest HR matches of every edge in host memory or mapped in `scratch`, copied
    as each batch is refined (the second return, else None). `room`: the host tensors
    the refined matches are written to (`refine_room`). With `_caches_features` the
    view features are computed as the batches need them, and the coarse matches may be
    on the host."""
    names, place = photos.names, {}
    if room is not None:
        place["out"] = room
    if not _caches_features(fe, p):
        canvas = torch.empty((len(names), 3, *photos.canvas_hw), device=device)
        for k, name in enumerate(names):
            canvas[k] = _as_float(photos.canvas[name])
        photos.canvas.clear()
        features = fe.refiner.view_features(canvas)
        del canvas
    else:
        if coarse.warp.device.type != torch.device(device).type:
            place["device"] = device
        cells = 0 if place else len(pairs) * photos.store_hw[0] * photos.store_hw[1]
        asked = _feature_cache_bytes(p)
        budget = feature_cache_budget(asked, device, cells * MATCH_BYTES)
        log.info(
            "refiner feature cache %.2f GiB (asked %.2f), matches on the %s",
            budget / 2**30,
            p.feature_cache_gib,
            "host" if place else "device",
        )

        def canvas(a, b):
            return torch.stack([_as_float(photos.canvas[n]) for n in names[a:b]])

        features = fe.refiner.feature_cache(
            canvas,
            len(names),
            device=device,
            budget_bytes=budget,
            plan_bytes=cache_plan_bytes(asked, device),
        )
    hr = {}
    if p.hr_scale is not None:

        def hr_image(v):
            image = torch.from_numpy(photos.hr_canvas[names[v]]).to(device)
            return image.permute(2, 0, 1).float().div_(255.0)

        hr = {
            "hr_images": hr_image,
            "hr_hw": photos.hr_hw,
            "hr_strides": p.hr_refiner_strides,
            "hr_feature_cache": p.hr_feature_cache,
        }
    full = None
    if full_matches:
        stride = min(p.hr_refiner_strides)
        h, w = photos.hr_hw
        shape = (len(pairs), h // stride, w // stride)
        pinned = _cuda(device)
        if pinned:  # cached blocks nothing holds (a failed scene's) count as free
            _free_host()
        warp, certainty = _full_buffers(shape, pinned, len(names), scratch)
        full = Matches(warp, certainty, "probability")
        hr["full_matches"] = full
    fine = fe.refiner.refine(
        features,
        photos.canvas_hw,
        torch.from_numpy(pairs).long(),
        coarse,
        stride=p.canvas_stride,
        chunk=p.refine_chunk,
        store_transform=store_transform,
        **place,
        **hr,
    )
    photos.canvas.clear()
    if fine.kind != "probability":
        raise ValueError(f"refined certainty is a {fine.kind}, want a probability")
    return fine, full


@torch.inference_mode()  # (the refiner's matches are inference tensors)
def filter_matches(
    gate: CycleFilter,
    rule: EdgeRule,
    n_views: int,
    fine: Matches,
    edges: Edges,
    reverse: np.ndarray,
    wh: tuple[int, int],
    store,
    device: str,
) -> tuple[Matches, Edges]:
    """`gate` on the refined matches `fine`: those of `edges`, then the reverses they
    lack (edge e's at `reverse[e]`). A cell that fails gets certainty 0, the edges with
    few passing cells go (`keep_matched`), and the rest move in place to the front
    through `store`, the preset's certainty floors. -> (their matches, the edges)."""
    certainty = fine.certainty[..., 0]
    passing, certain = gate.apply(fine.warp, certainty, reverse, wh, device=device)
    stats = {
        **vars(gate),
        "wh": wh,
        "certain_cells": certain,
        "passing_cells": int(passing.sum()),
        "reverses": fine.n_edges - len(reverse),
    }
    edges, keep = keep_matched(rule, edges, n_views, passing, {"cycle_filter": stats})
    kept = np.flatnonzero(keep)
    for a in range(0, len(kept), 256):  # kept[t] >= t: no read after its overwrite
        at = torch.as_tensor(kept[a : a + 256], device=fine.warp.device)
        warp, certainty = fine.warp[at], fine.certainty[at]  # (copies)
        rows = slice(a, a + len(at))
        out = fine.warp[rows], fine.certainty[rows]
        if warp.device.type == torch.device(device).type:
            store(warp, certainty, *out)
            continue
        # matches in host memory: the floors on the device, as on the resident ones
        warp, certainty = warp.to(device), certainty.to(device)
        held = torch.empty_like(warp), torch.empty_like(certainty)
        store(warp, certainty, *held)
        for host, t in zip(out, held):
            host.copy_(t)
    n = len(kept)
    return replace(fine, warp=fine.warp[:n], certainty=fine.certainty[:n]), edges


def _caches_features(fe: FrontEnd, p: PipelinePreset) -> bool:
    """Whether the refiner computes the view features as the batches need them, and then
    takes matches in host memory: the preset's `feature_cache_gib` and a refiner that
    has the cache (`Refiner` asks neither of one)."""
    return p.feature_cache_gib is not None and hasattr(fe.refiner, "feature_cache")


def _feature_cache_bytes(p: PipelinePreset) -> int:
    return int(p.feature_cache_gib * 2**30)


def _video_cache_bytes(p: PipelinePreset) -> int | None:
    """The per-stage cache budget of a whole-sequence large video."""
    if p.video and p.trunk_chunk is None and p.feature_cache_gib is not None:
        return _feature_cache_bytes(p)
    return None


def _as_float(image: np.ndarray) -> torch.Tensor:
    """A uint8 image [H, W, 3] as float [3, H, W] in [0, 1]."""
    # numpy's float division: no torch thread team per image
    unit = np.divide(image, np.float32(255.0), dtype=np.float32)
    return torch.from_numpy(unit).permute(2, 0, 1)


def _write_edges(out: Path, names, edges: Edges) -> None:
    (out / "edges.json").write_text(json.dumps(edges.summary(), indent=2))
    np.savez(
        out / "edges.npz",
        i=edges.i,
        j=edges.j,
        names=np.array(names),
        rule=np.array(edges.rule),
    )


def _sync(device: str) -> float:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _cuda(device: str) -> bool:
    return str(device).startswith("cuda")


def _stored_depth(depth):
    """Keep feed-forward depths wide if any finite value exceeds the half range.
    Solved depths never pass through this conversion."""
    limit = torch.finfo(torch.float16).max
    if any(
        bool((torch.isfinite(x) & (x.abs() > limit)).any()) for x in depth.split(64)
    ):
        return depth
    return depth.half()


def _full_buffers(shape, pinned, views, scratch):
    """Keep room for the bank and ordered calibration buffers. If the matches
    would displace them, map the same tensors in a temporary file beside the
    output. The mapping lives until its tensor's last reader."""
    cells = views * shape[1] * shape[2]
    try:
        admit_host(
            "full matches", _full_match_bytes(shape, pinned) + 40 * cells, views=views
        )
    except Refused:
        if scratch is None:
            raise
        admit_host("dense maps", 40 * cells, views=views)
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        nbytes = _full_match_bytes(shape, False)
        # Keep space for the NPZs and point cloud, and a tenth of free space.
        free = shutil.disk_usage(scratch).free
        if nbytes + 64 * cells > free * 9 // 10:
            raise refuse_setting(
                "full matches",
                f"{nbytes} bytes under {scratch}",
                f"{free} free bytes including outputs",
                "use a larger output volume",
            )
        log.info("mapping %d bytes of full matches under %s", nbytes, scratch)
        with tempfile.TemporaryFile(dir=scratch) as f:
            os.posix_fallocate(f.fileno(), 0, nbytes)
            a = torch.from_numpy(
                np.memmap(f, dtype=np.float32, mode="r+", shape=nbytes // 4)
            )
            warp, certainty = a.split([2 * a.numel() // 3, a.numel() // 3])
            return warp.view(*shape, 2), certainty.view(*shape, 1)
    return tuple(
        torch.empty((*shape, k), dtype=torch.float32, pin_memory=pinned) for k in (2, 1)
    )


def _full_match_bytes(shape, pinned: bool) -> int:
    """The host bytes of the full matches of `shape` (edges, H, W): a warp of two and a
    certainty of one float32 a cell, each pinned tensor as torch's caching pinned
    allocator takes it (`_pinned_bytes`)."""
    sizes = [int(np.prod(shape)) * k * torch.float32.itemsize for k in (2, 1)]
    return sum(_pinned_bytes(n) if pinned else n for n in sizes)


_PINNED_LIMITS = re.compile(
    r"\b(?:pinned_max_round_threshold_mb|pinned_max_cached_size_mb)\s*:\s*(\d+)"
)


def _pinned_bytes(n: int) -> int:
    """`n` bytes as torch's caching pinned allocator takes them: rounded up to a power
    of two, unless `n` is over its rounding threshold or its largest cached block
    (`pinned_max_round_threshold_mb`, `pinned_max_cached_size_mb` of the allocator
    settings), which it takes as asked."""
    read = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    limits = [int(mb) << 20 for mb in _PINNED_LIMITS.findall(read() if read else "")]
    if n <= 0 or any(n > limit for limit in limits):
        return n
    return 1 << (n - 1).bit_length()


def _free_host() -> None:
    """Pinned host blocks no tensor holds back to the system: the caching host
    allocator keeps a freed block (its size rounded up to a power of two) otherwise."""
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


def _free(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
