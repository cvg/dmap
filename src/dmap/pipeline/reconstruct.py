# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Recover cameras, depths and point clouds from a photo collection or one video."""

from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pycolmap

import numpy as np
import torch

import dmap.ba as dense
import dsolve
from dsolve.compiler.kernel.backend import cuda_arch, prepare_lowering
from dmap.eval.metrics import umeyama_sim3
from dsolve.cameras import MODELS
from dsolve.geometry import AnchoredDepth, InvDepth

from . import scene, solve
from dmap.config import dump, load
from .edges import largest_component
from .frontend import resolve
from .image_source import HEIF, load_image, photo_info
from .init import LENSES
from .large_scene import stream_adjustment
from dmap.methods import DEFAULT, method
from .orientation import original_pixels, turn_cameras
from .presets import camera_note
from .resolution import (
    SHARING,
    CameraOptions,  # noqa: F401 - camera inspection API
    resolve_scene,
)

MIN_SUPPORT = 1 / 16  # Fraction of one match grid, calibrated on ETH3D.
MODEL_NAMES = method(DEFAULT).models
#: the classes `prepare` compiled in this process, by device, the last
#: used first: the scenes after the first prepare on them and build no kernel
CLASSES: list = []
KEPT_CLASSES = 8  # the least recently used class goes past this many
#: the device bytes a match takes from the inputs to the residual check, where the rows
#: stay beside the solver's copy (1,047 photos and 372M matches peaked at 44.4 GiB,
#: 115 a match without the models)
SOLVE_BYTES = 128
#: the matches `reprojected` checks at a time, about 1 GiB of device memory
CHECK_MATCHES = 1 << 21
_CLASSES_LOCK = threading.Lock()
#: the front-end models `front_end` loaded in this process, of one trunk, by what
#: selects each (`scene.load_front_end`'s `held`): a request after the first of that
#: trunk loads none
HELD_MODELS: dict = {}
_MODELS_LOCK = threading.Lock()


def sample(items, limit):
    """Even spacing, retaining the first and last image."""
    if limit is None or len(items) <= limit:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, limit).round().astype(int)]


def refuse_raw(path):
    if path.suffix.lower() == ".dng":
        raise ValueError(f"Cannot read full DNG image {path}. Export to TIFF or JPEG")


def ignore_photo_path(rel):
    return any(
        part.startswith(".")
        or part.lower() in {"mask", "masks", "__macosx", "thumbs.db", "desktop.ini"}
        for part in rel.parts
    )


def photo_headers(folder, limit=None, progress=print):
    headers, skipped = {}, defaultdict(list)
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if ignore_photo_path(rel) or not path.is_file():
            continue
        if rel.suffix.lower() == ".dng":  # opens as its small preview: skip as raw
            skipped[".dng"].append(str(rel))
            continue
        try:
            headers[rel.as_posix()] = photo_info(path)
        except (OSError, ValueError, ImportError, SyntaxError, TypeError):
            skipped[path.suffix.lower() or "(no suffix)"].append(str(rel))
    for suffix, files in skipped.items():
        progress(f"Skipped {len(files)} {suffix} files: {', '.join(files)}")
    if HEIF.intersection(skipped):
        raise ValueError("HEIC/HEIF unreadable. Run pip install pillow-heif")
    for parent, count in Counter(Path(n).parent for n in headers).items():
        if parent != Path("."):
            progress(f"{parent}: {count} images")
    if len(headers) < 2:
        if ".dng" in skipped:
            refuse_raw(Path(skipped[".dng"][0]))
        raise ValueError("Provide at least two overlapping JPEGs or PNGs")
    names = sample(sorted(headers), limit)
    if len(names) < len(headers):
        progress(f"Using {len(names)} of {len(headers)} photos")
    return {n: headers[n] for n in names}


def extract_frames(video, folder, fps, limit=None, progress=print):
    """Sample source frame indices with OpenCV after checking the disk budget."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (rate > 0 and total > 0 and math.isfinite(rate + total)):
            raise ValueError(f"Cannot read {video}. Convert to a constant-rate MP4")
        step = max(1, rate / fps)
        frames = np.arange(0, total, step).round().astype(int)
        take = sample(frames[frames < total], limit)
        pixels = cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        disk = len(take) * (pixels * 3.1 + 4096)
        progress(f"Extracting {len(take)} frames, allow {disk / 1e6:.1f} MB for PNGs")
        if disk > shutil.disk_usage(folder.parent).free:
            raise ValueError("Insufficient disk. Lower --fps or use --max-images")
        folder.mkdir()
        i = -1
        for target in take:
            while i < target:
                if not cap.grab():
                    raise OSError(f"Missing frame {target}. Re-encode {video}")
                i += 1
            ok, frame = cap.retrieve()
            if not ok or not cv2.imwrite(str(folder / f"{i:08d}.png"), frame):
                raise OSError(f"Cannot save frame {i}. Check {video} and free disk")
        return rate
    finally:
        cap.release()


def model_files(model, weights):
    """Check the three checkpoints for a model. No network access. The refiner runs on
    this package's fused kernels."""
    try:
        if model == "loopmap":
            resolve("dmap.matcher.backends.loopmap:upstream")()
        files = resolve("dmap.matcher.weights:pipeline_files")(model, Path(weights))
    except (ImportError, FileNotFoundError, ValueError) as exc:
        if model != "loopmap":
            raise
        install = resolve("dmap.matcher.backends.loopmap:INSTALL")
        hint = "" if install in str(exc) else f"\n{install}"
        raise type(exc)(f"{exc}{hint}\nor use --model pi4") from exc
    return dict(files, refiner_compile="fused")


def connected(names, edges, supported, progress, reason):
    keep = largest_component(len(names), edges[supported])
    if keep.sum() < 2:
        sample_names = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
        raise ValueError(
            f"No overlap ({reason}) among {sample_names}. Add overlapping photos"
        )
    for n, k in zip(names, keep):
        if not k:
            progress(f"Excluded {n} ({reason})")
    return keep


def matched_inputs(fe, p, folder, photos, init, known, device="cuda", progress=print):
    """Use supported matches to select the views before sharing intrinsics."""
    names = list(photos.sizes)
    splits = []

    def select(K, edges, certainty):
        fraction = (
            torch.cat(
                [
                    (part.flatten(1) > 0.75).float().mean(1)
                    for part in certainty.split(256)
                ]
            )
            .cpu()
            .numpy()
        )
        keep = connected(
            names, edges, fraction >= MIN_SUPPORT, progress, "weak matches"
        )
        focal = (K[:, 0, 0] * K[:, 1, 1]).sqrt().cpu().numpy()
        labels = list(photos.labels)
        by_label = defaultdict(list)
        for i in np.flatnonzero(keep):
            by_label[labels[i]].append(i)
        for label, indices in by_label.items():
            if len(indices) < 2:
                continue
            lo, hi = min(focal[indices]), max(focal[indices])
            if hi <= 1.15 * lo:
                continue
            if photos.infer_cameras:
                for i in indices:
                    labels[i] = (*label, i)
                members = [names[i] for i in indices]
                splits.append({"images": members, "focal_ratio": float(hi / lo)})
                more = f" and {len(members) - 1} more" if len(members) > 1 else ""
                progress(
                    f"Split camera into {len(indices)} cameras (predicted focal "
                    f"range {hi / lo:.2f}x, possible zoom): {members[0]}{more}, "
                    "listed in metrics.json camera_splits. Pass --cameras single "
                    "to keep one camera"
                )
            elif known is None:
                progress(
                    f"Possible zoom near {names[indices[0]]}. Try --cameras per-image"
                )
        return keep, [l for l, k in zip(labels, keep) if k]

    output, record = scene.run_front_end(
        fe, p, folder, "", init, frame=photos.frame, select=select, device=device
    )
    # Keep host matches on the host. The solver loads them into its own storage.
    build = None if device == "cpu" else output.warp.device
    if build is not None and stream_adjustment(output, device, SOLVE_BYTES):
        # Matches that fit beside the refiner can leave too little room for BA.
        build = torch.device("cpu")
        output = replace(
            output, warp=output.warp.cpu(), certainty=output.certainty.cpu()
        )
        scene._free(device)
    d = dense.front_end_inputs(output, p.ba, device=build)
    del output
    if build is not None and build.type == "cpu":
        scene._free_host()
    d = original_pixels(d, photos.frame)
    if known is not None:
        lookup = dict(zip(sorted(set(photos.labels)), known))
        used = dict(zip(names, photos.labels))
        params = np.stack([lookup[l] for l in sorted({used[n] for n in d.names})])
        cameras = replace(d.cameras, params=params)
        d = replace(d, pixel_rc=d._stored_rc, cameras=cameras)
    return d, record.timings, splits


def prepare(problem, *, device="cuda") -> dsolve.Scene:
    """`problem` prepared on the first class of `CLASSES` that binds it, else on a
    class compiled for it, kept for the scenes after it. Whether a class serves a
    scene is the engine's own judgement, its prepare's bind (the class key, the
    labels and the data's admissions): a scene of another view count, camera count
    or image size binds the class it shares a declaration with, any other is refused
    and compiles its own."""
    at = str(torch.device(device))
    with _CLASSES_LOCK:
        for i, (where, compiled) in enumerate(CLASSES):
            if where != at:
                continue
            try:
                bound = compiled.prepare(problem)
            except dsolve.Refused:  # (another declaration's class)
                continue
            CLASSES.insert(0, CLASSES.pop(i))
            return bound
        compiled = dsolve.compile(problem, device=device)
        bound = compiled.prepare(problem)
        CLASSES.insert(0, (at, compiled))
        del CLASSES[KEPT_CLASSES:]
        return bound


def front_end(p, files, device="cuda") -> scene.FrontEnd:
    """The front end of `files` (`model_files`) for the preset `p` on `device`, its
    models those `HELD_MODELS` holds, the others loaded into it."""
    with _MODELS_LOCK:
        return scene.load_front_end(p, **files, device=device, held=HELD_MODELS)


class _Matches(SimpleNamespace):
    """A chunk of matches as `Reprojection.residual` reads it: values, no tangents."""

    def landmark(self):
        return [self.inverse_depth], None

    def vartype(self, role):
        return self.camera if role.endswith("camera") else None

    def value(self, role):
        return self.values[role]

    def tangent(self, role):
        return None

    def anchor_pixel(self):
        return self.pixel

    def data(self, name, size=None):
        return self.uv

    def image_size(self, role):
        return self.size


@torch.no_grad()
def reprojected(d, ba, result, limit, device="cuda"):
    """(O,) bool beside `d.certainty`: the matches with a certainty above 0 that the
    solution reprojects validly and within `limit` pixels, by the BA's own residual in
    fp64, `CHECK_MATCHES` at a time."""

    def on(x, dtype=torch.float64):
        return torch.as_tensor(x).to(device=device, dtype=dtype)

    pose = on(solve.pose_rows(d, result)[1])
    camera = on(camera_rows(d, result).params[d.camera_of_view])
    size, target = on(d.image_size()), on(d.edges[:, 1], torch.int64)
    depth = result.solution["depth"].reshape(-1)
    degree, cells = d.edges_per_view(), d.pixels_per_view()
    edges, pixels, ends = (
        np.r_[0, np.cumsum(n)] for n in (degree, cells, degree * cells)
    )
    certainty = torch.as_tensor(d.certainty)
    good = torch.zeros_like(certainty, dtype=torch.bool)
    a = 0
    while a < d.n_views:
        # Whole hosts, at least one.
        b = int(np.searchsorted(ends, ends[a] + CHECK_MATCHES, side="right")) - 1
        b = max(a + 1, b)
        lm, obs = slice(pixels[a], pixels[b]), slice(ends[a], ends[b])
        host = on(d.host_of_pixel[lm], torch.int64)
        n = on(degree, torch.int64)[host]
        row = torch.arange(len(host), device=device).repeat_interleave(n)
        host = host[row]
        at = torch.arange(len(row), device=device) - (n.cumsum(0) - n)[row]
        to = target[on(edges, torch.int64)[host] + at]
        found = ba.reprojection.residual(
            _Matches(
                landmark_kind=AnchoredDepth(InvDepth()),
                inverse_depth=on(depth[lm])[row],
                pixel=on(d.pixel_xy[lm])[row].unbind(1),
                uv=on(d.match_uv[obs]).unbind(1),
                size=size[to].unbind(1),
                camera=ba.camera,
                values={
                    "host": pose[host].unbind(1),
                    "target": pose[to].unbind(1),
                    "host_camera": camera[host].unbind(1),
                    "target_camera": camera[to].unbind(1),
                },
            )
        )
        u, v = found.rows
        ok = found.valid & (u * u + v * v <= limit**2)
        good[obs] = ok.to(good.device) & (certainty[obs] > 0)
        a = b
    return good


def register(d, ba, names, progress, device="cuda", models=()):
    """Solve BA and register views connected by well-reprojected matches."""

    def declare(d):
        problem = dense.dense_ba(d, ba)
        if models and ba.camera.free:
            own = set(ba.camera.camera_model.dist)
            extra = [own - set(MODELS[m].dist) for m in models]
            problem.families["camera"].constant = np.array(
                [[p in held for p in ba.camera.free] for held in extra]
            )
        return problem

    with prepare(declare(d), device=device) as prepared:
        result = dense.DenseResult(prepared.solve())
    limit = dict(ba.phases[-1].values).get("cap", 5) if ba.phases else 5
    good = reprojected(d, ba, result, limit, device)
    degree = d.edges_per_view()
    runs = good.split((degree * d.pixels_per_view()).tolist())
    counts = (
        torch.cat([x.view(-1, int(n)).sum(0) for x, n in zip(runs, degree) if n])
        .cpu()
        .numpy()
    )
    support = np.zeros((d.n_views, d.n_views), dtype=np.int64)
    support[tuple(d.edges.T)] = counts
    support = support + support.T
    strong = support >= MIN_SUPPORT * math.prod(d.grid_hw)
    keep = connected(
        d.names, d.edges, strong[tuple(d.edges.T)], progress, "poor reprojection"
    )
    stats = {
        n: {"observations": 0, "neighbours": 0, "registered": False} for n in names
    }
    for n, row, adj, k in zip(d.names, support, strong, keep):
        stats[n] = {
            "observations": int(row.sum()),
            "neighbours": int(adj.sum()),
            "registered": bool(k),
        }
    return result, good, keep, stats


def camera_rows(d, result):
    values = result.solution.values
    if "camera" not in values:
        return d.cameras
    params = values["camera"].detach().double().cpu().numpy()
    return replace(d.cameras, params=params.reshape(d.cameras.params.shape))


@dataclass(frozen=True)
class Reconstruction:
    """Registered world-from-camera rows by name, COLMAP cameras and RGB points."""

    poses: dict[str, np.ndarray]
    cameras: dict[str, pycolmap.Camera]
    points: np.ndarray
    colors: np.ndarray
    summary: dict


def write_depths(out, d, result, keep, frame, colors, progress):
    """Write registered z-depth maps in photo order and fuse on the matching grid."""
    from dmap.depth.frozen import write_fused_cloud
    from dmap.depth.kernels import runs_on

    inverse = result.solution["depth"].flatten()
    depths = inverse.new_zeros((d.n_views, *d.grid_hw), dtype=torch.float32)
    z = inverse.float().reciprocal()
    depths[d.host_of_pixel, *d.pixel_rc.T] = torch.where(
        torch.isfinite(z) & (z > 0), z, 0
    )
    for i in np.flatnonzero(keep):
        name = d.names[i]
        path = out / "depth" / (name + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.rot90(depths[i].cpu().numpy(), -frame.rotation(name)))
    # The projective caster takes one grid shape and perspective lenses.
    if not runs_on(depths.device):
        progress("Skipped points.ply. Fusion needs CUDA.")
        return None
    views = np.array([n in frame.turned for n in d.names])
    poses, cameras = turn_cameras(
        solve.pose_rows(d, result)[1],
        camera_rows(d, result),
        d.camera_model,
        d.camera_of_view,
        views,
        frame.turn,
    )
    ids = d.camera_of_view[keep]
    try:
        count = write_fused_cloud(
            out / "points.ply",
            depths[keep],
            colors,
            poses[keep],
            d.camera_model,
            cameras.params[ids],
            cameras.image_size[ids],
        )
    except dsolve.Refused as error:
        if error.codes != ("not_built",):
            raise
        progress(f"Skipped points.ply. {error}")
        return None
    progress(f"Wrote {count} fused points to {out / 'points.ply'}")
    return count


def write_model(path, d, result, keep, good, progress, colors, models=()):
    """Sample up to 512 depths per host with their inlier target measurements."""
    import pycolmap as pc

    model = pc.Reconstruction()
    final = camera_rows(d, result)
    poses, cameras = {}, {}
    for c in np.unique(d.camera_of_view[keep]):
        w, h = final.image_size[c].astype(int)
        params = final.params[c]
        lens = models[c] if models else d.camera_model
        if lens != d.camera_model:
            params = dense.convert_camera(d.camera_model, params, lens)
        cam = pc.Camera(camera_id=c + 1, model=lens, width=w, height=h, params=params)
        model.add_camera_with_trivial_rig(cam)
        count = np.count_nonzero(d.camera_of_view[keep] == c)

        def focal(row, model):
            return "/".join(f"{v:.1f}" for v in row[: len(MODELS[model].focal)])

        progress(
            f"Camera {c + 1} ({lens}), {count} images, {w}x{h}, "
            f"focal {focal(d.cameras.params[c], d.camera_model)} -> "
            f"{focal(params, lens)} px"
        )
    rows = solve.pose_rows(d, result)[1]
    for i in np.flatnonzero(keep):
        name, row = d.names[i], rows[i]
        cid = int(d.camera_of_view[i]) + 1
        poses[name], cameras[name] = row, model.cameras[cid]
        pose = pc.Rigid3d(np.column_stack((row[:9].reshape(3, 3), row[9:])))
        image = pc.Image(name=name, camera_id=cid, image_id=i + 1)
        model.add_image_with_trivial_frame(image, pose.inverse())

    path.mkdir(parents=True)
    model.write_binary(str(path))
    seen_views, seen_at, seen_ids, points, tints = [], [], [], [], []
    count = np.zeros(d.n_views, np.int64)  # each view's observations so far
    total = 0
    records = (path / "points3D.bin").open("wb")
    records.write(bytes(8))  # the number of points, known at the end
    # Only the sampled pixels need observation offsets.
    degree = d.edges_per_view()
    starts = np.cumsum(degree * d.pixels_per_view())
    inverse = result.solution["depth"].flatten()
    for i, rgb in zip(np.flatnonzero(keep), colors, strict=True):
        a, b = np.searchsorted(d.host_of_pixel, [i, i + 1])
        take = np.arange(a, b, max(1, math.ceil((b - a) / 512)))
        targets = d.edges[d.edges[:, 0] == i, 1]
        offsets = starts[i] - (b - take) * degree[i]
        obs = offsets[:, None] + np.arange(len(targets))
        ok = good[obs].cpu().numpy() & keep[targets]
        uv = torch.as_tensor(d.match_uv)[obs].cpu().numpy()
        xy = torch.as_tensor(d.pixel_xy)[take].cpu().numpy()
        z = inverse[take].double().reciprocal().cpu().numpy()
        name = d.names[i]
        rays = cameras[name].cam_from_img(xy)
        pose = model.images[i + 1].cam_from_world().inverse()
        xyz = pose * (np.column_stack((rays, np.ones(len(z)))) * z[:, None])
        j = np.flatnonzero(ok.any(1) & np.isfinite(xyz).all(1))
        # A track is the host's pixel, then its matches in the inlier targets.
        views = np.r_[i, targets]
        seen = np.column_stack((np.ones(len(j), bool), ok[j]))
        at = np.concatenate((xy[j, None], uv[j]), 1)
        ids = total + 1 + np.arange(len(j))
        tint = rgb[tuple(np.asarray(d.pixel_rc[take[j]]).T)]
        index = count[views] + seen.cumsum(0) - 1
        records.write(point_records(ids, xyz[j], tint, views, index, seen))
        count[views] += seen.sum(0)
        total += len(j)
        seen_views.append(np.broadcast_to(views, seen.shape)[seen])
        seen_ids.append(np.broadcast_to(ids[:, None], seen.shape)[seen])
        seen_at.append(at[seen])
        points.append(xyz[j])
        tints.append(tint)
    records.seek(0)
    records.write(np.uint64(total).tobytes())
    records.close()
    write_observations(path / "images.bin", seen_views, seen_at, seen_ids)
    return poses, cameras, np.concatenate(points), np.concatenate(tints)


def point_records(ids, xyz, rgb, views, index, seen) -> bytes:
    """The records in COLMAP's points3D.bin of the points `ids` [N], each on the
    `views` [V] where `seen` [N, V], as the observation `index` [N, V] of the view."""
    head = np.empty(
        len(ids),
        [("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8")]
        + [("length", "<u8")],
    )
    head["id"], head["xyz"], head["rgb"], head["error"] = ids, xyz, rgb, -1
    head["length"] = seen.sum(1)
    track = np.empty(seen.shape, [("image", "<u4"), ("index", "<u4")])
    track["image"], track["index"] = views + 1, index
    rows = [np.frombuffer(x.tobytes(), np.uint8) for x in (head, track)]
    rows = np.column_stack([x.reshape(len(ids), -1) for x in rows])
    kept = np.ones(rows.shape, bool)
    kept[:, head.itemsize :] = seen.repeat(track.itemsize, 1)
    return rows[kept].tobytes()


def write_observations(path, views, at, ids):
    """Add to `path`, an images.bin written without points, the observations `at` of
    the points `ids` in `views`, each a list of arrays in the order of the points."""
    views = np.concatenate(views)
    order = np.argsort(views, kind="stable")
    rows = np.empty(len(order), [("at", "<f8", 2), ("id", "<u8")])
    rows["at"] = np.concatenate(at)[order]
    rows["id"] = np.concatenate(ids)[order]
    views, old, begin = views[order], path.read_bytes(), 8
    with path.open("wb") as file:
        file.write(old[:8])  # the number of images
        while begin < len(old):  # id, pose, camera id, name, number of points
            view = int.from_bytes(old[begin : begin + 4], "little") - 1
            end = old.index(b"\0", begin + 64) + 1
            a, b = np.searchsorted(views, [view, view + 1])
            file.write(old[begin:end] + np.uint64(b - a).tobytes())
            file.write(rows[a:b].tobytes())
            begin = end + 8


def aligned_start(init, rows, keep):
    """Align the registered centres, including two views or a straight path."""
    x, y = init[keep, 9:], rows[keep, 9:]

    def linear(centres):
        values = np.linalg.svd(centres, compute_uv=False)
        return values[0] == 0 or values[1] < 0.05 * values[0]

    a, b = x - x.mean(0), y - y.mean(0)

    def oriented_fit():
        from scipy.spatial.transform import Rotation

        # The baseline alone cannot determine roll.
        start = init[keep, :9].reshape(-1, 3, 3)
        end = rows[keep, :9].reshape(-1, 3, 3)
        relative = end @ start.transpose(0, 2, 1)
        rotation = Rotation.from_matrix(relative).mean().as_matrix()
        cross = np.sum((a @ rotation.T) * b)
        scale = cross / np.sum(a * a) if cross > 0 else 1.0
        shift = y.mean(0) - scale * rotation @ x.mean(0)
        return scale, rotation, shift

    if len(x) < 3 or linear(a) or linear(b):
        scale, rotation, shift = oriented_fit()
    else:
        try:
            scale, rotation, shift = umeyama_sim3(x, y)
        except ValueError:
            scale, rotation, shift = oriented_fit()
    poses = init.copy()
    poses[:, :9] = (rotation @ init[:, :9].reshape(-1, 3, 3)).reshape(-1, 9)
    poses[:, 9:] = scale * init[:, 9:] @ rotation.T + shift
    return poses, scale


def timing_rows(t):
    """Stage seconds and run statistics, also for stored demo results."""
    for key, value in t.items():
        if key.endswith("_s"):
            yield key[:-2].replace("_", " "), f"{value:.2f} s"
    if "pairs" in t:
        yield (
            "matching per pair",
            f"{t['match_ms_per_pair']:.2f} ms ({t['pairs']:,} directed)",
        )
        yield "BA iterations", str(t["iterations"])
        yield "peak GPU allocated", f"{t['gpu_peak_bytes'] / 2**30:.2f} GiB"
        yield "peak host RSS", f"{t['host_peak_bytes'] / 2**30:.2f} GiB"
        yield "registered photos", f"{t['registered']} of {t['total']}"


def reconstruct(
    source: str | Path,
    *,
    out: str | Path,
    weights: str | Path | None = None,
    config=None,
    overrides=None,
    progress: Callable[[str], None] | None = None,
    **short_flags,
) -> Reconstruction:
    """Register a folder or video in a new or empty output directory.

    Pass a config path, mapping, Config, or ordered list of these. Short flags
    use Python spelling (camera_model, max_images, ...). Overrides are dotted
    keys mapped to values or a sequence of KEY=YAML strings.
    """
    from PIL import Image

    start = time.perf_counter()
    source, out = Path(source), Path(out)
    video = source.is_file()
    flags = {"--" + k.replace("_", "-"): v for k, v in short_flags.items()}
    cfg = load(
        () if config is None else config,
        flags=flags,
        overrides=() if overrides is None else overrides,
        video=video,
    )
    if progress is None:
        progress = print
    fps, max_images = cfg.input.fps, cfg.input.max_images
    save_initial = cfg.output.save_initial
    model = cfg.model
    if not source.exists():
        raise FileNotFoundError(f"Check the source path {source}")
    if video:
        refuse_raw(source)
    if video and source.suffix.lower() in Image.registered_extensions().keys() | HEIF:
        raise ValueError(f"One photo ({source}). Pass the folder of images")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Choose a new or empty --out directory, {out} is occupied")
    files = model_files(model, "weights" if weights is None else weights)
    try:  # It writes the result. A broken install is refused before the work
        import pycolmap  # noqa: F401
    except (ImportError, RuntimeError) as error:
        raise ImportError(
            f"pycolmap does not load ({error.__cause__ or error}). "
            "See docs/install.md for how to install it"
        ) from error
    out.mkdir(parents=True, exist_ok=True)
    folder = out / "images" if video else source
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required. Check NVIDIA drivers and PyTorch")
        # The lowering's stage hook before the matcher's Triton kernels, so that they
        # are keyed as in the process that built the cache
        prepare_lowering(cuda_arch(torch.device("cuda")))
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        rate = None
        if video:
            rate = extract_frames(source, folder, fps, max_images, progress)
        headers = photo_headers(folder, None if video else max_images, progress)
        run = resolve_scene(
            cfg,
            headers,
            out=out if torch.cuda.is_initialized() else None,
            progress=progress,
        )
        cfg, p, photos, known = run.config, run.pipeline, run.photos, run.known
        ba = p.ba
        n = len(headers)
        version = sys.modules[__package__.partition(".")[0]].__version__
        comments = (
            f"{cfg.method} {version}",
            f"Source {source}",
            (
                f"{'Video' if video else 'Photos'}, {n} views, "
                f"{len(set(photos.labels))} initial cameras"
            ),
            f"BA camera model {ba.camera_model}",
        )
        (out / "config.yaml").write_text(dump(cfg, comments=comments))
        frame = photos.frame
        orientation = frame.details()
        progress(orientation["note"])
        if frame.turned:
            direction = "left" if frame.turn > 0 else "right"
            progress(
                f"Turning {len(frame.turned)} photos 90 degrees {direction} "
                f"for matching ({', '.join(frame.turned)}). "
                "Override with --set camera.turn=left, right or off."
            )
        stretched = orientation["stretched"]
        if stretched:
            progress(
                f"Mixed aspect ratios. The first photo {orientation['first']} "
                f"sets the matching canvas. Stretching {len(stretched)} photos "
                f"can spoil poses ({', '.join(stretched)})."
            )
        progress(camera_note(ba.camera_model))
        try:
            progress(f"Matching {n} images with {model}, method {p.name}")
            fe = front_end(p, files)
            g2f = p.g2f if getattr(fe.trunk, "frame_attention_switch", False) else None
            matching = time.perf_counter()
            d, timings, splits = matched_inputs(
                fe, p, folder, photos, Path(tmp), known, progress=progress
            )
            del fe
            progress(f"Solving {len(d.names)} views")
            solving = time.perf_counter()
            models = photos.camera_models(d)
            res, good, keep, stats = register(
                d, ba, photos.sizes, progress, models=models
            )
            init, rows = solve.pose_rows(d, res)
            timings = scene.stage_times(timings, matching, solving, timings["prep_s"])
            writing = time.perf_counter()
        except torch.cuda.OutOfMemoryError as error:
            HELD_MODELS.clear()  # (the next request has their memory back)
            hint = (
                " or try --set compute.attention=sampled"
                if cfg.compute.attention == "exact"
                else ""
            )
            raise RuntimeError(
                f"Free GPU memory or reduce --max-images{hint}"
            ) from error
        progress(f"Registered {keep.sum()} of {n} images")

        def color(name):
            return load_image(folder / name, [d.grid_hw], turn=frame.rotation(name))[0]

        with ThreadPoolExecutor(8) as pool:
            colors = list(pool.map(color, np.asarray(d.names)[keep]))
        selection = keep, good, progress, colors, models
        poses, cameras, xyz, rgb = write_model(out / "sparse/0", d, res, *selection)
        fused = write_depths(out, d, res, keep, frame, colors, progress)
        if save_initial:
            before = out / "initial"
            aligned, scale = aligned_start(init, rows, keep)
            depth = torch.as_tensor(d.depth0, device=res.solution["depth"].device)
            values = {
                "pose": torch.as_tensor(aligned),
                "depth": (depth * scale).reciprocal(),
            }
            start_result = replace(res, solution=replace(res.solution, values=values))
            write_model(before / "sparse/0", d, start_result, *selection)
            write_depths(before, d, start_result, keep, frame, colors, progress)
            solve.write_rows(before, d.names, init, aligned, {}, {}, registered=keep)
        settings = {
            "source": str(source),
            "method": p.name,
            "model": model,
            "files": files,
            "graph": p.edges.kind,
            "compute": asdict(cfg.compute),
            "fps": fps if video else None,
            "source_fps": rate,
            "max_images": max_images,
            "turn": cfg.camera.turn,
            "orientation": orientation,
            "camera": asdict(cfg.camera),
            "camera_model": ba.camera_model,
            "free": ba.camera.free,
            "loss": cfg.ba.loss,
            "gauge": ba.gauge.kind,
            "landmark_damping": ba.solver.landmark_damping,
            "g2f": g2f,
        }
        (out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
        end = time.perf_counter()
        seconds = end - start
        metrics = {
            "images": stats,
            "registered": len(poses),
            "total": n,
            "camera_splits": splits,
            "fused_points": fused,
        }
        summary = metrics | solve.solve_info(res)
        timings = dict(
            setup_s=matching - start,
            **timings,
            inputs_s=solving - matching - timings["prep_s"] - timings["match_s"],
            export_s=end - writing,
            total_s=seconds,
            match_ms_per_pair=1000 * timings["match_s"] / timings["pairs"],
            iterations=summary["iterations"],
            registered=len(poses),
            total=n,
            gpu_peak_bytes=torch.cuda.max_memory_allocated()
            if torch.cuda.is_initialized()
            else 0,
            host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )
        solve.write_result(out, d.names, init, rows, res, timings, registered=keep)
        solve.add_metrics(out, metrics)
    progress(
        "\n".join(f"{name:<22} {value:>12}" for name, value in timing_rows(timings))
    )
    progress(f"Cost {summary['final_cost']:.6g} in {seconds:.2f}s. See {out}/sparse/0")
    return Reconstruction(poses, cameras, xyz, rgb, summary)


def _table_path(text: str) -> Path:
    """--camera-table's PATH, refused when empty (Path("") is the working folder)."""
    if not text:
        raise argparse.ArgumentTypeError(
            "an empty path, name a camera_of_image.txt or a COLMAP model folder"
        )
    return Path(text)


def add_parser(sub):
    r = sub.add_parser(
        "reconstruct",
        help="recover cameras from photos or video",
        description=f"{DEFAULT} — {method(DEFAULT).description}",
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    r.add_argument(
        "source",
        type=Path,
        metavar="SOURCE",
        help="photo directory (recursive) or video",
    )
    r.add_argument("--out", type=Path, required=True, metavar="DIR")
    r.add_argument("--weights", type=Path, metavar="DIR", help="defaults to weights/")
    r.add_argument(
        "--config",
        type=Path,
        action="append",
        metavar="FILE",
        help="merge YAML files in order",
    )
    r.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY=VALUE",
        help="override a dotted config key (repeatable)",
    )
    r.add_argument("--model", choices=MODEL_NAMES, help=f"default: {MODEL_NAMES[0]}")
    r.add_argument("--camera-model", choices=LENSES)
    r.add_argument("--cameras", choices=SHARING)
    r.add_argument(
        "--camera-table",
        type=_table_path,
        metavar="PATH",
        help=(
            "<photo or folder/> <label> [MODEL] or a COLMAP model folder "
            "(its camera ids, not its calibration)"
        ),
    )
    r.add_argument("--intrinsics", type=Path, help="COLMAP model or cameras.txt")
    r.add_argument("--fps", type=float, help="video frames per second (default 4)")
    r.add_argument("--max-images", type=int, help="evenly spaced photos or frames")
    r.add_argument(
        "--sequential",
        action="store_true",
        help="ordered frames, default to one camera",
    )
    r.add_argument(
        "--save-initial",
        action="store_true",
        help="also write the aligned network result under initial/",
    )


def command(a):
    args = vars(a).copy()
    args.pop("command")
    try:
        reconstruct(**args)
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        raise SystemExit(f"reconstruct: {error}") from error
    return 0
