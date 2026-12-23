# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A local Gradio page for `dmap.pipeline.reconstruct`: photos or one short video in,
a 3D view of the fused cloud and cameras, depth maps, the registration summary and a
zip of the output folder out.

    python demo/app.py --weights weights/

The page binds 127.0.0.1 only. demo/README.md has the install and the settings. On a
Hugging Face Space, which sets SYSTEM=spaces and SPACE_ID, the same file serves the
Space's address, fetches its weights and borrows the GPU for each reconstruction.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import hashlib
import importlib.util
import itertools
import json
import os
import queue
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile, ZipFile

#: The Space this runs on, else empty, by Gradio's own test: a Space ID alone, as a
#: shell may export it, is not a Space. All that differs on a Space depends on it.
SPACE = os.environ.get("SPACE_ID", "") if os.environ.get("SYSTEM") == "spaces" else ""
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["TORCH_COMPILE_DISABLE"] = "1"  # ZeroGPU has none, and it takes minutes.
if SPACE:
    # FlexGEMM would compile and time kernel settings inside a visitor's run.
    os.environ["FLEX_GEMM_AUTOTUNE_MODE"] = "never"
    import spaces  # Before torch: outside a GPU call it stands in for CUDA.
else:
    os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr
import matplotlib
import numpy as np
import pycolmap
import torch
import trimesh
from PIL import Image

from dmap.config import load as load_config
from dmap.pipeline.reconstruct import (
    LENSES,
    MODEL_NAMES,
    SHARING,
    CameraOptions,
    Reconstruction,
    ignore_photo_path,
    model_files,
    photo_headers,
    photo_info,
    reconstruct,
    sample,
    timing_rows,
)

MAX_IMAGES = 500  # The hard cap of one run, photos or sampled video frames.
HALF_CARD = 200  # The most a Space runs on half of ZeroGPU's card, its default size.
MOST_IMAGES = 30 if SPACE else 40  # What the page starts with.
MAX_FILE = 200  # MB an upload, checked by Gradio.
MAX_STAGED = 2000  # MB of kept files a run copies before it starts.
MAX_POINTS = 500_000  # The 3D view thins the fused cloud to at most this.
DEPTH_MAPS = 6
VIDEO = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
LABELS = {"pi4": "Pi4", "loopmap": "LoopMap", "vggt-omega": "VGGT-Omega"}
TABLE = "camera_of_image.txt"
GET_WEIGHTS = (
    "`python -m dmap.matcher.weights fetch NAME --dest weights` downloads a file, "
    "`python -m dmap.matcher.weights list` names every file and its source."
)
NOTICE = """
The demo of the paper *DMap: Efficient Dense Matching and Bundle Adjustment for Accurate
3D Reconstruction*. Code: [dmap](https://github.com/cvg/dmap), which
holds our solver dsolve too, under Apache-2.0. The weights of
[Pi4](https://huggingface.co/yyfz233/Pi4) and of our matcher are under CC BY-NC 4.0, so
this demo is for noncommercial use only. The RoMa-Omega refiner is under the MIT licence.

A run of 30 photos takes about 15 s of GPU time. Hugging Face gives 2 minutes a day
without an account, 5 with a free one and 40 with PRO.

Your uploads are processed on Hugging Face's servers. The app deletes the copies a run
works on when the run ends. Gradio deletes the uploads and results that are older than
an hour, and it checks for them every 30 minutes.
"""
GPU = threading.Lock()  # One reconstruction at a time, also after a page closes.
PREBUILT = Path.home() / ".cache" / "dmap" / "demo-prebuild.json"
#: What --prebuild runs per model: (photo width, height and count, sequential, loss,
#: camera sharing). Each loss has its own solver declaration, per-image adds the
#: several-camera kernels. Triton compiles a kernel again for an integer it reads (a
#: map size, a neighbour count) that divides by 16 where it did not: hence the shapes.
SETTINGS = (
    ((1024, 768, 3), False, "gnc", "auto"),
    ((1024, 768, 3), False, "gnc", "per-image"),
    ((1024, 768, 3), False, "cauchy", "auto"),
    ((1024, 768, 3), True, "gnc", "auto"),
    ((1024, 768, 3), True, "cauchy", "auto"),
    ((1200, 800, 3), False, "gnc", "auto"),
    ((800, 1200, 3), False, "gnc", "auto"),
    ((768, 1024, 3), False, "gnc", "auto"),
    ((1280, 720, 3), False, "gnc", "auto"),
    ((720, 1280, 3), False, "gnc", "auto"),
    ((960, 960, 3), False, "gnc", "auto"),
    ((1024, 768, 2), False, "gnc", "auto"),  # (kernels change with the photo count)
    ((1024, 768, 7), False, "gnc", "auto"),
    ((1024, 768, 20), False, "gnc", "auto"),
    ((1024, 768, 20), False, "gnc", "per-image"),
    ((1280, 720, 20), True, "gnc", "auto"),
    # (the solver's launch settings change with the number of depths)
    ((1024, 768, 6), False, "gnc", "auto"),
    ((1024, 768, 110), False, "gnc", "auto"),
    ((1024, 768, 300), False, "gnc", "auto"),
)


def available(weights):
    """The models whose checkpoints are all in `weights`, and why the others fail."""
    if weights is None or not Path(weights).is_dir():
        where = f" {weights} does not exist." if weights else ""
        return [], f"No weights folder.{where} Set DMAP_WEIGHTS or pass --weights DIR."
    ready, missing = [], []
    for name in ("pi4",) if SPACE else MODEL_NAMES:
        try:
            model_files(name, Path(weights))
            ready.append(name)
        except (ImportError, FileNotFoundError, ValueError) as error:
            missing.append(f"- {LABELS[name]}: {error}")
    if missing:
        missing.insert(0, "Missing model packages or files:\n")
    return ready, "\n".join(missing)


@contextlib.contextmanager
def claimed(work):
    """This process's folder in `work`, removed at the end. Those of stopped
    processes are removed first."""
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("dmap-demo-*"):
        try:  # A demo folder whose process ended has an unlocked lock and runs/.
            with open(old / ".lock") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            continue
        if (old / "runs").is_dir():
            shutil.rmtree(old, ignore_errors=True)
    root = Path(tempfile.mkdtemp(prefix="dmap-demo-", dir=work))
    with open(root / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (root / "runs").mkdir()
        (root / "results").mkdir()
        try:
            yield root
        finally:
            shutil.rmtree(root, ignore_errors=True)


def unique_names(paths):
    """Each upload's own name, and for a repeated one the first free k_ prefix."""
    taken, names = {p.name for p in paths}, []
    for path in paths:
        name, k = path.name, 0
        while name in names or (k and name in taken):
            k += 1
            name = f"{k}_{path.name}"
        names.append(name)
    return names


def unpack(path, target, progress=print):
    """Extract once into a fresh directory. ZipFile bounds reads by file_size."""
    total = skipped = 0
    photos = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = entry.orig_filename
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (
                PureWindowsPath(name).anchor
                or "\\" in name
                or "\0" in name
                or ".." in Path(name).parts
                or entry.flag_bits & 1
                or mode not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG)
            ):
                raise ValueError(f"Unsafe zip entry {name!r}")
            if name == TABLE and entry.file_size > 1_000_000:
                raise ValueError(f"{TABLE} exceeds 1 MB")
            if entry.is_dir():
                continue
            dest = target / name
            total += entry.file_size
            if entry.file_size > MAX_FILE * 1e6 or total > MAX_STAGED * 1e6:
                raise ValueError(f"Zip exceeds unpacked size limit at {name}")
            if ignore_photo_path(Path(name)):
                continue
            if name != TABLE and dest.suffix.lower() not in photos:
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if name != TABLE:
                try:
                    photo_info(dest)
                except (OSError, ValueError, ImportError, SyntaxError, TypeError):
                    dest.unlink()
                    skipped += 1
    if skipped:
        progress(f"Skipped {skipped} non-photo files")


def stage(files, folder, most, progress, example=None):
    """Stage one archive, one video or individual uploads."""
    paths = [] if example else [Path(f) for f in files]
    links = folder / "uploads"
    links.mkdir()
    video = len(paths) == 1 and paths[0].suffix.lower() in VIDEO
    if example:
        links = example / "photos"
    elif any(p.suffix.lower() == ".zip" for p in paths):
        if len(paths) != 1:
            raise ValueError("Upload one zip on its own")
        unpack(paths[0], links, progress)
    elif not video:
        for name, path in zip(unique_names(paths), paths, strict=True):
            if name != path.name:
                if path.name == TABLE:
                    raise ValueError(f"Give only one {TABLE}")
                progress(f"Renamed a second {path.name} to {name}")
            (links / name).symlink_to(path.resolve())
    if video:
        keep = {paths[0].name: paths[0]}
    else:
        keep = {name: links / name for name in photo_headers(links, most, progress)}
    if any(p.stat().st_size > MAX_FILE * 1e6 for p in keep.values()):
        raise ValueError(f"Each file must fit in {MAX_FILE} MB")
    size = sum(path.stat().st_size for path in keep.values()) / 1e6
    if size > MAX_STAGED:
        raise ValueError(
            f"The kept files hold {size:.0f} MB, more than the {MAX_STAGED} MB a run "
            "allows. Use fewer or smaller files"
        )
    target = folder if video else folder / "photos"
    target.mkdir(exist_ok=True)
    for name, path in keep.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / name)
    return target / paths[0].name if video else target


def stored(out):
    with np.load(out / "poses.npz") as data:
        poses = dict(zip(data["names"], data["world_from_cam"]))
    for name in poses:
        path = PureWindowsPath(name)
        if path.anchor or ".." in path.parts:
            raise ValueError(f"Unsafe stored photo name {name!r}")
    model = pycolmap.Reconstruction(str(out / "sparse/0"))
    cameras = {im.name: model.cameras[im.camera_id] for im in model.images.values()}
    points = list(model.points3D.values())
    return Reconstruction(
        poses,
        cameras,
        np.array([p.xyz for p in points]),
        np.array([p.color for p in points], np.uint8),
        json.loads((out / "metrics.json").read_text()),
    )


def scene_file(out, result, path):
    scene, view = trimesh.Scene(), upright(result)
    shown = add_scene(scene, out, result, "adjusted", view)
    initial = out / "initial"
    add_scene(scene, initial, stored(initial), "initial", view)
    scene.export(path)
    return shown


def upright(result):
    """World to view: y up is the cameras' mean up, and the first one looks along -z."""
    axes = np.array([row[:9].reshape(3, 3) for row in result.poses.values()])
    up = -axes[:, :, 1].mean(0)
    if np.linalg.norm(up) < 0.1:  # The cameras do not agree on one.
        up = -axes[0, :, 1]
    up = up / np.linalg.norm(up)
    ahead = axes[0, :, 2] if abs(axes[0, :, 2] @ up) < 0.9 else -axes[0, :, 1]
    right = np.cross(ahead, up)
    right = right / np.linalg.norm(right)
    return np.array([right, up, np.cross(right, up)])


def add_scene(scene, out, result, prefix, view):
    """A GLB of the fused cloud (else the sparse points) and one frustum a camera."""
    ply = out / "points.ply"
    cloud = trimesh.load(ply) if ply.exists() else None
    if isinstance(cloud, trimesh.PointCloud) and len(cloud.vertices):
        xyz, rgb, kind = cloud.vertices, cloud.colors[:, :3], "fused"
    else:  # No fused points: skipped, as for OPENCV_FISHEYE, or none kept.
        xyz, rgb, kind = result.points, result.colors, "sparse"
    xyz = xyz @ view.T
    if len(xyz):  # Far stray points would make the rest of the view small.
        lo, hi = np.percentile(xyz, [1, 99], axis=0)
        near = np.all(np.abs(xyz - (lo + hi) / 2) <= 0.75 * (hi - lo) + 1e-9, axis=1)
        xyz, rgb = xyz[near], rgb[near]
    if len(xyz) > MAX_POINTS:
        keep = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz):
        scene.add_geometry(
            trimesh.PointCloud(xyz, colors=rgb), geom_name=f"{prefix} points"
        )
    lo, hi = np.percentile(xyz, [2, 98], axis=0) if len(xyz) else (0, 1)
    size = 0.04 * float(np.linalg.norm(hi - lo))
    sides = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]
    faces = sides + [f[::-1] for f in sides]  # Both windings: seen from either side.
    for name, row in result.poses.items():
        cam = result.cameras[name]
        w = cam.width / cam.focal_length_x / 2
        h = cam.height / cam.focal_length_y / 2
        tip = np.array([[0, 0, 0], [-w, -h, 1], [w, -h, 1], [w, h, 1], [-w, h, 1]])
        world = (size * tip @ row[:9].reshape(3, 3).T + row[9:]) @ view.T
        mesh = trimesh.Trimesh(world, faces, face_colors=(255, 90, 0), process=False)
        scene.add_geometry(mesh, geom_name=f"{prefix} camera {name}")
    return len(xyz), kind


def depth_images(out, names):
    """A few registered depth maps in turbo colours: blue near, red far, black none."""
    turbo = matplotlib.colormaps["turbo"]
    images = []
    for name in sample(names, DEPTH_MAPS):
        z = np.load(out / "depth" / f"{name}.npy")
        valid = z > 0
        lo, hi = np.percentile(z[valid], [2, 98]) if valid.any() else (0.0, 1.0)
        rgb = turbo(np.clip((z - lo) / max(hi - lo, 1e-12), 0, 1))[..., :3]
        rgb[~valid] = 0
        images.append(((rgb * 255).astype(np.uint8), name))
    return images


def summary(out, result, model, seconds, shown, kind):
    """The registration, the cameras, splits, turned photos and the stage times."""
    s = result.summary
    orientation = json.loads((out / "settings.json").read_text())["orientation"]
    timings = json.loads((out / "timings.json").read_text())
    missed = ", ".join(n for n, v in s["images"].items() if not v["registered"])
    count = Counter(c.camera_id for c in result.cameras.values())
    cameras = {c.camera_id: c for c in result.cameras.values()}
    duration = f"in {seconds:.1f} s" if seconds is not None else "(stored)"
    lines = [
        f"Registered {s['registered']} of {s['total']} images",
        f"{LABELS[model]} {duration}. Not registered: {missed or 'none'}.",
        "",
        "Cameras",
    ]
    for i, c in sorted(cameras.items()):
        size = f"{c.width}x{c.height}"
        lines.append(
            f"{i}: {c.model.name}, {count[i]} images, {size}, "
            f"focal length {c.mean_focal_length():.1f} px"
        )
    splits = [
        f"{len(x['images'])} cameras at {x['focal_ratio']:.2f}x "
        f"({', '.join(x['images'])})"
        for x in s["camera_splits"]
    ]
    fused = "skipped" if s["fused_points"] is None else f"{s['fused_points']:,}"
    lines += [
        "",
        f"Zoom splits: {'; '.join(splits) or 'none'}.",
        f"Turned for matching: {', '.join(orientation['turned']) or 'none'}.",
        f"Fused points: {fused}. The view shows {shown:,} {kind} points.",
        "",
        "Stages",
        *(f"{k}: {v}" for k, v in timing_rows(timings)),
    ]
    return "\n".join(lines)


INPUT_ERRORS = (OSError, ValueError, BadZipFile, RuntimeError, ImportError, SyntaxError)


def inputs(folder, files, directory, most, sharing, lens, rules, progress, example):
    if not example and bool(files) == bool(directory):
        raise ValueError("Choose files or a folder")
    source = stage(files or directory, folder, most, progress, example)
    table = (example / "photos" if example else folder / "uploads") / TABLE
    if rules and rules.strip():
        if table.exists():
            raise ValueError(f"Use the text box or {TABLE}, only one")
        table = folder / TABLE
        table.write_text(rules)
    if table.exists() and (source.is_file() or table.stat().st_size > 1_000_000):
        raise ValueError("Camera tables need photos and at most 1 MB of text")
    camera = {"model": lens or "auto"}
    if sharing != "default":
        camera["sharing"] = sharing
    if table.exists():
        camera["table"] = str(table)
    return source, camera


def photo_count(source, request):
    """How many photos, or frames of a video, a run uses."""
    if source.is_file():
        return request["max_images"]
    photos = sum(path.is_file() for path in source.rglob("*"))
    return min(request["max_images"], photos)


def gpu_seconds(source, request):
    """The GPU time a run on a Space asks for, about twice what it takes: only the time
    it takes is counted. On half a card ZeroGPU multiplies the number returned by 1.5. A
    run that has kernels to compile asks for more: those compiled in a run cut short are
    kept."""
    seconds = 15 + photo_count(source, request) // 2
    built = kernels_note(["pi4"]).startswith("Kernels prebuilt")
    return seconds if built else max(80, seconds)


def on_gpu(source, request):
    """One reconstruction in the process a Space lends the GPU to: its progress lines,
    then {"result": True} or {"error": text}. It stops at the next line of a closed
    page."""
    lines, done, left = queue.Queue(), {}, threading.Event()

    def progress(line):
        if left.is_set():
            raise RuntimeError("The page was closed")
        lines.put(line)

    def work():
        built = []

        def listen(*, src, cache_hit, **_):
            if not cache_hit:
                built.append(src.name)

        try:
            import triton

            triton.knobs.compilation.listener = listen
            reconstruct(source, progress=progress, **request)
            done["result"] = True
        except (OSError, ImportError, RuntimeError, ValueError) as error:
            done["error"] = str(error)
        finally:
            if built:
                print("Compiled", *built, flush=True)
                lines.put(
                    f"Compiled {len(built)} GPU kernels. The next run reuses them"
                )
            lines.put(None)

    worker = threading.Thread(target=work)
    worker.start()
    try:
        while (line := lines.get()) is not None:
            yield line
    finally:
        left.set()
        worker.join()
    yield done


if SPACE:
    on_full_card = spaces.GPU(duration=gpu_seconds, size="xlarge")(on_gpu)
    on_gpu = spaces.GPU(duration=gpu_seconds)(on_gpu)


def image_limit(most):
    return max(2, min(int(most), MAX_IMAGES))


def preview(
    files, directory, most, cameras, lens, rules, choice="", *, root, scenes=None
):
    example = scenes[choice] if choice else None
    if example and (example / "reconstruction").is_dir():
        return [], "Stored example. Settings apply to new runs."
    args = files, directory, image_limit(most), cameras, lens, rules
    with tempfile.TemporaryDirectory(dir=root / "runs") as tmp:
        try:
            source, camera = inputs(Path(tmp), *args, lambda _: None, example)
            if source.is_file():
                return [], "Video groups are set after frame sampling."
            options = CameraOptions.from_config(load_config({"camera": camera}).camera)
            photos, ba, _ = options.configure(photo_headers(source))
            counts = Counter(photos.labels)
            rows = []
            for i, (label, count) in enumerate(counts.items(), 1):
                first = list(photos.sizes)[photos.labels.index(label)]
                name = label if isinstance(label, str) and label else str(i)
                rows.append(
                    [name, photos.models.get(label, ba.camera.model), count, first]
                )
            return (
                rows,
                "Auto may split groups on zoom." if photos.infer_cameras else "",
            )
        except INPUT_ERRORS as error:
            return [], str(error)


def run(
    files,
    model,
    loss,
    most,
    cameras,
    directory=None,
    lens=None,
    rules="",
    choice="",
    *,
    scenes=None,
    weights,
    root,
):
    """Stream the progress lines of one reconstruction, then its results. Its folders
    go once the page has copied the results, or when an abandoned run ends."""
    example = scenes[choice] if choice else None
    if not (example or files or directory):
        yield "Add two or more photos or one video.", "", None, [], None
        return
    folder = Path(tempfile.mkdtemp(dir=root / "runs"))
    results, out = root / "results" / folder.name, folder / "reconstruction"
    lines, done, handed, log = queue.Queue(), {}, threading.Event(), []
    worker, start = None, time.perf_counter()

    def remove():
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(results, ignore_errors=True)

    def work_on_gpu(source):
        try:
            if GPU.locked():
                lines.put("Waiting for the previous run to finish")
            with GPU:
                done["result"] = reconstruct(source, progress=lines.put, **request)
        except (OSError, ImportError, RuntimeError, ValueError) as error:
            done["error"] = str(error)  # A refusal, shown as the command does.
        finally:
            torch.cuda.empty_cache()
            lines.put(None)
            handed.wait(3600)  # Set once the page has its results or left.
            remove()

    most = image_limit(most)
    try:
        try:
            if example and (example / "reconstruction").is_dir():
                out = example / "reconstruction"
                done["result"] = stored(out)
                model = json.loads((out / "settings.json").read_text())["model"]
                log.append("Loaded stored reconstruction")
            else:
                args = files, directory, most, cameras, lens, rules
                source, camera = inputs(folder, *args, log.append, example)
                request = {
                    "out": out,
                    "weights": weights,
                    "model": model,
                    "max_images": most,
                    "save_initial": True,
                    "config": {"camera": camera, "ba": {"loss": loss}},
                }
        except INPUT_ERRORS as error:
            done["error"] = str(error)
        if not done and SPACE:  # A GPU call cut short raises: no old result stays.
            yield "\n".join(log), "", None, [], None
            large = photo_count(source, request) > HALF_CARD
            for line in (on_full_card if large else on_gpu)(source, request):
                if isinstance(line, dict):
                    done = line
                    break
                log.append(line)
                yield "\n".join(log), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            if "result" in done:  # Written by the other process.
                done["result"] = stored(out)
        elif not done:
            worker = threading.Thread(target=work_on_gpu, args=[source], daemon=True)
            worker.start()
            while (line := lines.get()) is not None:
                log.append(line)
                yield "\n".join(log), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        if "result" not in done:
            refusal = done.get("error", "Failed. The server log has the traceback.")
            yield "\n".join([*log, refusal]), f"Refused. {refusal}", None, [], None
            return
        result, seconds = done["result"], time.perf_counter() - start
        results.mkdir()
        shown, kind = scene_file(out, result, results / "scene.glb")
        gallery = depth_images(out, list(result.poses))
        archive = shutil.make_archive(
            str(results / "reconstruction"), "zip", out.parent, "reconstruction"
        )
        seconds = seconds if worker or SPACE else None
        text = summary(out, result, model, seconds, shown, kind)
        yield "\n".join(log), text, str(results / "scene.glb"), gallery, archive
    finally:  # The page holds the results now, or the run was abandoned.
        handed.set()
        if worker is None:
            remove()


def viewer():
    """One Babylon scene from Gradio's local Model3D bundle. Toggle mesh visibility."""
    assets = Path(gr.__file__).parent / "templates/frontend/assets"
    (library,) = assets.glob("lib-*.js")
    gr.HTML("""
        <fieldset id="compare" style="text-align:center;font-size:18px">
          <label><input type="radio" name="stage"> Network only</label>
          <label style="margin-left:2em">
            <input type="radio" name="stage" checked> With DMap
          </label>
          <canvas style="width:100%;height:560px;touch-action:none"></canvas>
        </fieldset>
    """)
    view = gr.File(label="Clouds and cameras (GLB)")
    view.change(
        None,
        view,
        js="""async (file) => {
        const panel = document.querySelector('#compare')
        if (panel.url === file?.url) return
        panel.url = file?.url
        panel.viewer?.dispose()
        if (!file) return
        const lib = await import('/assets/LIBRARY')
        const canvas = panel.querySelector('canvas')
        const viewer = panel.viewer = await lib.CreateViewerForCanvas(canvas, {
            engine: 'WebGL', useRightHandedSystem: true, cameraAutoOrbit: {enabled:false},
            onInitialized: ({scene, markSceneMutated}) => {
                panel.onchange = () => {
                    const before = panel.querySelector('input').checked
                    for (const mesh of scene.meshes) {
                        if (mesh.getTotalVertices())
                            mesh.isVisible = mesh.name.startsWith('initial ') === before
                    }
                    markSceneMutated()
                }
            }
        })
        await viewer.loadModel(file.url)
        panel.onchange()
    }""".replace("LIBRARY", library.name),
    )
    return view


def page(weights, root, examples=None):
    """Inputs and settings on the left, progress and summary on the right."""
    ready, missing = available(weights)
    scenes, covers, credits = {}, {}, {}
    choices = [("Your upload", "")]
    for path in sorted(examples.glob("*/example.txt")) if examples else []:
        try:
            title, licence = path.read_text().strip().splitlines()
        except (OSError, ValueError) as error:
            print(f"Skipping {path}: {error}")
            continue
        scenes[path.parent.name] = path.parent
        choices.append((title, path.parent.name))
        photos = sorted(p for p in path.parent.glob("photos/*") if p.name != TABLE)
        if photos:
            covers[path.parent.name] = str(photos[0]), f"{title}, {len(photos)} photos"
        credits.setdefault(licence, []).append(title)
    blocks = gr.Blocks(title="dmap", analytics_enabled=False, delete_cache=(1800, 3600))
    with blocks:
        gr.Markdown(
            "# dmap: cameras, depths and a point cloud from your photos\n"
            "Two or more overlapping photos or one short video. Files up to "
            f"{MAX_FILE} MB each, {MAX_STAGED} MB and {MAX_IMAGES} images a run (more "
            "images are evenly thinned). One run at a time on this GPU."
        )
        if SPACE:
            gr.Markdown(NOTICE)
        if missing:
            gr.Markdown(f"**Model setup.** {missing}\n\n{GET_WEIGHTS}")
        tiles = gr.Gallery(
            list(covers.values()),
            label="Examples: click one to run it on as many photos as 'Most images' allows",
            columns=4,
            rows=1,
            height=300,
            object_fit="cover",
            buttons=[],
            allow_preview=False,
            interactive=False,
            visible=bool(covers),
        )
        for licence, titles in credits.items():
            gr.Markdown(f"Example photos ({', '.join(titles)}): {licence}")
        with gr.Row():
            with gr.Column():
                choice = gr.Dropdown(
                    choices,
                    value="",
                    label="Photos to use (an example runs when you select it)",
                    visible=bool(scenes),
                )
                files = gr.File(
                    label="Photos, one zip or one video", file_count="multiple"
                )
                directory = gr.File(
                    label="Or a folder (flattened)", file_count="directory"
                )
                gr.Markdown("Gradio flattens folders. Use a zip to keep subfolders.")
                model = gr.Dropdown(
                    [(LABELS[m], m) for m in ready],
                    value="pi4" if "pi4" in ready else next(iter(ready), None),
                    label="Model",
                )
                loss = gr.Radio(
                    ["gnc", "cauchy"],
                    value="gnc",
                    label="Loss",
                    info="gnc: Cauchy pilot, then capped stages. cauchy: one stage.",
                )
                most = gr.Slider(
                    2, MAX_IMAGES, value=MOST_IMAGES, step=1, label="Most images"
                )
                cameras = gr.Radio(
                    ["default", *SHARING],
                    value="default",
                    label="Camera sharing",
                    info="Default uses auto for photos and one camera for video.",
                )
                lens = gr.Dropdown(list(LENSES), value="PINHOLE", label="Lens model")
                rules = gr.Textbox(
                    label=f"Camera table (default or auto) or upload {TABLE}",
                    lines=3,
                    placeholder="phone/ main SIMPLE_RADIAL",
                )
                groups = gr.Dataframe(
                    headers=["Camera", "Model", "Photos", "First photo"],
                    interactive=False,
                    type="array",
                )
                note = gr.Textbox(label="Camera check", interactive=False)
                settings = [files, directory, most, cameras, lens, rules, choice]
                gr.on(
                    [x.change for x in settings],
                    functools.partial(preview, root=root, scenes=scenes),
                    settings,
                    [groups, note],
                    api_name="preview",
                    trigger_mode="always_last",
                )
                gr.Markdown(
                    "Attention is sampled above about 50 photos. "
                    "The refiner runs without torch.compile."
                )
                button = gr.Button(
                    "Reconstruct", variant="primary", interactive=bool(ready)
                )
            with gr.Column():
                log = gr.Textbox(label="Progress", lines=16, autoscroll=True)
                text = gr.Textbox(label="Summary", lines=12, interactive=False)
        view = viewer()
        gallery = gr.Gallery(label="Depth maps", columns=3, height=360)
        archive = gr.File(label="Output folder (zip)")
        call = {
            "fn": functools.partial(run, weights=weights, root=root, scenes=scenes),
            "inputs": [files, model, loss, most, cameras, directory, lens, rules]
            + [choice],
            "outputs": [log, text, view, gallery, archive],
            "concurrency_limit": 1,
            "concurrency_id": "run",
        }
        gr.on([button.click, choice.input], api_name="reconstruct", **call)

        def pick(event: gr.SelectData):
            return list(covers)[event.index]

        tiles.select(pick, None, choice, api_name=False).then(api_name=False, **call)
        # New photos replace the example that ran before.
        uploads = [files.upload, directory.upload]
        gr.on(uploads, lambda: "", None, choice, api_name=False)
    return blocks.queue(api_open=False)  # REST calls wait in the queue too.


def machine():
    """What the cached kernels depend on: the GPU's target, the versions, the source
    of dmap, dsolve and dmap.matcher, and Triton's cache folder."""
    import triton

    digest = hashlib.sha256()
    modules = {
        name: importlib.import_module(name) for name in ("dmap", "dsolve", "dmap.matcher")
    }
    for module in modules.values():  # (the pipeline's dmap by name, also once split)
        root = Path(module.__file__).parent
        for path in sorted(root.rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode() + path.read_bytes())
    major, minor = torch.cuda.get_device_capability()
    return {
        "target": f"sm_{major}{minor}",
        "dmap": modules["dmap"].__version__,
        "source": digest.hexdigest()[:16],
        "triton": triton.__version__,
        "torch": torch.__version__,
        "cache": str(triton.knobs.cache.dir),
    }


def synthetic(folder, size):
    """Overlapping views (width, height, count) of a random texture, for --prebuild."""
    width, height, n = size
    g = torch.Generator().manual_seed(0)
    big = sum(
        torch.nn.functional.interpolate(
            torch.rand(1, 3, k * 3, k * 4, generator=g), (1536, 2048), mode="bicubic"
        )
        / k**0.25
        for k in (4, 16, 64, 256)
    )[0]
    big = (big - big.min()) / (big.max() - big.min()) * 255
    texture = Image.fromarray(big.permute(1, 2, 0).byte().numpy())
    folder.mkdir(parents=True)
    scale, step = min(1600 / width, 1200 / height), max(n - 1, 1)
    for i in range(n):
        x, y = 400 * i // step, 120 * i // step
        box = (x, y, x + round(width * scale), y + round(height * scale))
        view = texture.crop(box).resize((width, height), Image.BICUBIC)
        view.save(folder / f"view{i}.jpg", quality=92)
    return folder


def variants(seen):
    """Compile each kernel the runs launched again with the divisibility by 16 of one
    integer argument flipped, so that a request whose sizes or counts divide where
    the runs' did not (or the reverse) finds it cached. Returns (compiled, failed)."""
    import triton
    from triton.backends.nvidia.compiler import CUDAOptions

    fields = set(CUDAOptions.__dataclass_fields__) - {"extern_libs"}
    target = triton.runtime.driver.active.get_current_target()
    compiled = failed = 0
    for src, metadata in seen:
        # (a cached kernel's metadata is read from JSON, whose lists were tuples)
        options = {
            k: tuple(v) if isinstance(v, list) else v
            for k, v in metadata.items()
            if k in fields
        }
        for i, kind in enumerate(src.signature.values()):
            if kind not in ("i32", "i64", "u32", "u64") or (i,) not in src.attrs:
                continue  # (a pointer, a constant, or an integer never specialized)
            attrs = dict(src.attrs)
            attrs[(i,)] = [] if attrs[(i,)] else [["tt.divisibility", 16]]
            flipped = type(src)(src.fn, src.signature, src.constants, attrs)
            try:
                triton.compile(flipped, target=target, options=options)
                compiled += 1
            except (triton.compiler.CompilationError, RuntimeError):  # (uncached)
                failed += 1
    return compiled, failed


def prebuild(weights):
    """Run every setting the page offers once on synthetic photos, so that the GPU
    kernels a request needs are compiled and cached, then write the manifest that
    the server checks at its start."""
    ready, missing = available(weights)
    if not ready:
        raise SystemExit(missing)
    import triton

    runs, seen = [], {}

    def listen(*, src, metadata, **_):  # (each kernel's first launch in a process)
        seen.setdefault(metadata["hash"], (src, metadata))

    triton.knobs.compilation.listener = listen
    with tempfile.TemporaryDirectory() as tmp:
        photos = {}
        for model, (size, video, loss, cameras) in itertools.product(ready, SETTINGS):
            memory = torch.cuda.get_device_properties(0).total_memory
            if size[2] > 200 and memory < 30e9:
                continue  # A run of this size does not fit this card.
            if size not in photos:
                photos[size] = synthetic(Path(tmp) / "x".join(map(str, size)), size)
            run = {"model": model, "photos": size, "video": video, "loss": loss}
            run, start = run | {"cameras": cameras}, time.perf_counter()
            try:
                reconstruct(
                    photos[size],
                    out=Path(tmp) / str(len(runs)),
                    weights=weights,
                    model=model,
                    sequential=video,
                    config={"ba": {"loss": loss}},
                    cameras=cameras,
                    progress=lambda line: None,
                )
            except (OSError, RuntimeError, ValueError) as error:
                run["refused"] = str(error)
            runs.append(run | {"seconds": round(time.perf_counter() - start, 1)})
            print("Prebuilt", runs[-1], flush=True)
    triton.knobs.compilation.listener = None
    start = time.perf_counter()
    compiled, failed = variants(list(seen.values()))
    seconds = round(time.perf_counter() - start, 1)
    print(f"Compiled {compiled} variants ({failed} failed) in {seconds} s", flush=True)
    PREBUILT.parent.mkdir(parents=True, exist_ok=True)
    PREBUILT.write_text(
        json.dumps(
            machine()
            | {"models": ready, "runs": runs, "variants": compiled, "failed": failed},
            indent=1,
        )
    )
    print(f"Wrote {PREBUILT}")


def kernels_note(ready):
    """Whether a request will compile GPU kernels, from the --prebuild manifest."""
    if not torch.cuda.is_available():
        return "No CUDA GPU: requests are refused."
    try:
        built = json.loads(PREBUILT.read_text())
    except (OSError, ValueError):
        built = {}
    now = machine()
    why = [f"{k} {built.get(k)} now {v}" for k, v in now.items() if built.get(k) != v]
    if not built:
        why = [f"no manifest {PREBUILT}"]
    elif new := sorted(set(ready) - set(built["models"])):
        why.append(f"not prebuilt: {', '.join(new)}")
    if refused := [run for run in built.get("runs", []) if "refused" in run]:
        why.append(f"{len(refused)} settings refused at --prebuild")
    if failed := built.get("failed"):
        made = built.get("variants", 0) + failed
        why.append(f"{failed} of {made} kernel variants failed at --prebuild")
    if not why:
        return f"Kernels prebuilt for {now['target']} ({PREBUILT}): none to compile."
    return (
        f"The first request of each setting compiles GPU kernels ({'; '.join(why)}). "
        "Run python demo/app.py --prebuild once to compile them now."
    )


def unpack_kernels(packed):
    """The caches of --prebuild, moved from the home folder they were compiled in."""
    home = Path.home()
    with tarfile.open(packed) as archive:
        archive.extractall(home, filter="data")
    # Triton and dsolve find a cached file by its full path, which they wrote down.
    was = Path(json.loads(PREBUILT.read_text())["cache"]).parents[1]
    groups = home.glob(".triton/cache/*/__grp__*")
    index = home.glob(".cache/dsolve/*/*/index/*.json")
    for path in (*groups, *index, PREBUILT):
        path.write_text(path.read_text().replace(f'"{was}/', f'"{home}/'))


def prepare():
    """What a Space lacks at its start: Pi4's code, the checkpoints and the GPU kernels
    compiled before (kernels.tar.xz beside this file). Returns the weights folder."""
    from dmap.matcher import weights
    from dmap.matcher.backends.pi4 import COMMIT

    home = Path.home() / ".cache" / "dmap"
    sys.path.append(str(home / "code"))
    if importlib.util.find_spec("pi4") is None:  # It pins an older torch: --no-deps.
        pip = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target"]
        source = f"https://github.com/yyfz/Pi4/archive/{COMMIT}.tar.gz"
        subprocess.run([*pip, str(home / "code"), source], check=True)
        importlib.invalidate_caches()
    _, trunk, matcher = weights.MODELS_TO_LOAD["pi4"]
    for name in (*trunk, "romaomega", matcher):  # A private one reads HF_TOKEN.
        weights.fetch(name, home / "weights")
    kernels = Path(__file__).parent / "kernels.tar.xz"
    if kernels.is_file():
        unpack_kernels(kernels)
    return home / "weights"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--weights",
        type=Path,
        default=os.environ.get("DMAP_WEIGHTS"),
        help="checkpoint folder (default: the DMAP_WEIGHTS variable)",
    )
    ap.add_argument(
        "--work",
        type=Path,
        default=Path(tempfile.gettempdir()),
        help="where this process keeps its dmap-demo-* folder (default: temp)",
    )
    ap.add_argument("--examples", type=Path, help="local example scenes")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument(
        "--prebuild",
        action="store_true",
        help="compile and cache the GPU kernels of every setting, then exit",
    )
    a = ap.parse_args()
    if SPACE:
        a.weights = prepare()
        a.examples = Path(__file__).parent / "examples"
    if a.prebuild:
        return prebuild(a.weights)
    print(kernels_note(available(a.weights)[0]), flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # Stop as Ctrl-C.
    with claimed(a.work) as root:
        page(a.weights, root, a.examples).launch(
            server_name="0.0.0.0" if SPACE else "127.0.0.1",
            server_port=a.port,
            share=False,
            ssr_mode=False,  # The 3D view loads Gradio's own files by path.
            max_file_size=f"{MAX_FILE}mb",
            allowed_paths=[str(root / "results")],  # Served: the results only.
        )


if __name__ == "__main__":
    main()
