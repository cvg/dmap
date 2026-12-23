# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A scene's photos on their way to the models (`scene_images`): each decoded once,
resized to the trunk's input and to the refiner's canvases, and handed to the trunk in
windows prepared ahead by worker threads."""

from __future__ import annotations

import math
import os
import stat
import sys
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from queue import Queue
from threading import Event, Semaphore
from typing import NamedTuple

import numpy as np
import torch

from .chunks import core_indices, plan_chunks
from .frontend import resolve
from .init import camera_labels, check_aspect
from .orientation import PhotoFrame
from .presets import PipelinePreset

#: threads that decode a scene's photos
WORKERS = 16
HEIF = {".heic", ".heif"}


class PhotoInfo(NamedTuple):
    size: tuple[int, int]
    lens: tuple[str, float, float, float]


def photo_header(path: Path) -> tuple[int, int]:
    """(width, height) of the photo at `path` as it is decoded, from its header alone:
    EXIF orientation 5 to 8 swaps the axes, as OpenCV's decode does."""
    return photo_info(path).size


def photo_info(path: Path) -> PhotoInfo:
    """Oriented size and available lens identity, from one header read."""
    from PIL import Image

    if path.suffix.lower() in HEIF:
        import pillow_heif

        pillow_heif.register_heif_opener()
    with Image.open(path) as header:
        w, h = header.size
        exif = header.getexif()
        if header.format != "TIFF" and exif.get(274) in (5, 6, 7, 8):
            w, h = h, w
        tags = exif.get_ifd(34665) if 34665 in exif else exif
        # Lens model, optical focal length, digital zoom and 35 mm equivalent.
        lens = (
            str(tags.get(42036, "")),
            *(_number(tags, k) for k in (37386, 41988, 41989)),
        )
        return PhotoInfo((w, h), lens)


def _number(tags, key) -> float:
    """A positive EXIF number, 0 (missing) for an absent, non-finite or non-positive
    tag: a digital zoom ratio stored as 0/0 reads as nan."""
    value = float(tags.get(key, 0))
    return value if math.isfinite(value) and value > 0 else 0.0


def load_image(path: Path, sizes, *, turn=0) -> tuple[np.ndarray, ...]:
    """The photo at `path`, decoded once, as uint8 RGB [H, W, 3] at each (H, W) of
    `sizes` (area interpolation)."""
    import cv2

    if path.suffix.lower() in HEIF | {".tif", ".tiff"}:
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            oriented = ImageOps.exif_transpose(im)
            if oriented.mode.startswith("I;16"):
                gray = (np.asarray(oriented) >> 8).astype(np.uint8)
                img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                img = np.asarray(oriented.convert("RGB"))[:, :, ::-1]
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read {path}, convert it to JPEG or PNG")
    if turn:
        img = np.ascontiguousarray(np.rot90(img, turn))
    return tuple(
        cv2.cvtColor(
            cv2.resize(img, (int(w), int(h)), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        for h, w in sizes
    )


def image_names(p: PipelinePreset, data_root: Path, scene: str) -> list[str]:
    """The scene's image names, sorted, and their cameras checked, no image opened:
    the image directory's files or, with a camera per folder or EXIF camera
    (`p.camera_by`), every file under it by its path there (`_files_under`)."""
    image_dir = Path(data_root) / scene / p.image_subdir
    if p.camera_by == "shared":
        names = sorted(x.name for x in image_dir.iterdir() if x.is_file())
    else:
        names = sorted(_files_under(image_dir))
    camera_labels(names, p, Path(data_root) / scene)
    return names


def _files_under(image_dir: Path) -> list:
    """Every file under `image_dir` by its path there, through linked folders; an
    unreadable folder, an entry that does not stat (an unsearchable folder's, a broken
    or looping link) or a folder reached twice (a link loop) refused by its path."""

    def unreadable(error):
        raise ValueError(f"image_names: cannot list {error.filename}: {error.strerror}")

    seen, names = set(), []
    for root, _, files in os.walk(image_dir, onerror=unreadable, followlinks=True):
        if (real := os.path.realpath(root)) in seen:
            raise ValueError(f"image_names: {root} is {real}, listed already")
        seen.add(real)
        for f in files:  # os.walk puts an entry it cannot stat among the files
            try:
                regular = stat.S_ISREG(os.stat(Path(root, f)).st_mode)
            except OSError as error:
                unreadable(error)
            if regular:
                names.append(Path(root, f).relative_to(image_dir).as_posix())
    return names


def refiner_canvas(p: PipelinePreset, trunk, H0: int, W0: int) -> tuple:
    """(the trunk input, the refiner canvas) of an H0 x W0 image. The canvas is
    canvas_stride x store_ratio x the token grid of the trunk or the loader its
    `canvas_trunk` names."""
    trunk_hw = tuple(trunk.input_hw(H0, W0))
    name = getattr(trunk, "canvas_trunk", None)
    sizing = trunk if name is None else resolve(name)
    h, w = sizing.input_hw(H0, W0)
    cell = p.canvas_stride * p.store_ratio
    return trunk_hw, (cell * (h // sizing.patch), cell * (w // sizing.patch))


@dataclass(frozen=True)
class SceneImages:
    """A scene's photos at the sizes the front end reads. `source` fills `canvas` and
    `hr_canvas`, {name: uint8 [H, W, 3]}, as the trunk takes its windows."""

    names: list[str]  # sorted
    # (W, H) of the first photo: the canvas, and the frame of every camera unless the
    # preset keeps each photo's own pixels (`own_pixels`)
    run_wh: tuple[int, int]
    photo_wh: list[tuple[int, int]]  # each photo's own (W, H)
    trunk_hw: tuple[int, int]  # the trunk input
    init_hw: tuple[int, int] | None  # the init's input, if the trunk has another for it
    canvas_hw: tuple[int, int]  # the refiner canvas
    hr_hw: tuple[int, int] | None  # the canvas of the second cascade
    store_hw: tuple[int, int]  # the match grid
    canvas: dict
    hr_canvas: dict | None
    source: ImageSource

    def take(self, names, device) -> tuple[torch.Tensor, dict]:
        """The trunk's images of the next window on `device`, and the init's as
        `init_images` where the init has its own input size (`SharedForward.run`)."""
        batches = self.source.take(names, device)
        return batches[0], {} if self.init_hw is None else {"init_images": batches[-1]}


def scene_images(
    trunk,
    p: PipelinePreset,
    data_root: Path,
    scene: str,
    *,
    device: str = "cuda",
    pool: ThreadPoolExecutor | None = None,
    after: ImageSource | None = None,
    frame: PhotoFrame | None = None,
) -> SceneImages:
    """The photos of `scene`, whose loading starts now in the background. `trunk`: the
    trunk or its loader (its weight-free `input_hw`). A video comes in the trunk's
    chunks, one prepared ahead, or whole where its edge rule reads the init. `pool`: the
    decoding threads, shared between scenes. `after`: an earlier scene's source to load
    behind. A scene of one forward then loads whole, as its trunk takes every window
    before it runs."""
    image_dir = Path(data_root) / scene / p.image_subdir
    names = image_names(p, data_root, scene) if frame is None else list(frame.sizes)
    if not names:
        raise ValueError(f"{image_dir}: no images")
    if frame is None:
        photo_wh = [photo_header(image_dir / name) for name in names]
        if not p.own_pixels:
            check_aspect(names, photo_wh, photo_wh[0])
    else:
        photo_wh = list(frame.sizes.values())
    W0, H0 = photo_wh[0]
    trunk_hw, canvas_hw = refiner_canvas(p, trunk, H0, W0)
    store_hw = tuple(d // p.canvas_stride for d in canvas_hw)
    hr_hw = p.hr_scale and (p.hr_scale * canvas_hw[0], p.hr_scale * canvas_hw[1])
    init_hw = (
        tuple(trunk.init_input_hw(H0, W0)) if hasattr(trunk, "init_input_hw") else None
    )
    sizes = list(dict.fromkeys(s for s in (canvas_hw, hr_hw, trunk_hw, init_hw) if s))
    n = len(names)
    whole = not p.video or p.edges.one_forward(n, video=True, trunk_chunk=p.trunk_chunk)
    if not whole:
        core = core_indices(n, p.trunk_core)
        chunks = plan_chunks(n, [], p.trunk_chunk, core, p.trunk_overlap)[0]
    else:
        chunks = [list(range(i, min(i + WORKERS, n))) for i in range(0, n, WORKERS)]
    source = ImageSource(
        sizes,
        [[names[v] for v in chunk] for chunk in chunks],
        lambda name: (
            load_image(image_dir / name, sizes)
            if frame is None
            else load_image(image_dir / name, sizes, turn=frame.rotation(name))
        ),
        device,
        pool,
        batched=tuple(dict.fromkeys(s for s in (trunk_hw, init_hw) if s)),
        retain={canvas_hw, hr_hw},
        ahead=len(chunks) if after is not None and whole else 1,
        after=after,
    )
    return SceneImages(
        names=names,
        run_wh=(W0, H0),
        photo_wh=photo_wh,
        trunk_hw=trunk_hw,
        init_hw=init_hw,
        canvas_hw=canvas_hw,
        hr_hw=hr_hw,
        store_hw=store_hw,
        canvas=source.stores[canvas_hw],
        hr_canvas=None if hr_hw is None else source.stores[hr_hw],
        source=source,
    )


def image_resources(run):
    """Give a front-end invocation an exception-safe image resource scope."""

    @wraps(run)
    def wrapped(*args, **kwargs):
        with ExitStack() as resources:
            return run(*args, image_resources=resources, **kwargs)

    return wrapped


def close_preparations(futures):
    """Join every preparation and source, surfacing even late background errors."""
    primary = sys.exception()
    errors = []
    futures = iter(futures)
    for future in futures:
        if future.cancel():
            continue
        try:
            future.result().source.close()
        except BaseException as error:  # noqa: BLE001 - drain even on interrupt
            if not isinstance(error, Exception):
                try:
                    raise
                finally:
                    # An interrupt still owns the remaining preparations. Drain
                    # them before it escapes, retaining every unobserved failure.
                    try:
                        close_preparations(futures)
                    except Exception as other:  # noqa: BLE001 - report alongside the interrupt
                        if all(other is not e for e in errors):
                            errors.append(other)
                    finally:
                        for other in errors:
                            error.add_note(
                                f"another image preparation failed: {other!r}"
                            )
                            if hasattr(other, "__notes__"):
                                for note in other.__notes__:
                                    error.add_note(note)
            if error is not primary and all(error is not e for e in errors):
                errors.append(error)
    if errors:
        error = errors[0]
        for other in errors[1:]:
            error.add_note(f"another image preparation failed: {other!r}")
        raise error


def run_on(preparation, run, *args, **kwargs):
    """`run(*args, images=preparation, **kwargs)`, `preparation` a Future of a scene's
    `scene_images` (or None). Its source closes on every exit of `run`, so a source
    prepared behind it starts and its images go even where `run` never took them."""
    try:
        return run(*args, images=preparation, **kwargs)
    finally:
        if (
            preparation is not None
            and not preparation.cancelled()
            and preparation.exception() is None
        ):
            preparation.result().source.close()


def set_aside(preparation, preparations):
    """Under an error in flight, a failed `preparation` no scene took leaves
    `preparations`, so `close_preparations` raises the error in flight: a note on it."""
    primary = sys.exception()
    if primary is not None and not preparation.cancelled():
        error = preparation.exception()  # waits for it
        if isinstance(error, Exception):
            preparations.remove(preparation)
            primary.add_note(f"an image preparation no scene took failed: {error!r}")


def device_images(batch, device):
    """Compact NCHW to float on the destination, with IEEE division by 255.

    A device denominator avoids CUDA's scalar-divisor reciprocal multiplication.
    PyTorch's pinned allocator retains the donor until its asynchronous copy ends.
    """
    out = batch.to(device, non_blocking=True).float()
    return out.div_(out.new_full((), 255.0))


class ImageSource:
    """Decodes each photo once, at every size of `sizes`, and packs the windows `chunks`
    (lists of names) for the trunk into pinned uint8 batches.

    The first `ahead` windows start immediately. Taking a window releases the next one,
    which is decoded and packed while the caller uses this one. `after`: an earlier
    source this one starts behind, once that one has prepared its last window, failed or
    closed, so the two never share decoders.
    `stores`: {size: {name: image}}. `batched`: the sizes a window's batches hold.
    `retain`: the sizes whose images the caller reads from the stores. An image of any
    other size goes after its last window.
    """

    def __init__(
        self,
        sizes,
        chunks,
        load,
        device,
        pool=None,
        *,
        batched,
        retain,
        ahead=1,
        after=None,
    ):
        self.chunks, self.load = chunks, load
        self.batched, self.retain = batched, retain
        self.stores = {size: {} for size in sizes}
        self.wait_s = []
        self.failure_observed = False
        self.advance, self.stopped, self.ready = Semaphore(ahead), Event(), Queue()
        self.go = Event()  # set once `after` ends, or at once
        before = None if after is None else after.done  # before any thread starts
        self.pool = pool or ThreadPoolExecutor(WORKERS)
        self.owns_pool = pool is None
        self.coordinator = ThreadPoolExecutor(1)
        self.done = self.coordinator.submit(self._run, device)
        if before is None:
            self.go.set()
        else:
            before.add_done_callback(lambda _: self.go.set())

    def _run(self, device):
        try:
            self.go.wait()
            self._produce(device)
        except BaseException as error:
            self.ready.put(error)
            raise

    def _produce(self, device):
        last = {n: k for k, chunk in enumerate(self.chunks) for n in chunk}
        longest = max(map(len, self.chunks))
        loaded = set()
        for k, chunk in enumerate(self.chunks):
            self.advance.acquire()
            if self.stopped.is_set():
                raise CancelledError("image preparation closed")
            missing = [n for n in chunk if n not in loaded]
            for name, images in zip(missing, self.pool.map(self.load, missing)):
                for store, img in zip(self.stores.values(), images):
                    store[name] = img
            loaded.update(missing)
            batches = []
            for size in self.batched:
                store = self.stores[size]
                batch = torch.empty(
                    (longest, 3, *size),
                    dtype=torch.uint8,
                    pin_memory=str(device).startswith("cuda"),
                )[: len(chunk)]  # one allocation size, reusable even for short windows
                np.stack(
                    [store[n].transpose(2, 0, 1) for n in chunk], out=batch.numpy()
                )
                batches.append(batch)
                if size not in self.retain:
                    for name in chunk:
                        if last[name] == k:
                            del store[name]
            self.ready.put(tuple(batches))
            del batch, batches  # the pinned allocator reuses them once uploaded

    def take(self, names, device) -> tuple[torch.Tensor, ...]:
        """The next window's batches as float images on `device`, one per `batched`
        size."""
        if self.stopped.is_set():
            raise RuntimeError("image source is closed")
        if list(names) != self.chunks[len(self.wait_s)]:
            raise ValueError("image source consumed outside its planned window order")
        start = time.perf_counter()
        batches = self.ready.get()
        self.wait_s.append(time.perf_counter() - start)
        if isinstance(batches, BaseException):
            self.failure_observed = True
            raise batches
        self.advance.release()
        return tuple(device_images(b, device) for b in batches)

    def close(self):
        if self.done is None:
            return
        self.stopped.set()
        self.go.set()  # a source still waiting behind `after` stops without it
        self.advance.release()
        self.coordinator.shutdown(wait=True)
        if self.owns_pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        # Drop queued buffers, images and exception tracebacks even when a caller
        # retains the scene's Future (e.g. --keep-going after a failure).
        while not self.ready.empty():
            self.ready.get_nowait()
        for store in self.stores.values():
            store.clear()
        done, self.done = self.done, None
        if self.failure_observed:
            return
        try:
            done.result()
        except CancelledError:
            pass  # closing an unused source deliberately cancels its remaining work
