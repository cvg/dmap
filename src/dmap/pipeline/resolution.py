# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Resolve a validated reconstruction config against the selected image headers."""

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import dmap.ba as dense
from dmap.ba import read_cameras_txt, read_sparse_model, two_phases
from dsolve import Camera, Gauge
from dsolve.cameras import MODELS
from dsolve.dense import trust_region
from dsolve.factors import CauchyLoss, Pixels

from . import scene
from dmap.config import SAMPLER, Config
from .edges import CycleFilter, LeverageRule
from .frontend import resolve
from .init import LENSES, labels_and_models
from .orientation import PhotoFrame, photo_frame
from .presets import PipelinePreset

SHARING = ("auto", "single", "per-folder", "per-image")


@dataclass(frozen=True)
class Photos:
    """Selected relative paths in view order, oriented sizes and camera labels."""

    sizes: dict[str, tuple[int, int]]
    labels: list
    infer_cameras: bool
    frame: PhotoFrame
    models: dict

    def camera_models(self, d):
        """The surviving labels in the dense input's actual camera order."""
        if len(set(self.models.values())) < 2:
            return ()
        by_name = dict(zip(self.sizes, self.labels))
        rows = dict(zip(d.camera_of_view, d.names))
        return tuple(self.models[by_name[rows[i]]] for i in range(len(rows)))


def other_sharing(names, a, b):
    """Two names that share a camera in one of the label lists `a`, `b` and not in
    the other, or None when both lists share the same way."""
    seen_a, seen_b = {}, {}
    for name, x, y in zip(names, a, b, strict=True):
        for seen, key, other in ((seen_a, x, y), (seen_b, y, x)):
            first, value = seen.setdefault(key, (name, other))
            if value != other:
                return first, name
    return None


@dataclass(frozen=True)
class CameraOptions:
    """Share by oriented size and lens, or by a camera table (a camera_of_image.txt or
    a COLMAP model folder, whose calibration is not read). The camera model and its
    free parameters not given are the preset's. Supplied calibration defaults to
    held."""

    camera_model: str | None = None
    fx_fy: str | None = None
    principal_point: str | None = None
    cameras: str = "auto"
    intrinsics: Path | None = None
    refine_intrinsics: bool = False
    camera_table: Path | None = None

    @classmethod
    def from_config(cls, c):
        fixed = c.intrinsics and not c.refine_intrinsics
        return cls(
            camera_model=None if c.model == "auto" else c.model,
            cameras=c.sharing,
            fx_fy=c.fx_fy,
            principal_point="held" if fixed else c.principal_point,
            camera_table=Path(c.table) if c.table else None,
            intrinsics=Path(c.intrinsics) if c.intrinsics else None,
            refine_intrinsics=c.refine_intrinsics,
        )

    def _assignments(self, headers, default):
        """Labels in view order and calibration rows in sorted label order."""
        path, model = self.intrinsics, self.camera_model
        named, models = None, {}
        if self.camera_table is not None:
            if self.cameras != "auto":
                raise ValueError(
                    f"--camera-table names the cameras, drop --cameras {self.cameras}"
                )
            labels, models = labels_and_models(
                list(headers), self.camera_table, model or default
            )
            named = dict(zip(headers, labels))
            choices = set(models.values())
            if len(choices) > 1 and not choices <= set(LENSES[:3]):
                raise ValueError(
                    f"Mixed lenses {sorted(choices)}. Use two runs or one common model."
                )
            if models:
                model = max(choices, key=LENSES.index)
        labels = []
        known = None
        if path and Path(path).is_dir():
            if self.cameras != "auto":
                raise ValueError("A COLMAP model supplies cameras, use --cameras auto")
            m = read_sparse_model(path)
            by_name = dict(zip(m.names, m.camera_of_view))
            for n, (wh, _) in headers.items():
                if n not in by_name or tuple(m.camera_size[by_name[n]]) != wh:
                    raise ValueError(f"Need calibration for {n} at size {wh}")
                labels.append(by_name[n])
            if named is not None and (
                pair := other_sharing(list(headers), list(named.values()), labels)
            ):
                raise ValueError(
                    f"--intrinsics {path} shares cameras unlike --camera-table "
                    f"{self.camera_table}: {pair[0]} and {pair[1]} share a camera in "
                    "one and not in the other. Drop --camera-table to take the "
                    "model's cameras, or pass a model of the table's sharing"
                )
            used = sorted(set(labels))
            model = model or m.camera_models[used[0]]
            if models:
                models = {i: models[l] for i, l in zip(labels, named.values())}
            if any(m.camera_models[i] != models.get(i, model) for i in used):
                raise ValueError(f"Supply only {model} calibration")
            known = np.stack(
                [
                    dense.convert_camera(m.camera_models[i], m.camera_params[i], model)
                    if models
                    else m.camera_params[i]
                    for i in used
                ]
            )
            return labels, model, known, models

        by_label = {}
        for name, (wh, lens) in headers.items():
            # Fall back to the folder only without EXIF lens or zoom metadata.
            folder = str(Path(name).parent)
            label = (
                named[name]
                if named is not None
                else {
                    "single": "",
                    "auto": (wh, *lens, "" if any(lens) else folder),
                    "per-folder": (wh, folder),
                    "per-image": name,
                }.get(self.cameras)
            )
            if label is None:
                raise ValueError(f"Choose cameras from {SHARING}")
            first = by_label.setdefault(label, wh)
            if first != wh:
                if named is not None:
                    raise ValueError(
                        f"{name}: camera {label!r} of --camera-table holds photos of "
                        f"{first} and {wh} pixels, give each size its own camera in "
                        "the table"
                    )
                raise ValueError(f"{name}: mixed sizes, use --cameras auto")
            labels.append(label)
        if path:
            rows = read_cameras_txt(Path(path))
            by_size = defaultdict(list)
            for _, (lens, w, h, params) in sorted(rows.items()):
                model = model or lens
                by_size[(lens, w, h)].append(params)
            known = []
            for label in sorted(by_label):
                source = models.get(label, model)
                matches = by_size[source, *by_label[label]]
                if not matches or len(rows) != len(by_label):
                    raise ValueError("Supply one matching cameras.txt row per camera")
                params = matches.pop(0)
                known.append(
                    dense.convert_camera(source, params, model)
                    if source != model
                    else params
                )
            known = np.array(known)
        elif self.refine_intrinsics:
            raise ValueError("camera.refine_intrinsics needs --intrinsics")
        return labels, model, known, models

    def _free(self, camera, model, lens):
        """The free parameters of `model`: those the options name, else the preset's
        `camera`'s, and every distortion of a model other than the preset's."""
        tied = self.fx_fy == "tied" or (self.fx_fy is None and "fx" not in camera.free)
        free = ("f",) if tied else lens.focal
        pp = self.principal_point
        if pp == "free" or (pp is None and "cx" in camera.free):
            free += ("cx", "cy")
        same = model == camera.model
        return free + tuple(x for x in lens.dist if not same or x in camera.free)

    def configure(self, headers, base=None, *, turn="auto"):
        """Resolve camera sharing and the free parameters: the BA settings `base`
        (default: the method defaults) on the camera the options name."""
        base = base or base_options(Config())
        labels, model, known, models = self._assignments(headers, base.camera.model)
        sizes = {n: wh for n, (wh, _) in headers.items()}
        if self.fx_fy not in (None, "tied", "free") or self.principal_point not in (
            None,
            "held",
            "free",
        ):
            raise ValueError("Choose fx_fy tied/free and principal_point held/free")
        model = model or base.camera.model
        if model not in LENSES:
            raise ValueError(f"unsupported camera {model}, choose one of {LENSES}")
        lens = MODELS[model]
        if known is not None and (
            not np.isfinite(known).all() or (known[:, : len(lens.focal)] <= 0).any()
        ):
            raise ValueError("cameras.txt needs finite rows and positive focal lengths")
        free = ()
        if known is not None and not self.refine_intrinsics:
            if "free" in (self.fx_fy, self.principal_point):
                raise ValueError("Set camera.refine_intrinsics=true to free parameters")
        else:
            if self.fx_fy == "free" and len(lens.focal) == 1:
                raise ValueError(
                    f"{model} has one focal, use camera.fx_fy=tied or PINHOLE"
                )
            free = self._free(base.camera, model, lens)
        camera, phases = Camera(model, free), base.phases
        if camera != base.camera:
            phased = bool(free and (lens.dist or "cx" in free))
            phases = _phases(free, base.solver.max_num_iterations) if phased else ()
        ba = replace(base, camera=camera, rolling_shutter=None, phases=phases)
        photos = Photos(
            sizes,
            labels,
            self.cameras == "auto" and known is None and self.camera_table is None,
            photo_frame(sizes, turn),
            models,
        )
        return photos, ba, known


def _phases(free, total):
    """Initially hold the principal point for a quarter of the pilot."""
    first = total // 4
    if not first:
        return ()
    start, end = two_phases(free)
    return replace(start, iterations=first), replace(end, iterations=total - first)


def base_options(cfg):
    b = cfg.ba
    pilot = b.gnc_schedule[0] if b.loss == "gnc" else b.cauchy
    gauge = "first_frame" if b.gauge == "first_pose" else "first_frame_scale"
    camera = Camera("PINHOLE", ("f", "cx", "cy"))
    return dense.DensePreset(
        name=cfg.method,
        camera=camera,
        phases=_phases(camera.free, pilot.iterations),
        gauge=Gauge(gauge, "pose"),
        solver=trust_region(
            max_trust_region_radius=1e16,
            landmark_damping=b.landmark_damping,
            max_num_iterations=pilot.iterations,
        ),
        loss=CauchyLoss(a=Pixels(pilot.scale_px), invalid="ceiling"),
    )


def gnc_stages(ba, b, *, include_pilot=True):
    """`ba` under the schedule of the config block `b`. Without the pilot it continues
    a finished solve of `ba`."""
    pilot, *stages = b.gnc_schedule
    return dense.gnc_preset(
        ba,
        include_pilot=include_pilot,
        pilot=pilot.scale_px,
        scale=stages[0].scale_px,
        caps=tuple(s.cap_px for s in stages),
        iterations=tuple(s.iterations for s in b.gnc_schedule),
    )


@dataclass(frozen=True)
class Resolved:
    config: Config
    pipeline: PipelinePreset
    photos: Photos
    known: np.ndarray | None


def resolve_scene(cfg: Config, headers, *, out=None, progress=print) -> Resolved:
    """With an output folder, admit this run against GPU, host and disk space."""
    c, m, pairs, compute = cfg.camera, cfg.matching, cfg.pairs, cfg.compute
    camera = CameraOptions.from_config(c)
    photos, ba, known = camera.configure(headers, base_options(cfg), turn=c.turn)
    if not (c.table or c.intrinsics):
        c = replace(c, model=ba.camera_model)
    if known is not None and not c.refine_intrinsics:
        c = replace(c, principal_point="held")

    sampled = compute.attention != "exact"
    auto = compute.memory == "auto"
    memory = ("lean" if sampled else "default") if auto else compute.memory
    lean = memory in ("lean", "offload")
    switches = SAMPLER[compute.attention]
    if lean:
        switches += ("lean",)
    if memory == "offload":
        switches += ("offload",)
    p = PipelinePreset(
        name=cfg.method,
        image_subdir="",
        calib_subdir="",
        video=False,
        g2f=0,
        intrinsics="predicted",
        write_dist_fit=False,
        score=None,
        trunk=resolve("dmap.matcher.weights:model_trunks")()[cfg.model],
        trunk_numerics=switches,
        refine_project_views=lean,
        refine_greedy_order=lean,
        feature_cache_gib=compute.feature_cache_gib if lean else None,
        anchor=m.scale_anchor_px,
        refiner_strides=m.refine_strides,
        refine_chunk=m.refine_batch,
        canvas_stride=m.ba_stride,
        store_ratio=int(16 * m.refine_scale / m.ba_stride),
        hr_scale=2 if m.hr_refine else None,
        hr_refiner_strides=(4, 2, 1) if m.hr_refine else (),
        edges=LeverageRule(
            k=m.pairs_per_view,
            weight=pairs.weight,
            seed=pairs.seed,
            symmetric=pairs.symmetric,
            min_matches=pairs.min_matches,
            min_certainty=pairs.min_certainty,
            min_edges_per_view=pairs.min_edges_per_view,
        ),
        cycle_filter=CycleFilter(cycle_filter_px=m.cycle_filter_px)
        if m.cycle_filter_px is not None
        else None,
        loss=cfg.ba.loss,
        ba=gnc_stages(ba, cfg.ba) if cfg.ba.loss == "gnc" else ba,
    )
    if out is not None:
        p = scene.fit_photos(
            p,
            resolve(p.trunk),
            [(len(headers), photos.frame.details()["canvas_wh"])],
            None if auto else switches,
            "cuda",
            progress,
            outputs=(out, 1 + cfg.output.save_initial),
        )
        if "offload" in p.trunk_numerics:
            memory = "offload"
    cfg = replace(cfg, camera=c, compute=replace(compute, memory=memory))
    return Resolved(cfg, p, photos, known)
