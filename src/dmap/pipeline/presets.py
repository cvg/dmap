# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Resolved front-end and bundle adjustment settings for one scene."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dsolve.errors import refuse_setting
from dmap.ba import DensePreset
from dsolve import Camera, Refusal, Refused
from dsolve.cameras import MODELS

from .edges import (
    CycleFilter,
    EdgeRule,
)
from .frontend import DEFAULT_TRUNK

#: the BA's match grid is RATIO x the trunk's token grid (the matcher's coarse warp is
#: on it)
RATIO = 4
#: edges per coarse decode call
DECODE_CHUNK = 4
#: where the initial cameras come from: "predicted": the trunk's, fx = fy, the median
#: over one camera's photos; "gt": the dataset's K (`<scene>/intrins/<stem>.txt`, in
#: each photo's own pixels), one K per camera; "gt_perimage": the dataset's K, one
#: camera per image. One camera, or one per label of `camera_pattern` or
#: `camera_table`. The start only: the dense-BA preset (`ba`) frees or holds it.
#: `camera_table`: a path relative to the scene, a camera_of_image.txt or a COLMAP
#: model folder whose camera ids name the cameras (`init.read_camera_table`).
#: `own_pixels`: each camera in its photos' own pixels (photos of several aspect
#: ratios, each stretched onto the first photo's canvas for matching), else every
#: camera in the run's pixels, the first photo's, of one aspect ratio.
INTRINSICS = ("predicted", "gt", "gt_perimage")
#: how the photos share cameras: "shared": one camera, or one per label of
#: `camera_pattern` or `camera_table`; "folder": one per image folder (the images are
#: listed recursively, a name is its path under `image_subdir`); "exif": one per EXIF
#: camera (make, model, focal length, image size), a photo without an EXIF model in its
#: folder's camera (`init.camera_labels`). Each camera starts from its own photos.
CAMERA_BY = ("shared", "folder", "exif")
#: the BA camera models `with_camera_model` sets
BA_CAMERA_MODELS = ("PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV")


@dataclass(frozen=True)
class PipelinePreset:
    """Explicit settings shared by reconstruction and benchmark runs."""

    name: str
    image_subdir: str  # the images, under each scene directory
    calib_subdir: str  # the ground-truth calibration, under each scene directory
    # the refiner's scale-factor anchor, in pixels (512: its training value)
    anchor: int
    refiner_strides: tuple  # the refiner's cascade, coarsest first
    canvas_stride: int  # the match grid = the refiner canvas / canvas_stride
    refine_chunk: int  # edges per refiner call
    edges: EdgeRule  # the view graph
    video: bool  # sequence, in chunks unless the pair rule reads the init
    g2f: int  # the trunk's first g2f global blocks run as per-frame attention
    intrinsics: str  # one of INTRINSICS
    # a zero radial distortion is written beside the init (dist_fit.json)
    write_dist_fit: bool
    trunk_chunk: int | None = 100  # video views per forward, None for all
    trunk_core: int = 30  # video: the keyframe core every chunk holds
    trunk_overlap: int = 5  # video: frames shared by neighbouring blocks
    ba: DensePreset = field(kw_only=True)
    # `run` loads the next scene's images while a scene runs (False: when it starts)
    prefetch: bool = True
    camera_pattern: str | None = None  # re.match: the name's (?P<camera>...) capture
    camera_table: str | None = None  # each photo's camera: a table in the scene
    own_pixels: bool = False  # each camera in its photos' own pixels
    camera_by: str = "shared"  # one of CAMERA_BY
    hr_scale: int | None = None  # second refiner cascade at hr_scale x canvas
    hr_refiner_strides: tuple = ()
    hr_feature_cache: int = 32  # most views of HR VGG19-BN features held at once
    score: str | None = None
    trunk: str = DEFAULT_TRUNK
    loss: str = "cauchy"
    camera_choices: tuple[Camera, ...] = ()  # choose one before running
    scene_list: Path | None = None
    # a refined match counts only where it passes (None: every match counts)
    cycle_filter: CycleFilter | None = None
    # the refiner's large-scene options (`dmap.matcher.refiner.load_refiner`): each moves the
    # matches in the last bits, so every preset keeps them off
    refine_project_views: bool = False
    refine_greedy_order: bool = False
    # the refiner's view features computed as its batches need them, in a device cache
    # of this many GiB (None: every view's at once), the matches in host memory where
    # the device has no room (`pipeline.large_scene`). The same values where the cache
    # holds every view's, else they move in the last bits
    feature_cache_gib: float | None = None
    # the trunk's numerics switches (`dmap.matcher.backends.numerics.OPTIONS`), each changing
    # the output, () in every shipped preset, and the sampled attention's key budget, a
    # fraction of the patch keys (None: the sampler's own)
    trunk_numerics: tuple = ()
    trunk_sample_fraction: float | None = None

    store_ratio: int = RATIO

    def __post_init__(self):
        if not isinstance(self.edges, EdgeRule):
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        f"edges {self.edges!r}",
                        "an EdgeRule",
                        "pass a dmap.pipeline.edges.EdgeRule",
                    )
                ]
            )
        if not isinstance(self.ba, DensePreset):
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        f"ba {self.ba!r}",
                        "a DensePreset",
                        "pass a dmap.ba.DensePreset",
                    )
                ]
            )
        if self.intrinsics not in INTRINSICS:
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        f"intrinsics {self.intrinsics!r}",
                        f"one of {INTRINSICS}",
                        f"set intrinsics to one of {INTRINSICS}",
                    )
                ]
            )
        if self.camera_table is not None and (
            not isinstance(self.camera_table, str | os.PathLike)
            or not str(self.camera_table)
        ):
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        f"camera_table {self.camera_table!r}",
                        "a path relative to the scene",
                        "name the table: camera_table='camera_of_image.txt' or a "
                        "COLMAP model folder such as 'dslr_calibration_undistorted'",
                    )
                ]
            )
        if self.camera_pattern is not None and self.camera_table:
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        "camera_pattern and camera_table",
                        "one camera grouping",
                        "set camera_pattern or camera_table, not both",
                    )
                ]
            )
        if self.camera_by not in CAMERA_BY or (
            self.camera_by != "shared"
            and (self.camera_pattern is not None or self.camera_table)
        ):
            raise refuse_setting(
                f"preset {self.name}",
                f"camera_by {self.camera_by!r}",
                f"one of {CAMERA_BY}, one camera grouping",
                "set camera_by, or camera_pattern / camera_table with 'shared'",
            )
        if (
            self.camera_pattern is not None
            or self.camera_table
            or self.camera_by != "shared"
        ) and self.intrinsics == "gt_perimage":
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        "a camera grouping with intrinsics 'gt_perimage'",
                        "gt_perimage makes one camera per image",
                        "set intrinsics='gt' (one K per camera) or 'predicted'",
                    )
                ]
            )
        if self.hr_scale is not None:
            if (
                type(self.hr_scale) is not int
                or self.hr_scale < 2
                or not self.hr_refiner_strides
                or not set(self.hr_refiner_strides) <= set(self.refiner_strides)
                or self.hr_feature_cache < 2
            ):
                raise Refused(
                    [
                        Refusal(
                            "setting",
                            f"preset {self.name}",
                            f"hr_scale={self.hr_scale}, "
                            f"hr_refiner_strides={self.hr_refiner_strides}, "
                            f"hr_feature_cache={self.hr_feature_cache}",
                            "valid HR cascade settings",
                            "set hr_scale>=2, hr_refiner_strides subset of "
                            "refiner_strides, hr_feature_cache>=2",
                        )
                    ]
                )
        elif self.hr_refiner_strides:
            raise Refused(
                [
                    Refusal(
                        "setting",
                        f"preset {self.name}",
                        f"hr_refiner_strides={self.hr_refiner_strides}",
                        "hr_scale is None",
                        "set hr_scale>=2",
                    )
                ]
            )
        if self.loss not in ("cauchy", "gnc"):
            raise ValueError(f"unknown loss {self.loss!r}")

    def prepared_scenes(self, root: Path) -> list[str]:
        """The prepared directories for a flat dataset, in scene name order."""
        return sorted(
            d.name for d in root.iterdir() if (d / self.image_subdir).is_dir()
        )

    @property
    def count_missing(self) -> bool:
        """Include failed scenes in the protocol's denominator."""
        return False

    @property
    def score_kind(self) -> str | None:
        """The name of the scoring protocol."""
        return self.score

    def for_run(self, camera_model: str | None = None) -> PipelinePreset:
        """Resolve the camera before loading models or solving: a preset's required
        choice (`camera_choices`), else `camera_model` as the BA camera
        (`with_camera_model`, None: the preset's). The preset's write_dist_fit holds
        unless the camera has no k1."""
        if not self.camera_choices:
            if camera_model is None:
                return self
            ba = with_camera_model(self.ba, camera_model)
            if ba is self.ba:
                return self
            fit = self.write_dist_fit and "k1" in ba.camera.free
            return replace(self, ba=ba, write_dist_fit=fit)
        for camera in self.camera_choices:
            if camera.model == camera_model:
                return replace(
                    self,
                    ba=replace(self.ba, camera=camera),
                    camera_choices=(),
                    write_dist_fit=self.write_dist_fit and "k1" in camera.free,
                )
        choices = " or ".join(c.model for c in self.camera_choices)
        raise ValueError(f"{self.name} needs --camera-model {choices}")

    @property
    def rolling_shutter(self) -> bool:
        """The BA searches the readout time (`ba.rolling_shutter`): the front end
        estimates the angular velocities from the init."""
        return self.ba.rolling_shutter is not None


def camera_note(model: str) -> str:
    """The line reconstructions print at their start: the BA's
    camera model and, when it has no lens distortion, the one a phone's photos need."""
    note = f"Camera model {model}."
    if MODELS[model].dist:
        return note
    return note + (
        " Photos straight from a phone or a camera usually need "
        "--camera-model SIMPLE_RADIAL."
    )


def with_camera_model(ba: DensePreset, model: str) -> DensePreset:
    """`ba` with its camera as `model` (one of BA_CAMERA_MODELS, from one of them):
    the same free focal and principal point, every distortion parameter of `model`
    freed (each starts at 0 on a pinhole init, `convert_camera`), the same phases.
    A preset whose camera is `model` already is returned."""
    if model not in BA_CAMERA_MODELS or ba.camera_model not in BA_CAMERA_MODELS:
        raise refuse_setting(
            f"dense-BA preset {ba.name}",
            f"camera {ba.camera_model} as {model!r}",
            f"a camera of {BA_CAMERA_MODELS} as one of them",
            f"choose a camera model of {BA_CAMERA_MODELS}",
        )
    if model == ba.camera_model:
        return ba
    free = tuple(x for x in ba.camera.free if x not in MODELS[ba.camera_model].dist)
    return replace(ba, camera=Camera(model, free=free + MODELS[model].dist))
