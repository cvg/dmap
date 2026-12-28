# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Reconstruction settings. Load files in order, then flags and dotted overrides.

Matching uses the same canvas and pair selection for all inputs. Video and
sequential photos default to a single camera unless a sharing mode, a camera
table or a COLMAP model supplies the grouping.
Even two views use the same overlap graph.
"""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from difflib import get_close_matches
from pathlib import Path
from typing import Literal, get_args, get_origin

import yaml

from dsolve.errors import refuse_setting

from .methods import DEFAULT, method


@dataclass(frozen=True, kw_only=True)
class Input:
    fps: float = 4.0
    max_images: int | None = None
    sequential: bool = False


@dataclass(frozen=True, kw_only=True)
class Camera:
    # Keep auto when a supplied calibration determines the lens on replay.
    model: Literal[
        "auto", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE"
    ] = "auto"
    sharing: Literal["auto", "single", "per-folder", "per-image"] = "auto"
    principal_point: Literal["free", "held"] = "free"
    fx_fy: Literal["tied", "free"] = "tied"
    turn: Literal["auto", "left", "right", "off"] = "auto"
    table: str | None = None
    intrinsics: str | None = None
    refine_intrinsics: bool = False


@dataclass(frozen=True, kw_only=True)
class Pairs:
    rule: Literal["leverage"] = "leverage"
    symmetric: bool = True
    weight: Literal["covisibility", "plane_mean"] = "covisibility"
    seed: int = 0
    min_matches: int = 16
    min_certainty: float = 0.1
    min_edges_per_view: int = 1


@dataclass(frozen=True, kw_only=True)
class Matching:
    pairs_per_view: int = 12
    cycle_filter_px: float | None = 3.0
    refine_scale: float = 1.0
    ba_stride: int = 4
    refine_strides: tuple[int, ...] = (4, 2, 1)
    scale_anchor_px: int = 512
    refine_batch: int = 8
    hr_refine: bool = False


@dataclass(frozen=True, kw_only=True)
class Stage:
    scale_px: float
    cap_px: float | None
    iterations: int


@dataclass(frozen=True, kw_only=True)
class Cauchy:
    scale_px: float = 2.0
    iterations: int = 20


@dataclass(frozen=True, kw_only=True)
class BA:
    loss: Literal["gnc", "cauchy"] = "gnc"
    gnc_schedule: tuple[Stage, ...] = (
        Stage(scale_px=2.0, cap_px=None, iterations=20),
        Stage(scale_px=0.5, cap_px=10.0, iterations=20),
        Stage(scale_px=0.5, cap_px=5.0, iterations=40),
    )
    cauchy: Cauchy = Cauchy()
    gauge: Literal["first_pose", "first_pose_and_scale"] = "first_pose"
    landmark_damping: float = 1e-4


#: the trunk's sampler of each `compute.attention` (dmap.matcher.backends.numerics)
SAMPLER = {
    "exact": (),
    "sampled": ("asap3r",),
    "sampled_fast": ("asap3r_light",),
}


@dataclass(frozen=True, kw_only=True)
class Compute:
    attention: Literal["exact", "sampled", "sampled_fast"] = "sampled"
    memory: Literal["auto", "default", "lean", "offload"] = "auto"
    feature_cache_gib: float = 24.0


@dataclass(frozen=True, kw_only=True)
class Output:
    save_initial: bool = False


@dataclass(frozen=True, kw_only=True)
class Config:
    version: int = 1
    method: str = DEFAULT
    model: str = "loopmap"
    input: Input = Input()
    camera: Camera = Camera()
    pairs: Pairs = Pairs()
    matching: Matching = Matching()
    ba: BA = BA()
    compute: Compute = Compute()
    output: Output = Output()


class _Loader(yaml.SafeLoader):
    """Plain YAML data, with true/false booleans so camera.turn can be off."""

    def compose_node(self, parent, index):
        event = self.peek_event()
        if isinstance(event, yaml.AliasEvent) or event.tag is not None:
            raise yaml.YAMLError(f"aliases and explicit tags at {event.start_mark}")
        return super().compose_node(parent, index)

    def resolve(self, kind, value, implicit):
        tag = super().resolve(kind, value, implicit)
        if tag == "tag:yaml.org,2002:bool" and value.lower() not in ("true", "false"):
            return self.DEFAULT_SCALAR_TAG
        return tag

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if key.tag != self.DEFAULT_SCALAR_TAG:
                raise yaml.YAMLError(f"expected a string key at {key.start_mark}")
            if key.value in seen:
                raise yaml.YAMLError(f"duplicate key {key.value!r} at {key.start_mark}")
            seen.add(key.value)
        return super().construct_mapping(node, deep)

    def get_single_data(self):
        node = self.get_single_node()
        if node is None or (node.tag == "tag:yaml.org,2002:null" and node.value == ""):
            return ...  # Distinguish an empty document from explicit null.
        return self.construct_document(node)


def _yaml(text, where, *, document=False):
    try:
        value = yaml.load(text, Loader=_Loader)
    except (yaml.YAMLError, ValueError, OverflowError) as exc:
        raise refuse_setting(where, str(exc), "invalid YAML", "use plain YAML") from exc
    if value is ...:
        _require(document, where, text, "a YAML value")
        return {}
    return value


def _require(ok, path, value, expected):
    if not ok:
        raise refuse_setting(path, repr(value), "invalid value", f"expected {expected}")


def _scalar(spec, value, path, directory):
    args = get_args(spec)
    if type(None) in args:
        if value is None:
            return None
        spec = args[0]
    if get_origin(spec) is Literal:
        _require(type(value) is str and value in args, path, value, args)
    elif spec is float:
        _require(type(value) in (int, float), path, value, "a number")
        try:
            value = float(value)
        except OverflowError:
            value = math.inf
        _require(math.isfinite(value), path, value, "a finite number")
    elif path in ("camera.table", "camera.intrinsics"):
        _require(isinstance(value, (str, Path)) and value, path, value, "a path")
        _require("\0" not in str(value), path, value, "a path without null bytes")
        return str((directory / value).resolve())
    else:
        _require(type(value) is spec, path, value, spec.__name__)

    if path == "version":
        _require(value == 1, path, value, "schema version 1")
    elif path == "input.max_images":
        _require(value >= 2, path, value, "at least 2 images")
    elif path == "pairs.min_certainty":
        _require(0 <= value < 1, path, value, "a number in [0, 1)")
    elif path in (
        "pairs.min_matches",
        "pairs.min_edges_per_view",
        "ba.landmark_damping",
    ):
        _require(value >= 0, path, value, "a nonnegative value")
    elif spec in (int, float) and path != "pairs.seed":
        _require(value > 0, path, value, "a positive value")
    return value


def _merge(spec, base, value, path, directory, written):
    """Walk the declared schema. Only dataclass blocks inherit individual fields."""
    if is_dataclass(spec):
        if isinstance(value, spec):
            value = asdict(value)
        _require(isinstance(value, Mapping), path or "config", value, "a mapping")
        schema = {f.name: f.type for f in fields(spec)}
        changes = {}
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            _require(isinstance(key, str), child, key, "a string key")
            if key not in schema:
                close = get_close_matches(key, schema)
                hint = f"did you mean {close[0]}? " if close else ""
                raise refuse_setting(
                    child,
                    repr(item),
                    "unknown key",
                    hint + f"keys: {', '.join(schema)}",
                )
            changes[key] = _merge(
                schema[key], getattr(base, key, None), item, child, directory, written
            )
        if base is None:  # Every item in a replacement schedule must be complete.
            for key in schema:
                _require(
                    key in changes, f"{path}.{key}", None, "a required stage field"
                )
            return spec(**changes)
        return replace(base, **changes)
    written.add(path)
    if get_origin(spec) is tuple:
        _require(isinstance(value, (tuple, list)), path, value, "a list")
        item = get_args(spec)[0]
        return tuple(
            _merge(item, None, v, f"{path}[{i}]", directory, written)
            for i, v in enumerate(value)
        )
    return _scalar(spec, value, path, directory)


def _validate(cfg, recipe):
    _require(cfg.method == recipe.name, "method", cfg.method, recipe.name)
    _require(cfg.model in recipe.models, "model", cfg.model, recipe.models)
    if cfg.compute.attention == "sampled_fast" and cfg.model != "loopmap":
        raise refuse_setting(
            "compute.attention",
            "sampled_fast",
            f"model {cfg.model}",
            "use sampled, or --model loopmap",
        )
    c, m = cfg.camera, cfg.matching
    if c.table and c.sharing != "auto":
        raise refuse_setting(
            "camera.sharing", c.sharing, "camera.table sets sharing", "use auto"
        )
    if c.refine_intrinsics and not c.intrinsics:
        raise refuse_setting(
            "camera.refine_intrinsics",
            "true",
            "no calibration",
            "set camera.intrinsics",
        )
    _require(
        m.refine_strides and set(m.refine_strides) <= {4, 2, 1},
        "matching.refine_strides",
        m.refine_strides,
        "strides from 4, 2, 1",
    )
    scale, denominator = m.refine_scale.as_integer_ratio()
    _require(
        (16 * scale) % (m.ba_stride * denominator) == 0,
        "matching.refine_scale",
        m.refine_scale,
        "a multiple of matching.ba_stride / 16 for an integer store ratio",
    )
    stages = cfg.ba.gnc_schedule
    name = "ba.gnc_schedule"
    _require(len(stages) >= 2, name, stages, "a pilot and at least one capped stage")
    for i, s in enumerate(stages):
        _require(
            (s.cap_px is None) == (i == 0),
            f"{name}[{i}].cap_px",
            s.cap_px,
            "null for the pilot and a positive cap thereafter",
        )
        if i and s.scale_px != stages[1].scale_px:
            raise refuse_setting(
                f"{name}[{i}].scale_px",
                str(s.scale_px),
                "GNC uses one scale for all capped stages",
                f"use {stages[1].scale_px}",
            )


_FLAGS = {
    "--model": "model",
    "--camera-model": "camera.model",
    "--cameras": "camera.sharing",
    "--camera-table": "camera.table",
    "--intrinsics": "camera.intrinsics",
    "--fps": "input.fps",
    "--max-images": "input.max_images",
    "--sequential": "input.sequential",
    "--save-initial": "output.save_initial",
}


def _source(source):
    if isinstance(source, Config):
        return asdict(source), Path.cwd()
    if isinstance(source, Mapping):
        return source, Path.cwd()
    _require(isinstance(source, (str, Path)), "config", source, "a path or mapping")
    path = Path(source)
    data = _yaml(path.read_text(), str(path), document=True)
    _require(isinstance(data, dict), str(path), data, "a mapping")
    return data, path.parent


def _overrides(values):
    if isinstance(values, Mapping):
        yield from values.items()
        return
    for assignment in values:
        _require(isinstance(assignment, str), "--set", assignment, "KEY=VALUE")
        key, sep, text = assignment.partition("=")
        _require(sep and key, "--set", assignment, "KEY=VALUE")
        yield key, _yaml(text, f"--set {key}")


def _patch(current, parts, value, key):
    """Expand a dotted override. An indexed edit replaces the current list."""
    if not parts:
        return value
    part, *rest = parts
    if isinstance(current, tuple):
        _require(part.isdecimal(), key, part, "a nonnegative list index")
        index = int(part)
        _require(index < len(current), key, index, "an existing list index")
        items = list(current)
        item = items[index]
        edit = _patch(item, rest, value, key)
        items[index] = (
            item | edit if isinstance(item, dict) and isinstance(edit, dict) else edit
        )
        return items
    child = current.get(part) if isinstance(current, dict) else None
    return {part: _patch(child, rest, value, key)}


def load(*sources, flags=None, overrides=(), video=False) -> Config:
    """Merge paths, mappings or Config objects over the first named method.

    Pass only explicit short flags (e.g. {"--fps": 2}). Overrides are a sequence
    of KEY=YAML strings or a mapping from dotted keys to Python values. Supply
    video=True for a video source. A Config supplies every field, including auto.
    """
    if len(sources) == 1 and isinstance(sources[0], (list, tuple)):
        sources = sources[0]
    layers = [_source(s) for s in sources]
    recipe = method(next((d["method"] for d, _ in layers if "method" in d), DEFAULT))
    cfg = _merge(Config, Config(), recipe.defaults(), "", Path.cwd(), set())
    written = set()
    for data, directory in layers:
        cfg = _merge(Config, cfg, data, "", directory, written)

    def apply(key, value, touched):
        _require(isinstance(key, str), "--set", key, "a dotted key")
        patch = _patch(asdict(cfg), key.split("."), value, key)
        return _merge(Config, cfg, patch, "", Path.cwd(), touched)

    flagged = {}
    for flag, value in (flags or {}).items():
        _require(flag in _FLAGS, "flags", flag, tuple(_FLAGS))
        key = _FLAGS[flag]
        flagged[key] = flag
        cfg = apply(key, value, written)
    for key, value in _overrides(overrides):
        touched = set()
        cfg = apply(key, value, touched)
        for field in touched & flagged.keys():
            raise refuse_setting(
                field,
                f"{flagged[field]} and --set {key}",
                "both set this field",
                "use only one",
            )
        written.update(touched)

    # A COLMAP model assigns each image a camera. A lone cameras.txt does not.
    if (
        (video or cfg.input.sequential)
        and "camera.sharing" not in written
        and not cfg.camera.table
        and not (cfg.camera.intrinsics and Path(cfg.camera.intrinsics).is_dir())
    ):
        cfg = replace(cfg, camera=replace(cfg.camera, sharing="single"))
    _validate(cfg, recipe)
    return cfg


def dump(config: Config, *, comments=()) -> str:
    """Render a replayable config in field order, with optional run metadata."""
    header = "".join(f"# {line}\n" for note in comments for line in note.splitlines())
    return header + yaml.safe_dump(asdict(load(config)), sort_keys=False)
