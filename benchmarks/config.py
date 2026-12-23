# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A complete paper configuration extends the reconstruction schema with a protocol."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Literal

import yaml

import dmap.config as core
from dmap.pipeline.edges import (
    AnchorRule,
    CycleFilter,
    ExhaustiveRule,
    LeverageRule,
    SavedGraphRule,
)
from dmap.pipeline.frontend import DEFAULT_TRUNK
from dmap.pipeline.presets import PipelinePreset
from dmap.pipeline.resolution import gnc_stages
from dmap.ba.presets import DensePreset, RollingShutterSearch, options
from dsolve.cameras import MODELS

ROOT = Path(__file__).resolve().parent
TRUNKS = {
    "vggt-omega": DEFAULT_TRUNK,
    "pi4": "dmap.matcher.backends.pi4:Pi4",
    "loopmap": "dmap.matcher.backends.loopmap:LoopMap",
}


@dataclass(frozen=True)
class Data:
    name: str
    preparation: Literal["eth3d", "texturepoor", "tum", "eth3d_slam"]
    images: str
    calibration: str
    intrinsics: Literal["predicted", "gt", "gt_perimage"]
    write_dist_fit: bool


@dataclass(frozen=True)
class Scenes:
    scene_list: str | None
    prefetch: bool


@dataclass(frozen=True)
class VideoChunks:
    frames: int
    core: int
    overlap: int
    frame_attention_blocks: int


@dataclass(frozen=True)
class Anchors:
    anchors: int
    anchor_cap: int
    nearest_anchors: int
    window: int


@dataclass(frozen=True)
class BenchmarkConfig:
    """`continuation`: with the GNC loss, the stages after `pipeline.ba`'s solve."""

    config: core.Config
    data: Data
    scenes: Scenes
    pipeline: PipelinePreset
    continuation: DensePreset | None
    settings: dict

    def dump(self):
        return yaml.safe_dump(self.settings, sort_keys=False)


#: Settings of `dmap reconstruct` that a benchmark's data decides, with the values that
#: agree with it (None: any). A complete reconstruction config carries them.
DATA_DECIDES = {
    "input.fps": None,
    "input.max_images": (None,),
    "camera.sharing": ("auto", "single"),
    "camera.turn": ("auto", "off"),
    "camera.table": (None,),
    "camera.intrinsics": (None,),
    "output.save_initial": (False,),
}


def _layer(source):
    """The settings of one file or mapping that a benchmark reads. An auto in it leaves
    the value of the files before it."""
    data = deepcopy(core._source(source)[0])
    for name, agreed in DATA_DECIDES.items():
        block, key = name.split(".")
        if not isinstance(data.get(block), dict) or key not in data[block]:
            continue
        value = data[block].pop(key)
        if agreed is not None and value not in agreed:
            raise ValueError(
                f"{name}={value}: the benchmark's data decides this. "
                f"Use {json.dumps(agreed[0])}"
            )
    if data.get("output") == {}:
        del data["output"]
    for block, key in (("camera", "model"), ("compute", "memory")):
        if isinstance(data.get(block), dict) and data[block].get(key) == "auto":
            del data[block][key]
    return data


def _overlay(base, layer):
    # Another graph rule drops pairs_per_view, which this layer may set again.
    for key, value in sorted(layer.items(), key=lambda item: item[0] != "pairs"):
        old = base.get(key)
        if isinstance(old, dict) and isinstance(value, dict):
            if key == "pairs" and value.get("rule", old.get("rule")) != old.get("rule"):
                base["matching"].pop("pairs_per_view", None)
                base[key] = value
            else:
                _overlay(old, value)
        else:
            base[key] = value


def _indexed(raw):
    """`raw` for a dotted override: its lists as the tuples an index edits, and the
    default GNC schedule when no file sets one."""

    def convert(value):
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        return tuple(map(convert, value)) if isinstance(value, list) else value

    ba = raw.get("ba")
    if isinstance(ba, dict):
        raw = raw | {"ba": {"gnc_schedule": asdict(core.BA())["gnc_schedule"], **ba}}
    return convert(raw)


def _keys(data, path, expected):
    if not isinstance(data, dict):
        raise TypeError(f"{path} must be a mapping")
    if diff := set(data) ^ set(expected):
        raise ValueError(f"{path}: missing or unsupported keys {sorted(diff)}")


def _block(spec, value, name):
    # The shared loader checks types, unknown keys and completeness with no base.
    return core._merge(spec, None, value, name, ROOT, set())


def _edges(pairs, cfg):
    rule = pairs["rule"]
    attrs = {k: v for k, v in pairs.items() if k != "rule"}
    if rule == "leverage":
        return LeverageRule(k=cfg.matching.pairs_per_view, **attrs)
    if rule == "anchor":
        _block(Anchors, attrs, "pairs")
        return AnchorRule(**attrs)
    if rule == "saved":
        _keys(attrs, "pairs", ["graph_dir"])
        if not isinstance(attrs["graph_dir"], str) or not attrs["graph_dir"]:
            raise ValueError("pairs.graph_dir needs a path")
        return SavedGraphRule(Path(attrs["graph_dir"]))
    if rule == "exhaustive" and not attrs:
        return ExhaustiveRule()
    raise ValueError(f"unsupported pairs: {pairs}")


def load(*sources, overrides=()) -> BenchmarkConfig:
    """Merge YAML files and dotted overrides, then resolve without method defaults."""
    raw = {}
    for source in sources:
        _overlay(raw, _layer(source))
    for key, value in core._overrides(overrides):
        _overlay(raw, core._patch(_indexed(raw), key.split("."), value, key))
    if "data" not in raw:
        raise ValueError(
            "no dataset settings. Pass a file of benchmarks/configs/ first and yours "
            "after it"
        )
    _keys(
        raw,
        "benchmark",
        [
            "version",
            "method",
            "model",
            "input",
            "camera",
            "pairs",
            "matching",
            "ba",
            "compute",
            "data",
            "scenes",
            "scoring",
            "video_chunks",
            "readout_search",
        ],
    )
    data = _block(Data, raw["data"], "data")
    scenes = _block(Scenes, raw["scenes"], "scenes")
    _keys(raw["input"], "input", ["sequential"])
    _keys(
        raw["camera"],
        "camera",
        ["model", "principal_point", "fx_fy", "refine_intrinsics"],
    )
    # The GNC schedule may be left out: the paper's runs do not use it.
    ba_keys = {f.name for f in fields(core.BA)}
    if isinstance(raw["ba"], dict) and "gnc_schedule" not in raw["ba"]:
        ba_keys.remove("gnc_schedule")
    _keys(raw["ba"], "ba", ba_keys)
    _keys(raw["ba"]["cauchy"], "ba.cauchy", ["scale_px", "iterations"])
    _keys(raw["compute"], "compute", [f.name for f in fields(core.Compute)])
    shared = {
        k: raw[k]
        for k in (
            "version",
            "method",
            "model",
            "input",
            "camera",
            "matching",
            "ba",
            "compute",
        )
    }
    matching = {f.name for f in fields(core.Matching)}
    pairs = raw["pairs"]
    if not isinstance(pairs, dict) or "rule" not in pairs:
        raise ValueError("pairs.rule is required")
    if pairs["rule"] == "leverage":
        _keys(pairs, "pairs", [f.name for f in fields(core.Pairs)])
        shared["pairs"] = pairs
    else:
        matching.remove("pairs_per_view")
    _keys(raw["matching"], "matching", matching)
    cfg = core.load(shared)
    c, m, b, compute = cfg.camera, cfg.matching, cfg.ba, cfg.compute
    if c.model == "auto" or compute.memory == "auto":
        raise ValueError("specify camera.model and compute.memory explicitly")
    if data.intrinsics != "predicted":
        # As `dmap reconstruct` with a calibration: the principal point is held.
        c = replace(c, principal_point="held")
        cfg = replace(cfg, camera=c)
        raw["camera"]["principal_point"] = "held"
    edges = _edges(pairs, cfg)
    chunks = raw["video_chunks"]
    video = cfg.input.sequential
    if chunks is not None:
        chunks = _block(VideoChunks, chunks, "video_chunks")
        if not video or cfg.model == "loopmap" or edges.needs_init:
            raise ValueError(
                "video_chunks needs sequential input, a graph chosen without a first "
                "reconstruction and a model other than LoopMap. Otherwise use "
                "--set video_chunks=null"
            )
        if chunks.frames <= chunks.core + 2 * chunks.overlap:
            raise ValueError("video_chunks.frames must exceed core + twice overlap")
    elif video and not edges.needs_init:
        raise ValueError("this video graph needs video_chunks")
    search = raw["readout_search"]
    if search is not None:
        _keys(search, "readout_search", ["taus", "step", "max_tau"])
        if not video or not isinstance(search["taus"], (list, tuple)):
            raise ValueError("readout_search requires sequential input and two taus")
        search = RollingShutterSearch(**{**search, "taus": tuple(search["taus"])})
    if raw["scoring"] not in ("ordered", "unordered", "ate", None):
        raise ValueError("unknown scoring protocol")
    free = ()
    if data.intrinsics == "predicted":
        lens = MODELS[c.model]
        free = ("f",) if c.fx_fy == "tied" else lens.focal
        if c.principal_point == "free":
            free += ("cx", "cy")
        free += lens.dist
    elif c.fx_fy == "free":
        raise ValueError("dataset intrinsics are held")
    pilot = b.gnc_schedule[0] if b.loss == "gnc" else b.cauchy
    ba = options(
        data.name,
        c.model,
        free,
        first_pose_only=b.gauge == "first_pose",
        damping=b.landmark_damping,
        iterations=pilot.iterations,
        scale_px=pilot.scale_px,
        rolling_shutter=search,
    )
    continuation = None
    if b.loss == "gnc":
        continuation = gnc_stages(ba, b, include_pilot=False)
        # The saved config names the schedule that ran.
        raw["ba"]["gnc_schedule"] = [asdict(s) for s in b.gnc_schedule]
    lean = compute.memory in ("lean", "offload")
    switches = (
        core.SAMPLER[compute.attention]
        + (("lean",) if lean else ())
        + (("offload",) if compute.memory == "offload" else ())
    )
    cache = lean and not chunks
    p = PipelinePreset(
        data.name,
        data.images,
        data.calibration,
        intrinsics=data.intrinsics,
        write_dist_fit=data.write_dist_fit,
        scene_list=ROOT / scenes.scene_list if scenes.scene_list else None,
        prefetch=scenes.prefetch,
        score=raw["scoring"],
        edges=edges,
        ba=ba,
        loss=b.loss,
        anchor=m.scale_anchor_px,
        refiner_strides=m.refine_strides,
        hr_scale=2 if m.hr_refine else None,
        hr_refiner_strides=m.refine_strides if m.hr_refine else (),
        canvas_stride=m.ba_stride,
        store_ratio=int(16 * m.refine_scale / m.ba_stride),
        refine_chunk=m.refine_batch,
        cycle_filter=CycleFilter(cycle_filter_px=m.cycle_filter_px)
        if m.cycle_filter_px
        else None,
        video=video,
        g2f=chunks.frame_attention_blocks if chunks else 0,
        trunk_chunk=chunks.frames
        if chunks
        else (None if video else PipelinePreset.trunk_chunk),
        trunk_core=chunks.core if chunks else PipelinePreset.trunk_core,
        trunk_overlap=chunks.overlap if chunks else PipelinePreset.trunk_overlap,
        trunk=TRUNKS[cfg.model],
        trunk_numerics=switches,
        refine_project_views=cache,
        refine_greedy_order=cache,
        feature_cache_gib=compute.feature_cache_gib if cache else None,
    )
    return BenchmarkConfig(cfg, data, scenes, p, continuation, raw)
