# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Scoring a run with `dmap.eval.metrics`.


- ETH3D: `<scene>/<calib_subdir>/images.txt`; every ordered pair of the ground truth's
  images (names sorted), the pose AUC (trapezoidal) of max(rotation, translation
  direction) at 1/3/5/10/20 degrees.
- Texture-Poor: the bag's images in natsort order,
  `poses/<stem>.txt` (cam_from_world), the pairs i < j.
- Video (TUM, ETH3D-SLAM): the ATE in cm, the camera centres interpolated onto every raw
  timestamp (`rgb_timestamps.txt`), associated to `groundtruth.txt` within 0.08 s,
  Sim(3)-aligned.
Each is scored for the BA's poses and for the init's.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dmap.eval.metrics as EV
from benchmarks.config import load
from dmap.pipeline.presets import PipelinePreset
from dmap.pipeline.solve import ESTIMATED, GROUND_TRUTH
from dmap.ba import match_names

read_images_txt = EV.read_images_txt


def natkey(s: str) -> list:
    """natsort order of image names (integer stems + extension)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def read_tum_trajectory(path: Path) -> tuple:
    """(stamps (n,), positions (n, 3)) of a TUM trajectory file."""
    rows = [
        ln.split()
        for ln in Path(path).read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    a = np.array([[float(x) for x in r] for r in rows], dtype=np.float64)
    return a[:, 0], a[:, 1:4]


def ground_truth(p: PipelinePreset, scene_dir: Path) -> dict:
    """The ground truth of one scene for `score_poses`."""
    scene_dir = Path(scene_dir)
    kind = p.score
    if kind == "ate":
        stamps, xyz = read_tum_trajectory(scene_dir / "groundtruth.txt")
        raw = np.array(
            [float(x) for x in (scene_dir / "rgb_timestamps.txt").read_text().split()]
        )
        return {"kind": kind, "stamps": stamps, "xyz": xyz, "raw": raw}
    if kind == "ordered":
        gt = read_images_txt(scene_dir / p.calib_subdir / "images.txt")
        order = sorted(gt)
        return {
            "kind": kind,
            "names": order,
            "cam_from_world": np.stack([gt[n] for n in order]),
        }
    order = sorted(os.listdir(scene_dir / p.image_subdir), key=natkey)
    return {
        "kind": kind,
        "names": order,
        "cam_from_world": np.stack(
            [
                np.loadtxt(
                    scene_dir / "poses" / f"{os.path.splitext(n)[0]}.txt"
                ).reshape(4, 4)
                for n in order
            ]
        ),
    }


def score_poses(gt: dict, names, world_from_cam) -> dict:
    """The metrics of world_from_cam rows (V, 12) of the images `names` against `gt`
    (`ground_truth`): video {"ate_cm", "n_scored"}; else {"auc@<t>"} in percent, each
    ground-truth image matched to `names` by `match_names` (the full name, else a
    unique basename; an ambiguous match is refused), an image missing from `names`
    making its pairs fail. The "ordered" protocol adds "auc@30_unit_bins", AUC@30
    (unit bins over the unordered pairs)."""
    return _evaluate(gt, names, world_from_cam)[0]


def _evaluate(gt, names, world_from_cam):
    """Scene metrics and, for pooled scores, the pairs behind them."""
    if gt["kind"] == "ate":
        stamps = np.array([float(Path(n).stem) for n in names])
        rmse, n = EV.ate_rmse(
            EV.cam_from_world(world_from_cam),
            stamps,
            gt["stamps"],
            gt["xyz"],
            raw_stamps=gt["raw"],
        )
        return {"ate_cm": 100.0 * rmse, "n_scored": n}, None
    of = match_names(gt["names"], names, "score_poses: the estimated images")
    cam_from_world = EV.cam_from_world(world_from_cam)
    P = np.stack([cam_from_world[k] if k >= 0 else np.eye(4) for k in of])
    ordered = gt["kind"] == "ordered"
    rot, tls = EV.pair_errors(
        gt["cam_from_world"],
        P,
        of >= 0,
        ordered=ordered,
        signed_translation=not ordered,
    )
    err = np.maximum(rot, tls)
    out = {
        f"auc@{t}": 100.0 * v for t, v in zip(EV.AUC_THRESHOLDS, EV.pose_auc_trapz(err))
    }
    if ordered:
        # the ordered pairs i != j, row-major, as a matrix: its upper triangle i < j
        n = len(P)
        m = np.zeros((n, n))
        m[~np.eye(n, dtype=bool)] = err
        out["auc@30_unit_bins"] = 100.0 * EV.pose_auc_unit_bins(
            m[np.triu_indices(n, 1)]
        )
    return out, None


@dataclass(frozen=True)
class SceneScore:
    """Both pose scores and the reference data used to combine them across scenes."""

    metrics: dict
    n_images: int
    pairs: dict


def score_scene(
    p: PipelinePreset, scene_dir: Path, names, rows, init_rows
) -> SceneScore:
    """Score both pose sets, retaining the pair errors needed for pooling."""
    gt = ground_truth(p, scene_dir)
    metrics, pairs = {}, {}
    for key, poses in (("ba", rows), ("init", init_rows)):
        metrics[key], pairs[key] = _evaluate(gt, names, poses)
    return SceneScore(metrics, len(gt.get("names", ())), pairs)


def _pose_source(scene_out: Path) -> str:
    """Where a saved scene's poses come from (a run without the entry solved them)."""
    m = scene_out / "metrics.json"
    return (json.loads(m.read_text()) if m.is_file() else {}).get(
        "pose_source", ESTIMATED
    )


def _saved_scores(p, data_root, out):
    """Update metrics.json for each saved result, preserving solve fields. Held
    reference cameras (`pose_source` ground_truth) are no BA result: refused before
    any file changes."""
    if p.count_missing:
        scenes = p.prepared_scenes(data_root)
    else:
        scenes = sorted(
            str(f.parent.relative_to(out))
            for f in out.rglob("poses.npz")
            if not any(
                q == "_warmup" or q.startswith(".") for q in f.relative_to(out).parts
            )
        )
    if not scenes:
        raise ValueError(f"no scene results under {out}")
    held = [
        s
        for s in scenes
        if (out / s / "poses.npz").is_file() and _pose_source(out / s) == GROUND_TRUTH
    ]
    if held:
        raise ValueError(
            f"{', '.join(held)} in {out}: held reference cameras (pose_source "
            f"{GROUND_TRUTH}), not a BA result to score"
        )
    scored = {}
    for s in scenes:
        path = out / s / "poses.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            result = score_scene(
                p,
                data_root / s,
                z["names"],
                z["world_from_cam"],
                z["world_from_cam_init"],
            )
        m = path.with_name("metrics.json")
        old = json.loads(m.read_text()) if m.is_file() else {}
        old.pop("not_scored", None)
        m.write_text(json.dumps({**old, **result.metrics}, indent=1))
        scored[s] = result
    return scenes, scored


def rescore(p: PipelinePreset, data_root: Path, out: Path) -> list:
    """Update the metrics of saved poses and return the scored scenes in order."""
    return list(_saved_scores(p, data_root, out)[1])


def summary(
    p: PipelinePreset, data_root: Path, out: Path, *, scenes=None, scored=None
) -> dict:
    """Summarize a run, or rescore saved poses against the prepared set.
    Ignore stale results
    of scenes that failed during this run. A run that scored no scene writes "n" 0.
    Every scored pose is solved: "pose_source" is estimated."""
    if scored is None:
        scenes, scored = _saved_scores(p, data_root, out)
    rows, missing = [], []
    expected = scenes if p.count_missing else scored
    for s in expected:
        if s in scored:
            result = scored[s]
            t = out / s / "timings.json"
            timing = json.loads(t.read_text()) if t.is_file() else {}
        else:
            missing.append(s)
            result = score_scene(p, data_root / s, [], [], [])
            timing = {}
        row = {"scene": s, **result.metrics, "timings": timing}
        rows.append(row)

    def mean(key, rows=rows):
        ks = sorted({k for r in rows for k in r[key]})
        return {k: float(np.mean([r[key][k] for r in rows if k in r[key]])) for k in ks}

    res = {
        "n": len(rows),
        "pose_source": ESTIMATED,
        "mean": {"ba": mean("ba"), "init": mean("init"), "timings": mean("timings")},
        "rows": rows,
    }
    if p.count_missing:
        res.update(missing=missing, n_scored=len(scored))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    return res


def _fmt(m: dict) -> str:
    return "  ".join(f"{k} {v:.3f}" for k, v in m.items() if isinstance(v, float))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score saved poses.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    p = load(a.config).pipeline
    if p.score is None:
        parser.error("config has no scoring protocol")
    res = summary(p, a.data_root, a.out)
    print(
        f"MEAN over {res['n']} scenes: ba {_fmt(res['mean']['ba'])}  init "
        f"{_fmt(res['mean']['init'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
