# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Run and score a paper benchmark. Run from the repository root."""

from __future__ import annotations

import argparse
import gc
import logging
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.config import load
from benchmarks.score import _fmt, score_scene, summary
from dmap.pipeline import frontend
from dmap.pipeline.image_source import (
    WORKERS,
    close_preparations,
    image_names,
    image_resources,
    photo_header,
    run_on,
    scene_images,
    set_aside,
)
from dmap.pipeline.presets import camera_note


def build_parser():
    r = argparse.ArgumentParser(description=__doc__)
    r.add_argument("--config", type=Path, action="append", required=True)
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--data-root", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    g = r.add_mutually_exclusive_group()
    g.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="default: every scene directory under --data-root",
    )
    g.add_argument(
        "--scene-list",
        type=Path,
        default=None,
        help=(
            "one scene per line (texturepoor: <group>/<bag>; default: the 840 test "
            "bags shipped)"
        ),
    )
    r.add_argument(
        "--graph-dir",
        type=Path,
        default=None,
        help=(
            "take each scene's edges from <graph_dir>/<scene>.npz, not from the "
            "preset's rule"
        ),
    )
    r.add_argument("--weights", type=Path, required=True)
    r.add_argument(
        "--refiner-compile",
        default=None,
        help="off | fused (this package's kernels) | default or another torch.compile "
        "mode (the same kernels under it). Without it: max-autotune, with lean memory "
        "default",
    )
    r.add_argument("--warmup", default=None, help="a scene run once first, untimed")
    r.add_argument(
        "--bundles",
        type=Path,
        default=None,
        help="also write each scene's matches and init as <bundles>/<scene>, untimed",
    )
    r.add_argument(
        "--no-score",
        action="store_true",
        default=None,
        help="the data root has no ground truth",
    )
    r.add_argument(
        "--keep-going",
        action="store_true",
        default=None,
        help=(
            "after a scene fails, run the next one (the failed scene keeps its "
            "previous output); exit 1"
        ),
    )
    r.add_argument("--device", default="cuda")
    return r


def _scene_list(path):
    names = [s.strip() for s in path.read_text().splitlines() if s.strip()]
    if not names:
        raise SystemExit(f"empty scene list: {path}")
    return names


def scene_names(a, p) -> list:
    """The scenes `run` solves, in order."""
    lst = a.scene_list or p.scene_list
    if a.scenes:
        names = list(a.scenes)
    elif lst is not None:
        names = _scene_list(Path(lst))
    else:
        names = p.prepared_scenes(a.data_root)
        if not names:
            raise SystemExit(
                f"no scene folder with {p.image_subdir}/ in --data-root {a.data_root}"
            )
    return names


def _scores(metrics: dict) -> str:
    if "not_scored" in metrics:
        return f"not scored: {metrics['not_scored']}"
    return _fmt(metrics["ba"]) if "ba" in metrics else ""


@image_resources
def run(a, cfg, *, image_resources) -> int:
    import torch

    from dmap.pipeline.scene import fit_photos, load_front_end, run_scene
    from dmap.ba import DenseSolver

    p = cfg.pipeline
    print(f"[benchmark] {camera_note(p.ba.camera_model)}", flush=True)
    if a.refiner_compile is None:
        a.refiner_compile = (
            "default" if cfg.config.compute.memory != "default" else "max-autotune"
        )
    a.no_score = a.no_score or p.score is None
    if not a.data_root.is_dir():
        raise SystemExit(
            f"--data-root {a.data_root} is not a folder: it names the folder that "
            "holds the scene folders"
        )
    scenes = scene_names(a, p)
    sizing = frontend.resolve(p.trunk)
    if not p.video and torch.device(a.device).type == "cuda":
        # One model serves every scene. Size it for the largest forward.
        sizes = []
        for name in ([a.warmup] if a.warmup else []) + scenes:
            try:
                names = image_names(p, a.data_root, name)
                if names:
                    wh = photo_header(a.data_root / name / p.image_subdir / names[0])
                    sizes.append((len(names), wh))
            except (OSError, ValueError):
                continue  # scene_images reports it under --keep-going
        try:
            p = fit_photos(p, sizing, sizes, None, a.device)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    files = {
        "trunk_weights": a.weights / sizing.TRUNK_FILE,
        "matcher_weights": a.weights / sizing.MATCHER_FILE,
        "refiner_weights": a.weights / "romaomega.pth",
    }
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "config.yaml").write_text(cfg.dump())
    pool = image_resources.enter_context(ThreadPoolExecutor(WORKERS))
    ahead = image_resources.enter_context(ThreadPoolExecutor(1))
    preparations = []
    image_resources.callback(close_preparations, preparations)

    def behind(before, scene):
        # `ahead` runs one preparation at a time, in order: `before` has resolved
        ok = (
            before is not None and not before.cancelled() and before.exception() is None
        )
        after = before.result().source if ok else None
        return scene_images(
            sizing, p, a.data_root, scene, device=a.device, pool=pool, after=after
        )

    def submit(scene, chain=False):
        """`scene`'s images in the background; `chain`: behind the last submitted."""
        future = ahead.submit(
            behind, preparations[-1] if chain and preparations else None, scene
        )
        preparations.append(future)
        return future

    nxt = submit(a.warmup or scenes[0])
    first = submit(scenes[0], chain=True) if a.warmup and p.prefetch else None
    early = image_resources.enter_context(ExitStack())  # to the end of the warm-up
    if first is not None:  # the model load's or warm-up's error stays the raised one
        early.callback(set_aside, first, preparations)
    fe = load_front_end(
        p,
        **files,
        device=a.device,
        trunk=p.trunk,
        refiner_compile=None if a.refiner_compile == "off" else a.refiner_compile,
    )
    solver = DenseSolver(p.ba, device=a.device)
    then = None
    if cfg.continuation is not None:
        then = DenseSolver(cfg.continuation, device=a.device)
    options = {"device": a.device, "then": then}
    print(
        f"[benchmark] {p.name}: {len(scenes)} scenes, refiner compile "
        f"{a.refiner_compile}",
        flush=True,
    )
    if a.warmup:
        out = a.out / "_warmup"
        shutil.rmtree(out, ignore_errors=True)
        run_on(
            nxt,
            run_scene,
            fe,
            solver,
            p,
            a.data_root,
            a.warmup,
            out,
            scorer=None,
            **options,
        )
        print(f"[benchmark] warm-up scene {a.warmup} done (untimed)", flush=True)
        nxt = submit(scenes[0]) if first is None else first
    early.pop_all()
    gc.collect()
    # the long-lived model objects stop being re-walked by the per-scene collections
    gc.freeze()
    failed, scored = [], {}
    for k, scene in enumerate(scenes):
        images, nxt = nxt, None
        if p.prefetch and k + 1 < len(scenes):
            nxt = submit(scenes[k + 1], chain=True)
        try:
            r = run_on(
                images,
                run_scene,
                fe,
                solver,
                p,
                a.data_root,
                scene,
                a.out,
                bundle=a.bundles and a.bundles / scene,
                scorer=None if a.no_score else score_scene,
                **options,
            )
        except Exception as error:
            if not a.keep_going:
                raise
            # This failed metadata task has been observed; cleanup must not report
            # it again. Successful tasks stay owned until their source is closed.
            if images is not None and images.done() and images.exception() is error:
                preparations.remove(images)
            failed.append(scene)
            traceback.print_exc()
            print(
                f"--- {scene} FAILED (its previous output is kept; --keep-going: the "
                "next scene runs)",
                flush=True,
            )
        else:
            if "ba" in r["metrics"]:
                scored[scene] = r["score"]
            t = r["timings"]
            print(
                f"--- {scene} OK  {_scores(r['metrics'])}  "
                f"time {t['wall_minus_prep_s']:.2f}s (match {t['match_s']:.2f} BA "
                f"{t['ba_s']:.2f})",
                flush=True,
            )
        gc.collect()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not a.no_score:
        res = summary(p, a.data_root, a.out, scenes=scenes, scored=scored)
    if not a.no_score and res["n"]:
        wall = res["mean"]["timings"].get("wall_minus_prep_s")
        time = "" if wall is None else f"  mean time {wall:.2f}s"
        print(
            f"DONE {p.name} scenes={res['n']}  {_fmt(res['mean']['ba'])}{time}",
            flush=True,
        )
    if failed:
        print(
            f"FAILED {len(failed)} of {len(scenes)} scenes: {' '.join(failed)}",
            flush=True,
        )
    return 1 if failed else 0


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    flags = {}
    if a.graph_dir:
        flags["pairs"] = {"rule": "saved", "graph_dir": str(a.graph_dir)}
    try:
        cfg = load(*a.config, flags, overrides=a.set)
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    return run(a, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
