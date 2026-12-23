# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Prepare benchmark inputs under --data-root."""

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.config import load


def _scene_list(path):
    names = [s.strip() for s in path.read_text().splitlines() if s.strip()]
    if not names:
        raise SystemExit(f"empty scene list: {path}")
    return names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "dataset", nargs="?", choices=("eth3d", "tum", "eth3d_slam", "texturepoor")
    )
    target.add_argument("--config", type=Path)
    p.add_argument("--root", "--data-root", type=Path, required=True)
    p.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="extracted dataset (texturepoor)",
    )
    scenes = p.add_mutually_exclusive_group()
    scenes.add_argument("--scene-list", type=Path, help="one scene per line")
    scenes.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="scene, bag or collection names",
    )
    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="keep the downloaded archives (and ETH3D's raw images)",
    )
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if a.config:
        a.dataset = load(a.config).data.preparation
    if a.scene_list:
        a.scenes = _scene_list(a.scene_list)
    if a.dataset == "eth3d":
        from benchmarks.data.eth3d import prep_eth3d

        prep_eth3d(a.root, a.scenes, keep_raw=a.keep_raw)
    elif a.dataset == "texturepoor":
        if a.raw is None:
            raise SystemExit(
                "prep texturepoor needs --raw (the extracted TexturePoorSfM_dataset)"
            )
        from benchmarks.data.texturepoor import prep_texturepoor

        prep_texturepoor(a.raw, a.root, a.scenes)
    else:
        from benchmarks.data import video

        (video.prep_tum if a.dataset == "tum" else video.prep_eth3d_slam)(
            a.root, a.scenes, keep_raw=a.keep_raw
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
