# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""DetectorFreeSfM's Texture-Poor release as the `texturepoor` preset's data root.

The release (`<group>/<N>bag<k>/{images/*.png, poses/<stem>.txt (4x4 cam_from_world),
intrins/<stem>.txt (3x3 K)}`, 17 groups x 60 bags) is linked, not copied, and per bag
two things are added:
    <group>/<bag>/calib/          COLMAP text: one PINHOLE camera per image from
                                  intrins/, the ground-truth poses
    _gates/<group>/<bag>.npz      the exhaustive ordered view graph over the sorted
                                  images
Run the preset with `--graph-dir <root>/_gates`; it defaults to the 840 test bags
(14 groups x 60; groups 1012, 1026 and 1029 are held out).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from dmap.pipeline.init import write_text_model

log = logging.getLogger(__name__)


def prep_bag(src: Path, dst: Path, gate: Path) -> None:
    """One bag: the links, calib/ and the gate."""
    from PIL import Image

    dst.mkdir(parents=True, exist_ok=True)
    for d in ("images", "poses", "intrins"):
        if not (dst / d).exists():
            os.symlink((src / d).resolve(), dst / d)
    names = sorted(p.name for p in (src / "images").iterdir() if p.is_file())
    if not names:
        raise FileNotFoundError(f"no images in {src}")
    cam_from_world = np.stack(
        [
            np.loadtxt(src / "poses" / f"{os.path.splitext(n)[0]}.txt").reshape(4, 4)
            for n in names
        ]
    )
    K = np.stack(
        [
            np.loadtxt(src / "intrins" / f"{os.path.splitext(n)[0]}.txt").reshape(3, 3)
            for n in names
        ]
    )
    cams = []
    for i, (n, k) in enumerate(zip(names, K)):
        with Image.open(src / "images" / n) as im:
            cams.append(
                (
                    i + 1,
                    *im.size,
                    float(k[0, 0]),
                    float(k[1, 1]),
                    float(k[0, 2]),
                    float(k[1, 2]),
                )
            )
    write_text_model(
        dst / "calib",
        names,
        cam_from_world,
        cams,
        [i + 1 for i in range(len(names))],
        points=False,
    )
    n = len(names)
    i, j = zip(*[(a, b) for a in range(n) for b in range(n) if a != b])
    gate.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        gate,
        i=np.array(i, dtype=np.int64),
        j=np.array(j, dtype=np.int64),
        rule=np.array("exhaustive"),
        n_images=np.int64(n),
        n_all_ordered=np.int64(n * (n - 1)),
        names=np.array(names),
    )


def prep_texturepoor(raw: Path, root: Path, bags=None) -> None:
    """Every bag of the extracted release `raw` (or the `<group>/<bag>` names `bags`)
    into `root`."""
    bags = bags or sorted(
        f"{g.name}/{b.name}"
        for g in raw.iterdir()
        if g.is_dir()
        for b in g.iterdir()
        if (b / "images").is_dir()
    )
    for k, bag in enumerate(bags):
        prep_bag(raw / bag, root / bag, root / "_gates" / f"{bag}.npz")
        if (k + 1) % 200 == 0:
            log.info("%d/%d bags", k + 1, len(bags))
    log.info("%d bags under %s", len(bags), root)
