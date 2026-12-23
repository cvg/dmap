# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A scene's front-end output written as a dense-BA bundle (`--bundles`), the directory
`dmap.ba.read_bundle` reads:

    bundle.json                         scene, preset, names, the match grid (store_hw),
                                        the store's floors, sha256 of the arrays
    edges.npy / warp.npy / cert.npy     the matches as the front end gave them
                                        (`store_matches`): past the floors of
                                        bundle.json's store_contract, or raw
                                        probabilities without one (the reader
                                        applies codec_floor and the preset's floor)
    depth.npz                           the init depth and confidence, float16
    init/<scene>/sparse/0/              the init COLMAP model (+ dist_fit.json), copied
                                        (`init.write_init`)
    gates/<scene>.npz                   the view graph (`view_graph.save_graph`)
    rs_omega.npz                        the rolling-shutter presets' angular velocities
                                        (`init.rs_omega`)
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dmap.ba import BUNDLE_VERSION, FrontEndOutput, sha256_file

from .view_graph import save_graph


def store_matches(c: FrontEndOutput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(edges int64 (E, 2), warp f32 (E, H, W, 2), certainty f32 (E, H, W)): the front
    end's matches with the edges sorted by source, stably (each source's references keep
    the view graph's order)."""
    edges = torch.as_tensor(np.asarray(c.edges, dtype=np.int64))
    order = torch.argsort(edges[:, 0], stable=True)
    warp = c.warp[order.to(c.warp.device)].float()
    certainty = c.certainty[order.to(c.certainty.device)].float()
    return edges[order].numpy(), warp.cpu().numpy(), certainty.cpu().numpy()


def replace_dir(new: Path, dest: Path) -> None:
    """Move the complete directory `new` to `dest` on the same file system, replacing
    `dest`. `os.replace` cannot replace a non-empty directory, so the old `dest` moves
    aside to `.<name>.old` first and is removed once `new` is in place: `dest` holds the
    old directory or the new one, never a mix of the two."""
    old = dest.with_name(f".{dest.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if dest.exists():
        os.replace(dest, old)
    os.replace(new, dest)
    if old.exists():
        shutil.rmtree(old)


def write_bundle(root: Path, c: FrontEndOutput, scene: str, *, preset: str) -> Path:
    """The front-end output `c` of `scene` as the bundle directory `root`, replacing it
    only once complete: written to the hidden `.<name>.partial` beside it, then moved
    into place (`replace_dir`)."""
    part = root.with_name(f".{root.name}.partial")
    if part.exists():
        shutil.rmtree(part)
    shutil.copytree(c.sparse_dir, part / "init" / scene / "sparse" / "0")
    save_graph(part / "gates" / f"{scene}.npz", c.names, *c.gate)
    if c.rs_omega is not None:
        np.savez(
            part / "rs_omega.npz", names=np.array(c.rs_omega[0]), omega=c.rs_omega[1]
        )
    np.savez(
        part / "depth.npz",
        names=np.array(c.map_names),
        depth=c.depth.cpu().numpy(),
        depth_conf=c.depth_conf.cpu().numpy(),
        image_size_wh=c.image_size_wh,
        crop_ltwh=c.crop_ltwh,
    )
    files = ("edges.npy", "warp.npy", "cert.npy")
    for name, array in zip(files, store_matches(c), strict=True):
        np.save(part / name, array)
    meta = {
        "version": BUNDLE_VERSION,
        "scene": scene,
        "preset": preset,
        "names": list(c.names),
        "store_hw": [int(c.store_hw[0]), int(c.store_hw[1])],
        "codec_floor": c.floor(),
        "store_contract": c.store_contract and asdict(c.store_contract),
        "sha256": {f: sha256_file(part / f) for f in (*files, "depth.npz")},
    }
    (part / "bundle.json").write_text(json.dumps(meta, indent=1))
    replace_dir(part, root)
    return root
