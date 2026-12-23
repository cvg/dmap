# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""View graphs: which ordered (source, reference) edges are matched and bundle-adjusted.

- A graph file, `<graph_dir>/<scene>.npz` with `names`, `i`, `j`, holds a scene's graph.
- The anchor graph of a video is a function of the frame count alone: 30
  anchors uniform in frame index see each other (nearest first, at most 40), every
  other frame sees its 8 nearest anchors and its +-2 temporal neighbours.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def keyframe_indices(n: int, k: int) -> np.ndarray:
    """`k` frame indices uniform in [0, n - 1]."""
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def anchor_graph(
    n: int,
    anchors: int = 30,
    anchor_cap: int = 40,
    nearest_anchors: int = 8,
    window: int = 2,
):
    """(i, j, core): directed edges grouped by source in frame order, and the keyframe
    indices."""
    core = keyframe_indices(n, min(anchors, n))
    core_set = {int(c) for c in core}
    src, dst = [], []
    for a in range(n):
        if a in core_set:
            refs = [
                int(b) for b in sorted(core_set - {a}, key=lambda b: (abs(b - a), b))
            ][:anchor_cap]
        else:
            near = [int(b) for b in sorted(core_set, key=lambda b: (abs(b - a), b))][
                :nearest_anchors
            ]
            refs = near + [
                b
                for b in range(max(0, a - window), min(n, a + window + 1))
                if b != a and b not in near
            ]
        if not refs:
            raise ValueError(f"frame {a} of {n} has no reference")
        src.extend([a] * len(refs))
        dst.extend(refs)
    return (
        np.asarray(src, dtype=np.int32),
        np.asarray(dst, dtype=np.int32),
        core.astype(np.int32),
    )


def load_graph(path: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(i, j) of the graph file `path`, indexing `names` (the sorted image names):
    sources in `names` order, each source's references in the graph's own order."""
    with np.load(path) as g:
        graph_names = [str(x) for x in g["names"]]
        pairs = list(zip(g["i"].tolist(), g["j"].tolist()))
    if set(graph_names) != set(names):
        raise ValueError(f"{path}: the graph's names are not the scene's images")
    references = {n: [] for n in names}
    for a, b in pairs:
        if a != b:
            references[graph_names[a]].append(graph_names[b])
    if not all(references.values()):
        raise ValueError(f"{path}: a source has no reference")
    index = {n: k for k, n in enumerate(names)}
    i = [index[s] for s in names for _ in references[s]]
    j = [index[t] for s in names for t in references[s]]
    return np.array(i, dtype=np.int32), np.array(j, dtype=np.int32)


def save_graph(path: Path, names, i, j) -> Path:
    """The edges a run used, as a graph file `load_graph` reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, i=np.asarray(i), j=np.asarray(j), names=np.array(names))
    return path
