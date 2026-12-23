# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Long videos through the trunk in chunks: every chunk is the keyframe core plus a
contiguous block of frames, every edge is decoded inside a chunk that holds both its
views, and the per-chunk initial geometries are carried into chunk 0's gauge by a Sim(3)
fitted on the shared core cameras.
"""

from __future__ import annotations

import numpy as np
import torch

from .frontend import InitGeometry


def core_indices(n_views: int, n_core: int) -> list[int]:
    """The keyframe core: `n_core` frames uniform in frame index (all of them when
    fewer)."""
    return sorted(
        set(
            np.round(np.linspace(0, n_views - 1, min(n_core, n_views)))
            .astype(int)
            .tolist()
        )
    )


def plan_chunks(
    n_views: int, edges: np.ndarray, max_views: int, core: list[int], overlap: int
):
    """(chunks, owner, blocks): chunks[k] = sorted(core | block_k), the blocks tiling
    the sequence with `overlap` frames shared between neighbours; owner[e] = the
    smallest chunk holding both views of edge e."""
    core = sorted({int(c) for c in core})
    block = max_views - len(core)
    if block < 2 * overlap + 1:
        raise ValueError(
            f"a chunk of {max_views} views is too small for a core of {len(core)} and "
            f"overlap {overlap}"
        )
    chunks, blocks, start = [], [], 0
    while start < n_views:
        blk = list(range(start, min(start + block, n_views)))
        chunks.append(sorted(set(blk) | set(core)))
        blocks.append(set(blk))
        if start + block >= n_views:
            break
        start += block - overlap
    mem = [set(c) for c in chunks]
    owner = []
    for i, j in np.asarray(edges).tolist():
        cand = [k for k, m in enumerate(mem) if i in m and j in m]
        if not cand:
            raise ValueError(
                f"edge ({i}, {j}) lies in no chunk: raise the overlap or the core"
            )
        owner.append(min(cand, key=lambda k: (len(chunks[k]), k)))
    return chunks, owner, blocks


def _chordal_mean(Rs: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rs.mean(axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def sim3_from_core(
    world_from_cam_ref: np.ndarray, world_from_cam_new: np.ndarray
) -> tuple:
    """ref_from_new = (scale, rotation, translation), the Sim(3) carrying the poses
    `world_from_cam_new` (n, 4, 4) of the same cameras into the world of
    `world_from_cam_ref`: the rotation the chordal mean of R_ref R_new^T, the scale the
    median of the pairwise centre-distance ratios, the translation the per-camera
    median."""
    M = len(world_from_cam_ref)
    if M < 3:
        raise ValueError(f"a Sim(3) needs >= 3 shared cameras, got {M}")
    Rr, Rn = world_from_cam_ref[:, :3, :3], world_from_cam_new[:, :3, :3]
    Cr, Cn = world_from_cam_ref[:, :3, 3], world_from_cam_new[:, :3, 3]
    rotation = _chordal_mean(np.einsum("nij,nkj->nik", Rr, Rn))
    dr, dn = [], []
    for a in range(M):
        for b in range(a + 1, M):
            dr.append(np.linalg.norm(Cr[a] - Cr[b]))
            dn.append(np.linalg.norm(Cn[a] - Cn[b]))
    ratio = [x / y for x, y in zip(dr, dn) if y > 1e-9]
    if not ratio:
        raise ValueError("degenerate core: the chunk's scale is unobservable")
    scale = float(np.median(ratio))
    return scale, rotation, np.median(Cr - scale * (rotation @ Cn.T).T, axis=0)


def apply_sim3(new_from_old: tuple, world_from_cam: np.ndarray) -> np.ndarray:
    """The poses `world_from_cam` (n, 4, 4) of the old world in the new one: the Sim(3)
    `new_from_old` = (scale, rotation, translation) applied to the camera frames."""
    scale, rotation, translation = new_from_old
    out = np.repeat(np.eye(4)[None], len(world_from_cam), axis=0)
    out[:, :3, :3] = np.einsum("ij,njk->nik", rotation, world_from_cam[:, :3, :3])
    out[:, :3, 3] = scale * (rotation @ world_from_cam[:, :3, 3].T).T + translation
    return out


def _np(x) -> np.ndarray:
    return x.detach().to("cpu").float().numpy()


class ChunkGeometryMerge:
    """One initial geometry of every view from the trunk's chunks, one chunk at a time:
    `add(k, geo)` folds chunk k's geometry into the merged arrays once the trunk has
    computed it, and the caller drops it, so the host holds one copy of the scene's
    depth. A view's geometry comes from the first chunk whose block holds it. Chunk k is
    carried into chunk 0's gauge by the Sim(3) fitted on the views both hold."""

    def __init__(self, chunks, n_views: int, blocks):
        self.chunks = chunks
        self.n_views = n_views
        self.pos = [{v: p for p, v in enumerate(c)} for c in chunks]
        owner_of = {}
        for k, b in enumerate(blocks):
            for v in sorted(b):
                owner_of.setdefault(v, k)
        if len(owner_of) != n_views:
            raise ValueError(f"the blocks hold {len(owner_of)} of {n_views} views")
        self.owned = [[] for _ in chunks]
        for v in range(n_views):
            self.owned[owner_of[v]].append(v)
        self.first_from_chunk = []
        self.out = self.ref = self.world_from_cam0 = None

    def add(self, k: int, g: InitGeometry) -> None:
        """Chunk k's geometry: that of the views chunks[k], in that order."""
        if k != len(self.first_from_chunk):
            raise ValueError(
                f"chunk {k} added after {len(self.first_from_chunk)} chunks: "
                "the chunks merge in order"
            )
        pos, world_from_cam = self.pos, _np(g.world_from_cam)
        if k == 0:
            self.world_from_cam0 = world_from_cam
            self.first_from_chunk.append((1.0, np.eye(3), np.zeros(3)))
            size = (self.n_views, *g.depth.shape[1:])
            self.out = {
                "world_from_cam": np.zeros((self.n_views, 4, 4)),
                "K": np.zeros((self.n_views, 3, 3)),
                "depth": np.zeros(size, dtype=np.float32),
                "depth_conf": np.zeros(size, dtype=np.float32),
            }
            self.ref = {
                f: (getattr(g, f).dtype, getattr(g, f).device) for f in self.out
            }
        else:
            shared = [v for v in self.chunks[k] if v in pos[0]]
            self.first_from_chunk.append(
                sim3_from_core(
                    self.world_from_cam0[[pos[0][v] for v in shared]],
                    world_from_cam[[pos[k][v] for v in shared]],
                )
            )
        f, out = self.first_from_chunk[k], self.out
        K, depth, depth_conf = _np(g.K), _np(g.depth), _np(g.depth_conf)
        for v in self.owned[k]:
            p = pos[k][v]
            out["world_from_cam"][v] = apply_sim3(f, world_from_cam[p : p + 1])[0]
            out["K"][v] = K[p]
            out["depth"][v] = depth[p] * f[0]
            out["depth_conf"][v] = depth_conf[p]

    def finish(self) -> tuple[InitGeometry, list[float]]:
        """(InitGeometry of every view in view order, the chunks' Sim(3) scales), with
        chunk 0's dtypes and device; every chunk added."""
        if len(self.first_from_chunk) != len(self.chunks):
            raise ValueError(
                f"{len(self.first_from_chunk)} of {len(self.chunks)} chunks merged"
            )
        merged = InitGeometry(
            **{
                f: torch.as_tensor(v, dtype=self.ref[f][0], device=self.ref[f][1])
                for f, v in self.out.items()
            }
        )
        return merged, [float(scale) for scale, _, _ in self.first_from_chunk]
