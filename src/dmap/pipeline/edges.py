# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Edge selection: which ordered (source, target) pairs of a scene are matched.

An `EdgeRule` gives a scene's `Edges`. A graph file, the exhaustive graph and the anchor
keyframe graph need only image names and are known before the trunk runs. `leverage`
samples the view overlap that the initial geometry predicts, so it runs between the
trunk's forward and the first match decode (`needs_init`). `CycleFilter` decides which
refined matches count, and `keep_matched` drops the edges left with few of them.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dsolve.errors import refuse_setting

from .view_graph import anchor_graph, load_graph

if TYPE_CHECKING:
    from .frontend import InitGeometry

__all__ = [
    "AnchorRule",
    "CycleFilter",
    "EdgeRule",
    "Edges",
    "ExhaustiveRule",
    "LeverageRule",
    "SavedGraphRule",
    "covisibility",
    "is_connected",
    "keep_matched",
    "largest_component",
    "leverage_select",
    "plane_mean_all",
    "select_edges",
    "with_reverses",
]


def _components(n: int, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components of the undirected union graph of directed edges `(i, j)`."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(np.asarray(i).tolist(), np.asarray(j).tolist()):
        adj[a].append(b)
        adj[b].append(a)
    comp, c = np.full(n, -1, dtype=np.int64), 0
    for s0 in range(n):
        if comp[s0] >= 0:
            continue
        stack = [s0]
        while stack:
            u = stack.pop()
            if comp[u] < 0:
                comp[u] = c
                stack.extend(adj[u])
        c += 1
    return comp, c


def largest_component(n, edges):
    """Mask of the largest connected set, ties broken by first view."""
    labels, _ = _components(n, *edges.T)
    return labels == np.bincount(labels).argmax()


def is_connected(n: int, i: np.ndarray, j: np.ndarray) -> bool:
    """Whether the undirected union graph of directed edges `(i, j)` on `n` views is
    connected."""
    return n <= 1 or _components(n, i, j)[1] == 1


#: covisibility's symmetry, the default first: the IoU of the two, or min(o, o.T)
OVERLAP_SYMS = ("iou", "min")


@dataclass(frozen=True)
class CycleFilter:
    """A refined match counts only with certainty >= `min_certainty`, its target inside
    the image and a round trip below `cycle_filter_px`: the reverse warp, read
    bilinearly (border) at the target, lands within that many pixels of the cell centre.
    The pixels are those of the refiner's canvas (the matcher's input)."""

    min_certainty: float = 0.1
    cycle_filter_px: float = 3.0

    def __post_init__(self):
        if not (0.0 <= self.min_certainty <= 1.0 and self.cycle_filter_px > 0):
            raise ValueError(f"invalid CycleFilter settings: {self!r}")

    def mask(self, warp, back, certainty, wh):
        """warp, back [E, H, W, 2] (an edge's and its reverse's, `Matches` warps),
        certainty [E, H, W] -> the passing cells [E, H, W] (bool)."""
        import torch
        import torch.nn.functional as F

        from dsolve.expr import normalized_pixels as pixels

        h, w = warp.shape[1:3]
        y, u = torch.meshgrid(
            torch.arange(h, device=warp.device),
            torch.arange(w, device=warp.device),
            indexing="ij",
        )
        grid = torch.stack([(u + 0.5) / w, (y + 0.5) / h], -1) * 2 - 1
        size = warp.new_tensor(wh, dtype=torch.float64)
        p = pixels(warp, size)
        read = F.grid_sample(
            back.permute(0, 3, 1, 2),
            warp,
            "bilinear",
            padding_mode="border",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        err = (pixels(read, size) - pixels(grid, size)).norm(dim=-1)
        inside = ((p > 0) & (p < size)).all(-1)
        return (certainty >= self.min_certainty) & inside & (err < self.cycle_filter_px)

    def apply(self, warp, certainty, rev, wh, *, device=None, chunk: int = 64):
        """The gate on the first len(rev) edges of `warp` [E', H, W, 2] (edge x's
        reverse at rev[x], `with_reverses`), `chunk` edges at a time on `device`
        (None: the warp's): each failing cell's `certainty` [E', H, W] set to 0 in
        place. -> (each edge's passing cells, all cells of certainty >= the floor)."""
        import torch

        rev = np.asarray(rev, dtype=np.int64)
        passing = np.zeros(len(rev), dtype=np.int64)
        certain = 0
        for a in range(0, len(rev), chunk):
            b = min(a + chunk, len(rev))
            back = warp[torch.as_tensor(rev[a:b], device=warp.device)]
            c = certainty[a:b]
            ok = self.mask(
                warp[a:b].to(device).float(),
                back.to(device).float(),
                c.to(device).float(),
                wh,
            )
            certain += int((c >= self.min_certainty).sum())
            c.masked_fill_(~ok.to(c.device), 0)
            passing[a:b] = ok.flatten(1).sum(1).cpu().numpy()
        return passing, certain


@dataclass(frozen=True)
class Edges:
    """Ordered directed `(i, j)` edges selected by an `EdgeRule`. `core`: the anchors
    of a video graph."""

    i: np.ndarray
    j: np.ndarray
    rule: str
    core: np.ndarray | None = None
    kept: int = -1
    candidates: int = -1
    wall_s: float = 0.0
    connected: bool | None = None
    stream: dict | None = None

    def __post_init__(self):
        gi, gj = np.asarray(self.i, dtype=np.int32), np.asarray(self.j, dtype=np.int32)
        if gi.ndim != 1 or gj.ndim != 1 or len(gi) != len(gj):
            raise ValueError(
                f"Edges: i {gi.shape} and j {gj.shape} must be 1D of equal length"
            )
        object.__setattr__(self, "i", gi)
        object.__setattr__(self, "j", gj)
        if self.kept < 0:
            object.__setattr__(self, "kept", len(gi))
        if self.candidates < 0:
            object.__setattr__(self, "candidates", len(gi))

    def as_array(self) -> np.ndarray:
        return (
            np.empty((0, 2), dtype=np.int32)
            if len(self.i) == 0
            else np.stack([self.i, self.j], 1)
        )

    def summary(self) -> dict:
        out = {
            "rule": self.rule,
            "kept": int(self.kept),
            "candidates": int(self.candidates),
            "wall_s": float(self.wall_s),
        }
        if self.connected is not None:
            out["connected"] = bool(self.connected)
        return out if self.stream is None else {**out, "stream": dict(self.stream)}


class EdgeRule:
    """Which edges a scene is matched on. `needs_init`: `edges` reads the initial
    geometry of the scene, which must then be one trunk forward (`one_forward`). After
    the match decode `keep_matched` drops the edges with few matches."""

    kind: str = ""
    needs_init: bool = True
    #: an edge stays only with at least min_matches cells of certainty >= min_certainty,
    #: or under a `CycleFilter` as many cells that pass it (0: every edge stays)
    min_matches: int = 0
    min_certainty: float = 0.1
    #: a view `min_matches` leaves with fewer edges keeps its best ones up to this
    min_edges_per_view: int = 0

    @property
    def overlap(self) -> bool:
        """Whether it samples the views' overlap in the initial depth
        (`covisibility`)."""
        return False

    def edges(
        self, names: list[str], init: InitGeometry | None, video: bool, *, device=None
    ) -> Edges:
        """The edges among the images `names`. `device`: where a rule that computes on
        the init works."""
        raise NotImplementedError

    def one_forward(self, n: int, *, video: bool, trunk_chunk: int | None) -> bool:
        """Whether a video of `n` images runs the trunk once on all of them, because the
        rule reads the init. Refused where `trunk_chunk` is under `n`."""
        if not video or not self.needs_init:
            return False
        if trunk_chunk is not None and n > trunk_chunk:
            raise refuse_setting(
                "trunk_chunk",
                f"{trunk_chunk} for {n} images (edge rule {self.kind!r})",
                f"edge rule {self.kind!r} reads the initial depth of the whole "
                "sequence from one forward",
                f"set trunk_chunk to at least {n}, or use a rule that needs no init",
            )
        return True

    def of_scene(self, scene: str) -> EdgeRule:
        """This rule for the scene of that name."""
        return self


def select_edges(
    rule: EdgeRule,
    scene: str,
    names: list[str],
    init: InitGeometry | None,
    video: bool,
    *,
    device=None,
) -> Edges:
    """`rule`'s edges of `scene`, with the time they took and whether they connect every
    image. `init`: None for a rule that does not read it. `device`: the run's."""
    start = _time(init)
    out = rule.of_scene(scene).edges(names, init, video, device=device)
    if not isinstance(out, Edges):
        raise TypeError(f"{rule!r} returned {type(out).__name__}, want Edges")
    wall_s = _time(init) - start
    connected = out.connected
    if connected is None:
        connected = is_connected(len(names), out.i, out.j)
    return replace(out, wall_s=wall_s, connected=connected)


def certain_cells(matches, min_certainty: float) -> np.ndarray:
    """Each edge's cells of certainty >= `min_certainty` in the decoded `matches`."""
    c = matches.certainty
    if matches.kind == "logit":
        c = c.float().sigmoid()
    return (c.flatten(1) >= min_certainty).sum(1).cpu().numpy()


def keep_matched(
    rule: EdgeRule, edges: Edges, n_views: int, matched: np.ndarray, stats=None
) -> tuple[Edges, np.ndarray]:
    """`edges` with at least `rule.min_matches` good cells (`matched`, per edge), and
    for each view left with fewer than `rule.min_edges_per_view` edges its best others
    with any, up to that number, then the strongest edges with any that join the
    components left (`_bridges`). -> (the kept edges, their mask). The counts and
    `stats` go to the kept edges' `stream`."""
    least, per_view = rule.min_matches, rule.min_edges_per_view
    matched = np.asarray(matched, dtype=np.int64)
    enough = matched >= least
    keep = enough.copy()
    i, j = edges.i, edges.j
    before = np.bincount(np.r_[i[keep], j[keep]], minlength=n_views)
    degree = before.copy()
    for e in np.argsort(-matched, kind="stable"):  # each view's best first
        a, b = i[e], j[e]
        if not keep[e] and matched[e] > 0 and min(degree[a], degree[b]) < per_view:
            keep[e] = True
            degree[a] += 1
            degree[b] += 1
    short = before < per_view
    components, bridges = _bridges(i, j, matched, keep, n_views, matched > 0)
    remaining = components - len(bridges)
    stream = {
        **(edges.stream or {}),
        **(stats or {}),
        "before_min_matches": len(keep),
        "min_matches_removed": int((~enough).sum()),
        "views_below_min_edges": int(short.sum()),
        "views_raised": int((short & (degree > before)).sum()),
        "edges_restored": int(keep.sum() - enough.sum()),
        "bridges_added": len(bridges),
        "components_after": remaining,
    }
    keep[bridges] = True
    kept = replace(
        edges,
        i=i[keep],
        j=j[keep],
        kept=int(keep.sum()),
        connected=remaining <= 1,
        stream=stream,
    )
    return kept, keep


def _time(init: InitGeometry | None) -> float:
    if init is not None and init.depth.is_cuda:
        import torch

        torch.cuda.synchronize()
    return time.perf_counter()


@dataclass(frozen=True)
class SavedGraphRule(EdgeRule):
    """A graph file: `path`, or `<path>/<scene>.npz` where `path` is a directory."""

    path: Path
    kind: str = "saved_graph"
    needs_init: bool = False

    def of_scene(self, scene: str) -> SavedGraphRule:
        path = Path(self.path)
        return (
            self if path.suffix == ".npz" else replace(self, path=path / f"{scene}.npz")
        )

    def edges(
        self, names: list[str], init: InitGeometry | None, video: bool, *, device=None
    ) -> Edges:
        n = len(names)
        gi, gj = load_graph(self.path, names)
        return Edges(gi, gj, "saved_graph", kept=len(gi), candidates=n * (n - 1))


@dataclass(frozen=True)
class ExhaustiveRule(EdgeRule):
    """Every ordered pair `(i, j)` with `i != j`, row-major in `names` order."""

    kind: str = "exhaustive"
    needs_init: bool = False

    def edges(
        self, names: list[str], init: InitGeometry | None, video: bool, *, device=None
    ) -> Edges:
        n = len(names)
        if n < 2:
            raise ValueError(f"exhaustive edge rule needs >= 2 images, got {n}")
        ii, jj = np.where(~np.eye(n, dtype=bool))
        return Edges(
            ii.astype(np.int32),
            jj.astype(np.int32),
            "exhaustive",
            kept=len(ii),
            candidates=len(ii),
            connected=True,
        )


@dataclass(frozen=True)
class AnchorRule(EdgeRule):
    """anchor view graph for video sequences."""

    anchors: int = 30
    anchor_cap: int = 40
    nearest_anchors: int = 8
    window: int = 2
    kind: str = "anchor"
    needs_init: bool = False

    def edges(
        self, names: list[str], init: InitGeometry | None, video: bool, *, device=None
    ) -> Edges:
        n = len(names)
        gi, gj, core = anchor_graph(
            n,
            anchors=self.anchors,
            anchor_cap=self.anchor_cap,
            nearest_anchors=self.nearest_anchors,
            window=self.window,
        )
        return Edges(gi, gj, "anchor", core=core, kept=len(gi), candidates=n * (n - 1))


def _depth_hypotheses(
    depth, n_depths: int = 12, depth_pct: tuple[float, float] = (2.0, 98.0)
) -> np.ndarray:
    """Log-spaced depths between two percentiles of the scene's valid depth."""
    import torch

    fin = depth[torch.isfinite(depth) & (depth > 0)].float()
    if fin.numel() == 0:
        raise ValueError("leverage: no finite positive depth")
    m = fin.numel()
    # the order statistics both percentiles read, from one sort: the k-th smallest
    # value is the same number whichever way it is found, and one sort on the device
    # runs wide where `torch.kthvalue` on a 1-D tensor runs as one thread block per call
    pos = [(p / 100.0) * (m - 1) for p in depth_pct]
    ranks = sorted({int(f(q)) for q in pos for f in (math.floor, math.ceil)})
    picked = torch.sort(fin).values[torch.tensor(ranks, device=fin.device)]
    value = dict(zip(ranks, picked.tolist()))
    del fin, picked

    def pct(pos: float) -> float:
        lo_i, hi_i = math.floor(pos), math.ceil(pos)
        v_lo = value[lo_i]
        return (
            v_lo
            if hi_i == lo_i
            else (1.0 - (pos - lo_i)) * v_lo + (pos - lo_i) * value[hi_i]
        )

    lo, hi = pct(pos[0]), pct(pos[1])
    return np.exp(np.linspace(np.log(max(lo, 1e-6)), np.log(max(hi, 2e-6)), n_depths))


def plane_mean_all(
    world_from_cam,
    K,
    depth_hyps,
    hw: tuple[int, int],
    grid: int = 48,
    chunk: int = 256,
) -> np.ndarray:
    """(N, N) depth-swept frustum overlap (diagonal NaN): the share of view i's grid,
    carried to each depth of `depth_hyps`, that falls into view j, averaged over the
    depths."""
    import torch

    dtype = torch.float64
    Tinv = torch.as_tensor(world_from_cam, dtype=dtype)
    dev, n = Tinv.device, int(Tinv.shape[0])
    T = torch.linalg.inv(Tinv)
    Kt = torch.as_tensor(K, device=dev, dtype=dtype).clone()
    Kt[:, 0, :] *= grid / float(hw[1])
    Kt[:, 1, :] *= grid / float(hw[0])
    ys, xs = torch.meshgrid(
        torch.arange(grid, dtype=dtype, device=dev),
        torch.arange(grid, dtype=dtype, device=dev),
        indexing="ij",
    )
    pix = torch.stack(
        [
            xs.reshape(-1) + 0.5,
            ys.reshape(-1) + 0.5,
            torch.ones(grid * grid, dtype=dtype, device=dev),
        ],
        -1,
    )
    rays_all = torch.linalg.inv(Kt) @ pix.T.unsqueeze(0)
    rays_all = rays_all / rays_all[:, 2:3].clamp(min=1e-9)
    dep = torch.as_tensor(
        np.asarray(depth_hyps, dtype=np.float64), device=dev, dtype=dtype
    )
    out = torch.full((n, n), float("nan"), device=dev, dtype=torch.float64)
    r = torch.arange(n, device=dev)
    gi, gj = torch.meshgrid(r, r, indexing="ij")
    all_i, all_j = gi[gi != gj], gj[gi != gj]
    for s in range(0, int(all_i.numel()), chunk):
        bi, bj = all_i[s : s + chunk], all_j[s : s + chunk]
        X = rays_all[bi].unsqueeze(1) * dep.view(1, -1, 1, 1)
        Tji = T[bj] @ Tinv[bi]
        uv = Kt[bj][:, None] @ (Tji[:, None, :3, :3] @ X + Tji[:, None, :3, 3:4])
        z = uv[:, :, 2]
        u, v = uv[:, :, 0] / z.clamp(min=1e-9), uv[:, :, 1] / z.clamp(min=1e-9)
        out[bi, bj] = (
            ((z > 0) & (u >= 0) & (u < grid) & (v >= 0) & (v < grid))
            .double()
            .mean(-1)
            .mean(-1)
        )
    return out.cpu().numpy()


def covisibility(
    world_from_cam, K, depth, cols=12, rows=16, tol=0.1, sym="iou", device=None
):
    """(N, N) symmetric depth covisibility, float64, diagonal included: IoU H / (2 - H),
    H = 2 o o.T / (o + o.T) (0 where both are 0), or with `sym` "min" min(o, o.T).
    o(i, j) = the share of i's positive depth samples, on a cols x rows grid of cell
    centres (truncated to pixels), that land inside j in front of it with a depth
    within tol of j's depth at that pixel. o on `device` (default: the depth's), the
    symmetrisation on the host."""
    import torch

    o = _overlap(world_from_cam, K, depth, cols, rows, tol, device).cpu()
    if sym == "min":
        return torch.minimum(o, o.T).numpy()
    if sym != "iou":
        raise ValueError(f"covisibility sym {sym!r}: one of {OVERLAP_SYMS}")
    s = o + o.T
    h = torch.where(s > 0, 2 * o * o.T / torch.where(s > 0, s, 1.0), 0.0)
    return (h / (2 - h)).numpy()


def _overlap(world_from_cam, K, depth, cols, rows, tol, device=None, views=None):
    """`covisibility`'s directed o (N, N), float64, on `device` (default: the depth's).
    A host depth on a CUDA run moves to the device in chunks of `views` target views,
    one at a time (None: as many as fit half the free device memory beside o, the rays,
    the points and the temporaries). Each o(i, j) is one sum whatever the chunks."""
    import torch

    depth = torch.as_tensor(depth).detach()  # (read in float64 where sampled: exact)
    dev = depth.device if device is None else torch.device(device)
    c2w = torch.as_tensor(world_from_cam).detach().to(dev, torch.float64)
    K = torch.as_tensor(K).detach().to(dev, torch.float64)
    n, h, w = depth.shape
    u, v = np.meshgrid(
        (np.arange(cols) + 0.5) * w / cols, (np.arange(rows) + 0.5) * h / rows
    )
    u, v = torch.tensor(u.ravel()), torch.tensor(v.ravel())
    d = depth[:, v.long().to(depth.device), u.long().to(depth.device)].to(dev).double()
    u, v = u.to(dev), v.to(dev)
    if views is None:
        views = n
        if depth.device.type != dev.type and dev.type == "cuda":
            # less o and the rays and points (with their temporaries, 9 (N, P) float64)
            # and per target view its depth and 16 float64 (16, P) temporaries
            free = torch.cuda.mem_get_info(dev)[0] // 2 - 8 * n * (n + 9 * len(u))
            per = h * w * depth.element_size() + 16 * 16 * 8 * len(u)
            views = max(1, min(n, free // per))
    ray = torch.stack(
        [
            (u - K[:, None, 0, 2]) / K[:, None, 0, 0],
            (v - K[:, None, 1, 2]) / K[:, None, 1, 1],
            torch.ones(n, len(u), dtype=torch.float64, device=dev),
        ],
        -1,
    )
    X = torch.einsum("nij,npj->npi", c2w[:, :3, :3], ray * d[..., None])
    X = X + c2w[:, None, :3, 3]
    ok = d > 0
    o = torch.zeros(n, n, dtype=torch.float64, device=dev)
    for b in range(0, n, views):
        db, R, Kc = depth[b : b + views].to(dev), c2w[b : b + views], K[b : b + views]
        for a in range(0, n, 16):
            Xc = torch.einsum(
                "mji,ampj->ampi",
                R[:, :3, :3],
                X[a : a + 16, None] - R[None, :, None, :3, 3],
            )
            z = Xc[..., 2]
            zs = torch.where(z > 0, z, 1.0)  # (a zero depth sample: z 0, never inside)
            px = Kc[None, :, None, 0, 0] * Xc[..., 0] / zs + Kc[None, :, None, 0, 2]
            py = Kc[None, :, None, 1, 1] * Xc[..., 1] / zs + Kc[None, :, None, 1, 2]
            inside = (z > 0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
            dj = db[
                torch.arange(len(db), device=dev)[None, :, None],
                py.clamp(0, h - 1).long(),
                px.clamp(0, w - 1).long(),
            ].double()
            hit = inside & ((z - dj).abs() < tol * dj) & ok[a : a + 16, None]
            # float64 counts: a true division of integer ones takes the default dtype
            n_hit = hit.sum(-1, dtype=torch.float64)
            n_ok = ok[a : a + 16, None].sum(-1, dtype=torch.float64)
            o[a : a + 16, b : b + views] = n_hit / n_ok.clamp_min(1)
            del Xc, z, zs, px, py, inside, dj, hit  # (freed before the next block's)
        del db  # (freed before the next chunk is moved: one on the device at a time)
    return o


def with_reverses(i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The directed edges `(i, j)` followed by the reverses they lack (in their order),
    and each given edge's reverse's index in that list."""
    at = {(a, b): x for x, (a, b) in enumerate(zip(i.tolist(), j.tolist()))}
    pairs, rev = list(zip(i.tolist(), j.tolist())), []
    for a, b in zip(i.tolist(), j.tolist()):
        if (b, a) not in at:
            at[(b, a)] = len(pairs)
            pairs.append((b, a))
        rev.append(at[(b, a)])
    e = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    return e, np.asarray(rev, dtype=np.int64)


def _symmetric(i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both directions of every selected pair, sorted."""
    u = {(min(a, b), max(a, b)) for a, b in zip(i.tolist(), j.tolist()) if a != b}
    e = sorted(u | {(b, a) for a, b in u})
    e = np.asarray(e, dtype=np.int32).reshape(-1, 2)
    return e[:, 0], e[:, 1]


def _bridges(
    ii: np.ndarray,
    jj: np.ndarray,
    w_all: np.ndarray,
    keep: np.ndarray,
    n: int,
    eligible: np.ndarray | None = None,
) -> tuple[int, list[int]]:
    """The number of components the `keep` edges leave among `n` views, and the
    heaviest of the edges left out (of the `eligible` ones, where given) that join
    them, a forest over the components."""
    comp, ncomp = _components(n, ii[keep], jj[keep])
    if ncomp <= 1:
        return ncomp, []
    parent = list(range(ncomp))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    cand = np.flatnonzero(~keep if eligible is None else ~keep & eligible)
    added = []
    for e in cand[np.argsort(-w_all[cand], kind="stable")].tolist():
        ra, rb = find(int(comp[ii[e]])), find(int(comp[jj[e]]))
        if ra != rb:
            parent[ra] = rb
            added.append(e)
            if len(added) == ncomp - 1:
                break
    return ncomp, added


def _ensure_connected(
    ii: np.ndarray, jj: np.ndarray, w_all: np.ndarray, keep: np.ndarray, n: int
) -> np.ndarray:
    """`keep` with its components bridged by the heaviest edges left out, each bridge
    paid for by the lightest kept edge of a source with more than two."""
    ncomp, added = _bridges(ii, jj, w_all, keep, n)
    if ncomp <= 1:
        return keep
    if len(added) < ncomp - 1:
        raise ValueError(
            f"cannot connect the view graph: {ncomp} components, "
            f"only {len(added)} bridges"
        )
    keep, out = keep.copy(), np.bincount(ii[keep], minlength=n)
    for e in added:
        kept_idx = np.flatnonzero(keep)
        eligible = kept_idx[out[ii[kept_idx]] > 2]
        if len(eligible) == 0:
            break
        victim = eligible[np.lexsort((w_all[eligible], -out[ii[eligible]]))][0]
        keep[victim], keep[e] = False, True
        out[ii[victim]] -= 1
        out[ii[e]] += 1
    if _components(n, ii[keep], jj[keep])[1] != 1:
        raise ValueError("connectivity repair failed")
    return keep


#: `LeverageRule` weights: depth-swept frustum overlap or initial depth covisibility
LEVERAGE_WEIGHTS = ("plane_mean", "covisibility")


def _leverage_candidates(n: int) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """The candidate edges `(i, j)` of `leverage_select` on n views, every ordered pair,
    and each source's candidate count."""
    ii, jj = (a.astype(np.int32) for a in np.where(~np.eye(n, dtype=bool)))
    return ii, jj, tuple(np.bincount(ii, minlength=n).tolist())


def _graph_pinv(L: np.ndarray, u: np.ndarray, v: np.ndarray, device) -> np.ndarray:
    """The pseudo-inverse of the graph Laplacian L (edges (u, v)) with its null space
    removed explicitly: inv(L + P) - P, P the projector onto each connected component's
    constants, L + P positive definite, inverted by Cholesky on `device` in L's dtype.
    No eigenvalue cutoff decides a mode, so the CPU and CUDA solves agree to round-off
    (numpy's pinv can keep a zero mode just above its 1e-15 cutoff)."""
    import torch
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(L)
    _, comp = connected_components(coo_matrix((np.ones(len(u)), (u, v)), (n, n)))
    P = (comp[:, None] == comp).astype(L.dtype) / np.bincount(comp)[comp]
    A = torch.linalg.cholesky(torch.from_numpy(L + P).to(device))
    return torch.cholesky_inverse(A).cpu().numpy() - P


def leverage_select(
    pm: np.ndarray,
    k: int = 8,
    seed: int = 0,
    offset: int = 0,
    *,
    device=None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """(i, j, candidates): per source view the k edges of the largest leverage scores
    (the effective resistance of the graph weighted by the overlap `pm`) perturbed by
    Gumbel noise, a sample without replacement, then connected (`_ensure_connected`).
    Discard `offset` Gumbel draws first to replay an archived stream.
    The Laplacian's pseudo-inverse is numpy's
    `pinv(hermitian=True)`, or with a `device` the one `_graph_pinv` takes there."""
    n = int(pm.shape[0])
    ii, jj, _ = _leverage_candidates(n)
    w_all = np.nan_to_num(pm[ii, jj].astype(np.float32).astype(np.float64), nan=0.0)
    W = np.zeros((n, n))
    W[ii, jj] = w_all
    u, v = np.triu_indices(n, k=1)
    w = np.minimum(W, W.T)[u, v]
    nz = w > 0
    u, v, w = u[nz], v[nz], w[nz]
    L = np.zeros((n, n))
    np.add.at(L, (u, u), w)  # (the diagonal's summation order: pinv's last bits)
    np.add.at(L, (v, v), w)
    L[u, v] -= w  # (u, v) pairs are unique
    L[v, u] -= w
    if device is None:
        M = np.linalg.pinv(L, hermitian=True)
    else:
        M = _graph_pinv(L, u, v, device)
    tau = np.maximum(w * (M[u, u] + M[v, v] - 2.0 * M[u, v]), 1e-12)
    T = np.zeros((n, n))
    T[u, v] = T[v, u] = tau
    score = np.maximum(T[ii, jj], 1e-12)
    rng, keep = np.random.default_rng(seed), np.zeros(len(score), dtype=bool)
    rng.gumbel(size=int(offset))
    # the candidates are row-major: a source's are one block
    start = np.concatenate([[0], np.cumsum(np.bincount(ii, minlength=n))])
    for src in range(n):
        idx = np.arange(start[src], start[src + 1])
        d = len(idx) if len(idx) > k else 0
        keep[
            idx[np.argsort(-(np.log(score[idx]) + rng.gumbel(size=d)))[:k]]
            if d
            else idx
        ] = True
    keep = _ensure_connected(ii, jj, w_all, keep, n)
    if n >= 2 and (np.bincount(ii[keep], minlength=n) == 0).any():
        raise ValueError(f"leverage:{k} left an image with no reference view")
    return ii[keep], jj[keep], len(ii)


@dataclass(frozen=True)
class LeverageRule(EdgeRule):
    """Live per-source leverage sampling weighted by depth-swept
    `plane_mean`, or by the init's depth `covisibility` under `overlap_sym` (one of
    OVERLAP_SYMS). `symmetric`: both directions of every selected pair.
    Each scene starts a new stream from `seed`."""

    k: int = 8
    weight: str = "plane_mean"
    seed: int = 0
    grid: int = 48
    n_depths: int = 12
    depth_pct: tuple[float, float] = (2.0, 98.0)
    scene: str | None = None
    kind: str = "leverage"
    symmetric: bool = False
    min_matches: int = 0
    min_certainty: float = 0.1
    min_edges_per_view: int = 0
    overlap_sym: str = "iou"

    def __post_init__(self):
        if self.weight not in LEVERAGE_WEIGHTS:
            raise ValueError(
                f"leverage weight {self.weight!r}: one of {LEVERAGE_WEIGHTS}"
            )
        if (
            self.min_matches < 0
            or self.min_edges_per_view < 0
            or not 0.0 <= self.min_certainty <= 1.0
        ):
            raise ValueError(f"invalid LeverageRule min-matches filter: {self!r}")
        if self.overlap_sym not in OVERLAP_SYMS[: 1 + self.overlap]:
            raise ValueError(f"LeverageRule overlap_sym: {self!r}")
        if self.k < 1 or self.grid < 1 or self.n_depths < 1:
            raise ValueError(f"invalid LeverageRule settings: {self!r}")

    def edges(
        self, names: list[str], init: InitGeometry | None, video: bool, *, device=None
    ) -> Edges:
        if init is None or init.n_views != len(names):
            raise ValueError("leverage edge rule needs InitGeometry matching names")
        solve_on = None
        if self.overlap:
            solve_on = device or init.depth.device
            pm = covisibility(
                init.world_from_cam,
                init.K,
                init.depth,
                sym=self.overlap_sym,
                device=solve_on,
            )
        else:
            dz = _depth_hypotheses(init.depth, self.n_depths, self.depth_pct)
            pm = plane_mean_all(
                init.world_from_cam,
                init.K,
                dz,
                tuple(init.depth.shape[-2:]),
                grid=self.grid,
            )
        stream = {
            "stream": "per-scene",
            "seed": int(self.seed),
            "offset": 0,
            "scene": self.scene,
        }
        gi, gj, n_cand = leverage_select(
            pm,
            k=self.k,
            seed=self.seed,
            device=solve_on,
        )
        if self.symmetric:
            gi, gj = _symmetric(gi, gj)
        return Edges(
            gi,
            gj,
            f"leverage:{self.k}" + (":covis" if self.overlap else ""),
            kept=len(gi),
            candidates=n_cand,
            connected=True,
            stream=stream,
        )

    @property
    def overlap(self) -> bool:
        return self.weight == "covisibility"

    def of_scene(self, scene: str) -> LeverageRule:
        return self if self.scene is not None else replace(self, scene=scene)
