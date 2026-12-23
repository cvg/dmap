# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""RoMa-Omega's released ConvRefiner cascade and its VGG19-BN features (inference only).

Ported from RoMaV2 (github.com/Parskatt/RoMaV2 @ 95c9968: `refiner.py`, `features.py`,
`local_correlation.py`, `romav2.py::_interpolate_warp_and_confidence`), the refiner
stack of the RoMa-Omega release. The cascade refines a (warp, overlap logit) pair stride
by stride, coarsest first, on a refiner canvas against VGG features of both images. The
BA's store grid is the canvas divided by `stride`; when the finest stride is finer than
that, the finest field is read out at the store's cell centres (bilinear).

The code ported from RoMaV2 carries its licence:

    MIT License

    Copyright (c) 2025 Johan Edstedt

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from dmap.pipeline.frontend import Matches

from .compiled import compiled
from .depthwise import DepthwiseConvReLU
from .local_corr import local_corr
from .separable import DepthwiseSeparable
from .weights import check_file


def normalized_grid(B: int, H: int, W: int, device) -> torch.Tensor:
    g = torch.meshgrid(
        *[torch.linspace(-1 + 1 / n, 1 - 1 / n, n, device=device) for n in (B, H, W)],
        indexing="ij",
    )
    return torch.stack((g[2], g[1]), dim=-1).reshape(B, H, W, 2)


def bhwc_interpolate(x, size, mode="bilinear", align_corners=None):
    return F.interpolate(
        x.permute(0, 3, 1, 2), size=size, mode=mode, align_corners=align_corners
    ).permute(0, 2, 3, 1)


def bhwc_grid_sample(x, grid, mode="bilinear", align_corners=None):
    return F.grid_sample(
        x.permute(0, 3, 1, 2), grid, mode=mode, align_corners=align_corners
    ).permute(0, 2, 3, 1)


def local_correlation(feature0, feature1, local_radius: int, warp):
    """(2r+1)^2 correlations of f0 with f1 sampled around `warp` (normalised), on the
    Triton kernel."""
    r = local_radius
    K = (2 * r + 1) ** 2
    B, c, h, w = feature0.size()
    device = feature0.device
    win = torch.meshgrid(
        [
            torch.linspace(-2 * r / h, 2 * r / h, 2 * r + 1, device=device),
            torch.linspace(-2 * r / w, 2 * r / w, 2 * r + 1, device=device),
        ],
        indexing="ij",
    )
    win = (
        torch.stack((win[1], win[0]), dim=-1)[None]
        .expand(1, 2 * r + 1, 2 * r + 1, 2)
        .reshape(1, K, 2)
    )
    coords = (warp[..., None, :] + win[:, None, None]).reshape(B, h * w, K, 2)
    corr = local_corr(
        feature0.reshape(B, c, h * w).permute(0, 2, 1).float() / (c**0.5),
        feature1.permute(0, 2, 3, 1).clone().detach().float(),
        coords.clone().detach(),
        normalized_coords=True,
    )
    return corr.permute(0, 2, 1).reshape(B, K, h, w)


class Block(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        self.conv_depthwise = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.BatchNorm2d(dim, momentum=0.01)
        self.relu = nn.ReLU(inplace=True)
        self.conv_pointwise = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x):
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            return self.conv_pointwise(self.relu(self.norm(self.conv_depthwise(x))))


@dataclass(frozen=True)
class RefinerCfg:
    feat_dim: int
    proj_dim: int
    displacement_emb_dim: int
    local_corr_radius: int | None


#: the "roma-4-pow2" stack of the RoMa-Omega release, per stride
REFINER_CFGS = {
    4: RefinerCfg(256, 192, 79, 3),
    2: RefinerCfg(128, 48, 23, 1),
    1: RefinerCfg(64, 12, 8, None),
}


class ConvRefiner(nn.Module):
    def __init__(self, cfg: RefinerCfg, hidden_blocks: int = 8):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.feat_dim, cfg.proj_dim)
        hidden = (
            2 * cfg.proj_dim
            + cfg.displacement_emb_dim
            + (
                (2 * cfg.local_corr_radius + 1) ** 2
                if cfg.local_corr_radius is not None
                else 0
            )
        )
        self.block1 = Block(hidden)
        self.hidden_blocks = nn.Sequential(
            *[Block(hidden) for _ in range(hidden_blocks)]
        )
        self.disp_emb = nn.Conv2d(2, cfg.displacement_emb_dim, 1, 1, 0)
        self.warp_head = nn.Conv2d(hidden, 2, 1, 1, 0)
        self.confidence_head = nn.Conv2d(hidden, 4, 1, 1, 0)
        self.projected = False  # f_A and f_B come as `project` gives them

    def project(self, f):
        """Maps [B, H, W, feat_dim] -> fp32 [B, H, W, proj_dim]: `forward`'s projection,
        one view at a time: the addmm `forward` runs for a batch of one edge (on CUDA
        the rows a GEMM gives depend on how many it has)."""
        D, H, W = self.cfg.feat_dim, *f.shape[1:3]
        # row-major as `forward` reads them (a VGG map's BHWC view is not, unfolded)
        out = [self.proj(v.contiguous().reshape(H * W, D).float()) for v in f]
        return torch.stack(out).reshape(*f.shape[:-1], -1)

    def forward(self, f_A, f_B, prev_warp, prev_confidence, scale_factor):
        B, H, W, _ = f_A.shape
        if not self.projected:
            D = self.cfg.feat_dim
            f_A = self.proj(f_A.reshape(B, H * W, D).float()).reshape(
                B, H, W, self.cfg.proj_dim
            )
            f_B = self.proj(f_B.reshape(B, H * W, D).float()).reshape(
                B, H, W, self.cfg.proj_dim
            )
        with torch.no_grad():
            f_BA = bhwc_grid_sample(
                f_B, prev_warp, mode="bilinear", align_corners=False
            )
        in_disp = (prev_warp - normalized_grid(B, H, W, f_A.device)).permute(0, 3, 1, 2)
        emb = self.disp_emb(scale_factor[None, :, None, None] * in_disp)
        d = torch.cat((f_A.permute(0, 3, 1, 2), f_BA.permute(0, 3, 1, 2), emb), dim=1)
        if self.cfg.local_corr_radius is not None:
            d = torch.cat(
                (
                    d,
                    local_correlation(
                        f_A.permute(0, 3, 1, 2),
                        f_B.permute(0, 3, 1, 2),
                        self.cfg.local_corr_radius,
                        prev_warp,
                    ),
                ),
                dim=1,
            )
        z = self.hidden_blocks(self.block1(d)).float()
        displacement = self.warp_head(z).permute(0, 2, 3, 1).view(B, H, W, 2)
        dc = self.confidence_head(z).permute(0, 2, 3, 1).view(B, H, W, 4)
        warp = prev_warp + displacement / (
            4.0 * torch.tensor((W, H), device=f_A.device)[None, None, None]
        )
        l00 = F.softplus(dc[..., 1]) + 1e-6
        l10 = dc[..., 2]
        l11 = F.softplus(dc[..., 3]) + 1e-6
        dc = torch.stack(
            [dc[..., 0], l00 * l00, l00 * l10, l10 * l10 + l11 * l11], dim=-1
        )
        if prev_confidence.shape[-1] == dc.shape[-1]:
            return {"warp": warp, "confidence": prev_confidence + dc}
        # the 1-channel coarse logit: the overlap carries over
        conf = torch.zeros_like(dc)
        conf[..., :1] = prev_confidence
        return {"warp": warp, "confidence": conf + dc}


#: torchvision's vgg19_bn `features[:27]` (configuration "E" with batch norm, up to the
#: third max-pool), built here layer for layer so the state-dict keys are torchvision's
#: and torchvision is not needed
_VGG_E = (64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M")


def _vgg19_bn_features() -> list:
    layers, c = [], 3
    for v in _VGG_E:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            layers += [
                nn.Conv2d(c, v, kernel_size=3, padding=1),
                nn.BatchNorm2d(v),
                nn.ReLU(inplace=True),
            ]
            c = v
    return layers


class VGG19BN(nn.Module):
    """VGG19-BN features: maps at strides 1, 2, 4 (64 / 128 / 256 channels), each taken
    before a max-pool, bf16."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(_vgg19_bn_features())

    def fold(self) -> VGG19BN:
        """Each BatchNorm folded into the convolution before it (eval statistics), and
        the weights channels_last, so that each map's BHWC view is contiguous. The
        maps change by rounding only. Refuses a model in training mode. A second fold
        changes nothing. The folded model's state_dict has no BatchNorm keys: load the
        weights before folding."""
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        if self.training:
            raise RuntimeError("VGG19BN.fold uses the eval statistics: eval() first")
        layers = self.layers
        for i, layer in enumerate(layers):
            if isinstance(layer, nn.BatchNorm2d):
                layers[i - 1] = fuse_conv_bn_eval(layers[i - 1], layer)
                layers[i] = nn.Identity()
        return self.to(memory_format=torch.channels_last)

    def forward(self, x):
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device)
        x = (x - mean[None, :, None, None]) / std[None, :, None, None]
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            feats, scale = {}, 1
            for layer in self.layers:
                if isinstance(layer, nn.MaxPool2d):
                    feats[scale] = x.permute(0, 2, 3, 1)
                    scale *= 2
                x = layer(x)
            return feats


def _take(features: torch.Tensor, index: torch.Tensor, views: list) -> torch.Tensor:
    """`features.index_select(0, index)`. A batch of one view (`views`: `index` on the
    host) whose row is contiguous: that row as it is, no copy (the refiner reads its
    inputs only)."""
    if len(views) == 1:
        row = features[views[0] : views[0] + 1]
        if row.is_contiguous():
            return row
    return features.index_select(0, index)


def _rows(rows: list) -> torch.Tensor:
    """The rows (each [1, ...]) stacked: one row as it is, no copy."""
    return rows[0] if len(rows) == 1 else torch.cat(rows, 0)


#: VGG19BN's channels at each stride it returns
_VGG_CHANNELS = {1: 64, 2: 128, 4: 256}


def _nbytes(features: dict) -> int:
    return sum(int(f.untyped_storage().nbytes()) for f in features.values())


class ViewFeatureCache:
    """A refiner cascade's per-view features (`RefinerCascade.view_features`) computed
    on `device` as its batches need them, `block` views at a time (views [g * block,
    (g + 1) * block): at `view_features`' chunk the same batches, so the same values).
    The least recently used blocks are dropped once the cache holds over
    `budget_bytes`, never those of the batch being refined (`pin`).
    `canvas(a, b)`: the canvas of views [a, b) as float [b - a, 3, H, W] (any device).
    A scene's features then need no host store: 6.2 MB a view on a 312 x 208 canvas,
    24 GB at 3.9k views."""

    def __init__(
        self,
        cascade,
        canvas,
        n_views: int,
        *,
        device,
        budget_bytes: int,
        block: int = 8,
    ):
        self.cascade, self.canvas = cascade, canvas
        self.n_views, self.block = int(n_views), int(block)
        self.device = torch.device(device)
        self.budget = int(budget_bytes)
        self.blocks = OrderedDict()  # block -> {stride: [views, H/s, W/s, C]}
        self.bytes = 0
        self.pinned = frozenset()
        self.computed = self.hits = self.peak = 0

    @torch.inference_mode()
    def _get(self, g: int) -> dict:
        f = self.blocks.get(g)
        if f is not None:
            self.blocks.move_to_end(g)
            self.hits += 1
            return f
        s0 = g * self.block
        x = self.canvas(s0, min(s0 + self.block, self.n_views))
        f = self.cascade.view_maps(x.to(self.device))
        f = {s: f[s].contiguous() for s in self.cascade.strides}
        nbytes = _nbytes(f)
        while self.bytes + nbytes > self.budget:
            victim = next((v for v in self.blocks if v not in self.pinned), None)
            if victim is None:
                break  # the batch's own blocks exceed the budget: they stay
            self.bytes -= _nbytes(self.blocks.pop(victim))
        self.blocks[g] = f
        self.bytes += nbytes
        self.peak = max(self.peak, self.bytes)
        self.computed += 1
        return f

    def pin(self, views) -> None:
        """The blocks of `views` (a batch's): computed now and kept until the next
        `pin`."""
        blocks = sorted({int(v) // self.block for v in views})
        self.pinned = frozenset(blocks)
        for g in blocks:
            self._get(g)

    def take(self, stride: int, views) -> torch.Tensor:
        """`view_features(canvas)[stride].index_select(0, views)`, on the device: the
        rows of `views` (pinned) stacked."""
        G = self.block
        return torch.stack(
            [self.blocks[int(v) // G][stride][int(v) % G] for v in views]
        )

    def stats(self) -> dict:
        """{blocks_computed, blocks (in the scene), hits, peak_bytes, budget_bytes}."""
        return {
            "blocks_computed": self.computed,
            "blocks": -(-self.n_views // self.block),
            "hits": self.hits,
            "peak_bytes": self.peak,
            "budget_bytes": self.budget,
        }


def _view_local_order(batches: list[set[int]]) -> list[int]:
    """The batch indices in an order that keeps few views between their first and
    their last batch: the views are placed one at a time, from a pseudo-peripheral view
    (the far end of repeated breadth-first sweeps), each next one the neighbour that
    leaves the fewest placed views with an unplaced neighbour (a greedy vertex
    separation), and each batch runs once its last view is placed (stable)."""
    nb: dict[int, set[int]] = {}
    for vs in batches:
        for v in vs:
            nb.setdefault(v, set()).update(vs - {v})

    def far_end(s: int) -> int:
        ecc = -1
        while True:
            dist, queue = {s: 0}, deque([s])
            while queue:
                u = queue.popleft()
                for w in sorted(nb[u]):
                    if w not in dist:
                        dist[w] = dist[u] + 1
                        queue.append(w)
            e = max(dist.values())
            if e <= ecc:
                return s
            s = min((v for v in dist if dist[v] == e), key=lambda v: (len(nb[v]), v))
            ecc = e

    pos: dict[int, int] = {}
    left = {v: len(n) for v, n in nb.items()}  # each view's unplaced neighbours
    frontier: set[int] = set()
    for t in range(len(nb)):
        cand = {w for u in frontier for w in nb[u] if w not in pos}
        if cand:
            v = min(
                cand,
                key=lambda c: (
                    (left[c] > 0) - sum(left[u] == 1 for u in nb[c] if u in pos),
                    -sum(u in pos for u in nb[c]),
                    c,
                ),
            )
        else:  # the first view of a connected component
            v = far_end(
                min((u for u in nb if u not in pos), key=lambda u: (len(nb[u]), u))
            )
        pos[v] = t
        for u in nb[v]:
            left[u] -= 1
        frontier = {u for u in frontier | {v} if left[u] > 0}
    last = [max(pos[v] for v in vs) for vs in batches]
    return sorted(range(len(batches)), key=lambda k: (last[k], k))


def _greedy_pairs(pairs: list) -> list:
    """The undirected view pairs (a < b) in an order that reads each view's features in
    one short run: all remaining pairs of one view run together, the view taken with
    the fewest views not seen yet less its seen neighbours this pair is the last of
    (they can leave the cache). Ties take a seen view, then the lower index."""
    adj = [set() for _ in range(1 + max(max(p) for p in pairs))]
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    seen, done, out = set(), set(), []

    def cost(v):
        left = sum(len(adj[w]) == 1 for w in adj[v] if w in seen)
        return len(adj[v] - seen) - left, v not in seen, v

    heap = [cost(v) for v in range(len(adj))]
    heapq.heapify(heap)
    while heap:
        key = heapq.heappop(heap)
        v = key[2]
        if v in done or key != cost(v):
            continue
        done.add(v)
        new = (adj[v] | {v}) - seen
        seen.update(new)
        change = set()
        for w in sorted(adj[v]):
            out.append((min(v, w), max(v, w)))
            adj[w].remove(v)
            change.add(w)
            if len(adj[w]) == 1:
                change.update(adj[w])
        adj[v].clear()
        for w in new:
            change.update(adj[w])
        for w in change:
            heapq.heappush(heap, cost(w))
    return out


def _cache_order(edges: torch.Tensor) -> torch.Tensor:
    """The order `refine` runs `edges` [E, 2] (host) in, a permutation: the pairs in
    `_greedy_pairs`' order, a pair's edges adjacent ((a, b) before (b, a), repeats in
    edge order), then any edge left (a view with itself), so that each view's features
    are read in one run (`ViewFeatureCache` computes fewer blocks)."""
    e = edges.tolist()
    rows: dict = {}
    for i, (a, b) in enumerate(e):
        rows.setdefault((min(a, b), max(a, b)), []).append(i)
    pairs = [p for p in rows if p[0] != p[1]]
    order = []
    for a, b in _greedy_pairs(pairs) if pairs else ():
        order += sorted(rows[a, b], key=lambda i: (e[i][0] != a, i))
    left = sorted(set(range(len(e))).difference(order))
    return torch.tensor(order + left, dtype=torch.long)


class _HRFeatures:
    """The HR VGG features of a run of batches whose views are known in advance
    (`batches`, in run order): each view's features are computed when a batch first
    needs them and kept until its last batch, with at most `capacity` views held
    besides a batch's own (as many as a batch of more views needs). When full, the
    held view needed again latest is dropped (Belady's rule), and a view needed by no
    later batch is dropped at once. They are held contiguous (one copy a view), so a
    batch of one view passes them as they are.
    `compute(v)`: view v's VGG features, {stride: [1, H/s, W/s, C]}."""

    def __init__(self, compute, strides, batches: list[set[int]], capacity: int):
        self.compute, self.strides, self.capacity = compute, strides, int(capacity)
        self.uses: dict[int, deque] = {}
        for k, vs in enumerate(batches):
            for v in vs:
                self.uses.setdefault(v, deque()).append(k)
        self.held: dict[int, dict] = {}
        self.computed = self.peak = 0

    def batch(self, va: list[int], vb: list[int]):
        """The features of the next batch's views `va` and `vb` (lists of dicts)."""
        pin = set(va) | set(vb)
        for v in dict.fromkeys(va + vb):
            if v in self.held:
                continue
            while len(self.held) >= self.capacity:
                spare = [u for u in self.held if u not in pin]
                if not spare:
                    break
                self.held.pop(max(spare, key=lambda u: (self.uses[u][0], u)))
            f = dict(self.compute(v))  # each stride's original freed once copied
            self.held[v] = {s: f.pop(s).contiguous() for s in self.strides}
            del f
            self.computed += 1
            self.peak = max(self.peak, len(self.held))
        out = [self.held[v] for v in va], [self.held[v] for v in vb]
        for v in pin:
            self.uses[v].popleft()
            if not self.uses[v]:
                del self.held[v]
        return out


class RefinerCascade(nn.Module):
    """The released refiners for `strides` (coarsest first) and the VGG features they
    read, from `state` ({"refiners", "refiner_features"} state dicts). `anchor`: the
    pixel size the refiners' displacement embedding is scaled to (their training canvas,
    512). `project_views`: each view's maps are projected once (`view_maps`), not each
    pair's in `forward`. `greedy_order`: `refine` runs the edges in `_cache_order`.
    Both cut time and memory on a large scene, and both move the matches in the last
    bits (a matrix product's rows round with their count and place)."""

    #: a cascade built without `__init__` (a test double) reads its maps unprojected
    #: and runs its edges in their order
    project_views = greedy_order = False

    def __init__(
        self,
        state: dict,
        strides=(4, 2, 1),
        anchor: int = 512,
        *,
        project_views: bool = False,
        greedy_order: bool = False,
    ):
        super().__init__()
        self.strides = sorted((int(s) for s in strides), reverse=True)
        self.refiners = nn.ModuleDict(
            {str(s): ConvRefiner(REFINER_CFGS[s]) for s in self.strides}
        )
        keep = {str(s) for s in self.strides}
        self.refiners.load_state_dict(
            {k: v for k, v in state["refiners"].items() if k.split(".", 1)[0] in keep},
            strict=True,
        )
        self.features = VGG19BN()
        self.features.load_state_dict(state["refiner_features"], strict=True)
        self.anchor = float(anchor)
        self.project_views, self.greedy_order = bool(project_views), bool(greedy_order)
        for m in self.refiners.values():
            m.projected = self.project_views
        self._run = dict(self.refiners)
        self._pad = False
        self.eval()

    def compile_refiners(self, mode: str | None):
        """None: the stock modules. "fused": this package's kernels, whose builds later
        processes reuse. "default" or another torch.compile mode: the same kernels
        under torch.compile, which each process pays again. BatchNorm is folded into the
        depthwise conv. A block of 32 or 128 channels then runs as one Triton op
        (`dmap.matcher.separable`), the chain's last block storing fp32 for `forward`'s
        conversion; a wider one runs its depthwise conv and ReLU as one op
        (`dmap.matcher.depthwise`). The refiners switch to channels_last first. The VGG's
        BatchNorm is folded too (`VGG19BN.fold`), the VGG stays eager."""
        if mode is None:
            return self
        self.features.fold()
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        for s, m in self.refiners.items():
            # channels_last first: the ops' weights keep the layout they are made in
            m.eval().to(memory_format=torch.channels_last)
            chain = [m.block1, *m.hidden_blocks]
            for i, blk in enumerate(chain):
                if type(blk) is not Block:  # swapped by an earlier call
                    continue
                if DepthwiseSeparable.accepts(blk):
                    # the chain's output goes to fp32 at once (`.float()` in forward)
                    chain[i] = DepthwiseSeparable(blk, fp32_out=i == len(chain) - 1)
                elif (
                    DepthwiseConvReLU.accepts(blk.conv_depthwise)
                    and type(blk.norm) is nn.BatchNorm2d
                    and type(blk.relu) is nn.ReLU
                ):
                    blk.conv_depthwise = DepthwiseConvReLU(
                        fuse_conv_bn_eval(blk.conv_depthwise, blk.norm)
                    )
                    blk.norm, blk.relu = nn.Identity(), nn.Identity()
            m.block1, m.hidden_blocks = chain[0], nn.Sequential(*chain[1:])
            self._run[s] = m if mode == "fused" else compiled(m, mode)
        # static shapes for torch.compile: pad the tail chunk instead of recompiling
        self._pad = mode != "fused"
        return self

    def view_maps(self, x: torch.Tensor) -> dict:
        """images [B, 3, H, W] -> {stride: [B, H/s, W/s, C]}, the maps the refiners
        read, for the strides in use: the VGG's, or with `project_views` each through
        its refiner's projection (`ConvRefiner.project`, fp32, C its proj_dim)."""
        f = self.features(x)
        if self.project_views:
            return {s: self.refiners[str(s)].project(f[s]) for s in self.strides}
        return {s: f[s] for s in self.strides}

    @torch.inference_mode()
    def view_features(self, canvas: torch.Tensor, chunk: int = 8) -> dict:
        """canvas [N, 3, H, W] -> {stride: [N, H/s, W/s, C]} for the strides in use,
        computed `chunk` views at a time."""
        out = {}
        N = canvas.shape[0]
        for s0 in range(0, N, chunk):
            f = self.view_maps(canvas[s0 : s0 + chunk])
            for s in self.strides:
                if s not in out:
                    out[s] = torch.zeros(
                        N, *f[s].shape[1:], dtype=f[s].dtype, device=canvas.device
                    )
                out[s][s0 : s0 + chunk] = f[s]
            del f
        return out

    def feature_cache(
        self,
        canvas,
        n_views: int,
        *,
        device,
        budget_bytes: int,
        chunk: int = 8,
        plan_bytes: int | None = None,
    ) -> ViewFeatureCache:
        """`view_features` of `n_views` views on demand (`ViewFeatureCache`, the
        features `refine` reads in place of the dict): `canvas(a, b)` gives views
        [a, b) of the canvas, `chunk` is `view_features`' (the same batches, so the same
        values) where `plan_bytes` (default `budget_bytes`) holds every view. Where it
        does not, one view at a time: a batch then computes only the views it lacks, not
        their neighbours too (6,758 video frames at 24 GiB: each view 2.8 times, 27.5
        times in blocks of 8), and the values move in the last bits. The values depend
        on `plan_bytes` alone, never on `budget_bytes` (how many views stay cached):
        a caller whose budget follows the free memory passes a plan that does not."""
        plan = budget_bytes if plan_bytes is None else plan_bytes
        fits = not n_views or (
            n_views * self.feature_bytes(canvas(0, 1).shape[-2:]) <= plan
        )
        block = chunk if fits else 1
        return ViewFeatureCache(
            self, canvas, n_views, device=device, budget_bytes=budget_bytes, block=block
        )

    def feature_bytes(self, canvas_hw) -> int:
        """The bytes of one view's `view_features` on a `canvas_hw` canvas (bf16, or
        fp32 projected)."""
        H, W = canvas_hw
        c = {s: _VGG_CHANNELS[s] * 2 for s in self.strides}
        if self.project_views:  # the width of the projection each refiner holds
            c = {s: self.refiners[str(s)].proj.out_features * 4 for s in self.strides}
        return sum(c[s] * (H // s) * (W // s) for s in self.strides)

    def _refine_batches(
        self,
        features,
        canvas_hw,
        edges,
        coarse,
        *,
        stride,
        chunk,
        store_hw=None,
        device=None,
        hr_images=None,
        hr_hw=None,
        hr_strides=None,
        hr_feature_cache: int = 32,
        full_matches=None,
        perm=None,
    ):
        """Yield (first edge, field, probability) of each batch of `chunk` edges.
        `device`: the cascade's, where the coarse matches are held on the host (each
        batch's rows are copied over). `features`: the `view_features` dict, or a
        `ViewFeatureCache` (each batch's views pinned, its rows taken from the cache).
        `perm` (a permutation, host): the edges run as edges[perm], a batch's first
        edge its position there.
        Optional `hr_*` runs a second cascade on `hr_hw` before the readout at the
        store's cell centres, its views' features held by `_HRFeatures` (at most
        `hr_feature_cache` views). Its batches run in `_view_local_order`, so that each
        view's HR features are computed about once. Every batch keeps its edges and
        padding, so the order changes no value."""
        cached = isinstance(features, ViewFeatureCache)
        H, W = canvas_hw
        K = int(stride)
        if store_hw is None and (H % K or W % K or K % self.strides[-1]):
            raise ValueError(
                f"refine: canvas {canvas_hw} / stride {K} with refiner strides "
                f"{self.strides}: the store "
                "grid must divide the canvas and be a multiple of the finest stride"
            )
        Hs, Ws = store_hw or (H // K, W // K)
        warp, logit = coarse.warp, coarse.certainty
        dev = warp.device if device is None else torch.device(device)
        sf = torch.tensor((W / self.anchor, H / self.anchor), device=dev)
        edges = edges.to("cpu", torch.long)
        if perm is not None:
            edges, at = edges[perm], perm.to(warp.device)
        E = int(edges.shape[0])
        starts = list(range(0, E, chunk))
        # each batch's views as its `ia` / `ib` hold them (the pad repeats the first)
        ea, eb = edges[:, 0].tolist(), edges[:, 1].tolist()
        views = []
        for s0 in starts:
            va, vb = ea[s0 : s0 + chunk], eb[s0 : s0 + chunk]
            pad = chunk - len(va) if (self._pad and len(va) < chunk) else 0
            views.append((va + va[:1] * pad, vb + vb[:1] * pad))
        hr_strides_s, hr = (), None
        if hr_strides:
            hr_strides_s = tuple(sorted((int(s) for s in hr_strides), reverse=True))
            if (
                hr_images is None
                or hr_hw is None
                or not set(hr_strides_s) <= set(self.strides)
                or int(hr_feature_cache) < 2
            ):
                raise ValueError(
                    f"HR refine invalid settings: hr_hw={hr_hw}, "
                    f"hr_strides={hr_strides_s}, cache={hr_feature_cache}"
                )
            Hh, Wh, fh = int(hr_hw[0]), int(hr_hw[1]), hr_strides_s[-1]
            if (
                (Hh // fh) % Hs
                or (Wh // fh) % Ws
                or Hh % hr_strides_s[0]
                or Wh % hr_strides_s[0]
            ):
                raise ValueError(
                    f"HR canvas {hr_hw} stride-{fh} field is not a multiple of store "
                    f"{(Hs, Ws)}"
                )
            sf_hr = torch.tensor((Wh / self.anchor, Hh / self.anchor), device=dev)
            order = _view_local_order([set(va + vb) for va, vb in views])
            starts, views = [starts[k] for k in order], [views[k] for k in order]
            hr = _HRFeatures(
                lambda v: self.view_maps(hr_images(v)[None].to(dev)),
                hr_strides_s,
                [set(va + vb) for va, vb in views],
                int(hr_feature_cache),
            )

        def rows(ps, views, index):  # the batch's rows of the stride-ps features
            if cached:
                return features.take(ps, views)
            return _take(features[ps], index, views)

        for s0, (va, vb) in zip(starts, views):
            ia = edges[s0 : s0 + chunk, 0].to(dev)
            ib = edges[s0 : s0 + chunk, 1].to(dev)
            if perm is None:
                w, c = warp[s0 : s0 + chunk].to(dev), logit[s0 : s0 + chunk].to(dev)
            else:
                w = warp.index_select(0, at[s0 : s0 + chunk]).to(dev)
                c = logit.index_select(0, at[s0 : s0 + chunk]).to(dev)
            n_real = int(ia.shape[0])
            pad = chunk - n_real if (self._pad and n_real < chunk) else 0
            if pad:
                ia, ib = (
                    torch.cat([ia, ia[:1].expand(pad)]),
                    torch.cat([ib, ib[:1].expand(pad)]),
                )
                w = torch.cat([w, w[:1].expand(pad, *w.shape[1:])])
                c = torch.cat([c, c[:1].expand(pad, *c.shape[1:])])
            if cached:
                features.pin(va + vb)
            for ps in self.strides:
                w = bhwc_interpolate(
                    w.detach(),
                    size=(H // ps, W // ps),
                    mode="bilinear",
                    align_corners=False,
                )
                c = bhwc_interpolate(
                    c.detach(),
                    size=(H // ps, W // ps),
                    mode="bilinear",
                    align_corners=False,
                )
                r = self._run[str(ps)](
                    f_A=rows(ps, va, ia),
                    f_B=rows(ps, vb, ib),
                    prev_warp=w,
                    prev_confidence=c,
                    scale_factor=sf,
                )
                # a CUDA-graph replay's outputs are overwritten by the next replay:
                # each is read (interpolated, or into the field) before it
                w, c = r["warp"], r["confidence"]
            if hr_strides_s:
                fa_hr, fb_hr = hr.batch(va, vb)
                for ps in hr_strides_s:
                    if ps == 4:
                        c = c.clone()
                        c[..., 1:] = 0.0
                    w = bhwc_interpolate(
                        w.detach(),
                        size=(Hh // ps, Wh // ps),
                        mode="bilinear",
                        align_corners=False,
                    )
                    c = bhwc_interpolate(
                        c.detach(),
                        size=(Hh // ps, Wh // ps),
                        mode="bilinear",
                        align_corners=False,
                    )
                    r = self._run[str(ps)](
                        f_A=_rows([f[ps] for f in fa_hr]),
                        f_B=_rows([f[ps] for f in fb_hr]),
                        prev_warp=w,
                        prev_confidence=c,
                        scale_factor=sf_hr,
                    )
                    w, c = r["warp"], r["confidence"]
                del fa_hr, fb_hr
            w, c = w[:n_real], c[:n_real]
            fld = torch.cat([w.float(), c[..., :1].float()], -1).permute(0, 3, 1, 2)
            if full_matches is not None and perm is not None:
                at_full = perm[s0 : s0 + n_real]
                full_matches.warp[at_full] = w.float().to(full_matches.warp.device)
                full_matches.certainty[at_full] = (
                    c[..., :1].float().sigmoid().to(full_matches.certainty.device)
                )
            elif full_matches is not None:
                batch = slice(s0, s0 + n_real)
                # stream-ordered: a pinned host target takes them without a wait
                full_matches.warp[batch].copy_(w, non_blocking=True)
                full_matches.certainty[batch].copy_(
                    c[..., :1].float().sigmoid(), non_blocking=True
                )
            # the finest field read at the store's cell centres
            if tuple(fld.shape[-2:]) != (Hs, Ws):
                fld = F.interpolate(
                    fld,
                    size=(Hs, Ws),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
            fld = fld.permute(0, 2, 3, 1)
            probability = fld[..., 2:3].sigmoid()
            del r, w, c, ia, ib
            yield s0, fld, probability
            del fld, probability

    @torch.inference_mode()
    def refine(
        self,
        features,
        canvas_hw,
        edges,
        coarse,
        *,
        stride,
        chunk=1,
        store_hw=None,
        store_transform=None,
        device=None,
        out=None,
        full_matches: Matches | None = None,
        hr_images=None,
        hr_hw=None,
        hr_strides=(),
        hr_feature_cache: int = 32,
    ) -> Matches:
        """Refine all edges onto store_hw (default canvas / stride), `chunk` edges at a
        time. `store_transform(field, probability, warp, certainty)`, where given,
        writes each batch's rows of the output in place of the plain copy. `device`: the
        cascade's, where the coarse matches are held on the host. `out`: the fp32 warp
        [E, h, w, 2] and certainty [E, h, w, 1] the matches are written to, which may
        be in host memory, else new ones beside the coarse matches. They may be the
        coarse matches themselves: each edge's coarse row is read once, in its batch,
        before its refined row is written. With `greedy_order` the edges run in
        `_cache_order`, each batch's rows stored at their edges."""
        H, W = canvas_hw
        order = None
        if self.greedy_order:
            # the last batch, short unless padded, keeps its edges, so that each edge
            # runs in a batch of the rows it has in edge order
            n = len(edges) - (0 if self._pad else len(edges) % chunk)
            order = torch.cat(
                [_cache_order(edges[:n].cpu()), torch.arange(n, len(edges))]
            )
        shape = (len(edges), *(store_hw or (H // stride, W // stride)))
        if out is None:
            out_w = coarse.warp.new_empty((*shape, 2), dtype=torch.float32)
            out_c = coarse.certainty.new_empty((*shape, 1), dtype=torch.float32)
        else:
            out_w, out_c = out
            if out_w.shape != (*shape, 2) or out_c.shape != (*shape, 1):
                raise ValueError(f"out {out_w.shape}, {out_c.shape} for {shape}")
        dst = None if order is None else order.to(out_w.device)
        for start, field, probability in self._refine_batches(
            features,
            canvas_hw,
            edges,
            coarse,
            stride=stride,
            chunk=chunk,
            store_hw=store_hw,
            device=device,
            hr_images=hr_images,
            hr_hw=hr_hw,
            hr_strides=hr_strides,
            hr_feature_cache=hr_feature_cache,
            full_matches=full_matches,
            perm=order,
        ):
            end = start + len(field)
            ow, oc = out_w[start:end], out_c[start:end]
            if ow.device != field.device or order is not None:
                # written on the cascade's device, then copied: the same bytes
                ow = torch.empty(ow.shape, dtype=ow.dtype, device=field.device)
                oc = torch.empty(oc.shape, dtype=oc.dtype, device=field.device)
            if store_transform is None:
                ow[:] = field[..., :2]
                oc[:] = probability
            else:
                store_transform(field, probability, ow, oc)
            if dst is not None:  # the batch's rows to their edges
                out_w.index_copy_(0, dst[start:end], ow.to(out_w.device))
                out_c.index_copy_(0, dst[start:end], oc.to(out_c.device))
            elif ow.device != out_w.device:
                out_w[start:end], out_c[start:end] = ow, oc
        run_on = coarse.warp.device if device is None else torch.device(device)
        if (
            full_matches is not None
            and run_on.type == "cuda"
            and not all(t.is_cuda for t in (full_matches.warp, full_matches.certainty))
        ):
            # the batches' copies to the host run on this device's stream: they end
            # before the host matches go out
            torch.cuda.current_stream(run_on).synchronize()
        return Matches(out_w, out_c, "probability")


def refiner_state(path: str | Path, *, verify: bool = False) -> dict:
    """{"refiners", "refiner_features"} from the
    RoMa-Omega release (`romaomega.pth`, whose keys carry the training wrapper's
    `module.` prefix)."""
    check_file(path, sha256=verify)
    st = torch.load(path, map_location="cpu", weights_only=True)
    pre = {
        "refiners": "module.refiners.",
        "refiner_features": "module.refiner_features.",
    }
    out = {
        name: {k[len(p) :]: v for k, v in st.items() if k.startswith(p)}
        for name, p in pre.items()
    }
    if not all(out.values()):
        raise ValueError(
            f"{path}: expected the RoMa-Omega release (no {list(pre.values())})"
        )
    return out


def load_refiner(
    weights: str | Path,
    *,
    strides=(4, 2, 1),
    anchor: int = 512,
    compile_mode: str | None = None,
    device: str = "cuda",
    verify: bool = False,
    project_views: bool = False,
    greedy_order: bool = False,
) -> RefinerCascade:
    """The refiner cascade for `strides` (coarsest first) on `device`, compiled with
    `compile_mode` (None: eager; the paper rows: "max-autotune"). `project_views` and
    `greedy_order`: `RefinerCascade`'s options for a large scene."""
    r = RefinerCascade(
        refiner_state(weights, verify=verify),
        strides=strides,
        anchor=anchor,
        project_views=project_views,
        greedy_order=greedy_order,
    ).to(device)
    return r.compile_refiners(compile_mode)
