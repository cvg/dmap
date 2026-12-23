# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The decode's local fields in a byte-budgeted device LRU of view slots.

The local field (`LocalHiResHead`, `up`x the fine grid) is the decode's largest per-view
state, about 9x the fine descriptors. The decode holds it only while its pairs need it:
device slots of `group` consecutive views (one head call each, the calls that computing
every view's field at once makes, so the same bits), filled as the pairs need them and
evicted least recently used, as many as the free memory holds beside the local head's
working set (its largest call) and a reserve (none padded; fewer than a pair's:
refused). Where the cache budget and the card's memory (`total_bytes`, never the free
memory, so the bits do not depend on what else the device holds) cannot hold every
view, a slot takes one view, as many as the slots of `group` views would hold (never
more device bytes): a pass then computes only the views it lacks, not their neighbours
too, and the warps move in the last bits.
Out of memory in a pass, the slots are halved, down to a pair's, and the pass runs
again. The outputs may be the caller's, on any device (`out`): a pass's rows are
computed on the card and copied out, so the decode holds on the card a pass's outputs
only, in the reserve.
The undirected pairs run in a greedy cache order, both directions of a pair from
one NN pass (`decode.decode_pairs_idx`), and the outputs come back in the edges' order.
The logits do not read the slots (`decode.overlap_logits`, in the edges' order).
"""

from __future__ import annotations

import heapq
import logging
import math
from collections import OrderedDict

import torch

from .decode import decode_pairs_idx, overlap_logits

log = logging.getLogger(__name__)

#: device bytes left free beside the slots and the local head's maps: the decode's chunk
#: temporaries, the outputs of one pass and convolution workspace
RESERVE_BYTES = 2 * 2**30
#: pairs decoded per pass at most (the outputs a pass holds before they are placed)
PASS_PAIRS = 256


def greedy_order(pairs) -> list[tuple[int, int]]:
    """The greedy cache order of the undirected pairs (a, b), a < b, each once:
    all remaining neighbours of one view together, the next view the one with the fewest
    new views minus its neighbours ready for eviction; ties prefer a resident view, then
    the lower index."""
    adj = [set() for _ in range(1 + max((max(p) for p in pairs), default=-1))]
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    seen, done, out = set(), set(), []

    def cost(v):
        ready = sum(len(adj[w]) == 1 for w in adj[v] if w in seen)
        return (len(adj[v] - seen) - ready, v not in seen, v)

    pq = [cost(v) for v in range(len(adj))]
    heapq.heapify(pq)
    while pq:
        a, b, v = heapq.heappop(pq)
        if v in done or (a, b, v) != cost(v):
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
            heapq.heappush(pq, cost(w))
    return out


class LocalSlots:
    """The local fields (fp32) and fp16 fine descriptors of the views of `fine` [N, Hf,
    Wf, D] in `n_slots` device slots of `group` views: view v is row v % group of group
    v // group, whose field `field(fine[group * g : group * (g + 1)])` [n, *local_hwd]
    is computed when the group is filled. A fill evicts the least recently used group
    that the pass does not need. With slots for every group, group g fills its own
    views' rows (N in all, none padded)."""

    def __init__(self, field, fine, group: int, local_hwd, n_slots: int):
        self.field, self.fine, self.group = field, fine, group
        self.views_a_slot = group  # the tests' name for it
        groups = -(-fine.shape[0] // group)
        self.n_slots = min(n_slots, groups)
        self.fixed = self.n_slots == groups
        rows = fine.shape[0] if self.fixed else self.n_slots * group
        self.local = fine.new_empty((rows, *local_hwd), dtype=torch.float32)
        self.f16 = fine.new_empty((rows, *fine.shape[1:]), dtype=torch.float16)
        self.lru = OrderedDict()  # group -> slot, the least recently used first
        self.fills = 0

    def resident(self, groups) -> dict[int, int]:
        """Fill what `groups` (at most n_slots) lack -> group -> its first slot row."""
        if len(groups) > self.n_slots:
            raise RuntimeError(
                f"{len(groups)} view groups at once, {self.n_slots} slots"
            )
        for g in sorted(groups):
            if g in self.lru:
                self.lru.move_to_end(g)
                continue
            if self.fixed or len(self.lru) < self.n_slots:
                s = g if self.fixed else len(self.lru)
            else:
                s = self.lru.pop(next(o for o in self.lru if o not in groups))
            v0, r0 = g * self.group, s * self.group
            part = self.fine[v0 : v0 + self.group]
            self.local[r0 : r0 + len(part)].copy_(self.field(part))
            self.f16[r0 : r0 + len(part)].copy_(part)
            self.lru[g] = s
            self.fills += 1
        return {g: self.lru[g] * self.group for g in groups}

    def passes(self, pairs):
        """`pairs` in passes whose groups fit the slots, at most PASS_PAIRS pairs each
        -> (pairs, their slot rows [P, 2]), the groups resident."""
        cur, need = [], set()
        for p in pairs:
            more = {v // self.group for v in p}
            if cur and (len(need | more) > self.n_slots or len(cur) == PASS_PAIRS):
                yield cur, self._rows(cur, need)
                cur, need = [], set()
            cur.append(p)
            need |= more
        if cur:
            yield cur, self._rows(cur, need)

    def _rows(self, pairs, groups) -> torch.Tensor:
        first, g = self.resident(groups), self.group
        return torch.tensor(
            [[first[a // g] + a % g, first[b // g] + b % g] for a, b in pairs]
        )


def _apart(a, b) -> bool:
    """Whether the strided fp32 tensors a and b share no element: on other devices, at
    addresses apart, or slices of one buffer (the same leading strides, multiples of the
    least) whose element addresses differ modulo that least stride."""
    lo = [t.data_ptr() for t in (a, b)]
    hi = [t[(-1,) * t.dim()].data_ptr() for t in (a, b)]
    if a.device != b.device or hi[0] < lo[1] or hi[1] < lo[0]:
        return True
    lead, m = a.stride()[:-1], min(a.stride()[:-1])
    if lead != b.stride()[:-1] or m < 1 or any(s % m for s in lead):
        return False
    res = [
        {(p // 4 + c * t.stride(-1)) % m for c in range(t.size(-1))}
        for p, t in zip(lo, (a, b))
    ]
    return not res[0] & res[1]


def free_bytes(dev) -> int | None:
    """The device's free memory, the caching allocator's unused bytes included; None
    off CUDA."""
    if dev.type != "cuda":
        return None
    free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev)
    return free - torch.cuda.memory_allocated(dev)


def total_bytes(dev) -> int | None:
    """The device's memory, None off CUDA: what the choice of the slots' views reads,
    never the free memory of the moment."""
    if dev.type != "cuda":
        return None
    return int(torch.cuda.get_device_properties(dev).total_memory)


def slot_count(
    fine,
    group: int,
    local_hwd,
    work: int,
    reserve=RESERVE_BYTES,
    *,
    budget=None,
    free=None,
) -> int:
    """The groups of views whose slots fit the free memory (`free(device)`, None:
    `free_bytes`) beside `work`, the local head's working set, and `reserve`: every
    group when all views fit (LocalSlots pads none). An optional cache budget limits
    the slots further, always allowing a pair of groups where the device can hold
    them."""
    free = (free_bytes if free is None else free)(fine.device)
    N, groups = fine.shape[0], -(-fine.shape[0] // group)
    per = math.prod(local_hwd) * 4 + math.prod(fine.shape[1:]) * 2  # a view's slot
    room = max(0, free - reserve - work) if free is not None else N * per
    if budget is not None:
        room = min(room, max(budget, 2 * group * per))
    return groups if room >= N * per else room // (group * per)


@torch.inference_mode()
def decode_slotted(
    matcher,
    cache,
    edges: torch.Tensor,
    chunk: int,
    n_slots=None,
    out=None,
    *,
    slot_budget=None,
):
    """The decode of `edges` [E, 2] (positions in the cache's views) from local-field
    slots (module docstring) -> (warp [E, Hf, Wf, 2], logit [E, Hf, Wf, 1], the group
    fills), `chunk` edges per overlap call and pairs per kernel call. `matcher`:
    its overlap, radius, local_scale(), LOCAL_GROUP, local_field, local_shape and
    local_peak_bytes.
    `n_slots`: groups of LOCAL_GROUP views held at once, at least a pair's (default
    `slot_count`, with one view a group where the budget and the card cannot hold
    every view, as many views as those groups hold), halved while its own
    work runs out of memory (a slot's fill, the local head's forward, a pass's decode;
    the bits do not depend on it). Copying a pass into `out` is not.
    `out`: the (warp, logit) fp32 tensors to write, sharing no element, on any device
    (pinned host memory, say), returned; default on the views' device."""
    fine, group = cache.fine, matcher.LOCAL_GROUP
    N, Hf, Wf = fine.shape[:3]
    hwd = matcher.local_shape(Hf, Wf)
    sh = [(len(edges), Hf, Wf, 2), (len(edges), Hf, Wf, 1)]
    out = out or [fine.new_empty(s, dtype=torch.float32) for s in sh]
    if any(
        o.shape != s or o.dtype != torch.float32 for o, s in zip(out, sh, strict=True)
    ):
        raise ValueError(f"decode out=: fp32 tensors of shapes {sh}")
    warp, cert = out
    if warp.numel() and not _apart(warp, cert):
        raise ValueError("decode out=: the warp and the logits share memory")
    rows = {}  # directed edge -> its rows in `edges`
    for r, e in enumerate(edges.to("cpu", torch.long).tolist()):
        rows.setdefault(tuple(e), []).append(r)
    order = greedy_order(sorted({(min(e), max(e)) for e in rows if e[0] != e[1]}))
    both = [(a, b) for a, b in order if (a, b) in rows and (b, a) in rows]
    one = [d for p in order for d in (p, p[::-1]) if d in rows and d[::-1] not in rows]
    one += [e for e in rows if e[0] == e[1]]
    if not rows:
        return warp, cert, 0
    q, k, U = cache.q, cache.k, cache.U
    overlap_logits(matcher.overlap, q, k, U, cache.grid, (Hf, Wf), edges, chunk, cert)

    def count(group, free=None):
        need = {v // group for e in rows for v in e}  # the groups the pairs read
        largest = max(min(group, N - g * group) for g in need)
        work = matcher.local_peak_bytes(largest, Hf, Wf)
        return slot_count(fine, group, hwd, work, budget=slot_budget, free=free)

    n = count(group) if n_slots is None else n_slots
    # one view a slot where the budget and the card (never the free memory: the bits
    # must not depend on it) cannot hold every view, at most the group slots' bytes
    if n_slots is None and count(group, total_bytes) * group < N:
        group, n = 1, min(count(1), group * n)
    least = max(len({a // group, b // group}) for a, b in rows)  # a pair's groups
    if n < least:  # before any slot: a pair's groups do not fit
        raise torch.OutOfMemoryError(
            f"decode: {n} slots of {group} views' fields fit, a pair needs {least}"
        )
    scale, done, fills, slots = matcher.local_scale(), [0, 0], 0, None
    n = n0 = min(n, -(-N // group))
    while True:
        placing = False
        try:
            slots = LocalSlots(matcher.local_field, fine, group, hwd, n)
            for k, (pairs, two) in enumerate(((both, True), (one, False))):
                for ps, srows in slots.passes(pairs[done[k] :]):
                    w1, w2 = decode_pairs_idx(
                        slots.f16, slots.local, srows, matcher.radius, scale, chunk, two
                    )
                    placing = True  # copying into out (another device, say)
                    for w, ds in ((w1, ps), (w2, [p[::-1] for p in ps]))[: 1 + two]:
                        dst = torch.tensor([rows[d][0] for d in ds], device=warp.device)
                        warp.index_copy_(0, dst, w.to(warp.device))
                    done[k] += len(ps)
                    placing, w1, w2, w = False, None, None, None  # the outputs freed
            break
        except torch.OutOfMemoryError:
            if n <= least or placing:
                raise
        fills += slots.fills if slots else 0
        slots, n = None, max(least, n // 2)
        if fine.is_cuda:  # after the handler, whose traceback held the pass's tensors
            torch.cuda.empty_cache()
    if n < n0:
        log.warning("decode: out of memory at %d slots, ran %d", n0, n)
    for rs in rows.values():  # an edge listed again: its first row's warp
        for r in rs[1:]:
            warp[r] = warp[rs[0]]
    return warp, cert, fills + slots.fills
