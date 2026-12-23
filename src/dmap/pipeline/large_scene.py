# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Where a large photo set's matches and features are held.

The lean memory mode computes the refiner's view features
as the batches need them, in a device cache, and holds the matches in pinned host
memory where the device has no room for them. The same steps then run batch by batch on
the device: bytes move, no value changes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace

import torch

from dmap.ba import front_end_inputs, front_end_rows, warm_start

from .frontend import Matches

log = logging.getLogger(__name__)

#: the device bytes the refiner's batches take beside its feature cache
FEATURE_CACHE_HEADROOM_BYTES = 8 << 30
#: the decode's reserve beside its local-field slots, `local_slots.RESERVE_BYTES` (a
#: test pins them equal: the pipeline does not import the model package)
DECODE_RESERVE_BYTES = 2 << 30
MATCH_BYTES = 12  # a cell's fp32 warp (2) and certainty (1)


def device_free_bytes(device) -> int | None:
    """What `device`'s allocator can still hand out: the driver's free bytes and the
    caching allocator's unused reserve. None off CUDA."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device)
    share = torch.cuda.get_per_process_memory_fraction(device.index)
    return max(
        0, min(available, int(total * share)) - torch.cuda.memory_allocated(device)
    )


def cache_plan_bytes(budget: int, device) -> int:
    """`budget` capped by the device's total memory: what the choice of one view or a
    block of views at a time compares with (`RefinerCascade.feature_cache`,
    `local_slots.decode_slotted`), set by the preset and the card, never by the free
    memory of the moment, so the values do not depend on where the matches are held."""
    total = device_total_bytes(device)
    return budget if total is None else min(budget, total)


def device_total_bytes(device) -> int | None:
    """The device's memory in bytes, None off CUDA."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    return int(torch.cuda.get_device_properties(device).total_memory)


def feature_cache_budget(budget: int, device, out_bytes: int) -> int:
    """`budget` within the device's room at the refiner's start: its free bytes less the
    refined matches `refine` then allocates there (`out_bytes`) and the headroom, at
    least 0 (the cache then keeps the batch's own features only). The features are the
    same values at any budget that holds every view's, and below it move in the last
    bits (`RefinerCascade.feature_cache`)."""
    free = device_free_bytes(device)
    if free is None:
        return budget
    return max(0, min(budget, free - out_bytes - FEATURE_CACHE_HEADROOM_BYTES))


def decode_least_bytes(matcher, fine_shape) -> int:
    """The device bytes kept for the decode beside its outputs, for a view cache whose
    fine field is `fine_shape` [N, Hf, Wf, C]: the slots of a pair's two sets of
    LOCAL_GROUP views (the fine field in fp16, the local field in fp32), the local
    head's working set on one and DECODE_RESERVE_BYTES (`local_slots.slot_count`). A
    decode that cannot hold every view takes one view a slot and needs less."""
    (N, Hf, Wf), size = fine_shape[:3], matcher.LOCAL_GROUP
    n = min(size, N)
    per = math.prod(matcher.local_shape(Hf, Wf)) * 4 + math.prod(fine_shape[1:]) * 2
    pair = min(2, -(-N // size)) * n * per
    return pair + matcher.local_peak_bytes(n, Hf, Wf) + DECODE_RESERVE_BYTES


def _pin(shape, dtype=torch.float32) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, pin_memory=True)


def decode_room(matcher, cache, n_edges: int, device):
    """The pinned host room for the decode's coarse warp [n_edges, Hf, Wf, 2] and logit
    (.., 1), fp32, when the CUDA `device`'s free bytes cannot take them beside the
    decode's least work (`decode_least_bytes`). None otherwise, and when the host cannot
    pin them (the decode then writes on the device). The decode writes the same bits on
    any device. A matcher without the slots' sizes (the protocol's alone) takes none."""
    free = device_free_bytes(device)
    if free is None or not hasattr(matcher, "local_peak_bytes"):
        return None
    fine = tuple(cache.fine.shape)
    out_bytes = n_edges * fine[1] * fine[2] * MATCH_BYTES
    least = decode_least_bytes(matcher, fine)
    if free >= out_bytes + least:
        return None
    try:
        room = tuple(_pin((n_edges, *fine[1:3], k)) for k in (2, 1))
    except RuntimeError as error:
        log.warning("no pinned host memory for the coarse matches: %s", error)
        return None
    log.info(
        "the coarse matches to pinned host memory: %.2f GiB free, %.2f GiB of them "
        "and %.2f GiB of the decode's least work",
        *(b / 2**30 for b in (free, out_bytes, least)),
    )
    return room


def keep_rows(matches: Matches, kept) -> Matches:
    """The rows `kept` (ascending) of `matches`: copies on the device, and in host
    memory the rows moved to the front in place, which holds one copy."""
    w, c = matches.warp, matches.certainty
    if w.device.type != "cpu":
        at = torch.as_tensor(kept, device=w.device)
        return replace(matches, warp=w[at], certainty=c[at])
    n = len(kept)
    for a in range(0, n, 256):  # kept[t] >= t: no read after its overwrite
        at = torch.as_tensor(kept[a : a + 256])
        w[a : a + len(at)], c[a : a + len(at)] = w[at], c[at]
    return replace(matches, warp=w[:n], certainty=c[:n])


def matches_to_host(free: int | None, out_bytes: int, cache_bytes: int) -> bool:
    """Whether the coarse matches go to pinned host memory before the refinement, the
    refined ones then landing there too: when the device's free bytes at its start (the
    coarse matches already held) cannot take the refined matches (`out_bytes`), the
    feature cache asked for and its headroom. Never off CUDA (None)."""
    room = out_bytes + cache_bytes + FEATURE_CACHE_HEADROOM_BYTES
    return free is not None and free < room


def pinned_matches(coarse: Matches, shape):
    """`coarse` copied to pinned host memory, and the pinned fp32 room for the refined
    warp (`shape` + (2,)) and certainty (+ (1,)). None when the host cannot pin them.
    The room is the coarse matches' own when their grid is the store's: the refinement
    reads each edge's coarse row once, in its batch, before it writes the edge's refined
    row, so the host holds one copy. Coarse matches already pinned are not copied."""
    try:
        w, c = (
            t if t.is_pinned() else _pin(t.shape, t.dtype)
            for t in (coarse.warp, coarse.certainty)
        )
        same = (tuple(w.shape), tuple(c.shape)) == ((*shape, 2), (*shape, 1))
        if same and w.dtype == c.dtype == torch.float32:
            out = (w, c)
        else:
            out = tuple(_pin((*shape, k)) for k in (2, 1))
    except RuntimeError as error:
        log.warning("no pinned host memory for the matches: %s", error)
        return None
    for a, b in ((w, coarse.warp), (c, coarse.certainty)):
        if a is not b:
            a.copy_(b)
    return replace(coarse, warp=w, certainty=c), out


def refine_room(coarse: Matches, shape, device, cache_bytes: int):
    """(`coarse`, the refined matches' room or None) for a refinement onto `shape`
    (edges, h, w) with a feature cache of `cache_bytes`: both in pinned host memory
    where `matches_to_host` says so or the coarse matches are there already, else as
    they are (the refined matches then beside them)."""
    on_host = coarse.warp.device.type != torch.device(device).type
    out_bytes = math.prod(shape) * MATCH_BYTES
    if not on_host and not matches_to_host(
        device_free_bytes(device), out_bytes, cache_bytes
    ):
        return coarse, None
    return pinned_matches(coarse, shape) or (coarse, None)


def stream_adjustment(output, device, cell_bytes=96) -> bool:
    """Estimate the extra device space for a resident pilot before GNC.

    The pilot cannot donate its input rows. On 650M cells the resident
    solve peaked at 63.8 GiB including 4.5 GiB of weights and 7.3 GiB of
    matches already held. Round the additional 86 bytes per cell up to
    96 and keep the same headroom as for refinement. This is a placement
    estimate only. The solver still admits its own buffers.
    """
    cells = output.certainty.numel()
    return matches_to_host(device_free_bytes(device), cells * cell_bytes, 0)


def inputs_by_view(output, ba, device, result=None):
    """The inputs and observation stream for one donated solve. The stream
    keeps the matches alone, so the caller can drop the maps before solving."""
    d = front_end_inputs(output, ba, device=device, observations=False)
    if result is not None:
        d = warm_start(d, result)
    return d, front_end_rows(output, d, ba, device=device)


def host_maps(output):
    """Keep maps needed by a later solve alongside the matches on the host."""

    def host(x):
        return x.cpu() if torch.is_tensor(x) else x

    return replace(output, depth=host(output.depth), depth_conf=host(output.depth_conf))
