# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The free memory of a device."""

from __future__ import annotations

import torch


def free_bytes(device) -> int:
    """CPU host headroom, or CUDA free memory capped by the allocator limit when one is
    set (`torch.cuda.set_per_process_memory_fraction`: that share of the total, less
    what the caching allocator reserves)."""
    d = torch.device(device)
    if d.type == "cpu":
        from .host_memory import host_available

        return host_available()
    free, total = torch.cuda.mem_get_info(device)
    d = torch.device("cuda", torch.cuda.current_device()) if d.index is None else d
    share = torch.cuda.get_per_process_memory_fraction(d)
    if share < 1:
        free = min(free, int(share * total) - torch.cuda.memory_reserved(d))
    return max(0, int(free))


#: the words of a capacity refusal (`buffers.check_capacity`'s reason, an allocation the
#: device refused, the storage ladder's own): a smaller storage may pass it, where a
#: limit (an int32 extent, 2^31 table entries, an unbuilt choice) stays whatever the
#: storage
CAPACITY = ("the device's free memory", "device memory", "the storage ladder")


def capacity(refusals) -> bool:
    """Whether one of `refusals` is by capacity (`CAPACITY`)."""
    return any(c in f"{r.where} {r.reason}" for r in refusals for c in CAPACITY)


__all__ = ["CAPACITY", "capacity", "free_bytes"]
