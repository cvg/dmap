# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Device bytes against the free memory and host bytes against the live host headroom,
before allocating."""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass

from dsolve.errors import Refusal, Refused

from .host_memory import host_available

#: the caching allocator's block: an allocation of b > 0 bytes takes b rounded up to it,
#: an empty one nothing
BLOCK = 512
#: its segments: blocks of at most 1 MiB in 2 MiB ones, blocks under 10 MiB in 20 MiB
#: ones, a larger block its own (rounded up to 2 MiB)
SMALL, LARGE_SEGMENT, ROUND = 2**20, 20 * 2**20, 2 * 2**20


def blocks(nbytes: int) -> int:
    """`nbytes` rounded up to the allocator's blocks."""
    return -(-int(nbytes) // BLOCK) * BLOCK


def admit_host(name: str, nbytes: int) -> None:
    """Admit `nbytes` of pageable host memory for `name` by the rule of the solver's
    own host buffers (`host_memory="cgroup"`): rounded up to allocator blocks, against
    the live MemAvailable capped by the process's cgroup v2 limits. A refusal carries
    the headroom it read as `available` (bytes), for a caller that words it in its own
    units. Unreadable accounting refuses without it."""
    need, available = blocks(nbytes), host_available()
    if need > available:
        refused = Refused(
            [
                Refusal(
                    "not_built",
                    name,
                    f"host pageable: {need}",
                    f"above the live host headroom {available}",
                    "allocate less host memory or free some",
                )
            ]
        )
        refused.available = available
        raise refused


def check_capacity(
    where: str, what: str, need: int, device, change: str, *, incremental=False
) -> None:
    """Refuse `need` bytes over the device's free memory (`_sizes.free_bytes`; measured
    again after the caching allocator's unused blocks are released when it does not fit,
    outside a capture: `internals.release_cached`) by name, before allocating.
    An incremental allocation needs new space beside all live buffers."""
    import torch

    from dsolve.compiler import sizes as _sizes  # (both here: importing `dsolve` stays torch-free)
    from dsolve.compiler.kernel.internals import release_cached

    read = _sizes.free_bytes if incremental else free_memory
    have = read(device) if need else 0
    if (
        need > have
        and torch.device(device).type == "cuda"
        and not torch.cuda.is_current_stream_capturing()
    ):
        release_cached()
        have = read(device)
    if need > have:
        asked = f"{what} ({need / 2**30:.3f} GiB) [sized buffers]"
        why = f"above the device's free memory ({have / 2**30:.3f} GiB)"
        raise Refused([Refusal("not_built", where, asked, why, change)])


@dataclass(frozen=True)
class AllocatorRounding:
    """Native allocator request rounding and maximum unsplit block capacity.

    The effective settings come from the allocator, including runtime overrides;
    environment strings alone are not evidence of its active configuration.
    Pools already declare segment capacity and are rounded to segment boundaries.
    """

    expandable: bool
    max_split: int
    max_non_split: int
    divisions: tuple
    large_segment: int = LARGE_SEGMENT

    @classmethod
    def current(cls, device):
        import torch

        if (
            device is None
            or torch.device(device).type != "cuda"
            or not torch.cuda.is_available()
        ):
            return None
        if torch.cuda.memory.get_allocator_backend() != "native":
            raise ValueError(
                "buffer capacity requires the native allocator's block policy"
            )
        config = torch.cuda.memory._snapshot()["allocator_settings"]
        settings = torch._C._accelerator_getAllocatorSettings()

        def mib(key, default):
            match = re.search(r"(?:^|,)\s*" + key + r":\s*(\d+)", settings)
            return int(match[1]) * SMALL if match else default

        # PyTorch's snapshot exposes effective split/division/expandable settings.
        # Its native settings string supplies options omitted from the snapshot.
        # Segment constants are the native policy's defaults, overridden here.
        large = mib("large_segment_size_mb", LARGE_SEGMENT)
        split = config["max_split_size"]
        divisions = config["roundup_power2_divisions"]
        return cls(
            config["expandable_segments"],
            split if split >= 0 else float("inf"),
            mib("max_non_split_rounding_mb", large),
            tuple(divisions.values())
            if isinstance(divisions, dict)
            else tuple(divisions),
            large,
        )

    def rounded(self, nbytes):
        nbytes = int(nbytes)
        if not nbytes:
            return 0
        power = 1 << (nbytes.bit_length() - 1)
        index = min(max(power.bit_length() - 21, 0), len(self.divisions) - 1)
        divisions = self.divisions[index] if self.divisions else 0
        if divisions and nbytes > BLOCK * divisions:
            step = max(power // divisions, BLOCK)
            return -(-nbytes // step) * step
        return blocks(nbytes)

    def capacity(self, nbytes, *, pool=False):
        if pool:
            return -(-int(nbytes) // ROUND) * ROUND
        size = self.rounded(nbytes)
        if not size or self.expandable or size <= SMALL:
            return size
        return size + (SMALL if size < self.max_split else self.max_non_split)


# The enclosing preparation supplies its live allocations, including those of
# earlier trials. A nested preparation admits its own declaration independently.
ADMISSION_CREDIT = ContextVar("admission_credit", default=None)


def free_memory(device) -> int:
    """The device's free bytes as admission reads them (`_sizes.free_bytes`): the
    storage ladder's budgets are shares of it (`plan.select.budgets`)."""
    from dsolve.compiler.sizes import free_bytes

    credit = ADMISSION_CREDIT.get()
    return free_bytes(device) + (credit(device) if credit else 0)


def capacity(refusals) -> bool:
    """Whether `refusals` were made by the device's memory (`_sizes.capacity`): the
    storage ladder takes its next step on these only."""
    from dsolve.compiler.sizes import capacity as by_memory

    return by_memory(refusals)


__all__ = ["BLOCK", "AllocatorRounding", "admit_host", "blocks", "check_capacity"]
