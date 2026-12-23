# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A kernel's declared dynamic shared tail, independent of its class and layout.

The declaration travels in the carving instruction into PTX, including disk hits.
Triton's own dynamic allocation precedes the 16-byte-aligned pool. All addresses
in one kernel refer to that same pool; independent users carve disjoint offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

MARK = "dsolve dynamic shared pool: "
_PATTERN = re.compile(re.escape(MARK) + r"(\d+)")


@dataclass(frozen=True)
class SharedPool:
    """Declare `nbytes` and form its shared byte address in a generated kernel."""

    nbytes: int

    def __post_init__(self):
        if type(self.nbytes) is not int or self.nbytes <= 0 or self.nbytes % 16:
            raise ValueError("shared pool: a positive multiple of 16 bytes")

    def address(self, language="tl"):
        asm = (
            "{ // " + MARK + str(self.nbytes) + "\n"
            ".reg .u32 n,base; mov.u32 n,%dynamic_smem_size; "
            "mov.u32 base,global_smem; add.u32 base,base,n; "
            f"sub.u32 $0,base,{self.nbytes}; }}"
        )
        return (
            f'{language}.inline_asm_elementwise({asm!r}, "=r", [], '
            f"dtype={language}.int32, is_pure=False, pack=1)"
        )


def pool_bytes(ptx):
    sizes = {int(n) for n in _PATTERN.findall(ptx)}
    if len(sizes) > 1:
        raise ValueError(f"shared pool: conflicting declarations {sorted(sizes)}")
    return SharedPool(next(iter(sizes))).nbytes if sizes else 0


def shared_bytes(binary):
    """The launch's dynamic bytes, without loading the binary or changing metadata."""
    shared = binary.metadata.shared
    if hasattr(binary, "_dmap_pool_prepared"):
        return shared
    extra = pool_bytes(binary.asm["ptx"])
    return ((shared + 15) // 16) * 16 + extra if extra else shared


def preserves_occupancy(before, after):
    """Keep positive CTA residency and avoid extra spills in every specialization."""
    return bool(before) and all(
        a.ctas_per_sm == b.ctas_per_sm > 0 and b.spills <= a.spills
        for a, b in zip(before, after, strict=True)
    )


def resource_variant(
    before, build, measure, name, declared=False, *, accept=preserves_occupancy
):
    """An inferred form may keep its original; a failed declared hint is refused."""
    from triton.runtime.errors import OutOfResources

    from dsolve.errors import Refused, refuse_setting

    reason = "compiled CTAs per SM must stay unchanged, with no extra spills"
    try:
        candidate = build()
        if accept(before, measure(candidate)):
            return candidate
    except Refused as exc:
        if not isinstance(exc.__cause__, OutOfResources) and not (
            name == "schur.row_banks"
            and all(r.where == "row_reuse_only" for r in exc.refusals)
        ):
            raise
        reason = (
            "compiled shared resource check: " + str(exc.__cause__)
            if isinstance(exc.__cause__, OutOfResources)
            else "; ".join(r.reason for r in exc.refusals)
        )
    if declared:
        raise refuse_setting(name, "True", reason, "drop the hint")
    return None
