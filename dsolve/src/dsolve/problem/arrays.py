# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Supported structural array contract for compiler and runtime consumers.

Only is_array/dtype_kind identify values; shape accepts host schema records without
claiming they are arrays; describe uses repr for non-arrays. host explicitly moves
index tensors to CPU. structure reads values only when contents=True. frozen owns
host facts, runs describes consecutive host indices, and overlay merges data
replacements without changing the Problem. These semantics are shared by complete
Problems and prepared schemas, including validation and error diagnostics.

Cross-package consumers import here so the problem package can change its private
array implementation without changing that contract. Re-exports deliberately keep
one implementation; this is an internal supported boundary, not a second API or a
new array protocol.
"""

from __future__ import annotations

from . import _arrays
from ._arrays import (
    describe,
    dtype_kind,
    frozen,
    host,
    is_array,
    immutable,
    metadata,
    runs,
    shape,
    structure,
)

__all__ = [
    "describe",
    "dtype_kind",
    "frozen",
    "host",
    "is_array",
    "immutable",
    "metadata",
    "runs",
    "run_storage",
    "shape",
    "structure",
]


def run_storage(x):
    """Reuse complete immutable int64 bytes, without retaining the caller header.
    Mutable or reinterpreted inputs return None to select copying and scanning."""
    hit = _arrays._HELD.get((id(x), "runs"))
    if hit is None:
        return None
    reference, description, _ = hit
    if reference() is not x or description != metadata(x):
        return None
    if not immutable(x) or str(x.dtype) != "int64" or x.strides != (8,):
        return None
    base = x
    while hasattr(base, "base"):
        base = base.base
    return base if len(base) == x.nbytes else None
