# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Array facts the problem layer reads without importing a tensor library.

A problem's arrays may be NumPy arrays or torch tensors (on any device). Validation
reads shapes and dtype names from either; index arrays are copied to the host as NumPy
for range checks (they are small next to the data).
"""

from __future__ import annotations

import hashlib
import weakref

import numpy as np


def is_array(x) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype")


def shape(x) -> tuple:
    return tuple(int(n) for n in x.shape)


def dtype_kind(x) -> str:
    """'int', 'float', 'bool' or 'other' from the dtype's name (numpy and torch spell
    them alike)."""
    name = str(x.dtype).removeprefix("torch.")
    if name == "bool":
        return "bool"
    if name.startswith(("int", "uint")):
        return "int"
    if name.startswith(("float", "bfloat")):
        return "float"
    return "other"


def host(x) -> np.ndarray:
    """A NumPy copy of an index array (a torch tensor is detached and moved to the
    CPU)."""
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def describe(x) -> str:
    return (
        f"{type(x).__name__} {shape(x)} {str(x.dtype).removeprefix('torch.')}"
        if is_array(x)
        else repr(x)
    )


def frozen(x, *, own_metadata=False, lengths=None):
    """Immutable host storage; optionally own the ndarray metadata without a copy."""
    if lengths is not None:
        # Producer runs. Own the expanded values and their canonical facts together.
        v, n = np.asarray(x), np.asarray(lengths)
        if (
            v.ndim != 1
            or v.shape != n.shape
            or any(a.dtype.kind not in "iu" for a in (v, n))
            or any(a.size and int(a.max()) >= 2**63 for a in (v, n))
            or (n < 0).any()
            or sum(map(int, n)) >= 2**60
        ):
            raise ValueError("runs require int64 values and nonnegative lengths")
        keep = n > 0
        cut, values, _ = runs(v[keep].astype(np.int64))
        counts = np.add.reduceat(n[keep].astype(np.int64), cut)
        table = frozen(np.repeat(values, counts))
        facts = np.cumsum(counts) - counts, values, counts
        _held(table, "runs", lambda _: tuple(a.tobytes() for a in facts))
        return table
    if x is None:
        return x
    if immutable(x):
        if not own_metadata:
            return x
        view = x.view()
        for what in ("runs", "sha256", "sha256 runs"):
            hit = _HELD.get((id(x), what))
            if hit is not None and hit[0]() is x and hit[1] == metadata(x):
                _held(view, what, lambda _: hit[2])
        return view
    array = np.ascontiguousarray(host(x))
    if array.dtype.hasobject:
        raise TypeError("structural arrays must contain plain numeric values")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(shape(x))


def immutable(x) -> bool:
    """Whether an array is backed by immutable bytes, including a sliced view.

    A read-only view of writable storage is not immutable: its owner can still
    change it. Only bytes-backed arrays may be reused without copying.
    """
    if not isinstance(x, np.ndarray) or x.flags.writeable:
        return False
    base = x
    while isinstance(base, np.ndarray):
        base = base.base
    return isinstance(base, bytes)


def metadata(x):
    """The ndarray interpretation, independent of its immutable backing bytes."""
    return x.shape, x.strides, str(x.dtype), x.__array_interface__["data"][0]


# (id, what) -> (weak reference, metadata, computed fact)
_HELD: dict = {}


def _held(x, what: str, make):
    """make(x), computed once only when the storage cannot become writable."""
    held = immutable(x)
    hit = _HELD.get((id(x), what)) if held else None
    if hit is not None and hit[0]() is x and hit[1] == metadata(x):
        return hit[2]
    value = make(x)
    if held:
        key = (id(x), what)
        _HELD[key] = (
            weakref.ref(x, lambda _, k=key: _HELD.pop(k, None)),
            metadata(x),
            value,
        )
    return value


def structure(x, *, contents=False):
    """Array shape and dtype, plus contents for topology (`contents="runs"`: a host
    table the routes read as its `runs`); numerical data values are updateable."""
    if x is None:
        return None
    by_runs = contents == "runs" or (dtype_kind(x) == "int" and len(shape(x)) == 1)
    digest = _contents(x, by_runs) if contents else None
    return (shape(x), str(x.dtype), digest)


def _contents(x, by_runs=False) -> str:
    """sha256 of the dtype, the shape and the bytes, read in place -- `by_runs`: a 1-D
    integer table's `runs` for its bytes (the same equality: a table is its runs)."""

    def make(x):
        h = hashlib.sha256(repr((str(x.dtype), shape(x))).encode())
        if by_runs and dtype_kind(x) == "int" and len(shape(x)) == 1:
            for a in runs(x):
                h.update(a.tobytes())
        else:
            h.update(np.ascontiguousarray(host(x)).reshape(-1).view(np.uint8))
        return h.hexdigest()

    return _held(x, "sha256 runs" if by_runs else "sha256", make)


def runs(x) -> tuple:
    """(start, value, length) int64, read-only: a 1-D table's runs of equal entries (a
    Star's landmark hosts: a run per host, usually)."""

    def make(x):
        h = host(x).reshape(-1)
        cut = np.flatnonzero(h[1:] != h[:-1]) + 1
        start = np.r_[0, cut] if h.size else cut
        out = start, h[start].astype(np.int64), np.diff(np.r_[start, h.size])
        return tuple(a.astype(np.int64, copy=False).tobytes() for a in out)

    # Cache bytes only: callers own the metadata of every fact, without copying data.
    return tuple(np.frombuffer(a, dtype=np.int64) for a in _held(x, "runs", make))
