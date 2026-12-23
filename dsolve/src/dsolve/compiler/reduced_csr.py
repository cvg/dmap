# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The reduced system in block-CSR storage: the lower triangle of a fixed symbolic
pattern, for systems whose dense (n, n) does not fit.

    Pattern.of(families, width, key)
        the pattern on the host, from each block's width and the lower block entries:
        the lower block triangle expanded once to a scalar lower CSR
    LowerCSR(rowptr, col, values)
        a symmetric matrix by its lower triangle (the linear solve's input)

The upper triangle is the lower's mirror and is never stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from ..errors import Refusal, Refused

#: the pattern's host construction makes its scalar entries about this many at a time
CHUNK = 2**22
#: the scalar CSR addresses its entries in int32 (the sparse solvers' index type)
INT32 = 2**31


@dataclass(frozen=True, eq=False)
class Pattern:
    """The reduced system's symbolic pattern on the host (module docstring): `families`
    the retained families (names) in column order, `n` the columns; per block `start`
    (its first column) and `width`; the lower block entries `key` (row x blocks +
    column, ascending: each block row's columns ascending, its diagonal last) with
    `pre`, a block's first entry within its scalar rows (the widths of the row's blocks
    before it); the scalar lower CSR `rowptr` (n + 1,) and `col` (nnz,) (int32: each
    row's columns ascending, its diagonal last). int64 otherwise."""

    families: tuple
    n: int
    start: np.ndarray
    width: np.ndarray
    key: np.ndarray
    pre: np.ndarray
    rowptr: np.ndarray
    col: np.ndarray

    def __post_init__(self):
        for name in ("start", "width", "key", "pre", "rowptr", "col"):
            array = getattr(self, name)
            array.setflags(write=False)
            object.__setattr__(self, name, array.view())

    @classmethod
    def of(cls, families: tuple, width: np.ndarray, key: np.ndarray) -> Pattern:
        """The pattern of the blocks `width` and their lower entries `key`."""
        start, scalar = np.cumsum(width) - width, _expand(key, width, len(width))
        return cls(families, int(width.sum()), start, width, key, *scalar)

    @property
    def nnz(self) -> int:
        return len(self.col)


def _expand(key: np.ndarray, width: np.ndarray, nb: int) -> tuple:
    """(pre, rowptr, col) of the lower block entries `key` over blocks of `width`
    (`Pattern`): a scalar row of block i at its component a holds the columns of i's
    off-diagonal blocks, then i's own columns up to a."""
    bi, bj = key // nb, key % nb
    start, w = np.cumsum(width) - width, width[bj]
    cw = np.cumsum(w) - w
    pre = cw - cw[np.searchsorted(bi, np.arange(nb))][bi]
    diag = (
        np.r_[np.searchsorted(bi, np.arange(1, nb)), len(key)].astype(np.int64) - 1
        if nb
        else np.zeros(0, np.int64)
    )
    within = np.arange(int(width.sum())) - np.repeat(start, width)
    length = np.repeat(pre[diag], width) + within + 1
    nnz = int(length.sum())
    if nnz >= INT32:
        raise Refused(
            [
                Refusal(
                    "not_built",
                    "block-CSR pattern",
                    f"{nnz} lower entries over {len(within)} columns",
                    "the scalar CSR addresses its entries in int32",
                    "fewer coupled columns",
                )
            ]
        )
    rowptr, col = (
        np.r_[0, np.cumsum(length)].astype(np.int32),
        np.empty(nnz, dtype=np.int32),
    )
    # One integer per block shape. Each width is bounded by the scalar
    # entry count, which fits in 31 bits, leaving room for the diagonal bit.
    base = int(width.max(initial=0)) + 1
    shape = 2 * (width[bi].astype(np.int64, copy=False) * base + w) + (bi == bj)
    for code in np.unique(shape):
        wr, wc = divmod(int(code) // 2, base)
        d = code % 2
        e_all = np.flatnonzero(shape == code)
        a, c = (
            np.tril_indices(wr)
            if d
            else (np.repeat(np.arange(wr), wc), np.tile(np.arange(wc), wr))
        )
        for s in range(0, len(e_all), max(1, CHUNK // len(a))):
            e = e_all[s : s + max(1, CHUNK // len(a))]
            col[rowptr[start[bi[e]][:, None] + a] + pre[e][:, None] + c] = (
                start[bj[e]][:, None] + c
            )
    return pre, rowptr, col


class LowerCSR(NamedTuple):
    """A symmetric matrix by its lower triangle, scalar CSR: `rowptr` (n + 1,) int32,
    `col` (nnz,) int32 (each row's columns ascending, its diagonal last), `values`
    (nnz,)."""

    rowptr: torch.Tensor
    col: torch.Tensor
    values: torch.Tensor

    @property
    def n(self) -> int:
        return self.rowptr.numel() - 1


__all__ = ["LowerCSR", "Pattern"]
