# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A landmark's pivot: the Cholesky factor L of its damped d x d block, generic over
the landmark's tangent d, as expressions (`dsolve.expr`) a kernel inlines.

A block and its factor are packed lower triangles, row-major: (i, j), j <= i, at
`at(i, j)`; `rows(d)` entries. The factor's diagonal is held as reciprocals, so a
solve multiplies and never divides. At d = 1 the factor is the one reciprocal square
root 1 / sqrt(a), and a solve one product.

    factor(a) -> (L, pivots)   column by column: pivots[j] = a_jj - sum_k l_jk ** 2,
                               L[j, j] = 1 / sqrt(pivots[j]), L[i, j] = (a_ij - sum_k
                               l_ik l_jk) / l_jj. The block is positive definite
                               where every pivot is positive.
    solve_l(L, b)              L^-1 b
    solve_lt(L, b)             L^-T b

The operations are emitted in one fixed order (sums left to right), which a kernel's
text and its rounding depend on.
"""

from __future__ import annotations

from math import isqrt

from dsolve.expr import sqrt


def rows(d: int) -> int:
    """The entries of a packed d x d lower triangle."""
    return d * (d + 1) // 2


def at(i: int, j: int) -> int:
    """The packed position of the entry (i, j), j <= i."""
    return i * (i + 1) // 2 + j


def tangent(packed: int) -> int:
    """The d whose packed triangle has `packed` entries; any other count raises."""
    d = (isqrt(8 * packed + 1) - 1) // 2
    if packed < 1 or rows(d) != packed:
        raise ValueError(f"{packed} entries are no packed lower triangle")
    return d


def factor(a: list) -> tuple:
    """(L, pivots) of the packed block `a` (module docstring)."""
    d = tangent(len(a))
    L, pivots = [None] * len(a), []
    for j in range(d):
        p = a[at(j, j)]
        for k in range(j):
            p = p - L[at(j, k)] * L[at(j, k)]
        pivots.append(p)
        L[at(j, j)] = 1.0 / sqrt(p)
        for i in range(j + 1, d):
            s = a[at(i, j)]
            for k in range(j):
                s = s - L[at(i, k)] * L[at(j, k)]
            L[at(i, j)] = s * L[at(j, j)]
    return L, pivots


def solve_l(L: list, b: list) -> list:
    """L^-1 b: `L` a packed factor (its diagonal reciprocal), `b` its d rows."""
    if tangent(len(L)) != len(b):
        raise ValueError(f"a factor of {len(L)} entries solves no {len(b)} rows")
    z = []
    for i, s in enumerate(b):
        for k in range(i):
            s = s - L[at(i, k)] * z[k]
        z.append(s * L[at(i, i)])
    return z


def solve_lt(L: list, b: list) -> list:
    """L^-T b."""
    d = len(b)
    if tangent(len(L)) != d:
        raise ValueError(f"a factor of {len(L)} entries solves no {d} rows")
    v = [None] * d
    for i in reversed(range(d)):
        s = b[i]
        for k in range(i + 1, d):
            s = s - L[at(k, i)] * v[k]
        v[i] = s * L[at(i, i)]
    return v


__all__ = ["at", "factor", "rows", "solve_l", "solve_lt", "tangent"]
