# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The adjoint relation of a factor's direct columns: which input's columns the composed
fold recovers from another's at a range's end instead of forming them in its Gram.

`certify(factor, source, basis)` proves, at plan time and on the factor's trace, that
the rows read the source input's step only as the basis input's step reads them through
a coefficient A:

    d rows / d step(source) = d rows / d step(basis) A

Two forms are recognized, and nothing else (no declaration admits a third):

- a relative pose: the rows read both inputs' values only through
  `relative_pose(source, basis)` (the cut, `support.relative`'s check), and the pose
  manifold supplies A over that cut (`adjoint`). The cut's rotation is substituted by
  the rational rotation of a free quaternion, so the identity is checked on SO(3) and
  holds nowhere else (a mis-sided chart, a transposed coefficient fail it).
- a constant map between two Euclidean inputs: A is the unique rational solution of
  the identity, exactly representable in the kernel's float.

The proof is exact polynomial normalization (`Fraction` coefficients), never a numeric
sample. It runs on the maximal polynomial region of the steps (add, sub, mul, neg, a
constant divisor): every row reads the steps only through that region's frontier, so the
chain rule carries the frontier's identity to the rows, whatever nonlinear residual,
weight or loss lies below it. The coefficient is a function of the cut's nodes only: the
kernel binds them to the view's own reads (`kernels.recovered`), never a lane's.
"""

from __future__ import annotations

import hashlib
import operator
from dataclasses import dataclass, field
from fractions import Fraction

from ...expr import toposort
from ...expr.core import CMP, LOGIC
from ...geometry.manifolds import Euclidean, ops_of
from ...geometry.prims import relative_pose
from ...ir.analysis import relative
from ...ir.nodes import Var
from .trace import traced

#: the version of the two theorems' statement, in every certificate's digest
VERSION = 1
_POLY = frozenset(("add", "sub", "mul", "neg"))
_BINARY = {"add": operator.add, "sub": operator.sub, "mul": operator.mul}


class _Poly(dict):
    """{monomial: Fraction}: a monomial a sorted tuple of (atom, power)."""

    @staticmethod
    def of(x):
        return x if isinstance(x, _Poly) else _Poly({(): Fraction(x)} if x else {})

    def plus(self, other, sign):
        out = _Poly(self)
        for m, c in _Poly.of(other).items():
            v = out.get(m, 0) + sign * c
            if v:
                out[m] = v
            else:
                out.pop(m, None)
        return out

    def __add__(self, other):
        return self.plus(other, 1)

    def __sub__(self, other):
        return self.plus(other, -1)

    def __rsub__(self, other):
        return _Poly.of(other).plus(self, -1)

    def __neg__(self):
        return _Poly({m: -c for m, c in self.items()})

    def __mul__(self, other):
        out = _Poly()
        for m, c in self.items():
            for n, e in _Poly.of(other).items():
                k = dict(m)
                for a, p in n:
                    k[a] = k.get(a, 0) + p
                key = tuple(sorted(k.items(), key=repr))
                v = out.get(key, 0) + c * e
                out[key] = v
                if not v:
                    del out[key]
        return out

    __radd__, __rmul__ = __add__, __mul__


def _atom(a) -> _Poly:
    return _Poly({((a, 1),): Fraction(1)})


@dataclass(frozen=True)
class RelationCertificate:
    """A proved relation (module docstring): `theorem` ("relative pose" or "constant
    map"), the source and basis inputs by position, the `cut`'s trace nodes (the
    relative pose's R row-major then t; none for a constant), the `constant`
    coefficient's rows (none for a pose: its manifold's `adjoint` over the cut) and the
    `support`, the (basis row, source column) entries not identically zero."""

    theorem: str
    source: int
    basis: int
    cut: tuple
    constant: tuple | None
    support: frozenset
    manifold: object = field(default=None, compare=False, repr=False)

    @property
    def digest(self) -> str:
        text = repr((VERSION, self.theorem, self.source, self.basis, self.constant))
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def coefficient(self, at=None, constant=float):
        """A over the cut, its nodes read by `at` (none: the trace's own nodes), a
        constant's entries by `constant`, the integer 0 a structural zero."""
        if self.constant is not None:
            return [[constant(x) if x else 0 for x in row] for row in self.constant]
        read = at or (lambda n: n)
        return self.manifold.adjoint(
            self._rotation(read), [read(n) for n in self.cut[9:]]
        )

    def premise(self, at=None):
        """The values the proof needs zero when the kernel runs (the manifold's
        `premise` over the cut's rotation: the identity was checked on SO(3) only), none
        for a constant map."""
        if self.constant is not None:
            return []
        return self.manifold.premise(self._rotation(at or (lambda n: n)))

    def _rotation(self, read):
        return [[read(self.cut[3 * i + j]) for j in range(3)] for i in range(3)]


def _manifold(factor, i):
    """The manifold of input `i`, a variable's (a landmark, a datum: none)."""
    f = traced(factor).ins[i].at.field
    return ops_of(f.type) if isinstance(f, Var) else None


def _frontier(rows, steps: set, cut: set) -> list:
    """The polynomial of each frontier node of the `steps`' polynomial region (module
    docstring): its atoms are those steps, the cut's nodes and the values those steps
    do not move that are not polynomials of others (another input's step included).
    A frontier node is a row or a region node a node outside reads differentiably (a
    comparison, a choice's condition: never)."""
    poly, dep, front = {}, {}, set()
    for n in toposort(rows):
        dep[n.id] = n.id in steps or any(dep[a.id] for a in n.args)
        args = [poly.get(a.id) for a in n.args]
        if n.op == "const" and type(n.val) in (int, float):
            poly[n.id] = _Poly.of(Fraction(n.val))
        elif n.id in cut or n.op in ("in", "const"):
            poly[n.id] = _atom(n.id)
        elif None not in args and n.op in _POLY:
            a, b = args[0], args[-1]
            binary = _BINARY.get(n.op)
            poly[n.id] = binary(a, b) if binary else -a
        elif (
            None not in args
            and n.op == "div"
            and n.args[1].op == "const"
            and (type(n.args[1].val) in (int, float) and n.args[1].val)
        ):
            poly[n.id] = args[0] * (1 / Fraction(n.args[1].val))
        elif not dep[n.id]:
            poly[n.id] = _atom(n.id)
        if n.id not in poly and n.op not in CMP | LOGIC:
            skip = 1 if n.op == "where" else 0
            front.update(a.id for a in n.args[skip:] if dep[a.id] and a.id in poly)
    front |= {r.id for r in rows if dep[r.id] and r.id in poly}
    return [poly[i] for i in sorted(front)]


def _linear(p: _Poly, step, steps: set) -> _Poly:
    """The coefficient of `step` in `p` at every step zero."""
    out = _Poly()
    for m, c in p.items():
        if (step, 1) in m and not any(a in steps for a, _ in m if a != step):
            out = out + _Poly({tuple(x for x in m if x[0] != step): c})
    return out


def _on_rotations(p: _Poly, R: list) -> _Poly:
    """`p` times |q|^2D with each rotation entry the rational rotation of q (D: its
    degree in them): zero exactly when `p` vanishes on SO(3)."""
    w, x, y, z = (_atom(("q", k)) for k in range(4))
    Q = [
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ]
    at = {R[i][j]: Q[i][j] for i in range(3) for j in range(3)}
    norm = w * w + x * x + y * y + z * z
    degree = {m: sum(e for a, e in m if a in at) for m in p}
    top, out = max(degree.values(), default=0), _Poly()
    for m, c in p.items():
        term = _Poly.of(c)
        for a, e in m:
            for _ in range(e):
                term = term * (at[a] if a in at else _atom(a))
        for _ in range(top - degree[m]):
            term = term * norm
        out = out + term
    return out


def _solve(rows: list, rhs: list) -> list | None:
    """The unique exact solution of rows x = rhs (Fraction), else none."""
    n = len(rows[0]) if rows else 0
    m = [list(r) + [b] for r, b in zip(rows, rhs)]
    pivots = []
    for col in range(n):
        at = next((i for i in range(len(pivots), len(m)) if m[i][col]), None)
        if at is None:
            return None
        k = len(pivots)
        m[k], m[at] = m[at], m[k]
        m[k] = [v / m[k][col] for v in m[k]]
        for i in range(len(m)):
            if i != k and m[i][col]:
                m[i] = [a - m[i][col] * b for a, b in zip(m[i], m[k])]
        pivots.append(col)
    if any(r[-1] for r in m[n:]):
        return None
    return [m[i][-1] for i in range(n)]


def certify(factor, source: int, basis: int) -> RelationCertificate | None:
    """The relation of `source`'s step to `basis`'s (module docstring), or none."""
    t = traced(factor)
    a, b = t.ins[source], t.ins[basis]
    ms, mb = _manifold(factor, source), _manifold(factor, basis)
    if a.step is None or b.step is None or ms is None or type(ms) is not type(mb):
        return None
    steps = {s.id for x in t.ins for s in x.step or ()}
    cut, constant = (), None
    if hasattr(mb, "adjoint"):
        if not relative(factor, source, basis):
            return None
        R, s = relative_pose(list(a.value), list(b.value))
        lift = a.value[0].g.lift
        cut = tuple(lift(e) for e in [*R[0], *R[1], *R[2], *s])
    elif not isinstance(mb, Euclidean):
        return None
    moved = {s.id for s in (*a.step, *b.step)}
    front = _frontier(list(t.rows), moved, {n.id for n in cut})
    if not front:
        return None
    ja = [[_linear(p, s.id, steps) for s in a.step] for p in front]
    jb = [[_linear(p, s.id, steps) for s in b.step] for p in front]
    if cut:
        A = mb.adjoint(
            [[_atom(cut[3 * i + j].id) for j in range(3)] for i in range(3)],
            [_atom(n.id) for n in cut[9:]],
        )
        A = [[_Poly.of(x) for x in row] for row in A]
        rot = [[cut[3 * i + j].id for j in range(3)] for i in range(3)]
        for row_a, row_b in zip(ja, jb):
            for col, x in enumerate(row_a):
                e = x - sum((row_b[k] * A[k][col] for k in range(len(row_b))), _Poly())
                if _on_rotations(e, rot):
                    return None
    else:
        A = [[None] * len(a.step) for _ in b.step]
        for col in range(len(a.step)):
            eqs, rhs = [], []
            for row_a, row_b in zip(ja, jb):
                for m in set(row_a[col]).union(*row_b):
                    eqs.append([row_b[k].get(m, 0) for k in range(len(b.step))])
                    rhs.append(row_a[col].get(m, 0))
            x = _solve(eqs, rhs)
            if x is None or any(float(v) != v for v in x):
                return None
            for k, v in enumerate(x):
                A[k][col] = _Poly.of(v)
        constant = tuple(tuple(float(x.get((), 0)) for x in row) for row in A)
    support = frozenset(
        (k, c) for k, row in enumerate(A) for c, x in enumerate(row) if x
    )
    theorem = "relative pose" if cut else "constant map"
    return RelationCertificate(theorem, source, basis, cut, constant, support, mb)


@dataclass(frozen=True)
class DirectBasis:
    """The direct basis of one placed fold kernel (`schur.recover`): the `latent`
    logical columns (the source's, by tangent component `columns`) recovered from the
    `sources` columns (the basis's, by tangent component `rows`) at each range's end."""

    certificate: RelationCertificate
    latent: tuple
    columns: tuple
    sources: tuple
    rows: tuple

    def cross_disjoint(self, places) -> bool:
        """Every latent cross row has its own place, before the views combine.
        Held columns still contribute here, unlike unpublished Gram destinations.
        """
        return all(
            p[j] != p[k]
            for p in places
            for j in self.latent
            for k in range(len(p))
            if j != k
        )


def admit(factor, cols, kept: int, dcol) -> DirectBasis | None:
    """The first proved relation among the direct inputs `cols` ((input, components)
    in column order) whose recovery is exact on these signatures `dcol` (rows: each
    used signature's destination per logical column, negative held), or none: the
    latent columns publish to their own destinations only (an alias of a latent and
    another column's destination is the ordinary route's), and every basis column the
    coefficient reads is kept (a held one still enters the basis Gram)."""
    at, inputs = {}, list(dict.fromkeys(i for i, _ in cols))
    for i, cs in cols:
        for c in cs:
            at[(i, c)] = len(at)
    for source in inputs:
        for basis in inputs:
            cert = source != basis and certify(factor, source, basis)
            if not cert:
                continue
            columns = tuple(c for i, c in at if i == source and at[(i, c)] < kept)
            rows = tuple(sorted({k for k, c in cert.support if c in columns}))
            if not columns or any(at.get((basis, k), kept) >= kept for k in rows):
                continue
            latent = tuple(at[(source, c)] for c in columns)
            others = [p for p in range(kept) if p not in latent]
            if any(
                d[p] >= 0 and d[p] in d[others] for d in dcol for p in latent if others
            ):
                continue
            sources = tuple(at[(basis, k)] for k in rows)
            return DirectBasis(cert, latent, columns, sources, rows)
    return None
