# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Compiler-derived tangent maps of a derived family's expression.

A derived row (`dsolve.problem.derived`, a rig's image pose) is an expression of its
sources' rows over typed transform nodes (`dsolve.geometry.transforms`), normalized before
any derivative. Its ambient differential A with respect to each source's step and its
output chart's basis B both come from symbolic AD of that expression; a bounded scalar
solve of (B' B) K = B' A expresses the differential in the output chart: the source's
tangent map K, (output tangent, source tangent) per row. No manifold derivative table
is used.

What K reads is structure: `Parameterization.reads` names, per source, the sources
whose values its expression depends on. In the slot chart a rig pose is read in
(world_from_cam, moved on the right) the frame's and the sensor's K both read the
sensor's row alone (no world-origin lever arm), so a held sensor's K is constant over a
solve. Consumers check the span residual, retract physical parameters and recompose the
expression for every candidate; K applied to a finite step is first order only.
"""

from __future__ import annotations

from dataclasses import dataclass

from dsolve.expr import Expr, Graph, diff, subs, toposort
from dsolve.geometry.transforms import IDENTITY, compose, inverse, normal


@dataclass(frozen=True)
class Parameterization:
    """Primal roots, source tangent maps, their ambient span residuals and reads.

    `values`: the output's storage components; `maps[source]`: K, rows of the output
    tangent, columns of the source's; `span[source]`: A - B K (ambient);
    `reads[source]`: the sources whose values K reads; `inputs`: name -> (source, what,
    component), the compiler declaration vocabulary ("<source>.<storage>"; tangents
    "d.<source>.<k>" do not survive into the roots). Support identity is the source's
    (family, row), never the numerical value of K: callers coalesce coincident source
    columns.
    """

    values: tuple
    maps: dict
    span: dict
    reads: dict
    inputs: dict


def _solve_gram(basis, rhs):
    """Full-column-rank basis coordinates, via a generated LDL' scalar solve.

    The basis is small and fixed at generation time. The divisions require a
    full-rank chart basis; the residual returned by tangent_map separately checks
    that the ambient differential belongs to its span.
    """
    m, n, k = len(basis), len(basis[0]), len(rhs[0])
    gram = [
        [sum(basis[r][i] * basis[r][j] for r in range(m)) for j in range(n)]
        for i in range(n)
    ]
    cross = [
        [sum(basis[r][i] * rhs[r][j] for r in range(m)) for j in range(k)]
        for i in range(n)
    ]
    lower = [[0.0] * n for _ in range(n)]
    diagonal = []
    for i in range(n):
        lower[i][i] = 1.0
        for j in range(i):
            lower[i][j] = (
                gram[i][j]
                - sum(lower[i][r] * diagonal[r] * lower[j][r] for r in range(j))
            ) / diagonal[j]
        diagonal.append(
            gram[i][i] - sum(lower[i][r] * diagonal[r] * lower[i][r] for r in range(i))
        )
    result = [[0.0] * k for _ in range(n)]
    for j in range(k):
        forward = []
        for i in range(n):
            forward.append(
                cross[i][j] - sum(lower[i][r] * forward[r] for r in range(i))
            )
        for i in reversed(range(n)):
            result[i][j] = forward[i] / diagonal[i] - sum(
                lower[r][i] * result[r][j] for r in range(i + 1, n)
            )
    return result


def chain_map(items: tuple, sources: dict, out) -> Parameterization:
    """The differential of a normalized chain in `out`'s chart, by source type.

    The empty chain is the identity and has no source differential.
    """
    g, lane = Graph(), ("lane",)
    rows, steps, inputs, memo = {}, {}, {}, {}

    def d_(v, d):  # one memo per direction, shared by every output (`diff`)
        return diff(g.lift(v), d, memo.setdefault(d.id, {}))

    for key, type in sources.items():
        rows[key] = []
        for k, c in enumerate(type.storage):
            rows[key].append(g.input(f"{key}.{c}", lane))
            inputs[f"{key}.{c}"] = (key, "value", k)
        steps[key] = [g.input(f"d.{key}.{k}", lane) for k in range(type.tangent)]
    values = [g.lift(v) for v in (compose(items, rows) if items else IDENTITY)]
    relative = out.ops.step_side == "right"
    width = out.tangent
    delta = [g.input(f"map_delta_{k}", lane) for k in range(width)]
    basis = subs(
        [
            d_(v, d)
            for v in out.perturb(list(IDENTITY) if relative else values, delta)
            for d in delta
        ],
        dict.fromkeys(delta, 0.0),
    )
    basis = [basis[i : i + width] for i in range(0, len(basis), width)]
    maps, span, reads = {}, {}, {}
    for key, ds in steps.items():
        type = sources[key]
        moved = (key, "moved")
        at = {**rows, moved: type.perturb(rows[key], ds)}
        swap = tuple((moved if k == key else k, inv) for k, inv in items)
        if relative:
            swap = normal(inverse(items) + swap)
            if type.ops.step_side == "right":
                # x^-1 (x * e) = e: the step alone, read at the identity
                at[(key, "step")] = type.perturb(list(IDENTITY), ds)
                swap = _steps(swap, key, moved)
        primal = compose(swap, at) if swap else list(IDENTITY)
        zero = dict.fromkeys(ds, 0.0)
        ambient = subs([d_(v, d) for v in primal for d in ds], zero)
        ambient = [ambient[i : i + len(ds)] for i in range(0, len(ambient), len(ds))]
        maps[key] = _solve_gram(basis, ambient)
        span[key] = [
            [
                ambient[i][j] - sum(basis[i][k] * maps[key][k][j] for k in range(width))
                for j in range(len(ds))
            ]
            for i in range(len(ambient))
        ]
        names = {
            e.val
            for e in toposort(
                [v for row in maps[key] for v in row if isinstance(v, Expr)]
            )
            if e.op == "in"
        }
        reads[key] = frozenset(inputs[n][0] for n in names if n in inputs)
    return Parameterization(tuple(values), maps, span, reads, inputs)


def _steps(items: tuple, key, moved) -> tuple:
    """`items` with each key^-1 moved (and moved^-1 key) replaced by the step's
    identity perturbation (key, "step") (inverted)."""
    out, k = [], 0
    while k < len(items):
        pair = items[k : k + 2]
        if pair == ((key, True), (moved, False)):
            out.append(((key, "step"), False))
            k += 2
        elif pair == ((moved, True), (key, False)):
            out.append(((key, "step"), True))
            k += 2
        else:
            out.append(items[k])
            k += 1
    return tuple(out)


def value_map(trace) -> Parameterization:
    """The ambient differential of a value trace, by each leaf's declared step.

    Leaves already share their read identity. A rectangular map needs no chart solve.
    """
    zero = dict.fromkeys((s for x in trace.ins for s in x.step or ()), 0.0)
    inputs = {
        s.val: (str(i), "value", k)
        for i, x in enumerate(trace.ins)
        for k, s in enumerate(x.value)
    }
    maps, reads = {}, {}
    for i, x in enumerate(trace.ins):
        if not x.step:
            continue
        memo = [{} for _ in x.step]
        roots = [diff(v, d, m) for v in trace.rows for d, m in zip(x.step, memo)]
        roots = subs(roots, zero)
        maps[str(i)] = [
            roots[k : k + len(x.step)] for k in range(0, len(roots), len(x.step))
        ]
        names = {v.val for v in toposort(roots) if v.op == "in"}
        reads[str(i)] = frozenset(inputs[n][0] for n in names if n in inputs)
    return Parameterization(tuple(subs(trace.rows, zero)), maps, {}, reads, inputs)
