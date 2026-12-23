# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A factor's residual over its leaf reads: the one symbolic run of its function
(`ir.analysis.traced`), every input replaced by what it reads, as the evaluators
compute it and the hoist cuts it.

    traced(factor) -> Trace     by leaf position (`Trace.ins`)

A leaf is a variable's row (its storage, and its step where it has a tangent), a data
field's components, a count's one. A read of a derived field is its function over its
own inputs' reads (a chain: its sources composed), its own step none: a step reaches
the residual through every field it is derived from. A weight term is no expression
(a power): `Trace.terms` names the input it reads.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from weakref import WeakValueDictionary, ref

from ...errors import Refusal, Refused
from ...expr import Graph, cast, rebuild
from dsolve.expr.memo import weak_memo
from ...factors.loss import TrivialLoss
from ...geometry.transforms import compose
from ...ir import types
from ...ir.residual import symbol_counts
from ...ir.analysis import traced as run
from ...ir.analysis.normal import chain, is_chain, read, through
from ...ir.nodes import At, computed, Derived, Landmark, Term, Var, slot, where


@dataclass(frozen=True)
class In:
    """One leaf of a trace: the read `at`, its `value` symbols (a variable's storage, a
    data field's components row-major, a count's one) and its `step` symbols (None: no
    tangent)."""

    at: At
    value: tuple
    step: tuple | None


@dataclass(frozen=True, eq=False)
class Trace:
    """A factor's residual `rows`, its `valid` flag and its `weight` (the factor's
    numbers times the residual's own), expressions of `ins` in one graph; `terms`:
    ((input, coeff, power), ...) of the weight terms, each coeff * value ** power."""

    rows: tuple
    valid: object
    weight: object
    ins: tuple
    terms: tuple
    results: tuple = ()


@dataclass(eq=False)
class Kept:
    trace: Trace | None = None


# Nodes carry declaration identities. Only live plans own their Kept records.
_kept = WeakValueDictionary()
_lock = RLock()


def keep(factors) -> dict:
    with _lock:
        return {f: _kept.setdefault(ref(f), Kept()) for f in factors}


@dataclass(frozen=True, eq=False)
class FoldPair:
    """Two factors sharing an observation, compiled in the first factor's graph."""

    first: object
    second: object
    trace: Trace
    indices: tuple

    space = property(lambda self: self.first.space)
    label = property(
        lambda self: f"{self.first.label or 'factor'}+{self.second.label or 'factor'}"
    )
    loss = property(lambda self: self.first.loss)


def observation_pairs(node):
    """Co-indexed observations with one common pivot and extra retained columns."""
    eligible = []
    if node.stages:
        return eligible
    for k, (factor, direct) in enumerate(zip(node.factors, node.direct)):
        if node.fixed[k] or direct is None:
            continue
        t = traced(factor)
        pivots = {x.at for x in t.ins if x.at.field is node.eliminate}
        if len(pivots) != 1:
            continue
        cols = {t.ins[i].at for i, cs in direct.port.cols if cs}
        companion = (
            not node.stored[k]
            and (factor.loss is None or type(factor.loss) is TrivialLoss)
            and not t.terms
            and t.valid.op == "const"
            and t.valid.val
            and t.weight.op == "const"
            and t.weight.val > 0
        )
        eligible.append((factor, pivots, cols, companion))
    return [
        (a, b)
        for a, p, c, _ in eligible
        for b, q, d, ok in eligible
        if ok and a.space is b.space and p == q and d - c
    ]


def fold_pair(first, second):
    a, b = traced(first), traced(second)
    ins, remap, indices = list(a.ins), {}, []
    graph = a.valid.g
    for x in b.ins:
        i = next((j for j, y in enumerate(ins) if y.at == x.at), len(ins))
        if i == len(ins):

            def symbols(prefix, count):
                return tuple(graph.input(f"{prefix}{i}.{c}") for c in range(count))

            ins.append(
                In(
                    x.at,
                    symbols("v", len(x.value)),
                    symbols("d", len(x.step or ())) or None,
                )
            )
        indices.append(i)
        y = ins[i]
        remap.update(
            (id(u), v)
            for u, v in zip(x.value + (x.step or ()), y.value + (y.step or ()))
        )
    rows = rebuild(b.rows, lambda n, _: remap.get(id(n)), graph)
    results = {x.at: x for x in a.results}
    for x in b.results:
        formed = rebuild(x.value, lambda n, _: remap.get(id(n)), graph)
        results.setdefault(x.at, In(x.at, tuple(formed), None))
    trace = replace(
        a, rows=a.rows + tuple(rows), ins=tuple(ins), results=tuple(results.values())
    )
    return FoldPair(first, second, trace, tuple(indices))


def traced(factor, *, results=False) -> Trace:
    if results:
        t = traced(factor)
        return replace(t, ins=t.ins + t.results)
    if isinstance(factor, FoldPair):
        return factor.trace
    with _lock:
        held = _kept.get(ref(factor))
        if held is None:
            return _build(factor)
        if held.trace is None:
            held.trace = _build(factor)
        return held.trace


@weak_memo(256)
def _build(factor) -> Trace:
    g, ins, results = Graph(), {}, {}

    def leaf(at: At) -> In:
        if at not in ins:
            t, width, _ = slot(at.field)
            n, m = symbol_counts(t, width)
            i = len(ins)
            value = tuple(g.input(f"v{i}.{k}") for k in range(n))
            step = tuple(g.input(f"d{i}.{k}") for k in range(m))
            ins[at] = In(at, value, step or None)
        return ins[at]

    def moved(at: At) -> list:
        """The read `at` at the step."""
        f = at.field
        if is_chain(f):
            items = chain(at)
            return compose(items, {a: moved(a) for a, _ in items})
        if isinstance(f, Derived):
            formed = over(f, at)[:-2]
            if computed(f):
                if f.schema.dtype == "float32":
                    formed = [cast(v, "f32") for v in formed]
                results[at] = In(at, tuple(formed), None)
            return list(formed)
        x = leaf(at)
        if x.step is None:
            return list(x.value)
        return types.perturb(slot(f)[0], list(x.value), list(x.step))

    def over(node, at=None) -> list:
        """`node`'s trace over its inputs' reads (through `at`): rows, weight, valid."""
        t, to = run(node), {}
        for a, x, r in zip(node.inputs, t.ins, t.reach):
            if not (isinstance(a.field, (Var, Landmark)) or r.value or r.step):
                continue  # unread (the analysis's `reads`): no leaf, so no data
            b = read(a.field, a.path) if at is None else through(at, a)
            if isinstance(b.field, Derived):
                y = moved(b)
                pairs = [(x, y), (x.value, y), (x.step, [0.0] * len(x.step or ()))]
            else:
                y = leaf(b)
                pairs = [(x.value, y.value), (x.step, y.step)]
            if r.extent:
                size = getattr(b.field, "image_size", None)
                if size is None:
                    why = "the residual reads the field's image extents"
                    no = Refusal("data", where(b.field), a.name, why, "declare it")
                    raise Refused([no])
                pairs.append((x.extent, leaf(At(size, b.path)).value))
            for old, new in pairs:
                to.update(zip(map(id, old or ()), new or ()))
        roots = [*t.rows, t.weight, t.valid]
        return rebuild(
            roots, lambda n, _: None if n.op == "const" else to.get(id(n)), g
        )

    try:
        *rows, weight, valid = over(factor)
    finally:
        # The recursive closures both reach leaf's table of IR reads.
        del moved, over
    terms = []
    for w in factor.weight:
        if isinstance(w, Term):
            x = leaf(read(w.at.field, w.at.path))
            terms.append((list(ins).index(x.at), w.coeff, w.power))
        else:
            weight = weight * float(w)
    return Trace(
        tuple(rows),
        valid,
        weight,
        tuple(ins.values()),
        tuple(terms),
        tuple(results.values()),
    )


traced.cache_clear = _build.cache_clear
