# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The structural key: a hash of what the compiler reads of a problem.

The walk numbers each node when it first reaches it, from the factors in declaration
order (each one's inputs in its function's parameter order), then every other node in
declaration order. A node's record holds the numbers of the nodes it refers to, its
types and properties (`ir.functions.canon`) and its function's key, never a label, a
parameter's name, a size or a value: a rename changes no key, and neither does input
data. A phase's iterations are run data and stay out; its holds are in, sorted by their
fields' numbers. A gauge's `held` and per-row bound values supplied as inputs are input
data, read by every executor when the inputs are checked. Scalar and per-component
bounds are declared and included in the key. Lowering reads no input data. Admission
that depends on input data belongs to `ir.analysis.admission`. Every executor calls it
on the problem it runs.
"""

from __future__ import annotations

import hashlib

from .functions import canon, function_key
from .nodes import (
    Schema,
    Count,
    Data,
    Derived,
    Factor,
    Gauge,
    Hint,
    Hold,
    Join,
    Landmark,
    Map,
    Phase,
    Space,
    Var,
)


def record(n, ref) -> tuple:
    """`n`'s record, `ref` numbering each node it refers to. The builder takes each
    declaration's, numbering none, so a value the key cannot encode is refused where it
    is declared."""

    def path(p) -> tuple:
        return (ref(p.start), tuple(ref(m) for m in p.maps))

    def at(a) -> tuple:
        return (ref(a.field), path(a.path))

    if isinstance(n, Join):
        on = tuple((path(p), path(q)) for p, q in n.on)
        return ("join", ref(n.a), ref(n.b), on)
    if isinstance(n, Space):
        return ("space",)
    if isinstance(n, Map) and n.of:
        return ("side", ref(n.of[0]), n.of[1])
    if isinstance(n, Map):
        along = None if n.along is None else path(n.along)
        props = (canon((n.sorted, n.injective, n.bounded, n.window)), along)
        return ("map", ref(n.domain), ref(n.codomain), props)
    if isinstance(n, Var):
        return (
            "var",
            ref(n.space),
            canon(n.type),
            canon(n.bounds),
            ref(n.image_size),
        )
    if isinstance(n, Landmark):
        return ("landmark", ref(n.space), canon(n.kind), canon(n.bounds))
    if isinstance(n, Derived):
        args = tuple(at(a) for a in n.inputs)
        result = ref(n.space), canon(n.type), function_key(n), args
        if isinstance(n.type, Schema):
            return ("computed", *result, n.leaf_names())
        return ("derived", *result)
    if isinstance(n, Data):
        return ("data", ref(n.space), canon(n.schema))
    if isinstance(n, Count):
        return ("count", ref(n.map))
    if isinstance(n, Factor):
        args = tuple(at(a) for a in n.inputs)
        weight = tuple(
            canon(w)
            if isinstance(w, float)
            else (at(w.at), canon(w.power), canon(w.coeff))
            for w in n.weight
        )
        fn = function_key(n)
        return ("factor", ref(n.space), fn, args, canon(n.loss), weight)
    if isinstance(n, Hold):
        return ("hold", ref(n.field), canon(n.held), canon(n.rows))
    if isinstance(n, Gauge):
        return ("gauge", canon(n.kind), ref(n.field))
    if isinstance(n, Phase):
        held = ((ref(h.field), canon(h.held)) for h in n.holds)
        return ("phase", tuple(sorted(held, key=repr)))
    if isinstance(n, Hint):
        return (
            "hint",
            ref(n.node),
            canon(tuple(sorted(n.require))),
            canon(tuple(sorted(n.forbid))),
        )
    raise TypeError(f"structural key: {n!r} is not an IR node")


def records(pb) -> list:
    """[(number, record), ...] of every node `pb` declares or reaches, by number."""
    return _walk(pb)[1]


def numbers(pb) -> dict:
    """{id(node): its number in `records(pb)`}: how a record downstream of the key (a
    plan's) names a node without its label."""
    return _walk(pb)[0]


def by_number(pb) -> tuple:
    """The nodes of `pb` by their numbers: how prepare finds the node a plan names."""
    return tuple(_walk(pb)[2])


def _walk(pb) -> tuple:
    num, out, nodes = {}, [], []

    def ref(n):
        if n is None:
            return None
        if id(n) not in num:
            num[id(n)] = i = len(out)
            out.append(None)
            nodes.append(n)
            out[i] = (i, record(n, ref))
        return num[id(n)]

    for f in pb.of(Factor):
        ref(f)
    for n in pb.nodes:
        ref(n)
    return num, out, nodes


def key(pb) -> str:
    """The structural key of `pb` (hex sha256 of its `records`)."""
    return hashlib.sha256(repr(records(pb)).encode()).hexdigest()


def slots(pb) -> tuple:
    """(`key(pb)`, its nodes by number), from one walk: how a class finds its own node
    of each node of a scene declared as it (`compiler.declaration.bind`)."""
    _, out, nodes = _walk(pb)
    return hashlib.sha256(repr(out).encode()).hexdigest(), tuple(nodes)
