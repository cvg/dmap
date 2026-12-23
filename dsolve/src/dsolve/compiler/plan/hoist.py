# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The subgraphs of a residual stored outside its kernel: what no step reaches and
what varies over one side of the join alone, so computed once per row of that side and
read by every observation of it. Found from the expressions, by no name and through no
camera's protocol.

    stored(roots, moved, level) -> {level: nodes}   of expressions over named inputs
    cuts(factor) -> ((side, nodes, reads), ...)     of a factor's trace

A level's stored set is the narrowest set of nodes between its inputs and what reads
its step-free nodes (a largest flow's cut, a node's capacity one), the one nearest the
readers: the fewest values stored, then the most operations moved. A member of one
operation stays in the kernel (a load saves none), so does a predicate, so does a set
of fewer than `C_HOIST_OPS`.
"""

from __future__ import annotations

from collections import defaultdict

from ...expr import count_ops, toposort
from dsolve.expr.memo import weak_memo
from ...geometry.landmarks import AnchoredDepth
from ...geometry.prims import relative_pose
from ...ir.analysis import level
from ...ir.nodes import Join, TableSchema, native
from ...ir.residual import memo
from .keyed import C_HOIST_OPS
from .trace import traced


def _reached(arcs: dict, s, t) -> set:
    """What `s` still reaches in the network `arcs` ({u: {v: capacity}}) once a largest
    flow to `t` fills it: its side of the narrowest cut nearest it."""
    while True:
        prev, queue = {s: None}, [s]
        for u in queue:
            for v, c in arcs[u].items():
                if c > 0 and v not in prev:
                    prev[v] = u
                    queue.append(v)
        if t not in prev:
            return set(prev)
        v = t
        while (u := prev[v]) is not None:
            arcs[u][v] -= 1
            arcs[v][u] = arcs[v].get(u, 0) + 1
            v = u


def stored(roots: list, moved: set, level) -> dict:
    """{level: its stored nodes, in the order the residual builds them} of `roots` over
    inputs by name: a step's (`moved`), else of `level(name)`, the sides of the join it
    varies over. A stored level is one side."""
    nodes, dep, lev, users = toposort(roots), {}, {}, defaultdict(list)
    for n in nodes:
        if n.op == "in":
            dep[n.id], lev[n.id] = n.val in moved, level(n.val)
        else:
            dep[n.id] = any(dep[a.id] for a in n.args)
            lev[n.id] = frozenset().union(*(lev[a.id] for a in n.args))
        for a in n.args:
            users[a.id].append(n.id)
    out, ends, far = {}, {r.id for r in roots}, 1 << 30
    for c in dict.fromkeys(c for c in lev.values() if len(c) == 1):
        region = {n.id: n for n in nodes if n.args and not dep[n.id] and lev[n.id] == c}
        arcs = defaultdict(dict)  # the flow runs from the readers (-1) to the inputs
        for i, n in region.items():
            arcs[2 * i + 1][2 * i] = 1
            if i in ends or any(u not in region for u in users[i]):
                arcs[-1][2 * i + 1] = far
            for a in n.args:
                if a.id in region:
                    arcs[2 * i][2 * a.id + 1] = far
                elif a.op == "in" and lev[a.id] == c:  # the level's input: a load
                    arcs[2 * i][2 * a.id + 1] = arcs[2 * a.id][-2] = far
                    arcs[2 * a.id + 1][2 * a.id] = 1
        near = _reached(arcs, -1, -2)
        cut = [n for i, n in region.items() if 2 * i + 1 in near and 2 * i not in near]
        cut = [n for n in cut if count_ops([n]) > 1 and n.kind == "f"]
        if count_ops(cut) >= C_HOIST_OPS:
            out[c] = tuple(sorted(cut, key=lambda n: n.id))
    return out


@weak_memo(256)
def cuts(factor, trace=None) -> tuple:
    """((side, nodes, reads), ...) of `factor`'s trace (`trace.traced`): per side of
    its join the nodes stored per row of it, and the reads they are built of (none for
    a factor off a join). `stored` once a process (`residual.memo`) per what it reads:
    the graph by position (`_shape`), the moved inputs and each input's sides ("a",
    "b": the join's), its nodes kept by position."""
    j, t = factor.space, traced(factor) if trace is None else trace
    if not isinstance(j, Join):
        return ()
    at = {s.val: x.at for x in t.ins for s in (*x.value, *(x.step or ()))}
    moved = {s.val for x in t.ins for s in x.step or ()}
    # Addressable inputs and their decoders stay at the point of use.
    moved.update(
        s.val
        for x in t.ins
        if native(x.at.field)
        or isinstance(getattr(x.at.field, "schema", None), TableSchema)
        for s in x.value
    )
    roots, label, side = (
        [*t.rows, t.valid, t.weight],
        {j.a: "a", j.b: "b"},
        dict(a=j.a, b=j.b),
    )
    nodes = toposort(roots)
    num = {id(n): k for k, n in enumerate(nodes)}
    by = {
        a: frozenset(label[s] for s in level(a, j)) for a in dict.fromkeys(at.values())
    }
    of = {n.val: by[at[n.val]] for n in nodes if n.op == "in"}  # (a read: its symbols)

    def found() -> tuple:
        out = stored(roots, moved, lambda name: of[name])
        return tuple((c, tuple(num[id(n)] for n in ns)) for c, ns in out.items())

    k = ("cuts", *_shape(nodes, roots, num), frozenset(moved), frozenset(of.items()))
    return tuple(
        (side[c], ns, tuple({at[n.val]: 0 for n in toposort(ns) if n.op == "in"}))
        for (c,), ks in memo(k, found)
        for ns in [tuple(sorted((nodes[i] for i in ks), key=lambda n: n.id))]
    )


def _shape(nodes: list, roots: list, num: dict) -> tuple:
    """(each node's op, kind, value and arguments by position in `nodes`, the roots'
    positions): the graph under `roots` (`toposort`'s `nodes`, `num` by `id`)."""
    made = tuple(
        (n.op, n.kind, n.val, tuple(num[id(a)] for a in n.args)) for n in nodes
    )
    return made, tuple(num[id(r)] for r in roots)


def hoisted(x, host: str | None, target: str | None, host_camera: str | None) -> dict:
    """name -> components of the hoisted subgraphs the roles `host`, `target` and
    `host_camera` (None: the slot has no role) build over the traced inputs `x`: "R"
    (row-major), "t" the per-edge relative pose target_from_host of the host and target
    poses, "ray" an anchored landmark's source ray (the host camera's unprojection of
    its host pixel, the model's REFRESH_NEWTON steps). Built by the functions the
    reprojection builds them with, so hash-consing finds the objective's own nodes; a
    slot without its role builds nothing."""
    out = {}
    if host is not None and target is not None:
        R, t = relative_pose(x.value(host), x.value(target))
        out["R"] = [R[i][j] for i in range(3) for j in range(3)]
        out["t"] = list(t)
    if host_camera is not None and isinstance(x.landmark_kind, AnchoredDepth):
        model = x.vartype(host_camera).camera_model
        out["ray"] = list(
            model.ray(x.anchor_pixel(), x.value(host_camera), model.REFRESH_NEWTON)
        )
    return out
