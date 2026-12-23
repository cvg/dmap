# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""How a type object answers: the one place that reads what a type declares. A type is
any frozen dataclass naming its `storage` components; a variable type also its
`tangent` width, its `tangent_names`, `perturb(x, d)`, the value at the step, and
`retract(x, d)`, the row after it. A landmark kind names the variable type of its
coordinates, `chart`. `READS` is everything the engine reads of a type, with what
stands where a type does not define an entry: what identifies a type is its fields
and every entry, an operation by its symbolic runs (`residual.content`), so an
operation is written over `dsolve.expr` values, which a tensor is too."""

from __future__ import annotations

import functools

from dsolve.expr import Graph, maximum
from dsolve.geometry.manifolds import Manifold


def chart(t):
    """The variable type of `t`'s coordinates: a landmark kind's chart, else `t`. A
    variable type may keep its `Manifold` in a field named chart (docs/howto.md, "Your
    own variable type"): a manifold is never a landmark kind's chart, so such a type is
    its own."""
    c = getattr(t, "chart", t)
    return t if isinstance(c, Manifold) else c


def storage(t) -> tuple:
    return tuple(chart(t).storage)


def tangent(t) -> int:
    """The width of a step of `t`; 0: a value type, nothing moves."""
    return read(t, "tangent")


def tangent_names(t) -> tuple:
    return tuple(chart(t).tangent_names)


def perturb(t, x: list, d: list) -> list:
    """The row `x` of `t` at the step `d`, to first order."""
    return View(t).perturb(x, d)


def retract(t, x: list, d: list) -> list:
    """The row `x` of `t` after the step `d`."""
    return View(t).retract(x, d)


def additive(t) -> bool:
    """Whether a step of `t` is x + d on its storage: its entry `additive` of `READS`,
    True or False, or one per tangent component (None where not). A type that
    names its own is taken at its word: the engine does not check it."""
    a = read(t, "additive")
    return a if isinstance(a, bool) else all(c is not None for c in a)


def _additive(t) -> bool:
    """`additive` where `t` names none, from its own step: its storage as wide as its
    tangent and each component of `retract(x, d)` the node x_i + d_i (the canonical
    form: d + x and x - (-d) are it too). A step additive only after algebra it does
    not do (0.5 (2x + 2d)) is not: the exact rule of `_stop` measures it, or its type
    names `additive`. An operation is written over `dsolve.expr` values, a choice by a
    value with `where`: a Python branch on a value is not seen, by this derivation
    nor by the key (they run one side of it)."""
    g, n = Graph(), tangent(t)
    if len(storage(t)) != n:
        return False
    x, d = ([g.input(f"{s}{k}") for k in range(n)] for s in "xd")
    y = retract(t, x, d)
    return all(g.lift(r) is a + b for r, a, b in zip(y, x, d, strict=True))


def declares(t, op: str) -> bool:
    """Whether `t` declares the operation `op`: `defect(x)`, rows that are zero on a
    valid row `x`; `scaled(x, x0, s)`, the row `x` after the scene scales by `s`
    about the row `x0`."""
    return read(t, op) is not None


def _stop(t, x: list, g: list, project=None) -> list:
    """Ceres' gradient-tolerance quantity, one entry per tangent component, its largest
    magnitude over a row Ceres' max |x - P(Plus(x, -g))| at `t`'s step components (P
    the box's `project`; None: none): unbounded and `additive`, `g` itself (exact, no
    cancellation); else y = P(retract(x, -g)) and the base rule (`Manifold.
    stopping_increment`), x - y at the step components where they are one per tangent
    component, and where not the row's largest |x_i - y_i| at every tangent component.
    A held component's gradient enters y through `retract`."""
    if project is None and additive(t):
        return list(g)
    y = retract(t, x, [-e for e in g])
    y = y if project is None else project(y)
    if len(steps := read(t, "step_components")) == len(g):
        return [x[i] - y[i] for i in steps]
    gaps = [maximum(x[i] - y[i], y[i] - x[i]) for i in steps]
    return [functools.reduce(maximum, gaps, 0.0)] * len(g)  # none: 0


def _plus(t):
    """The engine's step x + d on the storage, of a type that defines neither perturb
    nor retract (one that defines either reads its own and none for the other)."""
    if not any(hasattr(chart(t), n) for n in ("perturb", "retract")):
        return lambda x, d: [a + b for a, b in zip(x, d, strict=True)]


#: every fact and operation of a type the engine reads, each with what stands where
#: a type does not define it, a function of the type (None: nothing does). A box
#: may bound every stored component of a type whose step is as wide as its storage
READS = {
    "storage": None,
    "tangent": lambda t: 0,
    "tangent_names": None,
    "perturb": _plus,
    "retract": _plus,
    "additive": _additive,
    "defect": None,
    "scaled": None,
    "kind": lambda t: "",
    "tag": lambda t: lambda: type(chart(t)).__name__,
    "step_components": lambda t: tuple(range(len(storage(t)))),
    "boundable": lambda t: tuple(
        range(len(storage(t)) * (len(storage(t)) == tangent(t)))
    ),
    "stopping_increment": lambda t: functools.partial(_stop, t),
}


def read(t, name: str):
    """`t`'s entry `name` of `READS`: its own, else the default (None: neither)."""
    own, default = chart(t), READS[name]
    return getattr(own, name) if hasattr(own, name) else default and default(t)


class View:
    """`type` as an executor reads it: the entries of `READS`, nothing else."""

    def __init__(self, type):
        self.type = type

    def __getattr__(self, name):
        if name not in READS or read(self.type, name) is None:
            raise AttributeError(f"{self.type!r}: no {name!r} among ir.types.READS")
        return read(self.type, name)
