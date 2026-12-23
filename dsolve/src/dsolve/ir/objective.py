# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The factors' and transforms' names, read in this file alone: an `Objective`
(`dsolve.factors`) and a transform expression (`dsolve.geometry.transforms`) as functions of
the residual protocol (`ir.residual`), their inputs by position.

An objective's inputs, in order: its roles (`roles_for` of the landmark kind it
observes), the landmark ("landmark") and an anchored depth's anchor pixel ("anchor"),
then its data. A transform expression's: its source keys, leftmost first, each once.
Any other function's: its own signature's, a parameter with a default only where an
input is given for it (a function of `*ins`: as they are given).
"""

from __future__ import annotations

import inspect

from dsolve.errors import Refusal, Refused
from dsolve.factors import Objective
from dsolve.factors.objectives import Inputs
from dsolve.geometry import AnchoredDepth
from dsolve.geometry.transforms import Compose, Inverse, Source, compose
from dsolve.geometry.transforms import chain as normal

from . import types

TRANSFORMS = (Source, Inverse, Compose)
#: the input each landmark-side kind of `Inputs` is read through
_SIDE = {"landmark": "landmark", "landmark_tangent": "landmark", "pixel": "anchor"}


def _keys(node) -> tuple:
    """A transform expression's source keys, leftmost first, each once."""
    if isinstance(node, Source):
        return (node.key,)
    if isinstance(node, Inverse):
        return _keys(node.arg)
    return tuple(dict.fromkeys(_keys(node.left) + _keys(node.right)))


def charted(of):
    """The landmark kind among an objective's inputs' types `of` (None: none): the
    one naming its chart."""
    return next((t for t in of if types.chart(t) is not t), None)


def parameters(fn, of=(), bound=()) -> tuple | None:
    """The names `fn` binds its inputs (of the types `of`) by, in its order (module
    docstring); None: a function of `*ins`, bound in the order given. A parameter
    with a default (a keyword a `functools.partial` binds is one) is an input only
    where `bound` names it: else its value is the function's own, in its trace."""
    if isinstance(fn, Objective):
        kind = charted(of)
        side = (kind is not None) + isinstance(kind, AnchoredDepth)
        side = ("landmark", "anchor")[:side]
        roles = tuple(r.name for r in fn.roles_for(kind))
        return roles + side + tuple(d.name for d in fn.data)
    if isinstance(fn, TRANSFORMS):
        return _keys(fn)
    if not callable(fn):
        why = "a function is called with its inputs, by position"
        change = "pass a function of them"
        raise Refused([Refusal("role", type(fn).__name__, repr(fn), why, change)])
    own = inspect.signature(fn).parameters.values()
    variadic = any(p.kind is p.VAR_POSITIONAL for p in own)
    names = (p.name for p in own if p.default is p.empty or p.name in bound)
    return None if variadic else tuple(names)


def chain(fn) -> tuple | None:
    """A transform expression's normal form over its inputs' positions, ((position,
    inverted), ...) leftmost first (() the identity); None: any other function."""
    if not isinstance(fn, TRANSFORMS):
        return None
    at = {k: i for i, k in enumerate(_keys(fn))}
    return tuple((at[k], inv) for k, inv in normal(fn))


class _Inputs(Inputs):
    """The objectives' `Inputs` (its reads and refusals by name) over the protocol's
    inputs `by` name: every symbol it declares is its input's."""

    def __init__(self, fn: Objective, by: dict, kind):
        roles = [r.name for r in fn.roles_for(kind)]
        super().__init__(
            None,
            types={r: by[r].type for r in roles},
            free={r: by[r].step is not None for r in roles},
            levels=dict.fromkeys(roles, ()),
            datums=fn.data,
            landmark=kind,
            landmark_free=kind is not None,
        )
        self.by = by

    def _in(self, name: str, level: tuple, what: tuple):
        kind, key, k = what
        x = self.by[_SIDE.get(kind, key)]
        if kind == "image_size":
            return x.extent[k]
        if kind in ("data", "pixel"):  # no step of its own to apply: where it is
            return x[k]
        return (x.step if kind.endswith("tangent") else x.value)[k]

    def perturbed(self, role: str) -> list:
        self._type(role)
        return list(self.by[role])


def adapt(fn, names=()):
    """`fn` as a function of the residual protocol (module docstring): of its inputs
    by position, bound by the parameters `names` (a plain function's, called by its
    signature: a positional parameter by position, its input or else its default; a
    keyword-only one by keyword where it is bound)."""
    if isinstance(fn, Objective):

        def residual(*ins):
            kind = charted(x.type for x in ins)
            by = dict(zip(parameters(fn, (kind,)), ins))
            return fn.residual(_Inputs(fn, by, kind))

        return residual
    if isinstance(fn, TRANSFORMS):
        return lambda *ins: compose(chain(fn), ins)
    if not names or parameters(fn) is None:
        return fn
    own = inspect.signature(fn).parameters.values()
    at = {n: i for i, n in enumerate(names)}  # a parameter's input
    pos = [p for p in own if p.kind < p.VAR_POSITIONAL]  # any other: by keyword
    return lambda *ins: fn(
        *(ins[at[p.name]] if p.name in at else p.default for p in pos),
        **{n: ins[at[n]] for n in at.keys() - {p.name for p in pos}},
    )
