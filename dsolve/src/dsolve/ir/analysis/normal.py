# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The normal form of what a factor reads. A read is `field @ path` from the factor's
space (`ir.At`); its normal form:

- the path: a join's right side followed by a key's right path is the left side
  followed by that key's left path, the row the join agrees on (`path`), so the reads of
  one row the join's agreement makes one are one read;
- a derived field of a transform expression (`geometry.transforms`): the chain of its
  sources' reads, each `(At, inverted)` leftmost first, a source that is itself such a
  field expanded, a read next to its own inverse cancelled (`chain`, its source
  keys read as the reads they stand for). A derived field of another function
  is one item, read through its inputs (`leaves`);
- a hold: one form by construction (`ir.Hold`).
"""

from __future__ import annotations

from dsolve.geometry import transforms

from .. import objective
from ..nodes import At, Derived, Join, Path, refuse


def path(p: Path) -> Path:
    """`p` in normal form (module docstring)."""
    j = p.start
    if isinstance(j, Join):
        for a, b in j.on:
            head = (j.right, *b.maps)
            if p.maps[: len(head)] == head:
                return Path(j, (j.left, *a.maps) + p.maps[len(head) :])
    return p


def read(field, p: Path) -> At:
    """`field @ p`, its path in normal form."""
    return At(field, path(p))


def through(at: At, inner: At) -> At:
    """`inner` (a read from `at.field`'s space) read through `at`."""
    return read(inner.field, Path(at.path.start, at.path.maps + inner.path.maps))


def is_chain(field) -> bool:
    """Whether `field` is a derived field of a transform expression."""
    return isinstance(field, Derived) and objective.chain(field.fn) is not None


def chain(at: At) -> tuple:
    """The normal form of the read `at`: ((At, inverted), ...); () the identity."""
    f = at.field
    if not is_chain(f):
        return ((read(f, at.path), False),)
    items = []
    for i, inverted in objective.chain(f.fn):
        sub = chain(through(at, f.inputs[i]))
        items += transforms.inverse(sub) if inverted else sub
    return transforms.normal(tuple(items))


def leaves(at: At) -> tuple:
    """The reads of variables, landmarks and data `at` reaches, each once in first-reach
    order: a chain's items', another derived field's inputs' (read through it); a
    derived field of no inputs is refused (not built), never read as none."""
    f = at.field
    if is_chain(f):
        out = [x for item, _ in chain(at) for x in leaves(item)]
    elif isinstance(f, Derived):
        if not f.inputs:
            refuse(
                "not_built",
                f,
                "a derived field of no inputs",
                "the analysis reads a derived field's value through its sources",
                "declare a value no variable moves as data",
            )
        out = [x for a in f.inputs for x in leaves(through(at, a))]
    else:
        out = [read(f, at.path)]
    return tuple(dict.fromkeys(out))


def cut(a: At, b: At, shared=frozenset()) -> tuple:
    """The chain of inverse(b) a, two reads of one derived field: its relative cut,
    where the reads share the sources `shared` (reads from the field's own space: one
    read on both sides). A source both sides still read after the cancellation is one
    block (folded)."""
    own = Path(a.field.space)
    rel = chain(At(a.field, own))
    side = {}
    for x, _ in rel:
        side[x] = (through(a, x), through(a if x in shared else b, x))
    left = tuple((side[x][1], not inv) for x, inv in reversed(rel))
    return transforms.normal(left + tuple((side[x][0], inv) for x, inv in rel))
