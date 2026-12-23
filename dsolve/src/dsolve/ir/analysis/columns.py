# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The column-block table of a factor over a join (the dense star's observations). It
holds:

- the slots of an observation, each a path from the join to a space its key ends at
  (the key's own first: the host view);
- per slot the retained blocks the factor reads through it: the read in normal form,
  its columns (its type's tangent) and storage width, the maps past the slot (0: the
  slot's own row), a derived field's source blocks, its support (`support`, any phase
  and alias kind) and the holds naming its field;
- the lanes (factors over the join's landmark side reading its landmark at its own
  row, the depth prior) with their blocks (their reads' variables, `support.reads`);
- the fields both slots reach, the factors outside, the alias classes.

It reads structure only. `rows_reached` is its one read of input data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..nodes import At, computed, Derived, Factor, Join, Landmark, Path, Phase, Var
from .. import types
from .facts import aliases, from_join, holds_of
from .normal import leaves
from .support import elimination, reads, relative, support


@dataclass(frozen=True, eq=False)
class Block:
    """A retained block (module docstring); `slot`: the slot's path (None: none)."""

    at: At
    slot: Path | None
    columns: int
    storage: int
    tables: int
    sources: tuple = ()
    support: frozenset = frozenset()
    holds: tuple = ()

    @property
    def field(self):
        return self.at.field


@dataclass(frozen=True, eq=False)
class Slot:
    path: Path
    blocks: tuple


@dataclass(frozen=True, eq=False)
class Lane:
    factor: Factor
    blocks: tuple


@dataclass(frozen=True, eq=False)
class ColumnTable:
    """`factor` over a join, `landmark` the landmark it reads from the join's `b` side
    (None: none), `slots`, `lanes`, `shared` the fields both of the first two slots
    reach (first-reach order), `outside` the other factors in declaration order,
    `aliases` its alias classes (`facts.Alias`)."""

    factor: Factor
    landmark: Var | Landmark | None
    slots: tuple
    lanes: tuple
    shared: tuple
    outside: tuple
    aliases: tuple


def join_factors(pb, eliminated=None) -> list:
    """The factors over a join whose reads reach an eliminated field (`elimination`;
    the dense star's observations)."""
    out = elimination(pb, eliminated)
    stars = (f for f in pb.of(Factor) if isinstance(f.space, Join))
    return [f for f in stars if any(x.field in out for x in reads(f))]


def _slot(at: At, j: Join) -> Path | None:
    """The slot a read from `j` (normal form) passes: its first prefix ending where a
    key of `j` ends."""
    ends = {p.end for p, _ in j.on}
    for n in range(1, len(at.path.maps) + 1):
        if at.path.maps[n - 1].codomain in ends:
            return Path(j, at.path.maps[:n])
    return None


def holds(pb, field) -> tuple:
    """The holds, the gauge and the (phase, hold) pairs naming `field`."""
    phased = tuple(
        (i, h) for i, p in enumerate(pb.of(Phase)) for h in p.holds if h.field is field
    )
    gauge = tuple(g for g in pb.gauges if g.field is field)
    return tuple(holds_of(pb, field)) + gauge + phased


def _block(pb, at: At, j: Join, reach: dict, s=None) -> Block:
    f = at.field
    slot = _slot(at, j) if s is None else s
    n = len(at.path.maps) - (0 if slot is None else len(slot.maps))
    sources = ()
    if isinstance(f, Derived):
        own = (x for x in leaves(at) if isinstance(x.field, (Var, Landmark)))
        sources = tuple(_block(pb, x, j, reach, slot) for x in own)
    full = frozenset(range(types.tangent(f.type)))
    return Block(
        at,
        slot,
        types.tangent(f.type),
        len(types.storage(f.type)),
        n,
        sources,
        reach.get(at, full),
        holds(pb, f),
    )


def _lane(pb, f: Factor, j: Join, out: tuple) -> Lane:
    reach = {from_join(x, j): s for x, s in support(pb, f).items()}
    ins = [x for x in reads(f) if x.field not in out]
    return Lane(f, tuple(_block(pb, from_join(x, j), j, reach) for x in ins))


def column_table(pb, factor: Factor, eliminated=None) -> ColumnTable:
    """The table of `factor`, over a join (module docstring), its landmark the
    field eliminated (`elimination`), every other variable retained."""
    j, out = factor.space, elimination(pb, eliminated)
    lms = [x.field for x in reads(factor) if x.field in out]
    lm = lms[0] if lms else None
    sup = support(pb, factor)
    key = Path(j, (j.left, *j.on[0][0].maps))
    got = [
        _block(pb, from_join(a, j), j, sup)
        for a in factor.inputs
        if isinstance(a.field, (Var, Landmark, Derived))
        and not computed(a.field)
        and a.field not in out
    ]
    paths = [key] + [b.slot for b in got if b.slot is not None and b.slot != key]
    slots = tuple(
        Slot(s, tuple(b for b in got if b.slot == s)) for s in dict.fromkeys(paths)
    )
    others = [f for f in pb.of(Factor) if f is not factor]
    lanes = [
        _lane(pb, f, j, out)
        for f in others
        if f.space is j.b and any(x.field is lm and not x.path.maps for x in reads(f))
    ]
    first, *rest = (
        [x.field for b in s.blocks for x in (b, *b.sources)] for s in slots[:2]
    )
    shared = tuple(dict.fromkeys(f for f in first if rest and f in rest[0]))
    lane = {x.factor for x in lanes}
    return ColumnTable(
        factor,
        lm,
        slots,
        tuple(lanes),
        shared,
        tuple(f for f in others if f not in lane),
        aliases(pb, factor, relative),
    )


def rows_reached(checked_inputs, at: At) -> np.ndarray:
    """The rows of `at.field` the rows of its path's start reach, sorted, each once:
    the table's one read of input data."""
    return np.unique(checked_inputs.resolve(at.path))
