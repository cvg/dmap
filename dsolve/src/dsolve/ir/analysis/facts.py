# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""What the analysis infers of a problem's reads from its structure (types, paths,
joins, holds), never from a name, a size or a value:

- `level(at, j)`: the sides of the join `j` a read varies over beyond its key
  (derived from the join: none the host, `j.a` an edge, `j.b` a
  lane);
- `rate(pb, at, phase)`: the rung of `RATES` at which a read's value can change;
- `aliases(pb, factor)`: the alias kinds of a factor reading one derived field at two
  paths (compile facts), and `classify(checked_inputs, alias)` each row's kind (input
  data).

The legality facts (`eliminable`, `keyed`) read a factor's reads: `support`'s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..nodes import At, Count, Data, Factor, Hold, Join, Landmark, Path, Phase, Var
from .holds import free
from .normal import chain, cut, is_chain, leaves, read, through

#: the change rates, slowest first: a literal in the kernel, a table (the rung
#: "bind": fixed when the inputs are checked), constant for one
#: solve (held fields, data), changed at a phase boundary, at an accepted step, at
#: each trial point, inside one reduce
RATES = ("compile", "bind", "solve", "phase", "step", "candidate", "pass")


def from_join(at: At, j: Join) -> At:
    """`at`, a read from `j` or one of its sides, as a read from `j`, in normal form."""
    s = at.path.start
    if s is j:
        return read(at.field, at.path)
    return read(at.field, Path(j, ((j.left if s is j.a else j.right), *at.path.maps)))


def level(at: At, j: Join) -> frozenset:
    """The sides of `j` the read `at` (from `j` or a side) varies over: none for a read
    its key determines (a key's path from `j.a`, so its rows of `j.b` too), a
    side for that side's own rows, both for the join's rows; a derived field's, its
    leaves'."""
    out = set()
    for x in leaves(from_join(at, j)):
        m = x.path.maps
        if m[:1] == (j.left,):
            if not any(m[1 : 1 + len(p.maps)] == p.maps for p, _ in j.on):
                out.add(j.a)
        else:
            out |= {j.b} if m[:1] == (j.right,) else {j.a, j.b}
    return frozenset(out)


def holds_of(pb, field, phase=None) -> list:
    """The holds of `field` acting in `phase` (None: the problem's own)."""
    own = [h for h in pb.of(Hold) if h.field is field]
    if phase is None:
        return own
    return own + [h for h in pb.of(Phase)[phase].holds if h.field is field]


def rate(pb, at: At, phase=None) -> str:
    """The rung of `RATES` at which the read's value can change (in `phase`, None: over
    the solve): a count's at "bind", data at solve, a variable held whole at solve (or,
    in a phase holding it, at phase), else at step; a derived field's, its leaves'
    fastest; no leaf, compile."""
    rung = 0
    for x in leaves(at):
        f = x.field
        if isinstance(f, Count):
            r = "bind"
        elif isinstance(f, Data) or not free(pb, f):
            r = "solve"
        else:
            r = "phase" if phase is not None and not free(pb, f, phase) else "step"
        rung = max(rung, RATES.index(r))
    return RATES[rung]


@dataclass(frozen=True, eq=False)
class Alias:
    """A factor's two reads `a`, `b` of one derived field of a transform expression
    the factor reads through their relative cut, inverse(b) a: `sources` the field's
    own reads (from its space) in its normal form's order, `kinds` per code (bit k:
    the two reads share sources[k]'s row; the code sharing all: the identity, `()`)
    the cut's normal form."""

    factor: Factor
    a: At
    b: At
    sources: tuple
    kinds: dict

    def live(self, code: int, moving=lambda field: True) -> tuple:
        """The blocks the cut of `code` reads (its items' leaves: a derived item's
        sources'), each once (a source both sides read: one block, folded), of the
        fields `moving` keeps."""
        items = dict.fromkeys(x for i, _ in self.kinds[code] for x in leaves(i))
        blocks = (Var, Landmark)
        return tuple(
            x for x in items if isinstance(x.field, blocks) and moving(x.field)
        )


def aliases(pb, factor, relative) -> tuple:
    """The `Alias`es of `factor`: each pair of its inputs reading one derived field of
    a transform expression at two paths, that `relative(factor, i, j)` (the inputs'
    positions) says the residual reads through inverse(j) i."""
    out, ins = [], factor.inputs
    for i, a in enumerate(ins):
        for j, b in enumerate(ins[i + 1 :], i + 1):
            if a.field is not b.field or not is_chain(a.field) or a.path == b.path:
                continue
            if not relative(factor, i, j):
                if not relative(factor, j, i):
                    continue
                a, b = b, a
            own = chain(At(a.field, Path(a.field.space)))
            src = tuple(dict.fromkeys(x for x, _ in own))
            kinds = {
                c: cut(a, b, frozenset(x for k, x in enumerate(src) if c >> k & 1))
                for c in range(2 ** len(src))
            }
            out.append(Alias(factor, a, b, src, kinds))
    return tuple(out)


def classify(checked_inputs, alias: Alias) -> tuple:
    """(the space, each of its rows' code): over the join's `a` side when both reads
    start there (a factor over a join reading its edges), else the factor's space."""
    a, b, j = alias.a, alias.b, alias.factor.space
    side = isinstance(j, Join) and all(x.path.maps[:1] == (j.left,) for x in (a, b))
    space, code = j.a if side else j, 0
    for k, x in enumerate(alias.sources):
        ra, rb = (
            checked_inputs.resolve(Path(space, through(s, x).path.maps[side:]))
            for s in (a, b)
        )
        code = code + ((ra == rb).astype(np.int64) << k)
    return space, code
