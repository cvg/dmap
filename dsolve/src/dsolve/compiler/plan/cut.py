# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Derived coordinates chosen before residual AD and keyed forms.

`cut(pb, schedule)` reads the IR's aliases and their normalized classes. Its virtual
fields belong to the plan alone. The declaration remains the problem's.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...errors import Refusal, Refused
from ...expr import rebuild
from ...factors import Residual
from ...geometry.transforms import IDENTITY, inverse
from ...ir import analysis, types
from ...ir.analysis import aliases, relative
from ...ir.analysis.normal import chain, is_chain, leaves, read, through
from ...ir.nodes import (
    At,
    Derived,
    Factor,
    Join,
    Landmark,
    Path,
    Var,
    fp32_data,
    slot,
    traced,
    where,
)
from ..parameterization import chain_map, value_map
from .schedule import DerivedPlacement as Placement
from .schedule import Proposed
from .trace import traced as expanded


@dataclass(frozen=True)
class Ambient:
    """A value boundary's ambient coordinates, moved additively for residual AD."""

    storage: tuple

    @property
    def tangent(self):
        return len(self.storage)

    @property
    def tangent_names(self):
        return self.storage


@dataclass(frozen=True, eq=False)
class Boundary:
    """A virtual field, its primal and K in each alias class, and their source reads.

    Each variant is (code, parameterization, source positions, live source reads).
    K columns name sources by identity before any normal products are formed.
    """

    field: object
    derived: object
    placement: Placement
    alias: object
    sources: tuple
    variants: tuple

    @property
    def width(self):
        return types.tangent(self.field.type)

    @property
    def storage(self):
        return len(types.storage(self.field.type))

    @property
    def block(self):
        return (
            self.storage
            + self.width * sum(types.tangent(slot(a.field)[0]) for a in self.sources),
        )


@dataclass(frozen=True)
class Cut:
    placements: tuple
    factors: dict
    boundaries: tuple
    reads: dict


def _boundary(pb, field, placement, alias=None):
    space, side = field.space, False
    if not is_chain(field):
        t = expanded(Factor(space, field.fn, field.inputs))
        own = tuple(x.at for x in t.ins)
        virtual = Var(space, Ambient(types.storage(field.type)), label=where(field))
        variant = (None, value_map(t), tuple(range(len(own))), own)
        return Boundary(virtual, field, placement, None, own, (variant,))
    if alias is None:
        variants = {None: chain(At(field, Path(space)))}
    else:
        j = alias.factor.space
        side = isinstance(j, Join) and all(
            a.path.maps[:1] == (j.left,) for a in (alias.a, alias.b)
        )
        space = j.a if side else j
        variants = {code: inverse(items) for code, items in alias.kinds.items()}
    sources, made = [], []
    for code, items in variants.items():
        items = tuple(
            (read(a.field, Path(space, a.path.maps[side:])), inv) for a, inv in items
        )
        own = tuple(dict.fromkeys(a for a, _ in items))
        sources += [a for a in own if a not in sources]
        keys = {a: str(i) for i, a in enumerate(own)}
        p = chain_map(
            tuple((keys[a], inv) for a, inv in items),
            {keys[a]: a.field.type for a in own},
            field.type,
        )
        live = (
            own
            if alias is None
            else alias.live(code, lambda f: bool(analysis.free(pb, f)))
        )
        made.append((code, p, tuple(sources.index(a) for a in own), live))
    virtual = Var(space, field.type, label=f"{where(field)} {placement.value}")
    return Boundary(virtual, field, placement, alias, tuple(sources), tuple(made))


@dataclass(frozen=True)
class Rewritten:
    """A residual trace read at a boundary, with structural callable content."""

    factor: object
    removed: tuple
    ambient: tuple

    @property
    def fp32_data(self) -> bool:  # (its data are the factor's: what it states)
        return fp32_data(self.factor)

    def __call__(self, *values):
        t = traced(self.factor)
        g, values, to = values[0].value[0].g, iter(values), {}
        for removed, ambient, old, reach in zip(
            self.removed, self.ambient, t.ins, t.reach
        ):
            if removed:
                pairs = (
                    (old.value, IDENTITY),
                    (old.step, [0.0] * len(old.step or ())),
                    (old, IDENTITY),
                )
            else:
                new = next(values)
                pairs = (
                    (old.value, new if ambient else new.value),
                    (old.step, [0.0] * len(old.step or ()) if ambient else new.step),
                    (old, new),
                )
                if reach.extent:
                    pairs += ((old.extent, new.extent),)
            for before, after in pairs:
                to.update(zip(map(id, before or ()), after or ()))
        roots = rebuild(
            [*t.rows, t.weight, t.valid],
            lambda n, _: None if n.op == "const" else to.get(id(n)),
            g,
        )
        return Residual(tuple(roots[:-2]), weight=roots[-2], valid=roots[-1])


def _rewrite(factor, reads):
    ins = tuple(reads.get(a, a) for a in factor.inputs)
    fn = Rewritten(
        factor,
        tuple(a is None for a in ins),
        tuple(
            a is not None
            and isinstance(a.field, Var)
            and isinstance(a.field.type, Ambient)
            for a in ins
        ),
    )
    return replace(factor, fn=fn, inputs=tuple(a for a in ins if a is not None))


def cut(pb, schedule, beside=()) -> Cut:
    """Compile each derived field's scheduled placement and every alias class.
    `beside`: the refusals of a boundary, raised before one is derived."""
    if isinstance(schedule.eliminate, Proposed):  # (the order `lower` reads in it)
        schedule = replace(schedule, eliminate=schedule.eliminate.order)
    fs = pb.of(Factor)
    pairs = {f: aliases(pb, f, relative) for f in fs}
    asked, placements = dict(schedule.derived), {}
    for field in pb.of(Derived):
        found = any(a.a.field is field for ps in pairs.values() for a in ps)
        place = asked.get(field, Placement.CUT if found else Placement.SOURCE)
        if place is Placement.CUT and not found:
            why = "the IR finds no relative alias of this derived field"
            raise Refused(
                [Refusal("setting", where(field), "CUT", why, "choose IMAGE or SOURCE")]
            )
        eliminated = set(analysis.elimination(pb, schedule.eliminate))
        hidden = [
            a.field
            for a in leaves(At(field, Path(field.space)))
            if a.field in eliminated
        ]
        if hidden and place is not Placement.SOURCE:
            why = "the derived coordinates hide eliminated sources: " + ", ".join(
                map(where, hidden)
            )
            raise Refused(
                [Refusal("setting", where(field), place.name, why, "choose SOURCE")]
            )
        placements[field] = place
    cuts = (placements[x.a.field] for ps in pairs.values() for x in ps)
    ins = (placements.get(a.field, Placement.SOURCE) for f in fs for a in f.inputs)
    if beside and (Placement.CUT in cuts or set(ins) - {Placement.SOURCE}):
        raise Refused(list(beside))  # (where the loop below makes a boundary)
    boundaries, images, factors, mapped = [], {}, {}, {}
    for f in fs:
        reads = {}
        for alias in pairs[f]:
            if placements[alias.a.field] is Placement.CUT:
                b = _boundary(pb, alias.a.field, Placement.CUT, alias)
                boundaries.append(b)
                path = (
                    Path(f.space, (f.space.left,))
                    if b.field.space is not f.space
                    else Path(f.space)
                )
                reads[alias.a], reads[alias.b] = None, At(b.field, path)
        for a in f.inputs:
            if (
                a in reads
                or placements.get(a.field, Placement.SOURCE) is Placement.SOURCE
            ):
                continue
            if a.field not in images:
                images[a.field] = _boundary(pb, a.field, Placement.IMAGE)
                boundaries.append(images[a.field])
            reads[a] = At(images[a.field].field, a.path)
        factors[f] = _rewrite(f, reads) if reads else f
        mapped[f] = tuple((read(a.field, a.path), b) for a, b in reads.items())
    return Cut(tuple(placements.items()), factors, tuple(boundaries), mapped)


@dataclass(frozen=True, eq=False)
class CutClass:
    """One stored class: its code, kept edge indices and source reads in block order."""

    code: int
    edges: np.ndarray
    live: tuple
    columns: np.ndarray
    first: int


@dataclass(frozen=True, eq=False)
class CutChunk:
    """A chunk's map indices, source columns and shape (V, R, Pw)."""

    index: np.ndarray
    column: np.ndarray
    shape: tuple


@dataclass(frozen=True, eq=False)
class CutTables:
    """Host arrays for a cut, with source blocks numbered by class then edge.

    `code` keeps the IR's classes. `classes` merges equal retained expressions.
    `block` and `column` are kept edge x source slot, -1 at absent or folded slots.
    `fold` is (destination, source) in the uncoalesced block numbering. It records
    the sum that must precede products. `storage` maps storage slots to kept edges.
    No derivative is computed here. Each class reads the alias's existing normal form.
    """

    code: np.ndarray
    classes: tuple
    block: np.ndarray
    column: np.ndarray
    fold: tuple
    storage: np.ndarray

    def chunk(self, slots, padding) -> CutChunk:
        """Map indices, source columns and shape at storage `slots` (sets x edges).

        Slot zero is the host identity. Padding repeats a set's first source column
        or its supplied physical provenance when it has no live source.
        """
        slots = np.asarray(slots, np.int64)
        S, V = slots.shape
        kept = self.storage[slots]
        blk, col = self.block[kept], self.column[kept]
        blk, col = (np.where(kept[:, :, None] >= 0, x, -1) for x in (blk, col))
        R = self.block.shape[1]
        flat = col.reshape(S, V * R)
        order = np.argsort(flat, axis=1, kind="stable")
        sorted_ = np.take_along_axis(flat, order, 1)
        new = sorted_ >= 0
        new[:, 1:] &= sorted_[:, 1:] != sorted_[:, :-1]
        rank = np.cumsum(new, 1) - 1
        Pw = int(new.sum(1).max(initial=0))
        place = np.empty_like(rank)
        np.put_along_axis(place, order, rank, 1)
        first = np.full((S, Pw), -1, np.int64)
        i, j = np.nonzero(new)
        first[i, rank[i, j]] = sorted_[i, j]
        if Pw:
            pad = np.where(first[:, 0] < 0, padding, first[:, 0])
            first = np.where(first < 0, pad[:, None], first)
        idx = np.full((S, V + 1, Pw), -1, np.int64)
        s, v, r = np.nonzero(blk >= 0)
        idx[s, v + 1, place[s, v * R + r]] = blk[s, v, r]
        return CutChunk(idx, first, (V, R, Pw))


def prepare_tables(
    checked_inputs, alias, *, columns, kept, slots, size, own=False
) -> CutTables:
    """Map an IR alias to source blocks at an executor's chosen columns and slots.

    `columns`: {field: first physical column}. `kept`: alias-space rows in edge
    order. `slots`: their storage slots, in a storage of `size`. No layout decision
    or runtime import lives here. Sources free in any entered phase retain full
    tangent blocks. With `own`, only the source's own holds limit support.
    The pinned site uses this support and applies phase holds after mapping.
    """
    space, codes = analysis.classify(checked_inputs, alias)
    code = codes[np.asarray(kept, np.int64)]
    sides = tuple((through(alias.a, x), through(alias.b, x)) for x in alias.sources)
    # Reuse a class when sharing only identifies retained operands, without changing
    # its existing normal form. Its shared operands are folded by physical identity.
    stored = code.copy()
    for c in np.unique(code):
        reads = {a for a, _ in alias.kinds[c]}
        gone = sum(
            1 << k for k, pair in enumerate(sides) if not reads.intersection(pair)
        )
        same = {b: a for k, (a, b) in enumerate(sides) if c >> k & 1}
        renamed = tuple((same.get(a, a), inv) for a, inv in alias.kinds[gone])
        if renamed == alias.kinds[c]:
            stored[code == c] = gone
    phases = (None,) if own else analysis.entered(checked_inputs.pb)
    moving = {
        x.field: any(
            not analysis.mask(checked_inputs, x.field, p, own=own).all() for p in phases
        )
        for x in alias.sources
        if isinstance(x.field, (Var, Landmark))
    }
    classes, first, width, dst, src = [], 0, 0, [], []
    for c in np.unique(stored):
        edges = np.flatnonzero(stored == c)
        live = set(alias.live(int(c), lambda f: moving[f]))
        live = tuple(dict.fromkeys(a for pair in sides for a in pair if a in live))
        cols = np.empty((len(edges), len(live)), np.int64)
        for k, a in enumerate(live):
            path = Path(space, a.path.maps[space is not alias.factor.space :])
            rows = checked_inputs.resolve(path)[np.asarray(kept, np.int64)[edges]]
            cols[:, k] = columns[a.field] + types.tangent(a.field.type) * rows
        classes.append(CutClass(int(c), edges, live, cols, first))
        # A repeated physical source is folded once, before a consumer squares it.
        for k, a in enumerate(live):
            earlier = [j for j, b in enumerate(live[:k]) if a.field is b.field]
            repeated = np.zeros(len(edges), bool)
            for j in earlier:
                same = (cols[:, k] == cols[:, j]) & ~repeated
                at = first + np.flatnonzero(same) * len(live)
                dst.extend(at + j)
                src.extend(at + k)
                repeated |= same
        first += len(edges) * len(live)
        width = max(width, len(live))
    block, column = (np.full((len(code), width), -1, np.int64) for _ in range(2))
    for c in classes:
        n = len(c.live)
        block[c.edges, :n] = (
            c.first + np.arange(len(c.edges) * n).reshape(-1, n) if n else -1
        )
        column[c.edges, :n] = c.columns
    fold = tuple(np.asarray(x, np.int64) for x in (dst, src))
    drop = np.isin(block, fold[1])
    block[drop], column[drop] = -1, -1
    storage = np.full(size, -1, np.int64)
    storage[slots] = np.arange(len(code))
    return CutTables(code, tuple(classes), block, column, fold, storage)
