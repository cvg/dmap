# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Where an elimination's products lie at prepare: the block sets of a `Batch`, their
`Layout` over a problem's checked inputs, its classes of sets (`Class`) and the ranges
of a class held at a time (`chunks`).

An eliminated row couples the unknown blocks its observations read. A batch says which
rows share one block set: those its `key` path sends to one row (the identity: a set
per eliminated row, its observations' pairs of blocks). A set holds each block its
rows' observations read, once, so its products are one square of blocks whatever the
number of rows it owns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...errors import Refusal, Refused
from ...ir import analysis
from ...ir.nodes import At, Path
from .nodes import Blocks, Buffer, Count, Extent, Hoisted, Reduced, Resource
from .nodes import Rows, Scalar


@dataclass(frozen=True)
class Slot:
    """An unknown block a reader of the eliminated field reads: `at` from the reader's
    space, `via` the reader's path to the eliminated row, `comps` the block's columns
    (its field's free components, in order)."""

    at: At
    via: Path
    comps: tuple


@dataclass(frozen=True)
class Batch:
    """`key`: the path from the eliminated field's space to the row owning a block set;
    `slots`: the blocks its readers read; `placed`: the field whose blocks a class of
    sets pads to its most (None: none, a class's sets hold equally many blocks)."""

    key: Path
    slots: tuple
    placed: object = None


@dataclass(frozen=True, eq=False)
class Class:
    """The block sets one launch shape serves: each holds `own` blocks of the fields
    that are not the batch's placed one, at most `placed` of that one and at most
    `rows` eliminated rows; `sets` in the order of their first eliminated row."""

    own: int
    sets: np.ndarray
    placed: int
    rows: int

    @property
    def blocks(self) -> int:
        """The side of a set's square of blocks, the placed ones padded."""
        return self.own + self.placed


@dataclass(frozen=True)
class Chunk:
    """The sets [first, last) of the class `cls` whose rows are held at a time."""

    cls: int
    first: int
    last: int


class Layout:
    """A batch over the checked rows: `set` the set of each eliminated row; `fields` the
    slots' fields; `block` (sets, most, 2) each set's blocks, (its field's place in
    `fields`, its row) sorted, -1 past its last; `classes` (`Class`), by their own
    blocks ascending; `place(slot)` each observation's block's place in its set.

    A set's blocks are found over the fewest rows that give them: a join's side where
    the batch is keyed by the join's key (the set of a side's row is its key), the
    key's own rows where a read passes them, else each observation."""

    def __init__(self, batch: Batch, checked_inputs):
        self.batch, self.checked_inputs, self._places = batch, checked_inputs, {}
        self.set, n = (
            checked_inputs.resolve(batch.key),
            checked_inputs.size(batch.key.end),
        )
        self.fields = tuple(dict.fromkeys(s.at.field for s in batch.slots))
        self._wide = 1 + max(
            (checked_inputs.size(f.space) for f in self.fields), default=0
        )
        head, values, lengths = checked_inputs.runs(batch.key)
        self._rows = np.zeros(n, np.int64)
        np.add.at(self._rows, values, lengths)
        codes = [self._code(s, *self._pairs(s)) for s in batch.slots]
        # The placement search needs sorted codes. Sort the concatenation in
        # place and retain one of each, avoiding a hash table of all live blocks.
        ordered = np.concatenate(codes or [np.zeros(0, np.int64)])
        ordered.sort()
        first = np.ones(len(ordered), dtype=bool)
        first[1:] = ordered[1:] != ordered[:-1]
        self._codes = ordered[first]
        rest, row = np.divmod(self._codes, self._wide)
        of, field = np.divmod(rest, max(len(self.fields), 1))
        per = np.bincount(of, minlength=n)
        self._first = np.cumsum(per) - per
        self.block = np.full((n, int(per.max(initial=0)), 2), -1)
        self.block[of, np.arange(len(of)) - self._first[of]] = np.stack([field, row], 1)
        placed = np.zeros(n, np.int64)
        if batch.placed in self.fields:
            there = self.fields.index(batch.placed)
            placed = np.bincount(of[field == there], minlength=n)
        own, order = per - placed, np.full(n, len(self.set))
        # (a set's first row heads one of its runs)
        head = head[: len(self.set)][::-1]
        order[self.set[head]] = head
        classes = []
        for k in np.unique(own[per > 0]):
            sets = np.flatnonzero((own == k) & (per > 0))
            sets = sets[np.argsort(order[sets], kind="stable")]
            most = int(placed[sets].max()), int(self._rows[sets].max())
            classes.append(Class(int(k), sets, *most))
        self.classes = tuple(classes)

    def _code(self, s: Slot, sets: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """One integer per (set, field, row) of `s`, ascending as the three sort."""
        at = sets * len(self.fields) + self.fields.index(s.at.field)
        return at * self._wide + rows

    def _pairs(self, s: Slot, path: Path | None = None) -> tuple:
        """(the set, the block's row) of `s` over the rows that give every pair;
        `path`: the row its read passes there, in the block's place."""
        path = s.at.path if path is None else path
        checked_inputs, key, j = self.checked_inputs, self.batch.key, path.start
        maps, live = path.maps, self._rows > 0
        side = maps[0].of[1] if maps and maps[0].of else None
        if side is not None and len(j.on) == 1 and j.on[0][1] == key:
            if s.via != Path(j, (j.right,)):
                side = None
        elif j is key.start and not s.via.maps:
            side, j = 1, None
        else:
            side = None
        if side is None:  # each observation's
            return self.set[checked_inputs.resolve(s.via)], checked_inputs.resolve(path)
        if j is not None:
            ka, _ = checked_inputs.keys(j)
            live = live & (np.bincount(ka, minlength=len(live)) > 0)
            on, start, maps = j.on[0][side], (j.a, j.b)[side], maps[1:]
        else:
            on, start = key, key.start
        if on.maps and maps[: len(on.maps)] == on.maps:  # read at the key's rows
            sets = np.flatnonzero(live)
            return sets, checked_inputs.resolve(Path(on.end, maps[len(on.maps) :]))[
                sets
            ]
        sets, rows = (
            checked_inputs.resolve(on),
            checked_inputs.resolve(Path(start, maps)),
        )
        keep = live[sets]
        return sets[keep], rows[keep]

    def place(self, s: Slot) -> np.ndarray:
        """Each observation of `s`'s reader: its block's place in its set (made at
        the first call: a keyed batch's kernels never ask)."""
        if s not in self._places:
            sets = self.set[self.checked_inputs.resolve(s.via)]
            code = self._code(s, sets, self.checked_inputs.resolve(s.at.path))
            self._places[s] = np.searchsorted(self._codes, code) - self._first[sets]
        return self._places[s]

    def place_at(self, s: Slot, at) -> np.ndarray:
        """`place(s)` at the observations `at` alone (`CheckedInputs.take`)."""
        take = self.checked_inputs.take
        sets = self.set[take(s.via, np.asarray(at, np.int64))]
        code = self._code(s, sets, take(s.at.path, np.asarray(at, np.int64)))
        return np.searchsorted(self._codes, code) - self._first[sets]

    def cross_entries(self, columns) -> int:
        """Live retained columns over the batch's rows, before padding. Count
        each block once per eliminated row, even if many slots address it."""
        free = dict(columns)
        widths = np.array([len(free[f]) for f in self.fields] + [0], np.int64)
        return int(self._rows @ widths[self.block[:, :, 0]].sum(axis=1))

    def slots(self) -> int:
        """The blocks of every set, each class's padded to its most."""
        return sum(c.blocks * len(c.sets) for c in self.classes)

    def pairs(self) -> int:
        """The blocks of every set's square."""
        return sum(c.blocks**2 * len(c.sets) for c in self.classes)

    def placed(self, reads: tuple) -> int:
        """The rows the sets reach through `reads` (slots: the placed field's reads,
        with a column or none)."""
        return len(self._reached(reads))

    def _reached(self, reads: tuple) -> np.ndarray:
        rows = [self._pairs(s)[1] for s in reads]
        return np.unique(np.concatenate(rows)) if rows else np.zeros(0, np.int64)

    def moving(self, reads: tuple, field) -> int:
        """Of the rows `placed` counts, those `field`'s own holds at prepare do not hold
        whole (the constant rows alone, no phase's holds)."""
        held = analysis.mask(self.checked_inputs, field, own=True)[self._reached(reads)]
        return int((~held.all(1)).sum())

    def shared(self, reads: tuple, at: tuple) -> int:
        """How many more rows the placed field's `reads` pass at `at` (per read, the
        path to the row its block is read at: a slot's) than rows they reach: 0 where
        every reached row is read at one row alone (each view its own camera)."""
        rows = [self._pairs(s, p)[1] for s, p in zip(reads, at, strict=True)]
        passed = len(np.unique(np.concatenate(rows))) if rows else 0
        return passed - self.placed(reads)

    def held(self, reads: tuple, field, phase) -> np.ndarray:
        """(the rows `placed` counts, ascending; `field`'s tangent) bool: held in the
        phase of index `phase` (None: the problem declares none) under the checked
        masks (`analysis.mask`: its holds at prepare, the gauge's, the phase's)."""
        return analysis.mask(self.checked_inputs, field, phase)[self._reached(reads)]

    def freed(self, reads: tuple, field) -> int:
        """Of the rows `placed` counts, those with a component of `field` free in
        some phase the solve enters (`analysis.entered`: a phase of no iteration
        frees nothing)."""
        on = analysis.entered(self.checked_inputs.pb)
        held = np.logical_and.reduce([self.held(reads, field, k) for k in on])
        return int((~held).any(1).sum())


def chunks(classes: tuple, budget: int | None, per_set: tuple) -> tuple:
    """The chunks of `classes`, class by class: each whole without `budget`, else its
    sets in ranges under `budget` bytes where one set of a class holds its `per_set`
    (a, p): a bytes in the arena every chunk shares (the largest range's) and p in its
    products, formed beside it. A range holds budget // (a + p) sets, at most the
    class's, then at most (budget - A) // p for the arena A = max sets x a; where that
    leaves a class none, A = budget - max p and a range holds min(A // a,
    (budget - A) // p). Refused by name: a class whose one set passes the budget, and
    classes one arena cannot serve."""
    sizes = [len(c.sets) for c in classes]
    if budget is not None:
        at = f"Storage.workspace_bytes={budget}"
        why = "a chunk is a range of whole block sets"
        for c, (a, p) in zip(classes, per_set):
            if a + p > budget:
                what = f"one block set of {c.own} own blocks holding {a + p} bytes"
                change = f"workspace_bytes >= {a + p}, or fewer rows per set"
                raise Refused([Refusal("not_built", at, what, why, change)])
        sizes = [min(n, budget // (a + p)) for n, (a, p) in zip(sizes, per_set)]
        arena = max((n * a for n, (a, _) in zip(sizes, per_set)), default=0)
        sizes = [min(n, (budget - arena) // p) for n, (_, p) in zip(sizes, per_set)]
        if 0 in sizes:  # a class's products past what another's range leaves
            arena = budget - max(p for _, p in per_set)
            sizes = [
                min(len(c.sets), arena // a, (budget - arena) // p)
                for c, (a, p) in zip(classes, per_set)
            ]
        if 0 in sizes:
            need = max(a for a, _ in per_set) + max(p for _, p in per_set)
            what = "classes of block sets sharing the chunks' arena"
            why = "a class's products are formed beside the largest range's arena"
            raise Refused(
                [Refusal("not_built", at, what, why, f"workspace_bytes >= {need}")]
            )
    return tuple(
        Chunk(i, c0, min(c0 + n, len(c.sets)))
        for i, (c, n) in enumerate(zip(classes, sizes))
        for c0 in range(0, len(c.sets), n)
    )


def extent(b: Buffer) -> Extent:
    """The blocks `b` holds, by its port: its field, factor or side's rows, its batch's
    sets' blocks or their squares, the reduced unknowns to its rank, one for a scalar
    (a `Resource` is its implementation's: no extent)."""
    p = b.port
    if isinstance(p, Blocks):
        return Extent.of(Count("pairs" if p.rank == 2 else "slots", (p.batch,)))
    if isinstance(p, Reduced):
        rows = (Extent.of(Count("size", (f.space,))) * len(c) for f, c in p.columns)
        n = sum(rows, Extent())
        return n * n if p.rank == 2 else n
    if isinstance(p, Scalar):
        return Extent.of(1)
    if isinstance(p, Resource):
        raise TypeError(f"the buffer of {p} has no extent: its implementation's")
    if isinstance(p, Hoisted):
        return Extent.of(Count("size", (p.space,)))
    space = p.factor.space if isinstance(p, Rows) else p.field.space
    return Extent.of(Count("size", (space,)))


class Env:
    """The checked inputs as an extent or an evaluator reads them: sizes, a path's
    rows, a batch's layout (each made once)."""

    def __init__(self, checked_inputs):
        self.checked_inputs, self.pb, self._layouts = (
            checked_inputs,
            checked_inputs.pb,
            {},
        )

    def size(self, space) -> int:
        return self.checked_inputs.size(space)

    def layout(self, batch: Batch) -> Layout:
        if batch not in self._layouts:
            self._layouts[batch] = Layout(batch, self.checked_inputs)
        return self._layouts[batch]

    def bytes(self, b: Buffer) -> int:
        """The bytes of `b` over the checked rows."""
        entries = extent(b).at(self) * math.prod(b.block)
        return entries * np.dtype(b.dtype.value).itemsize
