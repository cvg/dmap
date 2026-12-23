# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Bound-domain tables of the dense classes, from the checked inputs: no scene-specific
topology or geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dsolve.ir.inputs import compresses, shared
from dsolve.ir import segments
from dsolve.ir.segments import Segments
from dsolve.ir.shared import Made

from . import regular
from .members import fact


@dataclass(frozen=True, eq=False)
class Certificate:
    """What proved a factor's classes, for its owner facts (`owned.table`), stored at
    `memo[factor, via]`: `classes`, a class an edge of the join `via` starts at, whose
    owner runs are the join's (`edge_classes`, `runs` None), or a class a run of the
    batch key, those runs one member an owner (`key_classes`, `runs`). `key`: the
    batch key, where it declares ordered owners (`regular.declared`)."""

    checked: object
    via: object
    classes: np.ndarray
    runs: tuple | None = None
    key: object = None


def proved(writers):
    """The writers [(name, the positions it stores to)] none of whose positions has a
    second store, its own or another writer's: their stores need no atomic (a writer
    with no position among them: it stores nothing). Writers of a declared class's
    runs: `regular.writers`."""
    places = [isinstance(x, regular.Places) for _, x in writers]
    if not writers or any(places) and not all(places):  # (mixed: none proved)
        return set()
    if all(places):
        return regular.writers(writers)
    ordered = np.concatenate([x for _, x in writers])
    ordered.sort()
    # searchsorted finds the first store, so only its next neighbor matters.
    repeated = np.zeros(len(ordered), dtype=bool)
    repeated[:-1] = ordered[:-1] == ordered[1:]
    if not repeated.any():
        return {name for name, _ in writers}
    return {name for name, x in writers if not repeated[ordered.searchsorted(x)].any()}


def held(tables):
    """The bytes of the device tensors of a setup's tables and buffers."""
    seen = {}

    def walk(x):
        if torch.is_tensor(x):
            storage = x.untyped_storage()
            seen[storage.data_ptr()] = storage.nbytes()
        elif isinstance(x, (dict, list, tuple)):
            for v in x.values() if isinstance(x, dict) else x:
                walk(v)

    walk(tables)
    return sum(seen.values())


def distinct(keys):
    """(the distinct rows of `keys`, each row's index among them)."""
    if not keys.size:
        rows, of = np.unique(keys, axis=0, return_inverse=True)
        return rows, of.reshape(-1)
    # Sort integer columns directly, avoiding a structured comparison per row.
    rank = np.lexsort(keys.T[::-1])
    rows = keys[rank]
    first = np.r_[True, (rows[1:] != rows[:-1]).any(axis=1)]
    of = np.empty_like(rank)
    of[rank] = np.cumsum(first) - 1
    return rows[first], of


class Members:
    """The rows of each class, class by class: `rows` the rows in class order (their
    own order within a class), `first` and `count` each class's range in it."""

    def __init__(self, of, classes):
        self.of, self.rows = of, np.argsort(of, kind="stable")
        self.count = np.bincount(of, minlength=classes)
        self.first = np.cumsum(self.count) - self.count

    @property
    def form(self):
        """`rows` as a reader of forms reads them (`RunMembers.form`)."""
        return self.rows

    def tiles(self, size):
        """(class, first position, rows) of each tile of at most `size` rows of one
        class: what one program contracts."""
        return regular.tiles(self.first, self.count, size)


#: RunMembers' cost, measured (a least-squares fit over ten shapes of 1 to 20,000
#: owners a run): 6.4 us a run, 1.6 to 2 us a class block of a run, 1.9 ns an
#: observation. Members sorts the gathered codes in 4.5 ns an observation at the
#: fastest (sorted codes, 16 to 33 ns cyclic or random). Ordered runs place the
#: classes where 8 us a run and 2 us a block cost no more than the 2.6 ns an
#: observation they save (`join_members`).
RUN_SECONDS, BLOCK_SECONDS, SAVED_SECONDS = 8e-6, 2e-6, 2.6e-9


def join_members(checked, j, edge_of, classes, memo=None, declared=False):
    """The members of a join's edge classes: placed by its ordered runs where
    their Python passes cost no more (`RUN_SECONDS`), else sorted from the codes
    of its expanded left side. A declared class's (`regular`): its runs' form."""
    runs = checked.join_runs(j, memo)
    if runs is not None:
        _, lengths, _, widths = runs
        blocks = np.minimum(widths, classes).sum()  # (a run's blocks: its classes)
        cost = RUN_SECONDS * len(lengths) + BLOCK_SECONDS * blocks
        if declared or cost <= SAVED_SECONDS * (lengths @ widths):
            return RunMembers(runs, edge_of, classes, declared)
    return Members(edge_of[checked.table(j.left)], classes)


def member_rows(runs, edge_of, first):
    """`RunMembers`' rows (a `shared.producer`): each class's observations from its
    `first` place on, a run's edge list sorted by class once."""
    _, lengths, edges, widths = runs
    rows = np.empty(lengths @ widths, np.int64)
    write, offset = first.copy(), 0
    for n, edge, width in zip(lengths, edges, widths):
        pattern = edge_of[edge]
        order = np.argsort(pattern, kind="stable")
        cut = np.flatnonzero(np.diff(pattern[order])) + 1
        base = np.arange(offset, offset + n * width, width) if n and width else ()
        for pos in np.split(order, cut) if len(base) else ():
            cls = pattern[pos[0]]
            end = write[cls] + n * len(pos)
            dest = rows[write[cls] : end].reshape(n, len(pos))
            np.add(base[:, None], pos, out=dest)
            write[cls] = end
        offset += n * width
    return rows


def member_form(runs, edge_of):
    """`member_rows` as the form the runs are the facts of (`segments`, a
    `shared.producer`): class by class and run by run in a class, a segment the
    observations a run holds of a class. A block is an owner of the run, a place an
    edge of the class in the run's list, in the list's order. One stable sort of
    the listed edges by class (`Members`' own sort, of no more entries than its):
    no pass a run, no row made."""
    _, lengths, edges, widths = runs
    run = np.repeat(np.arange(len(widths)), widths)  # (the run of each listed edge)
    place = np.arange(len(run)) - (np.cumsum(widths) - widths)[run]
    cls = edge_of[np.concatenate([*edges, widths[:0]])]
    order = np.argsort(cls, kind="stable")  # (a class's edges: run by run, in order)
    run, cls = run[order], cls[order]
    new = np.r_[True, (run[1:] != run[:-1]) | (cls[1:] != cls[:-1])][: len(run)]
    cut = np.flatnonzero(new)
    count, run = np.diff(np.r_[cut, len(run)]), run[cut]
    first = np.cumsum(lengths * widths) - lengths * widths  # (a run's observations)
    at = np.concatenate([[0], np.cumsum(lengths[run] * count)])
    return Segments(at, first[run], widths[run], count, None, place[order], cut)


class RunMembers:
    """Stable observation ranges of edge classes in an ordered join. A run's edge
    list is sorted by class once, and each class's rows are written from one array
    of the run's first observations: no temporary longer than the run's owners.
    `rows` is made when read first (`shared.Made`): a table of it may be found.
    `form`: the rows as a reader of forms reads them, their form where the runs
    compress (`member_form`, `inputs.compresses`)."""

    def __init__(self, runs, edge_of, classes, form=False):
        _, lengths, edges, widths = runs
        edge_of = np.asarray(edge_of)
        of = edge_of[np.concatenate([*edges, widths[:0]])]
        count = np.bincount(of, np.repeat(lengths, widths), classes)
        self.count = count.astype(np.int64)  # (exact: whole numbers below 2^53)
        self.first = np.cumsum(self.count) - self.count
        at = runs, edge_of, self.first  # (a caller's own runs: made here)
        made = type(runs) is Made or form  # (a declared class's: read off its form)
        self.rows = Made(member_rows, *at) if made else member_rows(*at)
        self.form = self.rows
        if compresses(runs) or (form and widths.sum() > 0):
            self.form = Made(member_form, *at[:2]) if made else member_form(*at[:2])

    def tiles(self, size):
        """`Members.tiles`, made where read first (`Made`: a fold's own)"""
        return Made(regular.triples, self.first, self.count, size)


def compact(field, tangent):
    """The space reserved by a compact class for each block in any phase."""
    return np.where(field >= 0, np.asarray(tangent)[field], 0)


class SetClasses(Members):
    """A layout's block sets by the blocks they hold. `col` (classes, most*w): the
    reduced column of each column of a class's square, -1 where padded; the members
    are the eliminated rows (`of`: each one's class). `tangent` (each field's, compact
    columns): a block holds its type's tangent in every phase, its held components
    first, so a class ends on a free column and every phase's classes are as wide;
    `rank`: a w-wide block's position's there. Where the batch key declares
    ordered owners and the classes of its runs ascend, the members are the runs'
    (`regular.RunClasses`), else `why` says why not (None: undeclared)."""

    def __init__(self, lay, spans, w, preserve_keys=False, tangent=None):
        keys = lay.block.reshape(len(lay.block), -1)
        blocks, of = (keys, np.arange(len(keys))) if preserve_keys else distinct(keys)
        field, row = blocks.reshape(len(blocks), -1, 2).transpose(2, 0, 1)
        first = np.array([spans[f][0] for f in lay.fields])
        wide = np.array([len(spans[f][1]) for f in lay.fields])[field][:, :, None]
        local = np.arange(w)
        col = first[field][:, :, None] + row[:, :, None] * wide + local
        col = np.where((local < wide) & (field >= 0)[:, :, None], col, -1)
        self.col, self.rank = col.reshape(len(blocks), -1), None
        if tangent is not None:
            size = compact(field, tangent)
            at = size.cumsum(1)[:, :, None] - wide + local
            rank = np.where(col >= 0, at, -1).reshape(len(blocks), -1)
            b, p = np.nonzero(rank >= 0)
            packed = np.full((len(blocks), size.sum(1).max(initial=0)), -1, np.int64)
            packed[b, rank[b, p]] = self.col[b, p]
            self.col, self.rank = packed, rank
        self.why = self.runs = None
        if regular.declared(lay.batch.key):
            start, value, length = lay.checked_inputs.runs(lay.batch.key)
            cls, n = of[np.asarray(value)], len(lay.set)
            self.why = regular.why_not(lay.batch.key, start, length, cls, n)
            if self.why is None:
                self.runs = regular.RunClasses(length, cls, len(blocks), value)
                self.of, self.rows, self.count = (
                    self.runs.of,
                    self.runs.rows,
                    self.runs.count,
                )
                self.first = self.runs.first
                return
        super().__init__(of[np.asarray(lay.set)], len(blocks))


def columns(env, port, reduced):
    """(observations, columns): the reduced column of each column of a `Rows` port, on
    the host (`plan.torch.Bind.columns` builds the same table on the device)."""
    from dsolve.compiler.plan.trace import traced

    t, spans = traced(port.factor), env.spans(reduced)
    out = [np.zeros((env.size(port.factor.space), 0), np.int64)]
    for i, comps in port.cols:
        first, free = spans[t.ins[i].at.field]
        local = np.array([free.index(c) for c in comps])
        out.append(
            first
            + env.checked_inputs.resolve(t.ins[i].at.path)[:, None] * len(free)
            + local
        )
    return np.concatenate(out, 1)


def padded(n):
    return max(16, 1 << (n - 1).bit_length())


def _no(said, proof, why):
    """None: `proof` does not apply, `why` added to `said` (None: not asked)."""
    if said is not None:
        said.append(f"{proof}: {why}")


def retained_reads(key, via, reads, *, join):
    """Why retained reads cannot be grouped by left edge or owner key."""
    from dsolve.ir.nodes import Join, Path

    if join:
        j = via.start
        if not isinstance(j, Join) or len(j.on) != 1:
            return "its space is no join of one key"
        if j.on[0][1] != key:
            return "its batch is not keyed by its join's key"
        if via != Path(j, (j.right,)):
            return "its row is not read off the join's right"
        if any(not at.path.maps or at.path.maps[0] != j.left for at in reads):
            return "a retained read does not pass the join's left"
    else:
        if via.maps or via.start is not key.start or not key.maps:
            return "its rows are no keyed batch's rows"
        if any(
            at.path.start is not key.start or at.path.maps[: len(key.maps)] != key.maps
            for at in reads
        ):
            return "a retained read does not pass the key"


def edge_classes(env, port, reduced, lay, via, sets, w, certificates=None, said=None):
    """Prove a join's retained signature factors through its left (edge) side.

    The right-side key owns each eliminated row; every row with that key must
    have one retained class. No observation-wide column signature is formed.
    Return None if the proof does not apply, preserving the generic fallback, and
    say why in `said` (a list: EXPLAIN's).
    """
    from dsolve.compiler.plan.trace import traced
    from dsolve.ir.nodes import Path

    j, key = port.factor.space, lay.batch.key
    t, spans = traced(port.factor), env.spans(reduced)
    reads = [(t.ins[i].at, cs) for i, cs in port.cols]
    why = retained_reads(key, via, (at for at, _ in reads), join=True)
    if why:
        return _no(said, "edge classes", why)
    lo = np.full(len(lay.block), len(sets.count), np.int64)
    hi = np.full(len(lay.block), -1, np.int64)
    if sets.runs is not None:  # (a run's key, its class: `SetClasses`)
        lo[sets.runs.values] = hi[sets.runs.values] = sets.runs.cls
    else:
        np.minimum.at(lo, lay.set, sets.of)
        np.maximum.at(hi, lay.set, sets.of)
    if np.any((hi >= 0) & (lo != hi)):
        return _no(said, "edge classes", "a key's rows are of two classes")
    edge_key = env.checked_inputs.resolve(j.on[0][0])
    edge_class = hi[edge_key]
    live = edge_class >= 0  # (an edge of a key no row has: no member, no class)
    if not live.any():
        return _no(said, "edge classes", "no edge's key has a row")
    columns, positions = [], []
    blocks = lay.block[edge_key]
    for at, cs in reads:
        first, free = spans[at.field]
        row = env.checked_inputs.resolve(Path(j.a, at.path.maps[1:]))
        columns.extend(first + row * len(free) + free.index(c) for c in cs)
        match = (blocks[:, :, 0] == lay.fields.index(at.field)) & (
            blocks[:, :, 1] == row[:, None]
        )
        if np.any(match[live].sum(1) != 1):
            return _no(said, "edge classes", "an edge's block is not once in its set")
        pos = np.argmax(match, axis=1) * w
        positions.extend(pos + free.index(c) for c in cs)
    keys, of = distinct(np.stack([*columns, edge_class], 1)[live])
    edge_of = np.zeros(len(live), np.int64)
    edge_of[live] = of
    # Each emitted class has one positional map, proved independently of columns.
    place = np.array(positions, np.int64).reshape(-1, len(live)).T
    _, first = np.unique(of, return_index=True)
    first = np.flatnonzero(live)[first]
    if not np.array_equal(place[live], place[first][of]):
        return _no(said, "edge classes", "one class's edges place blocks differently")
    if shared(certificates) is not None:
        edge_of.setflags(write=False)
        declared = key if sets.runs is not None else None
        at = (env.checked_inputs, via, edge_of, None, declared)
        certificates[port.factor, via] = Certificate(*at)
    at = (env.checked_inputs, j, edge_of, len(keys), certificates)
    members = join_members(*at, declared=sets.runs is not None)
    return keys, members, place[first]


def key_classes(env, port, reduced, lay, via, sets, certificates=None, said=None):
    """Prove the classes of a factor whose rows are the eliminated rows (`via` the
    eliminated space with no map: one row an owner, in order) and each of whose
    retained reads passes the batch's key first.

    A row's block set is its key's (`Layout.set`) and each of its columns is the
    key's row of the read's rest, so its signature is its key's: the classes are
    the distinct signatures of the key's runs, no row-wide signature is formed.
    Return None if the proof does not apply (or the runs do not compress),
    preserving the generic fallback, and say why in `said` (`edge_classes`).
    """
    from dsolve.compiler.plan.trace import traced
    from dsolve.ir.inputs import RUN_MEMBERS
    from dsolve.ir.nodes import Path

    key, checked = lay.batch.key, env.checked_inputs
    t, spans = traced(port.factor), env.spans(reduced)
    reads = [(t.ins[i].at, cs) for i, cs in port.cols]
    why = retained_reads(key, via, (at for at, _ in reads), join=False)
    if why:
        return _no(said, "key runs", why)
    start, value, length = checked.runs(key)
    # The key's path in the declaration. A projection belongs to its join and side.
    index = checked.pb.nodes.index
    subject = tuple((index(m.of[0]), m.of[1]) if m.of else index(m) for m in key.maps)
    if fact("key runs", subject, None if len(start) else "its key has no run", "off"):
        return _no(said, "key runs", "its key has no run")  # (a need: no run, no class)
    if fact(
        "key runs.size", subject, len(sets.of) < RUN_MEMBERS * len(start), "prefer"
    ):
        why = f"its key's runs hold fewer than {RUN_MEMBERS} rows on average"
        return _no(said, "key runs", why)
    columns = []
    for at, cs in reads:
        first, free = spans[at.field]
        row = checked.resolve(Path(key.end, at.path.maps[len(key.maps) :]))[value]
        columns.extend(first + row * len(free) + free.index(c) for c in cs)
    keys, run_of = distinct(np.stack([*columns, segments.at(sets.of, start)], 1))
    why = "" if sets.runs is None else regular.why_not(key, start, length, run_of)
    if shared(certificates) is not None:
        # (the owner runs of one member an owner: `owned.table`)
        one = np.ones(len(start), np.int64)
        runs = start, length, tuple(np.arange(len(start))[:, None]), one
        run_of.setflags(write=False)
        at = (checked, via, run_of, runs, key if why is None else None)
        certificates[port.factor, via] = Certificate(*at)
    if why is None:  # (the declared rows: a class one range of them)
        return keys, regular.RunClasses(length, run_of, len(keys), value)
    return keys, Members(np.repeat(run_of, length), len(keys))
