# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A dense class's windows under the schedule's workspace bytes (`plan.windows`).

The cross rows of an elimination are the class's large workspace: a row's cross terms
over its class's retained columns. Under a budget the class holds them a window at a
time, in the class-position layout: inside a window a class's rows lie together, a
position's lanes in a row of the class's padded count. A window therefore changes
tables and launch ranges, and no kernel text: the fold and the walk read a row's
place from `EAt`, `EN`, `EWalk` and `ECount`, which are relative to the row's window.

    admit(budget, opt, d, ordered, shape=None)
                refuse by name what a window cannot serve (`chosen`: its choices)
    several(windows, opt, factors)
                refuse by name what several windows cannot serve and one does,
                right after the plan and before any buffer of the elimination
    declaration(sets, col, width, opt, at, dtype, factors) -> plan.windows.Windowed
                the class's rows cut at its classes' ends and at every `schur.row_pad`
                rows of a class, the cross rows a window's (`at` + "E"), the
                class-local sums carried over the whole run (`carried`)
    carried(opt, factors, classes, width, at)
                the class-local sums as `Setup.sums` makes them, by their names
    layout(windows, sets, last, pad, name) -> (EAt, EN, ECount)
                each row's first cross entry and its class's lanes in its window
                (forms: one affine piece a class's rows in a window,
                `segments.pieces`), each window's lanes a class (in fours), with
                the proof that every cross position of a row lies inside its
                window's entries

The windows are ranges of rows, and a window's pivots a range of the pivot rows: the
eliminated rows are in the order of their classes (refused by name otherwise).

Windows and phases reusing cross rows clear them before the fold. A fold that adds
into them needs it. Under a fold that stores (`fold.plain_stores`) it keeps what the
record assumes: the walk's step drops the lane mask (`schur.row_pad`,
`schur.vector_mask`), so it reads the lanes a class pads to and scales them by a
masked pivot, and the record assumes zeros there. Without a budget nothing ever
writes those lanes. In a window another window's rows did: a finite value left there
changes no bit, a value that is not finite reaches the reduced system (measured with
NaN in the buffer).

Class sums span windows. Large sparse systems can recycle completed chunks
(`recycle`), otherwise the assembly merges them after the last window.
Back-substitution takes no window: it recomputes the cross terms from the members,
holds no window buffer, and launches every owner tile at once.

The budget bounds the cross rows and the carried sums. `OUTSIDE` names what the
class holds whatever the window, in EXPLAIN's words.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from dsolve.compiler.plan.windows import Carried, RunPrefix, Sized, Windowed, declare
from dsolve.compiler.generator.applicable import holds
from dsolve.ir import segments, types
from dsolve.errors import Refusal, Refused


#: what an elimination of the class holds outside the budget (EXPLAIN's line)
OUTSIDE = (
    "the pivot rows with their inverses and scales",
    "a row's index tables and the tiles",
    "the lanes a window and class",
    "the cost partials",
    "the inputs and their member-major copies",
    "the reduced system with its gradient and diagonal",
)


def _no(budget: int, what: str, why: str, change: str):
    at = f"Storage.workspace_bytes={budget}"
    raise Refused(
        [Refusal("not_built", at, what, why, change + ", or drop the budget")]
    )


def admit(budget: int, opt, d: int, ordered: bool, shape=None) -> None:
    if d != 1:
        why = "a window's pivots and their inverses are a range of scalar rows"
        _no(budget, f"a pivot of {d} components", why, "eliminate a scalar field")
    if not ordered:
        what = "eliminated rows that are not in the order of their classes"
        why = "a window is a range of rows, and its pivots a range of the pivot rows"
        _no(budget, what, why, "order the eliminated field's rows by block set")
    chosen(opt, budget)


def chosen(opt, budget=None) -> None:
    """`admit`'s choice part (a record's before any structure: its declaration)."""
    why = "a window's cross rows lie class by class, a position's lanes together"
    if opt.form.layout != "classpos":
        change = "form.layout='classpos' with the owner walk (schur.ranges)"
        _no(budget, f"form.layout={opt.form.layout!r}", why, change)
    if opt.fold.owner != "eliminated" or not holds(opt, "backsub.owner"):
        what = f"fold.owner={opt.fold.owner!r}, backsub.owner={opt.backsub.owner!r}"
        why = "a window folds its owners' tiles, and no cross row outlives its window"
        _no(budget, what, why, "the owner fold and the owner's back-substitution")
    if holds(opt, "schur.upstream"):
        why = "the normalized cross rows are a second arena of every row"
        _no(budget, "schur.upstream", why, "drop schur.upstream")


def sums(opt, factors: int) -> tuple:
    """(the factors whose fold has class-local sums, whether the walk has its own,
    whether the walk's are in the one such fold's storage): `Setup.sums`' rule."""
    fold = [k for k in range(factors) if opt.operation(f"linearize:{k}").class_local]
    walk = opt.operation("schur").class_local
    shares = (
        walk
        and opt.storage.shared_lifetimes
        and len(fold) == 1
        and opt.operation(f"linearize:{fold[0]}").shared
        == opt.operation("schur").shared
    )
    return fold, walk and not shares, shares


def several(windows, opt, factors: int) -> None:
    if len(windows.windows) > 1 and sums(opt, factors)[2]:
        why = "the walk's sums in the fold's storage need a flush a window"
        change = "drop storage.shared_lifetimes, a budget of one window"
        _no(windows.budget, "storage.shared_lifetimes", why, change)


def carried(opt, factors: int, classes: int, width: int, at: str, single=()) -> list:
    fold, walk, _ = sums(opt, factors)
    names = [
        (
            f"{at}{k}.sum{key}",
            key == "S",
            opt.operation(f"linearize:{k}").shared,
            1 if k in single else width,
        )
        for k in fold
        for key in ("S", "raw", "diag")
    ]
    if walk:
        names += [(at + "sumS", True, "f32", width), (at + "sumV", False, "f32", width)]
    return [
        Carried(
            n,
            t.replace("f", "float"),
            (classes, q, q) if sq else (classes, q),
            whole=True,
        )
        for n, sq, t, q in names
    ]


def minimum(opt, lay, node, cross, dtype, goal):
    """Bound the carried bytes with every eligible fold packed. For the
    speed target use the layout reserved across phases, even when the first phase
    screened has fewer free columns. Estimate packing only for a single
    component of a field with at most one block per class. Settlement checks
    the actual writers and admission always uses the resulting declaration."""
    from dsolve.compiler.plan.select import WindowAim
    from dsolve.compiler.plan.trace import traced
    from .tables import compact, padded

    if (
        not opt.schur.ranges
        or not opt.schur.compact_columns
        or not opt.tables.preserve_keys
        or not lay.batch.key.maps
        or opt.fold.pair_last
        or opt.form.layout != "classpos"
    ):
        return cross, 0, None
    field = lay.block[:, :, 0]
    tangent = [types.tangent(f.type) for f in lay.fields]
    widths = compact(field, tangent).sum(1)
    width = padded(int(widths.max(initial=0)))
    factors = len(node.factors)
    local, _, shared = sums(opt, factors)

    def size(packed):
        held = carried(opt, factors, len(widths), width, "", packed)
        return sum(Windowed.unit(b) for b in held)

    packable = () if shared else local
    fixed = size(packable)
    if goal is None:
        return cross, fixed, None
    single = []
    for k in packable:
        direct = node.direct[k]
        if direct is None:
            continue
        inputs = traced(node.factors[k]).ins
        cols = {(inputs[i].at.field, c) for i, cs in direct.port.cols for c in cs}
        if len(cols) == 1:
            f, _ = cols.pop()
            if f in lay.fields and ((field == lay.fields.index(f)).sum(1) <= 1).all():
                single.append(k)

    _, keys, rows = lay.checked_inputs.runs(lay.batch.key)
    counts = np.zeros(len(widths), np.int64)
    np.add.at(counts, keys, rows)
    entries = int(widths @ _padded(counts, opt.schur.row_pad))
    aim = WindowAim(goal(entries * np.dtype(dtype).itemsize), size(single), size(()))
    return cross, fixed, aim


def _padded(rows, pad: int):
    return -(-rows // pad) * pad


def _union(*runs) -> np.ndarray:
    """The sorted distinct values of `runs`, each sorted: a stable sort merges sorted
    runs in linear time, where numpy 2.5's `np.unique` takes 0.6 s for the 1.15 M cuts
    of the 2,240-view cut of eft_apartment against 4 ms (measured 2026-12-19)."""
    c = np.sort(np.concatenate(runs), kind="stable")
    return c[np.concatenate(([True], c[1:] != c[:-1]))] if len(c) else c


def declaration(
    sets, col, width: int, opt, at: str, dtype: str, factors: int, single=()
):
    # Classes are in row order (`admit`), including gaps for empty classes.
    n = len(sets.of)
    last = np.where(col >= 0, np.arange(width), -1).max(1) + 1
    cuts = RunPrefix(sets.count, last, opt.schur.row_pad)
    sized = [Sized(at + "E", dtype, (), charge=cuts)]
    held = carried(opt, factors, len(last), width, at, single)
    return declare(n, cuts, sized, held, outside=OUTSIDE)


def recycle(windows, count):
    """Keep the cuts. Two banks suffice when no window touches three
    consecutive chunks. Merge each bank at its last row, before reuse."""
    d = windows.declaration
    ends = np.cumsum(count)
    # Round up for long contiguous merges, even with very short windows.
    span = np.diff(np.r_[0, ends.searchsorted(windows.starts[1:], "right"), len(count)])
    bank = max(128, 1 << int(span.max()).bit_length())
    slots = 2 * bank
    if slots >= len(count):
        return
    held = [replace(b, width=(slots, *b.width[1:])) for b in d.carried]
    windows.declaration = declare(d.rows, d.runs, d.sized, held, outside=d.outside)


def chunks(windows, count):
    """The local addresses and the chunks completed at each window."""
    classes = len(count)
    held = windows.declaration.carried
    slots = held[0].width[0] if held else classes
    flush = {}
    if slots < classes:
        ends = np.cumsum(count)
        for first in range(0, classes, slots // 2):
            last = min(classes, first + slots // 2)
            end = windows.of(max(0, ends[last - 1] - 1))
            start = first % slots
            pair = slice(first, last), slice(start, start + last - first)
            flush.setdefault(end, []).append(pair)
    return slots, flush


def bases(windows, sets, eat, en):
    """One intercept and stride for each class intersecting each window.
    `layout` splits exactly at those boundaries, with unit and zero steps."""
    first = eat.facts[0][:-1]
    at = windows.of(first), segments.at(sets.of, first)
    base = np.zeros((len(windows.starts), len(sets.count)), np.int64)
    lanes = np.zeros_like(base)
    base[at] = segments.at(eat, first) - first
    lanes[at] = segments.at(en, first)
    return base, lanes


def layout(windows, sets, last, pad: int, name: str) -> tuple:
    n, classes = len(sets.of), len(sets.count)
    first = _union(sets.first[sets.count > 0], windows.starts)
    rows = np.diff(np.append(first, n))
    cls, window, lanes = (
        segments.at(sets.of, first),
        windows.of(first),
        _padded(rows, pad),
    )
    size = last[cls] * lanes
    start = np.cumsum(size) - size
    base = start - start[np.searchsorted(first, windows.starts)][window]
    held = np.bincount(window, size, len(windows.starts)).astype(np.int64)
    # (the address proof: a row's last position in its last lane is its window's)
    if (
        np.any(base + size > held[window])
        or held.max(initial=0) > windows.entries[name]
    ):
        what = f"cross rows of {int(held.max())} entries in a window"
        why = f"the address proof failed: its buffer holds {windows.entries[name]}"
        raise Refused([Refusal("not_built", name, what, why, "report it")])
    count = np.zeros(len(windows.starts) * classes, np.int64)
    count[window * classes + cls] = lanes // 4
    # (a row's entry: its piece's base and its place in the piece, a form as
    # `regular.cross` makes it: no array a row)
    return segments.pieces(rows, base, 1), segments.pieces(rows, lanes, 0), count


__all__ = ["OUTSIDE", "admit", "carried", "chosen", "declaration", "layout", "several"]
