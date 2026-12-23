# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Windows of an elimination's rows under a byte budget (`Storage.workspace_bytes`).

A run that eliminates rows holds buffers whose size follows the rows it holds at a
time (a row's cross terms, the sums of the classes it has open). It declares them, and
the plan cuts its rows into windows that keep the declared buffers inside the budget.
The budget bounds the declared buffers and nothing else: what a run holds a row
whatever the window (its pivots, its index tables, its cost partials), its inputs and
the reduced system lie outside it.

    Sized(name, dtype, width, per_row= | per_scope= | charge=)
                a window's buffer. Its entries in the window [first, last): `per_row`
                a row, `per_scope` a scope the window holds open, or
                `charge(first, last)`. An entry is `width` values. A charge is
                vectorized (arrays of firsts and lasts -> their entries) and indexed:
                a prefix sum or a search, never a walk of its range. The planner
                calls it once with every cut's own window, once with the whole, then
                about log2(cuts) single pairs a window, but for a `Prefix` whose
                entries rise with the window: one search of every start at once
    Prefix(cuts, own)
                a charge additive over cuts, `own` the entries of each cut's rows
    Carried(name, dtype, width, whole=False)
                a buffer of slots carried across windows: one slot of `width` a
                scope that is open, or with `whole` one slot held over every window
    declare(rows, cuts, sized, carried, scopes, outside) -> Windowed
                `rows` eliminated rows in the run's own order; `cuts` the rows a
                window may end at (ascending, the last is `rows`); `scopes` (S, 2)
                the first and last + 1 row of each carried scope: it is open from
                the window of its first row to the window of its last; `outside`
                what the run holds whatever the window, in its own words: the
                budget does not bound it, and EXPLAIN names it
        held(first, last)   the scopes the rows [first, last) hold open
    plan(declaration, budget, change="") -> Windows
                one window without a budget. Else each buffer gets a cap between its
                least (its most entries over the finest windows, one a cut) and its
                whole (one window's), every buffer the same share of the way, the
                caps holding at most `budget` bytes. Each window takes the furthest
                cut under every cap. The registry makes each buffer once at its
                largest window (`Buffers.window`), so what it allocates is inside the
                budget, and a plan is found whenever the least fits. Refused by name
                where it does not, with the least: the budget of the finest windows
    whole(rows) -> Windows      one window and nothing declared
    Windows
        windows     (Window(index, first, last, opens, closes), ...): `opens` the
                    scopes whose first window it is, `closes` those whose last
        entries     {name: a sized buffer's most entries, a carried one's slots}
        slot        (S,) the slot of each scope: its own from its first window to
                    its last, another scope's after
        shape(name), nbytes(name), bytes
        split(tiles, rows=None) -> (tiles, starts)
                    tile descriptors (class, first, n) over a list of rows cut where
                    the window changes, a tile's rows in their order, no new row
                    list: the window w's are tiles[starts[w] : starts[w + 1]]. A
                    tile's rows ascend. `rows`: the list (an array: one pass of it
                    checks the order, then only the tiles a window cuts are walked),
                    None (a place is its row), or (offset, step) a class where the
                    row at the place p of the class c is offset[c] + p * step[c]
                    (both without an array a row: the tiles and their pieces)
        each(body, close=None)
                    the one loop: `body(window)` for each window in order, and
                    right after the body of the last window of some scopes
                    `close(their ids, ascending)`: once a scope. A run with no
                    scope (its carried buffers are all `whole`) names no close:
                    what it does after the last window is its own code
        lines(owner)    EXPLAIN's lines, made before any buffer is: the windows,
                    the declared bytes (all the budget bounds), each declared
                    buffer, then what the run holds outside the budget

A charge that shrinks as a window grows costs windows, never the budget: the entries
of each planned window are evaluated at its own cut, and the next cut always fits
(its entries are among those the least is the most of). For such a charge the refused
budget still has a plan, without being the least that has.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ...errors import Refusal, Refused


@dataclass(frozen=True)
class Sized:
    name: str
    dtype: str
    width: tuple = ()
    per_row: int | None = None
    per_scope: int | None = None
    charge: Callable | None = None


@dataclass(frozen=True)
class Carried:
    name: str
    dtype: str
    width: tuple = ()
    whole: bool = False


@dataclass(frozen=True, eq=False)
class Window:
    index: int
    first: int
    last: int
    opens: np.ndarray
    closes: np.ndarray


class Windowed:
    """What a run declares of its windows (module docstring, `declare`)."""

    def __init__(self, rows, cuts, sized, carried, scopes, outside=()):
        self.rows, self._cuts, self.outside = rows, cuts, tuple(outside)
        self.runs = cuts if isinstance(cuts, RunPrefix) else None
        self.sized, self.carried, self.scopes = sized, carried, scopes
        self.buffers = {b.name: b for b in (*sized, *carried)}
        none = np.zeros(0, np.int64)
        self._first = none if scopes is None else np.sort(scopes[:, 0])
        self._last = none if scopes is None else np.sort(scopes[:, 1])

    @property
    def cuts(self):
        """All legal ends. A run declaration expands only on explicit request."""
        return self.runs.expanded() if self.runs is not None else self._cuts

    def held(self, first, last):
        return self.opened(last) - self.closed(first)

    def opened(self, last):
        """The scopes opened before row `last` (an array of rows: each's)."""
        return np.searchsorted(self._first, last, "left")

    def closed(self, first):
        """The scopes closed by row `first` (an array of rows: each's)."""
        return np.searchsorted(self._last, first, "right")

    def entries(self, b, first, last):
        """The entries of the declared buffer `b` in the windows [first, last)."""
        first, last = np.asarray(first, np.int64), np.asarray(last, np.int64)
        if isinstance(b, Carried):
            return np.ones_like(first) if b.whole else self.held(first, last)
        if b.charge is not None:
            return np.broadcast_to(np.asarray(b.charge(first, last)), first.shape)
        if b.per_scope is not None:
            return b.per_scope * self.held(first, last)
        return b.per_row * (last - first)

    @staticmethod
    def unit(b) -> int:
        """The bytes of one entry of `b`."""
        return math.prod(b.width) * np.dtype(b.dtype).itemsize


def declare(rows: int, cuts, sized=(), carried=(), scopes=None, outside=()) -> Windowed:
    """The declaration of a run's windows (module docstring), checked."""
    sized, carried = tuple(sized), tuple(carried)
    runs = cuts if isinstance(cuts, RunPrefix) else None
    if runs is not None:
        simple = len(sized) == 1 and sized[0].charge is runs
        if not (simple and scopes is None and all(b.whole for b in carried)):
            cuts, runs = runs.expanded(), None
        else:
            cuts = runs.ends
    cuts = np.asarray(cuts, np.int64).reshape(-1)
    if rows and (len(cuts) == 0 or cuts[-1] != rows or cuts[0] <= 0):
        raise ValueError(f"cuts end at the {rows} rows and start after row 0")
    if np.any(cuts[1:] <= cuts[:-1]) or (not rows and len(cuts)):
        raise ValueError("cuts ascend, each once, and no row has none")
    names = [b.name for b in (*sized, *carried)]
    if len(set(names)) != len(names):
        raise ValueError(f"one declared buffer a name: {sorted(names)}")
    for b in sized:
        if sum(x is not None for x in (b.per_row, b.per_scope, b.charge)) != 1:
            raise ValueError(f"{b.name}: one of per_row, per_scope and charge")
    if scopes is not None:
        scopes = np.asarray(scopes, np.int64).reshape(-1, 2)
        first, last = scopes[:, 0], scopes[:, 1]
        if np.any((first < 0) | (first >= last) | (last > rows)):
            raise ValueError("a scope is the rows [first, last) inside the rows")
    scoped = [b.name for b in carried if not b.whole]
    scoped += [b.name for b in sized if b.per_scope is not None]
    if scopes is None and scoped:
        raise ValueError(f"{scoped} are held a scope: declare the scopes")
    return Windowed(rows, runs or cuts, sized, carried, scopes, outside)


def plan(d: Windowed, budget: int | None, change: str = "") -> Windows:
    """The windows of `d` under `budget` (module docstring). `change`: what else the
    refusal of a budget too small names."""
    one = d.rows == 0 or budget is None
    runs = None if one else d.runs
    unit = {n: d.unit(b) for n, b in d.buffers.items()}
    top = {n: int(d.entries(b, 0, d.rows)) for n, b in d.buffers.items()}
    cap = top
    if not one:
        if runs is not None:
            cross = d.sized[0].name
            least = {**top, cross: int(runs.rate.max())}
        else:
            finest = np.append(0, d.cuts[:-1]), d.cuts
            least = {n: int(d.entries(b, *finest).max()) for n, b in d.buffers.items()}
        top = {n: max(top[n], least[n]) for n in top}
        low, high = (sum(x[n] * unit[n] for n in unit) for x in (least, top))
        if low > budget:
            parts = ", ".join(f"{n} {least[n] * unit[n]} B" for n in unit)
            what = f"{low} B of declared buffers in the finest windows ({parts})"
            why = "a window ends at a declared cut and holds each buffer's entries"
            at = f"Storage.workspace_bytes={budget}"
            change = f"workspace_bytes >= {low}" + change
            raise Refused([Refusal("not_built", at, what, why, change)])
        # (every buffer the same share of the way from its least to its whole, in
        # whole entries: the caps' bytes are at most the budget)
        over, span = min(budget, high) - low, max(high - low, 1)
        cap = {n: least[n] + over * (top[n] - least[n]) // span for n in unit}

    if runs is not None:
        ranges, most = runs.pack(cap[cross])
        return Windows(d, budget, ranges, {**top, cross: most})

    cuts = np.array([d.rows], np.int64) if one else d.cuts

    def entries(first, last):
        return {n: int(d.entries(b, first, last)) for n, b in d.buffers.items()}

    # (a whole carried buffer holds one slot whatever the window: its cap is one)
    bound = {n: b for n, b in d.buffers.items() if not getattr(b, "whole", False)}
    furthest = None if one else _furthest(d, cuts, cap, bound)
    ranges, most, first, at = [], dict.fromkeys(unit, 0), 0, 0
    while first < d.rows:
        if furthest is not None:  # (the search's cut, found for every start at once)
            lo = furthest[at]
        else:
            lo, hi = at, len(cuts) - 1
        while furthest is None and lo < hi:  # (the furthest cut under every cap)
            mid = (lo + hi + 1) // 2
            last = int(cuts[mid])
            fits = all(d.entries(b, first, last) <= cap[n] for n, b in bound.items())
            lo, hi = (mid, hi) if fits else (lo, mid - 1)
        last = int(cuts[lo])
        if furthest is None:
            most = {n: max(most[n], v) for n, v in entries(first, last).items()}
        ranges.append((first, last))
        first, at = last, lo + 1
    if furthest is not None and ranges:
        first, last = (np.array(x, np.int64) for x in zip(*ranges))
        for n, b in d.buffers.items():
            most[n] = max(0, int(d.entries(b, first, last).max()))
    return Windows(d, budget, ranges or [(0, 0)], most)


def _furthest(d: Windowed, cuts, cap, bound) -> list | None:
    """`plan`'s furthest cut under every cap, from each cut a window may start at: the
    window [first, cuts[k]) of a buffer of `bound` holds `per` * (g(cuts[k]) - h(first))
    entries with g ascending in the cut (a row's own entries, the scopes opened, a
    `Prefix`), so its last cut under the cap is one search, every start at once.
    Where the entries rise with the cut the binary search finds this cut too. None
    where a buffer's entries may fall as its window grows (a charge not a rising
    `Prefix`): the search, cut by cut."""
    start = np.append(0, cuts[:-1])  # (the first row of a window opening at each cut)
    top = np.full(len(cuts), len(cuts) - 1, np.int64)
    for n, b in bound.items():
        if isinstance(b, Carried) or b.per_scope is not None:
            per = 1 if isinstance(b, Carried) else b.per_scope
            g, h = d.opened(cuts), d.closed(start)
        elif b.per_row is not None:
            per, g, h = b.per_row, cuts, start
        elif isinstance(b.charge, Prefix) and b.charge.rising:
            per, g, h = 1, b.charge.at(cuts), b.charge.at(start)
        else:
            return None
        if per > 0:
            k = np.searchsorted(g, h + cap[n] // per, "right") - 1
            top = np.minimum(top, k)
    return np.maximum(top, np.arange(len(cuts))).tolist()


class Prefix:
    """A charge (`Sized.charge`) additive over cuts: the entries of the rows [first,
    last) are `prefix` at the cuts up to `last` less `prefix` at those up to `first`
    (`prefix[k]`: the entries of the rows of the first `k` cuts, `own` each cut's).
    Rising where no cut's own entries are negative: `plan` then finds each window's
    furthest cut by one search."""

    def __init__(self, cuts, own):
        self.cuts = np.asarray(cuts, np.int64)
        self.prefix = np.append(0, np.cumsum(own))
        self.rising = bool(np.all(np.asarray(own) >= 0))

    def at(self, rows):
        """`prefix` at the cuts up to each of `rows`."""
        return self.prefix[np.searchsorted(self.cuts, rows, "right")]

    def __call__(self, first, last):
        return self.at(last) - self.at(first)


class RunPrefix:
    """A prefix over runs, each cut after `pad` rows or at its end. Each block
    costs a full `pad` times its run's width, including a partial last block.
    Give this as both the cuts and the charge to plan from the runs alone."""

    def __init__(self, count, width, pad):
        count, width = np.asarray(count, np.int64), np.asarray(width, np.int64)
        if count.ndim != 1 or count.shape != width.shape or pad <= 0:
            raise ValueError("one width per run and a positive block size")
        if np.any(count < 0) or np.any(width < 0):
            raise ValueError("negative row count or width")
        live = count > 0
        self.pad = int(pad)
        self.rows = np.append(0, np.cumsum(count[live]))
        self.ends = self.rows[1:]
        self.blocks = -(-count[live] // self.pad)
        self.rate = np.append(width[live] * self.pad, 0)
        self.prefix = np.append(0, np.cumsum(self.blocks * self.rate[:-1]))

    def expanded(self):
        cls = np.repeat(np.arange(len(self.ends)), self.blocks)
        start = np.cumsum(self.blocks) - self.blocks
        k = np.arange(len(cls)) - start[cls] + 1
        return np.minimum(self.ends[cls], self.rows[cls] + k * self.pad)

    def at(self, rows):
        k = self.ends.searchsorted(rows, "right")
        return self.prefix[k] + (rows - self.rows[k]) // self.pad * self.rate[k]

    def __call__(self, first, last):
        return self.at(last) - self.at(first)

    def pack(self, cap):
        """Greedy longest windows. Take every affordable complete run, then
        as many blocks of the next as fit. Search right to include free runs."""
        first = used = most = 0
        ranges = []
        while first < self.rows[-1]:
            limit = used + cap
            k = self.prefix.searchsorted(limit, "right") - 1
            extra = (
                0 if k == len(self.ends) else (limit - self.prefix[k]) // self.rate[k]
            )
            last = int(self.rows[k] + extra * self.pad)
            end = int(self.prefix[k] + extra * self.rate[k])
            ranges.append((first, last))
            most = max(most, end - used)
            first, used = last, end
        return ranges, most


def whole(rows: int) -> Windows:
    return plan(declare(rows, [rows] if rows else []), None)


def _by_window(pieces, window, windows: int) -> tuple:
    """`pieces` in the order of their `window` (their own order inside one), and
    where each window's start."""
    order = np.argsort(window, kind="stable")
    return pieces[order], np.searchsorted(window[order], np.arange(windows + 1))


class Windows:
    """A run's planned windows (module docstring)."""

    #: the same declaration's windows under another budget, refused as its run refuses
    #: them (`Setup.structure`'s, read by the storage ladder's count:
    #: `plan_storage.Counts`); None: windows no other budget plans (`whole`)
    again = None

    def __init__(self, declaration, budget, ranges, entries):
        self.declaration, self.budget, self.entries = declaration, budget, entries
        self.starts = np.array([first for first, _ in ranges], np.int64)
        scopes, none = declaration.scopes, np.zeros(0, np.int64)
        opens = closes = [none] * len(ranges)
        self.slot = None
        if scopes is not None:
            first = np.searchsorted(self.starts, scopes[:, 0], "right") - 1
            last = np.searchsorted(self.starts, scopes[:, 1] - 1, "right") - 1
            opens = [np.flatnonzero(first == w) for w in range(len(ranges))]
            closes = [np.flatnonzero(last == w) for w in range(len(ranges))]
            self.slot = self._slots(opens, closes, len(scopes))
        self.windows = tuple(
            Window(w, first, last, opens[w], closes[w])
            for w, (first, last) in enumerate(ranges)
        )

    @staticmethod
    def _slots(opens, closes, scopes: int) -> np.ndarray:
        """Each scope's slot: the lowest one free at its first window, free again
        after its last."""
        slot, free, top = np.zeros(scopes, np.int64), [], 0
        for opened, closed in zip(opens, closes):
            for s in opened:
                if not free:
                    free, top = [top], top + 1
                slot[s] = heapq.heappop(free)
            for s in closed:
                heapq.heappush(free, int(slot[s]))
        return slot

    def shape(self, name: str) -> tuple:
        return (self.entries[name], *self.declaration.buffers[name].width)

    def extent(self, name: str, w: Window) -> int:
        """The entries of the buffer `name` the window `w` holds, from its first."""
        b = self.declaration.buffers[name]
        return int(self.declaration.entries(b, w.first, w.last))

    def nbytes(self, name: str) -> int:
        b = self.declaration.buffers[name]
        return self.entries[name] * self.declaration.unit(b)

    @property
    def bytes(self) -> int:
        return sum(self.nbytes(n) for n in self.entries)

    def of(self, rows):
        """The window of each of `rows`."""
        return np.searchsorted(self.starts, rows, "right") - 1

    def split(self, tiles, rows=None) -> tuple:
        tiles = np.asarray(tiles, np.int64)
        if tiles.ndim != 2 or tiles.shape[1] != 3:
            tiles = tiles.reshape(-1, 3)
        if len(self.windows) == 1:
            return tiles, np.array([0, len(tiles)], np.int64)
        return self._split(tiles, rows, False)

    def pieces(self, tiles, rows=None) -> int:
        """The number of tiles `split` cuts `tiles` into, without making them (an
        owner fold's under another budget's windows: `Setup.owner_split`'s, the
        storage ladder's count). The rows of a listed split are not checked again."""
        tiles = np.asarray(tiles, np.int64).reshape(-1, 3)
        return len(tiles) if len(self.windows) == 1 else self._split(tiles, rows, True)

    def _split(self, tiles, rows, count: bool):
        # Consecutive identity tiles need only the offsets of the boundaries.
        # Check coverage before searching, including a ragged last tile.
        if rows is None and len(tiles):
            _, first, n = tiles.T
            if (
                first[0] == 0
                and first[-1] + n[-1] == self.declaration.rows
                and np.all(n > 0)
                and np.array_equal(first[:-1] + n[:-1], first[1:])
            ):
                at = np.searchsorted(first, self.starts)
                if at[-1] < len(first) and np.array_equal(first[at], self.starts):
                    return len(tiles) if count else (tiles, np.append(at, len(tiles)))
        tiles = tiles[tiles[:, 2] > 0]
        cls, first, n = tiles.T
        if rows is None:  # (a place is its row)
            return self._split_affine(cls, first, n, 0 * cls, 0 * cls + 1, count)
        if isinstance(rows, tuple):
            offset, step = (np.asarray(x)[cls] for x in rows)
            return self._split_affine(cls, first, n, offset, step, count)
        return self._split_listed(cls, first, n, np.asarray(rows), count)

    def _split_listed(self, cls, first, n, rows, count: bool = False):
        """`split` over a list of rows. A tile whose first and last row are one
        window's is whole, since its rows ascend (checked: one pass of the list). The
        tiles a window cuts are walked row by row: at most one a window and a class's
        list. `count`: their number (`pieces`)."""
        last = first + n - 1
        # (the places p whose next row is lower: none inside a tile)
        down = None if count else np.flatnonzero(rows[1:] < rows[:-1])
        if not count and np.any(
            np.searchsorted(down, first) != np.searchsorted(down, last)
        ):
            raise ValueError("a tile's rows ascend: a listed tile's rows do not")
        w0, w1 = self.of(rows[first]), self.of(rows[last])
        whole, cut = np.flatnonzero(w0 == w1), np.flatnonzero(w0 != w1)
        k = n[cut]
        total = int(k.sum())
        of = np.repeat(cut, k)
        at = np.repeat(first[cut] - (np.cumsum(k) - k), k) + np.arange(total)
        window = self.of(rows[at])
        head = np.ones(total, bool)
        head[1:] = (of[1:] != of[:-1]) | (window[1:] != window[:-1])
        head = np.flatnonzero(head)
        if count:
            return len(whole) + len(head)
        count = np.diff(np.append(head, total))
        pieces = np.concatenate(
            [
                np.stack([cls[whole], first[whole], n[whole]], 1),
                np.stack([cls[of[head]], at[head], count], 1),
            ]
        )
        window = np.concatenate([w0[whole], window[head]])
        # (the tiles' own order: a cut tile's pieces follow each other)
        order = np.argsort(np.concatenate([whole, of[head]]), kind="stable")
        return _by_window(pieces[order], window[order], len(self.windows))

    def _split_affine(self, cls, first, n, offset, step, count: bool = False):
        """`split` where a tile's row at the place p is offset + p * step (the
        tile's own): a tile's piece in a window starts at the first place whose row
        is the window's. No array a row. `count`: their number (`pieces`)."""
        if np.any(step < 0):
            raise ValueError("a tile's rows ascend: a class's step is negative")
        w0, w1 = (
            self.of(offset + first * step),
            self.of(offset + (first + n - 1) * step),
        )
        if np.array_equal(w0, w1):  # (no tile cut: each whole, its window's)
            if count:
                return len(cls)
            pieces = np.stack([cls, first, n], 1)
            if np.any(w0[1:] < w0[:-1]):
                return _by_window(pieces, w0, len(self.windows))
            return pieces, np.searchsorted(w0, np.arange(len(self.windows) + 1))
        k = w1 - w0 + 1
        t = np.repeat(np.arange(len(cls)), k)
        window = np.repeat(w0, k) + np.arange(len(t)) - np.repeat(np.cumsum(k) - k, k)
        cut = -(-(self.starts[window] - offset[t]) // np.maximum(step[t], 1))
        lo = np.where(window == w0[t], first[t], cut)
        hi = np.append(lo[1:], 0)
        hi[np.cumsum(k) - 1] = first + n
        keep = hi > lo
        if count:
            return int(keep.sum())
        pieces = np.stack([cls[t], lo, hi - lo], 1)[keep]
        return _by_window(pieces, window[keep], len(self.windows))

    def each(self, body, close=None) -> None:
        for w in self.windows:
            body(w)
            if len(w.closes):
                if close is None:
                    raise ValueError("carried scopes close: the run names no close")
                close(w.closes)

    def lines(self, owner: str) -> list:
        d = self.declaration
        most = max(w.last - w.first for w in self.windows)
        budget = "no budget" if self.budget is None else f"budget {self.budget} B"
        out = [
            f"windows of {owner}: {len(self.windows)} over {d.rows} rows, at most "
            f"{most} rows, {self.bytes} B declared (all the budget bounds), {budget}"
        ]
        for b in d.sized:
            what = f"{self.entries[b.name]} entries of {b.width} {b.dtype}"
            out.append(f"  {b.name}: a window's, {what}, {self.nbytes(b.name)} B")
        for b in d.carried:
            held = "the whole run" if b.whole else f"{len(d.scopes)} scopes"
            what = f"{self.entries[b.name]} slots of {b.width} {b.dtype} over {held}"
            out.append(f"  {b.name}: carried, {what}, {self.nbytes(b.name)} B")
        if d.outside:
            out.append("  outside the budget: " + ", ".join(d.outside))
        return out


__all__ = ["Carried", "Sized", "Window", "Windowed", "Windows", "declare", "plan"]
__all__ += ["whole"]
