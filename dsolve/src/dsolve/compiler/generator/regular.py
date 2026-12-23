# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Declared ordered owners: what a class states to have its owner, member, cross and
writer addresses read as arithmetic, and those addresses.

A class DECLARES its owners ordered where the batch key of its elimination, the map
from an eliminated row to its owner, is `sorted` (`ir.Map.sorted`, keyed as every map
property: `Problem.landmarks(ordered=True)` declares it of a family's hosts). What the
class states with it, all of it data of the IR:
    the keyed join      a factor's observations are a join of one key, its edges'
                        host against the owner key (`Star`, `ir.star`)
    the owner runs      the rows of one owner are one run, the runs in key order
                        (the key's table: `ir.tables.Runs`, its runs read off it)
    the member order    a row's members are its key's edges in edge order, the
                        join's own order (`ir.Join`)
    the roles           the eliminated field is read through the join's right
                        projection (its row), each retained field through the left
                        (`tables.edge_classes`) or the key (`tables.key_classes`), and
                        written at its row's places (the writers, `writers`)
    the field order     a row's blocks in the order of its set (`plan.extent.Layout`)
Where the classes of the runs do not decrease along them (a count a run: no
observation is read, the declaration is trusted) a class is one range of the rows:
the rows are the identity, a row's first member, its member-major row and its cross
entry its class's base plus the row. These are the generator's own read kinds
(`ADDRESS`), which the kernels compute (`owned.schedule`, `kernels.observation`,
`schur.schur_walk`): no table of them is made on the host. A class whose runs'
classes decrease keeps the tables, and EXPLAIN says why (`why_not`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsolve.ir import segments
from dsolve.ir.inputs import once
from dsolve.ir.segments import form_of, pieces
from dsolve.ir.shared import Made

#: the address kinds (a fold's and a merit's read kinds, `owned.reads`, keyed by the
#: table they stand for): "identity" an owner tile's rows are its positions, "base"
#: an owner row's first observation (OwnerStart), member-major row (MStart) or cross
#: entry (EAt) is its class's base (OBase, MBase, EBase) plus the row (times its
#: members, OwnerStart's), the cross entry's lanes its class's (ENc)
ADDRESS = {"Rows": "identity", "OwnerStart": "base", "MStart": "base", "EAt": "base"}
#: the row tables a kernel reads where it does not compute the address (EXPLAIN's)
TABLES = frozenset(ADDRESS) | {"Lane"}


def displaced(kinds) -> dict:
    """The operands a kernel of read kinds `kinds` computes (`ADDRESS`), bound to
    nothing at its launch: a kernel that still reads one fails there."""
    return {k: None for k, v in (kinds or {}).items() if ADDRESS.get(k) == v}


def declared(key) -> bool:
    """Whether the batch key `key` (the path from an eliminated row to its owner)
    declares ordered owners: one map of its own table, `sorted`."""
    return len(key.maps) == 1 and not key.maps[0].of and key.maps[0].sorted


def gathered(checked, path):
    """A gather's rows where `path` reads a join of a declared ordered key first: the
    form of its projection (`CheckedInputs.table`'s) read through its later maps
    (`Segments.through`). None where it reads none or no form holds them."""
    of = path.maps[0].of if path.maps else None
    if not of or not any(declared(owner) for _, owner in of[0].on):
        return None
    form = form_of(checked.table(path.maps[0], forms=True))
    for m in path.maps[1:]:
        form = None if form is None else form.through(np.asarray(checked.table(m)))
    return form


def why_not(key, start, length, cls, rows=None) -> str | None:
    """EXPLAIN's reason the runs from `start` of `length` rows, of the classes `cls`
    (one a run), are no ranges of the declared rows (`rows` of them), None where they
    are: O(runs)."""
    if not declared(key):
        return "the batch key is not declared sorted"
    start, length, cls = (np.asarray(x) for x in (start, length, cls))
    if not len(length) or (length <= 0).any():
        return "an owner run is empty"
    if not np.array_equal(start, np.cumsum(length) - length) or (
        rows is not None and int(length.sum()) != rows
    ):
        return "its owner runs do not cover the rows in order"
    if (cls[1:] < cls[:-1]).any():
        return "the classes of its owner runs decrease along them"
    return None


def strides(rows):
    """Equal affine runs as intercepts, rows per run and a common step.
    Width one and step zero read the original table at every row."""
    f = form_of(held(rows))
    if f is not None and 0 < f.size < 2**31 and f.bounds()[1] < 2**31:
        starts, _, b, w, *_ = f.facts
        length = int(starts[1])
        uniform = length > 1 and (np.diff(starts) == length).all()
        if uniform and (w == 1).all() and b[0] in (0, 1) and (b == b[0]).all():
            first = starts[:-1]
            return segments.at(f, first) - b[0] * first, length, int(b[0])
    return rows, 1, 0


def identity(n: int):
    """The rows 0 .. n - 1 as a form (one affine piece)."""
    return pieces([n], [0], 1)


def held(x):
    """`x` as its reader reads it: a held value (`shared.Made`) made, else `x`."""
    return x.value if type(x) is Made else x


def tiles(first, count, size):
    """(class, first position, rows) of each tile of at most `size` rows of one class,
    class by class (`tables.Members.tiles`): no pass a class."""
    first, count = np.asarray(first, np.int64), np.asarray(count, np.int64)
    if count.sum() <= len(count) * size:
        return triples(first, count, size)
    # Only the run positions, lengths and tile size determine the triples.
    # Share them across phases and folds of this attempt, even for distinct keys.
    key = (tiles, first.tobytes(), count.tobytes(), size)
    return once(key, (), lambda: triples(first, count, size), np.array_equal)


def triples(first, count, size):
    """Pure producer for both lazy tables and shared owner tiles."""
    number = (count + size - 1) // size
    cls = np.repeat(np.arange(len(count), dtype=np.int64), number)
    k = np.arange(len(cls), dtype=np.int64) - np.repeat(
        np.cumsum(number) - number, number
    )
    out = np.empty((len(cls), 3), np.int64)
    out[:, 0], out[:, 1] = cls, first[cls] + k * size
    out[:, 2] = np.minimum(size, count[cls] - k * size)
    out.setflags(write=False)
    return out


def per_class(cls, run_values, classes) -> np.ndarray:
    """A value a class from one a run (`cls` each run's class, ascending): its first
    run's."""
    out = np.zeros(classes, np.int64)
    out[np.asarray(cls)[::-1]] = np.asarray(run_values)[::-1]
    return out


class RunClasses:
    """`tables.Members` of classes constant on consecutive runs of `length` rows,
    `cls` each run's class, ascending (`why_not`): the rows are the identity, a class
    one range of them, `of` a form. `values`: each run's key."""

    def __init__(self, length, cls, classes, values=None):
        self.length = np.asarray(length, np.int64)
        self.cls, self.values = np.asarray(cls, np.int64), values
        self.start = np.cumsum(self.length) - self.length
        self.size = int(self.length.sum())
        self.of, self.rows = pieces(self.length, self.cls, 0), identity(self.size)
        self.count = np.bincount(self.cls, self.length, classes).astype(np.int64)
        self.first = np.cumsum(self.count) - self.count

    @property
    def form(self):
        return self.rows

    def tiles(self, size):
        """`tiles` of the classes, made where read first (`Made`: a fold's own)"""
        return Made(triples, self.first, self.count, size)


@dataclass(frozen=True, eq=False)
class Owners:
    """Declared ordered owner runs (`owned.table`'s `runs`): the checked runs `runs`
    (owner starts, lengths, edge lists, member counts: `join_runs`'), consecutive,
    `cls` each one's owner class, ascending, `join` the join they are of (None: the
    batch key `key`'s). A class's rows are one range and so are its observations: `n`
    its rows, `width` its members, `obs` each run's first observation, `obase` each
    class's first observation less its first row times its members (OwnerStart's
    base: a class's runs are consecutive)."""

    runs: tuple
    cls: np.ndarray
    join: object
    key: object
    n: np.ndarray
    width: np.ndarray
    obs: np.ndarray
    obase: np.ndarray

    @classmethod
    def of(cls, runs, run_of, classes, join, key):
        start, length, _, widths = runs
        obs = np.cumsum(length * widths) - length * widths
        n = np.bincount(run_of, length, classes).astype(np.int64)
        at = (per_class(run_of, widths, classes), obs)
        base = per_class(run_of, obs - start * widths, classes)
        return cls(runs, run_of, join, key, n, *at, base)

    @property
    def first(self):
        """Each class's first row."""
        return np.cumsum(self.n) - self.n

    def of_rows(self):
        """Each row's class, and its first observation: forms."""
        _, length, _, widths = self.runs
        return pieces(length, self.cls, 0), pieces(length, self.obs, widths)


def cross(sets, sized, layout):
    """(EAt, EN) of the class-major cross rows over the set runs `sets`
    (`RunClasses`), forms: a run's rows are consecutive in their class, so its entries
    are one affine piece (classpos base + local, classrow (base + local last) / 4).
    None where classrow's bases are off four (the tables)."""
    c, local = sets.cls, sets.start - sets.first[sets.cls]
    base, last = sized.base[c], sized.last[c]
    en = pieces(sets.length, sized.lanes4[c], 0)
    if layout != "classrow":
        return pieces(sets.length, base + local, 1), en
    if (base % 4).any() or (last % 4).any():
        return None
    return pieces(sets.length, (base + local * last) // 4, last // 4), en


def cross_bases(owners, sets, sized):
    """(EBase, ENc) an owner class of `owners` (`Owners`): its class-position rows'
    entry base[s] - first[s] + row and lanes lanes4[s], s the row class of every row
    it holds. None where an owner class's rows lie in two row classes: O(runs)."""
    start, length = owners.runs[:2]
    lo, hi = segments.at(sets.of, start), segments.at(sets.of, start + length - 1)
    s = per_class(owners.cls, lo, len(owners.n))
    if not (np.array_equal(lo, hi) and np.array_equal(s[owners.cls], lo)):
        return None
    return sized.base[s] - sets.first[s], sized.lanes4[s]


@dataclass(frozen=True, eq=False)
class Places:
    """A writer over a declared class's runs (`tables.proved`): `at` (runs, most) the
    place in its row of each member of a run's rows, -1 past the run's members."""

    at: np.ndarray


def writers(stores):
    """`tables.proved` of the writers [(name, `Places`)] of one class's runs: a writer
    stores to row * width + place, 0 <= place < width, the places of a run's members
    alike in each of its rows, so two stores collide only where one run's places do.
    O(runs x members)."""
    at = np.concatenate([p.at for _, p in stores], 1)
    writer = np.repeat(np.arange(len(stores)), [p.at.shape[1] for _, p in stores])
    code = np.where(at >= 0, at, -1 - np.arange(at.shape[1]))  # (absent: apart)
    order = np.argsort(code, axis=1, kind="stable")
    same = np.diff(np.take_along_axis(code, order, 1), axis=1) == 0
    twice = np.zeros(code.shape, bool)
    twice[:, 1:] |= same
    twice[:, :-1] |= same
    hit = np.zeros(code.shape, bool)
    np.put_along_axis(hit, order, twice, 1)
    bad = set(writer[hit.any(0)].tolist())
    return {name for i, (name, _) in enumerate(stores) if i not in bad}


__all__ = [
    "ADDRESS",
    "Owners",
    "Places",
    "RunClasses",
    "TABLES",
    "cross",
    "cross_bases",
    "declared",
    "displaced",
    "gathered",
    "held",
    "identity",
    "per_class",
    "tiles",
    "why_not",
    "writers",
]
