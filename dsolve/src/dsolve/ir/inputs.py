# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Check input data: a problem's input data checked against its declarations.
`check_input_data(pb)` refuses, together, a space without one size (declared, or a
table's or a field's rows over it), a table that is not a row of its codomain per row of
its domain or breaks a property its map declares, rows of the wrong shape or kind (a
variable's floats, a data field's numbers against its schema, a hold's, a per-row
bound's floats), an initial value that is not finite, and bounds out of order, NaN or
with no finite point. A data field's values may be NaN: an observation's validity reads
them (an invalid one's NaN pixel). A join's size is its number of agreeing pairs,
counted from its sides' keys: its rows are made only where a reader asks for them
(`rows`, a path from the join). How many of its rows project on a row of a side
is counted the same way (`pairs`, `fan_in`)."""

from __future__ import annotations

import os
import zlib
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import numpy as np

from dsolve.errors import Collector

from .builder import is_array
from .segments import Segments, form_of, pieces, whole
from .shared import Made
from .nodes import FROM_INPUTS, Data, Hold, Join, Landmark, Map, Path, Space, Var, where
from .tables import Runs, distinct

#: the dtypes of the rows a carrier holds on its device (`to_ir`'s datum): numpy's
#: twins, which its checks reduce there
CARRIED = ("float64", "float32", "float16", "int64", "int32", "int16", "int8", "uint8")


class InitialRows:
    """Rows on their carrier. Explicit array reads alone bring them to the host.
    Checks read current values and bounds, returning counts and at most eight rows.
    """

    def __init__(self, value):
        self.value = value
        self.shape = tuple(value.shape)
        try:
            self.dtype = np.dtype(str(value.dtype).removeprefix("torch."))
        except TypeError:
            self.dtype = read_rows(self).dtype

    def __len__(self):
        return self.shape[0]

    def bad_weight(self, nonzero: bool) -> bool:
        """Whether any weight fails, reduced on the carrier (`bad_weight`)."""
        return bad_weight(self.value, self.dtype, nonzero)

    def version(self, box):
        """A proof can be consumed once only while every mutable carrier agrees."""
        carriers = [self, *(a for a in box or () if isinstance(a, InitialRows))]
        if any(
            not hasattr(a.value, "is_inference") or a.value.is_inference()
            for a in carriers
        ):
            return None
        return tuple(a.value._version for a in carriers)

    def _check(self, width, box):
        """One carrier reduction of finite entries, valid boxes and outside rows."""
        if (
            len(self)
            and width == 1
            and (box is None or all(a.shape == (1,) for a in box))
        ):
            lo, hi = (-np.inf, np.inf) if box is None else (a[0] for a in box)
            limits = self.value.new_empty(2).double()  # (fp64, a verdict alone read)
            limits[0], limits[1] = self.value.detach().aminmax()
            ok = limits.isfinite().all() & (limits[0] >= lo) & (limits[1] <= hi)
            if bool(_host(ok, "verdicts")):
                return 0, True, ([], 0)
        x = self.value.detach().reshape(-1, width)
        n = len(x)
        fits = box is not None and all(
            a.shape in ((1,), (width,), (n, width)) for a in box
        )
        valid, inside = x.new_ones((), dtype=bool), x.new_ones((), dtype=bool)
        if fits:

            def on(a):  # (a host side broadcast to the rows: built once)
                a = a.value if isinstance(a, InitialRows) else a
                if hasattr(a, "detach"):
                    return a.detach().to(device=x.device)
                a = a[tuple(slice(1) if s == 0 else slice(None) for s in a.strides)]
                return x.new_empty(0).double().new_tensor(a)

            lo, hi = map(on, box)
            valid = ((lo <= hi) & (lo < np.inf) & (hi > -np.inf)).all()
            inside = ~((x < lo) | (x > hi)).any()
        if bool(_host(x.isfinite().all() & valid & inside, "verdicts")):
            return 0, fits, ([], 0)
        # Detailed counts and indices exist only after a failing reduction.
        x = x.double()
        flags = x.new_zeros((n + 1, 3)).long()
        flags[:n, 0] = (~x.isfinite()).sum(1)
        if fits:
            invalid = (~((lo <= hi) & (lo < np.inf) & (hi > -np.inf))).sum(-1)
            flags[: n if invalid.ndim else n + 1, 1] = invalid
            flags[:n, 2] = ((x < lo) | (x > hi)).any(1)
        bad, invalid, outside = map(int, _host(flags.sum(0), "facts"))
        first = _host(flags[:, 2].nonzero()[:8, 0], "facts").tolist() if outside else []
        return bad, fits and not invalid, (first, outside)


#: the numbers the owner moved to the host, by what for: a carrier's ("rows"), a
#: reduction's bool ("verdicts"), counts and row indices ("facts"); each counted where
#: it is moved (`_host`), a failure's diagnostic included
MOVED = Counter()

#: the fewest observations an owner run of a join holds on average for the ordered
#: runs to be made (`CheckedInputs.join_runs`). Below it a run's facts, an edge list
#: each, can hold more host bytes at their peak than the expanded rows they replace
#: (measured, an edge list a run of widths 1 to 16: up to 1.25 times at 4, at most
#: 0.79 at 8)
RUN_MEMBERS = 8


#: The active admission's preference hook. Only its own checked inputs consult it.
PREFERENCE = ContextVar("dsolve.ir.preference", default=None)


#: the fewest owners a listed edge of a join's ordered runs (its rows over the
#: entries of its runs' edge lists) for a reader of forms to be handed their forms
#: (`compresses`). A form holds 7 entries a listed edge at the most, so 8 is the
#: least whole number that bounds it below its table. Measured (ms to a join's three
#: tables, forms against rows, at 1, 2, 4, 8, 16, 32 owners a listed edge of 20,000
#: runs of 12 edges): 41.5, 33.8, 30.2, 26.9, 27.0, 27.1 against 9.4, 13.9, 28.5,
#: 62.4, 134, 406: no larger constant is supported, and no form is faster under 4
FORM_MEMBERS = 8

#: a run's Python passes of the two projections (`CheckedInputs.table`), measured:
#: 0.5 us left and 1.1 us right a run (100,000 runs of one owner). The expansion
#: they replace sorts the join's key rows (edges and owners), at least 0.2 us a row
#: (20,016 to 295,506 rows). The runs are projected where their passes cost no more.
PASS_SECONDS, KEY_SECONDS = 1.6e-6, 2e-7


class ProofMemo(dict):
    """One attempt's memo (a prepare's host proofs, `attempt`'s derivations): read as
    None once it ended, and in any process but the one that made it (a forked child's
    copy of an open one is an ended one there: the child makes its own)."""

    open = True

    def __init__(self, *args):
        super().__init__(*args)
        self.pid = os.getpid()


def shared(memo):
    """`memo`, or None where it is an attempt's that ended (`ProofMemo`)."""
    ended = isinstance(memo, ProofMemo) and not (memo.open and memo.pid == os.getpid())
    return None if ended else memo


#: at every hit of `once`, also make the value afresh and compare (the suites turn it
#: on: declared code that is no function of its arguments inside one attempt fails)
VERIFY = False
#: the memo of the attempt the caller runs in (`attempt`): None outside one
_ATTEMPT = ContextVar("dsolve.ir.attempt", default=None)


@contextmanager
def attempt(of):
    """The caller's block as one attempt of `of`, the problem its call was given (a
    prepare, a compile): one call on one problem in one process, inside which declared
    code is taken as a function of its arguments (`once`). Its memo is open to `once`
    while the block runs, and ended and emptied when the block returns or raises. A
    block of the same object inside it is this attempt's (a prepare's compile). Any
    other block opens its own (a prepare or a compile that declared code starts), and
    this one is open again when that one ends. A thread reads the memo only where it
    was started on a copy of the attempt's context, a forked process never, and
    neither past the attempt's end (`shared`)."""
    memo = shared(_ATTEMPT.get())
    if memo is not None and memo.of is of:
        yield
        return
    memo = ProofMemo()
    memo.of, memo.lock = of, Lock()
    token = _ATTEMPT.set(memo)
    try:
        yield
    finally:
        with memo.lock:  # (`once` publishes under it: an ended memo takes nothing)
            memo.open, memo.of = False, None
            memo.clear()
        _ATTEMPT.reset(token)


def once(k: tuple, held: tuple, make, same=lambda a, b: a == b):
    """`make()`, a derivation that runs declared code (a type's operations, an
    objective), once an attempt per the arguments of the call it is: the plain values
    `k` (its kind first) and the objects `held`, by identity. Declared code is taken as
    a function of these inside one call on one problem (`attempt`): another call, also
    one the declared code starts, is another attempt. The entry holds them alive, so
    no other object takes an identity while the attempt is open. An entry is written
    whole after its `make()` returned, and only while the attempt is open: whoever asks
    meanwhile (the same code calling in again, a thread) makes its own. Nothing is kept
    past the attempt, so what changed between two calls is read by the next. Outside
    an attempt: made at every call. Under `VERIFY` a hit is made afresh too and `same`
    compares."""
    memo = shared(_ATTEMPT.get())
    if memo is None:
        return make()
    k = (*k, *map(id, held))
    got = memo.get(k)
    if got is None:
        got = held, make()
        with memo.lock:  # (`attempt`'s end: past it, nothing is published)
            if shared(memo) is not None:
                memo[k] = got
    elif VERIFY and not same(got[1], make()):
        raise RuntimeError(f"ir.inputs.VERIFY: {k[0]} changed inside one attempt")
    return got[1]


def _host(t, kind: str = "rows") -> np.ndarray:
    """`t`'s numbers on the host (a tensor's, a list's or a tuple's: its tensors'
    too), counted in `MOVED[kind]`: the owner's one mover. A host array passes."""
    if isinstance(t, np.ndarray | np.generic):
        return t  # (on the host already: nothing moves)
    if kind == "verdicts":  # (a reduction's one scalar, read as a bool)
        got = np.asarray(t.item())
    elif isinstance(t, (list, tuple)):
        got = np.asarray(t)
    else:
        got = t.detach().cpu().numpy()
    MOVED[kind] += got.size
    return got


def entry(v, carried: bool = False):
    """A solve's rows as admission reads them, the one entry of its values and data
    (`checks.replaced`, `PlanFacts.base`): a tensor or an array as given (a tensor on
    its carrier, `InitialRows`, if `carried`), any other (a list or a tuple, of numbers
    or of tensors) its numbers on the host, moved by `read_rows`."""
    v = v if hasattr(v, "dtype") else read_rows(v)
    return InitialRows(v) if carried and hasattr(v, "detach") else v


def read_rows(value, *, dtype=None, check=None, rows=None, verdict=False):
    """Read rows explicitly, the owner of every host transfer of admission (each
    counted, `MOVED`): a carrier's reduction facts (`check`, `InitialRows._check`);
    `verdict`: whether any of `value` is set, reduced where it lives; `rows` (bool (m,)
    on the carrier): whether any is set, then the set rows alone of the carrier viewed
    as m rows (`reshape(m, -1)`), the view the mask was made on (a pose rule's (-1, 12)
    poses, `poses.certified`'s), with their indices (None: none set); else its numbers
    on the host (a list's or a tuple's moved here, a host array's as they are).
    """
    if verdict:
        return bool(_host(value.any(), "verdicts"))
    if isinstance(value, InitialRows):
        if check is not None:
            return value._check(*check)
        value = value.value
    if rows is not None:
        if not read_rows(rows, verdict=True):
            return None
        at = rows.nonzero()[:, 0]  # (the set rows alone of the mask's view, (m, -1))
        one = len(value) == len(rows)  # (a record a row: its records, strided or not)
        got = _host(value[at] if one else value.reshape(len(rows), -1)[at])
        got = got.reshape(len(at), -1)
        return np.asarray(got, dtype=dtype), _host(at, "facts")
    if hasattr(value, "detach") or isinstance(value, (list, tuple)):
        value = _host(value)
    return np.asarray(value, dtype=dtype)


def edge_runs(start, length, order, lo, hi):
    """(owner starts, lengths, ordered edge lists, member counts) of a join's owner
    runs, a run's edges `order[lo:hi]`: `CheckedInputs.join_runs`' value (a
    `shared.producer`)."""
    lists, empty = {}, order[:0]  # (one list a key: repeated keys share it)
    edges = tuple(
        lists.setdefault(a, order[a:b]) if b > a else empty
        for a, b in zip(lo.tolist(), hi.tolist())
    )
    return start, length, edges, hi - lo


def run_rows(runs, side: int):
    """The rows of a join's projection (0: the edge of each of its rows, 1: the owner)
    by its ordered `runs` (a `shared.producer`): no key of the join is sorted."""
    starts, lengths, edges, widths = runs
    out = np.empty(lengths @ widths, np.int64)
    at = 0
    for start, n, edge in zip(starts, lengths, edges):
        if not len(edge):
            continue
        end = at + n * len(edge)
        block = out[at:end].reshape(n, len(edge))
        block[:] = np.arange(start, start + n)[:, None] if side else edge
        at = end
    return out


def run_offsets(runs) -> tuple:
    """A join's ordered `runs` (`CheckedInputs.join_runs`' value) as its rows and its
    edge lists lie, end to end: each run's first row of the join and its first entry
    of the edge lists' concatenation. The one rule of that layout (`run_form`, a
    points class's tiles and lane runs)."""
    _, lengths, _, widths = runs
    size = lengths * widths
    return np.cumsum(size) - size, np.cumsum(widths) - widths


def run_form(runs, side: int):
    """`run_rows` as the form the runs are the facts of (`segments`, a
    `shared.producer`): a segment a run, a block an owner of it, a place an edge of
    its list. No row of the join is made and no key of it sorted."""
    starts, lengths, edges, widths = runs
    rows, first = run_offsets(runs)
    at = np.append(rows, lengths @ widths)
    if side:
        return Segments(at, starts, 0 * widths + 1, widths)
    terms = np.concatenate([*edges, widths[:0]])
    return Segments(at, 0 * widths, None, widths, None, terms, first)


def compresses(runs) -> bool:
    """Whether a join's ordered runs (`CheckedInputs.join_runs`' value) are taken as
    forms: `FORM_MEMBERS` owners a listed edge at the least, and an edge listed (an
    empty join: arrays, no run's facts held)."""
    _, lengths, _, widths = runs
    listed = widths.sum()
    return listed > 0 and lengths @ widths >= FORM_MEMBERS * listed


class CheckedInputs:
    """A problem's checked input data: `size(space)`, `keys(join)`, `rows(join)`,
    `resolve(path)`, `pairs(join, side)`, `fan_in(path)`."""

    def __init__(self, pb, preference=None):
        self.sources = {}  # datum -> offsets of its observation rows by host
        self.physical = pb.data_operands()
        self._preference = preference
        self.pb, self.sizes, self._rows, self._boxes, self._sizes = pb, {}, {}, {}, {}
        self._initial, self._forms = {}, {}  # (`_forms`: `table`'s, of `forms`)
        # (the maps whose tables `check_input_data` accepted: the run proof's keys)
        self._join_facts, self._accepted = {}, set()

    def __capture_children__(self) -> dict:
        """Replay reads the uploaded rows and tables through their prepared bindings."""
        return {}

    def _box(self, field) -> tuple:
        """Checked lower and upper rows, possibly still on their carriers."""
        return self._boxes[field]

    def table(self, m: Map, made: bool = False, memo=None, forms=False):
        """`made`: a join projection's rows by its ordered runs as they are held, not
        made until read (a `shared.Made`). `forms`: a reader of forms is handed a
        join projection's as the form of the join's ordered runs where they compress
        (`join_runs`, from `memo` where given, `compresses`: `run_form`)."""
        if forms and m.of and m.of not in self._forms:
            runs = self.join_runs(m.of[0], memo)
            runs = runs if runs is not None and compresses(runs) else None
            self._forms[m.of] = None if runs is None else Made(run_form, runs, m.of[1])
        if forms and m.of and self._forms[m.of] is not None:
            return self._forms[m.of] if made else self._forms[m.of].value
        if not m.of:
            return np.asarray(self.pb.input_data[m, "table"])
        if m.of not in self._rows:
            j, side = m.of
            runs = self.join_runs(j)
            keys = 0 if runs is None else self.size(j.a) + self.size(j.b)
            if runs is None or PASS_SECONDS * len(runs[0]) > KEY_SECONDS * keys:
                self._rows.update(zip(((j, 0), (j, 1)), self._expanded_rows(j)))
            else:
                self._rows[m.of] = Made(run_rows, runs, side)
        rows = self._rows[m.of]
        return rows if made or type(rows) is not Made else rows.value

    def lazy(self, path, forms=False, ordered=False):
        """`resolve(path)`, one projection of a join as `table` holds it (`made`): a
        reader that only registers its rows (a table) makes no array of them, and
        one that reads forms (`forms`) no row. `ordered`: a path of no map, a
        declared class's (`generator.regular`), as its rows' one piece."""
        if ordered and not path.maps:
            return pieces([self.size(path.start)], [0], 1)
        one = len(path.maps) == 1 and path.maps[0].of
        return (
            self.table(path.maps[0], True, forms=forms) if one else self.resolve(path)
        )

    def resolve(self, path, read=None, identity=None):
        """The row of `path.end` each row of `path.start` reaches (read-only: one
        map's own table), the one traversal of a path. `read(table)` converts each
        map's table to the array type the caller composes in, and `identity(n)` builds
        the indices of a path with no maps (`ExecutionContext.rows` passes torch's on
        a device). Without them NumPy composes on the host."""
        v = None
        for m in path.maps:
            table = self.table(m) if read is None else read(self.table(m))
            v = table if v is None else table[v]
        if v is not None:
            return v
        n = self.size(path.start)
        return np.arange(n, dtype=np.int64) if identity is None else identity(n)

    def runs(self, path) -> tuple:
        """Consecutive runs of a path, using its table's construction when direct."""
        if len(path.maps) == 1 and not path.maps[0].of:
            table = self.pb.input_data[path.maps[0], "table"]
            if isinstance(table, Runs):
                return table.runs()
        table = self.resolve(path)
        start = np.r_[0, np.flatnonzero(table[1:] != table[:-1]) + 1][: len(table)]
        return start, table[start], np.diff(np.r_[start, len(table)])

    def proof_memo(self) -> ProofMemo:
        """A fresh setup memo sharing ordered joins with this input's projections,
        and the rows located through them (`_proved`), while its attempt is open."""
        return ProofMemo({("join runs", self): self._join_facts})

    def release_proofs(self) -> None:
        """The ordered joins released (made again for a later read), and the rows
        located through them, verified first (`verify_proofs`), as its attempt ends.
        The rows of the projections made stay, as every reader keeps them. A
        caller's own memo (a plain dict passed as `memo`) is not this input's: it
        keeps what it holds as long as its caller keeps it, and nothing verifies it."""
        self.verify_proofs()
        self._join_facts.clear()

    def drop_proofs(self) -> None:
        """Rows made through the joins (`_proved`) dropped unverified: joins stay."""
        for key in {key for _, key, _ in self._join_facts.pop("proved", {}).values()}:
            del self._join_facts[key]

    def verify_proofs(self) -> None:
        """The rows located through the ordered joins (`_proved`), each against the
        checksum of what it was when made, wherever an attempt returns a plan (a
        structure's end, `release_proofs`). Rows that changed while they were shared
        are refused by name and dropped with the joins: no plan is made of them."""
        kept = self._join_facts.get("proved", {}).values()
        changed = {key for export, key, was in kept if zlib.crc32(export) != was}
        if changed:
            self._join_facts.clear()
            named = sorted(
                f"{what} of {' > '.join(where(x) for x in (path.start, *path.maps))}"
                for what, path, *_ in changed
            )
            raise ValueError(
                "rows shared through a prepare's memo were written after it made "
                "them (they are read-only: a registered implementation copies them "
                f"to write), so no plan is prepared from them: {'; '.join(named)}"
            )

    def _proved(self, memo, key, make) -> tuple:
        """`make()`'s arrays, made once a prepare: kept with `memo`'s ordered joins,
        which the setups of a plan share and `release_proofs` drops. The memo alone
        holds what it keeps: the arrays `make` made (its own copy of one that reads
        another array's buffer), frozen, each behind a read-only export and with a
        checksum of its bytes as made. Every asker gets an array of its own over
        that export (no bytes move). Its header (a shape set in place) is that
        asker's, and it cannot be made writeable: numpy refuses an ordinary write at
        once. A write numpy does not refuse changes what the other askers read, and
        is caught before a plan is returned (`verify_proofs`: the checksum). Without
        a memo, or with an ended one (`shared`): made at every call, as given."""
        if (memo := shared(memo)) is None:
            return make()
        facts = memo.setdefault(("join runs", self), {})
        if key not in facts:
            made = tuple(a if a.base is None else a.copy() for a in make())
            for array in made:
                array.setflags(write=False)
            facts[key] = kept = tuple(memoryview(array) for array in made)
            proved = facts.setdefault("proved", {})
            proved.update((id(e.obj), (e, key, zlib.crc32(e))) for e in kept)
        return tuple(np.asarray(export) for export in facts[key])

    @staticmethod
    def _reading(array) -> tuple:
        """An array's interpretation of its buffer: where it starts, its shape, its
        strides and its dtype."""
        at = array.__array_interface__["data"][0]
        return at, array.shape, array.strides, array.dtype

    def source_offsets(self, join):
        """One interval per host, from the join's checked edge and owner runs."""
        runs = self.join_runs(join, every=True)
        if runs is None:
            return None
        owner = join.on[0][1]
        hosts = self.runs(owner)[1]
        if (np.diff(hosts) <= 0).any():
            return None
        offsets = np.full(self.size(owner.end) + 1, self.size(join), np.int64)
        offsets[hosts] = run_offsets(runs)[0]
        return np.minimum.accumulate(offsets[::-1])[::-1]

    def join_runs(self, j: Join, memo=None, *, every: bool = False) -> tuple | None:
        """(owner starts, lengths, ordered edge lists, member counts) of a single-key
        join with a direct owner key. None for other forms. Edges are grouped once,
        in their row order. Repeated owner keys share that list. Certified owner
        runs are read without expanding or scanning their table. No join row is
        made. Empty edge lists are retained, so callers can test positive fan-in.
        `every`: runs that do not compress too (an asker that tiles each run, the
        generated points class).
        """
        facts = (
            self._join_facts
            if (memo := shared(memo)) is None
            else memo.setdefault(("join runs", self), {})
        )
        if every:  # (its own fact: the compressing runs keep the join's key)
            if (j, "every") not in facts:
                facts[j, "every"] = self._ordered_edges(j, every=True)
            return facts[j, "every"]
        if j not in facts:
            facts[j] = self._ordered_edges(j)
        return facts[j]

    def _ordered_edges(self, j, every: bool = False):
        """Declined (None) for other forms, for a key table validation has not
        accepted (refused, or not checked yet: the expansion keeps its findings) and
        for runs that do not compress (`RUN_MEMBERS`)."""
        if not isinstance(j, Join) or len(j.on) != 1:
            return None
        edge, owner = j.on[0]
        if len(owner.maps) != 1 or owner.maps[0].of:
            return None
        # (a projection's table holds the inner join's own row numbers)
        if any(not m.of and m not in self._accepted for m in edge.maps + owner.maps):
            return None
        start, host, length = self.runs(owner)
        keys = self.resolve(edge)
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        lo, hi = (np.searchsorted(keys, host, side=s) for s in ("left", "right"))
        small = length @ (hi - lo) < RUN_MEMBERS * len(start)
        if self._preference is not None and self._preference is PREFERENCE.get():
            small = self._preference("join runs.size", self.pb.nodes.index(j), small)
        if small and not every:
            return None
        return Made(edge_runs, *map(np.asarray, (start, length, order, lo, hi)))

    def representatives(self, path, memo=None, forms=False) -> tuple:
        """Sorted destinations and their first observation, as arrays. Direct join
        projections use ordered owner runs. Other paths retain the expanded rule.
        With a memo the arrays are made once a prepare (`_proved`: a plan's
        refreshes ask for the same). An asker reads its rows and copies them to
        write: with a memo they are shared and not writeable. `forms`: an asker
        that reads forms says so (the generated classes' refresh does) and is
        handed the owner side's by its runs where they compress as forms of its
        own (`_owners`), which `take` composes. Any other asker is handed arrays
        whatever the join, and this is the one place that hands either.
        """
        j = path.start
        owners = forms and isinstance(j, Join) and path.maps == (j.right,)
        runs = self.join_runs(j, memo) if owners else None
        if runs is not None and compresses(runs):
            return self._owners(runs)
        key, make = ("representatives", path), self._representatives
        return self._proved(memo, key, lambda: make(path, memo))

    @staticmethod
    def _owners(runs) -> tuple:
        """The owner side's representatives by its runs, as forms (`segments`): a
        run's owners and the first row of each are an affine piece."""
        start, length, _, widths = runs
        base, keep = np.cumsum(length * widths) - length * widths, widths > 0
        dest = pieces(length[keep], start[keep], 1)
        return dest, pieces(length[keep], base[keep], widths[keep])

    def _representatives(self, path, memo) -> tuple:
        j = path.start
        direct = isinstance(j, Join) and path.maps in ((j.left,), (j.right,))
        runs = self.join_runs(j, memo) if direct else None
        if runs is None:
            return np.unique(self.resolve(path), return_index=True)
        start, length, edges, widths = runs
        base = np.cumsum(length * widths) - length * widths
        if path.maps == (j.left,):
            first, seen = np.full(self.size(j.a), -1, np.int64), set()
            for offset, edge in zip(base, edges):
                if id(edge) not in seen:
                    first[edge] = offset + np.arange(len(edge))
                    seen.add(id(edge))
            dest = np.flatnonzero(first >= 0)
            return dest, first[dest]
        size = int(length[widths > 0].sum())
        dest, first, at = np.empty(size, np.int64), np.empty(size, np.int64), 0
        for s, n, width, offset in zip(start, length, widths, base):
            if width:
                rank = np.arange(n)
                dest[at : at + n], first[at : at + n] = s + rank, offset + rank * width
                at += n
        return dest, first

    def take(self, path, rows, memo=None) -> np.ndarray:
        """Resolve only selected rows. A join projection locates those observations
        in its ordered runs, then resolves the remaining path on that side alone.
        Rows the memo made (`_proved`: an asker's array over a kept export, reading
        it whole and as made) are resolved once a prepare. Anything else is resolved
        at every call: a caller's own array, a read-only one too, no rows, and a
        part or a reshaping of what the memo made. An empty path resolves nothing
        (the rows as they are). With a memo the rows resolved once are shared and
        read-only: copy them to write. Rows that are a form (`representatives`,
        `forms`) are composed off the facts, nothing kept (`_composed`).
        """
        if rows is None:
            return self.resolve(path)[None]
        if form_of(rows) is not None:
            return self._composed(path, rows, memo)
        facts = {} if memo is None else memo.get(("join runs", self), {})
        owner = getattr(getattr(rows, "base", None), "obj", None)
        kept = facts.get("proved", {}).get(id(owner)) if path.maps else None
        mine = None if kept is None else np.asarray(kept[0])
        if mine is None or self._reading(rows) != self._reading(mine):
            return self._take(path, rows, memo)
        key = "take", path, id(owner)
        return self._proved(memo, key, lambda: (self._take(path, mine, memo),))[0]

    def _take(self, path, rows, memo) -> np.ndarray:
        if not path.maps:
            return np.asarray(rows, np.int64)
        j = path.start
        projected = isinstance(j, Join) and path.maps[0] in (j.left, j.right)
        runs = self.join_runs(j, memo) if projected else None
        if not projected:
            for m in path.maps:
                if m.of:
                    rows = self._take(Path(m.domain, (m,)), rows, memo)
                else:
                    rows = self.table(m)[rows]
            return rows
        if runs is None:
            first, end, order = self._join_offsets(j)
            owner = np.searchsorted(end, rows, side="right")
            m, *tail = path.maps
            selected = owner if m == j.right else order[rows + first[owner]]
            return self._take(Path(m.codomain, tuple(tail)), selected, memo)
        if not len(rows):
            return np.empty(0, np.int64)
        start, length, edges, widths = runs
        end = np.cumsum(length * widths)
        at = np.searchsorted(end, rows, side="right")
        within = rows - (end - length * widths)[at]
        if path.maps[0] == j.right:
            side, selected = j.b, start[at] + within // widths[at]
        else:
            unique = {id(e): e for e in edges}
            sizes = np.array([len(e) for e in unique.values()], np.int64)
            offsets = dict(zip(unique, np.cumsum(sizes) - sizes))
            first = np.array([offsets[id(e)] for e in edges], np.int64)
            selected = np.concatenate(tuple(unique.values()))[
                first[at] + within % widths[at]
            ]
            side = j.a
        return self._take(Path(side, path.maps[1:]), selected, memo)

    def _composed(self, path, rows: Segments, memo):
        """`take` at rows that are a form: the first map's form at them, then the
        rest of the path through it (`Segments.through`), a form where the
        composition holds one. Else the path's table at the rows' (`whole`)."""
        if not path.maps:
            return rows
        m = path.maps[0]
        runs = self.join_runs(m.domain, memo) if m.of else None
        first = (
            self.table(m, memo=memo, forms=True)
            if runs is not None and compresses(runs)
            else None
        )
        at = None if form_of(first) is None else rows.through(first)
        if at is None:
            return self._take(path, whole(rows), memo)
        if not len(rows):
            return np.empty(0, np.int64)
        j, side = m.of
        rest = Path((j.a, j.b)[side], path.maps[1:])
        if not rest.maps:
            return at
        if all(not m.of for m in rest.maps):
            done = at.through(self.resolve(rest))
            if done is not None:
                return done
        return self._composed(rest, at, memo)

    def owner_extent(self, paths, n, memo):
        """Equal eliminated reads and their minimum and maximum fan-in."""
        j = paths[0].start
        if isinstance(j, Join) and all(p.maps == (j.right,) for p in paths):
            runs = self.join_runs(j, memo)
            if runs is not None:
                widths = runs[3]
                return True, (int(widths.min()), int(widths.max())) if n else (0, 0)
        one = paths[0]
        if not one.maps and all(p == one for p in paths):  # (each row read once)
            m = self.size(one.start)
            return True, (1 if 0 < m and n <= m else 0, 1 if m else 0) if n else (0, 0)
        rows = [self.resolve(path) for path in paths]
        count = np.bincount(rows[0], minlength=n)
        same = all(np.array_equal(r, rows[0]) for r in rows[1:])
        return same, (int(count.min()), int(count.max())) if n else (0, 0)

    def size(self, s: Space) -> int:
        """The rows of `s`; a join's: per row of `j.b` the rows of `j.a` agreeing on
        every key, summed (no row of the join is made)."""
        if not isinstance(s, Join):
            return self.sizes[s]
        if s not in self._sizes:
            self._sizes[s] = self._join_size(s)
        return self._sizes[s]

    def _join_size(self, j: Join) -> int:
        """Count checked single-key joins from a direct right-side Runs owner.

        For a dense key domain, sum run lengths times left-key multiplicities,
        using only domain-, left-side- and run-sized arrays. Out-of-range keys,
        sparse key domains (more keys than left rows plus runs), and other joins
        use the general count.
        """
        if len(j.on) == 1:
            edge, owner = j.on[0]
            if len(owner.maps) == 1 and not owner.maps[0].of:
                table = self.pb.input_data[owner.maps[0], "table"]
                if isinstance(table, Runs):
                    _, values, lengths = self.runs(owner)
                    n = self.size(owner.end)
                    if n <= self.size(edge.start) + len(values):
                        ka = self.resolve(edge)
                        if all(
                            not a.size or 0 <= a.min() <= a.max() < n
                            for a in (ka, values)
                        ):
                            per = np.bincount(ka, minlength=n)
                            return int(per[values] @ lengths)
        return int(self.pairs(j, 1).sum())

    def pairs(self, j: Join, side: int) -> np.ndarray:
        """Per row of a side of `j` (0: `j.a`, 1: `j.b`), the rows of the other
        side agreeing with it on every key: the rows of the join that project on
        it. From the two sides' keys (one sort of the other side's): no row of the
        join is made."""
        ka, kb = self.keys(j)
        mine, other = (kb, ka) if side else (ka, kb)
        keys, per = np.unique(other, return_counts=True)
        if not len(keys):
            return np.zeros(len(mine), np.int64)
        at = np.searchsorted(keys, mine).clip(max=len(keys) - 1)
        return np.where(keys[at] == mine, per[at], 0)

    def fan_in(self, path) -> np.ndarray:
        """How many rows of `path.start` reach each row of `path.end`. A path that
        leaves a join by its projection is counted over the join's keys (`pairs`,
        exact below 2**53 rows): no row of the join is made."""
        maps, n, weights = path.maps, self.size(path.end), None
        if maps and maps[0].of:
            weights, maps = self.pairs(*maps[0].of), maps[1:]
        if not maps:
            return np.ones(n, np.int64) if weights is None else weights
        at = self.resolve(Path(maps[0].domain, maps))
        return np.bincount(at, weights, n).astype(np.int64)

    def keys(self, j: Join) -> tuple:
        """(each row of `j.a`'s key, each row of `j.b`'s): one integer per row, equal
        where the rows agree on every key of `j.on`."""
        ka, kb = ([self.resolve(p[side]) for p in j.on] for side in (0, 1))
        code_a, code_b = ka[0], kb[0]
        for p, a, b in zip(j.on[1:], ka[1:], kb[1:]):
            n = self.size(p[0].end)
            code_a, code_b = code_a * n + a, code_b * n + b
        return code_a, code_b

    def rows(self, j: Join) -> tuple:
        """(the row of `j.a`, the row of `j.b`) of each of `j`'s rows: over `j.b`'s
        rows in order, then the agreeing rows of `j.a` in order."""
        return self.table(j.left), self.table(j.right)

    def _join_offsets(self, j):
        """Right-row ends and their offsets into the stable left order."""
        ka = np.stack([self.resolve(p) for p, _ in j.on], 1)
        kb = np.stack([self.resolve(q) for _, q in j.on], 1)
        _, ids = np.unique(np.concatenate((ka, kb)), axis=0, return_inverse=True)
        ia, ib = ids.reshape(-1)[: len(ka)], ids.reshape(-1)[len(ka) :]
        per = np.bincount(ia, minlength=ids.size and ids.max() + 1)
        n = per[ib]
        end = np.cumsum(n)
        offset = (np.cumsum(per) - per)[ib] - (end - n)
        return offset, end, np.argsort(ia, kind="stable")

    def _expanded_rows(self, j):
        offset, end, order = self._join_offsets(j)
        right = np.repeat(np.arange(len(end)), np.diff(end, prepend=0))
        rows = order[np.arange(len(right)) + offset[right]], right
        for array in rows:
            array.setflags(write=False)
        return rows


def check_input_data(pb, *, preference=None) -> CheckedInputs:
    """Check the problem's input data. A compiler check passes its active preference
    hook, consulted only while the same admission serves these inputs."""
    out, b, seen = Collector(), CheckedInputs(pb, preference), {}

    def check(node, ok, got: str, want: str, code: str = "index") -> None:
        if not ok:
            out.add(code, where(node), got, want, "supply input data that fits it")

    for (node, slot), v in pb.input_data.items():
        at = {"size": "", "table": "domain", "init": "space", "value": "space"}
        s = getattr(node, at[slot]) if at.get(slot) else node
        if slot in at and not isinstance(s, Join):
            seen.setdefault(s, set()).add(int(v) if slot == "size" else len(v))
    for s in pb.of(Space):
        if not isinstance(s, Join):
            got = seen.get(s, set())
            check(
                s, len(got) == 1, f"sizes {sorted(got)}", "one size, declared or bound"
            )
            b.sizes[s] = got and min(got)
    out.raise_any()
    for m in pb.of(Map):  # a join's keys are declared before a map over the join
        if isinstance(m.domain, Join):
            out.raise_any()
        source = pb.input_data.get((m, "table"), np.zeros((0, 0)))
        t = np.asarray(source)
        # Runs verifies its exact immutable interpretation, scanning otherwise.
        facts = source.runs() if isinstance(source, Runs) else None
        values = t if facts is None else facts[1]
        n, k = b.size(m.domain), b.size(m.codomain)
        ok = (
            t.shape == (n,)
            and t.dtype == np.int64
            and (not n or 0 <= values.min() <= values.max() < k)
        )
        check(m, ok, f"table {t.dtype}{t.shape}", f"({n},) rows of a space of {k}")
        broken, order = (), True
        if ok and n:
            if m.along is not None:  # its reference path's tables checked first
                out.raise_any()
            counts = {}
            if m.bounded is not None:
                lengths = np.ones(n, np.int64) if facts is None else facts[2]
                for value, length in zip(values, lengths):
                    counts[value] = counts.get(value, 0) + int(length)
            injective = (
                not m.is_injective
                or m.declared_injective
                or (source.distinct() if facts is not None else distinct(t))
            )  # (a recipe's declaration trusted)
            window = True
            if m.window is not None:
                if m.along is None:
                    start, lengths = (
                        (np.arange(n), 1) if facts is None else (facts[0], facts[2])
                    )
                    window = (
                        max(
                            np.abs(values - start).max(),
                            np.abs(values - (start + lengths - 1)).max(),
                        )
                        <= m.window
                    )
                elif facts is None:
                    window = np.abs(t - b.resolve(m.along)).max() <= m.window
                else:
                    other, target, span = b.runs(m.along)
                    start, values, lengths = facts
                    i = j = 0
                    while window and i < len(values) and j < len(target):
                        window = abs(int(values[i]) - int(target[j])) <= m.window
                        end, until = start[i] + lengths[i], other[j] + span[j]
                        i, j = i + (end <= until), j + (until <= end)
            order = not m.sorted or np.all(values[1:] >= values[:-1])
            check(m, order, "a table not sorted", "its declaration", "order")
            broken = [
                name
                for name, kept in (
                    ("injective", injective),
                    ("bounded", m.bounded is None or max(counts.values()) <= m.bounded),
                    ("window", window),
                )
                if not kept
            ]
            check(m, not broken, f"a table not {', '.join(broken)}", "its properties")
        if ok and order and not broken:
            b._accepted.add(m)
    out.raise_any()
    boxes = {
        f: (side(pb, f, "lower", -1), side(pb, f, "upper", 1))
        for f in pb.of(Var, Landmark)
        if f.bounds is not None
        and all(
            getattr(f.bounds, s) is not FROM_INPUTS
            or (
                (f, s) in pb.input_data
                and (
                    pb.input_data[f, s]
                    if isinstance(pb.input_data[f, s], InitialRows)
                    else np.asarray(pb.input_data[f, s])
                ).dtype.kind
                == "f"
            )
            for s in ("lower", "upper")
        )
    }
    valid_boxes = {}
    for (node, slot), v in pb.input_data.items():
        if slot == "sources":
            offsets = b.source_offsets(node.space)
            check(node, offsets is not None, "source rows", "a join in view order")
            if rows(b, node, "value", v, out):
                b.sources[node] = offsets
            continue
        a = (
            None
            if slot in ("size", "table")
            else (v if isinstance(v, InitialRows) else np.asarray(v))
        )
        if a is not None and rows(b, node, slot, a, out):
            bad = None
            if slot == "init" and isinstance(a, InitialRows):
                bad, valid_boxes[node], outside = read_rows(
                    a, check=(len(node.type.storage), boxes.get(node))
                )
                b._initial[node] = (a, outside, a.version(boxes.get(node)))
            finite(node, slot, a, out, bad=bad)
    for f in pb.of(Var, Landmark):
        for s in ("lower", "upper"):
            if f.bounds is not None and getattr(f.bounds, s) is FROM_INPUTS:
                check(f, (f, s) in pb.input_data, f"no {s} rows", "per-row bounds")
    out.raise_any()
    for f in pb.of(Var, Landmark):
        if f.bounds is not None:
            lo, hi = boxes[f]
            w = len(f.type.storage)
            fits = all(x.shape in ((1,), (w,), (b.size(f.space), w)) for x in (lo, hi))
            got = f"bounds {lo.shape}, {hi.shape}"
            want = f"{w} each, holding a finite x: lower <= x <= upper"
            box = (
                valid_boxes[f]
                if f in valid_boxes
                else (
                    fits
                    and (read_rows(lo) <= read_rows(hi))
                    & (read_rows(lo) < np.inf)
                    & (read_rows(hi) > -np.inf)
                )
            )  # False at NaN
            check(f, np.all(box), got, want, "bounds")
            if np.all(box):
                b._boxes[f] = tuple(
                    x
                    if isinstance(x, InitialRows)
                    else np.broadcast_to(x, (b.size(f.space), w))
                    for x in (lo, hi)
                )
    out.raise_any()
    return b


def rows(
    b, node, slot: str, a, out, placed=None, cast=False, held=None, count=None
) -> bool:
    """Whether rows `a` of `node`'s `slot` (no size nor table) have its declared shape
    and kind (`check_input_data`'s rule, refused into `out`): read from `a.shape` and
    `a.dtype` alone, but a hold's row indices. A datum's rows may have the dtype
    `placed` instead, the one its plan places them at (they are cast there anyway),
    and where they replace its rows (`cast`: a load's) any native float dtype for a
    datum of floats (a load casts them where it stages them, `PlanStages._staged`), but
    none wider than the dtype `held` its plan holds them in as given (a cast there would
    round them: refused by name)."""
    f = node.field if isinstance(node, Hold) else node
    n, shape, kind = (
        b.size(f.space) if count is None else count,
        tuple(a.shape),
        a.dtype.kind,
    )
    width = len(f.type.storage) if isinstance(f, (Var, Landmark)) else 0
    if slot == "init":  # n rows of `width` floats, in any row layout
        ok = shape[:1] == (n,) and np.prod(shape) == n * width and kind == "f"
        want = f"{n} rows of {width} floats"
    elif slot in ("lower", "upper"):
        ok, want = shape == (n, width) and kind == "f", f"({n}, {width}) float bounds"
    elif slot == "value" and isinstance(node, Data):
        s = node.schema
        at = str(a.dtype) == s.dtype or (f not in b.physical and str(a.dtype) == placed)
        native = cast and f not in b.physical and kind == "f" and a.dtype.isnative
        at = at or (native and np.dtype(s.dtype).kind == "f")
        ok = shape == (n, *s.shape) and (s.dtype is None or at)
        ok, want = ok and kind in "biuf", f"{s.dtype or ''}{(n, *s.shape)}"
    elif slot == "components":
        ok = shape == (n, f.type.tangent) and a.dtype == bool
        want = f"a ({n}, {f.type.tangent}) bool mask"
    elif slot == "rows":
        mask = a.dtype == bool and shape == (n,)
        ok = len(shape) == 1 and kind in "iu" and np.all((0 <= a) & (a < n))
        ok, want = mask or ok, f"a ({n},) mask or row indices"
    else:
        ok, want = False, "a slot of its declaration"
    if not ok:
        got = f"{slot} {a.dtype}{shape}"
        out.add("index", where(node), got, want, "supply input data that fits it")
    elif cast and held and not np.can_cast(a.dtype, held, "safe"):
        ok, why = False, f"the plan holds its rows in {held}, the dtype it was given"
        change = f"prepare it with {a.dtype} rows to load {a.dtype} rows"
        out.add("data", where(node), f"{slot} {a.dtype}", why, change)
    return ok


def finite(node, slot: str, a, out, *, bad=None) -> None:
    """An initial value's rows hold no non-finite entry (`check_input_data`'s rule,
    refused into `out`), rows on their carrier counted there; the rows of another slot
    are not read."""
    if bad is None and slot == "init" and isinstance(a, InitialRows):
        bad = read_rows(a, check=(1, None))[0]
    if bad is None:
        bad = int(np.count_nonzero(~np.isfinite(read_rows(a)))) if slot == "init" else 0
    if bad:
        why = f"init: {bad} non-finite entries"
        out.add("data", where(node), why, "finite", "supply input data that fits it")


def bad_weight(x, dtype, nonzero: bool, *, deferred=False):
    """Whether any weight of `x` (a tensor or host numbers, of numpy's `dtype`) is not
    finite and >= 0 (nonzero for a negative power) as its fp64 value is, reduced
    where the rows live, the verdict alone read (a float tensor's: one reduction)."""
    tensor = hasattr(x, "aminmax") and x.numel()  # (no temporary of its size)
    if tensor and dtype.kind == "f" and dtype.itemsize <= 8:
        lo, hi = x.aminmax()  # (NaN: both NaN)
        bad = (lo <= 0 if nonzero else lo < 0) | ~(hi < np.inf) | lo.isnan()
        return bad if deferred else read_rows(bad, verdict=True)
    if dtype.kind in "bu":  # unsigned tensors need only equality
        bad = (x == 0) & bool(nonzero)
    else:
        lo, hi = 0, np.inf
        if dtype.kind == "f" and dtype.itemsize > 8:
            # The original fp64 check rounds halfway to zero or infinity.
            half = np.longdouble(0.5) ** 1075
            lo = half if nonzero else -half
            hi = np.longdouble(np.finfo(np.float64).max) + np.longdouble(2) ** 970
        bad = (x <= lo) if nonzero else (x < lo)
        if dtype.kind == "f":
            bad |= ~(x < hi)  # includes NaN and positive infinity
    return read_rows(bad, verdict=True)


def side(pb, f, which: str, sign: int) -> np.ndarray:
    """`f`'s `which` bound as floats ((1,), a component's each or a row's each), None
    (unbounded) as `sign` inf."""
    v = getattr(f.bounds, which)
    v = (
        pb.input_data[f, which]
        if v is FROM_INPUTS
        else v
        if isinstance(v, tuple)
        else (v,)
    )
    if isinstance(v, InitialRows):
        return v
    inf = sign * np.inf
    return np.array(v if is_array(v) else [inf if x is None else x for x in v], float)
