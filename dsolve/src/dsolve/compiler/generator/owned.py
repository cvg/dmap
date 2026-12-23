# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The owner fold: an eliminated row's observations walked by their owner.

Prepare proves a rectangular owner incidence and a common class signature per tile.
Cross columns are either invariant over views or have disjoint destinations. The
latter store once in their view, the former accumulate in registers across views.

    table(...)      the owner incidence of a factor's observations, proved
    reads(...)      each gathered input's read kind over that incidence
    major(...)      the member-major copies a fold reads: registered, written at each
                    solve that loads their sources (`Refresh`)
    schedule(...)   the fold's IR rescheduled over the owner's members
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, replace
from hashlib import blake2b

import numpy as np

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.load_placement import substitute
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.buffers import freeze, frozen_fact
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.kernel.ir import InBind as Bind
from dsolve.ir.inputs import CheckedInputs, compresses, shared
from dsolve.ir.nodes import Join, Path, native, TableSchema
from dsolve.ir import segments
from dsolve.ir.segments import Segments, form_of, pieces, whole
from dsolve.solver import lm

from . import regular
from .members import fact
from .tables import Members, distinct

#: the kernels that read a member-major copy
MEMBER_READERS = ("linearize", "owned backsub", "owned merit")


def cross_additions(factor, cols, previous):
    """The cross columns of `factor` at a field and component that an earlier factor of
    the pivot (`previous`, those that may share an owner) keeps too: their stores add
    to the entry, which the elimination clears where the earlier one may not write it
    (`Setup.eliminate`). Read off the declaration: whether the two meet at a row is a
    fact of the observations, and an addition is right either way."""
    held = {
        (traced(old["f"]).ins[i].at.field, c)
        for old in previous
        for i, cs in old["cols"]
        for c in cs
    }
    columns = ((traced(factor).ins[i].at.field, c) for i, cs in cols for c in cs)
    return tuple(j for j, column in enumerate(columns) if column in held)


def _once(memo, key, make):
    """A preparation's facts. No memo outlives its Setup."""
    if (memo := shared(memo)) is None:
        return make()
    if key not in memo:
        value = make()
        for array in value or ():
            if isinstance(array, np.ndarray):
                freeze(memo, array)
        memo[key] = value
    return memo[key]


def _edge_lists(edges):
    """One signature per source, even when that source has many owner runs."""
    unique = {id(e): e for e in edges}
    index = {key: i for i, key in enumerate(unique)}
    return tuple(unique.values()), np.array([index[id(e)] for e in edges], np.int64)


def run_star(checked, via, proved=True, memo=None):
    """The run proof applies to a proved, positive, direct-right single-key star.
    Other incidences keep the expanded producer, including zero-member owners.
    """
    j = via.start
    if not proved or not isinstance(j, Join) or via != Path(j, (j.right,)):
        return None
    runs = checked.join_runs(j, memo)
    no = runs is None or not len(runs[0]) or np.any(runs[3] == 0)
    why = "the expanded producer" if no else None
    if fact("join runs", checked.pb.nodes.index(j), why, "off"):
        return None
    return runs


def table(
    lane,
    rows,
    tile,
    place,
    count,
    block,
    folded=(),
    proved=False,
    *,
    subject=(),
    certificate=None,
    memo=None,
):
    """Owner facts from certified classes (`tables.Certificate`) and owner runs, else
    expanded rows. Only a join's own runs prove its reads (`_read_runs`)."""
    runs = join = None
    if certificate is not None and certificate.runs is not None:
        runs = certificate.runs if proved else None  # (a key's: no join's read proof)
    elif certificate is not None:
        runs = run_star(certificate.checked, certificate.via, proved, memo)
        join = certificate.via.start  # (`checked.join_runs` of this join)
    if runs is None:
        lane, rows = segments.at(lane), segments.at(rows)  # (a declared class's forms)
        return _expanded_table(
            lane, rows, tile, place, count, block, folded, proved, subject
        )
    start, length, edges, widths = runs
    edge_of, place = certificate.classes, np.asarray(place)
    edges, edge_index = _edge_lists(edges)
    per = np.full((len(edges), int(widths.max())), -1, np.int64)
    for k, e in enumerate(edges):
        per[k, : len(e)] = edge_of[e]
    signatures, source_of = distinct(per)
    run_of = source_of[edge_index]
    affine = fact(
        "affine", subject, True if widths.min() == widths.max() else "start", "affine"
    )
    key = certificate.key
    why = None if key is None else regular.why_not(key, start, length, run_of, count)
    if key is not None and fact("rows", subject, why, "off") is None:
        result = _declared(signatures, runs, run_of, join, key, place, block, affine)
        result["subject"] = subject
        result.update(
            zip(
                ("stable", "ignored", "adds"),
                _places(signatures, place, folded, subject),
            )
        )
    else:
        of, counts = np.repeat(run_of, length), np.repeat(widths, length)
        # (unreachable: the certified right projection covers the eliminated space.
        # Its owner runs partition exactly those count rows.)
        assert len(of) == count
        at = (
            count,
            block,
            folded,
            None,
            affine,
            np.cumsum(counts) - counts,
            subject,
        )
        result = _finish(signatures, of, place, counts, *at)
    if shared(memo) is not None and join is not None:
        run_of.setflags(write=False)
        memo["owner runs", id(result["facts"]), join] = runs, run_of
    return result


def _expanded_table(
    lane,
    rows,
    tile,
    place,
    count,
    block,
    folded=(),
    proved=False,
    subject=(),
):
    """The owners of a factor's observations: an eliminated row's members, the rows
    grouped by their members' classes. An owner fold stores a row's entry of a
    column once where one (member, column) of the row reaches it, a column of the
    same place in every member (`stable`) once. A column that reaches a place some
    other one of its row reaches adds there (`adds`): the row's one program in
    member order, a stable column at the tail."""
    lane, rows, tile, place = (np.asarray(x) for x in (lane, rows, tile, place))
    row_class = np.empty(len(lane), np.int64)
    for cls, first, n in tile:
        row_class[rows[first : first + n]] = cls
    # (`proved`: a row's members in their own order, so a contiguous incidence stays
    # affine)
    counts = np.bincount(lane, minlength=count)
    complete = bool(counts.min())
    flat = proved and complete and bool(np.all(lane[1:] >= lane[:-1]))
    order = (
        None
        if flat
        else np.argsort(lane, kind="stable")
        if proved
        else np.lexsort((row_class, lane))
    )
    # (a ragged owner's missing members are -1: its class row masks them in the program)
    bound, start = int(counts.max()), np.cumsum(counts) - counts
    # (a contiguous incidence: an owner's members are its observations in order, so no
    # padded (owners, bound) array)
    if flat:
        member = np.arange(len(lane)) - start[lane]
        # (a row hash, checked exactly below)
        key = np.add.reduceat(
            (row_class + 1)
            * np.random.default_rng(0).integers(1, 2**62, bound)[member],
            start,
        )
        heads, of = np.unique(key, return_index=True, return_inverse=True)[1:]
        at = ragged(heads, counts, start)
        signatures = np.full((len(heads), bound), -1, np.int64)
        signatures[at[:2]] = row_class[at[2]]
        rank = np.lexsort(signatures.T[::-1])
        signatures = signatures[rank]
        of = np.argsort(rank)[of]
        # (unreachable: but for two owner rows of one 62-bit hash, which this checks
        # at the admission, `Setup.settle`, before anything is made)
        assert np.array_equal(row_class, signatures[of[lane], member]), (
            "owner classes: a row hash collided"
        )
        obs = None
    else:
        obs = np.full((count, bound), -1, np.int64)
        obs[lane[order], np.arange(len(lane)) - start[lane[order]]] = order
        held = obs >= 0
        # (unreachable: each observation is placed once, in its owner's row)
        assert np.array_equal(lane[obs[held]], np.nonzero(held)[0])
        signatures, of = distinct(np.where(held, row_class[obs], -1))
    affine = (
        (True if counts.min() == bound else "start")
        if flat
        else proved
        and complete
        and np.array_equal(obs[held], np.arange(len(lane)))
        and (True if held.all() else "start")
    )
    affine = fact("affine", subject, affine, "affine")
    return _finish(
        signatures,
        of,
        place,
        counts,
        count,
        block,
        folded,
        obs,
        affine,
        start,
        subject,
    )


def _declared(signatures, runs, run_of, join, key, place, block, affine):
    """`table`'s owner facts of declared ordered owner runs (`regular.Owners`): the
    rows the identity, a class one range of them, a row's class and first observation
    forms. O(runs + classes + tiles)."""
    owners = regular.Owners.of(runs, run_of, len(signatures), join, key)
    of, start = owners.of_rows()
    count = len(of)
    return dict(
        obs=None,
        signatures=signatures,
        rows=regular.identity(count),
        tile=regular.tiles(owners.first, owners.n, block),
        bound=int(runs[3].max()),
        affine=affine,
        members=owners.width,
        facts=(None, of, owners.first, count, start),
        runs=owners,
    )


def _finish(
    signatures,
    of,
    place,
    counts,
    count,
    block,
    folded,
    obs,
    affine,
    start,
    subject,
):
    bound = int(counts.max())
    stable, ignored, adds = _places(signatures, place, folded, subject)
    owners = Members(of, len(signatures))
    first = np.unique(of, return_index=True)[1]
    tiles = owners.tiles(block)
    if counts.min() == 0:
        tiles = tiles[counts[first][tiles[:, 0]] > 0]
    return dict(
        subject=subject,
        obs=None if affine else obs,
        signatures=signatures,
        rows=owners.rows,
        tile=tiles,
        bound=bound,
        stable=stable,
        ignored=ignored,
        adds=adds,
        affine=affine,
        members=counts[first],
        facts=(None if affine is True else obs, of, first, count, start),
        runs=None,
    )


def _places(signatures, place, folded, subject=()):
    """(the owner's stable columns, its ignored ones, the ones that add) of the classes
    `signatures`: a place two (member, column) pairs of a row reach, a stable column's
    once, is added at by every column that reaches it."""
    positions, live = place[signatures], signatures >= 0
    ignored = {i for i, _ in folded}
    stable = tuple(
        j
        for j in range(place.shape[1])
        if j not in ignored
        and np.all((positions[:, :, j] == positions[:, :1, j]) | ~live)
    )
    stable = fact("stable", subject, stable, "subset")
    active = [j for j in range(place.shape[1]) if j not in ignored]
    if not active or not live.any():
        return stable, tuple(sorted(ignored)), fact("adds", subject, (), "superset")
    # (each class's pairs at once: a live member's, a stable column's first live one's)
    first = np.arange(live.shape[1]) == live.argmax(1)[:, None]
    pairs = np.stack([live & first if j in stable else live for j in active], -1)
    cls, _, role = np.nonzero(pairs)
    at = positions[..., active][pairs]
    order = np.lexsort((at, cls))
    cls, at, role = cls[order], at[order], role[order]
    twice = np.zeros(len(at) + 1, bool)
    twice[1:-1] = (cls[1:] == cls[:-1]) & (at[1:] == at[:-1])
    adds = np.asarray(active, np.int64)[role[twice[1:] | twice[:-1]]]
    adds = fact("adds", subject, tuple(sorted(set(adds.tolist()))), "superset")
    return stable, tuple(sorted(ignored)), adds


def meets(dcol, folded=()):
    """The pairs (i, j), i < j, of a factor's live columns at one place (`dcol`) in
    some class: a member adds their products into that diagonal entry, the damping's.
    Every site that adds into the diagonal by column pairs reads them here."""
    d, gone = np.asarray(dcol), {src for src, _ in folded}
    # Read each column contiguously over the comparisons and skip padding.
    columns = np.ascontiguousarray(d.T)
    cols = [j for j, col in enumerate(columns) if j not in gone and (col >= 0).any()]
    hit = lambda i, j: bool(((columns[i] == columns[j]) & (columns[i] >= 0)).any())
    return tuple((i, j) for j in cols for i in cols if i < j and hit(i, j))


def ragged(heads, counts, start):
    """(class, member slot, observation) of every member of the owners `heads`, one a
    class."""
    n = counts[heads]
    cls = np.repeat(np.arange(len(heads)), n)
    slot = np.arange(len(cls)) - np.repeat(np.cumsum(n) - n, n)
    return cls, slot, start[heads][cls] + slot


def _read_runs(owner, checked, j, memo=None, *, every=False):
    if memo is not None:
        return _once(
            memo,
            ("owner runs", id(owner["facts"]), j),
            lambda: _read_runs(owner, checked, j),
        )
    mine = owner["runs"]  # (declared owner runs: a key's, or a join's own)
    if mine is not None and (mine.join is j or not isinstance(j, Join)):
        return mine.runs, mine.cls
    if not owner["affine"] or not isinstance(j, Join):
        return None
    runs = (
        checked.join_runs(j, every=True)
        if every
        else run_star(checked, Path(j, (j.right,)))
    )
    if runs is None:
        return None
    start, length, edges, widths = runs
    if mine is not None:  # (another join's runs: proof where they are the owner's)
        same = all(np.array_equal(a, b) for a, b in zip(runs[:2], mine.runs[:2]))
        return (
            (runs, mine.cls) if same and np.array_equal(widths, mine.runs[3]) else None
        )
    of = owner["facts"][1]
    if int(length.sum()) != len(of) or int(widths.max()) != owner["bound"]:
        return None
    counts = np.repeat(widths, length)
    if not np.array_equal(np.cumsum(counts) - counts, owner["facts"][4]):
        return None
    cls = np.minimum.reduceat(of, start)
    if not np.array_equal(cls, np.maximum.reduceat(of, start)):
        return None
    return runs, cls


def _run_read(owner, resolve, path, proof):
    (start, length, edges, widths), cls = proof
    _, of, first, count, obs_start = owner["facts"]
    j, bound = path.start, owner["bound"]
    at = np.searchsorted(start, first, side="right") - 1
    single = np.all(_runs(owner)[0] == 1)
    slots = np.arange(bound)
    live = slots < widths[at, None]
    if path == Path(j, (j.right,)) or not path.maps:
        right = bool(path.maps)
        if single:
            value = (
                np.broadcast_to(first[:, None], live.shape)
                if right
                else (segments.at(obs_start, first)[:, None] + slots)
            )
            return "class", np.ascontiguousarray(np.where(live, value, 0))
        one = fact(
            "reads.one", owner["subject"], bool(bound == 1), "off"
        )  # (one member an owner)
        return ("owner" if right or one is True else "member"), None
    if path.maps[0] != j.left:
        return None
    value = resolve(Path(j.a, path.maps[1:]))
    edges, edge_index = _edge_lists(edges)
    per = np.zeros((len(edges), bound), value.dtype)
    for r, edge in enumerate(edges):
        per[r, : len(edge)] = value[edge]
    rows = per[edge_index[at]]
    _, code = distinct(per)
    if np.array_equal(code[edge_index], code[edge_index[at]][cls]):
        return "class", np.ascontiguousarray(rows)
    absent = slots >= np.array([len(e) for e in edges])[:, None]
    if np.all((per == per[:, :1]) | absent):
        if owner["runs"] is not None:  # (a run's constant: a form)
            values = per[edge_index, 0]
            owned = np.all(length == 1) and np.array_equal(values, start)
            return ("owner", None) if owned else ("ownermap", pieces(length, values, 0))
        values = np.repeat(per[edge_index, 0], length)
        return (
            ("owner", None)
            if np.array_equal(values, np.arange(count))
            else ("ownermap", values)
        )
    if (
        len(edges) == len(start)
        and np.all(length == 1)
        and np.all((per == segments.at(obs_start, start)[:, None] + slots) | absent)
    ):
        return "member", None
    return None, None


def reads(owner, resolve, paths, uniform=(), memo=None):
    """One read proof per owner certificate, path and uniform choice in this prepare.
    Return fresh dictionaries: member-major placement rewrites their read kinds.
    """
    checked = resolve if isinstance(resolve, CheckedInputs) else None
    resolve = checked.resolve if checked is not None else resolve
    j = next(iter(paths.values())).start if paths else None
    proof = _read_runs(owner, checked, j, memo) if checked is not None else None
    index_memo = {} if memo is None else memo
    kinds, tabs, mine = {}, {}, owner["runs"]
    if mine is not None:  # (the declared rows: `regular.ADDRESS`)
        kinds["Rows"] = regular.ADDRESS["Rows"]
    if owner["affine"] == "start" and mine is not None:
        kinds["OwnerStart"] = regular.ADDRESS["OwnerStart"]
        tabs.update(OBase=mine.obase, OwnerCount=owner["members"])
    elif owner["affine"] == "start":
        tabs.update(OwnerStart=owner["facts"][4], OwnerCount=owner["members"])
    for key, path in paths.items():

        def make(key=key, path=path):
            if key in uniform:
                return "uniform", np.zeros(1, np.int64)
            got = (
                _run_read(owner, resolve, path, proof)
                if proof and path.start is j and isinstance(j, Join)
                else None
            )
            if got is not None:
                return got
            if mine is not None:
                return _declared_read(owner, checked, path)
            return _expanded_read(owner, np.asarray(resolve(path)), index_memo)

        kind, value = _once(
            memo, ("read", id(owner["facts"]), path, key in uniform), make
        )
        if kind is not None:
            kinds[key] = kind
        if value is not None:
            tabs[("O" if kind == "ownermap" else "C") + key] = value
    return kinds, tabs


def _ragged_indices(owner, size):
    _, of, first, count, start = owner["facts"]
    counts = np.diff(np.append(start, size))
    lane = np.repeat(np.arange(count), counts)
    return lane, of[lane], np.arange(size) - start[lane], *ragged(first, counts, start)


def _declared_read(owner, checked, path):
    """`_expanded_read` of declared owner runs off their facts, no row read: the
    eliminated rows themselves, or a value a run of the batch key (one member an
    owner). Any other read keeps the general load ((None, None))."""
    mine = owner["runs"]
    start, length, _, widths = mine.runs
    one = fact("reads.one", owner["subject"], bool(np.all(widths == 1)), "off") is True
    if not path.maps:  # (the rows, or under members the observations)
        if not one:
            return "member", None
        return (
            ("class", mine.first[:, None]) if np.all(mine.n == 1) else ("owner", None)
        )
    key = mine.key
    if one and path.start is key.start and path.maps[: len(key.maps)] == key.maps:
        value = checked.runs(key)[1]
        v = checked.resolve(Path(key.end, path.maps[len(key.maps) :]))[value]
        c = regular.per_class(mine.cls, v, len(mine.n))
        if np.array_equal(c[mine.cls], v):
            return "class", c[:, None]
        if np.all(length == 1) and np.array_equal(v, start):
            return "owner", None
        return "ownermap", pieces(length, v, 0)
    return None, None


def _expanded_read(owner, v, memo):
    obs, of, first, count, start = owner["facts"]
    facts = id(owner["facts"])
    if owner["affine"] == "start":
        lane, cls, member, heads, slots, at = _once(
            memo,
            ("ragged indices", facts, v.size),
            lambda: _ragged_indices(owner, v.size),
        )
        rows = np.zeros((len(first), owner["bound"]), v.dtype)
        rows[heads, slots] = v[at]
        if np.array_equal(v, rows[cls, member]):
            return "class", rows
        if np.array_equal(v, v[start][lane]):
            values = v[start]
        elif np.array_equal(v, np.arange(v.size)):
            return "member", None
        else:
            return None, None
    else:
        held = (
            slice(None)
            if obs is None
            else _once(memo, ("held", facts), lambda: (obs >= 0,))[0]
        )
        v = v.reshape(count, owner["bound"]) if obs is None else v[obs]
        if np.array_equal(v[held], v[first][of][held]):
            return "class", np.ascontiguousarray(v[first])
        if (v == v[:, :1])[held].all():
            values = v[:, 0]
        elif np.array_equal(
            v[held].ravel(), np.arange(v.size) if obs is None else obs[held]
        ):
            return "member", None
        else:
            return None, None
    if np.array_equal(values, np.arange(count)):
        return "owner", None
    return "ownermap", np.ascontiguousarray(values)


def permutation(owner, proof=None):
    """Member-major placement. Runs fill the final permutation in contiguous slices."""
    count = owner["facts"][3]
    n, w = _runs(owner)
    if proof is not None:
        (rs, length, _, widths), cls = proof
        start = owner["facts"][4]
        base = np.cumsum(n * w) - n * w
        perm, mstart = np.empty(int(n @ w), np.int64), np.empty(count, np.int64)
        done, begin = np.zeros(len(n), np.int64), segments.at(start, rs)
        for s, c, size, width, b in zip(rs, cls, length, widths, begin):
            rank = np.arange(size, dtype=np.int64)
            mstart[s : s + size] = base[c] + done[c] + rank
            source = b + rank * width
            for member in range(width):
                dst = int(base[c] + member * n[c] + done[c])
                perm[dst : dst + size] = source + member
            done[c] += size
        return perm, mstart, n
    of, start = owner["facts"][1], owner["facts"][4]
    order = np.argsort(of, kind="stable")
    rank = np.empty(count, np.int64)
    rank[order] = np.arange(count) - (np.cumsum(n) - n)[of[order]]
    base = (np.cumsum(n * w) - n * w)[of] + rank
    lane = np.repeat(np.arange(count), w[of])
    perm = np.empty(int(n @ w), np.int64)
    perm[base[lane] + (np.arange(len(lane)) - start[lane]) * n[of[lane]]] = np.arange(
        len(lane)
    )
    return perm, base, n


def run_orders(owner, proof):
    """`permutation` over the owner runs `proof`, as forms (`segments`), and each
    row's position, a form too: no entry of them made. A run's lanes of one member
    are an affine piece of the first, and its rows a segment of the second (a block
    an owner, a place a member)."""
    count = owner["facts"][3]
    n, w = _runs(owner)
    (rs, length, _, widths), cls = proof
    by = np.argsort(cls, kind="stable")  # (a run after its class's earlier ones)
    at = np.empty(len(cls), np.int64)
    base = np.cumsum(n * w) - n * w - (np.cumsum(n) - n)
    at[by] = base[cls[by]] + np.cumsum(length[by]) - length[by]
    mstart = (
        np.repeat(at - rs, length) + np.arange(count)
        if owner["runs"] is None
        else pieces(length, at, 1)  # (the declared rows': `major`'s MBase)
    )
    rows = np.concatenate([[0], np.cumsum(length * widths)])
    order = Segments(rows, at, 0 * widths + 1, widths, n[cls])
    run = np.repeat(np.arange(len(cls)), widths)
    member = np.arange(len(run)) - np.repeat(np.cumsum(widths) - widths, widths)
    dst = at[run] + member * n[cls[run]]
    to = np.argsort(dst)
    run, member = run[to], member[to]
    perm = pieces(length[run], rows[run] + member, widths[run])
    return perm, mstart, n, order


def complete_cross(facts, folds, owners, start=None):
    """Every live column of each real row is written by that row's folds.
    Owners with the same member signatures write the same places. Check each
    combination once, including rows covered by more than one factor. `start`: the
    batch key's runs: where every combination is constant along each, a run's first
    row stands for its rows."""
    by_factor = [owners[h["f"]] for h in folds]
    columns = [facts.sets.of, *(o["facts"][1] for o in by_factor)]
    if all(form_of(c) is not None for c in columns):  # (the declared runs' classes)
        start = np.unique(np.concatenate([c.facts[0][:-1] for c in columns]))
        signatures = np.column_stack([segments.at(c, start) for c in columns])
        start = None
    else:
        signatures = np.column_stack([whole(c) for c in columns])
    if start is not None and len(start) and len(start) < len(signatures):
        lo, hi = (u.reduceat(signatures, start) for u in (np.minimum, np.maximum))
        signatures = signatures[start] if np.array_equal(lo, hi) else signatures
    # Check combinations together, bounding the table of places in a batch.
    unique = np.unique(signatures, axis=0)
    width = max(1, facts.pad)
    for h, owner in zip(folds, by_factor, strict=True):
        width = max(width, owner["signatures"].shape[1] * h["place"].shape[1])
    batch = max(1, segments.CHUNK // width)
    for i in range(0, len(unique), batch):
        rows = unique[i : i + batch]
        written = np.zeros((len(rows), facts.pad), bool)
        for h, owner, index in zip(folds, by_factor, rows[:, 1:].T, strict=True):
            members = owner["signatures"][index]
            row, slot = np.nonzero(members >= 0)
            places = h["place"][members[row, slot]]
            if owner["ignored"]:
                places = np.delete(places, owner["ignored"], axis=1)
            written[row[:, None], places] = True
        if np.any((facts.col[rows[:, 0]] >= 0) & ~written):
            return False
    return True


def _members(kinds, gathers) -> list:
    """The member inputs a member-major copy repacks."""
    return [
        i
        for i, g in enumerate(gathers)
        if kinds.get(f"I{i}") == "member"
        and isinstance(g.buffer.port, N.DataRows)
        and not native(g.buffer.port.field)
        and not isinstance(g.buffer.port.field.schema, TableSchema)
    ]


def repacks(gen, kinds, gathers, owner) -> None:
    """`major`'s choices, decided at the admission (`Setup.admit`) before anything is
    made: `storage.member_major` on the owner, `storage.release_source` on the inputs
    repacked (`gen.majored`, which grows)."""
    from . import applicable as A

    opt = gen.choices
    if opt.storage.member_major:
        opt = gen.decide("storage.member_major", A.member_major(owner["affine"]))
    if not opt.storage.member_major:
        return
    members = _members(kinds, gathers)
    gen.majored |= {gathers[i].buffer for i in members}
    # (asked before anything is released: every read of a repacked input is a member
    # loop's)
    outside = [
        i for i, g in enumerate(gathers) if i not in members and g.buffer in gen.majored
    ]
    if opt.storage.release_source:
        opt = gen.decide("storage.release_source", A.release_source(outside))
    ragged = owner["affine"] == "start"
    if opt.storage.release_source and ragged:
        # (a released source's copy is scattered by an int32 order: `Refresh`)
        n, w = _runs(owner)
        why = A.below31("a released source's member order (int32)", int((n * w).sum()))
        opt = gen.decide("storage.release_source", why)


def _runs(owner) -> tuple:
    """(per class its owner count, its members)."""
    w = owner["members"]
    w = w.cpu().numpy() if hasattr(w, "cpu") else w
    mine = owner["runs"]
    n = np.bincount(owner["facts"][1], minlength=len(w)) if mine is None else mine.n
    return n, w


def major(gen, kinds, tabs, gathers, owner, memo=None):
    """`member_major`: an immutable member input repacked (member, owner), so the lanes
    of a warp read contiguous bytes. Each distinct placement
    has one copy in `gen.major`. At each solve `Refresh` writes it in member order
    using its recorded permutation (None: the owner-major transpose), as `repacks`
    decided."""
    opt = gen.choices.storage
    if not opt.member_major:
        return
    count, held = owner["facts"][3], gen.major
    perm = inverse = None
    if gen.writer is None:
        gen.writer = Refresh(gen)
    # (a ragged class: its block is (member, owner in the class), at MStart[owner] +
    # member*MStride[class])
    members = _members(kinds, gathers)
    checked = gen.env.checked_inputs
    streamed = bool(checked.sources) and any(
        gathers[i].buffer.port.field in checked.sources for i in members
    )
    if owner["affine"] == "start":
        j = gathers[0].path.start
        proof = _read_runs(owner, checked, j, memo)
        if streamed and proof is None:
            proof = _read_runs(owner, checked, j, every=True)
        if streamed and proof is None:
            from dsolve.ir.nodes import refuse

            refuse(
                "not_built",
                j,
                "source placement",
                "no owner runs",
                "supply complete rows",
            )
        perm, tabs["MStart"], tabs["MStride"], inverse = _once(
            memo,
            ("major", id(owner["facts"]), streamed),
            lambda: (
                run_orders(owner, proof)
                if proof is not None and (streamed or compresses(proof[0]))
                else (*permutation(owner, proof), None)
            ),
        )
        if owner["runs"] is not None:  # (a class's base plus the row: ADDRESS)
            n, w = _runs(owner)
            kinds["MStart"] = regular.ADDRESS["MStart"]
            tabs["MBase"] = np.cumsum(n * w) - n * w - (np.cumsum(n) - n)
            del tabs["MStart"]
    for i, g in enumerate(gathers):
        if i in members and g.buffer not in gen.repack:
            gen.repack[g.buffer] = perm
        if i in members:
            spec = gen.buffers.specs[g.buffer]
            rows = (owner["bound"], count) if perm is None else (len(perm),)
            shape = (*rows, int(np.prod(spec.shape[1:])))
            dtype = "float64" if opt.member_fp64 else "float32"
            # (read once for every input placed in it: `frozen_fact`)
            order = None if perm is None else frozen_fact(memo, "order", perm, _digest)
            key = ("member major", g.buffer, shape, dtype, order)

            def place():
                copy = gen.own(
                    f"major{len(held)}",
                    shape,
                    MEMBER_READERS,
                    ("member major",),
                    dtype,
                    spec.lifetime,
                )
                # Refresh uses registered slices for upload, index widening and casting.
                width = shape[-1] * (shape[0] if perm is None else 1)
                n = min(count if perm is None else len(perm), max(1, CHUNK // width))
                scatter = perm is not None and opt.release_source
                name = f"{gen.at}refresh{len(held)}"

                def scratch(suffix, kind, dims):
                    return gen.buffers.scratch(
                        gen.owner, name + suffix, kind, dims, "refresh"
                    )

                if key[1].port.field in checked.sources:
                    held[key] = (copy, perm, None, None, inverse)
                    return copy
                data = scratch("", dtype if scatter else spec.dtype, (n, width))
                index = scratch(".index", "int64", (n,)) if scatter else None
                held[key] = (copy, perm, data, index, inverse)
                return copy

            copy = gen.env.once(key, place)
            kinds[f"I{i}"], tabs[f"M{i}"] = (
                "membermajor" if perm is None else "membermajor2",
                copy,
            )
    tabs["OwnerRows"] = count


def _digest(perm) -> bytes:
    """A member order's digest, which names the placements in it (`major`): its
    bytes', or a form's key."""
    form = form_of(perm)
    return blake2b(perm).digest() if form is None else form.key


CHUNK = 2**20  # (the values a released source uploads at a time to be transposed)


def positions(env, perm, n):
    """Inverse of the writer's padded member permutation (-1 pads sort first), made
    where it is read: a form's table is filled on the device (`Segments.fill`)."""

    import torch

    def inverse():
        form = form_of(perm)
        if form is None:
            table = torch.as_tensor(perm, device=env.device)
        else:
            table = torch.empty(form.size, dtype=torch.int64, device=env.device)
            form.fill(torch, table)
        return table.argsort()[-n:]

    return env.once(("positions", id(perm)), inverse)[:n]


class Refresh:
    """What the class makes of input values: the member-major copies
    (`gen.major`), written from their sources (by
    `gen.repack`) at the start of each solve that loads one of them
    (`PlanStages.begin`, `Launch.refreshes`), never at a linearization.
        sources     the inputs they are made of
        releases    those of them the class reads through what it made alone
                    (`storage.release_source`):
                    the plan need not hold them on the device
        borrows     those of them it reads where they lie (the plan's device or the
                    host)
        placed(b)   the dtype it reads the released `b` in where it reads it in one
                    (`storage.compact_inputs`), else None (registered)
        __call__(values)    {source: its values}: on the device, or where they lie
                    for a released one (uploaded as they lie, `CHUNK` values at a
                    time, then transposed, or scattered by its int32 order
                    `gen.orders`, on the device, where a host order that is a form
                    is read off its facts: no entry of it is uploaded)
    The setup owns its writer, and the writer refers to its setup weakly: a
    released plan's setup is in no reference cycle, so the host tables and the device
    copies it holds are freed with its last holder (the stages' release), not when
    the collector next runs."""

    def __init__(self, gen):
        self._gen = weakref.ref(gen)

    @property
    def gen(self):
        """The setup it writes for (refused once that is released)."""
        gen = self._gen()
        if gen is None:
            raise ReferenceError("this writer's setup is released (its plan closed)")
        return gen

    @property
    def sources(self) -> frozenset:
        return frozenset(key[1] for key in self.gen.major)

    @property
    def releases(self) -> frozenset:
        return self.sources & self.represented

    @property
    def borrows(self) -> frozenset:
        return self.releases

    @property
    def represented(self) -> frozenset:
        """Inputs this phase can read from a placement, including another phase's."""
        opt = self.gen.choices.storage
        return frozenset(self.gen.repack) if opt.release_source else frozenset()

    def placed(self, b) -> str | None:
        gen = self.gen
        if not gen.choices.storage.compact_inputs or b not in self.releases:
            return None
        dtypes = {key[3] for key in gen.major if key[1] == b}
        return dtypes.pop() if len(dtypes) == 1 else None

    def rows(self, b):
        """Read a member-major placement in the original observation order."""
        for key, (copy, perm, *_) in self.gen.major.items():
            if key[1] == b:
                if perm is None:
                    return copy.transpose(0, 1)
                n = self.gen.buffers.specs[b].shape[0]
                return copy[positions(self.gen.env, perm, n)]

    block_spans = True

    def span(self, spans, checks, host):
        """A join run into each placement. The inverse is run_orders' form,
        retained even when a complete load would gather by the forward table."""
        import torch

        gen = self.gen
        for key, (copy, perm, data, index, order) in gen.major.items():
            if key[1] not in spans:
                continue
            lo, x = spans[key[1]]
            if perm is None:
                bound = copy.shape[0]
                blocks = x.reshape(-1, bound, x.shape[-1])
                copy[:, lo // bound : lo // bound + len(blocks)].copy_(
                    blocks.transpose(0, 1)
                )
            else:
                order.place(torch, copy, x, lo, index)

    def __call__(self, values) -> None:
        import torch

        gen = self.gen
        streamed = gen.env.checked_inputs.sources
        for key, (copy, perm, data, index, _) in gen.major.items():
            if key[1].port.field in streamed:
                continue
            x = values[key[1]]
            if perm is None:
                bound, count = copy.shape[:2]
                x = x.view(count, bound, -1)
                if x.device == copy.device:
                    copy.copy_(x.transpose(0, 1))
                    continue
            else:
                x = x.view(len(perm), -1)
            for lo in range(0, len(x), len(data)):
                part = slice(lo, lo + len(data))
                buf = data[: len(x[part])]
                if perm is None:
                    # Upload matching words through the registered scratch without
                    # converting a signalling NaN through its wider float dtype.
                    if x.dtype == copy.dtype and x.element_size() < buf.element_size():
                        buf = buf.view(-1).view(x.dtype)[: x[part].numel()]
                    buf = buf.view_as(x[part])
                    copy[:, part].copy_(
                        buf.copy_(x[part], non_blocking=True).transpose(0, 1)
                    )
                elif index is not None:
                    at, order = index[: len(buf)], gen.orders[key]
                    buf.copy_(x[part])
                    if form_of(order) is not None:  # (placed by its facts: `place`)
                        order.place(torch, copy, buf, lo, at)
                    else:
                        copy.index_copy_(0, at.copy_(order[part]), buf)
                else:
                    torch.index_select(x, 0, gen.perms[key][part], out=buf)
                    copy[part].copy_(buf)


def unread_binds_dropped(ir):
    """A back-substitution's input loads that no value of the kernel reads, dropped.
    The step needs only E dx, so with a trivial loss the residual's inputs (the
    observations' uv) are bound but never read: `dce` then removes their member index
    (`ix<i>`) while the verifier still checks the bind's address, and refuses it. So
    with an owner-level input (a lane load before the member loop, not late: a linear
    factor's anchor). An unread load emits no text, so a kernel that reads every bind
    is unchanged."""
    from dsolve.compiler.kernel.passes import effects

    read, stack = set(), [v for e in effects(ir.blocks) for v in e.vals()]
    seen = set()
    while stack:
        v = stack.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        if v.op == "in":
            read.add(v.attrs)
        stack.extend(v.args)
    ir.binds = {
        n: b for n, b in ir.binds.items() if not (b.kind == "load" and n not in read)
    }
    return ir


def address_forms(path, proved):
    """Reachable member addresses from the eliminated input path's declaration."""
    if not proved:
        return (False,)
    if not path.maps:
        return (True,)
    if all(m.sorted or (m.of and m.of[1] == 1) for m in path.maps):
        return (True, "start")
    return (True, "start", False)


@dataclass(frozen=True)
class Owner:
    """Static inputs to the member walk. OwnerBound is supplied by the launch."""

    stable: tuple
    ignored: tuple
    kinds: dict | None = None
    affine: bool | str = False
    plain: bool | str = False
    adds: tuple = ()

    def with_form(self, form, gathers, member_major):
        kinds = dict(self.kinds)
        placements = {"member", "membermajor", "membermajor2"}
        for i, g in enumerate(gathers):
            key = f"I{i}"
            if kinds.get(key) in placements and isinstance(g.buffer.port, N.DataRows):
                kinds[key] = (
                    ("membermajor2" if form == "start" else "membermajor")
                    if member_major and form
                    else "member"
                )
        # (a declared class's first member and member-major row are its class's base
        # plus the row in the ragged form alone: `reads`, `major`)
        if kinds.get("Rows") == regular.ADDRESS["Rows"]:
            # (in the order `reads` and the member-major rows place them: a form's
            # key order is its scene's, `forms.structural`)
            start, at = form == "start", regular.ADDRESS
            rest = {
                k: v
                for k, v in kinds.items()
                if k not in ("Rows", "OwnerStart", "MStart")
            }
            kinds = {"Rows": at["Rows"]} | (
                {"OwnerStart": at["OwnerStart"]} if start else {}
            )
            kinds |= rest | ({"MStart": at["MStart"]} if start and member_major else {})
        return replace(self, kinds=kinds, affine=form)


#: a half's width of a split Gram tile (`fold.split_tile`)
HALF = 16


def _column_of(mask):
    """The column c of a reader's `gcol == c` (the gradient's), else None."""
    if mask.op == "eq":
        a, b = mask.args
        if a.op == "var" and a.attrs == "gcol" and b.op == "const":
            return b.attrs
    return next((c for c in map(_column_of, mask.args) if c is not None), None)


def schedule(
    z,
    pad,
    owner,
    evaluate=False,
    back=False,
    cross_dtype=None,
    carry=(),
    one_tile=False,
    add_cross=(),
    live_tile=False,
    meets=(),
    split_tile=False,
):
    """Reschedule existing IR effects; residuals and automatic Jacobians are unchanged.
    `back`: the same member walk as the owner's back-substitution. A member's cross
    entries are multiplied by the step of their columns (one scalar load a program,
    member and entry through `BCol`) and folded, so E dx needs no stored row. `carry`:
    with several factors on the pivot each kernel adds its members' E dx. "out": this
    one leaves its sum in the step's own row instead of the step, "in": it starts from
    the sum left there. `back` "jvp" (`backsub.tangent`): J dx a row is the kernel's own
    directional derivative (`z.tangent`), not a product a column. `one_tile`
    (`fold.shared_tile`): the members' Gram tile is summed once and whole, and each of
    its readers takes its own entries of the sum at the tail. The entries a reader takes
    are the owner's stable columns', the same for every member, so each is the sum of
    the same terms in the same member order as its own masked tile held. `live_tile`
    (`fold.live_tile`): that tile is summed on the union of its readers' lanes alone.
    `split_tile` (`fold.split_tile`): that tile in two halves of 16 columns, the
    stable ones and the others, their three products a member: the stable columns'
    own product (and the gradient of their rows) is the one summed for the tail, a
    member's reader adds the other blocks, the transposed one by its places."""
    original = (
        (lambda finish=z.finish: unread_binds_dropped(finish())) if back else z.finish
    )
    stable, ignored, kinds = owner.stable, owner.ignored, owner.kinds
    affine, plain = owner.affine, owner.plain
    mixed = any((i in stable) != (j in stable) for i, j in meets)
    bound = K.sym("OwnerBound")
    start = len(z.pre)

    def finish():
        crosses = (
            [e for e in z.body if isinstance(e, K.Store) and "E" in K.names(e.addr)]
            if back
            else []
        )
        step_pre, edx_term = [], None
        ys = None
        for j, e in enumerate(crosses):
            if j in ignored:
                continue
            step_pre += [
                K.Def(
                    f"bcol{j}", K.load(K.sym("BCol") + K.sym("cls") * len(crosses) + j)
                ),
                K.Def(f"bm{j}", K.sym(f"bcol{j}") >= 0),
            ]
            # (the steps were read as the sweep's seeds)
            if back == "jvp":
                left, ys = z.cross_rows[j][0], z.tangent
                z.owner_reads.discard(f"dxv{j}")
                continue
            dxj = z.read(f"dxv{j}", "DX", K.sym(f"bcol{j}"), f"bm{j}", level=("view",))
            if back == "jy":
                left, col = z.cross_rows[j]
                ys = (
                    [c * dxj for c in col]
                    if ys is None
                    else [y + c * dxj for y, c in zip(ys, col)]
                )
            else:
                term = z.kb.node_of(e.value)
                term = (ex.cast(term, cross_dtype) if cross_dtype else term) * dxj
                edx_term = term if edx_term is None else edx_term + term
            z.owner_reads.discard(f"dxv{j}")
        for l, y in zip(left, ys) if ys is not None else ():
            edx_term = l * y if edx_term is None else edx_term + l * y
        z.kb.binds = {
            k: replace(v, late=k not in z.owner_reads) for k, v in z.kb.binds.items()
        }
        old = z.pre[:start]
        rest = [
            x
            for x in z.pre[start:]
            if not (kinds and isinstance(x, K.Def) and x.name == "lane")
        ]
        pid = z.compose.tile_id() if z.compose else K.program_id(0)
        t = K.sym("Tile") + pid * 3
        z.kb.vocab += [
            ("OwnerBound", None, None),
            ("OwnerObs", None, None),
            ("OwnerClass", None, None),
            ("OwnerStart", None, None),
            ("OwnerCount", None, None),
        ]
        z.kb.param_types.update(
            OwnerBound="i32",
            OwnerObs="*i64",
            OwnerClass="*i64",
            OwnerStart="*i64",
            OwnerCount="*i64",
        )
        if kinds and "membermajor2" in kinds.values():
            z.kb.vocab += [("MStart", None, None), ("MStride", None, None)]
            z.kb.param_types.update(MStart="*i64", MStride="*i64")
        # (the declared rows' addresses: a class's base plus the row, `regular`)
        declared = {k for k, v in regular.ADDRESS.items() if (kinds or {}).get(k) == v}
        if declared:
            z.kb.vocab += [("OBase", None, None), ("MBase", None, None)]
            z.kb.param_types.update(OBase="*i64", MBase="*i64")
        m = K.sym("owner_m")

        def address(table, base, scale=1):
            if table not in declared:
                return K.load(K.sym(table) + K.sym("owner_row"), m, 0)
            row = K.sym("owner_row") * scale
            return K.where(m, K.load(K.sym(base) + K.sym("owner_cls")) + row, 0)

        z.pre = [
            K.Def("owner_cls", K.load(t)),
            K.Def("l", K.arange(0, K.sym("B"))),
            K.Def("owner_m", K.sym("l") < K.load(t + 2)),
            K.Def(
                "owner_row",
                K.where(m, K.load(t + 1) + K.sym("l"), 0)
                if "Rows" in declared
                else K.load(K.sym("Rows") + K.load(t + 1) + K.sym("l"), m, 0),
            ),
        ] + z.owner_pre
        # (a ragged class loops over its own member count: no program visits an absent
        # member)
        if affine == "start":
            members = K.Def("members", K.load(K.sym("OwnerCount") + K.sym("owner_cls")))
            first = K.Def(
                "owner_start", address("OwnerStart", "OBase", K.sym("members"))
            )
            z.pre += [members, first] if "OwnerStart" in declared else [first, members]
            if kinds and "membermajor2" in kinds.values():
                z.pre += [
                    K.Def("owner_mstart", address("MStart", "MBase")),
                    K.Def("mstride", K.load(K.sym("MStride") + K.sym("owner_cls"))),
                ]
        views = K.sym("members") if affine == "start" else bound
        if z.compose and z.compose.placement and z.compose.placement.extent:
            views = K.const(z.compose.placement.extent)
        at = z.index(
            K.load(K.sym("OwnerClass") + K.sym("owner_cls") * bound + K.sym("view"))
        )
        # (a uniform affine owner has every member; otherwise a member absent from the
        # class row is masked)
        loop_pre = (
            [
                K.Def("cls", at),
                K.Def("o", K.sym("owner_row") * bound + K.sym("view")),
                K.Def("m", K.sym("owner_m")),
            ]
            if affine is True
            else [
                K.Def("cls_at", at),
                K.Def("cls", K.where(K.sym("cls_at") >= 0, K.sym("cls_at"), 0)),
                K.Def(
                    "o",
                    K.sym("owner_start") + K.sym("view")
                    if affine == "start"
                    else K.load(
                        K.sym("OwnerObs") + K.sym("owner_row") * bound + K.sym("view"),
                        K.sym("owner_m"),
                        0,
                    ),
                ),
                K.Def("m", K.sym("owner_m") & (K.sym("cls_at") >= 0)),
            ]
        )
        loop_pre += [K.Def("lane", K.sym("owner_row"))] if kinds else []
        if pad and not back:
            loop_pre += old[4:]
        loop_pre += rest + step_pre
        body, tail, cross = [], [], 0

        def fold(effect, name, addr=None, own=False, add=False):
            z.pre.append(z.kb.zeros(name, (K.sym("B"),), z.precision.arithmetic))
            body.extend(
                [
                    K.Let(z.kb.var(name + "_term", "let"), effect.value),
                    z.kb.tile_accum(name, name + "_term", K.sym("m")),
                ]
            )
            if addr is not None:
                # ("cross": a later factor on the pivot adds to the pivot rows)
                store = (plain is True or (plain == "cross" and not own)) and not add
                # (a lane's statistics: its sums in the walk's arithmetic, added fp64)
                acc = K.sym(name).to("f64") if "Stat" in K.names(addr) else K.sym(name)
                tail.append(
                    K.Put(
                        addr,
                        acc if store else K.load(addr, K.sym("owner_m"), 0) + acc,
                        K.sym("owner_m"),
                    )
                )

        composed = z.compose
        point_rows = []
        if composed:
            composed.start(z)
        cost, gram_tail, shared = None, [], {}
        rowcol = (K.rows(K.arange(0, pad)), K.cols(K.arange(0, pad))) if pad else ()

        def member(axis):
            mask = K.eq(axis, -1)
            for j in stable:
                mask = mask | K.eq(axis, j)
            return mask

        # (`fold.split_tile`: the halves "a", the stable columns, and "b", the others,
        # each a range of HALF columns of its own, and a class's places of each read per
        # member and again at the tail)
        split = split_tile and not back and any(isinstance(e, K.Gram) for e in z.body)
        here, gram, halves = [], None, {}
        if split:
            (gram,) = [
                e
                for e in z.body
                if isinstance(e, (K.Gram, K.GramSplit, K.CongruenceRecover))
            ]
            used = sorted(set().union(*(row.keys() for row in gram.cols)))
            halves = dict(a=[c for c in used if c in stable])
            halves["b"] = [c for c in used if c not in stable]
            # (unreachable: setup admits the split on the joined Gram of a fold that is
            # not composed, each half within HALF columns, `A.split_halves`)
            assert isinstance(gram, K.Gram) and not composed
            assert all(0 < len(h) <= HALF for h in halves.values())
            z.pre.append(K.Def("ghalf", K.cols(K.arange(0, HALF))))
            for h, cols in halves.items():
                for axis, at in (("r", "ca"), ("c", "cb")):
                    g = K.const(pad)  # (past the half's columns: no column)
                    p = (K.rows if axis == "r" else K.cols)(K.arange(0, HALF))
                    for i in reversed(range(len(cols))):
                        g = K.where(K.eq(p, i), cols[i], g)
                    z.pre.append(K.Def(f"g{h}{axis}", g))
                    g = K.sym(f"g{h}{axis}")
                    place = K.load(K.sym("DCol") + K.sym("cls") * pad + g, g < pad, -1)
                    here.append(K.Def(f"{at}_{h}", z.index(place, 2)))
            # (the pivot and cross products first: their unweighted columns need not
            # live across the products, nor the halves' places, loaded after them)
            late = [
                isinstance(e, K.Gram)
                or isinstance(e, K.TileAtomic)
                and e.ptr.name in ("S", "Raw", "Diag")
                for e in z.body
            ]
            z.body = [e for w in (False, True) for e, x in zip(z.body, late) if x is w]
            pick = lambda row, cols: {i: row[c] for i, c in enumerate(cols) if c in row}  # noqa: E731
            gram = K.GramSplit(
                gram.name,
                [pick(row, halves["a"]) for row in gram.cols],
                [pick(row, halves["b"]) for row in gram.cols],
                gram.scale,
                gram.mask,
                HALF,
                gram.precision,
                columns="ghalf",
                by_row=True,
            )

        def halved(effect):
            """A reader of the split tile: the blocks (its rows' half, its columns') a
            member adds, and the owner's own ones summed for the tail as the joined
            tile's common entries are (`one_tile`)."""
            ptr, n = effect.ptr.name, gram.name.name
            both = ptr == "S" or ptr == "Diag" and mixed
            column = _column_of(effect.mask) if ptr == "Raw" else None
            for x, y in ("aa", "ab", "ba", "bb"):
                if column is not None and column not in halves[y]:
                    continue  # (the gradient's column lies in the other half)
                if ptr == "Diag" and not mixed and x != y:
                    continue  # (no stable column meets another one: `meets`)
                # (the "ba" block is the "ab" one transposed: its rows' places are on
                # the columns' axis)
                names = "cb_b ca_a gar" if x + y == "ba" else f"ca_{x} cb_{y} g{y}c"
                table = dict(zip(K.syms("ca cb gcol"), K.syms(names)))
                src = f"{n}_" + ("ab" if x + y == "ba" else x + y)
                at, mask = (substitute(e, table) for e in (effect.offset, effect.mask))
                if x == "b" or both and y == "b":  # (not the owner's own entries)
                    body.append(K.TileAtomic(effect.ptr, at, K.sym(src), mask))
                    continue
                name = "fold_" + x + y
                if name not in shared:
                    z.pre.append(z.kb.zeros(name, (HALF, HALF), z.precision.shared))
                    shared[name] = K.TileAccum(z.kb.var(name, "acc"), K.sym(src), None)
                    body.append(shared[name])
                if live_tile:  # (the same additions on every lane read)
                    acc = shared[name]
                    acc.mask = mask if acc.mask is None else acc.mask | mask
                gram_tail.append(K.TileAtomic(effect.ptr, at, K.sym(name), mask))

        for effect in z.body:
            names = K.names(effect.addr) if isinstance(effect, K.Store) else set()
            if back:
                if not isinstance(
                    effect,
                    (
                        K.Store,
                        K.TileAtomic,
                        K.Gram,
                        K.GramSplit,
                        K.CongruenceRecover,
                        K.BlockSum,
                    ),
                ) and not (
                    isinstance(effect, K.Let) and effect.name.name == "sum_Cost"
                ):
                    body.append(effect)
            elif isinstance(effect, K.TileAtomic) and effect.ptr.name in (
                "S",
                "Raw",
                "Diag",
            ):
                if split:  # (a reader of the split tile: `halved`)
                    halved(effect)
                    continue
                if composed and composed.placement and composed.placement.slots:
                    body.append(effect)
                    continue
                common = member(rowcol[0])
                # (a diagonal entry of a stable column and a variable one (`meets`):
                # only the member knows whether they meet there, not the row's tail)
                if effect.ptr.name == "S" or effect.ptr.name == "Diag" and mixed:
                    common = common & member(rowcol[1])
                name = "fold_" + (effect.src.name if one_tile else effect.ptr.name)
                value = effect.src
                if z.precision.dot[1] == "f64" and z.precision.shared == "f32":
                    # Round each FP64 Gram contribution at the shared sum boundary.
                    value = K.sym(effect.src.name).to("f32")
                if not any(
                    isinstance(x, K.Zeros) and x.name.name == name for x in z.pre
                ):
                    z.pre.append(z.kb.zeros(name, (pad, pad), z.precision.shared))
                    if one_tile:
                        shared[name] = K.TileAccum(z.kb.var(name, "acc"), value, None)
                        body.append(shared[name])
                if one_tile and live_tile:  # (the same additions on every lane read)
                    acc, used = shared[name], effect.mask & common
                    acc.mask = used if acc.mask is None else acc.mask | used
                if not one_tile:
                    body.append(
                        K.TileAccum(z.kb.var(name, "acc"), value, effect.mask & common)
                    )
                body.append(
                    K.TileAtomic(
                        effect.ptr,
                        effect.offset,
                        effect.src,
                        effect.mask & K.eq(common, 0),
                    )
                )
                gram_tail.append(
                    K.TileAtomic(
                        effect.ptr, effect.offset, K.sym(name), effect.mask & common
                    )
                )
            elif names & {"Own", "Stat"}:  # (a lane's own sums: stored at the tail)
                if composed:
                    name = f"owned_{len(point_rows)}"
                    fold(effect, name)
                    point_rows.append(name)
                else:
                    fold(effect, "owned_" + str(len(tail)), effect.addr, own=True)
            elif "E" in names:
                j = cross
                cross += 1
                if j in ignored:
                    continue
                if composed:
                    name = f"cross_{j}"
                    if j in stable:
                        fold(effect, name)
                        into = tail
                    else:
                        body.append(K.Let(z.kb.var(name, "let"), effect.value))
                        into = body
                    into.extend(
                        composed.cross(
                            z,
                            name,
                            z.cross_places[j],
                            j in stable,
                            (j not in owner.adds)
                            if composed.placement
                            else (j not in stable and j not in owner.adds),
                        )
                    )
                elif j in stable:
                    adds = j in owner.adds or j in add_cross
                    fold(effect, "cross_" + str(j), effect.addr, add=adds)
                elif j in add_cross or j in owner.adds:
                    # This launch owns the row, but an earlier factor or another of its
                    # members writes this column's place.
                    name = f"cross_{j}_term"
                    mask = K.sym(effect.mask.name)
                    body += [
                        K.Let(z.kb.var(name, "let"), effect.value),
                        K.Layout(
                            K.Put(
                                effect.addr,
                                K.load(effect.addr, mask, 0)
                                + K.sym(name).to(z.precision.dtype("E")),
                                mask,
                            )
                        ),
                    ]
                else:
                    body.append(K.Store(effect.addr, effect.value, effect.mask, False))
            elif "Cost" in names:
                fold(effect, "owner_cost")
                cost = "owner_cost"
            elif isinstance(effect, K.Let) and effect.name.name == "sum_Cost":
                fold(effect, "owner_cost")
                cost = "owner_cost"
            elif isinstance(effect, K.BlockSum) and "Cost" in K.names(effect.ptr):
                continue
            elif split and isinstance(effect, K.Gram):
                body += [gram, *map(K.Layout, here)]
            else:
                body.append(effect)
        if back:

            class Sum:
                value = z.kb.val(edx_term)

            fold(Sum, "edx")
            z.kb.bind({"edx": Bind.var("edx", late=True)})
            z.loops = [
                z.kb.loop(
                    "owned observations", K.Loop("view", views), body, pre=loop_pre
                )
            ]
            z.body = [
                K.Layout(K.Def("lane", K.sym("owner_row"))),
                K.Layout(K.Def("m", K.sym("owner_m"))),
            ]
            row = K.sym("owner_row")
            z.outputs, z.atomic = set(), set()
            # (not the last of the chain: its sum, on top of the one carried in, stays
            # in the step's row)
            if "out" in carry:
                edx = z.g.input("edx", ("lane",))
                z.put(
                    "DL",
                    row,
                    z.read("edx_carry", "DL", row, "owner_m") + edx
                    if "in" in carry
                    else edx,
                    "owner_m",
                )
                return original()
            h, q, raw = (
                z.read(name, ptr, row * width + at, "owner_m")
                for name, ptr, width, at in (
                    ("hd_back", "P", 3, 0),
                    ("q_back", "P", 3, 1),
                    ("h_back", "Own", 2, 0),
                )
            )
            # (after the reads: one factor on the pivot keeps its text)
            edx = z.g.input("edx", ("lane",))
            if "in" in carry:
                edx = edx + z.read("edx_carry", "DL", row, "owner_m")
            dl = (
                -(q + edx)
                / (h + lm.SCALAR_REG)
                * z.read("solved", "Solved", K.const(0), None)
            )
            z.put("DL", row, dl, "owner_m")
            z.program_sum(
                "Model",
                ex.where(
                    z.var("model_mask", "owner_m"),
                    q * q / (h + lm.SCALAR_REG) + (h - raw) * dl * dl,
                    0.0,
                ),
            )
            return original()
        z.loops = [
            z.kb.loop("owned observations", K.Loop("view", views), body, pre=loop_pre)
        ]
        z.body = [
            K.Layout(
                K.Def(
                    "cls",
                    K.load(
                        K.sym("OwnerClass")
                        + K.sym("owner_cls") * bound
                        + (bound - 1 if affine is True else 0)
                    ),
                )
            ),
            K.Layout(K.Def("lane", K.sym("owner_row"))),
            K.Layout(K.Def("m", K.sym("owner_m"))),
        ]
        # (the affine places again for the tail's class)
        if pad:
            z.body += [
                K.Layout(x)
                for x in old[4:]
                + [
                    y
                    for y in rest
                    if isinstance(y, K.Def) and y.name.startswith("place")
                ]
                + here  # (the halves' places for the tail's class)
            ]
        z.body += [
            x if isinstance(x, K.Effect) else K.Layout(x) for x in tail
        ] + gram_tail
        if composed:
            if composed.placement:
                z.loops[0].placement = composed.placement
            composed.products(z, point_rows)
            z.outputs.discard("E")
        if cost:
            if evaluate:
                z.body.append(K.Layout(K.Def("half", K.const(0.5))))
                z.body.append(z.kb.block_sum(K.sym("Cost"), cost, scale="half"))
                z.atomic.add("Cost")
            else:
                z.body.append(z.kb.block_sum(K.sym("Cost") + pid, cost, ordered=True))
        z.atomic -= {"Own", "E", "Stat"}
        ir = original()
        return composed.split_ranges(ir) if composed and composed.placement else ir

    z.finish = finish
