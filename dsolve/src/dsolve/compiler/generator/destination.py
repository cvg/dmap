# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Where a dense class's sums go in the reduced system: its dense (n, n) values, or
the lower entries of the phase's block-sparse pattern. The registry says which: its
spec of the system's values holds the pattern (`plan.buffers.BufferSpec.pattern`),
None for a dense system.

A class with class-local sums writes the system in one kernel, its merge
(`class_sums.merge_ir`). In block-sparse storage the merge's entry (ca, cb) goes to
the lower entry (max, min), an entry off the diagonal scaled by 0.5: the two halves
add up to the dense damp's (S + S^T) / 2. Its address is

    rowptr[max] + its block pair's offset in the row + min's column in its block

with one offset a (class, pair of the class's blocks): no table an entry.

    held(buffers)       whether the registry specs a block-sparse reduced system
    admit(buffers, asm, opt, factors, shape, col) -> (entries, the merge's tables)
                        of the elimination assembled by `asm`, on the host and before
                        any buffer of it: (None, {}) for a dense system. `col`: the
                        classes' columns ((classes, positions), -1: none). Refused
                        by name (`chosen`): sums that a kernel other than the
                        merge adds into the system (a fold's or the walk's own fp64
                        sums, stored products), a pair of a class's blocks that the
                        pattern does not hold
    refuse(what, why, change)   that refusal's form, a stage's too (the dense damp)
    arguments(table, tables) -> the merge's block-sparse arguments, each host table
                        registered by `table(name, values)`
    PARAMS              those arguments' kernel types
    address(cls, pa, pb, ca, cb, Q, mask) -> the entry's address (kernel IR): the
                        class `cls`, its positions `pa`, `pb` of `Q` a class, their
                        columns `ca`, `cb`
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from dsolve.compiler.kernel import ir as K
from dsolve.errors import Refusal, Refused
from dsolve.ir.inputs import once

from .choices import refuse as choice_refusal

PARAMS = dict(RowPtr="*i64", Within="*i64", BlockIndex="*i64", BlockOffset="*i32")
PARAMS |= dict(DB="i32")


def carry_sums(ir, loop, initial):
    """Prove scalar addresses and guards fixed over a range before carrying sums.

    Only single definitions expand; loads must read declared input tables. Nested
    loops, lane values, mutable names, output loads, if-chains and ranges that
    return retain tile publication.
    """
    effects = list(K.walk(ir.blocks))
    effects += [e for b in effects if isinstance(b, K.Block) for e in b.pre]
    # A prologue definition counts: a name the range defines again is not fixed.
    prologue = list(K.walk([K.Block("prologue", body=initial)]))
    writes = Counter(n for e in effects + prologue for n in e.rw(ir)[1])
    fixed = set(ir.param_types) - writes.keys()
    definitions = {
        e.item.name: e.item.value
        for b in ir.blocks
        for e in b.body
        if isinstance(e, K.Layout)
        and isinstance(e.item, K.Def)
        and writes[e.item.name] == 1
    }
    allowed = (
        set(
            "const program_id num_programs add sub mul floordiv mod neg cast paren "
            "where and or load".split()
        )
        | K.COMPARISONS
    )

    def invariant(v, seen=frozenset()):
        if not isinstance(v, K.Val) or not v.template:
            return None
        if v.op == "var":
            if v.attrs in fixed:
                return v
            if v.attrs in definitions and v.attrs not in seen:
                return invariant(definitions[v.attrs], seen | {v.attrs})
            return None
        if v.op not in allowed:
            return None
        args = tuple(invariant(a, seen) for a in v.args)
        if any(a is None for a in args):
            return None
        if v.op == "load":
            ptr = K.pointer_base(args[0], ir.types)
            if ptr is None or ir.contract is None or ptr in ir.contract.outputs:
                return None
        return K.mk(v.op, args, v.attrs)

    for e in initial:
        if isinstance(e, K.Layout) and isinstance(e.item, K.Def):
            if writes[e.item.name] == 1 and invariant(e.item.value) is not None:
                fixed.add(e.item.name)
    if loop.step is not None or any(invariant(v) is None for v in (loop.lo, loop.n)):
        return
    if any(isinstance(e, K.Return) for e in effects):
        return  # A tile that returns would skip the publication after the loop.
    carried = []

    def chain(body):
        """`body`'s effects, each with whether an elif / else follows it."""
        heads = [getattr(e, "header", None) for e in body]
        more = [isinstance(h, K.If) and h.kind != "if" for h in heads]
        return zip(body, more[1:] + [False])

    def visit(block, guard, chained):
        if isinstance(block.header, K.Loop):
            return
        if isinstance(block.header, K.If):
            # Preserve short-circuit protection of nested table loads. An elif /
            # else adds under the chain's earlier conditions too, and an if it
            # follows keeps its header.
            if guard is not K.const(1) or block.header.kind != "if" or chained:
                return
            guard = guard & block.header.cond
        accumulators = {}
        for e, follows in chain(block.body):
            if isinstance(e, K.Block):
                visit(e, guard, follows)
            if not isinstance(e, K.BlockSum) or e.destination is None:
                continue
            d = e.destination
            if (
                d.scope != loop.var
                or d.dtype != e.dtype
                or e.dtype != "f64"
                or not d.initialized
                or e.ordered
                or e.scale is not None
                or writes[e.acc.name] != 1
                or invariant(d.owner) is None
            ):
                continue
            ptr, mask = invariant(e.ptr), invariant(guard)
            if ptr is None or mask is None:
                continue
            key = e.acc.name, mask, e.reassociate
            e.range_add = key not in accumulators
            e.range_acc = accumulators.setdefault(key, f"_range_sum_{len(carried)}")
            e.range_ptr, e.range_mask = ptr, mask
            carried.append(e)
        # A sink-only invariant guard belongs at publication, after the loop.
        if (
            isinstance(block.header, K.If)
            and block.body
            and all(
                isinstance(e, K.BlockSum) and e.range_ptr is not None
                for e in block.body
            )
        ):
            block.header = K.If(K.const(1))

    for block, follows in chain(ir.blocks):
        visit(block, K.const(1), follows)


def held(buffers) -> bool:
    return any(s.pattern is not None for s in buffers.specs.values())


def refuse(what: str, why: str, change: str):
    at = "Storage.reduced='block_csr'"
    change += ", or the dense reduced system"
    raise Refused([Refusal("not_built", at, what, why, change)])


def choose(buffers, record):
    """Dense storage keeps the class record. CSR supplies its physical destination."""
    return target(record, held(buffers))


def target(record, sparse):
    """The destination record, also available before the CSR is expanded."""
    name = "solve.destination"
    if not sparse:
        return record
    if name in record.hints and record.solve.destination != "block_csr":
        choice_refusal(
            name,
            record.solve.destination,
            "the plan's Storage.reduced is 'block_csr'",
            "drop the hint",
        )
    record = record.having({name: "block_csr"})
    if record.schur.products != "class":
        return record
    # A scalar fold's fp64 destinations move together. Its arithmetic, program
    # partials and stored types stay exactly as declared.
    return replace(
        record,
        operations=tuple(
            (
                key,
                replace(op, scope="class")
                if key.startswith("linearize:") and op.dot[0] == "scalar"
                else op,
            )
            for key, op in record.operations
        ),
    )


def chosen(opt, factors: int = 1) -> None:
    """`admit`'s choice part, a record's before any structure (its declaration): the
    first factor's sums (`admit` adds the elimination's other `factors`, a fact)."""
    why = "the class's merge is the one kernel that addresses the block-sparse entries"
    if opt.schur.products == "destination":
        return
    if opt.schur.products != "class":
        what = f"schur.products={opt.schur.products!r}"
        refuse(what, why, "the class's own products (schur.products='class')")
    own = [f"linearize:{k}" for k in range(factors)] + ["schur"]
    own = [name for name in own if not opt.operation(name).class_local]
    if own:
        what = f"sums added into the system itself (operations {own}: shared='f64')"
        refuse(what, why, "class-local sums (scope='class')")
    scopes = [
        name
        for name in [f"linearize:{k}" for k in range(factors)] + ["schur"]
        if opt.operation(name).scope != "class"
    ]
    if scopes:
        refuse(
            f"operations {scopes}: scope", "fp32 sums are class-local", "scope='class'"
        )


def admit(buffers, asm, opt, factors: int, shape, col: np.ndarray) -> tuple:
    if opt.solve.destination != "block_csr" or not held(buffers):
        return None, {}
    chosen(opt, factors)
    lower = buffers.specs[asm.system].pattern
    # The pattern is immutable. Equal padded columns on it have the same
    # destinations, even when the phases use different losses or windows.
    key = (block_table, col.shape, col.dtype, col.tobytes())

    def same(a, b):
        return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)

    return lower.nnz, once(key, (lower,), lambda: block_table(lower, col), same)


def block_table(lower, col):
    """Canonical block destinations shared by every producer and direct rows."""
    if lower.pre.max(initial=0) >= 2**31:
        refuse("BlockOffset", "a row's block offsets exceed int32", "report it")
    nb = len(lower.start)
    block = np.searchsorted(lower.start, np.maximum(col, 0), "right") - 1
    # (a class's blocks in ascending order, a position with no column after them)
    key = np.where(col >= 0, block, nb)
    order = np.argsort(key, axis=1, kind="stable")
    ranked = np.take_along_axis(key, order, 1)
    new = np.ones(ranked.shape, bool)
    new[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
    rank = np.cumsum(new, 1) - 1
    slot = np.empty_like(rank)
    np.put_along_axis(slot, order, rank, 1)
    real = new & (ranked < nb)
    most = max(int(real.sum(1).max(initial=0)), 1)
    if len(col) * most * most >= 2**31:
        what = f"{len(col)} classes of up to {most} blocks"
        refuse(what, "a kernel addresses their pairs' offsets in 32 bits", "report it")
    mine = np.full((len(col), most), -1, np.int64)
    mine[np.nonzero(real)[0], rank[real]] = ranked[real]
    a, b = mine[:, :, None], mine[:, None, :]
    pair = (a >= 0) & (b >= 0)
    want = np.where(pair, np.maximum(a, b) * nb + np.minimum(a, b), 0)
    e = np.minimum(np.searchsorted(lower.key, want), len(lower.key) - 1)
    missing = pair & (lower.key[e] != want)
    if missing.any():
        c, i, j = (int(v[0]) for v in np.nonzero(missing))
        what = f"{int(missing.sum())} pairs of a class's blocks"
        what += f" (the first: class {c}, blocks {mine[c, i]} and {mine[c, j]})"
        refuse(what, "the plan's pattern does not hold them", "report it")
    within = np.arange(lower.n) - np.repeat(lower.start, lower.width)
    return dict(
        RowPtr=lower.rowptr,
        Within=within,
        BlockIndex=np.where(col >= 0, slot, 0),
        BlockOffset=np.where(pair, lower.pre[e], 0),
        DB=most,
    )


def arguments(table, tables: dict) -> dict:
    return {
        k: table(k, v) if isinstance(v, np.ndarray) else v for k, v in tables.items()
    }


def single(table, position, col, tables):
    """Project both position-indexed arguments of the ordinary merge. Block
    pairs still use their original indices and the original DB stride."""
    at = np.arange(len(col)), position
    target = dict(Col=table("Col", np.where(position >= 0, col[at], -1)))
    if tables:
        target["BlockIndex"] = table("BlockIndex", tables["BlockIndex"][at])
    return target


def chunk(args, rows):
    """Rebase a merge on a contiguous chunk of classes."""
    for name in ("Col", "BlockIndex", "BlockOffset"):
        args[name] = args[name][rows]


def address(cls, pa, pb, ca, cb, Q, mask):
    def read(name, at):
        return K.load(K.sym(name) + at, mask, 0)

    blocks = K.sym("DB")
    a, b = read("BlockIndex", cls * Q + pa), read("BlockIndex", cls * Q + pb)
    offset = read("BlockOffset", (cls * blocks + a) * blocks + b)
    hi, lo = K.where(ca >= cb, ca, cb), K.where(ca >= cb, cb, ca)
    return read("RowPtr", hi) + offset + read("Within", lo)
