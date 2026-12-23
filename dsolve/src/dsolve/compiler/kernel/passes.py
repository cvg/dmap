# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The kernel-IR pass pipeline: every decision between the template and the text, as a
pass `run(ir) -> ir`, in one fixed order (`PIPELINE`):

    canonicalize  the integer identities of every address folded (template values
                  rebuilt, interned)
    place         which lane / uniform values the view loops share are computed once at
                  depth 0 (the hoisted block): the `hoist_ops` / `hoist_uniform` policy
                  (loads of lane inputs, the policy's ops, kernel-uniform arithmetic;
                  nothing that depends on a late variable or varies per view)
    materialize   when each value is computed: before the first effect that reads it, in
                  topological order, once per availability scope (a loop / nest opens
                  one; the hoisted block and the depth-0 sections share depth 0) -- the
                  CSE (the expression graph is hash-consed, so a value is one Val)
    dce           definitions nothing reads, removed
    signature     the parameters the body reads, in vocabulary order, and the pointer
                  bumps nothing reads (removed)
    verify        the kernel against its invariants and its declared contract
                  (`kernel_ir.Contract`): names defined before use in a visible scope,
                  every parameter typed, no implicit precision mixing, one dtype per
                  loop-carried name, every address a pointer plus an integer, every
                  store / atomic on a declared base pointer, atomics only into declared
                  ownership, every declared output written, the mode switches constexpr.
                  Required: the gate every generated kernel passes (the loader's
                  admission of the text checks its products, architecture constructs and
                  module structure, not these invariants)

`access(ir)`: the parameters a verified kernel reads and writes (`Access`).

Each pass declares its class (`launch`: the printed kernel's arithmetic is unchanged,
bit-identical results; `numerics`: judged against fp64). The passes switched
off are an argument of `run` (never process state): the compile cache keys on them
(`cache.key`)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from dsolve.expr import toposort
from dsolve.expr.interp.literal_precision import fp32_inexact
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.load_placement import range_end, range_loads, tile_prefetch, value_prefetch, view_tables


def _roots(body) -> list:
    out = []
    for s in body:
        if isinstance(s, K.Block) and s.kind == "nest":
            out += _roots(s.body)
        elif not isinstance(s, K.Block):
            out += s.vals()
    return out


# ------------------------------------------------------------------------- canonicalize
def _is_const(x, v) -> bool:
    # (a float literal changes the dtype)
    return x.op == "const" and type(x.attrs) is int and x.attrs == v


def fold_offset(x: K.Val, lane: frozenset) -> K.Val:
    """An integer offset (a template value) with its identities folded: x + 0, x - 0,
    x * 1, 1 * x -> x; 0 * x -> 0 where x does not vary per lane (a vector address never
    collapses to a scalar). Printed as built otherwise (a value is rebuilt only when an
    argument changed; rebuilt values are interned)."""
    if x.op in ("add", "sub", "mul"):
        l0, r0 = x.args
        l, r = fold_offset(l0, lane), fold_offset(r0, lane)
        if x.op == "add":
            if _is_const(r, 0):
                return l
            if _is_const(l, 0):
                return r
        elif x.op == "sub":
            if _is_const(r, 0):
                return l
        else:
            if _is_const(l, 1):
                return r
            if _is_const(r, 1):
                return l
            for z, o in ((l, r), (r, l)):
                if (
                    _is_const(z, 0)
                    and not (K.atoms(o) & lane)
                    and K.ARANGE not in K.atoms(o)
                ):
                    return K.lift(0)
        return x if (l is l0 and r is r0) else K.mk(x.op, (l, r))
    if x.op == "paren":
        g = fold_offset(x.args[0], lane)
        return g if g.op in ("const", "var") else (x if g is x.args[0] else K.paren(g))
    return x


def _lane_names(ir: K.KernelIR) -> frozenset:
    """Names that may vary per lane (conservative): the index levels of every layout
    statement in program order, plus every name a tile / value effect defines."""
    stmts, other = [], set()
    for e in effects(ir.blocks):
        if isinstance(e, K.Layout):
            stmts += [x for x in K._items(e.item) if isinstance(x, (K.Def, K.Bump))]
        elif not isinstance(e, K.Block):
            other |= e.rw(ir)[1]
    lv = K.levels(stmts, [b.header.var for b in ir.blocks if b.kind == "loop"])
    return frozenset({n for n, ls in lv.items() if "lane" in ls} | other)


def _fold_item(item, lane):
    if isinstance(item, tuple):
        return tuple(_fold_item(x, lane) for x in item)
    if isinstance(item, K.Bump):
        by = fold_offset(item.by, lane)
        return item if by is item.by else replace(item, by=by)
    if isinstance(item, K.Put):
        addr = fold_offset(item.addr, lane)
        return item if addr is item.addr else replace(item, addr=addr)
    return item


_OFFSETS = {
    K.Store: ("addr",),
    K.BlockSum: ("ptr",),
    K.TileAtomic: ("offset",),
    K.TileOrdered: ("offset",),
    K.TileLoad: ("addr",),
    K.TileStore: ("addr",),
}


def canonicalize(ir: K.KernelIR) -> K.KernelIR:
    """The integer identities of every address (the inputs' load addresses, stores,
    atomics, tile loads / stores, pointer bumps) folded (`fold_offset`); values, masks
    and tiles untouched (a float or shape-bearing term is never folded). Launch class:
    the results stay bit-identical."""
    lane = _lane_names(ir)
    ir.binds = {
        n: (
            replace(b, addr=fold_offset(b.addr, lane))
            if isinstance(b.addr, K.Val)
            else b
        )
        for n, b in ir.binds.items()
    }
    for e in effects(ir.blocks):
        if isinstance(e, K.Layout):
            e.item = _fold_item(e.item, lane)
            continue
        for f in _OFFSETS.get(type(e), ()):
            v = getattr(e, f)
            if isinstance(v, K.Val):
                setattr(e, f, fold_offset(v, lane))
    return ir


# ---------------------------------------------------------------------------------- dce
_PURE = (
    K.Compute,
    K.LoadIn,
    K.Let,
    K.Zeros,
    K.TileLoad,
    K.RowSum,
    K.RowSelect,
    K.Gram,
    K.GramSplit,
    K.CongruenceRecover,
)


def dce(ir: K.KernelIR) -> K.KernelIR:
    """Definitions nothing reads -- a value, a load, a let, a tile, a layout `Def` (a
    tuple line keeps its live statements) -- removed, to a fixpoint. A name counts as
    read if ANY effect of the kernel reads it (a loop-carried use included:
    conservative); stores, atomics, bumps and accumulations are never removed. Launch
    class."""
    vocab = {n for n, _, _ in ir.vocab}
    while True:
        rws = [(e, e.rw(ir)) for e in effects(ir.blocks)]
        reads = set()
        for _, (r, _d) in rws:
            reads |= r
        dead_ids: set = set()
        changed = False
        for e, (_r, d) in rws:
            if isinstance(e, _PURE):
                if d and not (d & reads) and not (d & vocab):
                    dead_ids.add(id(e))
            elif isinstance(e, K.Layout):
                items = list(K._items(e.item))
                keep = [
                    x
                    for x in items
                    if not (
                        isinstance(x, K.Def)
                        and x.name not in reads
                        and x.name not in vocab
                    )
                ]
                if len(keep) != len(items):
                    changed = True
                    if not keep:
                        dead_ids.add(id(e))
                    else:
                        e.item = (
                            tuple(keep)
                            if isinstance(e.item, tuple) and len(keep) > 1
                            else keep[0]
                        )
        if dead_ids:
            _drop(ir.blocks, dead_ids)
        if not dead_ids and not changed:
            return ir


# -------------------------------------------------------------------------------- place
def place(ir: K.KernelIR, *, owner_writes=None) -> K.KernelIR:
    # A declared constant, positive view extent also admits the ordinary
    # invariant-placement pass *inside* a point tile. Every selected binding
    # must be available in its prologue, exactly as in an unwrapped loop.
    for b in ir.blocks:
        if (
            isinstance(b, K.Block)
            and b.kind == "nest"
            and b.placement
            and b.placement.extent > 0
        ):
            writes = None
            if "owner" in b.placement.loads:
                ir.types = K.infer_types(ir)
                memory = access(ir)
                if not memory.opaque:
                    writes = memory.writes
            place(replace(ir, blocks=b.body), owner_writes=writes)
    loops = [b for b in ir.blocks if isinstance(b, K.Block) and b.kind == "loop"]
    if not loops:
        return ir
    out, seen, late = [], set(), set()
    for sc in loops:
        for n in toposort(_roots(sc.body)):
            if (
                n.op == "in"
                and ir.binds[n.attrs].late
                or any(id(a) in late for a in n.args)
            ):
                late.add(id(n))
            if id(n) in seen or id(n) in late or "view" in n.level or n.op == "const":
                continue
            seen.add(id(n))
            uniform = not n.level
            if uniform and not ir.hoist_uniform:
                continue
            if n.op == "in" and ir.binds[n.attrs].kind == "load":
                out.append(n)
            elif (
                n.op in ir.hoist_ops
                or "*" in ir.hoist_ops
                or (uniform and n.op != "in")
            ):
                out.append(n)
    if owner_writes is not None:
        from dsolve.compiler.load_placement import owner_loads

        out.extend(owner_loads(ir, owner_writes))
    i = next(j for j, b in enumerate(ir.blocks) if b.kind == "prologue") + 1
    ir.blocks.insert(
        i,
        K.Block(
            "hoist",
            name="hoisted: lane loads and lane / uniform work the view loops share",
            roots=out,
        ),
    )
    return ir


# -------------------------------------------------------------------------- materialize
class _Avail:
    def __init__(self):
        self.vals = [set()]  # per scope depth: ids of the values available

    def has(self, v) -> bool:
        return any(id(v) in d for d in self.vals)

    def push(self):
        self.vals.append(set())

    def pop(self):
        self.vals.pop()


def _texel(ir, n):
    from dsolve.expr.ops import offset

    def integer(a):
        # Shape symbols are exact in f64. Keep the plane stride out of
        # expression-level f32 rounding, including for large images.
        if a.op == "cast" and a.args[0].op == "in":
            b = ir.binds[a.args[0].attrs]
            if b.kind == "var":
                return K.sym(b.name).to("i64")
        if a.op == "const":
            return K.const(int(a.attrs))
        (name,) = K.names(a, ir)
        return K.sym(name).to("i64")

    handle, *coords = n.args
    dtype = None
    while handle.op == "cast":
        dtype = dtype or handle.attrs
        (handle,) = handle.args
    if handle.op != "in" or (bind := ir.binds[handle.attrs]).kind != "load":
        raise K.VerifyError("a texel needs an addressable table")
    delta = offset(*map(integer, coords), n.attrs)
    read = replace(bind, addr=bind.addr + delta, load_dtype=dtype or bind.load_dtype)
    return K.LoadIn(n, f"e{n.origin}", read)


def _materialize_vals(ir, roots, av: _Avail, depth: int, out: list):
    for n in toposort(roots, skip=av.has):
        if n.op == "const":
            continue
        if n.op == "in":
            b = ir.binds.get(n.attrs)
            if b is None:
                raise KeyError(f"input {n.attrs!r} has no binding")
            if b.kind == "var":
                av.vals[0].add(id(n))
                continue
            nm = f"i_{n.attrs}"
            out.append(K.LoadIn(n, nm, b))
            av.vals[depth].add(id(n))
            continue
        out.append(_texel(ir, n) if n.op == "texel" else K.Compute(n, f"e{n.origin}"))
        av.vals[depth].add(id(n))


def _materialize_body(ir, body, av: _Avail, depth: int) -> list:
    out = []
    for s in body:
        if isinstance(s, K.Block):
            if s.kind == "hoist":
                _materialize_vals(ir, s.roots, av, depth, s.body)
                out.append(s)
                continue
            if s.roots:
                _materialize_vals(ir, s.roots, av, depth, out)
            if s.scoped:
                av.push()
                s.body = _materialize_body(ir, s.body, av, len(av.vals) - 1)
                av.pop()
            else:
                s.body = _materialize_body(ir, s.body, av, depth)
            out.append(s)
            continue
        vs = s.vals()
        if vs:
            _materialize_vals(ir, vs, av, depth, out)
        out.append(s)
    return out


def materialize(ir: K.KernelIR) -> K.KernelIR:
    av = _Avail()
    for b in ir.blocks:
        if b.kind == "hoist":
            out: list = []
            _materialize_vals(ir, b.roots, av, 0, out)
            b.body = out
        elif b.kind == "loop":
            av.push()
            b.body = _materialize_body(ir, b.body, av, 1)
            av.pop()
        else:
            b.body = _materialize_body(ir, b.body, av, 0)
    return ir


# ---------------------------------------------------------------------------- signature
def effects(blocks):
    """Every effect in print order: a block's header (the block itself), its loop's
    first lines, then its body."""
    for b in blocks:
        yield b
        for e in b.pre:
            yield e
        for e in b.body:
            if isinstance(e, K.Block):
                yield from effects([e])
            else:
                yield e


def _bumps(e) -> "str | None":
    """The name an effect's line starts incrementing (`p += ...`): a layout bump /
    add-to, an accumulation."""
    if isinstance(e, K.Layout):
        return K.layout_bumps(e.item)
    if isinstance(e, (K.Accum, K.TileAccum, K.DotAccum)):
        return (e.acc if isinstance(e, (K.Accum, K.DotAccum)) else e.dst).name
    return None


def signature(ir: K.KernelIR) -> K.KernelIR:
    """The parameters: the vocabulary entries the body reads before (or without)
    defining them itself, in vocabulary order; and the pointer bumps no other effect
    names (removed). From each effect's reads / defines (`rw`): a parameter is read
    where an effect reads it while no earlier effect has defined it locally (a local of
    the same name shadows it)."""
    if not ir.params_from_reads:
        ir.params = list(ir.vocab)
        return ir
    vocab = {n for n, _, _ in ir.vocab}
    seq = [(e,) + tuple(e.rw(ir)) for e in effects(ir.blocks)]
    seen: dict = {}
    for _, r, d in seq:
        for n in (r | d) & vocab:
            seen[n] = seen.get(n, 0) + 1
    dead = set()
    for e, r, d in seq:
        b = _bumps(e)
        if b is not None and b in vocab and seen.get(b, 0) == 1:
            if not isinstance(e, K.Layout):
                raise AssertionError(
                    f"signature: an accumulation into {b!r} that nothing reads"
                )
            dead.add(id(e))
    read, local = set(), set()
    for e, r, d in seq:
        if id(e) in dead:
            continue
        read |= (r & vocab) - local
        local |= (d & vocab) - read
    if dead:
        _drop(ir.blocks, dead)
    ir.params = [p for p in ir.vocab if p[0] in read]
    return ir


def _drop(blocks, dead: set):
    for b in blocks:
        b.body = [e for e in b.body if id(e) not in dead]
        b.pre = [e for e in b.pre if id(e) not in dead]
        _drop([e for e in b.body if isinstance(e, K.Block)], dead)


# ------------------------------------------------------------------------------- verify
VerifyError = K.VerifyError


def _branch(e) -> "str | None":
    return (
        e.header.kind
        if isinstance(e, K.Block) and e.kind == "nest" and isinstance(e.header, K.If)
        else None
    )


def _verify_body(ir, body, scopes, out, protocol):
    # the definitions of each branch of the current if / elif / else chain
    chain: list = []

    def close():
        # every path defines what all branches define
        if chain and chain[-1][0] == "else":
            scopes[-1] |= set.intersection(*(d for _, d in chain))
        chain.clear()

    for e in body:
        if isinstance(e, (K.Publish, K.Acquire)):
            protocol.append(e)
        kind = _branch(e)
        if kind in (None, "if"):
            close()
        r, d = e.rw(ir)
        miss = r - set().union(*scopes)
        if miss:
            out.append((type(e).__name__, sorted(miss)))
        if isinstance(e, K.Block):
            if e.scoped:
                scopes.append(set(d))
                _verify_body(ir, e.pre + e.body, scopes, out, protocol)
                inner = scopes.pop()
                if kind is not None:
                    chain.append((kind, inner))
            else:
                scopes[-1] |= d
                _verify_body(ir, e.pre + e.body, scopes, out, protocol)
            continue
        scopes[-1] |= d
    close()


def _mixing(ir) -> list:
    """Values whose float arguments have different precisions with no cast between (an
    implicit promotion; a literal adopts its operand's)."""
    out = []
    for e in effects(ir.blocks):
        if isinstance(e, K.Compute) and e.val.op != "cast" and not e.val.from_chart:
            if (
                len(
                    {
                        a.ty.dtype
                        for a in e.val.args
                        if a.ty.dtype in K.FLOATS and not a.ty.weak
                    }
                )
                > 1
            ):
                out.append(
                    f"{e.name} = "
                    f"{e.val.op}({', '.join(str(a.ty.dtype) for a in e.val.args)})"
                )
    return out


# the effects that write memory: (the address's fields: a template value, or a pointer
# variable + an offset), atomic
WRITES = {
    K.Store: ("addr",),
    K.TileStore: ("addr",),
    K.BlockSum: ("ptr",),
    K.TileOrdered: ("ptr", "offset"),
    K.TileAtomic: ("ptr", "offset"),
}


def _address(e, f) -> "K.Val | None":
    """An effect's address as one template value (a pointer variable + its offset
    joined)."""
    if len(f) == 2:
        p, off = getattr(e, f[0]), getattr(e, f[1])
        return (K.sym(p.name) if isinstance(p, K.Var) else K.lift(p)) + off
    a = getattr(e, f[0])
    if isinstance(a, K.Var):
        return K.sym(a.name)
    return a if isinstance(a, K.Val) and a.template else None


class _Facts:
    """One walk of a verified kernel: its memory writes (effect kind, address, atomic),
    the addresses it reads (loads of inputs and tiles, the table loads inside template
    values), its template values, and every name it reads."""

    def __init__(self, ir):
        self.writes, self.reads, self.names = [], [], set()
        tv: dict = {}

        def tmpl(x):
            if isinstance(x, K.Val) and x.template:
                stack = [x]
                while stack:
                    y = stack.pop()
                    if id(y) not in tv:
                        tv[id(y)] = y
                        stack.extend(y.args)

        for e in effects(ir.blocks):
            # DCE can drop an input load and its index while its binding remains.
            if isinstance(e, K.LoadIn):
                self.reads.append(("input load", e.bind.addr))
            r, _d = e.rw(ir)
            self.names |= r
            if isinstance(e, K.Block):
                h = e.header
                if isinstance(h, K.Loop):
                    for x in (h.n, h.lo, h.step):
                        tmpl(x)
                elif isinstance(h, K.If):
                    tmpl(h.cond)
                continue
            if isinstance(e, K.Layout):
                for it in K._items(e.item):
                    if isinstance(it, K.Put):
                        self.writes.append(("Put", it.addr, False))
                        tmpl(it.addr), tmpl(it.value), tmpl(it.mask)
                    elif isinstance(it, K.Def):
                        tmpl(it.value)
                    elif isinstance(it, K.Bump):
                        tmpl(it.by)
                continue
            if isinstance(e, K.Primitive):
                for site in e.atomic_lowerings:
                    site.pointer(e)
                for ptr in e.atomic_destinations():
                    self.writes.append((type(e).__name__, K.sym(ptr), True))
            f = WRITES.get(type(e))
            if f is not None:
                a = _address(e, f)
                atomic = (
                    isinstance(e, K.TileAtomic)
                    or (isinstance(e, K.BlockSum) and not e.ordered)
                    or (isinstance(e, K.Store) and e.atomic)
                )
                self.writes.append((type(e).__name__, a, atomic))
                tmpl(a)
            if isinstance(e, K.TileLoad) and isinstance(e.addr, K.Val):
                self.reads.append(("TileLoad", e.addr))
            for x in vars(e).values():
                if isinstance(x, K.Val) and x.template:
                    tmpl(x)
        self.values = list(tv.values())
        for v in self.values:
            if v.op == "load":
                self.reads.append(("table load", v.args[0]))


def _alias_bases(ir, types: dict) -> dict:
    """{name: the pointer parameter it is derived from} of the layout's pointer
    definitions (`x = ptr + ...`)."""
    out = {}
    for e in effects(ir.blocks):
        definitions = K._items(e.item) if isinstance(e, K.Layout) else ()
        for s in definitions:
            if isinstance(s, K.Def):
                b = K.pointer_base(s.value, types)
                if b is not None and b != s.name:
                    out[s.name] = out.get(b, b)
    return out


@dataclass(frozen=True)
class Access:
    """A kernel's memory at the pointer-parameter level (`access`): the parameters it
    reads and writes (an atomic's destination in both); `opaque`: an address resolved
    to no pointer parameter, an unknown effect, or a primitive that declares none."""

    reads: frozenset
    writes: frozenset
    opaque: bool = False


def _loads(ir) -> list:
    """(what, address) of every load of a verified kernel: each materialized input's,
    with the loads nested in its address (an indirect index), each tile's, and the
    table loads inside its template values (`_Facts`)."""
    out = _Facts(ir).reads
    for e in effects(ir.blocks):
        if isinstance(e, K.LoadIn):
            stack = list(e.bind.addr.args)
            while stack:
                v = stack.pop()
                stack.extend(v.args)
                if v.op == "load":
                    out.append(("table load", v.args[0]))
    return out


def access(ir: K.KernelIR, *, blocks=None) -> Access:
    """The memory of a verified kernel (`Access`): every load (`_loads`) and write
    (`_Facts`) at its base pointer, an alias (`x = ptr + ...`) resolved to its
    parameter, and each primitive's own (`Primitive.access`). With `blocks`, inspect
    only those effects while retaining the enclosing kernel's types and aliases.
    """
    types, alias = ir.types, _alias_bases(ir, ir.types)
    if blocks is not None:
        ir = replace(ir, blocks=blocks)

    def base(a):
        b = K.pointer_base(a, types) if isinstance(a, K.Val) else None
        return alias.get(b, b)

    ws = [(base(a), at) for _, a, at in _Facts(ir).writes]
    reads = {base(a) for _, a in _loads(ir)} | {b for b, at in ws if at}
    writes = {b for b, _ in ws}
    prims = [e.access(ir) for e in effects(ir.blocks) if isinstance(e, K.Primitive)]
    for r, w in (p for p in prims if p is not None):
        reads |= {alias.get(n, n) for n in r}
        writes |= {alias.get(n, n) for n in w}
    ptrs = {n for n, d in ir.param_types.items() if K.is_ptr(d)}
    opaque = (
        any(type(e) not in K.Effect.registry for e in effects(ir.blocks))
        or None in prims
        or not reads | writes <= ptrs
    )
    return Access(frozenset(reads), frozenset(writes), opaque)


def adopted_precision(ir, v: K.Val):
    """The float precision a weak value `v` takes from what reads it: its readers' other
    float operands (through readers weak in turn), a store's element type; None where no
    reader fixes one."""
    todo, seen, ds, memo = [v], set(), set(), {}
    while todo:
        x = todo.pop()
        if x in seen:
            continue
        seen.add(x)
        for e in effects(ir.blocks):
            if isinstance(e, K.Compute) and any(a is x for a in e.val.args):
                ds |= {
                    t.dtype
                    for t in (
                        K.type_of(a, ir.types, memo) for a in e.val.args if a is not x
                    )
                    if t.dtype in K.FLOATS and not t.weak
                }
                if K.type_of(e.val, ir.types, memo).weak:
                    todo.append(e.val)
            elif isinstance(e, K.Store) and e.value is x:
                ds.add(K.elem(K.type_of(e.addr, ir.types, memo).dtype))
            elif not isinstance(e, K.Compute) and any(y is x for y in e.vals()):
                raise K.VerifyError(
                    f"{ir.name}: {x!r} (a select between literals) read by "
                    f"{type(e).__name__}: "
                    "its precision is not inferred there; cast it explicitly"
                )
    if len(ds) > 1:
        raise K.VerifyError(
            f"{ir.name}: {v!r} (a select between literals) read in {sorted(ds)}: cast "
            "it explicitly"
        )
    return next(iter(ds), None)


@dataclass(frozen=True)
class LiteralPrecision:
    """An operand materialized in a precision: another operand's, or an explicit
    dtype. `like` supplies the shape; None denotes a scalar."""

    like: int | None
    dtype: str | None = None


def literal_operands(v: K.Val, ir: K.KernelIR | None = None) -> dict:
    """Precision decisions on typed operands, before any text exists. Clamp and
    comparison literals adopt their peer's precision; literal-only selects adopt
    their readers' precision. The printer only spells these decisions."""

    def rounded(x):
        return x.op == "const" and fp32_inexact(x.attrs)

    if v.op in {"lt", "le", "gt", "ge", "eq", "ne", "min", "max", "rclamp"}:
        a, b = v.args
        fa, fb = rounded(a), rounded(b)
        if fa != fb:
            return {0: LiteralPrecision(1)} if fa else {1: LiteralPrecision(0)}
    if v.op == "where" and ir is not None and not v.template:
        c, a, b = v.args
        if a.op == b.op == "const" and any(rounded(x) for x in (a, b)):
            d = adopted_precision(ir, v)
            if d not in (None, "f32"):
                if d != "f64":
                    raise K.VerifyError(
                        f"{ir.name}: {v!r} (a select between literals fp32 does not "
                        f"represent) read in {d}: cast it explicitly"
                    )
                return {
                    i: LiteralPrecision(None if c.op == "const" else 0, d)
                    for i, x in enumerate(v.args[1:], 1)
                    if rounded(x)
                }
    return {}


def _check_addresses(ir, facts: _Facts, types: dict, memo: dict) -> list:
    """An address is a pointer plus an integer offset (its type a pointer), for every
    read and write."""
    out = []
    for what, a in facts.reads + [(w, a) for w, a, _ in facts.writes]:
        if a is None:
            out.append(f"{what}: an address that is not a template value")
            continue
        t = K.type_of(a, types, memo).dtype
        if not K.is_ptr(t):
            out.append(
                f"{what} at {a!r}: not a pointer plus an integer offset (type {t})"
            )
    return out


def _check_writes(ir, facts: _Facts, types: dict) -> list:
    """Every store and atomic has a declared base pointer; every atomic's is declared
    atomically owned (and none is `unordered` in a kernel a deterministic schedule may
    launch); every declared output is written."""
    c, out = ir.contract, []
    alias = _alias_bases(ir, types)
    declared = {n for n, d in ir.param_types.items() if K.is_ptr(d)}
    written = set()
    for what, a, atomic in facts.writes:
        b = K.pointer_base(a, types) if a is not None else None
        b = alias.get(b, b)
        if b is None or b not in declared:
            out.append(f"{what} at {a!r}: no declared base pointer (got {b})")
            continue
        written.add(b)
        if atomic:
            own = c.owner(b)
            if own is None:
                out.append(
                    f"{what} into {b}: an atomic outside the declared ownership "
                    "(Contract.atomics)"
                )
            elif own == "unordered" and c.deterministic:
                out.append(
                    f"{what} into {b}: unordered float atomics in a kernel a "
                    "deterministic schedule may "
                    "launch: the summation order varies run to run (add through the "
                    "stage's ownership, "
                    "`compiler.reductions`, whose ordered form has no atomic; or "
                    "Contract(deterministic=False) "
                    "where no deterministic schedule launches the kernel)"
                )
    for e in effects(ir.blocks):
        if isinstance(e, K.Primitive):
            access = e.access(ir)
            if access is not None:
                written |= access[1]
    params = {p[0] for p in ir.params}
    for o in c.outputs:
        if o not in params:
            out.append(
                f"output {o}: not a parameter of the kernel (the launch form names it)"
            )
        elif o not in written:
            out.append(
                f"output {o}: never written (a store or an atomic whose base pointer "
                "it is)"
            )
    return out


_ARITH = frozenset(
    ("add", "sub", "mul", "div", "floordiv", "mod", "min", "lt", "le", "ge", "eq", "ne")
)


def _template_mixing(facts: _Facts, types: dict, memo: dict) -> list:
    """Template values whose float operands have different precisions without a cast (an
    implicit promotion; a literal, or an integer / indicator made float by literals,
    adopts its operand's)."""
    out = []
    for v in facts.values:
        if v.op in _ARITH or v.op == "where":
            ats = [
                K.type_of(a, types, memo)
                for a in (v.args[1:] if v.op == "where" else v.args)
            ]
            ds = {t.dtype for t in ats if t.dtype in K.FLOATS and not t.weak}
            if len(ds) > 1:
                out.append(
                    f"implicit precision mixing in {v!r} "
                    f"({' / '.join(sorted(ds))}: cast explicitly)"
                )
    return out


def _check_constexpr(ir, facts: _Facts) -> list:
    """A declared mode switch the body reads is a `tl.constexpr` parameter (one the
    specialization resolved while generating is not read; one the body defines itself is
    no parameter: its value is not in Triton's cache key)."""
    params = {p[0]: p[1] for p in ir.params}
    out = []
    for n in ir.contract.constexpr:
        if n not in params:
            if n in facts.names:
                out.append(f"mode switch {n}: read but not a parameter")
            continue
        if params[n] != "constexpr":
            out.append(
                f"mode switch {n}: not constexpr (Triton keys its cache on "
                "constexpr values)"
            )
    return out


def _check_params(ir) -> list:
    """Every parameter of the signature has a type: a constexpr by its annotation, any
    other declared."""
    return [
        f"parameter {n}: no declared type (KernelBuilder(types=...))"
        for n, ann, _ in ir.params
        if ann != "constexpr" and n not in ir.param_types
    ]


def _carried(ir, types: dict, memo: dict) -> list:
    """One dtype per loop-carried name: a name visible before a loop or branch and
    redefined inside it keeps its dtype (Triton's loop-carried / branch-yielded values;
    an accumulation keeps the accumulator's)."""
    out = []

    def dt(x):
        if isinstance(x, K.Val):
            return (K.type_of(x, types, memo) if x.template else x.ty).dtype
        if isinstance(x, K.Var):
            return types.get(x.name, x.ty).dtype
        return None

    def defs(e, cur):
        """(name, dtype of the new value) of the definitions an effect makes (`cur`: a
        name's dtype so far)."""
        if isinstance(e, K.Layout):
            for s in K._items(e.item):
                if isinstance(s, K.Def):
                    yield s.name, dt(s.value)
        elif isinstance(e, K.Accum):
            yield e.acc.name, K._common([cur(e.acc.name), dt(e.value)])
        elif isinstance(e, K.TileAccum):
            yield e.dst.name, K._common([cur(e.dst.name), dt(e.src)])
        elif isinstance(e, K.Zeros):
            yield e.name.name, e.dtype
        elif isinstance(e, K.Let):
            yield e.name.name, dt(e.value)
        elif isinstance(e, K.Timestamp):
            yield e.name.name, "i64"

    def walk(body, outer: dict, local: dict) -> None:
        for e in body:
            if isinstance(e, K.Block):
                if e.scoped:
                    vis = {**outer, **local}
                    inner: dict = {}
                    walk(e.pre + e.body, vis, inner)
                    # the carried value: its dtype at the end of the scope
                    for n, d in inner.items():
                        o = vis.get(n)
                        if o is not None and d is not None and o != d:
                            out.append(f"{n}: {o} before the {e.kind}, {d} at its end")
                else:
                    walk(e.pre + e.body, outer, local)
                continue
            for n, d in defs(
                e, lambda n: local.get(n, outer.get(n, types.get(n, K.UNTYPED).dtype))
            ):
                local[n] = d

    walk(ir.blocks, {}, {n: types[n].dtype for n, _, _ in ir.vocab if n in types})
    return out


def _check_primitives(ir):
    errors, placed = [], {}
    for e in effects(ir.blocks):
        if isinstance(e, K.Primitive):
            problems = e.check(ir)
            errors.extend(problems)
            if isinstance(e, K.SharedRows) and not problems:
                placed[e.name] = e
        elif isinstance(e, K.DotAccum):
            errors.extend(e.check(ir, placed))
    if placed:
        # One immutable value per reserved tile, throughout its lexical lifetime.
        bound = set(placed) & {n for n, _, _ in ir.vocab}
        for e in effects(ir.blocks):
            if (
                isinstance(e, K.Block)
                and e.header is not None
                and any(isinstance(inner, K.SharedRows) for inner in effects([e]))
            ):
                if not e.scoped:
                    errors.append(
                        "shared liveness: a conditional placement needs a scope"
                    )
                h = e.header
                controls = (h.cond,) if isinstance(h, K.If) else (h.n, h.lo, h.step)
                if any(
                    v is not None and K.type_of(v, ir.types).shape != ()
                    for v in controls
                ):
                    errors.append(
                        "shared synchronization: collective needs scalar control"
                    )
            definitions = e.rw(ir)[1] & placed.keys()
            if definitions & bound or (definitions and not isinstance(e, K.SharedRows)):
                errors.append(f"shared liveness: redefined placement {definitions}")
            bound.update(definitions)
    if ir.contract.split is not None:
        reserved = sum(e.capacity_bytes for e in placed.values())
        errors.extend(ir.contract.split.check(reserved))
    return errors


def _check_atomic_split(ir):
    """Split destinations are shared across CTAs. A relaxed TileAtomic is sufficient
    because no other effect may consume or overwrite a destination in this launch.
    """
    destinations = set(dict(ir.contract.atomics))
    if not destinations or not destinations <= set(ir.contract.outputs):
        return ["split ownership: declare every shared destination as an atomic output"]
    if access(ir).opaque:
        return ["split effects: opaque memory access on the split grid"]

    def operand(x):
        if isinstance(x, bool):
            return K.Ty("i1", ())
        return (
            ir.types.get(x.name, K.UNTYPED)
            if isinstance(x, K.Var)
            else K.type_of(K.lift(x), ir.types)
        )

    published = set()
    for e in effects(ir.blocks):
        reads, defs = e.rw(ir)
        if isinstance(e, K.TileAtomic):
            dst = e.ptr.name
            partial = operand(e.src)
            offset = operand(e.offset)
            mask = operand(e.mask) if e.mask is not None else None
            if (
                partial.dtype not in ("f32", "f64")
                or ir.param_types.get(dst) != "*" + partial.dtype
                or ir.contract.owner(dst) not in ("rounds", "unordered")
            ):
                return [f"split ownership: {dst} requires rounded float atomics"]
            if (
                offset.dtype not in K.INTS
                or offset.shape is None
                or partial.shape != offset.shape
                or mask
                and (
                    mask.dtype != "i1"
                    or K.bshape([mask.shape, offset.shape]) != offset.shape
                )
            ):
                return [f"split layout: {dst} needs matching tile offsets and mask"]
            published.add(dst)
            reads = K.names((e.src, e.offset, e.mask), ir)
        elif isinstance(e, K.Primitive):
            r, w = e.access(ir)
            reads = reads | r | w
        if destinations.intersection(reads | defs):
            return ["split synchronization: shared destination used outside atomic add"]
    if published != destinations:
        return ["split effects: each declared destination needs a tile atomic"]
    return []


def _check_publication(ir, protocol):
    split = ir.contract.split
    if not protocol and not isinstance(split, K.OrderedSplit):
        return []
    if len(protocol) != 2 or not isinstance(protocol[0], K.Publish):
        return [
            "split synchronization: expected one publication followed by one acquire"
        ]
    publish, acquire = protocol
    if (
        not isinstance(split, K.OrderedSplit)
        or publish.split != split
        or not isinstance(acquire, K.Acquire)
        or acquire.split != split
    ):
        return ["split synchronization: acquire must consume the published packets"]
    tail = ir.blocks[-1]
    if (
        tail.kind != "section"
        or len(tail.body) < 2
        or tail.body[-2] is not publish
        or any(isinstance(e, K.Return) for e in effects(ir.blocks))
    ):
        return ["split progress: every CTA must reach the terminal ticket exactly once"]
    winner = tail.body[-1]
    if not (
        isinstance(winner, K.Block)
        and winner.kind == "nest"
        and winner.scoped
        and winner.header == K.If(K.sym(publish.last))
        and not winner.pre
        and winner.body[:1] == [acquire]
    ):
        return [
            "split synchronization: only the last ticket holder may acquire and reset"
        ]
    if not split.packets:
        return ["split resources: need a nonempty packet"]
    grid_errors = split.check(0)
    if grid_errors:
        return grid_errors
    if (
        len(split.order) != split.parts
        or any(type(i) is not int for i in split.order)
        or sorted(split.order) != list(range(split.parts))
    ):
        return ["split order: combine must visit each logical slot exactly once"]
    scratch = set(split.resources)
    names = {publish.last, *(p.result for p in split.packets)}
    params = {n for n, _, _ in ir.vocab}
    if (
        len(scratch) != len(split.packets) + 1
        or len(names) != len(split.packets) + 1
        or params.intersection(names)
    ):
        return ["split ownership: packet, counter and result names must be distinct"]
    for p in split.packets:
        if (
            p.dtype not in ("f32", "f64")
            or p.accum not in ("f32", "f64")
            or any(type(n) is not int or n < 1 or n & (n - 1) for n in p.shape)
            or p.width > 2**20
            or ir.types.get(p.partial) != K.Ty(p.dtype, p.shape)
        ):
            return [f"split resources: {p.pointer} needs a {p.dtype} tile {p.shape}"]
    for ptr, (dtype, size) in split.resources.items():
        if (
            ir.param_types.get(ptr) != "*" + dtype
            or size * (8 if dtype == "f64" else 4) >= 2**63
        ):
            return [f"split resources: {ptr} needs {size} addressable {dtype} elements"]
    if dict(ir.contract.atomics) != {split.counter: "exact"} or not scratch <= set(
        ir.contract.outputs
    ):
        return [
            "split effects: declare scratch outputs and only the exact ticket atomic"
        ]
    for e in effects(ir.blocks):
        if e is publish or e is acquire:
            continue
        reads, defs = e.rw(ir)
        if scratch.intersection(reads | defs) or names.intersection(defs):
            return ["split liveness: packet or protocol name used outside its owner"]
        if type(e) not in K.Effect.registry:
            return ["split effects: unknown effect during packet lifetime"]
        if isinstance(e, K.Primitive):
            deps = e.access(ir)
            if deps is None or scratch.intersection(deps[0] | deps[1]):
                return [
                    "split effects: opaque or conflicting access during packet lifetime"
                ]
    return []


def verify(ir: K.KernelIR) -> K.KernelIR:
    """The kernel against its invariants and its declared contract
    (`kernel_ir.Contract`; a kernel without one is refused):
        names        every name an effect reads is a parameter or defined by an earlier
                     effect in a visible scope (a loop / nest's names do not leak out of
                     it, except what every branch of an if / elif / else chain defines)
        types        every parameter's type declared; no value (factor or template)
                     mixes float precisions without a cast; one dtype per loop-carried
                     name
        addresses    every address (loads, stores, atomics, the tables' loads) is a
                     pointer plus an integer offset
        writes       every store and atomic has a declared base pointer; every atomic's
                     base pointer is declared atomically owned (and not `unordered`
                     where a deterministic schedule may launch the kernel); no write and
        outputs      every declared output is a parameter and written
        constexpr    every declared mode switch the body reads is a tl.constexpr
                     parameter
        primitives   each primitive's own rule (`kernel_ir.Primitive.check`)
    The kernel's variable types are re-inferred over the materialized program
    (`KernelIR.types`)."""
    if ir.contract is None:
        raise VerifyError(
            f"{ir.name}: no contract declared "
            "(KernelBuilder.kernel(contract=Contract(outputs=..., "
            "constexpr=..., atomics=...)): what the kernel promises its launch)"
        )
    # (a declared device helper is a name)
    scopes = [{n for n, _, _ in ir.vocab} | set(ir.helpers)]
    out, protocol = [], []
    for b in ir.blocks:
        _verify_body(ir, [b], scopes, out, protocol)
    ir.types = K.infer_types(ir)
    publication = _check_publication(ir, protocol)
    if publication:
        raise VerifyError(f"{ir.name}: " + "; ".join(publication))
    if out:
        raise VerifyError(
            f"{ir.name}: names read before any definition: "
            + "; ".join(f"{w} {m}" for w, m in out[:8])
            + (f" (+{len(out) - 8})" if len(out) > 8 else "")
        )
    mix = _mixing(ir)
    if mix:
        raise VerifyError(
            f"{ir.name}: implicit f32 / f64 mixing (cast explicitly): "
            + "; ".join(mix[:6])
        )
    memo: dict = {}
    facts = _Facts(ir)
    errs = (
        (
            _check_atomic_split(ir)
            if ir.contract.split is not None and not protocol
            else []
        )
        + _check_params(ir)
        + _template_mixing(facts, ir.types, memo)
        + _check_addresses(ir, facts, ir.types, memo)
        + _check_writes(ir, facts, ir.types)
        + _check_constexpr(ir, facts)
        + _carried(ir, ir.types, memo)
        + _check_primitives(ir)
    )
    if errs:
        raise VerifyError(
            f"{ir.name}: "
            + "; ".join(errs[:8])
            + (f" (+{len(errs) - 8})" if len(errs) > 8 else "")
        )
    return ir


# ----------------------------------------------------------------------------- pipeline
@dataclass(frozen=True)
class PassSpec:
    name: str
    fn: Callable
    cls: str  # launch (the results stay bit-identical) | numerics
    # the printer needs it (materialize: explicit computes; signature: the params)
    required: bool = False


# the passes no toggle switches off besides the required ones: verify, the gate every
# generated kernel passes (the loader's text admission does not re-check the kernel's
# invariants)
GATES = frozenset({"verify"})

PIPELINE = (
    PassSpec("canonicalize", canonicalize, "launch"),
    PassSpec("place", place, "launch"),
    PassSpec("range_end", range_end, "launch"),
    PassSpec("range_loads", range_loads, "launch"),
    PassSpec("view_tables", view_tables, "launch"),
    PassSpec("tile_prefetch", tile_prefetch, "launch"),
    PassSpec("value_prefetch", value_prefetch, "launch"),
    PassSpec("materialize", materialize, "launch", required=True),
    PassSpec("dce", dce, "launch"),
    PassSpec("signature", signature, "launch", required=True),
    PassSpec("verify", verify, "launch"),
)
#: the passes a toggle may switch off (`run(disabled=...)`)
TOGGLES = tuple(p.name for p in PIPELINE if not p.required and p.name not in GATES)


def run(ir: K.KernelIR, disabled: frozenset = frozenset()) -> K.KernelIR:
    """Consume a fresh kernel through the pipeline, refusing to disable required passes
    or verification."""
    off = frozenset(disabled)
    bad = sorted(off - set(TOGGLES))
    if bad:
        raise ValueError(
            f"kernel-IR passes {bad} cannot be switched off (the toggles: "
            f"{list(TOGGLES)})"
        )
    if ir.consumed:
        raise ValueError(f"kernel {ir.name}: already consumed; build a fresh kernel")
    ir.consumed = True
    for p in PIPELINE:
        if p.name in off:
            continue
        ir = p.fn(ir)
    return ir
