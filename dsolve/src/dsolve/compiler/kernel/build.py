# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The one builder templates emit the kernel IR through.

A template makes a `KernelBuilder` for its kernel -- the name, the ABI vocabulary, the
input binds -- and builds its effects through it: the expression-graph values it reads
become kernel-IR values in ONE value-numbering space per kernel (`val`: one `Val` per
`Expr` node, the graph being hash-consed), the names it writes become typed `Var`s
(`var`: the vocabulary's parameters typed from their annotations, the rest by the effect
that names them). Each method returns its effect; templates compose lists of them into
blocks (`prologue`, `section`, `loop`, `nest`) and `kernel` returns the `KernelIR` the
pass pipeline runs on (`passes.run`; `printer.source` prints it). Nothing is decided
here: placement, materialization and the signature are passes.

The template values (`kernel_ir`: addresses, index variables, masks, tile values) are
built with this module's constructors and Python operators -- `sym` / `syms` / `const`
leaves, `load`, `arange`, `program_id`, `paren`, `eq` / `ne`, `where`, `minimum`, `rows`
/ `cols`, `x.to(dtype)` -- and the layout's statements with `Def`, `Bump`, `Put`,
`Comment` and the headers `Loop` / `If`. They need no kernel (the layout's addressing
builds them before a template makes its `KernelBuilder`): a template value is interned
structurally and typed by its op; `kernel` types the kernel's variables
(`KernelIR.types`).

    kb = KernelBuilder("_k", vocab, binds)
    loop = kb.loop("views", ad.loop, [kb.accum("acc", cert * per)], pre=ad.view)
    ir = kb.kernel([kb.prologue(lines), loop,
                    kb.section("epilogue", [kb.block_sum(ptr, "acc")])])

Reduction ownership, one method per class (who fixes the order in which partial sums
meet):
    store / store_tile     a program-owned destination (no other writer)
    tile_accum / accum     a CTA-owned accumulator, summed in program order
    dot_accum              the dot unit's reduction (its order fixed by the instruction)
    row_sum                an in-program row reduction: `layout` (tl.sum: bits follow
                           num_warps) | `tree` (pairs)
    tile_atomic            float atomics into a shared destination (writers' order: the
                           hardware's, run to run)
    tile_ordered           the program's partial of a shared destination, combined in a
                           fixed order (opt-in)
    block_sum              a per-program tl.sum added atomically (fp64: order-free only
                           while the partial sums are exact -- `Contract` "exact");
                           `ordered`: stored into the program's slot instead, the slots
                           combined in a fixed order (deterministic mode)
"""

from __future__ import annotations

import keyword
import re
from typing import Optional

from dsolve.expr import Expr, toposort
from dsolve.expr.interp.literal_precision import fp32_exact
from dsolve.expr.ops import STAND
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.kernel.ir import Bump, Comment, Contract, Def, If, Loop, Put, Val, arange, bitcast, fma, lane_or, lane_scan, shl, shr, cols, const, declare, eq, lift, load, minimum, ne, paren, program_id, rows, sym, syms, where

ROW_ORDERS = ("layout", "tree")
#: the most values a weak product's operands may take (`_weak_values`); past it the
#: product is not weak
WEAK_VALUES = 64


def _weak_values(op: str, attrs, args: tuple):
    """The values a weak value takes (a literal, a select between weak values, a
    negation or a product of them), each one fp32 represents; None where one is not, or
    past `WEAK_VALUES` of them. A product of weak values prints as fp32 arithmetic
    (Triton types a select between literals fp32), so it is weak only where fp32
    computes it exactly."""
    if op == "const":
        out = {float(attrs)}
    else:
        sub = [
            _weak_values(a.op, a.attrs, a.args)
            for a in (args[1:] if op == "where" else args)
        ]
        if op not in ("neg", "mul", "where") or any(x is None for x in sub):
            return None
        if op == "neg":
            out = {-x for x in sub[0]}
        elif op == "where":
            out = sub[0] | sub[1]
        elif len(sub[0]) * len(sub[1]) > WEAK_VALUES:
            return None
        else:
            out = {x * y for x in sub[0] for y in sub[1]}
    return frozenset(out) if all(fp32_exact(x) for x in out) else None


def _infer(op: str, attrs, level, args: tuple) -> K.Ty:
    """A factor value's type from its op and arguments (the expression graph carries no
    dtypes): a literal weak (fp32, or i1 for a boolean: it adopts its operand's
    precision; so does a select between literals, an indicator, exact in either
    precision, a negation of a weak value, and a product of weak values fp32 computes
    exactly, `_weak_values`), a predicate i1, a cast its target, a select its branches'
    promotion, arithmetic its arguments' promotion as a float (an integer argument -- an
    index, a mask -- converts to fp32); an input is typed by its binding
    (`KernelBuilder.kernel`). Shape: (BLOCK,) on the lane level, else a scalar."""
    from dsolve.expr.ops import OPS

    shape = ("BLOCK",) if "lane" in level else ()
    if op == "texel":
        return K.Ty(args[0].ty.dtype, shape)
    if op == "cast":
        return K.Ty(str(attrs), shape)
    if op == "const":
        return K.Ty("i1" if isinstance(attrs, bool) else "f32", shape, True)
    if op == "in":
        return K.Ty(None, shape)
    o = OPS.get(op)
    if o is not None and o.kind == "b":
        return K.Ty("i1", shape)
    vals = args[1:] if o is not None and o.kind == "select" else args
    c = K._common([a.ty.dtype for a in vals])
    # a select between literals (an indicator) stays weak: exact
    if o is not None and o.kind == "select":
        return K.Ty(c, shape, all(a.ty.weak for a in vals))
    weak = all(a.ty.weak for a in args) and (
        op == "neg" or op == "mul" and _weak_values(op, attrs, args) is not None
    )
    return K.Ty(K._float_of(c), shape, weak)


def _mixed(args: tuple) -> bool:
    """Arguments of different float precisions (literals adopt theirs): an implicit
    promotion."""
    return (
        len({a.ty.dtype for a in args if a.ty.dtype in K.FLOATS and not a.ty.weak}) > 1
    )


def _effects(items) -> list:
    """A block's body: effects as they are; a statement of the layout (Def, Bump, Put,
    Comment, a tuple of them on one line) as a `Layout` effect."""
    return [x if isinstance(x, K.Effect) else K.Layout(x) for x in items]


class KernelBuilder:
    """The builder of one kernel's kernel IR (module docstring)."""

    _IDENT = re.compile(r"^[A-Za-z_]\w*$")

    def __init__(
        self,
        name: str,
        vocab,
        binds: Optional[dict] = None,
        types: Optional[dict] = None,
    ):
        """`vocab`: the ABI's parameters [(name, annotation, default)]; `binds`: the
        factor inputs' definitions; `types`: the parameters' declared types (name ->
        dtype, `declare`; a family's table may declare more names than this kernel's
        vocabulary holds)."""
        self.keep_nan = False
        self.name = name
        self.vocab = list(vocab)
        names = {n for n, _, _ in self.vocab}
        # (a family's shared table)
        self.param_types = {n: d for n, d in (types or {}).items() if n in names}
        self.binds: dict = {}
        self.bind(binds or {})
        self.helpers: set = set()
        self._vals: dict = {}
        # the expression-graph node of each factor value, by its origin
        self.nodes: list = []
        self.vars: dict = {}
        for n, ann, _ in self.vocab:
            self.vars[n] = K.Var(n, "param", K.vocab_type(n, ann, self.param_types))

    # ----------------------------------------------------------------- values and names
    def bind(self, binds: dict) -> None:
        """How the factor graph's inputs are defined (`tile.Bind`: a load through an
        address, a variable the program defines), by input name; added to the
        kernel's."""
        self.binds.update(binds)

    def inputs_read(self) -> set:
        """The factor inputs the values made so far read (`val`), by name: what a kernel
        that shares one graph among its stages binds, once its effects are built."""
        return {v.attrs for v in self._vals.values() if v.op == "in"}

    def val(self, e: Expr) -> K.Val:
        """The kernel-IR value of an expression-graph node (interned: one Val per node
        of the kernel). Its origin numbers it in the order this kernel lowered it
        (arguments first), not by its graph's numbering, which counts what other
        kernels built in the graph before: the printed names and origin comments are
        the kernel's own."""
        v = self._vals.get(e.id)
        if v is not None:
            return v
        for x in toposort([e], skip=lambda n: n.id in self._vals):
            if x.op == STAND:
                raise ValueError(f"a jacobian stand-in ({x!r}) reached a kernel")
            args = tuple(self._vals[a.id] for a in x.args)
            self._vals[x.id] = K.Val(
                x.op,
                args,
                x.val,
                frozenset(x.level),
                len(self.nodes),
                _infer(x.op, x.val, x.level, args),
            )
            self.nodes.append(x)
        return self._vals[e.id]

    def node_of(self, v: K.Val) -> Expr:
        """The expression-graph node factor value `v` was lowered from (`val`). A value
        this kernel did not lower (a template value, another kernel's) is refused by
        name: its origin numbers another list or none."""
        o = v.origin
        if not (0 <= o < len(self.nodes) and self._vals.get(self.nodes[o].id) is v):
            raise KeyError(
                f"{self.name}: {v!r} (origin {o}) is no factor value this kernel"
                " lowered"
            )
        return self.nodes[o]

    def var(self, name: str, kind: str, ty: K.Ty = K.UNTYPED) -> K.Var:
        """The kernel's variable `name` (one per name: a rebinding layout variable stays
        one Var)."""
        v = self.vars.get(name)
        if v is None:
            v = self.vars[name] = K.Var(name, kind, ty)
        elif ty.dtype is not None and v.ty.dtype is None:
            v.ty = ty
        return v

    def ref(self, x, kind: str):
        """A field that is a name (-> its Var), a template value (kept) or a literal
        (kept: True / None / 0.0)."""
        if isinstance(x, str) and self._IDENT.match(x) and not keyword.iskeyword(x):
            return self.var(x, kind)
        return x

    # -------------------------------------------------------------------------- effects
    def timestamp(self, name: str) -> K.Timestamp:
        """`name` = the GPU's global nanosecond timer (an int64 scalar), the device
        helper it reads declared."""
        self.helpers.add("_globaltimer")
        return K.Timestamp(self.var(name, "let", K.Ty("i64", ())))

    def layout(self, stmt) -> K.Layout:
        """A statement of the layout (Def, Bump, Put, Comment)."""
        return K.Layout(stmt)

    def nest(self, header, body, opens_scope: bool = True) -> K.Block:
        """A nested block: `header` a typed `Loop` / `If`, `body` its effects
        (statements: `Layout`); names defined inside are
        not visible after it (`opens_scope`)."""
        return K.Block(
            "nest", header=header, body=_effects(body), opens_scope=opens_scope
        )

    def let(self, name: str, value: Expr) -> K.Let:
        """name = value (a value made available under a fixed name, e.g. for a later
        scope)."""
        return K.Let(self.var(name, "let"), self.val(value))

    def store(
        self, addr: K.Val, value: Expr, mask: str = "m", atomic: bool = False
    ) -> K.Store:
        """tl.store(addr, value, mask) of a value (`atomic`: added into a destination
        other views / programs add into, e.g. per_slot B_cam)."""
        return K.Store(K.lift(addr), self.val(value), self.ref(mask, "layout"), atomic)

    def accum(self, acc: str, value: Expr) -> K.Accum:
        """acc += value (acc declared by `zeros` in an enclosing block)."""
        return K.Accum(self.var(acc, "acc"), self.val(value))

    def zeros(
        self, name: str, shape: tuple = (K.sym("BLOCK"),), dtype: str = "f32"
    ) -> K.Zeros:
        """name = a zero tile of `shape` (a tuple of template values)."""
        shape = tuple(K.lift(d) for d in shape)
        return K.Zeros(self.var(name, "acc", K.Ty(dtype, shape)), shape, dtype)

    def _cols(self, cols) -> list:
        return [{c: self.val(x) for c, x in row.items()} for row in cols]

    def gram(
        self,
        name: str,
        cols: list,
        scale: Expr,
        mask: Expr,
        pad: int = 16,
        precision: str = "ieee",
        dtype: str = "f32",
    ) -> K.Gram:
        """name = sum_r dot(T_r^T, T_r), T_r[:, c] = where(mask, cols[r][c] * scale, 0)
        for c in the column map, a tile formed as the sum of `(gcol == c) * x` over its
        columns (`precision`: tl.dot's input precision, ieee (fp32 FMA) | tf32x3 --
        single-pass tf32 is refused when the module is admitted, `verify.admission`)."""
        return K.Gram(
            self.var(name, "tile", K.Ty(dtype)),
            self._cols(cols),
            self.val(scale),
            self.val(mask),
            pad,
            precision,
            dtype,
        )

    def gram_split(
        self,
        name: str,
        cols_a: list,
        cols_b: list,
        scale: Expr,
        mask: Expr,
        pad: int = 16,
        precision: str = "ieee",
        blocks: tuple = ("aa", "ab", "bb"),
    ) -> K.GramSplit:
        """The folded Gram as two column halves (name_aa, name_ab, name_bb; `blocks`:
        the ones formed): a column map wider than `pad`."""
        if not blocks or set(blocks) - {"aa", "ab", "bb"}:
            raise ValueError(
                f"gram_split blocks {blocks!r}: a non-empty subset of aa, ab, bb"
            )
        return K.GramSplit(
            self.var(name, "tile", K.Ty("f32")),
            self._cols(cols_a),
            self._cols(cols_b),
            self.val(scale),
            self.val(mask),
            pad,
            precision,
            tuple(b for b in ("aa", "ab", "bb") if b in blocks),
        )

    def tile_accum(self, dst: str, src: str, mask: Optional[K.Val]) -> K.TileAccum:
        """dst += where(mask, src, 0) (a CTA-owned tile; mask None: dst += src)."""
        return K.TileAccum(self.var(dst, "acc"), self.ref(src, "tile"), mask)

    def tile_atomic(
        self, ptr: str, offset: K.Val, src: str, mask: K.Val
    ) -> K.TileAtomic:
        """atomic_add(ptr + offset, src, mask)."""
        return K.TileAtomic(self.var(ptr, "param"), offset, self.ref(src, "tile"), mask)

    def tile_ordered(
        self, dst: str, offset: K.Val, src: str, mask: K.Val, ptr: str = "part_ptr"
    ) -> K.TileOrdered:
        """The program's partial of the shared destination `dst`, stored into its own
        slot of `ptr` + offset (a combine program sums each destination's partials in a
        fixed order)."""
        return K.TileOrdered(
            dst, offset, self.ref(src, "tile"), mask, self.var(ptr, "param")
        )

    def block_sum(
        self,
        ptr: K.Val,
        acc: str,
        scale: Optional[str] = None,
        dtype: str = "f64",
        ordered: bool = False,
        destination: K.ReductionDestination | None = None,
        reassociate: bool = False,
    ) -> K.BlockSum:
        """atomic_add(ptr, (sum over the block of acc) [* scale]): a per-program
        reduction. `ordered`: the same value stored at `ptr`, the program's own slot of
        a partials buffer (a fixed-order combine adds the slots). `reassociate` permits
        changing the sum within a proved range in the declared accumulator dtype."""
        return K.BlockSum(
            K.lift(ptr),
            self.var(acc, "acc"),
            self.ref(scale, "layout"),
            dtype,
            bool(ordered),
            destination=destination,
            reassociate=reassociate,
        )

    def ret(self, *names: str) -> K.Return:
        """return a, b, ... (a device function's results, by name)."""
        return K.Return(tuple(names))

    def barrier(self) -> K.Barrier:
        """tl.debug_barrier(): the program's global stores before it are visible to its
        threads after it."""
        return K.Barrier()

    def store_tile(self, addr, src: str, mask) -> K.TileStore:
        """tl.store(addr, src, mask) of a tile (a program-owned destination: no other
        writer)."""
        return K.TileStore(
            self.ref(addr, "layout"), self.ref(src, "tile"), self.ref(mask, "layout")
        )

    def load_tile(self, name: str, addr, mask=None, other: object = 0.0) -> K.TileLoad:
        """name = tl.load(addr, mask, other): a 1-D / 2-D tile of an array."""
        return K.TileLoad(
            self.var(name, "tile"),
            self.ref(addr, "layout"),
            self.ref(mask, "layout"),
            other,
        )

    def dot_accum(
        self,
        acc: str,
        a: str,
        b: str,
        prec: str | K.Literal = "PREC",
        trans: str = "b",
        *,
        order: str = "dot_then_add",
    ) -> K.DotAccum:
        """acc += a b^T (`trans` "b": `tl.dot(a, tl.trans(b))`) or a^T b (`trans` "a":
        `tl.dot(tl.trans(a), b)`, a Gram of row-major tiles) in the dot unit, `prec`
        its input precision."""
        if trans not in ("a", "b"):
            raise ValueError(f"dot_accum: trans is 'a' or 'b', not {trans!r}")
        return K.DotAccum(
            self.var(acc, "acc"),
            self.var(a, "tile"),
            self.var(b, "tile"),
            self.ref(prec, "param"),
            trans,
            order,
        )

    def row_sum(
        self,
        name: str,
        value: str,
        order: str = "layout",
        log: str = "LOGBN",
        axis: int = 1,
    ) -> K.RowSum:
        """name = the sum of a 2-D tile along `axis` (1: across columns), in `order`:
        layout (tl.sum: its bits follow num_warps) | tree (an explicit pairwise tree
        over 2^`log` columns / rows: order fixed by the program)."""
        if order not in ROW_ORDERS:
            raise ValueError(f"row_sum order {order!r}: one of {ROW_ORDERS}")
        if axis not in (0, 1):
            raise ValueError(f"row_sum axis {axis}: 0 or 1")
        if order == "tree":
            self.helpers.add(f"_tree_ax{axis}")
        return K.RowSum(
            self.var(name, "tile"),
            self.ref(value, "tile"),
            order,
            self.ref(log, "param"),
            axis,
        )

    def row_select(self, name: str, tile: str, index: str, row: str) -> K.RowSelect:
        """name = row `row` of `tile` (rows indexed by `index`): one nonzero term,
        exact."""
        return K.RowSelect(
            self.var(name, "tile"),
            self.var(tile, "tile"),
            self.var(index, "layout"),
            self.ref(row, "layout"),
        )

    # --------------------------------------------------------------------------- blocks
    def prologue(self, lines) -> K.Block:
        """The program's set-up (layout): program and lane indices, the per-program
        array offsets (index statements, wrapped as `Layout` effects), the accumulators
        (`zeros`); a nested block in it (a layout loop) holds statements and does not
        open a scope."""
        return K.Block(
            "prologue",
            name=(
                "prologue (layout): program and lane indices, the per-program array "
                "offsets"
            ),
            body=_effects(lines),
        )

    def section(self, name: str, body) -> K.Block:
        """A depth-0 block: runs once per program over its tile of lanes."""
        return K.Block("section", name=name, body=_effects(body))

    def loop(self, name: str, header, body, pre=()) -> K.Block:
        """The view loop (`header` a `Loop`; `pre`: layout statements at the top of each
        iteration)."""
        if not isinstance(header, K.Loop):
            raise TypeError(
                f"loop {name!r}: the header is a Loop, not {type(header).__name__}"
            )
        return K.Block(
            "loop",
            name=name,
            body=_effects(body),
            header=header,
            pre=[K.Layout(x) for x in pre],
        )

    def kernel(
        self,
        blocks,
        *,
        contract: Optional[K.Contract] = None,
        hoist_ops=("div", "sqrt", "rclamp"),
        hoist_uniform: bool = True,
        labels: Optional[dict] = None,
        params_from_reads: bool = False,
        do_not_specialize=(),
    ) -> K.KernelIR:
        """The kernel's kernel IR. contract: what it promises its launch (`Contract`:
        its outputs, mode switches and atomics; the verify pass checks it and refuses a
        kernel without one); hoist_ops: the lane ops computed once at depth 0 when a
        loop needs them ("*": every lane-only op); hoist_uniform: kernel-uniform loads /
        arithmetic in the prologue; labels: expression-graph node id -> what it is (the
        origin comments of the values this kernel lowered); params_from_reads: the
        signature is what the body reads (the
        vocabulary filtered, in its order). The kernel's variables and values are typed
        here from the declared parameter types (`KernelIR.types`, `infer_types`; the
        factor values from their inputs' bindings), and an implicit precision mixing is
        refused (`VerifyError`)."""
        ir = K.KernelIR(
            self.name,
            self.vocab,
            self.binds,
            list(blocks),
            hoist_ops=tuple(hoist_ops),
            hoist_uniform=hoist_uniform,
            labels={
                self._vals[n].origin: what
                for n, what in (labels or {}).items()
                if n in self._vals
            },
            params_from_reads=params_from_reads,
            do_not_specialize=tuple(do_not_specialize),
            keep_nan=self.keep_nan,
            helpers=self.helpers,
            param_types=self.param_types,
            contract=contract,
        )
        ir.types = K.infer_types(ir)
        # an input bound to a name a value defines (a let): once more
        if self._type_values(ir.types):
            self._type_values(K.infer_types(ir))
        ir.types = K.infer_types(ir)  # (the names the values define)
        return ir

    def _type_values(self, types: dict) -> bool:
        """Type the kernel's factor values from their inputs' bindings (a load: its
        pointer's element type; a variable: its type), in creation order (arguments
        first), and refuse an implicit precision mixing. True when a binding reads a
        name a factor value defines (re-infer)."""
        memo: dict = {}
        again = False
        for v in self._vals.values():
            if v.op == "in":
                b = self.binds.get(v.attrs)
                if b is None:
                    continue  # (materialize names the missing binding)
                if b.kind == "load":
                    dt = b.load_dtype or K.elem(K.type_of(b.addr, types, memo).dtype)
                elif b.kind == "var":
                    t = types.get(b.name)
                    again |= t is None
                    if t is not None:
                        v.ty = K.Ty(t.dtype, v.ty.shape, t.weak)
                        continue
                    dt = None
                else:
                    raise ValueError(f"input binding kind {b.kind!r}: load | var")
                v.ty = K.Ty(dt, v.ty.shape)
                continue
            if v.op not in ("cast", "texel") and not v.from_chart and _mixed(v.args):
                raise K.VerifyError(
                    f"{self.name}: implicit precision mixing in %{v.origin}={v.op}("
                    + ", ".join(f"{a.ty.dtype}" for a in v.args)
                    + ") (cast explicitly; the declared parameter types fix every "
                    "operand's)"
                )
            v.ty = _infer(v.op, v.attrs, v.level, v.args)
        return again


__all__ = [
    "KernelBuilder",
    "ROW_ORDERS",
    "Contract",
    "declare",
    # the template values and the layout's statements (kernel_ir), re-exported: the one
    # builder
    "Val",
    "lift",
    "sym",
    "syms",
    "const",
    "load",
    "arange",
    "bitcast",
    "fma",
    "lane_or",
    "lane_scan",
    "shl",
    "shr",
    "program_id",
    "paren",
    "eq",
    "ne",
    "where",
    "minimum",
    "rows",
    "cols",
    "Def",
    "Bump",
    "Put",
    "Comment",
    "Loop",
    "If",
]
