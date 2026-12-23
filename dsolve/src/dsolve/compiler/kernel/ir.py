# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The kernel IR: a kernel as data, between a kernel template and the Triton text.

A `KernelIR` holds its parameter vocabulary, its input bindings, and `Block`s of ordered
EFFECTS over `Val`s. Every decision about the text -- which values are computed where
(placement), when a value is computed (materialization, the CSE), which parameters the
body reads (the signature) -- is a pass that rewrites a KernelIR (`passes`); the printer
(`printer`) only prints.

Values: ONE typed value language, `Val` (op, arguments, `attrs`, type), of two origins.
    factor values     the factor math: one value per expression-graph node
                      (`dsolve.expr.Expr`), lowered by the builder
                      (`build.KernelBuilder.val`) and interned per kernel (the graph is
                      hash-consed, so structural equality is identity), with the loop
                      levels it varies with (`level`: lane / view / uniform) and its
                      origin (its number in the kernel, in the order the builder
                      lowered it, never its graph's numbering: the origin comments and
                      the printed temporary's name `e<origin>`, the kernel's own
                      whatever else its graph holds). The materialize pass computes each
                      once per scope, as a temporary.
    template values   the arithmetic the templates and the layout write (`origin`
                      TEMPLATE): addresses, index variables, lane masks, tile values.
                      Built with Python operators from `sym` / `const` leaves
                      (`R + e * 9 + 4`, through `build`), interned STRUCTURALLY (built
                      twice: the same object, so `is` and `==` are structural equality
                      and a value is a dict key), and printed INLINE where an effect
                      uses it, exactly as built (the printer: left-associative + and *,
                      parentheses only where the tree needs them, nothing folded while
                      printing -- the template chooses the text). `fold` is the
                      canonical form of an integer one (a polynomial, for equality and
                      the canonicalize pass); `atoms` names its leaves for the level
                      analysis (`levels`).
Types (`Ty`: dtype, shape, `weak`): scalars f32 | f64 | i32 | i64 | i1 | u32,
T / I (f32 or f64 / i32 or i64, fixed per launch: a kernel generic in them),
pointers `*<scalar>`, constexpr. Every parameter's type is DECLARED by its template
(`KernelBuilder(types=...)`, `declare`); everything else is inferred (`type_of`,
`infer_types` -> `KernelIR.types`): an op from its operands (promotion i1 < i32 < I <
i64 < f32 < T < f64; a load its pointer's element type), an input from its binding. A
literal is weak (it adopts its operand's precision), as is an integer or an indicator
made float by literals -- exact in either precision. A `Contract` is what a kernel
promises its launch; the verify pass checks it.

Statements of the layout over template values: `Def` (name = x), `Bump` (ptr += x),
`Put` (tl.store of a tile value), `Comment`; the control headers `Loop` and `If`. A
tuple of statements prints on one line joined by "; " (`line`).

Effects (ordered within a block): the template's statements (`Let`, `Store`, `Accum`,
`Gram`, ... with `Val` operands), the materialization's `Compute` (a value computed
under its name) and input loads (`LoadIn`), the layout's lines (`Layout`: a statement, a
tuple of them) and the device timer's read (`Timestamp`). Blocks: the
prologue, the hoisted section, the depth-0 sections, the view loops (`loop`) and the
nested blocks (`nest`).
"""

from __future__ import annotations

from math import prod
import weakref
from dataclasses import dataclass, field
from typing import Optional, Union


@dataclass(frozen=True)
class Ty:
    """A value's type (module docstring): dtype (None = not inferred), shape (() a
    scalar, a tuple of dims -- ints or the text of a size; None: not inferred), weak (a
    literal of the text: it adopts its operand's precision)."""

    dtype: Optional[str] = None
    shape: Optional[tuple] = ()
    weak: bool = False


UNTYPED = Ty()
# the scalar dtypes in promotion order: I is i32 or i64 and T is f32 or f64, fixed by
# the launch (a kernel generic in them), so i32 < I < i64 and f32 < T < f64 promote
# exactly. u32 is separate: it never implicitly promotes into float arithmetic.
SCALARS = ("i1", "u8", "i16", "i32", "I", "i64", "f16", "f32", "T", "f64", "u32")
INTS = frozenset(("i1", "u8", "i16", "i32", "I", "i64", "u32"))
FLOATS = frozenset(("f16", "f32", "T", "f64"))
DTYPE_NAMES = frozenset(SCALARS) | frozenset("*" + d for d in SCALARS) | {"constexpr"}


def is_ptr(d) -> bool:
    """A pointer dtype (`*<element>`)."""
    return d is not None and d[:1] == "*"


def elem(d) -> Optional[str]:
    """A pointer dtype's element type (None: not a pointer)."""
    return d[1:] if is_ptr(d) else None


class VerifyError(ValueError):
    """A kernel-IR program that breaks an invariant: the kernel would not compile, would
    read garbage, or would break its declared contract (`Contract`); raised by the
    builder (types) and the verify pass (`passes.verify`)."""


@dataclass(frozen=True)
class Contract:
    """What a kernel promises its launch (declared by the template that builds it; the
    verify pass checks the kernel against it, and a kernel without one is refused):
        outputs        the output pointers the launch form names: each is written (a
                       store or an atomic whose base pointer it is)
        constexpr      the mode switches: one the body reads is a `tl.constexpr`
                       parameter (Triton keys its cache on constexpr values; a switch
                       the specialization resolved while generating is not read)
        atomics        pointer -> ownership of every pointer the kernel adds into
                       atomically (an atomic into any other base pointer is refused):
                       `rounds` (float atomics in the hardware's order, rounding run to
                       run; a deterministic schedule builds the kernel with the ordered
                       ownership instead, which has no atomic: `compiler.reductions`),
                       `exact` (an accumulation whose order does not round: fp64 sums of
                       fp32 per-program partials, only while every partial sum is
                       representable, else they vary at the last ulp run to run.
                       Deterministic mode does not launch them atomically: its kernels
                       store each program's partial into its own slot --
                       `BlockSum.ordered`, no atomic -- and the launch sums the slots in
                       a fixed order),
                       `unordered` (the hardware's order, run to run)
        deterministic  a deterministic schedule may launch the kernel: then no atomic is
                       `unordered`
        split          the optional publication grid and per-CTA shared reservation.
                       Ordinary splits accumulate directly. OrderedSplit owns scratch
                       and its ticket instead."""

    outputs: tuple = ()
    constexpr: tuple = ()
    atomics: tuple = ()  # ((pointer, ownership), ...)
    deterministic: bool = True

    split: SplitGrid | None = None

    OWNERSHIP = ("rounds", "exact", "unordered")

    def __post_init__(self):
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "constexpr", tuple(self.constexpr))
        at = tuple(sorted(dict(self.atomics).items()))
        bad = [(p, o) for p, o in at if o not in self.OWNERSHIP]
        if bad:
            raise ValueError(f"atomic ownership {bad}: one of {self.OWNERSHIP}")
        object.__setattr__(self, "atomics", at)

    def owner(self, ptr: str) -> Optional[str]:
        return dict(self.atomics).get(ptr)


TEMPLATE = -1  # the origin of a template value: no expression-graph node


@dataclass(eq=False)
class Val:
    """One value (see the module docstring). Identity semantics: values are interned
    (factor values per kernel by their node, template values structurally), so `is` is
    structural equality. A template value supports the index arithmetic's operators (+
    - * / // % unary -, < <= >= as masks, & |, `.to(dtype)`) and has a structural,
    target-independent representation."""

    op: str
    args: tuple
    attrs: object
    level: frozenset
    # its number among the kernel's factor values (`KernelBuilder.val`; TEMPLATE: a
    # template value)
    origin: int
    ty: Ty = UNTYPED
    from_chart: bool = field(default=False, init=False)  # torch chart promotion

    def __hash__(self):
        return id(self)

    def __repr__(self):
        if self.origin == TEMPLATE:
            return f"{self.op}({', '.join(map(repr, self.args))})[{self.attrs!r}]"
        if self.op == "const":
            return repr(self.attrs)
        if self.op == "in":
            return str(self.attrs)
        return (
            f"%{self.origin}={self.op}("
            + ", ".join(
                repr(a) if a.op in ("const", "in") else f"%{a.origin}"
                for a in self.args
            )
            + ")"
        )

    def __str__(self):
        return repr(self)

    def __reduce_ex__(self, protocol):
        if self.origin == TEMPLATE:  # a copy / an unpickled value is the interned one
            return (mk, (self.op, self.args, self.attrs))
        return object.__reduce_ex__(self, protocol)

    def is_const(self, v=None) -> bool:
        return self.op == "const" and (v is None or self.attrs == v)

    @property
    def template(self) -> bool:
        return self.origin == TEMPLATE

    # the index arithmetic (template values; a factor value is built in the expression
    # graph, `Expr`)
    def __add__(self, o):
        return mk("add", (_tv(self), lift(o)))

    def __radd__(self, o):
        return mk("add", (lift(o), _tv(self)))

    def __sub__(self, o):
        return mk("sub", (_tv(self), lift(o)))

    def __rsub__(self, o):
        return mk("sub", (lift(o), _tv(self)))

    def __mul__(self, o):
        return mk("mul", (_tv(self), lift(o)))

    def __rmul__(self, o):
        return mk("mul", (lift(o), _tv(self)))

    def __truediv__(self, o):
        return mk("div", (_tv(self), lift(o)))

    def __rtruediv__(self, o):
        return mk("div", (lift(o), _tv(self)))

    def __floordiv__(self, o):
        return mk("floordiv", (_tv(self), lift(o)))

    def __mod__(self, o):
        return mk("mod", (_tv(self), lift(o)))

    def __neg__(self):
        return mk("neg", (_tv(self),))

    def __lt__(self, o):
        return mk("lt", (_tv(self), lift(o)))

    def __le__(self, o):
        return mk("le", (_tv(self), lift(o)))

    def __ge__(self, o):
        return mk("ge", (_tv(self), lift(o)))

    def __and__(self, o):
        return mk("and", (_tv(self), lift(o)))

    def __or__(self, o):
        return mk("or", (_tv(self), lift(o)))

    def to(self, dtype: str) -> "Val":
        """A cast to a logical scalar dtype (e.g. i64)."""
        return mk("cast", (_tv(self),), dtype)


# ---------------------------------------------------------------------- template values
COMPARISONS = frozenset(("lt", "le", "ge", "eq", "ne"))
TEMPLATE_OPS = (
    frozenset(("add", "sub", "mul", "div", "floordiv", "mod", "and", "or"))
    | COMPARISONS
    | {
        "const",
        "var",
        "neg",
        "load",
        "arange",
        "program_id",
        "num_programs",
        "cast",
        "paren",
        "where",
        "min",
        "bcast",
        "shl",
        "shr",
        "bitcast",
        "fma",
        "lane_scan",
        "lane_or",
    }
)
ARANGE = "<arange>"  # the atom of the lane range (levels: "lane")

_INTERN: "weakref.WeakValueDictionary" = weakref.WeakValueDictionary()


def _akey(attrs):
    # a float constant's key is its text: 1 and 1.0, 0.0 and -0.0 are different values
    # of the language (they print differently)
    return ("float", repr(attrs)) if isinstance(attrs, float) else attrs


def mk(op: str, args: tuple = (), attrs=None) -> Val:
    """The template value op(args)[attrs], interned (built twice: the same object).
    Arguments are template values."""
    if op not in TEMPLATE_OPS:
        raise ValueError(f"template op {op!r}: one of {sorted(TEMPLATE_OPS)}")
    args = tuple(args)
    _check_literals(op, args, [a.ty.dtype for a in args])
    # (an entry's value holds its arguments: ids stay valid)
    key = (op, tuple(id(a) for a in args), _akey(attrs))
    v = _INTERN.get(key)
    if v is None:
        leaf = op in ("const", "program_id", "num_programs")
        v = Val(
            op,
            args,
            attrs,
            frozenset(),
            TEMPLATE,
            Ty(
                _rule(op, [a.ty.dtype for a in args], attrs),
                () if leaf else None,
                op == "const",
            ),
        )
        _INTERN[key] = v
    return v


def _tv(x: Val) -> Val:
    if x.origin != TEMPLATE:
        raise TypeError(
            f"a factor value ({x!r}) in template arithmetic: factor math is built in "
            "the expression graph (Expr)"
        )
    return x


def lift(x) -> Val:
    """A template value from an int (or a float literal) or a template value (a str is
    refused: addresses are built, never spliced)."""
    if isinstance(x, Val):
        return _tv(x)
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(
            f"a template value from {x!r} ({type(x).__name__}): build it from sym() / "
            "ints"
        )
    return mk("const", (), x)


def sym(name: str) -> Val:
    """The program variable `name` (a parameter, a runtime scalar, a constexpr, or a
    variable a `Def` set)."""
    if not name.isidentifier():
        raise ValueError(f"symbol {name!r}: a Triton identifier")
    return mk("var", (), name)


def syms(names: str) -> tuple:
    """syms("a b c") -> (a, b, c)."""
    return tuple(sym(n) for n in names.split())


def const(v) -> Val:
    return lift(v)


def load(addr, mask=None, other=None) -> Val:
    """tl.load(addr[, mask=m][, other=o]): an element read from an array (an index from
    a work list, a tile value)."""
    args = (lift(addr),) + tuple(lift(x) for x in (mask, other) if x is not None)
    return mk("load", args, (mask is not None, other is not None))


def arange(lo, hi) -> Val:
    """tl.arange(lo, hi): the lane range (the only per-lane leaf)."""
    return mk("arange", (lift(lo), lift(hi)))


def program_id(axis: int = 0) -> Val:
    return mk("program_id", (), int(axis))


def num_programs(axis: int = 0) -> Val:
    """tl.num_programs(axis): the launch grid's extent along `axis`, at run time."""
    return mk("num_programs", (), int(axis))


def paren(x) -> Val:
    """(x): parentheses the text keeps where the tree alone would print none
    (`(KS * P * LDB) * s_g`)."""
    return mk("paren", (lift(x),))


def eq(a, b) -> Val:
    """The mask a == b (`==` on values is their identity: structural equality)."""
    return mk("eq", (lift(a), lift(b)))


def ne(a, b) -> Val:
    return mk("ne", (lift(a), lift(b)))


def where(cond, a, b) -> Val:
    """tl.where(cond, a, b)."""
    return mk("where", (lift(cond), lift(a), lift(b)))


def minimum(a, b) -> Val:
    """tl.minimum(a, b)."""
    return mk("min", (lift(a), lift(b)))


def shl(x, shift) -> Val:
    """u32 left shift; runtime counts lower modulo 32 (OPS in printer)."""
    return mk("shl", (lift(x), lift(shift)))


def shr(x, shift) -> Val:
    """Logical u32 right shift; runtime counts lower modulo 32."""
    return mk("shr", (lift(x), lift(shift)))


def bitcast(x, dtype) -> Val:
    """Reinterpret the bits; `.to(dtype)` instead converts the value."""
    return mk("bitcast", (lift(x),), dtype)


def fma(a, b, c) -> Val:
    """Binary32 multiply-add with one rounding, independent of fusion settings."""
    return mk("fma", tuple(lift(x) for x in (a, b, c)))


def lane_scan(x) -> Val:
    return mk("lane_scan", (lift(x),))


def lane_or(x) -> Val:
    return mk("lane_or", (lift(x),))


def rows(x) -> Val:
    """x[:, None]."""
    return mk("bcast", (lift(x),), "row")


def cols(x) -> Val:
    """x[None, :]."""
    return mk("bcast", (lift(x),), "col")


# ---- the analyses of a template value: the names it reads, its level atoms, its
# canonical integer form
def tnames(v: Val) -> frozenset:
    """Every variable a template value's text names (memoized: the pipeline asks for the
    same subtrees thousands of times)."""
    m = v.__dict__.get("_names")
    if m is None:
        m = (
            frozenset((v.attrs,))
            if v.op == "var"
            else frozenset().union(*(tnames(a) for a in v.args))
        )
        v._names = m
    return m


def atoms(v: Val) -> frozenset:
    """The leaves that set a template value's level: its variables, ARANGE for a lane
    range (its bounds are uniform), a table load's address and mask (not its fill
    value); a program id is program-level."""
    m = v.__dict__.get("_atoms")
    if m is None:
        if v.op == "var":
            m = frozenset((v.attrs,))
        elif v.op == "arange":
            m = frozenset((ARANGE,))
        elif v.op == "load":
            m = atoms(v.args[0]) | (atoms(v.args[1]) if v.attrs[0] else frozenset())
        else:
            m = frozenset().union(*(atoms(a) for a in v.args))
        v._atoms = m
    return m


# monomial (a sorted tuple of atom keys) -> coefficient; () is the constant term
Poly = dict


def _padd(a: Poly, b: Poly, sign: int = 1) -> Poly:
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, 0) + sign * c
    return {m: c for m, c in out.items() if c}


def _pmul(a: Poly, b: Poly) -> Poly:
    out: dict = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            m = tuple(sorted(ma + mb))
            out[m] = out.get(m, 0) + ca * cb
    return {m: c for m, c in out.items() if c}


def fold(v) -> Poly:
    """The canonical form of an integer template value (a polynomial over its atoms; a
    table load, a floor division, a lane range, a program id are opaque atoms):
    `(v + 1) * PN` and `v * PN + PN` fold to the same value."""
    v = lift(v)
    op, a = v.op, v.args
    if op == "const":
        return {(): v.attrs} if v.attrs else {}
    if op == "var":
        return {(v.attrs,): 1}
    if op == "add":
        return _padd(fold(a[0]), fold(a[1]))
    if op == "sub":
        return _padd(fold(a[0]), fold(a[1]), -1)
    if op == "mul":
        return _pmul(fold(a[0]), fold(a[1]))
    if op == "load":
        return {
            (
                "load["
                + ",".join(
                    f"{c}*{'*'.join(m) or '1'}" for m, c in sorted(fold(a[0]).items())
                )
                + "]",
            ): 1
        }
    if op in ("floordiv", "mod"):
        return {(repr((op, tuple(tuple(sorted(fold(x).items())) for x in a))),): 1}
    if op == "arange":
        return {(repr((op, tuple(tuple(sorted(fold(x).items())) for x in a))),): 1}
    if op in ("program_id", "num_programs"):
        return {(f"{op}[{v.attrs}]",): 1}
    if op in ("cast", "paren"):
        return fold(a[0])
    raise NotImplementedError(f"{op}: not an integer index (no canonical form)")


# ---- types: what a template value's op fixes from its operands' types
_RANK = {d: k for k, d in enumerate(SCALARS)}


def _common(dts) -> Optional[str]:
    """The promoted dtype of arithmetic operands (`SCALARS`' order; a pointer offset by
    integers stays that pointer; a constexpr operand adopts the others' type); None if
    any is unknown or the combination is not arithmetic."""
    if not dts or any(d is None for d in dts):
        return None
    if "constexpr" in dts:
        rest = [d for d in dts if d != "constexpr"]
        if not rest:
            return "constexpr"
        dts = rest
    ptrs = [d for d in dts if is_ptr(d)]
    if ptrs:
        return (
            ptrs[0]
            if len(ptrs) == 1 and all(is_ptr(d) or d in INTS for d in dts)
            else None
        )
    if "u32" in dts:
        if any(d in FLOATS for d in dts):
            raise VerifyError("u32 cannot promote to float: cast explicitly")
        return "i64" if "i64" in dts else "u32" if all(d in INTS for d in dts) else None
    if any(d not in _RANK for d in dts):
        return None
    return max(dts, key=_RANK.__getitem__)


def _float_of(c: Optional[str]) -> Optional[str]:
    """The float a math function of `c` returns (an integer operand: fp32)."""
    if c == "u32":
        raise VerifyError("u32 cannot promote to float: cast explicitly")
    return (
        None
        if c is None
        else c
        if c in FLOATS
        else "f32"
        if c in INTS - {"u32"} or c == "constexpr"
        else None
    )


def _check_literals(op, args, dts):
    if op not in COMPARISONS and op not in ("shl", "shr"):
        return

    def literal(v):
        if v.op in ("cast", "paren"):
            return literal(v.args[0])
        if v.op == "neg":
            x = literal(v.args[0])
            return None if x is None else -x
        if v.op in ("add", "sub", "mul"):
            a, b = map(literal, v.args)
            if a is not None and b is not None:
                return a + b if v.op == "add" else a - b if v.op == "sub" else a * b
        return v.attrs if v.op == "const" else None

    if op in ("shl", "shr"):
        count = literal(args[1])
        if count is not None and not 0 <= count < 32:
            raise VerifyError(f"{op}: constant shift count must be in [0,31]")
    if op in COMPARISONS and "u32" in dts:
        if any(
            d in ("i32", "i64", "I") and literal(v) is None for v, d in zip(args, dts)
        ):
            raise VerifyError(
                "u32 comparison against a signed variable: cast explicitly"
            )
        if any((x := literal(v)) is not None and x < 0 for v in args):
            raise VerifyError(
                "u32 comparison against a negative literal: cast explicitly"
            )


def _rule(op: str, dts: list, attrs) -> Optional[str]:
    """A template value's dtype from its op, its operands' dtypes `dts` (None: unknown)
    and its attrs."""
    if op == "const":
        if isinstance(attrs, float):
            # a Python float literal: weak, it adopts its operand's (literal_precision)
            return "f32"
        return "i32" if -(2**31) <= attrs < 2**31 else "i64"
    if op in ("program_id", "num_programs", "arange"):
        return "i32"
    if op == "cast":
        return attrs if attrs in SCALARS else None
    if op in ("shl", "shr", "bitcast", "fma", "lane_scan", "lane_or"):
        expected = {
            "shl": ({"u32"}, {"i1", "i32", "u32", "constexpr"}),
            "shr": ({"u32"}, {"i1", "i32", "u32", "constexpr"}),
            "bitcast": (
                {"f32"} if attrs == "u32" else {"u32"} if attrs == "f32" else set(),
            ),
            "fma": ({"f32"},) * 3,
            "lane_scan": ({"i32"},),
            "lane_or": ({"u32"},),
        }[op]
        if (
            len(dts) != len(expected)
            or any(
                d is not None and d not in allowed for d, allowed in zip(dts, expected)
            )
            or not all(expected)
        ):
            raise VerifyError(f"{op}: invalid operand types {dts}, target {attrs}")
        return (
            attrs
            if op == "bitcast"
            else {"fma": "f32", "lane_scan": "i32"}.get(op, "u32")
        )
    if op in COMPARISONS:
        if "u32" in dts:
            _common(dts)  # comparison must not implicitly convert u32 to float
        return "i1"
    if op in ("and", "or"):
        return (
            "i1"
            if dts == ["i1", "i1"]
            else (_common(dts) if not any(map(is_ptr, dts)) else None)
        )
    if op in ("add", "sub"):
        return _common(dts)
    if op in ("paren", "bcast"):  # parentheses / a broadcast: the operand's
        return dts[0]
    if op in ("mul", "floordiv", "mod", "min", "neg"):
        return None if any(map(is_ptr, dts)) else _common(dts)
    if op == "where":  # (a select between addresses: their common pointer)
        return dts[1] if is_ptr(dts[1]) and dts[1] == dts[2] else _common(dts[1:])
    if op == "div":
        c = None if any(map(is_ptr, dts)) else _common(dts)
        return _float_of(c)  # integer true division: fp32
    return None  # var (per kernel), load (its pointer's element type)


def bshape(shapes) -> Optional[tuple]:
    """The broadcast of operand shapes (right-aligned; a dim 1 stretches); None when one
    is unknown or two dims are not provably equal."""
    if any(s is None for s in shapes):
        return None
    n = max((len(s) for s in shapes), default=0)
    out = []
    for k in range(n):
        dims = {s[len(s) - n + k] for s in shapes if len(s) - n + k >= 0} - {1}
        if len(dims) > 1:
            return None
        out.append(dims.pop() if dims else 1)
    return tuple(out)


def _shape_rule(v: Val, shapes: list) -> Optional[tuple]:
    """A template value's shape from its op and its operands' shapes (a lane range (n,),
    a broadcast row / column (n, 1) / (1, n), a reduction drops its axis, everything
    else broadcasts its operands)."""
    op = v.op
    if op == "arange":
        lo, hi = v.args
        return (_dim(hi if lo.is_const(0) else hi - lo),)
    if op in ("lane_scan", "lane_or"):
        if shapes[0] is not None and shapes[0] != (32,):
            raise VerifyError(f"{op}: requires the 32-lane axis, got {shapes[0]}")
        return () if op == "lane_or" else shapes[0]
    if op == "bcast":
        s = shapes[0]
        return (
            None
            if s is None or len(s) != 1
            else (s + (1,) if v.attrs == "row" else (1,) + s)
        )
    return bshape(shapes)


def type_of(v: Val, types: dict, memo: Optional[dict] = None) -> Ty:
    """A value's type in its kernel: a factor value's own; a template value's from its
    kernel's variable types (`KernelIR.types`: name -> Ty), its op and its operands (a
    load: its pointer's element type)."""
    if v.origin != TEMPLATE:
        return v.ty
    memo = {} if memo is None else memo
    hit = memo.get(id(v))
    if hit is not None:
        return hit
    if v.op == "var":
        t = types.get(v.attrs, UNTYPED)
    elif not v.args:
        t = v.ty
    else:
        ats = [type_of(a, types, memo) for a in v.args]
        if v.op == "load":
            # (the fill adopts the element type)
            t = Ty(elem(ats[0].dtype), bshape([a.shape for a in ats[:2]]))
        else:
            _check_literals(v.op, v.args, [a.dtype for a in ats])
            d = _rule(v.op, [a.dtype for a in ats], v.attrs)
            # an integer made float by a literal (`V * 1.0`) is weak too: exact in
            # either precision (below 2^24)
            weak = (
                v.op in ("add", "sub", "mul")
                and d == "f32"
                and any(a.weak for a in ats)
                and all(
                    a.dtype in INTS or a.dtype == "constexpr" or a.weak for a in ats
                )
            )
            t = Ty(d, _shape_rule(v, [a.shape for a in ats]), weak)
    memo[id(v)] = t
    return t


def pointer_base(v: Val, types: dict, memo: Optional[dict] = None) -> Optional[str]:
    """The variable an address (a template value) offsets: the one pointer-typed
    variable among its additive operands (through parentheses and broadcasts), or None
    when there is none or more than one."""
    memo = {} if memo is None else memo
    if v.op == "var":
        return v.attrs if is_ptr(types.get(v.attrs, UNTYPED).dtype) else None
    if v.op in ("paren", "bcast"):
        return pointer_base(v.args[0], types, memo)
    if v.op == "where":  # a select between addresses of ONE array
        a, b = (pointer_base(x, types, memo) for x in v.args[1:])
        return a if a == b else None
    if v.op in ("add", "sub"):
        bases = [
            b for b in (pointer_base(a, types, memo) for a in v.args) if b is not None
        ]
        return bases[0] if len(bases) == 1 else None
    return None


# --------------------------------------------------------------------------- statements
@dataclass(frozen=True)
class Def:
    """name = value (a variable the layout defines)."""

    name: str
    value: Val

    def __post_init__(self):
        if not self.name.isidentifier():
            raise ValueError(f"Def {self.name!r}: an identifier")
        object.__setattr__(self, "value", lift(self.value))


@dataclass(frozen=True)
class Bump:
    """ptr += by (a pointer moved to the program's segment of its array)."""

    ptr: str
    by: Val

    def __post_init__(self):
        object.__setattr__(self, "by", lift(self.by))


@dataclass(frozen=True)
class Put:
    """tl.store(addr, value[, mask=mask]) of a tile value."""

    addr: Val
    value: Val
    mask: Optional[Val] = None

    def __post_init__(self):
        object.__setattr__(self, "addr", lift(self.addr))
        object.__setattr__(self, "value", lift(self.value))
        if self.mask is not None:
            object.__setattr__(self, "mask", lift(self.mask))


@dataclass(frozen=True)
class Comment:
    """# text (a line the layout explains itself with)."""

    text_: str


@dataclass(frozen=True)
class Loop:
    """for var in range(n): a view loop's or a layout loop's header;
    `range(lo, n[, step])` with a start, `tl.static_range(n)` unrolled (`static`)."""

    var: str
    n: Val
    lo: Optional[Val] = None
    step: Optional[Val] = None
    static: bool = False

    def __post_init__(self):
        object.__setattr__(self, "n", lift(self.n))
        for f in ("lo", "step"):
            if getattr(self, f) is not None:
                object.__setattr__(self, f, lift(getattr(self, f)))


@dataclass(frozen=True)
class If:
    """A guarded branch's header: `if cond:` / `elif cond:` / `else:` (cond None)."""

    cond: Optional[Val]
    kind: str = "if"  # if | elif | else

    def __post_init__(self):
        if self.cond is not None:
            object.__setattr__(self, "cond", lift(self.cond))


STATEMENTS = (Def, Bump, Put, Comment)


def levels(stmts, loop_vars=()) -> dict:
    """name -> the set of levels its value varies over ("lane": a function of the lane
    range; "view": of a loop variable), propagated through `stmts` (Defs in order; a
    Bump moves a pointer by a program-level offset, so it adds the offset's levels to
    the pointer). Names no statement defines are program-level (arguments, runtime
    scalars, per-source table entries read before the statements)."""
    lv: dict = {ARANGE: {"lane"}, **{v: {"view"} for v in loop_vars}}
    for s in stmts:
        if isinstance(s, Def):
            lv[s.name] = set().union(*(lv.get(a, set()) for a in atoms(s.value)))
        elif isinstance(s, Bump):
            lv[s.ptr] = lv.get(s.ptr, set()) | set().union(
                *(lv.get(a, set()) for a in atoms(s.by))
            )
    return lv


# -------------------------------------------------------------------------------- names
@dataclass(eq=False)
class Var:
    """A named program variable: a kernel parameter, a layout variable (index / mask /
    pointer), an accumulator, a tile, a let. Prints as its name (an effect's f-string is
    unchanged when a name becomes a Var). `kind`: param | layout | acc | tile | let |
    out; `ty`: its type where known."""

    name: str
    kind: str
    ty: Ty = UNTYPED

    def __str__(self):
        return self.name

    def __format__(self, spec):
        return format(self.name, spec)

    def __repr__(self):
        return self.name


def vocab_type(name: str, ann, declared: Optional[dict] = None) -> Ty:
    """A vocabulary parameter's type: a constexpr by its annotation, any other as its
    template declares it (`declared`: name -> dtype; a pointer `*<element>`, a runtime
    scalar its scalar dtype); undeclared: unknown."""
    if ann == "constexpr":
        return Ty("constexpr")
    d = (declared or {}).get(name)
    return Ty(d, ()) if d is not None else UNTYPED


def declare(text: str) -> dict:
    """Parameter types from a compact declaration: clauses `names: dtype` separated by
    `|`, e.g. `declare("val_ptr save_ptr: *T | idx_ptr: *I | N STRIDE: i32")` (dtypes:
    `DTYPE_NAMES`)."""
    out: dict = {}
    for grp in text.split("|"):
        grp = grp.strip()
        if not grp:
            continue
        names, sep, dt = grp.rpartition(":")
        dt = dt.strip()
        if not sep or dt not in DTYPE_NAMES or dt == "constexpr":
            raise ValueError(
                f"type declaration {grp!r}: `names: dtype`, a dtype of "
                f"{sorted(DTYPE_NAMES - {'constexpr'})}"
            )
        for n in names.split():
            if not n.isidentifier() or n in out:
                raise ValueError(
                    f"type declaration: {n!r} not an identifier or declared twice"
                )
            out[n] = dt
    return out


def names(x, ir=None) -> set:
    """The variable names an operand reads: a Var its name, a template value its
    variables, a string its variable name, a factor value its printed name (an
    input bound to a program variable: that variable's)."""
    if x is None or isinstance(x, (bool, int, float)):
        return set()
    if isinstance(x, Var):
        return {x.name}
    if isinstance(x, Val):
        if x.origin == TEMPLATE:
            return set(tnames(x))
        if x.op == "const":
            return set()
        if x.op == "in":
            b = ir.binds[x.attrs]
            return {b.name} if b.kind != "load" else {f"i_{x.attrs}"}
        return {f"e{x.origin}"}
    if isinstance(x, Literal):
        return set()
    if isinstance(x, str) and x.isidentifier():
        return set() if x in ("True", "False", "None") else {x}
    if isinstance(x, (tuple, list)):
        out = set()
        for y in x:
            out |= names(y, ir)
        return out
    if isinstance(x, dict):
        return names(list(x.values()), ir)
    raise TypeError(f"names of {type(x).__name__}")


@dataclass(frozen=True)
class Literal:
    """A literal string value (e.g. a dot's precision), never a source fragment."""

    value: str


# ----------------------------------------------------------------------------- bindings
@dataclass(frozen=True)
class InBind:
    """How an input value is defined: `load` through an address (`addr` a template
    value, `mask` / `other` / `eviction` its tl.load options), or `var` a name the
    program defines (an accumulator, the lane mask, a scalar argument). A load with
    `load_dtype` converts its element to that dtype at the read."""

    kind: str
    name: Optional[str] = None
    addr: Optional[Val] = None
    mask: Optional[str] = None
    other: object = 0.0
    late: bool = False
    eviction: Optional[str] = None
    load_dtype: Optional[str] = None
    table: Optional[Val] = None
    prefetch: Optional[str] = None
    guard: Optional[str] = None
    native: bool = False  # storage fixed by the field, independent of load_dtype

    @staticmethod
    def load(
        addr: Val,
        mask: Optional[str] = None,
        other: object = 0.0,
        eviction: Optional[str] = None,
    ) -> "InBind":
        if eviction not in (None, "evict_first", "evict_last"):
            raise ValueError(f"eviction {eviction!r}: evict_first | evict_last")
        return InBind(
            "load", addr=lift(addr), mask=mask, other=other, eviction=eviction
        )

    @staticmethod
    def var(name: str, late: bool = False) -> "InBind":
        return InBind("var", name=name, late=late)


# ------------------------------------------------------------------------------ effects
def layout_rw(item) -> tuple:
    """(reads, defines) of one layout line: a statement, a tuple of them (in order), or
    a typed control header."""
    if isinstance(item, tuple):
        r, d = set(), set()
        for x in item:
            rx, dx = layout_rw(x)
            r |= rx
            d |= dx
        return r, d
    if isinstance(item, Def):
        return names(item.value), {item.name}
    if isinstance(item, Bump):
        return {item.ptr} | names(item.by), {item.ptr}
    if isinstance(item, Put):
        return names(item.addr) | names(item.value) | names(item.mask), set()
    if isinstance(item, Comment):
        return set(), set()
    if isinstance(item, Loop):
        return names(item.n) | names(item.lo) | names(item.step), {item.var}
    if isinstance(item, If):
        return names(item.cond), set()
    raise TypeError(f"layout line {type(item).__name__}")


def layout_bumps(item) -> Optional[str]:
    """The name a layout line starts incrementing (`p += ...`, `name += ...`), or
    None."""
    first = item[0] if isinstance(item, tuple) and item else item
    if isinstance(first, Bump):
        return first.ptr
    return None


class Effect:
    """An ordered effect. `vals()`: the values it reads (materialized before it);
    `rw(ir)`: the variable names it reads and defines (the signature, the verifier)."""

    # Exact classes: inheriting an effect never silently grants its semantics.
    registry: set[type] = set()
    atomic_lowerings: tuple = ()

    @classmethod
    def register(cls, effect):
        """Declare an effect understood by the IR analyses, independent of lowering."""
        cls.registry.add(effect)
        return effect

    def vals(self) -> list:
        return []

    def rw(self, ir) -> tuple:
        return set(), set()


@dataclass(frozen=True)
class AtomicPointer:
    """A shared atomic lowering's pointer field, registered before any rendering.

    Bind sites on the effect class. Verification checks the field's actual pointer
    against the effect's declarations; the printer uses that same checked pointer.
    """

    field: str

    def __set_name__(self, owner, name):
        owner.atomic_lowerings = (*owner.atomic_lowerings, self)

    def pointer(self, effect):
        if self not in effect.atomic_lowerings:
            raise VerifyError(
                "atomic lowering: bind its pointer site on the effect class"
            )
        ptr = getattr(effect, self.field)
        if isinstance(effect, Primitive) and ptr not in effect.atomic_destinations():
            raise VerifyError(
                f"undeclared atomic destination: {ptr} ({type(effect).__name__})"
            )
        return ptr


@Effect.register
@dataclass(eq=False)
class Compute(Effect):  # name = <op>(args)   (a value materialized at this point)
    val: Val
    name: str

    def rw(self, ir):
        reads = set()
        # (names() per argument, inlined: the pipeline's hottest call)
        for a in self.val.args:
            if a.op == "const":
                continue
            if a.op == "in":
                b = ir.binds[a.attrs]
                reads.add(b.name if b.kind != "load" else f"i_{a.attrs}")
            else:
                reads.add(f"e{a.origin}")
        return reads, {self.name}


@Effect.register
@dataclass(eq=False)
class LoadIn(Effect):  # i_<name> = tl.load(addr, mask, other, eviction)
    val: Val
    name: str
    bind: InBind

    def rw(self, ir):
        if self.bind.prefetch is not None:
            return {self.bind.prefetch}, {self.name}
        if self.bind.table is not None:
            return names(self.bind.table), {self.name}
        return names(self.bind.addr) | names(self.bind.mask) | names(
            self.bind.guard
        ) | names(self.bind.other), {self.name}


@Effect.register
@dataclass(eq=False)
class Layout(Effect):
    """One layout line: a statement (`Def`, `Bump`, `Put`, `Comment`), a tuple of them
    (one line), or a typed control header."""

    item: object

    def rw(self, ir):
        return layout_rw(self.item)


@Effect.register
@dataclass(eq=False)
class Timestamp(Effect):
    """`name = _globaltimer()`: the GPU's global nanosecond timer into the int64 scalar
    `name` (the device helper `printer.HELPERS["_globaltimer"]`, declared by
    `KernelBuilder.timestamp`); ordered, never removed."""

    name: Var

    def rw(self, ir):
        return {"_globaltimer"}, {self.name.name}


@Effect.register
@dataclass(eq=False)
class Let(Effect):
    name: Var
    value: Val

    def vals(self):
        return [self.value]

    def rw(self, ir):
        return names(self.value, ir), {self.name.name}


@Effect.register
@dataclass(eq=False)
class Store(Effect):
    addr: Val
    value: Val
    mask: Var
    atomic: bool

    def vals(self):
        return [self.value]

    def rw(self, ir):
        return names(self.addr) | names(self.value, ir) | names(self.mask), set()


@Effect.register
@dataclass(eq=False)
class Accum(Effect):
    acc: Var
    value: Val

    def vals(self):
        return [self.value]

    def rw(self, ir):
        return {self.acc.name} | names(self.value, ir), {self.acc.name}


@Effect.register
@dataclass(eq=False)
class Zeros(Effect):
    name: Var
    shape: tuple
    dtype: str

    def rw(self, ir):
        return names(self.shape), {self.name.name}


@Effect.register
@dataclass(eq=False)
class Gram(Effect):
    name: Var
    cols: list  # per residual row: {column: Val}
    scale: Val
    mask: Val
    pad: int
    precision: str
    arithmetic: str = "f32"

    symmetric_split: bool = False

    def packed_columns(self):
        """Ordered logical columns of the FP32 split self-product. The caller
        still sums fresh per-channel fragments before adding the point tile."""
        if not self.symmetric_split or (self.precision, self.arithmetic, self.pad) != (
            "tf32x3",
            "f32",
            16,
        ):
            return ()
        return tuple(sorted(set().union(*(row.keys() for row in self.cols))))

    def vals(self):
        return [self.scale, self.mask] + [x for row in self.cols for x in row.values()]

    # (the tiles select their columns by the layout's `gcol`: the printer's)
    def rw(self, ir):
        return (
            names(self.vals(), ir) | {"gcol"},
            {self.name.name}
            | {f"{self.name.name}_t{r}" for r in range(len(self.cols))},
        )


@Effect.register
@dataclass(eq=False)
class CongruenceRecover(Effect):
    """One view's direct Gram `name` in full from its basis Gram `src` (a `Gram`
    over the basis columns): T^T src T, T selecting each basis column and carrying
    each `latent` column as the `coefficient` (rows by `sources` column, columns by
    latent column; the integer 0 a structural zero) of the source columns: the
    certified relation's A (`plan.relation`, its digest `relation`). FP64 coefficient
    and intermediates (the last `fp32` passes in fp32), narrowed once to the fp32 tile.
    A range-final consumer: the printer forms it where the range publishes its direct
    Gram, after the range's last point, Schur and cost use. Its operands `inputs` are
    bound once per view, the coefficient's entries over their names, and so are the
    `premise`'s values (what the relation's proof needs zero: under its `guard`, a view
    off it, or whose basis Gram cancels in the congruence past `tolerance`, is
    refused, recorded in the int32 `refused`)."""

    name: Var
    src: Var
    latent: tuple
    sources: tuple
    coefficient: tuple
    inputs: tuple  # ((name, Val), ...): the coefficient's operands, read per view
    relation: str
    premise: tuple = ()
    tolerance: int = 4096  # (`schur.recover_tolerance`)
    refused: str = ""  # (the port its refusals set, `schur.RECOVER_REFUSED`)
    guard: bool = False  # (`schur.recover_guard`: off, no view is refused)
    fp32: int = 0  # (`schur.recover_fp32`: its passes in fp32, from the last)

    def vals(self):
        return []  # (printed whole by the placed walk, never materialized apart)

    def rw(self, ir):
        own = {n for n, _ in self.inputs}
        operands = [v for _, v in self.inputs] + [
            c
            for row in (*self.coefficient, self.premise)
            for c in row
            if isinstance(c, Val)
        ]
        flag = {self.refused} - {""}  # (an int32 the guard's atomic ORs, as WindowAll)
        return (names(operands, ir) - own) | {self.src.name} | flag, {self.name.name}


@Effect.register
@dataclass(eq=False)
class GramSplit(Effect):
    name: Var
    cols_a: list
    cols_b: list
    scale: Val
    mask: Val
    pad: int
    precision: str
    # the blocks formed (a template that never reads B^T B leaves out "bb")
    blocks: tuple = ("aa", "ab", "bb")
    # the column range its tiles select by: `pad` wide (an owner fold's halves of a
    # wider tile, `fold.split_tile`: a range of their own)
    columns: str = "gcol"
    # each residual row's products formed before the next row's tiles are built: the
    # same sums in the same order, two operand tiles live at a time in place of four
    by_row: bool = False

    def vals(self):
        return [self.scale, self.mask] + [
            x for row in self.cols_a + self.cols_b for x in row.values()
        ]

    def rw(self, ir):
        n = self.name.name
        tiles = {f"{n}_{ab}{r}" for r in range(len(self.cols_a)) for ab in "ab"}
        return names(self.vals(), ir) | {self.columns}, tiles | {
            f"{n}_{b}" for b in self.blocks
        }


@dataclass(frozen=True)
class ColumnRoute:
    """A proved single writer of a (column, point) in the CTA's cross row."""

    term: str
    position: Val
    start: int
    width: int
    dtype: str


@Effect.register
@dataclass(eq=False)
class TileAccum(Effect):
    dst: Var
    src: Union[Var, Val]
    mask: Optional[Val]
    column: Optional[ColumnRoute] = None

    def rw(self, ir):
        return {self.dst.name} | names(self.src) | names(self.mask), {self.dst.name}


@Effect.register
@dataclass(eq=False)
class TileAtomic(Effect):
    atomic = AtomicPointer("ptr")

    ptr: Var
    offset: Val
    src: Union[Var, Val]
    mask: Val

    def rw(self, ir):
        return {self.ptr.name} | names(self.offset) | names(self.src) | names(
            self.mask
        ), set()


@Effect.register
@dataclass(eq=False)
class TileOrdered(Effect):
    dst: str  # the destination's name (the trace: no variable of the kernel)
    offset: Val
    src: Union[Var, Val]
    mask: Val
    ptr: Var

    def rw(self, ir):
        return {self.ptr.name} | names(self.offset) | names(self.src) | names(
            self.mask
        ), set()


@dataclass(frozen=True)
class ReductionDestination:
    """A contribution's initialized sink and requested range publication."""

    owner: Val
    scope: str
    dtype: str
    initialized: str


@Effect.register
@dataclass(eq=False)
class BlockSum(Effect):
    ptr: Val
    acc: Var
    scale: Optional[Var]
    dtype: str
    # the program's partial stored at `ptr` (its own slot), not added atomically: a
    # combine sums the slots in a fixed order (deterministic mode's ordered sums)
    ordered: bool = False
    split_slot: Val | None = None
    split_guard: str | None = None
    destination: ReductionDestination | None = None
    range_ptr: Val | None = None
    range_mask: Val | None = None
    range_acc: str | None = None
    range_add: bool = True
    # Reassociation is independent of the order between published slots.
    reassociate: bool = False

    @property
    def lane_partial(self):
        return self.reassociate and (
            self.range_ptr is not None or self.split_slot is not None
        )

    def rw(self, ir):
        return names((self.ptr, self.split_slot, self.range_ptr, self.range_mask)) | {
            self.acc.name
        } | names(self.scale), set()


@Effect.register
@dataclass(eq=False)
class Return(Effect):
    names: tuple

    def rw(self, ir):
        return names(self.names), set()


@Effect.register
@dataclass(eq=False)
class Barrier(Effect):
    """tl.debug_barrier(): the CTA's threads meet; a program's global writes before it
    are visible to its threads after it (an elimination, between its two passes)."""

    scope: str = "cta"
    regions: tuple = ()

    def independent(self, reads=(), writes=()):
        """Whether accesses to half-open shared byte ranges can precede this wait.
        Empty metadata is the full rendezvous, never a motion permission.
        """
        return (
            bool(self.regions)
            and self.scope == "cta"
            and all(lo < hi for lo, hi in self.regions)
            and all(
                end <= lo or start >= hi
                for lo, hi in self.regions
                for start, end in (*reads, *writes)
            )
        )


@Effect.register
@dataclass(eq=False)
class TileLoad(Effect):
    name: Var
    addr: object  # a template value (or a literal)
    mask: object
    other: object

    def rw(self, ir):
        return names(self.addr) | names(self.mask) | names(self.other), {self.name.name}


@Effect.register
@dataclass(eq=False)
class TileStore(Effect):
    addr: object
    src: Union[Var, Val]
    mask: object

    def rw(self, ir):
        return names(self.addr) | names(self.src) | names(self.mask), set()


@Effect.register
@dataclass(eq=False)
class DotAccum(Effect):
    acc: Var
    a: Var
    b: Var
    prec: object  # a constexpr parameter's Var, or a literal ('"ieee"')
    trans: str  # the transposed operand: "b" (acc += a b^T) or "a" (acc += a^T b)

    # Round the dot before adding, or seed its accumulator with the previous tile.
    order: str = "dot_then_add"

    def rw(self, ir):
        return {self.acc.name, self.a.name, self.b.name} | names(self.prec), {
            self.acc.name
        }

    def check(self, ir, placed):
        if self.order not in ("dot_then_add", "seeded"):
            return [f"dot order: unsupported accumulation {self.order!r}"]
        if self.trans not in ("a", "b"):
            return ["dot layout: expected transposed operand a or b"]
        left, right = placed.get(self.a.name), placed.get(self.b.name)
        if left or right:
            ta, tb, acc = (
                ir.types.get(v.name, UNTYPED) for v in (self.a, self.b, self.acc)
            )
            if ta.dtype != "f32" or tb.dtype != "f32" or acc.dtype != "f32":
                return ["dot layout: placed dots require FP32 operands and accumulator"]
            a, b = ta.shape, tb.shape
            k = 0 if self.trans == "a" else 1
            if not (
                a
                and b
                and len(a) == len(b) == 2
                and a[k] == b[k]
                and acc.shape == (a[1 - k], b[1 - k])
            ):
                return ["dot layout: incompatible tile or accumulator shape"]
            if left and right and left.axes[k] != right.axes[k]:
                return ["dot axes: contracted shared dimensions must agree"]
        return []


@Effect.register
@dataclass(eq=False)
class RowSum(Effect):
    name: Var
    value: Union[Var, Val]
    order: str
    log: Var
    axis: int

    def rw(self, ir):
        return names(self.value) | (
            names(self.log) if self.order == "tree" else set()
        ), {self.name.name}


@Effect.register
@dataclass(eq=False)
class RowSelect(Effect):
    name: Var
    tile: Var
    index: Var
    row: object

    def rw(self, ir):
        return {self.tile.name, self.index.name} | names(self.row), {self.name.name}


class Primitive(Effect):
    """An extensible effect: memory as (read, written) pointer parameters (`access`;
    None: opaque) and its verifier rule (`check`: the problems in `ir`). Rendering
    belongs to the printer's effect table; no subclass renders its own text.
    `passes.access` and `passes.verify` ask it. Concrete effects register their
    semantics with `Effect.register`; lowerings register independently."""

    def atomic_destinations(self):
        """Pointer parameters updated by primitive floating-point atomic adds."""
        return ()

    def access(self, ir) -> tuple | None:
        return None

    def check(self, ir) -> list:
        return []


@Effect.register
@dataclass(eq=False)
class ViewTable(Primitive):
    """Immutable FP32 input words, one row per view, filled before use by a CTA."""

    name: str
    addresses: tuple
    extent: int
    warps: int
    guard: Val

    @property
    def stride(self):
        return 1 << (len(self.addresses) - 1).bit_length()

    def rw(self, ir):
        return (names(self.addresses) - {"_vt_view"}) | names(self.guard), {self.name}

    def access(self, ir):
        from dsolve.expr import toposort

        addresses = [*self.addresses]
        addresses += [v.args[0] for v in toposort(addresses) if v.op == "load"]
        return {pointer_base(a, ir.types) for a in addresses}, set()

    def check(self, ir):
        if not self.addresses or self.extent < 1 or self.warps not in (4, 8, 16):
            return ["view table requires addresses, a positive extent and warp rows"]
        return []


@Effect.register
@dataclass(eq=False)
class WindowAll(Primitive):
    """Each tile may clear an initialized shared window verdict on failure."""

    ptr: str
    valid: Val
    mask: Val

    def vals(self):
        return [self.valid]

    def rw(self, ir):
        return {self.ptr} | names((self.valid, self.mask), ir), set()

    def access(self, ir):
        return {self.ptr}, {self.ptr}

    def check(self, ir):
        if ir.param_types.get(self.ptr) != "*i32" or self.valid.ty.dtype != "i1":
            return ["window AND requires an int32 destination and a predicate"]
        return []


@Effect.register
@dataclass(eq=False)
class SharedRows(Primitive):
    """Place a CTA-local 2-D value in shared rows. Axes name its logical dimensions,
    minor is the contiguous axis, and pitch includes physical row padding. A logical
    printer can forward the immutable tile. A physical lowering must reserve the
    declared bytes and complete the collective copy before any lane uses its result.
    """

    name: str
    source: str
    axes: tuple[str, str]
    minor: int
    pitch: int
    capacity_bytes: int

    def rw(self, ir):
        return {self.source}, {self.name}

    def access(self, ir):
        return set(), set()

    def check(self, ir):
        return self.check_tile(ir.types.get(self.source, UNTYPED))

    def check_tile(self, t):
        if (
            len(self.axes) != 2
            or not all(isinstance(a, str) and a.isidentifier() for a in self.axes)
            or self.axes[0] == self.axes[1]
            or type(self.minor) is not int
            or self.minor not in (0, 1)
            or t.dtype not in ("f32", "f64")
            or not t.shape
            or len(t.shape) != 2
            or not all(type(n) is int and n > 0 for n in t.shape)
        ):
            return ["shared layout: expected two named axes of a static floating tile"]
        if type(self.pitch) is not int or self.pitch < t.shape[self.minor]:
            return ["shared layout: pitch overlaps rows"]
        size = t.shape[1 - self.minor] * self.pitch * (4 if t.dtype == "f32" else 8)
        if type(self.capacity_bytes) is not int or size > self.capacity_bytes:
            return [f"shared resources: rows need {size} bytes"]
        return []


@Effect.register
@dataclass(eq=False)
class RowBuf(Primitive):
    """CTA-local bank-padded row block (`width` logical rows, `pitch` lanes), zeroed \
per tile."""

    name: str
    width: int
    pitch: int
    dtype: str
    invariant_writers: bool = False
    banks: int = 1

    def rw(self, ir):
        return set(), {self.name}

    def access(self, ir):
        return set(), set()

    def check(self, ir):
        if type(self.banks) is not int or self.banks not in (1, 2):
            return ["row buffer banks: expected 1 or 2"]
        ok = (
            type(self.width) is int
            and self.width > 0
            and self.width % 16 == 0
            and type(self.pitch) is int
            and self.pitch >= 32
            and self.dtype in ("f32", "f64")
        )
        return (
            []
            if ok
            else ["row buffer: expected 16-aligned width, pitch >= 32, float dtype"]
        )


@Effect.register
@dataclass(eq=False)
class RowAccum(Primitive):
    """Write (`unique=True`) or add (`unique=False`) a point-lane value into `buf` at \
`pos`."""

    buf: str
    src: Union[Var, Val]
    pos: Val
    mask: Val
    dtype: str
    unique: bool = False
    stable: bool = False

    def rw(self, ir):
        return {self.buf} | names((self.src, self.pos, self.mask)), {self.buf}

    def access(self, ir):
        return set(), set()

    def check(self, ir):
        return (
            [] if self.dtype in ("f32", "f64") else [f"row accum: dtype {self.dtype!r}"]
        )


@Effect.register
@dataclass(eq=False)
class RowProducts(Primitive):
    """Normalize CTA row block `buf`, accumulate vector and square tiles, publish on \
last tile."""

    square_atomic = AtomicPointer("square_ptr")
    vector_atomic = AtomicPointer("vec_ptr")

    buf: str
    scale: Val
    gradient: Val
    base: Val
    stride: Val
    width: int
    pitch: int
    dtype: str
    precision: str
    vectors: tuple = ()
    triangular: bool = True
    lean: int = 0
    reduction: str = "sum"
    col_ptr: str = "ProductCol"
    square_ptr: str = "ProductS"
    vec_ptr: str = "ProductV"
    skip_zero_tiles: bool = False
    # This primitive publishes vectors only on the range's last tile.
    reassociate: bool = False
    live_rows: int = 0
    row_support: tuple | None = None
    banks: int = 1
    # The trailing CTA barrier protects only these rows and their padding flags.
    # All other shared readers meet a barrier before their next writer.
    row_reuse_only: bool = False

    def paired_panels(self):
        """Lower 8-row panels, with an unpublished second half for odd columns.
        A zero extent retains padded bands; only the symmetric MMA uses pairs.
        """
        if (
            type(self.live_rows) is not int
            or not (0 < self.live_rows <= self.width)
            or (
                self.lean
                or self.vectors
                or not self.triangular
                or self.precision == "ieee"
            )
        ):
            return ()
        panels_count = (self.live_rows + 7) // 8
        columns = [list(range(b, panels_count)) for b in range(panels_count)]
        if self.row_support is not None:
            columns = [
                [a for a, c in self.row_support if c == b] for b in range(panels_count)
            ]
            # Reorient symmetric blocks along paths joining odd columns. Each
            # interior column changes parity twice; the endpoints become even.
            neighbors = [set() for _ in range(panels_count)]
            for a, b in self.row_support:
                if a != b:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
            for start in range(panels_count):
                if len(columns[start]) % 2 == 0:
                    continue
                queue, seen = [(start, ())], {start}
                for end, path in queue:
                    if end != start and len(columns[end]) % 2:
                        for a, b in path:
                            src, dst = (b, a) if a in columns[b] else (a, b)
                            columns[src].remove(dst)
                            columns[dst].append(src)
                        break
                    for other in sorted(neighbors[end] - seen):
                        seen.add(other)
                        queue.append((other, (*path, (end, other))))
        panels = tuple(
            (rows[i], rows[i + 1] if i + 1 < len(rows) else panels_count, b)
            for b, rows in enumerate(columns)
            for i in range(0, len(rows), 2)
        )

        bands = self.width // 16
        return panels if len(panels) < bands * (bands + 1) else ()

    def rw(self, ir):
        return {self.buf, self.col_ptr, self.square_ptr, self.vec_ptr} | names(
            (self.scale, self.gradient, self.base, self.stride)
        ), set()

    def atomic_destinations(self):
        return self.square_ptr, self.vec_ptr

    def access(self, ir):
        return {self.col_ptr, self.square_ptr, self.vec_ptr}, {
            self.square_ptr,
            self.vec_ptr,
        }

    def check(self, ir):
        if type(self.banks) is not int or self.banks not in (1, 2):
            return ["row products banks: expected 1 or 2"]
        if type(self.row_reuse_only) is not bool or (
            self.row_reuse_only and self.banks != 2
        ):
            return ["row_reuse_only: needs two row banks"]
        ok = (
            type(self.width) is int
            and self.width > 0
            and self.width % 16 == 0
            and type(self.pitch) is int
            and self.pitch >= 32
            and self.dtype in ("f32", "f64")
            and self.precision in ("tf32x3", "tf32", "ieee")
            and self.reduction in ("sum", "abs", "count")
        )
        if not ok:
            return ["row products: invalid width, pitch, precision or reduction"]
        return []


@dataclass(frozen=True)
class Packet:
    """One dense tile per (source, part). Store as dtype, sum into result as accum."""

    pointer: str
    partial: str
    result: str
    shape: tuple[int, ...]
    dtype: str
    accum: str

    @property
    def width(self):
        return prod(self.shape)


@dataclass(frozen=True)
class SplitGrid:
    """One CTA per (part, source). Shared rows have distinct static reservations
    within shared_bytes per CTA. The launch uses grid on one stream.
    """

    sources: int
    parts: int
    shared_bytes: int = field(default=0, kw_only=True)

    #: the share of a split's last wave of resident CTAs its grid must fill (`filled`)
    WAVE_FILL = 0.9

    @classmethod
    def filled(cls, tiles, slots: int, fill: float = WAVE_FILL) -> "SplitGrid":
        """The split of sources of `tiles` tiles each (at least one) for a card that
        holds `slots` CTAs at once (its SMs times the kernel's CTAs an SM): over the
        fewest waves k whose floor(k * slots / sources) parts a source fill `fill` of
        the k waves' slots, never more parts than the largest source has tiles."""
        n, cap = len(tiles), int(max(tiles))
        for waves in range(1, cap * n // slots + 2):
            parts = waves * slots // n
            if parts >= cap or parts * n >= fill * waves * slots:
                return cls(n, min(parts, cap))
        return cls(n, cap)

    @property
    def grid(self):
        return self.parts, self.sources

    def check(self, reserved):
        if (
            type(self.parts) is not int
            or not 1 <= self.parts < 2**31
            or type(self.sources) is not int
            or not 1 <= self.sources < 2**16
        ):
            return ["split resources: illegal (part, source) grid"]
        if type(self.shared_bytes) is not int or reserved > self.shared_bytes:
            return [f"split resources: shared rows reserve {reserved} bytes per CTA"]
        return []


@dataclass(frozen=True)
class OrderedSplit(SplitGrid):
    """One grid axis per part (x) and independent counter (source, y). Every CTA
    publishes one complete slot of each packet. The launch owner initializes counters
    before first use. The last arrival resets its source's counter for sequential reuse.
    order lists logical parts from first add to last, independent of ticket order.
    """

    packets: tuple[Packet, ...]
    counter: str
    order: tuple[int, ...]

    @property
    def resources(self):
        """Scratch pointer -> (element type, elements), including one i32 per source."""
        return {
            **{
                p.pointer: (p.dtype, self.sources * self.parts * p.width)
                for p in self.packets
            },
            self.counter: ("i32", self.sources),
        }


@Effect.register
@dataclass(eq=False)
class Publish(Primitive):
    """Store each private tile, meet across the CTA, then take one GPU acq_rel
    ticket. Only its last holder may consume the packets. No polling.
    """

    split: OrderedSplit
    last: str

    def rw(self, ir):
        return set(self.split.resources) | {p.partial for p in self.split.packets}, {
            self.last
        }

    def access(self, ir):
        return {self.split.counter}, set(self.split.resources)


@Effect.register
@dataclass(eq=False)
class Acquire(Primitive):
    """In the last ticket holder, acquire all lanes, sum the slots, retire the
    packets and reset the counter. Its results live in the enclosing winner branch.
    """

    split: OrderedSplit

    def rw(self, ir):
        return set(self.split.resources), {p.result for p in self.split.packets}

    def access(self, ir):
        return set(self.split.resources), {self.split.counter}


# ------------------------------------------------------------------------------- blocks
BLOCK_KINDS = ("prologue", "hoist", "section", "loop", "nest")


@dataclass(frozen=True)
class WarpRows:
    """Concurrent loop iterations, one warp evaluating 32 consecutive point lanes.
    How many CTAs share a source is the launch's (`SplitGrid`), not the kernel's."""

    warps: int
    registers: int
    points: str
    dot: str | None = None
    slots: int = 0
    extent: int = 0
    loads: tuple = ()
    mma_chains: bool = False
    warp_cost: bool = False
    checked_rounding: bool = False
    exchange: bool = False
    split: bool = False

    @property
    def exchange_applicable(self):
        """Only multi-round slotted buckets can change exchange or its barrier."""
        return bool(self.slots and self.extent > self.warps)

    def __post_init__(self):
        if (
            self.warps not in (1, 2, 4, 8, 16)
            or not 1 <= self.registers <= 255
            or self.extent < 0
            or self.slots < self.extent
            or type(self.exchange) is not bool
            or type(self.split) is not bool
            or any(
                p not in ("owner", "view", "range", "tile", "value", "rend")
                for p in self.loads
            )
            or (
                self.slots
                and (self.slots < self.warps or self.slots & (self.slots - 1))
            )
        ):
            raise ValueError("invalid warp-row placement or per-thread register cap")


@Effect.register
@dataclass(eq=False)
class Block(Effect):
    """An ordered list of effects. `kind`: prologue (the layout's set-up, depth 0),
    hoist (lane / uniform values the view loops share, depth 0), section (a depth-0
    scope), loop (a view loop: `header` a `Loop`, `pre` its first layout lines), nest (a
    nested layout block: `header` a `Loop` / `If`). A loop or nest opens
    a new availability scope (names defined inside are not reused outside)."""

    kind: str
    name: str = ""
    body: list = field(default_factory=list)
    header: Union[Loop, If, None] = None
    pre: list = field(default_factory=list)
    # A hoist's values, or a nest's operands materialized before control enters it.
    roots: list = field(default_factory=list)
    # a nest in the prologue (layout lines only) does not open one
    opens_scope: bool = True
    placement: Optional[WarpRows] = None

    def __post_init__(self):
        if self.kind not in BLOCK_KINDS:
            raise ValueError(f"block kind {self.kind!r}: one of {BLOCK_KINDS}")

    def rw(self, ir):
        """The header line's (reads, defines): a loop's bound and variable, a branch's
        condition."""
        h = self.header
        if isinstance(h, Loop):
            return names(h.n) | names(h.lo) | names(h.step), {h.var}
        if isinstance(h, If):
            return names(h.cond), set()
        if h is not None:
            raise TypeError(f"block header {type(h).__name__}: use Loop or If")
        return set(), set()

    @property
    def scoped(self) -> bool:
        return self.kind in ("loop", "nest") and self.opens_scope


@dataclass(eq=False)
class KernelIR:
    name: str
    # [(name, annotation or None, default or None)]: the parameter vocabulary
    vocab: list
    binds: dict  # input name -> InBind
    blocks: list  # Block
    hoist_ops: tuple = ("div", "sqrt", "rclamp")
    hoist_uniform: bool = True
    # origin (a factor value's number) -> label (the origin comments)
    labels: dict = field(default_factory=dict)
    params_from_reads: bool = False
    do_not_specialize: tuple = ()
    runtime_integers: bool = False
    do_not_specialize_on_alignment: tuple = ()
    # variable name -> Ty in this kernel (`infer_types`: the builder, then the verify
    # pass)
    types: dict = field(default_factory=dict)
    # the template's declared parameter types (name -> dtype)
    param_types: dict = field(default_factory=dict)
    # what the kernel promises its launch (the verify pass checks it)
    contract: Optional[Contract] = None
    # device helpers printed before the kernel
    helpers: set = field(default_factory=set)
    # the signature: DERIVED by the signature pass (None: not run yet)
    params: Optional[list] = None
    # passes rewrite a kernel in place; it may only be lowered once
    consumed: bool = False
    keep_nan: bool = False


def walk(blocks):
    """Every effect of `blocks`, depth first, in order (blocks themselves included,
    before their bodies)."""
    for b in blocks:
        yield b
        for e in b.body:
            if isinstance(e, Block):
                yield from walk([e])
            else:
                yield e


def _items(item):
    if isinstance(item, tuple):
        for x in item:
            yield from _items(x)
    else:
        yield item


def _dim(v):
    """A semantic dimension: integer, symbol name, or a structural value."""
    v = lift(v)
    return v.attrs if v.op in ("const", "var") else v


def _shape_of(shape) -> tuple:
    return tuple(_dim(d) for d in shape)


def infer_types(ir: "KernelIR") -> dict:
    """The kernel's variable types (name -> Ty): the parameters' (`vocab_type`:
    annotations, the template's declarations), then each definition in print order -- a
    layout `Def` its value's (`type_of`; a name defined twice keeps the promotion of its
    definitions' known dtypes), a `Bump` keeps its pointer's, a loop variable its
    bound's integer type (a static range's: i32), a zero tile its dtype and shape, a
    materialized value / a loaded input / a let its value's, a Gram's tiles fp32 (the
    dot unit's accumulation), a tile load its pointer's element type, a row reduction /
    selection its operand's."""
    types = {n: vocab_type(n, ann, ir.param_types) for n, ann, _ in ir.vocab}
    memo: dict = {}

    def put(name: str, t: Ty) -> None:
        old = types.get(name)
        if old is None or old.dtype is None:
            types[name] = t
        elif t.dtype is not None and t.dtype != old.dtype:
            types[name] = Ty(_common([old.dtype, t.dtype]), None)
            memo.clear()  # (what its readers saw has changed)

    def tv(x) -> Ty:
        if isinstance(x, Var):
            return types.get(x.name, x.ty)
        if isinstance(x, Val):
            return type_of(x, types, memo) if x.origin == TEMPLATE else x.ty
        return (
            types.get(x, UNTYPED)
            if isinstance(x, str) and x.isidentifier()
            else UNTYPED
        )

    def visit(blocks) -> None:
        for b in blocks:
            h = b.header
            if isinstance(h, Loop):
                n = type_of(h.n, types, memo).dtype
                put(
                    h.var,
                    Ty(
                        "i32"
                        if h.static
                        else (n if n in INTS else "i32" if n == "constexpr" else None),
                        (),
                    ),
                )
            for e in list(b.pre) + list(b.body):
                if isinstance(e, Block):
                    visit([e])
                elif isinstance(e, Layout):
                    for s in _items(e.item):
                        if isinstance(s, Def):
                            put(s.name, type_of(s.value, types, memo))
                        elif isinstance(s, Bump):
                            put(s.ptr, types.get(s.ptr, UNTYPED))
                elif isinstance(e, Zeros):
                    put(e.name.name, Ty(e.dtype, _shape_of(e.shape)))
                elif isinstance(e, (Compute, LoadIn)):
                    put(e.name, e.val.ty)
                elif isinstance(e, ViewTable):
                    put(e.name, Ty("i32", ()))
                elif isinstance(e, Let):
                    put(e.name.name, tv(e.value))
                elif isinstance(e, SharedRows):
                    put(e.name, tv(e.source))
                elif isinstance(e, RowBuf):
                    put(e.name, Ty(e.dtype, (e.width, e.pitch)))
                elif isinstance(e, Publish):
                    put(e.last, Ty("i1", ()))
                elif isinstance(e, Acquire):
                    for p in e.split.packets:
                        put(p.result, Ty(p.accum, p.shape))
                elif isinstance(e, Timestamp):
                    put(e.name.name, Ty("i64", ()))
                elif isinstance(e, Gram):
                    put(e.name.name, Ty("f32", None))
                    for r in range(len(e.cols)):
                        put(f"{e.name.name}_t{r}", Ty("f32", None))
                elif isinstance(e, GramSplit):
                    for n in e.rw(ir)[1]:
                        put(n, Ty("f32", None))
                elif isinstance(e, CongruenceRecover):
                    put(e.name.name, Ty("f32", None))
                elif isinstance(e, TileLoad):
                    a = tv(e.addr)
                    put(e.name.name, Ty(elem(a.dtype), a.shape))
                elif isinstance(e, RowSum):
                    s = tv(e.value)
                    put(
                        e.name.name,
                        Ty(
                            s.dtype,
                            None
                            if s.shape is None or len(s.shape) != 2
                            else s.shape[: e.axis] + s.shape[e.axis + 1 :],
                        ),
                    )
                elif isinstance(e, RowSelect):
                    s = tv(e.tile)
                    put(
                        e.name.name,
                        Ty(
                            s.dtype,
                            None
                            if s.shape is None or len(s.shape) != 2
                            else s.shape[1:],
                        ),
                    )

    visit(ir.blocks)
    return types
