# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Deduplicated scalar expression graphs, forward AD and tensor evaluation."""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Iterable

from .interp.build import Build, operands
from .interp.eval import CAST_DTYPES, EVAL
from .ops import OPS, STAND, call, of_categories

ARITH = set(of_categories("arith"))
# value = a known solution argument; derivative = an implicit-function rule
IMPLICIT = set(of_categories("implicit"))
CMP = set(of_categories("cmp"))
LOGIC = set(of_categories("logic"))
COMMUTATIVE = {n for n, o in OPS.items() if o.commutative}


class SymbolicBranchError(TypeError):
    """A Python branch cannot choose on a symbolic value."""


class Expr:
    """A node of a `Graph`: an input, a constant or an operation on other nodes. Nodes
    are interned, so two nodes with the same operation and arguments are the same
    object. +, -, *, / and unary - build new nodes. `id`: its number in its graph, the
    order the graph made it in, which counts whatever else the graph built before.
    `key`: its height and the sha256 of its structure (its op, kind, value and level and
    its arguments' digests, a commutative op's sorted), the same in any graph and after
    any history: what orders a commutative op's operands (`interp.build.operands`)."""

    __slots__ = ("g", "op", "args", "val", "kind", "level", "id", "key")

    def __init__(self, g, op, args, val, kind, level, id_):
        self.g, self.op, self.args, self.val, self.kind, self.level, self.id = (
            g,
            op,
            args,
            val,
            kind,
            level,
            id_,
        )
        below = [a.key[1] for a in args]
        if op in COMMUTATIVE:
            below.sort()
        own = repr((op, kind, val, sorted(level), below)).encode()
        high = max((a.key[0] for a in args), default=-1) + 1
        self.key = (high, hashlib.sha256(own).hexdigest())

    # identity semantics: interning makes `is` structural equality (no __eq__ overload,
    # so dict keys stay cheap)
    def __hash__(self):
        return self.id

    def __bool__(self):
        raise SymbolicBranchError(
            "a symbolic value has no truth value; write the choice with `where`"
        )

    def __repr__(self):
        if self.op == "const":
            return repr(self.val)
        if self.op == "in":
            return self.val
        args = ", ".join(
            repr(a) if a.op in ("const", "in") else f"%{a.id}" for a in self.args
        )
        return f"%{self.id}={self.op}({args})"

    def is_const(self, v=None):
        return self.op == "const" and (v is None or self.val == v)

    def __add__(self, o):
        return self.g.mk("add", (self, self.g.lift(o)))

    def __radd__(self, o):
        return self.g.mk("add", (self.g.lift(o), self))

    def __sub__(self, o):
        return self.g.mk("sub", (self, self.g.lift(o)))

    def __rsub__(self, o):
        return self.g.mk("sub", (self.g.lift(o), self))

    def __mul__(self, o):
        return self.g.mk("mul", (self, self.g.lift(o)))

    def __rmul__(self, o):
        return self.g.mk("mul", (self.g.lift(o), self))

    def __truediv__(self, o):
        return self.g.mk("div", (self, self.g.lift(o)))

    def __rtruediv__(self, o):
        return self.g.mk("div", (self.g.lift(o), self))

    def __neg__(self):
        return self.g.mk("neg", (self,))


class Graph:
    """A deduplicated scalar expression graph: its named inputs (`input`), constants
    (`const`, `lift`) and every node built from them. An objective's residual is written
    as nodes of the graph the linearizer hands it."""

    def __init__(self):
        self._tab: dict = {}
        self.inputs: dict = {}
        self._n = 0  # the entries of `_tab`, numbered 1, 2, ... in the order made
        self._stood = 0  # the stand-ins (`_stand_in`), numbered -1, -2, ...
        # while linearizing with cuts: [(symbols, values)] in creation order
        self.cuts: list | None = None
        # the Build interpretation: every node is made through it (`mk`)
        self.build = Build(self)

    def state(self) -> list:
        """All the graph holds, as data: every node in the order made (op, kind, value,
        level, its arguments by number: `Expr.id`), the inputs, cuts, the count of
        nodes and the count of stand-ins."""
        made = [
            (n.op, n.kind, n.val, sorted(n.level), [a.id for a in n.args])
            for n in self._tab.values()
        ]
        cuts = self.cuts and [[[e.id for e in p] for p in c] for c in self.cuts]
        ins = [(k, e.id) for k, e in self.inputs.items()]
        return [made, ins, cuts, self._n, self._stood]

    def made(self) -> tuple:
        """The graph as a key: every node in the order made by what dedups it (op, its
        arguments by number, its value) and each input's name, kind and level."""
        ins = tuple((k, e.kind, e.level) for k, e in self.inputs.items())
        return tuple(self._tab), ins

    def cut(self, values: list) -> list:
        if self.cuts is None:
            return list(values)
        k = len(self.cuts)
        syms = [
            self.input(
                f"_c{k}_{j}",
                tuple(v.level) if isinstance(v, Expr) else (),
                getattr(v, "kind", "b" if isinstance(v, bool) else "f"),
            )
            for j, v in enumerate(values)
        ]
        self.cuts.append((syms, [self.lift(v) for v in values]))
        return syms

    def _new(self, op, args, val, kind, level):
        # a constant's key carries its kind: True == 1.0 and False == 0.0 in Python, so
        # without it the predicate constant and the real constant were one node
        # (whichever came first), and a `valid` of True evaluated as 1.0
        key = (op, tuple(a.id for a in args), (val, kind) if op == "const" else val)
        e = self._tab.get(key)
        if e is None:
            self._n += 1
            e = Expr(self, op, args, val, kind, level, self._n)
            self._tab[key] = e
        return e

    def const(self, v, kind: str = "f") -> Expr:
        v = bool(v) if kind == "b" else float(v)
        if kind == "f" and v == 0.0:
            v = 0.0  # -0.0 and 0.0 are one constant
        return self._new("const", (), v, kind, frozenset())

    def input(self, name: str, level: Iterable[str] = (), kind: str = "f") -> Expr:
        """A kernel input (`level`: the loop indices it varies over). Declaring a name
        twice returns the same node."""
        if name in self.inputs:
            e = self.inputs[name]
            if e.level != frozenset(level) or e.kind != kind:
                raise ValueError(f"input {name!r} redeclared with another level / kind")
            return e
        e = self._new("in", (), name, kind, frozenset(level))
        self.inputs[name] = e
        return e

    def _stand_in(self, x: Expr, column: int) -> Expr:
        """The leaf `jacobian` traces with for node `x` in column `column`: a node of
        its own for each call (never interned, never an input: `inputs`, `state` and
        `made` hold none), its key what it stands for, x's key and the column, and
        nothing else. Two stand-ins of one node are two nodes with one key: they sort
        as written (`operands` is stable). Its number is of a count of its own, so
        every number of `_n` names an entry of `_tab` and `made` fixes the graph."""
        self._stood -= 1
        return Expr(self, STAND, (), (x.key, column), "f", x.level, self._stood)

    def lift(self, x) -> Expr:
        if isinstance(x, Expr):
            if x.g is not self:
                raise ValueError("mixing nodes of two graphs")
            return x
        if isinstance(x, bool):
            return self.const(x, "b")
        if isinstance(x, (int, float)):
            return self.const(x)
        raise TypeError(f"cannot lift {type(x).__name__} into the expression graph")

    def mk(self, op: str, args: tuple, val=None) -> Expr:
        args = tuple(self.lift(a) for a in args)
        # what torch means: a sum (product) of two predicates is their or (and), any
        # other operand of a number (a where's value branch beside one) that is a
        # predicate is the number 1 where it holds and 0 elsewhere (also -p and p - q)
        if op in ("add", "mul") and args[0].kind == args[1].kind == "b":
            op = "or" if op == "add" else "and"
        c = int(op == "where")  # a where's condition stays a predicate
        mixed = c and {a.kind for a in args[1:]} == {"b", "f"}
        if op in ARITH or op in IMPLICIT or mixed:
            args = args[:c] + tuple(
                self.mk("where", (a, 1.0, 0.0)) if a.kind == "b" else a
                for a in args[c:]
            )
        e = self._tab.get((op, tuple(a.id for a in operands(op, args)), val))
        return e if e is not None else call(self.build, op, args, val)


# One function per op for the primitives (`prims`): on an `Expr` the Build
# interpretation (a node of its graph), on anything else the Eval interpretation (torch
# tensors / Python numbers) -- Inductor's `ops.*` under two handlers.
def _is(x):
    return isinstance(x, Expr)


def _graph(*xs):
    for x in xs:
        if _is(x):
            return x.g
    return None


def detach(x):
    """Preserve a value while dropping its tangent."""
    return x.g.mk("detach", (x,)) if _is(x) else EVAL.detach(x)


def sqrt_rn(x):
    """Round the operand and square root to binary32 even in wider arithmetic."""
    return x.g.mk("sqrt_rn", (x,)) if _is(x) else EVAL.sqrt_rn(x)


def sqrt(x):
    """The square root of x (a node of x's graph, or the value of a number, NumPy array
    or torch tensor)."""
    return x.g.mk("sqrt", (x,)) if _is(x) else EVAL.sqrt(x)


def log(x):
    """The natural logarithm of x (a node of x's graph, or the value of a number, NumPy
    array or torch tensor)."""
    return x.g.mk("log", (x,)) if _is(x) else EVAL.log(x)


def log1p(x):
    """log(1 + x) of x (a node of x's graph, or the value of a number, NumPy array or
    torch tensor)."""
    return x.g.mk("log1p", (x,)) if _is(x) else EVAL.log1p(x)


def exp(x):
    """The exponential of x (a node of x's graph, or the value of a number, NumPy array
    or torch tensor)."""
    return x.g.mk("exp", (x,)) if _is(x) else EVAL.exp(x)


def sin(x):
    """The sine of x (a node of x's graph, or the value of a number, NumPy array or
    torch tensor)."""
    return x.g.mk("sin", (x,)) if _is(x) else EVAL.sin(x)


def cos(x):
    """The cosine of x (a node of x's graph, or the value of a number, NumPy array or
    torch tensor)."""
    return x.g.mk("cos", (x,)) if _is(x) else EVAL.cos(x)


def atan(x):
    """The arctangent of x (a node of x's graph, or the value of a number, NumPy array
    or torch tensor)."""
    return x.g.mk("atan", (x,)) if _is(x) else EVAL.atan(x)


def cube(x):
    """x cubed by the math library's pow(x, 3), not x * x * x, which rounds twice
    (Ceres' radius rule) (a node of x's graph, or the value of a number, NumPy array or
    torch tensor)."""
    return x.g.mk("cube", (x,)) if _is(x) else EVAL.cube(x)


def cast(x, dtype: str):
    """x in precision `dtype` ("f32" | "f64"): the lowering emits
    `.to(tl.float32 / tl.float64)`; on torch, `.to`."""
    if dtype not in CAST_DTYPES:
        raise ValueError(f"cast: dtype {dtype!r}, one of {sorted(CAST_DTYPES)}")
    return x.g.mk("cast", (x,), dtype) if _is(x) else EVAL.cast(x, dtype)


def maximum(a, b):
    """The larger of a and b, elementwise (a node when either is a node)."""
    g = _graph(a, b)
    return g.mk("max", (a, b)) if g is not None else EVAL.max(a, b)


def minimum(a, b):
    """The smaller of a and b, elementwise (a node when either is a node)."""
    g = _graph(a, b)
    if g is not None:
        return g.mk("min", (a, b))
    return EVAL.min(a, b)


def undistort(pn, k1, k2, u0):
    """Radial inverse at known solution u0, with its implicit-function derivative."""
    g = _graph(*pn, k1, k2, *u0)
    if g is None:
        return list(u0)
    return [g.mk("undist", (pn[0], pn[1], k1, k2, u0[0], u0[1]), c) for c in (0, 1)]


def div_rn(a, b):
    """Correctly rounded division, emitted as div_rn rather than Triton's approximate
    fp32 division."""
    g = _graph(a, b)
    return g.mk("div_rn", (a, b)) if g is not None else EVAL.div_rn(a, b)


def recip_clamped(z, eps):
    """1 / max(z, eps), with derivative -reciprocal**2 even below the clamp."""
    g = _graph(z, eps)
    return g.mk("rclamp", (z, eps)) if g is not None else EVAL.rclamp(z, eps)


def where(c, a, b):
    """a where the predicate c holds, else b (a node when any argument is a node)."""
    g = _graph(c, a, b)
    return g.mk("where", (c, a, b)) if g is not None else EVAL.where(c, a, b)


def _cmp(op, f, symbol):
    def fn(a, b):
        g = _graph(a, b)
        return g.mk(op, (a, b)) if g is not None else f(a, b)

    fn.__name__ = fn.__qualname__ = op
    fn.__doc__ = f"The predicate a {symbol} b (a node when either is a node)."
    return fn


def finite(x):
    """The predicate: x is finite (not inf, not NaN)."""
    return x.g.mk("finite", (x,)) if _is(x) else EVAL.finite(x)


lt = _cmp("lt", EVAL.lt, "<")
le = _cmp("le", EVAL.le, "<=")
gt = _cmp("gt", EVAL.gt, ">")
ge = _cmp("ge", EVAL.ge, ">=")


def land(a, b):
    """The predicate a and b."""
    g = _graph(a, b)
    return (
        g.mk("and", (a, b))
        if g is not None
        else (a & b if not isinstance(a, bool) else (b if a else False))
    )


def lor(a, b):
    """The predicate a or b."""
    g = _graph(a, b)
    return (
        g.mk("or", (a, b))
        if g is not None
        else (a | b if not isinstance(a, bool) else (True if a else b))
    )


def cut(values: list) -> list:
    g = _graph(*values)
    return g.cut(values) if g is not None else list(values)


def toposort(roots: Iterable, skip: Callable | None = None) -> list:
    """Every node the roots depend on, arguments before users: a post-order walk from
    each root in turn, by object identity (nodes of several graphs keep apart),
    iterative (deep graphs must not hit the recursion limit). Any node type with `args`
    (the kernel IR's values too). `skip(n)`: a node neither emitted nor descended into
    (one already materialized: its arguments are too)."""
    out, seen = [], set()
    for r in roots:
        stack = [(r, False)]
        while stack:
            e, done = stack.pop()
            if done:
                out.append(e)
                continue
            if id(e) in seen:
                continue
            seen.add(id(e))
            if skip is not None and skip(e):
                continue
            stack.append((e, True))
            for a in reversed(e.args):
                if id(a) not in seen:
                    stack.append((a, False))
    return out


def digest(roots: list) -> str:
    """sha256 (hex) of the graph's structure under `roots`, in order: every node by its
    op, kind, value, level and arguments, numbered in `toposort` order -- two graphs
    that build the same math the same way digest the same, whatever else their graphs
    hold and whatever their node ids. The one serialization of an expression graph: a
    problem's signature (`Objective.expression_digest`) and the compile cache's keys
    (`compiler.kernel.cache`) read it."""
    nodes = toposort(roots)
    at = {id(n): k for k, n in enumerate(nodes)}
    graph = [
        (n.op, n.kind, n.val, sorted(n.level), [at[id(a)] for a in n.args])
        for n in nodes
    ]
    return hashlib.sha256(
        json.dumps((graph, [at[id(r)] for r in roots]), separators=(",", ":")).encode()
    ).hexdigest()


def count_ops(roots: Iterable[Expr]) -> int:
    return sum(1 for e in toposort(roots) if e.op not in ("const", "in"))


def rebuild(roots: list, visit: Callable | None = None, g: Graph | None = None) -> list:
    """The roots rebuilt node by node, arguments first (`toposort`), into graph `g`
    (default: the roots' own) through `g.mk`, so the rebuilt graph folds and interns.
    `visit(n, new)` is node n's replacement (a node or a number, lifted into `g`; `new`:
    every earlier node's, by object) or None for the default: an input or a constant is
    itself in its own graph and redeclared in another (its name, level and kind), any
    other node its op over its arguments' replacements."""
    if g is None:
        g = roots[0].g if roots else None
    new = {}
    for n in toposort(roots):
        e = None if visit is None else visit(n, new)
        if e is not None:
            e = g.lift(e)
        elif n.op == STAND:
            e = n if n.g is g else _escaped(n)
        elif n.op == "in":
            e = n if n.g is g else g.input(n.val, n.level, n.kind)
        elif n.op == "const":
            e = n if n.g is g else g.const(n.val, n.kind)
        else:
            e = g.mk(n.op, tuple(new[id(a)] for a in n.args), n.val)
        new[id(n)] = e
    return [new[id(r)] for r in roots]


def strip_implicit(roots: list) -> list:
    """The roots with every implicit node replaced by its known-solution argument (after
    differentiation)."""
    from .ops import interpolate

    def expand(n, new):
        if n.op in IMPLICIT:
            return new[id(n.args[4 + n.val])]
        if n.op == "bilinear":
            return interpolate(n.g.build, *(new[id(a)] for a in n.args))

    return rebuild(roots, expand)


def diff(e: Expr, wrt: Expr, memo: dict | None = None) -> Expr:
    """Forward symbolic derivative with respect to an input; memo may be shared for the
    same input."""
    from .interp.diff import forward

    return forward(e, wrt, memo)


def jacobian(fn: Callable, xs: list) -> tuple:
    """Evaluate fn and its Jacobian with respect to arbitrary graph nodes xs.

    Trace with a stand-in per node, new for each call (`Graph._stand_in`), and cuts
    suspended, then substitute xs back after differentiation. This shares the existing
    graph while preserving derivatives through cuts inside fn.
    """
    g = _graph(*xs)
    if g is None:
        raise TypeError("jacobian: the expression graph only (Expr arguments)")
    xs = [g.lift(x) for x in xs]
    syms = [g._stand_in(x, j) for j, x in enumerate(xs)]
    cuts, g.cuts = g.cuts, None
    try:
        outs = [g.lift(o) for o in fn(syms)]
    finally:
        g.cuts = cuts
    memos = [{} for _ in syms]
    J = [[diff(o, s, m) for s, m in zip(syms, memos)] for o in outs]
    flat = subs(outs + [d for row in J for d in row], dict(zip(syms, xs)))
    n = len(xs)
    return flat[: len(outs)], [
        flat[len(outs) + i * n : len(outs) + (i + 1) * n] for i in range(len(outs))
    ]


def subs(roots: list, mapping: dict) -> list:
    """Replace input nodes (or stand-ins), rebuilding through mk so the substituted
    graph folds."""
    return rebuild(
        roots,
        lambda n, new: mapping[n] if n.op in ("in", STAND) and n in mapping else None,
    )


def replace(roots: list, mapping: dict) -> list:
    """Replace whole nodes by node ID, rebuilding through mk so the substituted graph
    folds."""
    return rebuild(roots, lambda n, new: mapping.get(n.id))


def evaluate(roots: list, env: dict) -> list:
    """Evaluate roots on scalars, NumPy arrays or torch tensors using input-name values
    from env."""
    val = {}
    for n in toposort(roots):
        if n.op == "const":
            val[n.id] = n.val
        elif n.op == STAND:
            _escaped(n)
        elif n.op == "in":
            if n.val not in env:
                raise KeyError(f"evaluate: no value for input {n.val!r}")
            val[n.id] = env[n.val]
        else:
            val[n.id] = call(EVAL, n.op, [val[a.id] for a in n.args], n.val)
    return [val[r.id] for r in roots]


def _escaped(n: Expr):
    raise ValueError(
        f"a jacobian stand-in ({n!r}, for a node in column {n.val[1]}) outside its "
        "call: substitute it before the graph is evaluated, rebuilt or lowered"
    )


def replay(roots: list, env: dict) -> list:
    """Evaluate a stored graph, or substitute symbolic inputs into their graph."""
    g = _graph(*env.values())
    if g is None:
        return evaluate(roots, env)
    return rebuild(roots, lambda n, _: env[n.val] if n.op == "in" else None, g)
