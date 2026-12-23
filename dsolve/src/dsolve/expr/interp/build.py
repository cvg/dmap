# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Intern and fold scalar expressions, preserving operation order."""

from __future__ import annotations

from ..ops import OPS, FactorOps, call
from .eval import EVAL, round_to


_KIND = {n: o.kind for n, o in OPS.items()}
_COMMUTATIVE = frozenset(n for n, o in OPS.items() if o.commutative)
_FOLDS = frozenset(n for n, o in OPS.items() if o.folds)


def _key(a):
    """A commutative op's operand order by `Expr.key`: the lower first, one height by
    the larger digest first. (The smaller first had the dense Schur walk load its tile
    `a` before its scale `ps`, and Triton's layouts follow the first load: the walk
    8.6 % slower at sm_89 code.)"""
    height, sha = a.key
    return height, -int(sha, 16)


def operands(op: str, args: tuple) -> tuple:
    """The operands as op `op`'s node holds them: a commutative op's (add, mul, and, or)
    sorted by their structure (`_key`, equal keys as written), so two operands make
    one node whatever its graph built before and in whichever order they were written.
    `Build`'s rewrites keep it: a sum of two negations, a sub, takes its sides by the
    same order. Any other op's as given: max and min keep their written order, and a
    sum or product of three or more keeps the nesting it was written in."""
    return tuple(sorted(args, key=_key)) if op in _COMMUTATIVE else tuple(args)


class Build(FactorOps):
    UNSUPPORTED: dict = {}

    def __init__(self, g):
        self.g = g

    def node(self, op: str, args: tuple, val=None):
        kind = _KIND[op]
        args = operands(op, args)
        if kind == "select":
            kind = args[1].kind
        level = frozenset().union(*(a.level for a in args)) if args else frozenset()
        return self.g._new(op, args, val, kind, level)

    def _const_fold(self, op: str, args: tuple, val=None):
        for a in args:
            if a.op != "const":
                return None
        if not args or op not in _FOLDS:
            return None
        v = call(EVAL, op, [a.val for a in args], val)
        return self.g.const(v, "b" if OPS[op].kind == "b" else "f")

    def _plain(self, op: str, *args):
        f = self._const_fold(op, args)
        return f if f is not None else self.node(op, args)

    def add(self, a, b):
        f = self._const_fold("add", (a, b))
        if f is not None:
            return f
        if a.is_const(0.0):
            return b
        if b.is_const(0.0):
            return a
        if a.op == "neg" and b.op == "neg":  # the side by structure, not as written
            a, b = operands("add", (a, b))
        if b.op == "neg":
            return self.sub(a, b.args[0])
        if a.op == "neg":
            return self.sub(b, a.args[0])
        return self.node("add", (a, b))

    def sub(self, a, b):
        f = self._const_fold("sub", (a, b))
        if f is not None:
            return f
        if b.is_const(0.0):
            return a
        if a.is_const(0.0):
            return self.neg(b)
        if a is b:
            return self.g.const(0.0)
        if b.op == "neg":
            return self.add(a, b.args[0])
        # (x + b) - b -> x: a camera round trip re-unprojecting the
        if a.op == "add" and b in a.args:
            # same pixel cancels symbolically, not in fp32
            return a.args[1] if a.args[0] is b else a.args[0]
        return self.node("sub", (a, b))

    def mul(self, a, b):
        f = self._const_fold("mul", (a, b))
        if f is not None:
            return f
        if a.is_const(0.0) or b.is_const(0.0):
            return self.g.const(0.0)
        if a.is_const(1.0):
            return b
        if b.is_const(1.0):
            return a
        if a.is_const(-1.0):
            return self.neg(b)
        if b.is_const(-1.0):
            return self.neg(a)
        if a.op == "neg" and b.op == "neg":
            return self.mul(a.args[0], b.args[0])
        if a.op == "neg":
            return self.neg(self.mul(a.args[0], b))
        if b.op == "neg":
            return self.neg(self.mul(a, b.args[0]))
        return self.node("mul", (a, b))

    def div(self, a, b):
        f = self._const_fold("div", (a, b))
        if f is not None:
            return f
        if a.is_const(0.0):
            return self.g.const(0.0)
        if a is b:  # x / x (a focal over itself at delta = 0): never 0 here
            return self.g.const(1.0)
        if a.op == "mul" and b in a.args:  # (x * b) / b -> x (the same round trip)
            return a.args[1] if a.args[0] is b else a.args[0]
        if b.is_const(1.0):
            return a
        if b.is_const(-1.0):
            return self.neg(a)
        if a.op == "neg":
            return self.neg(self.div(a.args[0], b))
        return self.node("div", (a, b))

    def neg(self, a):
        f = self._const_fold("neg", (a,))
        if f is not None:
            return f
        if a.op == "neg":
            return a.args[0]
        return self.node("neg", (a,))

    def sqrt_rn(self, a):
        return self._plain("sqrt_rn", a)

    def sqrt(self, a):
        return self._plain("sqrt", a)

    def max(self, a, b):
        return self._plain("max", a, b)

    def min(self, a, b):
        return self._plain("min", a, b)

    def rclamp(self, a, eps):
        return self._plain("rclamp", a, eps)

    def div_rn(self, a, b):
        return self._plain("div_rn", a, b)

    def log(self, a):
        return self._plain("log", a)

    def exp(self, a):
        return self._plain("exp", a)

    def log1p(self, a):
        return self._plain("log1p", a)

    def sin(self, a):
        return self._plain("sin", a)

    def cos(self, a):
        return self._plain("cos", a)

    def atan(self, a):
        return self._plain("atan", a)

    def cube(self, a):
        return self._plain("cube", a)

    def detach(self, a):
        return self.node("detach", (a,))

    def floor(self, a):
        return self._plain("floor", a)

    def texel(self, handle, x, y, w, area, layout):
        return self.node("texel", (handle, x, y, w, area), layout)

    def bilinear(self, a, b, c, d, u, v):
        return self.node("bilinear", (a, b, c, d, u, v))

    def lt(self, a, b):
        return self._plain("lt", a, b)

    def le(self, a, b):
        return self._plain("le", a, b)

    def gt(self, a, b):
        return self._plain("gt", a, b)

    def ge(self, a, b):
        return self._plain("ge", a, b)

    def finite(self, a):
        return self._plain("finite", a)

    def and_(self, a, b):
        f = self._const_fold("and", (a, b))
        if f is not None:
            return f
        for x, y in ((a, b), (b, a)):
            if x.op == "const":
                return y if x.val else self.g.const(False, "b")
        if a is b:
            return a
        return self.node("and", (a, b))

    def or_(self, a, b):
        f = self._const_fold("or", (a, b))
        if f is not None:
            return f
        for x, y in ((a, b), (b, a)):
            if x.op == "const":
                return self.g.const(True, "b") if x.val else y
        return self.node("or", (a, b))

    def not_(self, a):
        return self._plain("not", a)

    def where(self, c, a, b):
        if c.op == "const":
            return a if c.val else b
        if a is b:
            return a
        return self.node("where", (c, a, b))

    def cast(self, a, dtype):
        if a.op == "const":
            return self.g.const(round_to(float(a.val), dtype))
        if a.op == "cast" and a.val == dtype:
            return a
        return self.node("cast", (a,), dtype)

    def undist(self, px, py, k1, k2, ux, uy, component):
        # never folded: the rule needs its args
        return self.node("undist", (px, py, k1, k2, ux, uy), component)


class Eager(Build):
    """Build folding constants only: every other add / sub / mul / div / neg a node, in
    torch's order (Build's identities, (x + d) - x -> d or 0.0 + x -> x, are not torch's
    rounding)."""


for _op in ("add", "sub", "mul", "div", "neg"):
    setattr(Eager, _op, lambda self, *a, _op=_op: self._plain(_op, *a))
