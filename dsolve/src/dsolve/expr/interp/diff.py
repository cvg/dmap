# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Forward AD and Jacobian preaccumulation across graph cuts."""

from __future__ import annotations

from typing import NamedTuple

from ..ops import STAND, FactorOps, call, interpolate

_PREDICATE = (
    "a predicate (comparison / logic op): no derivative -- the drivers give boolean "
    "nodes a zero tangent"
)


class Dual(NamedTuple):
    p: object  # the primal node
    t: object  # its tangent


class Diff(FactorOps):
    UNSUPPORTED = {
        op: _PREDICATE for op in ("lt", "le", "gt", "ge", "finite", "and", "or", "not")
    }

    def __init__(self, g):
        self.g = g
        # the graph's Build interpretation (tangents fold as they are made)
        self.b = g.build

    def add(self, a, b):
        return Dual(self.g.mk("add", (a.p, b.p)), a.t + b.t)

    def sub(self, a, b):
        return Dual(self.g.mk("sub", (a.p, b.p)), a.t - b.t)

    def mul(self, a, b):
        return Dual(self.g.mk("mul", (a.p, b.p)), a.t * b.p + a.p * b.t)

    def div(self, a, b):  # d(a/b) = (da - (a/b) db) / b
        e = self.g.mk("div", (a.p, b.p))
        return Dual(e, (a.t - e * b.t) / b.p)

    def div_rn(self, a, b):  # as div (only the rounding of the value differs)
        e = self.g.mk("div_rn", (a.p, b.p))
        return Dual(e, (a.t - e * b.t) / b.p)

    def neg(self, a):
        return Dual(self.g.mk("neg", (a.p,)), -a.t)

    def sqrt_rn(self, a):
        e = self.g.mk("sqrt_rn", (a.p,))
        return Dual(e, a.t if a.t.is_const(0) else a.t / (2.0 * e))

    def sqrt(self, a):
        e = self.g.mk("sqrt", (a.p,))
        return Dual(e, a.t / (2.0 * e))

    # THE TIE RULE: at a == b a maximum's (a minimum's) derivative is its first
    # operand's, in the order the expression was written (max and min keep that order:
    # they are not commutative, `ops.Op.commutative`). Of a maximum (a minimum), the
    # written order decides that derivative and, at +0 against -0, the sign of the zero:
    # the scalar branch and torch with a tensor first give the first operand's, numpy
    # and torch with a number first the second's. It decides neither the value nor a
    # NaN: every branch gives a NaN from either side, on scalars as on arrays
    def max(self, a, b):
        return Dual(
            self.g.mk("max", (a.p, b.p)), self.b.where(self.b.ge(a.p, b.p), a.t, b.t)
        )

    def min(self, a, b):
        return Dual(
            self.g.mk("min", (a.p, b.p)), self.b.where(self.b.le(a.p, b.p), a.t, b.t)
        )

    def rclamp(self, a, eps):  # eps is a constant: its tangent is never needed
        e = self.g.mk("rclamp", (a.p, eps.p))
        return Dual(e, -(e * e) * a.t)

    def log(self, a):
        return Dual(self.g.mk("log", (a.p,)), a.t / a.p)

    def exp(self, a):
        e = self.g.mk("exp", (a.p,))
        return Dual(e, e * a.t)

    def log1p(self, a):
        return Dual(self.g.mk("log1p", (a.p,)), a.t / (1.0 + a.p))

    def sin(self, a):
        return Dual(self.g.mk("sin", (a.p,)), self.b.cos(a.p) * a.t)

    def cos(self, a):
        return Dual(self.g.mk("cos", (a.p,)), -(self.b.sin(a.p) * a.t))

    def atan(self, a):
        return Dual(self.g.mk("atan", (a.p,)), a.t / (1.0 + a.p * a.p))

    def cube(self, a):
        return Dual(self.g.mk("cube", (a.p,)), 3.0 * a.p * a.p * a.t)

    def where(self, c, a, b):
        return Dual(self.g.mk("where", (c.p, a.p, b.p)), self.b.where(c.p, a.t, b.t))

    def detach(self, a):
        return Dual(self.b.detach(a.p), self.g.const(0.0))

    def floor(self, a):
        return Dual(self.b.floor(a.p), self.g.const(0.0))

    def texel(self, handle, x, y, w, area, layout):
        value = self.b.texel(handle.p, x.p, y.p, w.p, area.p, layout)
        return Dual(value, self.g.const(0.0))

    bilinear = interpolate

    def cast(self, a, dtype):
        return Dual(self.g.mk("cast", (a.p,), dtype), self.b.cast(a.t, dtype))

    def undist(self, px, py, k1, k2, ux, uy, component):
        """Implicit function theorem for F(u, pn, k) = D(u; k) u - pn = 0 at u = u0 =
        (ux, uy), the arguments' known solution: du = J^-1 (dpn - J_k dk), J = dF/du."""
        out = self.g.mk("undist", (px.p, py.p, k1.p, k2.p, ux.p, uy.p), component)
        k1, k2, ux, uy, d = k1.p, k2.p, ux.p, uy.p, (px.t, py.t, k1.t, k2.t)
        r2 = ux * ux + uy * uy
        D = 1.0 + k1 * r2 + k2 * (r2 * r2)
        gd = 2.0 * (k1 + 2.0 * k2 * r2)
        j00, j01, j11 = D + gd * ux * ux, gd * ux * uy, D + gd * uy * uy
        r4 = r2 * r2
        rhs0 = d[0] - (r2 * ux * d[2] + r4 * ux * d[3])
        rhs1 = d[1] - (r2 * uy * d[2] + r4 * uy * d[3])
        det = j00 * j11 - j01 * j01
        return Dual(
            out,
            (j11 * rhs0 - j01 * rhs1) / det
            if component == 0
            else (j00 * rhs1 - j01 * rhs0) / det,
        )


def tangent(h: Diff, n, dargs: list):
    return call(h, n.op, [Dual(a, d) for a, d in zip(n.args, dargs)], n.val).t


def forward(e, wrt, memo: dict | None = None):
    from ..core import toposort

    if wrt.op not in ("in", STAND):
        raise ValueError("diff: differentiate with respect to an input")
    g = e.g
    memo = {} if memo is None else memo
    zero = g.const(0.0)
    h = Diff(g)
    for n in toposort([e]):
        if n.id in memo:
            continue
        if n.op in ("in", STAND):
            memo[n.id] = g.const(1.0) if n is wrt else zero
        elif n.op == "const" or n.kind == "b":
            memo[n.id] = zero
        else:
            memo[n.id] = tangent(h, n, [memo[a.id] for a in n.args])
    return memo[e.id]
