# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Scalar operations and the protocol shared by their interpretations."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Op:
    name: str
    arity: int
    # result kind: "f" (a real) | "b" (a predicate) | "select" (the value operands')
    kind: str
    category: str  # arith | cmp | logic | select | cast | implicit
    # the arguments are interned in the order their structure decides (CSE of a + b and
    # b + a): only an op whose value (NaN included), derivative and printed text are all
    # symmetric in them (add, mul, and, or). max and min are not (`interp.diff`'s tie)
    commutative: bool = False
    # what the node's `val` is: "dtype" (cast) | "component" (undist); else None
    param: Optional[str] = None
    doc: str = ""

    @property
    def method(self) -> str:
        return self.name + "_" if self.name in ("and", "or", "not") else self.name

    @property
    def folds(self) -> bool:
        """Arithmetic, comparisons and logic fold on constants; select, cast and
        implicit ops have their own rules."""
        return self.category in ("arith", "cmp", "logic")


OPS: dict = {
    o.name: o
    for o in (
        Op("add", 2, "f", "arith", commutative=True, doc="a + b"),
        Op("sub", 2, "f", "arith", doc="a - b"),
        Op("mul", 2, "f", "arith", commutative=True, doc="a * b"),
        Op("div", 2, "f", "arith", doc="a / b"),
        Op(
            "div_rn",
            2,
            "f",
            "arith",
            doc=(
                "IEEE round-to-nearest division, unlike Triton's approximate fp32 "
                "div.full"
            ),
        ),
        Op("neg", 1, "f", "arith", doc="-a"),
        Op("sqrt", 1, "f", "arith", doc="sqrt(a)"),
        Op(
            "max",
            2,
            "f",
            "arith",
            doc="max(a, b), its operands as written (derivative: `interp.diff`)",
        ),
        Op(
            "min",
            2,
            "f",
            "arith",
            doc="min(a, b), its operands as written (derivative: `interp.diff`)",
        ),
        Op(
            "rclamp",
            2,
            "f",
            "arith",
            doc="1 / max(a, eps): the projection's safe reciprocal, differentiated as "
            "-(1 / max(a, eps))^2 da everywhere "
            "(the clamped value, as every hand-written dsolve kernel computes it); eps "
            "is a constant",
        ),
        Op("log", 1, "f", "arith", doc="natural logarithm"),
        Op("exp", 1, "f", "arith", doc="exponential"),
        Op("log1p", 1, "f", "arith", doc="log(1 + a), accurate near 0"),
        Op("sin", 1, "f", "arith", doc="sine"),
        Op("cos", 1, "f", "arith", doc="cosine"),
        Op(
            "atan",
            1,
            "f",
            "arith",
            doc="arctangent (the fisheye models' theta = atan(r))",
        ),
        Op(
            "cube",
            1,
            "f",
            "arith",
            doc="pow(a, 3) of the math library (glibc / CUDA's pow), not a * a * a "
            "(two roundings): Ceres' radius rule "
            "(levenberg_marquardt_strategy.cc StepAccepted)",
        ),
        Op("lt", 2, "b", "cmp", doc="a < b"),
        Op("le", 2, "b", "cmp", doc="a <= b"),
        Op("gt", 2, "b", "cmp", doc="a > b"),
        Op("ge", 2, "b", "cmp", doc="a >= b"),
        Op("finite", 1, "b", "cmp", doc="isfinite(a)"),
        Op("and", 2, "b", "logic", commutative=True, doc="a and b"),
        Op("or", 2, "b", "logic", commutative=True, doc="a or b"),
        Op("not", 1, "b", "logic", doc="not a"),
        Op(
            "where",
            3,
            "select",
            "select",
            doc="c ? a : b (both branches evaluated: mask before a product)",
        ),
        Op(
            "cast",
            1,
            "f",
            "cast",
            param="dtype",
            doc=(
                "a in precision `dtype` (f32 | f64): mixed-precision kernels (fp64 "
                "geometry, fp32 Jacobians at a cut)"
            ),
        ),
        Op(
            "undist",
            6,
            "f",
            "implicit",
            param="component",
            doc="u with D(u; k1, k2) u = (px, py), args (px, py, k1, k2, ux, uy): "
            "VALUE the known solution (ux, uy)[comp], "
            "DERIVATIVE the implicit-function rule; replaced by its value after "
            "differentiation (expr.strip_implicit)",
        ),
        Op("detach", 1, "f", "read", doc="value with zero address derivative"),
        Op("floor", 1, "f", "arith", doc="integer cell containing the coordinate"),
        Op("texel", 5, "f", "read", param="layout", doc="one grid sample"),
        Op("sqrt_rn", 1, "f", "arith", doc="correctly rounded binary32 square root"),
        Op("bilinear", 6, "f", "read", doc="four samples and two fractions"),
    )
}
# not operations: each driver gives constants and inputs their meaning
LEAVES = ("const", "in")
# a `jacobian` call's leaf for one of its nodes: no driver reads one (`Graph._stand_in`)
STAND = "stand-in"


def of_categories(*names: str) -> frozenset:
    return frozenset(n for n, o in OPS.items() if o.category in names)


def interpolate(self, a, b, c, d, u, v):
    """The same two horizontal lerps and one vertical lerp under Build, Eval and AD."""

    def mix(x, y, t):
        return self.add(x, self.mul(t, self.sub(y, x)))

    return mix(mix(a, b, u), mix(c, d, u), v)


def offset(x, y, width, area, layout):
    """Element offset within the selected row, on integer operands only."""
    channel, step = layout
    return (y * width + x) * step + (area * channel if step == 1 else channel)


class FactorOps:
    """One method per scalar operation; handlers implement it or declare an UNSUPPORTED
    reason. The methods are made from `OPS` (`_stub`, named `Op.method`, documented by
    `Op.doc`): each refuses until a handler overrides it."""

    UNSUPPORTED: dict = {}

    def _unsupported(self, op: str):
        why = self.UNSUPPORTED.get(op)
        if why is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement op {op!r} (and does not "
                "declare it unsupported)"
            )
        raise NotImplementedError(
            f"{type(self).__name__}: op {op!r} unsupported: {why}"
        )


def _stub(o: Op):
    """`FactorOps`' method of op `o`: it refuses (`_unsupported`); `missing` tells an
    override from it."""

    def stub(self, *args):
        return self._unsupported(o.name)

    stub.__name__, stub.__qualname__, stub.__doc__ = (
        o.method,
        f"FactorOps.{o.method}",
        o.doc,
    )
    return stub


for _o in OPS.values():
    setattr(FactorOps, _o.method, _stub(_o))
del _o


# op -> (method, takes the node's val)
_DISPATCH = {n: (o.method, o.param is not None) for n, o in OPS.items()}


def call(h: FactorOps, op: str, args, val=None):
    d = _DISPATCH.get(op)
    if d is None:
        raise KeyError(
            f"unknown expression op {op!r} (the op table: dsolve.expr.ops.OPS)"
        )
    fn = getattr(h, d[0])
    return fn(*args, val) if d[1] else fn(*args)


def missing(handler) -> list:
    """Check operation coverage, declared refusal reasons and handler method arities."""
    cls = handler if isinstance(handler, type) else type(handler)
    out = []
    uns = cls.UNSUPPORTED
    for name in uns:
        if name not in OPS:
            out.append(f"{cls.__name__}.UNSUPPORTED names {name!r}, which is not an op")
    for name, o in OPS.items():
        fn = getattr(cls, o.method)
        implemented = fn is not None and fn is not getattr(FactorOps, o.method)
        if name in uns:
            if implemented:
                out.append(
                    f"{cls.__name__}: op {name!r} both implemented and declared "
                    "unsupported"
                )
            if not str(uns[name]).strip():
                out.append(
                    f"{cls.__name__}: op {name!r} declared unsupported without a reason"
                )
            continue
        if not implemented:
            out.append(
                f"{cls.__name__}: op {name!r} neither implemented nor declared "
                "unsupported"
            )
            continue
        params = [
            p for p in inspect.signature(fn).parameters.values() if p.name != "self"
        ]
        var = any(p.kind == p.VAR_POSITIONAL for p in params)
        pos = [
            p
            for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            and p.default is p.empty
        ]
        want = o.arity + (1 if o.param is not None else 0)
        if not var and len(pos) != want:
            out.append(
                f"{cls.__name__}.{o.method}: takes {len(pos)} operands, op {name!r} "
                f"has {want}"
            )
    return out


__all__ = [
    "Op",
    "OPS",
    "LEAVES",
    "STAND",
    "FactorOps",
    "call",
    "of_categories",
    "missing",
]
