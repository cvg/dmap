# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres' robust losses: functions rho(s) of a residual's squared norm s, applied by
IRLS or by Ceres' Corrector.

(rho, rho', rho'') follow Ceres' loss_function.cc and the residual / Jacobian correction
its corrector.cc. A factor's cost is 1/2 weight rho(s). An invalid residual (a point
behind its camera) costs what the loss's `invalid` rule says.

A loss is a subclass of `Loss` that owns its name (`kind`), its formula
(`rho(s, a, b)`), its parameters (its fields) and its curvature (`curved`: rho'' can
be > 0, where Ceres' Corrector differs from IRLS). `Loss(kind, a, b, rule, invalid)`
builds the subclass whose `kind` it names.
"""

from __future__ import annotations

import copy
import functools
import itertools
import math
import weakref
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import ClassVar

from dsolve.errors import Refused, refuse_setting
from dsolve.expr import (
    Graph,
    atan,
    digest,
    gt,
    land,
    le,
    log,
    maximum,
    minimum,
    sqrt,
    where,
)
from dsolve.expr.core import Expr, replay, replace as substitute, toposort

RULES = ("irls", "corrector")
_UNSET = object()


@dataclass(frozen=True)
class Runtime:
    """A named loss parameter. Each solve starts at value unless overridden."""

    name: str
    value: float = field(metadata={"key": False, "bind": "data"})

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise refuse_setting("Runtime", repr(self.name), "a name", "give a name")
        _positive(self.name, self.value, cap=True)

    def __float__(self):
        raise refuse_setting(
            self.name,
            repr(self),
            "a literal",
            "use Runtime only for a loss scale or cap",
        )


def _positive(name, value, cap=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not value > 0
        or (not cap and not math.isfinite(value))
    ):
        want = "a positive cap" if cap else "a finite scale > 0"
        raise refuse_setting(name, repr(value), want, "set " + want)


def _raw(x):
    return x.value if isinstance(x, Pixels) else x


def _start(x):
    x = _raw(x)
    if isinstance(x, Expr):
        return x
    return float(x.value if isinstance(x, Runtime) else x)


def _parameters(cls):
    """The dataclass declares rho's arguments. A cap takes the width's place."""
    return tuple(
        f for f in fields(cls) if f.name in ("a", "b") or f.metadata.get("cap")
    )


def _arguments(loss):
    if not is_dataclass(loss):
        return loss.a, loss.params[1]
    args = _parameters(type(loss))
    return loss.a, getattr(loss, args[1].name) if len(args) > 1 else 0.0


@dataclass(frozen=True)
class Pixels:
    """A scale or cap measured in original-image pixels. Only a cap may be infinite."""

    value: float | Runtime

    def __post_init__(self):
        if not isinstance(self.value, Runtime) and not self.value > 0:
            raise refuse_setting(
                "Pixels",
                repr(self.value),
                "a finite scale > 0",
                "set a finite scale > 0",
            )

    def __float__(self):
        return float(self.value)


class _ByKind(type):
    """Calling `Loss` itself builds the loss its `kind` names (`_named`); a subclass is
    built as itself."""

    def __call__(cls, *args, **kwargs):
        return (
            _named(*args, **kwargs)
            if cls is Loss
            else super().__call__(*args, **kwargs)
        )


@dataclass(frozen=True)
class Loss(metaclass=_ByKind):
    """A robust loss (build one with CauchyLoss, HuberLoss, ..., or Loss(kind, a, b,
    rule, invalid)): its scale `a` (a number, or `Pixels(...)` on a reprojection, whose
    residual is in pixels: the wrapper is kept so the problem can check the unit),
    `rule` ("irls": weights rho'; "corrector": Ceres' Corrector) and `invalid`, what an
    invalid row (e.g. a point behind its camera) costs: "zero" nothing (the row leaves
    the merit, sum weight rho), "ceiling" the cost of a residual of norm 5 a (rho(25
    a^2) in the merit, 1/2 weight rho(25 a^2) in Ceres' cost), both with zero
    derivatives. `invalid` has no default: None (unset) is accepted only on a factor
    whose residual is always valid (`Problem.add` records "zero" there and refuses None
    elsewhere).

    A subclass names itself (`kind`), gives `rho(s, a, b)` and says whether rho'' can
    be > 0 (`curved`; a loss that does not say is taken as curved: Ceres' Corrector then
    applies under rule "corrector")."""

    kind: ClassVar[str]
    curved: ClassVar[bool] = True
    a: float | Pixels | Runtime
    rule: str = field(default="irls", kw_only=True, metadata={"bind": "both"})
    invalid: str | None = field(default=None, kw_only=True)
    # (out of the dataclass walk of a key, and of the binding-time inputs when unset:
    # the keys and signatures made before it hold. Set, it moves both through
    # `describe` and the expression.)
    merit_cap: str | None = field(
        default=None, kw_only=True, metadata={"key": False, "omit_default": True}
    )

    def __post_init__(self):
        named = {f.name for f in _parameters(type(self))}
        for f in fields(self):
            x = getattr(self, f.name, None)
            if isinstance(_raw(x), Runtime) and f.name not in named:
                raise refuse_setting(
                    f"{type(self).__name__}.{f.name}",
                    repr(x),
                    f"a literal, or a run-time value in one of {sorted(named)}",
                    "declare the run-time width as the field b",
                )
        if not math.isfinite(_start(self.a)) or _start(self.a) <= 0:
            raise refuse_setting(
                f"{type(self).__name__}.a",
                repr(self.a),
                "a finite scale > 0",
                "set a finite scale > 0",
            )
        if self.rule not in RULES:
            raise refuse_setting(
                f"{type(self).__name__}.rule",
                repr(self.rule),
                f"one of {RULES}",
                f"choose one of {RULES}",
            )
        if self.invalid not in (None, "zero", "ceiling"):
            raise refuse_setting(
                f"{type(self).__name__}.invalid",
                repr(self.invalid),
                "None, 'zero' or 'ceiling'",
                "choose 'zero' or 'ceiling'",
            )
        if self.merit_cap not in (None, "ceiling"):
            raise refuse_setting(
                f"{type(self).__name__}.merit_cap",
                repr(self.merit_cap),
                "None or 'ceiling'",
                "choose None or 'ceiling'",
            )
        if self.merit_cap == "ceiling" and (
            self.invalid != "ceiling" or self.rule != "irls"
        ):
            raise refuse_setting(
                f"{type(self).__name__}.merit_cap",
                f"'ceiling' with invalid={self.invalid!r}, rule={self.rule!r}",
                "merit_cap='ceiling' requires invalid='ceiling' and rule='irls'",
                "set invalid='ceiling' and rule='irls'",
            )

    @staticmethod
    def rho(s, a, b) -> tuple:
        """(rho, rho', rho'') at s for scale a and width b (no weight)."""
        raise NotImplementedError("a Loss subclass gives rho(s, a, b)")

    @property
    def params(self) -> tuple:
        """(a, b) as `rho` takes them: the scale as a number, and the dead zone's width
        (0 for the other losses)."""
        a, b = _arguments(self)
        return _start(a), _start(b)

    @property
    def slots(self):
        """Named arguments of rho, by position. Only a cap accepts infinity."""
        return {
            i: x
            for i, f in enumerate(_parameters(type(self)))
            if isinstance(x := _raw(getattr(self, f.name)), Runtime)
        }

    @property
    def unit(self) -> str | None:
        return "pixels" if isinstance(self.a, Pixels) else None

    def describe(self) -> dict:
        """The problem signature's form of the loss: its kind, a, b, rule and invalid
        rule, and its math -- `curved` and the digest of `evaluate` over a symbolic s
        and validity -- so two losses that share a kind and settings but not a formula
        (a class defined again in a notebook) never share a signature, nor the compiled
        math keyed by it. The kind is a label."""
        a, b = _arguments(self)
        d = {
            "type": "Loss",
            "kind": self.kind,
            "a": a,
            "b": b,
            "rule": self.rule,
            "invalid": self.invalid,
            "curved": self.curved,
            "expression": _expression_digest(self),
        }
        cap = _merit_cap(self)
        return d | ({"merit_cap": cap} if cap is not None else {})

    def evaluate(self, s, valid=True) -> tuple:
        """(rho, rho', rho''); sanitize invalid s before evaluating any branch."""
        return self._evaluate(s, valid, self.rho)

    def weighted_rows(self, r, valid, weight, *, projection=False):
        """The weighted solve terms or their raw-row projection."""
        positive = weight > 0
        active = valid & positive
        masked = r.where(active[:, None], 0.0)
        w = weight.clamp_min(0.0)
        rho = self.evaluate((masked * masked).sum(1), valid)
        cost = w * where(positive, rho[0], 0.0)
        if projection:
            rate = where(active, rho[1], 0.0)
            return dict(r=r, valid=valid, weight=weight, rho1=rate, cost=0.5 * cost)
        return masked, active, w, rho, cost

    def _evaluate(self, s, valid, rho) -> tuple:
        if self.invalid is None and valid is not True:
            raise ValueError(
                f"{self.kind} loss: set invalid='zero' (an invalid row leaves the "
                "cost) or "
                "invalid='ceiling' (it costs 1/2 weight rho(25 a^2), as a residual of "
                "norm 5 a) on a residual that can be invalid"
            )
        a, b = self.params
        r0, r1, r2 = rho(where(valid, s, 0.0), a, b)
        live = (
            self.at
            if rho == self.rho and not isinstance(a, Expr) and not isinstance(b, Expr)
            else lambda s: rho(s, a, b)
        )
        ceiling = live(25.0 * a * a)[0] if self.invalid == "ceiling" else 0.0
        r0_valid = minimum(r0, ceiling) if _merit_cap(self) == "ceiling" else r0
        return (
            where(valid, r0_valid, ceiling),
            where(valid, r1, 0.0),
            where(valid, r2, 0.0),
        )

    def at(self, s: float) -> list:
        """(rho, rho', rho'') at a Python scalar s as the loss's graph means them (True
        + True is their or): a fresh trace of rho at the current parameters."""
        g = Graph()
        rho = self.rho(g.input("s"), *self.params)
        return replay([g.lift(x) for x in rho], {"s": s})

    def correct(self, r: list, J: list, valid=True, weight=1.0) -> tuple:
        """Correct residual/Jacobian rows; mask BEFORE products to prevent invalid
        overflow/NaN."""
        r = [where(valid, x, 0.0) for x in r]
        J = [[where(valid, x, 0.0) for x in row] for row in J]
        sq = r[0] * r[0]
        for x in r[1:]:
            sq = sq + x * x
        _, r1, r2 = self.evaluate(sq, valid)
        return correct(
            r, J, weight * r1, weight * r2, self.rule == "corrector" and self.curved
        )


@dataclass(frozen=True)
class TrivialLoss(Loss):
    """No robustness: rho(s) = s (least squares). Its scale `a` sets only the cost of an
    invalid row under invalid="ceiling", rho(25 a^2)."""

    kind = "trivial"
    curved = False
    a: float | Pixels | Runtime = 1.0

    @staticmethod
    def rho(s, a, b) -> tuple:
        return s, 1.0, 0.0


@dataclass(frozen=True)
class HuberLoss(Loss):
    """Ceres' Huber loss of scale `a`: rho(s) = s for s <= a^2, else 2 a sqrt(s) -
    a^2."""

    kind = "huber"
    curved = False

    @staticmethod
    def rho(s, a, b) -> tuple:
        a2 = a * a
        big = gt(s, a2)
        safe_s = where(big, s, 1.0)
        rs = sqrt(safe_s)
        r1 = where(big, a / rs, 1.0)
        return where(big, 2.0 * a * rs - a2, s), r1, where(big, -0.5 * r1 / safe_s, 0.0)


@dataclass(frozen=True)
class SoftLOneLoss(Loss):
    """Ceres' soft L1 loss of scale `a`: rho(s) = 2 a^2 (sqrt(1 + s / a^2) - 1)."""

    kind = "soft_l1"
    curved = False

    @staticmethod
    def rho(s, a, b) -> tuple:
        a2 = a * a
        c = 1.0 / a2
        sum_ = 1.0 + s * c
        tmp = sqrt(sum_)
        r1 = 1.0 / tmp
        return 2.0 * a2 * (tmp - 1.0), r1, -(c * r1) / (2.0 * sum_)


@dataclass(frozen=True)
class CauchyLoss(Loss):
    """Ceres' Cauchy loss of scale `a`: rho(s) = b log(1 + s c), b = a^2, c = 1 / b, in
    Ceres' operation order (the log of the sum, not log1p). In fp32 the sum rounds to 1
    once s c is below about 6e-8, so on noise-free data the dense star route's fp32
    merit reads exactly 0 per term below about 5e-4 px at a = 2 px and the solve may
    stop on function_tolerance early; solve with device="cpu" (fp64) for
    known-answer tests."""

    kind = "cauchy"
    curved = False

    @staticmethod
    def rho(s, a, b) -> tuple:
        # Ceres' CauchyLoss (loss_function.cc): b log(1 + s c), b = a^2, c = 1 / b --
        # the log of the sum, not log1p, in every factor (the kernels evaluate the same
        # operations in the same order).
        a2 = a * a
        c = 1.0 / a2
        sum_ = 1.0 + s * c
        inv = 1.0 / sum_
        return a2 * log(sum_), inv, -c * inv * inv


@dataclass(frozen=True)
class CappedCauchyLoss(Loss):
    """Cauchy through norm cap, constant beyond it. Invalid ceiling charges
    rho(min(5 a, cap)^2), with both derivatives zero. Infinity removes the cap."""

    kind = "capped_cauchy"
    curved = False
    cap: float | Pixels | Runtime = field(metadata={"cap": True})

    def __post_init__(self):
        super().__post_init__()
        _positive(f"cap {self.cap!r}", _start(self.cap), cap=True)
        if isinstance(self.a, Pixels) != isinstance(self.cap, Pixels):
            raise refuse_setting("cap", repr(self.cap), "the scale's unit", "match a")

    @staticmethod
    def rho(s, a, b):
        if isinstance(b, (int, float)) and b == math.inf:
            return CauchyLoss.rho(s, a, b)
        capped = gt(s, b * b)
        cost, rate, curvature = CauchyLoss.rho(where(capped, b * b, s), a, b)
        return cost, where(capped, 0.0, rate), where(capped, 0.0, curvature)


@dataclass(frozen=True)
class ArctanLoss(Loss):
    """Ceres' arctan loss of scale `a`: rho(s) = a atan(s / a) (here `a` is in squared
    units, unlike Cauchy's)."""

    kind = "arctan"
    curved = False

    @staticmethod
    def rho(s, a, b) -> tuple:
        bb = 1.0 / (a * a)
        inv = 1.0 / (1.0 + s * s * bb)
        return a * atan(s / a), inv, -2.0 * s * bb * inv * inv


@dataclass(frozen=True)
class DeadZoneHuberLoss(Loss):
    """A Huber loss with a dead zone of width `b`: with t = sqrt(s), rho = 0 for t <= a,
    (t - a)^2 for a < t <= a + b, and 2 b (t - a) - b^2 beyond. It is the one loss with
    rho'' > 0, so the one where rule "corrector" (Ceres' Corrector) differs from
    "irls"."""

    kind = "dead_zone_huber"
    curved = True
    b: float

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.b) or self.b < 0:
            raise refuse_setting(
                "DeadZoneHuberLoss.b",
                repr(self.b),
                "a finite width >= 0",
                "set a finite width >= 0",
            )

    @staticmethod
    def rho(s, a, b) -> tuple:
        # the masking rule (`factors.objectives.base`): a safe operand selected before
        # the sqrt and the divisions
        positive = gt(s, a * a)
        t = sqrt(where(positive, s, 1.0))
        u = t - a
        inner = land(positive, land(gt(u, 0.0), le(u, b)))
        outer = land(positive, gt(u, b))
        r0 = where(inner, u * u, where(outer, 2.0 * b * u - b * b, 0.0))
        d1t = where(inner, 2.0 * u, where(outer, 2.0 * b, 0.0))
        d2t = where(inner, 2.0, 0.0)
        return r0, d1t / (2.0 * t), (d2t - d1t / t) / (4.0 * t * t)


def _expression_digest(loss: Loss) -> str:
    """The digest of the same stored trace the IR executors evaluate."""
    return recorded(loss).digest


@dataclass(frozen=True)
class _RecordedLoss:
    """A loss's stored expression and settings, as the IR evaluates them."""

    roots: tuple
    invalid: str | None
    rule: str
    curved: bool
    scalars: tuple = ()
    feed: dict = field(default_factory=dict)

    def bound(self, feed):
        return replace(self, feed=feed) if self.scalars else self

    @functools.cached_property
    def digest(self) -> str:
        return digest(list(self.roots))

    def evaluate(self, s, valid=True) -> tuple:
        return tuple(replay(self.roots, self.feed | {"s": s, "valid": valid}))

    correct = Loss.correct
    weighted_rows = Loss.weighted_rows


_RECORDED: dict = {}  # identity and liveness: equal losses keep separate runs


def recorded(loss) -> _RecordedLoss:
    """Own one symbolic run of the loss."""
    entry = _RECORDED.get(id(loss))
    owner = entry[0] if entry is not None else None
    owner = owner() if isinstance(owner, weakref.ReferenceType) else owner
    if owner is not loss:
        g = Graph()
        s = g.input("s")
        valid = True if loss.invalid is None else g.input("valid", kind="b")
        scalars, feed = (), {}
        if slots := getattr(loss, "slots", None):
            # A single trace. Cut every phase-only operand at its first row use.
            s = g.input("row_s", ("row",))
            valid = (
                True if loss.invalid is None else g.input("row_valid", ("row",), "b")
            )
            # Trace the user's evaluator on a symbolic copy of the validated loss.
            symbolic = copy.copy(loss)
            for i, x in slots.items():
                name = _parameters(type(loss))[i].name
                value = g.input("value." + x.name)
                if isinstance(unit := getattr(loss, name), Pixels):
                    wrapped = copy.copy(unit)
                    object.__setattr__(wrapped, "value", value)
                    value = wrapped
                object.__setattr__(symbolic, name, value)
            try:
                out = [g.lift(x) for x in symbolic.evaluate(s, valid)]
            except (TypeError, ValueError, AttributeError) as e:
                raise refuse_setting(
                    type(loss).__name__,
                    repr(tuple(x.name for x in slots.values())),
                    f"symbolic evaluate and params ({e})",
                    "use expression operations or literals",
                ) from e
            edges = dict.fromkeys(
                a
                for n in toposort(out)
                if n.level
                for a in n.args
                if not a.level and a.op != "const"
            )
            edges.update((n, None) for n in out if not n.level and n.op != "const")
            scalars = tuple(("Loss_" + digest([e])[:20], e) for e in edges)
            swap = {e.id: g.input(name) for name, e in scalars}
            swap[s.id] = g.input("s")
            if valid is not True:
                swap[valid.id] = g.input("valid", kind="b")
            out = substitute(out, swap)
            feed = _scalars(scalars, {x.name: x.value for x in slots.values()})
        elif type(loss).evaluate is Loss.evaluate:
            roots = [g.lift(x) for x in loss.rho(where(valid, s, 0.0), *loss.params)]
            rho = lambda s, a, b: replay(roots, {"s": s, "valid": True})  # noqa: E731
            out = loss._evaluate(s, valid, rho)
        else:  # an overridden evaluator owns its formula, including invalid rows
            out = loss.evaluate(s, valid)
        roots = tuple(g.lift(x) for x in out)
        try:
            ref = weakref.ref(loss, lambda _, k=id(loss): _RECORDED.pop(k, None))
        except TypeError:
            ref = loss  # A loss without weak-reference support lives for the process.
        trace = _RecordedLoss(
            roots, loss.invalid, loss.rule, loss.curved, scalars, feed
        )
        if slots and type(loss).__module__ != __name__:
            _match_literal(loss, trace, slots)
        _RECORDED[id(loss)] = ref, trace
    return _RECORDED[id(loss)][1]


def _match_literal(loss, trace, slots):
    """Refuse a user's loss whose trace differs from the same loss with literals, at
    the start values and away from them. A number computed before the trace (in
    `__post_init__` or a cache) stays at the start values."""
    names = {i: _parameters(type(loss))[i].name for i in slots}
    for factor in (1.0, 0.75):
        values = {x.name: factor * x.value for x in slots.values()}
        literal = {
            names[i]: type(u)(values[x.name])
            if isinstance(u := getattr(loss, names[i]), Pixels)
            else values[x.name]
            for i, x in slots.items()
        }
        try:
            twin = replace(loss, **literal)
        except Refused:  # (the loss's own bound on its parameters)
            continue
        want, got = recorded(twin), trace.bound(_scalars(trace.scalars, values))
        checked = (True,) if loss.invalid is None else (True, False)
        for s, valid in itertools.product((0.0, 0.01, 0.5, 2.0, 30.0, 1e4), checked):
            at = s * _start(twin.a) ** 2, valid
            for x, y in zip(got.evaluate(*at), want.evaluate(*at), strict=True):
                if x != y and not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12):
                    raise refuse_setting(
                        type(loss).__name__,
                        repr(tuple(values)),
                        "the formula of the same loss with literal values",
                        "read the run-time value inside evaluate, params or rho",
                    )


def _scalars(scalars, values):
    env = {"value." + k: float(v) for k, v in values.items()}
    return dict(zip((k for k, _ in scalars), replay([e for _, e in scalars], env)))


def starts(losses):
    """Merge names across factors, including shared scale and cap names."""
    out = {}
    for loss in losses:
        for slot in getattr(loss, "slots", {}).values():
            if out.setdefault(slot.name, slot.value) != slot.value:
                raise refuse_setting(
                    slot.name, repr(slot), "one start value", "match the starts"
                )
    return out


class LossValues:
    """Scene-owned scalar bindings shared by the row, fold and merit readers."""

    def __init__(self, losses, phases):
        self.defaults = starts(losses)
        self.phases = phases
        self.traces = [recorded(x) for x in losses if getattr(x, "slots", None)]
        self.finite = {
            s.name
            for x in losses
            for i, s in getattr(x, "slots", {}).items()
            if not _parameters(type(x))[i].metadata.get("cap")
        }
        for name in self.finite:
            _positive(name, self.defaults[name])
        self.values = self.defaults
        self.feed = {k: v for t in self.traces for k, v in t.feed.items()}
        self.schedule()

    def schedule(self, values=()):
        def update(old, given):
            for k, v in dict(given).items():
                if k not in self.defaults:
                    raise refuse_setting(
                        "values",
                        repr(k),
                        f"declared Runtime names {sorted(self.defaults)}",
                        "declare the name",
                    )
                _positive(k, v, cap=k not in self.finite)
            return old | dict(given)

        current = update(self.defaults, values)
        steps, ran = [], []
        for p in self.phases:
            new = update(current, p.values)
            if p.iterations:
                if not ran and (unused := dict(values).keys() & dict(p.values).keys()):
                    raise refuse_setting(
                        "Params.values",
                        repr(sorted(unused)),
                        "overridden before use by the first active phase",
                        "set these names in Phase.values",
                    )
                current = new
                ran.append(current)
            steps.append(current)
        self.steps = steps or [current]
        self.ran = ran if steps else [current]

    def enter(self, k):
        self.values = self.steps[k]
        for t in self.traces:
            self.feed.update(_scalars(t.scalars, self.values))

    def at(self, values) -> dict:
        """The feed under `values`, the resolved names of one phase (a solution's
        `Provenance.loss_values`): a name the scene does not declare is refused."""
        if unknown := sorted(set(values) - set(self.defaults)):
            raise refuse_setting(
                "the solution's loss values",
                repr(unknown),
                f"declared Runtime names {sorted(self.defaults)}",
                "query a solution of this scene",
            )
        values = self.defaults | dict(values)
        feed = dict(self.feed)
        for t in self.traces:
            feed.update(_scalars(t.scalars, values))
        return feed


def _merit_cap(loss) -> str | None:
    """`loss.merit_cap`. The IR takes any object with a Loss's fields and methods:
    one without the field has no cap."""
    return loss.merit_cap if hasattr(loss, "merit_cap") else None


def _named(
    kind="trivial", a=_UNSET, b=_UNSET, rule="irls", invalid=None, merit_cap=None
) -> Loss:
    """`Loss(kind, a, b, rule, invalid)`: the subclass whose `kind` is `kind` (a
    subclass that sets its own `kind`), built with `a` when given and `b` when it has a
    width (b must be 0 for the others)."""
    losses = _losses(Loss)
    found = [c for c in losses if c.kind == kind]
    if not found:
        kinds = tuple(c.kind for c in losses)
        raise refuse_setting(
            "Loss.kind", repr(kind), f"one of {kinds}", f"choose one of {kinds}"
        )
    if len(found) > 1:
        raise refuse_setting(
            "Loss.kind",
            repr(kind),
            f"the kind of {', '.join(c.__qualname__ for c in found)}",
            "give each its own kind",
        )
    (cls,) = found
    kw = {} if a is _UNSET else {"a": a}
    args = _parameters(cls)
    if len(args) > 1:
        width = args[1]
        if b is not _UNSET:
            kw[width.name] = b
        elif width.metadata.get("cap"):
            raise refuse_setting("Loss.b", "missing cap", "a cap", "pass b=cap")
        else:
            kw[width.name] = 0.0
    elif b is not _UNSET and b != 0:
        wide = " or ".join(c.kind for c in losses if len(_parameters(c)) > 1)
        raise refuse_setting(
            "Loss.b",
            f"{b!r} with kind={kind!r}",
            f"0 for losses other than {wide}",
            f"set 0 for losses other than {wide}",
        )
    return cls(**kw, rule=rule, invalid=invalid, merit_cap=merit_cap)


def _losses(cls) -> list:
    """The subclasses of `cls` that name themselves (set `kind`), in definition order,
    depth first."""
    out = []
    for c in cls.__subclasses__():
        out += ([c] if "kind" in vars(c) else []) + _losses(c)
    return out


def correct(r: list, J: list, rho1, rho2, curved: bool = True) -> tuple:
    """Ceres' Corrector on one block: rows r (list), Jacobian rows J (list of lists over
    the block's columns) -> (r', J'). `curved` False (no kind with rho'' > 0): the plain
    sqrt(rho') scaling, statically."""
    nonpositive = le(rho1, 0.0)
    sqrt_rho1 = where(nonpositive, 0.0, sqrt(where(nonpositive, 1.0, rho1)))
    if not curved:
        return [sqrt_rho1 * x for x in r], [[sqrt_rho1 * x for x in row] for row in J]
    sq = r[0] * r[0]
    for x in r[1:]:
        sq = sq + x * x
    use = land(land(gt(sq, 0.0), gt(rho2, 0.0)), gt(rho1, 0.0))
    D = where(use, 1.0 + 2.0 * sq * rho2 / where(gt(rho1, 0.0), rho1, 1.0), 1.0)
    alpha = where(use, 1.0 - sqrt(maximum(D, 0.0)), 0.0)
    res_scale = sqrt_rho1 / (1.0 - alpha)
    a_sq = where(use, alpha / where(gt(sq, 0.0), sq, 1.0), 0.0)
    ncol = len(J[0]) if J else 0
    rTJ = []
    for c in range(ncol):
        acc = r[0] * J[0][c]
        for k in range(1, len(r)):
            acc = acc + r[k] * J[k][c]
        rTJ.append(acc)
    Jc = [
        [sqrt_rho1 * (J[k][c] - a_sq * r[k] * rTJ[c]) for c in range(ncol)]
        for k in range(len(r))
    ]
    return [res_scale * x for x in r], Jc
