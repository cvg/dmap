# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Ceres' TrustRegionMinimizer policy over injected operations and named state.

Costs and model decreases use Ceres units: 1/2 sum(weight * rho).
See trust_region_minimizer.cc: ComputeTrustRegionStep, HandleInvalidStep,
ParameterToleranceReached, FunctionToleranceReached, IsStepSuccessful and
FinalizeIterationAndCheckIfMinimizerCanContinue; trust_region_step_evaluator.cc:
StepQuality; levenberg_marquardt_strategy.cc: StepAccepted / StepRejected /
StepIsInvalid.
"""

from __future__ import annotations

import math
from collections import namedtuple
from dataclasses import dataclass
from typing import Callable

from .lm import DampingOps

COUNTERS = ("invalid_total", "solve_failures")
PARAMS = (
    "gradient_tolerance",
    "parameter_tolerance",
    "function_tolerance",
    "min_relative_decrease",
    "max_trust_region_radius",
    "min_trust_region_radius",
    "third",
    "max_num_consecutive_invalid_steps",
    "max_num_iterations",
)
TERMINATIONS = (
    "max_iterations",
    "gradient_tolerance",
    "max_consecutive_invalid_steps",
    "parameter_tolerance",
    "function_tolerance",
    "min_radius",
)
TERMINATION_TYPES = dict(
    zip(
        TERMINATIONS,
        (
            "NO_CONVERGENCE",
            "CONVERGENCE",
            "FAILURE",
            "CONVERGENCE",
            "CONVERGENCE",
            "CONVERGENCE",
        ),
    )
)
INVALID_CAUSES = ("", "linear_solver_failure", "model_decrease", "non_finite_step") + (
    "non_finite_linearization",
)
#: the point an accepted step left, kept until the next one (`decide`, `undo`): held
#: (1.0: the route's previous buffers hold that point), its cost, radius, v, gradient
#: and consecutive invalid count
SNAPSHOT = ("held", "prev_cost", "prev_radius", "prev_v", "prev_g", "prev_invalid")
# The packed form a device carrier holds (dsolve.runtime.trust_region): the state, the step
# summary the stages write (`solved` 1.0 / 0.0), the decision's flags and the iteration
# table's columns, each a vector in this order.
STATE = (
    "cost",
    "radius",
    "v",
    "it",
    "accepted",
    "invalid",
    "n_rec",
    "active",
    "term",
) + (*COUNTERS, *SNAPSHOT)
PACKED = ("g_max", "model", "cost", "step_norm", "x_norm", "solved", "finite")
#: each PACKED entry's value before a route writes it
PACKED_DEFAULTS = {n: 1.0 if n == "finite" else 0.0 for n in PACKED}
#: each PACKED entry's index (`sc[P.model]`), plain ints: a device kernel adds them to a
#: pointer
P = namedtuple("PackedIndex", PACKED)(*range(len(PACKED)))
FLAGS = ("good", "rec", "live", "stop", "back")
TABLE = (
    "cost",
    "cost_change",
    "relative_decrease",
    "trust_region_radius",
    "gradient_max_norm",
    "step_norm",
    "step_is_valid",
    "step_is_successful",
    "invalid_cause",
)
DBL_MAX = 1.7976931348623157e308


@dataclass(frozen=True)
class Ops(DampingOps):
    """A value language: predicates (`land`, `lor`, `lnot`, `lt`, `le`, `gt`, `nonzero`:
    x != 0 for a flag that is never NaN, `finite`), `where`, and real arithmetic beyond
    + - * (`div`, `abs`, `cube`: pow(x, 3), the C library's pow -- not x x x, which
    rounds twice; `sqrt`, `maximum`, `minimum`: the damping's, `lm.DampingOps`); `big`:
    its floating type's largest value, Ceres' failed-evaluation cost (DBL_MAX; FLT_MAX
    on fp32 lanes); `total`: the sum of an iterable of numbers, CPython's float sum (the
    builtin, compensated since 3.12) on every law."""

    where: Callable
    land: Callable
    lor: Callable
    lnot: Callable
    lt: Callable
    le: Callable
    gt: Callable
    nonzero: Callable
    finite: Callable
    div: Callable
    abs: Callable
    cube: Callable
    big: float = DBL_MAX
    total: Callable = sum


@dataclass(frozen=True)
class Step:
    """A step in Ceres cost units. g_max is the projected gradient inf-norm; model is
    -(J dx)'(r + J dx / 2); cost is the candidate cost; step_norm and x_norm are AMBIENT
    norms over the free blocks. solved is a predicate. finite (optional): a value finite
    where the linearization at the committed point is, its raw gradient and its system's
    diagonal before any projection (a bound can hide a non-finite gradient from g_max:
    `decide`'s undo reads both)."""

    model: object
    cost: object
    solved: object
    g_max: object = None
    step_norm: object = None
    x_norm: object = None
    finite: object = None


def step_valid(solved, model, ops: Ops):
    """Ceres' step validity (ComputeTrustRegionStep: the linear solve succeeded and
    model_cost_change_ > 0 -- NaN fails, +inf passes): what a route's projected line
    search runs on."""
    o = ops
    return o.land(solved, o.gt(model, 0.0))


def nan_max(a, b, ops: Ops):
    """max(a, b) with a NaN in either propagating (torch.maximum's: a NaN gradient never
    reads as converged), written with comparisons only (`le(b, b)` is false exactly for
    a NaN b; Triton's tl.maximum would drop it)."""
    o = ops
    return o.where(o.le(b, b), o.where(o.gt(b, a), b, a), b)


def decide(s: Step, x: dict, p: dict, ops: Ops) -> dict:
    """Decide once from named state x and options p (PARAMS), without mutating either.
    State requires cost, radius, v, active, accepted, invalid; counters, it, n_rec and
    term are optional. Merge returned state fields into x, retaining absent optional
    counters. good commits; rec records a row; active permits the next iteration. stop
    excludes the iteration cap, which clears active. Failed evaluations use Ops.big, not
    an invalid step. With a snapshot in x (`SNAPSHOT`, a route that keeps the point an
    accept left): back where the committed point's gradient is not finite and an accept
    reached it, which undoes that accept (`undo`, no step taken: its row rewritten,
    n_rec and it kept) and restores the point before it."""
    o = ops
    if "held" not in x:
        return _decide(s, x, p, o)
    back = o.land(o.land(x["active"], o.nonzero(x["held"])), o.lnot(finite_point(s, o)))
    out = _decide(s, {**x, "active": o.land(x["active"], o.lnot(back))}, p, o)
    u = undo(x, o)
    inv_stop, r_stop = (o.land(back, k) for k in undo_stops(u, p, o))
    for n, v in u.items():
        out[n] = o.where(back, v, out.get(n, x[n]))
    good = out["good"]
    for n in ("cost", "radius", "v", "invalid"):  # an accept keeps the point it leaves
        out["prev_" + n] = o.where(good, x[n], x["prev_" + n])
    out["prev_g"] = o.where(good, s.g_max, x["prev_g"])  # (its gradient)
    out["held"] = o.where(good, 1.0, out["held"])
    out["back"], out["stop"] = back, o.lor(out["stop"], o.lor(inv_stop, r_stop))
    if "n_rec" in x:
        out["rec"] = o.lor(out["rec"], back)
        out["active"] = o.where(back, o.lnot(o.lor(inv_stop, r_stop)), out["active"])
    if "term" in x:
        code = o.where(inv_stop, 2.0, o.where(r_stop, 5.0, out["term"]))
        out["term"] = o.where(back, code, out["term"])
    return out


def finite_point(s: Step, ops: Ops):
    """The committed point's linearization is finite (`Step.finite` and g_max)."""
    o = ops
    ok = o.finite(s.g_max)
    return ok if s.finite is None else o.land(ok, o.finite(s.finite))


def undo_stops(u: dict, p: dict, ops: Ops) -> tuple:
    """(HandleInvalidStep's stop, the min radius' stop) at the undone state u (`undo`):
    an undone accept is an invalid step."""
    o = ops
    return (
        o.lnot(o.lt(u["invalid"], p["max_num_consecutive_invalid_steps"])),
        o.le(u["radius"], p["min_trust_region_radius"]),
    )


def undo(x: dict, ops: Ops) -> dict:
    """The state where the last accepted step is undone (the point it reached has a
    linearization that is not finite): the point before it (`SNAPSHOT`), its radius
    shrunk as an invalid step shrinks it, the step invalid (one more after the count the
    accept reset: `undo_stops`) and no longer accepted, the snapshot spent."""
    o = ops
    out = dict(
        cost=x["prev_cost"],
        radius=o.div(x["prev_radius"], x["prev_v"]),
        v=x["prev_v"] * 2.0,
        invalid=x["prev_invalid"] + 1,
        accepted=x["accepted"] - 1,
        held=0.0,
    )
    if "invalid_total" in x:
        out["invalid_total"] = x["invalid_total"] + 1
    return out


def undone_row(row: dict, x: dict) -> dict:
    """The row of an accepted step undone (`undo`, state x after it): invalid as
    `non_finite_linearization`, the cost, radius and gradient of the point restored.
    An undo inside the loop (`decide`'s back) consumes one of the phase's scheduled
    outers without advancing the recorded iteration (n_rec and it kept): a phase whose
    accepts are undone ends its outers with fewer recorded rows than it ran."""
    return {
        **row,
        **dict.fromkeys(("cost_change", "relative_decrease", "step_norm"), 0.0),
        **dict.fromkeys(("step_is_valid", "step_is_successful"), 0.0),
        "cost": x["cost"],
        "trust_region_radius": x["radius"],
        "gradient_max_norm": x["prev_g"],
        "invalid_cause": float(INVALID_CAUSES.index("non_finite_linearization")),
    }


def _decide(s: Step, x: dict, p: dict, ops: Ops) -> dict:
    """`decide` without a snapshot."""
    o = ops
    active = x["active"]
    out: dict = {}
    # the gradient tolerance at the current linearization (the iteration is not counted)
    act = o.land(active, o.lnot(o.le(s.g_max, p["gradient_tolerance"])))
    g_stop = o.land(active, o.lnot(act))
    # then the min radius a successful step (or the start) left: Finalize's check after
    # the gradient's (a rejected or invalid step's stopped its own iteration)
    r0_stop = o.land(act, o.le(x["radius"], p["min_trust_region_radius"]))
    act = o.land(act, o.lnot(r0_stop))
    if "it" in x:
        out["it"] = it = o.where(act, x["it"] + 1, x["it"])
    md = s.model
    # ComputeCandidatePointAndEvaluateCost: a failed (non-finite) evaluation is a step
    # of cost DBL_MAX (`Ops.big`)
    new_cost = o.where(o.finite(s.cost), s.cost, o.big)
    bad = o.lnot(step_valid(s.solved, md, o))
    valid = o.land(act, o.lnot(bad))
    inv_new = o.where(bad, x["invalid"] + 1, 0)
    # HandleInvalidStep: ++count >= max_num_consecutive_invalid_steps stops the solve
    inv_stop = o.land(
        o.land(act, bad), o.lnot(o.lt(inv_new, p["max_num_consecutive_invalid_steps"]))
    )
    out["invalid"] = o.where(act, inv_new, x["invalid"])
    if "invalid_total" in x:
        out["invalid_total"] = o.where(
            o.land(act, bad), x["invalid_total"] + 1, x["invalid_total"]
        )
    if "solve_failures" in x:
        out["solve_failures"] = o.where(
            o.land(act, o.lnot(s.solved)),
            x["solve_failures"] + 1,
            x["solve_failures"],
        )
    # the parameter tolerance, only once a step of this solve was accepted (Minimize's
    # atleast_one_successful_step)
    ptol = p["parameter_tolerance"]
    p_stop = o.land(
        o.land(valid, o.gt(x["accepted"], 0)),
        o.le(s.step_norm, ptol * (s.x_norm + ptol)),
    )
    ok = o.land(valid, o.lnot(p_stop))
    change = x["cost"] - new_cost
    f_stop = o.land(ok, o.le(o.abs(change), p["function_tolerance"] * x["cost"]))
    ok = o.land(ok, o.lnot(f_stop))
    q_rho = o.div(change, md)
    # StepQuality: a failed evaluation's quality is the lowest double
    q_rho = o.where(o.lt(new_cost, o.big), q_rho, -o.big)
    rho = o.where(valid, q_rho, 0.0)
    good = o.land(ok, o.gt(rho, p["min_relative_decrease"]))
    # a reject shrinks the radius; a stop keeps it (Ceres returns before the strategy
    # hears of the step)
    shrink = o.land(act, o.lnot(good))
    for k in (inv_stop, p_stop, f_stop):
        shrink = o.land(shrink, o.lnot(k))
    t = 2.0 * rho - 1.0
    q = o.maximum(1.0 - o.cube(t), p["third"])
    r = x["radius"]
    r_acc = o.minimum(o.div(r, q), p["max_trust_region_radius"])
    r_shr = o.div(r, x["v"])
    out["radius"] = r_new = o.where(good, r_acc, o.where(shrink, r_shr, r))
    out["v"] = o.where(good, 2.0, o.where(shrink, x["v"] * 2.0, x["v"]))
    # the iteration is recorded unless a tolerance / the invalid count returned before
    # Finalize
    rec = act
    for k in (inv_stop, p_stop, f_stop):
        rec = o.land(rec, o.lnot(k))
    below_cap = o.lt(it, p["max_num_iterations"]) if "it" in x else None
    # Finalize: the iteration cap first, then (the gradient: the next linearization's,
    # so only after a successful step), the min radius -- a rejected or invalid step's
    # here, an accepted step's at the next decision (`r0_stop`)
    r_stop = o.land(
        o.land(rec, o.lnot(good)), o.le(r_new, p["min_trust_region_radius"])
    )
    if below_cap is not None:
        r_stop = o.land(r_stop, below_cap)
    r_stop = o.lor(r_stop, r0_stop)
    stop = g_stop
    for k in (inv_stop, p_stop, f_stop, r_stop):
        stop = o.lor(stop, k)
    out.update(
        good=good,
        shrink=shrink,
        stop=stop,
        rho=rho,
        f_stop=f_stop,
        cost=o.where(good, new_cost, x["cost"]),
        act=act,
        valid=valid,
        change=change,
        new_cost=new_cost,
    )
    if "accepted" in x:
        out["accepted"] = o.where(good, x["accepted"] + 1, x["accepted"])
    if "n_rec" in x:
        out["rec"] = rec
        out["n_rec"] = o.where(rec, x["n_rec"] + 1, x["n_rec"])
        act_next = o.land(rec, o.lnot(r_stop))
        out["active"] = (
            o.land(act_next, below_cap) if below_cap is not None else act_next
        )
    if "term" in x:
        code = 0.0
        for c, k in reversed(
            list(enumerate((g_stop, inv_stop, p_stop, f_stop, r_stop), start=1))
        ):
            code = o.where(k, float(c), code)
        out["term"] = o.where(o.land(active, o.gt(code, 0.0)), code, x["term"])
    return out


def step_of_packed(sc, ops: Ops) -> Step:
    """The Step of a packed summary `sc` (PACKED order)."""
    s = dict(zip(PACKED, sc))
    return Step(**(s | {"solved": ops.nonzero(s["solved"])}))


def widen(x: dict, ops: Ops) -> dict:
    """Start a wider phase: radius >= 1 and v = 2. Returns only radius and v."""
    return {"radius": ops.maximum(x["radius"], 1.0), "v": 2.0}


def iteration_row(s: Step, x: dict, out: dict, ops: Ops) -> dict:
    """Ceres IterationSummary. The runtime updates the previous row's gradient at the
    next linearization, and an accepted row's cost after relinearizing; the solve's last
    row, accepted at the cap (row 0 where no outer runs), takes the gradient at the
    point it committed from a closing reduce, an inner phase's from the next phase's
    first reduce under its own holds (`driver.drive`). Invalid rows keep current
    cost."""
    o, valid = ops, out["valid"]
    cause = o.where(o.finite(s.step_norm), o.where(s.solved, 2.0, 1.0), 3.0)
    cost, bad = (
        o.where(valid, out["new_cost"], x["cost"]),
        o.land(out["act"], o.lnot(valid)),
    )
    if "back" in out:  # (`undone_row`)
        cost = o.where(out["back"], x["prev_cost"], cost)
        g = o.where(out["back"], x["prev_g"], s.g_max)
        cause = o.where(out["back"], 4.0, cause)
        bad = o.lor(bad, out["back"])
    return dict(
        cost=cost,
        cost_change=o.where(valid, out["change"], 0.0),
        relative_decrease=out["rho"],
        trust_region_radius=out["radius"],
        gradient_max_norm=g if "back" in out else s.g_max,
        step_norm=o.where(valid, s.step_norm, 0.0),
        step_is_valid=o.where(valid, 1.0, 0.0),
        step_is_successful=o.where(out["good"], 1.0, 0.0),
        invalid_cause=o.where(bad, cause, 0.0),
    )


def restart(radius):
    """Decision state reset by a fresh phase, excluding reporting counters."""
    return dict(radius=radius, v=2.0, accepted=0, invalid=0)


def initial_state(cost, radius, max_it) -> dict:
    """Fresh solve state; cost is 1/2 sum(weight * rho)."""
    return dict(
        cost=cost,
        **restart(radius),
        it=0,
        n_rec=0,
        active=max_it > 0,
        term=0,
        **dict.fromkeys(COUNTERS, 0),
        held=0.0,
        prev_cost=cost,
        prev_radius=radius,
        prev_v=2.0,
        prev_g=0.0,
        prev_invalid=0,
    )


def initial_row(cost, radius) -> dict:
    """Ceres' IterationZero is valid and successful, with no linear solve."""
    return dict(
        cost=cost,
        cost_change=0.0,
        relative_decrease=0.0,
        trust_region_radius=radius,
        gradient_max_norm=math.nan,
        step_norm=0.0,
        step_is_valid=1.0,
        step_is_successful=1.0,
        invalid_cause=0.0,
    )


def summary(x: dict, rows: list, stamps=None) -> dict:
    """Termination, Ceres TerminationType, counts and named iteration columns, including
    row zero. Optional stamps are nanoseconds; time_s is relative to row zero."""
    n, term = int(x["n_rec"]), TERMINATIONS[int(x["term"])]
    tab = {c: [float(r[c]) for r in rows[: n + 1]] for c in rows[0]}
    if stamps is not None:
        tab["time_s"] = [(int(t) - int(stamps[0])) * 1e-9 for t in stamps[: n + 1]]
    return {
        "rule": "ceres",
        "termination": term,
        "termination_type": TERMINATION_TYPES[term],
        **{
            c: int(x[k])
            for c, k in (
                ("iterations", "it"),
                ("accepted", "accepted"),
                ("invalid", "invalid"),
            )
        },
        **{c: int(x[c]) for c in COUNTERS},
        "table": tab,
    }


def _host_div(a, b):
    """a / b with IEEE semantics on Python floats (a zero divisor gives +-inf or NaN,
    never ZeroDivisionError)."""
    if b != 0:
        return a / b
    if a != a or a == 0:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _host_cube(t):
    """pow(t, 3) of the C library with IEEE overflow (Python's math.pow raises where C
    returns +-inf)."""
    try:
        return math.pow(t, 3.0)
    except OverflowError:
        return math.copysign(math.inf, t)


HOST = Ops(
    where=lambda c, a, b: a if c else b,
    land=lambda a, b: bool(a) and bool(b),
    lor=lambda a, b: bool(a) or bool(b),
    lnot=lambda a: not a,
    lt=lambda a, b: a < b,
    le=lambda a, b: a <= b,
    gt=lambda a, b: a > b,
    nonzero=lambda a: a != 0,
    finite=math.isfinite,
    div=_host_div,
    sqrt=math.sqrt,
    abs=abs,
    maximum=max,
    minimum=min,
    cube=_host_cube,
)


def _torch_ops() -> Ops:
    import torch

    def where(c, a, b):
        if not torch.is_tensor(a) and not torch.is_tensor(b):
            ref = c
            a = torch.full_like(ref, a, dtype=torch.float64)
        return torch.where(c, a, b)

    def maximum(a, b):
        return torch.clamp_min(a, b) if not torch.is_tensor(b) else torch.maximum(a, b)

    def minimum(a, b):
        return torch.clamp_max(a, b) if not torch.is_tensor(b) else torch.minimum(a, b)

    def cube(t):
        # pow(t, 3) of the C / CUDA library (a scalar exponent takes ATen's t t t
        # shortcut; a tensor one calls pow: glibc's on a CPU 0-dim tensor, CUDA's on the
        # device -- a vectorized CPU tensor goes through SLEEF, <= 1 ulp)
        return torch.pow(t, torch.full_like(t, 3.0))

    def total(xs):  # (CPython's sum, Python/bltinmodule.c: Neumaier's, on 0-d tensors)
        s = c = None
        for x in xs:
            if s is None:  # (the start 0 + x)
                s, c = x + 0.0, torch.zeros_like(x)
                continue
            t = s + x
            c = c + torch.where(s.abs() >= x.abs(), (s - t) + x, (x - t) + s)
            s = t
        return 0 if s is None else torch.where((c != 0) & c.isfinite(), s + c, s)

    return Ops(
        where=where,
        land=lambda a, b: a & b,
        lor=lambda a, b: a | b,
        lnot=lambda a: ~a,
        lt=lambda a, b: a < b,
        le=lambda a, b: a <= b,
        gt=lambda a, b: a > b,
        nonzero=lambda a: a != 0,
        finite=torch.isfinite,
        div=lambda a, b: a / b,
        sqrt=torch.sqrt,
        abs=lambda a: a.abs(),
        maximum=maximum,
        minimum=minimum,
        cube=cube,
        total=total,
    )


def torch_ops() -> Ops:
    """Tensor operations, imported on demand without a process-wide cache."""
    return _torch_ops()
