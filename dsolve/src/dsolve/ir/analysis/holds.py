# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""What a solve holds of a field, the one owner: its holds and each phase's (`Hold`),
and the gauge's (any object with `field` and `held(type, rows, held)`: `nodes.Gauge`).
`held` and `free` are compile facts; `mask` reads the input data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MethodType

import numpy as np

from dsolve.expr import Graph, toposort
from dsolve.geometry.manifolds import VarType

from .. import types
from ..inputs import read_rows
from ..nodes import FROM_INPUTS, FirstFrame, Gauge, Hold, Landmark, Phase, Var

#: `held` as the engine's Gauge and FirstFrame define it: it reads no row
_ROW_FREE = (Gauge.held, FirstFrame.held)


class ConstantHolds(Mapping):
    """Constant masks materialized only by a reader, once within this admission."""

    def __init__(self, checked_inputs, initial):
        self.inputs, self.initial, self.masks = checked_inputs, initial or {}, {}
        self.fields = tuple(checked_inputs.pb.of(Var, Landmark))

    def __getitem__(self, field):
        if field not in self.fields:
            raise KeyError(field)
        if field not in self.masks:
            self.masks[field] = mask(self.inputs, field, rows=self.initial.get(field))
        return self.masks[field]

    def __iter__(self):
        return iter(self.fields)

    def __len__(self):
        return len(self.fields)


@dataclass(frozen=True)
class Held:
    """`always`: the components held on every row; `rows`: some rows hold more."""

    always: frozenset
    rows: bool


def _named(field, h: Hold) -> list:
    """One bool per tangent component of `field`: whether `h` names it."""
    names = types.tangent_names(field.type) if types.tangent(field.type) else ()
    return [h.held is None or c in h.held for c in names]


def held(pb, field, phase=None) -> Held:
    """What the phase of index `phase` (None: every phase) holds of `field`."""

    def every(holds) -> frozenset:
        hs = [h for h in holds if h.field is field and h.rows is None]
        hs = [_named(field, h) for h in hs if h.held is not FROM_INPUTS]
        return frozenset(k for c in hs for k, on in enumerate(c) if on)

    own = [h for h in pb.of(Hold) if h.field is field]
    phases = pb.of(Phase) if phase is None else [pb.of(Phase)[phase]]
    per = [every(p.holds) for p in phases] or [frozenset()]
    rows = any(h.rows is not None or h.held is FROM_INPUTS for h in own)
    rows = rows or any(g.field is field for g in pb.gauges)
    return Held(every(own) | frozenset.intersection(*per), rows)


def free(pb, field, phase=None) -> frozenset:
    """The components of `field` not held on every row in `phase` (None: in some phase,
    or by the problem's own holds when it has no phases)."""
    return frozenset(range(types.tangent(field.type))) - held(pb, field, phase).always


def entered_phases(pb, solver) -> list:
    """The phase indices that run. None denotes a solve without declared phases."""
    phases = pb.of(Phase)
    return (
        [i for i, p in enumerate(phases) if p.iterations > 0]
        if phases
        else [None] * bool(solver.max_num_iterations)
    )


def box_part(pb, field, *, checked_inputs, constant=None, solver=None) -> bool:
    """A box on a nonadditive type of one's own with rows held in part."""
    t = field.type
    if field.bounds is None or isinstance(types.chart(t), VarType) or types.additive(t):
        return False
    solver = pb.solver if solver is None else solver
    on = entered_phases(pb, solver)
    c = mask(checked_inputs(), field) if constant is None else constant
    c = c() if callable(c) else c
    masks = (
        c | np.isin(range(types.tangent(t)), tuple(held(pb, field, p).always))
        for p in on
    )
    return any((m.any(1) != m.all(1)).any() for m in masks)


def box_ties(pb, field, *, checked_inputs, constant=None, solver=None) -> tuple:
    """The logical plan's finite storage ties; inferred steps may project whole free
    rows. `box_part` checks their holds. The inputs are checked (`checked_inputs()`)
    only for a free declared storage tie."""
    box, t, g = field.bounds, field.type, Graph()
    if box is None or not types.tangent(t):
        return ()
    additive = types.read(t, "additive")
    if isinstance(additive, bool):
        return ()
    x = [g.input(f"x{i}") for i in range(len(types.storage(t)))]
    d = [g.input(f"d{k}") for k in range(types.tangent(t))]
    step, moved = {id(s): k for k, s in enumerate(d)}, [set() for _ in d]
    for i, e in enumerate(types.perturb(t, x, d)):
        for n in toposort([g.lift(e)]):
            if id(n) in step:
                moved[step[id(n)]].add(i)

    moving = [k for k in sorted(free(pb, field)) if len(moved[k]) > 1]
    if not moving:
        return ()
    checked_inputs = checked_inputs()
    lo, hi = map(read_rows, checked_inputs._box(field))
    on = entered_phases(pb, pb.solver if solver is None else solver)
    if not on:
        return ()
    constant = mask(checked_inputs, field) if constant is None else constant
    constant = constant() if callable(constant) else constant
    fixed = np.logical_and.reduce(
        [mask(checked_inputs, field, phase=p, constant=constant) for p in on]
    )

    def bounded(k, i):
        return ((np.isfinite(lo[:, i]) | np.isfinite(hi[:, i])) & ~fixed[:, k]).any()

    names = types.tangent_names(t)
    return tuple(names[k] for k in moving if any(bounded(k, i) for i in moved[k]))


def entered(pb) -> tuple:
    """The indices of the phases a solve enters: those of an iteration, else the
    first (entered for the gradient at the initial values alone); `(None,)`: the
    problem declares no phase."""
    its = [p.iterations for p in pb.of(Phase)]
    return (tuple(k for k, n in enumerate(its) if n > 0) or (0,)) if its else (None,)


def mask(
    checked_inputs, field, phase=None, rows=None, own: bool = False, constant=None
) -> np.ndarray:
    """(rows, tangent) bool, True: held in `phase` (None: in every phase), by the
    field's own holds, the gauge's given `rows` (the rows a solve starts from; None:
    the initial ones of the inputs) and the phase's; `own`: by its own holds alone."""
    pb, n = checked_inputs.pb, checked_inputs.size(field.space)

    def of(holds) -> np.ndarray:
        out = np.zeros((n, types.tangent(field.type)), bool)
        for h in holds:
            if h.field is field:
                at = np.zeros(n, bool)
                at[... if h.rows is None else pb.input_data[h, "rows"]] = True
                from_inputs = h.held is FROM_INPUTS
                cols = (
                    pb.input_data[h, "components"] if from_inputs else _named(field, h)
                )
                out |= at[:, None] & np.asarray(cols, bool)
        return out

    if own:
        return of(pb.of(Hold))
    out = of(pb.of(Hold)) if constant is None else constant
    for g in pb.gauges:
        if (
            constant is None and g.field is field and n
        ):  # a field of no rows: nothing to choose
            x = pb.input_data.get((field, "init")) if rows is None else rows
            width = len(types.storage(field.type))
            # (the `held` that runs: a method of _ROW_FREE bound to the gauge is
            # given no rows, rows on a device stay there; any other callable is)
            run = g.held
            free = type(run) is MethodType and any(run.__func__ is h for h in _ROW_FREE)
            if x is None or free:
                x = None
            else:
                x = read_rows(x, dtype=np.float64).reshape(n, width)
            out = run(field.type, x, out)
    phases = pb.of(Phase) if phase is None else [pb.of(Phase)[phase]]
    each = [of(p.holds) for p in phases]
    return out | np.logical_and.reduce(each) if each else out
