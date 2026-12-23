# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Admission over the checked inputs a solve runs on, under its projection's
capabilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsolve.errors import Collector

from .holds import ConstantHolds, box_part, box_ties
from ..inputs import InitialRows, read_rows
from ..nodes import Landmark, Phase, Var, refuse, where


@dataclass(frozen=True)
class Projection:
    """Whether projection clamps stored components independently."""

    clamps_components: bool


def rows_text(rows, count=None) -> str:
    """Row indices in a message: the first 8 and their count."""
    rows = np.asarray(rows).tolist()
    count = len(rows) if count is None else count
    return str(rows) if count <= 8 else f"{rows[:8]} (first 8 of {count})"


def inside_box(f, x, lo, hi, out, *, checked=None) -> bool:
    """Check initial storage, including held components, against its box."""
    bad, count = [], 0
    if isinstance(x, InitialRows):
        bad, count = (
            checked
            if checked is not None
            else read_rows(x, check=(len(f.type.storage), (lo, hi)))[2]
        )
    else:
        lo, hi = sides = (read_rows(lo), read_rows(hi))
        finite = any(
            np.isfinite(
                a[tuple(slice(1) if s == 0 else slice(None) for s in a.strides)]
            ).any()
            for a in sides
        )
        if x is not None and finite:
            x = read_rows(x).reshape(-1, len(f.type.storage))
            bad = np.flatnonzero(((x < lo) | (x > hi)).any(1))
            count = len(bad)
    if count:
        out.add(
            "bounds",
            where(f),
            f"rows {rows_text(bad, count)}",
            "initial values lie outside the bounds",
            "start inside the box (clamp the initial values)",
        )
        return False
    return True


def admit(
    checked_inputs,
    solver,
    *,
    projection: Projection,
    initial=None,
    out=None,
    boxed=None,
) -> ConstantHolds:
    """Check phases and boxes. Return lazy constant holds, gauges fixed at `initial`.
    `initial` maps fields to rows. Missing fields use their initial rows from the
    inputs. `solver=None` admits stages alone, whose caller owns the iteration loop.
    `boxed` {field: rows}: host rows its caller's `ir.checks.check` held inside the
    field's box in this step, not read against it again (other rows are)."""
    pb, owned = checked_inputs.pb, out is None
    held = ConstantHolds(checked_inputs, initial)
    out = Collector() if owned else out
    phases = pb.of(Phase)
    runs = sum(p.iterations for p in phases)
    if solver is not None and phases and runs != solver.max_num_iterations:
        why = f"the solver runs {solver.max_num_iterations}"
        refuse("phase", "phases", f"{runs} iterations", why, "match the solver")
    for f in pb.of(Var, Landmark):
        rows = None if initial is None else initial.get(f)
        if any(g.field is f for g in pb.gauges):
            held[f]  # Gauge refusals and choices are effects of admission.
        x = pb.input_data.get((f, "init")) if rows is None else rows
        proof = checked_inputs._initial.pop(f, None)
        checked = None
        if proof is not None and proof[0] is x and proof[2] is not None:
            box = checked_inputs._box(f) if f.bounds is not None else None
            if proof[2] == x.version(box):
                checked = proof[1]
        # (rows the caller's check held in the box, `boxed`: not read against it again)
        read = f.bounds is not None and (x is None or (boxed or {}).get(f) is not x)
        if read and not inside_box(f, x, *checked_inputs._box(f), out, checked=checked):
            continue
        if box_part(
            pb,
            f,
            checked_inputs=lambda: checked_inputs,
            constant=lambda: held[f],
            solver=solver,
        ):
            why = "the box projects storage, which moves any step component"
            change = "hold whole rows, no box, or name `additive`"
            out.add("bounds", where(f), "a box and rows held in part", why, change)
        elif projection.clamps_components and (
            tied := box_ties(
                pb,
                f,
                checked_inputs=lambda: checked_inputs,
                constant=lambda: held[f],
                solver=solver,
            )
        ):
            why, change = "Retract clamps each stored component", "drop their bounds"
            out.add("bounds", where(f), f"bounds on the tied {tied}", why, change)
    if owned:
        out.raise_any()
    return held
