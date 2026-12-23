# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A logical plan run on its torch evaluators (`torch.NODE_EVALUATORS`): the solve
the plan means, under the trust region's own law (`solver.trust_region`), one
evaluator call per node, each the `backend`'s implementation of its node
(`implementations.choose`), each menu decided first (`receipt.decide`).

    run(plan, checked_inputs, *, mask, arch, backend, device, keep, each) -> Result

A phase's `Rate.STEP` nodes run at every linearization (at the phase's start, then
before each candidate: the pivots are damped by the radius), its `Rate.CANDIDATE` nodes
once per outer iteration. `mask(checked_inputs, field, phase)`: the held components
of a retained field's rows, (rows, tangent) bool (a later phase's `Stop` reads those
of the phase run before it too: `before`; a region's entry runs first, under them).
`each(step, state, values, candidate)` is called after every outer iteration's
decision: its `trust_region.Step`, the state after it, the committed values and the
step's candidate. `device`: where the inputs, the masks and every tensor an evaluator
makes lie (`torch.ExecutionContext`). A region's `search` runs after its candidate
nodes, on a valid step, where the phase searches (`search.projected`, `torch.searched`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
import torch

from ...errors import Refusal, Refused
from ...ir.analysis import Projection, admit, entered_phases
from ...ir.analysis import mask as held_rows
from ...ir.nodes import computed, Count, Phase, where
from ...solver import trust_region as TR
from dsolve.compiler.registry import choose
from . import search
from .prepare import current
from .nodes import ENTRY, SEARCH, DataRows, Graph, Mask, Rate, Retract, Stop, Values
from .receipt import Receipt, decide
from ...ir.inputs import InitialRows, read_rows
from ..data_rows import chunks
from .torch import F64, ExecutionContext, finite_linearization, searched, to_torch


@dataclass(frozen=True, eq=False)
class Result:
    """`values`: {field: its rows}; `costs`: the committed cost after each outer
    iteration; `state`: the trust region's; `receipt`: what prepare decided of the
    menus;
    `buffers`: every buffer (`keep`); `closing`: the closing gradient each run
    phase after the first entered with (`Loop.g_prev`: the phase before's, under
    its holds, at the values it ended on); `searches`: the line searches that
    contracted the step and those that failed."""

    values: dict
    costs: tuple
    state: dict
    receipt: Receipt
    buffers: dict | None = None
    closing: tuple = ()
    searches: dict | None = None


def inputs(graph: Graph, checked_inputs) -> dict:
    """{each input buffer of `graph`: its rows as the CPU tensor the fill uploads}:
    values and data rows read by torch (`torch.to_torch`), counts from their tables;
    initial and data rows on a device (`InitialRows`) their tensor there, as given."""
    pb, out = checked_inputs.pb, {}
    for b in graph.inputs:
        f = b.port.field
        if isinstance(b.port, Values):
            v = pb.input_data[f, "init"]
            v = v.value if isinstance(v, InitialRows) else read_rows(v)
            out[b] = to_torch(v, f"{where(f)} init")
        elif isinstance(f, Count):
            n = checked_inputs.size(f.space)
            out[b] = to_torch(
                np.bincount(read_rows(checked_inputs.table(f.map)), minlength=n), ""
            )
        elif computed(f):
            n = checked_inputs.size(f.space)
            for start, chunk in chunks(checked_inputs, f):
                if start == 0:
                    out[b] = chunk.new_empty((n, *f.schema.shape))
                out[b][start : start + len(chunk)] = chunk
        elif isinstance(b.port, DataRows) and f not in checked_inputs.sources:
            v = pb.input_data[f, "value"]
            v = v.value if isinstance(v, InitialRows) else read_rows(v)
            out[b] = to_torch(v, f"{where(f)} value")
    return out


def fill(graph: Graph, checked_inputs, device="cpu", rows=None) -> dict:
    """The input buffers of `graph` on `device`, fp64: `rows` (`inputs`', staged in
    the plan site's structure), else `inputs` made here. It converts nothing: torch
    moves and casts the staged tensors. `device` None: each where it lies, a host
    one's fp64 on the host, a device one's as it is (the plan site's snapshot)."""
    rows, out = inputs(graph, checked_inputs) if rows is None else rows, {}
    for b, x in rows.items():
        if device is not None or x.is_cpu:
            x = x.to(device=device or "cpu", dtype=getattr(torch, b.dtype.value))
        out[b] = x.reshape(checked_inputs.size(b.port.field.space), math.prod(b.block))
    return out


def refused(plan) -> list:
    """What of the complete `plan` the interpreter does not run: a trust region per
    landmark (`TrustRegion.scope`), which the generated points stages alone run."""
    if plan.solver.scope == "global":
        return []
    why = "the interpreter keeps one trust region"
    other = "leave it 'global', or solve on a CUDA device"
    scope = repr(plan.solver.scope)
    return [Refusal("not_built", "TrustRegion.scope", scope, why, other)]


def run(
    plan,
    checked_inputs,
    *,
    mask=held_rows,
    arch="cpu",
    backend="torch",
    device="cpu",
    keep=False,
    each=None,
    record=None,
) -> Result:
    plan.require_complete()
    if no := refused(plan):
        raise Refused(no)
    constant = admit(
        checked_inputs, plan.solver, projection=Projection(clamps_components=True)
    )
    plan = current(plan, checked_inputs)
    pb, graph, tr = checked_inputs.pb, plan.graph, plan.solver
    env = ExecutionContext(checked_inputs, tr, pb.damped, device)
    loop, bufs = graph.loop, fill(graph, checked_inputs, env.device)
    chosen, receipt = decide(plan, env, arch)
    its = [p.iterations for p in pb.of(Phase)] or [tr.max_num_iterations]
    state, held, costs, kept, closings = None, {}, [], {}, []
    searches = {"contracted": 0, "failed": 0}
    moves = [b for b in graph.inputs if isinstance(b.port, Values)]

    def values() -> dict:
        return {b.port.field: bufs[b] for b in moves}

    for k in [p or 0 for p in entered_phases(pb, tr)] or [0]:
        r, at = graph.regions[k], chosen[k]
        fresh = state is not None and pb.of(Phase)[k].restart
        if fresh:
            constant = admit(
                checked_inputs,
                tr,
                projection=Projection(clamps_components=True),
                initial=values(),
            )
        runs = {
            on: [choose((n,), backend).build((n,), plan) for n in at[on]] for on in at
        }
        masks = [b for b in graph.inputs if isinstance(b.port, Mask)]
        was, held = (
            held,
            {
                b: torch.tensor(
                    mask(
                        checked_inputs,
                        b.port.field,
                        r.phase,
                        constant=constant[b.port.field],
                    )
                    if mask is held_rows
                    else mask(checked_inputs, b.port.field, r.phase),
                    dtype=torch.bool,
                    device=env.device,
                )
                for b in masks
            },
        )
        closing, sampler = {}, runs.pop(SEARCH, None)
        if entry := runs.pop(ENTRY, None):  # still under the holds it left
            bufs.update(dict.fromkeys(loop[2:], 0.0))
            bufs[loop.damping], bufs[loop.solved] = 1.0 / state["radius"], True
            for evaluate in entry:
                evaluate(bufs, env)
            closing = {loop.g_prev: bufs[loop.g_prev]}
        env.loss_phase(k)
        kept.update(bufs if keep else {})
        bufs = {b: bufs[b] for b in graph.inputs if b not in held} | held
        for n in (n for n in at[Rate.STEP] if isinstance(n, Stop)):
            bufs.update((b, was[m]) for b, m in zip(n.before, n.masks))
        for on in set(runs) - {Rate.STEP, Rate.CANDIDATE}:  # what no step changes
            for evaluate in runs[on]:
                evaluate(bufs, env)
        searching = sampler and searched(at[SEARCH][0], bufs, env)

        def linearize(radius: float) -> None:
            bufs.update(dict.fromkeys(loop[2:], 0.0) | closing)
            bufs[loop.damping], bufs[loop.solved] = 1.0 / radius, True
            for evaluate in runs[Rate.STEP]:
                evaluate(bufs, env)

        if state is None:
            radius = float(tr.initial_trust_region_radius)
            linearize(radius)
            state = TR.initial_state(bufs[loop.cost], radius, tr.max_num_iterations)
        else:
            if costs:
                state["active"], state["term"] = True, 0
            linearize(state["radius"])
            closings.append(bufs[loop.g_prev])
            state["cost"] = bufs[loop.cost]
            state["held"] = 0.0  # (`TR.undo`: a phase's own points)
            if fresh:
                state.update(TR.restart(tr.initial_trust_region_radius))
            elif any(bool((was[b] & ~held[b]).any()) for b in held):
                state.update(TR.widen(state, TR.HOST))

        def finite():
            ok = finite_linearization(at[Rate.STEP], bufs)
            return None if ok is None else float(ok)

        last = False
        for _ in range(its[k]):
            if not state["active"]:
                break
            linearize(state["radius"])
            for evaluate in runs[Rate.CANDIDATE]:
                evaluate(bufs, env)
            if record is not None:
                record(at, bufs, env)
            solved = bufs[loop.solved]
            moved = [n for n in at[Rate.CANDIDATE] if isinstance(n, Retract)]
            if searching:  # (on a valid step: `search.projected`)
                trial_ = functools.partial(sampler[0], bufs, env)
                outs, f0 = [n.out for n in moved], state["cost"]
                search.projected(
                    at[SEARCH][0], outs, trial_, bufs, loop, f0, tr, searches
                )
            step = TR.Step(
                model=bufs[loop.decrease],
                cost=bufs[loop.merit] if solved else math.nan,
                solved=solved,
                g_max=bufs[loop.g_max],
                step_norm=math.sqrt(bufs[loop.step_sq]),
                x_norm=math.sqrt(bufs[loop.x_sq]),
                finite=finite(),
            )
            out = TR.decide(step, state, tr.parameters(), TR.HOST)
            state.update((key, out[key]) for key in state if key in out)
            candidate = values() | {n.field: bufs[n.out] for n in moved}
            if out["good"]:
                prev = {n.values: bufs[n.values] for n in moved}
                bufs.update((n.values, bufs[n.out]) for n in moved)
                state["cost"] = bufs[loop.merit]
            elif out["back"]:  # (`TR.undo`: the point before the last accept)
                bufs.update(prev)
            costs.append(state["cost"])
            last = out["good"]
            if each is not None:
                each(step, state, values(), candidate)
        if last and not state["term"]:  # (its cap after an accept: `TR.undo`)
            committed = dict(bufs)
            linearize(state["radius"])
            point = TR.Step(None, None, None, g_max=bufs[loop.g_max], finite=finite())
            bufs.clear()
            bufs.update(committed)
            if not TR.finite_point(point, TR.HOST):
                state.update(TR.undo(state, TR.HOST))
                inv, r = TR.undo_stops(state, tr.parameters(), TR.HOST)
                if inv or r:
                    state["term"] = 2.0 if inv else 5.0
                bufs.update(prev)
                costs[-1] = state["cost"]
    kept.update(bufs if keep else {})
    return Result(
        values(), tuple(costs), state, receipt, kept or None, tuple(closings), searches
    )
