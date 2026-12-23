# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The projected line search of a plan's loop (Ceres' Armijo search on the projected
step, `solver.line_search`): the node a region samples with, and one outer's search as
every driver of a plan runs it.

A region has a search where the solver asks for one and the phase moves a field with a
box. Its `Sample` reads what the region's Retracts read and gathers what its Evaluate
gathers, over trial rows of its own: a sample changes no candidate. Whether a phase
searches is a fact of its inputs (`torch.searched`, at the phase's entry).

    sampled(region, solver) -> the region with its `search`
    mapped() -> the refusal of a search beside a cut
    projected(node, candidates, sample, bufs, loop, cost, solver, counts, *,
              active=True, ahead=False) -> how it ended, None: no search

`projected` is one outer's search after the region's candidate nodes, the one driver
of every loop, whatever implements the Sample: where
the loop is `active` and the step valid (`trust_region.step_valid`), the derivative at
the committed values (a sample at 0), then the policy (`solver.line_search`). `sample()`
runs `node` at the `alpha` in its buffer. `cost`, `active`: the committed cost and the
loop's flag, numbers or device tensors. `bufs` hands each buffer as it holds it (a
number or a tensor). A contraction installs the last trial: its rows become the
`candidates` (the Retracts' `out`, in their order), its merit and its squared step norm
the loop's. The model stays the full step's. A full or a failed search changes nothing.
`counts`: the contracted and the failed searches, added to.

The host is read once a decision and once a contraction's sample (`_read`, one
transfer each). `ahead`: the Sample reads nothing on the host (the generated one), so
the sample at 0 runs before the decision and its slope, the full step's merit and the
steps' largest entry come in the decision's read: a full search reads the host once.
Else (the torch Sample reads its own numbers) the decision is read first, and the
sample runs on a valid step alone.
"""

from __future__ import annotations

import math
from dataclasses import replace

from ...errors import Refusal
from ...solver import trust_region as TR
from ...solver.line_search import search
from .nodes import Buffer, Evaluate, Gather, Rate, Retract, Sample, Scalar

#: what a sample writes, in the order of `Sample.sampled`
SAMPLED = ("merit", "slope", "step_sq", "step_max")


def sampled(region, solver):
    late = region.at[Rate.CANDIDATE]
    moves = [n for n in late if isinstance(n, Retract)]
    boxed = [n for n in moves if n.field.bounds is not None]
    if not (solver.use_projected_line_search and boxed):
        return region
    (evaluate,) = (n for n in late if isinstance(n, Evaluate))
    trial = {n.out: Buffer(n.out.port, n.out.block) for n in moves}
    gathers = tuple(
        tuple(Gather(trial.get(g.buffer, g.buffer), g.path) for g in gs)
        for gs in evaluate.gathers
    )
    node = Sample(
        *(
            tuple(getattr(n, k) for n in moves)
            for k in ("field", "values", "step", "mask")
        ),
        Buffer(Scalar("sample_alpha")),
        tuple(trial.values()),
        evaluate.factors,
        gathers,
        evaluate.fixed,
        tuple(Buffer(Scalar("sample_" + name)) for name in SAMPLED),
        tuple(s for n in moves for s in n.stages),
    )
    return replace(region, search=(node,))


def mapped() -> Refusal:
    at, why = (
        "TrustRegion.use_projected_line_search",
        "a sample refreshes no mapped row",
    )
    change = "place the derived field at its sources, or leave it False"
    return Refusal("not_built", at, "a line search beside a cut", why, change)


def projected(
    node,
    candidates,
    sample,
    bufs,
    loop,
    cost,
    solver,
    counts,
    *,
    active=True,
    ahead=False,
) -> str | None:
    merit, slope, step_sq, step_max = node.sampled

    def at(alpha: float) -> tuple:
        bufs[node.alpha] = alpha
        sample()
        m, g = _read(bufs[merit], bufs[slope])
        return alpha, m, g, math.isfinite(m) and math.isfinite(g)

    def install(alpha: float, m: float) -> None:  # (the last sample: the accepted one)
        for out, rows in zip(candidates, node.trial):
            bufs[out] = bufs[rows]
        bufs[loop.merit], bufs[loop.step_sq] = m, bufs[step_sq]

    decision = (active, bufs[loop.solved], bufs[loop.decrease], cost, bufs[loop.merit])
    if ahead:
        bufs[node.alpha] = 0.0
        sample()
        *decision, first, most = _read(*decision, bufs[slope], bufs[step_max])
    else:
        decision = _read(*decision)
    on, solved, decrease, cost, full = decision
    if not (on and TR.step_valid(bool(solved), decrease, TR.HOST)):
        return None
    if not ahead:
        first = at(0.0)[2]
    dmax = (lambda: most) if ahead else (lambda: _read(bufs[step_max])[0])
    return search(cost, first, full, at, dmax, install, solver, counts)


def _read(*xs) -> list:
    """Each of `xs` as a Python float (a flag 0 or 1), a device's tensors in one
    transfer."""
    import torch

    out, by = [None] * len(xs), {}
    for i, x in enumerate(xs):
        if torch.is_tensor(x):
            by.setdefault(x.device, []).append(i)
        else:
            out[i] = float(x)
    for at in by.values():
        got = torch.stack([xs[i].reshape(()).to(torch.float64) for i in at]).tolist()
        for i, v in zip(at, got, strict=True):
            out[i] = v
    return out
