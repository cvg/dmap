# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Fixed residual blocks, classified from parameter holds at each phase entry.

Landmarks move unless the caller supplies their free components.
Costs are partitioned before reduction, never by subtracting two large totals.
Only reported costs include the fixed part; cost changes retain reduced precision.
"""

from dataclasses import replace
from types import SimpleNamespace as View

import torch


def can_have_fixed_rows(family, free: dict) -> bool:
    """A landmark absent from the plan's free-component masks moves in every row."""
    landmark = family.incidence.landmark
    return landmark is None or landmark.name in free


def rows(family, free: dict, device, *, indices=None, out=None) -> torch.Tensor | None:
    """A bool per observation: all its parameter blocks held.
    None with a landmark whose free components the caller does not supply.

    A parameter block moves if any tangent component is free. Read incidence and
    role references (a derived role's: its sources', `FactorFamily.physical_refs`),
    so aliases and multiple roles on one family need no special case.
    """
    if not can_have_fixed_rows(family, free):
        return None
    landmark = family.incidence.landmark
    fixed = (
        torch.ones(family.incidence.count, dtype=torch.bool, device=device)
        if out is None
        else out.fill_(True)
    )
    if landmark is not None:
        index = torch.as_tensor(
            family.incidence.landmark_index.resolve(), device=device
        )
        fixed &= ~free[landmark.name].any(1)[index]
    for name, ref in family.physical_refs.items():
        if ref.family.type.tangent:
            index = (indices or {}).get(name)
            if index is None:
                index = torch.as_tensor(ref.index.resolve(), device=device)
            fixed &= ~free[ref.family.name].any(1)[index]
    return fixed


def restore(summary, phases, offsets, schedule):
    """Report the objective each phase ran, including a stop at its initial point."""
    _restore_offsets(summary, phases, offsets)
    active = (p for p in schedule if p.iterations)
    for phase, settings in zip(phases, active, strict=True):
        if settings.restart:
            first = phase.iterations[0]
            phase.iterations[0] = replace(
                summary.iterations[0],
                iteration=first.iteration,
                cost=first.cost,
                gradient_max_norm=first.gradient_max_norm,
            )
    if phases and any(p.values for p in schedule if p.iterations):
        # The last accepted step may belong to a different objective.
        summary.final_cost = phases[-1].final_cost


def _restore_offsets(summary, phases: list, offsets: list) -> None:
    """Restore each phase's fixed cost in owned Summaries, including global history.

    `offsets` follows entered phases (one even when no outer runs). Boundary rows
    keep the preceding phase's reporting; each phase's own row zero uses its offset.
    Step changes and acceptance ratios remain those of the optimized program.
    """
    offsets = [float(v) if v is not None else 0.0 for v in offsets]
    if not any(offsets):
        return

    def add(s, offset):
        s.initial_cost += offset
        s.final_cost += offset
        s.iterations = [replace(r, cost=r.cost + offset) for r in s.iterations]

    if not phases:
        add(summary, offsets[0])
        return
    history = [replace(summary.iterations[0], cost=summary.initial_cost + offsets[0])]
    for phase, offset in zip(phases, offsets, strict=True):
        add(phase, offset)
        # Keep the global row's gradient (the next phase can amend it).
        for r in phase.iterations[1:]:
            history.append(replace(summary.iterations[r.iteration], cost=r.cost))
    summary.iterations = history
    summary.initial_cost = history[0].cost
    summary.final_cost = next(r.cost for r in reversed(history) if r.step_is_successful)


def family_view(count, landmark, moving):
    """The view `rows` reads, for a caller that has no family.

    `moving`: reference index -> (family name, tangent width). Supply indices.
    """

    def resolve():
        raise ValueError("fixed-cost view requires supplied reference indices")

    index = View(resolve=resolve)
    refs = {
        i: View(family=View(name=n, type=View(tangent=t)), index=index)
        for i, (n, t) in moving.items()
    }
    incidence = View(count=count, landmark_index=index)
    incidence.landmark = None if landmark is None else View(name=landmark)
    return View(incidence=incidence, physical_refs=refs)
