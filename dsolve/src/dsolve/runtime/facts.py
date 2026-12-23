# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""What the driver asks of a plan for a solve: its phases, its holds, its shapes."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from dsolve.compiler.plan.nodes import LogicalPlan, Mask
from dsolve.ir import types
from dsolve.ir.analysis import Projection, admit, mask
from dsolve.ir.inputs import CheckedInputs, entry
from dsolve.ir.nodes import Field, Landmark, Phase, Var
from dsolve.problem import arrays as A
from dsolve.solver import TrustRegion

type Masks = dict[Field, torch.Tensor]


class PlanFacts:
    """Facts from a logical plan (a physical plan's `plan`) and checked inputs.
    Admission runs where the baseline's starting rows change: at a load
    (`Prepared.load`: `admit`, of the rows only those it reads, `read`, read on the
    host, once), else at the first solve; a solve from the baseline under the same
    solver takes the masks admitted then (`admitted`), no row read.
    Retained masks come from the graph's Mask ports, never a family-name rule.

    Masks are (rows, tangent) bool tensors on the carrier's device by field; True is
    free in `phase_free`, held in `base`. `entered` includes phase zero only when no
    phase runs (the initial gradient). The solver argument is the current solve's
    settings, including retuned limits.
    """

    def __init__(self, plan: LogicalPlan, checked_inputs: CheckedInputs):
        plan.require_complete()
        self.plan, self.inputs = plan, checked_inputs
        self.retained = tuple(
            b.port.field for b in plan.graph.inputs if isinstance(b.port, Mask)
        )
        # the fields whose rows admission reads (a gauge's, a box's): only those
        # reach the host at a solve (a tuple: a capture's inventory walks no set)
        pb = checked_inputs.pb
        bounded = [f for f in pb.of(Var, Landmark) if f.bounds is not None]
        self.read = tuple(dict.fromkeys([g.field for g in pb.gauges] + bounded))
        # the rows of the fields it reads a load gave, on the plan's own copy (the
        # restart state): what `admit` reads where a load gives none
        self.loaded = {}
        self.admitted = None  # (solver, masks): the baseline's, admitted under it

    @property
    def solver(self) -> TrustRegion:
        return self.plan.solver

    def phases(self, solver: TrustRegion | None = None) -> tuple[Phase, ...]:
        tr = self.solver if solver is None else solver
        return tuple(self.inputs.pb.of(Phase)) or (Phase(tr.max_num_iterations),)

    def base(self, initial: dict, device, solver: TrustRegion) -> Masks:
        """The constant holds of a solve: from the baseline, the masks admitted under
        `solver` at the last load or solve (`admitted`), else admitted now; from
        `initial` (a solve from the baseline gives none),
        admitted there."""
        if not initial and self.admitted is not None and self.admitted[0] == solver:
            return self.admitted[1]
        given = {
            f: entry(x, carried=True) for f, x in initial.items() if f in self.read
        }
        masks = self.admit(given, device, solver)
        if not initial:
            self.admitted = solver, masks
        return masks

    def admit(self, given: dict, device, solver: TrustRegion) -> Masks:
        """The constant holds of the baseline with `given` {field: rows}, the rows a
        rule reads (`read`) as the owner's entry gives them (`ir.inputs.entry`: a
        tensor's on its carrier, `InitialRows`, its box reduced where it lives, a
        gauge's rows read only by a gauge that reads them), every other field's as a
        load gave them (`loaded`), else as prepared; refused by name where admission
        refuses them."""
        constant = admit(
            self.inputs,
            solver,
            projection=Projection(clamps_components=True),
            initial={**self.loaded, **given},
        )
        return {
            f: torch.as_tensor(constant[f], dtype=torch.bool, device=device)
            for f in self.retained
        }

    def phase_free(
        self,
        base: Masks,
        entered: bool = False,
        solver: TrustRegion | None = None,
        refresh=None,
    ) -> Iterator[tuple[int, Phase, Masks]]:
        phases = self.phases(solver)
        run = [(k, p) for k, p in enumerate(phases) if p.iterations > 0]
        for k, p in run or ([(0, phases[0])] if entered else []):
            if refresh and p.restart and run and k != run[0][0]:
                base = refresh()
            phase = k if self.inputs.pb.of(Phase) else None
            yield (
                k,
                p,
                {
                    f: ~torch.as_tensor(
                        mask(self.inputs, f, phase, constant=A.host(base[f])),
                        dtype=torch.bool,
                        device=base[f].device,
                    )
                    for f in self.retained
                },
            )

    def shape(self, key: Field) -> tuple[int, ...]:
        return (self.inputs.size(key.space), len(types.storage(key.type)))
