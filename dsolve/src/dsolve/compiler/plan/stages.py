# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A region's row-form stages, lowered: the stages each eliminating Linearize
computes, with the buffers and the nodes they add (`nodes`: the stage text). The
lowering (`lower.region`) calls it where a node is made and is otherwise what it was.

    refusals(pb, eliminate, rows)   what the first lowering of a stage does not
                        build, by name
    Staged(pb, phase, io)   one region's stages: the fields of `io.local` the
                        phase frees a component of
        linearize(node)   an eliminating Linearize with the stages its factors read
        assemble(node)    the Assemble with those factors' unreduced blocks
        stop(node)        the Stop with the stages' values, masks and gradients
        back(e, step, own, moved, loop)   after the Backsub of `e` (its step `own`):
                          each of its stages' Backsub and Retract, the last
                          eliminated first
    certify(plan, checked_inputs, schedule, trusted=False)
                        each stage's claim, one observation a row, proved on the
                        checked inputs (`analysis.certify`)
"""

from __future__ import annotations

from dataclasses import replace

from ...errors import Refusal
from ...ir import analysis, types
from ...ir.nodes import where
from .nodes import Backsub, Buffer, Pivots, Rate, Retract, Rows, Stage, Stop
from .trace import traced


def refusals(pb, eliminate: tuple, rows: tuple) -> list:
    out, change = [], "retain it, or eliminate it last"
    for field in rows:
        pivots = {}
        for f, _, _ in analysis.readers(pb, field):
            own = [x.at.field for x in traced(f).ins if x.at.field in eliminate]
            pivots.setdefault(own[0] if own else None, f)
        if None in pivots:
            asked = f"a row-form elimination in {where(pivots[None])}"
            why = "the factor reads no pivot: its rows would end at the stage"
            out.append(Refusal("not_built", where(field), asked, why, change))
        elif len(pivots) > 1:
            names = " and ".join(where(p) for p in pivots)
            why = f"its factors read the pivots {names}: one stage, one pivot"
            asked = "a row-form elimination under two pivots"
            out.append(Refusal("not_built", where(field), asked, why, change))
    return out


def mapped(rows: tuple) -> Refusal:
    """The refusal of a stage beside a mapped field: the mapping reads the direct
    blocks, which a stage reduces."""
    why = "the mapping's blocks would be the reduced ones"
    change = "place the derived field at its sources, or eliminate the pivot alone"
    asked = "a row-form elimination beside a cut"
    return Refusal("not_built", where(rows[0]), asked, why, change)


class Staged:
    def __init__(self, pb, phase, io):
        free = ((f, tuple(sorted(analysis.free(pb, f, phase)))) for f in io.local)
        self.io, self.stages = io, tuple(Stage(f, c) for f, c in free if c)
        self.nodes, self.pairs = {}, []

    def linearize(self, node):
        reads = [{x.at.field for x in traced(f).ins} for f in node.factors]
        mine = tuple(s for s in self.stages if any(s.field in r for r in reads))
        if not mine:
            return node
        e = node.eliminate
        d, records, raws = types.tangent(e.type), [[] for _ in mine], []
        for f, read, direct in zip(node.factors, reads, node.direct):
            own = [s for s in mine if s.field in read]
            port = Rows(f, ()) if direct is None else direct.port
            n = 0 if direct is None else direct.block[0]
            width = 3 + n + d + sum(len(s.free) for s in own) - 1
            raws.append(Buffer(port, direct.block) if own and n else None)
            for s, out in zip(mine, records):
                out.append(Buffer(port, (len(s.free), width)) if s in own else None)
        self.pairs += [(b, r) for b, r in zip(node.direct, raws) if r is not None]
        full = [types.tangent(s.field.type) for s in mine]
        self.nodes[e] = replace(
            node,
            stages=mine,
            stage_masks=tuple(self.io.local[s.field] for s in mine),
            references=tuple(Buffer(Pivots(s.field), (len(s.free),)) for s in mine),
            gradients=tuple(Buffer(Pivots(s.field), (w,)) for s, w in zip(mine, full)),
            records=tuple(map(tuple, records)),
            raws=tuple(raws),
            raw=Buffer(Pivots(e), (d, 2)),
        )
        return self.nodes[e]

    def used(self) -> tuple:
        """((a stage, its gradient), ...) of the Linearizes made, in stage order."""
        made = {
            s: g for n in self.nodes.values() for s, g in zip(n.stages, n.gradients)
        }
        return tuple((s, made[s]) for s in self.stages if s in made)

    def assemble(self, node):
        pairs, stages = tuple(self.pairs), tuple(s for s, _ in self.used())
        return replace(node, stages=stages, raws=pairs) if pairs else node

    def stop(self, node: Stop) -> Stop:
        used, r = self.used(), len(node.masks)
        if not used:
            return node
        raws = {n.pivots: n.raw for n in self.nodes.values()}
        return replace(
            node,
            values=(
                *node.values[:r],
                *(self.io.values[s.field] for s, _ in used),
                *node.values[r:],
            ),
            masks=(*node.masks, *(self.io.local[s.field] for s, _ in used)),
            stages=tuple(s for s, _ in used),
            gradients=tuple(g for _, g in used),
            raws=tuple(raws.get(p) for p in node.pivots),
        )

    def back(self, e, step, own: Buffer, moved: dict, loop) -> list:
        node, out, steps = self.nodes.get(e), [], ()
        mine = node.stages if node is not None else ()
        for k in reversed(range(len(mine))):
            f, records = (
                mine[k].field,
                tuple(b for b in node.records[k] if b is not None),
            )
            ds = Buffer(Pivots(f), (types.tangent(f.type),))
            sums, values = (loop.decrease, loop.solved), self.io.values[f]
            out.append(Backsub(records, None, step, ds, *sums, mine[k:], (own, *steps)))
            moved[f] = self.io.candidates[f]
            norms = (loop.x_sq, loop.step_sq)
            out.append(
                Retract(
                    f, values, ds, self.io.local[f], moved[f], norms, mine[k : k + 1]
                )
            )
            steps = (ds, *steps)
        return out


def certify(plan, checked_inputs, schedule, trusted=False) -> None:
    stops = (n for r in plan.graph.regions for n in r.at[Rate.STEP])
    fields = {s.field for n in stops if isinstance(n, Stop) for s in n.stages}
    if fields:
        owners, _ = analysis.order(checked_inputs.pb, schedule.eliminate)
        mine = [o for o in owners if o.field in fields]
        analysis.certify(checked_inputs, mine, trusted)
