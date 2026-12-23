# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The lowering: a problem, a schedule and the trust region's settings to one plan.

    lower(pb, schedule=None, solver=None) -> LogicalPlan

Every field a solve moves is a buffer of values, every retained one has a buffer of its
held components, and each declared phase (one region where there is none) has its
nodes at two rates. At every linearization point: per eliminated field one Linearize
of the factors reading it and the Products of their rows per block set (`_batch`), a
Linearize per other factor, the Assemble of the reduced system, the Stop of the moved
fields. At every candidate: Damp, Factorize and Solve, a Retract per retained field, a
Backsub and a Retract per eliminated field, the Refresh of each stored set whose reads
moved, Evaluate. A phase that frees no retained column has no reduced
system. Where the schedule leaves a choice to its rule, the nodes of each alternative
stand in a `Menu` prepare decides: the reduced system's factor (`FP32IR_MIN`), the keyed
form of an elimination (`keyed.forms`). The factor's rule reads one count in every
phase, the program's columns (`Streams.columns`): one factor over a solve, every
retained field's rows by its tangent, held or not.

The eliminated fields are the schedule's, else every one the analysis names
(`elimination`) that it can eliminate (`eliminable`; another stays in the reduced
system), in declaration order: the problem's key covers it, so one key is one graph.
A schedule's order makes a field it nests a row-form stage (`analysis.order`): the
key names those in their order, and no node computes one yet (refused by name).
What the nodes do not compute is refused by name (`LogicalPlan.refused`), and the plan
has no
graph: an eliminated field the analysis cannot eliminate, the projected line search
beside a cut, a trust region per landmark, a residual that can be invalid under a loss
with no invalid rule. Where the solver asks for the projected line search and a phase
moves a field with a box, the region's `search` is the Sample of a trial point
(`search.sampled`).

The key (`LogicalPlan.key`) is the problem's structure, the settings a kernel or a
launch
reads (the trust region's fields given before the data, the schedule's execution and
storage, the eliminated fields) and the generator's source: no size and no value.
"""

from __future__ import annotations

from dataclasses import fields, replace

from ...errors import Refusal, Refused
from ...factors import TrivialLoss
from ...ir import analysis, types
from ...ir.nodes import computed
from ...ir.nodes import Data, Factor, Field, Join, Landmark, Path, Phase, Var, where
from ...solver.linear import FP32IR_MIN, SOLVES, SPARSE_SOLVES, policy_type
from dsolve.compiler.kernel.cache import generator_sha, key_numbers
from . import coupling, hoist, search, stages
from .cut import cut
from .mapping import menu as mapping_menu
from .extent import Batch, Slot, extent
from .keyed import Form, forms
from .nodes import (
    Assemble,
    Backsub,
    Blocks,
    Buffer,
    Count,
    Damp,
    DataRows,
    Dtype,
    Evaluate,
    Factorize,
    flat,
    Gather,
    Graph,
    Hoisted,
    Linearize,
    Loop,
    Mask,
    Map,
    Menu,
    Pivots,
    LogicalPlan,
    Products,
    Pushforward,
    Rate,
    Reduced,
    Refresh,
    Region,
    Resource,
    Retract,
    Rows,
    Rule,
    Solve,
    Stop,
    Values,
)
from .schedule import Batching, Proposed, Schedule, System
from .trace import keep, traced


class Streams:
    """The buffers every region reads: each unknown field's `values`, each retained
    one's `masks`, the `data` rows its factors read, the `loop`'s numbers. `local`:
    the held components of each field of `rows`, eliminated in row form: read like
    a retained one's, of no column."""

    def __init__(self, pb, eliminate: tuple, rows: tuple = ()):
        self.physical = pb.data_operands()
        fields = pb.of(Var, Landmark)
        self.values = {
            f: Buffer(Values(f), (len(types.storage(f.type)),)) for f in fields
        }
        self.candidates = {f: Buffer(b.port, b.block) for f, b in self.values.items()}
        self.masks = {
            f: Buffer(Mask(f), (types.tangent(f.type),), Dtype.U8)
            for f in fields
            if f not in (*eliminate, *rows) and types.tangent(f.type)
        }
        self.local = {
            f: Buffer(Mask(f), (types.tangent(f.type),), Dtype.U8) for f in rows
        }
        self.data, self.hoists, self.loop = {}, {}, Loop.new()
        # the program's columns: each retained field's rows by its tangent, held or not
        every = tuple((f, tuple(range(types.tangent(f.type)))) for f in self.masks)
        self.columns = extent(Buffer(Reduced(1, every)))

    def hoist(self, port, rate):
        """Share matching hoists across phases and reuse step rays after backsub."""
        if rate is Rate.CANDIDATE and len(port.nodes) == 2:
            rate = Rate.STEP
        return self.hoists.setdefault((port, rate), Buffer(port, (len(port.nodes),)))

    def gather(self, at, values=None) -> Gather:
        f, values = at.field, self.values if values is None else values
        if f not in values and f not in self.data:
            shape = f.schema.shape if (isinstance(f, Data) or computed(f)) else ()
            native = f in self.physical or computed(f)
            dtype = Dtype(f.schema.dtype) if native and f.schema.dtype else Dtype.F64
            self.data[f] = Buffer(DataRows(f), tuple(shape), dtype)
        return Gather(values[f] if f in values else self.data[f], at.path)

    def inputs(self) -> tuple:
        masks = (*self.masks.values(), *self.local.values())
        return (*self.values.values(), *masks, *self.data.values())


def _batch(pb, e, rows: tuple, free: dict, eliminate, keyed: bool, fs) -> Batch:
    """The block sets of `e`'s products over its readers' `rows`: keyed by a join
    reader's key where the analysis says its sets split by it (and the schedule's
    batching is `keyed`), else one per row. The analysis is asked of what the rows
    read: `fs`, the factors after the cut (a boundary may be read at another level
    than the reads it replaces: an image of a landmark's)."""
    slots, key = [], Path(e.space)
    for b in rows:
        f, t = b.port.factor, traced(b.port.factor)
        via = next(x.at.path for x in t.ins if x.at.field is e)
        for i, _ in b.port.cols:
            slots.append(Slot(t.ins[i].at, via, free[t.ins[i].at.field]))
        if keyed and isinstance(f.space, Join) and analysis.keyed(pb, f, eliminate, fs):
            if f.space.on[0][1].start is e.space:
                key = f.space.on[0][1]
    return Batch(key, tuple(dict.fromkeys(slots)))


def _forms(pb, phase, e, fs: list, eliminate: tuple, schedule, mapped=()):
    """The keyed forms of `e`'s elimination over its readers `fs` (`keyed.forms`; None:
    none, where no one factor over a join splits its observations by its key, or its
    table places no block and the schedule none)."""
    joins = [f for f in fs if isinstance(f.space, Join)]
    keyed = schedule.storage.batch is Batching.KEYED and len(joins) == 1
    if not (keyed and analysis.keyed(pb, joins[0], eliminate)):
        return None
    table = coupling.table(pb, joins[0], eliminate)
    c = None if table is None else coupling.coupling(table)
    if c is None or (c.placed is None and schedule.storage.placement is None):
        return None
    free = () if c.placed is None else sorted(analysis.free(pb, c.placed, phase))
    sizes = (Count("size", (s,)) for s in (e.space, joins[0].space))
    return forms(table, c, tuple(free), *sizes, schedule, mapped)


def _formed(run: tuple, tree) -> tuple:
    """`run` (an eliminating Linearize, then its Products) in each keyed form of
    `tree`: the run, or a menu of them."""
    if tree is None:
        return run
    if isinstance(tree, Form):
        return (replace(run[0], form=tree), *run[1:])
    return (Menu(tree[0], tuple(_formed(run, alt) for alt in tree[1])),)


def region(
    pb, phase, eliminate, schedule, io: Streams, prior=None, derived=None
) -> Region:
    """The nodes of `phase` (None: the problem has none), `eliminate` eliminated;
    `prior`: the region of the phase run before it (None: none)."""
    loop, ex, keyed = io.loop, schedule.execution, schedule.storage.batch
    free = {v: tuple(sorted(analysis.free(pb, v, phase))) for v in io.masks}
    columns = tuple((v, c) for v, c in free.items() if c)
    readers, step, late, products, directs, back = {}, [], [], [], [], []
    product_directs = {}
    at, hoisted = {Rate.STEP: step}, {}
    staged = stages.Staged(pb, phase, io)
    maps, refreshes = [], []
    for b in derived.boundaries:
        out = Buffer(b, b.block)
        io.values[b.field] = out
        free[b.field] = tuple(range(b.width))
        gathers = tuple(io.gather(a) for a in b.sources)
        refreshes.append((b, out))
        step.append(Refresh(gathers, Gather(out, Path(b.field.space))))
        maps.append(out)

    def fixed(f):
        ops = [a for a in analysis.operands(f) if a.field in io.values]
        if any(a.field in eliminate for a in ops):
            return None
        return tuple(
            Gather(io.masks[a.field], a.path) for a in ops if free.get(a.field)
        )

    def linearize(fs: tuple, e) -> Linearize:
        d = types.tangent(e.type) if e is not None else 0
        rows, direct, gathers, stored = [], [], [], []
        actual = []
        for original in fs:
            f = derived.factors[original]
            actual.append(f)
            t, sup = traced(f), analysis.support(pb, f, phase)
            mine = ((i, x.at) for i, x in enumerate(t.ins) if x.at.field in free)
            cols = tuple((i, tuple(sorted(sup[a]))) for i, a in mine if sup[a])
            n = sum(len(c) for _, c in cols)
            direct.append(Buffer(Rows(f, cols), (n, n + 1)) if n else None)
            rows.append(Buffer(Rows(f, cols), (d, n)) if n and d else None)
            gathers.append(tuple(io.gather(x.at) for x in t.ins))
            mine = []
            for side, nodes, reads in () if f is not original else hoist.cuts(f, t):
                via = f.space.left if side is f.space.a else f.space.right
                on = (Rate(analysis.rate(pb, a, phase)) for a in reads)
                on = max(on, key=list(Rate).index)
                buf = io.hoist(Hoisted(f, side, nodes), on)
                mine.append(Gather(buf, Path(f.space, (via,))))
                at.setdefault(on, []).append(Refresh(gathers[-1], mine[-1]))
                hoisted.setdefault(f, []).append((mine[-1], on))
            stored.append(tuple(mine))
        pivots, scale = (
            Buffer(Pivots(e), b) if d else None for b in ((d, d + 2), (d,))
        )
        held = tuple(fixed(f) for f in fs)
        directs.extend(b for b in direct if b is not None)
        return Linearize(
            tuple(actual), tuple(gathers), held, e, loop.damping, scale, tuple(rows),
            tuple(direct), pivots, loop.cost, None, tuple(stored),
        )  # fmt: skip

    for f in pb.of(Factor):
        own = [x.at.field for x in traced(f).ins if x.at.field in eliminate]
        readers.setdefault(own[0] if own else None, []).append(f)
    for e in eliminate:
        if e not in readers:
            continue
        node = staged.linearize(linearize(tuple(readers[e]), e))
        rows, run = tuple(b for b in node.rows if b is not None), (node,)
        if rows:
            fs = tuple(derived.factors.values())
            batch = _batch(pb, e, rows, free, eliminate, keyed is Batching.KEYED, fs)
            w = max(len(s.comps) for s in batch.slots)
            out = (Buffer(Blocks(batch, 2), (w, w)), Buffer(Blocks(batch, 1), (w,)))
            run += (Products(rows, node.pivots, out, loop.solved),)
            products.append(out)
            product_directs[out] = tuple(b for b in node.direct if b is not None)
        mapped = tuple(x for f in readers[e] for x in derived.reads[f])
        form = (pb, phase, e, readers[e], eliminate, schedule, mapped)
        # (a keyed form reads the unreduced columns: none under a stage)
        step.extend(_formed(run, None if node.stages else _forms(*form)))
        back.append((e, rows, node.pivots))
    for f in readers.get(None, ()):
        step.append(linearize((f,), None))
    moved, norms = dict(io.values), (loop.x_sq, loop.step_sq)
    masks, reduced, raw = tuple(io.masks[v] for v, _ in columns), None, None
    pushes, coordinates = (
        [],
        columns + tuple((b.field, free[b.field]) for b in derived.boundaries),
    )
    retained = coordinates
    for field, placement in derived.placements:
        mine = tuple(b for b in maps if b.port.derived is field)
        if not mine:
            continue
        after = tuple(
            (f, c) for f, c in coordinates if f not in {b.port.field for b in mine}
        )
        owned = {b for p in products for b in product_directs[p]}
        remaining = tuple(b for b in directs if b not in owned)
        separate = len(products) > 1 or bool(products and readers.get(None))
        partitions = (
            [(tuple(products), tuple(directs))]
            if not separate
            else [((p,), product_directs[p]) for p in products]
        )
        if separate:
            if remaining:
                partitions.append(((), remaining))
        products, directs = [], []
        for parts, direct in partitions:
            boundary = {b.port.field for b in mine}
            if not parts and all(
                isinstance(b, Buffer)
                and isinstance(b.port, Rows)
                and not any(
                    traced(b.port.factor).ins[i].at.field in boundary
                    for i, cs in b.port.cols
                    if cs
                )
                for b in direct
            ):
                directs.extend(direct)
                continue
            if (
                len(partitions) > 1
                and parts
                and isinstance(parts[0][0].port, Blocks)
                and not any(
                    slot.at.field in {b.port.field for b in mine}
                    for slot in parts[0][0].port.batch.slots
                )
            ):
                products.extend(parts)
                directs.extend(direct)
                continue
            out = tuple(Buffer(Reduced(rank, after)) for rank in (2, 1, 2, 1))
            mapped_nodes = mapping_menu(
                Map(
                    field,
                    placement,
                    mine,
                    coordinates,
                    parts,
                    direct,
                    out,
                    "dense",
                    False,
                ),
                schedule,
            )
            position = len(step)
            if separate and parts:
                position = next(
                    i + 1
                    for i, n in enumerate(step)
                    if any(
                        isinstance(m, Products)
                        and m.out in parts
                        or isinstance(m, Map)
                        and tuple(m.out[2:]) in parts
                        for m in flat((n,))
                    )
                )
            step[position:position] = mapped_nodes
            products.append((out[2], out[3]))
            directs.append((out[0], out[1]))
            product_directs[products[-1]] = (directs[-1],)
        pushes.append((field, placement, mine, coordinates))
        coordinates = after
    if columns:
        system, damped = (Buffer(Reduced(2, columns)) for _ in range(2))
        gradient, diagonal, raw, scale, added, reduced = (
            Buffer(Reduced(1, columns)) for _ in range(6)
        )
        node = Assemble(
            tuple(products), tuple(directs), system, gradient, diagonal, raw
        )
        step.append(staged.assemble(node))

        def solve(kind):
            factor = Buffer(Resource(kind))
            return (
                Factorize(damped, masks, factor, kind, loop.solved),
                Solve(factor, gradient, added, reduced, loop.decrease, loop.solved),
            )

        late.append(Damp(system, diagonal, scale, loop.damping, (damped, added)))
        kinds = SOLVES if ex.factor is None else (ex.factor.value,)
        if schedule.storage.reduced is System.BLOCK_CSR:
            # (a sparse system's factor is fp64 but an fp32 one named)
            named = ex.factor is not None and policy_type(kinds[0]).fp32_factor
            kinds = kinds if named else SPARSE_SOLVES
        alts = tuple(solve(k) for k in kinds)
        rule = Rule("factor", io.columns, default=(FP32IR_MIN,))
        late.extend(alts[0] if len(alts) == 1 else (Menu(rule, alts),))
    if columns or back:
        values = [io.values[v] for v, _ in columns] + [io.values[e] for e, _, _ in back]
        pivots = tuple(p for _, _, p in back)
        node = Stop(tuple(values), raw, pivots, masks, (), loop.g_max, None)
        step.append(staged.stop(node))
    for v, _ in columns:
        moved[v] = io.candidates[v]
        late.append(Retract(v, io.values[v], reduced, io.masks[v], moved[v], norms))
    mapped_step = reduced
    for field, placement, mine, coordinates in reversed(pushes):
        out = Buffer(Reduced(1, coordinates))
        late.append(Pushforward(field, placement, mine, mapped_step, out))
        mapped_step = out
    for e, rows, pivots in back:
        own = Buffer(Pivots(e), (types.tangent(e.type),))
        step_ = mapped_step if rows else None
        late.append(Backsub(rows, pivots, step_, own, loop.decrease, loop.solved))
        moved[e] = io.candidates[e]
        late.append(Retract(e, io.values[e], own, None, moved[e], norms))
        late.extend(staged.back(e, mapped_step, own, moved, loop))
    fs, stored = tuple(pb.of(Factor)), []
    for b, _ in refreshes:
        out = Buffer(b, b.block)
        moved[b.field] = out
        read = tuple(io.gather(a, moved) for a in b.sources)
        late.append(Refresh(read, Gather(out, Path(b.field.space))))
    actual = tuple(derived.factors[f] for f in fs)
    gathers = tuple(
        tuple(io.gather(x.at, moved) for x in traced(f).ins) for f in actual
    )
    for f, read in zip(fs, gathers):
        mine = []
        for h, on in hoisted.get(f, ()):
            if on is Rate.STEP:  # its reads moved: refresh at the candidate
                h = Gather(io.hoist(h.buffer.port, Rate.CANDIDATE), h.path)
                late.append(Refresh(read, h))
            mine.append(h)
        stored.append(tuple(mine))
    held = tuple(fixed(f) for f in fs)
    late.append(Evaluate(actual, gathers, held, loop.merit, tuple(stored)))
    at = {on: tuple(nodes) for on, nodes in at.items()}
    for b, _ in refreshes:
        del io.values[b.field]
    made = Region(phase, at | {Rate.CANDIDATE: tuple(late)}, columns=retained)
    return transition(made, prior, loop)


def transition(region, prior, loop):
    """A region's closing gradient under the preceding region's holds."""

    def columns(r):
        stops = [n for n in r.at[Rate.STEP] if isinstance(n, Stop)]
        raw = dict(stops[0].raw.port.columns) if stops and stops[0].raw else {}
        return raw | {s.field: s.free for n in stops[:1] for s in n.stages}

    free = columns(region)
    covered = prior is not None and all(
        set(c) <= set(free.get(f, ())) for f, c in columns(prior).items()
    )
    # The next objective cannot supply the preceding closing gradient, even
    # with identical holds. Close it in ENTRY before switching the scalars.
    if covered and any(
        getattr(f.loss, "slots", None)
        for n in flat(prior.at[Rate.STEP])
        if isinstance(n, Linearize)
        for f in n.factors
    ):
        covered = False
    entry = ()
    if prior is not None and not covered:
        # A lane's Linearize and Stop share one phase's pivot storage. Give
        # both entry nodes to the receiving region, even with identical holds.
        lanes = prior.lanes() is None
        entry = tuple(
            replace(n, before=(), out=loop.g_prev, closing=None)
            if isinstance(n, Stop)
            else replace(n)
            if lanes and isinstance(n, Linearize)
            else n
            for n in prior.at[Rate.STEP]
        )
    step = tuple(
        replace(
            n,
            before=tuple(Buffer(Mask(m.port.field), m.block, m.dtype) for m in n.masks)
            if covered
            else (),
            closing=loop.g_prev if covered else None,
        )
        if isinstance(n, Stop)
        else n
        for n in region.at[Rate.STEP]
    )
    return replace(region, at=region.at | {Rate.STEP: step}, entry=entry)


def _refusals(pb) -> list:
    """The factors whose losses the nodes do not compute."""
    out = []
    for f in pb.of(Factor):
        valid, loss = analysis.traced(f).valid, f.loss or TrivialLoss()
        if loss.invalid is None and not (valid.op == "const" and valid.val):
            why = "the residual can be invalid, and its loss's invalid rule is unset"
            what, change = f"{loss.kind} loss", "set invalid="
            out.append(Refusal("setting", where(f), what, why, change))
    return out


def _lanes(regions, solver) -> Refusal | None:
    """A trust region per landmark decides each landmark alone: refused but where
    every phase's eliminated rows are lanes of their own (`Region.lanes`, whatever
    its iterations) and no line search searches the whole step."""
    if solver.scope == "global":
        return None
    why = next((w for r in regions if (w := r.lanes())), None)
    if solver.use_projected_line_search:
        why = "the projected line search searches the whole step"
    if why is None:
        return None
    what, change = repr(solver.scope), "leave it 'global'"
    return Refusal("not_built", "TrustRegion.scope", what, why, change)


def settings(solver) -> tuple:
    """The trust region's fields given before the data, each (name, value): the
    plan's key and the class key (`select.class_key`) read them."""
    kept = [f for f in fields(solver) if f.metadata["bind"] != "data"]
    values = ((f, getattr(solver, f.name)) for f in kept)
    return tuple(
        (f.name, float(v) if type(v) is int and f.type in ("float", float) else v)
        for f, v in values
    )


def _key(pb, schedule, solver, eliminate: tuple, rows=(), *, mapped=False) -> tuple:
    """(the plan's key, the problem's identity numbers): one walk (`key_numbers`)."""
    how = (settings(solver), schedule.execution, schedule.storage, eliminate)
    how += (("rows", tuple(rows)),) if rows else ()
    how += (schedule.derived,) if schedule.derived else ()
    if mapped and (schedule.mapping != "dense" or schedule.narrow_mapping is not None):
        how += ((schedule.mapping, schedule.narrow_mapping),)
    return key_numbers("plan", pb, *how, generator_sha())


def lower(pb, schedule: Schedule | None = None, solver=None) -> LogicalPlan:
    schedule = Schedule() if schedule is None else schedule
    if isinstance(schedule.eliminate, Proposed):  # (the order it proposes first)
        schedule = replace(schedule, eliminate=schedule.eliminate.order)
    solver = pb.solver if solver is None else solver
    owners, refused = analysis.order(pb, schedule.eliminate)
    eliminate, rows = (
        tuple(o.field for o in owners if o.kind is kind)
        for kind in (analysis.Kind.ACCUMULATED, analysis.Kind.ROW)
    )
    if schedule.eliminate == analysis.TABLES and not rows and not refused:
        schedule = replace(schedule, eliminate=None)  # (the pivots': the same plan)
    traces = keep(pb.of(Factor))
    refused += stages.refusals(pb, eliminate, rows)
    refused += _refusals(pb)
    made, refs = _key(pb, schedule, solver, eliminate, rows)
    if refused:
        return LogicalPlan(None, schedule, solver, tuple(refused), made)
    io = Streams(pb, eliminate, rows)
    try:
        derived = cut(pb, schedule, (stages.mapped(rows),) if rows else ())
    except Refused as e:
        return LogicalPlan(None, schedule, solver, tuple(e.refusals), made)
    if any(p.value == "cut" for _, p in derived.placements):
        made = _key(pb, schedule, solver, eliminate, rows, mapped=True)[0]
    traces.update(keep(derived.factors.values()))
    phases, regions, prior = pb.of(Phase), [], None
    for p in range(len(phases)) or (None,):
        made_ = region(pb, p, eliminate, schedule, io, prior, derived)
        regions.append(search.sampled(made_, solver))
        prior = regions[-1]
    if derived.boundaries and any(r.search for r in regions):
        return LogicalPlan(None, schedule, solver, (search.mapped(),), made)
    if no := _lanes(regions, solver):
        return LogicalPlan(None, schedule, solver, (no,), made)
    graph = Graph(io.inputs(), io.loop, tuple(regions))
    fields = tuple((refs[id(f)], f) for f in pb.of(Field))
    return LogicalPlan(
        graph,
        schedule,
        solver,
        (),
        made,
        fields,
        derived.placements,
        traces,
        tuple(derived.factors.items()),
    )
