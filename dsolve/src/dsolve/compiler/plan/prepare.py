# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Prepare: what a logical plan resolves to over a problem's checked inputs, as plain
data (no tensor, no device and no storage name): its consumers allocate and launch what
it says.

    prepare(plan, env, arch, budget=None, *, selection) -> PhysicalPlan
    structural(plan, selection, arch) -> covers   the covers with no scene read (a
                       class's, `runtime.compiled_class`): of each region the first choice of
                       its menus' alternatives covered, refused where none is
    PhysicalPlan   plan, receipt (the menus' decisions)
            regions    per phase {rate: the nodes kept}
            runs       per phase the eliminating run (its Linearize in the phase's keyed
                       form, then its Products)
            covers     per phase {rate: its runs (`cover.Run`)}: every node in one run
                       of one implementation of a device (`cover.cover`)
            classes    the block sets of the run's batch (`keyed.batch`) by launch
                       shape, and their `chunks` under the schedule's workspace bytes,
                       each set at its implementation's `Cost`
            reduced    the reduced system's storage, and for block-CSR its `pattern`
            entered    per phase the solve enters (its region's index, the free columns
                       of the placed block's one row under the checked masks; None:
                       the block is no shared row): what a site that selects a
                       shared row's eliminate by its masks will see
            buffers    (`Held`, ...): the bytes of the run's rows (held over the solve:
                       every class's unchunked arrays and the chunks' one arena) and of
                       its products (a chunk's, its largest)
            selection  the site and the sources of its choices (`select.Selection`)

The covers are the selected implementations' (`selection.candidates`, `prefer`). When
no eliminating run's implementation sizes a chunk (`Implementation.cost`: the torch
evaluators' none) the plan is one unchunked pass: no class, chunk, cut or sized
buffer, its registered buffers sized by `buffers.specs`. The buffers prepare does not
size here (the data, the tables, the reduced system and its factor) are admitted where
they are allocated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import chain, product

import numpy as np

from ...errors import Refusal, Refused
from ...ir import analysis, types
from ...ir.analysis import Projection, admit
from ...ir.nodes import Factor, Field, Landmark, Var, refuse
from dsolve.compiler.kernel.cache import numbers
from .cover import cover, exchanged, hold, requested
from . import prepare_cut, stages
from .extent import chunks
from .keyed import batch, placed
from .nodes import (
    ENTRY,
    SEARCH,
    Assemble,
    Buffer,
    Decision,
    Evaluate,
    Linearize,
    Map,
    Menu,
    Products,
    Rate,
)
from .nodes import DataRows, Dtype, ReducedProduct, Retract, Values
from .receipt import Receipt, decide
from .schedule import Placement, System
from .select import covered, speed_windows, unread


@dataclass(frozen=True, eq=False)
class Pattern:
    """The reduced system's blocks: `fields` the retained fields with a column, in
    declaration order; `width` each block's columns (a field's rows in order); `key`
    the lower block entries (row x blocks + column, ascending): the diagonal, each
    block set's pairs, each pair a factor outside the elimination reads."""

    fields: tuple
    width: np.ndarray
    key: np.ndarray

    @property
    def columns(self) -> int:
        return int(self.width.sum())

    def phase(self, columns: tuple, env):
        """The lower pattern (`reduced_csr.Pattern`: the scalar CSR) of a phase's
        system over `columns` ((field, its free components), ...): a block a row
        of a field with a column there, as wide as the field's free components,
        the blocks in the columns' order."""
        from ..reduced_csr import Pattern as Lower

        count = np.array([env.size(f.space) for f in self.fields], dtype=np.int64)
        first, at = np.cumsum(count) - count, {f: i for i, f in enumerate(self.fields)}
        new, width, n = np.full(len(self.width), -1, np.int64), [], 0
        for f, comps in columns:
            i = at[f]
            new[first[i] : first[i] + count[i]] = n + np.arange(count[i])
            width.append(np.full(count[i], len(comps), np.int64))
            n += int(count[i])
        a, b = (new[v] for v in np.divmod(self.key, max(len(self.width), 1)))
        a, b = (v[(a >= 0) & (b >= 0)] for v in (a, b))
        # A phase retaining the block order already has sorted, distinct pairs.
        key = np.maximum(a, b) * n + np.minimum(a, b)
        if np.any(key[1:] <= key[:-1]):
            key = np.unique(key)
        labels = tuple(f.label for f, _ in columns)
        return Lower.of(labels, np.concatenate(width or [new[:0]]), key)

    @property
    def entries(self) -> int:
        """The lower scalar entries."""
        i, j = np.divmod(self.key, max(len(self.width), 1))
        w = self.width
        return int(np.where(i == j, w[i] * (w[i] + 1) // 2, w[i] * w[j]).sum())


@dataclass(frozen=True)
class Held:
    """`bytes` of `what`, held over `life`: "solve", or "chunk" (made and freed chunk
    by chunk: the largest's)."""

    what: str
    bytes: int
    life: str


@dataclass(frozen=True, eq=False)
class RowQuery:
    """One factor's position within a decided Evaluate. The cover and its launches
    have the same address (phase, rate, run), including after partitioning."""

    phase: int
    rate: Rate
    run: int
    node: Evaluate
    index: int


@dataclass(frozen=True, eq=False)
class PhysicalPlan:
    plan: object
    receipt: Receipt
    regions: tuple
    runs: tuple
    covers: tuple
    classes: tuple
    chunks: tuple
    reduced: System
    pattern: Pattern | None
    buffers: tuple
    entered: tuple
    cut: object = None
    selection: object = None

    def row_queries(self) -> tuple:
        """Per phase, the unique Evaluate of each original factor it evaluates.
        Check every phase before launch preparation, even a phase whose queries a
        later one will supersede. Factor identity survives a cut via the lowering,
        never via a label or an assumed partition order.
        """

        def invalid(factor, why):
            change = "provide one Evaluate per factor in each phase that evaluates it"
            refuse("not_built", factor, "Prepared.residuals", why, change)

        originals = {}
        for original, lowered in self.plan.factors:
            if lowered in originals:
                invalid(original, "ambiguous Evaluate ownership after lowering")
            originals[lowered] = original

        phases = []
        for phase, cover in enumerate(self.covers):
            owners = {}
            evaluations = (
                (rate, i, node)
                for rate, runs in cover.items()
                for i, run in enumerate(runs)
                for node in run.nodes
                if isinstance(node, Evaluate)
            )
            for rate, i, node in evaluations:
                for k, factor in enumerate(node.factors):
                    original = originals.get(factor)
                    if original is None:
                        invalid(factor, "Evaluate has no original factor")
                    if original in owners:
                        invalid(
                            original, f"ambiguous Evaluate ownership in phase {phase}"
                        )
                    owners[original] = RowQuery(phase, rate, i, node, k)
            phases.append(owners)
        return tuple(phases)

    def __capture_children__(self) -> dict:
        """(`runtime.capture`) Host data throughout: no device buffer is a physical
        plan's, so a capture's inventory of the stages holding one walks nothing
        here."""
        return {}


def _no(what: str, why: str):
    change = "solve with device='cpu'"
    raise Refused([Refusal("not_built", "prepare", what, why, change)])


def _covers(plan, regions, chosen, arch: str, env) -> tuple:
    """Each region's cover by the `chosen` selection's implementations and choices on
    `arch`; a strict choice that ran nowhere refused (`select.covered`)."""
    out = tuple(_cover(plan, r, chosen, arch, env) for r in regions)
    covered(chosen, out)
    for at, runs in zip(regions, out, strict=True):
        hold(at, runs, chosen.prefer)
        exchanged(runs)
    return out


def _cover(plan, region, chosen, arch: str, env) -> dict:
    at = dict(candidates=chosen.candidates, prefer=chosen.prefer, forbid=chosen.forbid)
    return cover(region, plan.schedule, device=True, env=env, arch=arch, **at)


def structural(plan, selection, arch: str) -> tuple | None:
    """(module docstring) A region's choice is covered as `_covers` covers a decided
    one. None where a policy the selection requests assigns runs by the sizes
    (`Implementation.assign`): a scene's cover judges it."""
    if any(i.assign and requested(selection.prefer, i) for i in selection.candidates):
        return None

    def choices(nodes):  # (each choice of the menus' alternatives, flat)
        each = (
            [c for alt in n.alternatives for c in choices(alt)]
            if isinstance(n, Menu)
            else [(n,)]
            for n in nodes
        )
        return [sum(c, ()) for c in product(*each)]

    found = []
    for r in plan.graph.regions:
        at = {**r.at, ENTRY: r.entry, SEARCH: r.search}
        at = {k: ns for k, ns in at.items() if ns}
        first = None
        for choice in product(*map(choices, at.values())):
            region = dict(zip(at, choice))
            try:
                runs = _cover(plan, region, selection, arch, None)
                hold(region, runs, selection.prefer)
                exchanged(runs)
            except Refused as refused:
                first = first or refused
                continue
            found.append(region)
            break
        else:
            raise first
    return _covers(plan, found, selection, arch, None)


def covers(physical, selection, arch: str, env) -> tuple:
    """The covers `selection` makes of the plan site's `physical` regions on `arch`."""
    return _covers(physical.plan, physical.regions, selection, arch, env)


def _run(nodes: tuple) -> tuple:
    """The eliminating run of a phase's step-rate nodes."""
    out = [n for n in nodes if isinstance(n, Linearize) and n.eliminate is not None]
    if len(out) != 1:
        _no(f"{len(out)} eliminated fields", "it prepares one elimination")
    (n,) = out
    if n.form is None:
        _no("an elimination in no keyed form", "it prepares a keyed batch's classes")
    mine = [p for p in nodes if isinstance(p, Products) and p.pivots is n.pivots]
    if not mine:
        _no(
            "an elimination with no rows (points only)",
            "it prepares a run with Products",
        )
    blocks = (b for s in n.form.table.slots for b in s.blocks)
    if any(b.sources for b in blocks) and not prepare_cut.check(nodes):
        _no("a derived field with no chain alias", "the GPU requires CUT placement")
    return (n, *mine)


def _pattern(env, eliminate, lay) -> Pattern:
    pb, checked_inputs = env.pb, env.checked_inputs
    eliminated = set(eliminate) if isinstance(eliminate, tuple) else {eliminate}
    layouts = lay if isinstance(lay, tuple) else (lay,)
    fields = [
        f
        for f in pb.of(Field)
        if isinstance(f, (Var, Landmark))
        and f not in eliminated
        and types.tangent(f.type)
    ]
    count = np.array([env.size(f.space) for f in fields], dtype=np.int64)
    first = dict(zip(fields, np.cumsum(count) - count))
    width = np.repeat([types.tangent(f.type) for f in fields], count).astype(np.int64)
    nb = len(width)
    keys = [np.arange(nb, dtype=np.int64) * (nb + 1)]
    for layout in layouts:
        base = [first[f] if f in first else -1 for f in layout.fields]
        for c in layout.classes:  # one clique per eliminated neighbor set
            field, row = layout.block[c.sets, : c.blocks].transpose(2, 0, 1)
            origin = np.array(base, dtype=np.int64)[field]
            ids = np.where((field >= 0) & (origin >= 0), origin + row, -1)
            i, j = np.tril_indices(c.blocks, -1)
            a, b = ids[:, i].reshape(-1), ids[:, j].reshape(-1)
            keep = (a >= 0) & (b >= 0)
            keys.append(np.maximum(a, b)[keep] * nb + np.minimum(a, b)[keep])
    for f in pb.of(Factor):  # outside the elimination: each pair of its blocks
        ins = list(analysis.reads(f))
        if any(x.field in eliminated for x in ins):
            continue
        blocks = [
            first[x.field] + checked_inputs.resolve(x.path)
            for x in ins
            if x.field in first
        ]
        keys += [
            np.maximum(a, b) * nb + np.minimum(a, b)
            for i, a in enumerate(blocks)
            for b in blocks[:i]
        ]
    # Cliques overlap heavily. Sort their integer pairs once and take run starts.
    pairs = np.concatenate(keys)
    pairs.sort()
    if len(pairs):
        pairs = pairs[np.r_[True, pairs[1:] != pairs[:-1]]]
    return Pattern(tuple(fields), width, pairs)


def _entered(env, runs: tuple, lay) -> tuple:
    out = []
    for k in analysis.entered(env.pb):
        form, free = runs[k or 0][0].form, None
        c = form.coupling
        if form.placement is Placement.SHARED_ROW and c.placed is not None:
            (held,) = lay.held(placed(form.table, c), c.placed, k)
            free = tuple(np.flatnonzero(~held).tolist())
        out.append((k or 0, free))
    return tuple(out)


def current(plan, checked_inputs, trusted=False):
    """Prepare declaration identities and phase predecessors to the problem that
    runs."""
    from .lower import lower, transition

    pb, schedule = checked_inputs.pb, plan.schedule
    if any(f not in pb.nodes for _, f in plan.fields):
        nums = numbers(pb)
        nodes = {nums[id(f)]: f for f in pb.of(Field)}
        fields = {f: nodes[i] for i, f in plan.fields}
        asked = plan.schedule.eliminate
        schedule = replace(
            plan.schedule,
            eliminate=asked
            if asked is None or isinstance(asked, str)
            else tuple(fields[f] for f in asked),
        )
        other = lower(pb, schedule, plan.solver)
        if other.key != plan.key:
            raise ValueError(
                "a logical plan can be prepared only for a problem with the same key"
            )
        plan = other
    stages.certify(plan, checked_inputs, schedule, trusted)
    prior, regions = None, []
    entered = analysis.entered_phases(pb, plan.solver)
    for i, r in enumerate(plan.graph.regions):
        if (prior.phase if prior else None) != (i - 1 if i else None):
            r = transition(r, prior, plan.graph.loop)
        regions.append(r)
        if r.phase in entered:
            prior = r
    return replace(plan, graph=replace(plan.graph, regions=tuple(regions)))


def _ran(receipt, covers) -> Receipt:
    ran = (
        (on.value, x.name, x.implementation.named)
        for c in covers
        for on in c
        for x in c[on]
    )
    return replace(receipt, runs=tuple(ran))


def _product_ports(plan, regions, covers):
    """Bind compatible runs through full reduced products in the decided graph."""
    changed, merits = {}, {}
    for cover in covers:
        runs = cover.get(Rate.STEP, ())
        rows = [
            (n, r.implementation)
            for r in runs
            for n in r.nodes
            if isinstance(n, Linearize)
        ]
        # (a class that eliminates evaluates the factors without a pivot apart: their
        # merit walks no owner)
        walks = {impl.physical for n, impl in rows if n.eliminate is not None}
        owners = {f: (impl, n) for n, impl in rows for f in n.factors}
        for rs in cover.values():
            for run in rs:
                if run.implementation.companion is None:
                    continue
                for node in (n for n in run.nodes if isinstance(n, Evaluate)):
                    partitions = {}
                    for k, factor in enumerate(node.factors):
                        owner, lin = owners.get(factor, (run.implementation, None))
                        impl = owner.companion((Evaluate,)) if owner.companion else None
                        impl = impl or run.implementation
                        alone = lin and lin.eliminate is None and impl.physical in walks
                        partitions.setdefault((impl, bool(alone)), []).append(k)
                    if len(partitions) > 1:
                        merits[node] = tuple(
                            (
                                replace(
                                    node,
                                    **{
                                        name: tuple(
                                            getattr(node, name)[k] for k in indices
                                        )
                                        for name in (
                                            "factors",
                                            "gathers",
                                            "fixed",
                                            "stored",
                                        )
                                    },
                                ),
                                impl,
                            )
                            for (impl, _), indices in partitions.items()
                        )
        producers = {
            n.out: (r, n) for r in runs for n in r.nodes if isinstance(n, Products)
        }
        producers |= {
            tuple(n.out[2:]): (r, n)
            for r in runs
            for n in r.nodes
            if isinstance(n, Map)
        }
        for run in runs:
            ranks = run.implementation.product_ranks
            for asm in (n for n in run.nodes if ranks and isinstance(n, Assemble)):
                direct, products = list(asm.direct), []
                retained = [
                    n
                    for r in runs
                    if r.implementation.product_ranks == ranks
                    for n in r.nodes
                    if isinstance(n, Linearize) and n.eliminate is None
                ]
                for pair in asm.products:
                    if pair not in producers:
                        products.append(pair)
                        continue
                    producer, node = producers[pair]
                    if (
                        isinstance(node, Map)
                        and len(asm.products) == 1
                        and not retained
                    ):
                        products.append(pair)
                        continue
                    if producer.implementation.product_ranks != ranks or (
                        len(asm.products) == 1
                        and producer.implementation.physical
                        == run.implementation.physical
                        and not retained
                    ):
                        products.append(pair)
                        continue
                    batch = None if isinstance(node, Map) else pair[0].port.batch
                    ports = tuple(
                        Buffer(ReducedProduct(k, asm.system.port.columns, batch))
                        for k in ranks
                    )
                    changed[node] = replace(node, out=ports)
                    products.append(ports)
                    if isinstance(node, Map):
                        direct = [b for b in direct if b != tuple(node.out[:2])]
                        continue
                    for lin in producer.nodes:
                        if isinstance(lin, Linearize) and lin.pivots is node.pivots:
                            direct = [b for b in direct if b not in lin.direct]
                for lin in retained:
                    ports = tuple(
                        Buffer(ReducedProduct(k, asm.system.port.columns, None))
                        for k in ranks
                    )
                    changed[lin] = replace(lin, out=ports)
                    products.append(ports)
                    direct = [b for b in direct if b not in lin.direct]
                if tuple(products) != asm.products:
                    changed[asm] = replace(
                        asm,
                        products=tuple(products),
                        direct=tuple(direct),
                        raws=tuple(p for p in asm.raws if p[0] in direct),
                    )
    if not changed and not merits:
        return plan, regions, covers

    def bound(nodes):
        return tuple(
            m
            for n in nodes
            for m in (
                tuple(m for m, _ in merits[n]) if n in merits else (changed.get(n, n),)
            )
        )

    regions = [{on: bound(ns) for on, ns in at.items()} for at in regions]
    graph = tuple(
        replace(
            r,
            at={on: at[on] for on in r.at},
            entry=at.get(ENTRY, ()),
            search=at.get(SEARCH, ()),
        )
        for r, at in zip(plan.graph.regions, regions, strict=True)
    )
    covers = tuple(
        {
            on: tuple(
                item
                for r in runs
                for item in (
                    tuple(
                        replace(r, nodes=(n,), implementation=i)
                        for n, i in merits[r.nodes[0]]
                    )
                    if len(r.nodes) == 1 and r.nodes[0] in merits
                    else (replace(r, nodes=bound(r.nodes)),)
                )
            )
            for on, runs in c.items()
        }
        for c in covers
    )
    return replace(plan, graph=replace(plan.graph, regions=graph)), regions, covers


def system_pattern(env, regions):
    """The reduced blocks of the decided products. No square for all-held rows."""
    step = [n for r in regions for n in r.get(Rate.STEP, ())]
    if not any(isinstance(n, Assemble) for n in step):
        return None
    over = tuple(
        dict.fromkeys(
            (n.pivots.port.field, n.out[0].port.batch)
            for n in step
            if isinstance(n, Products)
        )
    )
    return _pattern(
        env,
        tuple(dict.fromkeys(f for f, _ in over)),
        tuple(env.layout(rows) for _, rows in over),
    )


def _unchunked(plan, env, regions, receipt, covers, selection) -> PhysicalPlan | None:
    """The plan site's one pass when no eliminating run's implementation sizes a
    chunk, else None. A block-sparse reduced system has its `pattern`: the one
    eliminated field's block sets and the pairs outside it (`_pattern`)."""
    eliminating = [
        x
        for c in covers
        for x in c.get(Rate.STEP, ())
        if isinstance(x.nodes[0], Linearize) and x.nodes[0].eliminate is not None
    ]
    if any(x.implementation.cost is not None for x in eliminating):
        return None
    entered = tuple((k or 0, None) for k in analysis.entered(env.pb))
    reduced, pattern = plan.schedule.storage.reduced or System.DENSE, None
    if reduced is System.BLOCK_CSR:
        pattern = system_pattern(env, regions)
    receipt = _ran(receipt, covers)
    return PhysicalPlan(
        plan,
        receipt,
        tuple(regions),
        (),
        covers,
        (),
        (),
        reduced,
        pattern,
        (),
        entered,
        selection=selection,
    )


def _fixed(inputs, regions, env, offered):
    """The floor for fixed rows and their size before placement. Working
    values and distinct trial destinations stay fixed even on a donated
    restart. A released column still needs a member copy at least float32
    wide. Omit it if a placement could have fewer rows than the input."""
    rows = {b for b in inputs if isinstance(b.port, Values)}
    data = {
        b
        for b in inputs
        if isinstance(b.port, DataRows) and b.port.field not in offered
    }
    for region in regions:
        candidates = region.get(Rate.CANDIDATE, ())
        rows.update(n.out for n in candidates if isinstance(n, Retract))
        for n in region.get(Rate.STEP, ()):
            if not isinstance(n, Linearize):
                continue
            for g in chain.from_iterable(n.gathers):
                b = g.buffer
                if b in data and env.size(g.path.start) < env.size(b.port.field.space):
                    data.remove(b)
    floor = declared = sum(map(env.bytes, rows))
    for b in data:
        size = env.bytes(b)
        declared += size
        floor += min(size, env.bytes(replace(b, dtype=Dtype.F32)))
    return floor, declared


def prepare(
    plan,
    env,
    arch: str,
    budget: int | None = None,
    *,
    loop: bool = True,
    selection,
    trusted=False,
    boxed=None,
    check_minimum=None,
    offered=(),
) -> PhysicalPlan:
    """`plan` over `env`'s checked rows on `arch` (module docstring). `budget`: the
    bytes its sized buffers may hold, refused by name past it. `loop=False`
    prepares standalone stages, whose caller owns the iterations, rather than a solve.
    `selection`: the implementations and choices (`select.select`).
    `trusted`: a class's scene's, its recipe's declarations trusted (`certify`).
    `boxed`: host rows its caller's check held inside their boxes (`admit`).
    `offered`: fields that may already have device storage at admission."""
    try:  # (a refusal before the cover names the requests it refuses, `unread`)
        plan.require_complete()
        admit(
            env.checked_inputs,
            plan.solver if loop else None,
            projection=Projection(clamps_components=True),
            boxed=boxed,
        )
        plan = current(plan, env.checked_inputs, trusted)
        regions, receipt = decide(plan, env, arch)
    except Refused as refused:
        raise unread(selection, refused)
    covers = _covers(plan, regions, selection, arch, env)
    plan, regions, covers = _product_ports(plan, regions, covers)
    if check_minimum is not None:
        # Only the selected cover can say which buffers are mandatory. A
        # refused minimum needs neither the sparse pattern nor a stage setup.
        sparse = plan.schedule.storage.reduced is System.BLOCK_CSR
        fixed, declared = _fixed(plan.graph.inputs, regions, env, offered)
        pending = []
        for region, cover in zip(regions, covers):
            for run in cover.get(Rate.STEP, ()):
                minimum = getattr(run.implementation.prepare, "minimum", None)
                if minimum is not None:
                    n = minimum(
                        run.nodes,
                        region[Rate.STEP],
                        env,
                        arch,
                        sparse,
                        speed_windows(arch),
                    )
                    if n:
                        cross, sums, aim = n
                        size = cross + sums + fixed
                        # Without sources dense admission may defer dry launches.
                        # Never raise its existing cross check beyond the fixed
                        # declarations that even this shorter inventory counts.
                        if not sparse and not env.checked_inputs.sources:
                            size = min(size, max(cross, declared))
                        name = run.implementation.named
                        if sparse and len(regions) > 1:
                            # The ladder uses the last target reached by the
                            # cross checks. A stronger refusal in an earlier
                            # phase must not hide a later phase's target.
                            check_minimum(cross, aim, name)
                            pending.append((size, name))
                        else:
                            check_minimum(size, aim, name)
        for size, name in pending:
            check_minimum(size, None, name)
    one = _unchunked(plan, env, regions, receipt, covers, selection)
    if one is not None:
        return one
    prepare_cut.placements(plan)
    runs = tuple(_run(r[Rate.STEP]) for r in regions)
    batches = {batch(run[0].form) for run in runs}
    if len(batches) != 1:
        _no("phases of several batches", "one layout serves every phase")
    lay, storage = env.layout(batches.pop()), plan.schedule.storage
    if not lay.classes:
        _no("an elimination with no observation", "its classes hold block sets")
    receipt = _ran(receipt, covers)
    implementations = {
        x.implementation
        for c, run in zip(covers, runs)
        for x in c[Rate.STEP]
        if x.nodes[0] is run[0]
    }
    costs = [
        [i.cost and i.cost(runs[0], c, storage) for c in lay.classes]
        for i in implementations
    ]
    if len(costs) != 1 or None in costs[0]:
        _no("a run whose implementation sizes no chunk", "it streams by a set's cost")
    (cost,) = costs
    cut = prepare_cut.prepare(env, regions, lay)
    cost = prepare_cut.costs(cut, cost)
    sized = tuple(
        tuple(
            Decision(n, arch, at, ts, sum(at >= t for t in ts)) for n, at, ts in x.rules
        )
        for x in cost
    )
    receipt = replace(receipt, sized=sized, mappings=prepare_cut.mappings(cut))
    cks = chunks(lay.classes, storage.workspace_bytes, [c.per_set for c in cost])
    whole = storage.workspace_bytes is None
    most = [max(k.last - k.first for k in cks if k.cls == i) for i in range(len(cost))]
    rows = sum(
        len(c.sets) * (sum(x.held) + whole * sum(x.chunked))
        for c, x in zip(lay.classes, cost)
    )
    rows += 0 if whole else max(x.arena(n) for x, n in zip(cost, most))
    products = max(sum(cost[k.cls].made(k.last - k.first)) for k in cks)
    buffers = (Held("rows", rows, "solve"), Held("products", products, "chunk"))
    need = rows + products
    if budget is not None and need > budget:
        why = "the elimination's rows and a chunk's products are held together"
        change = f"a budget >= {need}, or smaller Storage.workspace_bytes"
        raise Refused(
            [Refusal("not_built", f"budget={budget}", f"{need} bytes", why, change)]
        )
    reduced = storage.reduced or System.DENSE
    pattern = (
        _pattern(
            env,
            runs[0][0].eliminate,
            lay if cut is None else prepare_cut.physical(env, runs[0][0].form),
        )
        if reduced is System.BLOCK_CSR
        else None
    )
    return PhysicalPlan(
        plan,
        receipt,
        tuple(regions),
        runs,
        covers,
        lay.classes,
        cks,
        reduced,
        pattern,
        buffers,
        _entered(env, runs, lay),
        cut=cut,
        selection=selection,
    )
