# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A physical plan's runs over its registered buffers, as the driver's
stages (`driver.Stages`), every run launched by what its implementation prepared
(`Implementation.prepare`: a `plan.buffers.Launch`).

    PlanStages.structural(physical, checked_inputs, device, cache, store_bytes)
                    the structural entry (`prepared`'s allocate=False, before a
                    release): the specs, the refusals that read the plan, its cover
                    and the inputs' structure (a run
                    whose implementation prepares no launch), each run's
                    admission (`Implementation.admit`, every run of every phase:
                    the implementation's refusals and the buffers its launch will
                    keep apart, `admitted`), then a class's refusals over all its
                    runs (`Implementation.admitted`), and a buffer one keeps apart that
                    another's run touches refused (`buffers.crossing`); then the
                    inputs staged as the CPU tensors the fill uploads
                    (`interpret.inputs`, `torch.to_torch`: one torch takes no dtype
                    of refused by name); no implementation's prepare run, nothing
                    compiled or allocated; `launches` and `capturable` None until
                    `launch`
    PlanStages(physical, checked_inputs, device, cache=None, store_bytes=None)
                    the structural entry, then `launch(cache)`; with a cache, its
                    store's tables within `store_bytes` (0: none, `Buffers.table`)
        launch(cache)   every run's launch prepared in place (`Implementation.prepare`,
                    the cover's order), once; a launch that keeps apart other
                    buffers than its admission declared is refused by its
                    implementation's name, and so is, again, a crossing.
                    `cache`: the engine's compile cache (`compiler.kernel.cache.CompileCache`,
                    the instance its caller holds, never one made here), handed to
                    every implementation's prepare: each kernel a run compiles goes
                    through it, and one that compiles nothing ignores it (None: on the
                    CPU, where `prepared` refuses a generated class, and a test's
                    direct call, where a run that compiles refuses by name)
        specs       every registered buffer (`plan.buffers.specs`), sized before any
                    allocation
        allocate()  after `launch`: the bytes held at fixed addresses (`allocated`,
                    None before): the inputs, the loop's numbers, each phase's
                    candidates and every buffer a capturable launch reads or writes
                    (`Launch`: but one it keeps apart or holds, which it binds, and
                    another reads at its tensor; an eager run's write is copied in),
                    the rest what its writer made; the inputs loaded from what the
                    structure staged, the snapshot each solve restores (a host
                    one's fp64 on the host, rows on a device moved there once, but
                    the owned tensor itself where each class that reads them keeps
                    them on the device: `Launch.snapshot`), each loaded from its
                    snapshot. An input only an implementation's
                    representation serves (`released`: one its writer `releases` and
                    no launch `reads`) is neither: its snapshot feeds the writer,
                    each solve's restore that one too
        solver      the solve's trust region (its initial radius: the first merit's)
        capturable  every launch is, and the cover has no projected search
        uploads     the host-to-device copies so far (a solve's inputs)

Between solves (`Prepared.load`):

    load        the baseline of every solve from now: each field's rows
                `initial[field]` its restart state, each data field's `data[field]`
                its buffer (a released one's: the rows its writers read, the plan's
                own copy under "owned" where they are the caller's storage), each
                loaded once, after every range check; then each writer of one runs
                once, from every source's values in force (a partial write: the
                others' as loaded before)

The driver's calls, each the plan's nodes of a phase (its region's runs, in order):

    begin       the solve's start: each field's restart state (the snapshot taken
                here or a load's: a device copy, no upload); then each writer of
                what an implementation makes of input values (`Launch.refreshes`)
                whose source was loaded since it ran (the first solve's: every
                writer), once, before any phase (`_refresh`). Rows given it (a prepared
                plan's solve gives none) are loaded first
                (`load`): they persist
    phase(k)    a later phase's ENTRY runs first, under the holds it leaves (its closing
                gradient, `Loop.g_prev`); then everything but the inputs is forgotten,
                the masks are the phase's (`free`), a Stop's `before` the phase
                before's, and the slow-rate runs run; the phase's commits are its
                candidates (a field it retracts) with their values. Returns the fixed
                rows' cost for the driver to restore in its reported summaries
    merit       the step-rate runs at the committed values (the phase's Jacobi scale
                taken there), the cost into `out`
    reduce      the step-rate runs at damping tr.mu: sc g_max (a later phase's first:
                tr.gprev, its closing gradient). The committed cost is merit's: a
                generated class skips it unless a launch reads it (`launch`). The
                phase's first is at the merit's point: it runs them again only at
                another damping than the merit's (a solve's own initial radius,
                `Engine.solve(solver=)`)
    solve       the candidate-rate runs to the last Damp, Factorize or Solve; settle:
                sc solved
    backsub     then to the last Pushforward, Backsub or Retract: sc model, step_norm,
                x_norm
    evaluate    the rest: sc cost (NaN where a node failed), sc solved again (a
                back-substitution can fail)
    boundaries  where the phase searches (`plan.torch.searched`, at its entry): a
                host step after evaluate, one outer's projected line search
                (`plan.search.projected`) on an active trust region and a valid step. A
                contraction's candidate, cost and step norm replace the full
                step's; `line_search` counts the contracted and the failed
    statistics  asked, after the solve: the landmarks' statistics at the committed
                values, each factor's by the implementation that linearizes it in the
                phase the solve ended in (`Implementation.statistics`: the query,
                made at the first request and checked before the solve,
                `check_statistics`)

Before every linearization the loop's numbers but `damping` and `solved` are zero, the
closing gradient the phase entered with is restored, `damping` is 1 / the radius and
`solved` True: `interpret.run`'s law, so that on the CPU the torch evaluators give its
costs and values bitwise. A buffer one implementation keeps apart (`Launch.private`)
that a run of another reads or writes (`buffers.crossing`) is refused by name at the
admission, and at `launch`. `release()` releases every launch
(`Launch.release`), then the registry.

A published buffer is contiguous in its shape. A generated class's own launch (made by
a prepare of exactly a type of `generator.implementation.DOORS`) binds the tensors
checked at its prepare. Any other
run or hook (`phase`, `allocate`) is user code: each value it puts to be held is checked
(`Buffers.writer`: a copy or fill into allocated storage binds nothing), then each
shaped buffer it writes and each tensor it holds (`Launch.held`). A tensor, or the one a
backend's argument views (`backend.operand`), passes in the layout the registry adopts
(`buffers.in_layout`), a number of a one-entry buffer as given: any other kind is
refused by name.
"""

from __future__ import annotations

import math
from collections import ChainMap, Counter
from contextlib import ExitStack
from functools import partial

import numpy as np
import torch

from dsolve.compiler.kernel.backend import operand
from dsolve.compiler.buffers import check_capacity
from dsolve.compiler.plan import search
from dsolve.compiler.plan.buffers import Buffers, check_sizes, crossing, held, specs
from dsolve.compiler.plan.buffers import in_layout, reads_host, touched
from dsolve.compiler.data_rows import chunks
from dsolve.ir.analysis.normal import leaves
from dsolve.ir.nodes import Derived, computed, native
from dsolve.compiler.plan.interpret import fill, inputs as host_rows
from dsolve.compiler.plan.nodes import (
    ENTRY,
    SEARCH,
    Backsub,
    Buffer,
    DataRows,
    Damp,
    Dtype,
    Evaluate,
    Factorize,
    Gather,
    Linearize,
    Mask,
    Pushforward,
    Rate,
    Refresh,
    ReducedProduct,
    Retract,
    Rows,
    Solve,
    Stop,
    Values,
)
from dsolve.compiler.plan.torch import (
    LOG_DEPTH,
    STATISTICS,
    ExecutionContext,
    Numbers,
    against,
    finite_linearization,
    merit,
    refresh as torch_refresh,
    rows as torch_rows,
    searched,
    to_torch,
)
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.products import made
from dsolve.errors import Collector, Refusal, Refused, not_built
from dsolve.ir.nodes import Count, Data, Factor, Landmark, Path, where
from dsolve.solver import trust_region as TR
from dsolve.solver.trust_region import P

from dsolve.runtime import sparse_solve as block_solve, reduced_solve  # noqa: F401  (registers the linear solves)
from .driver import Boundary
from .fixed_cost import can_have_fixed_rows, family_view, rows as fixed_rows
from .plan_storage import COUNTING, Inventory, _capture_storage, _lane_sizes
from .plan_storage import transients
from .release import After

F64 = torch.float64
_SOLVES = (Damp, Factorize, Solve)
_ACTIVE = TR.STATE.index("active")
_BACKSUBS = (Pushforward, Backsub, Retract)


def _after(runs: list, kinds: tuple) -> int:
    """The index after the last run with a node of `kinds` (0: none)."""
    at = [i for i, r in enumerate(runs) if any(isinstance(n, kinds) for n in r.nodes)]
    return max(at, default=-1) + 1


def _lanes(cover, launches=None):
    """The one producer of what a phase's per-landmark acceptance reads of each lane:
    the merit and damping (its Linearize, Evaluate), the gradient (Stop), the model
    decrease (Backsub) and the norms (Retract), else refused: at the cover's admission
    (`launches` None) one implementation, at its launch one object (a launch's
    `lanes`)."""
    made = set()
    for on, runs in cover.items():
        xs = (
            [r.implementation.named for r in runs] if launches is None else launches[on]
        )
        for run, x in zip(runs, xs):
            for n in run.nodes:
                lin = isinstance(n, Linearize) and n.eliminate is not None
                if lin or isinstance(n, (Stop, Backsub, Retract, Evaluate)):
                    made.add(x if launches is None else getattr(x, "lanes", None))
    if len(made) == 1 and None not in made:
        return made.pop()
    why = "a trust region per landmark reads each lane's merit, damping, gradient, "
    why += "model decrease and norms from the one implementation of the phase that "
    why += "makes them all"
    change = 'pass hints=dsolve.Hints(use={"Linearize": "points1"})'
    raise not_built(
        "TrustRegion.scope",
        "'landmark' on a mixed cover",
        why,
        change,
    )


def _with_phase_peaks(sized, phases):
    """Count fixed storage once and each phase's transient declaration in full."""
    total = sized.copy()
    for i, phase in enumerate(phases):
        for name, spec in phase.items():
            # Even a repeated name contributes its declared bytes in each phase.
            key = (i, name) if name in total else name
            total[key] = spec
    return total


class PlanStages:
    """A physical plan as the driver's stages (module docstring)."""

    resolved: dict = {}  # (what its prepare resolved: the reduced form's reason)
    arrays = "owned"  # (default of allocate, set by Prepared before allocation)
    counts = None  # (a budgeted plan's `plan_storage.Counts`, `_admit`)

    def about(self, device) -> str:
        """What runs its covers, as their implementations declare it (`described`)."""
        from dsolve.compiler.registry import described

        runs = (r for c in self.physical.covers for x in c.values() for r in x)
        return described((r.implementation for r in runs), device)

    def __init__(self, physical, checked_inputs, device, cache=None, store_bytes=None):
        self.cache, self.store_bytes = cache, store_bytes
        with block_solve.Analyses() as self.analyses:
            self._structure(physical, checked_inputs, device)
            self.launch(cache)

    @classmethod
    def structural(
        cls,
        physical,
        checked_inputs,
        device,
        cache=None,
        store_bytes=None,
        menu=None,
        analyses=None,
        donors=None,
    ) -> PlanStages:
        """The structural entry (module docstring): no launch prepared."""
        stages = cls.__new__(cls)
        stages.cache, stages.store_bytes = cache, store_bytes
        with block_solve.Analyses.trial(analyses) as stages.analyses:
            stages._structure(physical, checked_inputs, device, menu, donors)
        return stages

    def _admit(self, total, dev, regions) -> None:
        """`total` admitted on `dev` with what admission adds (`transients`), counted
        in `counted`. Refused by capacity, the refusal carries the plan's `Counts`
        (`counts`) where the storage ladder counts its step's other budgets from them
        (`COUNTING`), else none."""
        try:
            self.counted = check_sizes(total | transients(self, total), dev, regions)
        except Refused as error:
            if COUNTING.get():
                error.counts = self.inventory.counts(self, total)
            raise

    def _structure(self, physical, checked_inputs, device, menu=None, donors=None):
        plan = physical.plan
        self.physical, self.plan, self.loop = physical, plan, plan.graph.loop
        # Public queries take the last phase evaluating each factor, including
        # when that phase uses the torch evaluator.
        self.row_queries = ChainMap(*reversed(physical.row_queries()))
        self.env = ExecutionContext(
            checked_inputs, plan.solver, checked_inputs.pb.damped, device
        )
        self.env.memo[block_solve.Analyses] = self.analyses
        checked_inputs.drop_proofs()  # (an attempt starts from no earlier one's rows)
        dev, inputs = self.env.device, plan.graph.inputs
        runs = [r for c in physical.covers for rs in c.values() for r in rs]
        sparse = any(r.implementation.prepare is block_solve.prepare for r in runs)
        if sparse:
            block_solve.admit_device(dev)
        self.env.size_runs = {}
        at = (plan, physical.regions, physical.covers, self.env)
        self.specs = made("mixed layout", specs, *at, physical.pattern)
        self.products = {b for b in self.specs if isinstance(b.port, ReducedProduct)}
        self.retracts = [  # (per phase, in the cover's order)
            [n for n in at.get(Rate.CANDIDATE, ()) if isinstance(n, Retract)]
            for at in physical.regions[: len(physical.covers)]
        ]
        self.fixed = {b for b in inputs if self.specs[b].shape is not None}
        self.fixed |= set(self.loop) | {n.out for rs in self.retracts for n in rs}
        # (what the stages' own steps read, write or commit, `_capture_storage`: the
        # fixed, a Stop's `before` it puts, a search's trials and numbers it reads)
        steps = [n for on in physical.regions for n in on.get(Rate.STEP, ())]
        before = (n.before for n in steps if isinstance(n, Stop))
        self.touches = self.fixed.union(*before)
        for n in (n for on in physical.regions for n in on.get(SEARCH, ())):
            self.touches.update((n.alpha, *n.sampled, *n.trial))
        store = self.cache.shared if self.cache and self.store_bytes != 0 else None
        self.bufs = Buffers(self.specs, dev, store, self.store_bytes)
        self.admitted = []  # (each run, the buffers its launch keeps apart)
        site, classes = dict(plan=plan, env=self.env, buffers=self.bufs), {}
        for cover in physical.covers if plan.solver.scope == "landmark" else ():
            _lanes(cover)  # (and at the launch: `_launch`)
        for run in runs:
            _preparable(run)
            impl, kept = run.implementation, frozenset()
            if impl.admit is not None:
                kept = impl.admit(run.nodes, **site)
            if impl.admitted is not None:  # (a class's runs, `Implementation.admitted`)
                classes.setdefault(impl.named, (impl.admitted, []))[1].extend(run.nodes)
            self.admitted.append((run, kept))
        for admitted, nodes in classes.values():
            admitted(tuple(nodes), **site)
        _apart(crossing(self.admitted))
        self.allocated = None
        self.adopted = self._inputs_at(donors) if donors else {}
        # Values move. Only their restart snapshot may share the donor.
        self.restarts = {
            b: self.adopted.pop(b)
            for b in inputs
            if isinstance(b.port, Values) and b in self.adopted
        }
        self.inventory = Inventory(self, runs, menu)
        sized, phases = self.inventory.admission(self, sparse)
        if plan.solver.scope != "landmark":  # (`previous`: the points an accept left)
            moved = (b for b in inputs if isinstance(b.port, Values))
            sized = sized | {("previous", b): self.specs[b] for b in moved}
        total = _with_phase_peaks(sized, phases)
        # (the device bytes admitted: the storage ladder widens a budget by them, and
        # counts its other budgets from them, `counts`)
        self._admit(total, dev, physical.regions)
        # (what the runs measure on the device, cuDSS's analysis: once the rest is
        # admitted, then counted with it, `Implementation.measured`)
        if measured := self.inventory.measure(self):
            total = total | measured
            self._admit(total, dev, physical.regions)
        if COUNTING.get():  # (the storage ladder's, `_admit`)
            self.counts = self.inventory.counts(self, total)
        self.staged = host_rows(plan.graph, checked_inputs)  # (what `allocate` uploads)
        for b, x in self.staged.items():  # (before anything is made: `_in_range`)
            if isinstance(b.port, DataRows):
                _in_range(b, x)
        self.ranges = {
            d: {a.field for a in leaves(d @ d.space)}
            for d in checked_inputs.pb.of(Derived)
            if computed(d) and d.schema.range
        }
        self._ranges({b.port.field: x for b, x in self.staged.items()}, {})
        self.cache = self.launches = self.capturable = None
        self.parts, self.owned = [], []  # (owned: what a prepare returned, `release`)
        self._tail = []
        self.moves = [b for b in inputs if isinstance(b.port, Values)]
        self.data = [
            b
            for b in inputs
            if isinstance(b.port, DataRows) and not isinstance(b.port.field, Count)
        ]
        self.masks = [b for b in inputs if isinstance(b.port, Mask)]
        self.solver, self.uploads = plan.solver, 0
        self.line_search, self.commits = {"contracted": 0, "failed": 0}, []
        self.tr = self.gprev = self.closing = self.linearized = None
        self.entered = self.searched = False
        self.query = None  # (the statistics query, made at its first request)
        # (the writers of what implementations make of input values, `allocate`)
        self.writers, self.released, self.loaded, self.pending = [], set(), set(), {}

    def _inputs_at(self, donors):
        """Offer only declared read-only rows to the registry. A scalar column
        has a trailing singleton in the registry, omitted by the declaration."""
        at = {}
        for b in self.plan.graph.inputs:
            if not isinstance(b.port, Values) and (
                not isinstance(b.port, DataRows) or self.specs[b].writers
            ):
                continue
            x = donors.get(b.port.field)
            if x is None:
                continue
            if x.ndim == 1:
                x = x[:, None]
            at[b] = x
        return self.bufs.adopted(at)

    def keep_readonly(self, launches, released):
        """A placement or a launch's own binding takes precedence over a donor."""
        if self.adopted:
            blocked = set(released)
            for x in launches:
                blocked.update(x.writes, held(x), x.private)
            for b in blocked.intersection(self.adopted):
                del self.adopted[b]

    @property
    def required_bytes(self):
        return self.inventory.required_bytes(self)

    def launch(self, cache=None, menu=None) -> None:
        """Every run's launch prepared in place, once (module docstring), a generated
        class's kernels looked up in `menu` (a class's, `compiled.Menu`; None: its
        own). Failed, what it made is released (`discard`): what each prepare
        returned, the registry."""
        if self.launches is not None:
            raise ValueError("the stages' launches are prepared once")
        self.env.menu = menu
        # Stable scalar addresses across graph captures and repeated solves.
        for name, value in self.env.losses.feed.items():
            self.env.loss_args[name] = torch.tensor(
                value, dtype=torch.float64, device=self.env.device
            )
        try:
            self._launch(cache)
        except BaseException:
            self.discard()
            raise

    def _launch(self, cache) -> None:
        launches, parts, prepared = [], [], []
        self.checked = {}  # (a launch that runs user code: its checks, `_invoke`)
        self.holding = set()  # (of those, one whose prepare holds a class's setup)
        self.cache, self.row_refreshes = cache, []
        for cover in self.physical.covers:
            # (the cover's order, the admissions': every refusal of an implementation
            # came there, `_structure`, and each elimination comes before the stages
            # that read what it builds: a generated class refuses a cover that puts
            # one first at its admission)
            refresh = {}
            mine = {on: [] for on in cover}
            for on, r in ((on, r) for on, rs in cover.items() for r in rs):
                mine[on].append(self._prepare(r))
                x = mine[on][-1]
                prepared.append((r, x))
                for n in r.nodes:
                    if isinstance(n, Refresh):
                        refresh[n.out.buffer] = n, x
            self.row_refreshes.append(refresh)
            cand = list(cover.get(Rate.CANDIDATE, ()))
            s, e = _after(cand, _SOLVES), _after(cand, _BACKSUBS)
            c = mine.get(Rate.CANDIDATE, [])
            parts.append((c[:s], c[s:e], c[e:]))
            launches.append(mine)
        for (run, kept), (_, x) in zip(self.admitted, prepared, strict=True):
            if x.private != kept:
                raise ValueError(
                    f"{run.implementation.named} {run.name}: its launch keeps apart "
                    f"{sorted(map(str, x.private ^ kept))} against its admission"
                )
        _apart(crossing([(r, x.private) for r, x in prepared]))
        every = [x for ph in launches for on in ph for x in ph[on]]
        for x in every:
            if allocate := getattr(x, "allocate", None):
                self._invoke(x, allocate)
        self.inventory.check_shapes(self.bufs.owned)
        self.launches, self.parts = launches, parts
        # (`reduce` writes the committed cost where a launch reads it: one that declares
        # it but to add to it, user code that adds to it (its adds read it), or user
        # code holding a class's setup, which reaches the folds' partials: decided by
        # what its prepare did (`_prepare`), never by what it returned.
        # `fold.keep_cost` keeps the fold kernel's write alone)
        cost = self.loop.cost
        self.cost_read = any(
            (cost in x.reads and (cost not in x.writes or id(x) in self.checked))
            or id(x) in self.holding
            for x in every
        )
        # (a search is a host step whose sample is a body of its own: `_search`)
        self.capturable = all(x.capturable for x in every)
        # A solve learns whether its scalars stay on device at launch allocation.
        if self.plan.schedule.execution.capture == "require_graph":
            for run, launch in prepared:
                if not launch.capturable:
                    raise not_built(
                        "Execution.capture",
                        "require_graph",
                        f"{run.name} on {run.implementation.named} cannot be captured",
                        "choose a capturable implementation or use capture='graph'",
                    )
            if self.env.device.type != "cuda":
                raise not_built(
                    "Execution.capture",
                    "require_graph",
                    "graph capture needs a CUDA device",
                    "use a CUDA device or capture='eager'",
                )
        self.env.memo["cover capturable"] = self.capturable
        self.lane_slices, self.lane_count, self.lane_inputs = {}, 0, True
        if self.solver.scope == "landmark":
            for e, sz in _lane_sizes(self.retracts, self.env).items():
                self.lane_slices[e] = slice(self.lane_count, self.lane_count + sz)
                self.lane_count += sz
            # (one landmark: the carrier reads its lane inputs off the stages' buffers)
            self.lane_inputs = len(self.lane_slices) != 1
            self.lanes = [_lanes(*at) for at in zip(self.physical.covers, launches)]
            precisions = {lane.accept_precision for lane in self.lanes}
            if len(precisions) != 1:
                raise not_built(
                    "TrustRegion.scope",
                    "mixed precision across phases",
                    "one carrier requires one acceptance precision",
                    "use the same acceptance precision in every phase",
                )
            self.lane_precision = precisions.pop()
        self.env.prepared()

    def allocate(self, arrays: str = "owned") -> int:
        """The fixed buffers allocated (`allocated`, their bytes) and the inputs
        loaded: the snapshot each solve starts from (`arrays`: `prepared`'s
        contract)."""
        if self.launches is None:
            raise ValueError("the structural stages allocate nothing: launch() first")
        every = [x for ph in self.launches for on in ph for x in ph[on]]
        sources, writers = self.env.checked_inputs.sources, {}
        for (run, _), launch in zip(self.admitted, every, strict=True):
            for w in getattr(launch, "refreshes", ()):
                writers[id(w)] = w
                if sources and not callable(getattr(w, "span", None)):
                    if any(b.port.field in sources for b in w.sources):
                        raise not_built(
                            run.implementation.named,
                            type(w).__name__,
                            "source rows need span",
                            "implement span or prepare a complete scene",
                        )
        self.writers = list(writers.values())
        read = set().union(*(x.reads for x in every))
        self.released = {b for w in self.writers for b in w.releases} - read
        inputs = self.fixed - self.released
        self.keep_readonly(every, self.released)
        if self.bufs.device_scalars:
            shaped, at, narrow = _capture_storage(every, self.specs, self.touches)
        else:
            at, narrow = {}, frozenset()
            shaped = set().union(*(x.reads | x.writes for x in every if x.capturable))
        order = sorted(inputs | shaped, key=self._order)
        self.allocated = self.bufs.allocate(order, at | self.adopted, narrow)
        self.closing_buffer = None
        if any(ENTRY in runs for runs in self.launches):
            with torch.inference_mode(False):
                self.closing_buffer = torch.empty_like(self.bufs[self.loop.g_prev])
        self.bufs.seal()  # (nothing is made or allocated after prepare)
        host = fill(self.plan.graph, self.env.checked_inputs, None, self.staged)
        self.staged = None
        # (a datum's snapshot on a device is moved to the host once, its datum bound to
        # that copy, so that no copy of it stays on the device, unless each class that
        # reads it, or its writer, keeps it there: its registration's `Launch.snapshot`,
        # or a released tensor already bound on the plan's device and read
        # there by every writer that sources it: `_borrows`)
        on = [
            (getattr(x, "snapshot", "host"), x.reads.union(*(w.releases for w in r)))
            for x in every
            for r in [getattr(x, "refreshes", ())]
        ]
        self.device_snapshots = {
            b
            for b in self.data
            if native(b.port.field)
            or {at for at, reads in on if b in reads} == {"device"}
        }
        # (a held datum made on the plan's device, of its buffer's dtype and size, is
        # not moved: its buffer, after its load, is its snapshot, a variable's the copy
        # each solve starts from: `_aliased`)
        aliased = set()
        for b in self.data:
            if b in host and b not in self.device_snapshots and not host[b].is_cpu:
                v = self.env.checked_inputs.pb.input_data[b.port.field, "value"]
                # The bound tensor is already the plan's clone, the donated
                # rows or the caller's immutable storage. Keep that snapshot.
                kept = b in self.released and self._borrows(b)
                if kept and _theirs(host[b], v.value, self.env.device):
                    continue
                if self._aliased(b, host[b]):
                    aliased.add(b)
                    continue
                host[b] = host[b].cpu()
                v.value = host[b].view(v.shape)
        for b, x in host.items():
            if b in self.adopted:  # already in place, never a copy destination
                host[b] = self.bufs[b]
                continue
            if b not in self.released:  # (from its snapshot, as a restore loads it)
                self._load(b, self.restarts.get(b, x))
                if arrays == "owned" and native(b.port.field) and x.is_cuda:
                    # Use the existing device allocation as the owned snapshot.
                    v = self.env.checked_inputs.pb.input_data[b.port.field, "value"]
                    host[b] = self.bufs[b]
                    v.value = host[b].view(v.shape)
        self.start = {
            b: self.restarts[b] if b in self.restarts else self.bufs[b].clone()
            for b in self.moves
        }
        # the points an accept leaves (`Carrier.accept`; a per-landmark trust region
        # keeps none)
        self.previous = (
            {b: self.bufs[b].clone() for b in self.moves}
            if self.solver.scope != "landmark"
            else None
        )
        for b in aliased:
            v = self.env.checked_inputs.pb.input_data[b.port.field, "value"]
            host[b] = self.start[b] if b in self.moves else self.bufs[b]
            v.value = host[b].view(v.shape)
        # each datum's first fill (a released one's: what its writers read, to a load)
        self.host = {b: host.get(b) for b in self.data}
        self.arrays = arrays  # (whose rows a released input's load keeps: `load`)
        self.loaded, self.pending = (
            set(self.data).intersection(host),
            {},
        )  # (the first begin's)
        return self.allocated

    def __capture_children__(self) -> dict:
        """The phase's outer reads the registry, its launches and cached tables.
        Commits and the closing gradient are bound at phase entry.
        """
        return dict(
            buffers=self.bufs,
            step=self.launches[self.k].get(Rate.STEP, ()),
            candidate=self.parts[self.k],
            search=self.launches[self.k].get(SEARCH, ()),
            memo=self.env.memo,
            loss_args=self.env.loss_args,
            commits=self.commits,
            closing=self.closing,
            gprev=self.gprev,
        )

    def _order(self, b) -> tuple:
        return (b.port.__class__.__name__, str(b.port))

    def _prepare(self, run):
        from dsolve.compiler.generator.classes import DOORS, HANDED

        impl, handed = run.implementation, self.env.once(HANDED, int)
        launch = impl.prepare(
            run.nodes, plan=self.plan, env=self.env, buffers=self.bufs, cache=self.cache
        )
        self.owned.append(launch)  # (the stages' once returned, before any check of it)
        unknown = sorted(
            str(b.port) for b in launch.reads | launch.writes if b not in self.specs
        )
        if unknown:
            raise ValueError(f"{impl.named} {run.name}: unregistered buffers {unknown}")
        if self.products and (self.products & launch.reads) != (
            self.products & set().union(*(touched(n)[0] for n in run.nodes))
        ):
            raise not_built(
                impl.named,
                run.name,
                "undeclared product read",
                "declare the product on the consuming node",
            )
        check = partial(_layout, self.specs, impl.named, launch.private)
        bound = {b: t for b, t in held(launch).items() if t is not None}
        for b, t in bound.items():
            check(b, t)
        if type(impl.prepare) not in DOORS:  # (its calls run user code: `_invoke`)
            public = launch.writes - launch.private
            ports = tuple(b for b in public if self.specs[b].shape is not None)
            self.checked[id(launch)] = check, ports, bound
            # (user code that went through a class's one door, `Prepare`, holds its
            # setup, whatever it returned: a reader of the committed cost, `launch`)
            if self.env.memo[HANDED] > handed:
                self.holding.add(id(launch))
        return launch

    def _load(self, b, x, host: bool = False) -> None:
        """`x` into the allocated `b`: a tensor on its device copied there, else
        uploaded (`uploads`: an array, a tensor elsewhere, the `host` snapshot's rows).
        A released input's are kept for its writers until they ran (`_refresh`): as
        they lie when its writers name one dtype (each casts where it copies), else
        at its registered dtype.
        """
        host = host or not torch.is_tensor(x)
        if not torch.is_tensor(x):  # (a host array, staged as the fill's)
            x = to_torch(x, f"{b.port}").to(dtype=getattr(torch, b.dtype.value))
        if b in self.released:
            x = x.reshape(self.specs[b].shape)
            self.pending[b] = x if self._named(b) else x.to(self.placed(b))
            return
        t = self.bufs[b]
        self.uploads += host or x.device != t.device
        self.bufs.put(b, x.reshape(t.shape).to(t.dtype))

    def _aliased(self, b, x) -> bool:
        """Whether the held datum `b`'s rows `x`, on a device, need no copy on the
        host: `b` is not released, and its buffer is on `x`'s device with its dtype
        and size, so the buffer (a variable's: its start) holds what `x` holds once
        loaded (`allocate`)."""
        if b in self.released:
            return False
        t = self.bufs[b]
        return t.device == x.device and t.dtype == x.dtype and t.numel() == x.numel()

    def _named(self, b) -> str | None:
        """The one dtype every writer that sources the released input `b` names
        (`Refresh.placed`, optional), else None (none named, or they disagree)."""
        mine = [w for w in self.writers if b in w.sources]
        said = {getattr(w, "placed", lambda _: None)(b) for w in mine}
        return said.pop() if len(said) == 1 else None

    def placed(self, b) -> torch.dtype:
        """The dtype the released input `b` is placed at: `_named`, else registered."""
        return getattr(torch, self._named(b) or self.specs[b].dtype)

    def holds(self, b) -> str | None:
        """The dtype a writer that sources the input `b` holds its rows in as
        given (`Narrow.holds`, optional), which a load's rows may not be wider than,
        else None (each reads them at its own precision)."""
        if b.port.field in self.env.checked_inputs.physical:
            return b.port.field.schema.dtype
        mine = [w for w in self.writers if b in w.sources]
        said = {getattr(w, "holds", lambda _: None)(b) for w in mine} - {None}
        return min(said, key=lambda d: np.dtype(d).itemsize) if said else None

    def _borrows(self, b, writers=None) -> bool:
        """Whether every writer that sources `b` reads its rows where they lie
        (`Refresh.borrows`, optional: none where absent)."""
        writers = self.writers if writers is None else writers
        return all(b in getattr(w, "borrows", ()) for w in writers if b in w.sources)

    def snapshots(self, releases, writers):
        """Owned CUDA clones kept in place for the writers of released rows.
        Already allocated when free memory is read, so only resident requests
        count them. Multiple ports may bind the same clone."""
        kept = {}
        for b in releases:
            v = self.env.checked_inputs.pb.input_data.get((b.port.field, "value"))
            x = getattr(v, "value", None)
            if (
                torch.is_tensor(x)
                and x.is_cuda
                and self._borrows(b, writers)
                and _theirs(x, x, self.env.device)
            ):
                store = x.untyped_storage()
                kept[store.data_ptr()] = store.nbytes()
        return tuple(kept.values())

    # -- the driver's stages ---------------------------------------------------------

    def begin(self, initial: dict, data: dict) -> None:
        if initial or data:  # (the driver's protocol: rows given are a load's, kept)
            self.load(initial, data)
        self.pending = {}  # (a load's: its writers ran, `_refresh`)
        for b in self.moves:  # (its restart state: a device copy)
            self._load(b, self.start[b])
        self._refresh()
        self.line_search = {"contracted": 0, "failed": 0}
        self.tr = self.gprev = self.closing = self.linearized = None
        self.entered = False
        for t in self._recover_refused():
            t.zero_()

    def load(
        self,
        initial: dict,
        data: dict,
        *,
        arrays=None,
    ) -> None:
        """`initial` {field: rows} and `data` {field: rows} the baseline of every
        solve from now (module docstring), all or nothing: every rows given staged
        first (`_staged`: each conversion, each declared range, the plan's own copy),
        nothing written before; a writer that raises (`_refresh`) restores what was
        there, its outputs made again from the sources as they were. When a load takes
        ownership after a donation, upload released rows directly to the plan
        device to avoid a host copy."""
        if self.adopted or self.restarts:
            raise not_built(
                "load", "fixed inputs", "read-only donation", "prepare another scene"
            )
        arrays = arrays or self.arrays
        self.pending = {}  # (none a load that raised staged: this one's alone)
        mine = Counter()  # (the bytes of the rows it keeps, admitted before it stages)
        for b in self.data:
            if b in self.released and (x := data.get(b.port.field)) is not None:
                at, n = self._staged(b, x, arrays, dry=True)
                mine[at] += n
        for at, need in mine.items():
            what = f"{need} bytes of its rows on {at}"
            check_capacity("a load", what, need, at, "provide more free memory")
        moves, given = {}, {}
        for b in self.data:
            if (x := data.get(b.port.field)) is not None:
                _in_range(b, x)
                given[b] = self._staged(b, x, arrays), not torch.is_tensor(x)
        for b in self.moves:
            if (x := initial.get(b.port.field)) is not None:
                moves[b] = self._staged(b, x, arrays), not torch.is_tensor(x)
        if self.ranges:
            values = {b.port.field: x for b, (x, _) in given.items()}
            current = {
                b.port.field: self.host[b] if b in self.released else self.bufs[b]
                for b in self.data
            }
            self._ranges(values, current)
        sources = {b: x for b, (x, _) in given.items() if b in self.released}
        snapshots = dict(sources)
        held = [b for b in given if b not in self.released]
        # (before any write)
        old = {b: self.bufs[b].clone() for b in (*held, *moves)}
        starts = {b: self.start[b].clone() for b in moves}
        try:
            for b in held:
                self._load(b, *given[b])
            self.pending = sources
            self.loaded |= set(given)
            self._refresh()
            for b, (x, host) in moves.items():
                self._load(b, x, host)
                self.start[b].copy_(self.bufs[b])
        except BaseException:
            for b, x in old.items():
                self._load(b, x)
            for b, x in starts.items():
                self.start[b].copy_(x)
            self.pending = {}  # (its writers' outputs: from the sources as they were)
            self.loaded |= set(given)
            self._refresh()
            raise
        for b in held:
            if b.port.field in self.env.checked_inputs.physical:
                snapshots[b] = self.bufs[b] if arrays == "owned" else given[b][0]
        self.host.update(snapshots)

    def _ranges(self, values, current):
        """Check affected logical bounds against the proposed physical inputs."""
        for field, deps in self.ranges.items():
            if deps & values.keys():
                for _, rows in chunks(self.env.checked_inputs, field, current | values):
                    _in_range(Buffer(DataRows(field)), rows)

    def unbind(self) -> None:
        """Let go of each datum's first rows (`host`: a released input's, its writers'
        source, the caller's where borrowed): its writers' outputs stay, and a load
        gives a released input's rows before its writers run again."""
        self.host = dict.fromkeys(self.host)

    def _staged(self, b, x, arrays=None, *, dry=False):
        """`x`, the rows a load gives the input `b`, as the plan takes them, nothing
        written: a released input's as its writers read them (each casts where it
        copies: as they lie, else at its `placed` dtype; rows of another float dtype
        than the datum's or that one, which admission takes for a load, cast to it
        here), another's at its buffer's dtype and shape (`_load` writes them there).
        What the plan keeps by reference (a released input's rows, a buffer held as
        given) is its own (`owned`). `dry`: a released input's (where, the bytes of
        what the plan keeps), nothing made."""
        arrays = arrays or self.arrays
        t = to_torch(x, f"{b.port}")
        given = str(t.dtype)[6:]
        now = t.dtype if torch.is_tensor(x) else getattr(torch, b.dtype.value)
        if b in self.released:
            s, at = b.port.field.schema.dtype, str(self.placed(b))[6:]
            other = s is not None and given not in (s, at)
            d = now if self._named(b) and not other else self.placed(b)
            upload = arrays == "owned" and self.arrays != "owned" and t.is_cpu
            device = self.env.device if upload else t.device
            if dry:  # (a copy, else a conversion's rows: new storage)
                new = arrays == "owned" or {d, now} != {t.dtype}
                return str(device), t.numel() * d.itemsize * new
        t = t if torch.is_tensor(x) else t.to(dtype=now)
        if b in self.released:
            self.uploads += t.is_cpu and device.type == "cuda"
            t = t.reshape(self.specs[b].shape).to(
                device=device if upload else None, dtype=d
            )
        else:
            into = self.bufs[b]
            t = t.reshape(into.shape).to(into.dtype)
        kept = b in self.released or not self.bufs.fixed(b)
        return owned(t, x, arrays) if kept else t

    def place(self, spans, checks):
        """Write each interval once to every location that reads it."""
        for b, (lo, x) in spans.items():
            if b not in self.released:
                self.bufs[b].narrow(0, lo, len(x)).copy_(x)
        for w in self.writers:
            selected = {b: spans[b] for b in w.sources if b in spans}
            if selected:
                w.span(selected, checks, self.host)

    def finish_sources(self, checks):
        for w in self.writers:
            if hasattr(w, "finish_spans"):
                w.finish_spans(checks)
        self._refresh()

    def _refresh(self) -> None:
        """Each writer whose source was loaded since it ran, with every source's values:
        a held one's buffer, a released one's given at this begin or load, else its
        baseline (the snapshot or a load's)."""
        held = self.bufs
        for w in self.writers:
            if self.loaded & w.sources:
                values = {
                    b: self.pending.get(b, self.host[b]).contiguous()
                    if b in self.released
                    else held[b]
                    for b in w.sources
                    if b.port.field not in self.env.checked_inputs.sources
                }
                away = [b for b in self.released & values.keys() if values[b].is_cpu]
                self.uploads += len(away) * (self.env.device.type != "cpu")
                w(values)
        self.loaded, self.pending = set(), {}

    def _reset(self, mu) -> None:
        for b in self.loop[2:]:
            self.bufs.put(b, 0.0)
        if self.closing is not None:
            self.bufs.put(self.loop.g_prev, self.closing)
        self.bufs.put(self.loop.damping, mu)
        self.bufs.put(self.loop.solved, 1.0)

    def _run(self, launches) -> None:
        for launch in launches:
            self._invoke(launch, launch)

    def _invoke(self, launch, call) -> None:
        """`call`, a run or hook of `launch`: user code's checked (module docstring)."""
        user = self.checked.get(id(launch))
        if user is None:
            call(self.bufs, self.env)
            return
        bufs, (check, ports, bound) = self.bufs, user
        bufs.writer = check
        try:
            call(bufs, self.env)
            for b in ports:
                if (value := bufs.get(b)) is not None:
                    check(b, value)
            for b, t in bound.items():
                check(b, t)
        finally:
            bufs.writer = None

    def phase(self, k: int, free: dict):
        bufs, runs, at = self.bufs, self.launches[k], self.physical.regions[k]
        self.env.phase_first = False  # ENTRY closes the preceding phase
        self.closing, self.linearized, was = None, None, {}
        if self.entered:
            if ENTRY in runs:  # under the holds it leaves
                if self.lane_slices:
                    self.env.memo["lane_list"] = None
                self._reset(self.tr.mu[0])
                self._run(runs[ENTRY])
                self.closing = self.closing_buffer.copy_(bufs[self.loop.g_prev])
                for e, sl in self.lane_slices.items():
                    self.tr.gprev[sl].copy_(self.lanes[k].pivots[e]["inc"])
            was = {b: bufs[b].clone() for b in self.masks}
        self.env.loss_phase(k)
        bufs.drop(keep=())
        self.env.phase_first = self.first_candidate = True
        for b in self.masks:
            bufs.put(b, ~free[b.port.field])
        # (optional launch.phase: prepare masks once under the phase's new holds)
        for launch in (x for xs in runs.values() for x in xs):
            if phase := getattr(launch, "phase", None):
                self._invoke(launch, phase)
        for n in at.get(Rate.STEP, ()):
            if isinstance(n, Stop):
                for b, m in zip(n.before, n.masks):
                    bufs.put(b, was[m])
        for on in set(runs) - {Rate.STEP, Rate.CANDIDATE, ENTRY, SEARCH}:
            self._run(runs[on])
        numbers = Numbers(bufs, self.loop)
        self.searched = SEARCH in at and searched(at[SEARCH][0], numbers, self.env)
        self.k, self.later, self.entered = k, self.entered, True
        keep = self.previous
        self.commits = [
            (bufs[n.out], bufs[n.values]) + ((keep[n.values],) if keep else ())
            for n in self.retracts[k]
        ]
        return self._fixed_cost(free)

    def _fixed_cost(self, free: dict) -> float:
        """Partition before reducing, like generated Terms.partition. Read every
        original factor, including those a phase cut from its optimized program.
        The family view supplies fixed_cost.rows with checked incidence and refs.
        Missing free components denote an eliminated field, which still moves.
        Values and data are this solve's buffers, never the caller's arrays.
        """
        env, inputs = self.env, self._inputs()
        reporting = ChainMap({self.loop.cost: 0.0}, self.bufs)
        for f in env.pb.of(Factor):

            def view():
                reads = traced(f).ins
                moving = {i: x for i, x in enumerate(reads) if x.step}
                landmark = next(
                    (x.at.field for x in moving.values() if x.at.field not in free),
                    None,
                )
                refs = {i: (x.at.field, len(x.step)) for i, x in moving.items()}
                family = family_view(env.size(f.space), landmark, refs)
                # Mask fields belong to the plan. Only their values vary by phase.
                if not can_have_fixed_rows(family, free):
                    return None
                indices = {i: env.rows(x.at.path) for i, x in moving.items()}
                gathers = tuple(Gather(inputs[x.at.field], x.at.path) for x in reads)
                return family, indices, gathers

            partition = env.once(("fixed cost", f), view)
            if partition is None:
                continue
            family, indices, gathers = partition
            held = fixed_rows(family, free, env.device, indices=indices)
            if held is not None and bool(held.any()):
                # Evaluate excludes rows through its fixed mask. Here the excluded
                # partition is the moving rows, in scratch owned by this report.
                mask = Buffer(Rows(f, ()), (1,), Dtype.U8)
                reporting[mask] = ~held[:, None]
                fixed = (Gather(mask, Path(f.space)),)
                node = Evaluate((f,), (gathers,), (fixed,), self.loop.cost, ((),))
                merit(node, reporting, env)
                del reporting[mask]
        return reporting[self.loop.cost]

    def _inputs(self) -> dict:
        """{field: its input buffer} of every value and data field."""
        return {
            b.port.field: b
            for b in self.plan.graph.inputs
            if isinstance(b.port, (Values, DataRows))
        }

    def check_statistics(self, admit=True) -> None:
        """Before a solve that asks for the landmarks' statistics: the query made, at
        the first request, and its outputs admitted by the routes' free-memory rule
        (64 bytes a landmark row): its peak, measured, is at most one linearization's
        of the same run's launch in an outer of the solve, plus 56 bytes a landmark
        row and 4,096 (what else it makes, its input casts, a launch makes at every
        outer). The query, a phase: the landmarks, the
        step-rate refreshes of the phase's cover and, per run of it that linearizes a
        factor moving a landmark, what its implementation made for that Linearize
        from the run's launch (`Implementation.statistics`: a class makes its
        kernel's IR, text and module here, the backend its binary at the first
        launch, as every kernel's). An implementation that offers none is refused by
        name, with every refusal of those that do, before the engine runs: no
        refusal of a query follows a solve that committed. `admit` False: the query
        made alone (a class's, before its menu is sealed: `Prepared._allocated`)."""
        if self.query is None:
            self.query = [self._query(k) for k in range(len(self.launches))]
        if not admit:
            return
        rows = sum(self.env.size(lm.space) for lm in self.query[0][0])
        at = ("solve statistics", "the landmarks' statistics", 64 * rows)
        check_capacity(*at, self.env.device, "solve without statistics")

    def _query(self, k: int) -> tuple:
        out, runs, refreshes = Collector(), [], []
        landmarks = [f for f in self.env.pb.of(Landmark) if f.type.kind in LOG_DEPTH]
        step = self.physical.covers[k].get(Rate.STEP, ())
        launches = self.launches[k].get(Rate.STEP, ())
        for r, x in zip(step, launches, strict=True):
            if all(isinstance(n, Refresh) for n in r.nodes):
                refreshes.append(x)
            for n in (n for n in r.nodes if isinstance(n, Linearize)):
                of = [{x[1] for x in against(n, j)[3]} for j in range(len(n.factors))]
                read = [f for f, xs in zip(n.factors, of) if xs & set(landmarks)]
                make = r.implementation.statistics
                if read and make is None:
                    why = "it linearizes the factor and offers no statistics"
                    change = "solve without statistics, or name another "
                    change += "implementation for its Linearize (Hints.use)"
                    asked = f"solve statistics of {where(read[0])}"
                    named = r.implementation.named
                    out.add("not_built", asked, named, why, change)
                elif read:
                    try:
                        runs.append(make(x, n, landmarks))
                    except Refused as said:
                        out.extend(said.refusals)
        out.raise_any()
        return landmarks, refreshes, runs

    def statistics(self) -> dict:
        """{each scalar depth landmark: {statistic: (N,) fp64, the count int64}} at the
        committed values, after the solve, eager: the cover's step-rate refreshes run
        again (the rows a Linearize gathers of them, at the committed values), then
        each implementation's own of the factors it linearizes, added into the
        landmark's sums ((6, N), allocated here and the Solution's from then on),
        under the phase's holds (`masks`); the curvatures scaled to log depth. It makes
        no tensor that grows with the observations beyond what a launch of the
        implementation makes at each linearization."""
        if self.query is None:  # (a call of its own: a solve's is checked before)
            self.check_statistics()
        landmarks, refreshes, runs = self.query[self.k]
        bufs, n, inputs = self.bufs, self.env.size, self._inputs()
        for launch in refreshes:
            self._invoke(launch, launch)
        held = {b.port.field: bufs[b].all(1) for b in self.masks}
        zeros = partial(torch.zeros, dtype=F64, device=self.env.device)
        sums, out = {lm: zeros(6, n(lm.space)) for lm in landmarks}, {}
        for run in runs:
            run(sums, bufs, self.env, held)
        for lm, st in sums.items():
            chart = LOG_DEPTH[lm.type.kind]
            st[:2].mul_(chart(bufs[inputs[lm]][:, 0].to(F64)))
            count = st.view(torch.int64)[5].copy_(st[5].round_().to(torch.int64))
            out[lm] = dict(zip(STATISTICS, (*st[:5].unbind(0), count)))
        return out

    def residuals(self, values: dict, factors, fields: tuple, at, dtype) -> dict:
        """The row query (`Prepared.residuals`): {factor: {field: tensor}} of each of
        `factors` at `values` ({field: rows on the device}, a field not given: its
        baseline, the restart state a load leaves) and the data loaded (a released
        input's: the rows its writers were given, uploaded), `at` (None: every row)
        the rows of each. Each factor is evaluated by the implementation of the run
        whose Evaluate evaluates it in the last phase that does (`Implementation.rows`;
        none, or no such run: the torch evaluator, the plan's meaning), the original
        rows in order, each written once. It writes no buffer of the plan: a refusal
        leaves it as it was, and it launches nothing it was not asked."""
        env, inputs, out = self.env, self._inputs(), {}

        class Inputs(dict):
            empty = at is not None and not len(at)

            def __init__(rows, refresh):
                rows.refresh = refresh

            def __missing__(rows, b):
                if rows.empty:
                    shape = (0, *self.specs[b].shape[1:])
                    return torch.empty(shape, dtype=self.placed(b), device=env.device)
                if b in rows.refresh:
                    node, launch = rows.refresh[b]
                    if run := getattr(launch, "query_refresh", None):
                        rows[b] = torch.empty_like(self.bufs[b])
                        run(rows, env)
                    else:
                        torch_refresh(node, rows, env)
                else:
                    rows[b] = self._query_rows(inputs[b.port.field], values)
                return rows[b]

        # A shared hoist can have different writers in different phases. Reuse
        # refreshed inputs only within a phase and only for this call.
        by_phase = {}
        for f in factors:
            owner = self.row_queries.get(f)
            phase = owner.phase if owner else None
            if phase not in by_phase:
                by_phase[phase] = Inputs(self.row_refreshes[phase] if owner else {})
            bufs = by_phase[phase]
            run = self._evaluator(f)
            if run is None:
                # No row hook means the torch evaluator of the declaration.
                # Inlining its derived reads preserves the reference arithmetic.
                gathers = tuple(
                    Gather(inputs[x.at.field], x.at.path) for x in traced(f).ins
                )
                got = torch_rows(env, f, gathers, bufs, at)
                got = {k: v for k, v in got.items() if k in fields}
                got = {
                    k: v.to(dtype) if v.is_floating_point() else v
                    for k, v in got.items()
                }
            else:
                hook, launch, node, k = run
                got = hook(launch, env, node, k, bufs, self.loaded, at, fields, dtype)
            out[f] = got
        return out

    def warm_residuals(self) -> None:
        """The row query's kernels of every factor at each float dtype made, none
        launched: a query of no row (a class's, before its menu is sealed:
        `Prepared._allocated`)."""
        none = torch.zeros(0, dtype=torch.int64, device=self.env.device)
        for dtype in (torch.float64, torch.float32):
            self.residuals({}, self.env.pb.of(Factor), ("r",), none, dtype)

    def _query_rows(self, b, values: dict):
        """The rows the row query reads of the input buffer `b` (`residuals`)."""
        if b in self.moves:
            return values.get(b.port.field, self.start[b])
        if b not in self.released:
            return self.bufs[b]
        x = self.host[b]
        if x is None and b.port.field in self.env.checked_inputs.sources:
            for writer in self.writers:
                if b in writer.sources and callable(getattr(writer, "rows", None)):
                    if (x := writer.rows(b)) is not None:
                        break
            if x is None:
                raise not_built(
                    "Prepared.residuals",
                    where(b.port.field),
                    "the placement cannot return source rows",
                    "prepare a complete scene",
                )
        if x is None:
            why = "it let go of the rows its writers were given (unbind)"
            asked = f"the rows of {where(b.port.field)}"
            raise Refused(
                [Refusal("setting", "Prepared.residuals", asked, why, "load them")]
            )
        dev = self.env.device
        return x.to(device=dev, dtype=self.placed(b)).reshape(self.specs[b].shape)

    def _evaluator(self, f):
        """The `Implementation.rows` of the run whose Evaluate evaluates the factor `f`
        in the last phase that does (`residuals`), None where none offers one."""
        if owner := self.row_queries.get(f):
            phase, rate, i = owner.phase, owner.rate, owner.run
            run = self.physical.covers[phase][rate][i]
            if hook := run.implementation.rows:
                return hook, self.launches[phase][rate][i], owner.node, owner.index
        return None

    def _linearize(self, mu, *, cost_live=True) -> None:
        self._reset(mu)
        was, self.env.committed_cost_live = self.env.committed_cost_live, cost_live
        try:
            self._run(self.launches[self.k].get(Rate.STEP, ()))
        finally:
            self.env.committed_cost_live = was

    def _lane_pivots(self):
        return self.lanes[self.k].pivots

    def merit(self, out: torch.Tensor) -> None:
        tr, r0 = self.tr, self.solver.initial_trust_region_radius
        if self.solver.scope == "landmark":
            dev = self.env.device
            self.env.memo["lane_list"] = None  # (every lane's merit)
            self.env.memo["lane_mu"] = {
                e: tr.mu[sl]
                if tr is not None
                else torch.full((sl.stop - sl.start,), 1.0 / r0, dtype=F64, device=dev)
                for e, sl in self.lane_slices.items()
            }
            self._linearize(1.0 / r0)
            for e, sl in self.lane_slices.items():
                out[sl].copy_(0.5 * self._lane_pivots()[e]["lcost"])
                if self.later and tr is not None and self.closing is None:
                    tr.gprev[sl].copy_(self._lane_pivots()[e]["inc"])
            self.linearized = (tr, r0)
            return
        self._linearize(1.0 / r0 if tr is None else tr.mu[0])
        out.copy_(self.bufs[self.loop.cost])
        if self.later:  # the phase before's closing gradient, as it entered
            self.gprev = self.bufs[self.loop.g_prev].clone()
        # (its damping: tr's own, else the first phase's, the one `Carrier.start` takes
        # from the solve's radius: the next reduce's where that is the plan's, `reduce`)
        self.linearized = (tr, r0)

    def reduce(self, tr) -> None:
        self.tr = tr
        self.env.phase_first = False  # merit already ran the phase's step launches
        (at, radius), self.linearized = self.linearized or (False, None), None
        if self.solver.scope == "landmark":
            self.env.memo["lane_mu"] = {
                e: tr.mu[sl] for e, sl in self.lane_slices.items()
            }  # (and the last decision's accepted lanes, `PointsSetup.fused`)
            self.env.memo["lane_good"] = {
                e: tr.good[sl] for e, sl in self.lane_slices.items()
            }  # (one landmark: the outer's stages over the lanes the decision lists)
            lanes = None if self.lane_inputs else (tr.lanes, tr.count)
            self.env.memo["lane_list"] = lanes
            if not (
                at is tr
                or at is None
                and radius == tr.solver.initial_trust_region_radius
            ):
                self._linearize(1.0, cost_live=False)
            for e, sl in self.lane_slices.items():
                tr.take("lane_g_max", self._lane_pivots()[e]["inc"], sl)
            return
        if not (
            at is tr or at is None and radius == tr.solver.initial_trust_region_radius
        ):
            self._linearize(tr.mu[0], cost_live=self.cost_read)
        tr.sc[P.g_max].copy_(self.bufs[self.loop.g_max])
        steps = self.physical.regions[self.k].get(Rate.STEP, ())
        if (finite := finite_linearization(steps, self.bufs)) is None:
            tr.sc[P.finite].fill_(1.0)  # (no derivative read: not a phase before's)
        else:
            tr.sc[P.finite].copy_(finite)
        if self.gprev is not None:
            tr.gprev.copy_(self.gprev.reshape(1))
            self.gprev = None

    def solve(self, tr) -> None:
        self.env.phase_first, self.first_candidate = self.first_candidate, False
        self._run(self.parts[self.k][0])

    def settle(self, tr) -> None:
        if self.solver.scope != "landmark":
            tr.sc[P.solved].copy_(self.bufs[self.loop.solved])

    def backsub(self, tr) -> None:
        self._run(self.parts[self.k][1])
        if self.solver.scope == "landmark":
            pivs = self._lane_pivots()
            for e, sl in self.lane_slices.items():
                for src, dst in (
                    ("model", "lane_model"),
                    ("ssq", "lane_step_sq"),
                    ("xsq", "lane_x_sq"),
                ):
                    tr.take(dst, pivs[e][src], sl)
            return
        bufs, loop = self.bufs, self.loop
        tr.sc[P.model].copy_(bufs[loop.decrease])
        tr.sc[P.step_norm].copy_(bufs[loop.step_sq].sqrt())
        tr.sc[P.x_norm].copy_(bufs[loop.x_sq].sqrt())

    def evaluate(self, tr) -> None:
        self._run(self.parts[self.k][2])
        if self.solver.scope == "landmark":
            for e, sl in self.lane_slices.items():  # (twice the cost: `INPUTS`)
                tr.take("lane_cand_cost", self._lane_pivots()[e]["lcost"], sl)
            return
        bufs, loop = self.bufs, self.loop
        solved = bufs[loop.solved] != 0
        tr.sc[P.solved].copy_(bufs[loop.solved])
        tr.sc[P.cost].copy_(torch.where(solved, bufs[loop.merit], math.nan))

    def values(self) -> dict:
        return {b.port.field: self.bufs[b] for b in self.moves}

    def _recover_refused(self) -> list:
        from dsolve.compiler.generator.schur import RECOVER_REFUSED

        return self.bufs.owned_named(RECOVER_REFUSED)

    def refusals(self) -> tuple:
        """The steps `schur.recover`'s guard refused since `begin`, by name (one read
        of its flags): `driver.drive` names them in the summary's message."""
        from dsolve.compiler.generator.schur import RECOVERY_REFUSALS

        bits = 0
        for t in self._recover_refused():
            bits |= int(t.item())
        if not bits:
            return ()
        why = "; ".join(w for b, w in RECOVERY_REFUSALS if bits & b)
        change = "raise schur.recover_tolerance (a power of two) or turn it off"
        return (Refusal("cancellation", "schur.recover", "its steps", why, change),)

    def boundaries(self) -> tuple:
        return (Boundary("evaluated", self._search),) if self.searched else ()

    def _search(self, tr, bodies) -> None:
        # (each buffer as held: the driver reads the decision in one transfer)
        loop, bufs = self.loop, Numbers(self.bufs, self.loop, TR.torch_ops())
        (node,), runs = self.physical.regions[self.k][SEARCH], self.launches[self.k]
        sample = bodies("sample", lambda: self._run(runs[SEARCH]))
        outs, active = [n.out for n in self.retracts[self.k]], tr.st[_ACTIVE]
        ahead = not any(map(reads_host, runs[SEARCH]))
        how = search.projected(
            node,
            outs,
            sample,
            bufs,
            loop,
            tr.cost_view,
            self.solver,
            self.line_search,
            active=active,
            ahead=ahead,
        )
        if how == "contracted":
            tr.sc[P.cost].copy_(self.bufs[loop.merit])
            tr.sc[P.step_norm].copy_(self.bufs[loop.step_sq].sqrt())

    def discard(self) -> None:
        """A failed attempt's stages: released, and the structural stages again, which
        `Prepared.explain` reads (those of a plan closed keep their launches). A second
        call releases no launch (`owned` is empty). Its attempt ends (`env.ended`)."""
        self.env.ended()
        with After(vars(self).update, launches=None, allocated=None):
            self.release()

    def release(self) -> None:
        """Release launches in order, then buffers, environment and fields. Refill
        _tail, the steps owed after the launches, when empty. Drop a step only after it
        returns or raises an Exception. Raise the last Exception after all steps.
        Anything else propagates immediately, leaving the unfinished steps for retry."""
        self._tail = self._tail or [
            self.analyses.release,
            self.bufs.release,
            self.env.release,
            self._released,
        ]
        with ExitStack() as steps:
            for q, get in (self._tail, lambda x: x), (self.owned, lambda x: x.release):
                for item in reversed(q):
                    steps.push(After(q.pop, 0))
                    steps.push(After(lambda x=item, method=get: method(x)()))

    def _released(self) -> None:
        # (kept by a launch's id, which a new object may be given: the tensors each
        # bound at its prepare, those holding a class's setup. The committed cost's
        # reader is the next `launch`'s to decide)
        self.checked, self.holding, self.cost_read = {}, set(), None
        self.adopted, self.restarts = {}, {}
        self.start = self.host = self.commits = self.staged = self.closing_buffer = None
        self.previous = None
        self.writers, self.pending = [], {}  # (what the writers hold and read)
        self.row_refreshes = []
        self.query = self.lanes = None  # (a phase's lanes: its setup's storage)
        # (the last solve's trust region and what its linearizations read)
        self.tr = self.gprev = self.closing = self.linearized = None


def _preparable(run) -> None:
    """A run whose implementation prepares no launch: refused by name."""
    impl = run.implementation
    if impl.prepare is None:
        raise not_built(
            impl.named,
            f"the run {run.name}",
            f"{impl.named} prepares no launch over the plan's buffers",
            "register its prepare, or forbid it (Hints.forbid)",
        )


def _layout(specs, named, private, b, value) -> None:
    """`value`, bound to `b` by `named`'s code, refused by name unless of a kind the
    site checks (module docstring). One of no shape, or kept apart, is its own."""
    shape = specs[b].shape
    if shape is None or b in private:
        return
    t = value if torch.is_tensor(value) else operand(value)
    if t is None:
        if isinstance(value, (bool, int, float)) and math.prod(shape) == 1:
            return
        got, why = f"a {type(value).__name__}", f"{b.port} binds a tensor's storage"
        fix = f"publish a torch tensor in shape {shape}, or triton.reinterpret of one"
        raise Refused([Refusal("data", named, got, why, fix)])
    if not in_layout(t, shape):
        strides = t.stride() if t.layout == torch.strided else t.layout
        sign = ", a negated or conjugated view" if t.is_neg() or t.is_conj() else ""
        got = f"shape {tuple(t.shape)}, strides {strides}{sign}"
        why = f"{b.port} requires contiguous storage in shape {shape}"
        raise Refused([Refusal("data", named, got, why, "publish a contiguous tensor")])


def _theirs(x, value, device) -> bool:
    """Whether the filled rows `x` are the bound `value`'s own storage on `device`,
    contiguous, as a borrowed datum binds the caller's tensor (`to_ir`: no copy): a
    copy the fill made is the plan's, which the move frees."""
    return (
        torch.is_tensor(value)
        and x.device == device
        and x.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
        and x.is_contiguous()
    )


def owned(x, given, arrays):
    """`x`, the rows a load made of the caller's `given` (or `given` itself), as the
    plan keeps them: where the plan owns its inputs ("owned") a copy if `x` still lies
    in the caller's storage (`_lies_in`), else `x`. The one place a load's rows become
    the plan's own (`PlanStages._staged`)."""
    if arrays != "owned" or not _lies_in(x, given):
        return x
    return x.clone() if torch.is_tensor(x) else np.array(x, copy=True)


def _lies_in(x, given) -> bool:
    """Whether `x` (`given` itself, or a tensor a load made of it) lies in the storage
    of `given`: a tensor's, or any buffer's (an array, a memoryview, what numpy reads
    without a copy)."""
    if x is given:
        return True
    at = x.untyped_storage().data_ptr()
    if torch.is_tensor(given):
        return x.device == given.device and at == given.untyped_storage().data_ptr()
    try:
        lo, hi = np.lib.array_utils.byte_bounds(np.asarray(given))
    except (TypeError, ValueError):
        return False
    return x.device.type == "cpu" and lo <= at < max(hi, lo + 1)


def _in_range(b, x, checks=None, source=None) -> None:
    """`x`, the values of the data input `b`, within its declared range
    (`Schema.range`: (lo, hi), inclusive, every component of every row), else refused
    by name with the first row outside: one pass in the values' dtype that writes
    nothing, the bounds rounded inward to it (`_inward`: a declared bound is exact). A
    field that declares none (a count declares none) is not read."""
    f = b.port.field
    bounds = f.schema.range if isinstance(f, Data) or computed(f) else None
    if bounds is None:
        return
    x = to_torch(x, f"{b.port}")
    lo, hi = _inward(*bounds, x.dtype)
    bad = ~((x >= lo) & (x <= hi))  # (a NaN is outside any)
    if checks is not None:

        def refused(n):
            got = f"{n} values outside {bounds}"
            return Refused(
                [
                    Refusal(
                        "data",
                        f"source {source} {b.port}",
                        got,
                        "outside the declared range",
                        "repair the values",
                    )
                ]
            )

        checks.append((bad.sum(), refused))
    elif out := int(bad.sum()):
        got = f"{out} values of {f.label or 'its rows'} outside {tuple(bounds)}"
        got += f", the first in row {int(bad.nonzero()[0, 0])}"
        why = "a value outside the range its field declares (Schema.range)"
        change = "repair the values, or declare the range they lie in"
        raise Refused([Refusal("data", f"{b.port}", got, why, change)])


def _inward(lo, hi, dtype) -> tuple:
    """(the smallest value of `dtype` at or above lo, the largest at or below hi)."""
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        return math.ceil(max(lo, info.min)), math.floor(min(hi, info.max))
    t = torch.tensor((lo, hi), dtype=dtype)  # (each one of its two neighbours)
    lo = t[0] if float(t[0]) >= lo else torch.nextafter(t[0], t.new_tensor(math.inf))
    hi = t[1] if float(t[1]) <= hi else torch.nextafter(t[1], t.new_tensor(-math.inf))
    return lo, hi


def _apart(crossed) -> None:
    """A buffer one implementation keeps apart and another's run touches: refused by
    name (`buffers.crossing`)."""
    if crossed is not None:
        b, at, run = crossed
        keeper, other = at.implementation.named, run.implementation.named
        port = type(b.port).__name__
        of = getattr(b.port, "factor", None) or getattr(b.port, "field", None)
        port += f" of {of.label}" if getattr(of, "label", None) else ""
        raise not_built(
            f"{keeper} ({at.name}) with {other} ({run.name})",
            f"{port} between them",
            f"{keeper} passes {port} in its own state or representation, not as "
            f"the registry specs it (Launch.private): {other}'s run would read or "
            "write the registry's buffer",
            f"cover both runs with one implementation (Hints.use), or forbid {keeper}",
        )


__all__ = ["PlanStages"]
