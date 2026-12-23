# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""A solve: the phased outer loop over a plan's stages (`Stages`)
and the device trust region (`carrier.Carrier`), launched ahead of the host: within the
outers the host reads only the stop flag (`stop`, lagged) and the stages' own host steps
(`Boundary`).

    prologue   stages.begin(initial, data); stages.merit(cost_view) at the initial
               values; carrier.start()
    phase k    (each phase run, `PlanFacts.phase_free`) carrier.enter(ran, widened) --
               active again where an outer ran before it, the trust region widened where
               the phase frees a component --; stages.phase(k, free_k) (its free
               components; the next reduce takes the Jacobi scale h0 from its
               linearization); carrier.mark(k, begin)
    outer      stages.reduce, solve, settle, backsub, evaluate (each reads carrier.mu,
               writes its share of carrier.sc); carrier.accept(stages.commits) (the
               decision, the accepted candidate committed); report; cut into regions at
               the phase's host steps (`Boundary`; none: one region)
    stop       a stopped solve's outers are no-ops on the state (the decision masks
               them); every `check_every` outers ONE host read of the stop flag ends the
               phase early (0: never -- every outer of the phase launches, the stages'
               work after a stop wasted), `lag` reads late: the flag is copied behind
               its outer and read after the next `lag` reads are queued, so the device
               has queued outers while the host waits (at most lag * check_every outers
               launched after the stop, each a no-op)
    capture    (`capture`: a `capture.Capture`, the stages `capturable`) per phase the
               first outer eager, the second captured as one CUDA graph a region,
               the later outers replayed; the stop reads as above, between replays; the
               solve runs on the capture's stream; a later solve of the plan replays
               the phase's kept graphs when their slots are bound as they read them
    end        carrier.mark(k, end); the phase before it closed by carrier.amend:
               its last row's gradient, where it ended on its cap after an accepted step
               (still the pre-step one), from this phase's first reduce under the
               previous phase's holds (`Stages`: carrier.gprev), at the same committed
               point
    no outer   (no phase runs) the first phase entered, for row 0's gradient
    closing    where a phase ended on its cap after an accepted step, row 0 where no
               outer ran (`Carrier.closing` and `Carrier.close`, a host read each),
               under that phase's holds: stages.reduce and carrier.close(), the
               gradient at the committed values
               into the last recorded row (Ceres' gradient of an accepted step's point),
               no step, the accept undone where it is not finite; a rejected, invalid
               or stopping last row already holds its point's. At the end
               the Summary, the phases' Summaries and stages.values() (asked for:
               stages.statistics(), the landmarks' statistics at the committed values)
"""

from __future__ import annotations

import collections
import contextlib
import functools
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import torch

from .facts import PlanFacts
from .fixed_cost import restore
from dsolve.runtime.trust_region import RING, Carrier
from .release import After
from .solution import Summary


class Stages(Protocol):
    """A plan's stages over its buffers. Each stage reads the carrier `tr`
    (`tr.mu` (1,): 1 / radius) and writes its share of the step summary `tr.sc`
    (`dsolve.solver.trust_region.PACKED`):

        reduce    linearize at the committed values, eliminate the landmarks (damped by
                  tr.mu; the Jacobi scale h0 retaken on the phase's first
                  linearization), the reduced system and its damping; sc g_max:
                  Ceres' projected gradient |.|_inf over the free columns of the
                  retained J'r before any elimination (the landmarks' projected
                  gradient may be folded in here or by backsub);
                  a later phase's first reduce also tr.gprev, the same rule under the
                  previous phase's free components (`Carrier.amend`)
        solve     the reduced system over the free columns
        settle    the solve's finalization (failed where the elimination failed); sc
                  solved (1.0 / 0.0)
        backsub   the landmark steps (unprojected), the candidate (retracted, projected
                  on the bounds); sc model (Ceres' model decrease from the reduction),
                  step_norm, x_norm and the landmarks' share of g_max
        evaluate  the merit at the candidate; sc cost

    `commits`: the (candidate, committed, previous) fp64 buffer triples the accept
    copies on an accepted step, previous keeping the committed values it replaces (an
    accept undone copies them back, `Carrier.accept`, `Carrier.close`).
    `capturable`: an outer reads nothing on the host, branches on no
    device value and writes every buffer a later outer reads in place (a CUDA graph may
    record it; read only when the Engine captures); assumed, not checked: its structure
    and the Python values it branches on are fixed per plan and phase, every buffer
    it reads is the stages' (reachable through what the capture's inventory walks,
    `capture.inventory`), and a host step re-binds none its graphs read.
    `boundaries()`: the phase's host steps
    (`Boundary`; at most one per point, () none), read after `phase`.
    For per-landmark trust regions, `lane_precision` is the acceptance operation's
    precision, supplied by the stages' common lane producer across all phases.
    `line_search`: host counts of contracted and failed searches, reset by `begin`.
    `begin(initial, data)`: a solve's start, the rows given (field -> rows) loaded
    first. `phase(k, free)`:
    phase k's free components ({family: (count, tangent) bool}), returning its fixed
    cost (0-d tensor or None). `merit(out)`: the optimized merit
    at the committed values into the 0-dim fp64 `out`. `values()`: the
    committed values {family: (count, width)}. `statistics()`: {landmark family:
    {statistic: (N,)}} at the committed values (`solution.STATISTICS`). `refusals()`:
    the steps refused by name. `release()`: the buffers."""

    commits: list
    line_search: dict

    def begin(self, initial: dict, data: dict) -> None: ...
    def phase(self, k: int, free: dict) -> torch.Tensor | None: ...
    def merit(self, out: torch.Tensor) -> None: ...
    def reduce(self, tr: Carrier) -> None: ...
    def solve(self, tr: Carrier) -> None: ...
    def settle(self, tr: Carrier) -> None: ...
    def backsub(self, tr: Carrier) -> None: ...
    def evaluate(self, tr: Carrier) -> None: ...
    def boundaries(self) -> tuple: ...
    def values(self) -> dict: ...
    def statistics(self) -> dict: ...
    def refusals(self) -> tuple: ...
    def release(self) -> None: ...


# the Engine's stop-read lag. Measured on an RTX 4090: 1 takes the device's
# idle between two graph replays from 0.2-0.3 ms to ~15 us; 2 and 3 add nothing (a
# replay's launch returns as the last ends)
LAG = 1


def _widens(old: dict, new: dict) -> bool:
    """`new` frees a component `old` held (the trust region widens at that phase) -- any
    component, whatever else `new` holds: a phase swapping one held component for
    another of the same family widens."""
    return any(bool((new[n] & ~old[n]).any()) for n in new)


# an outer's host points: reduce, solve | settle, backsub, evaluate | accept, report
POINTS = ("solved", "evaluated")


@dataclass(frozen=True)
class Boundary:
    """A phase's host step at `point` (`Stages.boundaries`): `host(carrier, bodies)`,
    its device work as `bodies(name, fn)()` (fn's graph; fn eager); `reads`: the stages'
    attributes they read, placed before a capture."""

    point: str
    host: Callable
    reads: tuple = ()


def outer(stages: Stages, carrier: Carrier) -> None:
    """One outer without host steps (module docstring): the stages, the decision and the
    report."""
    stages.reduce(carrier)
    stages.solve(carrier)
    stages.settle(carrier)
    stages.backsub(carrier)
    stages.evaluate(carrier)
    carrier.accept(stages.commits)
    carrier.report()


def _cut(stages: Stages, carrier: Carrier, bounds: tuple) -> list:
    """The outer as [(region, the Boundary after it or None)]: `outer` without host
    steps, else cut at theirs."""
    at = {b.point: b for b in bounds}
    if len(at) != len(bounds) or not at.keys() <= set(POINTS):
        raise ValueError(
            f"boundaries at {[b.point for b in bounds]}: at most one at each of "
            f"{POINTS}"
        )
    if not at:
        return [(lambda: outer(stages, carrier), None)]
    cut, run = [], []
    for s in (
        stages.reduce,
        stages.solve,
        "solved",
        stages.settle,
        stages.backsub,
        stages.evaluate,
        "evaluated",
        lambda tr: tr.accept(stages.commits),
        lambda tr: tr.report(),
        None,
    ):
        if s is None or s in at:
            cut.append((functools.partial(_run, tuple(run), carrier), at.get(s)))
            run = []
        elif not isinstance(s, str):
            run.append(s)
    return cut


def _run(fns: tuple, carrier: Carrier) -> None:
    for f in fns:
        f(carrier)


def outers(
    stages: Stages,
    carrier: Carrier,
    n: int,
    check_every: int,
    capture=None,
    key=None,
    lag: int = 0,
) -> None:
    """A phase's `n` outers (`_cut`): each eager, or (`capture`) the first eager and the
    rest replayed from the phase's graphs (`Capture.regions`, `Capture.body`: kept, or
    recorded); after outer i the stop flag taken when (i + 1) % check_every == 0 and
    read `lag` takes later (`Carrier.active_later`), every pending read before the
    graphs."""
    reads = collections.deque()

    def stopped(i: int) -> bool:
        if check_every and (i + 1) % check_every == 0:
            reads.append(carrier.active_later())
        return len(reads) > lag and not reads.popleft()()

    cut = _cut(stages, carrier, stages.boundaries())
    first = n if capture is None else min(n, 1)
    for i in range(first):
        for region, b in cut:
            region()
            if b is not None:
                b.host(carrier, lambda name, fn: fn)
        if stopped(i):
            return
    if first == n:
        return
    while reads:  # a phase already stopped records no graph (one idle per phase)
        if not reads.popleft()():
            return
    roots, bodies = {"stages": stages, "carrier": carrier}, {}
    if len(cut) > 1:
        key = (key, tuple(b.point for _, b in cut[:-1]))
    graphs = capture.regions(
        [region for region, _ in cut],
        roots,
        key,
        tuple(r for _, b in cut[:-1] for r in b.reads),
    )

    def body(name: str, fn):
        if name not in bodies:  # the phase's first request: kept, or recorded
            bodies[name] = functools.partial(
                capture.replay, capture.body(fn, key, name)
            )
        return bodies[name]

    for i in range(first, n):
        for g, (_, b) in zip(graphs, cut):
            capture.replay(g)
            if b is not None:
                b.host(carrier, body)
        if stopped(i):
            return


def drive(
    facts: PlanFacts,
    stages: Stages,
    carrier: Carrier,
    initial: dict,
    data: dict,
    *,
    check_every: int = 1,
    capture=None,
    lag: int = 0,
    statistics: dict | None = None,
):
    """One solve (module docstring): (values, Summary, [phase Summary]). `initial` must
    hold the gauge family's rows when the problem has a gauge (its holds are fixed from
    them). `capture`: a `capture.Capture` (the outers captured per phase), else every
    outer eager. `statistics` (a dict): filled with `stages.statistics()` after the
    solve."""
    if (
        isinstance(check_every, bool)
        or not isinstance(check_every, int)
        or check_every < 0
    ):
        raise ValueError(
            f"check_every {check_every!r}: an integer >= 0 (0: never read the stop "
            "flag)"
        )
    if isinstance(lag, bool) or not isinstance(lag, int) or not 0 <= lag < RING:
        raise ValueError(
            f"lag {lag!r}: an integer in [0, {RING}) (the carrier's outstanding stop "
            "reads)"
        )
    t0 = time.perf_counter()
    dev = carrier.device
    with capture.on() if capture is not None else contextlib.nullcontext():
        solver = carrier.solver
        base = facts.base(initial, dev, solver)
        stages.begin(initial, data)
        first, _, free = next(facts.phase_free(base, True, solver))
        offsets = [stages.phase(first, free)]
        stages.merit(carrier.cost_view)
        carrier.start()
        entered, phase_search, ran = [], [], False

        def refresh():
            return facts.base(stages.values(), dev, solver)

        for k, ph, new in facts.phase_free(base, solver=solver, refresh=refresh):
            fresh = ran and ph.restart
            if fresh:
                carrier.restart()
            carrier.enter(ran, ran and not fresh and _widens(free, new))
            free = new
            if ran:
                offsets.append(stages.phase(k, free))
                stages.merit(carrier.cost_view)
            carrier.mark(k, end=False)
            search_start = dict(stages.line_search)
            outers(stages, carrier, ph.iterations, check_every, capture, k, lag)
            phase_search.append(
                {n: v - search_start[n] for n, v in stages.line_search.items()}
            )
            ran = True
            if carrier.closing():  # (module docstring: closing, each phase's own)
                stages.reduce(carrier)
                carrier.close(k, stages.commits)
            carrier.mark(k, end=True)
            if entered:  # the phase before: its closing gradient (module docstring)
                carrier.amend(entered[-1])
            entered.append(k)
        if not entered and carrier.closing():
            stages.reduce(carrier)
            carrier.close(None, stages.commits)
        # copies: a Solution owns its arrays (the stages' values() may be their
        # committed buffers, the next solve's state)
        values = {
            n: v.reshape(facts.shape(n)).clone() for n, v in stages.values().items()
        }
        if statistics is not None:
            statistics.update(stages.statistics())
        summary = Summary.from_solver(
            carrier.summary(),
            total_time_s=time.perf_counter() - t0,
            line_search=stages.line_search,
        )
        summary.message += "".join(f"; {r}" for r in stages.refusals())
        phases = [
            Summary.from_solver(s, first_iteration=first, line_search=counts)
            for (s, first), counts in zip(
                carrier.phases(entered), phase_search, strict=True
            )
        ]
        restore(summary, phases, offsets, facts.phases(solver))
    return values, summary, phases


class Engine:
    """A prepared plan's engine: `stages` (the plan's), the device trust region and
    `drive`. `check_every`, `lag`: the stop
    flag's read interval and lag (`drive`; the lag on a CUDA device only, where the read
    waits for the device); `capture`: the schedule asks for CUDA graphs
    (`Execution.capture`), taken on a CUDA device when the stages are
    capturable (`self.capture`: the `capture.Capture`, else None). `device`: the torch
    device it solves on. `trust`: the trust region's kernels where a class holds
    them."""

    def __init__(
        self,
        facts: PlanFacts,
        stages: Stages,
        *,
        device,
        cache,
        arch: str,
        deterministic: bool,
        check_every: int = 1,
        lag: int = LAG,
        capture: bool = False,
        trust: dict | None = None,
    ):
        ph = facts.phases()
        self.facts, self.stages, self.check_every = facts, stages, check_every
        self.arch, self.deterministic = arch, deterministic
        kw = dict(
            outers=sum(max(p.iterations, 0) for p in ph),
            phases=len(ph),
            cache=cache,
            trust=trust,
        )
        if facts.solver.scope == "landmark":
            from dsolve.runtime.landmark_trust_region import LaneCarrier

            kw["inputs"] = stages.lane_inputs
            kw["precision"] = stages.lane_precision
            self.carrier = LaneCarrier(facts.solver, stages.lane_count, device, **kw)
        else:
            self.carrier = Carrier(facts.solver, device, **kw)
        self.device = self.carrier.device
        self.lag = lag if self.carrier.cuda else 0
        self.capture = None
        if capture and self.carrier.cuda and stages.capturable:
            from .capture import Capture

            self.capture = Capture(self.carrier.device)

    def solve(
        self,
        initial: dict,
        data: dict,
        statistics: dict | None = None,
        solver=None,
    ):
        """One solve (`drive`) under `solver`, the carrier's for it (`Carrier.retune`;
        none: the problem's)."""
        self.carrier.retune(self.facts.solver if solver is None else solver)
        return drive(
            self.facts,
            self.stages,
            self.carrier,
            initial,
            data,
            check_every=self.check_every,
            capture=self.capture,
            lag=self.lag,
            statistics=statistics,
        )

    @property
    def ran_on(self) -> str:
        """The executor and its device (`Summary.ran_on`): what its stages declare
        (`about`), else the generated executor."""
        about = getattr(self.stages, "about", None)  # (what its stages declare)
        if about is not None:
            return about(self.device)
        return f"the generated executor on {self.device}"

    def ran(self, schedule) -> dict:
        """The schedule as this engine runs it (a Solution's provenance): `schedule`'s
        description with the capture taken."""
        d = schedule.describe()
        d["execution"]["capture"] = "eager" if self.capture is None else "graph"
        return d

    def close(self) -> None:
        """Release every buffer the engine owns: the stages' and the trust region's; the
        capture's graphs and stream (`Capture.close`)."""
        if self.capture is not None:
            self.capture.close()
        with After(vars(self).update, stages=None, carrier=None, capture=None):
            self.stages.release()


__all__ = [
    "Boundary",
    "Engine",
    "POINTS",
    "Stages",
    "drive",
    "outer",
    "outers",
]
