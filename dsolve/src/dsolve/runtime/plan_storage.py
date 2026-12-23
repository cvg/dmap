# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The plan site's device inventory. Admission includes phase peaks. A caller
asking for resident bytes sees only what prepare holds, from the same launch
declarations before allocation and the buffer registry afterwards.
"""

import math
from contextvars import ContextVar
from dataclasses import replace

import torch

from dsolve.compiler.buffers import AllocatorRounding, check_capacity
from dsolve.compiler.plan.buffers import BufferSpec, Buffers, Held, Lifetime, Residency
from dsolve.compiler.plan.buffers import held, operands, touched
from dsolve.compiler.plan.nodes import ENTRY, Buffer, Values
from dsolve.compiler.plan.torch import ExecutionContext
from dsolve.errors import not_built
from dsolve.ir.nodes import Phase

#: what the allocator holds beyond the counted bytes at admission: the
#: rounding of its segments and the fragmentation of a pool whose buffers are made and
#: freed in another order. A solve of eft_apartment's 3,924 views (761,749,248 rows,
#: RTX 5090, 2026-12-18) held 1.46 GiB reserved and unallocated over 28.12 GiB
#: allocated, 5.2 %
MARGIN = 0.06


def check_minimum(device, size, name):
    """An implementation's minimum alone, with the same margin as admission."""
    need = size + int(MARGIN * size)
    what = f"{need} bytes on {device} at least for {name} including allocator margin"
    check_capacity("plan buffers", what, need, device, "use a workspace budget")


def transients(st, total: dict) -> dict:
    """What admission counts beside the plan's buffers `total`: what a launch
    allocates outside the registry, the stop's int64 bits of the largest moving field
    (`compiler.generator.launch.bits_max`, 486 MiB at eft_apartment's 63,662,976
    depths), and the allocator's `MARGIN` of the device bytes. Not resident:
    `required_bytes` holds none of them."""
    at = (Lifetime.PREPARED, Residency.DEVICE, ("launch",), ("launch",))
    moves = [st.specs[b] for b in st.plan.graph.inputs if isinstance(b.port, Values)]
    sizes = [math.prod(s.shape) for s in moves if s.shape is not None]
    out = {}
    if sizes:
        k = Held("launch", "the stop's int64 bits of the largest moving field")
        out[k] = BufferSpec(k, "int64", (max(sizes),), *at)
    held = [
        s.nbytes
        for s in (*total.values(), *out.values())
        if s.residency is Residency.DEVICE and s.shares is None
    ]
    k = Held("allocator", f"its margin, {MARGIN:.0%} of the counted bytes")
    out[k] = BufferSpec(k, "uint8", (int(MARGIN * sum(held)),), *at)
    return out


#: whether an attempt's admission keeps its plan's `Counts` (`PlanStages._admit`): the
#: storage ladder's first attempt at a budget of its step, which counts the step's
#: other budgets from them (`Prepared._climb`). Elsewhere (an explicit budget, a
#: storage without one) none is made: no measurement (cuDSS's analysis) for them
COUNTING = ContextVar("counting", default=False)


class Counts:
    """A budgeted plan's admission count at another budget of its step, without an
    attempt there (`Prepared._climb`): the device bytes its attempt counted outside
    its windows' buffers and the tables they split (`held`), each of those under the
    other budget's windows (`Windows.again`: refused as the attempt's windows are, by
    their least or their checks; a table's entries, `Buffers.table`'s `again`),
    cuDSS's measured bytes (`cudss`) and the allocator's `MARGIN` of the sum, as
    `check_sizes` adds them. The budget the climb takes is prepared, its own count
    deciding."""

    def __init__(self, held: int, windows: list, cudss: int):
        self.held, self.windows, self.cudss = held, windows, cudss

    def count(self, budget: int) -> tuple:
        """(the count before cuDSS's bytes, the count with them) at `budget`."""
        again, sizes = {}, {}
        for key, windows, name in self.windows:
            if id(windows) not in again:
                again[id(windows)] = windows.again(budget)
            w = again[id(windows)]  # (a table's: its bytes under them, `Buffers.table`)
            size = name(w) if callable(name) else w.nbytes(name)
            # Carried buffers share only while their shapes still agree.
            if (
                not callable(name)
                and w.declaration.buffers[name] in w.declaration.carried
            ):
                key = key, w.shape(name)
            # A shared window's largest phase can change with the cuts.
            sizes[key] = max(sizes.get(key, 0), size)
        held = self.held + sum(sizes.values())
        whole = held + self.cudss
        return held + int(MARGIN * held), whole + int(MARGIN * whole)


def _device(s) -> bool:
    """A buffer `check_sizes` counts on the device."""
    return s.shape is not None and s.shares is None and s.residency is Residency.DEVICE


def _lane_sizes(retracts, env) -> dict:
    """Each landmark a phase's Retract moves, in the covers' order: its lanes."""
    return {n.field: env.size(n.field.space) for rs in retracts for n in rs}


def _carrier(retracts, env, pb) -> dict:
    """The per-landmark carrier's device state (`lane_carrier.state`) as specs: one
    lane a landmark row, one recorded row an outer iteration of the phases (its lane
    inputs the stages' own buffers where one landmark holds every lane)."""
    from dsolve.runtime.landmark_trust_region import state

    phases = pb.of(Phase) or (Phase(env.solver.max_num_iterations),)
    sizes = _lane_sizes(retracts, env)
    count, inputs = sum(sizes.values()), len(sizes) != 1
    outers = sum(max(p.iterations, 0) for p in phases)
    at = (Lifetime.PREPARED, Residency.DEVICE, ("carrier",), ("carrier",))
    made = state(count, outers, inputs)
    keys = {name: Held("lane carrier", name) for name in made}
    return {
        keys[name]: BufferSpec(keys[name], dtype, shape, *at)
        for name, (dtype, shape) in made.items()
    }


def _capture_storage(every, specs, site):
    """The shaped ports a capturable launch needs fixed, the addresses offered, and
    those a narrower tensor may hold (`Buffers.adopted`'s `narrow`): one the site's own
    steps never touch (`site`), private to launches built for the offered tensor.
    A launch is, where it holds that tensor (a writer) or names its dtype (a reader,
    `buffers.operands`): any other gives the buffer its declared dtype."""
    mine = [x for x in every if x.capturable]
    each = [(x.reads | x.writes).difference(x.private, held(x)) for x in mine]
    shaped = {b for b in set().union(*each) if specs[b].shape is not None}
    at = {b: t for x in mine for b, t in held(x).items()}

    def built(x, b, t) -> bool:
        return held(x).get(b) is t if b in x.writes else operands(x).get(b) == t.dtype

    offered = {
        b: t
        for b, t in at.items()
        if torch.is_tensor(t) and b in shaped and b not in site
    }
    users = {b: [x for x in every if b in x.reads | x.writes] for b in offered}
    narrow = {b for b, xs in users.items() if any(b in x.writes for x in xs)}
    narrow = {b for b in narrow if all(built(x, b, offered[b]) for x in users[b])}
    return shaped, at, narrow


class Inventory:
    """Use the run declarations at admission and the registry once allocated.
    Defer dry launches for whole scenes that need only the declared peak.
    """

    def __init__(self, st, runs, menu):
        plan, env = st.plan, st.env
        self.menu = menu
        self.off = st.cache.disabled if st.cache else frozenset()
        self.runs, env.size_runs = env.size_runs, None
        self.allocated, self.unsized, self.phases = set(), [], []
        self.measures, self.measured = [], {}  # (`Implementation.measured`: `measure`)
        self.held_windows = []  # (the dry launch's window buffers, `counts`)
        peaks = {}
        self.snapshots = ()
        self.predicted = None
        self.full = bool(env.checked_inputs.sources or st.adopted)
        for run in runs:
            impl, nodes = run.implementation, run.nodes
            if impl.allocated:
                self.allocated.update(impl.allocated(nodes))
            elif nodes in self.runs:
                self.full = True  # only the dry launch declares this run's storage
            elif not impl.peak:
                self.unsized.append(impl.named)
            if impl.peak:
                kept, phase = impl.peak(nodes, plan=plan, env=env, specs=st.specs)
                peaks.update(kept)
                self.phases.append(phase)
            if impl.measured:
                self.measures.append((impl.measured, nodes))
        # Keep spec order to name the same port when the largest sizes tie.
        required = st.fixed | self.allocated
        self.base = {b: s for b, s in st.specs.items() if b in required} | peaks
        self.carrier = (
            _carrier(st.retracts, env, env.pb)
            if plan.solver.scope == "landmark"
            else {}
        )
        self.base.update(self.carrier)

    def measure(self, st) -> dict:
        """What the runs measure on the device once the rest of the plan is admitted
        (`Implementation.measured`: cuDSS's analysis), held from
        here on: counted with the admission's and resident as the declared held are,
        before the allocation and after it (`required_bytes`)."""
        at = dict(plan=st.plan, env=st.env, specs=st.specs)
        for measured, nodes in self.measures:
            self.measured.update(measured(nodes, **at))
        self.base.update(self.measured)
        if self.predicted is not None:
            self.predicted.update(self.measured)
        return self.measured

    def counts(self, st, total) -> Counts | None:
        """The `Counts` of `st`'s plan, counted at `total` (its buffers and phase
        peaks, cuDSS's measured bytes among them once measured, measured here where
        not): None without a window buffer another budget plans again
        (`Windows.again`)."""
        held = [(k, w, n) for k, w, n in self.held_windows if w.again is not None]
        if not held:
            return None
        measured = self.measured or self.measure(st)
        rows = {k: s for k, s in total.items() if k not in measured}
        stop = transients(st, rows)
        rows |= {k: s for k, s in stop.items() if k.owner != "allocator"}
        mine = [(k, w, n) for k, w, n in held if k in rows and _device(rows[k])]
        own = sum(rows[k].nbytes for k in {k for k, _, _ in mine})
        held = sum(s.nbytes for s in rows.values() if _device(s)) - own
        cudss = sum(s.nbytes for s in measured.values() if _device(s))
        return Counts(held, mine, cudss)

    def admission(self, st, sparse):
        if self.full or sparse or self.carrier:
            return self._resident(st), self.phases
        st.env.checked_inputs.verify_proofs()
        return self.base, self.phases

    def _resident(self, st):
        if st.allocated is not None:  # (a library's own memory: none of the registry's)
            return st.bufs.resident() | self.carrier | self.measured
        if self.predicted is None:
            predicted = self._predict(st)
            st.env.checked_inputs.verify_proofs()
            self.predicted = predicted
            self.runs.clear()
        self.check_shapes(st.bufs.owned)
        return self.predicted

    def _predict(self, st):
        sized = self.base.copy()
        reg, dry = Buffers(st.specs, "meta"), {}
        host = ExecutionContext(
            st.env.checked_inputs, st.plan.solver, st.env.damped, "cpu"
        )
        host.menu = self.menu
        host.frozen = st.env.frozen  # same admission, same immutable host tables
        try:
            for nodes, size in self.runs.items():
                dry[nodes] = size(reg, host, self.off)
            # Dry launches declare their source releases. For other runs keep
            # every input their nodes read.
            writers = [w for x in dry.values() for w in x.refreshes]
            releases = {b for w in writers for b in w.releases}
            rest = set()  # (a run without a dry launch touches: as the site's)
            for run, _ in st.admitted:
                if run.nodes in dry:
                    releases.difference_update(dry[run.nodes].reads)
                else:
                    for node in run.nodes:
                        releases.difference_update(touched(node)[0])
                        rest.update(*touched(node))
            self.snapshots = st.snapshots(releases, writers)
            for b in releases - self.allocated:
                sized.pop(b)
            if reg.device_scalars:
                site, every = st.touches | rest, dry.values()
                shaped, at, narrow = _capture_storage(every, st.specs, site)
                adopted = reg.adopted(at, narrow)
                for b in adopted.keys() & sized.keys():
                    del sized[b]
                for b in shaped - adopted.keys():
                    sized[b] = st.specs[b]
            else:
                # With host scalars the reduced solve first acquires its ports at
                # solve time. Keep their peak, but only fixed ports are resident.
                for b in sized.keys() - st.fixed - self.allocated:
                    if isinstance(b, Buffer):
                        sized[b] = replace(sized[b], deferred=True)
            # Donated storage is live when free memory is sampled. Like the
            # registry's adopted addresses it needs no new allocation.
            st.keep_readonly(dry.values(), releases)
            for b in st.adopted:
                sized.pop(b, None)
            for b in self.allocated:
                if b in sized and reg.phase_values(b) is not None:
                    del sized[b]
            self.held_windows = reg.held_windows
            return sized | reg.owned
        finally:
            # Break the cycle between dry setups and their host tables.
            for x in dry.values():
                x.release()
            host.release()
            reg.release()

    def check_shapes(self, owned):
        """A dry shape used for required_bytes must match its live allocation."""
        if self.predicted is None:
            return
        for name, live in owned.items():
            dry = self.predicted.get(name)
            if dry is not None and (dry.shape, dry.dtype, dry.shares, dry.nbytes) != (
                live.shape,
                live.dtype,
                live.shares,
                live.nbytes,
            ):
                raise RuntimeError(
                    f"required_bytes: {name} predicted shape {dry.shape}, "
                    f"{dry.dtype}, shares {dry.shares}, live shape {live.shape}, "
                    f"{live.dtype}, shares {live.shares}"
                )

    def requests(self, st):
        """Resident allocation requests before allocator rounding."""
        if self.unsized:
            raise not_built(
                "required_bytes",
                self.unsized[0],
                "no allocation declaration",
                "declare the run's storage",
            )
        plan = st.plan
        sized = self._resident(st)
        # Only resident allocations. Phase workspaces enter the capacity check
        # above, but aren't allocated until solve. Each moving field has a restart.
        sizes = [
            s.nbytes
            for s in sized.values()
            if s.residency is Residency.DEVICE and s.shares is None and not s.deferred
        ]
        if st.arrays == "owned":
            sizes.extend(
                self.snapshots
                if st.allocated is None
                else st.snapshots(st.released, st.writers)
            )
        sizes.extend(torch.float64.itemsize for _ in st.env.losses.feed)
        sizes.extend(st.specs[b].nbytes for b in st.moves if b not in st.restarts)
        if any(ENTRY in c for c in st.physical.covers):
            sizes.append(st.specs[st.loop.g_prev].nbytes)
        if plan.solver.scope != "landmark":
            from dsolve.runtime.trust_region import Carrier

            phases = st.env.pb.of(Phase) or (Phase(plan.solver.max_num_iterations),)
            outer = sum(max(p.iterations, 0) for p in phases)
            kw = dict(outers=outer, phases=len(phases))
            sizes.extend(n for _, n in Carrier.buffers(plan.solver, **kw))
            sizes.extend(
                st.specs[b].nbytes for b in st.moves
            )  # (`PlanStages.previous`)
        return sizes

    def required_bytes(self, st):
        sizes, dev = self.requests(st), st.env.device
        try:
            rounding = AllocatorRounding.current(dev)
        except ValueError as error:
            raise not_built(
                "required_bytes",
                str(dev),
                str(error),
                "use PyTorch's native CUDA allocator",
            ) from error
        return sum(map(rounding.rounded, sizes) if rounding else sizes)
