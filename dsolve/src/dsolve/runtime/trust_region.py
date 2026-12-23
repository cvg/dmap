# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The device trust region: `Carrier`, the one state carrier of a generated route's
solve -- Ceres' decision (`dsolve.solver.trust_region.decide`) evaluated on the device,
the per-iteration table filled in place, no host read.

    buffers   (`dsolve.solver.trust_region` names their entries)
      st      the state (STATE), fp64; `cost_view` its cost (a route's prologue merit
              writes it)
      sc      the step summary a route's stages write (PACKED: g_max, model, cost,
              step_norm, x_norm, solved): g_max this outer's stopping gradient at
              the committed point, Ceres' projected full gradient |x - P(Plus(x,
              -g))|_inf over the free components of J'r before any elimination
              (`driver.Stages`); model Ceres' model decrease from the reduction
              (`reference.system.System.model_decrease`). The landmarks' share is the
              projected gradient's VALUE (a count of the components above the gradient
              tolerance would decide the same and record no weight)
      mu      (1,) 1 / radius: the damping a route's kernels read
      flags   the decision's predicates (FLAGS: good, rec, live, stop); idx its rows
              (slot: this iteration's row, the dump row max_num_iterations + 1 when not
              recorded; grow: the row whose gradient it saw)
      tab     the iteration table (TABLE columns, max_num_iterations + 2 rows), stamp
              its GPU timestamps (ns)
      olog    the per-outer log (OUTER_LOG: committed cost, accepted, live, radius), k
              the outers decided
      gend    each phase's closing gradient (its summary's last row); gprev (1,) the
              stopping gradient under the previous phase's holds, a later phase's first
              reduce writes it (`driver.Stages`)
    start()           the solve's start: the state but its cost (written before, by the
                      route's merit), row 0
    accept(commits)   the decision (one kernel), then each (candidate, committed,
                      previous) triple: on an accepted step the committed values kept
                      in previous and the candidate copied in, on a step undone
                      (`trust_region.undo`) previous copied back
    report()          the committed cost (the candidate's merit sc[cost] on an accepted
                      step), the table row, the gradient into the previous recorded row,
                      the per-outer log's row, k += 1
    enter(ran, widened)  a later phase's start: active again (an outer ran before it),
                         the trust region widened (radius >= 1, v = 2) where the phase
                         frees a component
    mark(k, end)      the state's copy at phase k's begin / end, at its end its last
                      row's gradient (the phase summaries)
    amend(k)          phase k's closing gradient, gprev, where it ended open: on its
                      cap after an accepted step
    closing()         the solve ended open: it closes on a reduce (one host read)
    close(k, commits) that reduce's sc g_max into the last recorded row and phase k's
                      closing gradient; where it is not finite the last accept undone
                      (its row rewritten, `trust_region.undone_row`, the point before
                      it restored)
    host reads        active(), state(), summary(), phases(), outers(n);
                      active_later(): active() copied behind the queued work, read
                      when called (no wait before)

The kernels (accept, report, commit, stamp) are printed from the decision's ONE
definition through the kernel-IR builder (`dsolve.compiler.kernel.build`), one program each,
fp64, launched without fp contraction; on the CPU the host evaluates the same definition
(`accept_packed`, `report_packed`) on Python floats. A stopped solve's further outers
are no-ops on the state (the decision masks them), so a driver may launch them without
reading the stop flag.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Mapping

import torch

from dsolve.compiler.kernel.backend import fixed_options, get_backend

from dsolve.solver import trust_region as TR

F64 = torch.float64
INDEX = ("slot", "grow")
OUTER_LOG = ("cost", "accepted", "live", "radius")
_S = {n: i for i, n in enumerate(TR.STATE)}
_P = {n: i for i, n in enumerate(TR.PARAMS)}
RING = 4  # active_later's outstanding reads
_G, _OK = TR.TABLE.index("gradient_max_norm"), TR.TABLE.index("step_is_successful")
# the state slots `TR.undo` writes (with the stop rules' term) and the row columns
# `TR.undone_row` rewrites: `Carrier.close` writes only those
_UNDO = (*TR.undo(dict.fromkeys(TR.STATE, 1.0), TR.HOST), "term")
_UNDONE = tuple(TR.undone_row({}, dict.fromkeys(TR.STATE, 1.0)))


@functools.cache
def _undo_numbers() -> tuple:
    """The plain numbers `TR.undo` and `TR.undone_row` write (a state's tensors in,
    the rest out): `Carrier.close`'s constants, made on the device once."""
    x = {n: torch.zeros((), dtype=F64) for n in TR.STATE}
    u = TR.undo(x, TR.torch_ops())
    row = TR.undone_row({}, {**u, "prev_g": x["prev_g"]})
    vals = (*u.values(), *row.values(), 2.0, 5.0)
    return tuple(sorted({float(v) for v in vals if not torch.is_tensor(v)}))


class _Slots(Mapping):
    """A packed vector's entries by name (`at`: name -> index), each a 0-dim view made
    only when read."""

    def __init__(self, v: torch.Tensor, at: dict):
        self.v, self.at = v, at

    def __getitem__(self, n: str) -> torch.Tensor:
        return self.v[self.at[n]]

    def __contains__(self, n) -> bool:
        return n in self.at

    def __iter__(self):
        return iter(self.at)

    def __len__(self) -> int:
        return len(self.at)


# ----------------------------------------------------------------------- the definition
def accept_packed(sc, st, prm, ops: TR.Ops) -> dict:
    """The decision on the packed carrier (each argument a sequence in its tuple's
    order): {"state": every STATE entry, "flags": FLAGS' predicates, "index":
    (slot, grow), "mu": 1 / the new radius, "row": the TABLE row + [g_max] (the grow
    row's gradient)}."""
    o = ops
    s = TR.step_of_packed(sc, o)
    x = dict(zip(TR.STATE, st))
    x["active"] = o.nonzero(x["active"])
    p = dict(zip(TR.PARAMS, prm))
    out = TR.decide(s, x, p, o)
    dump = p["max_num_iterations"] + 1.0
    state = {
        n: o.where(out["active"], 1.0, 0.0) if n == "active" else out.get(n, x[n])
        for n in TR.STATE
    }
    row = TR.iteration_row(s, x, out, o)
    return {
        "state": state,
        "flags": (out["good"], out["rec"], x["active"], out["stop"], out["back"]),
        "index": (
            o.where(out["rec"], out["n_rec"], dump),
            o.where(x["active"], x["n_rec"], dump),
        ),
        "mu": o.div(1.0, out["radius"]),
        # (the grow row's gradient: the row's own, an undone accept's restored one)
        "row": [row[c] for c in TR.TABLE] + [row["gradient_max_norm"]],
    }


def report_packed(good, clin, cost, row_cost, ops: TR.Ops) -> tuple:
    """(the committed cost, the row's cost): the candidate's merit `clin` on an accepted
    step, else the current cost and the row's own."""
    return ops.where(good, clin, cost), ops.where(good, clin, row_cost)


def phase_summary(x0: dict, x: dict, rows: list, stamps: list) -> dict:
    """`trust_region.summary` of one phase: its rows after the row it started from (that
    row's cost the committed cost at its start, state `x0`), its own counts, `x`'s
    termination (the state at its end)."""
    start, end = int(x0["n_rec"]), int(x["n_rec"])
    px = {
        **x,
        "n_rec": end - start,
        **{k: x[k] - x0[k] for k in ("it", "accepted") + TR.COUNTERS},
    }
    return TR.summary(
        px,
        [{**rows[start], "cost": x0["cost"]}] + rows[start + 1 : end + 1],
        stamps[start : end + 1],
    )


# -------------------------------------------------------------------------- the kernels
def _kir_ops():
    from dsolve import expr as E

    def lnot(a):
        return a.g.mk("not", (a,)) if isinstance(a, E.Expr) else (not a)

    def maximum(a, b):  # against a literal a select (a NaN a propagates, as in torch)
        return E.maximum(a, b) if isinstance(b, E.Expr) else E.where(E.lt(a, b), b, a)

    def minimum(a, b):
        return E.minimum(a, b) if isinstance(b, E.Expr) else E.where(E.gt(a, b), b, a)

    return TR.Ops(
        where=E.where,
        land=E.land,
        lor=E.lor,
        lnot=lnot,
        lt=E.lt,
        le=E.le,
        gt=E.gt,
        nonzero=lambda a: E.lor(E.lt(a, 0.0), E.gt(a, 0.0)),
        finite=E.finite,
        div=lambda a, b: a / b,
        sqrt=E.sqrt,
        abs=lambda a: E.where(E.lt(a, 0.0), -a, a),
        maximum=maximum,
        minimum=minimum,
        cube=E.cube,
    )


_TYPES = (
    "sc_ptr prm_ptr st_ptr mu_ptr row_ptr tab_ptr olog_ptr src_ptr dst_ptr prev_ptr: "
    "*f64 | "
    "flags_ptr: *i1 | idx_ptr stamp_ptr k_ptr: *i64 | N NLOG: i32"
)
_PARAMS = {
    "accept": (
        "sc_ptr",
        "prm_ptr",
        "st_ptr",
        "flags_ptr",
        "idx_ptr",
        "mu_ptr",
        "row_ptr",
    ),
    "report": (
        "flags_ptr",
        "idx_ptr",
        "st_ptr",
        "sc_ptr",
        "row_ptr",
        "tab_ptr",
        "stamp_ptr",
        "olog_ptr",
        "k_ptr",
        "NLOG",
    ),
    "commit": ("flags_ptr", "src_ptr", "dst_ptr", "prev_ptr", "N"),
    "stamp": ("stamp_ptr",),
}


def lower(kind: str):
    """The kernel IR of `kind` (module docstring)."""
    from dsolve.compiler.kernel.build import (
        Contract,
        Def,
        KernelBuilder,
        Put,
        arange,
        declare,
        load,
        minimum,
        ne,
        program_id,
        sym,
    )
    from dsolve.compiler.kernel.ir import InBind as Bind
    from dsolve.expr import Graph

    vocab = [(n, None, None) for n in _PARAMS[kind]] + (
        [("BLOCK", "constexpr", 1024)] if kind == "commit" else []
    )
    types = declare(_TYPES)
    ops = _kir_ops()
    if kind == "accept":
        g = Graph()
        ins = {
            a: [g.input(f"{a}{i}") for i in range(n)]
            for a, n in (
                ("sc", len(TR.PACKED)),
                ("st", len(TR.STATE)),
                ("prm", len(TR.PARAMS)),
            )
        }
        binds = {
            f"{a}{i}": Bind.load(sym(f"{a}_ptr") + i)
            for a, v in ins.items()
            for i in range(len(v))
        }
        out = accept_packed(ins["sc"], ins["st"], ins["prm"], ops)
        kb = KernelBuilder("_tr_accept", vocab, binds, types=types)

        kb.keep_nan = True

        def put(ptr, j, v):
            return kb.store(sym(ptr) + j, v, mask=None)

        body = [put("st_ptr", _S[n], v) for n, v in out["state"].items()]
        body += [put("flags_ptr", j, f) for j, f in enumerate(out["flags"])]
        body += [put("idx_ptr", j, v) for j, v in enumerate(out["index"])]
        body.append(put("mu_ptr", 0, out["mu"]))
        body += [put("row_ptr", j, v) for j, v in enumerate(out["row"])]
        return kb.kernel(
            [kb.prologue([]), kb.section("decision", body)],
            contract=Contract(("st_ptr", "flags_ptr", "idx_ptr", "mu_ptr", "row_ptr")),
            hoist_ops=(),
            hoist_uniform=False,
        )
    if kind == "report":
        g = Graph()
        good = g.input("good", kind="b")
        clin, cost, rc, radius = (g.input(n) for n in ("clin", "cost", "rc", "radius"))
        binds = {
            "good": Bind.var("good"),
            "clin": Bind.load(sym("sc_ptr") + TR.P.cost),
            "cost": Bind.load(sym("st_ptr")),
            "rc": Bind.load(sym("row_ptr")),
            "radius": Bind.load(sym("st_ptr") + _S["radius"]),
        }
        c, row_cost = report_packed(good, clin, cost, rc, ops)
        nc, nl = len(TR.TABLE), len(OUTER_LOG)
        kb = KernelBuilder("_tr_report", vocab, binds, types=types)
        kb.keep_nan = True
        slot, grow, k, kk, tab, olog = (
            sym(n) for n in ("slot", "grow", "k", "kk", "tab_ptr", "olog_ptr")
        )
        pro = [
            Def("good", ne(load(sym("flags_ptr")), 0)),
            Def("live", load(sym("flags_ptr") + 2)),
            Def("slot", load(sym("idx_ptr"))),
            Def("grow", load(sym("idx_ptr") + 1)),
            Def("k", load(sym("k_ptr"))),
            Def("kk", minimum(k, sym("NLOG") - 1)),
        ]
        body = [
            kb.store(sym("st_ptr"), c, mask=None),
            kb.store(tab + slot * nc, row_cost, mask=None),
        ]
        body += [
            kb.layout(Put(tab + slot * nc + j, load(sym("row_ptr") + j)))
            for j in range(1, nc)
        ]
        body.append(
            kb.layout(
                Put(
                    tab + grow * nc + TR.TABLE.index("gradient_max_norm"),
                    load(sym("row_ptr") + nc),
                )
            )
        )
        body += [
            kb.timestamp("t_ns"),
            kb.layout(Put(sym("stamp_ptr") + slot, sym("t_ns"))),
        ]
        body += [
            kb.store(olog + kk * nl, c, mask=None),
            kb.layout(Put(olog + kk * nl + 1, sym("good").to("f64"))),
            kb.layout(Put(olog + kk * nl + 2, sym("live").to("f64"))),
            kb.store(olog + kk * nl + 3, radius, mask=None),
            kb.layout(Put(sym("k_ptr"), k + 1)),
        ]
        return kb.kernel(
            [kb.prologue(pro), kb.section("report", body)],
            contract=Contract(("st_ptr", "tab_ptr", "stamp_ptr", "olog_ptr", "k_ptr")),
            hoist_ops=(),
            hoist_uniform=False,
            do_not_specialize=("NLOG",),
        )
    if kind == "commit":
        kb = KernelBuilder("_tr_commit", vocab, {}, types=types)
        offs, m, b = sym("offs"), sym("m"), sym("b")
        src, dst, prev = (sym(n) + offs for n in ("src_ptr", "dst_ptr", "prev_ptr"))
        back = load(sym("flags_ptr") + TR.FLAGS.index("back"))
        pro = [
            Def("offs", program_id(0) * sym("BLOCK") + arange(0, sym("BLOCK"))),
            Def("m", (offs < sym("N")) & ne(load(sym("flags_ptr")), 0)),
            Def("b", (offs < sym("N")) & ne(back, 0)),
        ]
        # accepted: the committed values kept, the candidate in; undone: kept back
        body = [
            kb.layout(Put(prev, load(dst, m, 0.0), m)),
            kb.layout(Put(dst, load(src, m, 0.0), m)),
            kb.layout(Put(dst, load(prev, b, 0.0), b)),
        ]
        return kb.kernel(
            [kb.prologue(pro), kb.section("commit", body)],
            contract=Contract(("dst_ptr", "prev_ptr"), ("BLOCK",)),
            hoist_ops=(),
            hoist_uniform=False,
            do_not_specialize=("N",),
        )
    if kind == "stamp":
        kb = KernelBuilder("_tr_stamp", vocab, {}, types=types)
        body = [kb.timestamp("t_ns"), kb.layout(Put(sym("stamp_ptr"), sym("t_ns")))]
        return kb.kernel(
            [kb.prologue([]), kb.section("stamp", body)],
            contract=Contract(("stamp_ptr",)),
            hoist_ops=(),
            hoist_uniform=False,
        )
    raise ValueError(f"trust-region kernel {kind!r}: one of {sorted(_PARAMS)}")


#: the source the kernels' text follows beyond the compile cache's own key (its
#: `GENERATOR` packages, the decision's definition among them): this module
SOURCES = ("runtime/trust_region.py",)


def kernels(cache) -> dict:
    """The four kernels from `cache` (a `dsolve.compiler.kernel.cache.CompileCache`), one
    module."""
    from dsolve.compiler.kernel.cache import source_sha

    def build(disabled):
        texts = [
            get_backend().source(lower(k), disabled)
            for k in ("accept", "report", "commit", "stamp")
        ]
        return get_backend().module({"kind": "trust region"}, *texts)

    mod = cache.module("trust_region", ("trust_region", source_sha(*SOURCES)), build)
    return {
        "accept": mod._tr_accept,
        "report": mod._tr_report,
        "commit": mod._tr_commit,
        "stamp": mod._tr_stamp,
    }


# -------------------------------------------------------------------------- the carrier
def restart_state(carrier):
    """Reset the decision state in place, including every lane's damping."""
    for name, value in TR.restart(carrier.radius0).items():
        carrier.st[_S[name]].fill_(value)
    carrier.mu.fill_(1.0 / carrier.radius0)


class Carrier:
    """The trust region of one scene's solves (module docstring). `solver`: the
    problem's `TrustRegion`, `self.solver` the solve's (`retune`); `outers`: the
    per-outer log's rows (the outers a solve launches); `cache`: the compile cache of
    the kernels (on a GPU); `phases`: the number of phases (their begin / end marks);
    `trust`: its four
    kernels (`kernels`, a class's handles; None: from `cache`)."""

    def __init__(
        self,
        solver,
        device,
        *,
        outers: int = 1,
        phases: int = 1,
        cache=None,
        trust: dict | None = None,
    ):
        # the device it allocates on: "cuda" named, "cpu:0" as cpu
        dev = torch.empty(0, device=device).device
        self.device, self.cuda = dev, dev.type == "cuda"
        self.solver, self._own = None, solver
        self.prm = torch.empty(len(TR.PARAMS), dtype=F64, device=dev)
        self._st0 = torch.empty(len(TR.STATE) - 1, dtype=F64, device=dev)
        self._row0 = torch.empty(len(TR.TABLE), dtype=F64, device=dev)
        self.retune(solver)
        self.st = torch.zeros(len(TR.STATE), dtype=F64, device=dev)
        self.cost_view = self.st[0]
        self._sc0 = torch.tensor(
            [TR.PACKED_DEFAULTS[n] for n in TR.PACKED], dtype=F64, device=dev
        )
        self.sc = self._sc0.clone()
        self.mu = torch.full((1,), 1.0 / self.radius0, dtype=F64, device=dev)
        self.flags = torch.zeros(len(TR.FLAGS), dtype=torch.bool, device=dev)
        self.idx = torch.zeros(len(INDEX), dtype=torch.int64, device=dev)
        self.row = torch.zeros(len(TR.TABLE) + 1, dtype=F64, device=dev)
        self.tab = torch.full(
            (self.max_it + 2, len(TR.TABLE)), math.nan, dtype=F64, device=dev
        )
        self.stamp = torch.zeros(self.max_it + 2, dtype=torch.int64, device=dev)
        self.olog = torch.zeros(
            max(int(outers), 1), len(OUTER_LOG), dtype=F64, device=dev
        )
        self.k = torch.zeros(1, dtype=torch.int64, device=dev)
        self.marks = torch.zeros(
            max(int(phases), 1), 2, len(TR.STATE), dtype=F64, device=dev
        )
        self.gend = torch.full((max(int(phases), 1),), math.nan, dtype=F64, device=dev)
        # `close`'s slots and columns (indices on the device: no host copy per close)
        self._undo = torch.tensor([_S[n] for n in _UNDO], device=dev)
        self._undone = torch.tensor([TR.TABLE.index(c) for c in _UNDONE], device=dev)
        nums = _undo_numbers()
        self._num = dict(zip(nums, torch.tensor(nums, dtype=F64, device=dev)))
        self.gprev = torch.full((1,), math.nan, dtype=F64, device=dev)
        if self.cuda and cache is None:
            raise ValueError(
                "Carrier on a GPU: pass the class's compile cache "
                "(dsolve.compiler.kernel.cache.CompileCache)"
            )
        self._k = trust
        if self.cuda and trust is None:
            self._k = kernels(cache)
        if self.cuda:  # active_later's ring: pinned flags, one event each
            self._fl = torch.empty(RING, dtype=F64, pin_memory=True)
            self._fl_ev, self._fl_i = [torch.cuda.Event() for _ in range(RING)], 0

    def retune(self, solver) -> None:
        """The next solves' `TrustRegion` : what `start` and
        the decision read, in place (a kept graph reads `prm`). The table and the log
        keep the rows of the solver they were made for: it runs at most its iterations.
        Nothing moves when `solver` equals the one in force; one equal to the problem's
        is the problem's object (a kept graph's alias of it holds)."""
        if solver == self._own:
            solver = self._own
        if solver == self.solver:
            return
        p, self.solver = solver.parameters(), solver
        self.max_it, self.radius0 = (
            int(solver.max_num_iterations),
            float(solver.initial_trust_region_radius),
        )
        x0, r0 = (
            TR.initial_state(0.0, self.radius0, self.max_it),
            TR.initial_row(0.0, self.radius0),
        )
        for v, x in (
            (self.prm, [p[n] for n in TR.PARAMS]),
            (self._st0, [x0[n] for n in TR.STATE[1:]]),
            (self._row0, [r0[c] for c in TR.TABLE]),
        ):
            v.copy_(torch.tensor([float(a) for a in x], dtype=F64))

    @staticmethod
    def buffers(solver, *, outers: int = 1, phases: int = 1) -> list:
        """(name, bytes) of every device buffer
        `Carrier(solver, outers=outers, phases=phases)` holds (the buffer plan,
        `dsolve.compiler.buffers`): the table and its stamps by max_num_iterations, the
        log by `outers`, the marks by `phases` (the active_later ring is pinned host
        memory)."""
        it, S, T, P = (
            int(solver.max_num_iterations) + 2,
            len(TR.STATE),
            len(TR.TABLE),
            len(TR.PACKED),
        )
        o, ph = max(int(outers), 1), max(int(phases), 1)
        return [
            ("prm", 8 * len(TR.PARAMS)),
            ("st", 8 * S),
            ("sc", 8 * P),
            ("mu", 8),
            ("flags", len(TR.FLAGS)),
            ("idx", 8 * len(INDEX)),
            ("row", 8 * (T + 1)),
            ("tab", 8 * it * T),
            ("stamp", 8 * it),
            ("olog", 8 * o * len(OUTER_LOG)),
            ("k", 8),
            ("marks", 8 * ph * 2 * S),
            ("gend", 8 * ph),
            ("gprev", 8),
            ("st0", 8 * (S - 1)),
            ("sc0", 8 * P),
            ("row0", 8 * T),
            ("undo", 8 * len(_UNDO)),  # (`close`'s slots, columns and constants)
            ("undone", 8 * len(_UNDONE)),
            ("num", 8 * len(_undo_numbers())),
        ]

    # ------------------------------------------------------------------------ the solve
    def start(self) -> None:
        """The solve's start (the cost already in `cost_view`): the state, mu, the
        table's row 0 and its stamp, the log's counter. No host read."""
        self.st[1:].copy_(self._st0)
        self.st[TR.STATE.index("prev_cost")].copy_(self.st[0])
        self.mu.fill_(1.0 / self.radius0)
        self.sc.copy_(self._sc0)
        self.tab.fill_(math.nan)
        self.tab[0].copy_(self._row0)
        self.tab[0, 0].copy_(self.st[0])
        self.row.fill_(math.nan)
        self.k.zero_()
        self.idx.zero_()
        if self.cuda:
            with torch.cuda.device(self.device):
                get_backend().launch(
                    self._k["stamp"], (1,), self.stamp, **fixed_options(1)
                )
        else:
            self.stamp[0] = time.perf_counter_ns()

    def accept(self, commits=()) -> None:
        """The decision on `sc`; on an accepted step every (candidate, committed,
        previous) triple's committed values kept in previous and the candidate copied
        in, on an undone one previous copied back, flat. Every triple is checked before
        the state changes or anything is copied: three contiguous fp64 buffers of one
        size on the carrier's device (the commit kernel copies flat elements; their
        shapes may differ)."""
        for c in commits:
            if (
                not all(
                    t.dtype == F64 and t.is_contiguous() and t.device == self.device
                    for t in c
                )
                or len(c) != 3
                or len({t.numel() for t in c}) != 1
            ):
                raise ValueError(
                    "a commit is three contiguous fp64 buffers of one size on the "
                    "carrier's device "
                    f"({self.device}): pass .contiguous() buffers the route owns"
                )
        if not self.cuda:
            self._accept_host(commits)
            return
        with torch.cuda.device(self.device):
            get_backend().launch(
                self._k["accept"],
                (1,),
                self.sc,
                self.prm,
                self.st,
                self.flags,
                self.idx,
                self.mu,
                self.row,
                **fixed_options(1),
                enable_fp_fusion=False,
            )
            k = self._k["commit"]
            for src, dst, prev in commits:
                n = dst.numel()
                get_backend().launch(
                    k,
                    ((n + 1023) // 1024,),
                    self.flags,
                    src,
                    dst,
                    prev,
                    n,
                    BLOCK=1024,
                    **fixed_options(4),
                )

    def report(self) -> None:
        """The committed cost, the table row and its stamp, the gradient of the previous
        recorded row, the log."""
        if not self.cuda:
            self._report_host()
            return
        with torch.cuda.device(self.device):
            get_backend().launch(
                self._k["report"],
                (1,),
                self.flags,
                self.idx,
                self.st,
                self.sc,
                self.row,
                self.tab,
                self.stamp,
                self.olog,
                self.k,
                self.olog.shape[0],
                **fixed_options(1),
            )

    def restart(self):
        restart_state(self)

    def enter(self, ran: bool, widened: bool) -> None:
        """A later phase's start: active, termination 0 where an outer ran before it;
        radius >= 1, v = 2 (mu = 1 / radius) where it frees a component."""
        if ran:
            self.st[_S["active"]].fill_(1.0)
            self.st[_S["term"]].fill_(0.0)
        self.st[_S["held"]].fill_(0.0)  # (a phase's own points: its merit, commits)
        if widened:
            self.st[_S["radius"]].clamp_min_(1.0)
            self.st[_S["v"]].fill_(2.0)
            torch.reciprocal(self.st[_S["radius"] : _S["radius"] + 1], out=self.mu)

    def mark(self, k: int, end: bool) -> None:
        """The state's copy at phase `k`'s begin (after `enter`) or end; at its end also
        its last row's gradient, the phase summary's (`amend`, `close`: where the phase
        ended open), which the next phase's first outer rewrites in the table under its
        own holds (one Ceres solve per phase). No host read."""
        self.marks[k, int(end)].copy_(self.st)
        if end:
            n = self.st[_S["n_rec"] : _S["n_rec"] + 1].to(torch.int64)
            self.gend[k : k + 1].copy_(self.tab[:, _G].index_select(0, n))

    def _open(self, x: torch.Tensor) -> torch.Tensor:
        """(1,) bool: the solve or phase at state `x` ended open -- no stop rule ended
        it (its iteration cap; row 0 where no outer ran) and its last recorded row was
        accepted, so that row's gradient is still the pre-step one. A rejected, invalid
        or stopping last row holds the gradient at the point it ended on."""
        n = x[_S["n_rec"] : _S["n_rec"] + 1].to(torch.int64)
        return (x[_S["term"] : _S["term"] + 1] == 0.0) & (
            self.tab[:, _OK].index_select(0, n) != 0.0
        )

    def amend(self, k: int) -> None:
        """Phase `k`'s closing gradient where it ended open (`_open`): gprev, the next
        phase's first reduce's stopping gradient under phase k's holds, at the point
        phase k committed (`driver.drive`); else its last row's, kept. No host read."""
        self.gend[k : k + 1].copy_(
            torch.where(self._open(self.marks[k, 1]), self.gprev, self.gend[k : k + 1])
        )

    def closing(self) -> bool:
        """The solve ended open (`_open`): it closes on one more reduce
        (`driver.drive`). One host read."""
        return bool(self._open(self.st))

    def close(self, k: int | None, commits=()) -> None:
        """The closing row (`driver.drive`, where `closing()`): `sc` g_max, a reduce's
        at the committed point under the phase's holds, into the last recorded row's
        gradient -- Ceres' gradient of an accepted step's point, no step counted -- and
        into phase `k`'s closing gradient (None: no phase ran). Where the point's
        linearization is not finite (`TR.finite_point`) and an accept reached it, that
        accept undone (`TR.undo`, its stop rules `TR.undo_stops`): the state slots and
        row columns the undo writes (`_UNDO`, `_UNDONE`), mu and each commit's
        committed values (its previous copied back). One host read, whether an accept
        is undone (after `closing()`'s): a close that undoes nothing makes no more
        than the gradient's row write (a kept scene's call peaks at no more)."""
        o, st = TR.torch_ops(), self.st
        n = st[_S["n_rec"] : _S["n_rec"] + 1].to(torch.int64)
        g = self.sc[TR.P.g_max : TR.P.g_max + 1]
        s = TR.Step(None, None, None, g_max=g[0], finite=self.sc[TR.P.finite])
        back = bool((st[_S["held"]] != 0.0) & ~TR.finite_point(s, o))
        g = st[_S["prev_g"] : _S["prev_g"] + 1] if back else g
        self.tab.view(-1).index_copy_(0, n * len(TR.TABLE) + _G, g)
        if k is not None:
            self.gend[k : k + 1].copy_(g)
        if not back:
            return
        x = _Slots(st, _S)
        u = TR.undo(x, o)
        inv, r = TR.undo_stops(u, _Slots(self.prm, _P), o)
        num = self._num
        u["term"] = torch.where(inv, num[2.0], torch.where(r, num[5.0], x["term"]))
        new = TR.undone_row({}, {**u, "prev_g": x["prev_g"]})
        at = n * len(TR.TABLE) + self._undone
        self.tab.view(-1).index_copy_(0, at, self._stack(new, _UNDONE))
        st.index_copy_(0, self._undo, self._stack(u, _UNDO))
        torch.reciprocal(st[_S["radius"] : _S["radius"] + 1], out=self.mu)
        for _, dst, prev in commits:
            dst.copy_(prev)

    def _stack(self, values: dict, keys: tuple) -> torch.Tensor:
        """`values`' entries `keys` as one fp64 vector (a number: its device copy)."""
        vs = (values[c] for c in keys)
        return torch.stack([v if torch.is_tensor(v) else self._num[v] for v in vs])

    # ------------------------------------------------------------------- the host forms
    def _accept_host(self, commits) -> None:
        out = accept_packed(
            self.sc.tolist(), self.st.tolist(), self.prm.tolist(), TR.HOST
        )
        for n, v in out["state"].items():
            self.st[_S[n]] = float(v)
        self.flags.copy_(torch.tensor([bool(f) for f in out["flags"]]))
        self.idx.copy_(torch.tensor([int(v) for v in out["index"]], dtype=torch.int64))
        self.mu.fill_(out["mu"])
        self.row.copy_(torch.tensor([float(v) for v in out["row"]], dtype=F64))
        if out["flags"][0]:
            for src, dst, prev in commits:
                prev.view(-1).copy_(dst.view(-1))
                dst.view(-1).copy_(src.view(-1))
        if out["flags"][TR.FLAGS.index("back")]:
            for _, dst, prev in commits:
                dst.view(-1).copy_(prev.view(-1))

    def _report_host(self) -> None:
        good, live = bool(self.flags[0]), bool(self.flags[2])
        slot, grow = (int(v) for v in self.idx.tolist())
        row = self.row.tolist()
        c, rc = report_packed(
            good, float(self.sc[TR.P.cost]), float(self.st[0]), row[0], TR.HOST
        )
        nc = len(TR.TABLE)
        self.st[0] = c
        self.tab[slot] = torch.tensor([rc] + row[1:nc], dtype=F64)
        self.tab[grow, TR.TABLE.index("gradient_max_norm")] = row[nc]
        self.stamp[slot] = time.perf_counter_ns()
        kk = min(int(self.k), self.olog.shape[0] - 1)
        self.olog[kk] = torch.tensor(
            [c, float(good), float(live), float(self.st[_S["radius"]])], dtype=F64
        )
        self.k += 1

    # ----------------------------------------------------------------------- host reads
    def active(self) -> bool:
        return bool(self.st[_S["active"]] != 0.0)

    def active_later(self):
        """`active()` as of the work queued so far, read later: the flag copied to
        pinned memory behind it (no wait); the returned callable waits for that copy
        only. A ring of RING reads: call each before RING more are taken."""
        if not self.cuda:
            v = self.active()
            return lambda: v
        i = self._fl_i = (self._fl_i + 1) % RING
        a, ev = _S["active"], self._fl_ev[i]
        self._fl[i : i + 1].copy_(self.st[a : a + 1], non_blocking=True)
        ev.record(torch.cuda.current_stream(self.device))

        def read() -> bool:
            ev.synchronize()
            return bool(self._fl[i] != 0.0)

        return read

    @staticmethod
    def _named(v: list) -> dict:
        x = dict(zip(TR.STATE, v))
        x["active"] = x["active"] != 0.0
        return x

    def state(self) -> dict:
        """The state by STATE name (one read)."""
        return self._named(self.st.tolist())

    def rows(self) -> tuple:
        """(the table rows as dicts, their stamps), one read."""
        return [dict(zip(TR.TABLE, r)) for r in self.tab.tolist()], self.stamp.tolist()

    def summary(self) -> dict:
        """`trust_region.summary` of the solve."""
        rows, stamps = self.rows()
        return TR.summary(self.state(), rows, stamps)

    def phases(self, ks) -> list:
        """(phase summary, first iteration) of each marked phase `ks`
        (`phase_summary`)."""
        rows, stamps = self.rows()
        marks, gend = self.marks.tolist(), self.gend.tolist()
        out = []
        for k in ks:
            x0, x = self._named(marks[k][0]), self._named(marks[k][1])
            end = int(x["n_rec"])
            own = (
                rows[:end]
                + [{**rows[end], "gradient_max_norm": gend[k]}]
                + rows[end + 1 :]
            )
            out.append((phase_summary(x0, x, own, stamps), int(x0["n_rec"])))
        return out

    def outers(self, n: int) -> dict:
        """The per-outer log's first `n` rows by column (accepted, live as bools)."""
        rows = self.olog[:n].tolist()
        out = {c: [r[j] for r in rows] for j, c in enumerate(OUTER_LOG)}
        for c in ("accepted", "live"):
            out[c] = [bool(v) for v in out[c]]
        return out


__all__ = [
    "Carrier",
    "INDEX",
    "OUTER_LOG",
    "accept_packed",
    "kernels",
    "lower",
    "phase_summary",
    "report_packed",
]
