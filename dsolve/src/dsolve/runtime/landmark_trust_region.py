# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Per-landmark device trust region (`TrustRegion(scope="landmark")`): `TR.decide`
run independently per lane on the GPU (no cross-lane stop reads), matching
`reference/lanes.py`.

The lanes a decision can change are listed (`LaneCarrier.lanes`, in lane order): those
not terminated, and those active at the last decision. A lane outside the list is a
fixed point of `TR.decide` (inactive: its state and every output as they are), so the
decision and the stages that feed it run over the list alone.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from dsolve.compiler.kernel.backend import fixed_options, get_backend
from dsolve.compiler.generator.choices import OperationPrecision
from dsolve.solver import trust_region as TR

from dsolve.runtime.trust_region import F64, RING, _kir_ops, restart_state

_S = {n: i for i, n in enumerate(TR.STATE)}
_BLOCK, _LIST = 256, 1024  # (a decision's program, a listing's)
_TYPES = (
    "st_ptr prm_ptr g_ptr m_ptr c_ptr ssq_ptr xsq_ptr mu_ptr rej_ptr c0_ptr ec_ptr "
    "src_ptr dst_ptr live_ptr: *f64 | good_ptr rec_ptr val_ptr act_ptr pa_ptr: *i1 | "
    "idx_ptr cnt_ptr ends_ptr: *i32 | L: i32"
)


def _lower_accept(precision=OperationPrecision()):
    from dsolve import expr as E
    from dsolve.compiler.kernel import build as B
    from dsolve.compiler.generator.kernels import listed_lanes
    from dsolve.compiler.kernel.ir import InBind as Bind

    outs = (
        "st_ptr",
        "mu_ptr",
        "rej_ptr",
        "c0_ptr",
        "ec_ptr",
        "good_ptr",
        "rec_ptr",
        "val_ptr",
        "act_ptr",
        "pa_ptr",
    )
    params = (
        "st_ptr",
        "prm_ptr",
        "g_ptr",
        "m_ptr",
        "c_ptr",
        "ssq_ptr",
        "xsq_ptr",
        *outs[1:],
        "L",
        "idx_ptr",
        "cnt_ptr",
    )
    g, ops, o, L = E.Graph(), _kir_ops(), B.sym("o"), B.sym("L")
    ins = (
        ("g_max", "g_ptr"),
        ("model", "m_ptr"),
        ("cost", "c_ptr"),
        ("ssq", "ssq_ptr"),
        ("xsq", "xsq_ptr"),
        ("rej", "rej_ptr"),
    )
    binds = (
        {f"prm{i}": Bind.load(B.sym("prm_ptr") + i) for i in range(len(TR.PARAMS))}
        | {
            f"st{i}": Bind.load(B.sym("st_ptr") + i * L + o, "m", 0.0)
            for i in range(len(TR.STATE))
        }
        | {nm: Bind.load(B.sym(ptr) + o, "m", 0.0) for nm, ptr in ins}
    )
    if precision.arithmetic != "f64":
        binds = {
            n: replace(b, load_dtype=precision.arithmetic) for n, b in binds.items()
        }
    p = {n: g.input(f"prm{i}", ("lane",)) for i, n in enumerate(TR.PARAMS)}
    # (no snapshot: a lane's accept is never undone, `TR.decide`)
    x = {
        n: g.input(f"st{i}", ("lane",))
        for i, n in enumerate(TR.STATE)
        if n not in TR.SNAPSHOT
    }
    was_active = x["active"] = ops.nonzero(x["active"])
    s = TR.Step(
        model=g.input("model", ("lane",)),
        cost=g.input("cost", ("lane",)) * 0.5,  # (`INPUTS`: twice the cost)
        solved=g.const(True),
        g_max=g.input("g_max", ("lane",)),
        step_norm=ops.sqrt(g.input("ssq", ("lane",))),
        x_norm=ops.sqrt(g.input("xsq", ("lane",))),
    )
    out = TR.decide(s, x, p, ops)
    kb = B.KernelBuilder(
        "_tr_lane_accept",
        [(n, None, None) for n in params] + [("BLOCK", "constexpr", _BLOCK)],
        binds,
        types=B.declare(_TYPES),
    )
    kb.keep_nan = True
    # (the lanes of the outer's list, as its stages take them: one rule)
    pro, past = listed_lanes(kb, "BLOCK", "idx_ptr", "cnt_ptr")
    put = lambda ptr, off, v: kb.store(B.sym(ptr) + off, v, "m")
    good, rec = out["good"], out["rec"]
    body = [
        put("c0_ptr", o, x["cost"]),
        put("ec_ptr", o, ops.where(out["valid"], out["new_cost"], x["cost"])),
        put("st_ptr", o, ops.where(good, out["new_cost"], x["cost"])),
        *(
            put(
                "st_ptr",
                i * L + o,
                ops.where(out["active"], 1.0, 0.0)
                if n == "active"
                else out.get(n, x[n]),
            )
            for i, n in enumerate(TR.STATE)
            if n != "cost" and n not in TR.SNAPSHOT
        ),
        put(
            "rej_ptr",
            o,
            g.input("rej", ("lane",))
            + ops.where(ops.land(rec, ops.lnot(good)), 1.0, 0.0),
        ),
        put("mu_ptr", o, ops.div(1.0, out["radius"])),
        *(
            put(k, o, v)
            for k, v in zip(outs[5:], (good, rec, out["valid"], out["act"], was_active))
        ),
    ]
    return kb.kernel(
        [
            past,
            kb.prologue(pro),
            kb.section("lane_decision", body),
        ],
        contract=B.Contract(outs, ("BLOCK",)),
        hoist_ops=(),
        hoist_uniform=False,
        do_not_specialize=("L",),
    )


def _lower_commit():
    from dsolve.compiler.kernel import build as B

    vocab = [(n, None, None) for n in ("good_ptr", "src_ptr", "dst_ptr", "L")] + [
        ("BLOCK", "constexpr", _BLOCK)
    ]
    kb = B.KernelBuilder("_tr_lane_commit", vocab, {}, types=B.declare(_TYPES))
    o, L = B.sym("o"), B.sym("L")
    pro = [
        B.Def("o", B.program_id(0) * B.sym("BLOCK") + B.arange(0, B.sym("BLOCK"))),
        B.Def("m", (o < L) & B.ne(B.load(B.sym("good_ptr") + o, o < L, 0), 0)),
    ]
    body = [
        kb.layout(
            B.Put(
                B.sym("dst_ptr") + o,
                B.load(B.sym("src_ptr") + o, B.sym("m"), 0.0),
                B.sym("m"),
            )
        )
    ]
    return kb.kernel(
        [kb.prologue(pro), kb.section("lane_commit", body)],
        contract=B.Contract(("dst_ptr",), ("BLOCK",)),
        hoist_ops=(),
        hoist_uniform=False,
        do_not_specialize=("L",),
    )


def _lower_list(place: bool):
    """The lane list (`LaneCarrier.relist`): a lane is on where it is active (its
    state's `active` row, `live_ptr`) or was active at the last decision (pa). `place`
    False: each program's count of its `_LIST` lanes at cnt[program]; True: its lanes
    on, in lane order, from its first slot (the counts' running sum `ends` less its own
    count), 32 at a time."""
    from dsolve.compiler.kernel import build as B

    names = ("live_ptr", "pa_ptr", "cnt_ptr") + (
        ("ends_ptr", "idx_ptr") if place else ()
    )
    kb = B.KernelBuilder(
        "_tr_lane_place" if place else "_tr_lane_count",
        [(n, None, None) for n in (*names, "L")] + [("BLOCK", "constexpr", _LIST)],
        {},
        types=B.declare(_TYPES),
    )
    o, m, pid, cnt = B.sym("o"), B.sym("m"), B.program_id(0), B.sym("cnt_ptr")
    live = B.load(B.sym("live_ptr") + o, m, 0.0)
    on = [
        B.Def("m", o < B.sym("L")),
        B.Def("on", B.ne(live, 0.0) | B.ne(B.load(B.sym("pa_ptr") + o, m, 0), 0)),
        B.Def("one", B.sym("on").to("i32")),
    ]
    first = pid * B.sym("BLOCK")
    if not place:
        pro = [B.Def("o", first + B.arange(0, B.sym("BLOCK"))), *on]
        body = [
            kb.row_sum("count", "one", axis=0),
            kb.layout(B.Put(cnt + pid, B.sym("count"))),
        ]
        blocks = [kb.prologue(pro), kb.section("lane_count", body)]
    else:
        n = B.sym("n")
        start = B.load(B.sym("ends_ptr") + pid) - B.load(cnt + pid)
        at = B.sym("idx_ptr") + n + B.sym("prefix") - 1
        body = [
            kb.layout(B.Def("prefix", B.lane_scan(B.sym("one")))),
            kb.layout(B.Put(at, o, B.sym("on"))),
            kb.row_sum("count", "one", axis=0),
            kb.layout(B.Def("n", n + B.sym("count"))),
        ]
        pre = [B.Def("o", first + B.sym("t") + B.arange(0, 32)), *on]
        blocks = [
            kb.prologue([B.Def("n", start)]),
            kb.loop("lane_place", B.Loop("t", B.sym("BLOCK"), 0, 32), body, pre=pre),
        ]
    return kb.kernel(
        blocks,
        contract=B.Contract(names[4:] if place else names[2:], ("BLOCK",)),
        hoist_ops=(),
        hoist_uniform=False,
        do_not_specialize=("L",),
    )


def lane_kernels(cache, precision=OperationPrecision(), trust=None) -> dict:
    from dsolve.compiler.kernel.cache import source_sha

    if trust is not None and precision in trust:
        return trust[precision]

    def build(disabled):
        b = get_backend()
        return b.module(
            {"kind": "lane trust region"},
            b.source(_lower_accept(precision), disabled),
            b.source(_lower_commit(), disabled),
            b.source(_lower_list(False), disabled),
            b.source(_lower_list(True), disabled),
        )

    mod = cache.module(
        "lane_trust_region",
        (
            "lane_trust_region",
            source_sha("runtime/landmark_trust_region.py", "runtime/trust_region.py"),
            precision,
        ),
        build,
    )
    result = {
        "accept": mod._tr_lane_accept,
        "commit": mod._tr_lane_commit,
        "count": mod._tr_lane_count,
        "place": mod._tr_lane_place,
    }
    if trust is not None:
        trust[precision] = result
    return result


#: what a decision reads of each lane (`LaneCarrier.take`; the candidate's cost twice
#: over, as the factors sum it: the decision halves it)
INPUTS = ("lane_g_max", "lane_model", "lane_cand_cost", "lane_step_sq", "lane_x_sq")


def state(count: int, outers: int, inputs: bool = True) -> dict:
    """The carrier's device state, {name: (dtype, shape)}, for `count` lanes and
    `outers` recorded iterations: what `LaneCarrier` allocates, and what the plan
    site's size admission counts before anything is made. `inputs` False: the stages
    hold every lane's `INPUTS` in buffers of their own (`LaneCarrier.take`)."""
    lanes = ("mu", "rejected", "c0", "ec", "gprev") + (INPUTS if inputs else ())
    return {
        "prm": ("float64", (len(TR.PARAMS),)),
        "_st0": ("float64", (len(TR.STATE) - 1,)),
        "st": ("float64", (len(TR.STATE), count)),
        **dict.fromkeys(lanes, ("float64", (count,))),
        **dict.fromkeys(("good", "rec", "valid", "act", "pa"), ("bool", (count,))),
        "any_active": ("float64", (1,)),
        "lanes": ("int32", (count,)),  # (the list, `LaneCarrier.relist`)
        **dict.fromkeys(("counts", "ends"), ("int32", (max(-(-count // _LIST), 1),))),
        "olog": ("float64", (max(int(outers), 1), 12)),
        "k": ("int64", (1,)),
    }


class LaneCarrier:
    """Per-landmark device trust-region carrier implementing `driver.py`'s `Carrier`
    interface."""

    def __init__(
        self,
        solver,
        count: int,
        device,
        *,
        outers: int = 1,
        phases: int = 1,
        cache=None,
        trust=None,
        inputs: bool = True,
        precision=OperationPrecision(),
    ):
        dev = torch.empty(0, device=device).device
        self.device, self.cuda, self.L, self.solver, self._own = (
            dev,
            dev.type == "cuda",
            int(count),
            None,
            solver,
        )
        self._inputs = inputs  # (else `take` binds the stages' buffers)
        for nm in () if inputs else INPUTS:
            setattr(self, nm, None)
        for nm, (dtype, shape) in state(self.L, outers, inputs).items():
            setattr(
                self, nm, torch.zeros(shape, dtype=getattr(torch, dtype), device=dev)
            )
        self.retune(solver)
        self.cost_view = self.st[0]
        self.mu.fill_(1.0 / self.radius0)
        self.any_active.fill_(1.0)
        self.prior_accepted = 0
        self._marks, self._gend, self._close_g, self._init_cost = {}, {}, None, 0.0
        self._k = lane_kernels(cache, precision, trust) if self.cuda else None
        if self.cuda:
            self._fl = torch.empty(RING, dtype=F64, pin_memory=True)
            self._fl_ev, self._fl_i = [torch.cuda.Event() for _ in range(RING)], 0

    def retune(self, solver) -> None:
        solver = self._own if solver == self._own else solver
        if solver == self.solver:
            return
        p, self.solver = solver.parameters(), solver
        self.max_it, self.radius0 = (
            int(solver.max_num_iterations),
            float(solver.initial_trust_region_radius),
        )
        x0 = TR.initial_state(0.0, self.radius0, self.max_it)
        self.prm.copy_(torch.tensor([float(p[n]) for n in TR.PARAMS], dtype=F64))
        self._st0.copy_(torch.tensor([float(x0[n]) for n in TR.STATE[1:]], dtype=F64))

    def start(self) -> None:
        self.st[1:].copy_(self._st0[:, None])
        self.mu.fill_(1.0 / self.radius0)
        for t, v in (
            (self.rejected, 0.0),
            (self.any_active, 1.0),
            (self.olog, 0.0),
            (self.k, 0),
        ):
            t.fill_(v)
        self.prior_accepted = 0
        self._marks, self._gend = {}, {}
        self._close_g, self._init_cost = None, float(self.st[0].sum())
        self.relist()

    def take(self, name: str, src: torch.Tensor, at: slice) -> None:
        """The decision's lane input `name` (`INPUTS`) of the lanes `at`: the stages'
        buffer itself where the carrier holds none (it then holds every lane), else
        copied into the carrier's."""
        if self._inputs:
            getattr(self, name)[at].copy_(src)
        elif at.start == 0 and at.stop == self.L == src.shape[0]:
            setattr(self, name, src)
        else:
            raise ValueError(f"{name}: lanes {at} of {self.L} and no buffer to copy to")

    @property
    def count(self) -> torch.Tensor:
        """The device count of the listed lanes (`lanes`' first `count`)."""
        return self.ends[-1:]

    def relist(self) -> None:
        """`lanes`: the lanes a decision can change (module docstring), in lane order,
        from the state as it is (after a decision, a start, a phase's entry)."""
        if not (self.L and self.cuda):
            return
        nb, k = self.ends.shape[0], self._k
        live, b = self.st[_S["active"]], get_backend()
        bufs = (live, self.pa, self.counts)
        with torch.cuda.device(self.device):
            b.launch(k["count"], (nb,), *bufs, self.L, BLOCK=_LIST, **fixed_options(4))
            torch.cumsum(self.counts, 0, dtype=torch.int32, out=self.ends)
            b.launch(
                k["place"],
                (nb,),
                *bufs,
                self.ends,
                self.lanes,
                self.L,
                BLOCK=_LIST,
                **fixed_options(4),
            )

    def accept(self, commits=()) -> None:
        if not self.L:
            self.any_active.zero_()
            return
        with torch.cuda.device(self.device):
            get_backend().launch(
                self._k["accept"],
                ((self.L + _BLOCK - 1) // _BLOCK,),
                self.st,
                self.prm,
                self.lane_g_max,
                self.lane_model,
                self.lane_cand_cost,
                self.lane_step_sq,
                self.lane_x_sq,
                self.mu,
                self.rejected,
                self.c0,
                self.ec,
                self.good,
                self.rec,
                self.valid,
                self.act,
                self.pa,
                self.L,
                self.lanes,
                self.count,
                BLOCK=_BLOCK,
                **fixed_options(4),
                enable_fp_fusion=False,
            )
            off = 0
            for src, dst in commits:
                n = dst.shape[0]
                get_backend().launch(
                    self._k["commit"],
                    ((n + _BLOCK - 1) // _BLOCK,),
                    self.good[off:],
                    src,
                    dst,
                    n,
                    BLOCK=_BLOCK,
                    **fixed_options(4),
                )
                off += n
        self.relist()
        self.any_active.copy_((self.st[_S["active"]] != 0.0).any().to(F64))

    def report(self) -> None:
        if not self.L:
            return
        cause = torch.where(
            self.act & ~self.valid,
            torch.where(torch.isfinite(self.lane_step_sq), 2.0, 3.0),
            0.0,
        ).max()
        row = torch.stack(
            (
                self.rec.any().to(F64),
                self.good.any().to(F64),
                self.valid.any().to(F64),
                self.st[0].sum(),
                self.ec.sum(),
                self.c0.sum(),
                torch.where(self.rec, self.st[_S["radius"]], -math.inf).max(),
                torch.where(self.act, self.lane_g_max, -math.inf).max(),
                torch.where(self.valid, self.lane_step_sq, 0.0).sum(),
                cause,
                torch.where(self.pa, self.lane_g_max, -math.inf).max(),
                # (each lane's change before the sum, as the reference reduces it)
                torch.where(
                    self.good.any(),
                    (self.c0 - self.st[0]).sum(),
                    (self.c0 - self.ec).sum(),
                ),
            )
        )
        self.olog.index_copy_(
            0, self.k.clamp(max=self.olog.shape[0] - 1), row.unsqueeze(0)
        )
        self.k.add_(1)

    def restart(self):
        self.prior_accepted += int(self.st[_S["accepted"]].sum())
        restart_state(self)

    def enter(self, ran: bool, widened: bool) -> None:
        if ran:
            self.st[_S["active"]].fill_(1.0)
            self.st[_S["term"]].fill_(0.0)
            self.any_active.fill_(1.0)
            self.relist()
        if widened:
            self.st[_S["radius"]].clamp_min_(1.0)
            self.st[_S["v"]].fill_(2.0)
            torch.reciprocal(self.st[_S["radius"]], out=self.mu)

    def _agg_state(self) -> dict:
        if not self.L:
            return {
                **TR.initial_state(0.0, self.radius0, self.max_it),
                "rejected": 0,
                "k": 0,
            }
        t = self.st[_S["term"]].to(torch.int64)
        term = (
            2
            if bool((t == 2).any())
            else (0 if bool((t == 0).any()) else int(torch.bincount(t).argmax()))
        )
        return {
            "cost": float(self.st[0].sum()),
            "active": bool((self.st[_S["active"]] != 0.0).any()),
            "term": term,
            "it": int(self.st[_S["it"]].max()),
            "invalid": int(self.st[_S["invalid"]].max()),
            "radius": float(self.st[_S["radius"]].max()),
            "accepted": self.prior_accepted + int(self.st[_S["accepted"]].sum()),
            "rejected": int(self.rejected.sum()),
            "k": int(self.k),
            **{c: int(self.st[_S[c]].sum()) for c in TR.COUNTERS},
        }

    def mark(self, k: int, end: bool) -> None:
        self._marks[(k, end)] = self._agg_state() | (
            {"live": self.st[_S["term"]] == 0.0} if end else {}
        )

    def amend(self, k: int) -> None:
        live = self._marks.get((k, True), {}).get("live")
        if live is not None and bool(live.any()):
            self._gend[k] = float(self.gprev[live].max())

    def closing(self) -> bool:
        return bool(self.L and (self.st[_S["term"]] == 0.0).any())

    def close(self, k: int | None, commits=()) -> None:
        # (commits: a lane's accept is never undone, `_lower_accept`)
        live = self.st[_S["term"]] == 0.0
        if bool(live.any()):
            self._close_g = float(self.lane_g_max[live].max())
            if k is not None:
                self._gend[k] = self._close_g

    def active(self) -> bool:
        return bool(self.any_active.item() != 0.0)

    def active_later(self):
        i = self._fl_i = (self._fl_i + 1) % RING
        ev = self._fl_ev[i]
        self._fl[i : i + 1].copy_(self.any_active, non_blocking=True)
        ev.record(torch.cuda.current_stream(self.device))
        return lambda: (ev.synchronize(), bool(self._fl[i] != 0.0))[1]

    def _rows_and_counts(self):
        olog = self.olog[: min(int(self.k), self.olog.shape[0])].cpu().tolist()
        rows, rec_at = [TR.initial_row(self._init_cost, self.radius0)], [0]
        for rec, good, valid, cc, ec, c0, mr, mg, sq, cause, pg, dc in olog:
            if math.isfinite(pg):
                rows[-1]["gradient_max_norm"] = pg
            if rec:
                cost = cc if good else ec
                rows.append(
                    {
                        "cost": cost,
                        "cost_change": dc,
                        "relative_decrease": math.nan,
                        "trust_region_radius": mr,
                        "gradient_max_norm": mg,
                        "step_norm": math.sqrt(max(sq, 0.0)),
                        "step_is_valid": float(bool(valid)),
                        "step_is_successful": float(bool(good)),
                        "invalid_cause": 0.0 if valid else cause,
                    }
                )
            rec_at.append(len(rows) - 1)
        if self._close_g is not None:
            rows[-1]["gradient_max_norm"] = self._close_g
        return rows, rec_at

    def _finish(self, st: dict, rows: list[dict]) -> dict:
        # (no time column: the lanes' rows are read back once, after the solve)
        return TR.summary(st, rows) | {
            "num_successful_steps": 1 + st["accepted"],
            "num_unsuccessful_steps": st["rejected"],
        }

    def summary(self) -> dict:
        rows, _ = self._rows_and_counts()
        return self._finish(self._agg_state() | {"n_rec": len(rows) - 1}, rows)

    def phases(self, ks) -> list:
        rows, rec_at = self._rows_and_counts()
        n_k, out = len(rec_at) - 1, []
        for k in ks:
            x0, x1 = self._marks[(k, False)], self._marks[(k, True)]
            s_i, e_i = rec_at[min(x0["k"], n_k)], rec_at[min(x1["k"], n_k)]
            px = {
                **x1,
                "n_rec": e_i - s_i,
                **{
                    c: x1[c] - x0[c]
                    for c in ("it", "accepted", "rejected") + TR.COUNTERS
                },
            }
            sub = [{**rows[s_i], "cost": x0["cost"]}] + [
                dict(r) for r in rows[s_i + 1 : e_i + 1]
            ]
            if k in self._gend:
                sub[-1]["gradient_max_norm"] = self._gend[k]
            out.append((self._finish(px, sub), s_i))
        return out


__all__ = ["LaneCarrier", "lane_kernels", "state"]
