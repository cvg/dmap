# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The generated class of all-held scalar-landmark problems (no reduced
system).

Covers `(Linearize,)`, `(Refresh,)`, `(Stop,)`, `(Backsub,)`, `(Retract,)` and
`(Evaluate,)` when every retained column is held. Join factors walk each landmark's
views in registers per run tile (no observation-sized index tables, no atomics,
deterministic view order); general factors run flat (direct where co-indexed with the
landmark, atomic scatter otherwise).
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from functools import reduce
from operator import add, mul

import numpy as np
import torch

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.kernel.cache import key as cache_key
from dsolve.compiler.registry import Implementation, precision
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.buffers import Lifetime, touched
from dsolve.compiler.plan.torch import against
from dsolve.compiler.plan.trace import traced
from dsolve.compiler.kernel.ir import InBind as Bind
from dsolve.errors import Refusal, Refused
from dsolve.ir import types
from dsolve.ir.inputs import run_offsets
from dsolve.ir.nodes import Data, Join, Path, native
from dsolve.ir.residual import jacobian
from dsolve.ir.segments import pieces
from dsolve.solver import lm

from . import applicable as A
from . import row_query, stages as gen_stages
from . import steps
from .choices import POINTS_DEFAULTS, Choices, Form, OperationPrecision, points_choices
from .compiled import Kernels
from .elimination import own_rows, point_pivot
from .kernels import MEMBER, BoundQuery, Gen, gathered, row_abi, bind_grid

NAME, VERSION, BLOCK = "points1", "1", 128
COVERS = (
    (N.Linearize,),
    (N.Refresh,),
    (N.Stop,),
    (N.Backsub,),
    (N.Retract,),
    (N.Evaluate,),
)
UNORDERED = ((N.Linearize,), (N.Evaluate,))
_total = lambda xs: reduce(add, xs)
_cdiv = lambda n, b=BLOCK: (n + b - 1) // b
_refuse = lambda a, w, c: (_ for _ in ()).throw(
    Refused([Refusal("not_built", NAME, a, w, c)])
)


def accepts(nodes) -> str | None:
    (n,) = nodes
    if isinstance(n, N.Linearize) and (
        n.eliminate is None
        or n.stages
        or types.tangent(n.eliminate.type) != 1
        or any(b is not None for b in (*n.rows, *n.direct))
    ):
        return "requires an all-held scalar elimination without row-form stages"
    if isinstance(n, N.Refresh) and not isinstance(n.out.buffer.port, N.Hoisted):
        return "only hoisted refreshes"
    if isinstance(n, N.Stop) and (
        n.raw is not None
        or n.masks
        or n.stages
        or not n.pivots
        or any(types.tangent(p.port.field.type) != 1 for p in n.pivots)
    ):
        return "requires an all-held scalar stop"
    if isinstance(n, N.Backsub) and (
        n.rows
        or n.step is not None
        or n.stages
        or types.tangent(n.pivots.port.field.type) != 1
    ):
        return "requires a scalar all-held backsub with no reduced step"
    if isinstance(n, N.Retract) and (
        n.mask is not None or n.stages or types.tangent(n.field.type) != 1
    ):
        return "requires an unmasked scalar retraction"
    if not isinstance(
        n, (N.Linearize, N.Refresh, N.Stop, N.Backsub, N.Retract, N.Evaluate)
    ):
        return f"unsupported node {type(n).__name__}"
    return None


def _eliminates(want) -> str | None:
    return want.region.lanes()  # (the proof the lowering and the admission read)


def _region(plan, node):
    """(the index, the region) of the phase whose nodes hold `node`."""
    for k, r in enumerate(plan.graph.regions):
        if any(
            n is node for ns in (*r.at.values(), r.entry, r.search) for n in N.flat(ns)
        ):
            return k, r
    _refuse(type(node).__name__, "node not found in any phase region", "run on torch")


def _join_spec(f, e, stored):
    j = f.space
    if not isinstance(j, Join) or len(j.on) != 1:
        return None
    t, (_ek, ok) = traced(f), j.on[0]
    mine = next((i for i, x in enumerate(t.ins) if x.at.field is e), None)
    if (
        mine is None
        or t.ins[mine].at.path.maps != (j.right,)
        or len(ok.maps) != 1
        or ok.maps[0].of
    ):
        return None
    kp = (j.right, *ok.maps)
    kinds = [
        "obs"
        if not m
        else "owner"
        if m == (j.right,)
        else "run"
        if m[: len(kp)] == kp
        else "ownermap"
        if m[0] is j.right
        else "edge"
        if m[0] is j.left
        else None
        for m in (x.at.path.maps for x in t.ins)
    ]
    hkinds = [
        "owner"
        if h.path.maps == (j.right,)
        else "edge"
        if h.path.maps == (j.left,)
        else None
        for h in stored
    ]
    return (
        None
        if (None in kinds or None in hkinds)
        else (mine, tuple(kinds), tuple(hkinds))
    )


def _bind_factor_expr(
    z, f, t, mine, at_info, stored, stored_info, evaluate, narrow=(), statistics=None
):
    rep = {s.id: t.valid.g.const(0.0) for x in t.ins for s in x.step or ()}
    tag = {("lane",): "", ("view",): "_v", MEMBER: "_m"}
    named = lambda i, s: s.val.replace(".", "_") + tag[at_info[i][1]]
    for i, x in enumerate(t.ins):
        for s in x.value:
            rep[s.id] = z.g.input(named(i, s), at_info[i][1])
            if i in narrow or native(
                x.at.field
            ):  # (held float32, `PointsSetup.narrowed`: read in f64)
                rep[s.id] = ex.cast(rep[s.id], "f64")
    for h_i, (read, (idx, level, mask)) in enumerate(zip(stored, stored_info)):
        nodes = read.buffer.port.nodes
        for j, node in enumerate(nodes):
            rep[node.id] = z.read(
                f"h{h_i}_{j}" + tag[level],
                f"H{h_i}",
                idx * len(nodes) + j,
                mask,
                level=level,
            )
    raw = [*t.rows, t.valid, t.weight] + (
        [] if evaluate else [row[0] for row in jacobian(t, mine)]
    )
    roots = ex.strip_implicit(ex.replace(raw, rep))
    live = {e.val for e in ex.toposort(roots) if e.op == "in"} | {
        named(i, t.ins[i].value[0]) for i, _, _ in t.terms
    }
    z.kb.bind(
        {
            named(i, s): gathered(z, x, i, c, f"V{i}", at_info[i][0], at_info[i][2])
            for i, x in enumerate(t.ins)
            for c, s in enumerate(x.value)
            if not stored or named(i, s) in live
        }
    )
    nr = len(t.rows)
    r, valid, weight = roots[:nr], roots[nr], roots[nr + 1]
    for i, coeff, power in t.terms:
        v, ap = rep[t.ins[i].value[0].id], abs(power)
        p = (
            reduce(mul, [v] * int(ap), z.g.const(1.0))
            if int(ap) == ap
            else ex.exp(ap * ex.log(v))
        )
        weight = weight * z.g.const(coeff) * (1.0 / p if power < 0 else p)
    pos, act = ex.gt(weight, 0.0), ex.land(valid, ex.gt(weight, 0.0))
    r_act = [ex.where(act, x, 0.0) for x in r]
    base, weight = weight, ex.maximum(weight, 0.0)
    loss = z.loss(f)
    rho = loss.evaluate(_total(x * x for x in r_act), valid)
    cost = weight * ex.where(pos, rho[0], 0.0)
    if evaluate:
        return BoundQuery(valid, act, rho, cost, None, r, base), None, None
    J, W = (
        [[ex.where(act, roots[nr + 2 + row], 0.0)] for row in range(nr)],
        ex.where(act, weight * rho[1], 0.0),
    )
    raw, irls = (r_act, J), W
    if loss.rule == "corrector" and loss.curved:
        r_act, J, W = *loss.correct(r_act, J, act, weight), ex.where(act, 1.0, 0.0)
    if statistics is not None:  # (`plan.torch.statistics`' terms, its order)
        sums = [_total((W * row[0]) * row[0] for row in J)]
        if statistics:  # (the factor observes the landmark)
            on = ex.where(act, weight, 0.0)
            sums += [on * _total(row[0] * row[0] for row in raw[1])]
            sums += [irls * _total(x * x for x in raw[0]), irls, on]
            sums.append(ex.where(act, 1.0, 0.0))
        return cost, sums, None
    return (
        cost,
        _total((W * row[0]) * row[0] for row in J),
        _total((W * row[0]) * rv for row, rv in zip(J, r_act)),
    )


def _factor_ir(
    f,
    mode,
    meta,
    mine,
    stored,
    evaluate=False,
    costed=True,
    listed=False,
    narrow=(),
    precision=OperationPrecision(),
    statistics=None,
):
    """A factor's kernel: its cost (`evaluate`), else h, g and (`costed`) the cost.
    `statistics` (not None): the landmark statistics of its rows instead, added at
    the lane into Stat ((6, L) fp64, `plan.torch.STATISTICS`' order), True where the
    factor observes the landmark (the six), False its curvature alone.
    `listed`: over the lanes of a lane list (`Gen.lanes`), a join's by its runs
    (`RunOf` a lane's, `RunInfo` its first lane, first member and edge, and width),
    its members walked to the widest run's width `NV`, each past its own width
    masked (`mk`) and its terms taken as 0.
    `narrow`: the inputs held in float32 (`PointsSetup.narrowed`), cast to f64 where
    they are loaded."""
    t, role, tag = (
        traced(f),
        "eval" if evaluate else "lin" if costed else "lin_hg",
        re.sub(r"\W+", "_", f.label or "f") + ("_listed" if listed else ""),
    )
    role = role if statistics is None else "stat"
    params = {f"V{i}": "*f32" if i in narrow else "*f64" for i in range(len(t.ins))}
    params |= {"Own": "*f64", "LaneCost": "*f64"} if statistics is None else {}
    params |= {"N": "i32"} | (
        {} if statistics is None else {"Stat": "*f64", "L": "i32"}
    )
    consts, at_info, stored_info = ("B", *row_abi(params, t.ins)), [], []
    if mode == "join":
        kinds, hkinds = meta
        params |= {
            f"I{i}": "*i64"
            for i, k in enumerate(kinds)
            if k in ("run", "ownermap", "edge")
        } | {"Tile": "*i64"}
        params |= {f"H{i}": "*f64" for i in range(len(hkinds))} | (
            {"EdgeRow": "*i64"} if "edge" in hkinds else {}
        )
        if listed:
            params |= {"RunOf": "*i32", "RunInfo": "*i64", "NV": "i32"} | steps.LISTED
        z = Gen(f"gen_pts_join_{role}_{tag}", params, consts, inputs=t.ins)
        z.g, tile = t.valid.g, K.sym("Tile") + K.program_id(0) * 6
        run, k, mr = K.sym("RunInfo") + K.sym("ro") * 4, K.sym("k"), K.sym("mr")
        if listed:
            z.lanes(True)
        z.pre += (
            [
                K.Def("lane", K.sym("o")),
                K.Def("ro", K.load(K.sym("RunOf") + K.sym("lane"), K.sym("m"), -1)),
                K.Def("mr", K.sym("m") & (K.sym("ro") >= 0)),
                *(
                    K.Def(nm, K.load(run + i, mr, 0))
                    for i, nm in enumerate(
                        ("lm_start", "obs_start", "edge_start", "n_views")
                    )
                ),
                K.Def("run_id", K.sym("ro")),
            ]
            if listed
            else [
                *(
                    K.Def(nm, K.load(tile + i))
                    for i, nm in enumerate(
                        (
                            "lm_start",
                            "obs_start",
                            "edge_start",
                            "n_lanes",
                            "n_views",
                            "run_id",
                        )
                    )
                ),
                K.Def("l", K.arange(0, K.sym("B"))),
                K.Def("m", K.sym("l") < K.sym("n_lanes")),
                K.Def("lane", K.sym("lm_start") + K.sym("l")),
            ]
        )
        loop_pre = [
            K.Def("o", K.sym("obs_start") + K.sym("l") * K.sym("n_views") + K.sym("k"))
        ]
        ob, mk, me = "o", "m", ()  # (a member's index and mask, an edge's mask)
        if listed:
            ob, mk, me = "ob", "mk", (K.sym("mk"), 0)
            l, nv = K.sym("lane") - K.sym("lm_start"), K.sym("n_views")
            loop_pre = [
                K.Def("mk", mr & (k < nv)),
                K.Def("ob", K.sym("obs_start") + l * nv + k),
            ]
        for i, kind in enumerate(kinds):
            if kind in ("obs", "owner"):
                at_info.append(
                    (
                        K.sym(ob if kind == "obs" else "lane"),
                        MEMBER if kind == "obs" else ("lane",),
                        mk if kind == "obs" else "m",
                    )
                )
            elif kind in ("run", "ownermap"):
                idx_e = K.sym("run_id") if kind == "run" else K.sym("lane")
                m_args = ("m", 0) if kind == "ownermap" else ()
                m_args = ("mr", 0) if listed and kind == "run" else m_args
                z.pre.append(K.Def(f"ix{i}", K.load(K.sym(f"I{i}") + idx_e, *m_args)))
                at_info.append(
                    (K.sym(f"ix{i}"), ("lane",), "m" if kind == "ownermap" else None)
                )
            else:
                loop_pre.append(
                    K.Def(
                        f"ix{i}",
                        K.load(K.sym(f"I{i}") + K.sym("edge_start") + K.sym("k"), *me),
                    )
                )
                at_info.append((K.sym(f"ix{i}"), ("view",), mk if listed else None))
        for h_i, hk in enumerate(hkinds):
            if hk == "owner":
                stored_info.append((K.sym("lane"), ("lane",), "m"))
            else:
                loop_pre.append(
                    K.Def(
                        f"hix{h_i}",
                        K.load(
                            K.sym("EdgeRow") + K.sym("edge_start") + K.sym("k"), *me
                        ),
                    )
                )
                stored_info.append(
                    (K.sym(f"hix{h_i}"), ("view",), mk if listed else None)
                )
        lane, lane_ident = K.sym("lane"), False
    else:
        ident, lane_ident = meta
        params |= {f"I{i}": "*i64" for i, id_ in enumerate(ident) if not id_} | (
            {} if lane_ident else {"Lane": "*i64"}
        )
        params |= {f"H{i}": "*f64" for i in range(len(stored))} | {
            f"HI{i}": "*i64" for i in range(len(stored))
        }
        params |= steps.LISTED if listed else {}  # (a lane's own rows alone)
        z = Gen(f"gen_pts_flat_{role}_{tag}", params, consts, inputs=t.ins)
        z.g = t.valid.g
        z.lanes(listed)
        o = K.sym("o")
        for i, id_ in enumerate(ident):
            if not id_:
                z.pre.append(K.Def(f"ix{i}", K.load(K.sym(f"I{i}") + o, K.sym("m"), 0)))
            at_info.append((o if id_ else K.sym(f"ix{i}"), ("lane",), "m"))
        for h_i in range(len(stored)):
            z.pre.append(
                K.Def(f"hix{h_i}", K.load(K.sym(f"HI{h_i}") + o, K.sym("m"), 0))
            )
            stored_info.append((K.sym(f"hix{h_i}"), ("lane",), "m"))
        if not lane_ident:
            z.pre.append(K.Def("lane", K.load(K.sym("Lane") + o, K.sym("m"), 0)))
        lane = o if lane_ident else K.sym("lane")
    cost, h_term, g_term = _bind_factor_expr(
        z, f, t, mine, at_info, stored, stored_info, evaluate, narrow, statistics
    )
    targets = (
        [(f"st{j}", v, "Stat", lane + K.sym("L") * j) for j, v in enumerate(h_term)]
        if statistics is not None
        else [("sc", cost.cost, "LaneCost", lane)]
        if evaluate
        else [
            ("sh", h_term, "Own", lane * 2),
            ("sg", g_term, "Own", lane * 2 + 1),
        ]
        + ([("sc", cost, "LaneCost", lane)] if costed else [])
    )
    values = precision.expressions([v for _, v, _, _ in targets])
    targets = [(nm, v, ptr, off) for (nm, _, ptr, off), v in zip(targets, values)]
    partial = lambda v: ex.cast(v, "f32") if precision.partial == "f32" else v
    summed = lambda a, b: partial(a) + partial(b)
    if mode == "join":
        accs = [(z.acc(nm, precision.partial), ptr, off) for nm, _, ptr, off in targets]
        if listed:  # (a member past its lane's width adds 0)
            z.kb.bind({"mk": Bind.var("mk")})
            on = z.g.input("mk", MEMBER)
            targets = [(nm, ex.where(on, v, 0.0), *at) for nm, v, *at in targets]
        bound = "NV" if listed else "n_views"
        z.walk(
            loop_pre,
            {nm: partial(val) for nm, val, _, _ in targets},
            bound,
        )
        for idx, (acc, ptr, off) in enumerate(accs):
            z.kb.bind(
                {
                    f"prev_{idx}": replace(
                        Bind.load(K.sym(ptr) + off, "m", 0.0), late=True
                    )
                }
            )
            z.put(ptr, off, summed(z.g.input(f"prev_{idx}", ("lane",)), acc))
    else:
        for idx, (_, val, ptr, off) in enumerate(targets):
            z.put(
                ptr,
                off,
                summed(z.read(f"prev_{idx}", ptr, off), val) if lane_ident else val,
                atomic=not lane_ident,
            )
    return z.finish()


def _damp_pivot_ir(
    solver,
    landmark: bool,
    per_lane_mu: bool,
    listed=False,
    precision=OperationPrecision(),
):
    """A lane's damped pivot [h + D | g | D] and its verdict, the Schur classes' own
    (`elimination.point_pivot`): its inverse is the backsub's. `listed`: over the
    lanes of a lane list (`Gen.lanes`)."""
    z = Gen(
        ("gen_pts_damp_lane" if per_lane_mu else "gen_pts_damp")
        + ("_listed" if listed else ""),
        {
            "Own": "*f64",
            "Scale": "*f64",
            "Mu": "*f64",
            "P": "*f64",
            "OK": "*f64",
            "N": "i32",
            "First": "i32",
        }
        | (steps.LISTED if listed else {}),
        ("B",),
        precision,
    )
    z.lanes(listed)
    o = K.sym("o")
    z.pre.append(K.Def("TAKE", K.ne(K.sym("First"), 0)))
    at = dict(store_inverse=False, mu_at=o if per_lane_mu else None)
    form = Form(solve="inverse")
    point_pivot(
        z, o, own_rows(z, o, 1), solver, landmark, form, False, False, "f64", **at
    )
    return z.finish()


def _backsub_ir(listed=False, precision=OperationPrecision()):
    z = Gen(
        "gen_pts_backsub" + ("_listed" if listed else ""),
        {"Pivots": "*f64", "Solved": "*f64", "DL": "*f64", "Model": "*f64", "N": "i32"}
        | (steps.LISTED if listed else {}),
        ("B",),
        precision,
    )
    z.lanes(listed)
    o = K.sym("o")
    hd, g, d = (
        z.read(nm, "Pivots", o * 3 + j) for j, nm in enumerate(("hd", "g", "d"))
    )
    inv = 1.0 / (hd + lm.SCALAR_REG)
    dl = -(inv * g) * z.read("solved", "Solved", K.const(0), None)
    z.put("DL", o, dl)
    z.put("Model", o, 0.5 * ((g * inv) * g + (d * dl) * dl))
    return z.finish()


class PointsSetup:
    def __init__(
        self,
        owner: str,
        kernels: Kernels,
        buffers,
        env,
        region,
        phase,
        choices=Choices(),
        why=None,
    ):
        # (`why`: the reason its record is not the default rule's, `points_choices`)
        self.choices, self.why = choices, why
        self.accept_precision = choices.operation("accept")
        self.owner, self.kernels, self.buffers, self.env, self.phase = (
            owner,
            kernels,
            buffers,
            env,
            phase,
        )
        flat = (n for ns in region.at.values() for n in N.flat(ns))
        self.lanes = {n.eliminate for n in flat if isinstance(n, N.Linearize)}
        self.per_lane = env.solver.scope == "landmark"
        # (one landmark per lane: an outer's stages run over the carrier's lane list,
        # `LaneCarrier.lanes`, the merit's over every lane)
        self.listed = self.per_lane and len(self.lanes) == 1
        self.pivots, self.eval_plans, self.refreshes = {}, {}, {}
        # (the data inputs held in their supplied float32, `narrowed`, and their writer)
        self.narrow, self.writer = {}, Narrow({})
        self.stops, self.backsubs, self.retracts, self.lane_order = {}, {}, {}, []

    def __capture_children__(self) -> dict:
        out = {
            f"r{i}": tables for i, (_, tables, *_) in enumerate(self.refreshes.values())
        }
        out["narrow"] = list(self.narrow.values())
        for i, f in enumerate(self.lane_order):
            st = self.pivots[f]
            keys = ("own", "own_cand", "lcost", "model", "inc", "xsq", "ssq", "ok")
            out[f"p{i}"] = {k: st[k] for k in keys if k in st} | {
                f"f{j}": fp["tables"] for j, fp in enumerate(st["factors"].values())
            }
        return out

    def _pivot_state(self, field, label):
        if field not in self.pivots:
            n, b, tag = (
                self.env.size(field.space),
                self.buffers,
                field.label or f"lm{len(self.pivots)}",
            )
            specs = (
                ("own", (n, 2), Lifetime.STEP),
                ("lcost", (n,), Lifetime.OUTER),
                ("model", (n,), Lifetime.OUTER),
                ("inc", (n,), Lifetime.STEP),
                ("xsq", (n,), Lifetime.OUTER),
                ("ssq", (n,), Lifetime.OUTER),
                ("ok", (n,), Lifetime.STEP),
            )
            # (per lane: a candidate's h and g, made at its evaluation, `fused`)
            specs += (("own_cand", (n, 2), Lifetime.PHASE),) if self.per_lane else ()
            st = {
                nm: b.own(
                    self.owner, f"{tag}_{nm}", "float64", shp, lt, (label,), (label,)
                )
                for nm, shp, lt in specs
            }
            self.pivots[field] = st | {"n": n, "factors": {}, "damp": None}
            self.lane_order.append(field)
        return self.pivots[field]

    def _memo(self, node, label, rid, kernel, words):
        """The memo of `node`'s output buffer (`stages.Memo`, its `kernel`), its state
        registered: made at the first Refresh writing it, shared by the others."""
        dtype = self.buffers.specs[node.out.buffer].dtype

        def made():
            own = lambda name, size: self.buffers.own(
                self.owner,
                f"ref_{name}_{rid}",
                "int32",
                (size,),
                Lifetime.PHASE,
                (label,),
                (label,),
            )
            return gen_stages.Memo(kernel, own("skip", 1), own("last", words))

        return self.env.once(("refresh memo", node.out.buffer, dtype), made)

    def _built(self, kind: str, make, *args, **kw):
        """`make(*args, **kw)`'s kernel, found by the form of that call, the builder
        and its arguments (`Kernels.built`, the generator's own key: a factor by its
        residual's expressions, a field by its chart)."""
        operation = {"inverse": "pivot", "evaluate": "merit", "statistics": "linearize"}
        precision = self.choices.operation(
            operation[kind] if kind in operation else kind
        )
        kw = kw | {"precision": precision}
        call = (make, args, sorted(kw.items()))
        if self.kernels is None:  # (a setup that sizes its run alone)
            return None
        return self.kernels.built(
            kind, call, lambda: self.kernels.compile(kind, make(*args, **kw))
        )

    def fused(self, e) -> bool:
        """Per lane, the candidate's evaluation linearizes each factor of lane `e`'s
        linearization (`PointsWork`): the step that accepts the candidate takes its h
        and g, the one that rejects it keeps its own, and no outer relinearizes."""
        st = self.pivots[e]
        if "fused" not in st:
            ev = {
                id(fp)
                for plans in self.eval_plans.values()
                for x, fp, *_ in plans
                if x is e
            }
            st["fused"] = self.per_lane and ev == {id(fp) for fp in st["lin_plans"]}
        return st["fused"]

    def _factor_kernel(
        self, kind: str, fp: dict, evaluate: bool, cost: bool = True, listed=False
    ):
        at = (fp["f"], fp["mode"], fp["meta"], fp["mine"], fp["stored"], evaluate)
        kw = ({} if cost else {"costed": False}) | ({"listed": True} if listed else {})
        if kind == "statistics":  # (`cost`: whether the factor observes the landmark)
            kw = {"statistics": cost}  # (its kind's options are linearize's)
        kw |= {"narrow": fp["narrow"]} if fp["narrow"] else {}
        return self._built(kind, _factor_ir, *at, **kw)

    def _runs_of(self, e, runs, at, o: int, label) -> dict:
        """A join's runs by lane, as its tiles lay them (`_build_factor`): `RunOf`
        each lane's run (-1: in none), `RunInfo` each run's first lane, first member,
        first edge (`at`: the runs' `run_offsets`, the tiles') and width (a run of
        width 0 has no member), named by the factor's ordinal `o` in the setup."""
        starts, lengths, _, widths = runs
        info = np.stack((starts, *at, widths)).T.astype(np.int64)
        n = self.pivots[e]["n"]
        if (starts == np.cumsum(lengths) - lengths).all():  # (runs end to end)
            ids = np.append(np.arange(len(starts)), -1)
            of = pieces(np.append(lengths, n - lengths.sum()), ids)  # (a form)
        else:
            of = np.full(n, -1, np.int32)
            for r, (lo, k) in enumerate(zip(starts.tolist(), lengths.tolist())):
                of[lo : lo + k] = r
        tab = lambda nm, arr, dtype: self.buffers.table(
            self.owner, nm, arr, Lifetime.PREPARED, (label,), dtype=dtype, share=True
        )
        return {
            "RunOf": tab(f"runof#{o}", of, "int32"),
            "RunInfo": tab(f"runinfo#{o}", info.reshape(-1), "int64"),
        }

    def narrowed(self, b, label) -> bool:
        """Whether the class holds the data input `b` in float32, the dtype its schema
        declares (the class key's: a recipe's, its rows' own; an unspecified one is
        held wide, whatever a scene's rows are), for the factor kernels to cast where
        they load it (exact: the plan site's f64 rows are that cast). Held in a buffer
        of the class that its writer (`Narrow`) fills where the input is loaded, the
        plan site's f64 buffer is released."""
        if b not in self.narrow:
            f = b.port.field
            if not isinstance(b.port, N.DataRows) or not isinstance(f, Data):
                return False
            if f.schema.dtype != "float32" or native(f):
                return False
            shape = self.buffers.specs[b].shape
            self.narrow[b] = self.buffers.own(
                self.owner,
                f"in#{len(self.narrow)}",
                "float32",
                shape,
                Lifetime.PREPARED,
                (label,),
                (label,),
            )
            self.writer.held[b] = self.narrow[b]
        return True

    def _build_factor(
        self, f, gathers, stored, e, label, *, need_lin: bool, need_eval: bool
    ):
        st = self._pivot_state(e, label)
        if (fp := st["factors"].get((f, stored))) is None:
            t, memo, checked = traced(f), self.env.proof_memo(), self.env.checked_inputs
            strides = {
                f"S{i}": math.prod(g.buffer.block) for i, g in enumerate(gathers)
            }
            for i, g in enumerate(gathers):
                bind_grid(strides, i, g)
            # (each factor's tables named by its ordinal in the setup, whatever its
            # label: equal contents shared by `Buffers.table`)
            o = sum(len(p["factors"]) for p in self.pivots.values())
            tab = lambda nm, arr: self.buffers.table(
                self.owner, f"{nm}#{o}", arr, Lifetime.PREPARED, (label,), share=True
            )
            if (js := _join_spec(f, e, stored)) is not None:
                mine, kinds, hkinds = js
                j = f.space
                if (runs := checked.join_runs(j, memo, every=True)) is None:
                    why = "its join's rows are not runs of one owner key"
                    _refuse(f.label, why, "use another implementation")
                starts, lengths, edges, widths = runs
                at, tiles_rows = run_offsets(runs), []  # (each run's first row, edge)
                for r_i, (sr, lr, wr, ob, ed) in enumerate(
                    zip(*(x.tolist() for x in (starts, lengths, widths, *at)))
                ):
                    if wr > 0:
                        for q in range(0, lr, BLOCK):
                            tiles_rows.append(
                                (sr + q, ob + q * wr, ed, min(BLOCK, lr - q), wr, r_i)
                            )
                t_arr = (
                    np.asarray(tiles_rows, np.int64)
                    if tiles_rows
                    else np.zeros((0, 6), np.int64)
                )
                e_all = np.concatenate([*edges, widths[:0]], dtype=np.int64)
                tables = {"Tile": tab("tile", t_arr)}
                if self.listed:  # (a lane's run, `_factor_ir`'s `listed`)
                    tables |= self._runs_of(e, runs, at, o, label)
                if "edge" in hkinds:
                    tables["EdgeRow"] = tab("erow", e_all)
                for i, (x, kind) in enumerate(zip(t.ins, kinds)):
                    if kind in ("run", "ownermap"):
                        v = checked.resolve(Path(j.b, x.at.path.maps[1:]))
                        tables[f"I{i}"] = tab(
                            f"{kind[0]}idx{i}",
                            v
                            if kind == "ownermap"
                            else (v[starts] if len(starts) else v[:0]),
                        )
                    elif kind == "edge":
                        v = checked.resolve(Path(j.a, x.at.path.maps[1:]))
                        tables[f"I{i}"] = tab(
                            f"eidx{i}", v[e_all] if len(e_all) else e_all
                        )
                mode, meta, n = "join", (kinds, hkinds), len(tiles_rows)
            else:
                mine = next(i for i, x in enumerate(t.ins) if x.at.field is e)
                ident = tuple(not x.at.path.maps for x in t.ins)
                lane_ident = ident[mine] and f.space is e.space
                tables = {
                    f"I{i}": tab(f"fidx{i}", checked.resolve(x.at.path))
                    for i, (x, id_) in enumerate(zip(t.ins, ident))
                    if not id_
                } | {
                    f"HI{i}": tab(f"fhidx{i}", checked.resolve(h.path))
                    for i, h in enumerate(stored)
                }
                if not lane_ident:
                    tables["Lane"] = tab("lane", checked.resolve(t.ins[mine].at.path))
                mode, meta, n = "flat", (ident, lane_ident), self.env.size(f.space)
            fp = {
                "f": f,
                "narrow": tuple(
                    i for i, g in enumerate(gathers) if self.narrowed(g.buffer, label)
                ),
                "gathers": gathers,
                "stored": stored,
                "mode": mode,
                "meta": meta,
                "mine": mine,
                "n": n,
                "tables": tables,
                "strides": strides,
                "klin": None,
                "klin_hg": None,
                "klin_listed": None,
                "nv": int(runs[3].max(initial=0)) if mode == "join" else 0,
                "keval": None,
            }
            st["factors"][(f, stored)] = fp
        if (need_lin or need_eval and self.per_lane) and fp["klin"] is None:
            fp["klin"] = self._factor_kernel("linearize", fp, False)
        if need_lin and not self.per_lane and fp["klin_hg"] is None:
            # (an outer's linearization: its cost is dead, `committed_cost_live`)
            fp["klin_hg"] = self._factor_kernel("linearize", fp, False, False)
        # (a listed outer's evaluation: a join's lanes, a flat factor's one row a lane)
        listable = fp["mode"] == "join" or fp["meta"][1]
        if need_eval and self.listed and listable and fp["klin_listed"] is None:
            fp["klin_listed"] = self._factor_kernel("linearize", fp, False, listed=True)
        if need_eval and not self.per_lane and fp["keval"] is None:
            fp["keval"] = self._factor_kernel("evaluate", fp, True)
        return fp

    def _chart_kernel(self, kind: str, fn, field, label, listed=False):
        self._pivot_state(field, label)
        if self.kernels is None:  # (a setup that sizes: no bound on the device)
            return None, None
        box = self.env.box(field)  # (the launch's prepare: its bounds uploaded)
        bs = (
            (None, None)
            if box is None
            else tuple(None if v is None else tuple(v.shape) for v in box)
        )
        name = f"gen_pts_{kind}_{field.type.kind}" + ("_listed" if listed else "")
        kw = {"comps": None, "bounds": bs} | ({"listed": True} if listed else {})
        return self._built(kind, fn, field, name, **kw), box

    def prepare(self, node, label):
        if isinstance(node, N.Linearize):
            e, tr = node.eliminate, self.env.solver
            st = self._pivot_state(e, label)
            st["lin_plans"] = [
                self._build_factor(f, gs, hs, e, label, need_lin=True, need_eval=False)
                for f, gs, hs in zip(node.factors, node.gathers, node.stored)
            ]
            is_lm = e in self.env.damped
            if st["damp"] is None:
                st["damp"] = self._built(
                    "inverse", _damp_pivot_ir, tr, is_lm, self.per_lane
                )
                st["damp_listed"] = self.listed and self._built(
                    "inverse", _damp_pivot_ir, tr, is_lm, self.per_lane, listed=True
                )
        elif isinstance(node, N.Refresh):
            port, memo, rid = (
                node.out.buffer.port,
                self.env.proof_memo(),
                len(self.refreshes),
            )
            live = {e.val for e in ex.toposort(list(port.nodes)) if e.op == "in"}
            active = tuple(
                i
                for i, x in enumerate(traced(port.factor).ins)
                if any(s.val in live for s in x.value)
            )
            dest, first = self.env.checked_inputs.representatives(
                node.out.path, memo, forms=True
            )
            tab = lambda nm, arr: self.buffers.table(
                self.owner, nm, arr, Lifetime.PREPARED, (label,), share=True
            )
            take = self.env.checked_inputs.take
            tables = {"Dest": tab(f"ref_dest_{rid}", dest)} | {
                f"I{i}": tab(f"ref_i{i}_{rid}", take(node.gathers[i].path, first, memo))
                for i in active
            }
            strides = {f"S{i}": math.prod(node.gathers[i].buffer.block) for i in active}
            n_rows = len(dest)  # (a form's rows by its runs: no table written)
            # (the memo: the inputs but the data rows, compared before the rows run)
            same = gen_stages.compared(node.gathers, active, N.DataRows)
            specs = [self.buffers.specs[node.gathers[i].buffer] for i in same]
            life = self.buffers.specs[node.out.buffer].lifetime
            words = sum(map(gen_stages.words, specs))
            k = self._built("refresh", gen_stages.refresh_ir, port, active)
            if memo := gen_stages.memoized(life, specs):  # (built at every size)
                guarded = self._built(
                    "refresh", gen_stages.refresh_ir, port, active, memo=True
                )
                kernel = self._built("refresh", gen_stages.memo_ir, len(same))
                launched = gen_stages.compares(words, n_rows)  # (else main's kernel)
                k = guarded if launched else k
                # (one a buffer: every Refresh writing it, registered, made at every
                # size, launched where the Refresh compares)
                memo = self._memo(node, label, rid, kernel, words), same
                # (a setup that sizes its run alone builds no kernel: `_built`)
                text = None if self.kernels is None else k.text
                tabs = tuple(tables[n] for n in sorted(tables))
                memo[0].admit((node.out.buffer, *tabs, text, *same))
                memo = memo if launched else False
            self.refreshes[node] = (k, tables, active, strides, n_rows, memo)
        elif isinstance(node, N.Stop):
            stop = lambda f, listed=False: self._chart_kernel(
                "stop", steps.stopping, f, label, listed
            )
            self.stops[node] = [
                (
                    pb.port.field,
                    pb,
                    vb,
                    *stop(pb.port.field),
                    self.listed and stop(pb.port.field, True)[0],
                )
                for vb, pb in zip(node.values, node.pivots)
            ]
        elif isinstance(node, N.Backsub):
            e = node.pivots.port.field
            self._pivot_state(e, label)
            # (an outer's alone: over the lane list where there is one)
            at = {"listed": True} if self.listed else {}
            self.backsubs[node] = (e, self._built("backsub", _backsub_ir, **at))
        elif isinstance(node, N.Retract):
            self.retracts[node] = (
                node.field,
                *self._chart_kernel(
                    "retract", steps.retraction, node.field, label, self.listed
                ),
            )
        elif isinstance(node, N.Evaluate):  # (each factor reads a lane: `lanes`)
            self.eval_plans[node] = [
                (
                    e,
                    self._build_factor(
                        f, gs, hs, e, label, need_lin=False, need_eval=True
                    ),
                    gs,
                    hs,
                )
                for f, gs, hs in zip(node.factors, node.gathers, node.stored)
                for e in (
                    next(x.at.field for x in traced(f).ins if x.at.field in self.lanes),
                )
            ]


class Narrow:
    """The writer of the data inputs a class holds in float32 (`held`: {plan buffer:
    the class's buffer}, `PointsSetup.narrowed`): it reads them alone, so the plan
    site releases its f64 buffers, and copies their rows where they lie into its own
    at the start of each solve that loads them (`PlanStages.begin`), each cast where
    it copies (rows supplied in float32: exact)."""

    def __init__(self, held: dict):
        self.held = held

    @property
    def sources(self) -> frozenset:
        return frozenset(self.held)

    releases = borrows = sources

    def placed(self, b) -> str:
        return "float32"

    # (the dtype it holds `b`'s rows in as given, `PlanStages.holds`: a load's rows of
    # a wider dtype are refused, never rounded into it)
    holds = placed

    def rows(self, b):
        return self.held[b]

    def span(self, spans, checks, host):
        for b, (lo, x) in spans.items():
            self.held[b].narrow(0, lo, len(x)).copy_(x)

    def __call__(self, values) -> None:
        for b, x in values.items():
            self.held[b].copy_(x.reshape(self.held[b].shape))


class PointsWork:
    capturable, reads_host, refreshes, private = True, False, (), frozenset()

    def __init__(self, setup: PointsSetup, nodes: tuple, loop):
        # (`lanes`: the phase's per-lane state, which a per-landmark acceptance reads)
        self.setup, self.nodes, self.loop, self.lanes = setup, nodes, loop, setup
        r, w = (set().union(*xs) for xs in zip(*(touched(n) for n in nodes)))
        # (a narrowed input's rows a factor reads: its writer's, `Narrow`, and none
        # a refresh's kernel does not read, `active`)
        mine, node = r & setup.narrow.keys(), nodes[0]
        if isinstance(node, N.Refresh):
            active = setup.refreshes[node][2]
            mine -= {g.buffer for i, g in enumerate(node.gathers) if i in active}
        self.reads, self.writes = frozenset(r - mine), frozenset(w)
        self.refreshes = (setup.writer,) if mine else ()

    def __capture_children__(self) -> dict:
        return {"setup": self.setup}

    def _run_factor(
        self, fp: dict, kernel, bufs, st, gathers=None, stored=None, on=None
    ):
        """A factor's kernel over its tiles or rows, else (`on`: a lane list's
        params) over the list's positions, one program a block of the lanes."""
        if fp["n"]:
            gs, hs = (
                fp["gathers"] if gathers is None else gathers,
                fp["stored"] if stored is None else stored,
            )
            held = self.setup.narrow  # (a narrowed input's float32 rows, `narrowed`)
            args = (
                {
                    f"V{i}": held[g.buffer] if g.buffer in held else bufs[g.buffer]
                    for i, g in enumerate(gs)
                }
                | {f"H{i}": bufs[h.buffer] for i, h in enumerate(hs)}
                | fp["tables"]
                | fp["strides"]
                | {"N": fp["n"], "B": BLOCK}
                | (st.get("out") or {"Own": st["own"], "LaneCost": st["lcost"]})
            )
            grid = (fp["n"],) if fp["mode"] == "join" else (_cdiv(fp["n"]),)
            if on:
                grid = (_cdiv(st["n"]),)
                args = args | on | ({"NV": fp["nv"]} if fp["mode"] == "join" else {})
            kernel(grid, **args)

    def __call__(self, bufs, env) -> None:
        (node,), setup = self.nodes, self.setup
        listed = env.memo.get("lane_list") if setup.listed else None
        # (the lane list's params, `Gen.lanes`: an outer's; the merit's every lane)
        on = {} if listed is None else dict(zip(("Idx", "Cnt"), listed))
        if isinstance(node, N.Linearize):
            e, st = node.eliminate, setup.pivots[node.eliminate]
            live, goods = env.committed_cost_live, env.memo.get("lane_good")
            good = None if goods is None else goods.get(e)
            if not live and good is not None and setup.fused(e):
                # (the last decision's: an accepted lane's h and g its candidate's)
                torch.where(good[:, None], st["own_cand"], st["own"], out=st["own"])
            else:
                lin = "klin" if live or setup.per_lane else "klin_hg"
                st["own"].zero_()
                if lin == "klin":
                    st["lcost"].zero_()
                for fp in st["lin_plans"]:
                    self._run_factor(fp, fp[lin], bufs, st)
            mu = env.memo["lane_mu"][e] if setup.per_lane else bufs[node.damping]
            # (a `Kernels.built` launcher: `backend.launch`)
            damp = st["damp_listed" if on else "damp"]
            damp(
                (_cdiv(st["n"]),),
                Own=st["own"],
                Scale=bufs[node.scale],
                Mu=mu,
                P=bufs[node.pivots],
                OK=st["ok"],
                N=st["n"],
                First=int(env.first_outer(node)),
                B=BLOCK,
                **on,
            )
            if not setup.per_lane and live:
                bufs[node.cost].add_(0.5 * st["lcost"].sum())
        elif isinstance(node, N.Refresh):
            k, tables, active, strides, n_rows, memo = setup.refreshes[node]
            if n_rows:
                out, args = bufs[node.out.buffer], tables | strides
                args |= {f"V{i}": bufs[node.gathers[i].buffer] for i in active}
                if memo:  # (one a buffer: every Refresh writing it, `stages.Memo`)
                    memo, same = memo
                    on = [args[f"V{i}"] for i in same]
                    run = lambda fn, grid, **a: fn(grid, **a)
                    args["Skip"] = memo(node, run, on, out, env.first_outer(node))
                k((_cdiv(n_rows),), Out=out, N=n_rows, B=BLOCK, **args)
        elif isinstance(node, N.Stop):
            for e, pb, vb, k, box, k_on in setup.stops[node]:
                k = k_on if on else k
                st = setup.pivots[e]
                extra = {
                    nm: v for nm, v in zip(("Lo", "Hi"), box or ()) if v is not None
                }
                k(
                    (_cdiv(st["n"]),),
                    X=bufs[vb],
                    G=bufs[pb],
                    Inc=st["inc"],
                    N=st["n"],
                    B=BLOCK,
                    **extra,
                    **on,
                )
                if not setup.per_lane and st["n"]:
                    mx = torch.where(
                        torch.isnan(st["inc"]).any(), math.nan, st["inc"].max()
                    )
                    cur = bufs[node.out]
                    val = torch.where(
                        torch.isnan(cur) | torch.isnan(mx),
                        math.nan,
                        torch.maximum(cur, mx),
                    )
                    bufs[node.out].copy_(val)
                    if node.closing is not None:
                        bufs[node.closing].copy_(val)
        elif isinstance(node, N.Backsub):
            e, k = setup.backsubs[node]
            st = setup.pivots[e]
            k(
                (_cdiv(st["n"]),),
                Pivots=bufs[node.pivots],
                Solved=bufs[node.solved],
                DL=bufs[node.out],
                Model=st["model"],
                N=st["n"],
                B=BLOCK,
                **self._listed(on),
            )
            if not setup.per_lane:
                bufs[node.decrease].add_(st["model"].sum())
        elif isinstance(node, N.Retract):
            e, k, box = setup.retracts[node]
            st = setup.pivots[e]
            extra = {nm: v for nm, v in zip(("Lo", "Hi"), box or ()) if v is not None}
            k(
                (_cdiv(st["n"]),),
                X=bufs[node.values],
                D=bufs[node.step],
                Out=bufs[node.out],
                Xsq=st["xsq"],
                Ssq=st["ssq"],
                N=st["n"],
                B=BLOCK,
                **extra,
                **self._listed(on),
            )
            if not setup.per_lane:
                bufs[node.norms[0]].add_(st["xsq"].sum())
                bufs[node.norms[1]].add_(st["ssq"].sum())
        elif isinstance(node, N.Evaluate):
            seen = set()
            for e, fp, gs, hs in setup.eval_plans[node]:
                st = setup.pivots[e]
                if e not in seen:
                    st["lcost"].zero_()
                    if setup.per_lane:
                        st["own_cand"].zero_()
                    seen.add(e)
                if setup.per_lane:  # (its cost, and its h and g for the next step)
                    at = st | {"own": st["own_cand"]}
                    if on and fp["klin_listed"] is not None:  # (a listed lane's)
                        self._run_factor(fp, fp["klin_listed"], bufs, at, gs, hs, on)
                    else:
                        self._run_factor(fp, fp["klin"], bufs, at, gs, hs)
                else:
                    self._run_factor(fp, fp["keval"], bufs, st, gs, hs)
            if not setup.per_lane:
                bufs[node.merit].copy_(
                    0.5 * sum(setup.pivots[e]["lcost"].sum() for e in seen)
                    if seen
                    else 0.0
                )

    def _listed(self, on: dict) -> dict:
        """An outer's stage built over the lane list alone (`PointsSetup.listed`): its
        list's params, refused where the plan site handed none."""
        if self.setup.listed and not on:
            raise ValueError("a listed stage ran without the carrier's lane list")
        return on

    query_refresh = __call__

    @staticmethod
    def row_terms(z, f, t, types, stored):
        def indexed(prefix, reads):
            ptrs = (K.sym(f"{prefix}{i}") + K.sym("o") for i in range(len(reads)))
            return [(K.load(ptr, K.sym("m"), 0), ("lane",), "m") for ptr in ptrs]

        narrow = {i for i in range(len(t.ins)) if types[f"V{i}"] == "*f32"}
        inputs, hoists = indexed("I", t.ins), indexed("HI", stored)
        return _bind_factor_expr(z, f, t, (), inputs, stored, hoists, True, narrow)[0]

    def release(self) -> None:
        self.setup = self.lanes = None


def _statistics(work, node, landmarks):
    """`Implementation.statistics` of its Linearize `node`: each factor's kernel as
    its linearization builds it (the same reads, casts, loss and precision), its h
    and g replaced by the row's sums at its landmark (`_factor_ir`'s `statistics`),
    over the same tiles and rows. Made at the first request. A factor reading
    another landmark of `landmarks` is refused by name."""
    setup, e, made = work.setup, node.eliminate, []
    for k, (f, hs) in enumerate(zip(node.factors, node.stored)):
        of = [(x, m) for _, x, m, _ in against(node, k)[3] if x in landmarks]
        if other := [x for x, _ in of if x is not e]:
            why = f"it computes the statistics of {e.label}, not {other[0].label}'s"
            _refuse("solve statistics", why, "solve without statistics")
        fp = setup.pivots[e]["factors"][(f, hs)]
        observes = any(m for x, m in of if x is e)
        made.append((fp, setup._factor_kernel("statistics", fp, False, observes)))

    def run(sums, bufs, env, held):
        # (unreachable: the plan refuses a hold on a field it eliminates, "a landmark
        # is eliminated, never held", before any implementation is prepared)
        assert e not in held, "a held row of an eliminated field"
        out = {"Stat": sums[e], "L": setup.pivots[e]["n"]} if e in sums else None
        for fp, kernel in made if out else ():
            work._run_factor(fp, kernel, bufs, {"out": out})

    return run


def _label(setup, nodes) -> tuple:
    return (setup.phase, "points", "+".join(type(n).__name__ for n in nodes))


def implementations(choices=None, *, name=NAME, default=True) -> tuple:
    from dsolve.compiler.generator.classes import HANDED, Prepare, factors

    version = cache_key(NAME, VERSION, POINTS_DEFAULTS if choices is None else choices)
    named = f"{name}@{version}"
    # (an explicit record that rounds data serves only factors that state fp32_data:
    # the default resolves its fp64 record for another, `points_choices`)
    rounds = choices is not None and choices.rounds_data

    def served(nodes) -> str | None:
        return accepts(nodes) or A.data_rounded(rounds, factors(nodes))

    def launch(nodes, plan, env, buffers, cache=None):
        k, region = _region(plan, nodes[0])
        charts = tuple(
            n.eliminate.type
            for ns in region.at.values()
            for n in N.flat(ns)
            if isinstance(n, N.Linearize) and n.eliminate is not None
        )
        # (the default record of a factor that does not state fp32_data: the fp64 one,
        # which the setup and EXPLAIN name with the reason)
        read = factors([n for ns in region.at.values() for n in N.flat(ns)])
        why = choices is None and A.data_rounded(True, read) or None
        resolved = points_choices(env.solver.scope, charts, choices, why is None)

        def make():
            buffers.device_scalars = True
            kernels = (
                None
                if cache is None
                else Kernels(resolved, cache, env.menu, env.loss_args)
            )
            if why:
                buffers.settled.append((f"{named}#{k}", f"the fp64 record: {why}"))
            return PointsSetup(
                f"{named}#{k}", kernels, buffers, env, region, k, resolved, why
            )

        setup = env.once((named, resolved, "setup", k), make)
        setup.prepare(nodes[0], _label(setup, nodes))
        return PointsWork(setup, nodes, plan.graph.loop)

    class PointsPrepare(Prepare):
        def __call__(self, nodes, *, plan, env, buffers, cache):
            if cache is None:
                why = "points1 compiles through the compile cache"
                _refuse("cache=None", why, "pass cache")
            work = launch(nodes, plan, env, buffers, cache)
            env.memo[HANDED] = env.once(HANDED, int) + 1
            return work

    def admit(nodes, *, plan, env, buffers):
        if why := served(nodes) or _region(plan, nodes[0])[1].lanes():
            what = "+".join(type(n).__name__ for n in nodes)
            _refuse(what, why, "use another implementation")
        if env.size_runs is not None:
            env.size_runs[nodes] = lambda reg, host, off: launch(nodes, plan, host, reg)
        return frozenset()

    prep = PointsPrepare(choices, named)
    return tuple(
        Implementation(
            name,
            cover,
            accepts=served,
            prepare=prep,
            admit=admit,
            ordered=False if cover in UNORDERED else None,
            version=version,
            registration_choices=(
                str(choices.record()["operations"])
                if choices is not None
                else "TrustRegion.scope, chart operations -> operation precision"
            ),
            about="generated kernels, "
            + (
                "precision by the trust region's scope"
                if choices is None
                else precision(choices.operations)
            ),
            on_request=True if default else "run",
            brings=(),
            eliminates=_eliminates if N.Linearize in cover else None,
            statistics=_statistics if N.Linearize in cover else None,
            rows=row_query.rows if N.Evaluate in cover else None,
        )
        for cover in COVERS
    )


__all__ = ["COVERS", "NAME", "PointsSetup", "PointsWork", "implementations"]
