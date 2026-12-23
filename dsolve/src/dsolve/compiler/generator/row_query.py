# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""The row query of a generated class (`Implementation.rows`): a factor's traced rows
evaluated by one kernel, a lane a semantic row, at the plan's buffers.

The Evaluate launch supplies the merit's bound expression, placements and hoists.
The class menu serves the projection, with one writer per semantic row.
"""

from __future__ import annotations

import torch

from dsolve import expr as ex
from dsolve.compiler.kernel import ir as K
from dsolve.compiler.plan.trace import FoldPair, traced
from dsolve.ir.nodes import NATIVE_TYPES, native

from dsolve.compiler.generator import merit as G
from .compiled import Kernels
from .kernels import Gen, bound_rows, row_abi, bind_grid
from .owned import positions

#: the fields the kernel writes, by `solution.Residuals`' names ("r" the rows' width,
#: "valid" a bool, the others a float a row)
OUTPUTS = ("r", "valid", "weight", "rho1", "cost")
#: a program's lanes
BLOCK = 128


def build(f, dtype, opt, types, kinds, stored, terms):
    """The row kernel of the factor `f` writing every field of `OUTPUTS` at the float
    `dtype` ("f64" or "f32"), its IR."""
    t = traced(f)
    nr, ins = len(t.rows), range(len(t.ins))
    params = {f"V{i}": "*f64" for i in ins} | {f"I{i}": "*i64" for i in ins}
    params |= types | {f"HI{i}": "*i64" for i in range(len(stored))}
    params |= {"O_" + k: "*i1" if k == "valid" else "*" + dtype for k in OUTPUTS}
    precision = opt.operation("merit")
    constants = ("B", *row_abi(params, t.ins))
    z = Gen(
        "gen_rows",
        params | dict(N="i32"),
        constants,
        precision,
        inputs=t.ins,
    )
    z.g, z.owner_pre, z.owner_reads = t.valid.g, z.pre, set()
    z.lanes()
    binding = dict(
        kinds=kinds,
        stored=stored,
        arithmetic=opt.observation_dtype,
        precision_boundaries=opt.precision_boundaries,
        lower_reads=opt.fold.lower_reads,
    )
    if terms is None:
        q = bound_rows(z, f, t, (), None, evaluate=True, query=True, **binding)
    else:
        q = terms(z, f, t, types, stored)
    o = K.sym("o")

    def out(v):
        v = v if isinstance(v, ex.Expr) else z.g.const(float(v))
        return v if dtype == "f64" else ex.cast(v, dtype)

    rho1 = ex.where(q.admitted, out(q.rho[1]), out(0.0))
    values = dict(valid=q.valid, weight=out(q.weight), rho1=rho1)
    values["cost"] = out(0.5 * q.cost)

    def put_row(ptr, offset, value):
        z.put(ptr, offset, precision.expressions([value])[0])

    for k in OUTPUTS:
        if k == "r":
            for c, v in enumerate(q.residual):
                put_row("O_r", o * nr + c, out(v))
        else:
            put_row("O_" + k, o, values[k])
    return z.finish()


def rows(work, env, node, k, bufs, pending, at, fields, dtype):
    """Project the actual Evaluate launch into semantic observation order."""
    setup, f, gs = work.setup, node.factors[k], node.gathers[k]
    kernels = setup.kernels
    opt = getattr(setup, "choices", kernels.choices)
    owned = hasattr(setup, "paired") and G.owned(setup, node)
    n = env.size(f.space)
    kinds, tabs, narrow, stored = {}, {}, {}, node.stored[k]
    if hasattr(setup, "paired"):
        paired = setup.paired(node)
        # k names a semantic factor in this partition. Only its merit operands
        # use the paired launch's numbering, which can differ between phases.
        pk = next(
            i
            for i, operand in enumerate(paired.factors)
            if operand is f
            or isinstance(operand, FoldPair)
            and f in (operand.first, operand.second)
        )
        cols = paired.gathers[pk]
        if owned:
            merit, kinds, tabs = setup.made[node][pk]
        else:
            merit, opt = setup.made[node][0][pk][0], G.reads64(setup, node)
        if not opt.fold.hoists:
            stored = ()
    else:
        cols, merit, narrow = gs, None, setup.narrow
    args, placed, types = {}, {}, {}
    for i, g in enumerate((*gs, *stored)):
        ix = at if bufs.empty else env.rows(g.path)
        index = ix if at is None else ix[at]
        b = g.buffer
        if i >= len(gs):
            j = i - len(gs)
            x = work.operand(b, bufs) if merit else bufs[b]
            key = f"H{j}"
            args[f"HI{j}"] = index
        else:
            j = cols.index(g)
            key, kind = f"V{i}", kinds.get(f"I{j}")
            if kind in ("membermajor", "membermajor2"):
                tab, perm = tabs[f"M{j}"], setup.repack[b]
                if b in pending:
                    x = bufs[b].to(tab.dtype)
                else:
                    x = tab.reshape(-1, tab.shape[-1])
                    if perm is None:
                        members, owners = tab.shape[:2]
                        index = index % members * owners + index // members
                    else:
                        index = _positions(env, perm, n, index)
            else:
                x = narrow[b] if b in narrow and b not in pending else bufs[b]
                scalar = merit and f"V{j}" in merit.scalar_tables
                if (b in narrow or scalar or opt.fold.inputs32) and not native(
                    getattr(b.port, "field", None)
                ):
                    x = x.float()
            bind_grid(args, i, g)
            args[f"I{i}"], args[f"S{i}"] = index, x.stride(0)
        args[key], types[key] = (
            x,
            "*" + NATIVE_TYPES[str(x.dtype).removeprefix("torch.")],
        )

    name = str(dtype).removeprefix("torch.").replace("float", "f")

    def make():
        terms = getattr(work, "row_terms", None)
        ir = build(f, name, opt, types, placed, stored, terms)
        return Kernels(opt, kernels.cache, kernels.menu, env.loss_args).compile(
            "evaluate", ir
        )

    fn = env.once(("row query", node, k, name, opt), make)
    n = env.size(f.space) if at is None else len(at)
    nr, dev = len(traced(f).rows), env.device
    shape = dict.fromkeys(OUTPUTS, (n,)) | {"r": (n, nr)}
    kind = dict.fromkeys(OUTPUTS, dtype) | {"valid": torch.bool}
    outs = {k: torch.empty(shape[k], device=dev, dtype=kind[k]) for k in OUTPUTS}
    args.update({"O_" + k: v for k, v in outs.items()})
    if n:
        fn(((n + BLOCK - 1) // BLOCK,), N=n, B=BLOCK, **args)
    elif dev.type == "cuda":
        # A query of no row (a class's warm one, `PlanStages.warm_residuals`)
        # builds the binary before the menu seals and launches nothing.
        fn.ready((1,), N=n, B=BLOCK, **args)
    return {k: v for k, v in outs.items() if k in fields}


def _positions(env, perm, n, index):
    return positions(env, perm, n)[index] if len(index) else index
