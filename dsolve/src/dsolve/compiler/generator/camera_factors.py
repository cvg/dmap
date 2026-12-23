# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""No-pivot rows publish normal products through the phase's four ports."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np

from dsolve.compiler.kernel import ir as K
from dsolve.compiler.plan import nodes as N
from dsolve.compiler.plan.schedule import System
from dsolve.compiler.plan.trace import traced

from . import kernels, phase
from .setup import live
from .tables import columns

NAME = "normal_rows"
BLOCK = 128
COVERS = (
    (N.Linearize,),
    (N.Assemble,),
    (N.Refresh,),
    (N.Damp,),
    (N.Stop,),
    (N.Retract,),
    (N.Backsub,),
    (N.Evaluate,),
    (N.Sample,),
)


def offer(plan, named, eliminating=None):
    """Offer a complete row-and-product bundle from the logical phase graph: none
    unless a row keeps no pivot. An eliminating row's run is `eliminating`'s, the
    registered producer that declares the elimination and its contribution."""
    nodes = [
        n
        for region in plan.graph.regions
        for ns in (*region.at.values(), region.search)
        for n in N.flat(ns)
    ]
    if not any(isinstance(n, N.Assemble) for n in nodes) or not any(
        isinstance(n, N.Linearize) and n.eliminate is None for n in nodes
    ):
        return ()
    sparse = plan.schedule.storage.reduced is System.BLOCK_CSR
    uses = set()
    for n in nodes:
        if isinstance(n, N.Linearize) and n.eliminate is None:
            uses.add(("Linearize", named))
        elif isinstance(n, N.Linearize):
            if eliminating is None:
                return ()
            uses.add(("Linearize+Products", eliminating))
        elif isinstance(n, (N.Products, N.Factorize, N.Solve, N.Backsub)):
            continue
        elif (type(n),) in COVERS:
            uses.add((type(n).__name__, named))
        else:
            return ()
    if sparse:
        uses.discard(("Damp", named))
        uses.add(("Damp+Factorize+Solve", "block_solve"))
    else:
        uses.add(("Factorize+Solve", "linear_solve"))
    return tuple(sorted(uses))


def own(plan, named):
    """The bundle of a class that runs a plan's eliminating rows and its others."""
    uses = offer(plan, named, named)
    return uses if ("Linearize+Products", named) in uses else ()


def implementations(record, covering, name=NAME, eliminating=None):
    """The producer's covers. Its Linearize keeps no pivot, so it declares no
    elimination and no contribution (an eliminating row is `eliminating`'s)."""
    offered = partial(offer, eliminating=eliminating)
    for impl in covering(name, record, "1", COVERS, (), offer=offered):
        if impl.covers == (N.Assemble,):
            honours = impl.honours + (("Schedule.eliminate", None),)
            impl = replace(impl, honours=honours)
        yield impl


def publish():
    """One lane owns a destination and walks its entries in stable row order."""
    z = kernels.Gen(
        "gen_retained_publish",
        dict(
            Rows="*f64",
            Out="*f64",
            Dest="*i64",
            Take="*i64",
            Ptr="*i64",
            N="i32",
            Bound="*i64",
        ),
        ("B",),
    )
    z.lanes()
    o, mask = K.sym("o"), K.sym("m")
    z.pre += [
        K.Def("first", K.load(K.sym("Ptr") + o, mask, 0)),
        K.Def("last", K.load(K.sym("Ptr") + o + 1, mask, 0)),
        K.Def("dest", K.load(K.sym("Dest") + o, mask, 0)),
        K.Def("bound", K.load(K.sym("Bound") + K.program_id(0))),
    ]
    acc = z.acc("sum")
    before = [
        K.Def("at", K.sym("first") + K.sym("k")),
        K.Def("live", mask & (K.sym("at") < K.sym("last"))),
        K.Def("take", K.load(K.sym("Take") + K.sym("at"), K.sym("live"), 0)),
    ]
    value = z.read("value", "Rows", K.sym("take"), "live", level=kernels.MEMBER)
    z.walk(before, {"sum": value}, bound="bound")
    old = z.read("old", "Out", K.sym("dest"))
    z.put("Out", K.sym("dest"), old + acc)
    return z.finish()


def segments(setup, destination):
    out = []
    for k, (address, take) in enumerate(destination.addresses):
        order = np.argsort(address, kind="stable")
        dest, first, counts = np.unique(
            address[order], return_index=True, return_counts=True
        )
        bounds = (
            np.maximum.reduceat(counts, np.arange(0, len(counts), BLOCK))
            if len(counts)
            else np.empty(0, dtype=np.int64)
        )
        values = (dest, take[order], np.r_[first, len(order)], bounds)
        args = {
            name: setup.table(f"publish{k}.{name}", value, ("linearize",))
            for name, value in zip(
                ("Dest", "Take", "Ptr", "Bound"), values, strict=True
            )
        }
        out.append((args, len(dest)))
    return out


def observations(setup, node):
    assembly = next(a for a in setup.assemblies if node.out in a.products)
    pattern = setup.buffers.specs[assembly.system].pattern
    size = setup.env.spans(assembly.system.port)[None]
    out = []
    for k, (factor, direct) in enumerate(zip(node.factors, node.direct, strict=True)):
        cols = () if direct is None else direct.port.cols
        width, nr = sum(len(cs) for _, cs in cols), len(traced(factor).rows)
        n = setup.env.size(factor.space)
        cost = setup.own(f"cost{k}", (n,), ("linearize",), ("linearize",))
        basis = (
            setup.own(
                f"basis{k}", (n, 1 + nr * (width + 1)), ("linearize",), ("linearize",)
            )
            if width
            else None
        )
        rows = (
            setup.own(f"rows{k}", (n, width, width + 1), ("linearize",), ("linearize",))
            if width
            else None
        )
        fixed = tuple(g.buffer.block[0] for g in node.fixed[k])
        fns = [
            setup.built(
                "linearize",
                kernels.observation,
                factor,
                cols,
                None,
                not width,
                fixed,
                jacobian_columns=(i, min(width, i + 4)) if width else None,
                arithmetic="f64",  # (`factor_costs.reads64`)
            )
            for i in range(0, max(1, width), 4)
        ]
        setup.narrow(node, k, fns)
        gram, destinations = None, ()
        if width:
            gram = setup.built(
                "observation_direct", kernels.observation_direct, nr, width, 0
            )
            col = columns(setup.env, direct.port, assembly.system.port)
            destination = phase.RowDestination(col, size, pattern, lambda key, v: v)
            destinations = segments(setup, destination)
        out.append((fns, gram, basis, rows, cost, destinations))
    values = []
    for k, port in enumerate(node.out):
        spec = setup.buffers.specs[port]
        value = setup.own(
            f"contribution{k}",
            spec.shape,
            spec.readers,
            ("linearize",),
            life=spec.lifetime,
            holds=port,
        )
        values.append(value)
    owner = phase.system(setup, assembly)
    contribution = phase.Contribution(
        assembly.system.port.columns,
        node.out,
        tuple(values),
        node.factors,
        None,
        (),
        tuple(values[:3]),
        "ordered",
    )
    owner.bind(contribution)
    return owner, contribution, out, setup.built("reduced_pair", publish)


def linearize(work, node):
    setup = work.setup
    owner, contribution, factors, scatter = setup.made[node]
    values = contribution.values
    for port, value in zip(node.out, values, strict=True):
        work.bound(port, value)
    work.keeps(node.direct)
    block = BLOCK

    def run(bufs, env):
        owner.begin(contribution)
        for value in contribution.clears:
            value.zero_()
        for k, (fns, gram, basis, rows, cost, destinations) in enumerate(factors):
            n = len(cost)
            if not n:
                continue
            reads = live(fns, setup.choices)
            args = work.inputs(node.gathers[k], node.fixed[k], bufs, env, (), reads)
            for fn in fns:
                work.kernel(
                    fn,
                    ((n + block - 1) // block,),
                    **args,
                    N=n,
                    B=block,
                    Basis=basis,
                    Cost=cost,
                    WRITE_COST=env.committed_cost_live,
                )
            if gram is not None:
                count = rows.numel()
                work.kernel(
                    gram,
                    ((count + block - 1) // block,),
                    Direct=rows,
                    Basis=basis,
                    N=count,
                    B=block,
                )
                for target, (args, n) in zip(
                    (values[0], values[2], values[1]), destinations, strict=True
                ):
                    if n:
                        work.kernel(
                            scatter,
                            ((n + block - 1) // block,),
                            **args,
                            Out=target,
                            Rows=rows,
                            N=n,
                            B=block,
                        )
            if env.committed_cost_live:
                bufs[node.cost] += 0.5 * bufs.number(cost.sum())
        values[3].copy_(values[1])
        for port, value in zip(node.out, values, strict=True):
            bufs[port] = value
        contribution.publish()

    return run
