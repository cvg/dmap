# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Phase destinations and producer publications in canonical retained columns.

The descriptor names logical outputs without requiring separate physical arrays.
A sole producer lends its incumbent destination and retains its launch recipe.
Several producers publish private sums, consumed once in declared product order.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from dsolve.compiler.plan import nodes as N


def assign(at, prefer, env):
    """An assembly hint requests declared compatible contribution bundles."""
    from dsolve.compiler.registry import Elimination, registered
    from dsolve.errors import Refusal, Refused
    from dsolve.ir import types

    nodes = [n for ns in at.values() for n in ns]
    assemblies = [n for n in nodes if isinstance(n, N.Assemble)]
    eliminations = [
        n for n in nodes if isinstance(n, N.Linearize) and n.eliminate is not None
    ]
    if not assemblies or not eliminations:
        why = "no Assemble" if not assemblies else "no elimination contribution"
        raise Refused(
            [
                Refusal(
                    "not_built",
                    "Assemble",
                    "holistic",
                    f"the phase has {why}",
                    "drop Hints.use for Assemble",
                )
            ]
        )
    (assembly,) = assemblies
    free = tuple(
        f.label
        for f, cs in assembly.system.port.columns
        if cs and env.size(f.space) == 1
    )
    offered = [i for i in registered(requested=True) if i.contribution]
    owners = {}
    for lin in eliminations:
        product = next(
            n for n in nodes if isinstance(n, N.Products) and n.pivots is lin.pivots
        )
        run = (lin, product)
        want = Elimination(
            lin.eliminate.label,
            types.tangent(lin.eliminate.type),
            len(lin.factors),
            free,
            run,
        )
        kinds = tuple(map(type, run))
        request = prefer.get("+".join(k.__name__ for k in kinds))
        candidates = [
            i for i in offered if not request or request[0] in (i.name, i.named)
        ]
        bundles = [
            b
            for i in candidates
            if (b := i.contribution(want, env, general=bool(request)))
        ]
        if not bundles:
            bundles = [
                b for i in candidates if (b := i.contribution(want, env, general=True))
            ]
        if len(bundles) != 1:
            raise Refused(
                [
                    Refusal(
                        "not_built",
                        "Assemble",
                        "holistic",
                        f"expected one declared contribution, found {len(bundles)}",
                        "choose a compatible contribution implementation",
                    )
                ]
            )
        (bundle,) = bundles
        owners[lin.pivots] = bundle
        yield lin, next(i for i in bundle if i.covers == tuple(map(type, run)))
    bundle = next(reversed(owners.values()))
    for n in nodes:
        mine = (
            owners[n.pivots]
            if isinstance(n, N.Backsub) and n.pivots in owners
            else bundle
        )
        if isinstance(
            n,
            (
                N.Assemble,
                N.Stop,
                N.Retract,
                N.Damp,
                N.Refresh,
                N.Evaluate,
                N.Backsub,
            ),
        ):
            if not isinstance(n, N.Assemble) and type(n).__name__ in prefer:
                continue
            matches = [i for i in mine if i.covers == (type(n),)]
            if not matches:
                matches = [
                    i
                    for bundle in owners.values()
                    for i in bundle
                    if i.covers == (type(n),)
                ]
            if matches:
                yield n, matches[0]


@dataclass
class Contribution:
    columns: tuple
    ports: tuple
    values: tuple
    rows: tuple
    status: object
    recovery: tuple
    clears: tuple
    publication: str
    epoch: int = 0
    clear_kernel: object = None
    unique_clear: bool = False
    reductions: tuple = ()

    def publish(self):
        self.epoch += 1


class System:
    """One phase's destinations, contribution order and finalization epoch."""

    def __init__(self, node):
        self.node = node
        self.columns = node.system.port.columns
        self.contributions = {}
        self.epoch = 0
        self.initialized = set()
        self.cleared = set()

    def bind(self, contribution):
        if contribution.columns != self.columns:
            raise ValueError("contribution columns differ from the phase")
        if contribution.ports in self.contributions:
            raise ValueError("a phase contribution was bound twice")
        if any(
            set(contribution.rows) & set(p.rows) for p in self.contributions.values()
        ):
            raise ValueError("phase contributions must own disjoint row slices")
        self.contributions[contribution.ports] = contribution

    def ordered(self):
        return tuple(self.contributions[p] for p in self.node.products)

    def begin(self, contribution):
        if contribution.ports in self.initialized:
            raise ValueError("a contribution was initialized twice")
        self.initialized.add(contribution.ports)

    def finish(self):
        epoch = self.epoch + 1
        if any(p.epoch != epoch for p in self.ordered()):
            raise ValueError("phase contributions have different linearization epochs")
        self.epoch = epoch
        self.initialized.clear()
        self.cleared.clear()


def system(setup, node):
    return setup.env.once(("phase system", node.system), lambda: System(node))


def describe(work, node, values, *, asm=None, ports=None, publication=None):
    """Declare one producer, including its existing physical clear recipe."""
    setup = work.setup
    asm = asm or setup.asm.get(node.pivots)
    if asm is None:
        return None
    a = setup.data[node.pivots]
    lin = setup.linearizations[node.pivots]
    ports = node.out if ports is None else ports
    if previous := a.get("contribution"):
        if previous.ports != ports or any(
            x is not y for x, y in zip(previous.values, values, strict=True)
        ):
            raise ValueError("a producer changed its publication destinations")
        return previous
    clears = own_clears(a)
    clears += tuple(v for f in a["factors"] for v in f["shared"].values())
    contribution = Contribution(
        asm.system.port.columns,
        ports,
        values,
        lin.factors,
        node.solved,
        (node.pivots, node.rows),
        clears,
        publication or ("atomic" if setup.choices.schur.compose else "private"),
        reductions=a["reductions"],
    )
    for reduction in contribution.reductions:
        if clear_key(a[reduction.initialized]) not in {clear_key(v) for v in clears}:
            raise ValueError("range reduction destination has no phase initialization")
    system(setup, asm).bind(contribution)
    a["phase"] = system(setup, asm)
    a["contribution"] = contribution
    contribution.unique_clear = len(asm.products) > 1 or bool(
        setup.choices.schur.compose
    )
    if not contribution.unique_clear:
        contribution.clears = tuple(clear_ranges(clears))
    if setup.choices.schur.compose:
        contribution.clears = tuple({clear_key(v): v for v in clears}.values())
        clears = contribution.clears
        types = tuple("*f" + str(8 * value.element_size()) for value in clears)
        contribution.clear_kernel = setup.built("clear", clear_ir, types)
    return contribution


def own_clears(a):
    """The class's destinations an outer clears but E, once each in `a["clear"]`'s
    order: a set's order follows PYTHONHASHSEED, and with it the clear kernel's
    parameters and so Triton's cache key (HASHSEED)."""
    return tuple(a[k] for k in dict.fromkeys(a["clear"]) if k != "E")


def clear_key(value):
    return value.data_ptr(), value.nbytes, value.dtype


def clear_ranges(clears):
    """Repeated launch slots initialize disjoint ranges of the same destination."""
    keys = [clear_key(v) for v in clears]
    counts, seen = Counter(keys), Counter()
    for key, value in zip(keys, clears, strict=True):
        count, at = counts[key], seen[key]
        seen[key] += 1
        if count == 1:
            yield value
            continue
        # Keep vector-store alignment when a range is large enough. Empty
        # ranges of a tiny destination launch no kernel and write no bytes.
        width = max(1, 4 * (value.numel() // (4 * count)))
        stop = value.numel() if at + 1 == count else (at + 1) * width
        yield value.view(-1)[at * width : stop]


def clear_ir(types):
    """One heterogeneous initialization, with no inter-program dependencies."""
    from dsolve.compiler.kernel import ir as K
    from .kernels import Gen

    params = dict(N="i64")
    for i, dtype in enumerate(types):
        params |= {f"C{i}": dtype, f"N{i}": "i64"}
    z = Gen("gen_phase_clear", params, ("B",))
    z.lanes()
    for i in range(len(types)):
        z.put(f"C{i}", K.sym("o"), z.g.const(0.0), K.sym("o") < K.sym(f"N{i}"))
    return z.finish()


def initialize(work, a):
    """Each declared physical destination once, in the incumbent clear order."""
    contribution = a.get("contribution")
    owner = a.get("phase")
    if owner is not None:
        owner.begin(contribution)
    clears = (
        contribution.clears
        if contribution is not None
        else own_clears(a)
        + tuple(v for f in a["factors"] for v in f["shared"].values())
    )
    if contribution is not None and contribution.clear_kernel is not None:
        args = {
            key: value
            for i, tensor in enumerate(clears)
            for key, value in ((f"C{i}", tensor), (f"N{i}", tensor.numel()))
        }
        n = max((v.numel() for v in clears), default=0)
        if n:
            work.kernel(
                contribution.clear_kernel, ((n + 255) // 256,), N=n, B=256, **args
            )
        return
    seen = owner.cleared if owner is not None else set()
    for value in clears:
        identity = clear_key(value)
        if (
            contribution is None
            or not contribution.unique_clear
            or identity not in seen
        ):
            value.zero_()
            seen.add(identity)


class RowDestination:
    """A direct row's scalar addresses, including coalesced diagonal entries."""

    def __init__(self, columns, n, pattern, table):
        import numpy as np

        a, b = np.broadcast_arrays(columns[:, :, None], columns[:, None, :])
        live = (a >= 0) & (b >= 0)
        take = live if pattern is None else live & (a >= b)
        i, j = a[take], b[take]
        if pattern is None:
            address = i * n + j
        else:
            from .destination import block_table

            dest = block_table(pattern, columns)
            row, u, v = np.nonzero(take)
            offset = dest["BlockOffset"][
                row, dest["BlockIndex"][row, u], dest["BlockIndex"][row, v]
            ]
            address = pattern.rowptr[i] + offset + dest["Within"][j]
        self.addresses = [(address, np.flatnonzero(take))]
        self.matrix = (
            table("row_matrix", address),
            table("row_take", np.flatnonzero(take)),
        )
        equal = live & (a == b)
        self.addresses.append((a[equal], np.flatnonzero(equal)))
        self.diagonal = (
            table("row_diagonal", a[equal]),
            table("row_equal", np.flatnonzero(equal)),
        )
        self.vector = (
            table("row_columns", columns[columns >= 0]),
            table("row_live", np.flatnonzero(columns >= 0)),
        )
        row, col = np.nonzero(columns >= 0)
        width = columns.shape[1]
        self.addresses.append(
            (columns[row, col], (row * width + col) * (width + 1) + width)
        )
        # Matrix projections index the packed Gram rows, which also hold an RHS.
        self.addresses[:2] = (
            [
                (at, take // width * (width + 1) + take % width)
                for at, take in self.addresses[:2]
            ]
            if width
            else self.addresses[:2]
        )

    def add(self, values, rows):
        matrix, gradient, diagonal, raw = values
        blocks = rows[:, :, :-1].reshape(-1)
        at, take = self.matrix
        matrix.view(-1).index_add_(0, at, blocks[take])
        at, take = self.diagonal
        diagonal.index_add_(0, at, blocks[take])
        at, take = self.vector
        for value in {id(gradient): gradient, id(raw): raw}.values():
            value.index_add_(0, at, rows[:, :, -1].reshape(-1)[take])


def assemble(work, node):
    """Borrow the first publication and add every later one before one clamp."""
    phase = system(work.setup, node)
    contributions = phase.ordered()
    outputs = (node.system, node.gradient, node.diagonal, node.raw)
    values = (
        contributions[0].values
        if contributions
        else tuple(
            work.setup.own(
                f"phase.{k}",
                work.setup.buffers.specs[port].shape,
                ("host",),
                ("host",),
                holds=port,
                life=work.setup.buffers.specs[port].lifetime,
            )
            for k, port in enumerate(outputs)
        )
    )
    for port, value in zip(outputs, values, strict=True):
        work.bound(port, value)
    direct = work.setup.made[node]

    def run(bufs, env):
        phase.finish()
        if not contributions:
            for value in values:
                value.zero_()
        for part in contributions[1:]:
            for target, port in zip(values, part.ports, strict=True):
                target.add_(bufs[port])
        for port, destination in direct:
            destination.add(values, bufs[port])
        values[2].clamp_min_(0.0)
        for port, value in zip(outputs, values, strict=True):
            bufs[port] = value

    return run


def complete(node):
    return all(
        len(p) == 4 and isinstance(p[0].port, N.ReducedProduct) for p in node.products
    )
